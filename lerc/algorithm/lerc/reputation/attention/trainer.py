from lerc.algorithm.core.base_algorithm import baseAlgorithm
from .policy import MultiHeadReputationPolicy
import torch
import torch.nn.functional as F
from stable_baselines3.common.utils import safe_mean
from typing import Any, Dict, Optional, Type, Union
from stable_baselines3.common.type_aliases import GymEnv, Schedule
import numpy as np
from stable_baselines3.common.utils import explained_variance, get_schedule_fn
from gymnasium import spaces


class RepuAttention(baseAlgorithm):
    """
    Fully decentralized actor-critic trainer using reputation-based
    learning. Each agent updates its own value and policy using local info.
    """

    policy: MultiHeadReputationPolicy

    def __init__(
        self,
        all_args,
        logger,
        env: Union[GymEnv, str],
        sub_env: str,
        policy_class: Union[str, Type[MultiHeadReputationPolicy]],
        policy_kwargs: Optional[Dict[str, Any]] = None,
        learning_rate: Union[float, Schedule] = 1e-3,
        n_steps: int = 128,
        batch_size: int = 32,
        n_epochs: int = 4,
        clip_range: Union[float, Schedule] = 0.2,
        clip_range_vf: Union[None, float, Schedule] = None,
        normalize_advantage: bool = True,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        target_kl: Optional[float] = None,
        device: Union[str, torch.device] = "auto",
        _init_setup_model: bool = True,
    ):
        super().__init__(
            all_args=all_args,
            logger=logger,
            env=env,
            sub_env=sub_env,
            policy_class=policy_class,
            learning_rate=learning_rate,
            n_epochs=n_epochs,
            max_grad_norm=max_grad_norm,
            policy_kwargs=policy_kwargs,
            device=device,
        )

        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.clip_range = clip_range
        self.clip_range_vf = clip_range_vf
        self.normalize_advantage = normalize_advantage
        self.target_kl = target_kl
        self.repu_baseline_weight = self.all_args.repu_baseline_weight

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self):
        super()._setup_model()

        # Initialize schedules for policy/value clipping
        self.clip_range = get_schedule_fn(self.clip_range)
        if self.clip_range_vf is not None:
            if isinstance(self.clip_range_vf, (float, int)):
                assert self.clip_range_vf > 0, (
                    "`clip_range_vf` must be positive, "
                    "pass `None` to deactivate vf clipping"
                )

            self.clip_range_vf = get_schedule_fn(self.clip_range_vf)

    def train(self, rollout_buffer, dilemma_policy, self_index) -> Dict[str, float]:
        """
        Train each agent using decentralized update with reputation influence.
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        learning_rate = self._update_learning_rate(self.policy.optimizer)
        # Update number of epochs
        n_epochs = self._update_n_epochs()
        ent_coef = self.ent_coef
        # Compute current clip range
        clip_range = self.clip_range(
            self._current_progress_remaining
        )  # type: ignore[operator]

        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(
                self._current_progress_remaining
            )  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        approx_kl_divs = []
        act_adv_sum = [[[], []], [[], []]]
        continue_training = True

        for epoch in range(n_epochs):
            for rollout_data in rollout_buffer.get(self.batch_size):
                rollout_obs = rollout_data.observations.reshape(
                    *rollout_data.observations.shape[:-2], -1
                )
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long()
                else:
                    # agent act differently toward each recipient
                    actions = rollout_data.actions
                current_q_values, log_probs, entropy, distribution = (
                    self.policy.evaluate_unmasked(rollout_obs, actions)
                )  # full (B, N)

                recipient_idx = rollout_data.recipient_idx.long()  # (B,)
                selected_q_value = current_q_values.gather(
                    1, recipient_idx).squeeze(-1)
                selected_log_prob = log_probs.gather(
                    1, recipient_idx).squeeze(-1)
                selected_entropy = entropy.gather(1, recipient_idx).squeeze(-1)

                log_probs = log_probs.reshape(-1)
                selection_actions = (
                    actions.gather(1, recipient_idx).squeeze(-1).reshape(-1)
                )

                current_repu_obs = rollout_data.last_repu_observations.reshape(
                    *rollout_data.last_repu_observations.shape[:-2], -1
                )
                rewards = rollout_data.rewards

                with torch.no_grad():
                    advantages = current_q_values.clone()
                    advantages = (
                        advantages ).reshape(-1).detach()

                # advantages=advantages* (2*actions.flatten() - 1)
                # Normalization does not make sense if mini batchsize == 1, see GH issue #325
                # if self.normalize_advantage and len(advantages) > 1:
                # if True:
                # #     advantages = self.normalize_advantages_by_category(
                # #         advantages, rollout_obs)
                #     # x_min = advantages.min()
                #     # x_max = advantages.max()
                # ratio between old and new policy, should be one at the first iteration
                ratio = torch.exp(log_probs - rollout_data.old_log_prob)
                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(
                    ratio, 1 - clip_range, 1 + clip_range
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = torch.mean(
                    (torch.abs(ratio - 1) > clip_range).float()
                ).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = selected_q_value
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + torch.clamp(
                        selected_q_value - rollout_data.old_values,
                        -clip_range_vf,
                        clip_range_vf,
                    )
                # Value loss using the TD(gae_lambda) target
                if rollout_obs.ndim >= 5:
                    current_repu_obs = rollout_data.last_repu_observations
                    dilemma_value_obs = rollout_data.last_dilemma_value_observations

                    d_rewards = self.policy.get_value_for_critic_2(
                        rollout_obs,
                        current_repu_obs,
                        dilemma_policy,
                        self_index,
                        recipient_idx,
                        self.repu_baseline_weight,
                        rewards,
                        dilemma_value_obs=dilemma_value_obs,
                    )
                else:
                    d_rewards = self.policy.get_value_for_critic(
                        rollout_obs,
                        current_repu_obs,
                        dilemma_policy,
                        self_index,
                        recipient_idx,
                        self.repu_baseline_weight,
                        rewards,
                    ).reshape(-1).detach()
                scale = 10
                repu_rewards = d_rewards * torch.tanh((selection_actions - 0.5) * scale)
                values_pred = values_pred.reshape(-1)

                value_loss = F.mse_loss(repu_rewards, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -torch.mean(-log_probs)
                else:
                    entropy_loss = -torch.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                total_loss = (
                    policy_loss + self.vf_coef * value_loss + ent_coef * entropy_loss
                )

                # total_loss = policy_loss

                # Calculate approximate form of reverse KL Divergence for early stopping
                with torch.no_grad():
                    log_ratio = log_probs - rollout_data.old_log_prob
                    approx_kl_div = (
                        torch.mean((torch.exp(log_ratio) - 1) -
                                   log_ratio).cpu().numpy()
                    )
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(
                            f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}"
                        )
                    break

                self.policy.optimizer.zero_grad()
                total_loss.backward()
                # Clip grad norm
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.policy.optimizer.step()

                self._n_updates += 1
                if not continue_training:
                    break

        explained_var = explained_variance(
            rollout_buffer.values.flatten(), rollout_buffer.returns.flatten()
        )

        return {
            "learning_rate": learning_rate,
            "entropy_coef": ent_coef,
            "policy_gradient_loss": np.mean(pg_losses),
            "explained_variance": explained_var,
            "entropy_loss": np.mean(entropy_losses),
            "clip_fraction": np.mean(clip_fractions),
            "approx_kl": np.mean(approx_kl_divs),
            "n_updates": self._n_updates,
            "loss": total_loss.item(),
            "act_adv_sum": [[safe_mean(x) for x in row] for row in act_adv_sum],
        }

    def compute_selected_avg_advantages(self, advantages, rollout_obs, acts):
        """
        Compute average advantages based on agent type and action intensity.

        Returns:
            avg_adv_c_good: C agents with strong action (> 0.6)
            avg_adv_d_bad: D agents with weak action (< 0.4)
            avg_adv_c_bad: C agents with weak action (< 0.4)
            avg_adv_d_good: D agents with strong action (> 0.6)
        """
        categories = rollout_obs[:, :, 0]  # shape: [batch, agents]

        mask_c = categories == 0  # Cooperator
        mask_d = categories == 1  # Defector

        # C with strong action (> 0.6)
        mask_c_good = mask_c & (acts > 0.6)
        adv_c_good = advantages[mask_c_good]
        avg_adv_c_good = adv_c_good.mean().item() if adv_c_good.numel() > 0 else 0.0

        # D with weak action (< 0.4)
        mask_d_bad = mask_d & (acts < 0.4)
        adv_d_bad = advantages[mask_d_bad]
        avg_adv_d_bad = adv_d_bad.mean().item() if adv_d_bad.numel() > 0 else 0.0

        # C with weak action (< 0.4)
        mask_c_bad = mask_c & (acts < 0.4)
        adv_c_bad = advantages[mask_c_bad]
        avg_adv_c_bad = adv_c_bad.mean().item() if adv_c_bad.numel() > 0 else 0.0

        # D with strong action (> 0.6)
        mask_d_good = mask_d & (acts > 0.6)
        adv_d_good = advantages[mask_d_good]
        avg_adv_d_good = adv_d_good.mean().item() if adv_d_good.numel() > 0 else 0.0

        return avg_adv_c_good, avg_adv_d_bad, avg_adv_c_bad, avg_adv_d_good

    def normalize_advantages_by_category(self, advantages, rollout_obs, eps=1e-8):
        """
        Normalize advantages separately for each category (0=cooperator, 1=defector).

        Args:
            advantages: Tensor of shape [B, N]
            rollout_obs: Tensor of shape [B, N, D], where rollout_obs[..., 0] indicates category
            eps: small constant to avoid divide-by-zero

        Returns:
            normalized_adv: Tensor of shape [B, N], with values normalized per category
        """
        categories = rollout_obs[..., 0]  # shape [B, N]
        norm_adv = torch.zeros_like(advantages)

        for cat in [0, 1]:
            mask = categories == cat
            if mask.sum() > 0:
                group_adv = advantages[mask]
                mean = group_adv.mean()
                std = group_adv.std(unbiased=False)
                norm_adv[mask] = (group_adv - mean) / (std + eps)

        return norm_adv
