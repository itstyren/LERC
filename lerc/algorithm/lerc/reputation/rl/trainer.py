from lerc.algorithm.core.base_algorithm import baseAlgorithm
from .policy import ReputationPolicy
from typing import Dict, Optional, Type, Union
import numpy as np
import torch
from stable_baselines3.common.type_aliases import GymEnv, Schedule
from typing import Any, Type
from stable_baselines3.common.utils import explained_variance, get_schedule_fn
import warnings
from gymnasium import spaces
from torch.nn import functional as F


class Reputation(baseAlgorithm):
    """
    Proximal Policy Optimization algorithm (PPO) (clip version)

    :param n_epochs: Number of epoch when optimizing the surrogate loss
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param n_steps: The number of steps to run for each environment per update
        (i.e. rollout buffer size is n_steps * n_envs where n_envs is number of environment copies running in parallel)
        NOTE: n_steps * n_envs must be greater than 1 (because of the advantage normalization)
        See https://github.com/pytorch/pytorch/issues/29372
    :param batch_size: Minibatch size
    :param clip_range: Clipping parameter, it can be a function of the current progress remaining (from 1 to 0).
            This is a parameter specific to the OpenAI implementation. If None is passed (default),
            no clipping will be done on the value function.
            IMPORTANT: this clipping depends on the reward scaling.
    :param clip_range_vf: Clipping parameter for the value function,
        it can be a function of the current progress remaining (from 1 to 0).
        This is a parameter specific to the OpenAI implementation. If None is passed (default),
        no clipping will be done on the value function.
        IMPORTANT: this clipping depends on the reward scaling.
    :param normalize_advantage: Whether to normalize or not the advantage
    :param ent_coef: Entropy coefficient for the loss calculation
    :param vf_coef: Value function coefficient for the loss calculation
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    :param target_kl: Limit the KL divergence between updates,
        because the clipping is not enough to prevent large update
        see issue #213 (cf https://github.com/hill-a/stable-baselines/issues/213)
        By default, there is no limit on the kl div.
    """

    policy: ReputationPolicy

    def __init__(
        self,
        all_args,
        logger,
        env: Union[GymEnv, str],
        sub_env: str,
        policy_class: Union[str, Type[ReputationPolicy]],
        policy_kwargs: Optional[Dict[str, Any]] = None,
        learning_rate: Union[float, Schedule] = 1e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        clip_range: Union[float, Schedule] = 0.2,
        clip_range_vf: Union[None, float, Schedule] = None,
        normalize_advantage: bool = True,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        target_kl: Optional[float] = None,
        device: Union[torch.device, str] = "auto",
        _init_setup_model: bool = True,
    ):
        super(Reputation, self).__init__(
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

        self._sanity_check(normalize_advantage, n_steps, batch_size)

        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.clip_range = clip_range
        self.clip_range_vf = clip_range_vf
        self.normalize_advantage = normalize_advantage
        self.target_kl = target_kl

        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.repu_baseline_weight = self.all_args.repu_baseline_weight

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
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

    def train(
        self,
        rollout_buffer,
        dilemma_policy=None,
        self_index=None,
    ) -> Dict[str, float]:
        """
        Update PPO policy using the currently gathered rollout buffer.

        :param rollout_buffer: Rollout buffer for PPO Action (Dilemma action)
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        learning_rate = self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(
            self._current_progress_remaining)  # type: ignore[operator]

        # Update number of epochs
        n_epochs = self._update_n_epochs()

        ent_coef = self.ent_coef

        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(
                self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        train_infos = {}

        continue_training = True
        # train for n_epochs epochs
        for epoch in range(n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in rollout_buffer.get(self.batch_size):
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()
                else:
                    # agent act differently toward each recipient
                    actions = rollout_data.actions.view(-1, 1)

                rollout_obs = self._reshape_obs(rollout_data)

                current_q_value, log_prob, entropy, distribution = (
                    self.policy.evaluate_actions(rollout_obs, actions)
                )
                current_q_value = current_q_value.flatten()

                recipient_idx = rollout_data.recipient_idx.long()  # (B,)
                selected_q_value = (
                    current_q_value.reshape(*rollout_data.actions.shape)
                    .gather(1, recipient_idx)
                    .squeeze(-1)
                )

                selection_actions = (
                    rollout_data.actions.gather(1, recipient_idx)
                    .squeeze(-1)
                    .reshape(-1)
                )

                advantages = current_q_value.detach()

                # Ratio between old and new policy, should be one at the first iteration.
                ratio = torch.exp(log_prob - rollout_data.old_log_prob)

                # Clipped surrogate loss.
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(
                    ratio, 1 - clip_range, 1 + clip_range
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                rewards = rollout_data.rewards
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
                        current_q_value - rollout_data.old_values,
                        -clip_range_vf,
                        clip_range_vf,
                    )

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
                    current_repu_obs = rollout_data.last_repu_observations.reshape(
                        *rollout_data.last_repu_observations.shape[:-2], -1
                    )
                    d_rewards = self.policy.get_value_for_critic(
                        rollout_obs,
                        current_repu_obs,
                        dilemma_policy,
                        self_index,
                        recipient_idx,
                        self.repu_baseline_weight,
                        rewards,
                    ).detach()
                scale = 10
                repu_rewards = d_rewards * torch.tanh((selection_actions - 0.5) * scale)
                values_pred = values_pred.reshape(-1)

                value_loss = F.mse_loss(repu_rewards, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -torch.mean(-log_prob)
                else:
                    entropy_loss = -torch.mean(entropy)

                entropy_losses.append(entropy_loss.item())
                loss = policy_loss + ent_coef * entropy_loss + self.vf_coef * value_loss

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with torch.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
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
                # Optimization step

                self.policy.optimizer.zero_grad()
                loss.backward()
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
            "loss": loss.item(),
        }

    def _sanity_check(self, normalize_advantage, n_steps, batch_size):
        """
        Sanity check to avoid noisy gradient and NaN because of the advantage normalization
        """
        if normalize_advantage:
            assert (
                batch_size > 1
            ), "`batch_size` must be greater than 1. See https://github.com/DLR-RM/stable-baselines3/issues/440"

        if self.env is not None:
            # Check that `n_steps * n_envs > 1` to avoid NaN
            # when doing advantage normalization
            buffer_size = self.env.num_envs * n_steps
            assert buffer_size > 1 or (
                not normalize_advantage
            ), f"`n_steps * n_envs` must be greater than 1. Currently n_steps={self.n_steps} and n_envs={self.env.num_envs}"
            # Check that the rollout buffer size is a multiple of the mini-batch size
            untruncated_batches = buffer_size // batch_size
            if buffer_size % batch_size > 0:
                warnings.warn(
                    f"You have specified a mini-batch size of {batch_size},"
                    f" but because the `RolloutBuffer` is of size `n_steps * n_envs = {buffer_size}`,"
                    f" after every {untruncated_batches} untruncated mini-batches,"
                    f" there will be a truncated mini-batch of size {buffer_size % batch_size}\n"
                    f"We recommend using a `batch_size` that is a factor of `n_steps * n_envs`.\n"
                    f"Info: (n_steps={n_steps} and n_envs={self.env.num_envs})"
                )

    def _reshape_obs(self, rollout_data):
        obs = rollout_data.observations
        if obs.ndim >= 6:
            return obs.reshape(-1, *obs.shape[2:])
        else:
            return obs.reshape(-1, obs.shape[-2] * obs.shape[-1])

    def categorize_and_normalize_repu_rewards(self, roll_obs, repu_rewards):
        """
        Categorize the reputation rewards and normalize them
        """
        # 1. Extract the categorical feature from the last dim of `_last_dilemma_obs`
        categories = roll_obs[..., -1]  # shape: (8, 9, 1)

        # Flatten
        flat_categories = categories.reshape(-1)  # shape: (72,)
        flat_rewards = repu_rewards.reshape(-1)  # shape: (72,)

        # Create masks
        mask_0 = flat_categories == 0
        mask_1 = flat_categories == 1

        # Init output
        normalized_flat = torch.zeros_like(flat_rewards)  # shape: (72,)

        # Normalize per category with safe std
        if mask_0.any():
            r0 = flat_rewards[mask_0]
            if r0.numel() > 1:
                std0 = r0.std(unbiased=False)
            else:
                std0 = 1.0
            normalized_flat[mask_0] = (r0 - r0.mean()) / (std0 + 1e-8)

        if mask_1.any():
            r1 = flat_rewards[mask_1]
            if r1.numel() > 1:
                std1 = r1.std(unbiased=False)
            else:
                std1 = 1.0
            normalized_flat[mask_1] = (r1 - r1.mean()) / (std1 + 1e-8)

        return normalized_flat
