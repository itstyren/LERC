from typing import Optional, Tuple

import torch
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.type_aliases import PyTorchObs

from .policy import CnnGRUMultiHeadReputationPolicy


class MPDevCnnGRUMultiHeadReputationPolicy(CnnGRUMultiHeadReputationPolicy):
    """
    MP-only attention policy variant.

    Reputation critic inputs are constructed to match MP's vf observation
    contract: 5 channels (4 base visual channels + 1 action plane).
    """

    def evaluate_unmasked(
        self, obs: PyTorchObs, repu_actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Distribution]:
        # Preserve legacy behavior for non-visual / non-MP paths.
        if obs.ndim != 5:
            return super().evaluate_unmasked(obs, repu_actions)

        B, N = obs.shape[:2]

        # obs: [B, N, 4, H, W*2] -> [B*N, 4, H, W, 2]
        unflattened_obs = obs.reshape(
            -1, *obs.shape[2:-1], obs.shape[-1] // 2, 2
        )

        # Actor path remains unchanged: use flattened visual observations.
        act_features = self.extract_features(
            obs.reshape(-1, *obs.shape[2:]), features_type="pi"
        )
        act_features = act_features.reshape(B, N, -1)

        # Critic input contract for MP reputation vf: [B*N, 5, H, W]
        base_features = unflattened_obs[..., 0]
        h, w = base_features.shape[-2], base_features.shape[-1]
        actions_flat = repu_actions.reshape(-1).to(
            device=base_features.device, dtype=base_features.dtype
        )
        action_plane = actions_flat.view(-1, 1, 1, 1).expand(-1, 1, h, w)
        critic_obs = torch.cat([base_features, action_plane], dim=1)

        repu_mean = self.attention(act_features)
        repu_mean_flat = repu_mean.reshape(B * N, -1)
        distribution = self._get_action_dist_from_latent(repu_mean_flat)

        repu_actions_flat = repu_actions.reshape(B * N, -1)
        if self.action_space.shape == ():
            repu_actions_flat = repu_actions_flat.squeeze(-1)
        elif self.action_space.shape == (1,) and repu_actions_flat.shape[1] != 1:
            repu_actions_flat = repu_actions_flat.unsqueeze(-1)

        log_prob_flat = distribution.log_prob(repu_actions_flat)
        entropy_flat = distribution.entropy()
        log_prob = log_prob_flat.view(B, N)
        entropy = entropy_flat.view(B, N)

        vf_features = self.extract_features(critic_obs, features_type="vf")
        _, latent_vf = self.mlp_extractor(vf_features)
        value_preds = self.value_net(latent_vf).squeeze(-1).reshape(B, N)

        return value_preds, log_prob, entropy, distribution

    def get_value_for_critic_2(
        self,
        repu_obs_for_act: PyTorchObs,
        repu_obs_after_dilemma: PyTorchObs,
        dilemma_policy,
        self_index: int,
        recipient_idx: int,
        repu_baseline_weight: float = 0.5,
        rewards: Optional[torch.Tensor] = None,
        dilemma_value_obs: Optional[PyTorchObs] = None,
    ) -> torch.Tensor:
        """
        MP-only baseline path:
        use dilemma value observations for value prediction, but feed actor-compatible
        channels into dilemma policy action-prob inference.
        """
        with torch.no_grad():
            if dilemma_value_obs is not None:
                dilemma_obs_for_policy = dilemma_value_obs
            else:
                dilemma_obs_for_policy = repu_obs_after_dilemma[:, self_index, :]

            obs_predict_value = dilemma_obs_for_policy.reshape(
                *dilemma_obs_for_policy.shape[:-2], -1
            )

            # dilemma_obs_for_policy[..., 0] is [B, C, H, W], where MP C=5 for vf.
            # Dilemma actor expects C=self.observation_space.shape[0] (MP C=3).
            actor_obs = dilemma_obs_for_policy[..., 0]
            expected_actor_channels = dilemma_policy.observation_space.shape[0]
            if actor_obs.shape[1] >= expected_actor_channels:
                obs_opponent_act = actor_obs[:, :expected_actor_channels, :, :]
            else:
                pad = torch.zeros(
                    actor_obs.shape[0],
                    expected_actor_channels - actor_obs.shape[1],
                    actor_obs.shape[2],
                    actor_obs.shape[3],
                    device=actor_obs.device,
                    dtype=actor_obs.dtype,
                )
                obs_opponent_act = torch.cat([actor_obs, pad], dim=1)

            recipient_act, dilemma_probs = dilemma_policy.get_action_and_prob(
                obs_opponent_act
            )
            n_actions = dilemma_probs.shape[-1]
            all_actions = torch.arange(n_actions, device=recipient_act.device)

            recipient_act_exp = recipient_act.unsqueeze(1)
            mask = all_actions.unsqueeze(0) != recipient_act_exp
            counterfact_act = all_actions.expand(recipient_act.shape[0], n_actions)[
                mask
            ].reshape(recipient_act.shape[0], n_actions - 1)

            dilemma_prob_actual = dilemma_probs.gather(
                1, recipient_act.unsqueeze(1)
            ).squeeze(1)
            dilemma_prob_counter = dilemma_probs.gather(1, counterfact_act)

            selected_dilemma_probs = torch.cat(
                [dilemma_prob_actual.unsqueeze(1), dilemma_prob_counter], dim=1
            )
            selected_recipient_actions = torch.cat(
                [recipient_act.unsqueeze(1), counterfact_act], dim=1
            )

            max_actions = int(selected_recipient_actions.max().item())
            action_scale = max(max_actions, 1)
            selected_recipient_actions = selected_recipient_actions / action_scale

            all_possible_values = []
            for action_idx in range(max_actions + 1):
                temp_obs = dilemma_obs_for_policy.clone()
                for batch_idx, recipient_action in enumerate(selected_recipient_actions):
                    recipient_position = torch.nonzero(
                        dilemma_obs_for_policy[batch_idx][2].any(dim=-1), as_tuple=False
                    )
                    if recipient_position.numel() == 0:
                        continue
                    temp_obs[batch_idx][2][tuple(recipient_position[0])][1] = (
                        recipient_action[action_idx]
                    )
                all_possible_values.append(
                    dilemma_policy.predict_values(
                        temp_obs.reshape(*temp_obs.shape[:-2], -1)
                    ).reshape(-1)
                )

            all_possible_values = torch.stack(all_possible_values, dim=1)
            baseline_value = (selected_dilemma_probs * all_possible_values).sum(dim=1)

            predict_value = dilemma_policy.predict_values(obs=obs_predict_value).reshape(
                -1
            )
            final_value = predict_value - repu_baseline_weight * baseline_value

        final_value = (final_value - final_value.mean()) / (final_value.std() + 1e-8)
        return final_value
