import random
import time
import numpy as np
from .base import BaseCoinRunner
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.utils import obs_as_tensor, safe_mean
import sys
import lerc.utils.tools as utils
import imageio
from tqdm import tqdm
import os


class CoinGameRunner(BaseCoinRunner):
    """
    Runner class for pairwise training

    :param n_steps: The number of steps to run for each environment per update
    """

    def __init__(self, config):
        super(CoinGameRunner, self).__init__(config)
        self.last_best_mean_payoff = -np.inf
        self.last_best_cooperation_level = -np.inf
        self.no_improvement_evals = 0
        self.max_no_improvement_evals = 10
        self.continue_training = True
        self._latest_agent_recipients_idx = None

    def _agent_can_train_reputation(self, agent_idx):
        return (
            agent_idx < len(self.repu_trainers)
            and self.repu_trainers[agent_idx] is not None
            and self.repu_buffers[agent_idx] is not None
        )

    def _agent_needs_reputation_dilemma_value_obs(self, agent_idx):
        return (
            self._agent_can_train_reputation(agent_idx)
            and agent_idx < len(self.agent_norm_types)
            and self.agent_norm_types[agent_idx] == "attention"
        )

    def _neutral_reputation_action(self, target_count, n_rollout_threads):
        if self.action_space["reputation"].__class__ == spaces.Box:
            midpoint = (
                self.action_space["reputation"].low
                + self.action_space["reputation"].high
            ) / 2.0
            midpoint = np.asarray(midpoint, dtype=np.float32).reshape(-1)
            if midpoint.size == 1:
                midpoint = np.repeat(midpoint, target_count)
            elif midpoint.size != target_count:
                midpoint = np.resize(midpoint, target_count)
            return np.tile(midpoint, (n_rollout_threads, 1))
        return np.ones((n_rollout_threads, target_count), dtype=np.int64)

    def _map_global_repu_recipients_to_local(self, recipient_indices):
        """Map global recipient indices to local paired target slots."""
        recipient_indices = np.asarray(recipient_indices, dtype=np.int64)

        if recipient_indices.ndim == 1:
            agent_indices = np.arange(recipient_indices.shape[0], dtype=np.int64)
        else:
            agent_indices = np.arange(recipient_indices.shape[1], dtype=np.int64)[
                np.newaxis, :
            ]

        return np.where(recipient_indices == agent_indices, 0, 1).astype(np.int64)

    def _get_env_recipients_for_training(self):
        recipients = self._latest_agent_recipients_idx
        if recipients is None:
            return None

        recipients = np.asarray(recipients, dtype=np.int64)
        if recipients.ndim == 3 and recipients.shape[-1] == 1:
            recipients = np.squeeze(recipients, axis=-1)

        if recipients.ndim == 2 and recipients.shape[1] == self.num_agents:
            return recipients[0].astype(np.int64).tolist()
        if recipients.ndim == 1 and recipients.shape[0] == self.num_agents:
            return recipients.astype(np.int64).tolist()
        return None

    def _get_static_recipients_for_training(self):
        recipients = []
        for agent_idx in range(self.num_agents):
            if agent_idx % 2 == 0:
                recipients.append((agent_idx + 1) % self.num_agents)
            else:
                recipients.append(agent_idx - 1)
        return recipients

    def get_collective_dilemma_rewards(self, rewards, dilemma_infos=None):
        """Build per-agent collective rewards from the mean step reward."""
        reward_array = np.asarray(rewards, dtype=np.float32)
        if reward_array.ndim == 1:
            reward_array = reward_array.reshape(1, -1)

        collective_rewards = reward_array.mean(axis=1)
        if dilemma_infos is None:
            return np.repeat(collective_rewards[:, np.newaxis], self.num_agents, axis=1)

        if isinstance(dilemma_infos, dict):
            info_iter = [dilemma_infos]
        else:
            info_iter = list(dilemma_infos)

        for env_idx, step_info in enumerate(info_iter[: reward_array.shape[0]]):
            if not isinstance(step_info, dict):
                continue
            pairwise_rewards = step_info.get("pairwise_rewards")
            if pairwise_rewards is None:
                continue
            pairwise_rewards = np.asarray(pairwise_rewards, dtype=np.float32)
            if pairwise_rewards.ndim != 2:
                continue
            full_agent_rewards = pairwise_rewards.sum(axis=1)
            collective_rewards[env_idx] = float(full_agent_rewards.mean())

        return np.repeat(collective_rewards[:, np.newaxis], self.num_agents, axis=1)

    def get_dilemma_step_rewards(self, rewards, dilemma_infos=None):
        reward_array = np.asarray(rewards, dtype=np.float32)
        if reward_array.ndim == 1:
            reward_array = reward_array.reshape(1, -1)
        return reward_array.copy()

    def _save_episode_checkpoints_if_needed(
        self, previous_completed_episodes: int, current_completed_episodes: int
    ) -> None:
        interval = int(getattr(self.all_args, "checkpoint_interval_episodes", 0))
        if interval <= 0 or current_completed_episodes <= previous_completed_episodes:
            return

        prev_bucket = previous_completed_episodes // interval
        curr_bucket = current_completed_episodes // interval
        if curr_bucket <= prev_bucket:
            return

        for bucket in range(prev_bucket + 1, curr_bucket + 1):
            self.save_model(checkpoint_episode=bucket * interval, save_latest=False)

    def _normalize_video_frames(self, frames):
        """
        Ensure all frames share one (H, W) so ffmpeg writer accepts them.
        Frames are padded (not resized) to preserve native render scale.
        """
        if not frames:
            return frames

        max_h = max(frame.shape[0] for frame in frames)
        max_w = max(frame.shape[1] for frame in frames)
        # libx264 with yuv420p requires even frame dimensions.
        if max_h % 2 != 0:
            max_h += 1
        if max_w % 2 != 0:
            max_w += 1
        if all(frame.shape[0] == max_h and frame.shape[1] == max_w for frame in frames):
            return frames

        normalized = []
        for frame in frames:
            h, w = frame.shape[:2]
            if h == max_h and w == max_w:
                normalized.append(frame)
                continue

            if frame.ndim == 3:
                canvas = np.zeros((max_h, max_w, frame.shape[2]), dtype=frame.dtype)
                canvas[:, :, : min(3, frame.shape[2])] = 30
                canvas[:h, :w, :] = frame
            else:
                canvas = np.zeros((max_h, max_w), dtype=frame.dtype)
                canvas[:h, :w] = frame
            normalized.append(canvas)

        return normalized

    def run(self):
        """
        Run the training and evaluation loop
        """
        self._warmup()

        iteration_episode = 0
        roullout_count = 0

        while self.num_timesteps < self._total_timesteps:
            previous_completed_episodes = self.num_timesteps // self.episode_length
            continue_training = self.collect_rollouts(self.envs, self.n_steps)
            current_completed_episodes = self.num_timesteps // self.episode_length
            self._save_episode_checkpoints_if_needed(
                previous_completed_episodes, current_completed_episodes
            )

            if not continue_training:
                break

            iteration_episode += self.n_rollout_threads
            roullout_count += 1
            progress_remaining = self._update_current_progress_remaining(
                self.num_timesteps, self._total_timesteps
            )
            if roullout_count % self._log_interval == 0:
                assert self.ep_info_buffer is not None
                self._dump_logs(iteration_episode)

            if (
                roullout_count % self._save_interval == 0
                or iteration_episode == self._total_episodes - 1
            ):
                self.save_model()

            if (
                self.use_render
                and self.eval_env is not None
                and roullout_count % self._render_interval == 0
            ):
                self.render(iteration_episode)

            self.train_agent_policy(progress_remaining)

    def _warmup(self):
        """
        Warmup the environment
        """
        if self._last_dilemma_obs is None:
            assert self.envs is not None, "Environment is not initialized"
            initial_obs = self.envs.reset()
            dilemma_obs = self.process_obs_to_specific_usage(initial_obs, "dilemma_obs")
            repu_obs = self.process_obs_to_specific_usage(initial_obs, "repu_obs")
            self._last_dilemma_obs = dilemma_obs.copy()
            self._last_last_repu_obs = repu_obs.copy()

            self.train_freq = self.dilemma_train_freq_schedule(1.0)

            self._last_episode_starts = np.ones((self.envs.num_envs,), dtype=bool)

        self._total_episodes = int(self._total_timesteps) // self.episode_length

        self._internal_timesteps = 0

    def collect_rollouts(self, env: VecEnv, n_rollout_steps: int) -> bool:
        """
        Collect experiences using the current policy and fill a ``RolloutBuffer``.

        :param env: The training environment
        :param n_rollout_steps: The number of rollout steps per update

        :return: True if function returned with at least `n_rollout_steps`
            collected, False if callback terminated rollout prematurely.
        """
        assert (
            self._last_dilemma_obs is not None
        ), "No previous observation was provided"
        # Switch to eval mode (this affects batch norm / dropout)

        n_steps = 0
        if self._episode_rewards_accum is None:
            self._episode_rewards_accum = np.zeros(
                (env.num_envs, self.num_agents), dtype=np.float32
            )
        # set training mode to False
        # set the buffer to reset
        for agent_idx in range(self.num_agents):
            self.dilemma_trainers[agent_idx].policy.set_training_mode(False)
            self.dilemma_buffers[agent_idx].reset()
            if self._agent_can_train_reputation(agent_idx):
                self.repu_trainers[agent_idx].policy.set_training_mode(False)
                self.repu_buffers[agent_idx].reset()

        batch_indices = np.arange(self.n_rollout_threads)
        _repu_recipients_idx = np.zeros(
            (self.n_rollout_threads, self.num_agents), dtype=np.int64
        )
        while n_steps < n_rollout_steps:
            dilemma_actions, dilemma_values, dilemma_log_probs = self.get_action(
                action_type="dilemma"
            )
            updated_obs, rewards, _, truncations, dilemma_infos = env.step(
                dilemma_actions, action_type="dilemma"
            )

            _dilemma_recipients_idx = np.asarray(
                [info["agent_recipients_idx"] for info in dilemma_infos], dtype=np.int64
            )
            self._latest_agent_recipients_idx = _dilemma_recipients_idx.copy()
            _repu_recipients_idx = self._map_global_repu_recipients_to_local(
                _dilemma_recipients_idx
            )
            agent_recipients_dilemma_actions = self.get_primary_recipient_actions(
                dilemma_actions, _dilemma_recipients_idx
            )
            dilemma_values = self.get_dilemma_value(
                dilemma_actions, agent_recipients_dilemma_actions
            )
            dilemma_rewards = self.get_dilemma_step_rewards(rewards, dilemma_infos)
            self._episode_rewards_accum += dilemma_rewards
            collective_rewards = self.get_collective_dilemma_rewards(
                dilemma_rewards, dilemma_infos
            )
            collective_values = self.get_collective_dilemma_value()

            # use obs after dilemma action to evaluate reputation
            repu_obs = self.process_obs_to_specific_usage(updated_obs, "repu_obs")

            # Rewards are already filtered by topology in the env

            # get reputation obs after dilemma action
            self._last_repu_obs = repu_obs.copy()

            # Get the reputation action
            repu_actions, repu_values, repu_log_probs = self.get_action(
                action_type="reputation"
            )
            repu_values = self.get_repu_value(repu_actions)

            if self.action_space["reputation"].__class__ == spaces.Box:
                clipped_repu_actions = np.clip(
                    repu_actions,
                    self.action_space["reputation"].low,
                    self.action_space["reputation"].high,
                )
            else:
                clipped_repu_actions = repu_actions
            next_dilemma_obs, _, _, _, repu_infos = env.step(
                clipped_repu_actions, action_type="reputaiton"
            )
            if self._lr2_reputation_scores is not None:
                alpha = getattr(self.all_args, "lr2_repu_alpha", 0.5)
                coef = getattr(self.all_args, "lr2_repu_reward_coef", 0.5)
                # Build dense assessment matrix (n_envs, num_agents, num_agents)
                # from paired local actions, then compute mean assessment received.
                n_e, n_a = self._lr2_reputation_scores.shape
                dense = np.zeros((n_e, n_a, n_a), dtype=np.float32)
                for a_idx in range(n_a):
                    dense[:, a_idx, a_idx] = clipped_repu_actions[:, a_idx, 0]
                    opp_idx = _dilemma_recipients_idx[:, a_idx]
                    for e_idx in range(n_e):
                        dense[e_idx, a_idx, opp_idx[e_idx]] = (
                            clipped_repu_actions[e_idx, a_idx, 1]
                        )
                # Mean assessment received by each agent (average over assessors)
                mean_assessments = np.nanmean(dense, axis=1)  # (n_envs, num_agents)
                self._lr2_reputation_scores = (
                    alpha * self._lr2_reputation_scores
                    + (1 - alpha) * mean_assessments
                )
                repu_bonus = self._lr2_reputation_scores  # (n_envs, num_agents)
                if rewards.ndim == 3:
                    repu_bonus = repu_bonus[:, :, np.newaxis]
                rewards = rewards + coef * repu_bonus
                # Augment dilemma rewards for dilemma training buffer
                if dilemma_rewards.ndim == 3:
                    dilemma_rewards = dilemma_rewards + coef * repu_bonus
                else:
                    dilemma_rewards = dilemma_rewards + coef * self._lr2_reputation_scores

            repu_rewards = rewards.copy()
            self.num_timesteps += env.num_envs
            combined_infos = np.array(
                [{**d1, **d2} for d1, d2 in zip(dilemma_infos, repu_infos)],
                dtype=object,
            )
            for env_idx, step_info in enumerate(combined_infos):
                if not isinstance(step_info, dict):
                    continue
                step_info["raw_step_rewards"] = np.asarray(
                    rewards[env_idx], dtype=np.float32
                )
                step_info["step_rewards"] = np.asarray(
                    dilemma_rewards[env_idx], dtype=np.float32
                )

            self._update_info_buffer(combined_infos)

            # if the episode is done, the env will be reset in this if statement
            if repu_infos[0]["epsidoe_end"]:
                if self._lr2_reputation_scores is not None:
                    self._lr2_reputation_scores[:] = 0.0
                for env_idx in range(env.num_envs):
                    self._ep_reward_buffer.append(
                        float(self._episode_rewards_accum[env_idx].mean())
                    )
                self._episode_rewards_accum[:] = 0.0
                # get the terminal observation after last reputation action
                dilemma_terminal_obs = self.process_obs_to_specific_usage(
                    next_dilemma_obs, "dilemma_obs"
                )
                dilemma_terminal_actions, _, _ = self.get_action(
                    action_type="dilemma", obs=dilemma_terminal_obs
                )
                # env reset here
                new_episide_obs, _, _, truncations, terminal_infos = env.step(
                    dilemma_terminal_actions, action_type="dilemma"
                )
                terminal_recipients_idx = np.asarray(
                    [info["agent_recipients_idx"] for info in terminal_infos],
                    dtype=np.int64,
                )
                self._latest_agent_recipients_idx = terminal_recipients_idx.copy()
                agent_recipients_dilemma_actions = self.get_primary_recipient_actions(
                    dilemma_terminal_actions, terminal_recipients_idx
                )

                # get terminal observation after last dilemma action
                terminal_obs = np.array(
                    [info["terminal_observation"] for info in terminal_infos]
                )
     
                dilemma_terminal_values = self.get_dilemma_value(
                    dilemma_terminal_actions,
                    agent_recipients_dilemma_actions,
                    dilemma_obs=dilemma_terminal_obs,
                )
                dilemma_terminal_collective_values = self.get_collective_dilemma_value(
                    dilemma_obs=dilemma_terminal_obs
                )

                dilemma_rewards += self.gamma * dilemma_terminal_values
                collective_rewards += self.gamma * dilemma_terminal_collective_values

            for agent_idx in range(self.num_agents):
                recipient_idx = _repu_recipients_idx[:, agent_idx]
                if self._agent_can_train_reputation(agent_idx):
                    self.repu_buffers[agent_idx].add(
                        self._last_repu_obs[:, agent_idx],
                        repu_actions[:, agent_idx],
                        repu_rewards[:, agent_idx],
                        self._last_episode_starts,
                        repu_values[:, agent_idx][batch_indices, recipient_idx],
                        repu_log_probs[:, agent_idx],
                        recipients_index=recipient_idx,
                        last_repu_observations=self._last_repu_obs[:, agent_idx],
                        last_dilemma_value_observations=self._last_dilemma_value_obs[
                            :, agent_idx
                        ] if self._agent_needs_reputation_dilemma_value_obs(agent_idx) else [],
                    )
            for agent_idx in range(self.num_agents):
                self.dilemma_buffers[agent_idx].add(
                    self._last_dilemma_obs[:, agent_idx],
                    dilemma_actions[:, agent_idx],
                    dilemma_rewards[:, agent_idx],
                    self._last_episode_starts,
                    dilemma_values[:, agent_idx],
                    dilemma_log_probs[:, agent_idx],
                    recipient_action=agent_recipients_dilemma_actions[:, agent_idx],
                    last_repu_observations=self._last_repu_obs[:, agent_idx],
                    collective_reward=collective_rewards[:, agent_idx],
                    collective_value=collective_values[:, agent_idx],
                )

            self._last_repu_actions = repu_actions.copy()
            self._last_repu_values = repu_values.copy()
            self._last_repu_rewards = repu_rewards.copy()
            self._last_repu_log_probs = repu_log_probs.copy()
            self._last_last_episode_starts = self._last_episode_starts.copy()
            self._last_last_repu_obs = self._last_repu_obs.copy()

            if not repu_infos[0]["epsidoe_end"]:
                dilemma_obs = self.process_obs_to_specific_usage(
                    next_dilemma_obs, "dilemma_obs"
                )
            else:
                dilemma_obs = self.process_obs_to_specific_usage(
                    new_episide_obs, "dilemma_obs"
                )

            self._last_dilemma_obs = dilemma_obs.copy()
            self._last_episode_starts = truncations
            n_steps += 1
            self._internal_timesteps += 1

        with torch.no_grad():
            # compute the last value for the last timestep

            last_dilemma_actions, _, _ = self.get_action(action_type="dilemma")
            _, _, _, _, last_dilemma_infos = env.step(
                last_dilemma_actions, action_type="dilemma", move_step=False
            )
            last_dilemma_recipients_idx = np.asarray(
                [info["agent_recipients_idx"] for info in last_dilemma_infos],
                dtype=np.int64,
            )
            self._latest_agent_recipients_idx = last_dilemma_recipients_idx.copy()
            last_agent_recipients_dilemma_actions = (
                self.get_primary_recipient_actions(
                    last_dilemma_actions, last_dilemma_recipients_idx
                )
            )
            last_dilemma_values = self.get_dilemma_value(
                last_dilemma_actions, last_agent_recipients_dilemma_actions
            )

        last_dilemma_values = np.array(last_dilemma_values)
        last_collective_values = self.get_collective_dilemma_value()
        # compute the return and advantage for dilemma and reputation
        for agent_idx in range(self.num_agents):
            if self.dilemma_value_flag == "td0":
                self.dilemma_buffers[agent_idx].compute_td0_returns_coin_game(
                    last_dilemma_values[:, agent_idx],
                    dones=truncations,
                    collective_last_values=last_collective_values[:, agent_idx],
                )
            else:
                self.dilemma_buffers[agent_idx].compute_returns_and_advantage_coin_game(
                    last_dilemma_values[:, agent_idx],
                    dones=truncations,
                    collective_last_values=last_collective_values[:, agent_idx],
                )

        return True

    def process_obs_to_specific_usage(self, obs, usage_type, mode="train"):
        """
        Process the observation to get the reputation usage
        """
        n_rollout_threads = (
            self.n_rollout_threads if mode == "train" else self.n_eval_rollout_threads
        )
        obs_set = np.empty((n_rollout_threads, self.num_agents), dtype=object)

        for rollout_idx in range(n_rollout_threads):
            for agent_idx in range(self.num_agents):
                obs_set[rollout_idx, agent_idx] = np.array(
                    obs[rollout_idx, agent_idx][usage_type], dtype=np.float64
                )

        return np.array(obs_set.tolist(), dtype=np.float64)

    def get_action(self, action_type="dilemma", obs=None, mode="train"):
        """
        Get one step action for all agents
        """
        action_set, value_set, log_probs_set = [], [], []
        action_dim = 1 if action_type == "dilemma" else -1
        value_dim = -1
        trainer = (
            self.dilemma_trainers if action_type == "dilemma" else self.repu_trainers
        )
        _last_obs = (
            obs
            if obs is not None
            else (
                self._last_dilemma_obs
                if action_type == "dilemma"
                else self._last_repu_obs
            )
        )
        n_rollout_threads = (
            self.n_rollout_threads if mode == "train" else self.n_eval_rollout_threads
        )

        for agent_idx in range(self.num_agents):
            with torch.no_grad():
                agent_obs = _last_obs[:, agent_idx]

                if action_type == "reputation" and trainer[agent_idx] is None:
                    target_count = agent_obs.shape[1] if agent_obs.ndim > 1 else 1
                    neutral_action = self._neutral_reputation_action(
                        target_count, n_rollout_threads
                    )
                    action_set.append(neutral_action.tolist())
                    value_set.append(np.zeros_like(neutral_action, dtype=np.float32).tolist())
                    log_probs_set.append(
                        np.zeros_like(neutral_action, dtype=np.float32).tolist()
                    )
                    continue

                if action_type == "reputation":
                    agent_norm_pattern = self.norm_pattern
                    if hasattr(self, "agent_norm_types") and agent_idx < len(self.agent_norm_types):
                        configured_norm = self.agent_norm_types[agent_idx]
                        if configured_norm is not None:
                            agent_norm_pattern = configured_norm

                    if agent_norm_pattern == "RL":
                        obs_shape = agent_obs.shape[2:]
                        obs_shape = (
                            obs_shape[0],
                            obs_shape[1],
                            obs_shape[2] * obs_shape[3],
                        )

                        obs_tensor = obs_as_tensor(
                            agent_obs.reshape(-1, *obs_shape), self.device
                        )
                    elif agent_norm_pattern == "attention":
                        obs_shape = agent_obs.shape[2:]
                        obs_shape = (
                            obs_shape[0],
                            obs_shape[1],
                            obs_shape[2] * obs_shape[3],
                        )
                        obs_tensor=obs_as_tensor(agent_obs.reshape(*agent_obs.shape[:-2], -1), self.device)

                    else:
                        obs_shape = agent_obs.shape[2:]
                        obs_shape = (
                            obs_shape[0],
                            obs_shape[1],
                            obs_shape[2] * obs_shape[3],
                        )
                        obs_tensor = obs_as_tensor(
                            agent_obs.reshape(1, 2, *obs_shape), self.device
                        )
                else:
                    obs_tensor = obs_as_tensor(agent_obs, self.device)
                


                actions, values, log_probs = trainer[agent_idx].policy.forward(
                    obs_tensor
                )


                if (
                    action_type == "reputation"
                    and self.action_space["reputation"].__class__ == spaces.Box
                ):
                    actions = actions.squeeze(1)
            actions = utils.t2n(actions, n_rollout_threads, action_dim)
            log_probs = utils.t2n(log_probs, n_rollout_threads, action_dim)
            if action_type == "reputation":
                values = np.zeros_like(actions, dtype=np.float32)
            elif action_type == "dilemma":
                if torch.is_tensor(values) and values.numel() == 0:
                    values = torch.zeros(
                        n_rollout_threads,
                        dtype=torch.float32,
                        device=self.device,
                    )
                elif not torch.is_tensor(values) and len(values) == 0:
                    values = np.zeros(n_rollout_threads, dtype=np.float32)
                elif self._agent_uses_plain_dilemma_value(agent_idx):
                    values = values.squeeze(1)

            if torch.is_tensor(values):
                if values.ndim == 0:
                    values = values.reshape(1)
                values = utils.t2n(values, n_rollout_threads)
            else:
                values = (
                    utils.t2n(values, n_rollout_threads)
                    if len(values) > 1
                    else np.array(values)
                )

            # not need to clip dilemma action
            if action_type == "dilemma":
                action_set.append(actions.astype(int).tolist())
            else:
                action_set.append(actions.tolist())

            value_set.append(values.astype(float).tolist())
            log_probs_set.append(log_probs.astype(float).tolist())
        return (
            np.stack(action_set, axis=1),
            np.stack(value_set, axis=1),
            np.stack(log_probs_set, axis=1),
        )

    def get_dilemma_value(
        self,
        dilemma_actions,
        recipients_dilemma_actions,
        dilemma_obs=None,
    ):
        """
        Get the value of the dilemma action
        """
        dilemma_obs = self._last_dilemma_obs if dilemma_obs is None else dilemma_obs
        normalized_agent_actions = dilemma_actions / self.max_dilemma_action_value
        normalized_recipients_actions = (
            recipients_dilemma_actions / self.max_dilemma_action_value
        )

        dilemma_obs_expand = np.repeat(dilemma_obs[..., np.newaxis], 2, axis=-1)

        num_obs_agents = dilemma_obs.shape[2] // 2  # number of agents from channel count
        for bath_indx in range(dilemma_obs.shape[0]):
            for agent_index in range(dilemma_obs.shape[1]):
                # Self action at channel 0
                agent_position = np.argwhere(
                    dilemma_obs[bath_indx, agent_index][0] != 0
                )
                if len(agent_position) > 0:
                    dilemma_obs_expand[bath_indx, agent_index][0][tuple(agent_position[0])][
                        1
                    ] = normalized_agent_actions[bath_indx, agent_index]
                # All opponents' actions at channels 2, 4, 6, ...
                for opp_k in range(1, num_obs_agents):
                    opp_channel = opp_k * 2
                    opp_position = np.argwhere(
                        dilemma_obs[bath_indx, agent_index][opp_channel] != 0
                    )
                    if len(opp_position) > 0:
                        if normalized_recipients_actions.ndim > 2:
                            opp_action = normalized_recipients_actions[bath_indx, agent_index, opp_k - 1]
                        else:
                            opp_action = normalized_recipients_actions[bath_indx, agent_index]
                        dilemma_obs_expand[bath_indx, agent_index][opp_channel][
                            tuple(opp_position[0])
                        ][1] = opp_action

        self._last_dilemma_value_obs = dilemma_obs_expand

        value_set = []

        original_shape = dilemma_obs_expand[:, 0].shape
        new_shape = original_shape[:-2] + (original_shape[-2] * original_shape[-1],)

        for agent_idx in range(self.num_agents):
            with torch.no_grad():
                if not self._agent_uses_plain_dilemma_value(agent_idx):
                    agent_obs = dilemma_obs_expand[:, agent_idx]
                    critic_obs_tensor = self.dilemma_trainers[
                        agent_idx
                    ].policy.obs_to_tensor(
                        agent_obs.reshape(new_shape),
                        observation_type="value_pred",
                    )[
                        0
                    ]
                else:
                    agent_obs = dilemma_obs[:, agent_idx]
                    critic_obs_tensor = self.dilemma_trainers[agent_idx].policy.obs_to_tensor(
                        agent_obs, observation_type="value_pred"
                    )[0]
                values = self.dilemma_trainers[agent_idx].policy.predict_values(
                    critic_obs_tensor
                )
            values = values.squeeze(1)
            values = utils.t2n(values, self.n_rollout_threads)
            value_set.append(values)
        return np.stack(value_set, axis=1)

    def get_collective_dilemma_value(self, dilemma_obs=None):
        dilemma_obs = self._last_dilemma_obs if dilemma_obs is None else dilemma_obs
        del dilemma_obs
        return np.zeros((self.n_rollout_threads, self.num_agents), dtype=np.float32)

    def get_repu_value(
        self,
        repu_actions,
        repu_obs=None,
    ):
        """
        Get the value of the reputation action
        """
        repu_obs = (
            self._last_repu_obs if repu_obs is None else repu_obs
        )  # [batch,agent,obs_dim], e.g. (8, 16, 16, 1, 3)
        extended_obs = np.pad(
            repu_obs,
            pad_width=[(0, 0)] * 6 + [(0, 1)],
            mode="constant",
            constant_values=0,
        )
        # Encode reputation action at the observed agent's grid position
        # This couples WHERE the agent is with the reputation action value
        for bath_indx in range(repu_obs.shape[0]):
            for agent_index in range(repu_obs.shape[1]):
                for obs_agent_idx in range(repu_obs.shape[2]):
                    agent_position = np.argwhere(
                        repu_obs[bath_indx, agent_index, obs_agent_idx, 0, :, :, 0] != 0
                    )
                    if len(agent_position) > 0:
                        extended_obs[bath_indx, agent_index, obs_agent_idx, 0][
                            tuple(agent_position[0])
                        ][-1] = repu_actions[bath_indx, agent_index][obs_agent_idx]

        value_set = []

        with torch.no_grad():
            for agent_idx in range(self.num_agents):
                if self.repu_trainers[agent_idx] is None:
                    zero_values = np.zeros(
                        (self.n_rollout_threads, repu_actions.shape[2]), dtype=np.float32
                    )
                    value_set.append(zero_values)
                    continue

                agent_norm_type = self.agent_norm_types[agent_idx] if hasattr(self, "agent_norm_types") else None
                if agent_norm_type == "RL":
                    critic_obs = repu_obs[:, agent_idx, :, :]
                    obs_shape = (
                        *critic_obs.shape[-4:-2],
                        critic_obs.shape[-2] * critic_obs.shape[-1],
                    )
                    critic_obs = critic_obs.reshape(-1, *obs_shape)
                    critic_obs_tensor = self.repu_trainers[agent_idx].policy.obs_to_tensor(
                        critic_obs, observation_type="value_pred"
                    )[0]
                else:
                    # Select the interaction dimension properly
                    # (batch, agent, input_dim)
                    critic_obs = extended_obs[:, agent_idx, :, :]
                    obs_shape = (
                        *critic_obs.shape[-4:-2],
                        critic_obs.shape[-2] * critic_obs.shape[-1],
                    )

                    # (batch*agent, input_dim)
                    critic_obs = critic_obs.reshape(-1, *obs_shape)
                    critic_obs_tensor = self.repu_trainers[agent_idx].policy.obs_to_tensor(
                        critic_obs, observation_type="value_pred"
                    )[0]

                values = self.repu_trainers[agent_idx].policy.predict_values(
                    critic_obs_tensor
                )
                values = utils.t2n(values, self.n_rollout_threads, -1)

                value_set.append(values)

        return np.stack(value_set, axis=1)

    def get_other_agents_actions(self, dilemma_actions):
        """
        Get the individual actions of other agents for each agent.

        Input:
            dilemma_actions: (batch_size, num_agents, 1)
        Output:
            other_actions: (batch_size, num_agents, num_agents-1)
        """
        batch_size, num_agents, _ = dilemma_actions.shape

        # Remove last dimension
        # (batch_size, num_agents)
        dilemma_actions = np.squeeze(dilemma_actions, axis=-1)

        other_actions = []

        for agent_idx in range(num_agents):
            mask = np.arange(num_agents) != agent_idx
            # Select other agents' actions (without aggregation)
            # (batch_size, num_agents-1)
            other_agent_actions = dilemma_actions[:, mask]
            other_actions.append(other_agent_actions)

        # Stack along agent dimension
        # (batch_size, num_agents, num_agents-1)
        other_actions = np.stack(other_actions, axis=1)

        return other_actions

    def get_primary_recipient_actions(self, dilemma_actions, recipient_indices):
        """
        Get the primary recipient action for each agent.

        Input:
            dilemma_actions: (batch_size, num_agents, 1)
            recipient_indices: (batch_size, num_agents)
        Output:
            primary_actions: (batch_size, num_agents, 1)
        """
        dilemma_actions = np.squeeze(dilemma_actions, axis=-1)
        recipient_indices = np.asarray(recipient_indices, dtype=np.int64)

        if recipient_indices.ndim == 3 and recipient_indices.shape[-1] == 1:
            recipient_indices = np.squeeze(recipient_indices, axis=-1)

        primary_actions = np.take_along_axis(
            dilemma_actions, recipient_indices, axis=1
        )
        return primary_actions[..., np.newaxis]

    def train_agent_policy(self, progress_remaining):
        """
        Train either the reputation or dilemma trainers
        """
        self.train_freq = self.dilemma_train_freq_schedule(progress_remaining)
        can_train_reputation = any(
            self._agent_can_train_reputation(agent_idx)
            for agent_idx in range(self.num_agents)
        )

        if random.random() < self.train_freq:
            agent_recipients = self._get_env_recipients_for_training()
            if agent_recipients is None:
                agent_recipients = self._get_static_recipients_for_training()

            for agent_idx in range(self.num_agents):
                self.dilemma_trainers[agent_idx]._current_progress_remaining = (
                    progress_remaining
                )
                recipient_idx = agent_recipients[agent_idx]
                norm_pattern = (
                    self.repu_trainers[agent_idx].policy
                    if self._agent_can_train_reputation(agent_idx)
                    else self.norm_pattern
                )
                dilemma_train_info = self.dilemma_trainers[agent_idx].train(
                    self.dilemma_buffers[agent_idx],
                    norm_pattern=norm_pattern,
                    self_index=agent_idx,
                    recipient_index=recipient_idx,
                )
                
                self.dilemma_train_info_buffer.append(dilemma_train_info)
        elif can_train_reputation:
            for agent_idx in range(self.num_agents):
                if not self._agent_can_train_reputation(agent_idx):
                    continue
                self.repu_trainers[agent_idx]._current_progress_remaining = (
                    progress_remaining
                )
                repu_train_info = self.repu_trainers[agent_idx].train(
                    self.repu_buffers[agent_idx],
                    dilemma_policy=self.dilemma_trainers[agent_idx].policy,
                    self_index=agent_idx,
                )
                self.repu_train_info_buffer.append(repu_train_info)

    def _dump_logs(self, iteration_episode):
        """
        Dump logs
        """
        assert self.ep_info_buffer is not None

        logger_info = {}

        time_elapsed = max(
            (time.time_ns() - self.start_time) / 1e9, sys.float_info.epsilon
        )
        fps = int((self.num_timesteps - self._num_timesteps_at_start) / time_elapsed)

        logger_info["time/fps"] = fps
        logger_info["time/time_elapsed"] = time_elapsed
        logger_info["time/total_timesteps"] = self.num_timesteps
        logger_info["time/episode"] = iteration_episode
        logger_info["time/dilemma_train_freq"] = self.train_freq

        print(
            "\n Dillemma_T({})S({}) Exp {} Substrate {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.".format(
                self.all_args.dilemma_T,
                self.all_args.dilemma_S,
                self.exp_name,
                self.substrate_name,
                iteration_episode,
                self._total_episodes,
                self.num_timesteps,
                self._total_timesteps,
                fps,
            )
        )
        logger_info["results/coin_taken_by_others_episode"] = np.sum(
            [ep_info["coin_taken_by_others"] for ep_info in self.ep_info_buffer]
        )
        logger_info["results/coins_collected_episode"] = np.sum(
            [ep_info["total_coins_collected"] for ep_info in self.ep_info_buffer]
        )
        logger_info["results/own_coin_collected_episode"] = np.sum(
            [ep_info["own_coin_collected"] for ep_info in self.ep_info_buffer]
        )
        for i in range(self.num_agents):
            logger_info[f'results/agent_{i+1}_own_coin_collected_episode'] = np.sum(
                [ep_info["own_coin_collected"][i] for ep_info in self.ep_info_buffer]
            )
            logger_info[f'results/agent_{i+1}_coins_collected_episode'] = np.sum(
                [ep_info["total_coins_collected"][i] for ep_info in self.ep_info_buffer]
            )
            logger_info[f"results/agent_{i+1}_take_other_coins_episode"] = np.sum(
                [ep_info["coin_taken_by_others"][i] for ep_info in self.ep_info_buffer]
            )
            logger_info[f"results/agent_{i+1}_own_coin_proportion_episode"] = safe_mean(
                [
                    ep_info["own_coin_collected"][i] / ep_info["total_coins_collected"][i]
                    for ep_info in self.ep_info_buffer
                    if ep_info["total_coins_collected"][i] > 0
                ]
            )
            logger_info[f"results/agent_{i+1}_episode_rewards"] = safe_mean(
                [ep_info["step_rewards"][i] for ep_info in self.ep_info_buffer]
            ) * self.episode_length


        logger_info["results/own_coin_proportion"] = safe_mean(
            [
                sum(ep_info["own_coin_collected"])
                / sum(ep_info["total_coins_collected"])
                for ep_info in self.ep_info_buffer
                if sum(ep_info["total_coins_collected"]) > 0
            ]
        )

        logger_info["results/episode_rewards"] = safe_mean(self._ep_reward_buffer) if self._ep_reward_buffer else 0.0

        logger_info["reputation/average_reputation"] = safe_mean(
            [ep_info["average_reputation"] for ep_info in self.ep_info_buffer]
        )
        logger_info["reputation/own_coin_collected_repu"] = safe_mean(
            [ep_info["own_coin_collected_repu"] for ep_info in self.ep_info_buffer]
        )
        logger_info["reputation/collected_other_coin_repu"] = safe_mean(
            [ep_info["collected_other_coin_repu"] for ep_info in self.ep_info_buffer]
        )

        # skip first round has no training info
        logger_info["dilemma_train/learning_rate"] = safe_mean(
            [ep_info["learning_rate"] for ep_info in self.dilemma_train_info_buffer]
        )
        logger_info["dilemma_train/entropy_loss"] = safe_mean(
            [ep_info["entropy_loss"] for ep_info in self.dilemma_train_info_buffer]
        )
        logger_info["dilemma_train/explained_variance"] = safe_mean(
            [
                ep_info["explained_variance"]
                for ep_info in self.dilemma_train_info_buffer
            ]
        )
        logger_info["dilemma_train/loss"] = safe_mean(
            [ep_info["loss"] for ep_info in self.dilemma_train_info_buffer]
        )
        logger_info["dilemma_train/policy_loss"] = safe_mean(
            [
                ep_info["policy_gradient_loss"]
                for ep_info in self.dilemma_train_info_buffer
            ]
        )
        logger_info["dilemma_train/value_loss"] = safe_mean(
            [ep_info["value_loss"] for ep_info in self.dilemma_train_info_buffer]
        )
        logger_info["dilemma_train/n_updates"] = safe_mean(
            [ep_info["n_updates"] for ep_info in self.dilemma_train_info_buffer]
        )
        logger_info["dilemma_train/entropy_coef"] = safe_mean(
            [ep_info["entropy_coef"] for ep_info in self.dilemma_train_info_buffer]
        )

        # reputation training info
        logger_info["repu_train/learning_rate"] = safe_mean(
            [ep_info["learning_rate"] for ep_info in self.repu_train_info_buffer]
        )
        logger_info["repu_train/policy_gradient_loss"] = safe_mean(
            [ep_info["policy_gradient_loss"] for ep_info in self.repu_train_info_buffer]
        )
        logger_info["repu_train/explained_variance"] = safe_mean(
            [ep_info["explained_variance"] for ep_info in self.repu_train_info_buffer]
        )
        logger_info["repu_train/loss"] = safe_mean(
            [ep_info["loss"] for ep_info in self.repu_train_info_buffer]
        )
        logger_info["repu_train/n_updates"] = safe_mean(
            [ep_info["n_updates"] for ep_info in self.repu_train_info_buffer]
        )
        logger_info["repu_train/entropy_coef"] = safe_mean(
            [ep_info["entropy_coef"] for ep_info in self.repu_train_info_buffer]
        )

        if not self.use_wandb:
            self.print_episode_stats(logger_info)
        else:
            self.log_metrics(logger_info, iteration_episode)

    @torch.no_grad()
    def render(self, iteration_episode, collect_metrics=False):
        all_frames = []
        env = self.envs if self.eval_env is None else self.eval_env
        episode_metrics = [] if collect_metrics else None
        for episode in tqdm(
            range(self.all_args.render_episodes), desc="Rendering Episodes"
        ):
            initial_obs = env.reset()
            dilemma_obs = self.process_obs_to_specific_usage(
                initial_obs, "dilemma_obs", mode="eval"
            )
            if collect_metrics:
                episode_rewards = np.zeros(self.num_agents, dtype=np.float64)
                episode_coin_collected = np.zeros(self.num_agents, dtype=np.float64)
                episode_own_coin_collected = np.zeros(self.num_agents, dtype=np.float64)

            eval_dilemma_obs = dilemma_obs.copy()
            if self.all_args.save_gifs:
                image = env.render("rgb_array")
                all_frames.append(image)
            else:
                env.render()

            for step in tqdm(
                range(self.episode_length), desc=f"Episode {episode+1}", leave=False
            ):

                calc_start = time.time()

                # Get the dilemma action
                dilemma_actions, _, _ = self.get_action(
                    action_type="dilemma", obs=eval_dilemma_obs, mode="eval"
                )
                updated_obs, rewards, _, truncations, dilemma_infos = env.step(
                    dilemma_actions, action_type="dilemma"
                )
                if collect_metrics:
                    adjusted_rewards = self.get_dilemma_step_rewards(
                        rewards, dilemma_infos
                    )
                    step_info = dilemma_infos[0]
                    episode_rewards += adjusted_rewards[0].astype(np.float64)
                    episode_coin_collected += np.asarray(
                        step_info.get("total_coins_collected", np.zeros(self.num_agents)),
                        dtype=np.float64,
                    )
                    episode_own_coin_collected += np.asarray(
                        step_info.get("own_coin_collected", np.zeros(self.num_agents)),
                        dtype=np.float64,
                    )
                # use obs after dilemma action to evaluate reputation
                repu_obs = self.process_obs_to_specific_usage(
                    updated_obs, "repu_obs", mode="eval"
                )
                # get reputation obs after dilemma action
                eval_repu_obs = repu_obs.copy()
                repu_actions, _, _ = self.get_action(
                    action_type="reputation", obs=eval_repu_obs, mode="eval"
                )
                next_dilemma_obs, _, _, _, repu_infos = env.step(
                    repu_actions, action_type="reputaiton"
                )
                dilemma_obs = self.process_obs_to_specific_usage(
                    next_dilemma_obs, "dilemma_obs", mode="eval"
                )
                eval_dilemma_obs = dilemma_obs.copy()

                if self.all_args.save_gifs:
                    image = env.render("rgb_array")
                    all_frames.append(image)
                else:
                    env.render()
                calc_end = time.time()

                elapsed = calc_end - calc_start
                if elapsed < self.all_args.ifi and not self.all_args.save_gifs:
                    time.sleep(self.all_args.ifi - elapsed)

            if collect_metrics:
                episode_own_coin_ratio = np.full(self.num_agents, np.nan, dtype=np.float64)
                positive_coin_mask = episode_coin_collected > 0
                episode_own_coin_ratio[positive_coin_mask] = (
                    episode_own_coin_collected[positive_coin_mask]
                    / episode_coin_collected[positive_coin_mask]
                )
                episode_metrics.append(
                    {
                        "episode_rewards": episode_rewards,
                        "coin_collected": episode_coin_collected,
                        "own_coin_ratio": episode_own_coin_ratio,
                    }
                )

        if self.all_args.save_gifs:
            fps = self.all_args.ifi  # 0.5 FPS = 2 sec per frame
            all_frames = self._normalize_video_frames(all_frames)
            video_filename = f"Episode_{iteration_episode}.mp4"
            video_path = os.path.join(self.gif_dir, video_filename)

            with imageio.get_writer(video_path, fps=fps, macro_block_size=1) as writer:
                for frame in all_frames:
                    writer.append_data(frame)
            
            if self.use_wandb:
                self.log_video(
                    video_path,
                    iteration_episode
                )

        return episode_metrics


CoinGamenner = CoinGameRunner
