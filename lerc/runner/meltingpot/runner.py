import os
import sys
import time

import imageio
import numpy as np
import torch
from PIL import Image
from stable_baselines3.common.utils import safe_mean
from tqdm import tqdm

import lerc.utils.tools as utils
from lerc.runner.coin.runner import CoinGameRunner


class MeltingPotRunner(CoinGameRunner):
    """Coin runner variant with generic value inputs for Melting Pot."""

    def _get_attention_reputation_policy_class(self):
        from lerc.algorithm.lerc.reputation.attention.mp_policy import (
            MPDevCnnGRUMultiHeadReputationPolicy,
        )

        return MPDevCnnGRUMultiHeadReputationPolicy

    def get_dilemma_value(
        self,
        dilemma_actions,
        recipients_dilemma_actions,
        dilemma_obs=None,
    ):
        dilemma_obs = self._last_dilemma_obs if dilemma_obs is None else dilemma_obs
        dilemma_obs = np.asarray(dilemma_obs, dtype=np.float32)

        norm_self = dilemma_actions.astype(np.float32) / max(self.max_dilemma_action_value, 1)
        norm_self = np.squeeze(norm_self, axis=-1)

        recp_actions = np.asarray(recipients_dilemma_actions, dtype=np.float32)
        if recp_actions.ndim == 3:
            recp_actions = np.mean(recp_actions, axis=-1)
        elif recp_actions.ndim == 2:
            pass
        else:
            recp_actions = np.squeeze(recp_actions, axis=-1)
        recp_actions = recp_actions / max(self.max_dilemma_action_value, 1)

        action_plane = np.broadcast_to(
            norm_self[:, :, np.newaxis, np.newaxis, np.newaxis],
            (dilemma_obs.shape[0], dilemma_obs.shape[1], 1, dilemma_obs.shape[3], dilemma_obs.shape[4]),
        )
        recipient_plane = np.broadcast_to(
            recp_actions[:, :, np.newaxis, np.newaxis, np.newaxis],
            (dilemma_obs.shape[0], dilemma_obs.shape[1], 1, dilemma_obs.shape[3], dilemma_obs.shape[4]),
        )

        critic_obs = np.concatenate([dilemma_obs, action_plane, recipient_plane], axis=2)
        critic_obs = np.repeat(critic_obs[..., np.newaxis], 2, axis=-1)
        critic_obs[:, :, -2, :, :, 1] = norm_self[:, :, np.newaxis, np.newaxis]
        critic_obs[:, :, -1, :, :, 1] = recp_actions[:, :, np.newaxis, np.newaxis]
        self._last_dilemma_value_obs = critic_obs

        value_set = []
        with torch.no_grad():
            for agent_idx in range(self.num_agents):
                if self._agent_uses_plain_dilemma_value(agent_idx):
                    agent_obs = dilemma_obs[:, agent_idx]
                    critic_obs_tensor = self.dilemma_trainers[agent_idx].policy.obs_to_tensor(
                        agent_obs, observation_type="value_pred"
                    )[0]
                else:
                    agent_obs = critic_obs[:, agent_idx]
                    flat_obs = agent_obs.reshape(*agent_obs.shape[:-2], -1)
                    critic_obs_tensor = self.dilemma_trainers[agent_idx].policy.obs_to_tensor(
                        flat_obs, observation_type="value_pred"
                    )[0]
                values = self.dilemma_trainers[agent_idx].policy.predict_values(
                    critic_obs_tensor
                ).squeeze(-1)
                value_set.append(utils.t2n(values, self.n_rollout_threads))
        return np.stack(value_set, axis=1)

    def get_repu_value(
        self,
        repu_actions,
        repu_obs=None,
    ):
        repu_obs = self._last_repu_obs if repu_obs is None else repu_obs
        repu_obs = np.asarray(repu_obs, dtype=np.float32)
        repu_actions = np.asarray(repu_actions, dtype=np.float32)

        # repu_obs: [B, A, T, C, H, W, 2]; use channel slot 0 as base features.
        base_features = repu_obs[..., 0]
        bsz, n_agents, n_targets, _, h, w = base_features.shape

        if repu_actions.ndim == 2:
            repu_actions = repu_actions[..., np.newaxis]
        if repu_actions.shape[-1] < n_targets:
            pad = np.zeros(
                (bsz, n_agents, n_targets - repu_actions.shape[-1]), dtype=np.float32
            )
            repu_actions = np.concatenate([repu_actions, pad], axis=-1)
        elif repu_actions.shape[-1] > n_targets:
            repu_actions = repu_actions[..., :n_targets]

        action_plane = np.broadcast_to(
            repu_actions[:, :, :, np.newaxis, np.newaxis, np.newaxis],
            (bsz, n_agents, n_targets, 1, h, w),
        )
        critic_features = np.concatenate([base_features, action_plane], axis=3)

        value_set = []
        with torch.no_grad():
            for agent_idx in range(self.num_agents):
                if self.repu_trainers[agent_idx] is None:
                    zero_values = np.zeros(
                        (self.n_rollout_threads, n_targets), dtype=np.float32
                    )
                    value_set.append(zero_values)
                    continue
                agent_obs = critic_features[:, agent_idx]
                flat_obs = agent_obs.reshape(-1, *agent_obs.shape[-3:])
                critic_obs_tensor = self.repu_trainers[agent_idx].policy.obs_to_tensor(
                    flat_obs, observation_type="value_pred"
                )[0]
                values = self.repu_trainers[agent_idx].policy.predict_values(
                    critic_obs_tensor
                )
                values = values.reshape(self.n_rollout_threads, -1)
                value_set.append(utils.t2n(values, self.n_rollout_threads, -1))

        return np.stack(value_set, axis=1)

    @staticmethod
    def _safe_mean_from_buffer(buffer, key, default=0.0):
        values = [ep_info[key] for ep_info in buffer if key in ep_info]
        return safe_mean(values) if len(values) > 0 else default

    @staticmethod
    def _prepare_frame(frame):
        if frame is None:
            return None
        frame = np.asarray(frame)
        if frame.ndim == 4:
            frame = frame[0]
        if frame.ndim == 2:
            frame = np.stack([frame] * 3, axis=-1)
        if frame.shape[-1] > 3:
            frame = frame[..., :3]
        if frame.dtype != np.uint8:
            if frame.max() <= 1.0:
                frame = np.clip(frame, 0.0, 1.0) * 255.0
            frame = np.clip(frame, 0.0, 255.0).astype(np.uint8)
        return frame

    @staticmethod
    def _unwrap_step_info(infos):
        if infos is None:
            return None
        if isinstance(infos, dict):
            return infos
        if isinstance(infos, np.ndarray):
            if infos.size == 0:
                return None
            return MeltingPotRunner._unwrap_step_info(infos.flat[0])
        if isinstance(infos, (list, tuple)):
            if len(infos) == 0:
                return None
            return MeltingPotRunner._unwrap_step_info(infos[0])
        return None

    @staticmethod
    def _get_video_size(frame):
        h, w = frame.shape[:2]
        min_side = min(h, w)
        scale = max(1, int(np.ceil(384 / max(min_side, 1))))
        out_h = int(np.ceil((h * scale) / 16.0) * 16)
        out_w = int(np.ceil((w * scale) / 16.0) * 16)
        return out_w, out_h

    @staticmethod
    def _open_video_writer(video_path, fps, target_size):
        return imageio.get_writer(video_path, fps=fps)

    @staticmethod
    def _append_video_frame(writer, frame, target_size):
        resized = Image.fromarray(frame).resize(target_size, Image.BILINEAR)
        writer.append_data(np.array(resized))

    def _print_harvest_stats(self, logger_info):
        print("-" * 52)
        print("| Rewards")
        print(
            "|   Episode Reward Sum {:>31.3f}".format(
                logger_info["results/episode_rewards"]
            )
        )
        print(
            "|   Mean Step Reward   {:>31.3f}".format(
                logger_info["results/mean_step_reward"]
            )
        )
        for agent_idx in range(self.num_agents):
            key = f"results/agent_{agent_idx+1}_mean_step_reward"
            print("|   Agent {:>2} Mean      {:>31.3f}".format(agent_idx + 1, logger_info[key]))

        print("| Reputation")
        print(
            "|   Average Reputation {:>29.3f}".format(
                logger_info["reputation/average_reputation"]
            )
        )

        if len(self.dilemma_train_info_buffer) > 0:
            print("| Dilemma Train")
            print(
                "|   Updates            {:>29.0f}".format(
                    logger_info["dilemma_train/n_updates"]
                )
            )
            print(
                "|   Entropy Coef       {:>29.3f}".format(
                    logger_info["dilemma_train/entropy_coef"]
                )
            )
            print(
                "|   Policy Loss        {:>29.3f}".format(
                    logger_info["dilemma_train/policy_loss"]
                )
            )
            print(
                "|   Value Loss         {:>29.3f}".format(
                    logger_info["dilemma_train/value_loss"]
                )
            )

        if len(self.repu_train_info_buffer) > 0:
            print("| Reputation Train")
            print(
                "|   Updates            {:>29.0f}".format(
                    logger_info["repu_train/n_updates"]
                )
            )
            print(
                "|   Entropy Coef       {:>29.3f}".format(
                    logger_info["repu_train/entropy_coef"]
                )
            )
            print(
                "|   Policy Loss        {:>29.3f}".format(
                    logger_info["repu_train/policy_gradient_loss"]
                )
            )
            print(
                "|   Value Loss         {:>29.3f}".format(
                    logger_info["repu_train/loss"]
                )
            )
        print("-" * 52)

    def _dump_logs(self, iteration_episode):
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
        logger_info["time/dilemma_train_freq"] = getattr(
            self, "train_freq", self.dilemma_train_freq_schedule(1.0)
        )

        print(
            "\n Exp {} Substrate {} updates {}/{} episodes, timesteps {}/{}, FPS {}.".format(
                self.exp_name,
                self.substrate_name,
                iteration_episode,
                self._total_episodes,
                self.num_timesteps,
                self._total_timesteps,
                fps,
            )
        )

        step_rewards = [
            np.asarray(ep_info["step_rewards"], dtype=np.float32)
            for ep_info in self.ep_info_buffer
            if "step_rewards" in ep_info
        ]
        if len(step_rewards) > 0:
            mean_step_rewards = [arr.mean() for arr in step_rewards]
            logger_info["results/mean_step_reward"] = float(safe_mean(mean_step_rewards))
            for agent_idx in range(self.num_agents):
                agent_steps = [arr[agent_idx] for arr in step_rewards]
                logger_info[f"results/agent_{agent_idx+1}_mean_step_reward"] = float(
                    safe_mean(agent_steps)
                )
                logger_info[f"results/agent_{agent_idx+1}_episode_rewards"] = float(
                    safe_mean(agent_steps)
                ) * self.episode_length
        else:
            logger_info["results/mean_step_reward"] = 0.0
            for agent_idx in range(self.num_agents):
                logger_info[f"results/agent_{agent_idx+1}_mean_step_reward"] = 0.0
                logger_info[f"results/agent_{agent_idx+1}_episode_rewards"] = 0.0

        logger_info["results/episode_rewards"] = (
            float(safe_mean(self._ep_reward_buffer)) if self._ep_reward_buffer else 0.0
        )

        avg_reputation = [
            np.asarray(ep_info["average_reputation"], dtype=np.float32).mean()
            for ep_info in self.ep_info_buffer
            if "average_reputation" in ep_info
        ]
        logger_info["reputation/average_reputation"] = (
            safe_mean(avg_reputation) if len(avg_reputation) > 0 else 0.0
        )

        logger_info["dilemma_train/learning_rate"] = self._safe_mean_from_buffer(
            self.dilemma_train_info_buffer, "learning_rate"
        )
        logger_info["dilemma_train/entropy_loss"] = self._safe_mean_from_buffer(
            self.dilemma_train_info_buffer, "entropy_loss"
        )
        logger_info["dilemma_train/explained_variance"] = self._safe_mean_from_buffer(
            self.dilemma_train_info_buffer, "explained_variance"
        )
        logger_info["dilemma_train/loss"] = self._safe_mean_from_buffer(
            self.dilemma_train_info_buffer, "loss"
        )
        logger_info["dilemma_train/policy_loss"] = self._safe_mean_from_buffer(
            self.dilemma_train_info_buffer, "policy_gradient_loss"
        )
        logger_info["dilemma_train/value_loss"] = self._safe_mean_from_buffer(
            self.dilemma_train_info_buffer, "value_loss"
        )
        logger_info["dilemma_train/n_updates"] = self._safe_mean_from_buffer(
            self.dilemma_train_info_buffer, "n_updates"
        )
        logger_info["dilemma_train/entropy_coef"] = self._safe_mean_from_buffer(
            self.dilemma_train_info_buffer, "entropy_coef"
        )

        logger_info["repu_train/learning_rate"] = self._safe_mean_from_buffer(
            self.repu_train_info_buffer, "learning_rate"
        )
        logger_info["repu_train/policy_gradient_loss"] = self._safe_mean_from_buffer(
            self.repu_train_info_buffer, "policy_gradient_loss"
        )
        logger_info["repu_train/explained_variance"] = self._safe_mean_from_buffer(
            self.repu_train_info_buffer, "explained_variance"
        )
        logger_info["repu_train/loss"] = self._safe_mean_from_buffer(
            self.repu_train_info_buffer, "loss"
        )
        logger_info["repu_train/n_updates"] = self._safe_mean_from_buffer(
            self.repu_train_info_buffer, "n_updates"
        )
        logger_info["repu_train/entropy_coef"] = self._safe_mean_from_buffer(
            self.repu_train_info_buffer, "entropy_coef"
        )

        if not self.use_wandb:
            self._print_harvest_stats(logger_info)
        else:
            self.log_metrics(logger_info, iteration_episode)

    @torch.no_grad()
    def render(self, iteration_episode, collect_metrics=False):
        env = self.envs if self.eval_env is None else self.eval_env
        episode_metrics = [] if collect_metrics else None
        capture_frames = bool(self.all_args.save_gifs)
        configured_video_episodes = getattr(self.all_args, "video_episodes", None)
        max_video_episodes = (
            self.all_args.render_episodes
            if configured_video_episodes is None
            else max(0, min(int(configured_video_episodes), self.all_args.render_episodes))
        )
        show_human_render = not collect_metrics and not capture_frames
        video_writer = None
        video_path = None
        target_size = None
        wrote_video = False
        written_video_frames = 0
        if capture_frames and max_video_episodes > 0:
            fps = max(1, int(round(1.0 / max(self.all_args.ifi, 1e-6))))
            video_filename = "{}_episode_{}.mp4".format(
                self.substrate_name, iteration_episode
            )
            video_path = os.path.join(self.gif_dir, video_filename)

        try:
            for render_ep in range(self.all_args.render_episodes):
                episode_reward = np.zeros((self.num_agents,), dtype=np.float32)
                episode_all_reward = None
                step_metrics = [] if collect_metrics else None
                capture_episode_frames = capture_frames and render_ep < max_video_episodes
                initial_obs = env.reset()
                dilemma_obs = self.process_obs_to_specific_usage(
                    initial_obs, "dilemma_obs", mode="eval"
                )
                eval_dilemma_obs = dilemma_obs.copy()

                if capture_episode_frames:
                    frame = self._prepare_frame(env.render("rgb_array"))
                    if frame is not None:
                        if video_writer is None:
                            target_size = self._get_video_size(frame)
                            video_writer = self._open_video_writer(
                                video_path, fps, target_size
                            )
                            wrote_video = True
                        self._append_video_frame(video_writer, frame, target_size)
                        written_video_frames += 1
                elif show_human_render:
                    try:
                        env.render("human")
                    except TypeError:
                        env.render()

                step_iter = range(self.episode_length)
                if not self.use_wandb:
                    step_iter = tqdm(
                        step_iter,
                        total=self.episode_length,
                        desc=f"Render episode {render_ep + 1}/{self.all_args.render_episodes}",
                        leave=False,
                        dynamic_ncols=True,
                    )

                for step_idx in step_iter:
                    calc_start = time.time()
                    dilemma_actions, _, _ = self.get_action(
                        action_type="dilemma", obs=eval_dilemma_obs, mode="eval"
                    )
                    updated_obs, rewards, terminations, truncations, infos = env.step(
                        dilemma_actions, action_type="dilemma"
                    )

                    reward_arr = np.asarray(rewards, dtype=np.float32)
                    if reward_arr.ndim > 1:
                        reward_arr = reward_arr[0]
                    episode_reward += reward_arr

                    step_info = self._unwrap_step_info(infos)
                    all_reward_arr = None
                    if step_info is not None and "all_step_rewards" in step_info:
                        all_reward_arr = np.asarray(
                            step_info["all_step_rewards"], dtype=np.float32
                        ).reshape(-1)
                        if episode_all_reward is None:
                            episode_all_reward = np.zeros_like(all_reward_arr, dtype=np.float32)
                        episode_all_reward += all_reward_arr

                    terminated = bool(np.asarray(terminations).any())
                    truncated = bool(np.asarray(truncations).any())
                    if step_metrics is not None:
                        step_metric = {
                            "step_index": int(step_idx) + 1,
                            "step_rewards": reward_arr.astype(np.float64),
                            "terminated": terminated,
                            "truncated": truncated,
                        }
                        if all_reward_arr is not None:
                            step_metric["all_step_rewards"] = all_reward_arr.astype(np.float64)
                        step_metrics.append(step_metric)
                    if terminated or truncated:
                        break

                    repu_obs = self.process_obs_to_specific_usage(
                        updated_obs, "repu_obs", mode="eval"
                    )
                    repu_actions, _, _ = self.get_action(
                        action_type="reputation", obs=repu_obs, mode="eval"
                    )
                    next_dilemma_obs, _, _, _, _ = env.step(
                        repu_actions, action_type="reputaiton"
                    )
                    dilemma_obs = self.process_obs_to_specific_usage(
                        next_dilemma_obs, "dilemma_obs", mode="eval"
                    )
                    eval_dilemma_obs = dilemma_obs.copy()

                    if capture_episode_frames:
                        frame = self._prepare_frame(env.render("rgb_array"))
                        if frame is not None:
                            if video_writer is None:
                                target_size = self._get_video_size(frame)
                                video_writer = self._open_video_writer(
                                    video_path, fps, target_size
                                )
                                wrote_video = True
                            self._append_video_frame(video_writer, frame, target_size)
                            written_video_frames += 1
                    elif show_human_render:
                        try:
                            env.render("human")
                        except TypeError:
                            env.render()

                    elapsed = time.time() - calc_start
                    if elapsed < self.all_args.ifi and show_human_render:
                        time.sleep(self.all_args.ifi - elapsed)

                if collect_metrics:
                    metric_entry = {
                        "episode_rewards": episode_reward.astype(np.float64),
                        "episode_reward_total": float(np.sum(episode_reward)),
                    }
                    if step_metrics is not None:
                        metric_entry["step_metrics"] = step_metrics
                    if episode_all_reward is not None:
                        metric_entry["all_episode_rewards"] = episode_all_reward.astype(
                            np.float64
                        )
                        metric_entry["all_episode_reward_total"] = float(
                            np.sum(episode_all_reward)
                        )
                    episode_metrics.append(metric_entry)
        finally:
            if video_writer is not None:
                if hasattr(video_writer, "close"):
                    video_writer.close()
                elif hasattr(video_writer, "release"):
                    video_writer.release()

        if wrote_video and written_video_frames >= 2 and self.use_wandb:
            self.log_video(video_path, iteration_episode)

        return episode_metrics


MPDevRunner = MeltingPotRunner
