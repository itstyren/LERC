from stable_baselines3.common.buffers import RolloutBuffer, BaseBuffer
from gymnasium import spaces
from typing import Union
import torch
import numpy as np
from collections.abc import Generator
from typing import NamedTuple, Optional
from stable_baselines3.common.vec_env import VecNormalize             
import torch as th



class CustomRolloutBufferSamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    old_values: th.Tensor
    collective_old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    collective_advantages: th.Tensor
    returns: th.Tensor
    collective_returns: th.Tensor
    rewards: th.Tensor
    collective_rewards: th.Tensor
    recipient_actions: th.Tensor
    recipient_idx: th.Tensor
    last_repu_observations: th.Tensor
    last_dilemma_value_observations: th.Tensor
    sample_indices: th.Tensor


class CustomRolloutBuffer(RolloutBuffer):
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    episode_starts: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: Union[torch.device, str] = "auto",
        gae_lambda: float = 0.95,
        gamma: float = 0.99,
        n_envs: int = 1,
        num_recipients: int = 1,
        num_agents: int = 1,
        buffer_type='dilemma',
        last_repu_obs_shape: tuple = (),
        last_dilemma_vale_obs_shape: tuple = (),
        norm_type: str = 'RL',
        buffer_index: int = 0,
        repu_target_count: Optional[int] = None,
        use_collective_targets: bool = False,
    ):
        self._num_recipients = num_recipients
        self._value_dim = num_recipients
        self.buffer_index=buffer_index
        self.use_collective_targets = bool(use_collective_targets)
        self.repu_target_count = (
            repu_target_count if repu_target_count is not None else num_agents
        )

        super().__init__(
            buffer_size, observation_space, action_space, device, n_envs=n_envs
        )
        self.gae_lambda = gae_lambda
        self.gamma = gamma
        self.generator_ready = False
        self.buffer_type = buffer_type


        self.last_repu_obs_shape = (self.repu_target_count,) + last_repu_obs_shape
        self.last_dilemma_vale_obs_shape = last_dilemma_vale_obs_shape

        # recipient_action_dim is independent from action_dim.
        # Pairwise coin-game dilemma observations have 4 channels
        # (self + primary opponent), so they only need one recipient action.
        if self.buffer_type == 'dilemma':
            is_pairwise_coin_obs = len(self.obs_shape) == 3 and self.obs_shape[0] == 4
            is_pairwise_targets = self.repu_target_count == 2
            is_vector_obs = len(self.obs_shape) == 1
            if is_vector_obs and num_recipients is not None:
                # Matrix dilemma observations are vector features; recipient action
                # width must follow configured recipient count, not num_agents - 1.
                self.recipient_action_dim = max(int(num_recipients), 1)
            else:
                self.recipient_action_dim = (
                    1 if (is_pairwise_coin_obs or is_pairwise_targets) else max(num_agents - 1, 1)
                )
        else:
            self.recipient_action_dim = self.action_dim

        if self.buffer_type == 'dilemma':
            self.obs_shape = (num_recipients,) + self.obs_shape if num_recipients!=None else self.obs_shape
            self.action_dim = self.action_dim * num_recipients if num_recipients!=None else self.action_dim
        else:
            if norm_type in ("attention", "RL"):
                self.obs_shape = (self.repu_target_count,) + self.obs_shape
                self.action_dim = self.action_dim * self.repu_target_count
            else:
                self.obs_shape = (num_recipients,) + self.obs_shape if num_recipients!=None else self.obs_shape
                self.action_dim = self.action_dim * num_recipients if num_recipients!=None else self.action_dim
            self.recipient_action_dim = self.action_dim
        self.original_buffer_size = buffer_size

        self.reset()

    def reset(self) -> None:
        """
        extend all list think agent may interact with more then one agent
        """
        if self.buffer_type == 'reputation':
            if self._num_recipients != None:
                self.recipients_index = np.zeros(
                    (self.buffer_size, self.n_envs,
                    self._num_recipients), dtype=np.float32
                )
            else:
                self.recipients_index = np.zeros(
                    (self.buffer_size, self.n_envs), dtype=np.float32
                )
            
        self.buffer_size = self.original_buffer_size
        # observations store current repu info when do dilemma action
        # use for update repu during dilemma training
        self.observations = np.zeros(
            (self.buffer_size, self.n_envs, *self.obs_shape), dtype=np.float32
        )
        self.last_repu_observations = np.zeros(
            (self.buffer_size, self.n_envs, *self.last_repu_obs_shape), dtype=np.float32
        )
        self.last_dilemma_value_observations = np.zeros(
            (self.buffer_size, self.n_envs, *self.last_dilemma_vale_obs_shape), dtype=np.float32
        )
        self.actions = np.zeros(
            (self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32
        )
        self.recipient_actions = np.zeros(
            (self.buffer_size, self.n_envs, self.recipient_action_dim), dtype=np.float32
        )   

        if self._num_recipients != None:
            self.rewards = np.zeros(
                (self.buffer_size, self.n_envs, self._num_recipients), dtype=np.float32
            )

            self.recipient_idx = np.zeros(
                (self.buffer_size, self.n_envs, self._num_recipients), dtype=np.float32
            )
            self.returns = np.zeros(
                (self.buffer_size, self.n_envs, self._num_recipients), dtype=np.float32
            )
            self.values = np.zeros(
                (self.buffer_size, self.n_envs, self._value_dim), dtype=np.float32
            )
            self.collective_values = np.zeros(
                (self.buffer_size, self.n_envs, self._value_dim), dtype=np.float32
            )

            self.advantages = np.zeros(
                (self.buffer_size, self.n_envs, self._value_dim), dtype=np.float32
            )
            self.collective_advantages = np.zeros(
                (self.buffer_size, self.n_envs, self._value_dim), dtype=np.float32
            )
            self.collective_rewards = np.zeros(
                (self.buffer_size, self.n_envs, self._value_dim), dtype=np.float32
            )
            self.collective_returns = np.zeros(
                (self.buffer_size, self.n_envs, self._value_dim), dtype=np.float32
            )
        else:
            self.rewards = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )
            self.collective_rewards = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )

            self.recipient_idx = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )
            self.returns = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )
            self.collective_returns = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )
            self.values = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )
            self.collective_values = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )

            self.advantages = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )
            self.collective_advantages = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )

        self.log_probs = np.zeros(
            (self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32
        )
        self.episode_starts = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32
        )

        self.generator_ready = False

        BaseBuffer.reset(self)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        episode_start: np.ndarray,
        value: torch.Tensor,
        log_prob: torch.Tensor,
        recipient_action: np.ndarray = np.array([]),
        recipients_index: np.ndarray = np.array([]),
        last_repu_observations: np.ndarray = np.array([]),
        last_dilemma_value_observations: np.ndarray = np.array([]),
        collective_reward: Optional[np.ndarray] = None,
        collective_value: Optional[np.ndarray] = None,
    ) -> None:
        """
        :param obs: Observation
        :param action: Action
        :param reward:
        :param episode_start: Start of episode signal.
        :param value: estimated value of the current state
            following the current policy.
        :param log_prob: log probability of the action
            following the current policy.
        """

        if len(log_prob.shape) == 0:
            # Reshape 0-d tensor to avoid error
            log_prob = log_prob.reshape(-1, 1)
        # Reshape to handle multi-dim and discrete action spaces, see GH #970 #1392


        action = action.reshape((self.n_envs, self.action_dim))

        self.observations[self.pos] = np.array(obs)
        self.last_repu_observations[self.pos] = np.array(
            last_repu_observations) if len(last_repu_observations) > 0 else None


        self.last_dilemma_value_observations[self.pos] = np.array(
            last_dilemma_value_observations) if len(last_dilemma_value_observations) > 0 else None
        
        self.actions[self.pos] = np.array(action)
        self.rewards[self.pos] = np.array(reward)
        if collective_reward is None:
            self.collective_rewards[self.pos] = np.zeros_like(self.collective_rewards[self.pos])
        else:
            self.collective_rewards[self.pos] = np.array(collective_reward)
        self.episode_starts[self.pos] = np.array(episode_start)

        self.values[self.pos] = np.array(value)
        if collective_value is None:
            self.collective_values[self.pos] = np.zeros_like(self.collective_values[self.pos])
        else:
            self.collective_values[self.pos] = np.array(collective_value)
        self.recipient_actions[self.pos] = np.array(
            recipient_action) if recipient_action.shape[-1] > 0 else None
        self.log_probs[self.pos] = np.array(log_prob)
        self.recipient_idx[self.pos] = np.array(
            recipients_index) if recipients_index.shape[-1] > 0 else None
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True



    def remove_current_pos(self):
        """
        Removes all content at the current position and reduces buffer_size by 1.
        """
        if self.pos < self.buffer_size:
            self.observations[self.pos] = None
            self.actions[self.pos] = None
            self.rewards[self.pos] = None
            self.collective_rewards[self.pos] = None
            self.episode_starts[self.pos] = None
            self.values[self.pos] = None
            self.collective_values[self.pos] = None
            self.recipient_actions[self.pos] = None
            self.log_probs[self.pos] = None

        # Shift the remaining elements to fill the gap
        self.observations = np.delete(self.observations, self.pos, axis=0)
        self.actions = np.delete(self.actions, self.pos, axis=0)
        self.rewards = np.delete(self.rewards, self.pos, axis=0)
        self.collective_rewards = np.delete(self.collective_rewards, self.pos, axis=0)
        self.episode_starts = np.delete(self.episode_starts, self.pos, axis=0)
        self.values = np.delete(self.values, self.pos, axis=0)
        self.collective_values = np.delete(self.collective_values, self.pos, axis=0)
        self.recipient_actions = np.delete(
            self.recipient_actions, self.pos, axis=0)
        self.log_probs = np.delete(self.log_probs, self.pos, axis=0)
        self.advantages = np.delete(self.advantages, self.pos, axis=0)
        self.collective_advantages = np.delete(self.collective_advantages, self.pos, axis=0)
        self.returns = np.delete(self.returns, self.pos, axis=0)
        self.collective_returns = np.delete(self.collective_returns, self.pos, axis=0)

        # Reduce buffer size by 1
        self.buffer_size -= 1

        # Adjust position pointer
        if self.pos >= self.buffer_size:
            self.pos = max(0, self.buffer_size - 1)

        # Adjust full flag
        if self.pos < self.buffer_size:
            self.full = False

    def update_episode_start(self, episode_start: np.ndarray) -> None:
        """
        Update the episode_start for the current timestep
        """
        self.episode_starts[self.pos - 1] = np.array(episode_start)

    def _compute_td0_track(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        returns: np.ndarray,
        advantages: np.ndarray,
        last_values: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        for step in range(self.buffer_size):
            if step == self.buffer_size - 1:
                next_value = last_values
                next_non_terminal = 1.0 - dones.astype(np.float32)
            else:
                next_value = values[step + 1]
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
            if np.ndim(next_value) > 1:
                extended_next_non_terminal = np.expand_dims(
                    next_non_terminal, axis=1
                ).repeat(next_value.shape[1], axis=1)
            else:
                extended_next_non_terminal = next_non_terminal

            returns[step] = rewards[step] + self.gamma * next_value * extended_next_non_terminal
        advantages[...] = returns - values

    def compute_td0_returns(
        self,
        last_values: torch.Tensor,
        dones: np.ndarray,
        collective_last_values: Optional[torch.Tensor] = None,
    ) -> None:
        self._compute_td0_track(
            self.rewards,
            self.values,
            self.returns,
            self.advantages,
            np.asarray(last_values, dtype=np.float32),
            dones,
        )
        if self.use_collective_targets:
            collective_last_values = (
                np.asarray(collective_last_values, dtype=np.float32)
                if collective_last_values is not None
                else np.zeros_like(np.asarray(last_values, dtype=np.float32))
            )
            self._compute_td0_track(
                self.collective_rewards,
                self.collective_values,
                self.collective_returns,
                self.collective_advantages,
                collective_last_values,
                dones,
            )

    def compute_td0_returns_coin_game(
        self,
        last_values: torch.Tensor,
        dones: np.ndarray,
        collective_last_values: Optional[torch.Tensor] = None,
    ) -> None:
        self.compute_td0_returns(
            last_values=last_values,
            dones=dones,
            collective_last_values=collective_last_values,
        )

    def _compute_gae_track(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        returns: np.ndarray,
        advantages: np.ndarray,
        last_values: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = values[step + 1]

            if np.ndim(next_values) > 1:
                extended_next_non_terminal = np.expand_dims(
                    next_non_terminal, axis=1
                ).repeat(next_values.shape[1], axis=1)
            else:
                extended_next_non_terminal = next_non_terminal

            delta = (
                rewards[step]
                + self.gamma * next_values * extended_next_non_terminal
                - values[step]
            )
            last_gae_lam = (
                delta
                + self.gamma * self.gae_lambda * extended_next_non_terminal * last_gae_lam
            )
            advantages[step] = last_gae_lam
        returns[...] = advantages + values

    def compute_returns_and_advantage_coin_game(
        self,
        last_values: torch.Tensor,
        dones: np.ndarray,
        collective_last_values: Optional[torch.Tensor] = None,
    ) -> None:
        self._compute_gae_track(
            self.rewards,
            self.values,
            self.returns,
            self.advantages,
            np.asarray(last_values, dtype=np.float32),
            dones,
        )
        if self.use_collective_targets:
            collective_last_values = (
                np.asarray(collective_last_values, dtype=np.float32)
                if collective_last_values is not None
                else np.zeros_like(np.asarray(last_values, dtype=np.float32))
            )
            self._compute_gae_track(
                self.collective_rewards,
                self.collective_values,
                self.collective_returns,
                self.collective_advantages,
                collective_last_values,
                dones,
            )

    def compute_returns_and_advantage(
        self,
        last_values: torch.Tensor,
        dones: np.ndarray,
        collective_last_values: Optional[torch.Tensor] = None,
    ) -> None:
        self.compute_returns_and_advantage_coin_game(
            last_values=last_values,
            dones=dones,
            collective_last_values=collective_last_values,
        )

    def get(self, batch_size: Optional[int] = None) -> Generator[CustomRolloutBufferSamples, None, None]:
        assert self.full, ""
        indices = np.random.permutation(self.buffer_size * self.n_envs)

        # Prepare the data
        if not self.generator_ready:
            _tensor_names = [
                "observations",
                "actions",
                "values",
                "collective_values",
                "log_probs",
                "advantages",
                "collective_advantages",
                "returns",
                "collective_returns",
                "rewards",
                "collective_rewards",
                'recipient_actions',
                'recipient_idx',
                'last_repu_observations',
                'last_dilemma_value_observations',
            ]

            for tensor in _tensor_names:
                self.__dict__[tensor] = self.swap_and_flatten(
                    self.__dict__[tensor])
            self.generator_ready = True

        # Return everything, don't create minibatches
        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs

        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            yield self._get_samples(indices[start_idx: start_idx + batch_size])
            start_idx += batch_size

    def _get_samples(
        self,
        batch_inds: np.ndarray,
        env: Optional[VecNormalize] = None,
    ) -> CustomRolloutBufferSamples:

        data = (
            self.observations[batch_inds],
            self.actions[batch_inds],
            self.values[batch_inds].flatten(),
            self.collective_values[batch_inds].flatten(),
            self.log_probs[batch_inds].flatten(),
            self.advantages[batch_inds].flatten(),
            self.collective_advantages[batch_inds].flatten(),
            self.returns[batch_inds].flatten(),
            self.collective_returns[batch_inds].flatten(),
            self.rewards[batch_inds].flatten(),
            self.collective_rewards[batch_inds].flatten(),
            self.recipient_actions[batch_inds],
            self.recipient_idx[batch_inds],
            self.last_repu_observations[batch_inds],
            self.last_dilemma_value_observations[batch_inds],
            batch_inds.astype(np.int64),
        )
        return CustomRolloutBufferSamples(*tuple(map(self.to_torch, data)))


class DictRolloutBuffer(CustomRolloutBuffer):
    observation_space: spaces.Dict
    obs_shape: dict[str, tuple[int, ...]]  # type: ignore[assignment]
    observations: dict[str, np.ndarray]  # type: ignore[assignment]

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Dict,
        action_space: spaces.Space,
        device: Union[torch.device, str] = "auto",
        gae_lambda: float = 0.95,
        gamma: float = 0.99,
        n_envs: int = 1,
    ):
        super(RolloutBuffer, self).__init__(
            buffer_size, observation_space, action_space, device, n_envs=n_envs
        )

        assert isinstance(
            self.obs_shape, dict
        ), "DictRolloutBuffer must be used with Dict obs space only"

        self.gae_lambda = gae_lambda
        self.gamma = gamma

        self.generator_ready = False
        self.reset()

    def reset(self) -> None:
        self.observations = {}
        for key, obs_input_shape in self.obs_shape.items():
            self.observations[key] = np.zeros(
                (self.buffer_size, self.n_envs, *obs_input_shape), dtype=np.float32
            )
        self.actions = np.zeros(
            (self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32
        )
        self.rewards = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32)
        self.collective_rewards = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32)
        self.returns = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32)
        self.collective_returns = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32)
        self.episode_starts = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32
        )
        self.values = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32)
        self.collective_values = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32)
        self.log_probs = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32)
        self.advantages = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32)
        self.collective_advantages = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32)
        self.generator_ready = False
        super(RolloutBuffer, self).reset()
