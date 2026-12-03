import functools
import types
from dataclasses import dataclass
from typing import Dict, List, Mapping

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector
from shimmy import MeltingPotCompatibilityV0

from lerc.envs.coin_game._cg_utils.topology import GossipTopology


def resolve_mp_scenario_details(mp_scenario_name: str) -> Dict[str, object]:
    from meltingpot import scenario as mp_scenario

    config = mp_scenario.get_config(mp_scenario_name)
    return {
        "mp_scenario_name": mp_scenario_name,
        "substrate_name": config.substrate,
        "total_num_agents": len(config.roles),
        "num_focal_agents": int(sum(bool(is_focal) for is_focal in config.is_focal)),
        "is_focal": tuple(bool(is_focal) for is_focal in config.is_focal),
    }


class _NoBackgroundPopulation:
    """Population shim used when every scenario slot is treated as focal."""

    def __init__(self):
        import reactivex

        self._observables = types.SimpleNamespace(
            names=reactivex.empty(),
            action=reactivex.empty(),
            timestep=reactivex.empty(),
        )

    def close(self) -> None:
        return None

    def reset(self) -> None:
        return None

    def send_timestep(self, timestep) -> None:
        del timestep
        return None

    def await_action(self):
        return ()

    def observables(self):
        return self._observables


def build_mp_scenario_env(mp_scenario_name: str, all_agents_focal: bool = False):
    from meltingpot import scenario as mp_scenario
    from meltingpot import substrate as mp_substrate
    from meltingpot.utils.scenarios import scenario as scenario_lib

    try:
        if all_agents_focal:
            config = mp_scenario.get_config(mp_scenario_name)
            substrate = mp_substrate.get_factory(config.substrate).build(config.roles)
            all_observations = frozenset().union(*substrate.observation_spec())
            return scenario_lib.Scenario(
                substrate=substrate,
                background_population=_NoBackgroundPopulation(),
                is_focal=(True,) * len(config.roles),
                permitted_observations=all_observations,
            )

        scenario_env = mp_scenario.get_factory(mp_scenario_name).build_transformed()
        if mp_scenario_name in {"commons_harvest__open_0", "commons_harvest__open_1"}:
            _patch_background_population_inputs(scenario_env)
        return scenario_env
    except ModuleNotFoundError as exc:
        if exc.name == "tensorflow":
            raise RuntimeError(
                "Official Melting Pot scenario background bots require TensorFlow. "
                f"Install TensorFlow in this environment to evaluate {mp_scenario_name}."
            ) from exc
        raise


def _strip_population_policy_observation(obs: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in obs.items() if key != "WORLD.RGB"}


def sanitize_population_policy_timestep(timestep):
    sanitized_obs = tuple(
        _strip_population_policy_observation(obs) if isinstance(obs, Mapping) else obs
        for obs in timestep.observation
    )
    sanitized_rewards = tuple(None for _ in timestep.reward)
    return timestep._replace(
        reward=sanitized_rewards,
        discount=None,
        observation=sanitized_obs,
    )


def _patch_background_population_inputs(scenario_env) -> None:
    background_population = getattr(scenario_env, "_background_population", None)
    if background_population is None or getattr(background_population, "_grg_harvest_sanitized", False):
        return

    original_send_timestep = background_population.send_timestep

    def _send_timestep(self, timestep):
        return original_send_timestep(sanitize_population_policy_timestep(timestep))

    background_population.send_timestep = types.MethodType(_send_timestep, background_population)
    background_population._grg_harvest_sanitized = True


@dataclass
class _DummyAction:
    s: int = 0


@dataclass
class _DummyAgent:
    name: str
    index: int
    action: _DummyAction


class _DummyWorld:
    """Minimal world shim used by existing vec wrappers."""

    def __init__(self, names: List[str], topology: GossipTopology):
        self.agents = [
            _DummyAgent(name=name, index=i, action=_DummyAction()) for i, name in enumerate(names)
        ]
        self._topology = topology

    def set_topology(self, topology: GossipTopology) -> None:
        self._topology = topology

    def get_agent_recipients_idx(self) -> List[int]:
        recipients = []
        for agent_idx in range(len(self.agents)):
            targets = self._topology.get_recipients(agent_idx)
            recipients.append(targets[0] if len(targets) > 0 else agent_idx)
        return recipients


class raw_env(AECEnv):
    """
    Melting Pot adapter exposing the same two-stage step contract as coin env:
    1) dilemma world step, 2) reputation update step.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "name": "mp_repu_v0"}

    def __init__(self, args, max_cycles=1, render_mode=None, seed=None):
        super().__init__()
        self.args = args
        self.max_cycles = int(max_cycles)
        self.render_mode = render_mode
        self._mp_scenario_name = getattr(self.args, "mp_scenario_name", None)
        self._all_agents_focal = bool(getattr(self.args, "all_agents_focal", False))
        self._scenario_env = None
        self._scenario_disposables = []
        self._latest_focal_timestep = None
        self._latest_background_timestep = None
        self._latest_substrate_timestep = None

        self._seed(seed)
        self.total_num_agents = 0
        if self._mp_scenario_name:
            scenario_details = resolve_mp_scenario_details(self._mp_scenario_name)
            self.substrate_name = str(scenario_details["substrate_name"])
            self.total_num_agents = int(scenario_details["total_num_agents"])
            self._scenario_env = build_mp_scenario_env(
                self._mp_scenario_name,
                all_agents_focal=self._all_agents_focal,
            )
            self._subscribe_to_scenario_observables(self._scenario_env)
            self.mp_env = MeltingPotCompatibilityV0(env=self._scenario_env, render_mode="rgb_array")
        else:
            self.substrate_name = self.args.substrate_name
            self.mp_env = MeltingPotCompatibilityV0(
                substrate_name=self.args.substrate_name, render_mode="rgb_array"
            )
        initial_obs, _ = self.mp_env.reset(seed=self._rng_seed)
        self.player_names = list(self.mp_env.possible_agents)
        self._index_map = {name: i for i, name in enumerate(self.player_names)}
        if not self.total_num_agents:
            self.total_num_agents = len(self.player_names)

        self.topology = GossipTopology(self.num_agents)
        self.world = _DummyWorld(self.player_names, self.topology)

        # Fixed visual size for common MP substrates (Harvest/Cleanup)
        sample_rgb = initial_obs[self.player_names[0]]["RGB"]
        self.obs_h = int(sample_rgb.shape[0])
        self.obs_w = int(sample_rgb.shape[1])

        self.possible_agents = self.player_names[:]
        self.agents = self.possible_agents[:]
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.reset()

        self._cumulative_rewards = {name: 0.0 for name in self.agents}
        self.rewards = {name: 0.0 for name in self.agents}
        self.terminations = {name: False for name in self.agents}
        self.truncations = {name: False for name in self.agents}
        self.infos = {name: {} for name in self.agents}
        self.steps = 0

        self.current_dilemma_action = [0 for _ in range(self.num_agents)]
        self.current_reputation_action = [
            np.zeros((2,), dtype=np.float32) for _ in range(self.num_agents)
        ]
        self._reputation = np.full((self.num_agents, self.num_agents), 0.5, dtype=np.float32)
        np.fill_diagonal(self._reputation, 1.0)

        self._last_mp_termination = False
        self._last_mp_truncation = False
        self._current_obs = initial_obs
        self._current_rewards = {name: 0.0 for name in self.agents}

    def _subscribe_to_scenario_observables(self, scenario_env) -> None:
        observables = scenario_env.observables()

        def _subscribe(observable, attr_name: str) -> None:
            disposable = observable.subscribe(
                on_next=lambda value, attr_name=attr_name: setattr(self, attr_name, value)
            )
            self._scenario_disposables.append(disposable)

        _subscribe(observables.timestep, "_latest_focal_timestep")
        _subscribe(observables.background.timestep, "_latest_background_timestep")
        _subscribe(observables.substrate.timestep, "_latest_substrate_timestep")

    @property
    def num_agents(self) -> int:
        return len(self.player_names)

    def _seed(self, seed=None):
        if seed is None:
            seed = 1
        self._rng_seed = int(seed)
        self.rng = np.random.default_rng(self._rng_seed)

    def _primary_recipients(self) -> List[int]:
        recipients = []
        for agent_idx in range(self.num_agents):
            target_list = self.topology.get_recipients(agent_idx)
            recipients.append(target_list[0] if len(target_list) > 0 else agent_idx)
        return recipients

    def _target_order_for_agent(self, agent_idx: int) -> List[int]:
        primary = self._primary_recipients()[agent_idx]
        return [agent_idx, primary]

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        # Same shape contracts expected by BaseCoinRunner + CoinGameRunner.
        return spaces.Dict(
            {
                "dilemma": spaces.Box(
                    low=0.0, high=1.0, shape=(3, self.obs_h, self.obs_w), dtype=np.float32
                ),
                "reputation": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(4, self.obs_h, self.obs_w * 2),
                    dtype=np.float32,
                ),
                "dilemma_vf": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(5, self.obs_h, self.obs_w * 2),
                    dtype=np.float32,
                ),
                "reputation_vf": spaces.Box(
                    low=0.0, high=1.0, shape=(5, self.obs_h, self.obs_w), dtype=np.float32
                ),
            }
        )

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        dilemma_n = self.mp_env.action_space(self.player_names[0]).n
        return spaces.Dict(
            {
                "dilemma": spaces.Discrete(dilemma_n),
                "reputation": spaces.Discrete(2),
            }
        )

    def _reset_bookkeeping(self):
        self.agents = self.possible_agents[:]
        self.agent_selection = self._agent_selector.reset()
        self._cumulative_rewards = {name: 0.0 for name in self.agents}
        self.rewards = {name: 0.0 for name in self.agents}
        self.terminations = {name: False for name in self.agents}
        self.truncations = {name: False for name in self.agents}
        self.infos = {name: {} for name in self.agents}

        self.current_dilemma_action = [0 for _ in range(self.num_agents)]
        self.current_reputation_action = [
            np.zeros((2,), dtype=np.float32) for _ in range(self.num_agents)
        ]
        self._reputation = np.full((self.num_agents, self.num_agents), 0.5, dtype=np.float32)
        np.fill_diagonal(self._reputation, 1.0)
        self._last_mp_termination = False
        self._last_mp_truncation = False

    def reset(self, seed=None, options="truncation"):
        if seed is not None:
            self._seed(seed)

        self._current_obs, _ = self.mp_env.reset(seed=self._rng_seed)
        self._current_rewards = {name: 0.0 for name in self.agents}
        self._reset_bookkeeping()

        if options == "truncation":
            self.steps = 0

        return self.observe_all()

    def _rgb_chw(self, agent_name: str) -> np.ndarray:
        rgb = self._current_obs[agent_name]["RGB"].astype(np.float32) / 255.0
        return np.transpose(rgb, (2, 0, 1))

    def _meta_scalar(self, agent_name: str) -> float:
        obs = self._current_obs[agent_name]
        meta_sum = 0.0
        for key in (
            "READY_TO_SHOOT",
            "COLLECTIVE_REWARD",
            "NUM_OTHERS_WHO_CLEANED_THIS_STEP",
        ):
            if key in obs:
                meta_sum += float(obs[key])
        return float(1.0 / (1.0 + np.exp(-meta_sum)))

    def observe_single(self, agent_name: str):
        agent_idx = self._index_map[agent_name]
        dilemma_obs = self._rgb_chw(agent_name)

        self_gray = dilemma_obs.mean(axis=0)
        meta = self._meta_scalar(agent_name)
        meta_plane = np.full((self.obs_h, self.obs_w), meta, dtype=np.float32)

        repu_views = []
        for target_idx in self._target_order_for_agent(agent_idx):
            target_name = self.player_names[target_idx]
            target_gray = self._rgb_chw(target_name).mean(axis=0)
            diff = np.abs(self_gray - target_gray)
            channels = np.stack([self_gray, target_gray, diff, meta_plane], axis=0)
            channels = np.repeat(channels[..., np.newaxis], 2, axis=-1)
            repu_views.append(channels.astype(np.float32))

        repu_obs = np.asarray(repu_views, dtype=np.float32)
        return {"dilemma_obs": dilemma_obs, "repu_obs": repu_obs}

    def observe_all(self):
        return [self.observe_single(agent_name) for agent_name in self.player_names]

    def _execute_dilemma_world_step(self):
        action_dict = {}
        for agent_idx, agent_name in enumerate(self.player_names):
            action = int(self.current_dilemma_action[agent_idx])
            action_dict[agent_name] = action
            self.world.agents[agent_idx].action.s = action

        obs, rewards, terminations, truncations, _ = self.mp_env.step(action_dict)
        self._current_obs = obs
        self._current_rewards = {name: float(rewards.get(name, 0.0)) for name in self.player_names}

        reward_array = np.asarray(
            [self._current_rewards[name] for name in self.player_names], dtype=np.float32
        )
        all_reward_array = reward_array.copy()
        background_reward_array = np.zeros((0,), dtype=np.float32)
        if self._latest_substrate_timestep is not None:
            all_reward_array = np.asarray(
                self._latest_substrate_timestep.reward, dtype=np.float32
            ).reshape(-1)
            if self._latest_background_timestep is not None:
                background_reward_array = np.asarray(
                    self._latest_background_timestep.reward, dtype=np.float32
                ).reshape(-1)
            elif all_reward_array.size >= reward_array.size:
                background_reward_array = all_reward_array[reward_array.size :].copy()
        for i, agent_name in enumerate(self.player_names):
            self.rewards[agent_name] = float(reward_array[i])
            self._cumulative_rewards[agent_name] += float(reward_array[i])

        self._last_mp_termination = bool(any(terminations.values()))
        self._last_mp_truncation = bool(any(truncations.values()))

        infos = {
            "agent_recipients_idx": np.asarray(self._primary_recipients(), dtype=np.int64),
            "step_rewards": reward_array.copy(),
            "all_step_rewards": all_reward_array.copy(),
            "average_reputation": np.mean(self._reputation, axis=0).astype(np.float32),
        }
        if background_reward_array.size > 0:
            infos["background_step_rewards"] = background_reward_array.copy()
        return self.observe_all(), reward_array, self._last_mp_termination, infos

    def _execute_reputation_world_step(self):
        for agent_idx in range(self.num_agents):
            action_vec = np.asarray(
                self.current_reputation_action[agent_idx], dtype=np.float32
            ).reshape(-1)
            order = self._target_order_for_agent(agent_idx)
            upper = min(len(order), len(action_vec))
            for local_idx in range(upper):
                target_idx = order[local_idx]
                self._reputation[agent_idx, target_idx] = np.clip(
                    action_vec[local_idx], 0.0, 1.0
                )

        infos = {
            "average_reputation": np.mean(self._reputation, axis=0).astype(np.float32),
            "own_coin_collected_repu": 0.0,
            "collected_other_coin_repu": 0.0,
        }
        return self.observe_all(), [], infos

    def _clear_rewards(self):
        self.rewards = {name: 0.0 for name in self.player_names}

    def step(self, action, action_type="reputaiton", move_step=True):
        current_idx = self._index_map[self.agent_selection]
        next_idx = (current_idx + 1) % self.num_agents
        self.agent_selection = self._agent_selector.next()

        if action_type == "reputaiton":
            action_vec = np.asarray(action, dtype=np.float32).reshape(-1)
            if action_vec.size < 2:
                padded = np.zeros((2,), dtype=np.float32)
                padded[: action_vec.size] = action_vec
                action_vec = padded
            elif action_vec.size > 2:
                action_vec = action_vec[:2]
            self.current_reputation_action[current_idx] = action_vec
        else:
            action_val = int(np.asarray(action).reshape(-1)[0])
            max_action = self.action_space(self.player_names[0])["dilemma"].n - 1
            self.current_dilemma_action[current_idx] = max(0, min(max_action, action_val))

        if next_idx == 0:
            truncation = False
            termination = False
            infos = {}

            if action_type == "reputaiton":
                obs_n, reward_n, infos = self._execute_reputation_world_step()
                infos["epsidoe_end"] = self.steps == self.max_cycles
            else:
                obs_n, reward_n, termination, infos = self._execute_dilemma_world_step()
                if move_step:
                    self.steps += 1

                if self.steps > self.max_cycles or self._last_mp_truncation:
                    truncation = True
                    infos["terminal_observation"] = obs_n
                    infos["cumulative_payoffs"] = list(self._cumulative_rewards.values())

                if self._last_mp_termination:
                    termination = True

            return obs_n, reward_n, termination, truncation, infos

        elif next_idx + 1 == self.num_agents:
            self._clear_rewards()

    def render(self, mode=None):
        render_mode = mode if mode is not None else self.render_mode
        if render_mode == "rgb_array":
            return self.mp_env.render()
        if render_mode == "human":
            self.mp_env.render()
            return None
        raise NotImplementedError(f"Render mode '{render_mode}' is not supported.")

    def close(self):
        for disposable in self._scenario_disposables:
            disposable.dispose()
        self._scenario_disposables.clear()
        self.mp_env.close()
