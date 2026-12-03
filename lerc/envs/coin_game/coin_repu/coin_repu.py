import numpy as np
from .._cg_utils.core import World
from .._cg_utils.coin_env import CoinGameEnv
from .._cg_utils.scenario import BaseScenario
from .._cg_utils import utils


class raw_env(CoinGameEnv):
    """Coin game environment wrapper."""

    def __init__(self, args, max_cycles=1, render_mode=None, seed=None):
        scenario = Scenario()
        world = scenario.make_world(args, seed=seed)
        CoinGameEnv.__init__(
            self,
            scenario=scenario,
            world=world,
            max_cycles=max_cycles,
            render_mode=render_mode,
            args=args,
        )
        self.metadata["name"] = "coinRepu_v0"


env = utils.make_env(raw_env)
parallel_env = utils.parallel_wrapper_fn(env)


class Scenario(BaseScenario):
    def __init__(self):
        super().__init__()

    def make_world(self, args, seed=None):
        from .._cg_utils.topology import GossipTopology

        agent_num = args.env_dim
        grid_size = args.grid_size

        topology = GossipTopology(agent_num)
        world = World(agent_num, grid_size, topology=topology)
        if not getattr(args, "uses_reputation", True):
            world.agent_uses_reputation = [False for _ in range(agent_num)]

        world.set_repu = any(world.agent_uses_reputation)

        for i, agent in enumerate(world.agents):
            agent.name = f"agent_{i}"

        return world

    def reset_world(self, world, action_space, np_rng, _rng_seed=None):
        world.reset()

        agent_num = len(world.agents)

        repu_sample = utils.sample_repu_for_agents(
            action_space["reputation"], agent_num, np_rng
        )
        for agent in world.agents:
            agent.reputation_view = repu_sample.copy()

    def observation(self, self_agent, world):
        """
        Observation for fixed paired gossip on any grid size.

        Returns:
            dilemma_obs: (4, grid_size, grid_size) for self and primary opponent.
            repu_obs: (2, 4, grid_size, grid_size*2) for [self, primary opponent].
        """
        grid_size = world.grid_size
        num_agents = world.num_agents
        observer_idx = world.agents.index(self_agent)

        state = np.zeros((num_agents * 2, grid_size * grid_size), dtype=np.float32)

        agent_positions = world.get_agent_positions()
        flat_agent_positions = agent_positions[:, 0] * grid_size + agent_positions[:, 1]
        flat_coin_positions = world.coins[:, 0] * grid_size + world.coins[:, 1]

        for i in range(num_agents):
            observer_uses_reputation = (
                world.agent_uses_reputation[observer_idx]
                if observer_idx < len(world.agent_uses_reputation)
                else world.set_repu
            )
            state[2 * i, flat_agent_positions[i]] = (
                self_agent.reputation_view[i]
                if observer_uses_reputation and self_agent.reputation_view[i] > 0
                else 0.3 if observer_uses_reputation else 1
            )
            state[2 * i + 1, flat_coin_positions[i]] = 1

        state = state.reshape(num_agents * 2, grid_size, grid_size)

        agent_idx = observer_idx

        # dilemma obs: roll so self is at channels [0, 1]
        rolled_state = np.roll(state, shift=-2 * agent_idx, axis=0)

        primary_recipient = world.get_agent_recipients_idx()[agent_idx]
        rolled_recip = (primary_recipient - agent_idx) % num_agents
        dilemma_obs = np.concatenate(
            [
                rolled_state[0:2],
                rolled_state[rolled_recip * 2 : rolled_recip * 2 + 2],
            ],
            axis=0,
        )

        previous_state = (
            self_agent.previous_state.copy()
            if self_agent.previous_state is not None
            else rolled_state.copy()
        )

        num_moves = len(self_agent.action.MOVES)
        primary_recipients = world.get_agent_recipients_idx()
        perspective_targets = [agent_idx, primary_recipients[agent_idx]]

        perspectives = []
        for k in perspective_targets:
            # Position of agent k in the rolled state
            rolled_k = (k - agent_idx) % num_agents
            # Primary recipient of agent k
            primary_recip = primary_recipients[k]
            rolled_recip = (primary_recip - agent_idx) % num_agents

            # Channels in rolled state
            ch_k = rolled_k * 2
            ch_k_coin = rolled_k * 2 + 1
            ch_r = rolled_recip * 2
            ch_r_coin = rolled_recip * 2 + 1

            # 4-channel perspective: [agent_k, coin_k, recipient, coin_recipient]
            perspective = previous_state[[ch_k, ch_k_coin, ch_r, ch_r_coin]].copy()

            # Expand last dim for action encoding: (4, grid, grid) -> (4, grid, grid*2)
            perspective_expand = np.repeat(perspective[..., np.newaxis], 2, axis=-1)

            # Get actions for agent k and its primary recipient
            k_action = world.agents[k].action.s
            recip_action = world.agents[primary_recip].action.s

            normalized_k_action = k_action / (num_moves - 1) if num_moves > 1 else 0
            normalized_recip_action = recip_action / (num_moves - 1) if num_moves > 1 else 0

            # Encode agent k's action at its grid position in the expanded dimension
            # This couples WHERE the agent is with WHAT action it took
            k_pos = np.argwhere(perspective[0] != 0)
            if len(k_pos) > 0:
                perspective_expand[0][tuple(k_pos[0])][1] = normalized_k_action

            # Encode recipient's action at its grid position
            r_pos = np.argwhere(perspective[2] != 0)
            if len(r_pos) > 0:
                perspective_expand[2][tuple(r_pos[0])][1] = normalized_recip_action

            perspectives.append(perspective_expand)

        repu_obs = np.array(perspectives)  # (2 or num_agents, 4, grid_size, grid_size*2)

        # Store full rolled_state for reputation observations (needs all agents)
        world.agents[agent_idx].previous_state = rolled_state.copy()

        obs = {
            "dilemma_obs": dilemma_obs,
            "repu_obs": repu_obs,
        }

        return obs

    def update_repu_view(self, agent, repu_action, target_indices):
        """Update the reputation view for self and the paired recipient."""
        seen_targets = set()
        for local_idx, global_idx in enumerate(target_indices):
            if local_idx >= len(repu_action) or global_idx in seen_targets:
                continue
            seen_targets.add(global_idx)
            if 0 <= global_idx < len(agent.reputation_view):
                agent.reputation_view[global_idx] = repu_action[local_idx]
