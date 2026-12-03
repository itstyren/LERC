from pettingzoo.utils.conversions import aec_to_parallel_wrapper
import numpy as np
from typing import Callable
import gymnasium


def make_env(raw_env):
    def env(args, **kwargs):
        env = raw_env(args, **kwargs)
        return env

    return env


def parallel_wrapper_fn(env_fn: Callable) -> Callable:
    def par_fn(args, **kwargs):
        env = env_fn(args, **kwargs)
        env = aec_to_parallel_wrapper(env)
        return env

    return par_fn


def sample_repu_for_agents(space, agent_num, rng):
    if isinstance(space, gymnasium.spaces.Discrete):
        return np.array(
            [float(rng.integers(low=0, high=space.n)) for _ in range(agent_num)]
        )

    elif isinstance(space, gymnasium.spaces.Box):
        low = space.low[0]
        high = space.high[0]
        return np.around(
            [rng.uniform(low=low, high=high) for _ in range(agent_num)], decimals=2
        )

    else:
        raise NotImplementedError(
            f"Sampling not implemented for space type: {type(space)}"
        )

def gen_connected_interaction_pairs(
    agents_list, num_recipients=1, call_times=0, seed=None
):
    """
    Generate donor-recipient pairs for each agent, ensuring exactly `num_recipients` connections for each.
    Allows self-loops to count multiple times if no valid recipients are available.

    Parameters:
    - agents_list (list): List of agents.
    - num_recipients (int): Number of recipient connections each agent should have.

    Returns:
    - agents_list (list): Each agent will have a 'recipients' attribute containing the list of connected agents.
    """
    _self_loops = 0
    rng_seed = None if seed is None else seed + call_times
    rng = np.random.default_rng(rng_seed)
    num_agents = len(agents_list)
    if num_recipients > num_agents:
        raise ValueError(
            "The number of recipients must not exceed the number of agents."
        )

    # Keep track of remaining connection slots for each agent
    remaining_slots = {i: num_recipients for i in range(num_agents)}

    # Initialize connections dictionary
    connections = {i: [] for i in range(num_agents)}

    # Generate connections
    for i in range(num_agents):
        while len(connections[i]) < num_recipients:
            possible_recipients = set(range(num_agents)) - ({i} | set(connections[i]))

            # Filter by remaining slots
            possible_recipients = {
                x for x in possible_recipients if remaining_slots[x] > 0
            }

            # If no valid recipients, allow self-loop
            if not possible_recipients:
                recipient = i
                _self_loops += 1
            else:
                recipient = int(rng.choice(list(possible_recipients)))

            connections[i].append(recipient)
            if recipient != i:
                connections[recipient].append(i)

            remaining_slots[i] -= 1
            if recipient != i and remaining_slots[recipient] > 0:
                remaining_slots[recipient] -= 1

    for agent_index, agent in enumerate(agents_list):
        agent.recipients = connections[agent_index]

    return _self_loops

