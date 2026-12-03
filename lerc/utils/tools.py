
import math
from typing import Callable, Union
from gymnasium import spaces
from torch.nn import functional as F
import numpy as np
import torch    


def delayed_linear_schedule(
    initial_value: float,
    final_value: float,
    delay_fraction: float = 0.0,
    reach_fraction: float = 1.0,
) -> Callable[[float], float]:
    """
    Schedule that holds ``initial_value`` for ``delay_fraction`` of training,
    then moves linearly to ``final_value`` by ``reach_fraction`` of training.
    The returned function takes progress_remaining, from 1 to 0.
    """
    if not 0.0 <= delay_fraction < reach_fraction <= 1.0:
        raise ValueError("Must satisfy 0 <= delay_fraction < reach_fraction <= 1.0")

    def func(progress_remaining: float) -> float:
        elapsed = 1.0 - progress_remaining
        if elapsed < delay_fraction:
            return initial_value
        if elapsed >= reach_fraction:
            return final_value
        linear_elapsed = (elapsed - delay_fraction) / (reach_fraction - delay_fraction)
        return initial_value + (final_value - initial_value) * linear_elapsed

    return func


def make_dilemma_train_freq_schedule(all_args) -> Callable[[float], float]:
    """
    Probability of updating the behaviour policy at a training iteration; the
    evaluation policy is updated otherwise. Both start with equal frequency and
    the behaviour policy is updated increasingly often as training progresses.
    """
    if all_args.dynamic_training:
        return delayed_linear_schedule(
            all_args.initial_dilemma_train_freq,
            all_args.dilemma_train_freq,
            all_args.dilemma_train_delay,
        )
    final_value = float(all_args.dilemma_train_freq)
    return lambda _progress_remaining: final_value


def extract_scenarios(input_string):
    """
    Extracts specific scenario names from the input string.

    Parameters:
    - input_string (str): The text to search for scenario names.

    Returns:
    - list: List of found scenario names.
    """
    scenarios= ['harvest', 'prisoner','matrix']
    for scenario in scenarios:
        if scenario in input_string.lower():
            return scenario
    return None



def round_up(number: float, decimals: int = 2) -> float:
    """
    Round a number up to a specified number of decimal places.

    :param number: The number to be rounded.
    :param decimals: The number of decimal places to round to (default is 2).
    :return: The rounded number.
    """
    if not isinstance(decimals, int):
        raise TypeError("Decimal places must be an integer")
    if decimals < 0:
        raise ValueError("Decimal places must be 0 or more")

    if decimals == 0:
        return math.ceil(number)
    else:
        factor = 10**decimals
        return math.ceil(number * factor) / factor

def t2n(x,reshape_dim_1=None,reshape_dim_2=None,reshape_dim_3=None):
    """
    Convert a tensor-like value into a NumPy array.
    """
    if torch.is_tensor(x):
        x=x.detach().cpu().numpy()
    else:
        x=np.asarray(x)
    if reshape_dim_3 is None:
        if reshape_dim_1 is not None and reshape_dim_2 is not None:
            x=x.reshape(reshape_dim_1,reshape_dim_2)
    else:
            x=x.reshape(reshape_dim_1,reshape_dim_2,reshape_dim_3)
    
    return x


def preprocess_obs(
    obs: torch.Tensor,
    observation_space: spaces.Space,
) -> Union[torch.Tensor, dict[str, torch.Tensor]]:
    if isinstance(observation_space, spaces.Box):
        return obs.float()
    if isinstance(observation_space, spaces.MultiDiscrete):
        # Tensor concatenation of one hot encodings of each Categorical sub-space
        return torch.cat(
            [
                F.one_hot(obs[_].long(), num_classes=dim).float()
                for _, dim in enumerate(observation_space.nvec)
            ],
            dim=-1,
        ).view(obs.shape[0], observation_space.nvec[0])
    elif isinstance(observation_space, spaces.Dict):
        # Do not modify by reference the original observation
        assert isinstance(obs, dict), f"Expected dict, got {type(obs)}"
        preprocessed_obs = {}
        for key, _obs in obs.items():
            preprocessed_obs[key] = preprocess_obs(_obs, observation_space[key])
        return preprocessed_obs
    elif isinstance(observation_space, spaces.Discrete):
        # One hot encoding and convert to float to avoid errors
        return F.one_hot(obs.long(), num_classes=int(observation_space.n)).float()
    elif isinstance(observation_space, spaces.MultiBinary):
        return obs.float()
    else:
        raise NotImplementedError(f"Preprocessing not implemented for {observation_space}")
    
