from stable_baselines3.common.policies import BaseModel
from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from typing import Any, Optional, Union
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    FlattenExtractor,
)
from stable_baselines3.common.preprocessing import (
    is_image_space,
    maybe_transpose,
    preprocess_obs,
)
from stable_baselines3.common.utils import (
    is_vectorized_observation,
    obs_as_tensor,
)
import copy
from stable_baselines3.common.type_aliases import PyTorchObs

class baseMode(BaseModel):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        features_extractor_class: type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[dict[str, Any]] = None,
        features_extractor: Optional[BaseFeaturesExtractor] = None,
        normalize_images: bool = True,
        optimizer_class: type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            features_extractor,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
        )

    def obs_to_tensor(
        self,
        observation: Union[np.ndarray, dict[str, np.ndarray]],
        observation_type=None,
    ) -> tuple[PyTorchObs, bool]:
        """
        Convert an input observation to a PyTorch tensor that can be fed to a model.
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :return: The observation as PyTorch tensor
            and whether the observation is vectorized or not
        """
        vectorized_env = False
        observation_space = (
            self.vf_observation_space
            if observation_type == "value_pred"
            else self.observation_space
        )

        if isinstance(observation, dict):
            assert isinstance(
                observation_space, spaces.Dict
            ), f"The observation provided is a dict but the obs space is {observation_space}"
            # need to copy the dict as the dict in VecFrameStack will become a torch tensor
            observation = copy.deepcopy(observation)
            for key, obs in observation.items():
                obs_space = observation_space.spaces[key]
                if is_image_space(obs_space):
                    obs_ = maybe_transpose(obs, obs_space)
                else:
                    obs_ = np.array(obs)
                vectorized_env = vectorized_env or is_vectorized_observation(
                    obs_, obs_space
                )
                # Add batch dimension if needed
                observation[key] = obs_.reshape((-1, *observation_space[key].shape))  # type: ignore[misc]

        elif is_image_space(observation_space):
            # Handle the different cases for images
            # as PyTorch use channel first format
            observation = maybe_transpose(observation, observation_space)

        else:
            observation = np.array(observation)

        if not isinstance(observation, dict):
            # Dict obs need to be handled separately
            vectorized_env = is_vectorized_observation(observation, observation_space)
            # Add batch dimension if needed
            observation = observation.reshape((-1, *observation_space.shape))  # type: ignore[misc]

        obs_tensor = obs_as_tensor(observation, self.device)
        return obs_tensor, vectorized_env

    def create_features_extractor(self) -> BaseFeaturesExtractor:
        """
        Create a new features extractor.

        :return: The features extractor
        """
        return self.features_extractor_class(self.observation_space, **self.features_extractor_kwargs)
    

    def create_critic_extractor(self) -> BaseFeaturesExtractor:
        """Helper method to create a features extractor."""
        return self.features_extractor_class(
            self.vf_observation_space, **self.features_extractor_kwargs
        )

    def make_features_extractor(self) -> BaseFeaturesExtractor:
        """
        Helper method to create a features extractor.
        """
        if self.share_features_extractor:
            self.features_extractor=self.create_features_extractor()
            self.features_dim = self.features_extractor.features_dim
            self.pi_features_extractor = self.features_extractor
            self.vf_features_extractor = self.features_extractor
        else:
            self.pi_features_extractor = self.create_features_extractor()
            self.pi_features_dim = self.pi_features_extractor.features_dim

            self.vf_features_extractor = self.create_critic_extractor()
            self.vf_features_dim = self.vf_features_extractor.features_dim


    def extract_features(
        self, obs: torch.Tensor, features_extractor: BaseFeaturesExtractor
    ) -> torch.Tensor:
        """
        Preprocess the observation if needed and extract features.

         :param obs: The observation
         :param features_extractor: The features extractor to use.
         :return: The extracted features
        """
        preprocessed_obs = preprocess_obs(
            obs, self.observation_space, normalize_images=self.normalize_images
        )
        return features_extractor(preprocessed_obs)


class basePolicy(baseMode):
    def __init__(self, *args, squash_output: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._squash_output = squash_output

    def forward(self, obs, deterministic: bool = True):
        """
        Forward pass in all the models (actor and critic networks).

        :param obs: Observation
        :param deterministic: Whether to sample or use deterministic actions
        :return: action, value and log probability
        """
        raise NotImplementedError

    @staticmethod
    def init_weights(module: nn.Module, gain: float = 1) -> None:
        """
        Orthogonal initialization (used in PPO and A2C)
        """
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.orthogonal_(module.weight, gain=gain)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def predict(
        self,
        observation: Union[np.ndarray, dict[str, np.ndarray]],
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Optional[tuple[np.ndarray, ...]]]:
        """
        Get the policy action from an observation (and optional hidden state).
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :param deterministic: Whether or not to return deterministic actions.
        :return: the model's action and the next hidden state
            (used in recurrent policies)
        """
        # Switch to eval mode (this affects batch norm / dropout)
        self.set_training_mode(False)

        # Check for common mistake that the user does not mix Gym/VecEnv API
        # Tuple obs are not supported by SB3, so we can safely do that check
        if (
            isinstance(observation, tuple)
            and len(observation) == 2
            and isinstance(observation[1], dict)
        ):
            raise ValueError(
                "You have passed a tuple to the predict() function instead of a Numpy array or a Dict. "
                "You are probably mixing Gym API with SB3 VecEnv API: `obs, info = env.reset()` (Gym) "
                "vs `obs = vec_env.reset()` (SB3 VecEnv). "
                "See related issue https://github.com/DLR-RM/stable-baselines3/issues/1694 "
                "and documentation for more information: https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html#vecenv-api-vs-gym-api"
            )

        obs_tensor, vectorized_env = self.obs_to_tensor(observation)
