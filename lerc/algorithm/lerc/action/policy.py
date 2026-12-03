from lerc.algorithm.core.base_policy import basePolicy
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.type_aliases import Schedule
from typing import Any, Dict, Optional, Tuple, Type, Union
import torch.nn as nn
import torch.nn.functional as F
import torch
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    FlattenExtractor,
    MlpExtractor,
)
from lerc.algorithm.core.extractor import CnnGRUExtractor
from stable_baselines3.common.distributions import (
    BernoulliDistribution,
    CategoricalDistribution,
    DiagGaussianDistribution,
    Distribution,
    MultiCategoricalDistribution,
    StateDependentNoiseDistribution,
    make_proba_distribution,
)
from functools import partial
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule


class DilemmaPolicy(basePolicy):
    """
    Policy class for actor-critic algorithms (has both policy and value prediction).
    Used by A2C, PPO and the likes.

    :param observation_space: Observation space
    :param action_space: Action space
    :param lr_schedule: Learning rate schedule (could be constant)
    :param net_arch: The specification of the policy and value networks.
    :param activation_fn: Activation function
    :param ortho_init: Whether to use or not orthogonal initialization
    :param use_sde: Whether to use State Dependent Exploration or not
    :param log_std_init: Initial value for the log standard deviation
    :param full_std: Whether to use (n_features x n_actions) parameters
        for the std instead of only (n_features,) when using gSDE
    :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
        a positive standard deviation (cf paper). It allows to keep variance
        above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
    :param squash_output: Whether to squash the output using a tanh function,
        this allows to ensure boundaries when using gSDE.
    :param share_features_extractor: If True, the features extractor is shared between the policy and value networks.

    """

    def __init__(
        self,
        args,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: Optional[Union[list[int], dict[str, list[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        share_features_extractor: bool = True,
        optimizer_class: Type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        vf_observation_space: Optional[spaces.Space] = None,
    ) -> None:

        if optimizer_kwargs is None:
            optimizer_kwargs = {}
            # Small values to avoid NaN in Adam optimizer
            if optimizer_class == torch.optim.Adam:
                optimizer_kwargs["eps"] = 1e-5

        self.args = args
        self.vf_observation_space = vf_observation_space

        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            squash_output=squash_output,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )

        # Default network architecture, from stable-baselines
        if net_arch is None:
            if features_extractor_class == CnnGRUExtractor:
                net_arch = []
            else:
                net_arch = dict(pi=[64, 64], vf=[64, 64])

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.ortho_init = ortho_init

        # wether share the features extractor between the policy and value network
        self.share_features_extractor = share_features_extractor
        # get features extractor for actor and critic
        self.make_features_extractor()

        self.log_std_init = log_std_init
        dist_kwargs = None

        assert not (
            squash_output and not use_sde
        ), "squash_output=True is only available when using gSDE (use_sde=True)"
        # Keyword arguments for gSDE distribution
        if use_sde:
            dist_kwargs = {
                "full_std": full_std,
                "squash_output": squash_output,
                "use_expln": use_expln,
                "learn_features": False,
            }

        self.use_sde = use_sde
        self.dist_kwargs = dist_kwargs
        # Action distribution
        self.action_dist = make_proba_distribution(
            action_space, use_sde=use_sde, dist_kwargs=dist_kwargs
        )
        self._build(lr_schedule)

    def _build_mlp_extractor(self) -> None:
        """
        Create the policy and value networks.
        Part of the layers can be shared.
        """
        # Note: If net_arch is None and some features extractor is used,
        #       net_arch here is an empty list and mlp_extractor does not
        #       really contain any layers (acts like an identity module).
        self.mlp_extractor = MlpExtractor(
            [self.pi_features_dim, self.vf_features_dim],
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )

    def make_critic_extractor(self) -> BaseFeaturesExtractor:
        """Helper method to create a features extractor."""
        return self.features_extractor_class(
            self.vf_observation_space, **self.features_extractor_kwargs
        )

    def _build(self, lr_schedule: Schedule) -> None:
        """
        Create the networks and the optimizer.

        :param lr_schedule: Learning rate schedule
            lr_schedule(1) is the initial learning rate
        """
        self._build_mlp_extractor()
        latent_dim_pi = self.mlp_extractor.latent_dim_pi

        if isinstance(self.action_dist, DiagGaussianDistribution):
            self.action_net, self.log_std = self.action_dist.proba_distribution_net(
                latent_dim=latent_dim_pi, log_std_init=self.log_std_init
            )
        elif isinstance(
            self.action_dist,
            (
                CategoricalDistribution,
                MultiCategoricalDistribution,
                BernoulliDistribution,
            ),
        ):
            self.action_net = self.action_dist.proba_distribution_net(
                latent_dim=latent_dim_pi
            )
        else:
            raise NotImplementedError(f"Unsupported distribution '{self.action_dist}'.")

        self.value_net = nn.Linear(
            # self.mlp_extractor.latent_dim_vf, self.action_space.n,
            self.mlp_extractor.latent_dim_vf,
            1,
        )
        # Init weights: use orthogonal initialization
        # with small initial weight for the output
        if self.ortho_init:
            module_gains = {
                self.features_extractor: np.sqrt(2),
                self.mlp_extractor: np.sqrt(2),
                self.action_net: 0.01,
                self.value_net: 1,
            }

            del module_gains[self.features_extractor]
            module_gains[self.pi_features_extractor] = np.sqrt(2)
            module_gains[self.vf_features_extractor] = np.sqrt(2)

            for module, gain in module_gains.items():
                module.apply(partial(self.init_weights, gain=gain))

        # Setup optimizer with initial learning rate
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)  # type: ignore[call-arg]

    def init_weights(self, module: nn.Module, gain: float = 1) -> None:
        """
        Orthogonal initialization (used in PPO and A2C)
        """

    def forward(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """
        Forward pass in the actor network.

        :param obs: Observation
        :param deterministic: Whether to sample or use deterministic actions
        :return: action
        """
        act_features = self.extract_features(obs, features_type="pi")
        latent_pi = self.mlp_extractor.forward_actor(act_features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)

        values = []

        log_prob = distribution.log_prob(actions)

        return actions, values, log_prob

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor) -> Distribution:
        """
        Retrieve action distribution given the latent codes.

        :param latent_pi: Latent code for the actor
        :return: Action distribution
        """
        mean_actions = self.action_net(latent_pi)
        if isinstance(self.action_dist, DiagGaussianDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std)
        elif isinstance(self.action_dist, CategoricalDistribution):
            # Here mean_actions are the logits before the softmax
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, MultiCategoricalDistribution):
            # Here mean_actions are the flattened logits
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, BernoulliDistribution):
            # Here mean_actions are the logits (before rounding to get the binary actions)
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, StateDependentNoiseDistribution):
            return self.action_dist.proba_distribution(
                mean_actions, self.log_std, latent_pi
            )
        else:
            raise ValueError("Invalid action distribution")

    def _get_action_logits(self, latent_pi: torch.Tensor) -> Distribution:
        """
        Retrieve action distribution given the latent codes.

        :param latent_pi: Latent code for the actor
        :return: Action distribution
        """
        mean_actions = self.action_net(latent_pi)
        return F.softmax(mean_actions, dim=-1)

    def extract_features(  # type: ignore[override]
        self,
        obs: PyTorchObs,
        features_type: str = "pi",
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Preprocess the observation if needed and extract features.

        :param obs: Observation
        :param features_extractor: The features extractor to use. If None, then ``self.features_extractor`` is used.
        :return: The extracted features. If features extractor is not shared, returns a tuple with the
            features for the actor and the features for the critic.
        """
        if features_type == "pi":
            features_extractor = self.pi_features_extractor
            feature = super().extract_features(obs, features_extractor)
        else:
            features_extractor = self.vf_features_extractor
            feature = super().extract_features(obs, features_extractor)

        return feature

    def evaluate_actions(
        self, obs: PyTorchObs, actions: torch.Tensor, recipient_actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Evaluate actions according to the current policy,
        given the observations.

        :param obs: Observation
        :param actions: Actions
        :return: estimated value, log likelihood of taking those actions
            and entropy of the action distribution.
        """
        
        obs = obs.reshape(-1,*self.observation_space.shape)
        act_features = self.extract_features(obs, features_type="pi")

        latent_pi = self.mlp_extractor.forward_actor(act_features)
        distribution = self._get_action_dist_from_latent(latent_pi)



        log_prob = distribution.log_prob(actions)
        entropy = distribution.entropy()

        # if coin game env
        if self.action_space.n > 2:
            normalized_agent_actions = actions / (self.action_space.n - 1)
            normalized_recipients_actions = recipient_actions / (self.action_space.n - 1)
            num_agents = obs.shape[1] // 2
            critic_base = obs
            expected_vf_channels = self.vf_observation_space.shape[0]
            if expected_vf_channels > critic_base.shape[1]:
                h, w = obs.shape[-2], obs.shape[-1]
                self_plane = normalized_agent_actions.view(-1, 1, 1, 1).expand(-1, 1, h, w)
                if normalized_recipients_actions.dim() > 1:
                    recipient_scalar = normalized_recipients_actions.mean(
                        dim=1, keepdim=True
                    )
                else:
                    recipient_scalar = normalized_recipients_actions.view(-1, 1)
                recipient_plane = recipient_scalar.view(-1, 1, 1, 1).expand(
                    -1, 1, h, w
                )
                critic_base = torch.cat(
                    [critic_base, self_plane, recipient_plane], dim=1
                )
                if critic_base.shape[1] < expected_vf_channels:
                    pad = torch.zeros(
                        critic_base.shape[0],
                        expected_vf_channels - critic_base.shape[1],
                        h,
                        w,
                        device=critic_base.device,
                        dtype=critic_base.dtype,
                    )
                    critic_base = torch.cat([critic_base, pad], dim=1)
            critic_obs = critic_base.unsqueeze(-1).repeat(1, 1, 1, 1, 2)
            for b in range(obs.shape[0]):
                # Self action at channel 0
                agent_pos = torch.nonzero(obs[b, 0] > 0, as_tuple=False)
                if agent_pos.numel() > 0:
                    x, y = agent_pos[0]
                    critic_obs[b, 0, x, y, 1] = normalized_agent_actions[b]
                # All opponents' actions at channels 2, 4, 6, ...
                for opp_k in range(1, num_agents):
                    opp_channel = opp_k * 2
                    opp_pos = torch.nonzero(obs[b, opp_channel] > 0, as_tuple=False)
                    if opp_pos.numel() > 0:
                        x, y = opp_pos[0]
                        if normalized_recipients_actions.dim() > 1:
                            critic_obs[b, opp_channel, x, y, 1] = normalized_recipients_actions[b, opp_k - 1]
                        else:
                            critic_obs[b, opp_channel, x, y, 1] = normalized_recipients_actions[b]
            critic_obs = critic_obs.reshape(*critic_obs.shape[0:3], -1)
            



            # actions = F.one_hot(actions, num_classes=self.action_space.n).float()
            # recipient_actions = F.one_hot(recipient_actions, num_classes=self.action_space.n).float()
        else:
            actions = actions.view(-1, 1)
            recipient_actions = recipient_actions.view(-1, 1)

            critic_obs = torch.cat(
                [obs, actions, recipient_actions],
                dim=1,
            
            )

        vf_features = self.extract_features(critic_obs, features_type="vf")
        latent_vf = self.mlp_extractor.forward_critic(vf_features)
        values = self.value_net(latent_vf)

        # values=torch.gather(values, 1, actions.unsqueeze(1))
        return values, log_prob, entropy

    def predict_values(self, obs: PyTorchObs) -> torch.Tensor:
        """
        Get the estimated values according to the current policy given the observations.

        :param obs: Observation
        :return: the estimated values.
        """
        features = super().extract_features(obs, self.vf_features_extractor)
        latent_vf = self.mlp_extractor.forward_critic(features)

        return self.value_net(latent_vf)

    def evaluate_next_state(
        self, operated_obs, obs_to_predict_recipient_act, operacted_action
    ) -> torch.Tensor:
        with torch.no_grad():
            # Preprocess the observation if needed.
            pi_features = self.extract_features(
                obs_to_predict_recipient_act, features_type="pi"
            )
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            distribution = self._get_action_dist_from_latent(latent_pi)
            actions_prob = self._get_action_logits(latent_pi)
            recipient_actions = distribution.get_actions()
            counter_recipient_actions = 1 - recipient_actions
            # Extract the probabilities for recipient and counter actions
            recipient_probs = actions_prob.gather(
                1, recipient_actions.unsqueeze(1)
            ).squeeze(
                1
            )  # shape [N]
            counter_probs = actions_prob.gather(
                1, counter_recipient_actions.unsqueeze(1)
            ).squeeze(
                1
            )  # shape [N]

            # Stack the selected probs into shape [N, 2]
            selected_probs = torch.stack(
                [recipient_probs, counter_probs], dim=1
            )  # shape [N, 2]

            # selected_probs.reshape(-1, 2,2)
            _recipient_num = operated_obs.shape[-2]
            critic_obs = torch.cat(
                [
                    operated_obs,
                    operacted_action.view((-1, _recipient_num, 1)),
                    recipient_actions.view((-1, _recipient_num, 1)),
                ],
                dim=2,
            )


            # critic_obs = torch.cat(
            #     [
            #         operated_obs,
            #         operacted_action.view(-1, 1),
            #         recipient_actions.view(-1, 1),
            #     ],
            #     dim=1,
            # ).to(dtype=torch.float64)
            # critic_obs=obs
            values = self.predict_values(
                obs=critic_obs.reshape(-1, critic_obs.shape[-1])
            )
            # values=torch.gather(values, 1, operacted_action.unsqueeze(1))

            # make opposit recipent action
            critic_obs_revise = torch.cat(
                [
                    operated_obs,
                    operacted_action.view((-1, _recipient_num, 1)),
                    1 - recipient_actions.view((-1, _recipient_num, 1)),
                ],
                dim=2,
            ).to(dtype=torch.float64)

            values_revise = self.predict_values(
                obs=critic_obs_revise.reshape(-1, critic_obs_revise.shape[-1])
            )
            # values_revise=torch.gather(values_revise, 1, operacted_action.unsqueeze(1))
        return torch.cat([values, values_revise], dim=1), selected_probs


    def evaluate_next_state_coin(
        self, operated_obs, obs_to_predict_recipient_act, operacted_action
    ) -> torch.Tensor:
        with torch.no_grad():

            pi_features = self.extract_features(
                obs_to_predict_recipient_act, features_type="pi"
            )
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            distribution = self._get_action_dist_from_latent(latent_pi)
            actions_prob = self._get_action_logits(latent_pi)
            recipient_actions = distribution.get_actions()

            n_actions = self.action_space.n

            # Create a tensor of all possible actions.
            all_actions = torch.arange(
                n_actions, device=recipient_actions.device
            )  # [n_actions]

            # Expand recipient actions to compare with all actions
            recipient_act_exp = recipient_actions.unsqueeze(1)  # [batch_size, 1]

            # Broadcast and compare to create mask for all other actions
            mask = all_actions.unsqueeze(0) != recipient_act_exp  # [batch_size, n_actions]

            # Use the mask to select all actions except the actual one
            counter_recipient_actions = all_actions.expand(recipient_actions.shape[0], n_actions)[
                mask
            ].reshape(
                recipient_actions.shape[0], n_actions - 1
            )  # [batch_size, n_actions - 1]


            recipient_probs = actions_prob.gather(1, recipient_actions.unsqueeze(1)).squeeze(1)  # [batch_size]
            counter_probs = actions_prob.gather(
                1, counter_recipient_actions
            )  # [batch_size, n_actions - 1]
            # Flatten for distribution input

            # Optional: stack for further processing
            selected_probs = torch.cat(
                [recipient_probs.unsqueeze(1), counter_probs], dim=1
            )  # [batch_size, n_actions]

            selected_recipient_actions = torch.cat(
                [recipient_actions.unsqueeze(1), counter_recipient_actions], dim=1
            )  # [batch_size, n_actions]



            action_scale = max(n_actions - 1, 1)

            selected_recipient_actions = selected_recipient_actions / action_scale
            operacted_action = operacted_action / action_scale

            operated_obs_expand = operated_obs.unsqueeze(-1).repeat_interleave(2, dim=-1)
            all_possible_values = []
            expected_vf_channels = self.vf_observation_space.shape[0]
            
            for action_idx in range(n_actions):
                temp_obs = operated_obs_expand.clone()
                for batch_idx, recipient_action in enumerate(selected_recipient_actions):
                    agent_position = torch.nonzero(
                        operated_obs_expand[batch_idx][0].any(dim=-1), as_tuple=False
                    )
                    recipient_position = torch.nonzero(
                        operated_obs_expand[batch_idx][2].any(dim=-1), as_tuple=False
                    )
                    if agent_position.numel() > 0:
                        agent_coords = tuple(agent_position[0])
                    else:
                        agent_coords = (
                            operated_obs_expand.shape[-3] // 2,
                            operated_obs_expand.shape[-2] // 2,
                        )
                    if recipient_position.numel() > 0:
                        recipient_coords = tuple(recipient_position[0])
                    else:
                        recipient_coords = (
                            operated_obs_expand.shape[-3] // 2,
                            operated_obs_expand.shape[-2] // 2,
                        )
                    temp_obs[batch_idx][0][agent_coords][1] = operacted_action[batch_idx]
                    temp_obs[batch_idx][2][recipient_coords][1] = recipient_action[
                        action_idx
                    ]

                value_obs = temp_obs.reshape(*temp_obs.shape[:-2], -1)
                if value_obs.shape[1] < expected_vf_channels:
                    h, w = value_obs.shape[-2], value_obs.shape[-1]
                    self_plane = operacted_action.view(-1, 1, 1, 1).expand(-1, 1, h, w)
                    recipient_plane = selected_recipient_actions[:, action_idx].view(
                        -1, 1, 1, 1
                    ).expand(-1, 1, h, w)
                    value_obs = torch.cat([value_obs, self_plane, recipient_plane], dim=1)
                    if value_obs.shape[1] < expected_vf_channels:
                        pad = torch.zeros(
                            value_obs.shape[0],
                            expected_vf_channels - value_obs.shape[1],
                            h,
                            w,
                            device=value_obs.device,
                            dtype=value_obs.dtype,
                        )
                        value_obs = torch.cat([value_obs, pad], dim=1)

                all_possible_values.append(self.predict_values(value_obs).reshape(-1))
            
            all_possible_values = torch.stack(all_possible_values, dim=1)

        return all_possible_values, selected_probs



    def get_action_and_prob(
        self, obs: PyTorchObs, deterministic: bool = False
    ) -> torch.Tensor:
        """
        Get the action according to the current policy given the observations.

        :param obs: Observation
        :param deterministic: Whether to sample or use deterministic actions
        :return: action
        """
        with torch.no_grad():
            act_features = self.extract_features(obs, features_type="pi")
            latent_pi = self.mlp_extractor.forward_actor(act_features)
            distribution = self._get_action_dist_from_latent(latent_pi)
            actions_prob = self._get_action_logits(latent_pi)
            actions = distribution.get_actions(deterministic=deterministic)
        return actions, actions_prob



class DilemmaCnnPolicy(DilemmaPolicy):
    """
    Policy class for actor-critic algorithms (has both policy and value prediction).
    Used by A2C, PPO and the likes.

    :param observation_space: Observation space
    :param action_space: Action space
    :param lr_schedule: Learning rate schedule (could be constant)
    :param net_arch: The specification of the policy and value networks.
    :param activation_fn: Activation function
    :param ortho_init: Whether to use or not orthogonal initialization
    :param use_sde: Whether to use State Dependent Exploration or not
    :param log_std_init: Initial value for the log standard deviation
    :param full_std: Whether to use (n_features x n_actions) parameters
        for the std instead of only (n_features,) when using gSDE
    :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
        a positive standard deviation (cf paper). It allows to keep variance
        above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
    :param squash_output: Whether to squash the output using a tanh function,
        this allows to ensure boundaries when using gSDE.
    :param share_features_extractor: If True, the features extractor is shared between the policy and value networks.

    """

    def __init__(
        self,
        args,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: Optional[Union[list[int], dict[str, list[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: Type[BaseFeaturesExtractor] = CnnGRUExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        share_features_extractor: bool = True,
        optimizer_class: Type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        vf_observation_space: Optional[spaces.Space] = None,
    ):
        super().__init__(
            args,
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            ortho_init,
            use_sde,
            log_std_init,
            full_std,
            use_expln,
            squash_output,
            features_extractor_class,
            features_extractor_kwargs,
            share_features_extractor,
            optimizer_class,
            optimizer_kwargs,
            vf_observation_space,
        )
