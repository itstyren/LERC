import gymnasium as gym
import torch as th
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CnnGRUExtractor(BaseFeaturesExtractor):
    """
    A CNN feature extractor followed by a GRU layer.
    Suitable for small image-like inputs and capturing temporal dependencies.

    :param observation_space: The observation space of the environment
    :param features_dim: Number of output features
    """

    def __init__(
        self,
        observation_space: gym.Space,
        features_dim: int = 16,
        gru_hidden_size: int = 16,
        gru_num_layers: int = 1,
        max_cnn_channels: int = 64,
        large_obs_pool_size: int = 4,
    ) -> None:
        assert isinstance(observation_space, spaces.Box), (
            "CoinsCnnGRUExtractor must be used with a gym.spaces.Box ",
            f"observation space, not {observation_space}",
        )
        super().__init__(observation_space, features_dim)

        n_input_channels = observation_space.shape[0]
        spatial_h = observation_space.shape[1]
        spatial_w = observation_space.shape[2] if len(observation_space.shape) > 2 else spatial_h

        # Scale CNN channels with map size, but cap for large visual inputs
        # (e.g. Melting Pot 88x88), otherwise per-agent models can OOM on GPU.
        cnn_channels = max(16, 16 * spatial_h // 3)
        cnn_channels = min(cnn_channels, max_cnn_channels)

        # CNN layers with padding=1 to preserve spatial dims
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, cnn_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(cnn_channels, cnn_channels, kernel_size=1, stride=1),
            nn.ReLU(),
        )

        # For large maps, avoid full flattening (which creates huge GRU input sizes).
        # Keep flatten behavior for small non-square maps used in grid coin-game.
        area = spatial_h * spatial_w
        if spatial_h == spatial_w:
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
        elif area <= 256:
            self.pool = nn.Flatten()
        else:
            self.pool = nn.Sequential(
                nn.AdaptiveAvgPool2d((large_obs_pool_size, large_obs_pool_size)),
                nn.Flatten(),
            )

        # Compute GRU input size dynamically
        with th.no_grad():
            sample_input = th.as_tensor(observation_space.sample()[None]).float()
            cnn_output = self.cnn(sample_input)
            pooled_output = self.pool(cnn_output)
            self.gru_input_size = pooled_output.shape[1]

        self.gru = nn.GRU(
            input_size=self.gru_input_size,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True
        )

        self.linear = nn.Sequential(
            nn.Linear(gru_hidden_size, features_dim),
            nn.ReLU()
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        cnn_out = self.cnn(observations)
        flat = self.pool(cnn_out)
        gru_input = flat.unsqueeze(1)  # seq_len = 1
        gru_out, _ = self.gru(gru_input)
        return self.linear(gru_out[:, -1, :])
