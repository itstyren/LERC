import os
import shutil
import time
from tensorboardX import SummaryWriter
import torch
import numpy as np
from typing import Optional
from stable_baselines3.common.utils import (
    set_random_seed,
)
from gymnasium import spaces
from lerc.utils.sepereated_buffer import CustomRolloutBuffer
from lerc.utils.tools import make_dilemma_train_freq_schedule
from collections import deque
from typing import Any
from stable_baselines3.common.preprocessing import get_obs_shape

try:
    import wandb
except ImportError:
    wandb = None


class BaseCoinRunner(object):
    """
    Base class for all runners
    """

    def __init__(self, config):
        # pass the configuration
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_env=config["eval_env"]
        self.device = config["device"]
        self.num_agents = config["num_agents"]

        if self.envs is not None:
            self.observation_space = self.envs.observation_space
            self.action_space = self.envs.action_space
            self.max_dilemma_action_value=self.action_space['dilemma'].n-1
            self.n_envs = self.envs.num_envs

        # setting from cli arguments
        self._total_timesteps = self.all_args.total_timesteps  # the total train steps
        self.episode_length = self.all_args.episode_length
        self.use_wandb = self.all_args.use_wandb
        self.use_render = self.all_args.use_render
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.exp_name = self.all_args.exp_name
        self.substrate_name = self.all_args.substrate_name
        self.n_steps = self.all_args.n_steps
        self.d_minibatch_size = self.all_args.d_mini_batch
        self.r_minibatch_size = self.all_args.r_mini_batch
        self.num_recipients = None
        

        # interval
        self._save_interval = self.all_args.save_interval
        self._log_interval = self.all_args.log_interval
        self._render_interval = self.all_args.render_interval


        self.ep_info_buffer = None  # type: Optional[deque]
        self.dilemma_train_info_buffer = None  # type: Optional[deque]
        self.repu_train_info_buffer = None  # type: Optional[deque]
        # Stores mean-agent episode total rewards for completed episodes
        self._ep_reward_buffer: deque = deque(maxlen=100)
        self._episode_rewards_accum: Optional[np.ndarray] = None

        self._num_timesteps_at_start = 0
        self.num_timesteps = 0
        self.start_time = 0.0
        self.repu_train_times = 0

        self._last_repu_obs = None
        self._last_dilemma_obs = None
        self._last_episode_starts = None
        self._finish_first_dilemma = False

        # discount factor
        self.gamma = self.all_args.gamma

        # report environment configuration
        self.env_report()
        self._setup_logging(config)

        # dir
        self.model_dir = self.all_args.model_dir

        dilemma_learning_rate = self.all_args.dilemma_lr
        repu_learning_rate = self.all_args.repu_lr

        self.repu_n_epochs = self.all_args.repu_n_epochs
        self.dilemma_n_epochs = self.all_args.dilemma_n_epochs

        self.dilemma_train_freq_schedule = make_dilemma_train_freq_schedule(
            self.all_args
        )

        self.set_random_seed(self.all_args.seed)

        self.method = "LERC"
        self.reputation_model = getattr(self.all_args, "reputation_model", "attention")
        self.fixed_norm_patterns = {
            "SJ": [[0.0, 1.0], [1.0, 0.0]],
            "IS": [[1.0, 0.0], [1.0, 0.0]],
            "SH": [[0.0, 0.0], [1.0, 0.0]],
            "SS": [[1.0, 1.0], [1.0, 0.0]],
            "random": [],
        }
        self.agent_methods = self._resolve_agent_methods()
        self.agent_uses_reputation = self._resolve_agent_uses_reputation()
        self.agent_reputation_models = self._resolve_agent_reputation_models()
        self.agent_policy_architectures = self._resolve_agent_policy_architectures()
        uses_learned_reputation = self.reputation_model in ("RL", "attention")
        self.agent_has_learned_reputation = [
            uses_learned_reputation for _ in range(self.num_agents)
        ]
        self.agent_norm_types = [
            self.reputation_model if uses_learned_reputation else None
            for _ in range(self.num_agents)
        ]

        self._setup_model(dilemma_learning_rate, repu_learning_rate)

        if self.model_dir is not None:
            self.restore()

        self.dilemma_value_flag = self.all_args.dilemma_value_flag

        self.norm_pattern = self._resolve_reputation_pattern(self.reputation_model)


    def env_report(self):
        """
        Print the observation and action space of the environment
        """
        if getattr(self.all_args, "suppress_env_report", False):
            return
        print("====== Environment Configuration ======")
        print("observation_space: ", self.observation_space)
        print("action_space: ", self.action_space)
        print("=" * 40)

    def _setup_logging(self, config):
        """
        Setup logging for the training process
        """
        if self.use_wandb:
            if wandb is None:
                raise ImportError(
                    "wandb import failed, but use_wandb=True. "
                    "Disable wandb or repair the wandb installation."
                )
            self.save_dir = str(wandb.run.dir)
            self.run_dir = str(wandb.run.dir)
            self.logger = None
            self.gif_dir = str(self.run_dir + "/gifs")
            self.plot_dir = str(self.run_dir + "/plots")

        else:
            #  Configure directories for logging and saving models manually
            self.run_dir = config["run_dir"]
            self.log_dir = str(self.run_dir / "logs")
            if not os.path.exists(self.log_dir):
                os.makedirs(self.log_dir)
            self.logger = SummaryWriter(self.log_dir)
            self.save_dir = str(self.run_dir / "models")
            if not os.path.exists(self.save_dir):
                os.makedirs(self.save_dir)
            self.gif_dir = str(self.run_dir / "gifs")
            self.plot_dir = str(self.run_dir / "plots")

        if not os.path.exists(self.gif_dir):
            os.makedirs(self.gif_dir)

        if not os.path.exists(self.plot_dir):
            os.makedirs(self.plot_dir)

        # training start time
        self.start_time = time.time_ns()

        if self.ep_info_buffer is None:
            self.ep_info_buffer = deque(maxlen=self.episode_length)
        if (
            self.dilemma_train_info_buffer is None
        ):  # only store the one training info, but all agents
            self.dilemma_train_info_buffer = deque(maxlen=self.num_agents)
        if self.repu_train_info_buffer is None:
            self.repu_train_info_buffer = deque(maxlen=self.num_agents)

    def _resolve_agent_methods(self):
        return [self.method for _ in range(self.num_agents)]

    def _resolve_agent_uses_reputation(self):
        return [True for _ in range(self.num_agents)]

    def _resolve_agent_reputation_models(self):
        return [self.reputation_model for _ in range(self.num_agents)]

    def _resolve_reputation_pattern(self, reputation_model):
        if reputation_model in ("RL", "attention"):
            return reputation_model
        return self.fixed_norm_patterns.get(reputation_model, reputation_model)

    def _resolve_agent_policy_architectures(self):
        configured = getattr(self.all_args, "agent_policy_architectures", None)
        default_architecture = {
            "features_dim": int(self.all_args.features_dim),
            "gru_hidden_size": int(self.all_args.gru_hidden_size),
        }
        if configured is None:
            return [default_architecture.copy() for _ in range(self.num_agents)]
        if len(configured) != self.num_agents:
            raise ValueError(
                "agent_policy_architectures must match env_dim/num_agents: "
                f"expected {self.num_agents}, got {len(configured)}"
            )

        resolved_architectures = []
        for agent_idx, architecture in enumerate(configured):
            if architecture is None:
                resolved_architectures.append(default_architecture.copy())
                continue
            if not isinstance(architecture, dict):
                raise ValueError(
                    "Each entry in agent_policy_architectures must be a dict or None, "
                    f"got {type(architecture).__name__} for agent index {agent_idx}."
                )

            try:
                features_dim = int(
                    architecture.get("features_dim", default_architecture["features_dim"])
                )
                gru_hidden_size = int(
                    architecture.get(
                        "gru_hidden_size", default_architecture["gru_hidden_size"]
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "agent_policy_architectures entries must define integer "
                    f"features_dim/gru_hidden_size values for agent index {agent_idx}."
                ) from exc

            resolved_architectures.append(
                {
                    "features_dim": features_dim,
                    "gru_hidden_size": gru_hidden_size,
                }
            )

        return resolved_architectures

    def _agent_uses_plain_dilemma_value(self, agent_idx):
        return False

    def _resolve_dilemma_components(self, agent_method):
        if agent_method != "LERC":
            raise ValueError(f"Unsupported coin agent method: {agent_method}")
        from lerc.algorithm.lerc.action.policy import DilemmaCnnPolicy
        from lerc.algorithm.lerc.action.trainer import Dilemma as DilemmaTrainAlgo

        return DilemmaCnnPolicy, DilemmaTrainAlgo

    def _checkpoint_metadata(self, agent_idx):
        return {
            "method": "LERC",
            "reputation_model": self.reputation_model,
            "uses_reputation": True,
        }

    def _setup_model(self, dilemma_learning_rate, repu_learning_rate):
        """
        Setup the model for training
        """
        if self.reputation_model == "RL":
            from lerc.algorithm.lerc.reputation.rl.policy import (
                ReputationCnnPolicy as RLReputationCnnPolicy,
            )
            from lerc.algorithm.lerc.reputation.rl.trainer import (
                Reputation as RLReputationTrainAlgo,
            )
        elif self.reputation_model == "attention":
            from lerc.algorithm.lerc.reputation.attention.trainer import (
                RepuAttention as AttentionReputationTrainAlgo,
            )

            AttentionReputationCnnPolicy = self._get_attention_reputation_policy_class()

        self._lr2_reputation_scores = None

        self.repu_trainers = []
        self.repu_buffers = []
        self.dilemma_trainers = []
        self.dilemma_buffers = []
        for agent_idx in range(self.num_agents):
            agent_architecture = self.agent_policy_architectures[agent_idx]
            features_extractor_kwargs = dict(
                features_dim=agent_architecture["features_dim"],
                gru_hidden_size=agent_architecture["gru_hidden_size"],
            )
            repu_policy_kwargs = dict(
                net_arch=self.all_args.repu_net_arch,
                vf_observation_space=self.observation_space["reputation_vf"],
                share_features_extractor=False,
                features_extractor_kwargs=features_extractor_kwargs,
            )
            DilemmaCnnPolicy, DilemmaTrainAlgo = self._resolve_dilemma_components(
                self.agent_methods[agent_idx]
            )
            dilemma_policy_kwargs = dict(
                net_arch=self.all_args.dilemma_net_arch,
                vf_observation_space=self.observation_space["dilemma_vf"],
                share_features_extractor=False,
                features_extractor_kwargs=features_extractor_kwargs,
            )

            if self.agent_has_learned_reputation[agent_idx]:
                if self.reputation_model == "RL":
                    reputation_train_algo = RLReputationTrainAlgo
                    reputation_policy_class = RLReputationCnnPolicy
                else:
                    reputation_train_algo = AttentionReputationTrainAlgo
                    reputation_policy_class = AttentionReputationCnnPolicy

                self.repu_trainers.append(
                    reputation_train_algo(
                        all_args=self.all_args,
                        logger=self.logger,
                        env=self.envs,
                        sub_env="reputation",
                        policy_class=reputation_policy_class,
                        policy_kwargs=repu_policy_kwargs,
                        learning_rate=repu_learning_rate,
                        ent_coef=self.all_args.repu_ent_coef,
                        n_epochs=self.repu_n_epochs,
                        n_steps=self.n_steps,
                        batch_size=self.r_minibatch_size,
                        normalize_advantage=True,
                        device=self.device,
                    )
                )
            else:
                self.repu_trainers.append(None)
            trainer_kwargs = {
                "all_args": self.all_args,
                "logger": self.logger,
                "env": self.envs,
                "sub_env": "dilemma",
                "policy_class": DilemmaCnnPolicy,
                "policy_kwargs": dilemma_policy_kwargs,
                "learning_rate": dilemma_learning_rate,
                "ent_coef": self.all_args.dilemma_ent_coef,
                "n_epochs": self.dilemma_n_epochs,
                "n_steps": self.n_steps,
                "batch_size": self.d_minibatch_size,
                "normalize_advantage": True,
                "device": self.device,
            }
            
            self.dilemma_trainers.append(DilemmaTrainAlgo(**trainer_kwargs))

        self.dilemma_rollout_buffer_class = CustomRolloutBuffer
        self.repu_rollout_buffer_class = CustomRolloutBuffer

        repu_obs_shape = get_obs_shape(self.observation_space["reputation"])
        repu_obs_shape = self.reshape_with_best_split(repu_obs_shape)
        dilemma_value_obs_shape = get_obs_shape(self.observation_space["dilemma_vf"]) 
        dilemma_value_obs_shape= self.reshape_with_best_split(dilemma_value_obs_shape)
        repu_target_count = 2

        

        for agent_idx in range(self.num_agents):
            gae_lambda = getattr(self.all_args, "gae_lambda", 0.95)
            self.dilemma_buffers.append(
                self.dilemma_rollout_buffer_class(
                    self.all_args.n_steps,
                    self.observation_space["dilemma"],
                    self.action_space["dilemma"],
                    self.device,
                    gae_lambda=gae_lambda,
                    gamma=self.gamma,
                    n_envs=self.n_envs,
                    num_recipients=self.num_recipients,
                    num_agents=self.num_agents,
                    buffer_type="dilemma",
                    use_collective_targets=False,
                    last_repu_obs_shape=repu_obs_shape,
                    buffer_index=agent_idx,
                    repu_target_count=repu_target_count,
                    
                )
            )
            if self.agent_has_learned_reputation[agent_idx]:
                self.repu_buffers.append(
                    self.repu_rollout_buffer_class(
                        self.all_args.n_steps,
                        spaces.Box(0,1,shape=repu_obs_shape),
                        self.action_space["reputation"],
                        self.device,
                        gae_lambda=gae_lambda,
                        gamma=self.gamma,
                        n_envs=self.n_envs,
                        num_recipients=self.num_recipients,
                        num_agents=self.num_agents,
                        buffer_type="reputation",
                        norm_type=self.reputation_model,
                        last_repu_obs_shape=repu_obs_shape,
                        last_dilemma_vale_obs_shape=dilemma_value_obs_shape,
                        buffer_index=agent_idx,
                        repu_target_count=repu_target_count,
                    )
                )
            else:
                self.repu_buffers.append(None)
        print("Model setup complete")

    def _get_attention_reputation_policy_class(self):
        from lerc.algorithm.lerc.reputation.attention.policy import (
            CnnGRUMultiHeadReputationPolicy,
        )

        return CnnGRUMultiHeadReputationPolicy

    def set_random_seed(self, seed: Optional[int] = None) -> None:
        """
        Set the seed of the pseudo-random generators
        (python, numpy, pytorch, gym, action_space)

        :param seed:
        """
        set_random_seed(seed, using_cuda=self.device.type == torch.device("cuda").type)
        self.action_space.seed(seed)
    
    def reshape_with_best_split(self,shape):
        *head, last = shape
        # Coin-like visual encodings reserve a trailing size-2 slot for
        # action/value annotations. Preserve that contract for downstream logic.
        if last % 2 == 0:
            return tuple(head + [last // 2, 2])
        factors = [(i, last // i) for i in range(1, int(last**0.5)+1) if last % i == 0]
        best_pair = min(factors, key=lambda x: abs(x[0] - x[1]))
        # Sort to have larger dimension first if desired
        best_pair = tuple(sorted(best_pair, reverse=True))
        return tuple(head + list(best_pair))


    def run(self):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def _prune_old_checkpoints(self, checkpoints_root: str, keep_latest: int) -> None:
        """Keep only the latest N episode_* checkpoint folders."""
        if keep_latest <= 0 or not os.path.isdir(checkpoints_root):
            return

        checkpoint_dirs = []
        for entry in os.listdir(checkpoints_root):
            path = os.path.join(checkpoints_root, entry)
            if not os.path.isdir(path) or not entry.startswith("episode_"):
                continue
            try:
                episode_idx = int(entry.split("_")[-1])
            except ValueError:
                continue
            checkpoint_dirs.append((episode_idx, path))

        if len(checkpoint_dirs) <= keep_latest:
            return

        checkpoint_dirs.sort(key=lambda item: item[0], reverse=True)
        for _, stale_dir in checkpoint_dirs[keep_latest:]:
            shutil.rmtree(stale_dir)
            print(f"Pruned old checkpoint directory {stale_dir}")
    
    def save_model(
        self,
        checkpoint_episode: Optional[int] = None,
        save_latest: bool = True,
    ):
        """
        Save latest policies for all agents and optionally a historical checkpoint.

        :param checkpoint_episode: episode index for checkpoint folder naming.
        :param save_latest: whether to save/update flat latest files in self.save_dir.
        """
        checkpoint_dir = None
        checkpoints_root = None
        if checkpoint_episode is not None:
            checkpoints_root = os.path.join(self.save_dir, "checkpoints")
            checkpoint_dir = os.path.join(
                checkpoints_root,
                f"episode_{int(checkpoint_episode):06d}",
            )
            os.makedirs(checkpoint_dir, exist_ok=True)

        for i in range(self.num_agents):
            # Save Dilemma Policy
            dilemma_policy = self.dilemma_trainers[i].policy
            checkpoint_metadata = self._checkpoint_metadata(i)
            if save_latest:
                dilemma_path = os.path.join(self.save_dir, f"dilemma_agent_{i}.pt")
                torch.save({
                    'policy_state_dict': dilemma_policy.state_dict(),
                    'optimizer_state_dict': dilemma_policy.optimizer.state_dict(),
                    'metadata': checkpoint_metadata,
                }, dilemma_path)
                print(f"Saved Dilemma policy for agent {i} to {dilemma_path}")

            if checkpoint_dir is not None:
                checkpoint_dilemma_path = os.path.join(
                    checkpoint_dir, f"dilemma_agent_{i}.pt"
                )
                torch.save(
                    {
                        "policy_state_dict": dilemma_policy.state_dict(),
                        "optimizer_state_dict": dilemma_policy.optimizer.state_dict(),
                        "metadata": checkpoint_metadata,
                    },
                    checkpoint_dilemma_path,
                )
                print(
                    f"Saved checkpoint Dilemma policy for agent {i} "
                    f"to {checkpoint_dilemma_path}"
                )

            # Save Reputation Policy
            repu_trainer = self.repu_trainers[i]
            if repu_trainer is None:
                continue
            repu_policy = repu_trainer.policy
            if save_latest:
                repu_path = os.path.join(self.save_dir, f"reputation_agent_{i}.pt")
                torch.save({
                    'policy_state_dict': repu_policy.state_dict(),
                    'optimizer_state_dict': repu_policy.optimizer.state_dict(),
                    'metadata': checkpoint_metadata,
                }, repu_path)
                print(f"Saved Reputation policy for agent {i} to {repu_path}")

            if checkpoint_dir is not None:
                checkpoint_repu_path = os.path.join(
                    checkpoint_dir, f"reputation_agent_{i}.pt"
                )
                torch.save(
                    {
                        "policy_state_dict": repu_policy.state_dict(),
                        "optimizer_state_dict": repu_policy.optimizer.state_dict(),
                        "metadata": checkpoint_metadata,
                    },
                    checkpoint_repu_path,
                )
                print(
                    f"Saved checkpoint Reputation policy for agent {i} "
                    f"to {checkpoint_repu_path}"
                )

        if checkpoint_dir is not None and checkpoints_root is not None:
            all_args = getattr(self, "all_args", None)
            keep_latest = int(getattr(all_args, "checkpoint_keep_latest", 10))
            self._prune_old_checkpoints(checkpoints_root, keep_latest)


    def load_model(self):
        """
        Load the Dilemma and Reputation policies and their optimizers for all agents.
        """
        for i in range(self.num_agents):
            # Load Dilemma Policy
            dilemma_policy = self.dilemma_trainers[i].policy
            dilemma_path = os.path.join(self.model_dir, f"dilemma_agent_{i}.pt")
            if os.path.exists(dilemma_path):
                checkpoint = torch.load(dilemma_path, map_location=self.device, weights_only=True)
                dilemma_policy.load_state_dict(checkpoint['policy_state_dict'])
                dilemma_policy.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                dilemma_policy.set_training_mode(False)
                print(f"Loaded Dilemma policy for agent {i} from {dilemma_path}")
            else:
                print(f"[Warning] No Dilemma model found for agent {i} at {dilemma_path}")

            # Load Reputation Policy
            repu_trainer = self.repu_trainers[i]
            if repu_trainer is None:
                continue
            repu_policy = repu_trainer.policy
            repu_path = os.path.join(self.model_dir, f"reputation_agent_{i}.pt")
            if os.path.exists(repu_path):
                checkpoint = torch.load(repu_path, map_location=self.device,weights_only=True)
                repu_policy.load_state_dict(checkpoint['policy_state_dict'])
                repu_policy.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                repu_policy.set_training_mode(False)
                print(f"Loaded Reputation policy for agent {i} from {repu_path}")
            else:
                print(f"[Warning] No Reputation model found for agent {i} at {repu_path}")
        print("Model loading complete")
        print('=' * 40)

    
    def restore(self):
        """
        Automatically called if model_dir is provided.
        """
        if self.model_dir is not None:
            print("Restoring models from:", self.model_dir)
            self.load_model()


    def _update_current_progress_remaining(
        self, num_timesteps: int, total_timesteps: int
    ) -> None:
        """
        Compute current progress remaining (starts from 1 and ends to 0)

        :param num_timesteps: current number of timesteps
        :param total_timesteps:
        """
        return 1.0 - float(num_timesteps) / float(total_timesteps)

    def _update_info_buffer(self, infos: list[dict[str, Any]]) -> None:
        """
        Retrieve env info and store it in the buffer
        """
        assert self.ep_info_buffer is not None, "self.ep_info_buffer is None"

        for idx, info in enumerate(infos):
            self.ep_info_buffer.extend([info])

    def print_episode_stats(self, logger_info):
        """
        Print the stats of the episode
        """
        print("-" * 44)
        print("| Reward/ {:>32} |".format(" " * 10))
        print(
            "|    Average Rewards  {:>20.3f} |".format(
                logger_info["results/episode_rewards"]
            )
        )
        # Reputation
        print("| Reputation/ {:>29}|".format(" " * 10))
        print(
            "|    Average Repu  {:>23.3f} |".format(
                logger_info["reputation/average_reputation"]
            )
        )
        print(
            "|    Collected Repu  {:>21.3f} |".format(
                logger_info["reputation/own_coin_collected_repu"]
            )
        )
        print(
            "|    Taken Repu  {:>25.3f} |".format(
                logger_info["reputation/collected_other_coin_repu"]
            )
        )
        if self.dilemma_train_info_buffer:
            print("| Dilemma Train/ {:>26}|".format(" " * 10))
            print(
                "|    Dilemma n_updates  {:>18.0f} |".format(
                    logger_info["dilemma_train/n_updates"]
                )
            )
            print(
                "|    Dilemma train_freq  {:>17.3f} |".format(
                    logger_info["time/dilemma_train_freq"]
                )
            )
            print(
                "|    Dilemma Entroy  {:>21.3f} |".format(
                    logger_info["dilemma_train/entropy_coef"]
                )
            )
            print(
                "|    Dilemma Policy Loss  {:>16.3f} |".format(
                    logger_info["dilemma_train/policy_loss"]
                )
            )
            print(
                "|    Average Dilemma Loss  {:>15.3f} |".format(
                    logger_info["dilemma_train/loss"]
                )
            )
            print(
                "|    Explained Variance  {:>17.3f} |".format(
                    logger_info["dilemma_train/explained_variance"]
                )
            )
        if self.repu_train_info_buffer:
            print("| Repu Train/ {:>29}|".format(" " * 10))
            print(
                "|    Repu n_updates  {:>21.0f} |".format(
                    logger_info["repu_train/n_updates"]
                )
            )
            print(
                "|    Repu Entroy  {:>24.3f} |".format(
                    logger_info["repu_train/entropy_coef"]
                )
            )
            print(
                "|    Repu Policy Loss  {:>19.3f} |".format(
                    logger_info["repu_train/policy_gradient_loss"]
                )
            )
            print(
                "|    Average Repu Loss  {:>18.3f} |".format(
                    logger_info["repu_train/loss"]
                )
            )
        # Environment
        print("| Environment/ {:>28}|".format(" " * 10))
        print(
            "|    Episode Collected Coins  {:>12.3f} |".format(
                logger_info["results/coins_collected_episode"]
            )
        )
        print(
            "|    Episode Own Coins  {:>18.3f} |".format(
                logger_info["results/own_coin_collected_episode"]
            )
        )
        print(
            "|    Episode Others Coins  {:>15.3f} |".format(
                logger_info["results/coin_taken_by_others_episode"]
            )
        )
        print(
            "|    Own Coins Proportion  {:>15.3f} |".format(
                logger_info["results/own_coin_proportion"]
            )
        )
        print("-" * 44, "\n")

    def log_metrics(self, logging_infos,iteration_episode):
        """
        Log episode info.
        :param logging_infos: (dict) information about episode update.
        :param total_num_steps: (int) total number of training env steps.
        """
        if self.use_wandb:
            wandb.log({**logging_infos, "Steps": self.num_timesteps})

    def log_video(self, video_path, iteration_episode):
        """
        Log video to wandb with custom step tracking.
        """
        if self.use_wandb:
            wandb.log({
                "render_video": wandb.Video(video_path, format="mp4"),
                "Episodes": iteration_episode
            })
