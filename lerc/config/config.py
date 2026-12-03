import argparse


REPUTATION_MODEL_CHOICES = ["attention", "RL", "IS", "SJ", "SS", "SH", "random"]
LEARNED_REPUTATION_MODELS = {"attention", "RL"}
RELEASE_PROJECT_NAME = "LERC"
FIXED_CHECKPOINT_KEEP_LATEST = 10
SUBSTRATE_CHOICES = [
    "commons_harvest__open",
    "matrix_game",
    "coin_game__grid",
]


def build_repu_net_arch(hidden_size):
    """Evaluation-policy widths: attention embedding/query/key/value/latent and a two-layer critic."""
    hidden_size = int(hidden_size)
    return {
        "embed": [hidden_size],
        "query": [hidden_size],
        "key": [hidden_size],
        "latent": [hidden_size],
        "value": [hidden_size],
        "vf": [hidden_size, hidden_size],
    }


def build_dilemma_net_arch(hidden_size):
    """Behaviour-policy widths: two linear layers for both actor and critic."""
    hidden_size = int(hidden_size)
    return {
        "pi": [hidden_size, hidden_size],
        "vf": [hidden_size, hidden_size],
    }


def _normalize_lerc_config(parsed_args):
    reputation_model = parsed_args.reputation_model
    if reputation_model not in REPUTATION_MODEL_CHOICES:
        raise ValueError(
            "Unsupported --reputation_model value: "
            f"{reputation_model}. Expected one of {REPUTATION_MODEL_CHOICES}."
        )

    parsed_args.method = "LERC"
    parsed_args.uses_reputation = True
    parsed_args.uses_learned_reputation = (
        reputation_model in LEARNED_REPUTATION_MODELS
    )
    parsed_args.resolved_reputation_backend = reputation_model
    parsed_args.project_name = RELEASE_PROJECT_NAME
    parsed_args.user_name = parsed_args.wandb_entity
    parsed_args.checkpoint_keep_latest = FIXED_CHECKPOINT_KEEP_LATEST
    if parsed_args.hidden_size % 4 != 0:
        raise ValueError("--hidden_size must be divisible by the 4 attention heads.")
    parsed_args.repu_net_arch = build_repu_net_arch(parsed_args.hidden_size)
    parsed_args.dilemma_net_arch = build_dilemma_net_arch(parsed_args.hidden_size)
    return parsed_args


def get_config():
    parser = argparse.ArgumentParser(description="LERC training and evaluation")

    parser.add_argument(
        "--exp_name",
        type=str,
        default="run",
        help="Short run name used in output directories.",
    )
    parser.add_argument(
        "--total_timesteps",
        type=int,
        default=int(10e6),
        help="Number of environment steps to train.",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        default=False,
        help="Enable CUDA when available.",
    )
    parser.add_argument(
        "--cuda_deterministic",
        action="store_true",
        default=False,
        help="Force deterministic CuDNN behavior.",
    )
    parser.add_argument(
        "--n_rollout_threads",
        type=int,
        default=1,
        help="Number of parallel rollout environments.",
    )
    parser.add_argument(
        "--n_eval_rollout_threads",
        type=int,
        default=1,
        help="Number of parallel evaluation environments.",
    )
    parser.add_argument(
        "--n_training_threads",
        type=int,
        default=1,
        help="Number of Torch threads.",
    )
    parser.add_argument(
        "--substrate_name",
        type=str,
        choices=SUBSTRATE_CHOICES,
        required=True,
        help="Environment family to run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed.",
    )
    parser.add_argument(
        "--scenario_name",
        type=str,
        default="default",
        help="Scenario label used in output directories.",
    )
    parser.add_argument(
        "--env_dim",
        type=int,
        default=5,
        help="Grid width/height or agent count, depending on substrate.",
    )
    parser.add_argument(
        "--dilemma_T",
        type=lambda x: round(float(x), 2),
        default=5.0,
        help="Temptation payoff parameter for matrix environments.",
    )
    parser.add_argument(
        "--dilemma_S",
        type=lambda x: round(float(x), 2),
        default=1.0,
        help="Sucker payoff parameter for matrix environments.",
    )
    parser.add_argument(
        "--initial_ratio",
        nargs="+",
        type=float,
        default=[0.5, 0.5],
        help="Initial cooperation/defection mix for matrix environments.",
    )
    parser.add_argument(
        "--episode_length",
        type=int,
        default=200,
        help="Maximum steps per episode.",
    )
    parser.add_argument(
        "--num_recipients",
        type=int,
        default=1,
        help="Number of reputation recipients per agent.",
    )
    parser.add_argument(
        "--reputation_model",
        type=str,
        choices=REPUTATION_MODEL_CHOICES,
        default="attention",
        help="LERC reputation backend or fixed norm.",
    )
    parser.add_argument(
        "--grid_size",
        type=int,
        default=3,
        help="Coin-game grid size.",
    )
    parser.add_argument(
        "--coin_reward",
        type=float,
        default=1.0,
        help="Reward for collecting your own coin in the coin game.",
    )
    parser.add_argument(
        "--coin_mismatch_punishment",
        type=float,
        default=-2.0,
        help="Penalty when another agent collects your coin.",
    )
    parser.add_argument(
        "--dilemma_n_epochs",
        type=int,
        default=10,
        help="Number of dilemma optimization epochs.",
    )
    parser.add_argument(
        "--repu_n_epochs",
        type=int,
        default=10,
        help="Number of reputation optimization epochs.",
    )
    parser.add_argument(
        "--dilemma_ent_coef",
        type=float,
        default=0.01,
        help="Entropy coefficient of the behaviour (action) policy.",
    )
    parser.add_argument(
        "--repu_ent_coef",
        type=float,
        default=0.01,
        help="Entropy coefficient of the evaluation (reputation) policy.",
    )
    parser.add_argument(
        "--dynamic_training",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Schedule the probability of updating the behaviour policy at each "
            "iteration (otherwise the evaluation policy is updated). With "
            "--dynamic_training it moves linearly from --initial_dilemma_train_freq "
            "to --dilemma_train_freq over training; with --no-dynamic_training it "
            "stays at --dilemma_train_freq."
        ),
    )
    parser.add_argument(
        "--initial_dilemma_train_freq",
        type=float,
        default=0.5,
        help="Behaviour-policy update probability at the start of training (0.5: equal frequency).",
    )
    parser.add_argument(
        "--dilemma_train_freq",
        type=float,
        default=1.0,
        help="Behaviour-policy update probability at the end of training.",
    )
    parser.add_argument(
        "--dilemma_train_delay",
        type=float,
        default=0.0,
        help="Fraction of training to hold --initial_dilemma_train_freq before the linear ramp.",
    )
    parser.add_argument(
        "--hidden_size",
        type=int,
        default=16,
        help=(
            "Width of the linear layers of both policies and of the attention "
            "embedding/query/key/value/latent layers."
        ),
    )
    parser.add_argument(
        "--n_steps",
        type=int,
        default=2048,
        help="Rollout length before each update.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor.",
    )
    parser.add_argument(
        "--d_mini_batch",
        type=int,
        default=4,
        help="Dilemma minibatch size.",
    )
    parser.add_argument(
        "--r_mini_batch",
        type=int,
        default=4,
        help="Reputation minibatch size.",
    )
    parser.add_argument(
        "--dilemma_next_weight",
        type=float,
        default=1.0,
        help="Weight applied to the next-step term in dilemma value targets.",
    )
    parser.add_argument(
        "--early_stop",
        action="store_true",
        default=False,
        help="Enable matrix early-stop heuristics.",
    )
    parser.add_argument(
        "--dilemma_value_flag",
        type=str,
        choices=["td0", "return"],
        default="td0",
        help="Dilemma target computation.",
    )
    parser.add_argument(
        "--gae_lambda",
        type=float,
        default=0.95,
        help="GAE lambda when using return-based value targets.",
    )
    parser.add_argument(
        "--repu_baseline_weight",
        type=float,
        default=1.0,
        help="Counterfactual baseline weight for learned reputation models.",
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        default=False,
        help="Enable optional Weights & Biases logging (project: LERC).",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="Weights & Biases entity; defaults to the logged-in account.",
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=int(1e8),
        help="Episode interval for saving the latest model bundle.",
    )
    parser.add_argument(
        "--checkpoint_interval_episodes",
        type=int,
        default=0,
        help="If > 0, save historical checkpoints every N completed episodes.",
    )
    parser.add_argument(
        "--use_render",
        action="store_true",
        default=False,
        help="Enable rendering.",
    )
    parser.add_argument(
        "--render_episodes",
        type=int,
        default=5,
        help="Number of episodes to render.",
    )
    parser.add_argument(
        "--save_gifs",
        action="store_true",
        default=False,
        help="Save rendered rollouts to video instead of using a live window.",
    )
    parser.add_argument(
        "--ifi",
        type=float,
        default=0.1,
        help="Frame interval for saved render videos.",
    )
    parser.add_argument(
        "--dilemma_lr",
        type=float,
        default=5e-4,
        help="Learning rate for the dilemma policy.",
    )
    parser.add_argument(
        "--repu_lr",
        type=float,
        default=5e-4,
        help="Learning rate for the reputation policy.",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Checkpoint directory to restore before training or rendering.",
    )
    parser.add_argument(
        "--features_dim",
        type=int,
        default=16,
        help="CNN feature extractor output dimension.",
    )
    parser.add_argument(
        "--gru_hidden_size",
        type=int,
        default=16,
        help="GRU hidden size in the shared extractor.",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=1,
        help="Episode interval for terminal logging.",
    )
    parser.add_argument(
        "--render_interval",
        type=int,
        default=1,
        help="Episode interval for periodic rendering during training.",
    )

    return parser


def update_config(parsed_args) -> argparse.Namespace:
    import os

    parsed_args = _normalize_lerc_config(parsed_args)
    if not getattr(parsed_args, "suppress_config_print", False):
        current_directory = os.getcwd()
        print("Current Directory:", current_directory)
        print(
            "========  all config   ======== \n {} \n ==============================".format(
                vars(parsed_args)
            )
        )
    return parsed_args
