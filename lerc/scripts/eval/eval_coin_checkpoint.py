import multiprocessing
import os
import random
import sys
from pathlib import Path

import numpy as np
import setproctitle
import torch

from lerc.config.config import (
    build_dilemma_net_arch,
    build_repu_net_arch,
    get_config,
    update_config,
)
from lerc.scripts.eval.checkpoint_utils import (
    format_eval_metric,
    infer_hidden_size_from_checkpoint_dir,
    infer_policy_arch_from_checkpoint_dir,
    list_agent_indices,
    resolve_policy_identity,
    resolve_policy_model_dir,
    summarize_coin_render_episode_metrics,
    validate_checkpoint_bundle,
)
from lerc.utils.run_dirs import allocate_named_run_dir, ensure_run_root


def make_run_env(all_args, raw_env, env_type=0):
    from lerc.envs.coin_game.cg_wrappers import DummyVecEnv, SubprocVecEnv

    def get_env_fn(rank):
        def init_env():
            seed = all_args.seed * (1 + 4999 * env_type) + rank * 1000
            env = raw_env(
                all_args,
                max_cycles=all_args.episode_length,
                render_mode="human" if not all_args.save_gifs else "rgb_array",
                seed=seed,
            )
            env._seed(seed)
            return env

        return init_env

    rollout_threads = (
        all_args.n_rollout_threads if env_type == 0 else all_args.n_eval_rollout_threads
    )
    if rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    return SubprocVecEnv([get_env_fn(i) for i in range(rollout_threads)])


def _configure_device(all_args):
    if all_args.cuda and torch.cuda.is_available():
        print("choose to use gpu...")
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        return device

    print("choose to use cpu...")
    device = torch.device("cpu")
    torch.set_num_threads(all_args.n_training_threads)
    return device


def _build_run_dir(all_args):
    run_dir = (
        Path(
            os.path.split(os.path.split(os.path.dirname(os.path.abspath(__file__)))[0])[0]
            + "/results"
        )
        / all_args.project_name
        / all_args.scenario_name
        / "coin_checkpoint_eval"
        / all_args.reputation_model
    )
    return ensure_run_root(run_dir)


def _init_wandb(all_args, run_dir):
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb import failed, but --use_wandb was enabled. "
            "Disable wandb for this eval run or repair the wandb installation."
        ) from exc

    wandb.init(
        config=all_args,
        project=all_args.project_name,
        entity=all_args.user_name,
        name=f"coin_checkpoint_eval_{all_args.reputation_model}[{all_args.seed}]",
        dir=str(run_dir),
        job_type="coin_lerc_eval",
        group=all_args.scenario_name,
        sync_tensorboard=True,
    )
    wandb.define_metric("Steps")
    wandb.define_metric("*", step_metric="Steps", step_sync=True)
    return wandb


def main(argv=None):
    multiprocessing.set_start_method("forkserver", force=True)

    parser = get_config()
    for action in parser._actions:
        if action.dest == "substrate_name":
            action.required = False
            action.default = "coin_game__grid"
            break
    parser.add_argument(
        "--policy_root",
        type=str,
        required=True,
        help="Root model directory containing the coin checkpoints.",
    )
    parser.add_argument(
        "--policy_episode",
        type=int,
        default=None,
        help="Optional episode id to load from checkpoints/episode_*.",
    )

    parsed_args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    parsed_args.suppress_config_print = True
    parsed_args.suppress_env_report = True
    parsed_args.substrate_name = "coin_game__grid"
    parsed_args.use_render = True
    parsed_args.save_gifs = True
    all_args = update_config(parsed_args)

    model_dir = resolve_policy_model_dir(all_args.policy_root, all_args.policy_episode)
    agent_indices = list_agent_indices(model_dir)
    if not agent_indices:
        raise FileNotFoundError(f"No dilemma checkpoints found in {model_dir}")

    policy_identity = resolve_policy_identity(
        model_dir / f"dilemma_agent_{agent_indices[0]}.pt",
        model_dir / f"reputation_agent_{agent_indices[0]}.pt",
    )
    all_args.reputation_model = policy_identity["reputation_model"]
    all_args.features_dim, all_args.gru_hidden_size = infer_policy_arch_from_checkpoint_dir(
        model_dir
    )
    all_args.hidden_size = infer_hidden_size_from_checkpoint_dir(model_dir)
    all_args.repu_net_arch = build_repu_net_arch(all_args.hidden_size)
    all_args.dilemma_net_arch = build_dilemma_net_arch(all_args.hidden_size)
    all_args.model_dir = str(model_dir)
    all_args.env_dim = len(agent_indices)
    all_args.n_rollout_threads = 1
    all_args.n_eval_rollout_threads = max(1, int(all_args.n_eval_rollout_threads))
    validate_checkpoint_bundle(
        model_dir,
        uses_reputation=policy_identity["uses_reputation"],
        agent_indices=agent_indices,
    )

    device = _configure_device(all_args)
    run_dir = _build_run_dir(all_args)
    wandb = _init_wandb(all_args, run_dir) if all_args.use_wandb else None
    if wandb is None:
        run_dir = allocate_named_run_dir(run_dir, all_args.exp_name, all_args.seed)

    setproctitle.setproctitle(
        f"LERC-coin-checkpoint-eval-{all_args.reputation_model}"
    )

    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)
    random.seed(all_args.seed)

    from lerc.envs.coin_game import coinRepu_v1 as CoinRepuEnv
    from lerc.runner.coin.runner import CoinGameRunner

    envs = make_run_env(all_args, CoinRepuEnv.raw_env, env_type=0)
    config = {
        "envs": envs,
        "eval_env": None,
        "all_args": all_args,
        "num_agents": all_args.env_dim,
        "device": device,
        "run_dir": run_dir,
    }

    runner = CoinGameRunner(config)
    summary = summarize_coin_render_episode_metrics(
        runner.render(1, collect_metrics=True),
        num_agents=all_args.env_dim,
    )

    print(
        "Using coin checkpoint evaluation: "
        f"model_dir={model_dir}, reputation_model={all_args.reputation_model}, "
        f"features_dim={all_args.features_dim}, gru_hidden_size={all_args.gru_hidden_size}, "
        f"num_agents={all_args.env_dim}"
    )
    for agent_idx, value in enumerate(summary["agent_episode_rewards_avg"]):
        print(
            f"eval average episode rewards of agent{agent_idx}: "
            f"{format_eval_metric(value)}"
        )
    for agent_idx, value in enumerate(summary["agent_coin_collected_avg"]):
        print(
            f"eval average coin collected of agent{agent_idx}: "
            f"{format_eval_metric(value)}"
        )
    for agent_idx, value in enumerate(summary["agent_own_coin_ratio_avg"]):
        print(
            f"eval average own coin ratio of agent{agent_idx}: "
            f"{format_eval_metric(value)}"
        )

    envs.close()
    if wandb is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
