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
    summarize_harvest_render_episode_metrics,
    validate_checkpoint_bundle,
    write_harvest_step_trace_csv,
)
from lerc.utils.run_dirs import allocate_named_run_dir, ensure_run_root


SUPPORTED_HARVEST_SUBSTRATES = {
    "commons_harvest__open",
}
SUPPORTED_HARVEST_SCENARIOS = {
    "commons_harvest__open_0",
    "commons_harvest__open_1",
}


def make_run_env(all_args, raw_env, env_type=0):
    from lerc.envs.coin_game.cg_wrappers import DummyVecEnv, SubprocVecEnv

    def get_env_fn(rank):
        def init_env():
            seed = all_args.seed * (1 + 4999 * env_type) + rank * 1000
            env = raw_env(
                all_args,
                max_cycles=all_args.episode_length,
                render_mode="rgb_array",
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


def resolve_harvest_eval_agent_counts(all_args, scenario_details):
    total_num_agents = int(scenario_details["total_num_agents"])
    if bool(getattr(all_args, "all_agents_focal", False)):
        return total_num_agents, total_num_agents
    return int(scenario_details["num_focal_agents"]), total_num_agents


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


def _build_run_dir(all_args, evaluation_target_name):
    run_dir = (
        Path(
            os.path.split(os.path.split(os.path.dirname(os.path.abspath(__file__)))[0])[0]
            + "/results"
        )
        / all_args.project_name
        / all_args.scenario_name
        / evaluation_target_name
        / "LERC"
        / all_args.reputation_model
    )
    return ensure_run_root(run_dir)


def _init_wandb(all_args, run_dir, evaluation_target_name):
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
        name=f"harvest_checkpoint_eval_{evaluation_target_name}[{all_args.seed}]",
        dir=str(run_dir),
        job_type="harvest_lerc_eval",
        group=all_args.scenario_name,
        sync_tensorboard=True,
    )
    wandb.define_metric("Steps")
    wandb.define_metric("*", step_metric="Steps", step_sync=True)
    return wandb


def main(argv=None):
    multiprocessing.set_start_method("forkserver", force=True)

    parser = get_config()
    parser.add_argument(
        "--policy_root",
        type=str,
        required=True,
        help="Root model directory containing the harvest checkpoints.",
    )
    parser.add_argument(
        "--policy_episode",
        type=int,
        default=None,
        help="Optional episode id to load from checkpoints/episode_*.",
    )
    parser.add_argument(
        "--mp_scenario_name",
        type=str,
        choices=sorted(SUPPORTED_HARVEST_SCENARIOS),
        default=None,
        help="Optional Melting Pot scenario name for focal-agent evaluation.",
    )
    parser.add_argument(
        "--video_episodes",
        type=int,
        default=None,
        help="Optional number of episodes to include in the saved MP4.",
    )
    parser.add_argument(
        "--step_trace_csv",
        type=str,
        default=None,
        help="Optional CSV output path for per-step harvest collection traces.",
    )
    parser.add_argument(
        "--all_agents_focal",
        action="store_true",
        default=False,
        help="Treat every player slot as focal when evaluating a scenario.",
    )

    parsed_args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    parsed_args.suppress_config_print = True
    parsed_args.suppress_env_report = True
    parsed_args.use_render = True
    parsed_args.save_gifs = True
    all_args = update_config(parsed_args)

    if all_args.substrate_name not in SUPPORTED_HARVEST_SUBSTRATES:
        supported = ", ".join(sorted(SUPPORTED_HARVEST_SUBSTRATES))
        raise ValueError(
            f"Unsupported harvest substrate '{all_args.substrate_name}'. Supported values: {supported}"
        )

    model_dir = resolve_policy_model_dir(all_args.policy_root, all_args.policy_episode)
    agent_indices = list_agent_indices(model_dir)
    if not agent_indices:
        raise FileNotFoundError(f"No dilemma checkpoints found in {model_dir}")

    from lerc.envs.meltingpot import mp_repu as MPRepuEnv

    evaluation_target_name = all_args.substrate_name
    if all_args.mp_scenario_name:
        scenario_details = MPRepuEnv.resolve_mp_scenario_details(all_args.mp_scenario_name)
        if all_args.substrate_name != scenario_details["substrate_name"]:
            raise ValueError(
                "Harvest scenario/substrate mismatch: "
                f"--mp_scenario_name {all_args.mp_scenario_name} uses substrate "
                f"{scenario_details['substrate_name']}, got --substrate_name {all_args.substrate_name}."
            )
        evaluation_target_name = all_args.mp_scenario_name
        num_agents, total_num_agents = resolve_harvest_eval_agent_counts(
            all_args,
            scenario_details,
        )
    else:
        probe_env = MPRepuEnv.raw_env(
            all_args,
            max_cycles=all_args.episode_length,
            render_mode="rgb_array",
            seed=all_args.seed,
        )
        num_agents = probe_env.num_agents
        total_num_agents = getattr(probe_env, "total_num_agents", num_agents)
        probe_env.close()

    if len(agent_indices) != num_agents:
        raise ValueError(
            "Checkpoint bundle size does not match the evaluation population: "
            f"bundle has {len(agent_indices)} agents, eval expects {num_agents}."
        )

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
    all_args.n_rollout_threads = 1
    all_args.n_eval_rollout_threads = max(1, int(all_args.n_eval_rollout_threads))
    if all_args.video_episodes is not None:
        all_args.render_episodes = int(all_args.video_episodes)
    validate_checkpoint_bundle(
        model_dir,
        uses_reputation=policy_identity["uses_reputation"],
        agent_indices=agent_indices,
    )

    device = _configure_device(all_args)
    run_dir = _build_run_dir(all_args, evaluation_target_name)
    wandb = _init_wandb(all_args, run_dir, evaluation_target_name) if all_args.use_wandb else None
    if wandb is None:
        run_dir = allocate_named_run_dir(run_dir, all_args.exp_name, all_args.seed)

    setproctitle.setproctitle(
        f"LERC-harvest-checkpoint-eval-{evaluation_target_name}"
    )

    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)
    random.seed(all_args.seed)

    envs = make_run_env(all_args, MPRepuEnv.raw_env, env_type=0)
    config = {
        "envs": envs,
        "eval_env": None,
        "all_args": all_args,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir,
    }

    from lerc.runner.meltingpot.runner import MeltingPotRunner

    runner = MeltingPotRunner(config)
    episode_metrics = runner.render(1, collect_metrics=True)
    summary = summarize_harvest_render_episode_metrics(
        episode_metrics,
        num_agents=num_agents,
        total_num_agents=total_num_agents,
    )
    if all_args.step_trace_csv:
        step_trace_path = write_harvest_step_trace_csv(
            all_args.step_trace_csv,
            episode_metrics,
            num_agents=num_agents,
            total_num_agents=total_num_agents,
        )
        print(f"Saved harvest step trace CSV: {step_trace_path}")

    print(
        "Using harvest checkpoint evaluation: "
        f"model_dir={model_dir}, eval_target={evaluation_target_name}, "
        f"reputation_model={all_args.reputation_model}, "
        f"features_dim={all_args.features_dim}, gru_hidden_size={all_args.gru_hidden_size}, "
        f"num_focal_agents={num_agents}, total_num_agents={total_num_agents}"
    )
    print(
        "eval average focal episode reward: "
        f"{format_eval_metric(summary['episode_reward_avg_focal'])}"
    )
    print(
        "eval average focal total episode reward: "
        f"{format_eval_metric(summary['episode_reward_total_avg_focal'])}"
    )
    print(
        "eval average focal reward gini coefficient: "
        f"{format_eval_metric(summary['episode_reward_gini_avg_focal'])}"
    )
    print(
        "eval average all-agent episode reward: "
        f"{format_eval_metric(summary['episode_reward_avg_all'])}"
    )
    print(
        "eval average all-agent total episode reward: "
        f"{format_eval_metric(summary['episode_reward_total_avg_all'])}"
    )
    print(
        "eval average all-agent reward gini coefficient: "
        f"{format_eval_metric(summary['episode_reward_gini_avg_all'])}"
    )

    envs.close()
    if wandb is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
