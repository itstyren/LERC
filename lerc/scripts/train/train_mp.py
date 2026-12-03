import datetime
import multiprocessing
import os
import random
import sys
from pathlib import Path

import numpy as np
import setproctitle
import torch

from lerc.config.config import get_config, update_config
from lerc.envs.coin_game.cg_wrappers import DummyVecEnv, SubprocVecEnv
from lerc.utils import tools as utils
from lerc.utils.run_dirs import allocate_timestamped_run_dir, ensure_run_root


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
        / all_args.substrate_name
        / "LERC"
        / all_args.reputation_model
    )
    return ensure_run_root(run_dir)


def _make_run_env(all_args, raw_env, env_type=0):
    def get_env_fn(rank):
        def init_env():
            seed = all_args.seed * (1 + 4999 * env_type) + rank * 1000
            render_mode = (
                "human"
                if (all_args.use_render and not all_args.save_gifs)
                else "rgb_array"
            )
            env = raw_env(
                all_args,
                max_cycles=all_args.episode_length,
                render_mode=render_mode,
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


def _init_wandb(all_args, run_dir, running_substrate, num_agents):
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb import failed, but --use_wandb was enabled. "
            "Disable wandb or repair the wandb installation."
        ) from exc

    wandb.init(
        config=all_args,
        project=all_args.project_name,
        entity=all_args.user_name,
        name=(
            f"mp_{all_args.reputation_model}_A{num_agents}_"
            f"{all_args.substrate_name}[{all_args.seed}]"
        ),
        dir=str(run_dir),
        job_type=f"{running_substrate}_lerc",
        group=all_args.scenario_name,
        sync_tensorboard=True,
    )
    wandb.define_metric("render_video", step_metric="Episodes", step_sync=True)
    wandb.define_metric("Steps")
    wandb.define_metric("*", step_metric="Steps", step_sync=True)
    return wandb


def main(argv=None):
    multiprocessing.set_start_method("forkserver", force=True)

    parser = get_config()
    parsed_args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    all_args = update_config(parsed_args)
    device = _configure_device(all_args)
    run_dir = _build_run_dir(all_args)

    from lerc.envs.meltingpot import mp_repu as MPRepuEnv
    from lerc.runner.meltingpot.runner import MeltingPotRunner

    probe_env = MPRepuEnv.raw_env(
        all_args,
        max_cycles=all_args.episode_length,
        render_mode="rgb_array",
        seed=all_args.seed,
    )
    num_agents = probe_env.num_agents
    probe_env.close()

    running_substrate = utils.extract_scenarios(all_args.substrate_name)
    wandb = None
    if all_args.use_wandb:
        wandb = _init_wandb(all_args, run_dir, running_substrate, num_agents)
    else:
        current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = allocate_timestamped_run_dir(run_dir, f"run_{current_time}")

    setproctitle.setproctitle(
        f"LERC-{all_args.reputation_model}-{all_args.substrate_name}-{all_args.exp_name}"
    )

    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)
    random.seed(all_args.seed)

    envs = _make_run_env(all_args, MPRepuEnv.raw_env, env_type=0)
    eval_env = (
        _make_run_env(all_args, MPRepuEnv.raw_env, env_type=1)
        if all_args.use_render
        else None
    )
    config = {
        "envs": envs,
        "eval_env": eval_env,
        "all_args": all_args,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir,
    }

    runner = MeltingPotRunner(config)
    runner.run()

    envs.close()
    if eval_env is not None:
        eval_env.close()
    if wandb is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
