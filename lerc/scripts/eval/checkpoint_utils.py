import csv
from pathlib import Path

import numpy as np
import torch


def resolve_checkpoint_dir(root_dir: str, episode: int) -> Path:
    if episode < 0:
        raise ValueError("checkpoint episode must be >= 0")

    root_path = Path(root_dir)
    episode_dir = f"episode_{episode:06d}"
    candidates = [
        root_path if root_path.name == episode_dir else None,
        root_path / "checkpoints" / episode_dir,
        root_path / episode_dir,
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return root_path / "checkpoints" / episode_dir


def resolve_policy_model_dir(policy_root: str, policy_episode: int | None) -> Path:
    root = Path(policy_root)
    if policy_episode is None:
        if not root.exists():
            raise FileNotFoundError(f"Missing policy root: {root}")
        return root

    model_dir = resolve_checkpoint_dir(policy_root, policy_episode)
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing checkpoint directory: {model_dir}")
    return model_dir


def load_checkpoint_metadata(checkpoint_path: Path) -> dict:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint file: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("metadata", {})
    return metadata if isinstance(metadata, dict) else {}


def list_agent_indices(model_dir: Path) -> list[int]:
    agent_indices = []
    for checkpoint_path in sorted(model_dir.glob("dilemma_agent_*.pt")):
        suffix = checkpoint_path.stem.removeprefix("dilemma_agent_")
        if suffix.isdigit():
            agent_indices.append(int(suffix))
    return sorted(agent_indices)


def infer_policy_arch_from_dilemma_checkpoint(checkpoint_path: Path) -> tuple[int, int]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint file: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "policy_state_dict" not in checkpoint:
        raise KeyError(f"Missing 'policy_state_dict' in checkpoint: {checkpoint_path}")

    state_dict = checkpoint["policy_state_dict"]
    linear_key = "pi_features_extractor.linear.0.weight"
    gru_key = "pi_features_extractor.gru.weight_hh_l0"
    if linear_key not in state_dict or gru_key not in state_dict:
        raise KeyError(
            "Could not infer architecture from checkpoint. "
            f"Missing keys: {linear_key} / {gru_key} in {checkpoint_path}"
        )

    features_dim = int(state_dict[linear_key].shape[0])
    gru_hidden_size = int(state_dict[gru_key].shape[1])
    return features_dim, gru_hidden_size


def infer_policy_arch_from_checkpoint_dir(model_dir: Path) -> tuple[int, int]:
    agent_indices = list_agent_indices(model_dir)
    if not agent_indices:
        raise FileNotFoundError(f"No dilemma checkpoints found in {model_dir}")
    checkpoint_path = model_dir / f"dilemma_agent_{agent_indices[0]}.pt"
    return infer_policy_arch_from_dilemma_checkpoint(checkpoint_path)


def infer_hidden_size_from_checkpoint_dir(model_dir: Path) -> int:
    """Width of the behaviour-policy linear layers, which sets --hidden_size."""
    agent_indices = list_agent_indices(model_dir)
    if not agent_indices:
        raise FileNotFoundError(f"No dilemma checkpoints found in {model_dir}")
    checkpoint_path = model_dir / f"dilemma_agent_{agent_indices[0]}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint["policy_state_dict"]
    key = "mlp_extractor.policy_net.0.weight"
    if key not in state_dict:
        raise KeyError(f"Could not infer hidden size: missing {key} in {checkpoint_path}")
    return int(state_dict[key].shape[0])


def infer_norm_type_from_reputation_checkpoint(checkpoint_path: Path) -> str:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint file: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "policy_state_dict" not in checkpoint:
        raise KeyError(f"Missing 'policy_state_dict' in checkpoint: {checkpoint_path}")
    state_dict = checkpoint["policy_state_dict"]
    if any(key.startswith("attention.") for key in state_dict.keys()):
        return "attention"
    return "RL"


def resolve_policy_identity(dilemma_checkpoint: Path, reputation_checkpoint: Path) -> dict:
    metadata = load_checkpoint_metadata(dilemma_checkpoint)
    method = metadata.get("method")
    reputation_model = metadata.get("reputation_model")
    uses_reputation = metadata.get("uses_reputation")

    if method is not None:
        return {
            "method": str(method),
            "reputation_model": reputation_model,
            "uses_reputation": bool(uses_reputation),
        }

    if reputation_checkpoint.exists():
        inferred_norm = infer_norm_type_from_reputation_checkpoint(reputation_checkpoint)
        return {
            "method": "LERC",
            "reputation_model": inferred_norm,
            "uses_reputation": True,
        }

    raise ValueError(
        "Could not determine policy identity from checkpoint metadata. "
        f"Missing metadata and no reputation checkpoint found for {dilemma_checkpoint}."
    )


def validate_checkpoint_bundle(
    model_dir: Path,
    uses_reputation: bool,
    num_agents: int | None = None,
    agent_indices: list[int] | None = None,
) -> None:
    if agent_indices is None:
        if num_agents is None:
            raise ValueError("Either num_agents or agent_indices must be provided")
        agent_indices = list(range(num_agents))

    missing_files = []
    for agent_idx in agent_indices:
        dilemma_path = model_dir / f"dilemma_agent_{agent_idx}.pt"
        if not dilemma_path.exists():
            missing_files.append(str(dilemma_path))
        if uses_reputation:
            repu_path = model_dir / f"reputation_agent_{agent_idx}.pt"
            if not repu_path.exists():
                missing_files.append(str(repu_path))

    if missing_files:
        missing_preview = ", ".join(missing_files[:4])
        if len(missing_files) > 4:
            missing_preview += ", ..."
        raise FileNotFoundError(
            f"Incomplete checkpoint bundle in {model_dir}: {missing_preview}"
        )


def summarize_coin_render_episode_metrics(
    episode_metrics: list[dict],
    num_agents: int,
) -> dict[str, list[float]]:
    if num_agents <= 0:
        raise ValueError("num_agents must be positive")

    if not episode_metrics:
        nan_values = [float("nan")] * num_agents
        return {
            "agent_episode_rewards_avg": nan_values.copy(),
            "agent_coin_collected_avg": nan_values.copy(),
            "agent_own_coin_ratio_avg": nan_values.copy(),
        }

    reward_values = np.asarray(
        [episode["episode_rewards"] for episode in episode_metrics],
        dtype=np.float64,
    )
    coin_values = np.asarray(
        [episode["coin_collected"] for episode in episode_metrics],
        dtype=np.float64,
    )
    ratio_values = np.asarray(
        [episode["own_coin_ratio"] for episode in episode_metrics],
        dtype=np.float64,
    )

    agent_episode_rewards_avg = reward_values.mean(axis=0).tolist()
    agent_coin_collected_avg = coin_values.mean(axis=0).tolist()
    agent_own_coin_ratio_avg = []
    for agent_idx in range(num_agents):
        valid_ratios = ratio_values[:, agent_idx]
        valid_ratios = valid_ratios[~np.isnan(valid_ratios)]
        if valid_ratios.size == 0:
            agent_own_coin_ratio_avg.append(float("nan"))
        else:
            agent_own_coin_ratio_avg.append(float(valid_ratios.mean()))

    return {
        "agent_episode_rewards_avg": agent_episode_rewards_avg,
        "agent_coin_collected_avg": agent_coin_collected_avg,
        "agent_own_coin_ratio_avg": agent_own_coin_ratio_avg,
    }


def summarize_harvest_render_episode_metrics(
    episode_metrics: list[dict],
    num_agents: int,
    total_num_agents: int | None = None,
) -> dict[str, float | list[float]]:
    def _gini_coefficient(values: np.ndarray) -> float:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if array.size == 0:
            return float("nan")
        min_value = float(np.min(array))
        if min_value < 0.0:
            array = array - min_value
        total = float(np.sum(array))
        if total <= 0.0:
            return 0.0
        sorted_array = np.sort(array)
        n = sorted_array.size
        index = np.arange(1, n + 1, dtype=np.float64)
        weighted_sum = float(np.sum(index * sorted_array))
        return float((2.0 * weighted_sum) / (n * total) - (n + 1.0) / n)

    if num_agents <= 0:
        raise ValueError("num_agents must be positive")
    if total_num_agents is None:
        total_num_agents = num_agents

    if not episode_metrics:
        return {
            "agent_episode_rewards_avg_focal": [float("nan")] * num_agents,
            "agent_episode_rewards_avg_all": [float("nan")] * total_num_agents,
            "episode_reward_avg_focal": float("nan"),
            "episode_reward_total_avg_focal": float("nan"),
            "episode_reward_gini_avg_focal": float("nan"),
            "episode_reward_avg_all": float("nan"),
            "episode_reward_total_avg_all": float("nan"),
            "episode_reward_gini_avg_all": float("nan"),
        }

    focal_reward_values = np.asarray(
        [episode["episode_rewards"] for episode in episode_metrics],
        dtype=np.float64,
    )
    all_reward_values = np.asarray(
        [
            episode.get("all_episode_rewards", episode["episode_rewards"])
            for episode in episode_metrics
        ],
        dtype=np.float64,
    )
    focal_episode_reward_values = focal_reward_values.mean(axis=1)
    focal_total_values = np.asarray(
        [
            episode.get("episode_reward_total", float(np.sum(episode["episode_rewards"])))
            for episode in episode_metrics
        ],
        dtype=np.float64,
    )
    all_episode_reward_values = all_reward_values.mean(axis=1)
    all_total_values = np.asarray(
        [
            episode.get(
                "all_episode_reward_total",
                float(np.sum(episode.get("all_episode_rewards", episode["episode_rewards"]))),
            )
            for episode in episode_metrics
        ],
        dtype=np.float64,
    )
    focal_gini_values = np.asarray(
        [_gini_coefficient(episode_rewards) for episode_rewards in focal_reward_values],
        dtype=np.float64,
    )
    all_gini_values = np.asarray(
        [_gini_coefficient(episode_rewards) for episode_rewards in all_reward_values],
        dtype=np.float64,
    )
    return {
        "agent_episode_rewards_avg_focal": focal_reward_values.mean(axis=0).tolist(),
        "agent_episode_rewards_avg_all": all_reward_values.mean(axis=0).tolist(),
        "episode_reward_avg_focal": float(focal_episode_reward_values.mean()),
        "episode_reward_total_avg_focal": float(focal_total_values.mean()),
        "episode_reward_gini_avg_focal": float(focal_gini_values.mean()),
        "episode_reward_avg_all": float(all_episode_reward_values.mean()),
        "episode_reward_total_avg_all": float(all_total_values.mean()),
        "episode_reward_gini_avg_all": float(all_gini_values.mean()),
    }


def write_harvest_step_trace_csv(
    csv_path: str | Path,
    episode_metrics: list[dict],
    num_agents: int,
    total_num_agents: int,
) -> Path:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["episode_index", "step_index"]
    fieldnames.extend(f"agent_{agent_idx}_collected" for agent_idx in range(total_num_agents))
    fieldnames.extend(
        [
            "focal_total_collected",
            "all_total_collected",
            "terminated",
            "truncated",
        ]
    )

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for episode_index, episode_metric in enumerate(episode_metrics, start=1):
            for step_metric in episode_metric.get("step_metrics", []):
                focal_rewards = np.asarray(
                    step_metric.get("step_rewards", np.zeros((num_agents,), dtype=np.float64)),
                    dtype=np.float64,
                ).reshape(-1)
                all_rewards = np.asarray(
                    step_metric.get("all_step_rewards", focal_rewards),
                    dtype=np.float64,
                ).reshape(-1)

                row = {
                    "episode_index": episode_index,
                    "step_index": int(step_metric.get("step_index", 0)),
                    "focal_total_collected": float(np.sum(focal_rewards)),
                    "all_total_collected": float(np.sum(all_rewards)),
                    "terminated": bool(step_metric.get("terminated", False)),
                    "truncated": bool(step_metric.get("truncated", False)),
                }
                for agent_idx in range(total_num_agents):
                    value = all_rewards[agent_idx] if agent_idx < all_rewards.size else 0.0
                    row[f"agent_{agent_idx}_collected"] = float(value)
                writer.writerow(row)

    return path


def format_eval_metric(value: float) -> str:
    if np.isnan(value):
        return "NA"
    return f"{value:.6f}"
