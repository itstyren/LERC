#!/usr/bin/env bash
set -euo pipefail

scenario_name="coin_eval"
policy_root="/path/to/coin_checkpoint_bundle"
policy_episode=100000
seed=1
episode_length=32
grid_size=3
render_episodes=3

cmd=(
  python ../eval/eval_coin_checkpoint.py
  --scenario_name "${scenario_name}"
  --policy_root "${policy_root}"
  --policy_episode "${policy_episode}"
  --seed "${seed}"
  --episode_length "${episode_length}"
  --grid_size "${grid_size}"
  --render_episodes "${render_episodes}"
)

"${cmd[@]}"
