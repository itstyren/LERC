#!/usr/bin/env bash
set -euo pipefail

scenario_name="harvest_eval"
substrate_name="commons_harvest__open"
policy_root="/path/to/harvest_checkpoint_bundle"
policy_episode=100000
seed=1
episode_length=512
render_episodes=2

cmd=(
  python ../eval/eval_harvest_checkpoint.py
  --scenario_name "${scenario_name}"
  --substrate_name "${substrate_name}"
  --policy_root "${policy_root}"
  --policy_episode "${policy_episode}"
  --seed "${seed}"
  --episode_length "${episode_length}"
  --render_episodes "${render_episodes}"
)

"${cmd[@]}"
