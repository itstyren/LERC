#!/usr/bin/env bash
set -euo pipefail

# Hyperparameters follow the training and network-architecture tables in the paper appendix.

scenario_name="matrix_release"
substrate_name="matrix_game"
reputation_model="attention"
seed=1
env_dim=3
episode_length=16
# Prisoner's Dilemma with T=1.1, S=-0.1 (R=1, P=0).
dilemma_T=1.1
dilemma_S=-0.1
n_steps=8
n_rollout_threads=8
total_timesteps=5000000
d_mini_batch=16
r_mini_batch=64
dilemma_lr=0.001
repu_lr=0.001
dilemma_n_epochs=4
repu_n_epochs=1

dilemma_ent_coef=0.05
repu_ent_coef=0.05
hidden_size=16
# The behaviour and evaluation policies start with equal update frequency;
# the behaviour policy is then updated increasingly often (0.5 -> 1.0).
initial_dilemma_train_freq=0.5
dilemma_train_freq=1.0

cmd=(
  python ../train/train_matrix.py
  --scenario_name "${scenario_name}"
  --substrate_name "${substrate_name}"
  --reputation_model "${reputation_model}"
  --seed "${seed}"
  --env_dim "${env_dim}"
  --episode_length "${episode_length}"
  --n_steps "${n_steps}"
  --d_mini_batch "${d_mini_batch}"
  --r_mini_batch "${r_mini_batch}"
  --dilemma_lr "${dilemma_lr}"
  --repu_lr "${repu_lr}"
  --dilemma_n_epochs "${dilemma_n_epochs}"
  --repu_n_epochs "${repu_n_epochs}"
  --dilemma_S "${dilemma_S}"
  --dilemma_T "${dilemma_T}"
  --n_rollout_threads "${n_rollout_threads}"
  --total_timesteps "${total_timesteps}"
  --dilemma_ent_coef "${dilemma_ent_coef}"
  --repu_ent_coef "${repu_ent_coef}"
  --hidden_size "${hidden_size}"
  --dynamic_training
  --initial_dilemma_train_freq "${initial_dilemma_train_freq}"
  --dilemma_train_freq "${dilemma_train_freq}"
)

"${cmd[@]}"
