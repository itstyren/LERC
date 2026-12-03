#!/usr/bin/env bash
set -euo pipefail

# Hyperparameters follow the training and network-architecture tables in the paper appendix.

scenario_name="coin_release"
substrate_name="coin_game__grid"
reputation_model="attention"
seed=1
env_dim=2
grid_size=3
n_rollout_threads=8
total_timesteps=20000000
episode_length=32
n_steps=8
d_mini_batch=16
r_mini_batch=16
dilemma_lr=0.001
repu_lr=0.001
features_dim=16
gru_hidden_size=16
dilemma_n_epochs=4
repu_n_epochs=4

dilemma_ent_coef=0.01
repu_ent_coef=0.01
hidden_size=16
# The behaviour and evaluation policies start with equal update frequency;
# the behaviour policy is then updated increasingly often (0.5 -> 1.0).
initial_dilemma_train_freq=0.5
dilemma_train_freq=1.0

cmd=(
  python ../train/train_coins.py
  --cuda
  --scenario_name "${scenario_name}"
  --substrate_name "${substrate_name}"
  --reputation_model "${reputation_model}"
  --seed "${seed}"
  --env_dim "${env_dim}"
  --grid_size "${grid_size}"
  --episode_length "${episode_length}"
  --n_steps "${n_steps}"
  --d_mini_batch "${d_mini_batch}"
  --r_mini_batch "${r_mini_batch}"
  --dilemma_lr "${dilemma_lr}"
  --repu_lr "${repu_lr}"
  --features_dim "${features_dim}"
  --gru_hidden_size "${gru_hidden_size}"
  --dilemma_n_epochs "${dilemma_n_epochs}"
  --repu_n_epochs "${repu_n_epochs}"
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
