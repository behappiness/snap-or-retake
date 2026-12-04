#!/usr/bin/env bash
# Run a command in the project's image on one GPU, from the host (plain docker run,
# so that two runs on two GPUs never touch each other's containers).
#   scripts/gpu_run.sh 1 bash scripts/run_folds.sh configs/x.yaml models/x
gpu=$1; shift
cd "$(dirname "$0")/.."
envs=()
for k in WANDB_API_KEY WANDB_MODE KAGGLE_API_TOKEN; do
  v=${!k:-$(grep -E "^$k=" .env 2>/dev/null | tail -1 | cut -d= -f2-)}   # the shell's value first
  [ -n "$v" ] && envs+=(-e "$k=$v")
done
exec docker run --rm --gpus "device=$gpu" --shm-size 8g -u "$(id -u):$(id -g)" \
  -v "$PWD:/workspace" -w /workspace "${envs[@]}" dl2026-student:latest "$@"
