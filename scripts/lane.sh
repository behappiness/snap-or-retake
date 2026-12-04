#!/usr/bin/env bash
# One GPU lane of experiments, run from a frozen checkout of the code, so that
# editing the working copy never changes a queued or running experiment.
#   git worktree add --detach ../snap-run HEAD
#   nohup scripts/lane.sh 1 ../snap-run configs/proxy.yaml configs/tricks/T47_swa.yaml@proxy ... > logs/lane1.log 2>&1 &
# config@ref: staged testing against models/tricks/<ref> (scripts/run.py --ref):
# a clear loss or gain after the first seed stops the run early.
# Configs are read from the checkout; data, models, caches and logs are this
# repository's. Each config trains into models/tricks/<config name> (3 seeds x 4
# folds, scripts/run.py; finished folds are skipped, so a lane resumes).
gpu=$1; code=$(cd "$2" && pwd); shift 2
main=$(cd "$(dirname "$0")/.." && pwd)
envs=()
for k in WANDB_API_KEY WANDB_MODE; do
  v=${!k:-$(grep -E "^$k=" "$main/.env" 2>/dev/null | tail -1 | cut -d= -f2-)}
  [ -n "$v" ] && envs+=(-e "$k=$v")
done
for entry in "$@"; do
  c=${entry%@*}; ref=(); [[ $entry == *@* ]] && ref=(--ref "models/tricks/${entry##*@}")
  name=$(basename "$c" .yaml)
  echo "=== $(date '+%F %T') $name on GPU $gpu ($(git -C "$code" rev-parse --short HEAD))"
  docker run --rm --gpus "device=$gpu" --shm-size 8g -u "$(id -u):$(id -g)" \
    -v "$code:/workspace" -v "$main/data:/workspace/data" -v "$main/models:/workspace/models" \
    -v "$main/.cache:/workspace/.cache" -v "$main/logs:/workspace/logs" -w /workspace "${envs[@]}" \
    dl2026-student:latest python scripts/run.py "$c" "models/tricks/$name" "${ref[@]}" 2>&1 \
    | grep --line-buffered -v -i -E "warn|it/s\]|wandb:" 
done
echo "=== $(date '+%F %T') lane $gpu done"
