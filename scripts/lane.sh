#!/usr/bin/env bash
# One worker on a shared experiment queue, on one GPU, from a frozen checkout
# of the code (editing the working copy never changes a running experiment).
# Start several per GPU for small models; they take the next line in turn.
#   git worktree add --detach ../snap-run HEAD
#   nohup scripts/lane.sh 1 ../snap-run logs/queue.txt > logs/lane1a.log 2>&1 &
# A queue line: <config> <out folder> [<reference folder>]. With a reference,
# scripts/run.py --ref stops early on a clear loss or gain (TRICKS.md). Lines
# can be appended while lanes run; a finished line is removed. Data, models,
# caches and logs are this repository's; finished folds are skipped on rerun.
gpu=$1; code=$(cd "$2" && pwd); queue=$(realpath "$3")
main=$(cd "$(dirname "$0")/.." && pwd)
envs=()
for k in WANDB_API_KEY WANDB_MODE; do
  v=${!k:-$(grep -E "^$k=" "$main/.env" 2>/dev/null | tail -1 | cut -d= -f2-)}
  [ -n "$v" ] && envs+=(-e "$k=$v")
done
exec 9>"$queue.lock"
while true; do
  flock 9; line=$(head -n1 "$queue"); [ -n "$line" ] && sed -i 1d "$queue"; flock -u 9
  [ -z "$line" ] && break
  read -r cfg out ref <<< "$line"
  echo "=== $(date '+%F %T') $out on GPU $gpu ($(git -C "$code" rev-parse --short HEAD))"
  docker run --rm --gpus "device=$gpu" --shm-size 8g -u "$(id -u):$(id -g)" \
    -v "$code:/workspace" -v "$main/data:/workspace/data" -v "$main/models:/workspace/models" \
    -v "$main/.cache:/workspace/.cache" -v "$main/logs:/workspace/logs" -w /workspace "${envs[@]}" \
    dl2026-student:latest python scripts/run.py "$cfg" "$out" ${ref:+--ref "$ref"} 2>&1 \
    | grep --line-buffered -v -i -E "warn|it/s\]|wandb:"
done
echo "=== $(date '+%F %T') lane on GPU $gpu: queue empty"
