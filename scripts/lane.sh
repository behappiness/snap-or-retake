#!/usr/bin/env bash
# A worker on the shared experiment queue: it runs one job at a time on one GPU,
# from a frozen checkout of the code, and keeps waiting for new lines until
# <queue>.stop exists. Start it detached so it outlives the shell that started it:
#   git worktree add --detach ../snap-run HEAD
#   setsid nohup scripts/lane.sh 1 ../snap-run logs/queue.txt > logs/lane1a.log 2>&1 < /dev/null &
#
# Queue lines (append at any time; the first line is taken next):
#   light <config> <out> [run.py args]   shares its GPU with other light jobs (small models)
#   heavy <config> <out> [run.py args]   has its GPU alone; waits for the light jobs on it to end
#   barrier                              waits until no worker is running a job, then is dropped
#   cmd <command>                        runs in the project image; its stdout lines go to the
#                                        front of the queue (e.g. scripts/promote.py)
# Every finished line is appended to <queue>.log with its exit code. Data, models,
# caches and logs are this repository's; scripts/run.py skips finished folds.
gpu=$1; code=$(cd "$2" && pwd); queue=$(realpath "$3")
main=$(cd "$(dirname "$0")/.." && pwd)
me="gpu$gpu-$$"; running="$queue.running"; mkdir -p "$running"
envs=()
for k in WANDB_API_KEY WANDB_MODE; do
  v=${!k:-$(grep -E "^$k=" "$main/.env" 2>/dev/null | tail -1 | cut -d= -f2-)}
  [ -n "$v" ] && envs+=(-e "$k=$v")
done
image() {  # run a command in the project image on this worker's GPU
  docker run --rm --gpus "device=$gpu" --shm-size 8g -u "$(id -u):$(id -g)" \
    -v "$code:/workspace" -v "$main/data:/workspace/data" -v "$main/models:/workspace/models" \
    -v "$main/.cache:/workspace/.cache" -v "$main/logs:/workspace/logs" -w /workspace "${envs[@]}" \
    dl2026-student:latest "$@"
}
exec 9>"$queue.lock" 7>"$main/logs/.gpu$gpu.gate" 8>"$main/logs/.gpu$gpu.lock"
trap 'rm -f "$running/$me"' EXIT
while [ ! -e "$queue.stop" ]; do
  flock 9
  line=$(head -n1 "$queue" 2>/dev/null)
  if [ "$line" = barrier ]; then
    if [ -z "$(ls -A "$running")" ]; then sed -i 1d "$queue"; fi
    flock -u 9; sleep 20; continue
  fi
  [ -n "$line" ] && sed -i 1d "$queue" && echo "$line" > "$running/$me"
  flock -u 9
  if [ -z "$line" ]; then sleep 60; continue; fi
  echo "=== $(date '+%F %T') [$me] $line ($(git -C "$code" rev-parse --short HEAD))"
  read -r kind rest <<< "$line"
  case $kind in
    light|heavy)
      read -r cfg out args <<< "$rest"
      flock -x 7                                   # the gate: no light job starts while a heavy one waits
      if [ "$kind" = heavy ]; then flock -x 8; else flock -s 8; fi
      flock -u 7
      # shellcheck disable=SC2086
      image python scripts/run.py "$cfg" "$out" $args 2>&1 | grep --line-buffered -v -i -E "warn|it/s\]|wandb:"
      status=${PIPESTATUS[0]}
      flock -u 8 ;;
    cmd)
      new=$(image bash -c "$rest" 2> >(sed "s/^/[cmd] /" >&2)); status=$?
      flock 9; { printf '%s\n' "$new" | grep -v '^$'; cat "$queue"; } > "$queue.tmp" && mv "$queue.tmp" "$queue"; flock -u 9
      echo "$new" | sed 's/^/  queued: /' ;;
    *) echo "unknown queue line: $line"; status=2 ;;
  esac
  echo "$(date '+%F %T') exit $status $line" >> "$queue.log"
  rm -f "$running/$me"
done
echo "=== $(date '+%F %T') [$me] stopped ($queue.stop)"
