#!/usr/bin/env bash
# A small GPU job queue: runs the lines of a queue file in order, each on the
# first GPU (1 preferred: it runs cooler, then 0) that has enough free memory
# and fewer than MAX_PER_GPU of this queue's jobs on it. One line per job:
#   <name> <GiB needed> <command ...>
# e.g.  n_x 12 bash scripts/run_folds.sh configs/x.yaml models/n_x
# Lines are taken from the top as they start; append lines to queue more.
# Logs go to logs/<name>.log. Stops when the file is empty and nothing runs.
#   bash scripts/queue.sh logs/queue.txt
set -u
cd "$(dirname "$0")/.."
q=${1:-logs/queue.txt}
MAX_PER_GPU=${MAX_PER_GPU:-2}
declare -A gpu_of
while true; do
  for pid in "${!gpu_of[@]}"; do kill -0 "$pid" 2>/dev/null || unset "gpu_of[$pid]"; done
  line=$(grep -v '^\s*\(#\|$\)' "$q" 2>/dev/null | head -n1)
  if [ -z "$line" ]; then
    [ ${#gpu_of[@]} -eq 0 ] && { echo "queue empty, all done"; exit 0; }
    sleep 30; continue
  fi
  read -r name need cmd <<<"$line"
  started=0
  for g in 1 0; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g")
    mine=0; for pid in "${!gpu_of[@]}"; do [ "${gpu_of[$pid]}" = "$g" ] && mine=$((mine + 1)); done
    if [ "$free" -ge $(( (need + 1) * 1024 )) ] && [ "$mine" -lt "$MAX_PER_GPU" ]; then
      echo "$(date +%H:%M) start $name on GPU $g ($free MiB free)"
      scripts/gpu_run.sh "$g" $cmd > "logs/$name.log" 2>&1 &
      gpu_of[$!]=$g
      grep -vxF "$line" "$q" > "$q.tmp"; mv "$q.tmp" "$q"
      started=1; sleep 90; break                  # let the new job allocate before the next check
    fi
  done
  [ $started -eq 0 ] && sleep 30
done
