#!/usr/bin/env bash
# Wait until a file exists, then run the command (a dependency for scripts/queue.sh jobs).
#   bash scripts/after.sh data/work/pseudo/x/all.csv bash scripts/run_folds.sh ...
f=$1; shift
until [ -f "$f" ]; do sleep 30; done
exec "$@"
