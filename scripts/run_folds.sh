#!/usr/bin/env bash
# One experiment: every seed of the config (or the one given) x four folds, skipping runs already done.
#   bash scripts/run_folds.sh configs/x.yaml models/x [seed]
# (a thin wrapper of scripts/run.py, kept for the commands in EXPERIMENTS.md)
set -euo pipefail
cfg=$1; out=$2; seed=${3:-}
if [ -n "$seed" ]; then
  exec python scripts/run.py "$cfg" "$out" --seeds "$seed"
fi
exec python scripts/run.py "$cfg" "$out"
