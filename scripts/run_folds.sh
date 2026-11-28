#!/usr/bin/env bash
# Four fold runs of one experiment (skipping folds already done), then the pooled out-of-fold RMSE.
#   bash scripts/run_folds.sh configs/x.yaml models/x [seed]
set -euo pipefail
cfg=$1; out=$2; seed=${3:-}
extra=(); [ -n "$seed" ] && extra=(--seed "$seed")
for k in 0 1 2 3; do
  # a fold that already wrote its validation file is done: an interrupted experiment resumes
  if compgen -G "$out/*_fold${k}_*_val.csv" > /dev/null; then echo "fold $k done, skipped"; continue; fi
  python -m src.train --fold "$k" --config "$cfg" --out "$out" "${extra[@]}"
done
python scripts/oof.py "$out"
