#!/usr/bin/env bash
# T52 (8 Dec): a config trained on every training photograph, one model per seed, then their mean on the test set
# (each checkpoint's own predict.tta). The nested check (logs/_nested.py) found one model on all five training folds
# better than the mean of five models on four: +0.0066 [+0.0023, +0.0112] for the drop-fold ensemble. Run as a queue
# `cmd` (in the image, on the lane's GPU); finished seeds are skipped.
#   bash scripts/all_data.sh <config> <out folder> <seed>...
set -euo pipefail
cfg=$1; out=$2; shift 2
for s in "$@"; do
  ls "$out"/*_foldall_seed"$s".pt >/dev/null 2>&1 || python -m src.train --fold all --config "$cfg" --seed "$s" --out "$out"
done
mkdir -p data/work/allpreds
python -m src.predict "$out"/*_foldall_seed*.pt --out "data/work/allpreds/$(basename "$out").csv"
