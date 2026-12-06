"""Test predictions of every fold checkpoint of model folders, kept apart for blending and analysis.

    python scripts/test_preds.py models/a models/b ... [--tta] [--out data/work/testpreds]

Writes <out>/<folder name>.csv with image_id, fold0..fold<k-1> (each the mean
over that fold's seeds, T49) and mean (the submission of that folder alone).
TTA: --tta forces the mirror; otherwise each checkpoint's predict.tta (T60).
Only the seeds the folder's OOF counts (every fold finished, src/results.load_oof) are used, so a
submission and its OOF score describe the same models; the file records them (column `seeds`). A
folder already written with the same seeds is skipped, so blends of any subset of models need no new
inference (scripts/blend.py); one that has gained seeds since is predicted again. Each photograph is
predicted on its own.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from src.data import cache_path, make_dataset, test_table
from src.evaluate import predict, tta_of
from src.model import load_checkpoint
from src.results import checkpoints, folds_of, load_oof


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/work/testpreds"))
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for folder in a.folders:
        dst = a.out / f"{folder.name}.csv"
        seeds = sorted(int(s) for s in load_oof(folder, eval_ok=False)["seed"].unique())
        tag = " ".join(map(str, seeds))
        if dst.exists() and "seeds" in (old := pd.read_csv(dst, nrows=1)) and str(old["seeds"].iloc[0]) == tag:
            print(f"{dst} exists (seeds {tag}), skipped")
            continue
        sub, n = None, folds_of(folder)
        for k in range(n):
            per_seed = []
            cks = [c for c in checkpoints(folder, k) if int(c.stem.rsplit("_seed", 1)[1]) in seeds]
            if len(cks) != len(seeds):                  # every fold must average the same seeds as the OOF
                raise SystemExit(f"{folder} fold {k}: checkpoints {[c.name for c in cks]}, OOF seeds {tag}")
            for ck in cks:
                model, cfg = load_checkpoint(ck)
                if sub is None:
                    sub = test_table(cfg)[["image_id"]].copy()
                dl = DataLoader(make_dataset(cfg, [cache_path(cfg, "test", i) for i in sub["image_id"]]),
                                batch_size=16, num_workers=4)
                per_seed.append(predict(model, dl, cfg["train"]["amp"], tta=tta_of(cfg, a.tta), cfg=cfg))
            sub[f"fold{k}"] = np.mean(per_seed, axis=0)
        sub["mean"] = sub[[f"fold{k}" for k in range(n)]].mean(axis=1)
        sub["seeds"] = tag
        sub.to_csv(dst, index=False)
        print(f"{folder}: seeds {tag}, test mean {sub['mean'].mean():.4f} -> {dst}", flush=True)


if __name__ == "__main__":
    main()
