"""Test predictions of every fold checkpoint of model folders, kept apart for blending and analysis.

    python scripts/test_preds.py models/a models/b ... [--tta] [--out data/work/testpreds]

Writes <out>/<folder name>.csv with image_id, fold0..fold<k-1> (each the mean
over that fold's seeds, T49) and mean (the submission of that folder alone).
TTA: --tta forces the mirror; otherwise each checkpoint's predict.tta (T60).
A folder already written is skipped, so blends of any subset of models need no new inference
(scripts/blend.py). Each photograph is predicted on its own.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.data import cache_path, make_dataset, test_table
from src.evaluate import predict, tta_of
from src.model import load_checkpoint
from src.results import checkpoints, folds_of


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/work/testpreds"))
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for folder in a.folders:
        dst = a.out / f"{folder.name}.csv"
        if dst.exists():
            print(f"{dst} exists, skipped")
            continue
        sub, n = None, folds_of(folder)
        for k in range(n):
            per_seed = []
            for ck in checkpoints(folder, k):
                model, cfg = load_checkpoint(ck)
                if sub is None:
                    sub = test_table(cfg)[["image_id"]].copy()
                dl = DataLoader(make_dataset(cfg, [cache_path(cfg, "test", i) for i in sub["image_id"]]),
                                batch_size=16, num_workers=4)
                per_seed.append(predict(model, dl, cfg["train"]["amp"], tta=tta_of(cfg, a.tta), cfg=cfg))
            sub[f"fold{k}"] = np.mean(per_seed, axis=0)
        sub["mean"] = sub[[f"fold{k}" for k in range(n)]].mean(axis=1)
        sub.to_csv(dst, index=False)
        print(f"{folder}: test mean {sub['mean'].mean():.4f} -> {dst}", flush=True)


if __name__ == "__main__":
    main()
