"""Pseudo-labels for the unlabelled test photographs, from an ensemble of fold checkpoints.

    python scripts/pseudo.py models/a models/b ... --out data/work/pseudo/mean6 [--tta]
    python scripts/pseudo.py models/a:3 models/b ...      # a weighted mean: a counts three times
    python scripts/pseudo.py --blend configs/blends/views11.yaml --out data/work/pseudo/views11   # T55

Writes fold0.csv ... fold3.csv and all.csv (image_id, usability). fold<k>.csv
is the mean of the k-th fold checkpoint of every model folder: models that
never saw fold k's photographs, so a student validated on fold k learns
nothing about fold k from its teacher. all.csv is the mean of every
checkpoint, for the student trained on all photographs. With --blend the
teacher is a blend (src/blend.py) of the cached per-fold test predictions
(scripts/test_preds.py), with the blend's weights; a blend with all-data
groups (test_from) writes only all.csv (10 Dec: the final students' teacher). Using the test
pixels at training time is allowed (practices/README.md, section 2); each
prediction is still made from one test photograph.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.data import cache_path, make_dataset, test_table
from src.evaluate import predict, tta_of
from src.model import load_checkpoint
from src.results import checkpoints


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="*", help="model folders, each optionally :weight")
    ap.add_argument("--blend", type=Path, help="a blend yaml as the teacher instead of folders")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.blend:
        from src.blend import Blend
        b = Blend.from_yaml(a.blend)
        # all-data teachers (blend.test_from) saw every fold: only all.csv, for the student trained on every photograph
        parts = [] if b.test_from else [(f"fold{k}", f"fold{k}") for k in range(4)]
        for col, name in parts + [("mean", "all")]:
            b.fit_all(exclude_fold=int(col[4:]) if col.startswith("fold") else None)   # fitted weights and
            p = b.test(col)                                       # calibration never see the student's fold
            p.reset_index().to_csv(a.out / f"{name}.csv", index=False)
            print(f"{name}: mean {p.mean():.4f}")
        print(f"-> {a.out}")
        return
    per_fold = {k: [] for k in range(4)}
    weights = {k: [] for k in range(4)}
    sub = None
    for spec in a.folders:
        folder, _, w = spec.partition(":")
        folder, w = Path(folder), float(w or 1)
        for k in range(4):
            per_seed = []
            for ck in checkpoints(folder, k):                 # T49: a folder's seeds count as one model
                model, cfg = load_checkpoint(ck)
                sub = test_table(cfg)
                dl = DataLoader(make_dataset(cfg, [cache_path(cfg, "test", i) for i in sub["image_id"]]),
                                batch_size=16, num_workers=4)
                per_seed.append(predict(model, dl, cfg["train"]["amp"], tta=tta_of(cfg, a.tta), cfg=cfg))
                print(f"{ck}: mean {per_seed[-1].mean():.4f}", flush=True)
            per_fold[k].append(np.mean(per_seed, axis=0))
            weights[k].append(w)
    for k in range(4):
        sub.assign(usability=np.average(per_fold[k], 0, weights[k])).to_csv(a.out / f"fold{k}.csv", index=False)
    allp = np.average([p for k in range(4) for p in per_fold[k]], 0, [w for k in range(4) for w in weights[k]])
    sub.assign(usability=allp).to_csv(a.out / "all.csv", index=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
