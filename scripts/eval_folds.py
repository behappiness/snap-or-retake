"""Re-score an experiment's four fold checkpoints on their validation folds, e.g. with TTA.

    python scripts/eval_folds.py models/x --tta --out models/x_tta

Writes four *_val.csv files (same columns as src.train) into --out, so that
scripts/oof.py and scripts/compare.py score the variant like any experiment.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from src.data import TARGET, assign_folds, cache_path, make_dataset, train_table
from src.evaluate import predict
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cks = sorted(a.folder.glob("*_fold[0-9]_*.pt"))
    if len(cks) != 4:
        raise SystemExit(f"{a.folder}: {len(cks)} fold checkpoints, expected 4")
    for ck in cks:
        model, cfg = load_checkpoint(ck)
        df = train_table(cfg)
        df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
        k = int(ck.name.split("_fold")[1].split("_")[0])
        va = df[df["fold"] == k]
        dl = DataLoader(make_dataset(cfg, [cache_path(cfg, "train", i) for i in va["image_id"]]),
                        batch_size=a.batch_size, num_workers=4)
        p = predict(model, dl, cfg["train"]["amp"], tta=a.tta)
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(a.out / ck.name.replace(".pt", "_val.csv"), index=False)
        print(f"{ck.name}: done")


if __name__ == "__main__":
    main()
