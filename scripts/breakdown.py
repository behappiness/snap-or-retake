"""Lab 3: break one experiment's out-of-fold error down by what was printed and who shot it.

    python scripts/breakdown.py models/resnet18

RMSE tells you how well you did, not what to fix. Pools the four *_val.csv
files (eval_ok rows) and prints the RMSE, the bias (mean of prediction minus
label) and the count per document family, language, font, font size,
photographer and label band. Metadata is used here to slice the error, never
as a model input.
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.folder}/*_fold[0-9]_*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{len(files)} validation files in {a.folder}, expected 4")
    v = pd.concat([pd.read_csv(f) for f in files])
    v = v[v["eval_ok"] == 1].drop(columns=["family"], errors="ignore")
    d = v.merge(pd.read_csv("data/raw/train.csv"), on=["image_id", "usability", "eval_ok"])
    d["err"] = d["pred"] - d["usability"]
    d["band"] = pd.cut(d["usability"], [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True).astype(str)
    print(f"{a.folder}: out-of-fold RMSE {np.sqrt((d['err'] ** 2).mean()):.4f} on {len(d)} photographs")
    for col in ["family", "lang", "font", "size_pt", "band", "photographer"]:
        g = d.groupby(col)["err"].agg(rmse=lambda e: float(np.sqrt((e ** 2).mean())), bias="mean", n="size")
        g = g.sort_values("rmse", ascending=False)
        if col == "photographer":
            g = g.head(8)
        print(f"\nby {col}" + (" (worst 8)" if col == "photographer" else ""))
        print(g.round(4).to_string())


if __name__ == "__main__":
    main()
