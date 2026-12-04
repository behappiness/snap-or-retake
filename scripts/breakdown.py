"""T65 break an experiment's out-of-fold error down into slices, or compare two experiments slice by slice.

    python scripts/breakdown.py models/resnet18
    python scripts/breakdown.py models/a --vs models/b          # B's RMSE minus A's, per slice
    python scripts/breakdown.py models/a --by family band defect test_like

RMSE tells you how well you did, not what to fix. The out-of-fold predictions
(eval_ok rows, averaged over seeds: src/results.py) are sliced by what was
printed (family, lang, font, size_pt), who shot it (photographer, worst 8),
the label band, the human raters' defects (train_consensus.csv, the defect a
majority named), how the page was found (rect: quad / rect / frame), the
page's share of the frame, and how test-like the photograph looks
(test_like: quintile of the adversarial validation's p_test, data/work/adv.csv).
Metadata slices the error here; it is never a model input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.results import oof_mean  # noqa: E402

SLICES = ["family", "lang", "font", "size_pt", "band", "defect", "rect", "share", "test_like", "photographer"]


def table(folder: Path) -> pd.DataFrame:
    o = oof_mean(folder)[["pred"]]
    d = o.join(pd.read_csv("data/raw/train.csv").set_index("image_id"), how="inner")
    d["err"] = d["pred"] - d["usability"]
    d["band"] = pd.cut(d["usability"], [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True).astype(str)
    cons = pd.read_csv("data/raw/train_consensus.csv").set_index("image_id")
    dcols = [c for c in cons.columns if c.startswith("defect_")]
    top = cons[dcols].idxmax(axis=1).str.removeprefix("defect_")
    d["defect"] = top.where(cons[dcols].max(axis=1) >= 0.5, "none").reindex(d.index).fillna("unrated")
    rect = Path("data/work/rect/train_1448.csv")
    if rect.exists():
        r = pd.read_csv(rect).set_index("image_id")
        d["rect"] = r["method"].reindex(d.index)
        d["share"] = pd.cut(r["share"].reindex(d.index), [0, 0.3, 0.5, 0.7, 0.9, 1.01]).astype(str)
    adv = Path("data/work/adv.csv")
    if adv.exists():
        a = pd.read_csv(adv).set_index("image_id")["p_test"].reindex(d.index)
        d["test_like"] = pd.qcut(a, 5, labels=["q1 least", "q2", "q3", "q4", "q5 most"]).astype(str)
    return d


def agg(err: pd.Series) -> pd.Series:
    return pd.Series({"rmse": float(np.sqrt((err ** 2).mean())), "bias": float(err.mean()), "n": len(err)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--vs", type=Path, help="a second experiment: per-slice RMSE difference (B - A)")
    ap.add_argument("--by", nargs="*", default=SLICES)
    a = ap.parse_args()
    d = table(a.folder)
    print(f"{a.folder}: out-of-fold RMSE {np.sqrt((d['err'] ** 2).mean()):.4f} on {len(d)} photographs")
    if a.vs:
        e = table(a.vs)["err"].rename("err_b")
        d = d.join(e, how="inner")
        print(f"{a.vs}: out-of-fold RMSE {np.sqrt((d['err_b'] ** 2).mean()):.4f} on the {len(d)} shared")
    for col in a.by:
        if col not in d:
            continue
        g = d.groupby(col)["err"].apply(agg).unstack()
        if a.vs:
            g["rmse_b"] = d.groupby(col)["err_b"].apply(lambda e: float(np.sqrt((e ** 2).mean())))
            g["diff"] = g["rmse_b"] - g["rmse"]
        g = g.sort_values("rmse", ascending=False)
        if col == "photographer":
            g = g.head(8)
        print(f"\nby {col}" + (" (worst 8)" if col == "photographer" else ""))
        print(g.round(4).to_string())


if __name__ == "__main__":
    main()
