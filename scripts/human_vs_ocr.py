"""T66 where the human raters and the OCR label disagree, and whether our errors sit there.

    python scripts/human_vs_ocr.py [models/a ...]

The label is 1 - CER of one OCR engine; the raters scored the same photographs
1-5 (train_consensus.csv, mean_cal: calibrated mean). Prints how well the two
agree, the usability by rating, and the photographs' OCR-vs-human residual:
the usability minus what an isotonic fit of usability on mean_cal expects.
With model folders: the model's RMSE by quintile of |residual|, and the
model's correlation with the humans and with the label. If the errors sit
where the OCR disagrees with the humans, that part of the error comes from
the OCR engine's quirks (layout, font) rather than from photo quality.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

from src.results import oof_mean  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="*", type=Path)
    a = ap.parse_args()
    tr = pd.read_csv("data/raw/train.csv").set_index("image_id")
    cons = pd.read_csv("data/raw/train_consensus.csv").set_index("image_id")
    d = tr[tr["eval_ok"] == 1].join(cons[["mean_cal", "n_raters", "contested"]], how="inner").dropna(subset=["mean_cal"])
    y, h = d["usability"].to_numpy(), d["mean_cal"].to_numpy()
    print(f"{len(d)} eval_ok photographs with ratings; Spearman {spearmanr(h, y)[0]:.3f}, Pearson {pearsonr(h, y)[0]:.3f}")
    d["rating"] = d["mean_cal"].round().clip(1, 5).astype(int)
    print("\nusability by rounded rating")
    print(d.groupby("rating")["usability"].describe()[["count", "mean", "25%", "50%", "75%"]].round(3).to_string())
    iso = IsotonicRegression(out_of_bounds="clip").fit(h, y)
    d["resid"] = y - iso.predict(h)
    print(f"\nisotonic usability ~ rating: RMSE {np.sqrt((d['resid'] ** 2).mean()):.4f} (what a perfect human-like model scores)")
    print("\nresidual (OCR minus human-expected) by family / lang / font")
    for col in ("family", "lang", "font"):
        print(d.groupby(col)["resid"].agg(["mean", "std", "size"]).round(4).sort_values("mean").to_string(), "\n")
    d["dis_q"] = pd.qcut(d["resid"].abs(), 5, labels=["q1 agree", "q2", "q3", "q4", "q5 disagree"])
    for f in a.folders:
        o = oof_mean(f)["pred"]
        m = d.join(o, how="inner")
        e = m["pred"] - m["usability"]
        print(f"{f}: RMSE {np.sqrt((e ** 2).mean()):.4f} on {len(m)}; corr with label {pearsonr(m['pred'], m['usability'])[0]:.3f}, "
              f"with humans {pearsonr(m['pred'], m['mean_cal'])[0]:.3f}")
        g = e.groupby(m["dis_q"], observed=True).agg(lambda x: float(np.sqrt((x ** 2).mean())))
        print("  RMSE by |OCR - human| quintile: " + "  ".join(f"{k} {v:.4f}" for k, v in g.items()))
        print(f"  corr(model error, residual) {pearsonr(e, m['resid'])[0]:+.3f}")


if __name__ == "__main__":
    main()
