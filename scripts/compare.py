"""Is experiment B better than experiment A, or is the difference noise?

    python scripts/compare.py models/a models/b [models/c ...]

Pools each folder's four *_val.csv files (eval_ok rows), prints its out-of-fold
RMSE, and for every folder after the first the difference to the first, with
a paired bootstrap over pages: whole pages (all photographs of one page_id)
are resampled, since photographs of one page are not independent. "P(B<A)" is
the share of resamples in which B's RMSE is below A's.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def pooled(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{folder}: {len(files)} *_val.csv files, expected 4")
    d = pd.concat([pd.read_csv(f) for f in files])
    return d[d["eval_ok"] == 1].set_index("image_id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()

    pages = pd.read_csv("data/raw/train.csv").set_index("image_id")["page_id"]
    runs = [pooled(f) for f in a.folders]
    ids = runs[0].index
    for r in runs[1:]:
        ids = ids.intersection(r.index)
    y = runs[0].loc[ids, "usability"].to_numpy()
    se = [(r.loc[ids, "pred"].to_numpy() - y) ** 2 for r in runs]
    page = pages.loc[ids].to_numpy()
    uniq = np.unique(page)
    # per page: sum of squared errors and count, so a resample is a weighted sum
    sums = [pd.Series(e).groupby(page).sum().loc[uniq].to_numpy() for e in se]
    cnt = pd.Series(np.ones(len(page))).groupby(page).sum().loc[uniq].to_numpy()
    rng = np.random.default_rng(0)
    w = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=a.n)   # (n, pages)
    boot = [np.sqrt(w @ s / (w @ cnt)) for s in sums]
    base = float(np.sqrt(se[0].mean()))
    print(f"{a.folders[0]}: OOF RMSE {base:.4f} on {len(ids)} photographs, {len(uniq)} pages")
    for f, e, b in zip(a.folders[1:], se[1:], boot[1:], strict=True):
        r = float(np.sqrt(e.mean()))
        d = b - boot[0]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{f}: OOF RMSE {r:.4f}  diff {r - base:+.4f}  95% [{lo:+.4f}, {hi:+.4f}]  "
              f"P(B<A) {(d < 0).mean():.2f}")


if __name__ == "__main__":
    main()
