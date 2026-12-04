"""Is experiment B better than experiment A, or is the difference noise?

    python scripts/compare.py models/a models/b [models/c ...]

For each folder, its seeds (T49) are pooled two ways (src/results.py):
`single`, the squared error averaged over seeds (what one training run of
that config scores, the seed noise averaged out), and `ensemble`, the RMSE of
the seeds' mean prediction. Every folder after the first is compared with the
first on `single`, with a paired bootstrap over pages: whole pages (all
photographs of one page_id) are resampled, since photographs of one page are
not independent. "P(B<A)" is the share of resamples in which B's RMSE is
below A's. Photographs present in every folder only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.results import load_oof, seed_matrix  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()

    pages = pd.read_csv("data/raw/train.csv").set_index("image_id")["page_id"]
    mats = [seed_matrix(load_oof(f)) for f in a.folders]
    ids = mats[0][1].index
    for _, P in mats[1:]:
        ids = ids.intersection(P.index)
    y = mats[0][0].loc[ids].to_numpy()
    se = [P.loc[ids].sub(y, axis=0).pow(2).mean(axis=1).to_numpy() for _, P in mats]   # seed-averaged
    ens = [float(np.sqrt(((P.loc[ids].mean(axis=1).to_numpy() - y) ** 2).mean())) for _, P in mats]
    page = pages.loc[ids].to_numpy()
    uniq = np.unique(page)
    sums = [pd.Series(e).groupby(page).sum().loc[uniq].to_numpy() for e in se]
    cnt = pd.Series(np.ones(len(page))).groupby(page).sum().loc[uniq].to_numpy()
    rng = np.random.default_rng(0)
    w = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=a.n)   # (n, pages)
    boot = [np.sqrt(w @ s / (w @ cnt)) for s in sums]
    base = float(np.sqrt(se[0].mean()))
    ns = [P.shape[1] for _, P in mats]
    print(f"{a.folders[0]}: OOF RMSE {base:.4f} ({ns[0]} seeds; ensemble {ens[0]:.4f}) "
          f"on {len(ids)} photographs, {len(uniq)} pages")
    for f, e, b, n, en in zip(a.folders[1:], se[1:], boot[1:], ns[1:], ens[1:], strict=True):
        r = float(np.sqrt(e.mean()))
        d = b - boot[0]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{f}: OOF RMSE {r:.4f}  diff {r - base:+.4f}  95% [{lo:+.4f}, {hi:+.4f}]  "
              f"P(B<A) {(d < 0).mean():.2f}  ({n} seeds; ensemble {en:.4f}, diff {en - ens[0]:+.4f})")


if __name__ == "__main__":
    main()
