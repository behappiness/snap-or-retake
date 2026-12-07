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

from src.results import calibrated, load_oof, seed_matrix, test_weights  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()

    pages = pd.read_csv("data/raw/train.csv").set_index("image_id")["page_id"]
    oofs = [load_oof(f) for f in a.folders]
    mats = [seed_matrix(o) for o in oofs]
    common = sorted(set.intersection(*(set(P.columns) for _, P in mats)))
    if not common:
        raise SystemExit("no seed has finished every fold in all the folders: nothing like for like to compare")
    left = {f.name: sorted(set(P.columns) - set(common)) for f, (_, P) in zip(a.folders, mats, strict=True)}
    if any(left.values()):
        print(f"seeds {common} only, the ones every folder has; left out: "
              + ", ".join(f"{k} {v}" for k, v in left.items() if v))
    mats = [(y, P[common]) for y, P in mats]
    ids = mats[0][1].index
    for _, P in mats[1:]:
        ids = ids.intersection(P.index)
    y = mats[0][0].loc[ids]
    cal = [calibrated(P.loc[ids], y, o.groupby("image_id")["fold"].first()) for o, (_, P) in zip(oofs, mats, strict=True)]
    ens = [float(np.sqrt(((P.loc[ids].mean(axis=1).to_numpy() - y.to_numpy()) ** 2).mean())) for _, P in mats]
    page = pages.loc[ids].to_numpy()
    uniq = np.unique(page)
    rng = np.random.default_rng(0)
    w = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=a.n)   # (n, pages): resampled pages
    ones, tw = np.ones(len(ids)), test_weights(y)
    # official: seed-averaged squared error; weighted: the same, rows weighted to the test labels' spread;
    # calibrated: after the nested linear map (src/results.py)
    metrics = {"RMSE": ([P.loc[ids] for _, P in mats], ones), "weighted": ([P.loc[ids] for _, P in mats], tw),
               "calibrated": (cal, ones)}
    ns = [P.shape[1] for _, P in mats]
    print(f"{len(ids)} photographs, {len(uniq)} pages; diffs against {a.folders[0]} with a page bootstrap")
    for name, (preds, rw) in metrics.items():
        se = [Q.sub(y, axis=0).pow(2).mean(axis=1).to_numpy() * rw for Q in preds]
        cnt = pd.Series(rw).groupby(page).sum().loc[uniq].to_numpy()
        boot = [np.sqrt(w @ pd.Series(e).groupby(page).sum().loc[uniq].to_numpy() / (w @ cnt)) for e in se]
        base = float(np.sqrt(se[0].sum() / rw.sum()))
        line = f"  {name:10s} {a.folders[0].name}: {base:.4f}"
        for f, e, b in zip(a.folders[1:], se[1:], boot[1:], strict=True):
            r, d = float(np.sqrt(e.sum() / rw.sum())), b - boot[0]
            lo, hi = np.percentile(d, [2.5, 97.5])
            line += f" | {f.name}: {r:.4f} diff {r - base:+.4f} [{lo:+.4f}, {hi:+.4f}] P {(d < 0).mean():.2f}"
        print(line)
    for f, (_, P), n, en in zip(a.folders, mats, ns, ens, strict=True):
        m = P.loc[ids].mean(axis=1)
        print(f"  {f.name}: {n} seeds, ensemble {en:.4f}, slope {np.polyfit(m, y, 1)[0]:.3f}, "
              f"Spearman {m.corr(y, method='spearman'):.4f}")


if __name__ == "__main__":
    main()
