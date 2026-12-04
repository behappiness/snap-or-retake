"""T42 a classical regressor on frozen embeddings, scored like every network.

    python scripts/frozen_head.py data/work/emb/dinov2_b_644 models/frozen_dinov2_b_644 [--model ridge|svr|knn]

Fitted per fold on the other three folds' photographs (group_strict, as every
run), it writes the same files a network run writes, so scripts/oof.py,
compare.py, blend.py and breakdown.py read it unchanged:
<out>/frozen_fold<k>_seed0_val.csv, plus the test predictions of each fold's
fit in data/work/testpreds/<out name>.csv (fold0..fold3, mean). Features are
standardised (and optionally PCA-reduced) inside each fold's fit; the target
is the label in logit space for ridge, the label itself for svr and knn.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.data import assign_folds  # noqa: E402


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def regressor(kind: str, a):
    steps = [StandardScaler()] + ([PCA(a.pca, random_state=0)] if a.pca else [])
    if kind == "ridge":
        from sklearn.linear_model import RidgeCV
        return make_pipeline(*steps, RidgeCV(alphas=np.logspace(-1, 5, 25))), True
    if kind == "svr":
        from sklearn.svm import SVR
        return make_pipeline(*steps, SVR(C=a.C, epsilon=0.02, gamma="scale")), False
    if kind == "knn":
        from sklearn.neighbors import KNeighborsRegressor
        return make_pipeline(*steps, KNeighborsRegressor(n_neighbors=a.k, weights="distance")), False
    raise SystemExit(f"--model must be ridge, svr or knn, got {kind!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("emb", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="ridge")
    ap.add_argument("--pca", type=int, default=0)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()
    E = np.load(a.emb / "emb.npy").astype(np.float32)
    ids = pd.read_csv(a.emb / "ids.csv")
    train = pd.read_csv("data/raw/train.csv")
    train["fold"] = assign_folds(train, "group_strict", 4)
    pos = pd.Series(np.arange(len(ids)), index=ids["image_id"] + "/" + ids["split"])
    Xtr = E[pos.loc[train["image_id"] + "/train"].to_numpy()]
    test_ids = ids.loc[ids["split"] == "test", "image_id"].to_numpy()
    Xte = E[pos.loc[pd.Series(test_ids) + "/test"].to_numpy()]
    y = train["usability"].to_numpy()
    a.out.mkdir(parents=True, exist_ok=True)
    tp = pd.DataFrame({"image_id": test_ids})
    for k in range(4):
        tr, va = train["fold"] != k, train["fold"] == k
        m, in_logit = regressor(a.model, a)
        m.fit(Xtr[tr], logit(y[tr]) if in_logit else y[tr])
        f = (lambda z: 1 / (1 + np.exp(-m.predict(z)))) if in_logit else (lambda z: np.clip(m.predict(z), 0, 1))
        res = train.loc[va, ["image_id", "usability", "eval_ok", "family"]].assign(pred=f(Xtr[va]))
        res.to_csv(a.out / f"frozen_fold{k}_seed0_val.csv", index=False)
        tp[f"fold{k}"] = f(Xte)
        ok = res["eval_ok"] == 1
        print(f"fold {k}: RMSE {np.sqrt(((res.loc[ok, 'pred'] - res.loc[ok, 'usability']) ** 2).mean()):.4f}", flush=True)
    tp["mean"] = tp[[f"fold{k}" for k in range(4)]].mean(axis=1)
    dst = Path("data/work/testpreds") / f"{a.out.name}.csv"
    tp.to_csv(dst, index=False)
    print(f"-> {a.out}, {dst}")


if __name__ == "__main__":
    main()
