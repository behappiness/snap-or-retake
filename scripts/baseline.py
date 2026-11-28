"""Lab 3's baseline on today's folds: seven handcrafted features plus gradient boosting.

    python scripts/baseline.py [--split group_strict|group|random] [--own] [--out models/baseline]

The seven features of lab 3 (src/features/handcrafted.py of the lab-3
template), computed on the 768 px letterboxed grey photographs. Five are
whole-frame, two tile-wise with a non-mean summary. --own adds the lab-3
homework feature (see `own_features`). Fitted on three folds, scored on the
fourth, the four folds pooled exactly like scripts/oof.py: the number a
network has to beat to have earned its complexity. Writes the four *_val.csv
files, so scripts/oof.py and scripts/compare.py read it like any network.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from src.config import load_config
from src.data import TARGET, assign_folds, cache_path, letterbox, train_table

GRID = 4


def _tiles(g: np.ndarray, n: int = GRID):
    h, w = g.shape
    for i in range(n):
        for j in range(n):
            yield g[i * h // n:(i + 1) * h // n, j * w // n:(j + 1) * w // n]


def lab3_features(g: np.ndarray) -> dict:
    lap = cv2.Laplacian(g, cv2.CV_64F)
    gx, gy = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    p5, p95 = np.percentile(g, [5, 95])
    tl = np.array([cv2.Laplacian(t, cv2.CV_64F).var() for t in _tiles(g)]).reshape(GRID, GRID)
    return {"lap_var": float(lap.var()),                         # sharpness
            "dark_frac": float((g < 64).mean()),                  # exposure
            "tenengrad": float(np.mean(gx * gx + gy * gy)),       # sharpness on gradients
            "contrast_p95_p5": float(p95 - p5),                   # paper against ink
            "bright_frac": float((g > 245).mean()),               # glare, blown-out corners
            "tile_lapvar_min": float(tl[1:-1, 1:-1].min()),       # the blurriest inner tile
            "tile_dark_max": float(max((t < 64).mean() for t in _tiles(g)))}   # the darkest tile


def own_features(g: np.ndarray) -> dict:
    """Lab 3 homework: features for what the seven did not see.

    The worst errors of the seven are photographs whose damage sits on the
    text, or whose text is small: a whole-frame or fixed-tile statistic mixes
    text with margin and table (lab 1: the same glare over text and over
    margin gives 0.47 and 0.82). So: the sharpness of the tiles that hold the
    most ink (an 8 x 8 grid, the quarter of tiles with the darkest 5th
    percentile), as their 10th and 50th percentile; and the median height of
    ink blobs, a proxy for how many pixels a character has.
    """
    n = 8
    h, w = g.shape
    tiles = [g[i * h // n:(i + 1) * h // n, j * w // n:(j + 1) * w // n] for i in range(n) for j in range(n)]
    ink = np.array([np.percentile(t, 5) for t in tiles])
    sharp = np.array([cv2.Laplacian(t, cv2.CV_64F).var() for t in tiles])
    text = np.argsort(ink)[: len(tiles) // 4]
    binar = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 10)
    _, _, st, _ = cv2.connectedComponentsWithStats(binar, connectivity=8)
    hh = st[1:, cv2.CC_STAT_HEIGHT]
    hh = hh[(hh >= 2) & (hh <= 40)]
    return {"text_lapvar_p10": float(np.percentile(sharp[text], 10)),
            "text_lapvar_p50": float(np.median(sharp[text])),
            "blob_height_med": float(np.median(hh)) if len(hh) else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="group_strict")
    ap.add_argument("--own", action="store_true", help="add the lab-3 homework features")
    ap.add_argument("--out", default="models/baseline")
    a = ap.parse_args()
    cfg = load_config()
    df = train_table(cfg)
    df["fold"] = assign_folds(df, a.split, 4)

    def feats(i):
        g = letterbox(cache_path(cfg, "train", i), 768)
        return {**lab3_features(g), **(own_features(g) if a.own else {})}

    with ThreadPoolExecutor(6) as ex:
        X = pd.DataFrame(list(ex.map(feats, df["image_id"])), index=df.index)
    y = df[TARGET].to_numpy()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imps = []
    for k in range(4):
        tr, va = df["fold"] != k, df["fold"] == k
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=42)
        m.fit(X[tr], y[tr])
        p = np.clip(m.predict(X[va]), 0, 1)
        df.loc[va, ["image_id", TARGET, "eval_ok", "family"]].assign(pred=p).to_csv(
            out / f"baseline_768_fold{k}_seed42_val.csv", index=False)
        r = permutation_importance(m, X[va], y[va], scoring="neg_root_mean_squared_error",
                                   n_repeats=5, random_state=42)
        imps.append(pd.Series(r.importances_mean, index=X.columns))
    print("permutation importance (RMSE rise), mean over folds:")
    print(pd.concat(imps, axis=1).mean(1).sort_values(ascending=False).round(4).to_string())
    print(f"-> {out}; score it with: python scripts/oof.py {out}")


if __name__ == "__main__":
    main()
