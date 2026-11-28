"""Second stage of the pipeline: combine several networks' predictions and the classical features.

    python scripts/stack.py models/a models/b [...] [--features] [--model ridge|lgbm]
    python scripts/stack.py ... --test submissions/a_test.csv submissions/b_test.csv --out submissions/stack.csv

Cross-fitted on the same four group_strict folds as everything else: the
stacker that scores fold k is fitted on the out-of-fold predictions of the
other three folds only, so its out-of-fold RMSE is as honest as a network's.
For a submission it is refitted on every out-of-fold row and applied to the
networks' test predictions (one CSV per model folder, in the same order) and
the test photographs' features. Each test photograph's row still depends
only on that photograph.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import assign_folds


def oof(folder: Path) -> pd.Series:
    files = sorted(folder.glob("*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{folder}: {len(files)} *_val.csv files, expected 4")
    return pd.concat([pd.read_csv(f) for f in files]).set_index("image_id")["pred"]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def design(preds: pd.DataFrame, feats: pd.DataFrame | None) -> np.ndarray:
    x = [logit(preds.to_numpy())]
    if feats is not None:
        f = feats.to_numpy(np.float64)
        x.append(np.sign(f) * np.log1p(np.abs(f)))       # tame the heavy-tailed sharpness measures
    return np.hstack(x)


def fit_predict(kind: str, xtr, ytr, xte, seed: int = 0):
    if kind == "ridge":
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 21)))
        m.fit(xtr, logit(ytr))
        return 1 / (1 + np.exp(-m.predict(xte)))
    import lightgbm as lgb
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.02, num_leaves=8, min_child_samples=40,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                          random_state=seed, verbose=-1)
    m.fit(xtr, ytr)
    return np.clip(m.predict(xte), 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--features", action="store_true", help="add data/work/features.csv")
    ap.add_argument("--model", default="ridge", choices=["ridge", "lgbm"])
    ap.add_argument("--test", nargs="*", type=Path, help="one test prediction CSV per folder")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    train = pd.read_csv("data/raw/train.csv")
    train["fold"] = assign_folds(train, "group_strict", 4)
    train = train.set_index("image_id")
    preds = pd.concat({f.name: oof(f) for f in a.folders}, axis=1).dropna()
    rows = train.loc[preds.index]
    feats_all = pd.read_csv("data/work/features.csv").set_index("image_id") if a.features else None
    fcols = [c for c in feats_all.columns if c != "split"] if a.features else []
    ftr = feats_all.loc[preds.index, fcols] if a.features else None
    x, y, fold = design(preds, ftr), rows["usability"].to_numpy(), rows["fold"].to_numpy()

    out = np.zeros(len(y))
    for k in range(4):
        tr, te = fold != k, fold == k
        out[te] = fit_predict(a.model, x[tr], y[tr], x[te])
    ok = rows["eval_ok"].to_numpy() == 1
    r = lambda p: float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2)))   # noqa: E731
    print("single models:", {c: round(r(preds[c].to_numpy()), 4) for c in preds.columns})
    print(f"mean of models: {r(preds.mean(1).to_numpy()):.4f}")
    print(f"stack ({a.model}{', +features' if a.features else ''}): OOF RMSE {r(out):.4f} on {ok.sum()}")

    if a.test:
        if len(a.test) != len(a.folders):
            raise SystemExit("one --test CSV per folder")
        tp = pd.concat({f.name: pd.read_csv(t).set_index("image_id")["usability"]
                        for f, t in zip(a.folders, a.test, strict=True)}, axis=1)
        fte = feats_all.loc[tp.index, fcols] if a.features else None
        p = fit_predict(a.model, x, y, design(tp, fte))
        sub = pd.DataFrame({"image_id": tp.index, "usability": np.clip(p, 0, 1).round(5)})
        a.out.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(a.out, index=False)
        print(f"{len(sub)} rows -> {a.out}")


if __name__ == "__main__":
    main()
