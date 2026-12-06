"""The out-of-fold predictions of a model folder, for any number of seeds (T49).

A fold run writes `<name>_fold<k>_seed<s>_val.csv`. A seed counts once all
of its folds are there; scores are computed on the eval_ok rows.

Two numbers describe a multi-seed experiment:
  single   the RMSE one training run gives, averaged over the seeds' squared
           errors (what a single model of this config scores, with the seed
           noise averaged out): the number to compare tricks by;
  ensemble the RMSE of the seeds' averaged predictions (what submitting all
           seeds together would score).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

VAL = re.compile(r"_fold(\d+)_seed(\d+)_val\.csv$")


def folds_of(folder: str | Path) -> int:
    """The number of folds of a model folder's split (its config.yaml; 4 for folders without one)."""
    cfg = Path(folder) / "config.yaml"
    return int(yaml.safe_load(cfg.read_text())["split"]["n_folds"]) if cfg.exists() else 4


def load_oof(folder: str | Path, n_folds: int | None = None, eval_ok: bool = True) -> pd.DataFrame:
    """Rows image_id, usability, eval_ok, fold, seed, pred for every complete seed of `folder`.

    A seed is complete with `n_folds` folds: by default the folder's own
    split (its config.yaml; 4 for folders without one)."""
    folder = Path(folder)
    n_folds = n_folds or folds_of(folder)
    parts = []
    for f in sorted(folder.glob("*_val.csv")):
        m = VAL.search(f.name)
        if not m:
            continue
        d = pd.read_csv(f)
        parts.append(d.assign(fold=int(m.group(1)), seed=int(m.group(2))))
    if not parts:
        raise SystemExit(f"{folder}: no *_fold<k>_seed<s>_val.csv files")
    df = pd.concat(parts, ignore_index=True)
    full = df.groupby("seed")["fold"].nunique()
    done = full[full == n_folds].index
    if len(done) == 0:
        raise SystemExit(f"{folder}: no seed has all {n_folds} folds yet ({full.to_dict()})")
    df = df[df["seed"].isin(done)]
    return df[df["eval_ok"] == 1] if eval_ok else df


TRAIN_MEAN, SPREAD = 0.748, 6.03


def test_weights(y) -> np.ndarray:
    """Weights that make the out-of-fold rows look like the test labels' spread (6 Dec).

    1 + 6.03 (y - 0.748)^2 makes the training mean score 0.280 RMSE on the
    weighted rows, as it does on the public board (0.275 private; 0.230 in
    CV; README): the test labels are more spread out. A model choice made on
    this score weighs the extremes the way the test does.
    """
    return 1 + SPREAD * (np.asarray(y, float) - TRAIN_MEAN) ** 2


def calibrated(P: pd.DataFrame, y: pd.Series, fold: pd.Series) -> pd.DataFrame:
    """Each seed's predictions through a linear map fitted on the other folds' rows (T61, nested).

    Separates how well a model orders the photographs from how much it shrinks
    its predictions to the mean, which a final linear calibration removes."""
    out = P.copy()
    f = fold.loc[P.index].to_numpy()
    for s in P.columns:
        p = P[s].to_numpy()
        for k in np.unique(f):
            a, b = np.polyfit(p[f != k], y.to_numpy()[f != k], 1)
            out.loc[f == k, s] = np.clip(a * p[f == k] + b, 0, 1)
    return out


def seed_matrix(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """(labels by image_id, predictions with one column per seed)."""
    P = df.pivot_table(index="image_id", columns="seed", values="pred")
    y = df.groupby("image_id")["usability"].first().loc[P.index]
    return y, P


def scores(folder: str | Path) -> dict:
    """Per-seed RMSE, the single-run RMSE (seed-averaged MSE) and the seed-ensemble RMSE."""
    y, P = seed_matrix(load_oof(folder))
    per = {int(s): float(np.sqrt(((P[s] - y) ** 2).mean())) for s in P.columns}
    se = P.sub(y, axis=0).pow(2)
    return {"seeds": per, "single": float(np.sqrt(se.mean(axis=1).mean())),
            "seed_sd": float(np.std(list(per.values()), ddof=1)) if len(per) > 1 else float("nan"),
            "ensemble": float(np.sqrt(((P.mean(axis=1) - y) ** 2).mean())), "n": int(len(y))}


def oof_mean(folder: str | Path, eval_ok: bool = True) -> pd.DataFrame:
    """One row per photograph: label, fold, and the prediction averaged over seeds (for blending)."""
    df = load_oof(folder, eval_ok=eval_ok)
    g = df.groupby("image_id")
    return pd.DataFrame({"usability": g["usability"].first(), "eval_ok": g["eval_ok"].first(),
                         "fold": g["fold"].first(), "pred": g["pred"].mean()})


def checkpoints(folder: str | Path, fold: int | str) -> list[Path]:
    """Every seed's checkpoint of one fold."""
    cks = sorted(Path(folder).glob(f"*_fold{fold}_seed*.pt"))
    if not cks:
        raise SystemExit(f"{folder}: no checkpoint for fold {fold}")
    return cks


def _rows(folder: Path, seed: int, folds) -> pd.DataFrame | None:
    parts = []
    for k in folds:
        f = sorted(Path(folder).glob(f"*_fold{k}_seed{seed}_val.csv"))
        if not f:
            return None
        parts.append(pd.read_csv(f[0]))
    d = pd.concat(parts)
    return d[d["eval_ok"] == 1].set_index("image_id")


def paired_rmse(a: str | Path, b: str | Path, seed: int, folds) -> tuple[float, float] | None:
    """RMSE of folders a and b on the same seed and folds (shared eval_ok photographs), or None if either is missing."""
    da, db = _rows(Path(a), seed, folds), _rows(Path(b), seed, folds)
    if da is None or db is None:
        return None
    ids = da.index.intersection(db.index)
    r = lambda d: float(np.sqrt(((d.loc[ids, "pred"] - d.loc[ids, "usability"]) ** 2).mean()))  # noqa: E731
    return r(da), r(db)
