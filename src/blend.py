"""Blends of model folders: T62 view-balanced groups, T63 Caruana / NNLS / rank average, T61 calibration.

A blend is a yaml file (configs/blends/*.yaml):

    groups:                       # each group: the mean of its folders (each folder: its seed mean)
      photo: [models/d_dinov2_ld, models/d_dinov2_b_868]
      rect:  [models/d_dinov2_ld_rect, models/d_dinov2_ld_rect644]
    method: fixed                 # fixed | mean | caruana | nnls | rank
    weights: {photo: 0.5, rect: 0.5}   # method fixed only
    caruana_iters: 50             # greedy forward selection with replacement (Caruana et al. 2004)
    calibrate: null               # null | linear | linear_test | logit_test | shift_band | shift_gap | isotonic (T61), fitted on the out-of-fold rows
    test_dir: data/work/testpreds # <folder name>.csv with a `mean` column (scripts/test_preds.py)
    test_from: {photo: data/work/allpreds/x_all.csv}   # T52: a group's test predictions from models trained on
                                  # every photograph (logs/all_data.sh); its weights and calibration still come
                                  # from the group's fold models out of fold, which stand in for them

Units of blending are the groups (a folder outside any group can be its own
group of one). Learned weights and calibration are scored honestly: for fold
k they are fitted on the other three folds' out-of-fold rows (nested CV),
and refitted on all of them for the test predictions. Fitting uses eval_ok
rows only. Each test photograph's prediction depends on that photograph alone
(rank: percentiles among the training rows, not among the test photographs).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.results import load_oof, oof_mean

METHODS = ("fixed", "mean", "caruana", "nnls", "rank")
KEYS = {"groups", "method", "weights", "caruana_iters", "calibrate", "test_dir", "test_from"}


def _rmse(p, y) -> float:
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def weights_for(method: str, X: np.ndarray, y: np.ndarray, names: list[str], c: dict) -> np.ndarray:
    """Weights (summing to 1) of the columns of X, fitted to y."""
    m = X.shape[1]
    if method in ("mean", "rank"):
        return np.full(m, 1 / m)
    if method == "fixed":
        w = c.get("weights") or {}
        missing = set(names) - set(w)
        if missing:
            raise SystemExit(f"blend: weights missing for {sorted(missing)}")
        v = np.array([float(w[n]) for n in names])
        return v / v.sum()
    if method == "nnls":
        from scipy.optimize import nnls
        v, _ = nnls(X, y)
        return v / v.sum() if v.sum() > 0 else np.full(m, 1 / m)
    if method == "caruana":
        counts = np.zeros(m)
        cur = np.zeros(len(y))
        for t in range(int(c.get("caruana_iters", 50))):
            errs = [_rmse((cur * t + X[:, j]) / (t + 1), y) for j in range(m)]
            j = int(np.argmin(errs))
            counts[j] += 1
            cur = (cur * t + X[:, j]) / (t + 1)
        return counts / counts.sum()
    raise SystemExit(f"blend.method must be one of {METHODS}, got {method!r}")


def combine(method: str, X: np.ndarray, w: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """The blended prediction of the rows of X.

    rank: each member's value becomes its percentile among the reference rows
    `ref` (the training rows' out-of-fold predictions, never other test rows),
    the percentiles are averaged with the weights and mapped back onto the
    quantiles of the reference rows' weighted mean. Per photograph, like the rest."""
    lin = X @ w
    if method != "rank":
        return lin
    ref = X if ref is None else ref
    pct = np.column_stack([np.searchsorted(np.sort(ref[:, j]), X[:, j], side="right") / len(ref)
                           for j in range(X.shape[1])])
    return np.quantile(ref @ w, np.clip(pct @ w, 0, 1))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _gap_design(p, gap):
    p, gap = np.asarray(p, float), np.asarray(gap, float)
    return np.c_[np.ones(len(p)), gap ** 2, p, p ** 2]


def _label_shift(p: np.ndarray, s: np.ndarray) -> np.ndarray:
    """E[y] under N(p, s^2) on [0, 1] reweighted by test_weights (p_test / p_train): shift_band and shift_gap."""
    from src.results import SPREAD, TRAIN_MEAN
    grid = np.linspace(0, 1, 401)
    k = np.exp(-0.5 * ((grid[None, :] - p[:, None]) / np.maximum(s, 1e-3)[:, None]) ** 2)
    k = k * (1 + SPREAD * (grid - TRAIN_MEAN) ** 2)
    return (k * grid).sum(1) / k.sum(1)


class Calibrator:
    """T61 a monotone map of the blend fitted on out-of-fold rows: linear a + b p, or isotonic.

    linear_test (T84): the linear map fitted with the rows weighted to the test labels' spread
    (src.results.test_weights), so it stretches the predictions as far as a test-like label mix asks.
    logit_test: sigmoid(a logit(p) + b) with the same weights, a map that bends at the ends (8 Dec).
    shift_band: the label-shift adjustment of Balanced MSE (Ren et al. 2022): the prediction as N(p, s^2) on
    [0, 1], reweighted by test_weights (p_test / p_train), predicts its mean; s is the residual sd of the
    out-of-fold rows in five quantile bands of p, since the models are surer near 1 (logs/_bayes_shift.py).
    shift_gap: the same adjustment with each photograph's own noise, s^2 = a + b gap^2 + c p + d p^2, fitted by least
    squares on the out-of-fold squared residuals; gap = |group 1 - group 2|, the two families' disagreement on that
    photograph (one image's own predictions). Needs exactly two groups (9 Dec, logs/_cal_better.py)."""

    def __init__(self, kind: str | None):
        if kind not in (None, "linear", "linear_test", "logit_test", "shift_band", "shift_gap", "isotonic"):
            raise SystemExit(f"blend.calibrate must be null, linear, linear_test, logit_test, shift_band, shift_gap or "
                             f"isotonic, got {kind!r}")
        self.kind = kind

    def fit(self, p, y, gap=None):
        if self.kind == "shift_gap" and gap is None:
            raise ValueError("calibrate shift_gap needs each photograph's gap between the two groups")
        if self.kind == "linear":
            self.ab = np.polyfit(p, y, 1)
        elif self.kind == "linear_test":
            from src.results import test_weights
            self.ab = np.polyfit(p, y, 1, w=np.sqrt(test_weights(y)))    # polyfit weighs the residuals
        elif self.kind == "logit_test":
            from scipy.optimize import minimize

            from src.results import test_weights
            w, z = test_weights(y), _logit(p)
            self.ab = minimize(lambda c: np.average((_sigmoid(c[0] * z + c[1]) - y) ** 2, weights=w), [1.0, 0.0],
                               method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 4000}).x
        elif self.kind == "shift_band":
            self.edges = np.quantile(p, np.linspace(0, 1, 6))[1:-1]
            band = np.searchsorted(self.edges, p)
            self.sd = np.array([np.std(y[band == j] - p[band == j]) for j in range(5)])
        elif self.kind == "shift_gap":
            self.coef = np.linalg.lstsq(_gap_design(p, gap), (np.asarray(y) - p) ** 2, rcond=None)[0]
        elif self.kind == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
        return self

    def __call__(self, p, gap=None):
        if self.kind == "shift_gap" and gap is None:
            raise ValueError("calibrate shift_gap needs each photograph's gap between the two groups")
        if self.kind in ("linear", "linear_test"):
            return np.clip(np.polyval(self.ab, p), 0, 1)
        if self.kind == "logit_test":
            return _sigmoid(self.ab[0] * _logit(p) + self.ab[1])
        if self.kind == "shift_band":
            p = np.asarray(p, float)
            return _label_shift(p, self.sd[np.searchsorted(self.edges, p)])
        if self.kind == "shift_gap":
            p = np.asarray(p, float)
            return _label_shift(p, np.sqrt(np.clip(_gap_design(p, gap) @ self.coef, 1e-5, None)))
        if self.kind == "isotonic":
            return self.iso.predict(p)
        return p


def _gap(X: np.ndarray) -> np.ndarray | None:
    """Each photograph's disagreement between the first two groups (shift_gap); None for fewer than two."""
    return np.abs(X[:, 0] - X[:, 1]) if X.shape[1] >= 2 else None


class Blend:
    def __init__(self, c: dict, root: Path = Path(".")):
        unknown = set(c) - KEYS
        if unknown:
            raise SystemExit(f"blend: unknown keys {sorted(unknown)}; known: {sorted(KEYS)}")
        self.c = c
        self.groups = {g: [Path(f) for f in (fs if isinstance(fs, list) else [fs])]
                       for g, fs in c["groups"].items()}
        self.method = c.get("method", "mean")
        if self.method not in METHODS:
            raise SystemExit(f"blend.method must be one of {METHODS}, got {self.method!r}")
        self.cal = c.get("calibrate")
        if self.cal == "shift_gap" and len(self.groups) != 2:
            raise SystemExit(f"blend.calibrate shift_gap needs exactly two groups, got {len(self.groups)}")
        self.test_dir = Path(c.get("test_dir", "data/work/testpreds"))
        self.test_from = {g: Path(f) for g, f in (c.get("test_from") or {}).items()}
        if set(self.test_from) - set(self.groups):
            raise SystemExit(f"blend.test_from: {sorted(set(self.test_from) - set(self.groups))} are not groups")

    @classmethod
    def from_yaml(cls, path) -> Blend:
        return cls(yaml.safe_load(Path(path).read_text()))

    # ---------------------------------------------------------------- out of fold
    def table(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(rows: usability, eval_ok, fold; X: one column per group) over the photographs every folder has."""
        cols, rows = {}, None
        for g, fs in self.groups.items():
            parts = [oof_mean(f, eval_ok=False) for f in fs]
            rows = parts[0][["usability", "eval_ok", "fold"]] if rows is None else rows
            cols[g] = pd.concat([p["pred"] for p in parts], axis=1).mean(axis=1, skipna=False)
        X = pd.DataFrame(cols).dropna()
        return rows.loc[X.index], X

    def oof(self) -> pd.DataFrame:
        """Honest out-of-fold blend: weights and calibration for fold k fitted on the other folds."""
        rows, X = self.table()
        y, ok, fold = rows["usability"].to_numpy(), rows["eval_ok"].to_numpy() == 1, rows["fold"].to_numpy()
        names, Xa = list(X.columns), X.to_numpy()
        out = np.zeros(len(y))
        self.fold_weights = {}
        for k in np.unique(fold):
            tr, te = (fold != k) & ok, fold == k
            w = weights_for(self.method, Xa[tr], y[tr], names, self.c)
            self.fold_weights[int(k)] = w
            cal = Calibrator(self.cal).fit(combine(self.method, Xa[tr], w, Xa[tr]), y[tr], _gap(Xa[tr]))
            out[te] = cal(combine(self.method, Xa[te], w, Xa[tr]), _gap(Xa[te]))
        return pd.DataFrame({"usability": y, "eval_ok": ok.astype(int), "fold": fold, "pred": out}, index=X.index)

    def fit_all(self, exclude_fold: int | None = None):
        """Weights and calibration on the out-of-fold rows; without `exclude_fold`'s rows when given
        (the pseudo-labels of a student validated on that fold must not be fitted on its labels)."""
        rows, X = self.table()
        y, ok = rows["usability"].to_numpy(), rows["eval_ok"].to_numpy() == 1
        if exclude_fold is not None:
            ok &= rows["fold"].to_numpy() != exclude_fold
        self.names = list(X.columns)
        self.ref = X.to_numpy()[ok]
        self.w = weights_for(self.method, self.ref, y[ok], self.names, self.c)
        self.calibrator = Calibrator(self.cal).fit(combine(self.method, self.ref, self.w, self.ref), y[ok], _gap(self.ref))
        return self

    # ---------------------------------------------------------------- test
    def test(self, column: str = "mean") -> pd.Series:
        """Blend of the test predictions with the weights fitted on all out-of-fold rows.

        `column`: mean (every fold checkpoint) or fold<k> (only the checkpoints that never saw
        fold k: the pseudo-labels of a student validated on fold k, T55)."""
        if not hasattr(self, "w"):
            self.fit_all()
        cols = {}
        for g, fs in self.groups.items():
            if g in self.test_from:
                if column != "mean":
                    raise SystemExit(f"blend.test_from has no fold columns ({column}): all-data models saw every fold")
                cols[g] = pd.read_csv(self.test_from[g]).set_index("image_id")["usability"]
                continue
            parts = []
            for f in fs:
                p = self.test_dir / f"{f.name}.csv"
                if not p.exists():
                    raise SystemExit(f"{p} missing: python scripts/test_preds.py {f}")
                d = pd.read_csv(p).set_index("image_id")
                seeds = " ".join(map(str, sorted(int(s) for s in load_oof(f, eval_ok=False)["seed"].unique())))
                if "seeds" not in d or str(d["seeds"].iloc[0]) != seeds:     # the upload must be the OOF's models
                    raise SystemExit(f"{p}: seeds {d['seeds'].iloc[0] if 'seeds' in d else 'unrecorded'}, "
                                     f"OOF seeds {seeds}: python scripts/test_preds.py {f}")
                parts.append(d[column])
            cols[g] = pd.concat(parts, axis=1).mean(axis=1, skipna=False)
        X = pd.DataFrame(cols)[self.names].dropna()
        p = self.calibrator(combine(self.method, X.to_numpy(), self.w, self.ref), _gap(X.to_numpy()))
        return pd.Series(np.clip(p, 0, 1), index=X.index, name="usability")
