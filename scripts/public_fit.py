"""Predict a submission's public score from its out-of-fold predictions, before uploading it.

    python scripts/public_fit.py predict configs/blends/c9_linear.yaml       # a blend yaml (nested OOF)
    python scripts/public_fit.py predict models/combo/c12_nopseudo_ck        # folders: their plain mean
    python scripts/public_fit.py fit                                         # the fit and its residuals
    python scripts/public_fit.py record x.csv configs/blends/x.yaml --hypothesis "..."   # before the upload
    python scripts/public_fit.py score x.csv 0.12233 --ref 59452382          # after it

The ledger reports/submissions.csv holds one row per upload: its OOF
sources, the hypothesis it tests, the predicted public score (written
before the upload) and the actual one. Past uploads with a public score
fit public^2 = a + b * oof^2 (the test adds its own error in quadrature,
EXPERIMENTS.md leaderboard checks), twice:

  plain     the OOF RMSE of the eval_ok photographs;
  weighted  the same with weights 1 + 6.03 (y - 0.748)^2, which make the
            training mean (0.748) score 0.280, as it does on the public
            board (README): the test labels are more spread out. It
            predicted the calibration's public gain (TRICKS.md "Test
            transfer"), which plain OOF missed.

The weighted fit is the prediction; the plain one is printed beside it.
OOF on the 6-fold split is more optimistic than on the 4-fold one:
0.0048 for the current setup (c12 vs c19, single-run, page bootstrap
[+0.0017, +0.0082]; the seeds differ too), 0.0019 on the old proxy
(c6_proxy vs proxy). 6-fold OOF gets 0.0048 added before the fit. A miss beyond the fit's residual sd is a finding to explain. The
public board is about 16 test pages: it tests hypotheses, it does not
rank close models.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.blend import Blend  # noqa: E402
from src.results import folds_of, test_weights  # noqa: E402

LEDGER = Path("reports/submissions.csv")
SIX_FOLD = 0.0048                           # 6-fold OOF optimism against 4-fold (c12 vs c19, 6 Dec)


def oof_scores(source: str) -> tuple[float, float, int]:
    """(plain, weighted) OOF RMSE of a blend yaml or of the plain mean of ';'-separated folders, and its folds."""
    if source.endswith(".yaml"):
        b = Blend.from_yaml(source)
    else:
        folders = source.split(";")
        b = Blend({"groups": {Path(f).name: [f] for f in folders}, "method": "mean"})
    o = b.oof()
    o = o[o["eval_ok"] == 1]
    y, p = o["usability"].to_numpy(), o["pred"].to_numpy()
    w = test_weights(y)
    n = max(folds_of(f) for g in b.groups.values() for f in g)
    return float(np.sqrt(np.mean((p - y) ** 2))), float(np.sqrt(np.sum(w * (p - y) ** 2) / w.sum())), n


def fit(ledger: pd.DataFrame, col: str) -> tuple[np.ndarray, float]:
    d = ledger.dropna(subset=["public", col])
    oof = d[col] + SIX_FOLD * (d["n_folds"] == 6)
    A = np.c_[np.ones(len(d)), oof ** 2]
    c = np.linalg.lstsq(A, d["public"] ** 2, rcond=None)[0]
    res = np.sqrt(np.clip(A @ c, 0, None)) - d["public"]
    return c, float(res.std(ddof=2))


def predicted(c: np.ndarray, oof: float, n_folds: int) -> float:
    return float(np.sqrt(max(c[0] + c[1] * (oof + SIX_FOLD * (n_folds == 6)) ** 2, 0)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["predict", "fit", "record", "score"])
    ap.add_argument("args", nargs="*", help="predict: source; record: file source; score: file public")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--ref", type=int, default=None)
    a = ap.parse_args()
    ledger = pd.read_csv(LEDGER)
    if a.mode == "score":
        file, public = a.args
        if (ledger["file"] == file).sum() != 1:
            raise SystemExit(f"{file}: not exactly one row in {LEDGER} (record it first, or check the name)")
        ledger.loc[ledger["file"] == file, ["public", "kaggle_ref"]] = [float(public), a.ref]
        ledger.to_csv(LEDGER, index=False, float_format="%.5f")
        return
    fits = {col: fit(ledger, col) for col in ("oof_w", "oof")}
    if a.mode == "fit":
        for col, (c, sd) in fits.items():
            d = ledger.dropna(subset=["public", col])
            print(f"{col}: public^2 = {c[0]:.5f} + {c[1]:.3f} oof^2 over {len(d)} uploads, residual sd {sd:.4f}")
            for _, r in d.iterrows():
                print(f"  {r['file']:34s} oof {r[col]:.4f}  public {r['public']:.5f}  fit {predicted(c, r[col], r['n_folds']):.5f}")
        return
    source = a.args[-1]
    plain, weighted, n = oof_scores(source)
    (cw, sw), (cp, sp) = fits["oof_w"], fits["oof"]
    pred = predicted(cw, weighted, n)
    print(f"{source}: OOF {plain:.4f}, weighted {weighted:.4f} ({n} folds)")
    print(f"predicted public {pred:.4f} +- {sw:.4f} (weighted fit); plain fit {predicted(cp, plain, n):.4f} +- {sp:.4f}")
    if a.mode == "record":
        if a.args[0] in set(ledger["file"]):
            raise SystemExit(f"{a.args[0]} is already in {LEDGER}")
        row = dict(date=pd.Timestamp.utcnow().strftime("%Y-%m-%d"), file=a.args[0], sources=source,
                   hypothesis=a.hypothesis, n_folds=n, oof=plain, oof_w=weighted, pred_public=pred)
        pd.concat([ledger, pd.DataFrame([row])]).to_csv(LEDGER, index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
