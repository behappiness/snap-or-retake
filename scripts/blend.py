"""Score a blend of model folders honestly, compare blend methods, and write its submission.

    python scripts/blend.py configs/blends/views11.yaml                     # nested-CV OOF RMSE
    python scripts/blend.py configs/blends/views11.yaml --methods mean caruana nnls rank --calibrate linear isotonic
    python scripts/blend.py configs/blends/views11.yaml --out submissions/x.csv   # + test predictions

See src/blend.py for the yaml. The OOF RMSE printed is the nested one: for
fold k the weights and calibration come from the other folds only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.blend import Blend  # noqa: E402


def score(b: Blend) -> str:
    o = b.oof()
    ok = o["eval_ok"] == 1
    r = float(np.sqrt(((o.loc[ok, "pred"] - o.loc[ok, "usability"]) ** 2).mean()))
    w = np.mean(list(b.fold_weights.values()), axis=0)
    names = list(b.groups)
    return f"OOF RMSE {r:.4f} on {int(ok.sum())}  weights " + " ".join(f"{n} {v:.2f}" for n, v in zip(names, w, strict=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("blend", type=Path)
    ap.add_argument("--methods", nargs="*", help="also try these methods")
    ap.add_argument("--calibrate", nargs="*", help="also try these calibrations (linear, isotonic)")
    ap.add_argument("--out", type=Path, help="write the test submission here")
    a = ap.parse_args()
    c = yaml.safe_load(a.blend.read_text())
    b = Blend(c)
    rows, X = b.table()
    ok = rows["eval_ok"].to_numpy() == 1
    y = rows["usability"].to_numpy()
    for g in X.columns:
        print(f"  {g:>12}: {np.sqrt(((X[g].to_numpy() - y)[ok] ** 2).mean()):.4f}")
    print(f"{a.blend.stem} [{b.method}, calibrate {b.cal}]: {score(b)}")
    for m in a.methods or []:
        print(f"  method {m}: {score(Blend({**c, 'method': m}))}")
    for k in a.calibrate or []:
        print(f"  calibrate {k}: {score(Blend({**c, 'calibrate': k}))}")
    if a.out:
        p = b.test()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        p.round(5).reset_index().to_csv(a.out, index=False)
        print(f"{len(p)} rows, mean {p.mean():.4f} -> {a.out}")


if __name__ == "__main__":
    main()
