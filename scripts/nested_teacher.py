"""T53 leak test: per-fold distillation teachers, clean and leaky, of the same strength.

    python scripts/nested_teacher.py models/tricks/T53_teacher data/work/teacher/nested

<src>/x<m> holds a teacher trained with `split.drop_fold: m` and validated on
the other folds (configs/tricks/T53_teacher_x<m>.yaml). For a student
validated on fold k, a training photograph in fold j gets
  clean/fold<k>.csv: the prediction of x<k>, trained on the folds other than
                     j and k: it never saw the student's validation fold;
  leaky/fold<k>.csv: the prediction of x<m>, m the lowest fold other than
                     j and k: trained on as many folds, fold k among them.
Both teachers learn from two folds, so the students differ only in whether
their teacher saw the validation fold: their OOF difference is the leak.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.results import VAL  # noqa: E402


def predictions(folder: Path) -> dict[int, pd.Series]:
    """Fold j -> the seed-mean prediction by image_id."""
    parts = {}
    for f in folder.glob("*_val.csv"):
        m = VAL.search(f.name)
        if m:
            parts.setdefault(int(m.group(1)), []).append(pd.read_csv(f).set_index("image_id")["pred"])
    return {j: pd.concat(ps, axis=1).mean(axis=1) for j, ps in parts.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-folds", type=int, default=4)
    a = ap.parse_args()
    folds = range(a.n_folds)
    x = {m: predictions(a.src / f"x{m}") for m in folds}
    for m in folds:
        missing = [j for j in folds if j != m and j not in x[m]]
        if missing:
            raise SystemExit(f"{a.src}/x{m}: folds {missing} not done")
    for kind in ("clean", "leaky"):
        (a.out / kind).mkdir(parents=True, exist_ok=True)
    for k in folds:
        others = [j for j in folds if j != k]
        clean = pd.concat([x[k][j] for j in others])
        leaky = pd.concat([x[min(m for m in folds if m not in (j, k))][j] for j in others])
        for kind, s in (("clean", clean), ("leaky", leaky)):
            s.rename("pred").rename_axis("image_id").reset_index().to_csv(a.out / kind / f"fold{k}.csv", index=False)
        print(f"fold {k}: {len(clean)} training photographs per teacher", file=sys.stderr)


if __name__ == "__main__":
    main()
