"""Learn which SAM candidate is the page, from the hand marks (scripts/label_masks.py).

    python -m scripts.page_mask_sam --eval data/work/labelstudio/marks.csv --emb-cache data/work/sam_emb \
        --device cpu --out data/work/mask_sam_marks          # every candidate of the marked photographs
    python -m scripts.sam_ranker data/work/mask_sam_marks_cands.csv data/work/sam_ranker.pkl

A candidate is the page when its IoU with the true page (the mask that was
marked good, or the polygon drawn on a bad one) is at least 0.9: "good"
marks accept a mask that is mostly the page, small bends not traced, so a
finer target would learn the old masks' habits. Gradient-boosted trees on
the measurements of page_mask_sam.candidates (RANKER_FEATURES), relative
ones included (a candidate against the photograph's others).

Photographs of one page look alike (same layout, often the same room), so
the report is cross-validated by page (GroupKFold over page_id): every
number is on pages the ranker did not learn from. It prints the share of
photographs whose chosen candidate is right, by kind of mark, and how right
the confident ones are at a few probability thresholds (page_mask_sam.py
--min-p), overall and on the photographs the rule-based checks call
uncertain (most of the photographs still unmarked). The saved ranker is
then fitted on every mark. Training photographs only: test photographs are
never marked.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from scripts.page_mask_sam import RANKER_FEATURES


def model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                          random_state=0)


def report(pick: pd.DataFrame, name: str) -> None:
    right = pick["iou"] >= 0.9
    print(f"{name}: {len(pick)} photographs, chosen right {right.mean():.3f}; by mark: "
          + ", ".join(f"{k} {v.mean():.3f} (n {len(v)})" for k, v in right.groupby(pick["kind"])))
    for t in (0.8, 0.9, 0.95):
        conf = pick["p"] >= t
        print(f"  --min-p {t}: confident {conf.mean():.2f}, of those right {right[conf].mean():.3f}; "
              f"uncertain right {right[~conf].mean():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cands", type=Path, help="<out>_cands.csv of page_mask_sam.py --eval")
    ap.add_argument("out", type=Path)
    ap.add_argument("--marks", type=Path, default=Path("data/work/labelstudio/marks.csv"))
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    c = pd.read_csv(a.cands)
    marks = pd.read_csv(a.marks).set_index("image_id")
    page = pd.read_csv("data/raw/train.csv").set_index("image_id")["page_id"]
    c["kind"] = marks.loc[c["image_id"], "verdict"].to_numpy() + "_" + marks.loc[c["image_id"], "masks"].to_numpy()
    X, y, groups = c[RANKER_FEATURES].astype(float), (c["iou"] >= 0.9).astype(int), page.loc[c["image_id"]].to_numpy()
    c["p"] = np.nan
    for tr, va in GroupKFold(a.folds).split(X, y, groups):
        c.loc[c.index[va], "p"] = model().fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
    pick = c.loc[c.groupby("image_id")["p"].idxmax()]
    report(pick, f"ranker, {a.folds}-fold by page")
    report(pick[~pick["checks_ok"]], "of those, uncertain by the checks")
    rule = c[c["chosen"]]
    print(f"the --eval run's own choice: right {(rule['iou'] >= 0.9).mean():.3f}; by mark: "
          + ", ".join(f"{k} {v.mean():.3f}" for k, v in (rule["iou"] >= 0.9).groupby(rule["kind"])))
    a.out.write_bytes(pickle.dumps(model().fit(X, y)))
    print(f"fitted on all {c['image_id'].nunique()} photographs ({len(c)} candidates) -> {a.out}")


if __name__ == "__main__":
    main()
