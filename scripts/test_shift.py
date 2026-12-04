"""T57 which test photographs look unlike the training set (the README's "pages photographed separately").

    python scripts/test_shift.py data/work/emb/dinov2_b_644 [--blend configs/blends/views11.yaml]

Per photograph, three measures, each from that photograph alone against the
training set (an analysis for training-time decisions: sample weights T34,
pseudo-label selection, TTA choice; nothing here feeds a test prediction):

  p_test     adversarial validation: how sure a classifier is that it is a
             test photograph (data/work/adv.csv, scripts/adv_val.py)
  knn        cosine distance to the nearest training photograph in a frozen
             embedding (scripts/embed.py); for training rows, to the nearest
             training photograph of another page (so the two are comparable)
  disagree   |photo-view group - rect-view group| of a blend's predictions
             (out-of-fold for training rows, test predictions for test rows)

Writes data/work/test_shift.csv and prints how the test set's distribution
of each measure compares with the training set's.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def knn_distance(E: np.ndarray, ids: pd.DataFrame, page: pd.Series) -> np.ndarray:
    import torch
    X = torch.nn.functional.normalize(torch.from_numpy(E.astype(np.float32)), dim=1)
    tr = np.flatnonzero(ids["split"].to_numpy() == "train")
    trp = page.reindex(ids["image_id"].iloc[tr]).to_numpy()
    out = np.zeros(len(ids), np.float32)
    for s in range(0, len(ids), 512):
        sim = X[s:s + 512] @ X[tr].T                              # (b, n_train)
        for j, row in enumerate(range(s, min(s + 512, len(ids)))):
            if ids["split"].iat[row] == "train":                  # exclude its own page
                sim[j, torch.from_numpy(trp == page.get(ids["image_id"].iat[row], -1))] = -2
        out[s:s + 512] = 1 - sim.max(1).values.numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("emb", type=Path, nargs="?")
    ap.add_argument("--blend", type=Path)
    a = ap.parse_args()
    page = pd.read_csv("data/raw/train.csv").set_index("image_id")["page_id"]
    adv = pd.read_csv("data/work/adv.csv").set_index("image_id")
    d = adv[["split", "p_test"]].copy()
    if a.emb:
        ids = pd.read_csv(a.emb / "ids.csv")
        k = knn_distance(np.load(a.emb / "emb.npy"), ids, page)
        d["knn"] = pd.Series(k, index=ids["image_id"]).reindex(d.index)
    if a.blend:
        from src.blend import Blend
        b = Blend.from_yaml(a.blend)
        if len(b.groups) != 2:
            raise SystemExit("--blend: needs exactly two groups (e.g. photo and rect)")
        g1, g2 = list(b.groups)
        _, X = b.table()
        dis_tr = (X[g1] - X[g2]).abs()
        b1, b2 = Blend({**b.c, "groups": {g1: b.c["groups"][g1]}, "method": "mean"}), \
            Blend({**b.c, "groups": {g2: b.c["groups"][g2]}, "method": "mean"})
        dis_te = (b1.test() - b2.test()).abs()
        d["disagree"] = pd.concat([dis_tr, dis_te]).reindex(d.index)
    d.to_csv("data/work/test_shift.csv")
    for c in [c for c in ("p_test", "knn", "disagree") if c in d]:
        tr, te = d.loc[d["split"] == "train", c].dropna(), d.loc[d["split"] == "test", c].dropna()
        q = tr.quantile([0.5, 0.9, 0.99]).to_numpy()
        print(f"{c:>9}: train median {q[0]:.4f} p90 {q[1]:.4f} p99 {q[2]:.4f} | test median {te.median():.4f}; "
              f"test above train p90 {(te > q[1]).mean():.1%}, above p99 {(te > q[2]).mean():.1%}")
    print(f"-> data/work/test_shift.csv ({len(d)} rows)")


if __name__ == "__main__":
    main()
