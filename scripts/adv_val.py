"""Adversarial validation: how different are the test photographs from the training ones?

    python scripts/adv_val.py [--size 518] [--out data/work/adv.csv]

Embeds every photograph with the frozen, pretrained DINOv2 ViT-B/14 (CLS and
mean patch token), then fits a logistic regression to tell training from
test photographs, cross-validated (5 folds). An AUC near 0.5 means the two
sets look alike; near 1 means a model can tell them apart, and the photos it
is most sure about show what is new in the test set. Writes each photo's
out-of-fold test probability to --out, which can also weight the training
photographs towards the test distribution. Uses the test pixels only, never
a test label (allowed: practices/README.md, section 2).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class Imgs(Dataset):
    def __init__(self, paths, size):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        im.thumbnail((self.size, self.size))
        canvas = Image.new("RGB", (self.size, self.size), (128, 128, 128))
        canvas.paste(im, ((self.size - im.width) // 2, (self.size - im.height) // 2))
        x = torch.from_numpy(np.asarray(canvas, np.float32) / 255).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        return (x - mean) / std


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", type=int, default=518)
    ap.add_argument("--out", type=Path, default=Path("data/work/adv.csv"))
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    raw = Path("data/raw")
    tr = pd.read_csv(raw / "train.csv")[["image_id"]].assign(split="train")
    te = pd.read_csv(raw / "sample_submission.csv")[["image_id"]].assign(split="test")
    d = pd.concat([tr, te], ignore_index=True)
    paths = [raw / s / f"{i}.jpg" for i, s in zip(d.image_id, d.split, strict=True)]
    m = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0,
                          img_size=a.size).cuda().eval()
    feats = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x in DataLoader(Imgs(paths, a.size), batch_size=32, num_workers=5):
            t = m.forward_features(x.cuda())
            feats.append(torch.cat([t[:, 0], t[:, m.num_prefix_tokens:].mean(1)], 1).float().cpu())
    x = torch.cat(feats).numpy()
    y = (d.split == "test").to_numpy().astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
    p = cross_val_predict(clf, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    print(f"train-vs-test AUC {roc_auc_score(y, p):.3f} (0.5: indistinguishable)")
    d["p_test"] = p
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    np.save(a.out.with_suffix(".npy"), x)
    print(d.groupby("split").p_test.describe())
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
