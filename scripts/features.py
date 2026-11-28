"""Classical image-quality features of every photograph, for the second stage of the pipeline.

    python scripts/features.py --out data/work/features.csv

Computed from the grey native-resolution cache (configs/data_native.yaml)
only: one image in, one row out, no OCR, no metadata. The page is cut into
a grid of 256 px windows; the windows with the most text (largest grey
spread) carry the sharpness statistics, because blur over a blank margin
costs the OCR nothing (the DIQA literature's text-weighted pooling).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TILE = 256


def features(path: str) -> dict:
    im = np.load(path)
    h, w = im.shape
    f = {"long_side": max(h, w), "short_side": min(h, w), "megapixels": h * w / 1e6}
    g = im.astype(np.float32)
    f.update(mean=g.mean() / 255, std=g.std() / 255,
             p01=np.percentile(g, 1) / 255, p50=np.percentile(g, 50) / 255, p99=np.percentile(g, 99) / 255,
             glare=float((im >= 250).mean()), dark=float((im <= 40).mean()))
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ten = gx * gx + gy * gy
    rows = []
    for y in range(0, h - TILE + 1, TILE):
        for x in range(0, w - TILE + 1, TILE):
            win = g[y:y + TILE, x:x + TILE]
            sd = win.std()
            if sd < 1:
                continue
            l = lap[y:y + TILE, x:x + TILE]
            t = ten[y:y + TILE, x:x + TILE]
            # sharpness normalised by local contrast, so that a dark but sharp window is not "blurred"
            rows.append((sd, l.var() / (sd * sd), np.sqrt(t.mean()) / sd,
                         np.percentile(np.abs(l), 99) / sd, win.mean() / 255))
    a = np.array(rows) if rows else np.zeros((1, 5))
    order = np.argsort(-a[:, 0])
    top = a[order[: max(4, len(a) // 4)]]                          # the most text-rich quarter
    for name, k in (("lapvar", 1), ("tenen", 2), ("lap99", 3)):
        v = top[:, k]
        f.update({f"{name}_mean": v.mean(), f"{name}_p10": np.percentile(v, 10),
                  f"{name}_p50": np.percentile(v, 50), f"{name}_min": v.min()})
        f[f"{name}_all_mean"] = a[:, k].mean()
    f.update(text_contrast=top[:, 0].mean() / 255, text_bright=top[:, 4].mean(),
             text_bright_sd=top[:, 4].std(), n_text_tiles=len(top), frac_textlike=float((a[:, 0] > 25).mean()))
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default="data/work/native")
    ap.add_argument("--out", default="data/work/features.csv")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    paths = sorted(Path(a.work).glob("*_2048/*.npy"))
    with ProcessPoolExecutor(a.workers) as ex:
        feats = list(ex.map(features, map(str, paths), chunksize=16))
    df = pd.DataFrame(feats)
    df.insert(0, "image_id", [p.stem for p in paths])
    df.insert(1, "split", [p.parent.name.split("_")[0] for p in paths])
    df.to_csv(a.out, index=False)
    print(f"{len(df)} rows, {df.shape[1] - 2} features -> {a.out}")


if __name__ == "__main__":
    main()
