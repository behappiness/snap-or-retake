"""The paper's state from its SAM outline: bends, folded or torn corners, cuts, holes, tilt.

    python -m scripts.mask_features data/work/mask_sam_v3 --out data/work/mask_features.csv

One row per photograph (train and test), from the raw candidate SAM chose
(<masks>/<split>_512_raw, scripts/page_mask_sam.py) and the four-corner fit
of its convex hull. Nothing assumes a flat A4: the fit is the page's frame
of reference, and the features say how the paper departs from it.

  share         page area / photograph area (how far away the camera was)
  solidity      mask area / hull area: bites out of the outline (a tear, a
                fold turned under, a hand over the page)
  quad_fit      hull area / fitted-quad area: a curled or bent page bulges
                past straight sides, or falls short of them
  bend_max, bend_mean
                largest / mean distance of the outline from each fitted
                side, per side length (a curl or a wave in the paper)
  corner_miss_max, corners_missing
                share of a small triangle at each fitted corner that the
                mask leaves out (a dog-ear, a torn or folded corner); the
                largest, and how many corners miss more than half
  holes         area inside the outline that SAM left out, per page area
                (an object on the page, a dark stain, a hole)
  frame         share of the outline on the photograph's border (page cut
                off by the frame)
  angle_dev     largest departure of the fitted corners from 90 degrees and
  side_ratio    of opposite sides from equal length: the camera's tilt
  confident     the mask's own confidence (page_mask_sam.py)

Generic geometry of a segmentation mask: no text or layout detector, one
image in, one row out. Feeds data.side_features (T14) or a second stage.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from scripts.page_mask import fill_holes

CORNER = 0.08                       # the corner triangle's legs, as a share of the shorter adjacent side


def fit_quad(hull: np.ndarray) -> np.ndarray | None:
    """Four corners of the hull: the loosest of a few simplifications that gives four; else the
    rotated bounding rectangle. Ordered around the outline."""
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float64)
        if len(ap) < 4:
            break
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float64)


def features(raw: np.ndarray) -> dict:
    m = (raw > 0).astype(np.uint8)
    h, w = m.shape
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {"share": 0.0}
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    q = fit_quad(hull)
    filled = fill_holes(m)
    area, hull_area, quad_area = float(m.sum()), cv2.contourArea(hull), cv2.contourArea(q.astype(np.float32))
    sides = [np.linalg.norm(q[(k + 1) % 4] - q[k]) for k in range(4)]
    pts = c.reshape(-1, 2).astype(np.float64)
    bends = []
    for k in range(4):                          # outline points nearest to side k: their distance from its line
        p0, p1 = q[k], q[(k + 1) % 4]
        d = p1 - p0
        t = np.clip(((pts - p0) @ d) / max(d @ d, 1e-9), 0, 1)
        dist_seg = np.linalg.norm(pts - (p0 + t[:, None] * d), axis=1)
        near = np.ones(len(pts), bool)
        for j in range(4):
            if j != k:
                a0, a1 = q[j], q[(j + 1) % 4]
                e = a1 - a0
                tj = np.clip(((pts - a0) @ e) / max(e @ e, 1e-9), 0, 1)
                near &= dist_seg <= np.linalg.norm(pts - (a0 + tj[:, None] * e), axis=1)
        bends.append(dist_seg[near].max() / max(sides[k], 1) if near.any() else 0.0)
    misses = []
    for k in range(4):                          # the triangle at corner k, legs along its two sides
        a, b, o = q[(k + 1) % 4] - q[k], q[k - 1] - q[k], q[k]
        leg = CORNER * min(np.linalg.norm(a), np.linalg.norm(b))
        tri = np.array([o, o + leg * a / max(np.linalg.norm(a), 1e-9), o + leg * b / max(np.linalg.norm(b), 1e-9)])
        t = np.zeros_like(m)
        cv2.fillPoly(t, [np.round(tri).astype(np.int32)], 1)
        inside = t.astype(bool)
        misses.append(float(1 - m[inside].mean()) if inside.sum() >= 4 else 0.0)
    angles = []
    for k in range(4):
        a, b = q[(k + 1) % 4] - q[k], q[k - 1] - q[k]
        cos = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
        angles.append(abs(np.degrees(np.arccos(np.clip(cos, -1, 1))) - 90))
    b = m.astype(bool) & ~cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
    frame = np.zeros_like(b)
    frame[:2], frame[-2:], frame[:, :2], frame[:, -2:] = True, True, True, True
    return {"share": area / (h * w), "solidity": area / max(hull_area, 1), "quad_fit": hull_area / max(quad_area, 1),
            "bend_max": float(max(bends)), "bend_mean": float(np.mean(bends)),
            "corner_miss_max": max(misses), "corners_missing": int(sum(x > 0.5 for x in misses)),
            "holes": float((filled.sum() - area) / max(filled.sum(), 1)),
            "frame": float((b & frame).sum() / max(b.sum(), 1)),
            "angle_dev": float(max(angles)),
            "side_ratio": float(max(max(sides[0], sides[2]) / max(min(sides[0], sides[2]), 1),
                                    max(sides[1], sides[3]) / max(min(sides[1], sides[3]), 1)))}


def one(args: tuple[str, str, Path]) -> dict:
    split, i, masks = args
    return {"image_id": i, "split": split,
            **features(cv2.imread(str(masks / f"{split}_512_raw" / f"{i}.png"), cv2.IMREAD_GRAYSCALE))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("masks", type=Path, help="a page_mask_sam.py output folder with <split>_512_raw")
    ap.add_argument("--out", type=Path, default=Path("data/work/mask_features.csv"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs, conf = [], []
    for split in ("train", "test"):
        meta = pd.read_csv(a.masks / f"{split}_512.csv")
        jobs += [(split, i, a.masks) for i in meta["image_id"]]
        conf.append(meta[["image_id", "confident"]])
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs, chunksize=32))
    out = pd.DataFrame(rows).merge(pd.concat(conf), on="image_id")
    out["confident"] = out["confident"].astype(int)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} photographs -> {a.out}")
    print(out.drop(columns=["image_id"]).groupby("split").median().T.round(3).to_string())


if __name__ == "__main__":
    main()
