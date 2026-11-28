"""Augmentation that changes only what the OCR never saw: the background around the page.

The labeller found the page by its corner markers, warped it to a flat A4 and
read only that (lab 1). So everything outside the page, and the page's angle
in the frame, is free to change without touching the label; the page's own
pixels (its sharpness, exposure, damage) are what the label measures and are
never altered, except by a mild global brightness factor.

Uses the page masks of scripts/page_mask_sam.py (Segment Anything, offline;
prediction never needs them). Per training photograph, each with its
probability from the config (`train.bgaug`):

    bg      the background changed: brightness and gain, blur, noise, or a
            flat fill; the page (its mask grown by a few pixels) untouched
    rotate  any angle; the canvas grows so that nothing is cut, then is
            cropped back around the page so the page keeps its share of the
            frame (its apparent size, which the label depends on, is kept)
    crop    a tighter crop that always keeps the whole page
    gain    a global brightness factor in [lo, hi] (default 0.9-1.1)

The mirror and the shift of the "safe" augmentation still apply afterwards.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DEFAULTS = {"bg": 0.7, "rotate": 0.5, "crop": 0.2, "gain": [0.9, 1.1]}


def mask_path(image_path: Path) -> Path | None:
    """data/work/<cache>/<split>_<size>/<id>.jpg -> data/work/mask_sam/<split>_512/<id>.png"""
    split = image_path.parent.name.split("_")[0]
    p = image_path.parent.parent.parent / "mask_sam" / f"{split}_512" / f"{image_path.stem}.png"
    return p if p.exists() else None


def _bbox(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def change_background(x: np.ndarray, page: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    bg = ~page
    xf = x.astype(np.float32)
    kind = rng.integers(4)
    if kind == 0:                                   # brightness and gain
        y = xf * rng.uniform(0.3, 1.6) + rng.uniform(-60, 60)
    elif kind == 1:                                 # out of focus
        y = cv2.GaussianBlur(xf, (0, 0), rng.uniform(2, 10))
    elif kind == 2:                                 # sensor noise
        y = xf + rng.normal(0, rng.uniform(5, 25), xf.shape)
    else:                                           # a plain surface
        y = np.full_like(xf, rng.uniform(20, 235)) + rng.normal(0, 3, xf.shape)
    xf[bg] = y[bg]
    return np.clip(xf, 0, 255).astype(np.uint8)


def rotate_keep_scale(x: np.ndarray, m: np.ndarray, rng: np.random.Generator):
    h, w = m.shape
    y0, y1, x0, x1 = _bbox(m)
    share = max(y1 - y0, x1 - x0) / max(h, w)       # the page's share of the long side
    ang = rng.uniform(-180, 180)
    c = (w / 2, h / 2)
    R = cv2.getRotationMatrix2D(c, ang, 1.0)
    cos, sin = abs(R[0, 0]), abs(R[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    R[0, 2] += nw / 2 - c[0]
    R[1, 2] += nh / 2 - c[1]
    # never a mirrored border: it would copy the page (its text) into the background
    border = cv2.BORDER_REPLICATE if rng.random() < 0.5 else cv2.BORDER_CONSTANT
    fill = int(rng.uniform(30, 220))
    xr = cv2.warpAffine(x, R, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=fill)
    mr = cv2.warpAffine(m.astype(np.uint8), R, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
    # crop back around the page so that it fills the same share of the long side
    ry0, ry1, rx0, rx1 = _bbox(mr)
    side = max(ry1 - ry0, rx1 - rx0) / max(share, 1e-3)
    cy, cx = (ry0 + ry1) / 2, (rx0 + rx1) / 2
    ch, cw = (side, side * w / h) if h >= w else (side * h / w, side)
    if (ry1 - ry0) > ch or (rx1 - rx0) > cw:        # keep the whole page inside
        ch, cw = max(ch, ry1 - ry0 + 2), max(cw, rx1 - rx0 + 2)
    t, l = int(round(cy - ch / 2)), int(round(cx - cw / 2))
    pad = max(0, -t, -l, t + int(ch) - nh, l + int(cw) - nw) + 2
    xr = cv2.copyMakeBorder(xr, pad, pad, pad, pad, border, value=fill)
    mr = cv2.copyMakeBorder(mr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    t, l = t + pad, l + pad
    return xr[t:t + int(ch), l:l + int(cw)], mr[t:t + int(ch), l:l + int(cw)].astype(bool)


def crop_keep_page(x: np.ndarray, m: np.ndarray, rng: np.random.Generator):
    h, w = m.shape
    y0, y1, x0, x1 = _bbox(m)
    # never tighter than half the original margin: the page's apparent size changes little
    t = int(rng.uniform(0, y0 / 2 + 1)) if y0 > 0 else 0
    b = h - int(rng.uniform(0, (h - y1) / 2 + 1)) if y1 < h else h
    lft = int(rng.uniform(0, x0 / 2 + 1)) if x0 > 0 else 0
    r = w - int(rng.uniform(0, (w - x1) / 2 + 1)) if x1 < w else w
    return x[t:b, lft:r], m[t:b, lft:r]


def augment(x: np.ndarray, image_path: Path, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """x: the cached photograph (uint8, grey or RGB) before letterboxing."""
    p = {**DEFAULTS, **(cfg or {})}
    mp = mask_path(Path(image_path))
    if mp is not None:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
        if m.sum() > 0.02 * m.size:
            k = max(3, x.shape[0] // 150)
            page = cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)   # the safe side
            if rng.random() < p["bg"]:
                x = change_background(x, page, rng)
            if rng.random() < p["rotate"]:
                x, m = rotate_keep_scale(x, m, rng)
            if rng.random() < p["crop"]:
                x, m = crop_keep_page(x, m, rng)
    lo, hi = p["gain"]
    if hi > lo:
        x = np.clip(x.astype(np.float32) * rng.uniform(lo, hi), 0, 255).astype(np.uint8)
    return x
