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
    rotate  any angle, at scale 1, on an L x L canvas (L: the photograph's
            long side), so the page keeps its size in pixels at the
            network's input: nothing is ever resized (see `place`)
    move    the page at another random position on that canvas, unturned
    gain    a global brightness factor in [lo, hi] (default 0.9-1.1)

The mirror and the shift of the "safe" augmentation still apply afterwards.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DEFAULTS = {"bg": 0.7, "rotate": 0.5, "move": 0.2, "gain": [0.9, 1.1]}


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


def place(x: np.ndarray, m: np.ndarray, angle: float, rng: np.random.Generator):
    """Turn the photograph by `angle` about the page centre at scale 1 and place it on an L x L canvas.

    L is the photograph's long side, so letterboxing the canvas to the network's
    input uses exactly the factor the untouched photograph would get: the
    page's pixels keep their size, which the OCR label depends on. The page
    lands at a random position where it fits whole; the rest is the turned
    background, extended by its edge pixels or a flat grey. None if a page
    turned this way does not fit.
    """
    h, w = m.shape
    L = max(h, w)
    y0, y1, x0, x1 = _bbox(m)
    c = ((x0 + x1) / 2, (y0 + y1) / 2)
    R = cv2.getRotationMatrix2D(c, angle, 1.0)
    # where the page's corners go
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    q = cv2.transform(pts[None], R)[0]
    pw, ph = q[:, 0].max() - q[:, 0].min(), q[:, 1].max() - q[:, 1].min()
    if pw > L - 2 or ph > L - 2:
        return None
    # a random spot for the page's (turned) box inside the canvas
    tx = rng.uniform(0, L - pw) - q[:, 0].min()
    ty = rng.uniform(0, L - ph) - q[:, 1].min()
    R[0, 2] += tx
    R[1, 2] += ty
    border = cv2.BORDER_REPLICATE if rng.random() < 0.5 else cv2.BORDER_CONSTANT
    fill = int(rng.uniform(30, 220))
    xr = cv2.warpAffine(x, R, (L, L), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=fill)
    mr = cv2.warpAffine(m.astype(np.uint8), R, (L, L), flags=cv2.INTER_NEAREST, borderValue=0)
    return xr, mr.astype(bool)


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
            turn, move = rng.random() < p["rotate"], rng.random() < p["move"]
            if turn or move:
                # an angle at which the page fits; a page that fills the frame only
                # fits upside down, which keeps its box (and its label) too
                for k in range(5):
                    ang = (rng.uniform(-180, 180) if k < 4 else 180.0) if turn else 0.0
                    out = place(x, page, ang, rng)
                    if out is not None:
                        x, _ = out
                        break
    lo, hi = p["gain"]
    if hi > lo:
        x = np.clip(x.astype(np.float32) * rng.uniform(lo, hi), 0, 255).astype(np.uint8)
    return x
