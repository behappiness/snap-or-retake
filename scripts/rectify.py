"""Rectify every photograph to the page it shows: what the labelling pipeline gave Tesseract.

    python scripts/rectify.py [--height 1448] [--splits train test] [--out data/work/rect] [--sheet N]

The labeller (lab 1) found the four corner markers, warped the page to a flat
A4 and only then ran the OCR, so the camera angle, the perspective and the
page's place in the frame cost the label nothing. The markers are painted out
of our copies, so the page is found from its own edges instead: on a blurred
quarter-size grey copy, the bright region that holds the page (Otsu, the
largest contour), its convex hull simplified to four corners; if that does
not give a plausible quadrilateral, the rotated bounding rectangle of the
region. The four corners are warped to an A4 portrait (height x height/1.414)
at full resolution with area-preserving interpolation; the page's longer side
becomes its height. Which way up the page lies is not known (no markers), so
models trained on these pages should see 180-degree turns as augmentation.

Writes <out>/<split>_<height>/<image_id>.jpg (grey, quality 95) and
<out>/<split>_<height>.csv with the corners, the page's share of the frame
and how it was found (quad / rect). --sheet N also writes a contact sheet of
N photographs with the detected outline for checking by eye. Each photograph
is handled on its own.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

A4 = 2 ** 0.5


def order(pts: np.ndarray) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left (image coordinates)."""
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    p = pts[np.argsort(ang)]                       # counter-clockwise from the left in image coordinates
    start = np.argmin(p.sum(1))                    # top-left: smallest x + y
    return np.roll(p, -start, axis=0)


def find_page(grey: np.ndarray) -> tuple[np.ndarray, str, float]:
    """Four corners of the page in `grey`'s coordinates, the method, and the page's share of the frame."""
    h, w = grey.shape
    s = 512 / max(h, w)
    small = cv2.resize(grey, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), 3)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))   # text and stains inside
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32), "frame", 1.0
    c = max(cnts, key=cv2.contourArea)
    sh, sw = small.shape
    area = cv2.contourArea(c) / (sh * sw)
    x, y, bw, bh = cv2.boundingRect(c)
    touches = (x <= 2) + (y <= 2) + (x + bw >= sw - 3) + (y + bh >= sh - 3)
    full = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    if area < 0.15 or touches >= 3:
        # the page fills the photograph (or none was found): nothing to rectify
        return full, "frame", float(area)
    hull = cv2.convexHull(c)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(ap) == 4 and cv2.isContourConvex(ap) and cv2.contourArea(ap) > 0.85 * cv2.contourArea(hull):
            q = order(ap.reshape(4, 2).astype(np.float32))
            if plausible(q):
                return order(q / s), "quad", float(area)
            break
    # no clean quadrilateral (a corner held by a hand, a page cut by the frame):
    # the rotated bounding rectangle of the page region, a crop without shear
    q = order(cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32))
    return order(q / s), "rect", float(area)


def plausible(q: np.ndarray) -> bool:
    """A page seen in perspective: angles 45-135 degrees, opposite sides alike, an A4-like aspect."""
    sides = [np.linalg.norm(q[(k + 1) % 4] - q[k]) for k in range(4)]
    if min(sides) < 0.15 * max(sides):
        return False
    for k in range(4):
        a, b = q[k - 1] - q[k], q[(k + 1) % 4] - q[k]
        cos = abs(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if cos > np.cos(np.radians(45)):
            return False
    if max(sides[0], sides[2]) > 1.8 * min(sides[0], sides[2]) or max(sides[1], sides[3]) > 1.8 * min(sides[1], sides[3]):
        return False
    aspect = (sides[1] + sides[3]) / (sides[0] + sides[2])
    aspect = max(aspect, 1 / aspect)
    return 1.05 < aspect < 2.2


def warp(grey: np.ndarray, quad: np.ndarray, height: int) -> np.ndarray:
    tl, tr, br, bl = quad
    wtop, wbot = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    hl, hr = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    if (wtop + wbot) > (hl + hr):                  # the page lies sideways: its longer side becomes the height
        quad = np.roll(quad, -1, axis=0)
    width = round(height / A4)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(grey, m, (width, height), flags=cv2.INTER_AREA, borderValue=128)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--height", type=int, default=1448)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--out", type=Path, default=Path("data/work/rect"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sheet", type=int, default=0, help="write a contact sheet of N photographs and stop")
    a = ap.parse_args()
    raw = Path("data/raw")
    for split in a.splits:
        ids = pd.read_csv(raw / ("train.csv" if split == "train" else "sample_submission.csv"))["image_id"]
        if a.sheet:
            ids = ids.sample(a.sheet, random_state=0)
        dst = a.out / f"{split}_{a.height}"
        dst.mkdir(parents=True, exist_ok=True)

        def one(i):
            grey = cv2.imread(str(raw / split / f"{i}.jpg"), cv2.IMREAD_GRAYSCALE)
            quad, method, share = find_page(grey)
            page = warp(grey, quad, a.height)
            row = {"image_id": i, "method": method, "share": share,
                   **{f"c{k}": float(v) for k, v in enumerate(quad.ravel())}}
            if not a.sheet:
                cv2.imwrite(str(dst / f"{i}.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 95])
                return row, None, None, None          # keep nothing large in memory
            return row, grey, quad, page

        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(one, ids))
        meta = pd.DataFrame([r[0] for r in res])
        if a.sheet:
            tiles = []
            for _, grey, quad, page in res:
                g = cv2.cvtColor(cv2.resize(grey, None, fx=256 / max(grey.shape), fy=256 / max(grey.shape)),
                                 cv2.COLOR_GRAY2BGR)
                q = (quad * 256 / max(grey.shape)).astype(np.int32)
                cv2.polylines(g, [q], True, (0, 0, 255), 2)
                canvas = np.full((256, 256 + 182, 3), 255, np.uint8)
                canvas[:g.shape[0], :g.shape[1]] = g
                p = cv2.cvtColor(cv2.resize(page, (181, 256)), cv2.COLOR_GRAY2BGR)
                canvas[:, 257:] = p
                tiles.append(canvas)
            rows = [np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles) - len(tiles) % 4, 4)]
            cv2.imwrite(f"logs/_rect_sheet_{split}.jpg", np.vstack(rows))
            print(meta["method"].value_counts().to_dict(), f"-> logs/_rect_sheet_{split}.jpg")
            continue
        meta.to_csv(a.out / f"{split}_{a.height}.csv", index=False)
        print(f"{split}: {len(meta)} pages, {meta['method'].value_counts().to_dict()} -> {dst}", flush=True)


if __name__ == "__main__":
    main()
