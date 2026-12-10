"""Rectify every photograph to the page it shows: what the labelling pipeline gave Tesseract.

    python scripts/rectify.py [--height 1448] [--splits train test] [--out data/work/rect] [--sheet N]
    python scripts/rectify.py --corners sam --out data/work/rect_sam              # T3
    python scripts/rectify.py --height 2339 --format npy --out data/work/rect200  # T6: 200 dpi A4
    python scripts/rectify.py --mode crop --corners sam --out data/work/crop      # T8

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

--corners sam (T3) takes the four corners from the Segment Anything page
mask (--masks, data/work/mask_sam by default; scripts/page_mask_sam.py) instead of the Otsu
region, with the same quad / rect fallback; an uncertain or missing mask
falls back to Otsu. --mode crop (T8) does not warp: the axis-aligned
bounding box of the four corners (plus 2 % margin) is cut out and scaled
so that its longer side is `height`; the page keeps its perspective and the
model sees the camera's own pixels. --margin m (warp) maps the corners to
a rectangle m of each side inside the border instead of onto it, so the
paper's edges (and a tear or fold there) show, the page m smaller for
every photograph alike. --format npy (T6, lossless; read
faster than a large JPEG) instead of jpg. --min-p p (--corners sam, T74b): when
the ranker's confidence in the chosen mask (the `p` column of the mask
round's <split>_512.csv) is below p, the whole photograph is warped, as
for a page that fills the frame: an unsure pick is often a floor tile or
a hand (59 of 1841 training picks miss the hand-marked page; page-grouped,
p < 0.5 holds 41 of the 80 wrong picks and 21 of the 1761 right ones), and
the whole photograph at least shows the page.

Writes <out>/<split>_<height>/<image_id>.<format> (grey; jpg quality 95) and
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
    return corners_of(mask, 1 / s, (h, w))


def find_page_sam(grey: np.ndarray, mask_path: Path, uncertain: bool = False,
                  refine: bool = False, refine_iou: bool = False, frame_touches: int = 3) -> tuple[np.ndarray, str, float]:
    """T3: the corners of the SAM page mask; Otsu when the mask is missing, empty, or uncertain (200)
    unless `uncertain`: on the 1841 hand-marked photographs the ranker's choice beats Otsu at every
    confidence (p < 0.9: 65% right against 8%; Otsu often falls back to the whole frame)."""
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
    page = (m == 255) | ((m == 200) & uncertain) if m is not None else None
    if m is None or ((m == 200).any() and not uncertain) or page.mean() < 0.05:
        q, method, share = find_page(grey)
        return q, f"otsu_{method}", share
    h, w = grey.shape
    q, method, share = corners_of((page * 255).astype(np.uint8), max(h, w) / max(m.shape), (h, w), refine, refine_iou,
                                  frame_touches)
    return q, f"sam_{method}", share


def corners_of(mask: np.ndarray, scale: float, shape: tuple[int, int],
               refine: bool = False, refine_iou: bool = False, frame_touches: int = 3) -> tuple[np.ndarray, str, float]:
    """Four corners (full-resolution coordinates) of the largest bright region of a small binary mask.

    `frame_touches` (10 Dec, --frame-touches): a page touching that many photo edges is taken as filling the photograph
    (the whole frame); 5 turns the rule off. On the 55 training photographs v8 framed this way, SAM's own quad matched
    the trusted page better on 48 and worse on none (mean IoU 0.819 -> 0.934; logs/_tune_v8.py).

    `refine` (9 Dec, --refine): a clean quadrilateral's corners are refitted to the page's sides (refit_sides)."""
    h, w = shape
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    full = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    if not cnts:
        return full, "frame", 1.0
    c = max(cnts, key=cv2.contourArea)
    sh, sw = mask.shape
    area = cv2.contourArea(c) / (sh * sw)
    x, y, bw, bh = cv2.boundingRect(c)
    touches = (x <= 2) + (y <= 2) + (x + bw >= sw - 3) + (y + bh >= sh - 3)
    if area < 0.15 or touches >= frame_touches:
        # the page fills the photograph (or none was found): nothing to rectify
        return full, "frame", float(area)
    hull = cv2.convexHull(c)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(ap) == 4 and cv2.isContourConvex(ap) and cv2.contourArea(ap) > 0.85 * cv2.contourArea(hull):
            q = order(ap.reshape(4, 2).astype(np.float32))
            if plausible(q):
                if refine or refine_iou:
                    r = refit_sides(c, q, mask)
                    if refine_iou:
                        best = max_iou(q if r is None else r, mask)
                        if best is not None:
                            return order(best * scale), "quad_iou", float(area)
                    if r is not None:
                        return order(r * scale), "quad_refit", float(area)
                return order(q * scale), "quad", float(area)
            break
    # no clean quadrilateral (a corner held by a hand, a page cut by the frame):
    # the rotated bounding rectangle of the page region, a crop without shear
    q = order(cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32))
    return order(q * scale), "rect", float(area)


def quad_iou(q: np.ndarray, page: np.ndarray, s: int = 4) -> float:
    """IoU of a quadrilateral (mask coordinates) with a binary mask, both drawn at s x the mask's resolution."""
    big = cv2.resize((page > 0).astype(np.uint8), (page.shape[1] * s, page.shape[0] * s), interpolation=cv2.INTER_NEAREST)
    poly = np.zeros_like(big)
    cv2.fillPoly(poly, [np.round(q * s * 16).astype(np.int32)], 1, shift=4)
    return np.logical_and(poly, big).sum() / max(np.logical_or(poly, big).sum(), 1)


def refit_sides(contour: np.ndarray, q: np.ndarray, page: np.ndarray, max_move: float = 0.05) -> np.ndarray | None:
    """9 Dec: the quadrilateral that follows the page's edges: every outline point of the mask goes to the nearest side
    of q, a robust (Huber) line is fitted per side, and neighbouring lines are intersected. The corners of approxPolyDP
    are hull vertices, a few pixels off where a corner is rounded or curled; on rect_v5_p05's sam_quad photographs the
    refit raised the mask IoU from 0.983 to 0.993 (logs/_quadfit.py). Kept only if convex, better by IoU, and no
    corner moves more than `max_move` of the mask's long side; else None (the old corners stay)."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    dist = []
    for k in range(4):
        a, b = q[k].astype(np.float64), q[(k + 1) % 4].astype(np.float64)
        t = np.clip(((pts - a) @ (b - a)) / max((b - a) @ (b - a), 1e-9), 0, 1)
        dist.append(np.linalg.norm(pts - (a + t[:, None] * (b - a)), axis=1))
    side = np.argmin(np.stack(dist, 1), 1)
    lines = []
    for k in range(4):
        p = pts[side == k]
        if len(p) < 10:
            return None
        vx, vy, x0, y0 = cv2.fitLine(p.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for k in range(4):                                # corner k joins side k - 1 (into it) and side k (out of it)
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-6:
            return None
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        out.append(p1 + t * d1)
    r = order(np.array(out, np.float32))
    if not cv2.isContourConvex(r.reshape(-1, 1, 2)):
        return None
    if np.abs(r - order(q.astype(np.float32))).max() > max_move * max(page.shape):
        return None
    return r if quad_iou(r, page) > quad_iou(q.astype(np.float32), page) else None


def max_iou(q: np.ndarray, page: np.ndarray, max_move: float = 0.05) -> np.ndarray | None:
    """9 Dec (user): the quadrilateral of highest IoU with the page mask itself (uncertain parts and specks kept: the
    clean-up only shapes the start), Nelder-Mead over the 8 coordinates from q (the side-line refit when it held: a
    min-area-rectangle start misses perspective and stalled at IoU 0.97-0.98 on a sample, the refit start reached 0.995,
    logs/_quadfit2.py). IoU at 4x the mask's resolution, the quad at 1/16 px. Kept only if convex, better, and no corner
    moved more than `max_move` of the mask's long side."""
    from scipy.optimize import minimize
    s = 4
    big = cv2.resize((page > 0).astype(np.uint8), (page.shape[1] * s, page.shape[0] * s),
                     interpolation=cv2.INTER_NEAREST).astype(bool)
    ys, xs = np.nonzero(big)
    pad = 40 * s
    y0, x0 = max(ys.min() - pad, 0), max(xs.min() - pad, 0)
    crop = big[y0:min(ys.max() + pad, big.shape[0]), x0:min(xs.max() + pad, big.shape[1])]
    area = big.sum()

    def iou(z):
        poly = np.zeros(crop.shape, np.uint8)
        cv2.fillPoly(poly, [np.round((z.reshape(4, 2) * s - [x0, y0]) * 16).astype(np.int32)], 1, shift=4)
        inter = np.logical_and(poly, crop).sum()
        return inter / (area + poly.sum() - inter)
    start = order(q.astype(np.float32)).ravel().astype(np.float64)
    res = minimize(lambda z: -iou(z), start, method="Nelder-Mead", options={"maxiter": 1600, "xatol": 0.05, "fatol": 1e-6})
    r = order(res.x.reshape(4, 2).astype(np.float32))
    if not cv2.isContourConvex(r.reshape(-1, 1, 2)) or np.abs(r - start.reshape(4, 2)).max() > max_move * max(page.shape):
        return None
    return r if -res.fun > iou(start) else None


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


def warp(grey: np.ndarray, quad: np.ndarray, height: int, margin: float = 0.0) -> np.ndarray:
    """The quad warped to an A4 portrait `height` high; with `margin`, it fills only the middle
    (1 - 2 margin) of each side and the photograph around it shows (paper edges, tears, folds)."""
    tl, tr, br, bl = quad
    wtop, wbot = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    hl, hr = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    if (wtop + wbot) > (hl + hr):                  # the page lies sideways: its longer side becomes the height
        quad = np.roll(quad, -1, axis=0)
    width = round(height / A4)
    mx, my = margin * width, margin * height
    dst = np.array([[mx, my], [width - 1 - mx, my], [width - 1 - mx, height - 1 - my], [mx, height - 1 - my]], np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(grey, m, (width, height), flags=cv2.INTER_AREA, borderValue=128)


def crop(grey: np.ndarray, quad: np.ndarray, height: int, margin: float = 0.02) -> np.ndarray:
    """T8: the bounding box of the corners plus a margin, no warp, longer side scaled to `height`."""
    h, w = grey.shape
    x0, y0 = quad.min(0)
    x1, y1 = quad.max(0)
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    x1, y1 = int(min(w, x1 + mx)), int(min(h, y1 + my))
    c = grey[y0:y1, x0:x1]
    if c.shape[1] > c.shape[0]:                    # sideways: the longer side becomes the height
        c = np.ascontiguousarray(np.rot90(c))
    s = height / c.shape[0]
    return cv2.resize(c, (max(1, round(c.shape[1] * s)), height), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--height", type=int, default=1448)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--out", type=Path, default=Path("data/work/rect"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sheet", type=int, default=0, help="write a contact sheet of N photographs and stop")
    ap.add_argument("--corners", default="otsu", choices=["otsu", "sam"], help="T3: where the corners come from")
    ap.add_argument("--mode", default="warp", choices=["warp", "crop"], help="T8: warp to A4, or crop the bbox")
    ap.add_argument("--format", default="jpg", choices=["jpg", "npy"], help="T6: npy is lossless")
    ap.add_argument("--masks", type=Path, default=Path("data/work/mask_sam"), help="--corners sam: the mask round")
    ap.add_argument("--use-uncertain", action="store_true",
                    help="--corners sam: use uncertain masks too, instead of falling back to Otsu")
    ap.add_argument("--min-p", type=float, default=0.0,
                    help="--corners sam: below this ranker confidence, the whole photograph (0: never)")
    ap.add_argument("--refine", action="store_true",
                    help="--corners sam: refit a clean quadrilateral's corners to the page's sides (9 Dec)")
    ap.add_argument("--refine-iou", action="store_true",
                    help="--corners sam: then maximise the quadrilateral's IoU with the page mask (9 Dec)")
    ap.add_argument("--frame-touches", type=int, default=3, choices=[3, 4, 5],
                    help="a SAM page touching this many photo edges is the whole frame; 5: never (10 Dec, v8b)")
    ap.add_argument("--portrait", action="store_true",
                    help="v8c (10 Dec): a landscape page quad (top edge longer than the side) is relabelled so its long side "
                         "maps to A4's height instead of being squeezed ~2x into its width (9%% of train, 16%% of test quads)")
    ap.add_argument("--margin", type=float, default=0.0,
                    help="warp: share of each side left around the page, so its edges show (0: the corners are the border)")
    a = ap.parse_args()
    raw = Path("data/raw")
    for split in a.splits:
        ids = pd.read_csv(raw / {"train": "train.csv", "test": "sample_submission.csv"}.get(split, f"{split}.csv"))["image_id"]
        if a.sheet:
            ids = ids.sample(a.sheet, random_state=0)
        dst = a.out / f"{split}_{a.height}"
        dst.mkdir(parents=True, exist_ok=True)
        conf = pd.read_csv(a.masks / f"{split}_512.csv").set_index("image_id")["p"] if a.min_p > 0 else None

        def one(i, split=split, dst=dst, conf=conf):
            grey = cv2.imread(str(raw / split / f"{i}.jpg"), cv2.IMREAD_GRAYSCALE)
            if a.corners == "sam" and conf is not None and conf[i] < a.min_p:
                h, w = grey.shape
                quad, method, share = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32), "lowp_frame", 1.0
            elif a.corners == "sam":
                quad, method, share = find_page_sam(grey, a.masks / f"{split}_512" / f"{i}.png", a.use_uncertain,
                                                    a.refine, a.refine_iou, a.frame_touches)
            else:
                quad, method, share = find_page(grey)
            if a.portrait and np.linalg.norm(quad[1] - quad[0]) > np.linalg.norm(quad[3] - quad[0]):
                quad = quad[[3, 0, 1, 2]]               # a landscape quad: its long side to A4's height, not squeezed
                method += "_portrait"
            page = warp(grey, quad, a.height, a.margin) if a.mode == "warp" else crop(grey, quad, a.height)
            row = {"image_id": i, "method": method, "share": share,
                   **{f"c{k}": float(v) for k, v in enumerate(quad.ravel())}}
            if not a.sheet:
                if a.format == "npy":
                    np.save(dst / f"{i}.npy", page)
                else:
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
                p = cv2.cvtColor(cv2.resize(page, (181, 256)), cv2.COLOR_GRAY2BGR)   # crop: squeezed for display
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
