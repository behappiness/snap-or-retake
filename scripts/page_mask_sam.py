"""Page masks with Segment Anything, computed once from the raw photographs.

    python scripts/page_mask_sam.py                                  # every photograph, the defaults
    python scripts/page_mask_sam.py --sheet 32 --splits train        # a contact sheet to check settings
    python scripts/page_mask_sam.py --box-grow 0.12 --min-cover 0.6 --no-hull --out data/work/mask_try
    python -m scripts.page_mask_sam --eval data/work/labelstudio/marks.csv --emb-cache data/work/sam_emb --device cpu

Run once, before training: src/bgaug.py reads the training masks; the rect
view (scripts/rectify.py) is warped from them for train and test photographs
alike, so a model with that view needs them at prediction time too (one
photograph in, its own mask out). A generic segmenter (`facebook/sam-vit-huge` by default, Meta,
Apache-2.0, through Hugging Face transformers), no text or layout detector.

For each photograph, at --size px on the long side, its lightness first
equalised (CLAHE, --clahe) so that a dark photograph is segmented like a bright one:

1. text    dark strokes on a paper-bright surface (a black-hat filter, where
           the local background is as bright as paper): what makes the page
           a page, where brightness alone also finds walls and tables;
2. guess   among the bright regions (Otsu on a blurred copy, closed), the one
           that holds the most text;
3. prompt  SAM three times: with three positive points on the page's text;
           with the region's bounding box grown by --box-grow on every side
           (unless --no-box-prompt); with the box around the page's text
           grown by --text-grow (a page's edge lies just beyond its text;
           0 turns it off); all with negative points at up to
           --negatives other large bright regions without text (a white
           wall, a table top), so that SAM leaves them out;
4. choose  with --ranker, the candidate a model trained on the hand marks
           rates highest (scripts/sam_ranker.py: it weighs the measurements
           below, a loose four-corner fit among them, so a folded or torn
           page still counts). Without: among the candidates of all prompts
           covering at least --min-share of the photograph and holding at
           least --min-cover of the page's text (of the bright region, if
           there is too little text to trust), with predicted quality at
           least --min-score (if none is, among all): an A4-shaped one first
           (on a white table colour cannot tell the page from the table),
           touching the photo's frame least, and the one whose edge looks
           most like a page's: paper (the colour between the text lines)
           just inside it, something else just outside;
5. finish  fill holes; with --hull (the default) take the convex hull, so a
           hand or a torn notch over the page counts as page; with --quad
           (the default) add the quadrilateral of the hull's four longest
           edges, extended and intersected, so that a shadowed corner SAM
           left out is page again.
6. trust   with --ranker, a mask is uncertain (value 200; src/bgaug.py leaves
           the photograph's background alone) if the ranker's probability
           is below --min-p. Without, it is uncertain unless all of these hold: its
           outline simplifies to four corners (--corner-eps); at least
           --min-support of its boundary off the photo's frame runs along an
           image edge (a page's paper edge, not a shadow or a uniform
           surface); at most --max-frame of its boundary lies on the frame
           (not the whole table or floor); its sides' ratio is in --aspect
           (A4 in perspective); at least --min-paper of it is in the paper's
           hue (--paper-chroma); it holds at least --min-text of all the text
           in the photograph (not some other bright object).

Writes <out>/<split>_<size>_raw/<image_id>.png (the chosen candidate as SAM
gave it, before step 5: the paper's own outline, folds and tears included),
<out>/<split>_<size>/<image_id>.png (255 = page; 200 = page, but its
outline is not page-like: simplified to --corner-eps of its perimeter it
is not a quadrilateral, typically a deep shadow cut a part away, so the
augmentation leaves that photograph's background alone), <out>/<split>_<size>.csv
(page share, SAM's quality score, the winning candidate, corners,
confident) and, unless --no-vis,
<out>_vis/<split>/<image_id>.jpg: the photograph with the mask outlined in
red (yellow if uncertain) and the background dimmed, to look through by eye.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import Sam2Model, Sam2Processor, SamModel, SamProcessor

from scripts.page_mask import fill_holes


def text_map(grey: np.ndarray) -> np.ndarray:
    """Dark strokes on a paper-bright surface.

    Black-hat filtered strokes above a high percentile, kept only where the
    local background (a morphological closing, which removes the strokes) is
    as bright as paper: above the Otsu threshold of the closed image. The
    texture of cork, carpet or a coloured folder is not text.
    """
    k = max(9, grey.shape[0] // 40) | 1
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    bh = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, se)
    background = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, se)
    level, _ = cv2.threshold(background, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (bh > max(25, float(np.percentile(bh, 97)))) & (background > level)


def bright_regions(grey: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Connected bright regions (Otsu on a blurred copy, closed so text inside counts): count, labels, stats."""
    b = cv2.GaussianBlur(grey, (0, 0), 3)
    _, m = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return n, lab, st


def guess_page(grey: np.ndarray, n_negatives: int):
    """(page guess, its text pixels, positive points on its text, negative points on text-free bright regions)."""
    text = text_map(grey)
    n, lab, st, = bright_regions(grey)
    if n <= 1:
        full = np.ones_like(grey, bool)
        ys, xs = np.nonzero(text) if text.any() else np.nonzero(full)
        return full, text, [[float(np.median(xs)), float(np.median(ys))]], []
    counts = np.bincount(lab[text], minlength=n)
    counts[0] = 0
    k = int(np.argmax(counts)) if counts.max() > 0 else 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    page = lab == k
    page_text = text & page
    ys, xs = np.nonzero(page_text) if page_text.any() else np.nonzero(page)
    # the centre of the text and two points halfway out along its spread
    centre = [[float(np.median(xs)), float(np.median(ys))],
              [float(np.percentile(xs, 30)), float(np.percentile(ys, 30))],
              [float(np.percentile(xs, 70)), float(np.percentile(ys, 70))]]
    big = 0.05 * grey.size
    others = [j for j in range(1, n) if j != k and st[j, cv2.CC_STAT_AREA] > big
              and counts[j] < 0.05 * max(counts[k], 1)]
    others = sorted(others, key=lambda j: -st[j, cv2.CC_STAT_AREA])[:n_negatives]
    negatives = []
    for j in others:
        yy, xx = np.nonzero(lab == j)
        negatives.append([float(np.median(xx)), float(np.median(yy))])
    return page, page_text, centre, negatives


def prompt_box(guess: np.ndarray, grow: float) -> list[float]:
    """The guessed page's bounding box, grown by `grow` of its size on every side."""
    h, w = guess.shape
    ys, xs = np.nonzero(guess)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    gx, gy = grow * (x1 - x0), grow * (y1 - y0)
    return [max(0.0, x0 - gx), max(0.0, y0 - gy), min(w - 1.0, x1 + gx), min(h - 1.0, y1 + gy)]


def paper_colour(lab: np.ndarray, text: np.ndarray) -> np.ndarray:
    """The page's paper in LAB: the median of the non-text pixels between the text lines."""
    if not text.any():
        return np.median(lab.reshape(-1, 3), 0)
    k = max(5, lab.shape[0] // 60)
    near = cv2.dilate(text.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~text
    return np.median(lab[near], 0)


def edge_score(mask: np.ndarray, lab: np.ndarray, paper: np.ndarray, width: int) -> float:
    """How much the candidate's edge looks like a page's edge: paper inside it, something else outside.

    The LAB distance from the paper colour of a band just outside the edge,
    minus that of a band just inside. A text block inside the page has paper
    on both sides (about 0); the page itself has paper inside and background
    outside (high); the page together with the table under it has table on
    both sides (low).
    """
    m = mask.astype(np.uint8)
    k = np.ones((width, width), np.uint8)
    inside = m.astype(bool) & ~cv2.erode(m, k).astype(bool)
    outside = cv2.dilate(m, k).astype(bool) & ~m.astype(bool)
    if inside.sum() < 10:
        return -1e9
    d_in = float(np.linalg.norm(np.median(lab[inside], 0) - paper))
    d_out = float(np.linalg.norm(np.median(lab[outside], 0) - paper)) if outside.sum() >= 10 else 0.0
    return d_out - d_in


PROMPTS = ["points", "box", "textbox", "grid"]
RANKER_FEATURES = ["score", "share", "cover", "edge", "support_raw", "corners_c", "aspect", "frame", "paper", "text",
                   "solidity", "qfit", "qaspect", "ok", "a4", "share_rel", "support_rel", "edge_rel", "prompt_i", "level"]


def soft_quad(m: np.ndarray) -> tuple[float, float]:
    """How four-cornered the hull is, however warped: the loosest of a few simplifications that
    gives four corners, as (its area / the hull's area, its sides' ratio); (0, 0) if none does."""
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0, 0.0
    h = cv2.convexHull(max(cnts, key=cv2.contourArea))
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(h, eps * cv2.arcLength(h, True), True)
        if len(ap) < 4:
            break
        if len(ap) == 4:
            q = ap.reshape(4, 2).astype(np.float64)
            sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
            a1, a2 = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
            return float(cv2.contourArea(ap) / max(cv2.contourArea(h), 1)), float(max(a1, a2) / max(min(a1, a2), 1e-6))
    return 0.0, 0.0


def candidates(masks: np.ndarray, scores: np.ndarray, prompts: list[str], levels: list[int], text: np.ndarray,
               guess: np.ndarray, lab: np.ndarray, edges: np.ndarray, text_all: np.ndarray, a) -> pd.DataFrame:
    """One row per SAM candidate: what `choose` and the learned ranker (scripts/sam_ranker.py) see.

    Plausible (`ok`): at least --min-share of the photograph, predicted
    quality at least --min-score, and holding at least --min-cover of the
    page's text; when the photograph shows too little text to trust (a very
    dark page), of the bright-region guess instead. Shape is measured both
    strictly (`a4`: four corners at --corner-eps, sides' ratio in
    --shape-aspect) and loosely (`qfit`, `qaspect`, `solidity`), so that a
    folded, bent or torn page still looks like a page to the ranker.
    """
    ref = text if text.sum() >= 0.002 * text.size else guess
    paper = paper_colour(lab, text if ref is text else guess)
    width = max(3, round(0.015 * max(text.shape)))
    rows = []
    for m0, q, pr, lv in zip(masks, scores, prompts, levels, strict=True):
        m = finish(m0, a.hull, a.quad)
        fit, aspect = soft_quad(m0)
        rows.append({"prompt": pr, "level": lv, "score": float(q), "share": float(m.mean()),
                     "raw_share": float(m0.mean()), "cover": float((m0 & ref).sum() / max(ref.sum(), 1)),
                     "edge": edge_score(m0, lab, paper, width), "support_raw": edge_support(m0, edges),
                     **checks(m, edges, lab, paper, text_all, a),
                     "solidity": float(m0.sum() / max(m.sum(), 1)), "qfit": fit, "qaspect": aspect})
    t = pd.DataFrame(rows)
    t["ok"] = (t.cover >= a.min_cover) & (t.score >= a.min_score) & (t.raw_share >= a.min_share)
    t["a4"] = (t.corners == 4) & t.aspect.between(*a.shape_aspect)
    t["corners_c"] = t.corners.clip(upper=12)
    t["share_rel"] = t.share / max(t.share.max(), 1e-6)
    t["support_rel"] = t.support_raw - t.support_raw.max()
    t["edge_rel"] = t.edge - t.edge.max()
    t["prompt_i"] = t.prompt.map(PROMPTS.index)
    return t


def choose(t: pd.DataFrame, a, ranker=None) -> tuple[int, float]:
    """The chosen candidate, and the ranker's probability that it is the page (nan without a ranker).

    With --ranker: the candidate the learned ranker rates highest (trained on
    the hand marks, scripts/sam_ranker.py; 5 Dec, 1327 marks, cross-validated
    by page: 98% of the marked pages right, against 92% by the rule below).

    Without: among plausible candidates (if none is, among all: often "text"
    found off the page), the one that is A4-shaped (--shape-weight), touches
    the photo's frame least (--frame-weight), and whose edge looks most like
    a page's: paper inside and something else outside (`edge_score`), along a
    real image edge (`edge_support`, --support-weight). The shape comes first
    because colour fails on a white table: the page has paper-like table on
    both sides of its edge, so the page together with the table wins on
    colour, and a text block often does as well. Both are rarely
    four-cornered with A4's sides (5 Dec hand marks: 85% of the true pages
    were, 31% of the wrong choices).
    """
    if ranker is not None:
        p = ranker.predict_proba(t[RANKER_FEATURES].astype(float))[:, 1]
        return int(np.argmax(p)), float(p.max())
    rank = t.edge + a.support_weight * t.support_raw
    if a.shape_weight or a.frame_weight:
        rank = rank + a.shape_weight * t.a4 - a.frame_weight * t.frame
    pool = rank[t.ok] if t.ok.any() else rank
    return int(pool.idxmax()), float("nan")


def equalise(bgr: np.ndarray, clip: float) -> np.ndarray:
    """Local contrast equalisation (CLAHE) of the lightness, so that dark photographs are segmented
    like bright ones; 0 leaves the photograph as it is. Only the masking sees this."""
    if clip <= 0:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def complete_quad(hull: np.ndarray, max_growth: float = 0.3) -> np.ndarray | None:
    """The page as the quadrilateral of the hull's four longest edges, extended and intersected.

    A page whose shadowed corner SAM left out has a hull with four long edges
    (the page's sides) and one short one (the cut); intersecting the four
    sides gives the corner back. None unless the result is convex and at most
    `max_growth` larger than the hull.
    """
    pts = hull.reshape(-1, 2).astype(np.float64)
    if len(pts) < 4:
        return None
    edges = [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    longest = sorted(range(len(edges)), key=lambda i: -np.linalg.norm(edges[i][1] - edges[i][0]))[:4]
    sides = [edges[i] for i in sorted(longest)]                 # in the hull's order around the page
    corners = []
    for (p1, p2), (q1, q2) in zip(sides, sides[1:] + sides[:1], strict=True):
        d1, d2 = p2 - p1, q2 - q1
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-6:
            return None
        t = ((q1[0] - p1[0]) * d2[1] - (q1[1] - p1[1]) * d2[0]) / den
        corners.append(p1 + t * d1)
    quad = np.array(corners, np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(quad.astype(np.int32)):
        return None
    if cv2.contourArea(quad) > (1 + max_growth) * cv2.contourArea(hull.astype(np.float32)):
        return None
    return quad.astype(np.int32)


def edges_of(grey: np.ndarray) -> np.ndarray:
    """Image edges (Canny on the equalised grey copy), grown by 3 px: where a boundary may lie."""
    e = cv2.Canny(cv2.GaussianBlur(grey, (0, 0), 1.5), 30, 90)
    return cv2.dilate(e, np.ones((7, 7), np.uint8)).astype(bool)


def boundary(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mask's boundary pixels, split into those on the photograph's frame and those inside it."""
    b = m.astype(bool) & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    frame = np.zeros_like(b)
    frame[:2], frame[-2:], frame[:, :2], frame[:, -2:] = True, True, True, True
    return b & ~frame, b & frame


def edge_support(m: np.ndarray, edges: np.ndarray) -> float:
    """Share of the boundary (off the frame) that runs along an image edge: high for a page's
    paper edge, low where a mask stops at a shadow or runs through a uniform surface."""
    inner, _ = boundary(m)
    return float((inner & edges).sum() / max(inner.sum(), 1))


def checks(m: np.ndarray, edges: np.ndarray, lab: np.ndarray, paper: np.ndarray, text_all: np.ndarray, a) -> dict:
    """The measurements that decide whether a mask is trusted (all must pass)."""
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {"corners": 0, "support": 0.0, "frame": 1.0, "aspect": 0.0, "paper": 0.0, "text": 0.0}
    h = cv2.convexHull(max(cnts, key=cv2.contourArea))
    ap = cv2.approxPolyDP(h, a.corner_eps * cv2.arcLength(h, True), True)
    quad = len(ap) == 4 and cv2.contourArea(ap) >= 0.95 * cv2.contourArea(h)
    aspect = 0.0
    if quad:
        q = ap.reshape(4, 2).astype(np.float64)
        sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
        a1, a2 = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
        aspect = max(a1, a2) / max(min(a1, a2), 1e-6)
    inner, on_frame = boundary(m)
    chroma = np.linalg.norm(lab[..., 1:] - paper[1:], axis=-1)     # hue only: shadows keep it
    return {"corners": len(ap) if quad else len(ap) + 100,
            "support": edge_support(m, edges),
            "frame": float(on_frame.sum() / max(inner.sum() + on_frame.sum(), 1)),
            "aspect": float(aspect),
            "paper": float((chroma[m.astype(bool)] < a.paper_chroma).mean()),
            "text": float((text_all & m.astype(bool)).sum() / max(text_all.sum(), 1))}


def trusted(c: dict, a) -> bool:
    return (c["corners"] == 4 and c["support"] >= a.min_support and c["frame"] <= a.max_frame
            and a.aspect[0] <= c["aspect"] <= a.aspect[1] and c["paper"] >= a.min_paper
            and c["text"] >= a.min_text)


def finish(mask: np.ndarray, hull: bool, quad: bool) -> np.ndarray:
    m = fill_holes(mask.astype(np.uint8))
    if not hull:
        return m
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if not cnts:
        return out
    h = cv2.convexHull(max(cnts, key=cv2.contourArea))
    cv2.fillPoly(out, [h], 1)
    q = complete_quad(h) if quad else None
    if q is not None:
        cv2.fillPoly(out, [q], 1)                     # union: the hull plus the recovered corners
    return out


def overlay(small: np.ndarray, m: np.ndarray, confident: bool = True) -> np.ndarray:
    """The photograph with the background dimmed and the mask outlined: red, or yellow if uncertain."""
    vis = small.copy()
    vis[m == 0] = (vis[m == 0] * 0.4).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0, 0, 255) if confident else (0, 255, 255), 2)
    return vis


class Segmenter:
    """SAM or SAM 2 with the image encoded once per photograph (the costly part), and prompted many times.

    With `cache`, the encodings are kept on disk (fp16), so prompt and choice
    settings can be tuned again without the encoder, even on the CPU. A SAM 2
    checkpoint (its name holds "sam2"; T80) gives a list of feature maps.
    """
    def __init__(self, model: str, device: str, cache: Path | None = None):
        self.sam2 = "sam2" in model
        P, M = (Sam2Processor, Sam2Model) if self.sam2 else (SamProcessor, SamModel)
        self.proc = P.from_pretrained(model)
        self.model = M.from_pretrained(model).to(device).eval()
        self.device, self.cache = device, cache
        self.key, self.emb = None, None
        if cache:
            cache.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def embed(self, key: str, rgb: np.ndarray) -> None:
        f = self.cache / f"{key}.{'npz' if self.sam2 else 'npy'}" if self.cache else None
        if f is not None and f.exists():
            if self.sam2:
                z = np.load(f)
                self.emb = [torch.from_numpy(z[f"e{k}"]).float().to(self.device) for k in range(len(z.files))]
            else:
                self.emb = torch.from_numpy(np.load(f)).float().to(self.device)
        else:
            pv = self.proc(images=rgb, return_tensors="pt")["pixel_values"].to(self.device)
            self.emb = self.model.get_image_embeddings(pv)
            if f is not None and self.sam2:
                np.savez(f, **{f"e{k}": e.half().cpu().numpy() for k, e in enumerate(self.emb)})
            elif f is not None:
                np.save(f, self.emb.half().cpu().numpy())
        self.key = key

    @torch.no_grad()
    def _run(self, rgb: np.ndarray, points, labels, boxes=None) -> tuple[np.ndarray, np.ndarray]:
        """Masks (prompts, 3, h, w) and predicted qualities (prompts, 3) for a batch of prompts."""
        kw = {"input_boxes": boxes} if boxes is not None else {}
        inp = self.proc(images=rgb, input_points=points, input_labels=labels, return_tensors="pt", **kw).to(self.device)
        out = self.model(**{k: v for k, v in inp.items() if k.startswith("input_")},
                         image_embeddings=self.emb, multimask_output=True)
        if self.sam2:
            masks = self.proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu())[0]
        else:
            masks = self.proc.image_processor.post_process_masks(
                out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0]
        return masks.numpy().astype(bool), out.iou_scores[0].float().cpu().numpy()

    def __call__(self, rgb: np.ndarray, box: list[float] | None, positives: list[list[float]],
                 negatives: list[list[float]]):
        """SAM's three candidate masks (bool) and their predicted quality, for one prompt."""
        points = positives + negatives
        labels = [1] * len(positives) + [0] * len(negatives)
        masks, scores = self._run(rgb, [[points]], [[labels]], [[box]] if box is not None else None)
        return masks[0], scores[0]

    def grid(self, rgb: np.ndarray, n: int, chunk: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """T80 SAM's "everything" mode: an n x n grid of single-point prompts, 3 masks each, as
        (masks, qualities, levels). The pipeline's own prompts follow the text map, which floor tiles
        and stone texture fool; on the 59 photographs whose page they missed, a 16 x 16 grid held it
        for 57 (IoU >= 0.9)."""
        h, w = rgb.shape[:2]
        pts = [[float(x), float(y)] for y in np.linspace(h / (2 * n), h - h / (2 * n), n)
               for x in np.linspace(w / (2 * n), w - w / (2 * n), n)]
        ms, ss = [], []
        for k in range(0, len(pts), chunk):
            c = pts[k:k + chunk]
            m, s = self._run(rgb, [[[p] for p in c]], [[[1] for _ in c]])
            ms.append(m.reshape(-1, h, w))
            ss.append(s.reshape(-1))
        masks, scores = np.concatenate(ms), np.concatenate(ss)
        return masks, scores, np.tile(np.arange(3), len(pts))


def distinct(masks: np.ndarray, scores: np.ndarray, min_score: float, min_share: float, max_n: int,
             max_iou: float = 0.9) -> list[int]:
    """T80 the grid's candidates worth measuring: predicted quality at least `min_score`, at least
    `min_share` of the photograph, and no two alike (IoU above `max_iou` on an 8x coarser grid: the
    better-scored one stays); at most `max_n`, best first."""
    order = [k for k in np.argsort(-scores) if scores[k] >= min_score and masks[k].mean() >= min_share]
    if not order:
        return []
    small = masks[order][:, ::8, ::8].reshape(len(order), -1).astype(np.float32)
    inter = small @ small.T
    area = small.sum(1)
    same = inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-6) > max_iou
    kept: list[int] = []
    for j in range(len(order)):
        if not any(same[j, c] for c in kept):
            kept.append(j)
            if len(kept) == max_n:
                break
    return [order[j] for j in kept]


def truth_masks(marks: Path, size: int) -> dict[str, np.ndarray]:
    """The true page of each hand-checked training photograph (scripts/label_masks.py read), at `size`.

    "good": the mask it was shown (data/work/<masks>/train_512, the round it was marked on);
    "bad": the polygon drawn on it (corners as fractions of width and height).
    """
    out = {}
    for r in pd.read_csv(marks).itertuples():
        img = cv2.imread(f"data/raw/train/{r.image_id}.jpg", cv2.IMREAD_GRAYSCALE)
        s = size / max(img.shape)
        h, w = round(img.shape[0] * s), round(img.shape[1] * s)     # as main() resizes
        if r.verdict == "good":
            out[r.image_id] = cv2.imread(f"data/work/{r.masks}/train_512/{r.image_id}.png", cv2.IMREAD_GRAYSCALE) > 0
        elif r.verdict == "bad" and isinstance(r.corners, str):
            m = np.zeros((h, w), np.uint8)
            pts = np.array([[x * w, y * h] for x, y in json.loads(r.corners)], np.int32)
            out[r.image_id] = cv2.fillPoly(m, [pts], 1).astype(bool)
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--size", type=int, default=512, help="long side the masks are computed and stored at")
    ap.add_argument("--model", default="facebook/sam-vit-huge",
                    help="a Hugging Face SAM or SAM 2 checkpoint (T80: facebook/sam2.1-hiera-large)")
    ap.add_argument("--grid", type=int, default=0, help="T80: also an N x N grid of point prompts (0: off)")
    ap.add_argument("--grid-max", type=int, default=24, help="at most this many distinct grid candidates")
    ap.add_argument("--box-grow", type=float, default=0.08, help="prompt box grown by this share on each side")
    ap.add_argument("--min-cover", type=float, default=0.8, help="a candidate must hold this share of the page's text")
    ap.add_argument("--min-score", type=float, default=0.7, help="a candidate's predicted quality at least this")
    ap.add_argument("--min-share", type=float, default=0.05, help="a candidate covers at least this share of the photo")
    ap.add_argument("--clahe", type=float, default=2.0,
                    help="contrast equalisation (CLAHE clip limit) before masking, for dark photos; 0: off")
    ap.add_argument("--box-prompt", action=argparse.BooleanOptionalAction, default=True,
                    help="also prompt with the box around the bright region (all prompts' candidates compete)")
    ap.add_argument("--text-grow", type=float, default=0.15,
                    help="also prompt with the box around the page's text grown by this share (0: off)")
    ap.add_argument("--negatives", type=int, default=2, help="negative points on text-free bright regions")
    ap.add_argument("--hull", action=argparse.BooleanOptionalAction, default=True,
                    help="take the convex hull of the mask (safe side: more page)")
    ap.add_argument("--quad", action=argparse.BooleanOptionalAction, default=True,
                    help="complete the hull to the quadrilateral of its four longest edges (a cut corner back)")
    ap.add_argument("--support-weight", type=float, default=40.0,
                    help="weight of the edge support when choosing among candidates")
    ap.add_argument("--shape-weight", type=float, default=1000.0,
                    help="bonus for an A4-shaped candidate (four corners, sides' ratio in --shape-aspect); "
                    "1000 puts shape first (the first round, data/work/mask_sam_v1, had none)")
    ap.add_argument("--shape-aspect", type=float, nargs=2, default=(1.2, 1.7), help="A4 in perspective")
    ap.add_argument("--frame-weight", type=float, default=100.0,
                    help="penalty per share of the candidate's boundary on the photo's frame (a table top)")
    ap.add_argument("--ranker", type=Path, help="choose with this learned ranker (scripts/sam_ranker.py), "
                    "and trust a mask when its probability is at least --min-p, instead of the checks below")
    ap.add_argument("--min-p", type=float, default=0.9, help="with --ranker: a mask is confident from this probability")
    g = ap.add_argument_group("trust: a mask failing any of these is marked uncertain (value 200)")
    g.add_argument("--corner-eps", type=float, default=0.02, help="outline simplified to this share of its "
                   "perimeter must have four corners")
    g.add_argument("--min-support", type=float, default=0.6, help="share of the boundary (off the frame) "
                   "along an image edge")
    g.add_argument("--max-frame", type=float, default=0.25, help="share of the boundary on the photo's frame")
    g.add_argument("--aspect", type=float, nargs=2, default=(1.1, 1.9), help="long/short side ratio range")
    g.add_argument("--min-paper", type=float, default=0.6, help="share of the mask in the paper's hue")
    g.add_argument("--paper-chroma", type=float, default=12.0, help="LAB a/b distance that still counts as paper")
    g.add_argument("--min-text", type=float, default=0.5, help="share of all the photo's text inside the mask")
    ap.add_argument("--out", type=Path, default=Path("data/work/mask_sam"))
    ap.add_argument("--vis", action=argparse.BooleanOptionalAction, default=True,
                    help="also write the photograph with its mask outlined, to look at")
    ap.add_argument("--skip-existing", action="store_true", help="leave masks that are already written")
    ap.add_argument("--sheet", type=int, default=0, help="only a contact sheet of N photographs, nothing written")
    ap.add_argument("--ids", nargs="*", default=None, help="only these image ids (with --sheet: shown first)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--emb-cache", type=Path, help="keep SAM's image encodings here (tuning without the encoder)")
    ap.add_argument("--eval", type=Path, help="score against the hand marks (marks.csv) of their photographs "
                    "only; nothing is written but <out>_eval.csv")
    a = ap.parse_args()

    seg = Segmenter(a.model, a.device, a.emb_cache)
    ranker = pickle.loads(a.ranker.read_bytes()) if a.ranker else None
    truth = truth_masks(a.eval, a.size) if a.eval else None
    if truth is not None:
        a.splits, a.ids, a.vis = ["train"], sorted(set(truth) & set(a.ids)) if a.ids else sorted(truth), False
    raw = Path("data/raw")
    for split in a.splits:
        ids = pd.read_csv(raw / {"train": "train.csv", "test": "sample_submission.csv"}.get(split, f"{split}.csv"))["image_id"]
        if a.ids:
            chosen = [i for i in a.ids if i in set(ids)]
            ids = pd.Series(chosen + (list(ids.sample(max(0, a.sheet - len(chosen)), random_state=1))
                                      if a.sheet else []))
        elif a.sheet:
            ids = ids.sample(a.sheet, random_state=1)
        dst = a.out / f"{split}_{a.size}"
        raw_dir = a.out / f"{split}_{a.size}_raw"
        vis_dir = a.out.parent / f"{a.out.name}_vis" / split
        if not a.sheet:
            dst.mkdir(parents=True, exist_ok=True)
            raw_dir.mkdir(exist_ok=True)
            if a.vis:
                vis_dir.mkdir(parents=True, exist_ok=True)
        rows, tiles, cands = [], [], []
        for n, i in enumerate(ids):
            if a.skip_existing and not a.sheet and (dst / f"{i}.png").exists():
                continue
            img = cv2.imread(str(raw / split / f"{i}.jpg"))
            s = a.size / max(img.shape[:2])
            small = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            view = small                                                     # the overlay shows the photograph
            small = equalise(small, a.clahe)                                 # a dim page is still the paper
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            guess, text, positives, negatives = guess_page(grey, a.negatives)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            seg.embed(f"{split}_{i}", rgb)
            masks, scores = seg(rgb, None, positives, negatives)            # points only
            prompts, levels = [PROMPTS[0]] * len(masks), list(range(len(masks)))
            boxes = []
            if a.box_prompt:                                                # the bright region's box
                boxes.append((PROMPTS[1], prompt_box(guess, a.box_grow)))
            if a.text_grow > 0 and text.any():                              # the box around the text
                boxes.append((PROMPTS[2], prompt_box(text, a.text_grow)))
            for name, box in boxes:
                mb, sb = seg(rgb, box, positives[:1], negatives)
                masks, scores = np.concatenate([masks, mb]), np.concatenate([scores, sb])
                prompts += [name] * len(mb)
                levels += list(range(len(mb)))
            if a.grid:                                                      # T80: the point grid's distinct masks
                mg, sg, lg = seg.grid(rgb, a.grid)
                keep = distinct(mg, sg, a.min_score, a.min_share, a.grid_max)
                masks, scores = np.concatenate([masks, mg[keep]]), np.concatenate([scores, sg[keep]])
                prompts += [PROMPTS[3]] * len(keep)
                levels += [int(v) for v in lg[keep]]
            lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
            edges = edges_of(grey)
            table = candidates(masks, scores, prompts, levels, text, guess, lab, edges, text_map(grey), a)
            k, p = choose(table, a, ranker)
            m = finish(masks[k], a.hull, a.quad)
            c = checks(m, edges, lab, paper_colour(lab, text if text.any() else guess), text_map(grey), a)
            # with the ranker its probability decides; the checks stay in the table to compare
            confident = trusted(c, a) if ranker is None else p >= a.min_p
            rows.append({"image_id": i, "share": float(m.mean()), "score": float(scores[k]), "candidate": k,
                         **c, "p": p, "checks_ok": trusted(c, a), "confident": confident})
            if truth is not None:
                t = truth[i]
                table["iou"] = [iou(finish(c_, a.hull, a.quad).astype(bool), t) for c_ in masks]
                cands.append(table.assign(image_id=i, chosen=table.index == k, checks_ok=trusted(c, a)))
                rows[-1].update(iou=table.at[k, "iou"], best=table["iou"].max())
                continue
            if a.sheet:
                canvas = np.full((a.size, a.size, 3), 255, np.uint8)
                canvas[:small.shape[0], :small.shape[1]] = overlay(view, m, confident)
                tiles.append(cv2.resize(canvas, (256, 256)))
                continue
            # 255: a confident page; 200: page, but its outline is not page-like (a
            # deep shadow cut a part away), so src/bgaug.py will not edit around it
            cv2.imwrite(str(dst / f"{i}.png"), m * (255 if confident else 200))
            cv2.imwrite(str(raw_dir / f"{i}.png"), masks[k].astype(np.uint8) * 255)   # as SAM gave it: the paper's shape
            if a.vis:
                cv2.imwrite(str(vis_dir / f"{i}.jpg"), overlay(view, m, confident), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if n % 500 == 0:
                print(split, n, flush=True)
        meta = pd.DataFrame(rows)
        if truth is not None:
            marks = pd.read_csv(a.eval).set_index("image_id")
            meta["verdict"] = marks.loc[meta["image_id"], "verdict"].to_numpy()
            meta.to_csv(f"{a.out}_eval.csv", index=False)
            pd.concat(cands).to_csv(f"{a.out}_cands.csv", index=False)       # scripts/sam_ranker.py fits on it
            for v, g in [("all", meta), *meta.groupby("verdict")]:
                print(f"{v:5s} n {len(g):3d}  IoU mean {g['iou'].mean():.3f}  >= 0.9: {(g['iou'] >= 0.9).mean():.2f}  "
                      f"best candidate {g['best'].mean():.3f} (>= 0.9: {(g['best'] >= 0.9).mean():.2f})  "
                      f"confident {g['confident'].mean():.2f}, of those IoU >= 0.9: "
                      f"{(g.loc[g['confident'], 'iou'] >= 0.9).mean():.2f}")
            return
        if a.sheet:
            Path("logs").mkdir(exist_ok=True)
            out = Path("logs") / f"_samsheet_{split}.jpg"
            cv2.imwrite(str(out), np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles) - len(tiles) % 8, 8)]))
            meta.to_csv(out.with_suffix(".csv"), index=False)
            print(f"{split}: page share median {meta['share'].median():.2f}, score {meta['score'].median():.3f}, "
                  f"uncertain {int((~meta['confident']).sum())} of {len(meta)} -> {out}")
            continue
        csv = a.out / f"{split}_{a.size}.csv"
        if a.skip_existing and csv.exists():
            meta = pd.concat([pd.read_csv(csv), meta]).drop_duplicates("image_id", keep="last")
        meta.to_csv(csv, index=False)
        print(f"{split}: {len(meta)} masks -> {dst}", flush=True)


if __name__ == "__main__":
    main()
