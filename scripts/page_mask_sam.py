"""Page masks with Segment Anything, computed once from the raw photographs.

    python scripts/page_mask_sam.py                                  # every photograph, the defaults
    python scripts/page_mask_sam.py --sheet 32 --splits train        # a contact sheet to check settings
    python scripts/page_mask_sam.py --box-grow 0.12 --min-cover 0.6 --no-hull --out data/work/mask_try

Run once, before training: src/bgaug.py reads the masks; prediction never
needs them. A generic segmenter (`facebook/sam-vit-huge` by default, Meta,
Apache-2.0, through Hugging Face transformers), no text or layout detector.

For each photograph, at --size px on the long side:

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
4. choose  among the candidates of all prompts holding at least --min-cover
           of the page's text, with predicted quality at least --min-score,
           the one whose edge looks most like a page's: paper (the colour
           between the text lines) just inside it, something else just
           outside. A text block, or the page with the table under it, loses;
5. finish  fill holes; with --hull (the default) take the convex hull, so a
           hand or a torn notch over the page counts as page.

Writes <out>/<split>_<size>/<image_id>.png (255 = page), <out>/<split>_<size>.csv
(page share, SAM's quality score, which candidate won) and, unless --no-vis,
<out>_vis/<split>/<image_id>.jpg: the photograph with the mask outlined in
red and the background dimmed, to look through by eye.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import SamModel, SamProcessor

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


def choose(masks: np.ndarray, scores: np.ndarray, text: np.ndarray, lab: np.ndarray,
           min_cover: float, min_score: float) -> int:
    """Among the candidates holding >= min_cover of the page's text with quality >= min_score,
    the one whose edge looks most like a page's (`edge_score`). With none, the one holding most text."""
    cover = [(m & text).sum() / max(text.sum(), 1) for m in masks]
    ok = [k for k in range(len(masks)) if cover[k] >= min_cover and scores[k] >= min_score]
    if not ok:
        return int(np.argmax(cover))
    paper = paper_colour(lab, text)
    width = max(3, round(0.015 * max(text.shape)))
    return max(ok, key=lambda k: edge_score(masks[k], lab, paper, width))


def finish(mask: np.ndarray, hull: bool) -> np.ndarray:
    m = fill_holes(mask.astype(np.uint8))
    if not hull:
        return m
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if cnts:
        cv2.fillPoly(out, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 1)
    return out


def overlay(small: np.ndarray, m: np.ndarray) -> np.ndarray:
    """The photograph with the background dimmed and the mask outlined in red."""
    vis = small.copy()
    vis[m == 0] = (vis[m == 0] * 0.4).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0, 0, 255), 2)
    return vis


class Segmenter:
    def __init__(self, model: str, device: str):
        self.proc = SamProcessor.from_pretrained(model)
        self.model = SamModel.from_pretrained(model).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, box: list[float] | None, positives: list[list[float]],
                 negatives: list[list[float]]):
        """SAM's three candidate masks (bool) and their predicted quality, for one prompt."""
        points = positives + negatives
        labels = [1] * len(positives) + [0] * len(negatives)
        kw = {"input_boxes": [[box]]} if box is not None else {}
        inp = self.proc(images=rgb, input_points=[[points]], input_labels=[[labels]], return_tensors="pt",
                        **kw).to(self.device)
        out = self.model(**inp, multimask_output=True)
        masks = self.proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][0].numpy()
        return masks, out.iou_scores[0, 0].cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--size", type=int, default=512, help="long side the masks are computed and stored at")
    ap.add_argument("--model", default="facebook/sam-vit-huge", help="a Hugging Face SAM checkpoint")
    ap.add_argument("--box-grow", type=float, default=0.08, help="prompt box grown by this share on each side")
    ap.add_argument("--min-cover", type=float, default=0.8, help="a candidate must hold this share of the page's text")
    ap.add_argument("--min-score", type=float, default=0.7, help="a candidate's predicted quality at least this")
    ap.add_argument("--box-prompt", action=argparse.BooleanOptionalAction, default=True,
                    help="also prompt with the box around the bright region (all prompts' candidates compete)")
    ap.add_argument("--text-grow", type=float, default=0.15,
                    help="also prompt with the box around the page's text grown by this share (0: off)")
    ap.add_argument("--negatives", type=int, default=2, help="negative points on text-free bright regions")
    ap.add_argument("--hull", action=argparse.BooleanOptionalAction, default=True,
                    help="take the convex hull of the mask (safe side: more page)")
    ap.add_argument("--out", type=Path, default=Path("data/work/mask_sam"))
    ap.add_argument("--vis", action=argparse.BooleanOptionalAction, default=True,
                    help="also write the photograph with its mask outlined, to look at")
    ap.add_argument("--skip-existing", action="store_true", help="leave masks that are already written")
    ap.add_argument("--sheet", type=int, default=0, help="only a contact sheet of N photographs, nothing written")
    ap.add_argument("--ids", nargs="*", default=None, help="only these image ids (with --sheet: shown first)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    seg = Segmenter(a.model, a.device)
    raw = Path("data/raw")
    for split in a.splits:
        ids = pd.read_csv(raw / ("train.csv" if split == "train" else "sample_submission.csv"))["image_id"]
        if a.ids:
            chosen = [i for i in a.ids if i in set(ids)]
            ids = pd.Series(chosen + (list(ids.sample(max(0, a.sheet - len(chosen)), random_state=1))
                                      if a.sheet else []))
        elif a.sheet:
            ids = ids.sample(a.sheet, random_state=1)
        dst = a.out / f"{split}_{a.size}"
        vis_dir = a.out.parent / f"{a.out.name}_vis" / split
        if not a.sheet:
            dst.mkdir(parents=True, exist_ok=True)
            if a.vis:
                vis_dir.mkdir(parents=True, exist_ok=True)
        rows, tiles = [], []
        for n, i in enumerate(ids):
            if a.skip_existing and not a.sheet and (dst / f"{i}.png").exists():
                continue
            img = cv2.imread(str(raw / split / f"{i}.jpg"))
            s = a.size / max(img.shape[:2])
            small = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            guess, text, positives, negatives = guess_page(grey, a.negatives)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            masks, scores = seg(rgb, None, positives, negatives)            # points only
            boxes = []
            if a.box_prompt:                                                # the bright region's box
                boxes.append(prompt_box(guess, a.box_grow))
            if a.text_grow > 0 and text.any():                              # the box around the text
                boxes.append(prompt_box(text, a.text_grow))
            for box in boxes:
                mb, sb = seg(rgb, box, positives[:1], negatives)
                masks, scores = np.concatenate([masks, mb]), np.concatenate([scores, sb])
            lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
            k = choose(masks, scores, text, lab, a.min_cover, a.min_score)
            m = finish(masks[k], a.hull)
            rows.append({"image_id": i, "share": float(m.mean()), "score": float(scores[k]), "candidate": k})
            if a.sheet:
                canvas = np.full((a.size, a.size, 3), 255, np.uint8)
                canvas[:small.shape[0], :small.shape[1]] = overlay(small, m)
                tiles.append(cv2.resize(canvas, (256, 256)))
                continue
            cv2.imwrite(str(dst / f"{i}.png"), m * 255)
            if a.vis:
                cv2.imwrite(str(vis_dir / f"{i}.jpg"), overlay(small, m), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if n % 500 == 0:
                print(split, n, flush=True)
        meta = pd.DataFrame(rows)
        if a.sheet:
            Path("logs").mkdir(exist_ok=True)
            out = Path("logs") / f"_samsheet_{split}.jpg"
            cv2.imwrite(str(out), np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles) - len(tiles) % 8, 8)]))
            print(f"{split}: page share median {meta['share'].median():.2f}, score {meta['score'].median():.3f} -> {out}")
            continue
        csv = a.out / f"{split}_{a.size}.csv"
        if a.skip_existing and csv.exists():
            meta = pd.concat([pd.read_csv(csv), meta]).drop_duplicates("image_id", keep="last")
        meta.to_csv(csv, index=False)
        print(f"{split}: {len(meta)} masks -> {dst}", flush=True)


if __name__ == "__main__":
    main()
