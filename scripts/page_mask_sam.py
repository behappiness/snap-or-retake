"""Page masks with Segment Anything, computed once from the raw photographs.

    python scripts/page_mask_sam.py                                  # every photograph, the defaults
    python scripts/page_mask_sam.py --sheet 32 --splits train        # a contact sheet to check settings
    python scripts/page_mask_sam.py --box-grow 0.12 --min-cover 0.6 --no-hull --out data/work/mask_try

Run once, before training: src/bgaug.py reads the masks; prediction never
needs them. A generic segmenter (`facebook/sam-vit-huge` by default, Meta,
Apache-2.0, through Hugging Face transformers), no text or layout detector.

For each photograph, at --size px on the long side:

1. guess   the largest bright region (Otsu on a blurred copy, closed so
           that text and stains inside count as page);
2. prompt  SAM with that region's bounding box grown by --box-grow on every
           side (a shadowed end of the page then still falls inside) and
           one positive point at the region's centre;
3. choose  among SAM's candidate masks those covering at least --min-cover
           of the guess, the one with the best predicted quality;
4. finish  fill holes; with --hull (the default) take the convex hull, so a
           hand or a torn notch over the page counts as page. Erring towards
           "page" is the safe side: the augmentation changes only what is
           surely background.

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

from scripts.page_mask import fill_holes, first_guess


def prompt_from(guess: np.ndarray, grow: float) -> tuple[list[float], list[float]]:
    """A box around the guessed page, grown by `grow` of its size on every side, and its centre point."""
    h, w = guess.shape
    ys, xs = np.nonzero(guess)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    gx, gy = grow * (x1 - x0), grow * (y1 - y0)
    box = [max(0.0, x0 - gx), max(0.0, y0 - gy), min(w - 1.0, x1 + gx), min(h - 1.0, y1 + gy)]
    return box, [float(np.median(xs)), float(np.median(ys))]


def choose(masks: np.ndarray, scores: np.ndarray, guess: np.ndarray, min_cover: float) -> int:
    """The best-scored candidate among those covering at least `min_cover` of the guess (else the best)."""
    cover = [(m & guess).sum() / max(guess.sum(), 1) for m in masks]
    ok = [k for k in range(len(masks)) if cover[k] >= min_cover] or list(range(len(masks)))
    return max(ok, key=lambda k: scores[k])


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
    def __call__(self, rgb: np.ndarray, box: list[float], point: list[float]):
        inp = self.proc(images=rgb, input_boxes=[[box]], input_points=[[[point]]],
                        return_tensors="pt").to(self.device)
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
    ap.add_argument("--min-cover", type=float, default=0.7, help="a candidate must cover this share of the guess")
    ap.add_argument("--hull", action=argparse.BooleanOptionalAction, default=True,
                    help="take the convex hull of the mask (safe side: more page)")
    ap.add_argument("--out", type=Path, default=Path("data/work/mask_sam"))
    ap.add_argument("--vis", action=argparse.BooleanOptionalAction, default=True,
                    help="also write the photograph with its mask outlined, to look at")
    ap.add_argument("--skip-existing", action="store_true", help="leave masks that are already written")
    ap.add_argument("--sheet", type=int, default=0, help="only a contact sheet of N photographs, nothing written")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    seg = Segmenter(a.model, a.device)
    raw = Path("data/raw")
    for split in a.splits:
        ids = pd.read_csv(raw / ("train.csv" if split == "train" else "sample_submission.csv"))["image_id"]
        if a.sheet:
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
            guess = first_guess(small).astype(bool)
            box, point = prompt_from(guess, a.box_grow)
            masks, scores = seg(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), box, point)
            k = choose(masks, scores, guess, a.min_cover)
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
