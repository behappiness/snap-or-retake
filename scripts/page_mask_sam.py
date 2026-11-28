"""Page masks with Segment Anything: robust to shadows across the page, where GrabCut cuts.

    python scripts/page_mask_sam.py [--splits train test] [--size 512] [--sheet N] [--model facebook/sam-vit-huge]

`facebook/sam-vit-huge` by default (Meta's largest SAM, Apache-2.0, through
Hugging Face transformers), a generic segmenter: no text or layout detector, and used
only offline, to make masks for augmenting training photographs; prediction
never runs it. Prompt: a box around the bright region of the photograph
(scripts/page_mask.first_guess, its bounding box grown by 8% so that a
shadowed end of the page falls inside) and one positive point at the
region's centre. Of SAM's three candidate masks, the one with the best
predicted quality among those that cover most of the bright region wins;
holes (text, stains) are filled.

Writes data/work/mask_sam/<split>_<size>/<image_id>.png (255 = page), a CSV
with the page share and SAM's quality score, and for looking at them
data/work/mask_sam_vis/<split>/<image_id>.jpg: the photograph with the mask
outlined in red and the background dimmed. --sheet N: a contact sheet only.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", type=Path, default=Path("data/work/mask_sam"))
    ap.add_argument("--sheet", type=int, default=0)
    ap.add_argument("--model", default="facebook/sam-vit-huge")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    proc = SamProcessor.from_pretrained(a.model)
    model = SamModel.from_pretrained(a.model).to(dev).eval()
    raw = Path("data/raw")
    for split in a.splits:
        ids = pd.read_csv(raw / ("train.csv" if split == "train" else "sample_submission.csv"))["image_id"]
        if a.sheet:
            ids = ids.sample(a.sheet, random_state=1)
        dst = a.out / f"{split}_{a.size}"
        dst.mkdir(parents=True, exist_ok=True)
        vis_dir = a.out.parent / "mask_sam_vis" / split
        vis_dir.mkdir(parents=True, exist_ok=True)
        rows, tiles = [], []
        for n, i in enumerate(ids):
            if a.skip_existing and (dst / f"{i}.png").exists():
                continue
            img = cv2.imread(str(raw / split / f"{i}.jpg"))
            h, w = img.shape[:2]
            s = a.size / max(h, w)
            small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            sh, sw = small.shape[:2]
            guess = first_guess(small)
            ys, xs = np.nonzero(guess)
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            gx, gy = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
            box = [max(0, x0 - gx), max(0, y0 - gy), min(sw - 1, x1 + gx), min(sh - 1, y1 + gy)]
            cy, cx = np.median(ys), np.median(xs)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            inp = proc(images=rgb, input_boxes=[[box]], input_points=[[[[float(cx), float(cy)]]]],
                       return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model(**inp, multimask_output=True)
            masks = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu(),
                                                            inp["reshaped_input_sizes"].cpu())[0][0].numpy()
            scores = out.iou_scores[0, 0].cpu().numpy()
            cover = [(m & guess.astype(bool)).sum() / max(guess.sum(), 1) for m in masks]
            ok = [k for k in range(len(masks)) if cover[k] > 0.7] or list(range(len(masks)))
            k = max(ok, key=lambda j: scores[j])
            m = fill_holes(masks[k].astype(np.uint8))
            # the convex hull: a hand or a torn notch over the page counts as page.
            # Erring towards "page" is the safe side: only what is surely
            # background will be changed by the augmentation.
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                m = np.zeros_like(m)
                cv2.fillPoly(m, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 1)
            rows.append({"image_id": i, "share": float(m.mean()), "score": float(scores[k])})
            if a.sheet:
                vis = small.copy()
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, (0, 0, 255), 3)
                vis[m == 0] = (vis[m == 0] * 0.4).astype(np.uint8)
                c = np.full((a.size, a.size, 3), 255, np.uint8)
                c[:sh, :sw] = vis
                tiles.append(cv2.resize(c, (256, 256)))
            else:
                cv2.imwrite(str(dst / f"{i}.png"), m * 255)
                vis = small.copy()
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                vis[m == 0] = (vis[m == 0] * 0.4).astype(np.uint8)
                cv2.drawContours(vis, cnts, -1, (0, 0, 255), 2)
                cv2.imwrite(str(vis_dir / f"{i}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if n % 500 == 0:
                print(split, n, flush=True)
        meta = pd.DataFrame(rows)
        if a.sheet:
            cv2.imwrite(f"logs/_samsheet_{split}.jpg",
                        np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles) - len(tiles) % 8, 8)]))
            print(f"{split}: share {meta['share'].median():.2f}, score {meta['score'].median():.3f} -> logs/_samsheet_{split}.jpg")
            continue
        meta.to_csv(a.out / f"{split}_{a.size}.csv", index=False)
        print(f"{split}: {len(meta)} masks -> {dst}", flush=True)


if __name__ == "__main__":
    main()
