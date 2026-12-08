"""A page mask for every photograph: which pixels are the document, which are background.

    python scripts/page_mask.py [--splits train test] [--size 512] [--sheet N]

Classical, no learned model: on a copy with the long side at --size,
1. a first guess: the largest bright, low-texture region (Otsu on a blurred
   copy, closed so text and stains inside count as page);
2. GrabCut (Rother et al. 2004) refines it from colour statistics and edges:
   the eroded guess is "probably page", a band around its border "unknown",
   everything else "probably background", and a strip along the frame edges
   that the guess does not touch "background";
3. the largest connected component, holes filled, gives the mask.

Writes data/work/mask/<split>_<size>/<image_id>.png (255 = page) and
<split>_<size>.csv with the page's share of the frame. --sheet N writes a
contact sheet of N photographs with the mask outlined, to check by eye.
The masks are used only to augment training photographs (src/augment_bg.py);
prediction never needs them.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def first_guess(small: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    b = cv2.GaussianBlur(g, (0, 0), 3)
    _, m = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.ones_like(g, np.uint8)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return (lab == k).astype(np.uint8)


def fill_holes(m: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    return out


def page_mask(img: np.ndarray, size: int = 512) -> np.ndarray:
    """uint8 mask (0/1) at `img`'s size."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    guess = first_guess(small)
    gc = np.full(guess.shape, cv2.GC_PR_BGD, np.uint8)
    k = max(3, size // 64)
    inner = cv2.erode(guess, np.ones((k, k), np.uint8), iterations=2)
    band = cv2.dilate(guess, np.ones((k, k), np.uint8), iterations=2) & ~inner.astype(bool)
    gc[guess.astype(bool)] = cv2.GC_PR_FGD
    gc[inner.astype(bool)] = cv2.GC_FGD if inner.mean() > 0.05 else cv2.GC_PR_FGD
    gc[band.astype(bool) & (gc != cv2.GC_FGD)] = cv2.GC_PR_FGD
    edge = np.zeros_like(guess, bool)
    e = max(2, size // 100)
    edge[:e], edge[-e:], edge[:, :e], edge[:, -e:] = True, True, True, True
    gc[edge & ~cv2.dilate(guess, np.ones((k, k), np.uint8)).astype(bool)] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        m = guess
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = fill_holes(m)
    if m.mean() < 0.05:
        m = guess
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", type=Path, default=Path("data/work/mask"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sheet", type=int, default=0)
    a = ap.parse_args()
    raw = Path("data/raw")
    for split in a.splits:
        ids = pd.read_csv(raw / ("train.csv" if split == "train" else "sample_submission.csv"))["image_id"]
        if a.sheet:
            ids = ids.sample(a.sheet, random_state=1)
        dst = a.out / f"{split}_{a.size}"
        dst.mkdir(parents=True, exist_ok=True)

        def one(i, split=split, dst=dst):   # bound now: called in this iteration
            img = cv2.imread(str(raw / split / f"{i}.jpg"))
            h, w = img.shape[:2]
            s = a.size / max(h, w)
            small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            m = page_mask(small, a.size)
            if a.sheet:
                vis = small.copy()
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, (0, 0, 255), 3)
                vis[m == 0] = (vis[m == 0] * 0.4).astype(np.uint8)
                return {"image_id": i, "share": float(m.mean())}, vis
            cv2.imwrite(str(dst / f"{i}.png"), m * 255)
            return {"image_id": i, "share": float(m.mean())}, None

        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(one, ids))
        meta = pd.DataFrame([r[0] for r in res])
        if a.sheet:
            tiles = []
            for _, v in res:
                c = np.full((a.size, a.size, 3), 255, np.uint8)
                c[:v.shape[0], :v.shape[1]] = v
                tiles.append(cv2.resize(c, (256, 256)))
            cv2.imwrite(f"logs/_mask_sheet_{split}.jpg",
                        np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles) - len(tiles) % 8, 8)]))
            print(f"{split}: page share {meta['share'].describe().round(2).to_dict()} -> logs/_mask_sheet_{split}.jpg")
            continue
        meta.to_csv(a.out / f"{split}_{a.size}.csv", index=False)
        print(f"{split}: {len(meta)} masks, page share median {meta['share'].median():.2f} -> {dst}", flush=True)


if __name__ == "__main__":
    main()
