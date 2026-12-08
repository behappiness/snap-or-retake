"""Classical geometry and layout measures of each photograph (no OCR, no learned detector).

    python scripts/layout_feats.py [--split train|test|both] [--jobs 3] [--out data/work/layout.csv]

What the OCR engine is sensitive to but a network that sees the page at
644 px can hardly measure (reports/OCR usability leaderboard gap.md):

- text angle: the in-plane rotation that maximises the peakiness of the
  horizontal projection profile of a text mask (search -90..90 degrees), its
  peak ratio, and the horizontal / vertical profile-energy ratio (sideways
  pages score low);
- x-height and stroke width in native pixels, from connected components of a
  Sauvola-binarised text mask at the photograph's full resolution;
- ruling lines: the share of text-mask pixels on long horizontal and
  vertical lines (morphological opening), i.e. how table-like the page is;
- the page's share of the frame (Otsu on a blurred copy, largest contour);
- illumination: spread of the estimated background (median filter) over the
  page, and the disagreement of a global Otsu mask with a Sauvola mask
  (where a global threshold, as Tesseract's default, breaks).

Each photograph's row depends on that photograph only.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def text_mask(g: np.ndarray, win: int, k: float = 0.2) -> np.ndarray:
    """Sauvola-style local threshold: dark ink on lighter paper -> 1."""
    g = g.astype(np.float32)
    m = cv2.boxFilter(g, -1, (win, win))
    s = np.sqrt(np.maximum(cv2.boxFilter(g * g, -1, (win, win)) - m * m, 0))
    t = m * (1 + k * (s / 128 - 1))
    return (g < t).astype(np.uint8)


def angle_search(mask: np.ndarray) -> tuple[float, float, float]:
    """Best text-line angle by projection-profile variance; peak ratio; h/v energy ratio."""
    h, w = mask.shape
    c = (w / 2, h / 2)
    def score(a):
        r = cv2.warpAffine(mask, cv2.getRotationMatrix2D(c, a, 1.0), (w, h), flags=cv2.INTER_NEAREST)
        p = r.sum(1).astype(np.float64)
        return p.var()
    coarse = np.arange(-90, 90, 3.0)
    sc = np.array([score(a) for a in coarse])
    a0 = coarse[sc.argmax()]
    fine = np.arange(a0 - 3, a0 + 3.01, 0.5)
    sf = np.array([score(a) for a in fine])
    best = float(fine[sf.argmax()])
    ratio = float(sf.max() / (np.median(sc) + 1e-9))
    hv = float(mask.sum(1).astype(np.float64).var() / (mask.sum(0).astype(np.float64).var() + 1e-9))
    return ((best + 90) % 180) - 90, ratio, hv


def features(path: str) -> dict:
    g = np.load(path) if path.endswith(".npy") else cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    H, W = g.shape
    out = {"h": H, "w": W}
    # page region: Otsu on a heavily blurred half-size copy, largest contour
    s = cv2.resize(g, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(s, (0, 0), 6)
    _, pm = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    page = np.zeros_like(pm)
    if cnts:
        cmax = max(cnts, key=cv2.contourArea)
        cv2.drawContours(page, [cmax], -1, 1, -1)
        out["page_frac"] = float(cv2.contourArea(cmax) / (s.shape[0] * s.shape[1]))
        out["page_quad"] = int(len(cv2.approxPolyDP(cmax, 0.02 * cv2.arcLength(cmax, True), True)) == 4)
    else:
        out["page_frac"], out["page_quad"] = 0.0, 0
    page_full = cv2.resize(page, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    # illumination: background by median filter on the quarter copy, over the page
    bg = cv2.medianBlur(s, 31).astype(np.float32)
    pb = bg[page.astype(bool)] if page.any() else bg.ravel()
    out["bg_mean"] = float(pb.mean())
    out["bg_cv"] = float(pb.std() / (pb.mean() + 1e-6))
    out["bg_p10_p90"] = float(np.percentile(pb, 10) / (np.percentile(pb, 90) + 1e-6))
    # text mask at native resolution, restricted to the page
    tm = text_mask(g, 31) & page_full.astype(np.uint8)
    _, otsu = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    otsu = otsu & page_full.astype(np.uint8)
    inter = float((tm & otsu).sum()); union = float((tm | otsu).sum()) + 1e-6
    out["ink_frac"] = float(tm.sum() / (page_full.sum() + 1e-6))
    out["otsu_sauvola_iou"] = inter / union
    out["otsu_ink_frac"] = float(otsu.sum() / (page_full.sum() + 1e-6))
    # connected components: character-sized ones
    n, _, st, _ = cv2.connectedComponentsWithStats(tm, connectivity=8)
    hh, ww, aa = st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_AREA]
    ch = (hh >= 3) & (hh <= 80) & (ww <= 120) & (aa >= 6)
    out["n_cc"] = int(ch.sum())
    out["speckle_frac"] = float(((aa < 6) | (hh < 3)).sum() / max(1, n - 1))
    if ch.sum() > 20:
        out["cc_h_med"] = float(np.median(hh[ch]))
        out["cc_h_p25"] = float(np.percentile(hh[ch], 25))
        out["cc_w_med"] = float(np.median(ww[ch]))
        out["cc_fill_med"] = float(np.median(aa[ch] / (hh[ch] * ww[ch])))
        out["big_cc_frac"] = float(((hh > 80) | (ww > 120)).sum() / (ch.sum() + 1))
    else:
        out.update(cc_h_med=np.nan, cc_h_p25=np.nan, cc_w_med=np.nan, cc_fill_med=np.nan, big_cc_frac=np.nan)
    # stroke width: twice the median distance-transform value on the mask skeleton-ish (inner pixels)
    dt = cv2.distanceTransform(tm, cv2.DIST_L2, 3)
    inner = dt[dt > 0]
    out["stroke_med"] = float(2 * np.median(inner)) if inner.size else np.nan
    # ruling lines at half resolution
    t2 = cv2.resize(tm, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    L = max(20, (W // 2) // 25)
    hor = cv2.morphologyEx(t2, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    ver = cv2.morphologyEx(t2, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    tot = float(t2.sum()) + 1e-6
    out["hline_frac"] = float(hor.sum() / tot)
    out["vline_frac"] = float(ver.sum() / tot)
    out["n_vlines"] = int(cv2.connectedComponents(ver)[0] - 1)
    # text angle on a quarter-size text mask (lines merge horizontally after a small closing)
    t4 = cv2.resize(tm, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    t4 = (t4 > 0).astype(np.uint8)
    ang, ratio, hv = angle_search(t4)
    out["angle"] = ang
    out["abs_angle"] = abs(ang)
    out["angle_peak"] = ratio
    out["hv_ratio"] = float(np.log(hv + 1e-9))
    # x-height in native pixels, corrected for the page's share of the frame
    out["pix_per_page"] = float(np.sqrt(out["page_frac"]) * max(H, W))
    return out


def run(item):
    iid, path = item
    try:
        return {"image_id": iid, **features(path)}
    except Exception as e:  # noqa: BLE001 -- one bad photograph must not stop the batch; its error is recorded
        return {"image_id": iid, "error": str(e)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="both", choices=["train", "test", "both"])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("data/work/layout.csv"))
    a = ap.parse_args()
    items = []
    for split in (["train", "test"] if a.split == "both" else [a.split]):
        ids = pd.read_csv("data/raw/train.csv" if split == "train" else "data/raw/sample_submission.csv")["image_id"]
        items += [(i, f"data/work/native/{split}_2048/{i}.npy") for i in ids]
    with Pool(a.jobs) as p:
        rows = []
        for k, r in enumerate(p.imap(run, items, chunksize=8)):
            rows.append(r)
            if k % 200 == 0:
                print(k, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    print(f"{len(d)} rows -> {a.out}; errors: {d.get('error', pd.Series(dtype=str)).notna().sum()}")


if __name__ == "__main__":
    main()
