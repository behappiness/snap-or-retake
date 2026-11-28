"""Synthetic physical damage with an analytic label: torn pieces, scribbles, stains.

The labelling pipeline (lab 1) scores a photograph by the characters the OCR
gets back, and the course measured that what costs is text that is gone:
"those characters are gone for good". So a damaged copy of a training
photograph gets the label

    usability' = usability x (1 - f)

where f is the share of the page's text (ink pixels, from a local threshold
of the same image) that the damage destroys. Without OCR and without any
external image: every shape is drawn procedurally. f is an upper bound on
the real label (damage can also add junk characters), so the network learns
"damage over text costs that text", never "damage is free".

The test set has more torn, stained and scribbled pages than the training
set; a model that never saw a defect does worse than the mean on it (lab 1).

    tear      a polygon cut from an edge or corner of the page, filled with
              background; destroys all text under it
    scribble  a few thick pen strokes (random smooth curves); destroys the
              text they cross
    stain     a soft-edged blob darkening the page by a factor; destroys text
              only where it is dark enough to merge ink and paper
"""
from __future__ import annotations

import cv2
import numpy as np


def ink_mask(x: np.ndarray) -> np.ndarray:
    """Dark ink on lighter paper: a local mean threshold on the grey uint8 image."""
    g = x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    m = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    return m.astype(bool)


def _page_box(x: np.ndarray):
    """The page: the bounding box of the largest bright region (Otsu on a blurred copy), else the non-padding area."""
    g = x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    b = cv2.GaussianBlur(g, (0, 0), 4)
    _, m = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x0, y0, w, h, a = st[k]
        if a > 0.1 * g.size:
            return y0, y0 + h, x0, x0 + w
    rows = np.where((g != 128).any(1))[0]
    cols = np.where((g != 128).any(0))[0]
    if len(rows) < 10 or len(cols) < 10:
        return 0, g.shape[0], 0, g.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def tear(h0, h1, w0, w1, rng):
    """A torn-off piece: a jagged polygon from one edge or corner of the page box."""
    H, W = h1 - h0, w1 - w0
    side = rng.integers(4)
    depth = rng.uniform(0.08, 0.35)
    span0, span1 = sorted(rng.uniform(0, 1, 2))
    span1 = max(span1, span0 + 0.15)
    n = 12
    t = np.linspace(span0, min(span1, 1.0), n)
    jag = depth * (0.5 + 0.5 * rng.random(n))
    if side == 0:      # top
        pts = [(w0 + W * s, h0 + H * d) for s, d in zip(t, jag)] + [(w0 + W * t[-1], h0 - 2), (w0 + W * t[0], h0 - 2)]
    elif side == 1:    # bottom
        pts = [(w0 + W * s, h1 - H * d) for s, d in zip(t, jag)] + [(w0 + W * t[-1], h1 + 2), (w0 + W * t[0], h1 + 2)]
    elif side == 2:    # left
        pts = [(w0 + W * d, h0 + H * s) for s, d in zip(t, jag)] + [(w0 - 2, h0 + H * t[-1]), (w0 - 2, h0 + H * t[0])]
    else:              # right
        pts = [(w1 - W * d, h0 + H * s) for s, d in zip(t, jag)] + [(w1 + 2, h0 + H * t[-1]), (w1 + 2, h0 + H * t[0])]
    return np.array(pts, np.int32)


def apply(x: np.ndarray, rng: np.random.Generator, kinds=("tear", "scribble", "stain")) -> tuple[np.ndarray, float]:
    """A damaged copy of the letterboxed uint8 image and the share of its text destroyed."""
    x = x.copy()
    h0, h1, w0, w1 = _page_box(x)
    ink = np.zeros(x.shape[:2], bool)
    ink[h0:h1, w0:w1] = ink_mask(x)[h0:h1, w0:w1]        # text on the page, not the floor or the table
    n_ink = max(int(ink.sum()), 1)
    kind = kinds[rng.integers(len(kinds))]
    destroyed = np.zeros(x.shape[:2], bool)
    if kind == "tear":
        poly = tear(h0, h1, w0, w1, rng)
        m = np.zeros(x.shape[:2], np.uint8)
        cv2.fillPoly(m, [poly], 1)
        bg = int(rng.integers(30, 200))                # whatever lies behind the page
        x[m.astype(bool)] = bg
        cv2.polylines(x, [poly], False, 235, max(1, max(x.shape[:2]) // 400))   # the torn paper edge is light
        destroyed = m.astype(bool)
    elif kind == "scribble":
        # biro over a patch of the page: a few thin, looping strokes
        m = np.zeros(x.shape[:2], np.uint8)
        H, W = h1 - h0, w1 - w0
        th = max(1, int(round(max(x.shape[:2]) / 300 * rng.uniform(0.8, 1.6))))
        for _ in range(rng.integers(1, 4)):
            ph, pw = H * rng.uniform(0.08, 0.35), W * rng.uniform(0.15, 0.6)
            cy, cx = rng.uniform(h0 + ph / 2, h1 - ph / 2), rng.uniform(w0 + pw / 2, w1 - pw / 2)
            tt = np.linspace(0, 2 * np.pi * rng.uniform(1, 4), 400)
            fx, fy = rng.uniform(1, 5, 2)
            px, py = rng.uniform(0, np.pi, 2)
            xs = cx + pw / 2 * np.sin(fx * tt + px) * (0.7 + 0.3 * np.sin(tt / 3))
            ys = cy + ph / 2 * np.sin(fy * tt + py) * (0.7 + 0.3 * np.cos(tt / 2))
            cv2.polylines(m, [np.stack([xs, ys], 1).astype(np.int32)], False, 1, th)
        x[m.astype(bool)] = int(rng.integers(20, 110))     # pen ink, darker or lighter than print
        destroyed = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool)
    else:
        m = np.zeros(x.shape[:2], np.float32)
        cy, cx = rng.uniform(h0, h1), rng.uniform(w0, w1)
        r = rng.uniform(0.05, 0.2) * max(h1 - h0, w1 - w0)
        for _ in range(rng.integers(3, 7)):                  # an irregular blob: overlapping ellipses
            c = (int(cx + rng.normal(0, r / 2)), int(cy + rng.normal(0, r / 2)))
            ax = (int(r * rng.uniform(0.4, 1)), int(r * rng.uniform(0.4, 1)))
            cv2.ellipse(m, c, ax, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), r / 6 + 1)
        strength = rng.uniform(0.3, 0.8)                     # how much it darkens the paper
        dark = 1 - strength * np.clip(m, 0, 1)
        xf = x.astype(np.float32) * (dark if x.ndim == 2 else dark[..., None])
        x = np.clip(xf, 0, 255).astype(np.uint8)
        destroyed = (m * strength) > 0.45                    # paper as dark as ink: those characters merge
    f = float((ink & destroyed).sum()) / n_ink
    return x, min(f, 1.0)
