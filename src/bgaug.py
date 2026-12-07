"""Page-aware augmentation: change only what the OCR never read, never the page's pixel size.

Why it is label-safe. The labeller found the page by its four corner markers,
warped it to a flat A4 and ran the OCR on that (lab 1). So the background
around the page, the page's angle in the frame and its position are free to
change. What the label measures is in the page's own pixels: their
sharpness, exposure and damage, and their size, since the photograph's
resolution decides how many pixels a character had. Hence two invariants,
both covered by tests/test_bgaug.py:

* the page's pixels are never edited, except by one global brightness
  factor close to 1 (`brightness`);
* nothing is resized: a turned or moved photograph is drawn at scale 1 on an
  L x L canvas (L its long side), so letterboxing it to the network's input
  scales the page by exactly the factor the untouched photograph gets.

The edits, each with a probability and its own parameters (`AugConfig`):

    background  one of the registered background edits (`BACKGROUND_OPS`,
                drawn by weight) applied outside the page mask, which is
                grown by a tiny margin first (a radius of `margin` x the long
                side, about 2 px: the masks' own resampling error) so that
                the edit hugs the page's edge
    place       turn by an angle drawn from a range and/or move the page to a
                random spot on the canvas; rotation is interpolated at the
                cache's resolution, before the network's downscale, so the
                resampling blur shrinks with the downscale
    brightness  one factor for the whole image
    perspective T24, off by default (p 0): a mild random homography of the
                whole photograph, rescaled so that the page keeps its area
                (so its pixels per character stay about the same); dropped
                when it would push the page out of the frame. It breaks the
                "nothing is resized" invariant locally (one side of the page
                grows, the other shrinks), hence a label risk to measure

The page masks come from scripts/page_mask_sam.py (Segment Anything, offline);
prediction never needs them. A photograph without a mask, or with one the
masking marked uncertain, gets only the brightness factor.

Config, under `train.bgaug` (every key optional; unknown keys are errors):

    bgaug:
      background: {p: 0.7, margin: 0.002,
                   ops: {gain: 1, blur: 1, noise: 1, flat: 1},
                   gain: [0.3, 1.6], offset: [-60, 60], blur_sigma: [2, 10],
                   noise_sigma: [5, 25], flat_level: [20, 235]}
      place: {rotate_p: 0.5, angle: [-180, 180], move_p: 0.2, tries: 4,
              border: {replicate: 1, constant: 1}, fill: [30, 220]}
      brightness: {p: 1.0, factor: [0.9, 1.1]}
      perspective: {p: 0.0, strength: 0.04}
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np

Rng = np.random.Generator


# --------------------------------------------------------------- configuration

@dataclass(frozen=True)
class Span:
    """A closed range [lo, hi] to draw a parameter from."""
    lo: float
    hi: float

    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError(f"range [{self.lo}, {self.hi}] is empty")

    def draw(self, rng: Rng) -> float:
        return float(rng.uniform(self.lo, self.hi)) if self.hi > self.lo else float(self.lo)


@dataclass(frozen=True)
class BackgroundConfig:
    p: float = 0.7
    margin: float = 0.002                 # page mask grown by this share of the long side (a radius)
    ops: Mapping[str, float] = field(default_factory=lambda: {"gain": 1, "blur": 1, "noise": 1, "flat": 1})
    gain: Span = Span(0.3, 1.6)
    offset: Span = Span(-60, 60)
    blur_sigma: Span = Span(2, 10)        # in pixels of the cached photograph
    noise_sigma: Span = Span(5, 25)
    flat_level: Span = Span(20, 235)


@dataclass(frozen=True)
class PlaceConfig:
    rotate_p: float = 0.5
    angle: Span = Span(-180, 180)
    move_p: float = 0.2
    tries: int = 4                        # random angles to try before an upside-down turn
    border: Mapping[str, float] = field(default_factory=lambda: {"replicate": 1, "constant": 1})
    fill: Span = Span(30, 220)


@dataclass(frozen=True)
class BrightnessConfig:
    p: float = 1.0
    factor: Span = Span(0.9, 1.1)


@dataclass(frozen=True)
class PerspectiveConfig:
    # T24: a mild homography of the whole photograph. It changes how many pixels
    # parts of the page get, so the page's area is held constant and the
    # default strength is small; p = 0 (off) unless a config asks.
    p: float = 0.0
    strength: float = 0.04                # corner displacement, as a share of the long side


@dataclass(frozen=True)
class AugConfig:
    background: BackgroundConfig = BackgroundConfig()
    place: PlaceConfig = PlaceConfig()
    brightness: BrightnessConfig = BrightnessConfig()
    perspective: PerspectiveConfig = PerspectiveConfig()

    @classmethod
    def from_dict(cls, d: Mapping | None) -> AugConfig:
        """The config from YAML: every key optional; unknown keys and impossible values are errors."""
        d = dict(d or {})
        sections = {"background": BackgroundConfig, "place": PlaceConfig, "brightness": BrightnessConfig,
                    "perspective": PerspectiveConfig}
        _reject_unknown(d, sections, "bgaug")
        return cls(**{name: _section(kind, d.get(name, {}), f"bgaug.{name}") for name, kind in sections.items()})


def _reject_unknown(d: Mapping, known, where: str) -> None:
    unknown = set(d) - set(known)
    if unknown:
        raise ValueError(f"unknown keys in {where}: {sorted(unknown)}; known: {sorted(known)}")


def _section(kind, d: Mapping, where: str):
    """One config section from a dict, each value converted and checked by its default's type."""
    defaults = kind()
    _reject_unknown(d, {f.name for f in fields(kind)}, where)
    values = {}
    for name, v in d.items():
        default, key = getattr(defaults, name), f"{where}.{name}"
        if isinstance(default, Span):
            values[name] = Span(float(v[0]), float(v[1]))
        elif name == "ops":
            values[name] = _weights(v, BACKGROUND_OPS, key)
        elif name == "border":
            values[name] = _weights(v, BORDERS, key)
        elif name == "p" or name.endswith("_p"):
            values[name] = _probability(v, key)
        elif isinstance(default, int):
            values[name] = int(v)
        else:
            values[name] = float(v)
    return kind(**values)


def _weights(v: Mapping[str, float], known: Mapping, where: str) -> dict[str, float]:
    _reject_unknown(v, known, where)
    if any(w < 0 for w in v.values()) or sum(v.values()) <= 0:
        raise ValueError(f"{where}: weights must be >= 0 and not all 0, got {dict(v)}")
    return {k: float(w) for k, w in v.items()}


def _probability(p, where: str) -> float:
    if not 0 <= float(p) <= 1:
        raise ValueError(f"{where} must be a probability, got {p}")
    return float(p)


# ----------------------------------------------------------- background edits
# Each takes the whole image as float32 and returns an edited copy; the caller
# keeps the page's pixels. A new edit is one function and one registry entry.

def _gain(x: np.ndarray, rng: Rng, c: BackgroundConfig) -> np.ndarray:
    return x * c.gain.draw(rng) + c.offset.draw(rng)


def _blur(x: np.ndarray, rng: Rng, c: BackgroundConfig) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), c.blur_sigma.draw(rng))


def _noise(x: np.ndarray, rng: Rng, c: BackgroundConfig) -> np.ndarray:
    return x + rng.normal(0, c.noise_sigma.draw(rng), x.shape).astype(np.float32)


def _flat(x: np.ndarray, rng: Rng, c: BackgroundConfig) -> np.ndarray:
    return np.full_like(x, c.flat_level.draw(rng)) + rng.normal(0, 3, x.shape).astype(np.float32)


BACKGROUND_OPS: dict[str, Callable[[np.ndarray, Rng, BackgroundConfig], np.ndarray]] = {
    "gain": _gain, "blur": _blur, "noise": _noise, "flat": _flat,
}
BORDERS = {"replicate": cv2.BORDER_REPLICATE, "constant": cv2.BORDER_CONSTANT}


def _pick(weights: Mapping[str, float], rng: Rng) -> str:
    keys = list(weights)
    w = np.array([weights[k] for k in keys])
    return keys[int(rng.choice(len(keys), p=w / w.sum()))]


def change_background(x: np.ndarray, page: np.ndarray, rng: Rng, c: BackgroundConfig) -> np.ndarray:
    """`x` with one background edit applied outside `page` (bool mask of the same height and width)."""
    edited = BACKGROUND_OPS[_pick(c.ops, rng)](x.astype(np.float32), rng, c)
    keep = page if x.ndim == 2 else page[..., None]
    return np.where(keep, x, np.clip(edited, 0, 255).astype(np.uint8))


# ------------------------------------------------------------------ geometry

def _bbox(m: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(m)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def place(x: np.ndarray, page: np.ndarray, angle: float, rng: Rng, c: PlaceConfig):
    """The photograph turned by `angle` about the page centre at scale 1, on an L x L canvas.

    L is the photograph's long side. The page's turned box lands at a random
    spot where it fits whole; the rest is the turned background, extended by
    a border mode drawn from `c.border`. Returns (image, page mask), or None
    if the page turned this way does not fit.
    """
    return place_with(x, page, page, angle, rng, c)


def move_mask(m: np.ndarray, rot: np.ndarray, side: int) -> np.ndarray:
    return cv2.warpAffine(m.astype(np.uint8), rot, (side, side), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)


def place_with(x: np.ndarray, safe: np.ndarray, page: np.ndarray, angle: float, rng: Rng, c: PlaceConfig):
    """`place` on the grown mask `safe`, also moving the page mask itself: (image, page) or None."""
    h, w = safe.shape
    side = max(h, w)
    y0, y1, x0, x1 = _bbox(safe)
    rot = cv2.getRotationMatrix2D(((x0 + x1) / 2, (y0 + y1) / 2), angle, 1.0)
    box = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], np.float32)
    corners = cv2.transform(box, rot)[0]
    lo, hi = corners.min(0), corners.max(0)
    if (hi - lo > side - 2).any():
        return None
    rot[:, 2] += rng.uniform([0, 0], side - (hi - lo)) - lo
    out = cv2.warpAffine(x, rot, (side, side), flags=cv2.INTER_CUBIC,
                         borderMode=BORDERS[_pick(c.border, rng)], borderValue=c.fill.draw(rng))
    return out, move_mask(page, rot, side)


def perspective(x: np.ndarray, page: np.ndarray, rng: Rng, c: PerspectiveConfig):
    """T24: a random homography that keeps the page's area, (image, page), or None if the page leaves the frame."""
    h, w = page.shape
    side = max(h, w)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-c.strength, c.strength, (4, 2)).astype(np.float32) * side
    hm = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page.astype(np.uint8), hm, (w, h), flags=cv2.INTER_NEAREST)
    a0, a1 = page.sum(), warped.sum()
    if a0 == 0 or a1 == 0:
        return None
    ys, xs = np.nonzero(page)
    cx, cy = float(xs.mean()), float(ys.mean())
    pc = cv2.perspectiveTransform(np.float32([[[cx, cy]]]), hm)[0, 0]
    s = float(np.sqrt(a0 / a1))                      # rescale about the page's centre: same area as before
    fix = np.array([[s, 0, pc[0] * (1 - s)], [0, s, pc[1] * (1 - s)], [0, 0, 1]], np.float64)
    hm = fix @ hm
    out_page = cv2.warpPerspective(page.astype(np.uint8), hm, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
    if out_page.sum() < 0.98 * a0:                   # part of the page left the frame
        return None
    out = cv2.warpPerspective(x, hm, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, out_page


# ------------------------------------------------------------------ the pipeline

def mask_path(image_path: Path, folder: str = "mask_sam") -> Path:
    """data/work/<cache>/<split>_<size>/<id>.jpg -> data/work/<folder>/<split>_512/<id>.png"""
    image_path = Path(image_path)
    split = image_path.parent.name.split("_")[0]
    return image_path.parent.parent.parent / folder / f"{split}_512" / f"{image_path.stem}.png"


def load_page(image_path: Path, shape: tuple[int, int], use_uncertain: bool = False,
              folder: str = "mask_sam") -> np.ndarray | None:
    """The page mask at `shape` (bool), or None if there is none, it is implausibly small, or the
    masking marked it uncertain (value 200: its outline is not page-like, scripts/page_mask_sam.py)
    and `use_uncertain` is off."""
    p = mask_path(image_path, folder)
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
    if m is None or (m.max() < 255 and not use_uncertain):
        return None
    m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 127
    return m if m.mean() > 0.02 else None


class PageAugmenter:
    """(cached photograph, its page mask, rng) -> augmented photograph at the same scale, and the moved mask."""

    def __init__(self, cfg: AugConfig | Mapping | None = None):
        self.cfg = cfg if isinstance(cfg, AugConfig) else AugConfig.from_dict(cfg)

    def __call__(self, x: np.ndarray, image_path: Path, rng: Rng) -> np.ndarray:
        return self.apply(x, load_page(image_path, x.shape[:2]), rng)[0]

    def apply(self, x: np.ndarray, page: np.ndarray | None, rng: Rng):
        """(x, page) -> (augmented x, the page mask where the page now is or None without a mask, the page's turn
        in degrees: T83 turns the other views with it)."""
        angle = 0.0
        if page is not None:
            x, page, angle = self.edit(x, page, rng)
        return self.brighten(x, rng), page, angle

    def edit_around(self, x: np.ndarray, page: np.ndarray, rng: Rng) -> np.ndarray:
        """The background and the page's place in the frame; the page's pixels untouched."""
        return self.edit(x, page, rng)[0]

    def edit(self, x: np.ndarray, page: np.ndarray, rng: Rng):
        bg, pl, ps = self.cfg.background, self.cfg.place, self.cfg.perspective
        if ps.p > 0 and rng.random() < ps.p:                    # T24 (draws nothing when off)
            warped = perspective(x, page, rng, ps)
            if warped is not None:
                x, page = warped
        r = max(1, round(bg.margin * max(page.shape)))          # hugging the edge: the mask's own error
        safe = cv2.dilate(page.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
        if rng.random() < bg.p:
            x = change_background(x, safe, rng, bg)
        turn, move = rng.random() < pl.rotate_p, rng.random() < pl.move_p
        if not (turn or move):
            return x, page, 0.0
        # random angles first; a page that fills the frame fits only upside
        # down, which keeps its box and its label
        angles = [pl.angle.draw(rng) for _ in range(pl.tries)] + [180.0] if turn else [0.0]
        for a in angles:
            placed = place_with(x, safe, page, a, rng, pl)
            if placed is not None:
                return (*placed, a)
        return x, page, 0.0

    def brighten(self, x: np.ndarray, rng: Rng) -> np.ndarray:
        b = self.cfg.brightness
        if rng.random() >= b.p:
            return x
        return np.clip(x.astype(np.float32) * b.factor.draw(rng), 0, 255).astype(np.uint8)
