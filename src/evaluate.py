"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction


def decode(model: nn.Module, out: torch.Tensor) -> torch.Tensor:
    """The model's output as usability: its own decoder (head kind, target transform) or the sigmoid."""
    return model.decode(out) if hasattr(model, "decode") else to_prediction(out)


def to_device(x, dev):
    """A batch, or a tuple of batches (global view and tiles), on the device."""
    if isinstance(x, dict):
        return {k: to_device(v, dev) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, dev) for v in x)
    return x.to(dev, non_blocking=True)


def mirror(x):
    """The left-right mirror of a batch, or of each part of a (global view, tiles) pair."""
    if isinstance(x, dict):
        return {k: (v if k == "side" else mirror(v)) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(mirror(v) for v in x)
    return x.flip(-1)


TTA = ("mirror", "vflip", "rot180", "shift", "scale", "cross")
FLIPS = (lambda t: t, lambda t: t.flip(-1), lambda t: t.flip(-2), lambda t: t.flip(-1).flip(-2))


def tta_of(cfg: dict, flag: bool = False):
    """The test-time augmentation to use: --tta on the command line (the mirror), else predict.tta of the config."""
    return True if flag else ((cfg.get("predict") or {}).get("tta") or False)


def _map_images(x, f):
    """Apply f to every image tensor of a batch (tensor, tuple, dict); side features untouched."""
    if isinstance(x, dict):
        return {k: (v if k == "side" else _map_images(v, f)) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_map_images(v, f) for v in x)
    return f(x)


def _shift(t: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    out = torch.full_like(t, 128 / 255)
    h, w = t.shape[-2:]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[..., yd, xd] = t[..., ys, xs]
    return out


def _scale(t: torch.Tensor, s: float) -> torch.Tensor:
    """The content scaled by s about the centre, on a canvas of the same size (grey border or cropped)."""
    h, w = t.shape[-2:]
    lead = t.shape[:-2]
    flat = t.reshape(-1, 1, h, w).float()
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    z = torch.nn.functional.interpolate(flat, size=(nh, nw), mode="area" if s < 1 else "bilinear")
    out = torch.full_like(flat, 128 / 255)
    if s < 1:
        top, left = (h - nh) // 2, (w - nw) // 2
        out[..., top:top + nh, left:left + nw] = z
    else:
        top, left = (nh - h) // 2, (nw - w) // 2
        out = z[..., top:top + h, left:left + w]
    return out.reshape(*lead, h, w).to(t.dtype)


def tta_views(x, names, shift: int = 16, scales=(0.9, 1.1)) -> list:
    """T60: the batch and its test-time variants: identity plus each named transform."""
    unknown = set(names) - set(TTA)
    if unknown:
        raise ValueError(f"predict.tta: unknown {sorted(unknown)}; known: {list(TTA)}")
    if "cross" in names:                            # T83: every view's four flips against every other's (4^n)
        if not (isinstance(x, dict) and "views" in x) or len(names) > 1:
            raise ValueError("predict.tta cross: only alone, and only for several views (data.views)")
        combos = itertools.product(FLIPS, repeat=len(x["views"]))
        return [{**x, "views": [f(t) for f, t in zip(c, x["views"])]} for c in combos]
    views = [x]
    if "mirror" in names:
        views.append(_map_images(x, lambda t: t.flip(-1)))
    if "vflip" in names:                            # top-bottom; with mirror and rot180: all four flips
        views.append(_map_images(x, lambda t: t.flip(-2)))
    if "rot180" in names:
        views.append(_map_images(x, lambda t: t.flip(-1).flip(-2)))
    if "shift" in names:
        views += [_map_images(x, lambda t, d=d: _shift(t, d, d)) for d in (shift, -shift)]
    if "scale" in names:
        views += [_map_images(x, lambda t, s=s: _scale(t, s)) for s in scales]
    return views


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True, tta=False, cfg: dict | None = None) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order.

    `tta`: False, True (the left-right mirror, as before) or a list of
    transforms (T60: mirror, vflip, rot180, shift, scale); the prediction is the mean
    over the photograph and its variants. With cfg["predict"]["adapt"] (T58)
    each photograph first adapts the network's norm layers to itself
    (src/adapt.py). Still one image in, one prediction out.
    """
    names = ["mirror"] if tta is True else list(tta or [])
    pc = (cfg or {}).get("predict", {}) or {}
    shift, scales = int(pc.get("tta_shift", 16)), tuple(pc.get("tta_scales", (0.9, 1.1)))
    adapt = pc.get("adapt")
    dev = device()
    model.to(dev).eval()
    out = []
    for x, _ in loader:
        x = to_device(x, dev)
        if adapt:
            from src.adapt import adapted_predict
            out.append(adapted_predict(model, x, names, shift, scales, adapt, amp).cpu())
            continue
        with autocast(dev, amp):
            ps = [decode(model, model(v)) for v in tta_views(x, names, shift, scales)]
        out.append(torch.stack(ps).mean(0).float().cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
