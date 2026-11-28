"""Synthetic degradations with a known direction, for the ranking loss of train.py.

Extra blur, a lower resolution, sensor noise or darkness can only make a page
harder for an OCR engine, never easier: usability(degrade(x)) <= usability(x).
That is a constraint the network can learn without any label, so it also
works on the unlabelled test photographs (allowed at training time; the
prediction is still one image in, one prediction out). The degradations are
applied on the GPU to a batch of letterboxed grey pages in [0, 1].
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma + 0.5))
    k = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-(k ** 2) / (2 * sigma ** 2))
    k = (k / k.sum()).to(x.dtype)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def _down(x: torch.Tensor, factor: float) -> torch.Tensor:
    h, w = x.shape[-2:]
    small = F.interpolate(x, size=(max(8, int(h / factor)), max(8, int(w / factor))), mode="area")
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)


def degrade_one(x: torch.Tensor, kinds: list[str], strength: tuple[float, float]) -> torch.Tensor:
    """One random degradation of one page (1, C, H, W); `strength` scales from mild to strong."""
    s = random.uniform(*strength)
    kind = random.choice(kinds)
    if kind == "blur":
        return _blur(x, sigma=0.6 + 2.4 * s)
    if kind == "down":
        return _down(x, factor=1.5 + 2.5 * s)
    if kind == "noise":
        return (x + torch.randn_like(x) * (0.02 + 0.08 * s)).clamp(0, 1)
    if kind == "dark":
        return x.clamp(0, 1) ** (1.5 + 2.5 * s) * (1 - 0.5 * s)
    raise ValueError(kind)


def degrade(x: torch.Tensor, kinds: list[str], strength=(0.0, 1.0)) -> torch.Tensor:
    """A degraded copy of every page of the batch, each with its own random degradation."""
    return torch.cat([degrade_one(x[i:i + 1], kinds, strength) for i in range(len(x))])


def ranking_loss(p_orig: torch.Tensor, p_deg: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    """Hinge on usability predictions: the degraded copy must not score above the original.

    No margin by default: a degradation of very large, clean type may cost
    the OCR nothing, so equal scores are allowed.
    """
    return F.relu(p_deg - p_orig + margin).mean()
