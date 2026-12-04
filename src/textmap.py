"""Where the text is, from the pixels alone: dark strokes on a paper-bright surface.

No OCR and no learned text detector: a morphological black-hat (the strokes
that a closing removes) kept only where the closed image, the local
background, is as bright as paper (above its Otsu level). Used as an extra
input channel (T12), to pick native-resolution tiles (T10) and, in torch, to
weight the network's attention over positions (T39).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def kernel_size(h: int) -> int:
    """The black-hat window: a little larger than a line of body text at this resolution."""
    return max(9, h // 40) | 1


def text_strength(grey: np.ndarray, gain: float = 4.0) -> np.ndarray:
    """uint8 map, same size as `grey`: how strongly each pixel looks like a dark stroke on paper."""
    k = kernel_size(grey.shape[0])
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    bh = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, se)
    background = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, se)
    level, _ = cv2.threshold(background, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out = np.clip(bh.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    out[background <= level] = 0
    return out


def text_strength_torch(x: torch.Tensor, k: int | None = None) -> torch.Tensor:
    """The black-hat of a batch (B, 1, H, W) in [0, 1], in torch (max pooling): (B, 1, H, W) >= 0.

    Without the paper-brightness gate (no Otsu in a batch); the closing is a
    max pool followed by a min pool, the black-hat the closing minus the image.
    """
    k = k or kernel_size(x.shape[-2])
    pad = k // 2
    closed = -F.max_pool2d(-F.max_pool2d(x, k, 1, pad), k, 1, pad)
    return (closed - x).clamp(min=0)
