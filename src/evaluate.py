"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction


def to_device(x, dev):
    """A batch, or a tuple of batches (global view and tiles), on the device."""
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, dev) for v in x)
    return x.to(dev, non_blocking=True)


def mirror(x):
    """The left-right mirror of a batch, or of each part of a (global view, tiles) pair."""
    if isinstance(x, (list, tuple)):
        return type(x)(mirror(v) for v in x)
    return x.flip(-1)


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True, tta: bool = False) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order.

    With `tta`, the prediction is the mean over the photograph and its
    left-right mirror: the one transform the training already treats as
    label-preserving. Still one image in, one prediction out.
    """
    dev = device()
    model.to(dev).eval()
    out = []
    for x, _ in loader:
        x = to_device(x, dev)
        with autocast(dev, amp):
            p = to_prediction(model(x))
            if tta:
                p = (p + to_prediction(model(mirror(x)))) / 2
        out.append(p.cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
