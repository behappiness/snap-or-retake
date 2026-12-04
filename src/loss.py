"""The loss, and how the network's output becomes a prediction: one pair, kept in one file.

The network returns a raw number (a logit). `to_prediction` maps it into
[0, 1], the range of the label; `loss_fn` scores that prediction. Training
(train.py), the checks (scripts/sanity.py) and prediction (src/evaluate.py,
hence predict.py) all use these two, so if you change what the output means
(another activation, classes instead of a number, ...), change both here and
every part of the pipeline follows. Changing one without the other trains a
model whose predictions mean something else than what it was trained for,
and nothing raises an error.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def to_prediction(out: torch.Tensor) -> torch.Tensor:
    """The network's raw output as usability in [0, 1]: the sigmoid, in full precision."""
    return torch.sigmoid(out.float())


def loss_fn(out: torch.Tensor, y: torch.Tensor, kind: str = "mse") -> torch.Tensor:
    """The training loss of a logit against usability in [0, 1].

    mse  MSE of the sigmoid prediction: the loss is the square of the metric (RMSE).
    bce  binary cross-entropy of the logit against the soft target y. Its
         minimiser is the same conditional mean as MSE's, but its gradient
         does not vanish where the sigmoid saturates (near usability 1,
         where much of the data sits).
    """
    if kind == "huber":
        # Lecture 5: MSE for small errors, MAE beyond delta, so a few photographs
        # with surprising labels pull less hard on the fit
        return nn.functional.huber_loss(to_prediction(out), y, delta=0.1)
    if kind == "bce":
        return nn.functional.binary_cross_entropy_with_logits(out.float(), y.float())
    return nn.functional.mse_loss(to_prediction(out), y)


class TargetTransform:
    """T32: the space the network learns usability in; `inverse` maps its output back.

    none  u
    sqrt  1 - sqrt(1 - u): stretches the crowded top of the scale (CER near 0)
    log   1 - log1p(k (1 - u)) / log1p(k): a stronger stretch, k sets how strong
    All map [0, 1] onto [0, 1], monotone, so a sigmoid or bins head still fits.
    """

    def __init__(self, kind: str = "none", k: float = 20.0):
        if kind not in ("none", "sqrt", "log"):
            raise ValueError(f"train.target.transform must be none, sqrt or log, got {kind!r}")
        self.kind, self.k = kind, float(k)

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        if self.kind == "sqrt":
            return 1 - torch.sqrt((1 - u).clamp(min=0))
        if self.kind == "log":
            return 1 - torch.log1p(self.k * (1 - u).clamp(min=0)) / math.log1p(self.k)
        return u

    def inverse(self, v: torch.Tensor) -> torch.Tensor:
        if self.kind == "sqrt":
            return 1 - (1 - v).clamp(min=0) ** 2
        if self.kind == "log":
            return 1 - torch.expm1((1 - v).clamp(min=0) * math.log1p(self.k)) / self.k
        return v
