"""The optimiser's parameter groups and the learning-rate schedule (lab 4)."""
from __future__ import annotations

import math

import torch


def lr_at(step: int, total: int, warmup: float, floor: float = 0.0) -> float:
    """Linear warm-up, then a cosine down to zero (or to `floor`); a factor on the base learning rate.

    `step` counts optimiser steps (batches), not epochs. The first `warmup`
    fraction of them ramps the factor from almost 0 to 1, so that the first,
    still random updates cannot throw the network far off; the rest follows
    half a cosine from 1 to 0, so that the last epoch makes only small changes
    and the final weights are a settled point rather than a random one.
    `floor` (T47 swa.lr) holds the cosine at that factor once it gets there,
    so the epochs SWA averages train at a constant rate (Izmailov et al. 2018).
    """
    w = max(1, int(total * warmup))
    if step < w:
        return (step + 1) / w
    return max(0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w))), floor)


def param_groups(model: torch.nn.Module, weight_decay: float, lr: float | None = None,
                 backbone_lr: float = 1.0) -> list[dict]:
    """Weight decay on the convolution and linear weights only, not on biases and norms (lab 4).

    Tensors with more than one dimension are convolution kernels and linear
    weight matrices; the one-dimensional ones are biases and the norm scales
    and shifts. Pulling those towards zero would only fight the
    normalisation, so they get no decay.

    With `lr` (lab 6, TASK 2b): the head (parameters named head.*) learns at
    lr and everything else at lr x backbone_lr; frozen parameters are left out.
    """
    if lr is None:
        ps = [p for p in model.parameters() if p.requires_grad]
        return [{"params": [p for p in ps if p.ndim > 1], "weight_decay": weight_decay},
                {"params": [p for p in ps if p.ndim <= 1], "weight_decay": 0.0}]
    groups = []
    for is_head in (False, True):
        ps = [p for n, p in model.named_parameters()
              if p.requires_grad and n.startswith("head.") == is_head]
        rate = lr if is_head else lr * backbone_lr
        groups += [{"params": [p for p in ps if p.ndim > 1], "weight_decay": weight_decay, "lr": rate},
                   {"params": [p for p in ps if p.ndim <= 1], "weight_decay": 0.0, "lr": rate}]
    return [g for g in groups if g["params"]]


def param_groups_lr(model: torch.nn.Module, weight_decay: float, lr: float,
                    backbone_lr: float = 1.0, layer_decay: float | None = None) -> list[dict]:
    """As param_groups, with the pretrained backbone at lr x backbone_lr and the rest at lr.

    With `layer_decay` (BEiT, Bao et al. 2022; the usual recipe for fine-tuning
    a ViT) the backbone's layers get geometrically smaller learning rates
    towards the input: the top block lr x backbone_lr, the one below it
    x layer_decay, and so on down to the patch embedding. Low layers hold
    general features that a small dataset should change least. The layers
    are timm's own grouping of the model (`group_matcher`).
    """
    out = []
    bb = {id(p) for p in model.backbone_parameters()} if hasattr(model, "backbone_parameters") else set()
    if layer_decay and bb:
        from timm.optim import param_groups_layer_decay
        for b in getattr(model, "backbones", None) or [model.backbone]:   # T15: one per stream
            nwd = b.no_weight_decay() if hasattr(b, "no_weight_decay") else ()
            for g in param_groups_layer_decay(b, weight_decay, nwd, layer_decay=layer_decay):
                ps = [p for p in g["params"] if p.requires_grad]
                if ps:
                    out.append({"params": ps, "weight_decay": g["weight_decay"],
                                "lr": lr * backbone_lr * g["lr_scale"]})
        bb_done, bb = bb, set()
    else:
        bb_done = set()
    groups = {}
    for p in model.parameters():
        if not p.requires_grad or id(p) in bb_done:
            continue
        key = (id(p) in bb, p.ndim > 1)
        groups.setdefault(key, []).append(p)
    return out + [{"params": ps, "weight_decay": weight_decay if decay else 0.0,
                   "lr": lr * (backbone_lr if is_bb else 1.0)}
                  for (is_bb, decay), ps in groups.items()]
