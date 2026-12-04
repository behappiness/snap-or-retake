"""T58 per-photograph test-time adaptation (`predict.adapt`).

Regression has no entropy to minimise (TENT), so the self-supervised signal is
consistency: the photograph and its augmented variants (predict.adapt.views,
the T60 transforms) should get the same usability. A few gradient steps on
the variance of those predictions update only the norm layers' scale and
shift, the prediction is taken, and the weights are restored before the next
photograph. Each photograph is adapted alone (batch of one), so this stays
one image in, one prediction out.

    adapt: {steps: 1, lr: 1.0e-4, views: [mirror, shift], params: norm}

  params  norm (LayerNorm/BatchNorm/GroupNorm affine) or head (the final Linear)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.config import autocast


def _params(model: nn.Module, which: str) -> list[nn.Parameter]:
    if which == "head":
        return list(model.head.parameters())
    if which != "norm":
        raise ValueError(f"predict.adapt.params must be norm or head, got {which!r}")
    out = []
    for m in model.modules():
        if isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)) or "Norm" in type(m).__name__:
            out += [p for p in m.parameters(recurse=False)]
    return out


def _one(x, i):
    if isinstance(x, dict):
        return {k: _one(v, i) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_one(v, i) for v in x)
    return x[i:i + 1]


def _batch_size(x) -> int:
    if isinstance(x, dict):
        return _batch_size(next(iter(x.values())))
    if isinstance(x, (list, tuple)):
        return _batch_size(x[0])
    return x.shape[0]


def adapted_predict(model: nn.Module, x, names, shift: int, scales, adapt: dict, amp: bool) -> torch.Tensor:
    from src.evaluate import decode, tta_views
    unknown = set(adapt) - {"steps", "lr", "views", "params"}
    if unknown:
        raise ValueError(f"predict.adapt: unknown keys {sorted(unknown)}")
    steps, lr = int(adapt.get("steps", 1)), float(adapt.get("lr", 1e-4))
    adapt_views = list(adapt.get("views", ["mirror", "shift"]))
    params = _params(model, adapt.get("params", "norm"))
    saved = [p.detach().clone() for p in params]
    flags = [p.requires_grad for p in params]
    dev = params[0].device
    out = []
    for i in range(_batch_size(x)):
        xi = _one(x, i)
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.SGD(params, lr=lr)
        with torch.enable_grad():
            for _ in range(steps):
                with autocast(dev, amp):
                    ps = torch.cat([decode(model, model(v)).reshape(-1) for v in tta_views(xi, adapt_views, shift, scales)])
                loss = ps.float().var()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad(), autocast(dev, amp):
            ps = [decode(model, model(v)) for v in tta_views(xi, names, shift, scales)]
            out.append(torch.stack(ps).mean(0).float())
        with torch.no_grad():
            for p, s, f in zip(params, saved, flags, strict=True):
                p.copy_(s)
                p.requires_grad_(f)
    return torch.cat(out)
