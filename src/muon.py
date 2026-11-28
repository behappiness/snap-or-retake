"""Muon: momentum with orthogonalised updates, for the 2-D (and conv) weights of a network.

After Keller Jordan's reference implementation (github.com/KellerJordan/Muon,
MIT license). Each weight matrix's momentum is replaced by the nearest
semi-orthogonal matrix, computed with five Newton-Schulz iterations, so the
update has the same size in every direction instead of following the few
directions with the largest gradients. Biases, norms, the position
embeddings and the regression head stay on AdamW (src/train.py builds the
two optimisers).
"""
from __future__ import annotations

import torch


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """An approximately orthogonal matrix with the row/column space of g (quintic Newton-Schulz)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = g.size(-2) > g.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        m = x @ x.mT
        x = a * x + (b * m + c * m @ m) @ x
    if transposed:
        x = x.mT
    return x


class Muon(torch.optim.Optimizer):
    """Muon for matrices; conv kernels (out, in, kh, kw) are treated as (out, in*kh*kw) matrices.

    `lr` is the step size in the reference's scale; weight decay is decoupled
    (as in AdamW). The update is scaled by sqrt(max(1, rows/cols)), as in the
    reference, so that tall and wide matrices take steps of similar size.
    """

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True,
                 weight_decay: float = 0.0, ns_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                shape = g.shape
                g2 = g.reshape(shape[0], -1)
                u = zeropower_via_newtonschulz5(g2, group["ns_steps"])
                u = u * max(1.0, g2.size(0) / g2.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u.reshape(shape).to(p.dtype), alpha=-group["lr"])
        return None
