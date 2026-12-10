"""Poolings and output heads of TimmRegressor: how a feature map becomes one usability.

Poolings (`model.pool`), each `forward(features, image, backbone) -> (B, out_dim)`:
  avg, avgmax, gem   as before (on ViT tokens: over every token, prefix tokens included)
  attn               T39 gated attention over the positions (Ilse et al. 2018): the network
                     learns which parts of the page decide the score
  textattn           T39 the same, with the attention logits raised by log(text density)
                     at each position (src/textmap.py), so blank margins count little: the
                     README's "where the damage falls relative to the text"

Decoder (`model.head`, `train.target`): what the network's output means.
  sigmoid  one logit, prediction sigmoid(logit) (the default)
  bins     T31 n_bins logits, a softmax over bin centres in [0, 1], prediction the
           expectation; trained with a cross-entropy against a Gaussian around the
           label plus the squared error of the expectation
  and T32 the target transform: the head works in f(usability), decode applies f^-1.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.loss import TargetTransform, loss_fn

# ------------------------------------------------------------------ pooling

def spatial(f: torch.Tensor, x: torch.Tensor | None, bb: nn.Module) -> torch.Tensor:
    """Features as a (B, C, h, w) map: CNN maps as they are, ViT tokens without the prefix tokens."""
    if f.ndim == 4:
        return f
    n_prefix = getattr(bb, "num_prefix_tokens", 0)
    tok = f[:, n_prefix:]
    if x is not None and hasattr(bb, "patch_embed"):
        ps = bb.patch_embed.patch_size
        h, w = x.shape[-2] // ps[0], x.shape[-1] // ps[1]
    else:
        h = w = math.isqrt(tok.shape[1])
    return tok.transpose(1, 2).reshape(f.shape[0], f.shape[2], h, w)


class GeM(nn.Module):
    """Generalised mean pooling: p = 1 is the average, large p approaches the maximum."""

    def __init__(self, p: float = 3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(1.0, 16.0)
        return f.float().clamp(min=1e-6).pow(p).mean((2, 3)).pow(1.0 / p)


class Pool(nn.Module):
    def __init__(self, kind: str, c: int, attn_dim: int = 128, tokens: str = "all"):
        super().__init__()
        if kind not in ("avg", "avgmax", "gem", "attn", "textattn"):
            raise ValueError(f"model.pool must be avg, avgmax, gem, attn or textattn, got {kind!r}")
        if tokens not in ("all", "patch"):
            raise ValueError(f"model.pool_tokens must be all or patch, got {tokens!r}")
        self.kind, self.tokens = kind, tokens
        self.out_dim = 2 * c if kind == "avgmax" else c
        if kind == "gem":
            self.gem = GeM()
        if kind in ("attn", "textattn"):
            self.v, self.u, self.w = nn.Linear(c, attn_dim), nn.Linear(c, attn_dim), nn.Linear(attn_dim, 1)
            nn.init.zeros_(self.w.weight)                # starts as the plain (text-weighted) average
            nn.init.zeros_(self.w.bias)

    def forward(self, f: torch.Tensor, x: torch.Tensor | None, bb: nn.Module) -> torch.Tensor:
        if self.kind in ("attn", "textattn"):
            m = spatial(f, x, bb).float()
            h, w = m.shape[-2:]
            t = m.flatten(2).transpose(1, 2)                                  # (B, hw, C)
            logit = self.w(torch.tanh(self.v(t)) * torch.sigmoid(self.u(t))).squeeze(-1)
            if self.kind == "textattn" and x is not None:
                from src.textmap import text_strength_torch
                dens = F.adaptive_avg_pool2d(text_strength_torch(x[:, :1].float()), (h, w)).flatten(1)
                logit = logit + torch.log(dens / dens.amax(1, keepdim=True).clamp(min=1e-6) + 1e-3)
            a = torch.softmax(logit, dim=1)
            return (a.unsqueeze(-1) * t).sum(1)
        if f.ndim == 3:                                   # ViT tokens: over the tokens (legacy behaviour)
            if self.tokens == "patch":                    # without CLS and registers: 21-30% of the channels'
                f = f[:, getattr(bb, "num_prefix_tokens", 0):]    # maxima came from them (10 Dec head check)
            if self.kind == "avgmax":
                return torch.cat([f.mean(1), f.amax(1)], dim=1)
            return f.mean(1)
        if self.kind == "avgmax":
            return torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        if self.kind == "gem":
            return self.gem(f)
        return f.mean((2, 3))


def make_pool(kind: str, c: int, tokens: str = "all") -> Pool:
    return Pool(kind, c, tokens=tokens)


# ------------------------------------------------------------------ output

class Decoder(nn.Module):
    """The head's meaning: how many outputs, how they become usability, and their loss."""

    def __init__(self, head: dict, target: dict):
        super().__init__()
        unknown = set(head) - {"kind", "n_bins", "sigma"}
        if unknown:
            raise ValueError(f"model.head: unknown keys {sorted(unknown)}")
        self.kind = head.get("kind", "sigmoid")
        if self.kind not in ("sigmoid", "bins"):
            raise ValueError(f"model.head.kind must be sigmoid or bins, got {self.kind!r}")
        self.n_out = int(head.get("n_bins", 10)) if self.kind == "bins" else 1
        self.sigma = float(head.get("sigma", 0.05))
        self.transform = TargetTransform(target.get("transform", "none"), target.get("k", 20.0))
        self.register_buffer("centres", torch.linspace(0, 1, max(self.n_out, 2)), persistent=False)

    def init_head(self, head: nn.Linear, prior: float) -> None:
        """Tiny weights; the bias so that the untrained network predicts the training mean."""
        nn.init.normal_(head.weight, std=1e-3)
        p = float(self.transform(torch.tensor(min(max(float(prior), 1e-3), 1 - 1e-3))))
        p = min(max(p, 1e-3), 1 - 1e-3)
        if self.kind == "sigmoid":
            nn.init.constant_(head.bias, math.log(p / (1 - p)))
        else:
            with torch.no_grad():
                head.bias.copy_(-((self.centres - p) ** 2) / (2 * 0.15 ** 2))

    def value(self, out: torch.Tensor) -> torch.Tensor:
        """The head's prediction in the transformed space, in [0, 1]."""
        if self.kind == "bins":
            return (torch.softmax(out.float(), dim=-1) * self.centres).sum(-1)   # not @: autocast would make it bf16
        return torch.sigmoid(out.float())

    def decode(self, out: torch.Tensor) -> torch.Tensor:
        return self.transform.inverse(self.value(out)).clamp(0, 1)

    def loss(self, out: torch.Tensor, y: torch.Tensor, kind: str = "mse") -> torch.Tensor:
        yt = self.transform(y.float())
        if self.kind == "bins":
            q = torch.exp(-((self.centres[None] - yt[:, None]) ** 2) / (2 * self.sigma ** 2))
            q = q / q.sum(1, keepdim=True)
            ce = -(q * torch.log_softmax(out.float(), dim=-1)).sum(1).mean()
            return ce + F.mse_loss(self.value(out), yt)
        return loss_fn(out, yt, kind)
