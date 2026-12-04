"""T41 how much of a pretrained backbone is trained (`model.finetune`).

  mode: full     every weight (the default)
  mode: lora     the backbone frozen; each targeted Linear gains a trainable
                 low-rank update W + (alpha / rank) * B A (Hu et al. 2022), B
                 zero-initialised so training starts from the pretrained network.
                 Norm layers stay trainable (cheap, and they carry the domain shift).
  mode: last_n   the backbone frozen except its last `last_n` blocks (ViT) or
                 stages (CNN) and its final norm

    finetune: {mode: lora, rank: 8, alpha: 16, targets: [qkv, proj]}   # default: every attention and MLP Linear

No peft: a dozen lines do it and keep the state_dict plain (`<name>.base.weight`,
`<name>.lora_a`, `<name>.lora_b`).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

DEFAULT_TARGETS = ("qkv", "proj", "fc1", "fc2",                       # timm ViT/ConvNeXt
                   "q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value")   # Hugging Face


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.t().to(x.dtype) @ self.lora_b.t().to(x.dtype)) * self.scale


def _is_norm(m: nn.Module) -> bool:
    return isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)) or "Norm" in type(m).__name__


def apply_finetune(bb: nn.Module, c: dict) -> None:
    unknown = set(c) - {"mode", "rank", "alpha", "last_n", "targets", "train_norms"}
    if unknown:
        raise ValueError(f"model.finetune: unknown keys {sorted(unknown)}")
    mode = c.get("mode", "full")
    if mode == "full":
        return
    for p in bb.parameters():
        p.requires_grad_(False)
    if mode == "lora":
        rank, alpha = int(c.get("rank", 8)), float(c.get("alpha", 16))
        targets = tuple(c.get("targets") or DEFAULT_TARGETS)
        hits = 0
        for parent in list(bb.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear) and name in targets:
                    setattr(parent, name, LoRALinear(child, rank, alpha))
                    hits += 1
        if not hits:
            raise ValueError(f"model.finetune lora: no Linear named {targets} in the backbone")
        if c.get("train_norms", True):
            for m in bb.modules():
                if _is_norm(m):
                    for p in m.parameters(recurse=False):
                        p.requires_grad_(True)
        return
    if mode == "last_n":
        n = int(c.get("last_n", 0))
        seq = getattr(bb, "blocks", None) or getattr(bb, "stages", None)
        if seq is None or n <= 0:
            raise ValueError("model.finetune last_n needs last_n > 0 and a backbone with blocks or stages")
        for m in list(seq)[-n:]:
            for p in m.parameters():
                p.requires_grad_(True)
        for name in ("norm", "fc_norm", "norm_pre", "head_hidden"):
            m = getattr(bb, name, None)
            if isinstance(m, nn.Module):
                for p in m.parameters():
                    p.requires_grad_(True)
        return
    raise ValueError(f"model.finetune.mode must be full, lora or last_n, got {mode!r}")
