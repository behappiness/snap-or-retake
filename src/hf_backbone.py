"""T36 a Hugging Face backbone behind timm's interface (`model.source: hf`).

Only weights whose licence allows commercial use (see TRICKS.md, T36):
  nvidia/C-RADIOv3-B / -L / -H, C-RADIOv2-*   NVIDIA Open Model License (custom code)
  (DINOv3 is in timm: vit_*_dinov3.lvd1689m, convnext_*.dinov3_lvd1689m; DINOv3 License)
Not: RADIO / E-RADIO without the C- (non-commercial), DiT (no licence stated).

What TimmRegressor needs from a backbone: forward_features(x) -> tokens
(B, N, C) with `num_prefix_tokens` in front, `patch_embed.patch_size`,
`num_features`, `pretrained_cfg` (mean/std), optionally `feature_info` and
forward_intermediates for T40. Grey input is repeated to three channels.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Patch:
    def __init__(self, p: int):
        self.patch_size = (p, p)


class HFBackbone(nn.Module):
    def __init__(self, name: str, pretrained: bool = True, in_chans: int = 1, drop_path: float = 0.0,
                 grad_checkpointing: bool = False):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        if not pretrained:
            raise ValueError("model.source hf: only pretrained weights are supported")
        self.radio = "RADIO" in name.upper()
        if self.radio and not name.split("/")[-1].upper().startswith("C-RADIO"):
            raise ValueError(f"{name}: only the commercially licensed C-RADIO models are allowed")
        self.in_chans = in_chans
        if self.radio:
            self.model = AutoModel.from_pretrained(name, trust_remote_code=True)
            p = int(getattr(self.model, "patch_size", 16))
            self.num_prefix_tokens = 0                     # RADIO returns the spatial tokens alone
            self.num_features = int(self.model.embed_dim) if hasattr(self.model, "embed_dim") else \
                int(self.model.model.embed_dim)
            mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)  # RADIO normalises [0, 1] input itself
            n_layers = len(self.model.model.blocks)
        else:
            cfg = AutoConfig.from_pretrained(name)
            if drop_path and hasattr(cfg, "drop_path_rate"):
                cfg.drop_path_rate = drop_path
            self.model = AutoModel.from_pretrained(name, config=cfg)
            p = int(getattr(cfg, "patch_size", 16))
            self.num_prefix_tokens = 1 + int(getattr(cfg, "num_register_tokens", 0) or 0)
            self.num_features = int(cfg.hidden_size)
            try:
                from transformers import AutoImageProcessor
                ip = AutoImageProcessor.from_pretrained(name)
                mean, std = tuple(ip.image_mean), tuple(ip.image_std)
            except Exception:                                 # noqa: BLE001
                mean, std = (0.5,) * 3, (0.5,) * 3
            n_layers = int(cfg.num_hidden_layers)
            if grad_checkpointing:
                self.model.gradient_checkpointing_enable()
        self.patch_embed = _Patch(p)
        self.pretrained_cfg = {"mean": mean, "std": std}
        self.feature_info = [{"num_chs": self.num_features}] * n_layers

    def _rgb(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 1:
            raise ValueError("model.source hf: extra input channels (T12) are not supported")
        return x.expand(-1, 3, -1, -1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._rgb(x)
        if self.radio:
            return self.model(x).features
        return self.model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state

    def forward_intermediates(self, x, indices, norm: bool = False, output_fmt: str = "NCHW"):
        """The final tokens and the hidden states of `indices` (0 = first block) as NCHW maps."""
        if self.radio:
            raise ValueError("model.layers (T40) is not supported for RADIO backbones")
        h, w = x.shape[-2] // self.patch_embed.patch_size[0], x.shape[-1] // self.patch_embed.patch_size[1]
        out = self.model(pixel_values=self._rgb(x), interpolate_pos_encoding=True, output_hidden_states=True)
        hs = out.hidden_states[1:]                              # [0] is the embedding
        maps = [t[:, self.num_prefix_tokens:].transpose(1, 2).reshape(t.shape[0], -1, h, w) for t in
                (hs[i] for i in indices)]
        return out.last_hidden_state, maps
