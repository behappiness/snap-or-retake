"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    The pooling concatenates the mean over all positions ("how sharp is the
    page overall") with the maximum ("how strong is the strongest response
    anywhere"). The forward pass returns a logit; src/loss.py turns it into a
    prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


class GeM(nn.Module):
    """Generalised mean pooling: p = 1 is the average, large p approaches the maximum."""

    def __init__(self, p: float = 3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(1.0, 16.0)
        return f.float().clamp(min=1e-6).pow(p).mean((2, 3)).pow(1.0 / p)


class TimmRegressor(nn.Module):
    """A pretrained timm backbone on the grey page, a pooling, one logit.

    The backbone is created with `in_chans=1`: timm sums the first
    convolution's RGB kernels, so a grey page standardised with the grey
    ImageNet statistics gives the same features as three identical channels.
    The standardisation is stored in the model, as in SmallCNN.
    """

    def __init__(self, name: str, pretrained: bool = True, pool: str = "avg", dropout: float = 0.0,
                 prior: float = 0.5, grad_checkpointing: bool = False, drop_path: float = 0.0,
                 in_chans: int = 1, timm_kwargs: dict | None = None):
        super().__init__()
        import timm

        kw = {"drop_path_rate": drop_path} if drop_path else {}
        kw.update(timm_kwargs or {})                      # e.g. img_size for a ViT at another resolution
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="",
                                          in_chans=in_chans, **kw)
        if grad_checkpointing:
            self.backbone.set_grad_checkpointing(True)
        c = self.backbone.num_features
        self.pool_kind = pool
        self.gem = GeM() if pool == "gem" else None
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * c if pool == "avgmax" else c, 1)
        self.aux_head = None                              # set by set_aux(): training-only targets
        pc = self.backbone.pretrained_cfg
        mean, std = torch.tensor(pc.get("mean", (0.5,) * 3)), torch.tensor(pc.get("std", (0.25,) * 3))
        if in_chans == 1:                                 # grey: the average of the RGB statistics
            mean, std = mean.mean(0, keepdim=True), std.mean(0, keepdim=True)
        self.register_buffer("in_mean", mean.view(1, -1, 1, 1).clone())
        self.register_buffer("in_std", std.view(1, -1, 1, 1).clone())
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_features((x - self.in_mean) / self.in_std)

    def pool(self, f: torch.Tensor) -> torch.Tensor:
        if f.ndim == 3:                                   # ViT tokens (B, N, C): pool over the tokens
            if self.pool_kind == "avgmax":
                return torch.cat([f.mean(1), f.amax(1)], dim=1)
            return f.mean(1)
        if self.pool_kind == "avgmax":
            return torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        if self.pool_kind == "gem":
            return self.gem(f)
        return f.mean((2, 3))

    def embed(self, x) -> torch.Tensor:
        return self.drop(self.pool(self.features(x)).float())

    def forward(self, x, with_aux: bool = False):
        f = self.embed(x)
        out = self.head(f).squeeze(1)
        if with_aux:
            return out, self.aux_head(f)
        return out

    def set_aux(self, n: int) -> None:
        """A second linear head for n auxiliary training targets; prediction never uses it."""
        self.aux_head = nn.Linear(self.head.in_features, n)

    def backbone_parameters(self):
        return self.backbone.parameters()


class TiledRegressor(TimmRegressor):
    """One backbone for a global view of the page and for k native-resolution text tiles.

    The tiles' pooled features are combined by gated attention pooling
    (Ilse et al. 2018): each tile gets a weight from its own features, so the
    network can learn which tiles hold the text that decides the OCR result.
    The attended tile vector and the global vector are concatenated into the
    head. Input: a pair (global (B, 1, S, S), tiles (B, k, 1, T, T)).
    """

    def __init__(self, name: str, attn_dim: int = 128, **kw):
        super().__init__(name, **kw)
        c = self.backbone.num_features
        self.attn_v = nn.Linear(c, attn_dim)
        self.attn_u = nn.Linear(c, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.head = nn.Linear(2 * c, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        p = min(max(float(kw.get("prior", 0.5)), 1e-3), 1 - 1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def embed(self, x) -> torch.Tensor:
        g, tiles = x
        b, k = tiles.shape[:2]
        fg = self.pool(self.features(g)).float()
        ft = self.pool(self.features(tiles.flatten(0, 1))).float().view(b, k, -1)
        a = self.attn_w(torch.tanh(self.attn_v(ft)) * torch.sigmoid(self.attn_u(ft)))   # (B, k, 1)
        a = torch.softmax(a, dim=1)
        return self.drop(torch.cat([fg, (a * ft).sum(1)], dim=1))


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool | None = None) -> nn.Module:
    m = cfg["model"]
    name = m.get("name", "smallcnn")
    if cfg["data"].get("tiles"):
        return TiledRegressor(name, pretrained=m.get("pretrained", True) if pretrained is None else pretrained,
                              pool=m.get("pool", "avg"), dropout=m.get("dropout", 0.0), prior=prior,
                              grad_checkpointing=m.get("grad_checkpointing", False),
                              drop_path=m.get("drop_path", 0.0), timm_kwargs=m.get("timm_kwargs"))
    if name == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    return TimmRegressor(name, pretrained=m.get("pretrained", True) if pretrained is None else pretrained,
                         pool=m.get("pool", "avg"), dropout=m.get("dropout", 0.0), prior=prior,
                         grad_checkpointing=m.get("grad_checkpointing", False),
                         drop_path=m.get("drop_path", 0.0), in_chans=cfg["data"].get("channels", 1),
                         timm_kwargs=m.get("timm_kwargs"))


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)        # the weights come from the checkpoint
    sd = ck["state_dict"]
    if "aux_head.weight" in sd:
        model.set_aux(sd["aux_head.weight"].shape[0])
    for k in ("in_mean", "in_std"):                   # early checkpoints stored these as scalars
        if k in sd and sd[k].shape != getattr(model, k).shape:
            sd[k] = sd[k].reshape(getattr(model, k).shape)
    model.load_state_dict(sd)
    return model, cfg
