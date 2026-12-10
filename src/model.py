"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path

import torch
from torch import nn
from torchvision import models

# lab 6: the statistics the ImageNet networks were trained with, per RGB channel
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_norm(kind: str, channels: int) -> nn.Module:
    """BatchNorm, or GroupNorm (lab 4, extra E3): per image, so it does not care about the batch."""
    if kind == "group":
        return nn.GroupNorm(min(8, channels), channels)
    return nn.BatchNorm2d(channels)


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3, norm: str = "batch") -> nn.Sequential:
    """Convolution, norm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        make_norm(norm, c_out),
        nn.ReLU(inplace=True),
    )


class ResBlock(nn.Module):
    """Lab 4, TASK star: a pre-norm residual block that keeps the shape of its input.

    out = x + conv2(relu(norm2(conv1(relu(norm1(x))))))

    Normalisation and activation come before each convolution, so the identity
    path carries nothing but additions. The last convolution starts at zero,
    so the untrained block is the identity.
    """

    def __init__(self, channels: int, norm: str = "batch"):
        super().__init__()
        self.norm1, self.norm2 = make_norm(norm, channels), make_norm(norm, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.conv2.zero_init = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(torch.relu(self.norm1(x)))
        return x + self.conv2(torch.relu(self.norm2(h)))


def small_trunk(widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7, norm: str = "batch",
                block: str = "plain", in_chans: int = 1) -> nn.Sequential:
    """Lab 4's convolution stack: a strided stem, then one conv-pool (or residual) stage per further width."""
    if block == "res":
        # lab 4, extra E3 (resnet_small): the same layout with a residual block
        # in every stage; a strided conv_block halves the resolution instead
        # of the max pool, and a final norm + ReLU, since a pre-norm block
        # leaves its output unnormalised.
        layers = [conv_block(in_chans, widths[0], stride=stem_stride, kernel=stem_kernel, norm=norm),
                  ResBlock(widths[0], norm)]
        for c_in, c_out in pairwise(widths):
            layers += [conv_block(c_in, c_out, stride=2, norm=norm), ResBlock(c_out, norm)]
        layers += [make_norm(norm, widths[-1]), nn.ReLU(inplace=True)]
    else:
        layers = [conv_block(in_chans, widths[0], stride=stem_stride, kernel=stem_kernel, norm=norm)]
        for c_in, c_out in pairwise(widths):
            layers += [conv_block(c_in, c_out, norm=norm), nn.MaxPool2d(2)]
    return nn.Sequential(*layers)


def he_init(module: nn.Module) -> None:
    """He initialisation for a ReLU stack (lecture 4); a residual branch's last conv starts at zero."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            if getattr(m, "zero_init", False):
                nn.init.zeros_(m.weight)
            else:
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")


class ScratchCNN(nn.Module):
    """SmallCNN's trunk behind timm's backbone interface (`model.source: scratch`), trained from scratch.

    The weak, fast proxy for trick screening (TRICKS.md): inside
    TimmRegressor every trick switch works on it unchanged.
    """

    def __init__(self, in_chans: int = 1, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 norm: str = "batch", block: str = "plain"):
        super().__init__()
        self.trunk = small_trunk(widths, stem_stride, stem_kernel, norm, block, in_chans)
        he_init(self)
        self.num_features = widths[-1]
        self.pretrained_cfg = {"mean": (0.5,) * 3, "std": (0.25,) * 3}   # train.py measures the real ones

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)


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
                 dropout: float = 0.0, prior: float = 0.5, norm: str = "batch", block: str = "plain"):
        super().__init__()
        self.features = small_trunk(widths, stem_stride, stem_kernel, norm, block)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        he_init(self)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


def _submodule_parent(root: nn.Module, name: str):
    parts = name.split(".")
    parent = root
    for q in parts[:-1]:
        parent = getattr(parent, q)
    return parent, parts[-1]


def expand_input(backbone: nn.Module, extra: int) -> None:
    """T12: give the first convolution `extra` more input channels whose weights start at zero.

    The pretrained network then starts out exactly as it was on the grey
    channel, and learns how much to use the text map or the page mask.
    """
    if extra <= 0:
        return
    name = getattr(backbone, "pretrained_cfg", {}).get("first_conv")
    if isinstance(name, (list, tuple)):
        name = name[0]
    try:
        conv = backbone.get_submodule(name) if name else None
    except AttributeError:
        conv = None
    if not isinstance(conv, nn.Conv2d):
        conv = next(m for m in backbone.modules() if isinstance(m, nn.Conv2d))
        name = next(n for n, m in backbone.named_modules() if m is conv)
    new = nn.Conv2d(conv.in_channels + extra, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, conv.dilation, conv.groups, conv.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :conv.in_channels] = conv.weight
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    parent, leaf = _submodule_parent(backbone, name)
    setattr(parent, leaf, new)


class TimmRegressor(nn.Module):
    """A pretrained timm backbone on the grey page, a pooling, one logit (or one per bin, T31).

    The backbone is created with `in_chans=1`: timm sums the first
    convolution's RGB kernels, so a grey page standardised with the grey
    ImageNet statistics gives the same features as three identical channels.
    The standardisation is stored in the model, as in SmallCNN.

    Optional parts, all off by default (configs/defaults.yaml):
      extra_chans  T12 further input channels (text map, page mask), zero-initialised
      n_side       T14 standardised per-photo numbers concatenated before the head
      n_views      T15 several views; `streams` shared (one backbone) or separate
      pool         avg | avgmax | gem, or T39 attn / textattn (src/heads.py)
      pool_tokens  ViT: pool all tokens (legacy) or the patch tokens only (no CLS, no registers)
      layers       T40 earlier stages/blocks pooled as well (forward_intermediates)
      head         T31 sigmoid (one logit) or bins (a softmax over bins)
      target       T32 the transform the network's output lives in (decode inverts it)
      finetune     T41 full, lora or last_n (src/finetune.py)
    """

    def __init__(self, name: str, pretrained: bool = True, pool: str = "avg", dropout: float = 0.0,
                 prior: float = 0.5, grad_checkpointing: bool = False, drop_path: float = 0.0,
                 in_chans: int = 1, timm_kwargs: dict | None = None, extra_chans: int = 0, n_side: int = 0,
                 n_views: int = 1, streams: str = "shared", head: dict | None = None,
                 target: dict | None = None, layers=None, finetune: dict | None = None, source: str = "timm",
                 pool_tokens: str = "all"):
        super().__init__()
        from src.heads import Decoder, make_pool
        if streams not in ("shared", "separate"):
            raise ValueError(f"model.streams must be shared or separate, got {streams!r}")
        n_bb = n_views if (streams == "separate" and n_views > 1) else 1
        self.backbones = nn.ModuleList([
            make_backbone(name, pretrained, in_chans, drop_path, timm_kwargs, grad_checkpointing, source)
            for _ in range(n_bb)])
        for bb in self.backbones:
            expand_input(bb, extra_chans)
        c = self.backbones[0].num_features
        self.layers = list(layers) if layers else []
        self.pool_kind = pool
        self.n_views, self.n_side = n_views, n_side
        layer_pool = "avg" if pool == "gem" else pool     # earlier layers: the same pooling, GeM as average
        self.pools = nn.ModuleList([make_pool(pool, c, pool_tokens)]
                                   + [make_pool(layer_pool, ch, pool_tokens) for ch in self.layer_channels()])
        per_view = sum(pl.out_dim for pl in self.pools)
        self.drop = nn.Dropout(dropout)
        self.decoder = Decoder(head or {}, target or {})
        self.head = nn.Linear(n_views * per_view + n_side, self.decoder.n_out)
        self.aux_head = None                              # set by set_aux(): training-only targets
        pc = self.backbones[0].pretrained_cfg
        mean, std = torch.tensor(pc.get("mean", (0.5,) * 3)), torch.tensor(pc.get("std", (0.25,) * 3))
        if in_chans == 1:                                 # grey: the average of the RGB statistics
            mean, std = mean.mean(0, keepdim=True), std.mean(0, keepdim=True)
        if extra_chans:                                   # text map / mask: roughly centred, unit-ish scale
            mean = torch.cat([mean, torch.full((extra_chans,), 0.5)])
            std = torch.cat([std, torch.full((extra_chans,), 0.5)])
        self.register_buffer("in_mean", mean.view(1, -1, 1, 1).clone())
        self.register_buffer("in_std", std.view(1, -1, 1, 1).clone())
        self.decoder.init_head(self.head, prior)
        if finetune and finetune.get("mode", "full") != "full":
            from src.finetune import apply_finetune
            for bb in self.backbones:
                apply_finetune(bb, finetune)

    # the first backbone under its old name: checkpoints and optim.py use model.backbone
    @property
    def backbone(self) -> nn.Module:
        return self.backbones[0]

    def layer_channels(self) -> list[int]:
        if not self.layers:
            return []
        bb = self.backbones[0]
        info = getattr(bb, "feature_info", None)
        chans = [f["num_chs"] for f in info] if info else [bb.num_features] * 64
        return [chans[i] for i in self.layers]

    def features(self, x: torch.Tensor, k: int = 0):
        """The last feature map (ViT: tokens), and with `layers` also the requested earlier ones (NCHW)."""
        bb = self.backbones[k]
        z = (x - self.in_mean) / self.in_std
        if not self.layers:
            return bb.forward_features(z), []
        n = len(getattr(bb, "feature_info", [])) or len(getattr(bb, "blocks", []))
        idx = sorted({i % n for i in self.layers})
        final, inter = bb.forward_intermediates(z, indices=idx, norm=False, output_fmt="NCHW")
        by = dict(zip(idx, inter, strict=True))
        return final, [by[i % n] for i in self.layers]

    def pool(self, f: torch.Tensor) -> torch.Tensor:
        """Legacy pooling of the last features (used by TiledRegressor)."""
        return self.pools[0](f, None, self.backbones[0])

    def embed_view(self, x: torch.Tensor, k: int = 0) -> torch.Tensor:
        final, inter = self.features(x, k)
        bb = self.backbones[k]
        parts = [self.pools[0](final, x, bb)] + [pl(f, x, bb) for pl, f in zip(self.pools[1:], inter, strict=True)]
        return torch.cat([p.float() for p in parts], dim=1)

    def embed(self, x) -> torch.Tensor:
        side = None
        if isinstance(x, dict):
            side = x.get("side")
            views = x["views"] if "views" in x else [x["image"]]
        else:
            views = [x]
        if len(views) != self.n_views:
            raise ValueError(f"the model was built for {self.n_views} view(s), got {len(views)}")
        parts = [self.embed_view(v, k if len(self.backbones) > 1 else 0) for k, v in enumerate(views)]
        if self.n_side:
            parts.append(side.float())
        return self.drop(torch.cat(parts, dim=1))

    def forward(self, x, with_aux: bool = False):
        f = self.embed(x)
        out = self.head(f)
        out = out.squeeze(1) if out.shape[1] == 1 else out
        if with_aux:
            return out, self.aux_head(f)
        return out

    def decode(self, out: torch.Tensor) -> torch.Tensor:
        """The network's output as usability in [0, 1] (head and target transform inverted)."""
        return self.decoder.decode(out)

    def set_aux(self, n: int) -> None:
        """A second linear head for n auxiliary training targets; prediction never uses it."""
        self.aux_head = nn.Linear(self.head.in_features, n)

    def backbone_parameters(self):
        return [p for bb in self.backbones for p in bb.parameters()]


def make_backbone(name: str, pretrained: bool, in_chans: int, drop_path: float, timm_kwargs: dict | None,
                  grad_checkpointing: bool, source: str = "timm") -> nn.Module:
    """A feature extractor without a classifier: timm by default, T36 Hugging Face with source: hf."""
    if source == "hf":
        from src.hf_backbone import HFBackbone
        return HFBackbone(name, pretrained=pretrained, in_chans=in_chans, drop_path=drop_path,
                          grad_checkpointing=grad_checkpointing)
    if source == "scratch":                           # the SmallCNN trunk; timm_kwargs are its widths etc.
        return ScratchCNN(in_chans, **(timm_kwargs or {}))
    if source != "timm":
        raise ValueError(f"model.source must be timm, hf or scratch, got {source!r}")
    import timm
    kw = {"drop_path_rate": drop_path} if drop_path else {}
    kw.update(timm_kwargs or {})                      # e.g. img_size for a ViT at another resolution
    bb = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="", in_chans=in_chans, **kw)
    if grad_checkpointing:
        bb.set_grad_checkpointing(True)
    return bb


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
        d = self.pools[0].out_dim                      # a tile's pooled width (avgmax: twice the features)
        self.attn_v = nn.Linear(d, attn_dim)
        self.attn_u = nn.Linear(d, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.head = nn.Linear(2 * d, self.decoder.n_out)
        self.decoder.init_head(self.head, kw.get("prior", 0.5))

    def embed(self, x) -> torch.Tensor:
        g, tiles = x
        b, k = tiles.shape[:2]
        fg = self.pool(self.features(g)[0]).float()
        ft = self.pool(self.features(tiles.flatten(0, 1))[0]).float().view(b, k, -1)
        a = self.attn_w(torch.tanh(self.attn_v(ft)) * torch.sigmoid(self.attn_u(ft)))   # (B, k, 1)
        a = torch.softmax(a, dim=1)
        return self.drop(torch.cat([fg, (a * ft).sum(1)], dim=1))


class MLP(nn.Module):
    """Lab 3's first network: the raw grey pixels of a small letterboxed photograph, flattened.

    One Linear + ReLU + Dropout block per hidden width, then one logit; the
    head starts at the training mean as in SmallCNN. It sees every pixel
    position as a separate input, so a detector it learns in one place is
    useless in another: the measured reason for convolution (lab 4).
    """

    def __init__(self, image_size: int = 64, hidden=(256, 64), dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers, d = [nn.Flatten()], image_size * image_size
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(d, 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features((x - self.in_mean) / self.in_std)).squeeze(1)


def split_backbone(arch: str, pretrained: bool) -> tuple[nn.Module, nn.Module, int]:
    """A torchvision ImageNet network cut in two: the trunk, the last stage, and that stage's width."""
    net = getattr(models, arch)(weights="DEFAULT" if pretrained else None)   # None: random weights
    if arch.startswith("resnet"):
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                              net.layer1, net.layer2, net.layer3)
        return trunk, net.layer4, net.fc.in_features
    if arch.startswith(("efficientnet", "convnext")):            # lab 6, extra E3
        return net.features[:6], net.features[6:], net.classifier[-1].in_features
    raise ValueError(f"unknown backbone {arch!r}")


class PretrainedCNN(nn.Module):
    """An ImageNet network with its classifier replaced by lab 4's head: one logit."""

    def __init__(self, arch: str = "resnet18", pretrained: bool = True, freeze: str = "none",
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        self.trunk, self.tail, width = split_backbone(arch, pretrained)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width, 1)                     # [mean | max] of `width` channels in, one logit out
        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        # the head starts as SmallCNN's does: the untrained network predicts the training mean
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

        # TASK 2a: the parts that do not learn
        self.frozen = {"none": [], "trunk": [self.trunk],
                       "backbone": [self.trunk, self.tail]}[freeze]
        for part in self.frozen:
            part.requires_grad_(False)                          # no gradient: the optimiser never changes it

    def backbone_parameters(self):
        """The pretrained part (trunk and tail): src/optim.param_groups_lr gives it lr x backbone_lr."""
        return [p for part in (self.trunk, self.tail) for p in part.parameters()]

    def train(self, mode: bool = True) -> PretrainedCNN:
        super().train(mode)
        for part in self.frozen:          # frozen BatchNorm keeps ImageNet's statistics
            part.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 1, H, W) grey photographs in [0, 1], as Photos returns them
        x = (x.expand(-1, 3, -1, -1) - self.rgb_mean) / self.rgb_std   # three channels, standardised like ImageNet
        f = self.tail(self.trunk(x))
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)          # mean and max over the positions
        return self.head(self.drop(f)).squeeze(1)


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool | None = None) -> nn.Module:
    m, d = cfg["model"], cfg["data"]
    name = m.get("name", "smallcnn")
    pre = m.get("pretrained", True) if pretrained is None else pretrained
    common = {"pretrained": pre, "pool": m.get("pool", "avg"), "dropout": m.get("dropout", 0.0), "prior": prior,
              "grad_checkpointing": m.get("grad_checkpointing", False), "drop_path": m.get("drop_path", 0.0),
              "timm_kwargs": m.get("timm_kwargs"), "head": m.get("head"),
              "target": cfg.get("train", {}).get("target"), "source": m.get("source", "timm"),
              "pool_tokens": m.get("pool_tokens", "all")}
    if d.get("tiles"):
        return TiledRegressor(name, **common)
    if m.get("source") == "scratch":                # T-proxy: SmallCNN's trunk inside TimmRegressor
        common["timm_kwargs"] = {k: m[k] for k in ("widths", "stem_stride", "stem_kernel", "norm", "block")
                                 if m.get(k) is not None}
    elif name == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior,
                        norm=m.get("norm", "batch"), block=m.get("block", "plain"))
    if name == "mlp":                               # lab 3
        return MLP(d["image_size"], m.get("hidden", (256, 64)), m.get("dropout", 0.0), prior)
    if "." not in name and hasattr(models, name) and m.get("source", "timm") == "timm":   # lab 6: torchvision
        return PretrainedCNN(name, pretrained=pre, freeze=m.get("freeze", "none"), dropout=m.get("dropout", 0.0),
                             prior=prior)
    views = d.get("views") or []
    n_side = 0
    if d.get("side_features"):                      # T14: as many as the dataset will deliver
        from src.data import SideFeatures
        n_side = SideFeatures({**d["side_features"], "raw": d.get("raw", "data/raw")}).n
    return TimmRegressor(name, in_chans=d.get("channels", 1), extra_chans=len(d.get("extra_channels") or []),
                         n_side=n_side, n_views=max(1, len(views)),
                         streams=m.get("streams", "shared"), layers=m.get("layers"),
                         finetune=m.get("finetune"), **common)


def legacy_keys(sd: dict) -> dict:
    """State dicts saved before the multi-backbone model: backbone.* -> backbones.0.*, gem.p -> pools.0.gem.p."""
    out = {}
    for k, v in sd.items():
        if k.startswith("backbone."):
            k = "backbones.0." + k[len("backbone."):]
        elif k == "gem.p":
            k = "pools.0.gem.p"
        out[k] = v
    return out


def load_backbone(model: nn.Module, path: str | Path) -> None:
    """T56 (model.init_backbone): every backbone starts from the state dict src/pretrain.py saved.

    Strict: the pretrained backbone must be the same architecture, so a wrong file fails here."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for bb in model.backbones:
        bb.load_state_dict(sd)


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)        # the weights come from the checkpoint
    sd = legacy_keys(ck["state_dict"]) if isinstance(model, TimmRegressor) else ck["state_dict"]
    if "aux_head.weight" in sd:
        model.set_aux(sd["aux_head.weight"].shape[0])
    for k in ("in_mean", "in_std"):                   # early checkpoints stored these as scalars
        if k in sd and sd[k].shape != getattr(model, k).shape:
            sd[k] = sd[k].reshape(getattr(model, k).shape)
    model.load_state_dict(sd)
    return model, cfg
