"""T56: continued self-supervised pretraining of the backbone on the train and test photographs (no labels).

    python -m src.pretrain --config configs/pretrain/p1_cnx.yaml --out models/pretrain/p1_cnx

Masked feature prediction with a slowly following teacher (data2vec, Baevski et al. 2022): the student sees a
photograph with random cells of its last feature map greyed out in the input, and predicts at those cells the
teacher's features of the whole photograph. Student and teacher see the same image, so no invariance is
learned: contrastive objectives (SimCLR, DINO) make the features blind to their augmentations, and blur, noise
and lighting are what the label measures. The photographs, views and augmentation are the fine-tuning config's;
the teacher starts as the pretrained backbone and follows the student by an EMA (`pretrain.momentum`), so the
targets stay near DINOv3's features while they adapt to these photographs. Test pixels may be used for
self-supervision (CLAUDE.md); no label is read.

Writes <out>/backbone.pt (for model.init_backbone), <out>/log.csv and <out>/config.yaml.
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.config import autocast, device, load_config, save_config, seed_everything
from src.data import cache_path, make_dataset, test_table, train_table, worker_init
from src.evaluate import to_device
from src.heads import spatial
from src.model import build_model
from src.optim import lr_at, param_groups


def block_mask(n: int, cells: tuple[int, int], ratio: float, block: int, device) -> torch.Tensor:
    """(n, h, w) bool: random block x block squares of cells, added until at least `ratio` of the cells are covered.

    data2vec (after BEiT) masks contiguous blocks: a lone masked cell is filled in from its visible neighbours,
    so the task teaches little about the photograph as a whole (10 Dec)."""
    h, w = cells
    m = torch.zeros(n, h, w, dtype=torch.bool)
    for b in range(n):
        while m[b].float().mean() < ratio:
            i = int(torch.randint(0, max(h - block, 0) + 1, ()))
            j = int(torch.randint(0, max(w - block, 0) + 1, ()))
            m[b, i:i + block, j:j + block] = True
    return m.to(device)


def mask_cells(x: torch.Tensor, cells: tuple[int, int], ratio: float, fill: torch.Tensor, block: int = 1):
    """(x with random cells of an h x w grid set to `fill`, the (B, h, w) bool mask of those cells).

    block 1: every cell masked on its own with probability `ratio`; block > 1: block_mask's squares."""
    if block == 1:
        m = torch.rand(x.shape[0], *cells, device=x.device) < ratio
    else:
        m = block_mask(x.shape[0], cells, ratio, block, x.device)
    up = F.interpolate(m[:, None].float(), size=x.shape[-2:], mode="nearest").bool()
    return torch.where(up, fill.to(x.dtype), x), m


@contextmanager
def masked_dense(bb: nn.Module, visible: torch.Tensor):
    """Masked dense convolution (ConvNeXt V2's FCMAE, simulated as in its supplement; 10 Dec): while active, the stem's and
    every ConvNeXt block's output is multiplied by the visible cells (B, h, w) at its own resolution, so a masked region
    stays empty instead of leaking into its neighbours through the 7x7 depthwise kernels (grey squares do). The last block
    is left unmasked: FCMAE's decoder block fills the masked cells from their neighbours, and the predictor here is one
    cell wide, so that block plays the decoder's part."""
    if not hasattr(bb, "stages") or not hasattr(bb, "stem"):
        raise ValueError("pretrain.sparse: a ConvNeXt backbone (stem + stages) only")

    def hook(_module, _inputs, out):
        v = F.interpolate(visible[:, None].float(), size=out.shape[-2:], mode="nearest").to(out.dtype)
        return out * v

    blocks = [b for st in bb.stages for b in st.blocks]
    handles = [m.register_forward_hook(hook) for m in [bb.stem, *blocks[:-1]]]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def masked_loss(student: nn.Module, teacher: nn.Module, predictor: nn.Module, x: torch.Tensor,
                ratio: float, block: int = 1, sparse: bool = False,
                backward: Callable[[torch.Tensor], None] | None = None, amp=nullcontext) -> torch.Tensor:
    """MSE between the predicted and the teacher's (layer-normalised) features at the masked cells of one view.

    sparse (masked_dense): `backward` is called on the loss while the mask is still applied, and the loss comes back
    detached: gradient checkpointing (model.grad_checkpointing) runs the student's forward again during backward, and
    that run must see the same mask. `amp` is the autocast context of the forward (the backward runs outside it)."""
    bb = student.backbones[0]
    with amp():
        with torch.no_grad():
            target = spatial(teacher.features(x)[0], x, teacher.backbones[0]).float()
        xm, m = mask_cells(x, target.shape[-2:], ratio, student.in_mean, block)
    with masked_dense(bb, ~m) if sparse else nullcontext():
        with amp():
            pred = predictor(spatial(student.features(xm)[0], xm, bb)).float()
            target = F.layer_norm(target.permute(0, 2, 3, 1), target.shape[1:2])
            pred = pred.permute(0, 2, 3, 1)
            loss = F.mse_loss(pred[m], target[m]) if m.any() else pred.sum() * 0.0
        if backward is not None:
            backward(loss)
            loss = loss.detach()
    return loss


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, momentum: float) -> None:
    for pt, ps in zip(teacher.parameters(), student.parameters(), strict=True):
        pt.lerp_(ps, 1.0 - momentum)


def photographs(cfg: dict) -> list[Path]:
    """The first view's cache paths of every photograph of the configured splits (no labels)."""
    tables = {"train": train_table, "test": test_table}
    splits = cfg["pretrain"]["splits"]
    if not splits or set(splits) - set(tables):
        raise ValueError(f"pretrain.splits must be a non-empty subset of train, test, got {splits!r}")
    return [cache_path(cfg, s, i) for s in splits for i in tables[s](cfg)["image_id"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    p, t = cfg["pretrain"], cfg["train"]
    if t["amp"] not in (True, False, "fp16"):
        raise ValueError(f"train.amp must be true, false or fp16, got {t['amp']!r}")
    if not 0.0 < p["mask_ratio"] < 1.0 or not 0.0 <= p["momentum"] <= 1.0:
        raise ValueError("pretrain.mask_ratio must be in (0, 1) and momentum in [0, 1]")
    if not isinstance(p["mask_block"], int) or p["mask_block"] < 1:
        raise ValueError(f"pretrain.mask_block must be an integer >= 1, got {p['mask_block']!r}")
    if not isinstance(p["sparse"], bool) or not isinstance(p["keep_epochs"], bool):
        raise TypeError("pretrain.sparse and pretrain.keep_epochs must be true or false")
    if cfg["model"].get("streams", "shared") != "shared":
        raise ValueError("pretrain: one shared backbone (model.streams: shared)")
    seed_everything(cfg["seed"])
    a.out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, a.out / "config.yaml")
    dev = device()

    paths = photographs(cfg)
    ds = make_dataset(cfg, paths, np.full(len(paths), 0.5, np.float32), augment=True)
    dl = DataLoader(ds, batch_size=int(p["batch_size"]), shuffle=True, drop_last=True,
                    num_workers=t["num_workers"], worker_init_fn=worker_init, pin_memory=True,
                    generator=torch.Generator().manual_seed(cfg["seed"]), persistent_workers=t["num_workers"] > 0)
    student = build_model(cfg)
    if cfg["model"].get("init_backbone"):
        raise ValueError("pretrain starts from model.pretrained, not from model.init_backbone")
    teacher = copy.deepcopy(student).eval().requires_grad_(False).to(dev)
    student.to(dev).train()
    c = student.backbones[0].num_features
    predictor = nn.Conv2d(c, c, 1).to(dev)            # a linear map per cell: features -> the teacher's
    groups = (param_groups(student.backbones[0], p["weight_decay"], p["lr"])
              + param_groups(predictor, p["weight_decay"], p["lr"] * 10))
    opt = torch.optim.AdamW(groups, lr=p["lr"])
    total = int(p["epochs"]) * len(dl)
    if a.max_steps:
        total = min(total, a.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, p["warmup"]))
    scaler = torch.amp.GradScaler(dev.type, enabled=t["amp"] == "fp16")
    params = list(student.backbones[0].parameters()) + list(predictor.parameters())
    print(f"pretrain: {len(paths)} photographs ({', '.join(p['splits'])}), {total} steps", flush=True)

    log, step = [], 0
    for epoch in range(1, int(p["epochs"]) + 1):
        start, losses = time.time(), []
        for x, _ in dl:
            x = to_device(x, dev)
            views = x["views"] if isinstance(x, dict) else [x]
            opt.zero_grad(set_to_none=True)
            if p["sparse"]:     # each view backpropagated with its own mask still on (masked_loss): the mean's gradient
                share = 1.0 / len(views)
                loss = sum(masked_loss(student, teacher, predictor, v, p["mask_ratio"], p["mask_block"], True,
                                       backward=lambda lv, k=share: scaler.scale(lv * k).backward(),
                                       amp=lambda: autocast(dev, t["amp"]))
                           for v in views) / len(views)
            else:
                with autocast(dev, t["amp"]):
                    loss = sum(masked_loss(student, teacher, predictor, v, p["mask_ratio"], p["mask_block"])
                               for v in views) / len(views)
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema_update(teacher.backbones[0], student.backbones[0], float(p["momentum"]))
            losses.append(float(loss))
            step += 1
            if step >= total:
                break
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "seconds": round(time.time() - start)}
        log.append(row)
        print(f"  epoch {epoch}  loss {row['loss']:.4f}  seconds {row['seconds']}", flush=True)
        if not math.isfinite(row["loss"]):
            raise SystemExit("pretrain: the loss is not finite")
        pd.DataFrame(log).to_csv(a.out / "log.csv", index=False)
        # the teacher's weights: the slow average is the smoother of the two (as in data2vec and DINO)
        torch.save(teacher.backbones[0].state_dict(), a.out / "backbone.pt")
        if p["keep_epochs"]:      # every epoch, to fine-tune from any of them (early stopping by the loss curve)
            torch.save(teacher.backbones[0].state_dict(), a.out / f"backbone_e{epoch:02d}.pt")
        if step >= total:
            break


if __name__ == "__main__":
    main()
