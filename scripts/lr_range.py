"""Lab 4, extra E2: the learning-rate range test for a config's network and data.

    python scripts/lr_range.py --config configs/reference.yaml [--steps 150] [--start 1e-6] [--end 1]

Trains from the config's starting weights on fold 0's three training folds,
raising the learning rate exponentially at every step (every parameter group
by the same factor, so a backbone_lr ratio is kept), and records the loss,
smoothed and bias-corrected as Adam does. The loss falls once the rate is
large enough to learn and explodes once it is too large; the common rule
takes a tenth of the rate at the bottom of the smoothed curve. Writes
logs/lr_range_<config>.csv.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import autocast, device, load_config, seed_everything
from src.data import TARGET, Photos, assign_folds, cache_path, train_table, worker_init
from src.loss import loss_fn
from src.model import build_model
from src.optim import param_groups
from src.train import pixel_stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--start", type=float, default=1e-6)
    ap.add_argument("--end", type=float, default=1.0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    d, t = cfg["data"], cfg["train"]
    seed_everything(cfg["seed"])
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    tr = df[df["fold"] != 0]
    paths = [cache_path(cfg, "train", i) for i in tr["image_id"]]
    ds = Photos(paths, tr[TARGET], size=d["image_size"], augment=True, max_shift=t["max_shift"])
    dl = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, drop_last=True, num_workers=t["num_workers"],
                    worker_init_fn=worker_init, generator=torch.Generator().manual_seed(cfg["seed"]))
    dev = device()
    model = build_model(cfg, prior=float(tr[TARGET].mean()))
    if hasattr(model, "in_mean"):
        mean, std = pixel_stats(Photos(paths, size=d["image_size"]))
        model.in_mean.fill_(mean)
        model.in_std.fill_(std)
    model.to(dev).train()
    groups = param_groups(model, t["weight_decay"], 1.0, t.get("backbone_lr", 1.0))
    base = [g["lr"] for g in groups]
    opt = torch.optim.AdamW(groups, lr=1.0)
    mult = (a.end / a.start) ** (1 / (a.steps - 1))
    rows, smooth, it = [], 0.0, iter(dl)
    for step in range(a.steps):
        lr = a.start * mult ** step
        for g, b in zip(opt.param_groups, base, strict=True):
            g["lr"] = lr * b
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl)
            x, y = next(it)
        x, y = x.to(dev), y.to(dev)
        with autocast(dev, t["amp"]):
            out = model(x)
        loss = loss_fn(out, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        v = float(loss)
        smooth = 0.9 * smooth + 0.1 * v
        rows.append({"step": step, "lr": lr, "loss": v, "smooth": smooth / (1 - 0.9 ** (step + 1))})
        if not math.isfinite(v) or (step > 20 and rows[-1]["smooth"] > 4 * min(r["smooth"] for r in rows[10:])):
            break
    dd = pd.DataFrame(rows)
    Path("logs").mkdir(exist_ok=True)
    out = Path("logs") / f"lr_range_{Path(a.config).stem}.csv"
    dd.to_csv(out, index=False)
    best = dd.loc[dd["smooth"].iloc[10:].idxmin()]          # the first steps average too few batches
    for _, r in dd.iloc[:: max(1, len(dd) // 20)].iterrows():
        print(f"  lr {r['lr']:.2e}  loss {r['smooth']:.4f}")
    print(f"lowest smoothed loss at lr {best['lr']:.2e}: a tenth of it, {best['lr'] / 10:.1e}, "
          f"against the config's {t['lr']:.1e} -> {out}")


if __name__ == "__main__":
    main()
