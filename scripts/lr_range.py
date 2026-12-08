"""The learning-rate range test (lecture 5, lab 4 E2) for a config's network, loss and data.

    python scripts/lr_range.py --config configs/x.yaml [--steps 150] [--start 1e-7] [--end 1e-1]

Trains from the pretrained weights on the training photographs of fold 0's
three training folds, raising the learning rate (every parameter group by
the same factor, so a backbone_lr ratio is kept) exponentially at every
step, and prints the smoothed loss. A good learning rate is about a tenth of
the one where the loss is lowest, near where it falls fastest. Nothing is
saved except logs/lr_range_<config>.csv.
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
from src.data import (
    TARGET,
    assign_folds,
    cache_path,
    make_dataset,
    train_table,
    worker_init,
)
from src.evaluate import to_device
from src.loss import loss_fn
from src.model import build_model
from src.optim import param_groups_lr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--start", type=float, default=1e-7)
    ap.add_argument("--end", type=float, default=1e-1)
    a = ap.parse_args()
    cfg = load_config(a.config)
    t = cfg["train"]
    seed_everything(cfg["seed"])
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    tr = df[df["fold"] != 0]
    ds = make_dataset(cfg, [cache_path(cfg, "train", i) for i in tr["image_id"]],
                      tr[TARGET].to_numpy(np.float32), augment=True)
    dl = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, drop_last=True, num_workers=t["num_workers"],
                    worker_init_fn=worker_init, generator=torch.Generator().manual_seed(cfg["seed"]))
    dev = device()
    model = build_model(cfg, prior=float(tr[TARGET].mean())).to(dev).train()
    groups = param_groups_lr(model, t["weight_decay"], 1.0, t.get("backbone_lr", 1.0))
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
        x, y = to_device(x, dev), y.to(dev)
        with autocast(dev, t["amp"]):
            out = model(x)
        loss = loss_fn(out, y, t.get("loss", "mse"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        v = float(loss)
        smooth = 0.9 * smooth + 0.1 * v           # debiased below, as in Adam
        rows.append({"step": step, "lr": lr, "loss": v, "smooth": smooth / (1 - 0.9 ** (step + 1))})
        if not math.isfinite(v) or (step > 20 and rows[-1]["smooth"] > 4 * min(r["smooth"] for r in rows)):
            break
    d = pd.DataFrame(rows)
    out = Path("logs") / f"lr_range_{Path(a.config).stem}.csv"
    d.to_csv(out, index=False)
    best = d.loc[d["smooth"].iloc[10:].idxmin()]          # the first steps average too few batches
    slope = d["smooth"].diff().rolling(5).mean()
    steep = d.loc[slope.idxmin()]
    for _, r in d.iloc[:: max(1, len(d) // 25)].iterrows():
        print(f"  lr {r['lr']:.2e}  loss {r['smooth']:.4f}")
    print(f"lowest smoothed loss at lr {best['lr']:.2e}; steepest fall at lr {steep['lr']:.2e}; "
          f"suggested lr about {best['lr'] / 10:.1e} (the config's: {t['lr']:.1e}) -> {out}")


if __name__ == "__main__":
    main()
