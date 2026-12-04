"""Frozen pretrained embeddings of every train and test photograph (for T42 and T57).

    python scripts/embed.py configs/emb/dinov2_b_644.yaml data/work/emb/dinov2_b_644 [--mirror]

The config's model (pretrained, nothing trained: the head is ignored) and its
data settings (cache, image size, views) give the same input the training
would; the pooled features before the head (model.embed) are stored as
<out>/emb.npy (float16, one row per photograph) and <out>/ids.csv (image_id,
split). --mirror averages each photograph with its left-right mirror. Each
photograph is embedded on its own.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.config import autocast, device, load_config  # noqa: E402
from src.data import cache_path, make_dataset, test_table, train_table  # noqa: E402
from src.evaluate import mirror, to_device  # noqa: E402
from src.model import build_model  # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    cfg = load_config(a.config)
    dev = device()
    model = build_model(cfg).to(dev).eval()
    if not hasattr(model, "embed"):
        raise SystemExit(f"{cfg['model']['name']}: no embed(); use a timm/hf backbone")
    ids = pd.concat([train_table(cfg)[["image_id"]].assign(split="train"),
                     test_table(cfg)[["image_id"]].assign(split="test")], ignore_index=True)
    paths = [cache_path(cfg, s, i) for i, s in zip(ids["image_id"], ids["split"], strict=True)]
    dl = DataLoader(make_dataset(cfg, paths), batch_size=a.batch_size, num_workers=cfg["train"]["num_workers"])
    out = []
    for x, _ in dl:
        x = to_device(x, dev)
        with autocast(dev, cfg["train"]["amp"]):
            e = model.embed(x).float()
            if a.mirror:
                e = (e + model.embed(mirror(x)).float()) / 2
        out.append(e.cpu().numpy().astype(np.float16))
        print(f"\r{sum(len(o) for o in out)}/{len(ids)}", end="", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "emb.npy", np.concatenate(out))
    ids.to_csv(a.out / "ids.csv", index=False)
    print(f"\n{len(ids)} x {out[0].shape[1]} -> {a.out}")


if __name__ == "__main__":
    main()
