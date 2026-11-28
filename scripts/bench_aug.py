"""Can the data pipeline keep up with the GPU? Times the training samples of a config.

    python scripts/bench_aug.py --config configs/c_bgaug.yaml [--n 300] [--workers 1 3 5] [--gpu-log models/x/*_log.csv]

Builds the config's training dataset exactly as src/train.py does
(make_dataset, augment=True), then measures (1) one sample's time in a
single process, split into decode + augment + letterbox, and (2) the
throughput of a DataLoader with each number of workers. With --gpu-log, the
images per second the GPU consumed in that run (training photographs over
seconds per epoch) is printed next to it: the pipeline is fast enough when
its throughput with the training run's num_workers is above that.
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data import (
    TARGET,
    assign_folds,
    cache_path,
    fit,
    make_dataset,
    read_grey,
    train_table,
    worker_init,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--gpu-log", default=None, help="a *_log.csv of a training run to compare with")
    a = ap.parse_args()
    cfg = load_config(a.config)
    t = cfg["train"]
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    tr = df[df["fold"] != 0]
    if t.get("bgaug") is not None:                  # time photographs that have a page mask: the full work
        from src.bgaug import mask_path
        tr = tr[[mask_path(cache_path(cfg, "train", i)).exists() for i in tr["image_id"]]]
    tr = tr.sample(min(a.n, len(tr)), random_state=0)
    paths = [cache_path(cfg, "train", i) for i in tr["image_id"]]
    ds = make_dataset(cfg, paths, tr[TARGET].to_numpy(np.float32), augment=True)

    # one process: where the time goes
    aug = getattr(ds, "page_aug", None)
    rng = np.random.default_rng(0)
    parts = {"decode": 0.0, "augment": 0.0, "letterbox": 0.0}
    for p in paths[:100]:
        t0 = time.perf_counter()
        im = read_grey(Path(p), cfg["data"].get("channels", 1))
        t1 = time.perf_counter()
        if aug is not None:
            im = aug(im, p, rng)
        t2 = time.perf_counter()
        fit(im, cfg["data"]["image_size"])
        t3 = time.perf_counter()
        parts["decode"] += t1 - t0
        parts["augment"] += t2 - t1
        parts["letterbox"] += t3 - t2
    total = sum(parts.values())
    print("one process, per sample: " + ", ".join(f"{k} {v / 100 * 1000:.1f} ms" for k, v in parts.items())
          + f"; total {total / 100 * 1000:.1f} ms = {100 / total:.0f} samples/s")

    for w in a.workers:
        dl = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, num_workers=w,
                        worker_init_fn=worker_init, generator=torch.Generator().manual_seed(0))
        t0, n = time.perf_counter(), 0
        for x, _ in dl:
            n += len(x)
        dt = time.perf_counter() - t0
        print(f"DataLoader, {w} workers: {n / dt:.0f} samples/s")

    if a.gpu_log:
        logs = sorted(glob.glob(a.gpu_log))
        sec = float(np.median([pd.read_csv(f)["seconds"].median() for f in logs]))
        n_train = len(df) * 3 // 4
        print(f"the GPU consumed about {n_train / sec:.0f} samples/s in {logs[0]} "
              f"({n_train} photographs in {sec:.0f} s per epoch); the config uses "
              f"num_workers {t['num_workers']}")


if __name__ == "__main__":
    main()
