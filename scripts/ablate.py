"""T68 leave-one-out ablation of a config's tricks: one config per switched-on trick, with it off.

    python scripts/ablate.py configs/big.yaml                 # writes configs/ablate/big/minus_<key>.yaml
    python scripts/ablate.py configs/big.yaml --print          # only list the tricks that are on

A trick is on when its key differs from configs/defaults.yaml. Each ablation
config is `base: <the config>` plus that one key reset to its default, so
running them all (scripts/run.py) and comparing each with the full config
(scripts/compare.py) shows what every trick still adds in the combination,
which can differ from what it added alone on the proxy.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

from src.config import load_config  # noqa: E402

# the switches TRICKS.md tracks: dotted key -> trick id
TRICK_KEYS = {
    "data.extra_channels": "T12", "data.mask_background": "T16", "data.side_features": "T14",
    "data.views": "T15", "data.tiles": "T9/T10", "data.page_mask": "T22",
    "model.pool": "T39", "model.layers": "T40", "model.head": "T31", "model.finetune": "T41",
    "model.streams": "T15", "model.source": "T36",
    "train.bgaug": "T22/T24", "train.mixup": "T25", "train.target": "T32", "train.extra_losses": "T30",
    "train.sampling": "T33/T34", "train.swa": "T47", "train.sam": "T48", "train.init_from": "T50",
    "train.distill": "T53", "train.pseudo": "T55", "train.ema": "-", "train.aux": "-",
    "predict.tta": "T60", "predict.adapt": "T58",
}


def get(cfg: dict, key: str):
    for k in key.split("."):
        cfg = (cfg or {}).get(k)
    return cfg


def nest(key: str, value) -> dict:
    out: dict = {}
    cur = out
    parts = key.split(".")
    for k in parts[:-1]:
        cur[k] = {}
        cur = cur[k]
    cur[parts[-1]] = value
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, default=Path("configs/ablate"))
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    defaults = yaml.safe_load(Path("configs/defaults.yaml").read_text())
    on = [k for k in TRICK_KEYS if get(cfg, k) != get(defaults, k)]
    if not on:
        print(f"{a.config}: no trick is on")
        return
    dst = a.out / a.config.stem
    for k in on:
        print(f"  {TRICK_KEYS[k]:>7} {k}: {get(cfg, k)!r}")
        if a.print:
            continue
        dst.mkdir(parents=True, exist_ok=True)
        body = {"base": os.path.relpath(a.config, dst), **nest(k, get(defaults, k))}
        f = dst / f"minus_{k.split('.')[-1]}.yaml"
        f.write_text(f"# {a.config} without {k} ({TRICK_KEYS[k]}): scripts/ablate.py\n" + yaml.safe_dump(body, sort_keys=False))
    if not a.print:
        print(f"{len(on)} configs -> {dst}; run each with scripts/run.py and compare with the full config")


if __name__ == "__main__":
    main()
