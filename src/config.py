"""The config, and what every run sets up first: the seed, the device, the mixed precision.

A config is resolved in three layers: configs/defaults.yaml (every setting,
every trick off), then the chain of `base:` parents, then the experiment's own
file. Keys not in the defaults are rejected (free-form sections excepted), so
a misspelt switch fails before any training.
"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = ROOT / "configs" / "defaults.yaml"
# sections whose inner keys the code that reads them validates (or that are free-form)
FREE = {"model.timm_kwargs", "train.bgaug", "train.aux", "train.rank", "train.damage", "train.colour_jitter",
        "train.pseudo", "train.extra", "data.views", "data.tiles", "data.side_features", "data.mask_background",
        "train.mixup", "train.sampling", "train.swa", "train.sam", "train.distill", "train.page_pairs", "predict.adapt"}


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _chain(path: Path, seen: tuple = ()) -> list[dict]:
    """The experiment file and its `base:` parents, oldest first."""
    path = Path(path)
    if path in seen:
        raise ValueError(f"config inheritance loops through {path}")
    d = _read(path)
    base = d.pop("base", None)
    if base is None:
        return [d]
    parent = (path.parent / base) if not Path(base).is_absolute() else Path(base)
    return _chain(parent, seen + (path,)) + [d]


def merge(a: dict, b: dict) -> dict:
    """b over a, recursively for dicts (a free-form section in b replaces a's wholesale when a's is None)."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate(cfg: dict, schema: dict, where: str = "") -> None:
    """Every key of cfg must exist in schema (the defaults), except inside free-form sections."""
    for k, v in cfg.items():
        path = f"{where}.{k}" if where else k
        if k not in schema:
            raise ValueError(f"unknown config key {path!r} (not in configs/defaults.yaml)")
        if path in FREE:
            continue
        if isinstance(v, dict) and isinstance(schema[k], dict):
            validate(v, schema[k], path)


def load_config(path: str | Path = ROOT / "configs" / "reference.yaml") -> dict:
    """defaults <- base chain <- experiment, validated, with `seeds` resolved."""
    defaults = _read(DEFAULTS)
    layers = _chain(Path(path))
    user: dict = {}
    for layer in layers:
        user = merge(user, layer)
    validate({k: v for k, v in user.items() if k != "seed"}, defaults)
    cfg = merge(defaults, user)
    # T49: a config that names one `seed` and no `seeds` (every config before
    # the defaults existed) runs that seed only, as it always did.
    if "seed" in user and "seeds" not in user:
        cfg["seeds"] = [int(user["seed"])]
    cfg["seeds"] = [int(s) for s in cfg["seeds"]]
    cfg["seed"] = int(user.get("seed", cfg["seeds"][0]))
    return cfg


def same_config(old: dict, new: dict) -> bool:
    """A run folder's saved config against a freshly resolved one (scripts/run.py before resuming).

    Keys added to defaults.yaml after the folder was saved are missing from `old`; at their default value
    they change nothing (every new switch defaults to off), so they do not make the configs differ."""
    defaults = _read(DEFAULTS)

    def strip(o, n, d):
        if not isinstance(n, dict):
            return n
        out = {}
        for k, v in n.items():
            if k not in o and isinstance(d, dict) and k in d and v == d[k]:
                continue
            out[k] = strip(o.get(k, {}) if isinstance(o, dict) else {}, v, d.get(k) if isinstance(d, dict) else None)
        return out
    return old == strip(old, new, defaults)


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(dev: torch.device, enabled: bool | str = True):
    """bfloat16 on a GPU that has it (Ampere and later); full precision everywhere else.

    `enabled: fp16` (train.amp) is float16 instead, for GPUs without bfloat16 (Kaggle's T4, T56);
    training then needs the loss scaling of src/train.py."""
    if enabled == "fp16":
        return torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda")
    on = bool(enabled) and dev.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=on)
