"""The data: the tables, the folds, the resized copies, and the photographs as the network sees them.

Anything that touches pixels lives here and nowhere else. If training and
prediction prepared an image in two slightly different ways, the difference
would not show in the validation score and would show on the leaderboard.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

TARGET = "usability"
GREY = 128


# ------------------------------------------------------------------ tables

def train_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "train.csv")


def test_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "sample_submission.csv")[["image_id"]]


def assign_folds(df: pd.DataFrame, column: str, n_folds: int) -> np.ndarray:
    """A fold number per row; every unit of `column` lands whole in one fold.

    Units are dealt largest first to the fold with the fewest photographs so
    far, which keeps the folds close in size. Deterministic: the same table
    gives the same folds on every machine.
    """
    if column == "random":
        # lab 3 / lab 5: photographs dealt at random, ignoring pages and
        # photographers; only to measure how much such a split flatters.
        order = np.random.default_rng(0).permutation(len(df))
        folds = np.empty(len(df), int)
        folds[order] = np.arange(len(df)) % n_folds
        return folds
    sizes = df[column].value_counts().sort_index()
    order = sorted(sizes.index, key=lambda u: (-sizes[u], u))
    load, fold_of = [0] * n_folds, {}
    for u in order:
        k = int(np.argmin(load))
        fold_of[u] = k
        load[k] += sizes[u]
    return df[column].map(fold_of).to_numpy()


# ------------------------------------------------------------------ images

def cache_path(cfg: dict, split: str, image_id: str) -> Path:
    return Path(cfg["data"]["work"]) / f"{split}_{cfg['data']['cache_size']}" / f"{image_id}.jpg"


def resize_photo(src: Path, dst: Path, size: int) -> None:
    """Long side to `size` px, aspect kept. Used for training and test photographs alike."""
    im = Image.open(src)
    im.draft("RGB", (size, size))          # decode the JPEG at 1/2 or 1/4 scale when that is enough
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)


def letterbox(path: Path, size: int) -> np.ndarray:
    """The photograph as grey uint8 (size, size): long side scaled to `size`, centred on mid-grey.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey, as in
    labs 3 and 4: the cache keeps the colour for whoever needs it.
    """
    path = Path(path)
    tab = _table(path.parent, size)
    if tab is not None and path.stem in tab[1]:
        return np.array(tab[0][tab[1][path.stem]])     # the same pixels, decoded once (build_tables.py)
    return _letterbox(path, size)


_TABLES: dict = {}


def _table(folder: Path, size: int):
    """The letterboxed photographs of one cache folder at one size, if scripts/build_tables.py wrote them.

    One uint8 array per folder and size, memory-mapped: every DataLoader
    worker of every run reads the same pages of the file from the OS cache
    instead of decoding a JPEG per photograph per epoch. With small networks
    that decoding, not the GPU, was the bottleneck.
    """
    key = (str(folder), size)
    if key not in _TABLES:
        f = folder.parent / f"{folder.name}_lb{size}.npy"
        ids = folder.parent / f"{folder.name}_lb{size}_ids.npy"
        try:
            _TABLES[key] = (np.load(f, mmap_mode="r"), {str(i): n for n, i in enumerate(np.load(ids))})
        except (OSError, ValueError):                # no table (or an unreadable one): decode as before
            _TABLES[key] = None
    return _TABLES[key]


def _letterbox(path: Path, size: int) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    s = size / max(h, w)
    if s != 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape
    out = np.full((size, size), GREY, np.uint8)
    top, left = (size - h) // 2, (size - w) // 2
    out[top:top + h, left:left + w] = im
    return out


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (1, size, size) in [0, 1].

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation).
    Nothing else: brightness, contrast and blur are what the label measures,
    so changing them would make a training example with the wrong label.
    """

    def __init__(self, paths, targets=None, size: int = 768, augment: bool = False,
                 max_shift: int = 16, kind: str = "safe"):
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.size, self.augment, self.max_shift = size, augment, max_shift
        # lab 4, extra E1: "safe" (mirror and shift), "none", and two that change
        # what the label measures, on top of the safe ones, to measure the damage:
        # "jitter" (contrast x [0.6, 1.4], brightness +- 0.4 of the grey range's
        # spread) and "blur" (Gaussian, sigma 0.5-2 px, on half the photographs).
        self.kind = kind

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        x = letterbox(self.paths[i], self.size)
        if self.augment and self.kind == "jitter":
            c, b = np.random.uniform(0.6, 1.4), np.random.uniform(-0.4, 0.4) * 64
            x = np.clip((x.astype(np.float32) - 128) * c + 128 + b, 0, 255).astype(np.uint8)
        if self.augment and self.kind == "blur" and np.random.rand() < 0.5:
            x = cv2.GaussianBlur(x, (0, 0), np.random.uniform(0.5, 2.0))
        if self.augment and self.kind != "none":
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            s = self.max_shift
            if s:
                pad = np.pad(x, s, constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + self.size, dx:dx + self.size]
        x = torch.from_numpy(np.ascontiguousarray(x)[None]).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, y


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
