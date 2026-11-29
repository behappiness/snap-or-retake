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

# OpenCV with one thread everywhere: the DataLoader workers are the
# parallelism, and an OpenCV thread pool started in the main process before
# the workers fork leaves them a locked mutex, which deadlocks them.
cv2.setNumThreads(1)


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
    """Where prepare.py put the copy of one photograph.

    `cache_format: jpg` (the reference) is a colour JPEG with the long side at
    `cache_size`. `cache_format: npy` is the grey page at the photograph's own
    resolution (long side at most `cache_size`), stored losslessly: re-encoding
    a JPEG would blur exactly the fine detail the label is about.
    """
    fmt = cfg["data"].get("cache_format", "jpg")
    return Path(cfg["data"]["work"]) / f"{split}_{cfg['data']['cache_size']}" / f"{image_id}.{fmt}"


def resize_photo(src: Path, dst: Path, size: int) -> None:
    """Long side to `size` px, aspect kept. Used for training and test photographs alike."""
    im = Image.open(src)
    im.draft("RGB", (size, size))          # decode the JPEG at 1/2 or 1/4 scale when that is enough
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)


def grey_photo(src: Path, dst: Path, size: int) -> None:
    """The photograph as grey uint8, long side at most `size` px, saved losslessly as .npy."""
    im = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    s = size / max(h, w)
    if s < 1:
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, np.ascontiguousarray(im))


def sharp_photo(src: Path, dst: Path, size: int) -> None:
    """The three-channel sharpness page (sharpness_page) of a native .npy, shrunk to `size`, as .npy."""
    im = sharpness_page(src)
    h, w = im.shape[:2]
    s = size / max(h, w)
    if s < 1:
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, np.ascontiguousarray(im))


def read_grey(path: Path, channels: int = 1) -> np.ndarray:
    if path.suffix == ".npy":
        im = np.load(path)
        if im.ndim == 2 and channels != 1:
            raise ValueError("the .npy cache is grey; colour needs cache_format: jpg")
        return im
    if channels == 3:
        return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def sharpness_page(path: Path) -> np.ndarray:
    """The page as (H, W, 3) uint8 at native resolution: grey, Laplacian energy, gradient energy.

    The two extra channels are measured on the photograph's own pixels and
    only then shrunk with everything else, so stroke-level sharpness that a
    resize to 768 px would average away survives as a brightness level: area
    averaging of |Laplacian| keeps how much fine detail a region has. Log
    scaled to fill 0-255. Computed from the one photograph, no OCR.
    """
    g = read_grey(path)
    gf = g.astype(np.float32)
    lap = np.abs(cv2.Laplacian(gf, cv2.CV_32F, ksize=3))
    sob = cv2.magnitude(cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3))
    lap8 = np.clip(np.log1p(lap) * (255 / np.log1p(512.0)), 0, 255).astype(np.uint8)
    sob8 = np.clip(np.log1p(sob) * (255 / np.log1p(1024.0)), 0, 255).astype(np.uint8)
    return np.dstack([g, lap8, sob8])


def letterbox(path: Path, size: int, channels: int = 1, mode: str = "plain") -> np.ndarray:
    """The photograph, letterboxed: from a prebuilt table if scripts/build_tables.py wrote one."""
    path = Path(path)
    if channels == 1 and mode == "plain" and path.suffix == ".jpg" and np.isscalar(size):
        tab = _table(path.parent, size)
        if tab is not None and path.stem in tab[1]:
            return np.array(tab[0][tab[1][path.stem]])   # the same pixels, decoded once
    return _letterbox(path, size, channels, mode)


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


def _letterbox(path: Path, size: int, channels: int = 1, mode: str = "plain") -> np.ndarray:
    """The photograph as grey uint8 (size, size): long side scaled to `size`, centred on mid-grey.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey, as in
    labs 3 and 4: the cache keeps the colour for whoever needs it.
    """
    im = sharpness_page(path) if mode == "sharpness" else read_grey(path, channels)
    return fit(im, size)


def fit(im: np.ndarray, size) -> np.ndarray:
    """Letterbox an image array: long side scaled to `size` (or into (height, width)), centred on grey."""
    H, W = (size, size) if np.isscalar(size) else tuple(size)     # a square, or (height, width)
    h, w = im.shape[:2]
    s = min(H / h, W / w)
    if s != 1.0:
        im = cv2.resize(im, (min(W, round(w * s)), min(H, round(h * s))),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape[:2]
    out = np.full((H, W) + im.shape[2:], GREY, np.uint8)
    top, left = (H - h) // 2, (W - w) // 2
    out[top:top + h, left:left + w] = im
    return out


def colour_jitter(x: np.ndarray, hue: float, sat: float) -> np.ndarray:
    """Rotate the hue by up to +-hue degrees and scale the saturation by 1 +- sat (RGB uint8).

    Brightness and contrast stay as they are: they are part of what the label
    measures. Hue and saturation are mostly the table, the room and the
    phone's white balance, which differ between the training and test photos.
    """
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + np.random.randint(-hue // 2, hue // 2 + 1)) % 180   # OpenCV hue: 0-179
    hsv[..., 1] = np.clip(hsv[..., 1] * np.random.uniform(1 - sat, 1 + sat), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (1, size, size) in [0, 1].

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation).
    Nothing else: brightness, contrast and blur are what the label measures,
    so changing them would make a training example with the wrong label.
    """

    def __init__(self, paths, targets=None, size: int = 768, augment: bool = False,
                 max_shift: int = 16, channels: int = 1, mode: str = "plain", jitter: dict | None = None,
                 kind: str = "safe", rotate: str = "none", damage: dict | None = None,
                 bgaug: dict | None = None):
        self.paths = list(paths)
        # Page-aware augmentation (src/bgaug.py): the background, the angle and
        # the position of the page change; its pixels and their size do not.
        # Built here so that a wrong config fails before training starts.
        from src.bgaug import PageAugmenter
        self.page_aug = PageAugmenter(bgaug) if bgaug is not None else None
        # Synthetic tears, scribbles and stains with the label scaled by the
        # share of text they destroy (src/damage.py): {p: probability, kinds: [...]}.
        self.damage = damage or {}
        # Turning the photograph costs the label nothing: the labeller found the
        # page by its corner markers and turned it upright before the OCR (lab 1).
        # "90": a random quarter turn (square inputs only); "180": upside down
        # half the time (rectified pages, whose up is unknown).
        self.rotate = rotate
        # lab 4, extra E1: "safe" (mirror and shift), "none", and two that change
        # what the label measures, on top of the safe ones, to measure the damage:
        # "jitter" (contrast x [0.6, 1.4], brightness +- 0.4 of the grey range's
        # spread) and "blur" (Gaussian, sigma 0.5-2 px, on half the photographs).
        self.kind = kind
        self.jitter = jitter or {}
        self.channels, self.mode = channels, mode
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.size, self.augment, self.max_shift = size, augment, max_shift

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        if self.augment and self.page_aug is not None and self.mode == "plain":
            im = read_grey(Path(self.paths[i]), self.channels)
            x = fit(self.page_aug(im, self.paths[i], np.random.default_rng(np.random.randint(2**31))), self.size)
        else:
            x = letterbox(self.paths[i], self.size, self.channels, self.mode)
        keep = 1.0
        if self.augment and self.damage and np.random.rand() < float(self.damage.get("p", 0.3)):
            from src.damage import apply as damage_apply
            rng = np.random.default_rng(np.random.randint(2**31))
            x, f = damage_apply(x, rng, tuple(self.damage.get("kinds", ("tear", "scribble", "stain"))))
            keep = 1.0 - f
        if self.augment and self.jitter and x.ndim == 3:
            x = colour_jitter(x, self.jitter.get("hue", 0), self.jitter.get("sat", 0))
        if self.augment and self.kind == "jitter":
            c, b = np.random.uniform(0.6, 1.4), np.random.uniform(-0.4, 0.4) * 64
            x = np.clip((x.astype(np.float32) - 128) * c + 128 + b, 0, 255).astype(np.uint8)
        if self.augment and self.kind == "blur" and np.random.rand() < 0.5:
            x = cv2.GaussianBlur(x, (0, 0), np.random.uniform(0.5, 2.0))
        if self.augment and self.rotate == "90" and x.shape[0] == x.shape[1]:
            x = np.rot90(x, np.random.randint(4))
        if self.augment and self.rotate == "180" and np.random.rand() < 0.5:
            x = x[::-1, ::-1]
        if self.augment and self.kind != "none":
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            s = self.max_shift
            if s:
                H, W = x.shape[:2]
                pad = np.pad(x, ((s, s), (s, s)) + ((0, 0),) * (x.ndim - 2), constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + H, dx:dx + W]
        x = np.ascontiguousarray(x)
        x = x[None] if x.ndim == 2 else x.transpose(2, 0, 1)        # (C, size, size)
        x = torch.from_numpy(np.ascontiguousarray(x)).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        if keep != 1.0 and self.targets is not None:
            y = y.clone()
            if y.ndim == 0:
                y = y * keep
            else:
                y[0] = y[0] * keep                         # the usability column; auxiliary ones untouched
        return x, y


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
    # one OpenCV thread per worker: the workers are the parallelism, and an
    # OpenCV pool inside each of them would oversubscribe the cores
    cv2.setNumThreads(1)


# ------------------------------------------------------------------ native-resolution tiles

def tile_grid(im: np.ndarray, tile: int, offset: tuple[int, int] = (0, 0)) -> list[tuple[int, int]]:
    """Top-left corners of a grid of tile x tile windows covering the page, starting at `offset`."""
    h, w = im.shape
    ys = list(range(offset[0], max(1, h - tile + 1), tile)) or [0]
    xs = list(range(offset[1], max(1, w - tile + 1), tile)) or [0]
    return [(y, x) for y in ys for x in xs]


def text_score(im: np.ndarray, y: int, x: int, tile: int) -> float:
    """How much text a window holds, without reading it: the spread of its grey values.

    Printed text is dark strokes on light paper, so a window with text has a
    large standard deviation, a blank margin or a painted-out marker a small
    one. Every fourth pixel is enough to rank the windows.
    """
    return float(im[y:y + tile:4, x:x + tile:4].std())


def pick_tiles(im: np.ndarray, tile: int, k: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """k native-resolution windows of the page, (k, tile, tile), the most text-rich first.

    Without `rng` (validation, prediction) the grid starts at the corner and
    the k best-scoring windows are taken: the same image always gives the
    same tiles. With `rng` (training) the grid is shifted at random and k
    windows are drawn from the 2k best, so each epoch sees other crops of the
    same text.
    """
    h, w = im.shape
    if h < tile or w < tile:                       # tiny upload: pad with grey to one tile
        im = np.pad(im, ((0, max(0, tile - h)), (0, max(0, tile - w))), constant_values=GREY)
        h, w = im.shape
    off = (0, 0) if rng is None else (int(rng.integers(0, tile)) % max(1, h - tile + 1),
                                      int(rng.integers(0, tile)) % max(1, w - tile + 1))
    cells = tile_grid(im, tile, off)
    if rng is not None and len(cells) < k:
        cells = tile_grid(im, tile)
    order = sorted(cells, key=lambda c: -text_score(im, c[0], c[1], tile))
    if rng is None:
        chosen = order[:k]
    else:
        pool = order[:2 * k]
        chosen = [pool[i] for i in rng.choice(len(pool), size=min(k, len(pool)), replace=False)]
    while len(chosen) < k:                          # fewer windows than k: repeat the best
        chosen.append(order[len(chosen) % len(order)])
    return np.stack([im[y:y + tile, x:x + tile] for y, x in chosen])


class TiledPhotos(Dataset):
    """A global letterboxed view of the page plus k native-resolution text tiles.

    Returns ((global (1, size, size), tiles (k, 1, tile, tile)), target). The
    tiles keep the photograph's own pixels, so the stroke-level blur the
    label depends on is never resized away; the global view sees the layout,
    the crop, shadows and glare. Augmentation: the same left-right mirror for
    both, the shift for the global view, the random tile draw for the tiles.
    """

    def __init__(self, paths, targets=None, size: int = 768, tile: int = 384, k: int = 8,
                 augment: bool = False, max_shift: int = 16):
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.size, self.tile, self.k, self.augment, self.max_shift = size, tile, k, augment, max_shift

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        im = read_grey(self.paths[i])
        rng = np.random.default_rng(np.random.randint(2**31)) if self.augment else None
        if self.augment and np.random.rand() < 0.5:
            im = im[:, ::-1]
        im = np.ascontiguousarray(im)
        tiles = pick_tiles(im, self.tile, self.k, rng)
        h, w = im.shape
        s = self.size / max(h, w)
        g = cv2.resize(im, (round(w * s), round(h * s)),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) if s != 1 else im
        gh, gw = g.shape
        out = np.full((self.size, self.size), GREY, np.uint8)
        top, left = (self.size - gh) // 2, (self.size - gw) // 2
        out[top:top + gh, left:left + gw] = g
        if self.augment and self.max_shift:
            sft = self.max_shift
            pad = np.pad(out, sft, constant_values=GREY)
            dy, dx = np.random.randint(0, 2 * sft + 1, size=2)
            out = pad[dy:dy + self.size, dx:dx + self.size]
        gx = torch.from_numpy(np.ascontiguousarray(out)[None]).float().div_(255)
        tx = torch.from_numpy(np.ascontiguousarray(tiles)[:, None]).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return (gx, tx), y


def make_dataset(cfg: dict, paths, targets=None, augment: bool = False):
    """The dataset the config asks for: whole letterboxed pages, or a global view plus tiles."""
    d, t = cfg["data"], cfg.get("train", {})
    if d.get("tiles"):
        tc = d["tiles"]
        return TiledPhotos(paths, targets, size=d["image_size"], tile=tc["size"], k=tc["k"],
                           augment=augment, max_shift=t.get("max_shift", 0))
    return Photos(paths, targets, size=d["image_size"], augment=augment,
                  max_shift=t.get("max_shift", 0), channels=d.get("channels", 1),
                  mode=d.get("input", "plain"), jitter=t.get("colour_jitter"), kind=t.get("augment", "safe"),
                  rotate=str(t.get("rotate", "none")), damage=t.get("damage"),
                  bgaug=t.get("bgaug"))
