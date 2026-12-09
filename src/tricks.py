"""Training-step tricks (TRICKS.md), each driven by one config section and off by default.

  T25 Mixup          train.mixup      C-Mixup: images and labels mixed with partners of similar label
  T30 ExtraLosses    train.extra_losses  pairwise ranking and correlation (PLCC) losses on the batch
  T33/T34 sample_weights  train.sampling  eval_ok=0 rows, rare labels, test-like photographs drawn more or less
  T72                train.sampling.page_power  every page drawn equally often, however many photographs it has
  T73 PageBatches    train.page_pairs  pairs of photographs of one page in each batch, their label difference learned
  T47 SWA            train.swa        the average of the weights at the end of the last epochs
  T48 SAM            train.sam        sharpness-aware minimisation (Foret et al. 2021; ASAM with adaptive)
  T50 init_from      train.init_from  start from an earlier experiment's checkpoint of the same fold
  T53 distill_targets train.distill   training labels pulled towards a teacher's out-of-fold predictions
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data import TARGET


def check(d: dict, known: set, where: str) -> dict:
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}; known: {sorted(known)}")
    return d


def tree_mix(x, j: torch.Tensor, lam: torch.Tensor):
    """lam * x + (1 - lam) * x[j] for a tensor or a dict/tuple of tensors (images and side features)."""
    if isinstance(x, dict):
        return {k: tree_mix(v, j, lam) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(tree_mix(v, j, lam) for v in x)
    shape = (-1,) + (1,) * (x.ndim - 1)
    lm = lam.view(shape).to(x.dtype)
    return lm * x + (1 - lm) * x[j]


class Mixup:
    """T25: C-Mixup (Yao et al. 2022) for regression.

    Each example's partner is drawn from the batch with probability
    proportional to exp(-(y_i - y_j)^2 / (2 sigma^2)), so only photographs of
    similar usability are blended; the label is blended with the same weight.
    Blending two photographs changes the very thing the label measures, so
    this is a test of whether the regulariser outweighs that.
    """

    def __init__(self, c: dict):
        c = check(dict(c), {"p", "alpha", "sigma"}, "train.mixup")
        self.p, self.alpha, self.sigma = float(c.get("p", 0.5)), float(c.get("alpha", 0.4)), float(c.get("sigma", 0.1))

    def __call__(self, x, y: torch.Tensor):
        if np.random.rand() >= self.p or len(y) < 2:
            return x, y
        d = (y[:, None] - y[None, :]) ** 2
        w = torch.exp(-d / (2 * self.sigma ** 2))
        w.fill_diagonal_(0)
        w = w + 1e-8
        j = torch.multinomial(w / w.sum(1, keepdim=True), 1).squeeze(1)
        lam = torch.from_numpy(np.random.beta(self.alpha, self.alpha, len(y)).astype(np.float32)).to(y.device)
        return tree_mix(x, j, lam), lam * y + (1 - lam) * y[j]


class ExtraLosses:
    """T30: losses on the batch's predictions p (usability) against labels y, added to the main loss.

    pair_rank  hinge on every pair whose labels differ by more than `margin`:
               the better photograph must be predicted at least `margin` higher
    plcc       1 - Pearson correlation of predictions and labels (as in image-quality work)
    """

    def __init__(self, c: dict):
        c = check(dict(c), {"pair_rank", "margin", "plcc"}, "train.extra_losses")
        self.rank, self.margin, self.plcc = (float(c.get("pair_rank", 0.0)), float(c.get("margin", 0.05)),
                                             float(c.get("plcc", 0.0)))
        self.active = self.rank > 0 or self.plcc > 0

    def __call__(self, p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = p.new_zeros(())
        if self.rank > 0:
            dy = y[:, None] - y[None, :]
            dp = p[:, None] - p[None, :]
            m = dy.abs() > self.margin
            if m.any():
                loss = loss + self.rank * torch.relu(self.margin - torch.sign(dy) * dp)[m].mean()
        if self.plcc > 0 and len(p) > 2:
            pc, yc = p - p.mean(), y - y.mean()
            r = (pc * yc).sum() / (pc.norm() * yc.norm() + 1e-8)
            loss = loss + self.plcc * (1 - r)
        return loss


def sample_weights(rows: pd.DataFrame, c: dict, n_pseudo: int = 0) -> np.ndarray:
    """T33/T34: how often each training photograph is drawn, mean 1 over the labelled rows.

    eval_ok0     factor for the photographs with eval_ok = 0 (0 leaves them out)
    label_power  w ~ density(label)^-power: rare (mostly low) usabilities drawn more
    adv_power    w ~ (p / (1 - p))^power with p the adversarial-validation probability
                 of looking like a test photograph (scripts/adv_val.py, adv_file)
    page_power   T72: w ~ (photographs of its page)^-power; 1 draws every page equally
                 often. A page has 20 to 43 photographs, often from one session, so
                 by default the big pages' content and rooms weigh twice as much
    test_spread  6 Dec: w ~ 1 + 6.03 (y - 0.748)^2 (src/results.test_weights): label-shift
                 importance weights, so the labelled rows are drawn with the test labels'
                 spread (README: the training mean scores 0.230 in CV, 0.280 on the test)
    pseudo       factor for the pseudo-labelled test photographs (after the labelled ones)
    """
    c = check(dict(c), {"eval_ok0", "label_power", "adv_power", "adv_file", "page_power", "test_spread", "pseudo"},
               "train.sampling")
    w = np.ones(len(rows))
    w[rows["eval_ok"].to_numpy() == 0] *= float(c.get("eval_ok0", 1.0))
    lp = float(c.get("label_power", 0.0))
    if lp:
        y = rows[TARGET].to_numpy()
        hist, edges = np.histogram(y, bins=10, range=(0, 1))
        dens = hist[np.clip(np.digitize(y, edges[1:-1]), 0, 9)] / len(y)
        w *= np.maximum(dens, 1e-3) ** -lp
    ap = float(c.get("adv_power", 0.0))
    if ap:
        adv = pd.read_csv(c.get("adv_file", "data/work/adv.csv")).set_index("image_id")["p_test"]
        p = adv.reindex(rows["image_id"]).fillna(adv.median()).clip(1e-3, 1 - 1e-3).to_numpy()
        w *= (p / (1 - p)) ** ap
    pp = float(c.get("page_power", 0.0))
    if pp:
        n = rows.groupby("page_id")["image_id"].transform("size").to_numpy()
        w *= n.astype(float) ** -pp
    if c.get("test_spread"):
        from src.results import test_weights
        w *= test_weights(rows[TARGET].to_numpy())
    w = w / max(w[w > 0].mean(), 1e-12) if (w > 0).any() else w
    return np.concatenate([w, np.full(n_pseudo, float(c.get("pseudo", 1.0)))])


def bin_draws(y, width: float, ratio: float, target, min_bin: int):
    """(groups of row indices, draws per group per epoch, T) of the label-bin rule (8 Dec, user; BinBalanced).

    Bins of `width`; a bin with fewer than `min_bin` rows is merged into its neighbour. A bin of n rows gets
    T draws when n > T, n + ratio (T - n) when n < T; target "same_steps" picks the T that keeps one draw per row
    on average, "max" the largest bin's size (nothing downsampled; the epoch grows). Also the source of train.loss_weight's bins weights (draws / n per row)."""
    y = np.asarray(y, float)
    if not 0 < width <= 0.5 or not 0 <= ratio <= 1 or min_bin < 1:
        raise ValueError(f"bins: width {width}, ratio {ratio}, min_bin {min_bin} out of range")
    edges = np.arange(0, 1 + 1e-9, width)
    idx = np.clip(np.digitize(y, edges[1:-1]), 0, len(edges) - 2)
    groups = [g for g in (np.flatnonzero(idx == b) for b in range(len(edges) - 1)) if len(g)]
    i = 0
    while i < len(groups) and len(groups) > 1:       # merge small bins into the next (the last into the previous)
        if len(groups[i]) < min_bin:
            j = i + 1 if i + 1 < len(groups) else i - 1
            groups[j] = np.sort(np.concatenate([groups[i], groups[j]]))
            del groups[i]
            i = 0
        else:
            i += 1
    n = np.array([len(g) for g in groups], float)
    draws = lambda t: np.where(n > t, t, n + ratio * (t - n))
    if target == "max":                              # 9 Dec: no bin downsampled, the others lifted toward the largest
        target = float(n.max())
    elif target == "same_steps":
        lo, hi = 1.0, float(n.max())
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if draws(mid).sum() < n.sum() else (lo, mid)
        target = hi
    elif not (isinstance(target, (int, float)) and target >= 1):
        raise ValueError(f"bins.target must be a number >= 1, same_steps or max, got {target!r}")
    return groups, np.round(draws(float(target))).astype(int), float(target)


class BinBalanced(torch.utils.data.Sampler):
    """8 Dec (user): label bins balanced toward a target per epoch, keeping the distribution's shape.

    The labels fall in bins of `width`; a bin with fewer than `min_bin` photographs is merged into its
    neighbour (one photograph must not be copied dozens of times). A bin of n photographs gets k draws
    per epoch: T when n > T (downsampled), n + ratio (T - n) when n < T (partly upsampled; ratio 1 is
    flat, 0 keeps the small bins as they are). `target` is T, or "same_steps": the T for which an epoch
    has as many draws as photographs, so the steps and the cosine schedule stay those of a plain run.
    A downsampled bin is walked through a shuffled order, T per epoch, so every photograph is still
    used every n / T epochs; an upsampled one shows each photograph k // n times plus a rotating
    remainder, so copies are spread evenly. Bins are counted on the rows given (the training fold's).
    """

    def __init__(self, y, width: float, ratio: float, target, min_bin: int, generator: torch.Generator):
        self.groups, self.k, self.target = bin_draws(y, width, ratio, target, min_bin)
        self.rng = np.random.default_rng(int(torch.randint(2**31 - 1, (1,), generator=generator)))
        self.order = [self.rng.permutation(g) for g in self.groups]
        self.pos = [0] * len(self.groups)

    def _next(self, b: int, m: int) -> np.ndarray:
        """The next m distinct photographs of bin b in its rotating shuffled order (m < its size).

        When the order runs out, the photographs it still held are taken first and go to the end of the
        next order, so no photograph is drawn twice in one epoch and every one keeps its turn."""
        tail = self.order[b][self.pos[b]:]
        if m <= len(tail):
            self.pos[b] += m
            return tail[:m]
        rest = self.rng.permutation(np.setdiff1d(self.groups[b], tail))
        self.order[b], self.pos[b] = np.concatenate([rest, self.rng.permutation(tail)]), m - len(tail)
        return np.concatenate([tail, rest[:m - len(tail)]])

    def epoch(self) -> np.ndarray:
        parts = []
        for b, (g, k) in enumerate(zip(self.groups, self.k, strict=True)):
            q, rem = divmod(int(k), len(g))
            parts += [g] * q + [self._next(b, rem)]
        return self.rng.permutation(np.concatenate(parts))

    def __len__(self) -> int:
        return int(self.k.sum())

    def __iter__(self):
        return iter(self.epoch().tolist())


class PseudoBalanced(torch.utils.data.Sampler):
    """9 Dec (user): the labelled photographs once each per epoch, the pseudo-labelled test photographs drawn by the bin
    rule over their pseudo-labels (BinBalanced). The labelled ones are left as they are: balancing them repeats the few
    low pages (c48-c53, worse); the test photographs are other pages, so their low ones can be drawn more often."""

    def __init__(self, n_labelled: int, pseudo_y, width: float, ratio: float, target, min_bin: int,
                 generator: torch.Generator):
        self.n = n_labelled
        self.pseudo = BinBalanced(pseudo_y, width, ratio, target, min_bin, generator)

    def __len__(self) -> int:
        return self.n + len(self.pseudo)

    def __iter__(self):
        idx = np.concatenate([np.arange(self.n), self.n + self.pseudo.epoch()])
        return iter(self.pseudo.rng.permutation(idx).tolist())


class PageBatches(torch.utils.data.Sampler):
    """T73: training batches that open with `pairs` pairs of photographs of one page.

    Two photographs of one page show the same text, so the difference of
    their labels comes from the photographs alone (blur, light, angle, the
    paper's state). `page_pair_loss` asks the network to predict that
    difference, which content and room cannot explain. Positions 2k and 2k+1
    hold a pair, of a page drawn uniformly; the rest of the batch is drawn by
    `weights` (with replacement, as WeightedRandomSampler), pseudo-labelled
    test photographs among them. Each epoch has as many batches as a plain one.
    """

    def __init__(self, pages: np.ndarray, weights: np.ndarray, batch_size: int, pairs: int,
                 generator: torch.Generator):
        if not 0 < 2 * pairs <= batch_size:
            raise ValueError(f"train.page_pairs.pairs {pairs}: needs 0 < 2 x pairs <= batch_size {batch_size}")
        self.by_page = [np.flatnonzero(pages == p) for p in np.unique(pages)]
        self.p = np.asarray(weights, float) / np.sum(weights)
        self.bs, self.pairs, self.g = batch_size, pairs, generator

    def __len__(self) -> int:
        return len(self.p) // self.bs

    def __iter__(self):
        rng = np.random.default_rng(int(torch.randint(2 ** 31, (1,), generator=self.g)))
        for _ in range(len(self)):
            pages = rng.choice(len(self.by_page), self.pairs, replace=len(self.by_page) < self.pairs)
            idx = [i for k in pages for i in rng.choice(self.by_page[k], 2, replace=False)]
            idx += list(rng.choice(len(self.p), self.bs - len(idx), p=self.p))
            yield [int(i) for i in idx]


def page_pair_loss(p: torch.Tensor, y: torch.Tensor, pairs: int) -> torch.Tensor:
    """T73: squared error of the predicted label difference within each pair (positions 2k, 2k+1)."""
    d = p[:2 * pairs].view(pairs, 2)
    t = y[:2 * pairs].view(pairs, 2)
    return (((d[:, 0] - d[:, 1]) - (t[:, 0] - t[:, 1])) ** 2).mean()


class SWA:
    """T47: the uniform average of the weights at the end of every epoch from `start` (a share of training) on.

    Networks with BatchNorm get their running statistics recomputed for the
    averaged weights with one pass over the training data.
    """

    def __init__(self, c: dict, epochs: int):
        c = check(dict(c), {"start", "lr"}, "train.swa")
        self.first = max(1, int(np.ceil(float(c.get("start", 0.75)) * epochs)))
        self.avg, self.n = None, 0

    @torch.no_grad()
    def update(self, model: nn.Module, epoch: int) -> None:
        if epoch < self.first:
            return
        sd = {k: v.detach().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        if self.avg is None:
            self.avg = sd
        else:
            for k, v in sd.items():
                self.avg[k].mul_(self.n / (self.n + 1)).add_(v, alpha=1 / (self.n + 1))
        self.n += 1

    @torch.no_grad()
    def apply(self, model: nn.Module, loader, dev, amp: bool) -> None:
        cur = model.state_dict()
        model.load_state_dict({k: (self.avg[k].to(v.dtype) if k in self.avg else v) for k, v in cur.items()})
        bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        if not bns:
            return
        from src.config import autocast
        from src.evaluate import to_device
        for m in bns:
            m.reset_running_stats()
            m.momentum = None                     # a cumulative average over the pass
        model.train()
        for x, _ in loader:
            with autocast(dev, amp):
                model(to_device(x, dev))
        model.eval()


class SAM:
    """T48: sharpness-aware minimisation. `ascend` moves the weights to the worst point within rho
    (along the gradient), the caller recomputes the gradient there, `descend` moves back before the
    optimiser steps with that gradient. adaptive: ASAM (Kwon et al. 2021), the step scaled by |w|."""

    def __init__(self, c: dict):
        c = check(dict(c), {"rho", "adaptive"}, "train.sam")
        self.rho, self.adaptive = float(c.get("rho", 0.05)), bool(c.get("adaptive", False))
        self.eps: dict = {}

    @torch.no_grad()
    def ascend(self, model: nn.Module) -> None:
        ps = [p for p in model.parameters() if p.grad is not None]
        scale = [(p.abs() if self.adaptive else torch.ones_like(p)) for p in ps]
        norm = torch.norm(torch.stack([(s * p.grad).norm(2) for s, p in zip(scale, ps, strict=True)]), 2)
        self.eps = {}
        for s, p in zip(scale, ps, strict=True):
            e = (s ** 2 if self.adaptive else 1.0) * p.grad * (self.rho / (norm + 1e-12))
            p.add_(e)
            self.eps[p] = e

    @torch.no_grad()
    def descend(self, model: nn.Module) -> None:
        for p, e in self.eps.items():
            p.sub_(e)
        self.eps = {}


def init_from(model: nn.Module, folder: str, fold, seed: int) -> None:
    """T50: load the checkpoint of the same fold (same seed if there is one) from `folder`.

    A fold-k checkpoint never saw fold k, so starting fold k from it leaks
    nothing. ViT position embeddings are resampled to this run's grid
    (progressive resizing); keys that do not fit are left as initialised.
    """
    from src.model import legacy_keys
    folder = Path(folder)
    cks = sorted(folder.glob(f"*_fold{fold}_seed{seed}.pt")) or sorted(folder.glob(f"*_fold{fold}_seed*.pt"))
    if not cks:
        raise SystemExit(f"train.init_from: no checkpoint of fold {fold} in {folder}")
    sd = legacy_keys(torch.load(cks[0], map_location="cpu", weights_only=False)["state_dict"])
    own = model.state_dict()
    out, skipped = {}, []
    for k, v in sd.items():
        if k not in own:
            skipped.append(k)
            continue
        if v.shape != own[k].shape and k.endswith("pos_embed"):
            v = _resample_pos_embed(model, k, v, own[k])
        if v.shape != own[k].shape:
            skipped.append(k)
            continue
        out[k] = v
    model.load_state_dict(out, strict=False)
    print(f"init_from {cks[0].name}: {len(out)} tensors loaded, {len(skipped)} skipped"
          + (f" ({skipped[:4]}...)" if skipped else ""))


def _resample_pos_embed(model, key: str, v: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    from timm.layers import resample_abs_pos_embed
    bb = model.get_submodule(key.rsplit(".", 1)[0])
    n_prefix = 0 if getattr(bb, "no_embed_class", False) else getattr(bb, "num_prefix_tokens", 0)
    grid = bb.patch_embed.grid_size
    old_n = v.shape[1] - n_prefix
    side = round(old_n ** 0.5)
    old_grid = (side, old_n // side) if side * (old_n // side) == old_n else None
    return resample_abs_pos_embed(v, new_size=list(grid), old_size=old_grid, num_prefix_tokens=n_prefix)


def teacher_oof(spec: str) -> pd.Series:
    """Out-of-fold predictions by image_id from a model folder (seed mean), a csv (image_id, pred) or a blend yaml."""
    p = Path(spec)
    if p.is_dir():
        from src.results import oof_mean
        return oof_mean(p, eval_ok=False)["pred"]
    if p.suffix == ".csv":
        return pd.read_csv(p).set_index("image_id")["pred"]
    if p.suffix in (".yaml", ".yml"):
        from src.blend import Blend
        return Blend.from_yaml(p).oof()["pred"]
    raise SystemExit(f"train.distill.teacher: {spec} is not a folder, csv or blend yaml")


def distill_targets(tr: pd.DataFrame, c: dict, fold: str) -> pd.DataFrame:
    """T53: label <- (1 - alpha) label + alpha teacher, on the training rows.

    The teacher's out-of-fold prediction of a training photograph in fold j
    comes from a model that was trained on the other folds, the student's
    validation fold among them: a mild leak (as in stacking), so a distilled
    student's OOF is somewhat optimistic. A teacher path with `{fold}` is read
    per student fold: scripts/nested_teacher.py writes teachers that never saw
    that fold, and the same-strength leaky ones, to measure the leak.
    """
    c = check(dict(c), {"teacher", "alpha"}, "train.distill")
    spec = c["teacher"]
    if "{fold}" in spec:
        if fold == "all":
            raise SystemExit("train.distill.teacher: a per-fold teacher ({fold}) has no `all` part")
        spec = spec.format(fold=fold)
    teach = teacher_oof(spec).reindex(tr["image_id"])
    a = float(c.get("alpha", 0.5))
    y = tr[TARGET].to_numpy(np.float32)
    tv = teach.to_numpy(np.float32)
    mixed = np.where(np.isfinite(tv), (1 - a) * y + a * tv, y)
    print(f"distill: {int(np.isfinite(tv).sum())} of {len(tv)} training labels mixed with {spec} (alpha {a})")
    return tr.assign(**{TARGET: mixed})
