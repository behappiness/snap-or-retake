"""Train lab 4's network to predict usability.

    python -m src.train --fold 0      # train on folds 1-3, report RMSE on fold 0
    python -m src.train --fold all    # train on every photograph: the model you submit
    (scripts/run.py runs every seed x fold of an experiment)

A fold run writes its checkpoint and its validation predictions; the `all` run
writes only the checkpoint, since nothing is left to validate on. Both use the
same number of epochs, the one in the config, so what you measured on a fold is
what you get from the final run. Each run prints the line to put in your notes.

What one run does, in order:
  1. reads the config (configs/defaults.yaml <- base <- experiment) and fixes the seed,
  2. reads train.csv and deals the photographs into folds by `group_strict`,
  3. builds the data loaders from the resized copies that prepare.py wrote,
  4. builds the network and measures the pixel statistics it standardises with,
  5. trains for a fixed number of epochs with AdamW and a warm-up-cosine schedule,
  6. saves the checkpoint, the per-epoch log and (fold runs only) the
     validation predictions.
Every run is also logged to Weights & Biases (src/tracking.py); WANDB_MODE=disabled
in .env turns that off.

Tricks (TRICKS.md), each off unless its config key is set: T25 mixup, T30 extra
losses, T31/T32 head and target (src/heads.py), T33/T34 sampling weights, T47 SWA,
T48 SAM, T50 init_from, T53 distill, T60 TTA of the saved predictions.

This file only puts the pieces together, each in a file of its own:
  src/config.py    the config, the seed, the device, mixed precision
  src/data.py      the tables, the folds, the images, the augmentation
  src/model.py     the network (src/heads.py: pooling and output)
  src/loss.py      the loss, and how the network's output becomes a prediction
  src/optim.py     the parameter groups and the learning-rate schedule
  src/evaluate.py  predictions for a loader (with TTA), and the RMSE
  src/tricks.py    the training-step tricks (mixup, extra losses, sampling, SWA, SAM, ...)
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import tracking, tricks
from src.config import autocast, device, load_config, seed_everything
from src.data import (
    TARGET,
    Photos,
    assign_folds,
    cache_path,
    make_dataset,
    train_table,
    worker_init,
)
from src.degrade import degrade, ranking_loss
from src.evaluate import decode, predict, rmse, to_device
from src.loss import loss_fn
from src.model import build_model, load_backbone
from src.optim import lr_at, param_groups, param_groups_lr


def pixel_stats(ds: Photos, n: int = 200) -> tuple[float, float]:
    """Mean and standard deviation of the pixels of up to `n` training photographs.

    The photographs are spread evenly over the table, not the first `n`, which
    would all come from the same few photographers. The letterbox's grey border
    is included, as it is in every image the network sees.
    """
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    x = torch.stack([ds[i][0] for i in idx])
    return float(x.mean()), float(x.std())


def teacher_fold(df: pd.DataFrame, k: int, column: str, n_teacher: int) -> int:
    """The fold of the teachers' split (n_teacher folds) that holds all of this run's validation fold k.

    Pseudo-labels come from fold models of the 4-fold split (scripts/pseudo.py).
    A student on another split, e.g. the 6-fold confirmation, must use the
    teacher that never saw its validation photographs; the 6 strict groups
    nest in the 4 folds, so there is exactly one.
    """
    tf = assign_folds(df, column, n_teacher)[df["fold"].to_numpy() == k]
    if len(set(tf)) != 1:
        raise SystemExit(f"fold {k} spans teacher folds {sorted(set(tf))}: no teacher is clean for it")
    return int(tf[0])


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the reference model")
    ap.add_argument("--fold", required=True, help="a fold number to validate on, or 'all'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config's seed")
    ap.add_argument("--out", default="models/reference")
    a = ap.parse_args()

    # --- 1. Config and seed. Every number that changes the result comes from
    # the config; --seed picks one of the config's seeds (scripts/run.py runs them all).
    cfg = load_config(a.config) if a.config else load_config()
    if a.seed is not None:
        cfg["seed"] = a.seed
    d, t, pr = cfg["data"], cfg["train"], cfg["predict"]
    # The run's name ends up in every file it writes; keep it unique if you
    # change something that is not in it (or pass another --out).
    arch = cfg["model"].get("name", "smallcnn").split(".")[0].split("/")[-1]
    name = f"{arch}_{d['image_size']}_fold{a.fold}_seed{cfg['seed']}"
    # Weights & Biases, before the seed is set: whatever the logging does, it
    # cannot change a random number the training draws. The --out folder is
    # the group, so the four fold runs of one experiment sit together.
    tracking.start({**cfg, "fold": a.fold, "out": a.out}, name, group=Path(a.out).name,
                   job_type="all" if a.fold == "all" else "fold")
    seed_everything(cfg["seed"])

    # --- 2. Folds. Every unit of `group_strict` lands whole in one fold, so no
    # page and no layout is on both sides of the split. The assignment is
    # deterministic: the same train.csv gives the same folds on every machine,
    # which is what makes fold scores comparable between your runs.
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    table = df                                      # every photograph: teacher folds are dealt on it
    drop = cfg["split"].get("drop_fold")
    if drop is not None:                            # T53 nested teacher: never sees this fold
        if str(drop) == str(a.fold):
            raise SystemExit(f"split.drop_fold {drop}: cannot validate on the dropped fold")
        df = df[df["fold"] != int(drop)]
    if a.fold == "all":
        tr, va = df, df.iloc[:0]                    # everything trains, nothing validates
    else:
        k = int(a.fold)
        tr, va = df[df["fold"] != k], df[df["fold"] == k]
    # Lab 3 / lab 4 homework, early stopping done honestly: the epoch is chosen
    # on an inner hold-out carved out of the TRAINING folds (whole `group`
    # units: no page or photographer on both sides), never on the fold we report.
    select = t.get("select", "last")
    inner = df.iloc[:0]
    if select == "inner":
        sub = assign_folds(tr, "group", 6)
        inner, tr = tr[sub == 0], tr[sub != 0]
    # Lab 4, extra E3, the fifth check: trained on permuted labels a network can
    # only memorise, so its validation score must stay at the constant's.
    if t.get("shuffle_labels"):
        tr = tr.assign(**{TARGET: np.random.default_rng(cfg["seed"]).permutation(tr[TARGET].to_numpy())})
    # T53: the training targets pulled towards a teacher's out-of-fold predictions
    if t.get("distill"):
        tr = tricks.distill_targets(tr, t["distill"], a.fold)
    print(f"{name}: {len(tr)} training photographs, {len(va)} validation"
          + (f", {len(inner)} inner (epoch selection)" if len(inner) else ""))

    # --- 3. Data loaders. They read the copies written by prepare.py (run it
    # first) and letterbox them to image_size. Only the training loader
    # augments and shuffles (T33/T34: or samples by weight); it also drops the
    # last, smaller batch, so that every step's gradient is averaged over the
    # same number of photographs. The generator seeds the shuffling,
    # worker_init the augmentation in each worker process.
    # T73: same-page pairs at the start of every training batch, and the weight of their loss
    pair_cfg = tricks.check(dict(t.get("page_pairs") or {}), {"weight", "pairs"}, "train.page_pairs")
    pairs, pair_w = int(pair_cfg.get("pairs", 4)) if pair_cfg else 0, float(pair_cfg.get("weight", 1.0))

    def loader(rows, augment):
        paths = [cache_path(cfg, "train", i) for i in rows["image_id"]]
        targets = targets_of(rows) if aux_cols and augment else rows[TARGET].to_numpy(np.float32)
        ex = tricks.check(dict(t.get("extra") or {}), {"csv", "split"}, "train.extra")
        if ex and set(ex) != {"csv", "split"}:
            raise ValueError("train.extra needs both csv and split")
        if augment and ex:
            # 10 Dec (user; external data allowed by the course lead): labelled photographs from outside the
            # competition (SmartDoc-QA, CC BY 4.0), in every training fold and never validated on.
            et = pd.read_csv(ex["csv"])
            paths += [cache_path(cfg, ex["split"], i) for i in et["image_id"]]
            ey = et[TARGET].to_numpy(np.float32)
            if np.ndim(targets) == 2:                     # auxiliary columns are unknown for outside photographs
                ey = np.column_stack([ey, np.full((len(ey), targets.shape[1] - 1), np.nan, np.float32)])
            targets = np.concatenate([targets, ey])
            print(f"extra: {len(et)} {ex['split']} photographs from {ex['csv']}")
        n_pseudo = 0
        pl = t.get("pseudo") or {}
        if augment and pl.get("dir"):
            # Pseudo-labelled test photographs (scripts/pseudo.py): for a fold
            # run, the teacher of this fold only, which never saw its photographs.
            if a.fold == "all":
                part = "all"
            else:
                n_teach = len(list(Path(pl["dir"]).glob("fold*.csv")))
                part = f"fold{teacher_fold(table, int(a.fold), cfg['split']['column'], n_teach)}"
            pt = pd.read_csv(Path(pl["dir"]) / f"{part}.csv")
            if pl.get("frac", 1.0) < 1.0:
                pt = pt.sample(frac=pl["frac"], random_state=cfg["seed"])
            paths += [cache_path(cfg, "test", i) for i in pt["image_id"]]
            py = pt[TARGET].to_numpy(np.float32)
            if np.ndim(targets) == 2:                     # auxiliary columns are unknown for test pages
                py = np.column_stack([py, np.full((len(py), targets.shape[1] - 1), np.nan, np.float32)])
            targets = np.concatenate([targets, py])
            n_pseudo = len(pt)
            print(f"pseudo-labels: {len(pt)} test photographs from {pl['dir']}/{part}.csv")
        ds = make_dataset(cfg, paths, targets, augment=augment)
        g = torch.Generator().manual_seed(cfg["seed"])
        sampler = None
        bins = (t.get("sampling") or {}).get("bins")
        pbins = pl.get("bins") if augment and n_pseudo else None
        if pbins:                                   # 9 Dec: the pseudo-labelled photographs balanced by their labels
            if t.get("sampling") or pairs:
                raise ValueError("train.pseudo.bins: not with train.sampling or page pairs")
            b = tricks.check(dict(pbins), {"width", "ratio", "target", "min_bin"}, "train.pseudo.bins")
            py_bins = targets[-n_pseudo:, 0] if np.ndim(targets) == 2 else targets[-n_pseudo:]   # with train.aux: the label column
            sampler = tricks.PseudoBalanced(len(paths) - n_pseudo, py_bins, float(b.get("width", 0.05)),
                                            float(b["ratio"]), b.get("target", "max"), int(b.get("min_bin", 10)), g)
        elif augment and bins:                      # 8 Dec: label bins balanced toward a target (tricks.BinBalanced)
            if set(t["sampling"]) != {"bins"} or n_pseudo or pairs:
                raise ValueError("train.sampling.bins stands alone: no other sampling weights, pseudo-labels or page pairs")
            b = tricks.check(dict(bins), {"width", "ratio", "target", "min_bin"}, "train.sampling.bins")
            sampler = tricks.BinBalanced(rows[TARGET].to_numpy(), float(b.get("width", 0.05)), float(b["ratio"]),
                                         b.get("target", "same_steps"), int(b.get("min_bin", 10)), g)
        elif augment and t.get("sampling"):
            w = tricks.sample_weights(rows, t["sampling"], n_pseudo)
            sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w),
                                                             replacement=True, generator=g)
        common = {"num_workers": t["num_workers"], "pin_memory": True, "worker_init_fn": worker_init,
                  "persistent_workers": t["num_workers"] > 0}
        if augment and pairs:                       # T73: batches open with same-page pairs
            w = tricks.sample_weights(rows, t["sampling"], n_pseudo) if t.get("sampling") else np.ones(len(ds))
            bs = tricks.PageBatches(rows["page_id"].to_numpy(), w, t["batch_size"], pairs, g)
            return DataLoader(ds, batch_sampler=bs, **common)
        return DataLoader(ds, batch_size=t["batch_size"] if augment else (t.get("val_batch_size") or t["batch_size"]),
                          shuffle=augment and sampler is None, sampler=sampler, drop_last=augment, generator=g,
                          **common)

    # Optional auxiliary targets (training only, never model input): the font
    # size of the page, the human rating and defect tags of Practical 2, and (ocr) the
    # word confidences and counts Tesseract got on the training photograph. Each
    # is standardised on the training rows; a missing value (photographs
    # nobody rated) is NaN and masked out of its loss.
    aux_cfg = t.get("aux") or {}
    targets_of = None
    aux_cols, aux_w = [], []
    if aux_cfg:
        cons = pd.read_csv(Path(cfg["data"]["raw"]) / "train_consensus.csv").set_index("image_id")
        if "ocr" in aux_cfg:   # 10 Dec: what Tesseract made of each training photograph (logs/_ocr_train_features.py)
            cons = cons.join(pd.read_csv("data/work/features/ocr_train.csv").set_index("image_id").drop(columns="rot"), how="outer")
        df_aux = df.join(cons, on="image_id")
        for key, w in aux_cfg.items():
            cols = {"size_pt": ["size_pt"], "rating": ["mean_cal"],
                    "defects": [c for c in cons.columns if c.startswith("defect_")],
                    "ocr": [c for c in cons.columns if c.startswith("ocr_")]}[key]
            aux_cols += cols
            aux_w += [w / len(cols)] * len(cols)
        A = df_aux[aux_cols].to_numpy(np.float32)
        At = df_aux.loc[tr.index, aux_cols].to_numpy(np.float32)    # by label: drop_fold leaves gaps in the index
        mu, sd = np.nanmean(At, 0), np.nanstd(At, 0) + 1e-6
        df_aux[aux_cols] = (A - mu) / sd
        targets_of = lambda rows: np.column_stack([rows[TARGET].to_numpy(np.float32),
                                                   df_aux.loc[rows.index, aux_cols].to_numpy(np.float32)])
        print(f"auxiliary targets: {aux_cols}")
    aux_w_t = torch.tensor(aux_w, dtype=torch.float32)

    train_dl = loader(tr, augment=True)
    val_dl = loader(va, augment=False) if len(va) else None
    inner_dl = loader(inner, augment=False) if len(inner) else None

    # --- 4. The network. `prior` sets the output bias so that the untrained
    # network already predicts the training mean. The input statistics are
    # measured on the training photographs of this run only (never on the
    # validation fold) and stored inside the model, so they travel with the
    # checkpoint and predict.py applies exactly the same standardisation.
    dev = device()
    model = build_model(cfg, prior=float(tr[TARGET].mean()))
    if cfg["model"].get("name", "smallcnn") in ("smallcnn", "mlp"):
        # A pretrained backbone brings the input statistics it was trained
        # with (src/model.py); the network from scratch measures its own.
        mean, std = pixel_stats(Photos([cache_path(cfg, "train", i) for i in tr["image_id"]],
                                       size=d["image_size"]))
        grey = (slice(None), slice(0, 1)) if model.in_mean.ndim == 4 else ()   # extra channels keep theirs
        model.in_mean[grey].fill_(mean)
        model.in_std[grey].fill_(std)
    if aux_cols:
        model.set_aux(len(aux_cols))
    if cfg["model"].get("init_backbone"):           # T56: a self-supervised continued pretraining
        load_backbone(model, cfg["model"]["init_backbone"])
    if t.get("init_from"):                          # T50: start from an earlier run's weights
        tricks.init_from(model, t["init_from"], a.fold, cfg["seed"])
    model.to(dev)
    aux_w_t = aux_w_t.to(dev)
    if t.get("channels_last", False):
        model = model.to(memory_format=torch.channels_last)
    # Optional exponential moving average of the weights: the average of the
    # last few hundred steps' weights, evaluated and saved instead of the raw
    # last-step weights. A fixed decay, so the fold runs and the `all` run
    # still do exactly the same thing.
    ema_decay = float(t.get("ema", 0.0))
    ema = copy.deepcopy(model).eval().requires_grad_(False) if ema_decay else None
    swa = tricks.SWA(t["swa"], t["epochs"]) if t.get("swa") else None          # T47
    if swa and (ema is not None or select != "last"):
        raise ValueError("train.swa cannot be combined with ema or select != last")
    sam = tricks.SAM(t["sam"]) if t.get("sam") else None                         # T48
    mixup = tricks.Mixup(t["mixup"]) if t.get("mixup") else None                # T25
    extra = tricks.ExtraLosses(t.get("extra_losses") or {})                     # T30
    accum = int(t.get("accum", 1))
    if sam and accum != 1:
        raise ValueError("train.sam needs accum: 1")
    if t["amp"] not in (True, False, "fp16"):
        raise ValueError(f"train.amp must be true, false or fp16, got {t['amp']!r}")
    if t["amp"] == "fp16" and (sam or t.get("optimizer", "adamw") != "adamw" or t.get("lp_epochs", 0)):
        raise ValueError("train.amp fp16 (T56) is for plain AdamW training: not with sam, muon or lp_epochs")
    # T56: float16 needs its loss scaled against underflow; disabled (bf16 / fp32), the scaler passes
    # the loss through and step() is the optimiser's own, so those runs are unchanged
    scaler = torch.amp.GradScaler(dev.type, enabled=t["amp"] == "fp16")
    if mixup and pairs:
        raise ValueError("train.mixup cannot be combined with train.page_pairs (it moves the pairs' labels)")
    if mixup and aux_cols:
        raise ValueError("train.mixup cannot be combined with auxiliary targets")
    loss_kind = t.get("loss", "mse")

    def crit(out, y):
        """The head's loss (T31/T32 via the decoder) on usability targets."""
        return model.decoder.loss(out, y, loss_kind) if hasattr(model, "decoder") else loss_fn(out, y, loss_kind)

    rank_cfg = t.get("rank") or {}
    rank_w = float(rank_cfg.get("weight", 0.0))
    rank_kinds = rank_cfg.get("kinds", ["blur", "down", "noise", "dark"])
    test_iter = None
    if rank_w and rank_cfg.get("test_batch", 0):
        from src.data import test_table

        def forever(dl):
            while True:
                yield from dl
        te = test_table(cfg)
        test_ds = make_dataset(cfg, [cache_path(cfg, "test", i) for i in te["image_id"]], None, augment=True)
        test_iter = forever(DataLoader(test_ds, batch_size=int(rank_cfg["test_batch"]), shuffle=True,
                                       drop_last=True, num_workers=2, generator=torch.Generator().manual_seed(cfg["seed"] + 1),
                                       worker_init_fn=worker_init, persistent_workers=True))

    # --- 5. Optimiser and schedule. AdamW with decoupled weight decay; the
    # scheduler is stepped after every batch, so `total` counts batches.
    if hasattr(model, "backbone_parameters"):
        groups = param_groups_lr(model, t["weight_decay"], t["lr"], t.get("backbone_lr", 1.0),
                                 t.get("layer_decay"))
    else:
        groups = param_groups(model, t["weight_decay"])
    total = t["epochs"] * (len(train_dl) // accum)
    if t.get("optimizer", "adamw") == "muon":
        # Muon for the backbone's weight matrices and conv kernels (src/muon.py),
        # AdamW for everything else (biases, norms, embeddings, the head).
        from src.muon import Muon

        bb = {id(p) for p in model.backbone_parameters()}
        stem = {id(p) for bbm in getattr(model, "backbones", []) for n, p in bbm.named_parameters()
                if any(k in n for k in ("stem", "patch_embed", "pos_embed", "conv_stem"))}
        mu = [p for p in model.parameters() if id(p) in bb and id(p) not in stem and p.ndim >= 2 and p.requires_grad]
        mu_ids = {id(p) for p in mu}
        for g in groups:
            g["params"] = [p for p in g["params"] if id(p) not in mu_ids]
        groups = [g for g in groups if g["params"]]
        opts = [torch.optim.AdamW(groups, lr=t["lr"]),
                Muon(mu, lr=float(t.get("muon_lr", 0.02)), weight_decay=float(t.get("muon_wd", 0.0)))]
    else:
        opts = [torch.optim.AdamW(groups, lr=t["lr"])]
    floor = float((t.get("swa") or {}).get("lr", 0.0))     # T47: SWA's constant rate (src/optim.py)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lambda s: lr_at(s, total, t["warmup"], floor)) for o in opts]

    class _All:
        """Several optimisers (and their schedules) stepped as one."""
        def __init__(self, items):
            self.items = items

        def step(self):
            for o in self.items:
                o.step()

        def zero_grad(self, set_to_none=True):
            for o in self.items:
                o.zero_grad(set_to_none=set_to_none)

        def get_last_lr(self):
            return self.items[0].get_last_lr()
    opt, sched = _All(opts), _All(scheds)

    # Optional LP-FT (lecture 6; Kumar et al. 2022): first train only the new
    # head(s) on the frozen backbone, so that the random head's large first
    # gradients cannot distort the pretrained features; then fine-tune all.
    lp_epochs = int(t.get("lp_epochs", 0))
    if lp_epochs and hasattr(model, "backbone_parameters"):
        bb = list(model.backbone_parameters())
        trainable = {id(p) for p in bb if p.requires_grad}
        for p in bb:
            p.requires_grad_(False)
        head_params = [p for p in model.parameters() if p.requires_grad]
        lp_opt = torch.optim.AdamW(head_params, lr=float(t.get("lp_lr", 1e-3)), weight_decay=0.0)
        model.train()
        for lp_epoch in range(1, lp_epochs + 1):
            lp_losses = []
            for x, y in train_dl:
                x, y = to_device(x, dev), y.to(dev, non_blocking=True)
                y0 = y[:, 0] if y.ndim == 2 else y
                with autocast(dev, t["amp"]):
                    logit = model(x)
                loss = crit(logit, y0)
                lp_opt.zero_grad(set_to_none=True)
                loss.backward()
                lp_opt.step()
                lp_losses.append(float(((decode(model, logit) - y0) ** 2).mean()))
            print(f"  linear probe epoch {lp_epoch}  train_rmse {math.sqrt(np.mean(lp_losses)):.4f}", flush=True)
        for p in bb:
            p.requires_grad_(id(p) in trainable)
        if ema is not None:
            ema.load_state_dict(model.state_dict())

    # 8 Dec: train.loss_weight bins: every photograph seen once per epoch, its squared error weighted by its label
    # bin's draws / photographs of the bin rule (tricks.bin_draws), normalised to a mean weight of 1 on the training
    # rows: the balancing objective of train.sampling.bins without repeated photographs in an epoch.
    lw = (t.get("loss_weight") or {}).get("bins") if t.get("loss_weight") else None
    if t.get("loss_weight"):
        tricks.check(dict(t["loss_weight"]), {"bins"}, "train.loss_weight")
        head_kind = (cfg["model"].get("head") or {}).get("kind", "sigmoid")
        transform = (t.get("target") or {}).get("transform", "none")
        if (not lw or aux_cols or mixup or extra.active or pairs or rank_w or t.get("sampling") or loss_kind != "mse"
                or head_kind != "sigmoid" or transform != "none"):
            raise ValueError("train.loss_weight bins: plain MSE on a sigmoid head only (no aux, mixup, extra losses, "
                             "pairs, ranking, sampling or target transform)")
        if t.get("pseudo"):
            raise ValueError("train.loss_weight bins: not with pseudo-labels (their labels are a teacher's)")
        b = tricks.check(dict(lw), {"width", "ratio", "target", "min_bin"}, "train.loss_weight.bins")
        width = float(b.get("width", 0.05))
        ytr = tr[TARGET].to_numpy()
        groups, kdraw, _ = tricks.bin_draws(ytr, width, float(b["ratio"]), b.get("target", "same_steps"),
                                            int(b.get("min_bin", 10)))
        per_row = np.ones(len(ytr))
        for g, k in zip(groups, kdraw, strict=True):
            per_row[g] = k / len(g)
        nb = round(1 / width)
        raw_bin = np.clip(np.digitize(ytr, np.arange(0, 1 + 1e-9, width)[1:-1]), 0, nb - 1)
        w_bin = np.ones(nb)
        for i in range(nb):
            if (raw_bin == i).any():
                w_bin[i] = per_row[raw_bin == i][0]
        w_bin_t = torch.as_tensor(w_bin / per_row.mean(), dtype=torch.float32, device=dev)
        edges_t = torch.as_tensor(np.arange(0, 1 + 1e-9, width)[1:-1], dtype=torch.float32, device=dev)

    def step_loss(x, y, ya):
        """The training loss of one batch, and the network's output (also run twice by SAM)."""
        with autocast(dev, t["amp"]):
            out = model(x, with_aux=True) if aux_cols else model(x)
        logit, aux_out = out if aux_cols else (out, None)
        # The loss of src/heads.py (src/loss.py): MSE on the sigmoid of the logit
        # by default, so the prediction stays in [0, 1] like the label.
        if lw:
            wy = w_bin_t[torch.bucketize(y.float(), edges_t, right=True)]
            loss = (wy * (decode(model, logit).float() - y.float()) ** 2).mean()
        else:
            loss = crit(logit, y)
        if extra.active:
            loss = loss + extra(decode(model, logit), y)
        if pairs:
            loss = loss + pair_w * tricks.page_pair_loss(decode(model, logit), y, pairs)
        if aux_cols:
            m = torch.isfinite(ya)
            err = torch.where(m, aux_out.float() - torch.nan_to_num(ya), torch.zeros_like(ya)) ** 2
            per = err.sum(0) / m.sum(0).clamp(min=1)
            loss = loss + (aux_w_t * per).sum()
        if rank_w:
            # Ranking on synthetic degradations (src/degrade.py): a copy
            # with extra blur, lower resolution, noise or darkness must
            # not score above the original; on training pages and, if
            # configured, on unlabelled test pages too.
            n = max(1, int(len(logit) * rank_cfg.get("frac", 0.5)))
            with autocast(dev, t["amp"]):
                ld = model(degrade(x[:n], rank_kinds))
            r = ranking_loss(decode(model, logit[:n]), decode(model, ld))
            if test_iter is not None:
                tx = to_device(next(test_iter)[0], dev)
                with autocast(dev, t["amp"]):
                    lt = model(torch.cat([tx, degrade(tx, rank_kinds)]))
                lt = decode(model, lt)
                r = r + ranking_loss(lt[:len(tx)], lt[len(tx):])
            loss = loss + rank_w * r
        return loss, logit

    log, n_steps = [], 0
    best = (math.inf, None, 0)                      # (score, weights, epoch) for `select`
    for epoch in range(1, t["epochs"] + 1):
        model.train()                               # BatchNorm uses batch statistics
        start, losses = time.time(), []
        opt.zero_grad(set_to_none=True)
        for it, (x, y) in enumerate(train_dl, 1):
            x, y = to_device(x, dev), y.to(dev, non_blocking=True)
            if t.get("channels_last", False):
                x = x.contiguous(memory_format=torch.channels_last)
            ya = None
            if aux_cols:
                y, ya = y[:, 0], y[:, 1:]
            if mixup is not None:
                x, y = mixup(x, y)
            # The forward pass in bfloat16 where the GPU supports it (faster,
            # half the memory); the loss in full precision.
            loss, logit = step_loss(x, y, ya)
            scaler.scale(loss / accum).backward()
            losses.append(float(((decode(model, logit.detach()) - y) ** 2).mean()))
            if it % accum:
                continue
            if sam is not None:                     # T48: the gradient at the worst nearby weights
                sam.ascend(model)
                opt.zero_grad(set_to_none=True)
                step_loss(x, y, ya)[0].backward()
                sam.descend(model)
            # Clipping the gradient norm at 1 stops a single bad batch from
            # making a huge step; in a normal step it does nothing.
            for o in opts:
                scaler.unscale_(o)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                scaler.step(o)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                n_steps += 1
                # warm-up of the decay (as in timm): early on the average
                # follows the weights closely, instead of remembering the init
                dk = min(ema_decay, (1 + n_steps) / (10 + n_steps))
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters(), strict=True):
                        pe.lerp_(pm, 1.0 - dk)
                    for be, bm in zip(ema.buffers(), model.buffers(), strict=True):
                        be.copy_(bm)
        if swa is not None:
            swa.update(model, epoch)
        # train_rmse is measured on augmented photographs while the weights were
        # still changing, so it is only a rough guide; val_rmse (fold runs) is
        # computed after the epoch on every photograph of the held-out fold.
        row = {"epoch": epoch, "train_rmse": math.sqrt(np.mean(losses)),
               "seconds": round(time.time() - start)}
        if not math.isfinite(row["train_rmse"]):       # e.g. a float16 overflow (T56): stop, do not save it
            raise SystemExit(f"epoch {epoch}: the training loss is not finite")
        if val_dl is not None:
            row["val_rmse"] = rmse(va[TARGET], predict(ema or model, val_dl, t["amp"]))
        if inner_dl is not None:
            row["inner_rmse"] = rmse(inner[TARGET], predict(ema or model, inner_dl, t["amp"]))
        score = {"inner": row.get("inner_rmse"), "best": row.get("val_rmse")}.get(select)
        if score is not None and score < best[0]:
            best = (score, {k: v.detach().clone() for k, v in (ema or model).state_dict().items()}, epoch)
        log.append(row)
        tracking.log({**row, "lr": sched.get_last_lr()[0]})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in row.items()), flush=True)

    # --- 6. Outputs. The model after the last epoch is kept, never the epoch
    # with the best validation score: picking the best epoch on the fold you
    # report would flatter the score, and the `all` run has no fold to pick on.
    # The config goes into the checkpoint, so predict.py rebuilds the same
    # network and image size from the checkpoint alone.
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    final = ema or model
    if swa is not None and swa.n:
        swa.apply(model, train_dl, dev, t["amp"])
        print(f"{name}: SWA of {swa.n} epochs")
    if best[1] is not None:
        # select: inner keeps the epoch the inner hold-out liked best (honest);
        # select: best keeps the one the reported fold liked best (peeking,
        # lab 4 extra E3: it measures how much that flatters the score).
        final.load_state_dict(best[1])
        print(f"{name}: keeping epoch {best[2]} ({select})")
    if t.get("save_checkpoint", True):             # off: a comparison run that only needs its *_val.csv
        torch.save({"config": cfg, "state_dict": final.state_dict(), "fold": a.fold},
                   out / f"{name}.pt")
    pd.DataFrame(log).to_csv(out / f"{name}_log.csv", index=False)
    summary = {}
    if val_dl is not None:
        # One row per validation photograph: label, prediction and the columns
        # you need for error analysis. Pool the folds' files for the
        # out-of-fold RMSE (scripts/oof.py). T60: with predict.tta, the saved
        # prediction is the TTA one, as the test predictions will be.
        p = predict(final, val_dl, t["amp"], tta=pr.get("tta") or False, cfg=cfg)
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / f"{name}_val.csv", index=False)
        # The reported score leaves out the 47 photographs with eval_ok = 0,
        # uploaded heavily downscaled (fine for training, not for measuring;
        # lab 3). The per-epoch val_rmse above counts them all, so the two
        # differ slightly.
        ok = res["eval_ok"] == 1
        summary = {"val_rmse_eval_ok": rmse(res.loc[ok, TARGET], res.loc[ok, "pred"]), "n_eval_ok": int(ok.sum())}
        print(f"{name}: validation RMSE {summary['val_rmse_eval_ok']:.4f} "
              f"on {summary['n_eval_ok']} photographs (eval_ok)")
    tracking.finish(summary)
    print(f"-> {out / (name + '.pt')}" if t.get("save_checkpoint", True) else f"-> {out} (no checkpoint)")


if __name__ == "__main__":
    main()
