# Tricks: what each one adds, measured on a fast proxy

Every idea that might be chained into the final model, one row each, with
its config switch, its build status and, once run, what it did to the
proxy's out-of-fold RMSE. EXPERIMENTS.md keeps the chronological log of
full-size runs; this file is the per-trick ledger.

**No trick is ruled out for being small.** Single-model seed noise is up to
0.003 (EXPERIMENTS.md rows 48–53), so a 3-seed mean is the unit of
comparison. A trick that helps by 0.002 is kept as "small +" and retried in
the big config, where several small gains can add up. A trick is called
**bad** only when it is clearly worse, and the row then says why we think it
hurt.

## Protocol

- **Funnel.** Tricks are screened on a weak, fast model, the screen's
  winners are confirmed on a strong one, and only confirmed tricks are
  combined:
  1. **Screen** on [configs/proxy_small.yaml](configs/proxy_small.yaml): the
     lab SmallCNN (row 0c, OOF 0.1936) trained from scratch inside
     TimmRegressor (`model.source: scratch`), so every switch works. Each fold
     takes about 65 s, and four jobs share the two GPUs (CPU-bound). It has
     room to show an effect. Its tricks are in `configs/tricks_small/`, its
     runs in `models/tricks_small/`. Not screened, because they only apply
     to pretrained backbones: T36, T40, T41.
  2. **Confirm** on ConvNeXt-T ([configs/proxy.yaml](configs/proxy.yaml)).
     What helps a weak model may only fix a weakness the strong one does
     not have, so no screen result is transferred without this run.
  3. **Combine**, then confirm and ablate (see "Selection bias").
- **Proxy.** [configs/proxy.yaml](configs/proxy.yaml) is EXPERIMENTS.md row
  11 without pseudo-labels: ConvNeXt-T (ImageNet-22k), 768 px, avg+max
  pooling, 12 epochs, lr 1e-4. One epoch takes about 21 s; a trick at
  3 seeds × 4 folds takes about 1 h on one GPU.
- **One trick per run.** A trick config is `base: ../proxy.yaml` plus its
  switch, in `configs/tricks/T<nn>_<name>.yaml`, and is trained into
  `models/tricks/T<nn>_<name>`:
  ```
  python scripts/run.py configs/tricks/T47_swa.yaml models/tricks/T47_swa
  python scripts/compare.py models/tricks/proxy models/tricks/T47_swa
  ```
- **Seeds.** Every run uses seeds 42, 1 and 2 by default (`seeds:` in
  [configs/defaults.yaml](configs/defaults.yaml); T49).
- **Queue.** `logs/queue.txt` is worked through by `scripts/lane.sh`
  workers (two per GPU, detached with `setsid`, so they outlive the agent's
  session). They run from the frozen worktree `../snap-run`, so edits to the
  working copy never touch a running experiment.
  - Line kinds: `light` jobs share a GPU; `heavy` jobs (ConvNeXt) get it
    alone; `barrier` waits for all running jobs; a `cmd` line's output
    becomes new queue lines.
  - The workers keep waiting for new lines until `logs/queue.txt.stop`
    exists; `logs/queue.txt.log` records every finished line with its exit
    code.
  - The screen ends with `scripts/promote.py`, which queues the ConvNeXt
    confirmations of the survivors (rule: dropped only if rejected or ≥ 0.005
    worse), best first.
- **Test-time tricks (T58, T60)** need no training:
  `scripts/repredict.py models/tricks/proxy models/tricks/T60_x --set
  "predict.tta=[mirror, rot180]"` re-predicts the proxy's own validation
  photographs.
- **Scores.**
  - **Δ** is the change in the *single* score: the RMSE of one training run,
    with each photograph's squared error averaged over the seeds first.
  - **P** is the share of page-bootstrap resamples in which the trick beats
    the proxy (`compare.py`).
  - The *ensemble* score (the RMSE of the seed-mean prediction) is written
    in the notes when it tells a different story.
- **Defaults are off.** Every switch is off in `configs/defaults.yaml`, and
  every key a config may set is listed there. A misspelt key fails before
  training starts. Each run saves its resolved config as
  `models/<x>/config.yaml`.
- **Verdicts.**
  - **+**: Δ ≤ −0.002 with P ≥ 0.8.
  - **small +**: Δ < 0 with P ≥ 0.6.
  - **0**: no measurable effect.
  - **small −** / **bad**: worse, by the same thresholds mirrored.
  - **paused**: not built yet, for the reason given.
  - **n/a**: not a trick to measure (analysis tools, infrastructure).

| Status | Meaning |
|---|---|
| built | in the code, behind the named switch, smoke-tested on the GPU |
| existing | was already in the code before this list |
| paused | more work than expected, or a rules question; see "Paused" |
| not planned | on the idea list, not in the current implementation round |

## Staged testing

A clear result does not need three seeds. `scripts/run.py --ref <reference
run>` (lane entries `config@ref`) compares each trick with its reference run
on the same seed and folds, and stops early:

The thresholds sit at about 3 sd of a one-seed difference or more, from
each proxy's measured noise:

| proxy | seed sd | one-seed Δ sd (√2 × seed sd) | fold-0 seed spread | reject after fold 0 | reject / accept after seed 42 |
|---|---|---|---|---|---|
| SmallCNN (screen) | 0.0033 | 0.0047 | 0.004 (fold 3: 0.016) | +0.03 | ±0.015 |
| ConvNeXt-T (confirm) | 0.0008 | 0.0011 | 0.005 | +0.015 | ±0.005 |

The SmallCNN's noise is about 4× the ConvNeXt's. A weak model gives a trick
more room, but its effect must also be about 4× larger to be equally
readable. (The screen's first jobs ran with ±0.01, set from ConvNeXt's noise
before SmallCNN's was measured. None of them was decided at that level.)

Anything in between runs all three seeds. The decision is written to
`models/tricks/<x>/decision.txt`. An early accept is not a free pass: it
still goes through confirmation and ablation like every other kept trick.
A 1-seed result is noted as such in the table.

## Selection bias (Occam's razor)

We test about 40 tricks and settings on the same 1794 photographs of 60
pages. Even if none of them did anything, about one in five would reach
P ≥ 0.8 by chance, so we would expect several false "small +" results.
Picking the best of many noisy results fits the 60 pages, not the task.
The safeguards:

1. **The rules come first.** The thresholds in this file are fixed before
   the results. A trick's settings are tried at most 2–3 values, and every
   value tried is a row here, losers included.
2. **A reason, not just a number.** A trick enters the big config only
   with a mechanism that explains its gain (the "why" column), and only
   when the gain is not contradicted elsewhere (e.g. on the other view).
3. **Confirmation on untouched data splits.** The combined config and the
   proxy are re-run with fresh seeds (7, 8, 9) on the 6-fold split that
   holds out one strict group at a time (`split.n_folds: 6`). Nothing was
   selected on that split. The gain counts only if it survives there.
4. **Ablation, simplest wins.** `scripts/ablate.py` on the confirmed
   config: a trick whose removal does not cost at least 0.001 is removed.
   At equal scores, fewer switches.
5. **The leaderboard never selects.** The public score is a check, never
   a decision (rules memory).

## Baseline

| run | single | seed sd | ensemble (3 seeds) | notes |
|---|---|---|---|---|
| proxy (`models/tricks/proxy`) | 0.1167 | 0.0008 | 0.1139 | seeds 42 / 1 / 2: 0.1162 / 0.1163 / 0.1176 |
| T02 rect proxy (`models/tricks/T02_rect`) | 0.1166 | 0.0007 | 0.1140 | vs proxy −0.0001, 95% [−0.0040, +0.0036], P 0.53: the rectified page alone is no better; the baseline for T3, T6, T8 and T22 |
| SmallCNN screen proxy (`models/tricks_small/proxy_small`) | 0.1960 | 0.0033 | 0.1931 | seeds 42 / 1 / 2: 0.1929 / 0.1994 / 0.1956; per-fold seed spread 0.003–0.016 |

ConvNeXt runs stopped when screening moved to SmallCNN (they resume, and
become the confirmation runs). Seed 42 only, so not decisions: T03 vs T02
−0.0021, T32 sqrt vs proxy +0.0050.

On 60 pages, the 95% bootstrap interval of a difference between two such
runs is about ±0.004 wide. Most single tricks will land inside it, which is
why "small +" results need the confirmation step below.

## A. Views and input

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 1 | Photograph, letterboxed | `data.work`, `image_size` | existing | – | baseline | |
| 2 | Rectified A4 page (Otsu corners) | `data.work: data/work/rect` | existing | – | | on the proxy, row 35: +0.0001 alone; −0.0016 when averaged with the photo view |
| 3 | Rectify from the SAM mask quad | `scripts/rectify.py --corners sam` → `data/work/rect_sam` | built | – | | SAM gives the quad for 60% of train and 70% of test photos (Otsu: 25% / 45%). Uncertain or missing masks fall back to Otsu |
| 4 | Painted-out marker patches as corner cues | – | paused | – | | **Rules question.** The README allows "rectification from the page edges … the markers are gone, so there is no shortcut", and its allowed list "is exhaustive". Finding the marker patches recovers exactly that shortcut. Ask the course staff before building it |
| 5 | Own page-corner network (no SAM at prediction) | – | not planned | – | | matters for the hand-in: SAM at prediction time is a grey area |
| 6 | Rectify at 200 dpi A4 (2339 × 1654) | `--height 2339 --format npy` → `data/work/rect200` | built | – | | the labeller's own scale; lossless npy, about 13 GB |
| 7 | Higher resolutions (rect 1288, photo 1092) | `cache_size`, `image_size` | existing | – | | paused after fold 0 (rows 45–47) |
| 8 | Crop to the page bbox, no warp | `--mode crop` → `data/work/crop` | built | – | | the camera's own pixels; the longer side becomes the height |
| 9 | Native tiles plus a global view, gated-attention MIL | `data.tiles: {size, k}` | existing | – | | the tile attention is now sized for avgmax pooling (fixed today) |
| 10 | Tiles chosen by the black-hat text map | `data.tiles.score: blackhat` | built | – | | `src/textmap.py`: pixel morphology, no detector |
| 11 | Sharpness-map input | `data.input: sharpness` | existing | – | | row 16: no |
| 12 | Extra channels: text map, page mask | `data.extra_channels: [textmap, mask]` | built | – | | the first conv's extra input weights start at zero, so the pretrained network is unchanged at step 0 |
| 13 | Colour vs grey | `data.channels` | existing | – | | rows 8, 34: no |
| 14 | Scalar side features into the head | `data.side_features: {files, columns, slog}` | built | – | | standardised on the train rows after a signed log; `columns: null` means every numeric column |
| 15 | Two-stream photo + rect in one network | `data.views`, `model.streams: shared \| separate` | built | – | | one image in: both views come from the same photograph |
| 16 | Background greyed out by the mask | `data.mask_background: {fill, margin}` | built | – | | |

## B. Augmentation

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 17 | Mirror, shift, 180° / 90° turns | `augment`, `max_shift`, `rotate` | existing | – | | 90°: no |
| 18 | Page-aware background edit | `train.bgaug` | existing | – | | ConvNeXt yes, DINOv2 no |
| 19 | bgaug ablations (brightness off, …) | `train.bgaug.*` | existing | – | | the README calls brightness jitter a label risk: test with it off |
| 20 | Looser SAM mask checks | `page_mask_sam.py` flags, `data.use_uncertain_masks` | existing | – | | |
| 21 | Another photo's background | – | not planned | – | | |
| 22 | bgaug on the native / rectified caches | `data.page_mask: sam \| full \| none` | built | – | | rectified pages: `full`, the whole image is page |
| 23 | Synthetic damage with an analytic label | `train.damage` | existing | – | | rows 39–40: no |
| 24 | Mild perspective of the whole photo | `train.bgaug.perspective: {p, strength}` | built | – | | the page area is kept, so the pixels per character change little |
| 25 | C-Mixup | `train.mixup: {p, alpha, sigma}` | built | – | | mixes photographs with similar labels. Mixing blends quality itself, so this is a likely label risk |
| 26 | Blur / jitter / noise | `augment: blur \| jitter` | existing | – | **bad** (labs) | changes the very quality the label measures |

## C. Targets and losses

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 27 | MSE / Huber / BCE | `train.loss` | existing | – | | Huber and BCE: no |
| 28 | Auxiliary targets | `train.aux` | existing | – | | row 12 on ConvNeXt |
| 29 | Ranking loss on synthetic damage | `train.rank` | existing | – | | rows 15, 19: no |
| 30 | Pairwise rank / PLCC loss on real labels | `train.extra_losses: {pair_rank, margin, plcc}` | built | – | | |
| 31 | Bins head (softmax, expectation) | `model.head: {kind: bins, n_bins, sigma}` | built | – | | |
| 32 | Target transform | `train.target: {transform: sqrt \| log, k}` | built | – | | the breakdown shows strong shrinkage: bias +0.19 for usability < 0.2, −0.05 above 0.8 |
| 33 | eval_ok handling | `train.sampling.eval_ok0` (0 = drop, 1 = as now) | built | – | | |
| 34 | Sample weights: rare labels, test-likeness | `train.sampling: {label_power, adv_power, adv_file}` | built | – | | `adv.csv`: the test set is almost perfectly separable (T57), so there are few test-like train photos to up-weight |

## D. Architecture

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 35 | Any timm backbone | `model.name`, `timm_kwargs`, … | existing | – | | |
| 36 | Commercially licensed backbones | `model.source: hf`, `model.name` | built (DINOv3 via timm; C-RADIO via HF, `einops` and `open_clip_torch` added to the image) | – | | Licences, details under "Licences" below. DINOv3: DINOv3 License, commercial use allowed. C-RADIO: NVIDIA Open Model License, commercial use allowed. DiT: no licence stated, excluded. RADIO / E-RADIO without the C-: non-commercial, excluded |
| 37 | Other families (ConvNeXt V2, Swin, …) | config only | existing | – | | |
| 38 | avg / avgmax / GeM | `model.pool` | existing | – | | avgmax kept (row 11) |
| 39 | Gated / text-weighted attention pooling | `model.pool: attn \| textattn` | built | – | | the attention starts as a plain (text-weighted) average |
| 40 | Intermediate-layer fusion | `model.layers: [-2, …]` | built | – | | earlier stages pooled and concatenated (`forward_intermediates`) |
| 41 | LoRA / last-n fine-tuning | `model.finetune: {mode: lora \| last_n, rank, alpha, last_n, targets, train_norms}` | built | – | | own LoRA (no peft); ConvNeXt-T LoRA: 0.55 M trainable parameters |
| 42 | Ridge / SVR / kNN on frozen embeddings | `scripts/embed.py` → `scripts/frozen_head.py` | built | – | | writes standard `_val.csv` and test predictions, so blends take it as a member |

## E. Training

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 43 | AdamW, layer decay, warmup, cosine | `train.*` | existing | – | | layer decay kept; it now works with separate streams |
| 44 | Muon | `train.optimizer: muon` | existing | – | | no |
| 45 | LP-FT | `train.lp_epochs` | existing | – | | no |
| 46 | EMA | `train.ema` | existing | – | 0 | rows 55–56: a cosine to zero already ends with small steps |
| 47 | SWA | `train.swa: {start}` | built | – | | BN statistics are recomputed; not combined with EMA or `select` |
| 48 | SAM optimizer | `train.sam: {rho, adaptive}` | built | – | | two passes per step (about 2× the cost); needs `accum: 1` |
| 49 | Seeds inside one config | `seeds: [42, 1, 2]` | built | – | n/a | `scripts/run.py`, `src/results.py`; every experiment |
| 50 | Progressive resizing / init from a run | `train.init_from: <folder>` | built | – | | the same fold and seed's checkpoint; ViT position embeddings are resampled |
| 51 | Inner hold-out epoch selection | `train.select: inner` | existing | – | | |
| 52 | Train on all data | `--fold all` | existing | – | | |
| 53 | Distil the ensemble into one network | `train.distill: {teacher, alpha}` | built | – | | teacher: a folder, a csv or a blend yaml (OOF). The OOF teacher's own training saw the other folds, a mild leak noted in `src/tricks.py` |

## F. Test pixels and domain shift

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 54 | Soft pseudo-labels, per-fold teachers | `train.pseudo`, `scripts/pseudo.py` | existing | – | + | row 17 |
| 55 | Teacher from a blend / another view | `scripts/pseudo.py --blend configs/blends/x.yaml` | built | – | | `data/work/pseudo/views11` = the 0.12544 blend, per fold |
| 56 | SSL continued pretraining on train + test pixels | – | left out | – | | left out for now (decision 2026-12-04): a DINO-style teacher/student loop, multi-crop and many GPU hours |
| 57 | Find the "separately photographed" test pages | `scripts/test_shift.py [emb] --blend` | built | – | n/a | Test median p_test 0.99 against a train median of 0.01; 89% of test photos lie above the train p99. Photo-vs-rect disagreement is not higher on test (but test predictions are 4-fold means and therefore smoother). The kNN distance needs `scripts/embed.py` first |
| 58 | Per-image test-time adaptation | `predict.adapt: {steps, lr, views, params}`; measured with `scripts/repredict.py` | built | – | | minimises the disagreement among one photograph's TTA views, norm layers only, weights restored after each photo |

## G. Prediction and ensembling

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 59 | Mirror TTA | `predict.tta: [mirror]` / `--tta` | existing | – | | |
| 60 | rot180 / shift / scale TTA | `predict.tta: [mirror, rot180, shift, scale]`, `tta_shift`, `tta_scales`; measured with `scripts/repredict.py` | built | – | | applied to the saved validation predictions too, so the OOF reflects it |
| 61 | Linear / isotonic calibration | blend yaml `calibrate:` | built | views11: linear +0.0007, isotonic +0.0015 | **small − / bad** | Measured nested on the views11 blend (no proxy needed). Isotonic overfits the 4-fold steps; the linear map moves between folds. Retry on a single model, whose shrinkage is larger |
| 62 | View-balanced blend as a script | `scripts/blend.py configs/blends/views11.yaml` | built | – | n/a | reproduces OOF 0.1024 and the submitted file (max diff 5e-6) |
| 63 | Caruana / NNLS / rank average, nested CV | blend yaml `method:` | built | views11: caruana +0.0008, nnls +0.0008, rank +0.0004 | **small −** | With two near-equal members the fold weights swing from 0.34 to 0.69: fitted weights are noise, and a fixed 50/50 wins. Retry with more, more diverse members |
| 64 | Stacking (ridge / LightGBM) | `scripts/stack.py` | existing | – | | no |

## H. Analysis

| # | Trick | Switch | Status | Result |
|---|---|---|---|---|
| 65 | Error slices | `scripts/breakdown.py <a> [--vs <b>] [--by …]` | built | Bias by label band: +0.19 (usability < 0.2) to −0.05 (> 0.8), so predictions are pulled toward the mean (T32, T34). Defects: low light and blur are worst. The rect view gains most on test-like photos (−0.018 in the top quintile) and on half-page framings |
| 66 | Human vs OCR labels | `scripts/human_vs_ocr.py [folders]` | built | 650 rated eval_ok photos: Spearman 0.68. A perfect "human-like" predictor would score 0.161; our models score 0.117–0.129 on these photos. Errors concentrate where OCR and humans disagree (top quintile 0.17–0.19 vs 0.07–0.11), with corr(error, OCR − human residual) ≈ −0.6. Tables score lower than humans expect, prose and receipts higher: the OCR's response to layout is part of the label |
| 67 | Cost of the wrong split | `split.column` | existing | lab |
| 68 | Leave-one-out ablation of a config | `scripts/ablate.py <config>` | built | writes `configs/ablate/<name>/minus_<key>.yaml`, one per switch that differs from the defaults |

## Paused

| # | Why | What it would take |
|---|---|---|
| 4 | a rules question, not work: see A | an answer from the course staff |

## Licences (T36)

Only weights whose licence allows commercial use:

| Model | Licence | Allowed |
|---|---|---|
| DINOv2 (timm, `*.lvd142m`) | Apache-2.0 | yes (in use) |
| ConvNeXt (`*.fb_in22k*`) | Apache-2.0 | yes (proxy) |
| DINOv3 (timm `*.dinov3_lvd1689m`, `vit_*_dinov3*`) | DINOv3 License (Meta): commercial use allowed, with use restrictions | yes |
| C-RADIOv2 / v3 (`nvidia/C-RADIO*`) | NVIDIA Open Model License: commercial use allowed | yes |
| RADIO, E-RADIO (no C-) | NSCL, non-commercial | **no** |
| DiT (`microsoft/dit-*`) | none stated on the model card | **no**, unless verified |

## Explicitly bad, with the likely reason

| Idea | Where | Why we think it hurt |
|---|---|---|
| Blur / jitter / noise augmentation | labs, row 26 | they change the quality the label measures, so the augmented photo's label is wrong |
| Choosing the epoch on the reported fold (`select: best`) | lab 4 | it peeks at the validation fold and flatters the score |
| Second-round pseudo-labels | rows 25, 29 | the student copies the teacher's own errors back; P(better) 0.03 |
| Learned blend weights for two near-equal views | T63, today | the fold weights swing from 0.34 to 0.69: they fit noise |
| Isotonic calibration of the blend | T61, today | 4 folds × ~450 photos is too few for a step function; +0.0015 |
