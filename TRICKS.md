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
  [configs/defaults.yaml](configs/defaults.yaml); T49); the 6-fold
  combination runs (`configs/combo/`) use the fresh seeds 7, 8, 9.
- **Queue.** A queue file is worked through by `scripts/lane.sh` workers
  (detached with `setsid`, so they outlive the agent's session), from a
  frozen worktree, so edits to the working copy never touch a running
  experiment. Since 6 Dec evening: `logs/queue4.txt`, worktree `../snap-run4`
  (with the audit fixes), one worker per GPU. The older queues are stopped and
  their worktrees removed (`../snap-run3` on 6 Dec, 22:30). A disk
  guard (`logs/disk_guard_all.sh`) stops every queue under 0.8 GB free. A job started outside the queue (a test
  prediction, an all-data run) holds the GPU's lock (`flock -x
  logs/.gpu<N>.lock`, `logs/*.sh`), so it never shares a GPU with a heavy job.
  - Line kinds: `light` jobs share a GPU; `heavy` jobs (ConvNeXt) get it
    alone; `barrier` waits for all running jobs; a `cmd` line's output
    becomes new queue lines.
  - The workers keep waiting for new lines until `<queue>.stop` exists;
    `<queue>.log` records every finished line with its exit code.
  - The screen ends with `scripts/promote.py`, which queues the ConvNeXt
    confirmations of the survivors (rule: dropped only if rejected or ≥ 0.005
    worse), best first.
  - Lines run in order of start, not of finish: another worker may take the
    next line while a job is still running. A line that needs a job's output
    follows a `barrier`, or is a `cmd` that waits for the output's files
    (4 Dec: `promote.py --only T31_bins` ran 8 minutes before T31 finished).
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
  - "seed 42 only": decided early (staged testing); Δ is that seed against
    the reference's seed 42, so no P.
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

## Screen vs confirmation (5 Dec)

The SmallCNN screen did not predict the ConvNeXt result, in either
direction. Measured Δ single, SmallCNN → ConvNeXt:

| trick | SmallCNN | ConvNeXt |
|---|---|---|
| T12 textmap | −0.0127 (1 seed) | −0.0002 |
| T14 side features | −0.0126 | +0.0002 |
| T39 attention pool | −0.0061 | +0.0016 |
| T15 two streams | −0.0059 | −0.0050 |
| T03 SAM corners | +0.0014 | −0.0025 |
| T06 200 dpi | +0.0001 | −0.0023 |

The screen's gains were mostly fixes for the small network's weaknesses;
the two rectification gains appeared only with the strong one. So the
screen is a filter for broken or clearly harmful tricks, not a ranking, and
its drop rule (≥ 0.005 worse) may have dropped tricks that would help
ConvNeXt (T31, T32, T34). Not rerun: their mechanisms gave no reason to.

## Combination confirmed (5 Dec) and the chain after it

`configs/combo/c6_combo.yaml` (T15 two streams with the rectified page as
the second view, its corners from SAM (T03) at 200 dpi (T06), and T55
pseudo-labels on the test photographs) against
`configs/combo/c6_proxy.yaml`, on the 6-fold `group_strict` split with fresh
seeds 7, 8, 9 (data that played no part in choosing the tricks): 0.1067 vs
0.1148, −0.0081, 95% [−0.0108, −0.0054], P(better) 1.00; seed ensembles
0.1056 vs 0.1114. The parts were chosen on the 4-fold split; the sum of
their separate gains there (T15 −0.0050, T03 −0.0025, T06 −0.0023, T55
−0.0055) is −0.0153, so they overlap, as expected for three that all
change the page view.

The chain that followed (c7 v4 corners, c8 DINOv3, c9 bgaug on the photo view, c10 200 dpi, c9 with
a linear calibration) is EXPERIMENTS.md rows C0-C6, with per-fold scores; this file keeps the per-trick
verdicts. In short: v4 corners −0.0046, DINOv3 −0.0023, bgaug on the photo view −0.0012 (small, every
seed; fresh seeds running), 200 dpi on v4 corners +0.0002 (no effect), and two-model averages of these
alike models gain nothing.

## Test transfer (6 Dec)

What the public board says about the folds, from 13 submissions whose OOF predictions we have
(`EXPERIMENTS.md` leaderboard checks):

- **Plain OOF tracks the public score.** Fit public² = a + b·OOF² over the 12 older submissions:
  residual sd 0.0017, Spearman 0.96. The test's extra error, sqrt(public² − OOF²), is 0.066-0.075 for
  every model up to views11.
- **c9 is the exception:** public 0.12769, 0.0044 worse than its OOF predicts (extra error 0.082). Two
  known parts: its OOF is on the 6-fold split, about 0.002 more optimistic than 4-fold (c6_proxy vs
  proxy: 0.0019); and its test predictions follow its pseudo-label teacher: correlation with the views11
  submission 0.995 on test, 0.978 out of fold. Hypothesis: the pseudo-labels (1628 test photographs, as
  many as the labelled ones) pin the student's test predictions to the teacher's, so gains on the
  training pages barely reach the test. Test: c12 (no pseudo-labels). **Out of fold (6 Dec): c12 is
  better than c9**, 0.0959 vs 0.0987 (−0.0028, [−0.0057, +0.0001]; weighted −0.0069), slope 1.006 vs
  1.102: the student had taken the teacher's shrinkage. **Public: 0.11053** (c9 0.12769; predicted
  0.1197 ± 0.0020, a miss of −0.0092): the pinning hypothesis holds. The OOF→public fit was learned on
  pinned models and underrates unpinned ones; c19 and c12_all add unpinned points. **c19** (c12's config on
  4 folds, seeds 42/1/2; OOF 0.0982 ensemble, 0.1007 single) public **0.11222**, predicted 0.1187 ± 0.0035:
  again −0.0065, so the underrating of unpinned models is systematic, not c12's luck. c19 vs c12 out of
  fold: +0.0048 [+0.0017, +0.0082] (single), the 4-fold split's pessimism for this setup (2.5x the
  proxy's 0.0019; `public_fit.SIX_FOLD` now 0.0048). Public: c19 0.0017 behind c12, inside the board's noise. c12's nested linear map
  is near the identity (largest change 0.005), so its upload would test nothing: not uploaded.
- **Shrinkage.** c9's predictions are pulled to the mean (bias +0.19 below 0.2, −0.04 above 0.8); a
  linear map fitted on its OOF rows has slope 1.09-1.13 in every fold: OOF 0.0979 → 0.0971 (nested),
  public 0.12769 → **0.12233** (`configs/blends/c9_linear.yaml`, Kaggle 59452382). The README says why
  the public gain is 7x the OOF one: the test labels are more spread out (the constant scores 0.230 in
  CV, 0.280 on the public board), and shrinkage costs most at the extremes.
- **A test-like OOF.** Reweighting the training photographs so the constant scores 0.280 (w = 1 +
  6.03 (y − 0.748)²; or a tilt to low labels) ranks the submissions no better than plain OOF (residual
  sd 0.0019 / 0.0022), but predicts the calibration's public gain (−0.0044 / −0.0046 against −0.0054;
  plain −0.0008). So: plain OOF for models, the weighted OOF as a second view for calibration. The
  weighted fit gives slope 1.15 (OOF weighted 0.1070 vs 0.1075 for the plain fit's 1.10): not enough to
  switch on; the weight family is an assumption.
- Two-model averages with c9 (c8, c10, c7, views11) gain nothing out of fold (best: 0.7 c9 + 0.3
  views11, −0.0003).

## Second audit: leaks, selection and wiring (6 Dec, evening)

Read in the code and checked on the data; what was wrong is fixed and committed.

| check | finding |
|---|---|
| folds (`assign_folds`, group_strict) | no page and no photographer in two folds, 4- and 6-fold split (1841 photographs, 60 pages, 40 photographers) |
| training rows | the validation fold and a `drop_fold` never reach the training loader; input statistics from training rows only; the last epoch is kept (`select: last`), the validation score never picks weights |
| hand marks | `mask_final` (hand-marked) feeds only the training-time augmentation; a validation or test photograph is letterboxed without a mask. The rect view's corners come from the automatic SAM + ranker masks (`mask_sam_v4`) for train and test alike. Known optimism: the ranker was fitted on the marks of every training photograph, validation folds included: 96.8% right in sample vs 95.7% page-grouped, so about 1% of validation photographs get a better page than test would: the same in every C row |
| pseudo-labels | off in every queued run except c9_4fold and c15 (the end of the queue); they pinned the test predictions (c12: public 0.11053 vs c9 0.12769) |
| calibration, blends | each fold's linear map and blend weights fitted on the other folds only (`results.calibrated`, `Blend.oof`) |
| bootstrap | resamples whole pages (`compare.py`) |
| test predictions | each photograph on its own, eval mode, per checkpoint; the views read the test caches made the same way as train |
| **test_preds seeds (fixed)** | it averaged every checkpoint present, including a seed whose folds were not all done, and skipped a folder written before: a run that gains seeds (sweep stage 2) would have been uploaded with its old seeds. Now the seeds of the OOF (complete seeds) are used and recorded in the file, a changed set is predicted again, and `Blend.test` refuses a mismatch |
| **c17 layer decay (fixed)** | timm splits the ConvNeXt-T into 20 levels: 0.75 would train its stem at 0.4% of the top rate. 0.85 (4.6%) matches the ViT recipe (0.75 over 13 levels: 3%) |
| schedule, decay | the step count divides by `accum` (c13); norms and biases get no weight decay; SWA re-estimates BatchNorm on training photographs |
| test-spread weights | 6.03 comes from the README's constant scores (staff-published, CV 0.230 / public 0.280), not from our uploads; used to weight OOF and, in c18, the training loss |
| selection | the sweep picks among ~8 settings on the same 60 pages: a winner gets fresh seeds, and the public board (a few uploads) is the outside check. The OOF->public fit was learned mostly on pinned uploads: its predictions for unpinned models are too pessimistic (c12: −0.0092) until c19 and c12_all add points |
| **third audit (22:00-22:40)** | new configs (c13, c14, c17, c22) built and run on one real two-view photograph (CPU); lr groups as intended (ViT 1.6e-6 to 5e-5, head at the top rate). c22 is row 30's DINOv2 recipe plus the two views and bgaug, without pseudo-labels. Caches complete and not stale (no prebuilt letterbox tables exist). The 47 eval_ok = 0 photographs (long side 1024) have no test counterpart (every test photograph is 2048 px). `test_preds` now refuses a fold whose checkpoints are not the OOF's seeds. ruff over all scripts: 20 old findings, the loop closures in rectify/page_mask/build_tables run inside their own iteration (not bugs). **Staged thresholds re-checked:** c19's seed sd is 0.0038, so stage 2 of the sweep and backbones rejects at ≥ 0.008 (was 0.004 / ≥ 0.002 promote) |

## Hyperparameter sweep (from 6 Dec)

The recipe's settings were inherited, not tuned for the DINOv3 ConvNeXt-T: its learning rate was tried at
1e-4 (did not train) and 2e-5 (T36) only; epochs, stochastic depth and layer decay never. Successive halving
on c19 (no pseudo-labels, 4 folds), one change per config (`configs/combo/h*.yaml`, `models/combo/sweep/`):

- **Stage 1:** seed 42 only (`run.py --seeds 42`, about 35 min each), paired with c19's seed 42: lr 1e-5
  and 4e-5, 18 epochs, drop_path 0.2; layer decay 0.75 and SWA are c17 / c16.
- **Noise:** c12's seeds differ by up to 0.004 (0.0934, 0.0973, 0.0969; sd 0.002); c19's by up to 0.007
  (42: 0.0975, 1: 0.0997, 2: 0.1048; sd 0.0038, seed 2 lost on fold 2). One seed shows only large effects,
  and c19's seed 42 is its best, so stage 1 only removes failures (fold 0 ≥ 0.015 worse); every setting
  that survives goes to stage 2 (revised 22:40, after c19; the first rule promoted at ≥ 0.002 better, inside
  the noise). The direction of a winner gets one more step (e.g. lr 6e-5 after 4e-5).
- **Stage 2:** seeds 1 and 2 in the same folder (rerun without `--seeds`; queued after c21), stopped after
  seed 42 only if it is ≥ 0.008 worse than c19's (about 1.5 sd of a seed difference); decided by compare.py's
  page bootstrap on three seeds paired with c19's. Winners are combined and confirmed once more.
- The other backbones (c14 ViT-B, c13 ConvNeXt-S) get their own lr sweep only if their first seed is within
  about 0.005 of c19: their recipes are borrowed too (c14: the DINOv2 ViT's lr 5e-5, layer decay 0.75).
- **Results, 7 Dec (seed 42 against c19's 0.0975, page bootstrap, `logs/_s42.py`):** lr 1e-5 +0.0049
  [+0.0012, +0.0083], lr 4e-5 +0.0036 [+0.0011, +0.0066], 18 epochs +0.0004 [−0.0025, +0.0033], drop_path 0.2
  +0.0071 [+0.0029, +0.0114]. The lr 2e-5, 15 epochs, no drop path recipe stands; drop_path's stage 2 was
  removed from the queue, the lr stage 2s were already running, 18 epochs gets its stage 2. Staged rejections
  after seed 42: c17 layer decay 0.85 +0.0130, c18 test-spread weights +0.0168 (fold 0), c21 photo view only
  +0.0169, c27 rating + defect aux targets +0.0110. Three seeds against c19 (`compare.py`): c16 SWA +0.0026
  [+0.0014, +0.0040] (worse); c23 training-time flips −0.0018 [−0.0041, +0.0004], with test-time flips +0.0000
  against c19 with them (the two do the same job); c24 whole photograph when unsure −0.0010 [−0.0024, +0.0005];
  c25 masks v5 −0.0009 [−0.0027, +0.0009]. None is outside the noise. **c14 (DINOv3 ViT-B) on three seeds:**
  0.0990 (seed 42 was its worst), with the four flips 0.0965 vs c19 with them 0.0987: −0.0022 [−0.0063,
  +0.0018], calibrated −0.0049 [−0.0092, −0.0008]. c26 (rect 1086 x 768) ran out of memory; requeued with
  gradient checkpointing.
- **New bases, 7 Dec (user):** every trick that held or is kept goes in, on both backbones: c28 = c14 (ViT-B, the
  new base) and c29 = c19 (ConvNeXt-T), each with masks v5 plus the whole-photograph fallback (`rect_v5_p05`: 9
  train / 3 test photographs), training-time flips and the four test-time flips; against c14 + flips and c19 +
  flips. The background augmentation and its page turns are in both already. `logs/gate_sweeps.py` (a queue
  `cmd` after a barrier) queues each model's sweep only if its run is not clearly worse (95% interval not above
  zero; inside the noise holds): ViT-B lr 3e-5 / 8e-5 and layer decay 0.65 / 0.85 (its lr 5e-5 and decay 0.75
  were DINOv2's); ConvNeXt-T lr 3e-5, drop_path 0, 18 epochs (what c19's sweep left open).
- **Results and the second bases, 7 Dec (3 seeds, `compare.py`):** c29 vs c19 + flips 0.0980 vs 0.0987, −0.0008
  [−0.0024, +0.0009], calibrated −0.0001, ensemble 0.0963 vs 0.0970. On c19: h3 18 epochs −0.0007 [−0.0029,
  +0.0014], calibrated −0.0008; c26 rect view 1086 x 768 −0.0009 [−0.0026, +0.0008], calibrated −0.0016
  [−0.0033, +0.0001]. All inside the noise; the user keeps both (small wins count; overfitting kept in view): c32 =
  c29 + 18 epochs + the A4 rect view, c33 = c28 + the same (1088 x 768 for the 16 px patch, `dynamic_img_size`),
  against c29 and c28. Both were picked on these folds after about ten tries, so the gain c32/c33 show is
  optimistic (winner's curse); each must not be worse on the calibrated score. The sweeps move onto them (h32,
  h33; 18 epochs is no longer a sweep).
- **8 Dec.** c33 (c28 + 18 epochs + rect 1088 x 768) 0.0923 vs c28 0.0969: −0.0047 [−0.0073, −0.0025], the best single
  model (ensemble 0.0914). c34 (c32 on the out-of-fold views) +0.0005 [−0.0004, +0.0014] against c32 on the same views:
  the out-of-fold views do nothing (c30 −0.0005), not carried to the ViT. c35 (photo view 1024 px) +0.0028 [+0.0019,
  +0.0038]: worse. h32 lr 3e-5 +0.0017 [+0.0003, +0.0031]: worse. Sweeps now stop after seed 42 at +0.003 (user: stop
  the bad ones). Next: c36 (rect view 1448 x 1024).
- **T52 nested check (8 Dec, `logs/_nested.py`):** on validation folds 0 and 1 of the 6-fold split (20 pages, 706
  photographs), c12 trained on all five training folds (seed 7) 0.1005, its three seeds averaged 0.0994; the mean of the
  five drop-fold models (each on four folds, seed 7) 0.1060, one of them alone 0.1145. Drop-fold ensemble minus the
  three full-data seeds: +0.0066 [+0.0023, +0.0112]. More pages beat more models; the drop-fold models also take
  fewer optimiser steps (same epochs, fewer photographs), part of the same cost. So the final models are trained on
  every photograph: c32_all and c33_all (`logs/all_data.sh`, seeds 42 1 2; no OOF, judged by their fold versions).
- **T55 audit, again (8 Dec):** `teacher_fold` refuses a student fold that spans teacher folds, the 4-fold student and
  teacher share `group_strict` 4, and `Blend.fit_all(exclude_fold)` fits weights and calibration without the
  student's fold: no path from a student's validation labels to its pseudo-labels. views11_cal: spread 0.224 → 0.255,
  range [0.079, 0.998]. The pipeline is sound; the teacher was the problem (views11 OOF 0.1031, weaker than every
  current student). c15 (views11_cal on c9_4fold) is retired: its base is three steps behind. c37 = c32 with
  pseudo-labels from the c32 + c33 calibrated blend (`pseudo/c32c33_cal`, teacher 0.0882 vs student 0.0939).
- **8 Dec, afternoon and evening.** h33 lr 3e-5 (ViT): +0.0059 after seed 42, rejected (lower lr hurt both families).
  c36 (rect 1448 x 1024) on three seeds +0.0012 [−0.0001, +0.0024], calibrated +0.0007, ensemble 0.0938 vs 0.0928:
  dropped (with c35, a larger input does not help at this scale). c39 brightness (T19): no effect shown. **Determinism:**
  c32 fold 0 seed 42 trained again (`c32_rerun`, same GPU and code) gave bit-identical predictions, so a seed's run
  repeats exactly; differences between configs at one seed are the change plus its knock-on effect on the random draws,
  not run-to-run drift. The code of 9536435 + 25329bd (T56, fp16, init_backbone, NaN guard, ruff) retrained c32 fold 0
  seed 42 bit-identically (`c32_newcode`, legacy check), so `snap-run4` and the 3070 were updated mid-queue. Queued: c37 pseudo-labels (running), c38 and c40 (24 epochs, both families), c42 (T12 mask
  channel), the h33 sweeps; h32 drop-path 0 moved to the RTX 3070 (batch 8 x accum 2, `c32_cnx_all2_b8`), which also
  trains c32 all-data seeds 3-5. T56 pretraining and C-RADIO-B (third family, T36) on Kaggle's T4s.
- **T64 stacking (8 Dec, `logs/_stack.py`), nested by fold on c32 + c33 out of fold:** the 50/50 mean with its linear
  map 0.0882; ridge on the two predictions 0.0886; ridge + the page ranker's p and the models' disagreement 0.0884;
  boosted trees on the same 0.0905. Nothing beats the fixed blend; stacking is dropped. c22 (DINOv3 blend weight 0.01,
  0.0885 vs 0.0884) and c9_4fold were removed from the queue (user).

## Audit of the applied tricks (6 Dec)

Each trick in or near the recipe, checked against how the method is meant to be used. Measurements are
from this session's files.

| trick | check | finding | action |
|---|---|---|---|
| T54/T55 pseudo-labels | teacher per fold never saw the student's validation pages (`teacher_fold`) | correct. But the targets are the teacher's raw, shrunk predictions (views11 OOF slope 1.093), and students copy it: slope 1.047 → 1.106 (c6_proxy → c6_combo), 1.046 → 1.081 (rows 11 → 17). Distillation targets should be calibrated estimates. And the teacher (views11, OOF 0.1031) is now weaker than the student | **fixed**: `pseudo/views11_cal`, the teacher's linear map fitted without the student's fold (`Blend.fit_all(exclude_fold)`); c15. c12 (none) beat c9 (raw) by 0.0028 OOF, slope 1.006: the recipe drops them (c19 confirms on 4 folds) |
| T47 SWA | averages epochs 9-12 | **not SWA**: the cosine takes the lr to ~0 there, so the average is the last epoch (hence −0.0001). SWA averages at a constant or cyclic rate | **fixed**: `train.swa.lr` floors the cosine; c16 |
| T61 calibration | fitted on 3-model OOF predictions, applied to 18-model test means | averaging more models compresses the test predictions by only 1.1% (sd 0.2109 vs 0.2087): the fitted slope transfers | none |
| T74 v4 corners | ranker fitted on the hand marks of all training photographs, validation folds included | in-sample right 96.8% vs page-grouped CV 95.7% (mean IoU 0.977 vs 0.975): no material optimism in the rect view's OOF | none |
| T36 DINOv3 | input statistics | the backbone's own `pretrained_cfg` mean/std, grey = the RGB mean (src/model.py) | none |
| T77 bgaug | label kept | page pixels and size unchanged (tests/test_bgaug.py); photo view only; pseudo-labelled test photographs augmented with their v4 masks | none |
| layer decay | used by the DINOv2 recipe (row 30), not on DINOv3 | untested on the current backbone; fine-tuning distorts pretrained features out of distribution (Kumar et al. 2022) | c17 |
| row 14 LP-FT | the probe's sigmoid saturated (train RMSE 0.336) | **invalid test** (a bug, not a result) | covered by c17 (same aim, no probe) |
| T9, T10, T31, T32, T34, T48 | rejected on SmallCNN only | **not evidence** for ConvNeXt (the screen does not transfer, "Screen vs confirmation") | T34 → its proper form, c18 (label-shift weights); T48 → flatness via c16; T31/T32 aim at shrinkage, now handled by calibration; T9/T10 not retried (cost) |
| T33, T40 | rejected after seed 42 at +0.005 | valid: 4.5x the one-seed Δ sd of 0.0011 | none |

**Metrics (6 Dec).** `scripts/compare.py` reports, beside the official RMSE: the **test-weighted** RMSE
(rows weighted 1 + 6.03 (y − 0.748)², so the training mean scores 0.280 as on the public board) and the
**calibrated** RMSE (each seed through a linear map fitted on the other folds), plus slope and Spearman.
Every final submission is calibrated, so the calibrated score is the deployment-faithful one; the
weighted one shows what the test's extremes add. On c8 → c9: RMSE −0.0012, weighted −0.0014,
calibrated −0.0009, all P ≥ 0.90.

### Small and no-effect tricks: what theory says for the test

The test is new pages, phones and rooms, with more spread labels. A trick can be flat out of fold and
still help there if its mechanism is about robustness, variance or the extremes. Kept for that reason,
cheapest first; each is measured out of fold first, and gets a public test only if it is not worse there:

| trick | OOF so far | why it could help on the test | plan |
|---|---|---|---|
| T59/T60 mirror (+ rot180 on rect) TTA | −0.0003 / −0.0013 (proxy) | averaging views cuts prediction variance, which is larger on unfamiliar inputs; no training | re-predicted on c9 tonight; one upload if not worse |
| T47 SWA, done right | −0.0001 (not SWA) | flat minima generalise under domain shift (SWAD) | c16 |
| layer decay / LoRA (T41) | LoRA +0.0001 | keeping pretrained features helps out of distribution | c17; LoRA only if c17 helps |
| calibrated pseudo-labels | – | removes the inherited shrinkage on the test pixels themselves | c15 |
| label-shift weights | – | trains for the test's label spread | c18 |
| T12 mask channel | −0.0010 (P 0.86) | says where the page is in a new room | after c15-c18, if time |
| T06 200 dpi, T71/T75 margin on v4 | +0.0002 / +0.0010 | no test-specific mechanism found; 200 dpi costs 13 GB and time | dropped |
| T70 paper-state features, T14 side features, EMA, T58 test-time adaptation, C-RADIO | 0 | the network already sees the outline; EMA is a weak SWA; adaptation has no regression theory; C-RADIO overfits | dropped (C-RADIO only as an ensemble member if time) |

### Worse tricks: why, and what they would cost publicly

Rough public effect = 0.76 x the out-of-fold Δ (slope of the OOF-to-public fit at our level); the Δ were
measured on the proxy, so these are estimates. None gets an upload.

| trick | OOF Δ | ≈ public | likely reason |
|---|---|---|---|
| T53 distillation (clean teacher) | +0.0082 | +0.006 | its gain was a leak; a clean teacher only adds its own errors |
| T40 intermediate-layer fusion | +0.0081 (1 seed) | +0.006 | early-stage features dilute the pooled head; no mechanism for this label |
| T73 same-page pairs | +0.0059 | +0.0045 | less diverse batches; the pair loss competes with the main one |
| T33 drop eval_ok = 0 | +0.0051 (1 seed) | +0.004 | those photographs still carry signal |
| row 38 quarter turns | +0.0051 | +0.004 | learning the invariance costs more than it gives with 60 pages |
| T25 C-Mixup | +0.0025 | +0.002 | mixing two photographs mixes the quality the label measures |
| T79 rect view without mirror/shift | +0.0024 | +0.002 | the augmentation regularises the strong model |
| T41 last-2-stage fine-tuning | +0.0024 | +0.002 | too few parameters adapt |
| T08 crop without warp | +0.0022 | +0.002 | loses the rectification that makes geometry free for the label |
| T72 equal page weights | +0.0021 | +0.0016 | resampling shows fewer distinct photographs |
| T39 attention pooling | +0.0016 / +0.0032 | +0.001-0.002 | avg+max already covers the worst region; attention overfits 60 pages |
| T61 isotonic, T63 learned blend weights | +0.0015 / +0.0008 | +0.001 | fitted steps and weights follow fold noise |
| T16 masked background | +0.0009 | +0.0007 | removes the framing context (distance, page size in the frame) |
| T26 blur / jitter, rows 16, 12 | large | – | they change what the label measures, or give a per-page shortcut |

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
| 3 | Rectify from the SAM mask quad | `scripts/rectify.py --corners sam` → `data/work/rect_sam` | built | −0.0025 (0.98) vs T02 | + | SAM gives the quad for 60% of train and 70% of test photos (Otsu: 25% / 45%). Uncertain or missing masks fall back to Otsu. ConvNeXt, 95% [−0.0050, −0.0000]; SmallCNN +0.0014 |
| 4 | Painted-out marker patches as corner cues | – | paused | – | | **Rules question.** The README allows "rectification from the page edges … the markers are gone, so there is no shortcut", and its allowed list "is exhaustive". Finding the marker patches recovers exactly that shortcut. Ask the course staff before building it. **Allowed (user, 6 Dec)** alongside the SAM page-edge reconstruction. Ceiling measured on c19's OOF: the automatic mask (mask_sam_v4) misses the hand-marked page (IoU < 0.9) on 59 of 1794 photographs, RMSE 0.1331 / 0.1158 / 0.1049 in IoU bands < 0.5 / 0.5-0.8 / 0.8-0.9 vs 0.0970 at ≥ 0.95; if all 59 scored like the rest, OOF 0.0982 → 0.0973 (−0.0009, an upper bound: hard photographs also defeat SAM). Low priority |
| 5 | Own page-corner network (no SAM at prediction) | – | not planned | – | | not needed: SAM at prediction time is allowed (user, 6 Dec: a generic segmenter, no text or layout detector) |
| 6 | Rectify at 200 dpi A4 (2339 × 1654) | `--height 2339 --format npy` → `data/work/rect200` | built | −0.0023 (0.99) vs T03 | + | the labeller's own scale; lossless npy, about 13 GB. ConvNeXt, 95% [−0.0041, −0.0005]; SmallCNN +0.0001 |
| 7 | Higher resolutions (rect 1288, photo 1092) | `cache_size`, `image_size` | existing | – | | paused after fold 0 (rows 45–47) |
| 8 | Crop to the page bbox, no warp | `--mode crop` → `data/work/crop` | built | +0.0022 (0.04) vs T02 | bad | the camera's own pixels; the longer side becomes the height. ConvNeXt, 95% [−0.0003, +0.0047] |
| 9 | Native tiles plus a global view, gated-attention MIL | `data.tiles: {size, k}` | existing | SmallCNN: rejected after fold 0 | bad | the tile attention is now sized for avgmax pooling (fixed today) |
| 10 | Tiles chosen by the black-hat text map | `data.tiles.score: blackhat` | built | SmallCNN: rejected after fold 0 | bad | `src/textmap.py`: pixel morphology, no detector |
| 11 | Sharpness-map input | `data.input: sharpness` | existing | – | | row 16: no |
| 12 | Extra channels: text map, page mask | `data.extra_channels: [textmap, mask]` | built | mask −0.0010 (0.86); textmap −0.0002 (0.60) | small + | the first conv's extra input weights start at zero, so the pretrained network is unchanged at step 0. ConvNeXt; 95% intervals include 0. textmap was −0.0127 on SmallCNN (1 seed): it fixed a weakness ConvNeXt does not have; 8 Dec: c42 = c32 + the mask channel queued (the photo view's SAM mask, the rect view's all page) |
| 13 | Colour vs grey | `data.channels` | existing | – | | rows 8, 34: no |
| 14 | Scalar side features into the head | `data.side_features: {files, columns, slog}` | built | +0.0002 (0.42) | 0 | standardised on the train rows after a signed log; `columns: null` means every numeric column. ConvNeXt; −0.0126 on SmallCNN |
| 15 | Two-stream photo + rect in one network | `data.views`, `model.streams: shared \| separate` | built | −0.0050 (1.00) | + | one image in: both views come from the same photograph. ConvNeXt, rect_sam view, 95% [−0.0081, −0.0022], ensemble −0.0055. In the 6-fold combination with the 200 dpi view |
| 16 | Background greyed out by the mask | `data.mask_background: {fill, margin}` | built | +0.0009 (0.23) | small − | ConvNeXt |

## B. Augmentation

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 17 | Mirror, shift, 180° / 90° turns | `augment`, `max_shift`, `rotate` | existing | – | | 90°: no |
| 18 | Page-aware background edit | `train.bgaug` | existing | – | | ConvNeXt yes, DINOv2 no |
| 19 | bgaug ablations (brightness off, …) | `train.bgaug.*` | measured (8 Dec) | c39 brightness 0.95-1.05 vs 0.9-1.1, c32 fold 0 seed 42: +0.0006 [−0.0017, +0.0027] | 0 | the README calls brightness jitter a label risk; halving it changed nothing measurable on one fold (single fold and seed: only large effects would show). The factor is one global gain over the whole photograph, page included; the background ops (gain/offset, blur, noise, flat) act outside the page mask only |
| 20 | Looser SAM mask checks | `page_mask_sam.py` flags, `data.use_uncertain_masks` | existing | – | | |
| 69 | SAM candidate chosen by a ranker learned from the hand marks | `page_mask_sam.py --ranker`, `scripts/sam_ranker.py` | built | masks, not RMSE: chosen right 92.2% → 97.5% of 1327 marked photographs (5-fold by page); the 140 marked bad: 30% → 79% | + (masks) | confident (p ≥ 0.9) 90.5% of train, 90.8% of test, against 64% / 74% by the checks; on photographs the checks call uncertain, the confident ones are right 95.8% (151 marked). `data/work/mask_sam_v3`: the T69 rect cache; superseded by the ranker refitted on all 1841 marks (v4, T74) |
| 70 | Paper-state features from the raw SAM outline (bends, torn / folded corners, holes, tilt) | `scripts/mask_features.py` → `data.side_features` | built | stacked on c6_combo's OOF: +0.0003, 95% [−0.0011, +0.0017] | 0 | they relate to the label (Spearman: bend −0.39, solidity +0.36) and weakly to c6_combo's residual (±0.17), but a 6-fold-by-page stack of prediction + features gains nothing over the prediction alone: the network already sees the outline. Not tried as a side input of the network |
| 71 | Margin around the rectified page | `scripts/rectify.py --margin` | built | 3%: −0.0027 (0.99), 95% [−0.0047, −0.0006]; 5%: −0.0018 (0.91), [−0.0047, +0.0008]; both vs T69 | + (3%)
| 74 | Rect corners from the ranker refitted on all 1841 marks, uncertain masks kept | `rectify.py --masks data/work/mask_sam_v4 --use-uncertain` | built | −0.0055 (1.00) vs T69, 95% [−0.0085, −0.0025]; −0.0103 vs T03 | +
| 72 | Equal weight per page | `train.sampling.page_power: 1.0` | built | SmallCNN −0.0005, 95% [−0.0024, +0.0014]; ConvNeXt +0.0021 (0.01), [+0.0002, +0.0039] | bad
| 73 | Same-page pairs, their label difference learned | `train.page_pairs: {pairs: 4, weight: 1.0}` (`src/tricks.py` PageBatches) | built | SmallCNN +0.0108 [+0.0047, +0.0170]; ConvNeXt +0.0059 (0.00), [+0.0029, +0.0091] | bad
| 74b | Whole photograph when the ranker is unsure | `rectify.py --min-p 0.5` → `data/work/rect_v4_p05`; c24 | built | queued (c24 vs c19, 3 seeds; also on the changed photographs) | | 6 Dec: the v4 pick misses the hand-marked page (IoU < 0.9) on 59 of 1841 training photographs (57 already have a hand-drawn polygon; for 51 no SAM candidate reaches IoU 0.9, so a better choice among candidates cannot fix them). The wrong picks are floor tiles, background corners and hands (contact sheets `data/work/labelstudio/bad59_sheet*.jpg`). c19 errs more there (RMSE 0.1331 at IoU < 0.5 vs 0.0970 at ≥ 0.95; ceiling −0.0009 overall). The ranker knows: p median 0.14 on the 59 vs 0.997. Page-grouped, p < 0.5 holds 41 of the 80 wrong picks and 21 of the 1761 right ones. Below 0.5 the rect view is the whole photograph: 51 train / 72 test photographs; every other corner identical to rect_v4_m0 (checked) |
| 80 | More SAM candidates: the point grid ("everything"), newer segmenters | `data/work/labelstudio/segcmp.py`, `bad59_grid.csv` | measuring | – | | 7 Dec: on the 59 photographs whose v4 pick misses the hand-marked page, a 16x16 grid of single-point prompts to SAM ViT-H (cached encodings) holds a candidate with IoU ≥ 0.9 for 57 (median 0.97); the pipeline's three prompts (text points, bright-region box, text box) for 8. So SAM can segment these pages; the prompts land on floor tiles and stone texture, which the black-hat text map takes for text (hypothesis). Running: SAM 2, SAM 2.1, HQ-SAM and SAM on the 59 and on 59 control photographs, same grid (all Apache-2.0; every weight loaded). SAM 2.1 is Meta's own update of SAM 2 (facebookresearch/sam2 README: "improved model checkpoints (denoted as SAM 2.1)", 29-30 Sep 2024; large: SA-V test J&F 79.5 vs 76.0, MOSE equal), not a third-party fine-tune. `logs/seg_v5.sh` (GPU 1): grid candidates with SAM 2.1, SAM 2 and SAM on the 1841 marks, a ranker for each, the best page-grouped CV builds masks v5 and rect_v5; then c25 = c19 on it **Segmenters, 7 Dec (`logs/segcmp_{a,b}.log`):** the grid's best candidate reaches IoU ≥ 0.9 on 57/59 failures with SAM 2, 56 with SAM 2.1, 57 with SAM; median 0.969-0.971 for all three, controls 56-57/59. Candidate quality is the same for the three; HQ-SAM 3/59 (median 0.74), probably a misuse of its HQ output rather than the model, not pursued. **Rankers on grid candidates, 5-fold by page (`logs/seg_v5_ranker_*.log`):** SAM 2.1 picks right 0.983, SAM 2 0.979, SAM 0.976, against v4's 0.957: the gain is the grid, the segmenter adds at most 0.007 (13 photographs, not separated from noise). SAM 2.1 builds masks v5 |
| 75 | v4 corners with a 3% margin | `rectify.py --margin 3` → `data/work/rect_v4_m3` | built | +0.0010 (0.18) vs T74, 95% [−0.0012, +0.0030] | 0 | the margin helped the v3 corners (T71) but not the better v4 ones. Hypothesis: it made up for corners that cut into the page |
| 76 | Page turned and moved only, background as photographed (SmallCNN A10) | `train.bgaug.background.p: 0` | built | −0.0001 (0.52) vs proxy, 95% [−0.0029, +0.0025] | 0 | ConvNeXt, hand-marked masks (`data.mask_dir: mask_final`) |
| 77 | Full page-aware augmentation (SmallCNN A06, EXPERIMENTS row 43) | `train.bgaug` as row 43 | built | −0.0030 (1.00) vs proxy, 95% [−0.0056, −0.0007] | + | ConvNeXt, hand-marked masks. On SmallCNN it was +0.0015 and the move-only variant (T76) the best: the screen ranked them the other way round. DINOv2 gained nothing from it (EXPERIMENTS row 46): c9 tests it on DINOv3 |
| 78 | DINOv3 ConvNeXt-T on the rect view alone | `model.name: convnext_tiny.dinov3_lvd1689m`, lr 2e-5 | built | −0.0013 (0.79) vs T74, 95% [−0.0049, +0.0019] | 0 | on the photo view it was −0.0039 (T36); in the combination c8 −0.0023 |
| 79 | Rect view without mirror and shift (SmallCNN R04) | `augment: none`, `max_shift: 0` | built | +0.0024 (0.01) vs T74, 95% [+0.0005, +0.0044] | bad | SmallCNN −0.0032 on fresh seeds; ConvNeXt the reverse. The rect view keeps mirror, shift 16 and 180° turns |
| 81 | Cross-family blend: DINOv3 ConvNeXt-T (c19) + DINOv3 ViT-B/16 (c14), equal weights | `logs/_pair.py`, `logs/after_c14.sh` | measuring | −0.0035 [−0.0063, −0.0013] vs two c19 seeds | + (1 seed) | 7 Dec, seed 42 only, at equal size: c19 s42 + c14 s42 0.0935 vs c19 s42 + c19 s1 0.0970 / + s2 0.0991 (page bootstrap). c14 alone 0.0997 vs c19 0.0975 (+0.0022, inside the noise); c22 (DINOv2 ViT-B) blends for −0.0015 [−0.0037, +0.0005], c13 (ConvNeXt-S) alone +0.0036. One seed of one of three candidates: c14 seeds 1 and 2 moved to the front of the queue, then its four-flip re-prediction and test predictions (`logs/after_c14.sh`) |
| 82 | Training pages picked out of fold | `scripts/sam_ranker.py --oof group_strict 4`, `logs/oof_masks.sh` → `data/work/rect_v5oof_p05`; c30 | built | – | | 7 Dec (user): the v5 ranker was fitted on the training photographs' own marks, so their pages are picked better than a test photograph's. One ranker per fold of the model's split, each training photograph picked by its fold's: 262 of 1841 picks change, mostly between near-equal candidates; right 0.989 → 0.984 (by the eval candidates' IoU); below p 0.5 (whole photograph) 9 → 19. Test views unchanged. c30 = c29 on these views, against c29 re-predicted on the same validation views (`models/combo/c29_oofeval`), so both are scored on the same inputs. Expected effect small: about 10 photographs |
| 82b | Torn pages, corrected marks, masks and views v6 | `logs/_hand9.py`, `_handall.py`, `_torn.py`, `_tornness.py`, `_rect_v6.py`; `data/work/mask_final3`, `rect_v6_p05`, `sam_ranker_s21g2.pkl` | built | – | | 10 Dec (user). 15 training marks redrawn (14 changed; ph_e3f54f71 kept "good"). Ceilings with the c32 + c33 fold models: views warped from the hand marks on the 9 low-p photos 0.2198 → 0.2104; on all 85 views off the marks (IoU < 0.9) 0.1202 → 0.1216; on all 27 torn/folded pages 0.1301 → 0.1314 (whole OOF 0.08773 → 0.08776): the outline is not what costs on torn pages, the model overrates them (+0.14 below 0.2, +0.20 at 0.2-0.4). Ranker refitted on the new marks: 98.3% right by page, as v5; re-picking v5's p < 0.5 photos changes 2 training views, no test view. A torn-page acceptance rule (SAM score ≥ 0.95, text ≥ 0.4) separates 6 of 10 right low-p picks from 5 of 6 wrong, but on 16 photos and with no score to gain: not used. Tear measure (1 − raw mask / hull) as a correction: −0.0005 weighted, flat plain, with a constant (logs/_tornness.py): to test inside the final correction. **Decision (user): `mask_final3` (hand marks on train, SAM v5 on test; mask_final had v4) and `rect_v6_p05` for every run after the c62/c63 seeds.** Then (user) the torn-page rule applied anyway: `rect_v7_p05` (`logs/_rect_v7.py`) = v6 + ph_973e811e and ph_9e10e41b warped from their SAM pick (4 training views differ from v5, no test view); `mask_final4` = a hard-linked copy of mask_final3 (the rule decides the view, not the mask). Checked (user: throw it out if it segments badly, `logs/_v7_check.py`, `logs/plots/outlines/v7_changes.jpg`): the rule's picks match the hand marks (IoU 0.945, 0.924), but the four-corner fit puts a corner in the tear, so the views keep only 0.915 and 0.886 of the hand-marked page (300 normal sam_quad views: median 0.995, 5th percentile 0.934); the whole-photograph fallback shows those pages whole. **Rule rejected, rect_v7_p05 and mask_final4 deleted. Final: `mask_final3` + `rect_v6_p05`** (its two re-picked views keep 0.996 and 0.983 of the page). Then reversed (user): the rule touches no test view (both test candidates fail it), so the cut views only act as two training examples, and the fold models already predict those two photos better from them (0.562 → 0.534, label 0.499; 0.197 → 0.194, label 0.000). **Final (rebuilt, identical): `mask_final4` + `rect_v7_p05`**, through the new bases `configs/combo/c64_cnx_data7.yaml` and `c65_vitb_data7.yaml` (c32 / c33 with only `data.mask_dir` and the rect view's `work` changed; checked: unchanged photographs load byte-identical inputs, test inputs unchanged) for every run after the c62/c63 seeds. Last (user, 03:20): ph_e3f54f71 re-marked bad (12 points): `mask_final4` rebuilt from the 15 corrections (only that training mask changed; test masks SAM v5). The ranker refitted with it (`sam_ranker_s21g3.pkl`, 98.1% right by page vs 98.3%) would flip one view decision, ph_13d70e25 (p 0.51 → 0.44, back to the whole photograph), a threshold-level change on a photograph whose rectified view keeps 0.996 of the page and predicts better (0.719 → 0.843, label 0.893): `rect_v7_p05` kept as built. c61 dropped from the queue (user). |
| 82c | Final page data v8 (user: one pipeline for every photograph) | `logs/build_v8.sh`, `logs/_rect_rule.py`; `data/work/mask_sam_v8`, `rect_v8_p05`, `mask_final5`; bases `configs/combo/c70_cnx_data8.yaml`, `c71_vitb_data8.yaml` | built | – | | 10 Dec 03:26-03:48: SAM 2.1 + 16x16 grid on all 3469 photographs, picked by sam_ranker_s21g3 (fitted on all 15 corrected marks; 98.1% right by page vs v5's 98.3%), whole-photograph fallback below p 0.5 (train 10, test 5), torn-page rule (train 2: ph_973e811e, ph_9e10e41b; test 0); bgaug masks: hand marks on train, v8 on test. Against v5: corners moved > 2 px on 170 train (median 8 px) and 210 test views (median 4 px), method changed on 12 / 6. On the 170 changed training views against the hand marks: page kept median 0.995 → 0.993, background 0.002 → 0.003; 14 a little better, 39 a little worse (the refitted ranker breaks near-ties differently). Kept as the final data (user). c64/c65 and v7 superseded; every run from here on is on c70/c71.; 10 Dec (user): rect_v8h_p05 = v8 with three training views fixed (ph_e3f54f71, ph_4ca86d83 rectified from their trusted mask; ph_c3ef643a, whose mask touches the photo edge, takes its v5 view), logs/_fix_views.py; test views unchanged; for the final all-data teachers only (3 of 1841 photos: no fold test possible) |
| 83 | Views augmented together; test-time flips drawn apart | `train.match_views`, `predict.tta: [cross]`; c31, `logs/after_c31.sh` | built | – | | 7 Dec (user): test-time flips flip both views together, training flipped each view on its own. `match_views`: one draw of the flips for all views, and the rectified view turns upside down when the photo view's page was turned past 90 degrees (exact turns only: any other angle would shrink or crop a page that fills its frame, T77's size rule). Hypothesis against it: each view is pooled to one vector before they meet, so the head cannot see whether their orientations agree; independent draws give 16 flip pairs instead of 4. `cross`: all 16 pairs at test time (4^n passes). c31 = c29 + match_views; c29 and c31 each re-predicted with cross. Default draws unchanged (tests/test_views.py). The worktree is brought to HEAD at a barrier first (`logs/sync_t83/`): its evaluate.py predated vflip, which c28/c29 need |
| 21 | Another photo's background | – | not planned | – | | |
| 22 | bgaug on the native / rectified caches | `data.page_mask: sam \| full \| none` | built | +0.0007 (0.15) vs T02 | small − | rectified pages: `full`, the whole image is page. ConvNeXt |
| 23 | Synthetic damage with an analytic label | `train.damage` | existing | – | | rows 39–40: no |
| 24 | Mild perspective of the whole photo | `train.bgaug.perspective: {p, strength}` | built | +0.0001 (0.46) | 0 | the page area is kept, so the pixels per character change little. ConvNeXt |
| 25 | C-Mixup | `train.mixup: {p, alpha, sigma}` | built | +0.0025 (0.05) | bad | mixes photographs with similar labels. Mixing blends quality itself, so this is a likely label risk. ConvNeXt, 95% [−0.0004, +0.0053]: likely as feared: mixing blends the quality the label measures |
| 26 | Blur / jitter / noise | `augment: blur \| jitter` | existing | – | **bad** (labs) | changes the very quality the label measures |

### Augmentation sweep on SmallCNN (5 Dec)

`configs/aug_small/`, each one change from `proxy_small` (mirror, shift 16 px, 12
epochs; single 0.1960, seed sd 0.0033), 3 seeds x 4 folds; Δ single with the page
bootstrap. Seeds are paired: a seed's Δ varies far less than its RMSE.

| run | change | Δ | 95% |
|---|---|---|---|
| A01 | no augmentation | +0.0057 | [+0.0029, +0.0086] |
| A02 | mirror only, no shift | +0.0041 | [+0.0024, +0.0057] |
| A03 / A04 | shift 32 / 64 px | −0.0013 / +0.0005 | within noise |
| A05 | 180° turns | +0.0009 | within noise |
| A06 | bgaug as row 43 (hand-marked masks) | +0.0015 | [−0.0017, +0.0046] |
| A07 | A06 without brightness | −0.0002 | within noise |
| A08 | A06, mask grown 5% | +0.0018 | within noise |
| A09 | A06, background edit only | +0.0024 | [−0.0004, +0.0051] |
| A10 | A06, turn and move only (background as photographed) | **−0.0036** | [−0.0063, −0.0009] |
| A11 | A06 + perspective | +0.0007 | within noise |
| A12 | A06 on the first-round masks (40% uncertain: no edit) | −0.0025 | [−0.0052, +0.0000] |
| A13 | A06 stronger | +0.0040 | [+0.0002, +0.0076] |
| E01 | 20 epochs | **−0.0062** | [−0.0088, −0.0036] |

The shift matters, its size does not; editing the background tends to hurt the
small network and moving the page helps (A09 vs A10; A12 edits fewer photographs
than A06). A10, the best of 13, on fresh data (F01 vs F00, 6 folds, seeds 7-9):
−0.0018, 95% [−0.0040, +0.0004], P 0.94: half the sweep's estimate, the winner's
curse; ConvNeXt (T76) decides. E01: the SmallCNN is under-trained at 12 epochs (the
ConvNeXt was not: EXPERIMENTS row 44).

Rect view (v4 corners, 3% margin; reference R00 = mirror, shift 16, 180° turns,
single 0.1753, −0.0207 against the photo view): R04 without mirror and shift
**−0.0034** [−0.0059, −0.0007], all seeds better; R01 without the turns −0.0015,
R02 / R03 shift 0 / 32 within noise. R04 on fresh data (F03 vs F02, 6 folds, seeds 7-9): −0.0032, 95% [−0.0054, −0.0011], P 1.00: it holds. Hypothesis: the rectified page already sits where the labeller's page sat, so moving or mirroring it only adds variation the label never had. ConvNeXt: T79, +0.0024: does not transfer; the hypothesis fails on the strong model.

E02 (A06 at 20 epochs) vs E01 (20 epochs): +0.0012 [−0.0020, +0.0046]: the background augmentation does not need longer training on SmallCNN.

Transfer to ConvNeXt (T76, T77, T79): none of the sweep's three findings held. The
move-only winner (A10) gave nothing, the full augmentation it ranked below gave
−0.0030, and the rect view without augmentation got worse. Augmentation is
decided on ConvNeXt: T77 on the photo view, T17 settings (mirror, shift 16, 180°
turns) on the rect view.

## C. Targets and losses

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 27 | MSE / Huber / BCE | `train.loss` | existing | – | | Huber and BCE: no |
| 28 | Auxiliary targets | `train.aux` | existing | – | | row 12 on ConvNeXt |
| 29 | Ranking loss on synthetic damage | `train.rank` | existing | – | | rows 15, 19: no |
| 30 | Pairwise rank / PLCC loss on real labels | `train.extra_losses: {pair_rank, margin, plcc}` | built | pair_rank −0.0004 (0.68); plcc +0.0000 (0.49) | small + / 0 | ConvNeXt |
| 31 | Bins head (softmax, expectation) | `model.head: {kind: bins, n_bins, sigma}` | built | SmallCNN +0.0052 (0.02) | bad | dropped at the screen (≥ 0.005 worse); its first run crashed on a bf16 decode, fixed 4 Dec |
| 32 | Target transform | `train.target: {transform: sqrt \| log, k}` | built | SmallCNN: sqrt +0.0076; log rejected after fold 0 | bad | the breakdown shows strong shrinkage: bias +0.19 for usability < 0.2, −0.05 above 0.8. the shrinkage is real (T65) but a transform does not fix it |
| 33 | eval_ok handling | `train.sampling.eval_ok0` (0 = drop, 1 = as now) | built | +0.0051, seed 42 only | bad | ConvNeXt, rejected after seed 42. Hypothesis: the eval_ok = 0 photographs still carry usable signal |
| 34 | Sample weights: rare labels, test-likeness | `train.sampling: {label_power, adv_power, adv_file}` | built | SmallCNN: label +0.0106, adv +0.0064 | bad | `adv.csv`: the test set is almost perfectly separable (T57), so there are few test-like train photos to up-weight. dropped at the screen |

## D. Architecture

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 35 | Any timm backbone | `model.name`, `timm_kwargs`, … | existing | – | | |
| 36 | Commercially licensed backbones | `model.source: hf`, `model.name` | built (DINOv3 via timm; C-RADIO via HF, `einops` and `open_clip_torch` added to the image) | DINOv3: failed to train at lr 1e-4; at 2e-5 −0.0039 (0.98), 3 seeds; C-RADIO-B +0.0041, 3 seeds, 95% [−0.0020, +0.0103] | DINOv3 small +; C-RADIO 0 | Licences, details under "Licences" below. DINOv3: DINOv3 License, commercial use allowed. C-RADIO: NVIDIA Open Model License, commercial use allowed. DiT: no licence stated, excluded. RADIO / E-RADIO without the C-: non-commercial, excluded. DINOv3 at lr 1e-4: the features collapse within ~30 steps (constant predictions; overfit check of 16 photos, 5 Dec); at 2e-5 it learns, rerun as T36_dinov3_lr2e5 with a 2e-5 control arm. C-RADIO trains (train RMSE 0.05) but overfits; its interval [−0.0009, +0.0127] includes 0, so its other seeds run (requeued 5 Dec with `--force`: the saved config only lacked the new `split.drop_fold: null`). DINOv3 at 2e-5 against the proxy at 1e-4: 0.1128 vs 0.1167, 95% [−0.0082, −0.0001]; this changes the backbone and the learning rate. The control, the proxy's ImageNet ConvNeXt at 2e-5 (T36_lr2e5), is worse than at 1e-4: +0.0084, 95% [+0.0037, +0.0128] (rejected after seed 42). So the gain is the DINOv3 backbone's, each backbone at a learning rate that works for it: −0.0039 against the proxy, P 0.98, the interval just short of 0; 8 Dec: C-RADIO-B was only judged alone (on the 5 Dec recipe); as a third family its errors may overlap less with the two DINOv3 models (error correlation 0.82), so it runs on the current recipe on Kaggle's T4s after the T56 test (user) |
| 37 | Other families (ConvNeXt V2, Swin, …) | config only | existing | – | | |
| 38 | avg / avgmax / GeM | `model.pool` | existing | – | | avgmax kept (row 11); 10 Dec head check (c72 fold 0, 4 photos): on the ViT the max runs over all tokens, so 21-30% of channels take their max from the 5 prefix tokens (CLS + 4 registers), shifting the max half by ~0.11-0.15 against a typical 0.74-0.84; the mean is unaffected (0.0007). Same at training and prediction, so consistent; patch-only max untested. ConvNeXt pooled features are O(1-3), no scale issue |
| 39 | Gated / text-weighted attention pooling | `model.pool: attn \| textattn` | built | attn +0.0016 (0.22); textattn +0.0032 (0.07) | small − / bad | the attention starts as a plain (text-weighted) average. ConvNeXt; attn was −0.0061 on SmallCNN |
| 40 | Intermediate-layer fusion | `model.layers: [-2, …]` | built | +0.0081, seed 42 only | bad | earlier stages pooled and concatenated (`forward_intermediates`). ConvNeXt, rejected after seed 42 |
| 41 | LoRA / last-n fine-tuning | `model.finetune: {mode: lora \| last_n, rank, alpha, last_n, targets, train_norms}` | built | lora +0.0001 (0.47); last2 +0.0024 (0.05) | 0 / bad | own LoRA (no peft); ConvNeXt-T LoRA: 0.55 M trainable parameters. ConvNeXt |
| 42 | Ridge / SVR / kNN on frozen embeddings | `scripts/embed.py` → `scripts/frozen_head.py` | built | – | | writes standard `_val.csv` and test predictions, so blends take it as a member |

## E. Training

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 43 | AdamW, layer decay, warmup, cosine | `train.*` | existing | – | | layer decay kept; it now works with separate streams; warmup 0.1 never tuned: 8 Dec h32_wu02 / h33_wu02 (warmup 0.2, seed 42 staged at +0.003) queued after c42 |
| 44 | Muon | `train.optimizer: muon` | existing | row 18: 0.1200 vs 0.1162 (AdamW) | bad | dropped for good 8 Dec (user): DINOv3 was pretrained with AdamW, and fine-tuning with a mismatched optimizer is consistently worse ("Can Muon Fine-tune Adam-Pretrained Models?", ICML 2026, arXiv 2605.10468); NorMuon / AdaMuon report pretraining gains only. Its update suits 2D matrices, not ConvNeXt's depthwise kernels |
| 45 | LP-FT | `train.lp_epochs` | existing | – | | no |
| 46 | EMA | `train.ema` | existing | – | 0 | rows 55–56: a cosine to zero already ends with small steps |
| 47 | SWA | `train.swa: {start}` | built | −0.0001 (0.71) | small + | BN statistics are recomputed; not combined with EMA or `select`. ConvNeXt, 95% [−0.0004, +0.0003] |
| 48 | SAM optimizer | `train.sam: {rho, adaptive}` | built | SmallCNN: rejected after fold 0 | bad | two passes per step (about 2× the cost); needs `accum: 1` |
| 49 | Seeds inside one config | `seeds: [42, 1, 2]` | built | – | n/a | `scripts/run.py`, `src/results.py`; every experiment |
| 50 | Progressive resizing / init from a run | `train.init_from: <folder>` | built | – | | the same fold and seed's checkpoint; ViT position embeddings are resampled |
| 51 | Inner hold-out epoch selection | `train.select: inner` | existing | – | | |
| 52 | Train on all data | `--fold all` | existing | – | | 6 Dec: c12 (c9 without pseudo-labels; c9_all was swapped for it before it started) on every photograph, seeds 7-9 (`logs/c12_all.sh`), for a submission; the out-of-fold version is the nested check `configs/combo/c12_drop*.yaml` (on folds 0 and 1: c12's fold model, trained on 5 folds, against the mean of five models trained on 4 of them). **Public: c12_all 0.11150** (3 models, Kaggle 59461927) vs c12's 18 fold models 0.11053: +0.0010, inside the board's noise; test predictions correlate 0.998. No effect shown; the nested check decides |
| 53 | Distil the ensemble into one network | `train.distill: {teacher, alpha}` | built | −0.0077, seed 42 only; leak test: clean +0.0082, leaky −0.0071 (3 seeds each) | **bad (leak)** | teacher: a folder, a csv or a blend yaml (OOF). An OOF teacher's prediction for a training photograph comes from a model that saw the student's validation fold. Leak test (5 Dec, `scripts/nested_teacher.py`): proxy teachers of equal strength (two folds each) that did not / did see the student's fold. Against the proxy (0.1167): clean 0.1249 (+0.0082, 95% [+0.0043, +0.0119]), leaky 0.1096 (−0.0071, [−0.0101, −0.0043]); leaky vs clean −0.0153 [−0.0186, −0.0117]. A clean teacher makes the student worse; the whole gain, and more, is the leak. T53_distill's −0.0077 is not a real gain |

## F. Test pixels and domain shift

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 54 | Soft pseudo-labels, per-fold teachers | `train.pseudo`, `scripts/pseudo.py` | existing | −0.0039 (1.00) | + | row 17. ConvNeXt, 95% [−0.0066, −0.0012] |
| 55 | Teacher from a blend / another view | `scripts/pseudo.py --blend configs/blends/x.yaml` | built | −0.0055, seed 42 only | + | `data/work/pseudo/views11` = the 0.12544 blend, per fold. ConvNeXt, accepted after seed 42; replaces T54. Teachers checked: all 11 members use the proxy's folds. On the 6-fold split each fold takes the 4-fold teacher that holds its group (`teacher_fold` in src/train.py). 6 Dec, hypothesis: these pseudo-labels pin the student's test predictions to the teacher's (c9 vs views11: correlation 0.995 on test, 0.978 out of fold), so OOF gains barely reach the test; c12 (c9 without them) tests it. **c12 better out of fold: −0.0028 [−0.0057, +0.0001], weighted −0.0069, slope 1.102 → 1.006** (EXPERIMENTS C7): with the DINOv3 two-view student the views11 teacher hurts |
| 56 | SSL continued pretraining on train + test pixels | `src/pretrain.py`, `pretrain:` in defaults, `model.init_backbone`; `configs/pretrain/p1_cnx.yaml`, c41 vs c32_fp16; `scripts/kaggle_t56.py` | built (8 Dec) | – | | left out on 4 Dec for its cost; built 8 Dec (user) to run on Kaggle's T4s, off our GPUs. Masked feature prediction with an EMA teacher (data2vec): student and teacher see the same augmented photograph, so no invariance to blur, noise or light is learned (contrastive SSL would teach exactly that, and those are what the label measures). Teacher saved. Validation photographs are seen without labels, as the test's are: no leak. T4s have no bfloat16: `train.amp: fp16` (loss scaling; off = the old updates, tests/test_pretrain.py); c41 and its reference c32_fp16 run side by side on the two T4s, seed 42 first. **9-10 Dec:** p1 (ConvNeXt, cells 50%, lr 1e-5, 10 epochs) → c41 −0.0001, no effect; p2 (ViT, cells 50%, 6 epochs) → c56 −0.0015 [−0.0035, +0.0003], weighted −0.0029, better on all 3 seeds; with c32 weighted −0.0010. `pretrain.mask_block` (data2vec contiguous blocks) added; masks drawn for 50% cells and 60/66/75/80% blocks (`logs/plots/mask_samples*.png`): at 75%+ little text stays visible, so p3 = 128-px blocks at 66% (user), 16 epochs on a 3090 (ConvNeXt also lr 3e-5) → c63 (ConvNeXt) and c62 (ViT), 3 seeds each. **p3_cnx loss:** 0.749 → 0.102 at epoch 13, then 0.103, 0.106, 0.108 (epochs 14-16). Hypothesis, not damage: as the lr goes to 0 the student stops moving while the EMA teacher keeps drifting toward it, so the targets shift a little. Every epoch from 10 on is kept (`models/pretrain/p3_cnx/backbone_eNN.pt`, p3_vit all 16): **if c63 disappoints, fine-tune from epoch 13 (lowest loss) before pretraining again**; 10 Dec (user): ConvNeXt pretraining dropped after four null or worse variants (c63, c66, c74, c75; it moves ConvNeXt 2.4-9.5% vs the ViT's 0.75%); ConvNeXt V2 (built for it, GRN) is non-commercial; c70 stays the ConvNeXt base |
| 57 | Find the "separately photographed" test pages | `scripts/test_shift.py [emb] --blend` | built | – | n/a | Test median p_test 0.99 against a train median of 0.01; 89% of test photos lie above the train p99. Photo-vs-rect disagreement is not higher on test (but test predictions are 4-fold means and therefore smoother). The kNN distance needs `scripts/embed.py` first |
| 58 | Per-image test-time adaptation | `predict.adapt: {steps, lr, views, params}`; measured with `scripts/repredict.py` | built | +0.0000 (0.26) | 0 | minimises the disagreement among one photograph's TTA views, norm layers only, weights restored after each photo. ConvNeXt |

## G. Prediction and ensembling

| # | Trick | Switch | Status | Δ (P) | Verdict | Notes |
|---|---|---|---|---|---|---|
| 59 | Mirror TTA | `predict.tta: [mirror]` / `--tta` | existing | −0.0003 (0.91) | small + | ConvNeXt, ensemble 0.0000. c9 (two views, DINOv3; 6 Dec, `models/combo/c9_tta_mirror`): mirror −0.0000 [−0.0004, +0.0003], weighted +0.0001, calibrated −0.0001: no effect; mirror + rot180 +0.0006 [−0.0001, +0.0012], weighted +0.0008 [+0.0001, +0.0015]: worse. Not uploaded (no OOF gain to test); TTA stays off for c9-family models |
| 60 | rot180 / shift / scale TTA | `predict.tta: [mirror, rot180, shift, scale]`, `tta_shift`, `tta_scales`; measured with `scripts/repredict.py` | built | rot180 on rect −0.0013 (1.00); mirror+shift −0.0006 (1.00); mirror+scale +0.0445; all four +0.0132 | small + / bad | applied to the saved validation predictions too, so the OOF reflects it. ConvNeXt. scale changes the page's size at the input, which the label depends on: never use it 6 Dec, c12 (no pseudo-labels; `models/combo/c12_tta_*`): mirror −0.0006 [−0.0010, −0.0002]; vflip (top-bottom, never seen in training) −0.0013 [−0.0027, +0.0001]; all four flips −0.0017 [−0.0031, −0.0003], calibrated −0.0018, weighted −0.0009 (inside the noise); ensemble 0.0939 → 0.0928. Unlike c9 (mirror + rot180 +0.0006) and chosen as the best of three on c12's OOF: confirmation on c19 (other seeds, 4-fold models) queued (`logs/c19_flips4.sh`), test predictions `logs/c12_flips4_test.sh`, blend `configs/blends/c12_flips4.yaml`. **Kept (user, 6 Dec):** every flip keeps the label, so the four flips stay on unless a check shows them clearly worse (outside the noise); within the noise is a keep. Training-time flips: c23 (`train.rotate: "180"` + the mirror = all four flips), queued after c13, then its four-flip re-prediction (`logs/after_c23.sh`). **Confirmed on c19 (7 Dec, `models/combo/c19_tta_flips4`, data that played no part in the choice):** −0.0020 [−0.0039, −0.0000] P 0.98, calibrated −0.0021 [−0.0039, −0.0002], weighted −0.0011 [−0.0030, +0.0008]; ensemble 0.0982 → 0.0970. On for every final model; 8 Dec: shift (±16 px) added to the current four flips, re-predicted on c32 and c33 (`c32_tta_shift`, `c33_tta_shift`): c32 −0.0002 [−0.0005, +0.0001], calibrated −0.0003 [−0.0005, −0.0000]; c33 +0.0003 [+0.0000, +0.0006], weighted +0.0006 [+0.0002, +0.0009] (worse: a 16 px shift is exactly one ViT patch); the c32 + c33 blend with shift on c32 only 0.0881 vs 0.0882. No effect on what we submit: not adopted |
| 61 | Linear / isotonic calibration | blend yaml `calibrate:` | built | views11: linear +0.0007, isotonic +0.0015 | **small − / bad** on the blend; **+** on c9 | Measured nested on the views11 blend (no proxy needed). Isotonic overfits the 4-fold steps; the linear map moves between folds. Retry on a single model, whose shrinkage is larger. 6 Dec, c9 alone: linear, nested, OOF 0.0979 → 0.0971 (slope 1.09-1.13 in every fold), public 0.12769 → 0.12233 (`configs/blends/c9_linear.yaml`; "Test transfer") |
| 62 | View-balanced blend as a script | `scripts/blend.py configs/blends/views11.yaml` | built | – | n/a | reproduces OOF 0.1024 and the submitted file (max diff 5e-6) |
| 63 | Caruana / NNLS / rank average, nested CV | blend yaml `method:` | built | views11: caruana +0.0008, nnls +0.0008, rank +0.0004 | **small −** | With two near-equal members the fold weights swing from 0.34 to 0.69: fitted weights are noise, and a fixed 50/50 wins. Retry with more, more diverse members |
| 64 | Stacking (ridge / LightGBM) | `scripts/stack.py` | existing | – | | no |
| 84 | Calibration that stretches for the test's label spread: linear or logit-linear, fitted with `test_weights` | `logs/_edge.py`; blend `calibrate: linear_test` (`configs/blends/c32_c33_all_lintest.yaml`, built 8 Dec, not uploaded yet) | measured | c32 + c33, nested, vs linear (paired page bootstrap): weighted linear plain +0.0006 [−0.0001, +0.0012], weighted −0.0003 [−0.0011, +0.0006]; logit −0.0001 / −0.0002 [−0.0004, −0.0000]; weighted logit +0.0009 [−0.0001, +0.0021] / −0.0007 [−0.0019, +0.0006] | 0 | 8 Dec. The bias by label band (+0.13 below 0.2, −0.03 above 0.9) is regression to the mean, which no map of the prediction removes; a stretch only trades the plain score for the weighted one. Same file: c32 and c33 errors correlate 0.82; tables carry 40% of the squared error, Hungarian 57%; the whole-photo fallback (rmse 0.22 on 9 train photos) is 3 of 1628 test photos |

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
| ConvNeXt V2 (`convnextv2_*`, FCMAE and fine-tuned) | CC-BY-NC 4.0 for the weights: Meta's README "MIT license except ImageNet pre-trained and fine-tuned models which are licensed under a CC-BY-NC"; LICENSE holds both texts; timm card cc-by-nc-4.0. The `facebook/convnextv2-*` HF cards say apache-2.0 but were written by the HF team ("The team releasing ConvNeXT V2 did not write a model card"), so the licensor's word stands (checked 10 Dec) | **no** |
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
| Scale TTA (`predict.tta: scale`) | T60, 5 Dec | +0.0445 with mirror: it changes the page's size at the input, and the label depends on it |
| Intermediate-layer fusion (`model.layers`) | T40, 5 Dec | +0.0081 (seed 42); no reason found |
| Dropping eval_ok = 0 photographs (`sampling.eval_ok0: 0`) | T33, 5 Dec | +0.0051 (seed 42); hypothesis: they still carry signal |
| Bins head (`model.head.kind: bins`) | T31, 5 Dec | SmallCNN +0.0052 (P 0.02) |
| Target transform sqrt / log | T32, 4 Dec | SmallCNN +0.0076 / rejected after fold 0 |
| Label / test-likeness sample weights | T34, 4 Dec | SmallCNN +0.0106 / +0.0064 |
| Tiles, std or black-hat chosen (`data.tiles`) | T9, T10, 4 Dec | SmallCNN: rejected after fold 0 |
| SAM optimizer (`train.sam`) | T48, 4 Dec | SmallCNN: rejected after fold 0 |
| Equal weight per page (`sampling.page_power`) | T72, 5 Dec | +0.0021 on ConvNeXt; hypothesis: the large pages are not over-represented in any way that hurts, and resampling with replacement shows fewer distinct photographs |
| Same-page pairs (`train.page_pairs`) | T73, 5 Dec | +0.0059 on ConvNeXt, +0.0108 on SmallCNN; hypothesis: batches of pairs are less diverse, and the difference loss at weight 1 competes with the main loss. Not tuned further (winner's curse) |
| Distillation from an OOF teacher (`train.distill`) | T53, 5 Dec | a leak, not a gain: with a teacher that never saw the student's fold, +0.0082 |

These switches are marked MEASURED WORSE in `configs/defaults.yaml`, and
`tests/test_tricks.py` fails if a combination config (`configs/combo/`)
turns one on.
