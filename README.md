# Snap or Retake: our solution

How usable is a phone photograph of a document page for OCR? Two image models answer from the pixels alone:
one photograph in, one number (the predicted `usability = 1 - CER`) out. No OCR engine, text detector or other test
photograph is used at prediction time.

## The two selected submissions

| | **Pick 1: `final_pick1_ocr`** | **Pick 2: `final_iter2_vitstudent`** |
|---|---|---|
| members | **c100** ConvNeXt-T student (5 seeds) + **c98** ViT-B/16 (5 seeds), 50/50 | **c103** ViT-B/16 student, second iteration (5 seeds) |
| blend file | `configs/blends/final_pick1_ocr.yaml` | `configs/blends/final_iter2_vitstudent.yaml` |
| correction | `shift_gap`, fitted on the out-of-fold rows of c83 + c93 | `shift_band`, fitted on the out-of-fold rows of c94 |
| **private RMSE** (the final ranking) | **0.10032** | 0.10034 |
| public RMSE | 0.10042 | 0.09978 |
| predicted public (`scripts/public_fit.py`) | 0.1019 | 0.1050 |
| out-of-fold RMSE of the fold stand-in (60 pages, 4 `group_strict` folds) | 0.0868 (test-weighted 0.0944) | 0.0908 (c94 as a proxy; no fold run of a second iteration) |
| checkpoints | 10, 2.2 GB | 5, 1.7 GB |

The better pick counts: **0.10032 private, 4th on the leaderboard** (3rd 0.10016). The reference scores 0.210 private
(0.216 public), the constant 0.275 (0.280); the signature line is 0.157. Every upload's private score is in
`reports/submissions.csv`.

**What the members are** (configs in `configs/combo/`, the resolved config of a run in `models/combo/<run>/config.yaml`):

- **c98** (`c98_vitb_pv1b_ocr.yaml`): DINOv3 ViT-B/16 (`vit_base_patch16_dinov3.lvd1689m`, DINOv3 licence), started
  from `pv1b`, a masked-feature pretraining of the backbone on the training and test pixels of our rectified views
  (`configs/pretrain/pv1b_vit.yaml`, unsupervised); auxiliary targets from training-time OCR of the training photographs
  (weight 0.01); trained on all 1841 training photographs, 18 epochs, lr 5e-5.
- **c100** (`c100_cnx_final_ocr_student.yaml`): DINOv3 ConvNeXt-T (`convnext_tiny.dinov3_lvd1689m`), the same OCR
  auxiliary targets, trained on all training photographs plus the 1628 test photographs with pseudo-labels from the
  teacher pair c99 + c98 (`data/work/pseudo/final_ocr_gap`), the rare low labels upsampled; 18 epochs, lr 2e-5.
- **c103** (`c103_vitb_iter2_student.yaml`): c98's recipe as a student taught by the first-iteration student pair
  c100 + c101 (`data/work/pseudo/iter2_gap`).
- Every model sees two grey views of the photograph: the whole photograph (long side 1024 px, input 768) and the page
  rectified to A4 from a SAM 2.1 mask (1448 px; input 1088 x 768 for the ViT, 1086 x 768 for the ConvNeXt); test-time flips (mirror, vertical, 180 degrees).

## Photograph in, number out

One command runs the whole pipeline of a pick for one or more photographs: the SAM 2.1 page mask, the rectified view,
the reference view, every checkpoint with its test-time flips, the seed average and the pick's correction
(`scripts/predict_photo.py`). Quick start, on a Linux machine with an NVIDIA GPU, Docker and `zstd`:

```bash
# 1. the code
git clone https://github.com/behappiness/snap-or-retake.git && cd snap-or-retake

# 2. checkpoints and data (release v1.0, 4 GB), unpacked in the repository root
for f in snap_or_retake_handin.tar.zst.part0 snap_or_retake_handin.tar.zst.part1 SHA256SUMS; do
  curl -LO https://github.com/behappiness/snap-or-retake/releases/download/v1.0/$f
done
sha256sum -c SHA256SUMS
cat snap_or_retake_handin.tar.zst.part* | zstd -d | tar x     # creates models/combo/... and data/work/...
rm snap_or_retake_handin.tar.zst.part* SHA256SUMS

# 3. the competition data (Kaggle: snap-or-retake) in data/raw/: train.csv, sample_submission.csv, train/, test/

# 4. the image (once), then any photographs in, one number each out
docker compose build
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
  -e HF_HOME=/workspace/.cache/huggingface dl2026-student:latest \
  python scripts/predict_photo.py my_photo.jpg another.png --pick pick1 --out predictions.csv
```

After step 2 the repository holds `models/combo/c100_all/`, `c98_all/`, `c103_all/` (the checkpoints),
`models/combo/c83_cnx_pseudo_up/`, `c92_cnx_ocraux/`, `c93_vitb_ocraux/`, `c94_vitb_pairpseudo_up/` (out-of-fold
predictions for the corrections), `models/pretrain/pv1b_vit/` and `data/work/` (mask ranker, hand marks, OCR
features, pseudo-labels): exactly the paths the configs name, so nothing needs moving.

`predict_photo.py` prints one usability per photograph and writes `image_id,usability` to `--out`. `--pick pick2`
runs the second pick, and `--keep <new folder>` keeps the mask and the views to look at. Any JPEG or PNG works, under
any file name; SAM 2.1 large is downloaded from Hugging Face on the first run. The competition data is needed for the
corrections (they read `data/raw/train.csv`), not the photographs. Checked in a fresh clone with only the archive:
it reproduces the submitted values of both picks exactly on three test photographs.

To predict the whole test set and write the two submissions from the bundle's checkpoints (the reference views must be
cached first; see step 3 below):

```bash
bash scripts/all_data.sh configs/combo/c100_cnx_final_ocr_student.yaml models/combo/c100_all 42 1 2 3 4   # -> data/work/allpreds/c100_all.csv
bash scripts/all_data.sh configs/combo/c98_vitb_pv1b_ocr.yaml models/combo/c98_all 42 1 2 3 4
bash scripts/all_data.sh configs/combo/c103_vitb_iter2_student.yaml models/combo/c103_all 42 1 2 3 4
python scripts/blend.py configs/blends/final_pick1_ocr.yaml --out submissions/final_pick1_ocr.csv
python scripts/blend.py configs/blends/final_iter2_vitstudent.yaml --out submissions/final_iter2_vitstudent.csv
```

(`all_data.sh` trains a seed only if its checkpoint is missing, so with the bundle it only predicts.)

## Reproducing the training from scratch

Every command runs in the image from the repository root (`docker compose run --rm dev <command>` or the
`docker run` above); times are for one RTX 3090.

1. Page masks for every photograph (SAM 2.1 large, 16 x 16 point grid, the learned ranker from the bundle; about 25 min):
   `python -m scripts.page_mask_sam --model facebook/sam2.1-hiera-large --grid 16 --ranker data/work/sam_ranker_s21g3.pkl --no-vis --out data/work/mask_sam_v8`
2. The rectified views, v8b rules: `python scripts/rectify.py --corners sam --masks data/work/mask_sam_v8 --use-uncertain --frame-touches 5 --out data/work/rect_v8b`
3. The reference views: `python -m src.prepare --config configs/combo/c98_vitb_pv1b_ocr.yaml`
4. The background-augmentation masks: SAM's, replaced by the hand marks on training photographs (the bundle's
   `data/work/labelstudio/marks.csv`: a good / bad verdict on SAM's page for each of the 1841 training photographs,
   the page redrawn where it was bad; never on a test photograph): `python -m scripts.label_masks apply --masks data/work/mask_sam_v8 --out data/work/mask_final5`
5. The OCR auxiliary targets, training photographs only (the bundle has the result, `data/work/features/ocr_train.csv`;
   to redo it: the 200 dpi views `python scripts/rectify.py --corners sam --masks data/work/mask_sam_v8 --use-uncertain --frame-touches 5 --height 2339 --splits train --out data/work/rect_v8b_200dpi`,
   then `python scripts/ocr_train_features.py 14`, which needs Tesseract 5 with `hun` and `eng`, not in the image).
6. The ViT pretraining pv1b (6 epochs of about 10 min; the bundle has `models/pretrain/pv1b_vit/backbone.pt`):
   `python -m src.pretrain --config configs/pretrain/pv1b_vit.yaml --out models/pretrain/pv1b_vit`
7. The teachers, all data, 5 seeds each (ViT about 75 min a seed, ConvNeXt about 27):
   `bash scripts/all_data.sh configs/combo/c98_vitb_pv1b_ocr.yaml models/combo/c98_all 42 1 2 3 4` and the same for
   `configs/combo/c99_cnx_final_ocr.yaml models/combo/c99_all`.
8. The teacher labels (corrected on the fold runs c92 + c93, whose out-of-fold predictions are in the bundle):
   `python scripts/pseudo.py --blend configs/blends/final_ocr_teachers_gap.yaml --out data/work/pseudo/final_ocr_gap`
9. The students, 5 seeds each (ConvNeXt about 62 min a seed, ViT about 2.5 h): `bash scripts/all_data.sh` with
   `configs/combo/c100_cnx_final_ocr_student.yaml models/combo/c100_all` and `configs/combo/c101_vitb_ocr_student.yaml models/combo/c101_all`.
10. The second iteration: `python scripts/pseudo.py --blend configs/blends/final_pick2_studentpair.yaml --out data/work/pseudo/iter2_gap`,
    then `bash scripts/all_data.sh configs/combo/c103_vitb_iter2_student.yaml models/combo/c103_all 42 1 2 3 4`.
11. The two submissions: the two `scripts/blend.py` lines above.

Steps 8 and 10 need the four fold runs the corrections are fitted on (c83, c92, c93, c94: their out-of-fold
predictions are in the bundle); to retrain them: `python scripts/run.py configs/combo/<run>.yaml models/combo/<run> --seeds 42`
(c92 also seed 1, c93 seeds 1 and 2). Every number in EXPERIMENTS.md comes from such a folder via `python scripts/compare.py <parent> <run>`.

## How we got there

The full log is `EXPERIMENTS.md` (every step, its fold result and its public score) with the run index
`reports/experiment_index.md`; the tricks and their verdicts are in `TRICKS.md`. Decisions were made on the out-of-fold
RMSE of four `group_strict` folds with a page bootstrap (`scripts/compare.py`), never on the public board (about 16
pages). In order of their weight:

1. **A pretrained backbone and resolution** (course labs, EXPERIMENTS.md rows 0c-30): out-of-fold 0.1936 for the
   reference rerun, 0.1184 for an ImageNet-22k ConvNeXt-T at 768 px (row 6), 0.1063 for DINOv2 ViT-B with layer decay
   (row 30).
2. **The rectified page as a second view**: the page found by SAM (a generic segmenter, a learned ranker picks the
   candidate), warped to A4, so the model sees the text at a fixed scale; final page data v8b.
3. **Commercially licensed DINOv3 backbones**, a ViT-B and a ConvNeXt-T, blended 50/50: the pair c32 + c33 scores 0.0877
   out-of-fold against 0.0914 for the ViT alone (seed ensembles, 8 Dec); a per-photograph correction (`shift_gap`)
   uses the two models' disagreement (row 76).
4. **Training on every photograph** for the final models: the c32 + c33 pair scored 0.10465 on the board against
   0.10671 for its fold models (8 Dec).
5. **Pseudo-labels on the test photographs** from the teacher pair, with the rare low labels upsampled: -0.0016 on the
   folds for the ConvNeXt (c83), -0.0045 on the board.
6. **pv1b**, the ViT's self-supervised pretraining on our views: -0.0009 [-0.0017, -0.0001].
7. **OCR auxiliary targets** (Tesseract on the training photographs only, at training time): -0.0006 on the ViT and
   -0.0018 on the ConvNeXt; leans, adopted for the final chain.

The last day: the teachers c98 + c99 (5 seeds each) labelled the test photographs; the students c100 and c101 learned
from them; c103 was a second iteration. Every file with a student beat its predicted public score and the teacher pair
(0.10220). Pick 1 is the most fold-backed student file; pick 2, the second-iteration ViT student, has the best public
score but no fold run, so the two hedge between the folds and the board.

## What the private leaderboard says

The private pages (two thirds of the test) confirm the big steps and expose the small ones. After the close we also
scored 98 late submissions that take the final models apart, revisit earlier directions and find the simplest model as good as the picks (`configs/blends/late/`); the full analysis, decision by
decision, is "Private leaderboard" in EXPERIMENTS.md.

- **Right:** every large step the folds found carried over, often with more gain than on the folds: dropping
  pseudo-labels that pinned the test predictions (−0.0215 private), the linear calibration (−0.0069), the ConvNeXt + ViT
  pair while the ViT was weak (−0.0057), the rectified page as a second view (−0.0071 for DINOv2), pv1 pretraining for the
  ViT (−0.0041 on fold models, −0.0029 all-data), and pseudo-labels with upsampling for the ConvNeXt (−0.0050 to −0.0059).
  The folds under-read each of these: they change what the model sees of the test domain. `shift_band` was the best correction for a single model (pick 2), and
  the rejected steps stayed rejected (ConvNeXt pretraining on test pixels +0.0029, plain pseudo-labels +0.0015).
- **Wrong:** on pairs, `logit_test` beats `shift_gap` by 0.0002-0.0006 (pick 1: 0.10000 vs 0.10032). The OCR targets
  helped nowhere (ConvNeXt +0.0014, ViT +0.0001), nor did pseudo-labels for the ViT (−0.0001) or a second iteration
  (+0.0003). A pair beats the ViT alone only when its ConvNeXt is a student. In-domain refinements were over-read by
  the folds: test-time flips (−0.0011 to −0.0020 OOF, nothing private) and the 7 Dec ConvNeXt recipe (−0.0067 OOF,
  +0.0002 private).
- **Noise:** the last day's five files lie within 0.0013, and the best file we have is c91 + c87, the pair ready before
  the OCR chain: **0.09972** with `logit_test` (0.10015 with its planned `shift_gap`). Our best submitted file, c101 alone (0.10000,
  enough for 3rd), lost its place in the picks to its second iteration c103 on a 0.0002 public difference. Among the 35 late
  files of the final chain the test-weighted OOF ranked the private scores best (Spearman 0.72), the public board next
  (0.70), the plain OOF last (0.46).
- **The simplest model as good as the picks** is one DINOv3 ViT-B/16 on the photograph and its rectified page, with
  pv1b pretraining and the page-aware background augmentation, trained on every photograph, with four test-time flips
  and `shift_band`. With 4-5 seeds it scored 0.09998-0.10008, and with one seed 0.10067-0.10070. It needs no ConvNeXt, pseudo-labels or OCR targets. 14 more late files
  took it apart (EXPERIMENTS.md, "Late submissions, part 3"). Each part costs this much when dropped:

  | part dropped | private cost |
  |---|---|
  | the correction | about 0.0022 |
  | pv1b | 0.0010-0.0028 |
  | the background augmentation | about 0.0011 |
  | the flips | about 0.0010 |
  | five seeds down to one | 0.0005-0.0009 |

  A plain fine-tune with neither pv1b nor the augmentation scores 0.10309 (three seeds).

## AI assistance

Claude Opus 5.5 (Anthropic), working through Claude Code, assisted throughout the project: it scheduled and ran the
experiments, wrote and reviewed code, proposed ideas and tricks to test beside my own, and drafted the documentation,
including this README and EXPERIMENTS.md. The decisions were mine: which rules apply, which results to adopt, and the
two final submissions.

## Checkpoints and data

Everything the pipeline needs that is not code is in one archive, `snap_or_retake_handin.tar` (4.31 GB, SHA-256
`2ba6d5d6a4f54972cb7775a99bbaa1841498e67974fab591e062253b10d84e2f`), published zstd-compressed in two parts
(GitHub allows 2 GiB per file) on the release **[v1.0](https://github.com/behappiness/snap-or-retake/releases/tag/v1.0)**.
Download and unpack at the repository root:

```bash
gh release download v1.0 --repo behappiness/snap-or-retake        # or the two parts and SHA256SUMS from the page
sha256sum -c SHA256SUMS                                            # the two parts
cat snap_or_retake_handin.tar.zst.part* | zstd -d | tar x          # models/ and data/work/ appear in place
```

It holds:

- the 15 checkpoints of the two picks (`models/combo/c100_all`, `c98_all`, `c103_all`) and the pv1b backbone;
- the out-of-fold predictions of the fold runs the corrections are fitted on (`models/combo/c83_cnx_pseudo_up`,
  `c92_cnx_ocraux`, `c93_vitb_ocraux`, `c94_vitb_pairpseudo_up`: `*_val.csv` and `config.yaml`);
- the page-mask ranker `data/work/sam_ranker_s21g3.pkl`, the training hand marks `data/work/labelstudio/marks.csv`,
  the OCR features of the training photographs `data/work/features/ocr_train.csv`, and the two pseudo-label sets
  `data/work/pseudo/final_ocr_gap/all.csv` and `iter2_gap/all.csv`.

The checkpoints one by one:


| file | size | SHA-256 |
|---|---|---|
| `models/combo/c100_all/convnext_tiny_768_foldall_seed1.pt` | 111 MB | `8d02a988d420366f9cca7eceed45d70e1be6d88f7a7f7f7cad12c8d24c5e4eb6` |
| `models/combo/c100_all/convnext_tiny_768_foldall_seed2.pt` | 111 MB | `d11b30c685ab204ddd4801f1e75fe81a127983f1191db1693042c32bc611ff9e` |
| `models/combo/c100_all/convnext_tiny_768_foldall_seed3.pt` | 111 MB | `9c6c7edbd924f5c417a1d494eb723fc30aa5789eab770c61b90a150e49816fca` |
| `models/combo/c100_all/convnext_tiny_768_foldall_seed4.pt` | 111 MB | `1654cfe0eae75c71c4fac29813e1ccf620faf7f673270da52f02222076410a84` |
| `models/combo/c100_all/convnext_tiny_768_foldall_seed42.pt` | 111 MB | `c2a6d8d9ed093eaa7257d462b15c00ee43982eef043d0f5d898b55b2f5bc0dfe` |
| `models/combo/c98_all/vit_base_patch16_dinov3_768_foldall_seed1.pt` | 341 MB | `467c46f2348b8a092ec4355f259fae3b84e0644ce8b6960a8b64ceaa2b064f23` |
| `models/combo/c98_all/vit_base_patch16_dinov3_768_foldall_seed2.pt` | 341 MB | `415bf45d1ed8fc23d6c5ea4d9f430876a47dd67ae4b1314b084b6c9f4e5dafac` |
| `models/combo/c98_all/vit_base_patch16_dinov3_768_foldall_seed3.pt` | 341 MB | `0111678fe37f3599feaf600526daf1c069a63654a51d69cfbdb618e6789feb6d` |
| `models/combo/c98_all/vit_base_patch16_dinov3_768_foldall_seed4.pt` | 341 MB | `6294467e8e4020210f14ce6413e498bb846aa1b038a38451e91ae93794dd007a` |
| `models/combo/c98_all/vit_base_patch16_dinov3_768_foldall_seed42.pt` | 341 MB | `f0eaf8612584e48b1f4a87d552eafaa20de3d1f3782285b4767308833ac0b10f` |
| `models/combo/c103_all/vit_base_patch16_dinov3_768_foldall_seed1.pt` | 341 MB | `b64a79e9e8cafb0fd98dee34793c47dd105b1e362aa60ac81910e75d49b7106a` |
| `models/combo/c103_all/vit_base_patch16_dinov3_768_foldall_seed2.pt` | 341 MB | `2b1a5421a59203406aeafac55065b6733b245df50a7f8bd1031b1587820083cf` |
| `models/combo/c103_all/vit_base_patch16_dinov3_768_foldall_seed3.pt` | 341 MB | `df51ab30d70fe1de9db115570448bace6340e0d7d62c7130ac776608f83aa302` |
| `models/combo/c103_all/vit_base_patch16_dinov3_768_foldall_seed4.pt` | 341 MB | `c52787fd0e0696add01700d1ea8cc05b0d0885ca89e5d1bd83608ce6a11e342a` |
| `models/combo/c103_all/vit_base_patch16_dinov3_768_foldall_seed42.pt` | 341 MB | `62877361ef68c6d87b8fe918692624ef5fc61e139876099fbea66026451c273a` |
| `models/pretrain/pv1b_vit/backbone.pt` | 341 MB | `fe97580fb426e825f15ce77265002cc2e2a55e50b29f8e904dc9cd80e36a2376` |

The last row is the pv1b backbone the ViT runs start from (needed only to retrain them).

Licences: the checkpoints are fine-tuned from Meta's DINOv3 backbones and are distributed under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/); SAM 2.1 (page masks) is Apache-2.0.
The derived data in the archive (page-mask ranker, hand marks, OCR features, pseudo-labels, out-of-fold predictions)
come from the course's competition dataset and are for reproducing this hand-in.

---

# The reference solution

This is the model behind the **Reference solution** line on the leaderboard of
the **Snap or Retake: Document Photo Usability** competition, and a repository
you can start the competition from. It is lab 4's network with a setting from
lab 4 that works well enough, trained on all the training photographs: a small
convolutional network of 25 thousand weights, trained from scratch on grey
768 × 768 px pages. About four hundred lines of Python.

**Using it is a suggestion, not a requirement.** You may build on your lab
repositories, on the course template or on anything else you write. Whatever
you build on, the reference is the starting point you are measured from: the
signature line below is defined by its score, and the first row of your
experiment log is the reference, scored on the same four folds as everything
after it (`assign_folds` in `src/data.py`).

For the signature you improve on the reference in at least four validated
steps, and your selected submission must reach a private RMSE at least 25 %
below the reference's, that is **0.157 or lower** (`practices/README.md`,
section 6).

| RMSE | 4-fold CV by `group_strict` | public leaderboard | private leaderboard |
|---|---|---|---|
| constant (the training mean, 0.748) | 0.230 | 0.280 | 0.275 |
| **this reference** | **0.194** | **0.216** | **0.210** |
| the signature line | | | 0.157 |

**The leaderboard numbers are higher than the cross-validation ones, for every
model.** The test pages are new layouts photographed with other phones in other
rooms, and their labels are more spread out: even the constant does worse
there. Compare your models with each other on the folds; the leaderboard tells
you where you stand, not which of two close variants is better.

One run takes about 2 minutes on an NVIDIA RTX 3500 Ada laptop GPU and about
20 minutes on **four laptop CPU cores**, so the reference itself needs no GPU.
What you build on it probably will (see [below](#without-a-gpu-of-your-own)).

## Set it up

This folder is lab 3's Docker environment plus the reference code. How you
keep it in git is up to you: a new repository of its own (the simplest, and
what the commands below do), or a separate branch of a repository you already
have. Whichever you choose, the repository you hand in must have **only your
solution on its `main` branch** ([What you hand in](#what-you-hand-in)).

```bash
git -C <course> pull                                           # Linux, macOS, Git Bash
cp -r <course>/reference_solution ~/snap-or-retake
cd ~/snap-or-retake
git init && git add . && git commit -m "reference solution"
```

```powershell
git -C <course> pull                                           # Windows PowerShell
Copy-Item -Recurse <course>\reference_solution $HOME\snap-or-retake
cd $HOME\snap-or-retake
git init; git add .; git commit -m "reference solution"
```

Commit it as it is before you change anything, so your own changes show up as
diffs against the reference. Push it to a **private** repository: rule 7 asks
for the code behind your submission.

**Docker**, as in lab 3:

```bash
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
docker compose build          # instant if lab 3's image is still there: same name, same content
docker compose run --rm dev python scripts/check_env.py
```

**On a machine with an NVIDIA GPU** the GPU has to be switched on, in one of
two ways (pick one):

* **once, in `.env`** (recommended): uncomment the `COMPOSE_FILE` line for your
  operating system. Every command in this README then uses the GPU as written;
* **or in every command**: leave `.env` alone and put
  `-f docker-compose.yml -f docker-compose.gpu.yml` after `docker compose`, for
  example
  `docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm dev python scripts/check_env.py`.

Either way, `check_env.py` then prints a `gpu` line with the card's name; if it
says `not available`, the run is on the CPU.

**Weights & Biases**, as in labs 3 and 4: every training run logs to it
([below](#weights--biases)). Paste your key from https://wandb.ai/authorize
into `.env` after `WANDB_API_KEY=` now; your lab-3 `.env` has it already.

## The data

Two downloads, from two places. `data/raw/` in this repository is empty
(only a `.gitkeep`): you put the files there yourself, and nothing in `data/`
goes into git.

| what | where it comes from |
|---|---|
| `train.csv`, `train/` (1841 .jpg) | **the training dataset released earlier**, the one you used in the labs. Copy both from your lab repository's `data/raw/`, or download the dataset again: its link is in the competition's *Data* description |
| `test/` (1628 .jpg), `sample_submission.csv` | **the competition**: its *Data* tab, *Download All* |

Unpack them so that exactly these four exist:

```
data/raw/train.csv                the labels and the grouping columns
data/raw/train/                   1841 training photographs
data/raw/test/                    1628 test photographs
data/raw/sample_submission.csv    the image_id of every test photograph
```

## Run it

Three commands, from the repository root:

```bash
docker compose run --rm dev python -m src.prepare                   # resize once, ~3 min
docker compose run --rm dev python -m src.train --fold all          # train on every photograph
docker compose run --rm dev python -m src.predict models/reference/smallcnn_768_foldall_seed42.pt
```

The last one writes `submissions/reference.csv`. Check it before you upload
it:

```bash
docker compose run --rm dev python scripts/check_submission.py submissions/reference.csv
```

To upload a CSV produced by `src.predict`, put `KAGGLE_API_TOKEN=your-token`
in `.env`. Rebuild once to install the Kaggle CLI, then run the uploader from
the repository root:

```bash
docker compose build
docker compose run --rm dev python scripts/submit.py submissions/lr1e-3.csv --message "lr=1e-3, 512 px; pooled OOF RMSE 0.2108"
```

The uploader runs the same submission checks before uploading to
`snap-or-retake`, then waits up to 120 seconds for the score. Add `--dry-run`
to validate without uploading. Use `--help` for argument help. Include the
experiment change and pooled OOF RMSE in `--message`.

Its score will be close to the reference line but probably not equal to it:
another seed moves the private score anywhere between 0.204 and 0.216, and
another GPU or a CPU does the arithmetic in a slightly different order.

## Validate on the folds

**Why not just use the leaderboard.** Kaggle scores every upload on all test
photographs but shows you only part of the result. The **public leaderboard**
is the RMSE on about a third of the test pages, shown right after each upload.
The **private leaderboard** is the RMSE on the other two thirds; it stays
hidden until the deadline, and it alone decides the ranking and the signature
line. A third of the pages is a handful of sheets, so two versions of a model
that differ by a few thousandths on the public board are often in the opposite
order on the private one. Worse, every choice you make by looking at the public
score fits those few pages a little more: after a few weeks of tuning on it,
the public score flatters you and the private one, revealed at the end, does
not. With five uploads a day you also cannot test much there. The folds have
none of these problems: they are yours, as many runs as you like, and the
photographs they hold out never shaped the model.

Train on three folds and score the fourth:

```bash
docker compose run --rm dev python -m src.train --fold 0             # folds 1-3 train, fold 0 validates
```

It prints the validation RMSE after every epoch and writes the predictions to
`models/reference/*_val.csv`. Run all four (`--fold 0`, `1`, `2`, `3`); the
number to compare is the RMSE of the four validation files pooled together,
the out-of-fold RMSE, which is 0.194 for the reference. The fold split is by
`group_strict` (lab 3): the six strict units of the training set are dealt
into 4 folds of 370 to 560 photographs, and no page or layout is on both
sides.

Once all four folds have finished, score their output folder from the repository root:

```bash
docker compose run --rm dev python scripts/oof.py models/lr1e-3
```

Use one folder per experiment and seed. It must contain exactly four
`*_val.csv` files, with `usability`, `pred` and `eval_ok` columns, as written by
`src.train`. The script prints each fold's RMSE and the pooled out-of-fold
RMSE, keeping only `eval_ok == 1` rows. The pooled score is computed over all
those rows, rather than averaging the four fold RMSEs.

Each invocation also logs `oof_rmse` and `n_eval_ok` to the `snap-or-retake`
W&B project as a new `<folder-name>_oof` summary run, in the same group as the
fold runs (`lr1e-3` in this example). To calculate the scores without creating
another W&B run:

```bash
docker compose run --rm -e WANDB_MODE=disabled dev python scripts/oof.py models/lr1e-3
```

For argument help, run `docker compose run --rm dev python scripts/oof.py --help`.

Everything that changes the result is in `configs/reference.yaml`. To try
something, copy it (`cp configs/reference.yaml configs/my_try.yaml`), change
the copy, and pass `--config configs/my_try.yaml` to `train`. Keep every
config you submitted from; rule 7 asks you to reproduce the submission.

**Config switches from the course labs** (all optional; without them a
config trains exactly as before): `model.name` (`smallcnn`, `mlp`, a
torchvision network without a dot such as `resnet18`, `efficientnet_b0`,
`convnext_tiny`, or any timm name with its tag), `model.freeze` (`none`,
`trunk`, `backbone`; torchvision networks), `model.norm` (`batch`, `group`),
`model.block` (`plain`, `res`), `train.augment` (`safe`, `none`, `jitter`,
`blur`), `train.select` (`last`, `best`, `inner`), `train.shuffle_labels`, and
`split.column: random` (only to measure how much a random split flatters).

## Before a long run: the checks

Whenever you change the network, the loss or the input, run lab 4's checks
before you spend an hour of training on the change:

```bash
docker compose run --rm dev python scripts/sanity.py --config configs/my_try.yaml
```

They take seconds on a GPU and a minute or two on a CPU, and each prints PASS
or FAIL:

1. **one forward pass**: one finite number per photograph, a prediction in [0, 1];
2. **the loss before training**: about the loss of predicting the training
   mean, because the output bias starts there;
3. **overfit one batch**: trained on 16 photographs only, the loss falls below
   0.001. If it cannot, there is a bug, and more data will not fix it;
4. **the same seed twice**: two short runs from one seed give the same losses,
   or no two of your runs can be compared.

The checks use the network (`src/model.py`), the image size of the config, and
the loss with its prediction (`src/loss.py`), the same ones `train.py` and
`predict.py` use. A failed check exits with an error, so
`python scripts/sanity.py --config ... && python -m src.train ...` never starts
a run that cannot learn.

## Weights & Biases

Every run of `src.train` logs its config, its curves (training and validation
RMSE, learning rate, per epoch) and its final validation RMSE to the W&B
project `snap-or-retake`. The four fold runs of one experiment share a group
named after their `--out` folder, so `models/lr1e-3` shows up as the group
`lr1e-3`. `EXPERIMENTS.md` stays the record you hand in; W&B is where you
compare curves and look up what a run did.

`WANDB_MODE` in `.env` decides where the logs go: `online` (the default),
`offline` (into `wandb/`, uploaded later with `wandb sync wandb/offline-run-*`),
or `disabled`. Without a key the run is logged anonymously, with a link you can
claim later; without a network it falls back to offline. Logging never changes
a result: the run starts before the seed is set.

## What is in it, and why

| file | what |
|---|---|
| `configs/reference.yaml` | data paths, image size, the network's widths, the training schedule |
| `src/config.py` | reads the config; the seed, the device, mixed precision |
| `src/data.py` | the tables, the folds, the resize, the letterbox, the augmentation: everything that touches pixels |
| `src/model.py` | the network, and loading it back from a checkpoint |
| `src/loss.py` | the loss, and how the network's output becomes a prediction: change the two together |
| `src/optim.py` | the parameter groups and the learning-rate schedule |
| `src/evaluate.py` | predictions for a set of photographs, and the RMSE |
| `src/prepare.py` | resizes every photograph once to 1024 px on the long side |
| `src/train.py` | one training run, on three folds or on all of them: puts the pieces above together |
| `src/predict.py` | one or more checkpoints in, a submission out |
| `src/tracking.py` | the Weights & Biases logging of `train.py` |
| `scripts/sanity.py` | the checks before training (lab 4) |
| `scripts/oof.py` | per-fold and pooled out-of-fold RMSE, with a W&B group summary |
| `scripts/check_submission.py` | checks a submission file before you upload it |
| `scripts/check_lab6.py` | the checks of lab 6's `PretrainedCNN`, freezing and parameter groups |
| `scripts/compare.py` | is run B better than run A? A paired bootstrap over whole pages (lab 4) |
| `scripts/breakdown.py` | one run's out-of-fold error by family, language, font, size, photographer (lab 3) |
| `scripts/lr_range.py` | the learning-rate range test for a config (lab 4, extra E2) |
| `scripts/baseline.py` | lab 3's handcrafted features + gradient boosting on the same four folds |
| `scripts/build_tables.py` | decodes the cached photographs once into memory-mapped arrays; training reads them instead of the JPEGs (same pixels, a tenth of the CPU) |
| `scripts/submit.py` | checks and uploads a prediction CSV to Kaggle |
| `scripts/check_env.py` | checks the container, as in lab 3 |
| `EXPERIMENTS.md` | the template of your experiment log |
| `Dockerfile`, `docker-compose*.yml`, `requirements.txt` | lab 3's environment, unchanged |

The choices, and the lab each one comes from:

* **Validation by `group_strict`** (lab 3). A random split would put
  photographs of the same page on both sides and flatter the score by a fifth.
* **Grey pages at 768 px through a 7 × 7 stride-4 stem** (lab 4). The label is
  mostly about fine blur; at 256 px it is gone. The stem reads every pixel
  and hands a 192 px map to the rest of the network. The resize uses area
  averaging for the same reason.
* **Conv-BatchNorm-ReLU blocks, average and maximum pooling side by side**
  (lab 4). The average says how sharp the page is overall, the maximum how
  bad its worst region is.
* **He initialisation, the output bias at the training mean** (lecture 4,
  lab 4). The network returns a logit; the sigmoid is applied in the loss and
  in `predict`.
* **AdamW with weight decay on the weights only, warm-up then cosine, gradient
  clipping, 12 epochs, the last epoch kept** (lecture 5, lab 4). The number of
  epochs is fixed in advance, so the `all` run needs no validation set and a
  fold run measures exactly what the `all` run does.
* **Mirror and shift only** (lab 4). Brightness and blur are what the label
  measures; augmenting them trains the network on wrong labels.
* **MSE loss**, because the metric is RMSE.

## The competition pipeline (beyond the reference)

What the competition models add, in the order it runs. Every switch is in
`configs/defaults.yaml` (off by default); TRICKS.md is the per-trick ledger,
EXPERIMENTS.md the log of full-size runs, `reports/submissions.csv` the
uploads.

1. **Page masks.** `scripts/page_mask_sam.py`: Segment Anything
   (`facebook/sam-vit-huge`, Apache-2.0), prompted from the page's own text
   strokes; a ranker learned from hand marks (`scripts/sam_ranker.py`) picks
   the candidate. Hand marks are made in Label Studio on training photographs
   only (`scripts/label_masks.py`); `data/work/mask_final` = the hand truth
   for training photographs, the ranker's masks for test ones.
2. **The rectified page.** `scripts/rectify.py --corners sam --masks
   data/work/mask_sam_v4 --use-uncertain`: the mask's four corners warped to
   a flat A4, as the labelling pipeline did with its markers
   (`data/work/rect_v4_m0`). A second view of the same photograph.
3. **Pseudo-labels.** `scripts/pseudo.py`: per-fold teacher predictions on
   the test photographs (`data/work/pseudo/views11`); a fold's student only
   learns from teachers that never saw its validation pages.
4. **Training.** `scripts/run.py <config> <out>`: every seed x fold, skipping
   finished ones; `--ref` stops a clearly worse run early. Queue workers:
   `scripts/lane.sh` (TRICKS.md "Protocol").
5. **Decisions.** `scripts/compare.py a b`: OOF RMSE with a page bootstrap.
6. **Test predictions.** `scripts/test_preds.py` (every fold checkpoint);
   `scripts/repredict.py` (test-time augmentation on the validation
   photographs); `scripts/blend.py` (blends and calibration, nested).
7. **Upload.** `scripts/public_fit.py record` (the public score predicted from
   the OOF), `scripts/submit.py`, then `scripts/public_fit.py score`.

## Where to go from here

The reference is where lab 4 ended. None of the techniques that came after it
in the lectures and the labs is in it, and much of that matters on this data. Which parts,
and how much, is what your experiments are for. Code from your lab
repositories may be brought over, as long as it ends up as part of your
solution.

Two habits make the difference between four steps and four guesses:

* **One change at a time, four folds each.** A change that does not lower the
  out-of-fold RMSE does not help, however reasonable it sounds. Small
  differences on a single fold are noise.
* **Look at the errors.** The `*_val.csv` files have `family`. Where is the
  model worst, and why?

## The experiment log

The signature asks for at least four changes, each of which lowered the
out-of-fold RMSE compared with the step before it. Record them in
`EXPERIMENTS.md` at the root of this repository, as you go, not on the
deadline. Changes that did not help belong in it too; they just do not count
towards the four.

## What you hand in

The full rules are in `practices/README.md`, section 5. In short, four things:

1. **Kaggle predictions**, uploaded to the competition, with your final
   submission selected on *My Submissions*.
2. **A git repository whose `main` branch is your solution and nothing else**,
   runnable by someone else from its README:
   * the code that produced the selected submission, and the commands that
     run it;
   * the config of every step in your experiment log, so that each number in
     it can be reproduced;
   * `EXPERIMENTS.md` (item 4) and a README.

   Not on `main`: lab code, notebooks of abandoned ideas, copies of other
   pipelines, anything the submission does not use. Keep those on another
   branch or in another repository. A commit history that shows the work is
   welcome on `main`; dead code in its final state is not.
3. **The trained checkpoint behind your selected submission**: committed if it
   is small enough, otherwise a download link in the README with the file's
   size and SHA-256 checksum.
4. **The experiment log**, `EXPERIMENTS.md`: one table, from the reference to
   your selected submission.

## Without a GPU of your own

**Kaggle Notebooks** give a free weekly GPU quota (*Settings → Accelerator →
GPU*; your phone number has to be verified). Kaggle sets the number of hours
itself: it is 30 a week as this is written, shown under the accelerator in
*Session options*. In a new notebook, add the competition and
the training dataset as inputs (*Add Input*), switch *Internet* on (for
`git clone`, W&B and any pretrained weights), add your W&B key as a Kaggle
*Secret* named `WANDB_API_KEY`, then:

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")   # or WANDB_MODE=disabled
os.environ["PYTHONPATH"] = "."          # what the Docker image sets: scripts/sanity.py imports src
!git clone https://<token>@github.com/<you>/snap-or-retake.git repo
%cd repo
!ln -s /kaggle/input/<training-dataset>/train data/raw/train
!cp /kaggle/input/<training-dataset>/train.csv data/raw/
!ln -s /kaggle/input/<competition>/test data/raw/test
!cp /kaggle/input/<competition>/sample_submission.csv data/raw/
!python -m src.prepare && python -m src.train --fold all
!python -m src.predict models/reference/smallcnn_768_foldall_seed42.pt
```

Look up the two `/kaggle/input/...` folder names in the notebook's input panel.
A private repository needs a GitHub token with read access in the URL (add it
as a Kaggle *Secret*, never in the notebook's text). Download the checkpoint
and the submission from the *Output* panel and commit the config you trained
with; the checkpoint goes where [What you hand in](#what-you-hand-in) says.
**Colab** works the same way with the data copied to a private Google Drive.
Either way the photographs stay private: never a public notebook, never a
public link.
