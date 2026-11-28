# Keep native pixels to predict OCR usability

The research says one thing clearly: **OCR usability is decided by stroke-level detail only a few pixels wide**. The biggest gains will therefore come from keeping native resolution, not from a more exotic backbone or loss. Concretely, that means native-resolution crops ("tiles") taken from the text areas, pooled into one score with learned weights, plus a small whole-page view. In this dataset the photos are at most 2048 px on the long side, mostly 1536×2048. About a fifth of the training photos (388 of 1841) are set in 7–7.5 pt type. Their x-height (the height of a lowercase letter) is roughly 10 px at native resolution, which is where Tesseract's documented accuracy cliff sits. The 768 px resize shrinks it to about 4 px, so the current baseline throws away the evidence the label depends on.

Published document-quality numbers make the problem look easier than it is. They mostly rank blur levels within each document. Pooled across documents, the same method falls from **0.94 to 0.65 correlation**. The only RMSE figures found for a 0–1 OCR-accuracy target are **0.146–0.211**, and that is on an easier benchmark. Our cross-validation (CV) also understates the leaderboard. The reference goes from 0.194 CV to 0.210 private, and the constant predictor from 0.230 to 0.275. So a 0.143-CV ResNet-18 probably lands right at the 0.157 signature line. Getting into the top five needs roughly **CV ≤ 0.135**, from models that do not shrink predictions toward the training mean, because the test labels are more spread out.

The plan below orders about a dozen single changes so that each one can be logged. The cheap, likely wins come first (higher resolution, sigmoid/BCE head, weight averaging, an ImageNet-22k ConvNeXt), and the tile model comes after them. On calibration: use a cross-fitted two-parameter linear map; isotonic regression is out. Several ideas need a ruling from course staff before we rely on them: text detectors, the Donut encoder, OCR-labelled synthetic data, and external OCR-labelled datasets. Classical image processing gives a rule-safe text mask in the meantime.

## OCR fails at a pixel-size knee, and the 768 px resize crosses it

OCR accuracy does not fall off linearly as an image gets worse. It stays roughly flat while characters are large and sharp enough, then collapses.

- **Resolution.** In a 2025 Tesseract resolution sweep on Gallica scans, CER approached 100% for about half the documents at ~30% of base resolution, improved rapidly between 35% and 60%, and stabilised beyond ~55%. The authors call the low-resolution decline "exponential" ([Boubehziz et al. 2025](https://digital.library.unt.edu/ark:/67531/metadc2543322/)).
- **Synthetic degradation.** Genalog's per-degradation tests show the same shape. Going from no degradation to "light" adds about 0.2 points of CER, while going from "light" to "heavy" adds about 9 points (0.3% → 0.5% → 9.7% on CoNLL) ([Genalog, arXiv 2108.02899](https://ar5iv.labs.arxiv.org/html/2108.02899)).
- **Blur.** Synthetic text-line quality stays high below a Gaussian σ of about 1.5 px and then decays fast ([Li et al. 2019](https://arxiv.org/abs/1906.01907)).
- **What drives the knee.** The variable is character size in pixels, not DPI. Tesseract's own FAQ puts a 10 pt, 300 dpi x-height at about 20 px. It warns that below 10 px "you have very little chance of accurate results", that below about 8 px most text is "noise removed", and that the LSTM engine has a soft *maximum* near 30 px ([tessdoc FAQ](https://github.com/tesseract-ocr/tessdoc/blob/main/tess3/FAQ-Old.md)). Practitioner guidance likewise says x-height beats DPI as a predictor ([iDigBio](https://www.idigbio.org/wiki/index.php/Technical_Issues)).

Now apply this to our data. Pixel dimensions were read from the JPEG headers of every fourth image: most are 1536×2048, the rest at most 2048 on the long side. Font sizes in `/home/boti/DL/snap-or-retake/data/raw/train.csv` run from 7 to 13 pt. An A4 page filling a 1536 px-wide frame gives at most ~185 px per inch. That makes a 7.5 pt x-height about **9–10 px natively** and about **3.6 px after resizing to 768 px**, well past the cliff. Even 13 pt type is only ~17 px natively.

Two inferences follow:

- **Native resolution is the best bet.** The label's variation is concentrated in exactly the range a downscale destroys.
- **Synthetic downscaling of these photos is almost always harmful, never helpful.** Nearly all text sits below Tesseract's ~30 px ceiling, so the "downscaling can help very large text" caveat rarely applies here. Narrow receipts photographed close up are the likely exception; check them.

Blur matters relative to letter size: the same σ in pixels wrecks 10 px text and barely touches 30 px text. A model therefore has to see blur and scale together. A native-resolution crop shows the real pixel scale. A resized whole page confounds "small but sharp" with "large but blurred".

The unknown label engine adds variance that the network has to absorb.

- **Engines disagree.** On the SOC benchmark, FineReader, Tesseract and Omnipage "have huge difference in accuracy" on the same images ([CG-DIQA](https://arxiv.org/abs/1807.04047)). On SmartDoc-QA, the same handcrafted model scores RMSE 0.146 against Tesseract labels but 0.211 against FineReader labels ([Krithika et al. 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)).
- **Tesseract is fragile.** Its CER correlates strongly with blur and shadow gradients, whereas PaddleOCR's correlations are weak ([arXiv 2511.13523](https://arxiv.org/pdf/2511.13523)). It is also more noise-sensitive than commercial OCR, especially to blur ([Hegghammer 2022](https://link.springer.com/10.1007/s42001-021-00149-1)).
- **Diacritics are a known weak spot.** Tesseract's FAQ says accents "are ignored/cause garbage output" ([tessdoc FAQ](https://github.com/tesseract-ocr/tessdoc/blob/main/tess3/FAQ-Old.md)). In our training labels, Hungarian pages average **0.732** usability against **0.765** for English (computed from `train.csv`). Language is not available at test time, so the model must learn accent-dense pages visually or live with the gap.

Our label distribution is also lopsided. The mean is 0.748 (SD 0.234), **14.6% of labels are ≥ 0.98**, and only 0.2% are ≤ 0.05. The `table` family averages 0.666, against roughly 0.75–0.81 for the other families. So saturation is a top-end problem, and the low tail is thin.

Human-perceived quality is the wrong proxy for this label.

- "A document image which is human readable is often not machine readable" ([Buffalo](https://researchconnect.buffalo.edu/en/publications/assessment-of-image-quality-to-predict-readability-of-documents/)).
- Generic no-reference image-quality scores (BRISQUE, NIQE, FRIQUEE, PIQA) barely change while OCR accuracy varies widely ([Krithika et al. 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)).
- Zero-shot multimodal LLMs reach at best **SRCC 0.46** on SmartDoc-QA, and GPT-4o only 0.13 ([Q-Doc](https://arxiv.org/abs/2511.11410)).

Anything trained on human opinion scores (KonIQ, SPAQ, DIQA-5000) is at most a starting point for initialisation, never a target.

## Published DIQA scores flatter; pooled RMSE near 0.15 is the honest yardstick

Only two public camera-document benchmarks are labelled by OCR accuracy, and both are tiny in document count, like ours:

- **SOC**: 175 images of 25 documents, focal blur only.
- **SmartDoc-QA**: 4,260 images of 30 documents, cleaned to 2,130 in some papers ([Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692); [Q-Doc](https://arxiv.org/abs/2511.11410); [DocIQ](https://arxiv.org/abs/2509.17012)).

Headline SOC correlations of 0.95–0.97 come from a **median per-document** protocol, in which each correlation only ranks 6–8 blur levels of a single page. Rusiñol et al. measured the gap directly: their focus measures reach median per-document LCC 0.9378 but **pooled LCC 0.6467**, and they call the per-document protocol "biased to produce overoptimistic results" ([Rusiñol, Chazalon, Ogier 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)). CG-DIQA drops from 0.984 to 0.906 in the same way ([CG-DIQA](https://arxiv.org/abs/1807.04047)). That protocol removes exactly what makes our task hard: calibrating across pages with different fonts, layouts and paper damage. Our `group_strict` folds keep that difficulty, which is why our numbers look worse than the papers'.

Architecture matters less than resolution and text-focused pooling. When DocIQ retrained generic image-quality models on SmartDoc-QA, they all landed between **SRCC 0.865 and 0.892**. DocIQ itself reached **0.909**, using a ResNet-50 at 1600×1600 with a layout-mask channel ([DocIQ](https://arxiv.org/html/2509.17012)). In its ablation, removing the layout path cost only 0.0115 SRCC, while removing the multi-level feature fusion cost 0.0323.

The only RMSE numbers found are 0.146 and 0.211, from 12 handcrafted features plus XGBoost on SmartDoc-QA. That paper does not say whether its split separates documents, and it has internal inconsistencies ([Krithika et al. 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)). Our 0.143 CV under strict grouping is therefore already competitive with the literature. Further gains have to come from what the literature under-uses: native-resolution detail and text-weighted pooling.

Two anchor points from the course README turn CV into a leaderboard forecast ([README](/home/boti/DL/snap-or-retake/README.md)). The reference goes from 0.194 CV to 0.210 private (**+8%**). The constant predictor goes from 0.230 to 0.275 (**+20%**). The constant's gap is pure label spread: the test labels are more dispersed. Any model that shrinks toward 0.748 inherits part of that penalty.

Applying +8–12% to 0.143 gives **~0.155–0.160 private**, right on the signature line. This is an inference from two points, not a measured relation, but it sets the working target: CV of 0.135 or lower, with no shrinkage. With only six `group_strict` groups across four folds, a single-seed difference of a few thousandths is noise. Bouthillier et al. show that split, seed and hyperparameter variance can flip benchmark conclusions, and that randomising several sources of variation at once is a cheap way to estimate it ([MLSys 2021](https://arxiv.org/abs/2103.03098)).

## Winning designs score text at native resolution and pool pessimistically

Three lines of evidence point to the same model shape.

**First, the document-quality (DIQA) literature scores text regions, not whole pages.**
- Kang et al. drop blank patches with Otsu thresholding, score the rest with a CNN, and average the patch scores ([Kang 2014](https://researchconnect.buffalo.edu/en/publications/a-deep-learning-approach-to-document-image-quality-assessment/)).
- Li et al. 2019 detect text lines, score each one, and pool with **area-weighted** averaging. Splitting the page into tiles before detection raised SmartDoc-QA LCC from 68.96 to 71.93 ([arXiv 1906.01907](https://arxiv.org/abs/1906.01907)).
- CG-DIQA uses the spread of Sobel gradients over MSER character candidates. The *count* of detectable characters itself tracks quality: 48 at 33.6% OCR accuracy, 1,615 at 93% ([CG-DIQA](https://arxiv.org/abs/1807.04047)).
- Rusiñol et al. searched more than 16 million subsets of 24 focus measures. **Taking the most pessimistic one (combMIN) fused best**, and gradient-family measures dominated ([DAS 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)). A 2026 ablation found that removing the Tenengrad features hurt most ([Krithika et al.](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)).

CER is a character-weighted average of local errors, but OCR fails abruptly region by region. The right pooling is therefore a text-mass-weighted mean plus a pessimistic, low-percentile term.

**Second, the high-resolution image-quality challenges were won by multi-view models.**
- **AIM 2024 UHD-IQA winner (SJTU)**: three Swin-T branches seeing a global downsample, a "fragment" canvas of **32×32 native-resolution patches sampled on a 15×15 grid**, and a centre crop. Trained with MSE plus a ranking (fidelity) loss; RMSE 0.0615, under 50 GMACs.
- **Runner-up (GS-PIQA)**: averaged **10 random samplings** at test time.
- **Third (CIPLAB)**: used multi-scale inputs and placed second on the out-of-distribution "exclusive" split ([AIM 2024 report](https://arxiv.org/html/2409.16271v1)).
- **MANIQA**, first in the NTIRE 2022 no-reference track, predicts a **score and a weight per patch** and outputs their weighted sum ([arXiv 2204.08958](https://arxiv.org/abs/2204.08958)). Gated attention multiple-instance learning (MIL) is the general form of that head ([Ilse et al.](https://arxiv.org/abs/1802.04712)).

A uniform fragment grid would waste most samples on margins, so on a page, tile sampling should follow a text-density map.

**Third, small-data Kaggle regression under shift rewards preserving pretrained features.**
- **PetFinder Pawpularity** (RMSE on a noisy target) was won with **frozen features from several backbones plus CLIP, fed to an SVR**, with feature sets chosen by hill-climbing on out-of-fold (OOF) RMSE. Other top teams fine-tuned with **BCE on the target scaled to [0,1]** ([zenn.dev summary](https://zenn.dev/kohecchi/articles/efc6d291dec289); [PETS-SWINF](https://arxiv.org/pdf/2201.06061)).
- **LP-FT** (fit a linear head first, then fine-tune) addresses a specific problem. On ten shift benchmarks, full fine-tuning gave ~2% higher in-distribution accuracy but **~7% lower out-of-distribution accuracy** than linear probing, and LP-FT fixed it ([Kumar et al.](https://arxiv.org/abs/2202.10054)).
- **Weight averaging** (SWA, SWAD, EMA) finds flatter minima. In SWAD's study, **mixup and CutMix did not help out of domain** ([SWAD](https://arxiv.org/pdf/2102.08604)).
- **Plain training (ERM) is hard to beat.** DomainBed found no domain-generalisation algorithm beating tuned ERM by more than ~1 point ([DomainBed](https://arxiv.org/abs/2007.01434)).

The result is that the model itself should change. Its input becomes text-biased native-resolution tiles, scored by a shared encoder pretrained on ImageNet-22k. Pooling combines learned score×weight with a soft minimum, alongside a 448–512 px whole-page branch that catches cropping, glare, shadow and perspective. The output is a sigmoid, trained with MSE or BCE plus at most a small correlation term, with weight averaging and a fixed epoch count. The training recipe should not be exotic.

## A ladder of single changes, cheapest likely wins first

Run the protocol first; it does not count as a step. Fix the `group_strict` fold assignment for the whole project. Score pooled OOF RMSE on `eval_ok` rows only (47 training rows are excluded). Run the current best model with three seeds and record the standard deviation of OOF RMSE. Set up a paired bootstrap that resamples groups (or the 60 pages). Treat any gain smaller than about twice the seed SD as unconfirmed, and report every step as the mean over the same seeds.

Use a fixed number of epochs (the reference keeps the last epoch) or the final EMA weights. Per-fold early stopping selects on noise in about 460 validation images and inflates OOF ([training-tricks evidence](https://arxiv.org/pdf/2102.08604)). The log rules also say an ensemble counts as one step however many models it contains ([EXPERIMENTS.md](/home/boti/DL/snap-or-retake/EXPERIMENTS.md)). That is why the ladder front-loads changes to a single model.

| # | Single change on top of the last kept step | Why it should lower OOF RMSE | Evidence | Cost |
|---|---|---|---|---|
| 1 | Small CNN → ImageNet ResNet-18 (`resnet18.a1_in1k`), RGB, 768 px (log it if not yet logged; ≈0.143 CV) | Pretrained low-level filters on 60 pages | known baseline | low |
| 2 | Input long side 768 → **1024** px, same net; AMP, gradient checkpointing, BN in eval mode, gradient accumulation to effective batch 16. If it helps, 1024 → 1280/1536 as the next separate step | Keeps 7.5 pt x-height near 5 px instead of 3.6 px | [Tesseract FAQ](https://github.com/tesseract-ocr/tessdoc/blob/main/tess3/FAQ-Old.md), [DocIQ 1600 px](https://arxiv.org/abs/2509.17012) | low |
| 3 | Linear head → **sigmoid output + BCE-with-logits** on usability | Bounded output; the gradient does not vanish near 1, where 14.6% of labels sit | [PETS-SWINF](https://arxiv.org/pdf/2201.06061), [WACV 2026 sigmoid head](https://arxiv.org/html/2509.17374v2) | very low |
| 4 | **EMA of weights** (decay ≈0.999 per step), keep the final EMA | Flat minima; less checkpoint noise | [SWAD](https://arxiv.org/pdf/2102.08604) | very low |
| 5 | Backbone → **`convnext_tiny.fb_in22k_ft_in1k_384`** at the best resolution (AdamW, backbone lr 2e-4 / head 1e-3, drop path 0.1) | IN-22k features; stride-4 stem keeps strokes; LayerNorm tolerates batch 2–8 | [backbone licenses/specs](https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k_384) | medium |
| 6 | Whole-image input → **bag of text-biased native-resolution tiles** (train: 16–32 random 256–384 px tiles drawn by a Sauvola/ink-density map from a 512 px copy; inference: all text tiles), shared encoder, **MANIQA score×weight pooling** | Native pixel scale; pooling focused on text; new tiles every epoch act as augmentation | [Kang 2014](https://researchconnect.buffalo.edu/en/publications/a-deep-learning-approach-to-document-image-quality-assessment/), [MANIQA](https://arxiv.org/abs/2204.08958), [Ilse MIL](https://arxiv.org/abs/1802.04712) | high |
| 7 | Add a **soft-min / low-quantile (or GeM) term** to the tile pooling | OCR collapses wherever any region passes the knee; combMIN fused best | [Rusiñol 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf), [GeM](https://arxiv.org/abs/1711.02512) | low |
| 8 | Add a **global 448–512 px page branch**, concatenated with the pooled tiles | Cropping, glare, shadow and perspective are page-scale effects | [UIQA/AIM 2024](https://arxiv.org/html/2409.16271v1) | medium |
| 9 | Auxiliary head: **regress `size_pt`** (all images; loss weight 0.1–0.3) | Forces the net to measure text scale, the term that interacts with blur | inference; [multi-task notes](https://zenn.dev/kohecchi/articles/efc6d291dec289) | low |
| 10 | Auxiliary heads: **masked defect-tag BCE + mean rating** from `train_consensus.csv` (669 images) | Near-causal labels for blur, low resolution, low light, cropping | inference | low |
| 11 | **Monotone ranking hinge** on synthetic degradations of train and test tiles: f(x) ≥ f(deg(x)), margin 0, ties allowed near 1, using blur, noise, low-quality JPEG, darkening, ≥1.5× downscale | Free supervision from the known direction of the label change; uses test pages and phones with no labels | [RankIQA](https://arxiv.org/abs/1707.08347v1) | medium |
| 12 | **Stack** CNN OOF predictions with text-masked classical features (Tenengrad, gradient energy, Laplacian variance, Sobel SD on connected-component pixels, x-height estimate, blur/x-height ratio, glare fraction, page coverage) in a GBM or ridge, cross-fitted | Gradient features are the strongest cheap DIQA predictors and are decorrelated from the CNN | [CG-DIQA](https://arxiv.org/abs/1807.04047), [Krithika 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full) | medium |
| 13 | **Ensemble** seeds × 2 backbones × views, with non-negative OOF hill-climbing (counts once) | The most reliable RMSE gain in Kaggle regression | [Pawpularity](https://zenn.dev/kohecchi/articles/efc6d291dec289) | low |
| 14 | **Cross-fitted linear calibration** a + b·pred, clipped to [0,1] (fit on three folds' OOF, apply to the fourth) | Removes the remaining scale bias without memorising OOF | reconciled below | very low |

The order is deliberate.

- **Steps 2–5 are cheap and likely to help.** They should secure the four required improvements before the big architectural bet.
- **Step 2 doubles as a diagnostic.** If 1024 px brings nothing, either the receptive field or the downsampling is not the bottleneck, and the tile model's expected payoff falls.
- **Steps 6–8 rebuild the input pipeline** and may take two attempts. Keep the global model from step 5 as a stacking partner either way.
- **Steps 9–11 add training signal without new inputs**, so they stay within the prediction-time rules.

Second-tier ideas have weaker or riskier evidence; try them after the main ladder if the GPU budget allows.

| Idea | Why it is second tier |
|---|---|
| LP-FT: fit a ridge head on frozen features, then fine-tune from it | Strong out-of-distribution evidence ([LP-FT](https://arxiv.org/abs/2202.10054)), but with low-level targets and an already fine-tuned baseline, the gain is unknown |
| Layer-wise LR decay 0.75 for any ViT encoder | Standard for ViTs, irrelevant for CNNs ([MAE recipe](https://github.com/facebookresearch/mae/blob/main/FINETUNE.md)) |
| ARNIQA-style degradation-contrastive pretraining on train+test tiles, then fine-tune | Data-efficient (2.8M vs 65M samples; average SRCC 0.869) ([ARNIQA](https://ar5iv.labs.arxiv.org/html/2310.14918)), but effortful and the OOF gain is uncertain |
| Soft pseudo-labels on test photos from per-fold teachers, down-weighted | Used by UHD-IQA entries, but inherits shrinkage; OOF can only show it does no harm |
| Label-distribution smoothing (LDS) reweighting or a small RankSim/PLCC term | Gains concentrate in rare-label bins ([LDS](https://arxiv.org/abs/2102.09554v2), [RankSim](https://arxiv.org/abs/2205.15236)); counters shrinkage |
| C-Mixup (label-close pairs only), SAM optimizer | Modest out-of-distribution gains ([C-Mixup](https://arxiv.org/abs/2210.05775), [SWAD](https://arxiv.org/pdf/2102.08604)) |
| SigLIP2 ViT-B on native 512 px tiles with LoRA | Best foundation backbone for IQA at 512 px ([WACV 2026](https://arxiv.org/html/2509.17374v2)), but costly |
| Frozen NAFNet deblur residual as an extra channel | Blur-sensitive and MIT, but no transfer evidence ([NAFNet](https://github.com/megvii-research/NAFNet/blob/main/LICENSE)) |
| Train-only teacher from homography registration to the sharpest photo of each page | Full-reference sharpness targets with no OCR involved; speculative |

## ConvNeXt V1 and EfficientNetV2 lead the permissive backbone field

Almost every timm CNN weight is Apache-2.0. CNNs accept arbitrary input sizes, and their compute grows linearly with pixel count. That makes ImageNet-22k CNNs the cheapest strong option at 1024 px and above. ViTs cost roughly 7–10× more at the same resolution (estimated from ViT FLOP formulas) and only beat CNNs here if they see native-resolution tiles.

The image-quality transfer evidence is mixed:

- **Frozen linear probe on KonIQ:** ResNet-50 (PLCC 0.837) edges out CLIP-B/16 (0.828) and clearly beats DINOv2-B (0.701) ([DP-IQA](https://arxiv.org/html/2405.19996)).
- **LoRA at 512 px:** SigLIP2-SO400M ranks first (average SRCC 0.850) ([WACV 2026](https://arxiv.org/html/2509.17374v2)).
- **Frozen DINO features are a trap.** DINOv2 and DINOv3 were pretrained with explicit Gaussian-blur and colour-jitter augmentation ([dinov2 augmentations](https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/augmentations.py)), so their frozen features are pushed toward *ignoring* blur. Fine-tune them, or tap their shallow layers.

| Rank | Exact weight | License | Params | Pretrain | Suggested use |
|---|---|---|---|---|---|
| base | `resnet18.a1_in1k` | Apache-2.0 | 11.7M | IN-1k | current baseline; cheap tile encoder |
| 1 | `convnext_tiny.fb_in22k_ft_in1k_384` | Apache-2.0 | 28.6M | IN-22k | 1024–1536 px or 256–384 px tiles; ~93 GMACs at 1024 (est.) |
| 2 | `tf_efficientnetv2_s.in21k_ft_in1k` | Apache-2.0 | 21.6M | IN-21k | 1280 px; activation memory is the limit; ensemble partner |
| 3 | `convnext_small.fb_in22k_ft_in1k_384` | Apache-2.0 | 50.2M | IN-22k | if T is under capacity; 2× the cost |
| 4 | `resnet50d.ra4_e3600_r224_in1k` / `hgnetv2_b4.ssld_stage2_ft_in1k` | Apache-2.0 | 25.6M / 19.8M | IN-1k / IN-22k SSLD | cheap high-resolution diversity; HGNetV2 is the PP-OCR backbone family with no text training |
| 5 | `eca_nfnet_l1.ra2_in1k` | Apache-2.0 | 41.4M | IN-1k | no BatchNorm, which helps at micro-batch 2–4 |
| 6 | `vit_base_patch16_siglip_512.v2_webli` | Apache-2.0 | 93.5M | WebLI | native 512 px tiles, LoRA r 8–16 or layer-wise LR decay 0.75 |
| 7 | `vit_small_patch14_reg4_dinov2.lvd142m` | Apache-2.0 | 22.1M | LVD-142M | fully fine-tuned only, multi-layer features |
| flag | `vit_*_patch16_dinov3.lvd1689m`, `convnext_tiny.dinov3_lvd1689m` | DINOv3 custom (use restrictions; not OSI) | 21.6–85.6M | LVD-1689M | RoPE position embeddings, built for high resolution; only if the custom license is acceptable |
| on hold | `naver-clova-ix/donut-base` Swin-B encoder | MIT | ~74M (est.) | text reading on IIT-CDIP + SynthDoG | natively 2560×1920 and the most legibility-aware, but **OCR-trained: grey area, not used for now** |

Licenses and specs were read from the Hugging Face API and the primary repositories ([timm ConvNeXt](https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k_384); [EfficientNetV2](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k); [DINOv3 LICENSE](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md); [Donut](https://huggingface.co/naver-clova-ix/donut-base)). Several popular weights are not permissive:

- **ConvNeXt V2** (all FCMAE weights): CC-BY-NC-4.0 ([ConvNeXt-V2 README](https://github.com/facebookresearch/ConvNeXt-V2)).
- **MAE and Hiera:** CC-BY-NC. The HF Transformers port `facebook/vit-mae-base` is tagged Apache, but the upstream non-commercial license is authoritative ([MAE LICENSE](https://github.com/facebookresearch/mae/blob/main/LICENSE)).
- **RegNetY SWAG** weights: CC-BY-NC-4.0.
- **LayoutLMv3:** CC-BY-NC-SA, and it needs OCR text as input anyway.
- **Nougat:** CC-BY-NC.
- **FastViT** and **AIMv2:** Apple custom licenses.
- **pyiqa / IQA-PyTorch:** PolyForm Noncommercial, including its packaged weights ([LICENSE](https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/LICENSE)). Load MANIQA (Apache), ARNIQA (Apache) or HyperIQA/DBCNN (MIT) from their upstream repos instead.
- **AlbumentationsX:** AGPL. Pin the MIT `albumentations` ([repo](https://github.com/albumentations-team/AlbumentationsX)).

Image-quality weights trained on human opinion scores are worth little more than ImageNet here. Retrained generic architectures all land within ~0.03 SRCC of each other on OCR labels ([DocIQ](https://arxiv.org/html/2509.17012)).

## Augment geometry and hue, never sharpness, scale or exposure

The label is CER of an OCR run on these exact pixels. Any transform that changes pixels per character, sharpness, luminance contrast, noise, or the amount of visible text changes the true label. The reference already bans brightness and blur for this reason ([README](/home/boti/DL/snap-or-retake/README.md)).

Resizing is the subtle trap. MUSIQ showed that resizing and aspect-ratio changes alter perceived quality ([MUSIQ](https://arxiv.org/abs/2108.05997)). ARNIQA treats a half-scale copy of an image as a *hard negative*, i.e. a different quality ([ARNIQA](https://ar5iv.labs.arxiv.org/html/2310.14918)). And Tesseract's accuracy is defined in x-height pixels ([tessdoc FAQ](https://github.com/tesseract-ocr/tessdoc/blob/main/tess3/FAQ-Old.md)).

| Class | Transforms | Notes |
|---|---|---|
| Label-safe | horizontal mirror; small translations; random native-resolution tile sampling from text areas with the page-level label; mild hue/saturation jitter | The label engine works on luminance, so chroma is nearly free. Average several tile samplings at test time (GS-PIQA used 10) |
| Safe if trained with them, check in CV | vertical flip, 90°/180° rotation of tiles | Stroke statistics are unchanged, but a model that learns glyph shapes could be confused |
| Label-unsafe (never with the original label) | rescale or scale jitter, blur, sharpening, JPEG, noise, brightness/contrast/gamma, perspective, large rotation, crops that cut text from the global view, shadow or glare overlays, CutMix, vanilla mixup | Each one is a cause of CER. CutMix of a sharp and a blurred page has no label equal to the area-weighted mean, because OCR fails locally and non-linearly |
| Usable only with a known direction | blur, noise, JPEG, darkening, ≥1.5× downscale as ranking pairs (step 11); C-Mixup over label-close pairs only | One-sided constraint y(deg(x)) ≤ y(x); allow ties near usability 1 |

Three refinements.

- **The monotonicity assumption has documented exceptions.** EasyOCR occasionally improved under more blur ([IIUM study](https://irep.iium.edu.my/111176/2/111176_Analysis%20of%20Optical%20Character%20Recognition%20using%20EasyOCR%20under%20Image%20Degradation.pdf)), and Tesseract's ~30 px x-height ceiling means downscaling huge text can help. A margin of zero and ties at the top end absorb both cases. Our x-height estimates are mostly below 20 px, so downscale pairs are safe for nearly all photos.
- **Self-supervised pretraining on train and test images must not use SimCLR-style blur or strong colour augmentation.** Those teach the invariance we need the model *not* to have. Degradation-contrastive pretraining keeps the signal: positives share a degradation composition, and half-scale copies are negatives ([ARNIQA](https://ar5iv.labs.arxiv.org/html/2310.14918)).
- **Rectifying or unwarping the page before prediction removes label-relevant geometry and resamples pixels.** Use a contour-found page quad only to place tiles and to compute features (page coverage, skew), and keep the pixels native.

The synthesis tools are permissive: Augraphy (MIT) for LightingGradient, ShadowCast, ReflectedLight and LowLightNoise; albumentations (MIT) for blur PSFs and JPEG. Apply them in physical order: optics, then sensor, then ISP and compression ([Augraphy](https://github.com/sparkfish/augraphy)).

## Where the notes disagree, and the pitfalls that fake an OOF gain

The source notes conflict on several points. Each needs a ruling before an experiment depends on it.

| Issue | One position | Other position | Ruling and reasoning |
|---|---|---|---|
| Post-hoc calibration | The IQA and DIQA notes: fit isotonic or linear calibration on OOF predictions, then clip | The training-tricks note: avoid isotonic with ~60 effective pages; prefer a + b·pred, possibly shrunk halfway toward identity | **Cross-fitted linear only; isotonic as a diagnostic plot at most.** Isotonic regression fits a step function with dozens of free levels to OOF points that, in effect, come from only six strict groups. Scored on the same OOF, its gain is in-sample and illusory. Isotonic also pulls predictions toward local means, which *reduces* spread just as the test labels are *more* spread out, so it fights the CV-to-test shift. A sigmoid head already bounds the outputs. A two-parameter linear map fitted on three folds' OOF and applied to the fourth is honest to log, and it can only correct a global scale bias. A slope above 1 (a "stretch") cannot be justified on OOF and belongs only in a deliberately different second submission |
| Pseudo-labelling test photos | Common in winning UHD-IQA entries; fits the rules | Inherits teacher shrinkage; OOF cannot measure the benefit | **Late and optional.** Use soft labels from per-fold teachers with weight 0.3–0.5, and log it only if OOF improves. The test-spread fact argues against expecting much from it |
| Frozen features + SVR vs fine-tuning | Pawpularity's 1st place used frozen features | Frozen DINO features are blur-invariant; the signal is low-level | **Fine-tune the main model.** Use frozen features as an LP-FT initialisation and as a stacking member. Pawpularity's target was semantic, ours is optical |
| Colour jitter | Pawpularity's 3rd place used ColorJitter; the backbones note allows "very light" photometric jitter | The README and the synthetic-degradation note ban brightness/contrast/gamma | **Hue and saturation only.** Low light and faint print are labelled factors |
| Flips and rotations | Horizontal flip only | Vertical/90°/180° are fine for a text-agnostic model | Keep the reference's mirror; test rotations as their own step |
| Validation grouping | The DIQA note: group by layout (and phone) | We already use `group_strict` | **Keep `group_strict`**; it is stricter and matches what the leaderboard measures |
| Correlation losses | Challenge winners use PLCC, rank and fidelity losses as main terms | RMSE needs absolute scale | MSE/BCE stays the main term; a PLCC term at weight ≤0.3 only, as its own step |
| Tile pooling | Mean of patch scores (Kang), median (Li) | Area-weighted (Li), most pessimistic (Rusiñol) | Learned score×weight pooling, then add a soft-min as a separate step; neither has been compared under pooled cross-document RMSE |
| Text detectors | "Would comply, but check" | Borderline under "no OCR-derived features" | **Decided: not allowed.** Classical masks only |
| SSL on test photos | Contrastive pretraining with crops/flips works for unsupervised domain adaptation ([Connect, Not Collapse](https://arxiv.org/abs/2204.00570)) | Generic SimCLR augmentations make features blur-invariant | Degradation-contrastive (ARNIQA-style) views only |

Beyond these conflicts, eight pitfalls account for most fake or lost gains.

1. **Selecting on the validation fold.** Per-fold early stopping or best-epoch picking leaks the validation fold into the model choice.
2. **Fitting stackers or calibrators on the OOF predictions they are scored on.** Every second-level model has to be cross-fitted on the same folds.
3. **Calling single-seed differences improvements.** Measure the noise floor first.
4. **BatchNorm at micro-batches of 2–4.** Freeze it at high resolution, or use LayerNorm/GroupNorm backbones.
5. **Auxiliary heads on page-level identity.** Font family or layout heads reward recognising the page, which cannot transfer to unseen pages. `size_pt` is the safest auxiliary target ([training-tricks reasoning](https://zenn.dev/kohecchi/articles/efc6d291dec289)).
6. **Choosing final submissions by public leaderboard.** The public split is about a third of test. Pick the best-OOF ensemble plus a conservative variant, and use the leaderboard only to catch bugs against the 0.280 public constant.
7. **Downscaling test-time augmentation**, which is label-unsafe.
8. **Stream adaptation such as TENT at inference.** It uses information across test images and is forbidden ([TENT](https://arxiv.org/abs/2006.10726)).

## Rules decisions (answered 2026-11-25)

Questions 1–4 were answered by the competitor. Questions 5–8 are settled by the [Kaggle rules](https://www.kaggle.com/competitions/snap-or-retake/rules) and `practices/README.md`. Where the two conflict, Kaggle's rules take precedence for the competition; `practices/README.md` governs the course grade.

| # | Question | Decision | Consequence for the plan |
|---|---|---|---|
| 1 | Pretrained text-detection or layout model at prediction time | **No** | Classical text masks only (Sauvola, ink density, MSER, local variance) for tile selection and weighting |
| 2 | OCR-trained encoder without its decoder (Donut, Florence-2, Pix2Struct) | **Grey; not now** | Dropped from the shortlist; revisit only if everything else plateaus |
| 3 | OCR engine at training time only, to label synthetic data or distil | **No** | Synthetic degradations are used only as label-free ranking pairs (step 11) |
| 4 | External OCR-labelled DIQA data (SmartDoc-QA) or external unlabelled document photos | **No (assumed)** | Train data, unlabelled test images and our own synthetic data only |
| 5 | Train-only columns (`size_pt`, defect tags, ratings, `lang`) as auxiliary targets | **Allowed as targets**: the rules forbid metadata only as model input | Steps 9–10 stay; the heads are dropped at inference, so the model reads pixels only |
| 6 | Pseudo-labels and AdaBN on test images | **Allowed at training time**: `practices/README.md` lists "pretraining, domain adaptation, pseudo-labelling" with unlabelled test images, and Kaggle allows unlabelled test images | Second-tier pseudo-labelling and BN re-estimation are open. Any stream adaptation at inference (TENT) stays forbidden |
| 7 | Per-image TTA and the photo's pixel dimensions at prediction time | **Allowed**: both are computed from that one image ("one image in, one prediction out"; "the pixels themselves, at any resolution") | Tile-sampling TTA and a scale side-input are open. No downscaling TTA, for label reasons |
| 8 | Non-commercial or custom weight licenses | **Kaggle rule: weights must have a license that permits commercial use** | ConvNeXt V2 FCMAE, MAE, Hiera, RegNetY-SWAG, Nougat, LayoutLMv3 and pyiqa weights are **forbidden**. DINOv3 permits commercial use but has use restrictions, so it is a low priority. Stay with Apache/MIT/BSD weights |

## Conclusion

The research changes the question. It is not "which backbone regresses image quality best?" but "how do we let any decent backbone see characters at their true pixel size and weigh them the way CER does?" The physics (an x-height cliff near 8–10 px, with our smallest fonts sitting on it at native resolution), the DIQA record (text-weighted pooling, 1600 px inputs, pessimistic fusion), and the UHD-IQA winners (native fragments plus a global view) all agree. Our data makes the argument unusually concrete, because the default 768 px resize puts a fifth of the training photos below the cliff.

The second implication matters for the private leaderboard more than for CV. Test labels are more spread out than training labels, so methods that pull predictions toward the training mean pay twice: isotonic calibration, heavy pseudo-labelling, aggressive regularisation toward the constant. Each looks harmless on OOF and costs on test. The safest route to the top five is a native-resolution tile model with learned, pessimistic text-weighted pooling, a small set of well-separated ensemble members, and only cross-fitted linear post-processing, all within the rules decisions above.
