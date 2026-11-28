# Close the test shift, not the CV gap

The leaders' public score of about 0.103 is **lower than our own out-of-fold (OOF) RMSE of 0.1046**. Cross-validation (CV) gains alone therefore cannot get us there. On the measured relation, public² ≈ OOF² + 0.074², even a very good OOF of 0.097 lands near **0.122 public**. To reach 0.103, the test-specific error has to fall from about 0.074 to about 0.03 while OOF falls to about 0.099. The published literature does not answer the question directly. The best image-only OCR-accuracy predictors reach pooled PLCC of about 0.85–0.92, and the only published RMSE (0.146, handcrafted features + XGBoost) is worse than ours, so we are past the published frontier. The useful evidence is instead about mechanism.

Diagnostics run for this report change three assumptions in the research notes:

- **The hidden OCR engine is not Tesseract at default settings.** A page turned 90° scores 0.998, a page about 25° off-axis scores 1.0, and photos with an estimated x-height of about 5 px still read cleanly.
- **The "clean table at 0.3–0.4" failures are not a fixed layout ceiling of the page.** Every one of the 60 pages has a 90th-percentile usability of at least 0.79.
- **Our errors are conditional shrinkage toward the mean.** Labels below 0.5 are over-predicted by about 0.11, and 3% of photos carry 31% of the squared error.

The ranked plan therefore puts the label-bearing levers for test-only conditions first: synthetic physical damage with analytic labels, plus rotation augmentation that our labels show to be nearly label-preserving. Next come the levers that fix measured OOF biases: a native-resolution "fragment" view for blur, low light and low resolution, and classical scale and binarisation side-features. Pseudo-label variants, backbone swaps and adaptation tricks follow, as smaller and later bets.

## Leaders beat our CV, so the gap lives in the test shift

Our measured facts pin down the arithmetic. Two very different models, a ResNet-18 (OOF 0.1412 → public 0.159) and DINOv2 (OOF 0.107 → public 0.129), carry the same extra error on the public test: **sqrt(0.159² − 0.141²) = sqrt(0.129² − 0.107²) = 0.073**. CV gains transfer at about 87% ([EXPERIMENTS.md](/home/boti/DL/snap-or-retake/EXPERIMENTS.md)). Treating public MSE as OOF MSE plus a test-specific term gives the budget below.

| OOF RMSE | Test-specific term | Predicted public RMSE | What it would take |
|---|---|---|---|
| 0.1046 | 0.074 | 0.128 | today (0.12864 measured) |
| 0.100 | 0.074 | 0.124 | OOF work only, a strong outcome |
| 0.097 | 0.074 | 0.122 | OOF work only, an exceptional outcome |
| 0.100 | 0.050 | 0.112 | a third of the shift term removed |
| 0.0985 | 0.030 | 0.103 | the leaders' level |
| 0.104 | 0.000 | 0.104 | shift fully removed, no OOF gain |

The table is the main strategic finding: **anything that only improves OOF tops out around 0.12 public**. The leaders must be predicting variance in the test set that our models miss.

The constant predictor shows what kind of variance that is. It scores 0.230 in CV but **0.280 public and 0.275 private** ([README](/home/boti/DL/snap-or-retake/README.md)). Our best submission's test predictions have SD 0.214 around a mean of 0.735, against an implied public label SD near 0.28. Our model explains about 79% of the extra test variance relative to the constant. A leader with an OOF similar to ours would need to explain about 97% of it.

The README also warns that the public board covers about **a third of the test pages, "a handful of sheets"**, where differences of a few thousandths often reverse on the private board. Part of the leaders' margin may therefore be luck in which pages landed in the public third. That does not change the direction of the work.

The OOF residuals of the layer-decay DINOv2 model (`models/d_dinov2_ld`, 1,794 rows with `eval_ok`, RMSE 0.1063) show the error is **conditional shrinkage, not a global miscalibration**:

| Group | Count | Mean prediction error |
|---|---|---|
| labels < 0.3 | 117 | **+0.104** |
| labels 0.3–0.5 | 173 | **+0.114** |
| labels ≥ 0.9 | 630 | −0.051 |

The OOF slope of label on prediction is 1.06. That is why a linear recalibration did nothing: no single stretch fixes errors that depend on the photo. The **60 worst photos (3.3%) carry 31.5% of the squared error**, and 49 of them are over-predictions (27 tables, 14 sparse forms). The bias also tracks the human defect tags in `train_consensus.csv`:

| Defect tag (≥ 0.5) | Count | Mean prediction error |
|---|---|---|
| blur | 207 | **+0.056** |
| low resolution | 40 | **+0.058** |
| low light | 136 | **+0.040** |
| shadow | 122 | +0.023 |

The test set is shifted toward exactly these conditions. JPEG headers show **15.7% landscape photos in test against 8.4% in train**. Orientation alone, though, explains almost none of the gap. Landscape OOF RMSE is 0.117 against 0.105 for portrait. Re-weighting OOF to the test's landscape share moves RMSE by only about +0.001. The bulk of the 0.074 therefore has to come from conditions our labels barely cover: tears, stains, scribbles, crumpling and harsher low light, which the competition description says the test contains more of. A model that has never seen a torn or scribbled page predicts it near the mean, exactly as it does today for its rarest low-usability photos.

## The hidden OCR engine forgives rotation and tiny type

The notes reconstruct OCR failure from Tesseract's documentation:

- **Skew and orientation.** Line segmentation "reduces significantly if a page is too skewed", and the default page-segmentation mode (PSM 3) runs no orientation detection ([Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)). On a rotated-receipt benchmark, Tesseract fell from **49.06% to 24.06%** field accuracy when pages were rotated, and recovered to 48.99% after rotation correction ([Seeing Straight, arXiv 2511.04161](https://arxiv.org/html/2511.04161v2)).
- **Character size.** Character height in pixels, not DPI, governs accuracy, with about 20 px x-height preferred ([iDigBio](https://www.idigbio.org/wiki/index.php/Technical_Issues)).
- **Binarisation.** Global Otsu thresholding fails under uneven light ([Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)).
- **Reading order.** Because CER serialises the whole page, a reading-order mismatch counts as character errors even when every glyph is right ([Clausner et al., PRL 2020](https://primaresearch.org/publications/PRL_Clausner_FlexibleCharacterAccuracy)). A row-major vs column-major table mismatch predicts usability of roughly 1/k for k columns: 0.33–0.5, matching our clean-table failures.

**Our own labels contradict the first two mechanisms.** In the training set:

- `ph_9d9c5f93`, a Hungarian 8 pt prose page photographed sideways (text running vertically, page filling well under half the frame), scores **0.9977**.
- `ph_d9f23b8a`, a page rotated roughly 65° from horizontal, scores **1.0**.
- `ph_79c2ed68`, an upside-down page, scores 0.07, but it is also dark and blurred.

By family, landscape photos score about the same as portrait ones:

| Family | Landscape | Portrait |
|---|---|---|
| prose | 0.742 | 0.799 |
| two-column | 0.808 | 0.805 |
| receipt | 0.840 | 0.784 |
| **table** | **0.546 (n = 67)** | **0.681** |

Tables are the only family with a real landscape penalty. A back-of-envelope scale estimate for `ph_9d9c5f93` (an A4 page spanning about 1,000 px, so about 3.4 px/mm) puts 8 pt x-height near **5 px**, half of Tesseract's "very little chance" threshold. Yet the page reads at 0.998.

Either the labelling pipeline runs a modern, rotation-robust engine, or it ran OCR on higher-resolution originals than the 2048 px copies we were given. Both mean the "knee" sits lower and depends more on blur relative to stroke width than the Tesseract literature implies. Rotation, at least by 90° and moderate angles on non-table pages, is close to label-preserving. This should be confirmed with a page-fixed-effects check (Action 0) before relying on it, but it reverses the notes' advice that rotation augmentation is unsafe.

**The table failures are not a page-level layout ceiling.** No page sits at 0.3–0.4: the lowest per-page 90th percentile is 0.786, and table pages have a median 90th percentile of 0.935. Only **16.7% of label variance lies between pages**. The rest varies from photo to photo of the same sheet.

The reading-order explanation can still hold, but as a stochastic, photo-level event: the engine's layout analysis sometimes merges or splits table rows depending on skew, perspective and crop. The landscape table penalty fits this. Part of that error is probably irreducible from the image. The cues that could predict it (residual skew within table pages, perspective foreshortening, ruling-line continuity) are classical and cheap. This also rules out a trick from the Kaggle notes: smoothing labels toward the page mean would erase most of the signal, since 83% of the variance is within-page.

## Classical pipelines are worth measuring, not preprocessing

The canonical OCR preparation pipeline is page crop → perspective rectification → orientation → deskew → illumination flattening → binarisation → despeckle → rescale to a target x-height → layout mode. It is well documented:

- **Tesseract and OCRmyPDF** document the standard stages ([Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html); [OCRmyPDF cookbook](https://ocrmypdf.readthedocs.io/en/latest/cookbook.html)).
- **Deskew** uses `minAreaRect` or projection-profile search ([PyImageSearch](https://pyimagesearch.com/2017/02/20/text-skew-correction-opencv-python/)).
- **Orientation** comes from ascender/descender asymmetry ([van Beusekom et al., IJDAR 2010](https://www.dfki.de/fileadmin/user_upload/import/4943_Joost-Orientation-Skew-Detection-IJDAR10.pdf)).
- **Binarisation** uses Sauvola, T = m·(1 + k(s/R − 1)), with a multiscale variant that is nearly insensitive to window size ([Lazzara & Géraud, IJDAR 2014](https://hal.archives-ouvertes.fr/hal-02181880)).
- **Curl** is handled by cubic-sheet dewarping from connected-component text lines (MIT, 5–25 s per image) ([Zucker, page_dewarp](https://mzucker.github.io/2016/08/15/page-dewarping.html)).

Geometric correction matters to OCR itself: dewarping cuts Tesseract CER on DocUNet from **0.397 to 0.174–0.210** ([DocReal, WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Yu_DocReal_Robust_Document_Dewarping_of_Real-Life_Images_via_Attention-Enhanced_Control_WACV_2024_paper.pdf)).

As predictors, classical features have a ceiling we have already hit. Twelve focus and skew features with XGBoost reach **RMSE 0.146** against Tesseract labels on SmartDoc-QA ([Frontiers 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)). Pooled correlations collapse from 0.94 per document to 0.65 across documents ([Rusiñol et al., DAS 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)). The strongest classical design, CG-DIQA, measures gradients only on MSER character patches and reaches pooled LCC 0.906 ([CG-DIQA](https://arxiv.org/abs/1807.04047)). The oldest useful idea is Blando et al.'s speckle, broken-character and size statistics, which classified about 85% of pages correctly across six OCR systems ([OSTI](https://www.osti.gov/biblio/46719-prediction-ocr-accuracy-using-simple-image-features)).

Our measured negatives fit this picture. Thirty sharpness features stacked with LightGBM, and sharpness maps fed as input channels, both failed. Blur is what the fine-tuned ViT already sees.

That leaves three legitimate jobs for classical processing:

- **Measuring what the 644 px network cannot see.** Native x-height from connected-component height modes; median stroke width from a distance transform; blur width relative to stroke width; noise from the Immerkaer or wavelet-MAD estimator on background; and "Otsu failure" (the fraction of text CCs from a background-normalised Sauvola mask that vanish or merge under global Otsu on the raw photo). Table cues: ruling-line length, intersections, residual skew. Damage cues: page-mask solidity for tears, large dark non-text blobs, coloured non-print strokes.
- **Supplying masks.** A Sauvola/connected-component text mask places fragments and measures the occluded-text fraction f for synthetic labels. MSER and Sauvola are hand-crafted, so they are rule-safe, unlike pretrained detectors.
- **Optionally, a rectified second view.** Rectification should never replace the raw input, because the label was computed on raw pixels.

Fusion should go through a small MLP into the network head, trained end to end, since cross-fitted stackers did not transfer across page groups. First, screen every feature by its Spearman correlation with OOF residuals and keep only |ρ| > 0.1. Page-identifying features such as cell counts must be noised or dropped, because they let a 1,841-photo, 60-page model memorise pages.

## Native fragments and multi-view input lead the deep-learning evidence

The strongest deep-learning evidence for high-resolution quality prediction is multi-view input that keeps native pixels. In the AIM 2024 UHD-IQA winner, a "fragments" branch reached **SRCC 0.791 against 0.721** for a resized view. Fragments are 32×32 native-resolution mini-patches on a 15×15 grid, spliced into one 480 px image. Fusing fragments with the resized global view gave 0.811 ([arXiv 2409.00749](https://arxiv.org/html/2409.00749v1)). SAMA adds a coarse scale to the fragments and gains a further 0.007–0.017 SRCC on KonIQ and SPAQ ([SAMA](https://arxiv.org/html/2401.02614v1)). MUSIQ found that fusing full-resolution and resized scales in one model (PLCC 0.739) beat averaging separate per-scale models (0.710), and that keeping the aspect ratio helped ([MUSIQ](https://ar5iv.labs.arxiv.org/html/2108.05997)).

The document-specific state of the art agrees on direction but uses a tool we may not. DocIQ reaches PLCC 0.922 on SmartDoc-QA character accuracy with a 1600 px ResNet-50 and a DocLayout-YOLO mask, which our rules forbid ([DocIQ](https://arxiv.org/abs/2509.17012)). Zero-shot multimodal LLMs stay below SRCC 0.45 ([Q-Doc](https://arxiv.org/abs/2511.11410)).

Our own null results line up with this once one detail is noticed. Our DINOv2 configs read a **1024 px colour JPEG cache** (`configs/d_dinov2_ld.yaml`). The 868 px run therefore added little new stroke detail, and no DINOv2 run has ever seen the native 2048 px pixels. Our failed native-tile model was an attention-MIL over large tiles on ConvNeXt, with no global view. The fragment design differs on every axis that mattered in UHD-IQA: dense uniform coverage, a single forward pass, and a global view kept alongside. The over-predicted blur, low-light and low-resolution groups (bias +0.04 to +0.06) are exactly what native strokes reveal.

Resolution can also be bought more cheaply:

- **Native aspect ratio.** A 644 px letterbox of a portrait A4 page uses only about 644×455 px for the page. A 644×910 grid (`dynamic_img_size=True` in timm) gives about 41% more pixels per stroke. timm's NaFlexViT supports variable aspect natively ([timm NaFlex](https://huggingface.co/blog/rwightman/timm-naflex)).
- **Patch dropout.** Dropping 50–75% of patches cuts compute and memory by at least half with equal or better accuracy, and by 5× on high-resolution medical images ([PatchDropout](https://arxiv.org/abs/2208.07220)). A drop rate that decreases over training beats a constant one ([NaViT](https://arxiv.org/html/2307.06304)).
- **LoRA.** On IQA, rank-4 LoRA beat both a frozen backbone and full fine-tuning for SigLIP2 ([Yadav et al., WACV 2026](https://arxiv.org/html/2509.17374v2)). Our layer-decay fine-tune already behaves like soft parameter-efficient tuning, so expect little.

Backbone swaps are a weak lever on our evidence (ViT-L 0.1075 and SigLIP2-B 0.1144 against ViT-B 0.1070). The IQA ranking that favours SigLIP2 and DINOv3 over DINOv2 ([Yadav et al.](https://arxiv.org/html/2509.17374v2)) did not hold for us. Licence status of the candidates:

| Licence | Backbones | Use here |
|---|---|---|
| Permissive and usable | DINOv2 (Apache-2.0), EVA-02 (MIT, [timm card](https://huggingface.co/timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k)), SigLIP2 (Apache-2.0), Perception Encoder (Apache-2.0 on its [HF card](https://huggingface.co/facebook/PE-Core-B16-224)) | allowed |
| **Needs the user's decision** | **DINOv3** (custom licence: royalty-free, with use restrictions, [LICENSE](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)); **C-RADIOv3/v4** (NVIDIA Open Model License, "enables commercial use", tested to 2048 px, [RADIO](https://github.com/NVlabs/RADIO)); **DiT** (MIT, but self-supervised on 42M IIT-CDIP document scans, [HF](https://huggingface.co/microsoft/dit-base)) | flagged; whether a document-pretrained encoder fits the no-text-model rule is a rules question, not a licence one |
| Excluded | AIMv2, Hiera, ConvNeXt V2, MAE, LayoutLMv3 (non-commercial or research-only weights, [ConvNeXt-V2](https://github.com/facebookresearch/ConvNeXt-V2), [Hiera](https://github.com/facebookresearch/hiera)) | not usable |

## Adaptation tricks plateau; only new label information moves the shift term

The domain-adaptation literature explains why our pseudo-label rounds 2 and 3 stalled, and why most adaptation tricks will not close a shift term that is model-independent:

- **Pseudo-label rounds.** In Noisy Student, round 1 gave most of the gain (+0.5 to +1.1 points). Later rounds needed a heavily noised student and a growing unlabelled ratio. A noise-free student scored below the supervised baseline ([Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)). For regression, MSE on pseudo-labels "enforces rigid fitting of incorrect pseudo-labels". The best fix, per-sample learned uncertainty weights, gains only about 1–4% MAE ([arXiv 2510.15266](https://arxiv.org/html/2510.15266)).
- **Continued self-supervised pretraining.** It helps frozen features a lot, but adds only about **+0 to +1.2 points after fine-tuning** ([ExPLoRA](https://arxiv.org/html/2406.10973v2)). It can hurt strong DINO models in their own domain ([DIET-CP](https://arxiv.org/html/2509.06990)).
- **Importance weighting.** It washes out once a deep net fits its training data, for weight ratios as extreme as 256:1 ([Byrd & Lipton, ICML 2019](https://proceedings.mlr.press/v97/byrd19a.html)).
- **Regression-specific alignment.** DARE-GRAM beats RSD on synthetic single-factor shifts ([DARE-GRAM](https://arxiv.org/pdf/2303.13325)). Forcing feature alignment, though, would squash real quality differences when the test simply contains more damage.
- **Per-image test-time training (TTT-MAE).** It is rule-compatible, but it gained about +1 point on a mild real shift against +11 on synthetic corruptions ([TTT-MAE](https://ar5iv.labs.arxiv.org/html/2209.07522)). It needs an MAE-pretrained encoder, and the official MAE weights are non-commercial.

The common thread is that **pseudo-labels cannot correct a teacher's bias on damage it has never seen**. Only new label information can, and synthetic damage with analytic labels is the one rule-compatible source of it.

Augraphy (MIT) provides procedural Stains, ShadowCast, Folding, NoisyLines, ColorPaper, BadPhotoCopy and Scribbles. Its line-scribble mode is safe. Its text-scribble mode downloads fonts from fontsquirrel, BindingsAndFasteners can pull images from Figshare, and the bundled paper textures are external images, so all three must stay off ([Augraphy](https://github.com/sparkfish/augraphy); [scribbles.py](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/scribbles.py)). ocrodeg's licence is ambiguous: its setup file says "BSD-style", but the repository has no LICENSE file ([ocrodeg](https://github.com/NVlabs/ocrodeg)). Tears need a custom recipe: a fractal polyline from a page edge, filled with desk colour sampled from our own photos, with a 2–6 px fibre rim.

The label transform follows from the CER definition. If a fraction f of characters is cleanly removed and the rest are read with the original error rate c, then CER′ = f + c(1 − f), so **usability′ = usability × (1 − f)**. This is a lower bound on damage: scribbles and stain edges also insert junk characters, so they need a tuned extra penalty. f comes from intersecting the synthetic damage mask with a classical text mask. No published measurement of OCR CER against occluded fraction was found, so the transform is derived, not validated. The `cropped` (51) and `other` (90) tagged training photos give a partial calibration check against same-page photos.

Damage also feeds the ranking idea that failed before. Our neutral ranking loss used blur, noise and darkness, which a strong engine shrugs off. A margin proportional to y·f on occlusion-type damage is a different and better-posed signal. ARNIQA-style pretraining, which pulls together different images carrying the same degradation, shows that such signals can be learned from few images ([ARNIQA](https://ar5iv.labs.arxiv.org/html/2310.14918)).

Kaggle small-data regression practice adds less than expected, because we have already tested its headline tricks:

- **Frozen-embedding SVR** won Pawpularity (CV 16.92 alone, 16.818 blended) ([1st place](https://www.kaggle.com/competitions/petfinder-pawpularity-score/writeups/giba-rapids-svr-magic-1st-place-winning-solution-p)). For us it scored 0.162 and hurt every blend: the quality cues are not in frozen features.
- **Loss and head tricks** gain 0.2–1% at best. Careful benchmarks find the loss choice "negligible" next to data, resolution and pretraining ([Paplham & Franc, CVPR 2024](https://arxiv.org/abs/2307.04570)). HL-Gauss heads mainly help optimisation under noisy targets ([Farebrother et al.](https://arxiv.org/html/2403.03950v1)), so they are useful chiefly as ensemble diversity.
- **C-Mixup** (mixing label-close pairs) beat ERM by 2–14% RMSE where vanilla mixup hurt ([C-Mixup](https://ar5iv.labs.arxiv.org/html/2210.05775)). It is plausible in embedding space, never in pixels.
- **Full-data refits** instead of fold averages are a cheap hedge. Each fold model sees only about 45 of the 60 pages, and distinct pages are our scarcest resource.

## Ranked action plan

GPU costs use our measured timings on one RTX 3090: DINOv2-B at 644 px runs 324 s per epoch, so a 12-epoch, four-fold run is about **4.3 GPU-hours** (about 2.2 h wall-clock on 2×3090). At 868 px a run is about 5.7 GPU-hours. "Public" impact is our forecast from the budget table above and is uncertain. Every row keeps one image in and one prediction out, with no OCR, no pretrained detector and no external data.

| Rank | Action | How | Expected impact | Cost (2×3090) | Rules / licence |
|---|---|---|---|---|---|
| 0 | **Diagnostics before any training** | (a) Classical text-line angle (projection-profile sweep on a Sauvola CC mask) for all 3,469 photos. Regress usability on angle bins with page fixed effects, to confirm rotation invariance per family and test 180°. Compare test vs train angle histograms. (b) Spearman ρ of about 25 classical features (x-height, stroke width, blur/stroke ratio, Otsu-failure, background CV, ruling lines, residual skew, page-mask solidity, dark-blob and coloured-stroke fractions) with OOF residuals. (c) Train-vs-test classifier on frozen DINOv2 CLS: view the 100 most train-unlike test photos to estimate the frequency of each damage type, and report domain-weighted OOF RMSE. | No score change. Decides ranks 1–4 and sizes the damage simulator. | ≈ 0.3 GPU-h; 1 day CPU | Allowed: classical CV and unlabelled test pixels; OpenCV/scikit-image (Apache/BSD) |
| 1 | **Synthetic physical damage with analytic labels** | Pre-render 3–4 damaged copies per train photo with Augraphy (Stains, ShadowCast, Folding, NoisyLines, Scribbles in "lines" mode, ColorPaper; downloads and textures off) plus custom tears and crumple displacement, sized to the damage mix from 0(c). Label y′ = y(1 − f), with f from the damage mask ∩ the classical text mask; scribbles over text get an extra −λf with λ ≈ 0.3, tuned against `cropped`/`other` photos. Geometry-only damage keeps y. Mix at 30–50% of each batch. Also apply damage to test photos with pseudo-label ŷ(1 − f). | OOF ≈ 0 to +0.002 (train has little damage). **Public −0.003 to −0.012**: the only lever aimed at the 0.074 term. Highest variance. | ≈ 5–6 GPU-h per run; 2 runs to tune λ and the mix | Allowed (own data, no OCR labelling). Augraphy MIT; avoid ocrodeg (licence unclear) |
| 2 | **Global + native fragment two-view DINOv2-B** | Fragment view: 23×23 grid of 28 px mini-patches from the **native 2048 px lossless originals** (= 644×644 tokens), cells sampled by Sauvola ink density so blank margins are skipped. Shared weights plus a learned view embedding; concatenate avg+max pooled features of both views; new fragment positions every step; at test time average 4–8 samplings. | **OOF −0.002 to −0.006** (targets the +0.04 to +0.06 blur, low-light and low-resolution bias); public about 87% of that | ≈ 9–10 GPU-h per run | Allowed (per-image test-time augmentation); DINOv2 Apache-2.0 |
| 3 | **Rotation augmentation, if 0(a) confirms invariance** | Random 90° multiples plus uniform ±30° with border-colour fill on all families whose label is shown to be rotation-invariant. Exclude tables, or give them a learned penalty, if their landscape drop is real. Add 90° and 270° to test-time augmentation if OOF agrees. | OOF −0.001 to −0.003 (regularises against page memorisation); small extra on public, where landscape photos double | ≈ 4.5 GPU-h | Allowed |
| 4 | **Classical side-features into the head** | Only features with OOF-residual \|ρ\| > 0.1 from 0(b). z-score them on training folds, pass them through a 64-unit MLP with 0.3 dropout, and concatenate with the pooled tokens, trained end to end. Expected survivors: native x-height, blur/stroke ratio, Otsu-failure fraction, residual skew × ruling-line density. | OOF −0.001 to −0.003; transfers well because the features are deterministic | ≈ 4.5 GPU-h | Allowed (classical CC/MSER, not pretrained detectors) |
| 5 | **Shift-aware pseudo-labels (one new round, after 1–4)** | Teacher: per fold, the mean of at least two families (fragment DINOv2 + damage-trained DINOv2 + ConvNeXt), predicting on clean test images. Weight each pseudo-label by 1/(σ² + median σ²), with σ the spread across members. Stronger student noise: drop-path 0.2 and geometric-only augmentation. | OOF −0.001 to −0.003; public somewhat more if the teachers now see damage | ≈ 5 GPU-h | Allowed |
| 6 | **Native aspect ratio with patch-dropout curriculum** | 644×910 portrait grid (rotate landscape photos to portrait only if rank 3 shows that is label-safe); or train at about 1288×910 with 75% → 0% patch dropout and a final no-drop epoch to restore the max-pool statistics. | OOF −0.000 to −0.002 | ≈ 6–8 GPU-h | Allowed |
| 7 | **Ensemble diversity and refit hedge** | Equal-weight mean of rank 1–6 models plus today's four DINOv2 variants. Add an HL-Gauss head variant (51 bins on [−0.1, 1.1], σ/ζ = 0.75). Blend a five-seed full-data refit 50/50 with the fold means. Non-negative weights, at most 6–8 members, no fitted stackers. | OOF −0.001 to −0.003 | ≈ 5–10 GPU-h | Allowed |
| 8 | **Light continued self-supervised pretraining on train+test pixels** | DIET-CP-style datum-index loss, last 2 blocks plus norms, lr 1e-4, 100–150 epochs, geometric-only views, then our standard fine-tune. | ≈ 0 to −0.002 | ≈ 4–6 GPU-h | Allowed (test pixels without labels) |
| 9 | **Backbone swaps after the input redesign** | EVA-02-B (already running). DINOv3-B/16, C-RADIOv3-B and DiT-B only after the user decides on their licence and rule status. Run each inside the two-view design, not as plain swaps. | ≈ 0 to −0.002 single model; mainly ensemble diversity | ≈ 5–10 GPU-h each | EVA-02 MIT; **DINOv3, C-RADIO, DiT: user decision** |
| — | **Deprioritise** | Frozen-feature SVR (measured 0.162), label smoothing toward page means (83% of variance is within-page), DARE-GRAM alignment, TTT-MAE (no commercial MAE weights), group DRO with 60 pages, plain SAM, vanilla mixup, more blur features, more pseudo-label rounds without the new teachers | Evidence negative or mismatched | — | — |

Two selection rules keep this honest. First, rank 1 can only be validated on the public board, which covers a handful of sheets. Accept it only if it improves public by more than about 0.003 *and* does not worsen OOF by more than seed noise (about 0.002). Then keep one final submission with it and one without, as the two private-board choices. Second, every other rank is judged on OOF first. If the plan works, ranks 2–7 should take OOF to about 0.098–0.100, worth about 0.124 public on their own. Reaching 0.103–0.107 requires rank 1 (with rank 5 propagating it) to remove roughly half to two-thirds of the shift term. Total cost for one pass through ranks 0–7 is roughly **45–60 GPU-hours, or about 25–30 hours wall-clock on two 3090s**.

## Conclusion

The research reframes the leaderboard gap as a missing-label problem, not a modelling problem. Our models are at least as good as anything published for image-only OCR-accuracy prediction, and two architectures a factor of seven apart in parameters share the same test-specific error. That pattern means the test contains conditions whose effect on the label the training set never demonstrated. Domain adaptation, pseudo-labelling and backbone upgrades can only redistribute knowledge the labels already contain. Synthetic damage with a derived label, y(1 − f), is the one rule-compatible way to add it, which is why the plan bets first on the least-validated idea.

The diagnostics also carry a broader lesson for this competition. Literature built on Tesseract at default settings predicts that rotation and 5 px type are fatal, and our labels say otherwise. The engine behind the labels is more forgiving on geometry and less forgiving on blur and layout. A page turned sideways is fine, a blurred one is not, and a table can fail in one photo and pass in the next. Every future choice of augmentation, feature or synthetic label should be checked against the training labels themselves before it is checked against the papers.
