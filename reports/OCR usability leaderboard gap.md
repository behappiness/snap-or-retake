# Rebuild the OCR's view, then cover damage

We now know how the label is made, and that changes what works. Lab 1's pipeline does four things: it detects four corner markers, rectifies the sheet to a flat A4 at 200 dpi, divides out smooth illumination, and runs Tesseract in the page's language. Perspective, angle, dim light and shadow therefore cost the label about nothing. Walking blur costs about 0.53, and physical damage costs exactly the text it destroys.

The highest-value move is to **rebuild that rectified 200 dpi page ourselves at prediction time** and give the network the pixels Tesseract actually read. The markers are painted out, so the page quad has to come from the page edges; perspective rectification is explicitly allowed. That rectified page is the input for a global view plus native-scale "fragments". The second move is to **cover test-only physical damage with synthetic damage labelled y·(1 − f)**, where f is the fraction of text destroyed. The pipeline's own description now grounds that formula.

Three things are measured dead ends:

- **Classical layout and geometry side-features.** They correlate with the target but not with our residuals (|ρ| ≤ 0.13), and a corrector built on them worsened OOF from 0.1046 to 0.108–0.110.
- **Backbone swaps.** EVA-02-B scored 0.1116, SigLIP2-B 0.1144 and ViT-L 0.1075, against 0.1070 for DINOv2-B.
- **Frozen-feature SVR.** It scored 0.162.

The gap is also less certain than it looks. The public board is **16 test pages** and agrees with the private board only on differences of about 0.03, while our 0.12864 trails the leaders' 0.103–0.107 by 0.022–0.026. Every decision must therefore be made on out-of-fold (OOF) RMSE, not on public scores. OOF improvements alone forecast about 0.122 public. Getting nearer 0.103 needs the damage coverage that the 0.03-resolution boards cannot confirm before the end.

## The label pipeline makes geometry free and blur and damage costly

The research notes reconstructed OCR failure from Tesseract's documentation. Line segmentation degrades when a page is skewed, the default page-segmentation mode runs no orientation detection, and global Otsu fails under uneven light ([Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)). One benchmark shows rotation halving Tesseract's field accuracy, from 49.06% to 24.06% ([arXiv 2511.04161](https://arxiv.org/html/2511.04161v2)). On that basis the notes warned that rotation augmentation and rectification would destroy label signal.

The lab 1 description makes most of that moot ([lab 1, practices/001.md](/home/boti/DL/dl2026-course/practices/001.md)):

- **Rectification.** The pipeline detects four ArUco markers, rectifies "to a flat A4 at 200 dpi using the marker corners", divides out smooth illumination gradients, and OCRs in the correct language.
- **Free conditions.** Paired against the same student's clean shot, dim light, a shadow and a 47° angle each cost **0.00**, and lamp reflection costs 0.02.
- **Blur.** Walking while shooting costs **0.53**: clean shots average 0.977, walking shots 0.450.
- **Damage.** A torn corner, a stain or faint print "loses text that no photograph can recover".
- **Unlabelled photos.** A photo with a marker missing produces no label at all. Every labelled photo, test included, therefore had all four page corners inside the frame.

Our own label checks agree:

- `ph_9d9c5f93`, a sideways Hungarian 8 pt page filling well under half the frame, scores **0.998**. `ph_d9f23b8a`, rotated about 65°, scores **1.0**.
- By family, landscape and portrait photos score alike: prose 0.742 vs 0.799, two-column 0.808 vs 0.805, receipts 0.840 vs 0.784. Tables are the exception at **0.546 vs 0.681** (n = 67 landscape).
- In the raw photo, `ph_9d9c5f93`'s 8 pt x-height is only about 5 px. After rectification to 200 dpi, an 8 pt x-height is about 11 px (7 pt ≈ 10 px, 13 pt ≈ 18 px), comfortably inside Tesseract's working range ([iDigBio](https://www.idigbio.org/wiki/index.php/Technical_Issues)).

The photo's framing therefore matters only through **how many source pixels feed each rectified character**. That is a blur-like loss of information, not a geometric one.

Tables are the one place where Tesseract's layout behaviour still bites. CER serialises the whole page, so a reading-order mismatch costs characters even when every glyph is right ([Clausner et al., PRL 2020](https://primaresearch.org/publications/PRL_Clausner_FlexibleCharacterAccuracy)). Tesseract is known to struggle with tables ([ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)). A row-versus-column flip in a k-column table predicts usability near 1/k, which matches our clean-table failures at 0.3–0.4.

These failures are **not a fixed ceiling of the page**. Computed from `train.csv`, the lowest per-page 90th-percentile usability is 0.786, the median for table pages is 0.935, and only **16.7% of label variance lies between pages**. The same sheet reads cleanly in one photo and flips in another. That makes part of the table error close to irreducible from pixels. It also rules out smoothing labels toward page means, which would erase the 83% of variance that is within-page.

## A 16-page public board cannot resolve the gap we are chasing

The measured arithmetic still holds. ResNet-18 (OOF 0.1412 → public 0.159) and DINOv2 (OOF 0.107 → public 0.129) share the same extra public error: **sqrt(0.159² − 0.141²) = sqrt(0.129² − 0.107²) = 0.073**. CV gains transfer at about 87% ([EXPERIMENTS.md](/home/boti/DL/snap-or-retake/EXPERIMENTS.md)). Treating public MSE as OOF MSE plus a test-specific term gives:

| OOF RMSE | Test-specific term | Forecast public RMSE |
|---|---|---|
| 0.1046 | 0.074 | 0.128 (measured: 0.12864) |
| 0.100 | 0.074 | 0.124 |
| 0.097 | 0.074 | 0.122 |
| 0.100 | 0.050 | 0.112 |
| 0.0985 | 0.030 | 0.103 |

**Pure OOF work tops out around 0.122.** The leaders sit below our own OOF, so if their numbers are real, they predict test variance we miss.

The test labels really are more spread out than the training labels: the constant predictor scores 0.230 in CV but **0.280 public and 0.275 private** ([README](/home/boti/DL/snap-or-retake/README.md)). That shift is visible on both boards, not just in one lucky draw. But the public board is only 16 pages, and the two boards agree on differences of about 0.03, not 0.003. The 0.022–0.026 between us and the leaders is at the edge of what the board can resolve. Part of it may be which 16 pages landed in public, and the leaders' private scores may move as much as ours. **No candidate in this plan can be accepted or rejected on public score.** Decisions must come from OOF, from the physics of the pipeline, and from held-out synthetic tests.

The OOF residuals show what the shift term is probably made of. Using the layer-decay DINOv2 (`models/d_dinov2_ld`, 1,794 `eval_ok` rows, RMSE 0.1063), the error is conditional shrinkage:

| Slice | Photos | Mean error (prediction − label) |
|---|---|---|
| labels below 0.3 | 117 | +0.104 |
| labels 0.3–0.5 | 173 | +0.114 |
| labels at or above 0.9 | 630 | −0.051 |
| tagged blur | 207 | +0.056 |
| tagged low resolution | 40 | +0.058 |
| tagged low light | 136 | +0.040 |

The **60 worst photos (3.3%) carry 31.5% of the squared error**, and 49 of them are over-predictions. The low-light bias is telling. Darkness costs the label nothing, so these photos score low because of the motion blur that long exposures bring. The model reads brightness when it should be reading stroke sharpness.

Orientation explains almost nothing of the shift. Test has **15.7% landscape photos against 8.4% in train**, but re-weighting OOF to that share moves RMSE by about +0.001.

That leaves physical damage, which the test has more of. The lab measured what a missing condition does: a model trained without one defect type "scored **worse than guessing the average**" on photos showing it ([lab 1](/home/boti/DL/dl2026-course/practices/001.md)). A hole like that is exactly what a model-independent 0.073 looks like.

## Classical processing earns its place as the OCR's front end

The classical OCR-preparation pipeline is mature:

- **Page quad.** Canny edges, the largest four-vertex `approxPolyDP` contour, and a four-point warp.
- **Deskew.** Projection profiles or `minAreaRect` ([PyImageSearch](https://pyimagesearch.com/2017/02/20/text-skew-correction-opencv-python/)).
- **Illumination flattening.** Large-kernel background division.
- **Binarisation.** Sauvola, with a multiscale variant that is nearly window-insensitive ([Lazzara & Géraud, IJDAR 2014](https://hal.archives-ouvertes.fr/hal-02181880)).
- **Curl.** Cubic-sheet dewarping from connected-component text lines ([page_dewarp, MIT](https://mzucker.github.io/2016/08/15/page-dewarping.html)).

Geometric correction matters to OCR: dewarping cuts Tesseract CER on DocUNet from 0.397 to 0.174–0.210 ([DocReal, WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Yu_DocReal_Robust_Document_Dewarping_of_Real-Life_Images_via_Attention-Enhanced_Control_WACV_2024_paper.pdf)).

As **predictors**, classical features have hit their ceiling in the literature and for us:

- **Literature.** Twelve focus and skew features with XGBoost reach RMSE 0.146 against Tesseract labels on SmartDoc-QA ([Frontiers 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)). Pooled cross-document correlations collapse from 0.94 to 0.65 ([Rusiñol et al., DAS 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)). The best classical design, CG-DIQA, measures gradients only on MSER character patches and reaches pooled LCC 0.906 ([CG-DIQA](https://arxiv.org/abs/1807.04047)).
- **Our measurements.** Thirty sharpness features stacked with LightGBM failed. Sharpness maps fed as input channels failed. Most decisively, the layout and geometry block (text angle, x-height, ruling lines, page area, illumination, Otsu-vs-Sauvola disagreement) correlates with the target but **not with the ensemble's residual (|ρ| ≤ 0.13)**, and a cross-fitted corrector on it made OOF worse (0.1046 → 0.108–0.110). The fine-tuned ViT already knows everything those scalars say.

The role that remains is **front end, not feature**. The pipeline rectifies, so rectifying removes only variation that costs the label nothing: angle, perspective, page position and orientation. The page also then fills every token instead of 40–80% of a letterbox. The markers are painted out of our copies ([template handcrafted.py](/home/boti/DL/dl2026-course/template/src/features/handcrafted.py)), so the quad must come from the page edges. Every labelled photo had all four marker corners in frame, which makes edge-based quad detection unusually well-posed here. Torn edges or a finger over a corner need a fallback: the convex hull of the paper mask with `minAreaRect`, or the raw view.

Two details matter:

- **Orientation is ambiguous after rectification.** Without the markers, an edge-based warp cannot tell 0° from 180°. The A4 aspect fixes portrait versus landscape, and 180° rotation is label-preserving under the pipeline, so augment with it rather than trying to resolve it.
- **Match the pipeline's illumination step.** It divides out smooth gradients, so our rectified view should be background-divided the same way. The model then spends no capacity on shadows that cost nothing.

Classical masks keep a second job. A Sauvola connected-component text mask, averaged over the roughly 30 rectified photos of each training page, gives a clean canonical text map per page. That map is what measures the destroyed fraction f for synthetic damage.

## Native-scale views and synthetic damage lead the learned methods

The strongest learned-model evidence for high-resolution quality prediction is multi-view input that keeps native pixels:

- **AIM 2024 UHD-IQA winner.** A "fragments" branch reached **SRCC 0.791 against 0.721** for a resized view; fusing both reached 0.811 ([arXiv 2409.00749](https://arxiv.org/html/2409.00749v1)). Fragments are 32×32 native mini-patches on a 15×15 grid, spliced into one image.
- **SAMA** adds a coarse scale to fragments for a further 0.007–0.017 SRCC ([SAMA](https://arxiv.org/html/2401.02614v1)).
- **MUSIQ.** Fusing scales in one model (PLCC 0.739) beat ensembling per-scale models (0.710), and keeping the aspect ratio helped ([MUSIQ](https://ar5iv.labs.arxiv.org/html/2108.05997)).
- **DocIQ**, the document state of the art, reaches PLCC 0.922 on SmartDoc-QA with a 1600 px input and a layout-detector mask our rules forbid ([DocIQ](https://arxiv.org/abs/2509.17012)).

Our DINOv2 runs read a 1024 px JPEG cache (`configs/d_dinov2_ld.yaml`), so no DINOv2 model has yet seen native strokes. The 868 px null result does not refute native detail. Our failed tile model was attention-MIL over large tiles with no global view, which is not the fragment design.

On the rectified 200 dpi page (1654×2339 px), 28 px fragments show characters at exactly the 10–18 px x-height Tesseract worked with. A native-aspect global view (for example 644×910, `dynamic_img_size=True` in timm) uses about 41% more pixels per stroke than today's square letterbox. Patch dropout can buy more resolution: dropping 50–75% of patches cuts compute by at least half with equal or better accuracy ([PatchDropout](https://arxiv.org/abs/2208.07220)), and a drop rate that decreases over training beats a constant one ([NaViT](https://arxiv.org/html/2307.06304)).

Adaptation methods explain why our pseudo-label rounds 2 and 3 stalled, and why they will not close a shift they cannot see:

- **Noisy Student** gets most of its gain in round 1. Later rounds need a heavily noised student, and a noise-free student fell below the supervised baseline ([Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)).
- **Regression pseudo-labels.** MSE "enforces rigid fitting of incorrect pseudo-labels". The best uncertainty-weighted fix gains only about 1–4% MAE ([arXiv 2510.15266](https://arxiv.org/html/2510.15266)).
- **Continued self-supervised pretraining** adds about +0 to +1.2 points after fine-tuning ([ExPLoRA](https://arxiv.org/html/2406.10973v2)).
- **Importance weights** wash out once a deep net fits its data ([Byrd & Lipton](https://proceedings.mlr.press/v97/byrd19a.html)).
- **TTT-MAE** gains about +1 point on mild real shifts ([TTT-MAE](https://ar5iv.labs.arxiv.org/html/2209.07522)), and it needs MAE weights that are non-commercial.

**Pseudo-labels cannot fix a teacher's bias on damage it has never seen. Only new label information can.**

Synthetic damage is that source, and the pipeline now justifies the label. If damage removes a fraction f of characters and the rest are read at the original error rate c, then CER′ = f + c(1 − f), so **usability′ = usability · (1 − f)**. That matches the lab's "costs the text it destroys". It is a lower bound when scribbles or stain edges inject spurious characters, which needs a tuned penalty. Shadows and dim light should keep their label, since the pipeline removes them.

Augraphy (MIT) supplies procedural Stains, ShadowCast, Folding, NoisyLines, ColorPaper, BadPhotoCopy and line-mode Scribbles. Three of its features fetch external data and must stay off: text-mode scribbles download fonts, BindingsAndFasteners can pull Figshare images, and the bundled paper textures are external images ([Augraphy](https://github.com/sparkfish/augraphy); [scribbles.py](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/scribbles.py)). ocrodeg's licence is unclear: it says "BSD-style" but ships no LICENSE file ([ocrodeg](https://github.com/NVlabs/ocrodeg)). Tears need a custom fractal-polyline recipe filled with desk colour sampled from our own photos. Faint print and synthetic motion blur have no analytic label. They fit only one-sided ranking terms, and our earlier blur/noise/darkness ranking loss was neutral.

Kaggle small-data practice adds little we have not already tested:

- **Frozen-embedding SVR** won Pawpularity ([1st place](https://www.kaggle.com/competitions/petfinder-pawpularity-score/writeups/giba-rapids-svr-magic-1st-place-winning-solution-p)) but scored 0.162 for us and hurt every blend.
- **Loss choice** is "negligible" next to data and resolution ([Paplham & Franc, CVPR 2024](https://arxiv.org/abs/2307.04570)). HL-Gauss heads help optimisation under noisy targets ([Farebrother et al.](https://arxiv.org/html/2403.03950v1)), so they are worth having mainly for ensemble diversity.
- **Full-data refits** are a cheap hedge, because each fold model sees only about 45 of the 60 pages.

Backbone licences matter only for the last-ranked action:

| Weights | Licence | Status |
|---|---|---|
| DINOv2 | Apache-2.0 | allowed |
| EVA-02 | MIT ([timm](https://huggingface.co/timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k)) | allowed |
| SigLIP2 | Apache-2.0 | allowed |
| Perception Encoder | Apache-2.0 per its [HF card](https://huggingface.co/facebook/PE-Core-B16-224) | allowed |
| DINOv3 | custom licence ([LICENSE](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)) | **user decision** |
| C-RADIOv3 | NVIDIA Open Model License ([RADIO](https://github.com/NVlabs/RADIO)) | **user decision** |
| DiT | MIT, but pretrained on document scans ([HF](https://huggingface.co/microsoft/dit-base)) | **user decision** (also a rules question) |
| AIMv2, Hiera, ConvNeXt V2, MAE | non-commercial | excluded |

## Ranked action plan

Costs use our measured timing on one RTX 3090. DINOv2-B at 644 px runs 324 s per epoch, so a 12-epoch four-fold run is about **4.3 GPU-hours** (about 2.2 h wall-clock on 2×3090). "Expected impact" is OOF RMSE unless stated, forecast from the evidence above. Every row keeps one image in and one prediction out, with no OCR, no pretrained detector and no external data.

| Rank | Action | How | Expected impact | Cost (2×3090) | Rules / licence |
|---|---|---|---|---|---|
| 0 | **Rectified 200 dpi cache** | Detect the page quad on all 3,469 photos: 1000 px copy, bilateral filter, Canny, dilate, largest 4-vertex `approxPolyDP`; fallback to `minAreaRect` of the Otsu paper mask, then the raw view. Warp the 2048 px original to 1654×2339 in portrait orientation. Divide by a large-kernel background (median or closing) as pipeline step 4 does. Store lossless. Log the success rate on train vs test and eyeball 50 warps. | Enables ranks 1–3 | 0 GPU; about 1 h CPU | Explicitly allowed; OpenCV Apache-2.0 |
| 1 | **DINOv2-B on the rectified page** | Native-A4-aspect input (644×910 or 46×65 patches), avg+max pooling, augmentations of 180° rotation, horizontal mirror and small shift. Train on rectified views of train photos and pseudo-labelled test photos. Fallback photos use the raw view. | **−0.002 to −0.008**: removes zero-cost variation and gives text 1.5–2.5× more tokens | about 5 GPU-h | Allowed; Apache-2.0 |
| 2 | **Rectified global view + 200 dpi fragments** | Two views, shared weights plus a view embedding. The fragment view is a 23×23 grid of 28 px mini-patches cut from the 200 dpi rectified page, with cells sampled by Sauvola ink density so blank margins are skipped; fragments are resampled every step and 4–8 samplings are averaged at test time. Optionally add the raw-photo global view as a third input with view dropout. | **−0.002 to −0.006** on top of rank 1; aims at the +0.04 to +0.06 blur and low-light bias | about 10 GPU-h | Allowed (per-image test-time augmentation) |
| 3 | **Synthetic physical damage with y·(1 − f)** | In rectified space, apply tears (fractal edge plus desk-colour fill), opaque stains and blobs, line-mode scribbles and folds. Compute f = damage mask ∩ the page's canonical text mask (averaged rectified Sauvola masks). Scribbles crossing text get an extra −λf, with λ ≈ 0.3. Shadows and ShadowCast keep y. Warp back to photo space with the inverse homography so the raw view stays consistent. Mix 30–50% of each batch. Apply the same damage to test photos with label ŷ·(1 − f). Validate on a held-out set of synthetically damaged OOF photos, and against the `cropped` and `other` tagged photos. | OOF about 0 to +0.002; the **only lever on the shift term**. Not measurable on either board (0.03 resolution) | about 6 GPU-h × 2 tuning runs | Allowed (own data, no OCR labelling); Augraphy MIT with downloads off; avoid ocrodeg |
| 4 | **Free rotation augmentation on the raw view** | Random 90° multiples plus uniform rotations up to ±60°, with border fill; angle costs the label 0. Use for the raw-view member and the third view of rank 2. | −0.001 to −0.003 (regularises page memorisation; matches the test's doubled landscape share) | about 4.5 GPU-h | Allowed |
| 5 | **One new shift-aware pseudo-label round** | Per fold, the teacher is the mean of the rank 1–3 models plus today's DINOv2 variants, predicting on clean test images. Weight each pseudo-label by 1/(σ² + median σ²), with σ the spread across members. Train the student with drop-path 0.2 and geometric-only augmentation. | −0.001 to −0.003; carries rank 3's damage knowledge into the test labels | about 5 GPU-h | Allowed |
| 6 | **Ensemble and refit hedge** | Equal-weight mean of ranks 1–5 and the current four DINOv2 variants. Add an HL-Gauss head variant (51 bins on [−0.1, 1.1], σ/ζ = 0.75). Blend five full-data refits 50/50 with the fold means. At most 6–8 members, no fitted stackers. Choose finals by OOF: one with rank 3 and one without. | −0.001 to −0.003 | about 5–10 GPU-h | Allowed |
| 7 | **Light continued self-supervised pretraining on rectified train+test pages** | DIET-CP-style index loss on the last 2 blocks plus norms, lr 1e-4, 100–150 epochs, geometric-only views ([DIET-CP](https://arxiv.org/html/2509.06990)) | 0 to −0.002 | about 4–6 GPU-h | Allowed |
| 8 | **Backbone swaps, only inside the new views** | DINOv3-B, C-RADIOv3-B or DiT-B, as two-view members, only if the user clears their licence and rule status | 0 to −0.002; mainly diversity | about 5–10 GPU-h each | **User decision** |
| — | **Stop** | Classical side-features or correctors (measured worse), frozen-feature SVR (0.162), EVA-02 and SigLIP2 swaps (0.1116 and 0.1144), label smoothing toward page means, extra pseudo-label rounds with the old teachers, DARE-GRAM, TTT-MAE, group DRO, vanilla mixup, choosing models by public score | Measured or structurally negative | — | — |

If ranks 1, 2, 4 and 6 deliver the middle of their ranges, OOF reaches about 0.097–0.099. That forecasts about **0.122 public** with the shift term unchanged. Each 0.01 that rank 3 removes from the shift term is worth roughly another 0.004–0.006, so getting near 0.103–0.107 needs rank 3 to remove half or more of it. Neither board will confirm that before the end, so rank 3 goes into one of the two final submissions on the strength of the pipeline's physics. One pass through ranks 0–6 costs about **45–55 GPU-hours, or about 25–30 hours wall-clock on two 3090s**.

## Conclusion

Knowing the labeller turns the problem from "predict OCR quality from a photo" into "predict Tesseract's CER on a rectified, illumination-flattened A4 page". That makes classical rectification, which the notes treated as a hazard, the single most useful classical step: it throws away exactly the variation the label ignores. The ViT can then spend its tokens on stroke sharpness, the one photographic factor that still costs the label anything. The same knowledge explains why scalar classical features failed: they describe geometry and light, which the pipeline erases, and blur, which the network already sees.

The second lesson concerns evidence. A 16-page public board that resolves only 0.03 cannot referee a 0.026 gap. The decisive bet, synthetic damage, has to be justified by the pipeline's own arithmetic rather than by leaderboard feedback. The lab's own experiment showed that a model never shown a defect does worse than the mean on it. Of everything in the plan, covering the damage the test contains is the hardest to measure and the most likely to matter on the private board.
