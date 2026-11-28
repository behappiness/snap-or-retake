# Synthetic physical damage for document photos and labelling synthetic samples without OCR

Scope: procedural (no external images) generation of tears, stains, scribbles, folds/crumples, page curl, cast shadows, coloured paper, rotation; label transforms and label-free losses for an OCR-usability regressor (target = 1 - CER). Rules: no OCR for labelling, no external datasets, no pretrained text detectors, commercial-licence weights only.

Research budget note: some primary PDFs could not be parsed in this session (no PDF tools available), so a few method details come from library source code read directly through the GitHub API, which is a primary source. Items marked "(background knowledge, not re-verified)" are from prior knowledge and should be checked before they are relied on.

## 1. Degradation toolkits: methods, procedural or not, licences

### Takeaway
Augraphy (MIT) is the best fit. Stains, ShadowCast, Folding, NoisyLines, ColorPaper, PageBorder, LightingGradient, BadPhotoCopy and Scribbles in `lines` mode are all procedural. Two features silently download or read external assets and must be disabled:
- Scribbles in `text` mode downloads handwriting fonts from fontsquirrel.
- BindingsAndFasteners downloads foreground images from Figshare.

ocrodeg's licence is ambiguous: it is called "BSD-style", but the repository has no LICENSE file. genalog is MIT but is aimed at scanned text. DocCreator is LGPL-3.0, a C++ GUI application, and is less practical to script.

### Cited Findings
- **Augraphy basics.**
  - The library is MIT-licensed, copyright 2023 Sparkfish LLC — [sparkfish/augraphy](https://github.com/sparkfish/augraphy)
  - The paper is Groleau et al., "Augraphy: A Data Augmentation Library for Document Images", ICDAR 2023, LNCS 14189, pp. 384-401 — [researchr](https://researchr.org/publication/GroleauCLMB23/bibtex); [arXiv 2208.14558](https://arxiv.org/abs/2208.14558v2)
  - The pipeline has separate "ink" and "paper" phases, which are then merged — [kwcckw/augraphy fork README](https://github.com/kwcckw/augraphy)
  - The paper says the library can be used both for training augmentation and for building challenging robustness test sets — [augraphy-paper repo](https://github.com/sparkfish/augraphy-paper)
- **Augraphy augmentation list (current docs).**
  - Pixel-level (42): BadPhotoCopy, BindingsAndFasteners, BleedThrough, Brightness, BrightnessTexturize, ColorPaper, ColorShift, DelaunayTessellation, DepthSimulatedBlur, DirtyDrum, DirtyRollers, DirtyScreen, Dithering, DotMatrix, DoubleExposure, Faxify, Gamma, Hollow, InkBleed, InkColorSwap, InkMottling, LCDScreenPattern, Jpeg, LensFlare, Letterpress, LightingGradient, LinesDegradation, LowInkPeriodicLines, LowInkRandomLines, LowLightNoise, Markup, Moire, NoiseTexturize, NoisyLines, PatternGenerator, ReflectedLight, Scribbles, ShadowCast, SubtleNoise, VoronoiTessellation, WaterMark.
  - Spatial-level (9): BookBinding, Folding, Geometric, GlitchEffect, InkShifter, PageBorder, Rescale, SectionShift, Squish — [Augraphy docs, list of augmentations](https://augraphy.readthedocs.io/en/latest/doc/source/list_of_augmentations.html)
  - The module directory also contains `stains.py` — [augraphy/augmentations on GitHub](https://github.com/sparkfish/augraphy/tree/dev/augraphy/augmentations)
- **Augraphy Stains** (procedural). It "creates a stains texture" with Augraphy's internal `TextureGenerator` and blends it in with `OverlayBuilder`.
  - Types: `rough_stains`, `fine_stains`, `severe_stains`, `light_stains`.
  - Defaults: `stains_blend_method="darken"`, `stains_blend_alpha=0.5`.
  - No external image is read — [stains.py source](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/stains.py)
- **Augraphy ShadowCast** (procedural polygon shadow plus a large blur).
  - Defaults: `shadow_side="random"`, `shadow_vertices_range=(1,20)`, `shadow_width_range=(0.3,0.8)`, `shadow_height_range=(0.3,0.8)`, `shadow_opacity_range=(0.2,0.9)`, `shadow_iterations_range=(1,2)`, `shadow_blur_kernel_range=(101,301)` — [shadowcast.py](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/shadowcast.py)
  - It runs at about 0.75 img/s — [README benchmark](https://github.com/sparkfish/augraphy)
- **Augraphy Folding** (spatial, procedural).
  - Defaults: `fold_count=2`, `fold_noise=0.01`, `fold_angle_range=(0,0)`, `gradient_width=(0.1,0.2)`, `gradient_height=(0.01,0.02)`, `backdrop_color=(0,0,0)` — [folding.py](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/folding.py)
  - It supports image, mask, keypoints and bounding boxes, and runs at about 3.18 img/s — [README](https://github.com/sparkfish/augraphy)
- **Augraphy Scribbles.**
  - Parameters:
    - `scribbles_type` ("lines", "text" or random) and `scribbles_ink` (pencil, pen, marker; highlighter appears in an example).
    - `scribbles_size_range=(400,600)`, `scribbles_count_range=(1,6)`, `scribbles_thickness_range=(1,3)`.
    - `scribbles_brightness_change=[32,64,128]`, `scribbles_lines_stroke_count_range=(1,6)`, `scribbles_text_rotate_range=(0,360)` — [Scribbles docs](https://augraphy.readthedocs.io/en/latest/doc/source/augmentations/scribbles.html)
  - In "text" mode with `scribbles_text_font="random"`, the code downloads Jinky, Journal or Indie Flower handwriting fonts from fontsquirrel.com. If the download fails, it falls back to a random system TTF — [scribbles.py](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/scribbles.py)
- **Augraphy BindingsAndFasteners** has `use_figshare_library`. It can download foreground images from Figshare, and if that fails it falls back to creating its own foreground — [bindingsandfasteners.py](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/bindingsandfasteners.py)
- **Augraphy paper factory** uses either a white page or a randomly selected texture, and the repository ships a `paper_textures` folder, which is external image data — [README](https://github.com/sparkfish/augraphy)
- **Other Augraphy defaults.**
  - NoisyLines: `noisy_lines_number_range=(5,20)`, `noisy_lines_thickness_range=(1,2)`, `noisy_lines_random_noise_intensity_range=(0.01,0.1)`, `noisy_lines_length_interval_range=(0,100)`, `noisy_lines_gaussian_kernel_value_range=(3,5)` — [noisylines.py](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/noisylines.py)
  - ColorPaper: `hue_range=(28,45)`, `saturation_range=(10,40)`. These are yellowish hues on OpenCV's 0-180 scale — [colorpaper.py](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/colorpaper.py)
  - PageBorder: `page_rotation_angle_range=(-3,3)`, `curve_frequency=(0,1)`, `curve_height=(2,4)`, `curve_length_one_side=(50,100)`, `page_border_use_cache_images=0` — [pageborder.py](https://github.com/sparkfish/augraphy/blob/dev/augraphy/augmentations/pageborder.py)
  - Speeds: BadPhotoCopy about 0.17 img/s, PageBorder about 0.49 img/s, Stains about 1.11 img/s. These were measured on 2 Xeon cores with Tobacco3482 images — [README benchmark](https://github.com/sparkfish/augraphy)
- **ocrodeg (NVlabs).**
  - Functions: `random_transform`/`transform_image` (angle about -2° to 1°, aniso 0.5-2, scale 0.5-2), `bounded_gaussian_noise` + `distort_with_noise` (sigma 1-20) and `noise_distort1d` (magnitude 5-200), `binary_blur` (sigma 0-4, noise 0-0.3), `make_multiscale_noise_uniform`, `random_blobs`, `random_blotches` (about 3e-4 density), `make_fibrous_image`, `printlike_multiscale` and `printlike_fibrous` — [NVlabs/ocrodeg README](https://github.com/NVlabs/ocrodeg)
  - Everything is procedural. `setup.py` says "See the LICENSE file for licensing terms (BSD-style)", but the repository root has no LICENSE file (files: README, ocrodeg/, setup.py, tests), and GitHub reports no licence — [NVlabs/ocrodeg](https://github.com/NVlabs/ocrodeg)
- **genalog (Microsoft).**
  - MIT; in maintenance mode.
  - It aims to "imitate most of OCR noises founded in scanned text documents" and includes OCR-to-ground-truth text alignment and label propagation.
  - The README reports no CER effect — [microsoft/genalog](https://github.com/microsoft/genalog)
- **DocCreator.** The repository licence is LGPL-3.0 (GitHub API) — [DocCreator/DocCreator](https://github.com/DocCreator/DocCreator)
- **DIQA survey framing.** The survey splits methods into "document image degradation modelling" and "OCR prediction modelling" (quality aligned to OCR accuracy) — [ACM survey, DIQA](https://dl.acm.org/doi/10.1145/3606692)

### Inferences
- **Safe Augraphy configuration under the rules:**
  - Scribbles with `scribbles_type="lines"` only. Text scribbles would need either a downloaded font (external data) or system fonts. System fonts are arguably not a "dataset", but they are a grey area.
  - BindingsAndFasteners with `use_figshare_library=0`.
  - PaperFactory/BrightnessTexturize must not use the bundled `paper_textures`.
  - Stains, ShadowCast, Folding, NoisyLines, ColorPaper, LightingGradient, BadPhotoCopy, InkBleed, BleedThrough, Geometric, PageBorder and Squish are procedural. BleedThrough uses the image itself, flipped.
- **Augraphy targets scans.** Its spatial augmentations (Folding, PageBorder) assume a flat, page-filling scan. For phone photos, apply them to a rectified page crop and then warp back with the inverse homography (see Q4), or apply them in photo space accepting some unrealism.
- **Scribbles over text from our own data.** A rule-compatible way to get "handwriting-like" strokes is to cut ink strokes from our own photos: Sauvola binarisation of a scribbled region, then paste with random colour. Another option is procedural Bezier/spline random walks with pressure-varying width, which is what Augraphy's "lines" mode does.
- **Procedural tears and missing pieces** (no toolkit implements these directly; recipe derived here):
  1. Build a random polyline from a page edge, with fractal (midpoint-displacement) jitter along the line.
  2. Fill the region outside the line with background: the table/desk colour sampled from our own photos' non-page pixels, or a dark/flat colour.
  3. Add a 2-6 px light "fibre" rim along the tear using ocrodeg `make_fibrous_image` or Perlin noise.
  4. Optionally shift the torn piece by a small homography, for a "torn but still present" look.
- **Crumpling.** Generate a random smooth displacement field (ocrodeg `bounded_gaussian_noise` sigma 10-40 px, magnitude 5-20 px) for geometry. Add a shading map from the same field's gradient (Lambertian: `shade = 1 + k*(dx*lx + dy*ly)`) plus sharp crease lines (Augraphy Folding).
- **Page curl.** Use a cylinder/cubic-sheet warp, i.e. the inverse of the page_dewarp cubic-sheet model (see Q4), with a horizontal brightness ramp near the binding.

### Gaps
- I could not extract quantitative results (OCR CER on Augraphy-degraded vs clean) from the Augraphy paper PDF in this session.
- DocCreator's and Kanungo's degradation methods could not be fetched or re-verified. Kanungo's model (background knowledge, not re-verified) flips pixels with a probability that decays with distance from the ink boundary (α0·exp(-α d²)+η for foreground, β0·exp(-β d²)+η for background), followed by morphological closing. It is aimed at binary scans and is not relevant to physical damage.
- DocAug: no reliable source was found in this session.

## 2. Analytic label transforms: occlusion fraction and CER

### Takeaway
I found no peer-reviewed study that measures CER as a function of occluded area for stains or scribbles. The formula 1 - CER' ≈ (1 - CER)(1 - f) follows directly from the CER definition if occluded characters become pure deletions. It is a lower bound on damage for clean removal, such as a missing torn piece, a crop, or an opaque blob with clean edges. It underestimates damage when the occluder injects spurious characters (scribbles, stain edges, tear rims read as glyphs) or breaks line segmentation.

### Cited Findings
- **Real-world evidence (practitioner write-up, not peer-reviewed).** A National Archives OCR evaluation write-up reports:
  - Ink stains bleeding from the reverse side distorted CER in particular.
  - Faded text, cursive handwriting, water damage and impression lines caused poor transcription "when it overlapped the text" — [Kelsch, NARA OCR evaluation (Medium)](https://medium.com/@maddiekelsch/a-framework-for-evaluating-optical-character-recognition-ocr-at-the-national-archives-and-how-we-b6f38d06115b)
- **Vendor figures (uncited, low reliability).** For legal documents with stamps or handwriting overlapping print, a vendor blog gives Tesseract 60-75% accuracy, cloud OCR 75-88% ("still loses characters under stamps") and VLM proofreading 94-98% — [thedrive.ai blog](https://thedrive.ai/blog/ocr-that-actually-works-vision-models-fix-errors)
- **Controlled clutter benchmark (results not accessible).** "Literally Reading behind the Lines" (preprint) printed pages from 12 domains, physically applied 10 clutter types (e.g. liquid and mud stains, smudges) at 5 levels, rescanned them, and aligned the clean and cluttered pages sentence by sentence. This is the right design for measuring CER vs clutter level, but its result tables were not accessible — [Sciety/Research Square preprint 10.21203/rs.3.rs-8122105](https://sciety.org/articles/activity/10.21203/rs.3.rs-8122105/v1)
- **Overlapping elements.** Commercial OCR (PaddleOCR and others) has clear limitations on documents with overlapping characters or text over background/table lines — [PMC12434626](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12434626/)
- **Background clutter.** Tesseract binarises with Otsu, which "can be suboptimal, particularly if the page background is of uneven darkness" (relevant to stains and shadows). Dark borders "can be erroneously picked up as extra characters" (relevant to tear backgrounds and page borders), and Tesseract "has a problem to recognize text/data from tables" — [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- **Noise.** Some noise "cannot be removed by Tesseract in the binarisation step, which can cause accuracy rates to drop" — [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- **Prior DIQA with OCR-accuracy labels.**
  - A patch CNN averages patch scores to predict page OCR accuracy, and removes non-text patches with Otsu binarisation (Kang et al. 2014) — [A deep learning approach to DIQA, IEEE](https://ieeexplore.ieee.org/abstract/document/7025520/)
  - CG-DIQA argues that character patches matter more than square patches — [arXiv 1807.04047](https://arxiv.org/pdf/1807.04047)
  - A text-line framework trains on a synthetic text-line dataset — [arXiv 1906.01907](https://arxiv.org/html/1906.01907)
- **Strength of augmentation.** Degradation intensity relates to downstream efficacy non-monotonically, with the best results at intermediate intensity (GL-PGENet) — [arXiv 2505.22021](https://arxiv.org/pdf/2505.22021)

### Inferences
- **Derivation.** Let a page have N reference characters, and let a fraction f be removed cleanly. If the OCR still reads the visible part with the same per-character error rate c (the original CER), the edits are c·N·(1-f) for the visible part plus f·N deletions. So CER' = f + c(1-f), which gives 1 - CER' = (1-c)(1-f), i.e. usability' = usability · (1-f).
  - Because labels for the 1841 training photos are known, a synthetic copy of a training photo can be labelled y' = y·(1-f) with no OCR.
  - Here f is the fraction of text characters occluded, estimated from a text mask.
- **Correction terms for non-clean damage** (heuristics to tune by cross-validation, not sourced):
  - Opaque scribble over text: y' = y·(1-f) - λ·f_scribble_on_text, with λ of about 0.2-0.5 to account for inserted junk. A scribble on blank margin should be λ_margin·(stroke-length fraction), where λ_margin is small but non-zero because Tesseract may read strokes as characters.
  - Translucent stain (alpha α and colour contrast Δ): treat it as partial occlusion, f_eff = f·g(contrast loss). Here g is about 0 when the text-to-background luminance contrast under the stain stays above about 30-40% of the original, rising to about 1 when contrast falls below a binarisation threshold.
    - Contrast can be computed analytically from the blend: for a "darken"/multiply blend with stain intensity s, the new contrast is about s·(original contrast).
    - This is consistent with the Otsu weakness noted by Tesseract.
  - Folds/crumples with small displacement: y' ≈ y for mild cases (geometry-only distortion does not delete characters). This is the riskiest case to label analytically, so use it only in ranking losses (Q3) or with a small penalty tied to curvature magnitude.
  - Cast shadow: use the same contrast logic as stains. A shadow with smooth edges plus adaptive binarisation in the OCR engine may cost little, while a sharp-edged dark shadow can split lines.
- **Estimating f without detectors** (classical image processing on our own photos):
  1. Grayscale, then black-hat (closing minus image) with a kernel about 2× stroke width, or Sauvola thresholding (window about 25-51 px, k about 0.2-0.34).
  2. Connected components filtered by area and aspect ratio (drop very large components such as table rules and borders, and tiny specks).
  3. Horizontal closing (kernel about 3-5× character width) to form text-line blobs, giving the text mask T.
  4. f = |T ∩ D| / |T|, where D is the binary damage mask. The generator knows D exactly.
  5. Because 60 pages are repeated across the 1841 photos, T can be averaged per page in a rectified frame to reduce noise.
  - Character-weighted variant: weight T by connected-component count rather than pixels, because CER counts characters, not ink.
- **Ordering of synthetic damage.** Apply synthetic damage to training photos (with known labels) and train with the transformed labels as ordinary regression targets. On test photos (no labels), use only consistency/ranking terms (Q3) or pseudo-labels of the form ŷ_test·(1-f).

### Gaps
- I found no published measurement of Tesseract or other OCR CER vs occluded-text fraction, scribble density or stain opacity. The 10-type × 5-level clutter benchmark preprint likely contains it, but its tables were not accessible.
- It is unknown which OCR engine and settings the competition uses. The insertion behaviour on scribbles is engine-specific.

## 3. Label-free alternatives: ranking with strength-proportional margins, quality-aware contrastive pretraining

### Takeaway
Self-supervised IQA pretraining (CONTRIQUE, Re-IQA, ARNIQA, GRepQ) beats training from scratch when labels are scarce. The evidence:
- With only 50-200 labelled images, linear probes on these features reach SRCC 0.6-0.8 on authentic-distortion sets.
- ARNIQA pretrains on 140K pristine images for only 10 epochs.
- GRepQ's low-level encoder pretrains on only 5,000 images.

So pretraining on our ~3,500 photos × many synthetic degradations is feasible. The key design choice is ARNIQA's: pull together crops of *different* images that received the *same* degradation. Our earlier neutral margin-ranking result suggests that generic blur/noise rankings carry little extra information. Damage-specific targets with analytic magnitude (Q2) are more promising.

### Cited Findings
- **ARNIQA** (WACV 2024).
  - It learns a "distortion manifold" by maximising similarity between crops of *different* images degraded *identically*.
  - Degradation model:
    - 24 distortion types in 7 groups (brightness, blur, spatial, noise, colour, compression, sharpness/contrast), with 5 levels each.
    - Up to 4 composed distortions per composition, at most one per group, in shuffled order.
    - Severity is drawn from a Gaussian with σ=2.5, which biases towards mild levels, and pristine images are kept with p=0.05.
    - This gives about 1.9×10⁹ compositions.
  - Pretraining: 140K pristine KADIS images, 10 epochs, SGD lr 1e-3 with cosine warm restarts, batch 16, 224 crops, temperature 0.1, ResNet-50 initialised from ImageNet, 128-d projector.
  - Evaluation: frozen encoder plus Ridge regression (alpha grid 1e-3 to 1e3), full- and half-scale features concatenated, 5-crop averaging, median of 10 splits.
  - ARNIQA uses about 2.8M training views vs about 65M for CONTRIQUE and about 550M for Re-IQA — [ARNIQA ar5iv](https://ar5iv.labs.arxiv.org/html/2310.14918); [WACV paper](https://openaccess.thecvf.com/content/WACV2024/papers/Agnolucci_ARNIQA_Learning_Distortion_Manifold_for_Image_Quality_Assessment_WACV_2024_paper.pdf)
- **Few-label results (SRCC at 50/100/200 labels).**
  - CONTRIQUE: CLIVE 0.695/0.729/0.761, KonIQ 0.733/0.794/0.821.
  - Re-IQA: CLIVE 0.591/0.621/0.701, KonIQ 0.685/0.723/0.754.
  - GRepQ: CLIVE 0.760/0.791/0.822, KonIQ 0.812/0.836/0.855.
  - GRepQ's low-level encoder is a ResNet-18 trained from scratch on a 5,000-image FLIVE subset with 4 synthetic distortions (blur, compression, noise, colour saturation) at 2 levels each — [GRepQ, arXiv 2312.04838](https://ar5iv.labs.arxiv.org/html/2312.04838)
- **ATTIQA** reports beating other pretraining-based methods when only 10-20% of the labels are used. Exact numbers were garbled in extraction — [ATTIQA arXiv 2406.01020](https://arxiv.org/pdf/2406.01020)
- **DIQA OCR-prediction assumption.** OCR-prediction methods assume that "OCR accuracies on high-quality document images would be better than on low-quality document images", which is the ordinal assumption behind ranking losses — [DIQA survey](https://dl.acm.org/doi/10.1145/3606692)

### Inferences
- **Feasibility.** GRepQ shows that a from-scratch ResNet-18 low-level encoder trained on 5K images with only 8 distortion settings helps in the few-label regime. Fine-tuning an ImageNet backbone with commercial-licence weights (as ARNIQA does) on 3.5K photos × on-the-fly compositions of document damages for 10-30 epochs costs a few GPU-hours at 224 crops. This is an estimate, not a reported figure.
- **Recommended pretext task (document version of ARNIQA).** Positive pairs are crops from two *different* photos (preferably different pages) with the *same* synthetic damage composition and strength. Negatives are other compositions, so the embedding encodes damage, not content.
  - Add a regression head that predicts the known damage parameters (f_text_occluded, stain contrast loss, shadow depth, blur σ) as auxiliary targets. Aux targets are allowed under the rules.
- **Ranking with proportional margins.**
  - Replace the fixed-margin rule ŷ(degraded) ≤ ŷ(original) with ŷ(orig) - ŷ(deg) ≥ m·Δ, where Δ = y·f from Q2 for occlusion-type damage, or a squared hinge on deviation from the analytic target.
  - Restrict the loss to damages whose effect on OCR is near-certain (removal, opaque occlusion of text). Do not apply it to mild blur/darkening, which modern OCR shrugs off, so "degraded ≤ original" there is mostly noise. That would explain the earlier neutral result.
- **Calibration check.** Because the test set has more physical damage, validate on training photos that already show natural damage, if any exist, by checking that the analytic y·(1-f) shrinkage matches real labels for partially cropped or occluded photos in the training set.

### Gaps
- I found no published result applying CONTRIQUE/ARNIQA-style pretraining to document OCR quality.
- No QPT few-label numbers were found.
- I found no Kaggle write-up using synthetic damage with analytic labels for OCR-quality regression.

## 4. Rectification without text detectors; pixels per character; orientation handling

### Takeaway
Classical rectification is available under MIT licences:
- Largest 4-point contour plus homography for page outlines.
- Text-contour "cubic sheet" dewarping (page_dewarp, MIT), which uses binarised connected components, not a learned detector.

Learned rectifiers (DocAligner, DocTr++) carry licence problems. Tesseract does not auto-rotate in its default mode, so a 90°/180° rotation almost certainly changes the label. Rotation augmentation is only label-safe if the competition's OCR pipeline runs OSD, which must be verified empirically from the training labels.

### Cited Findings
- **page_dewarp.** "Text page dewarping using a 'cubic sheet' model", MIT licence (mzucker/page_dewarp, and the lmmx/page-dewarp library, also MIT). Tesseract's docs link it for dewarping — [GitHub API: mzucker/page_dewarp](https://github.com/mzucker/page_dewarp); [lmmx/page-dewarp](https://github.com/lmmx/page-dewarp); [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- **DocAligner** establishes dense correspondence between a photographed document and its *clean counterpart*. The repository (ZZZHANG-jx/DocAligner) declares no licence on GitHub, which means default copyright applies — [arXiv 2306.05749](https://arxiv.org/pdf/2306.05749); GitHub API check of ZZZHANG-jx/DocAligner (no SPDX licence)
- **DocTr++** code says "for commercial usage, please contact" the authors — [THE-FLIER/doctr](https://github.com/THE-FLIER/doctr)
- **Text size and skew in Tesseract.**
  - "Tesseract works best on images which have a DPI of at least 300 dpi."
  - "The quality of Tesseract's line segmentation reduces significantly if a page is too skewed."
  - Borders that are too big cause "empty page" failures — [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- **Tesseract orientation modes.** PSM 0 is OSD only and PSM 1 is "Automatic page segmentation with OSD", so OSD runs only in these explicit modes. The default PSM 3 has no OSD (background knowledge, consistent with the PSM list) — [pyimagesearch PSM explainer](https://pyimagesearch.com/2021/11/15/tesseract-page-segmentation-modes-psms-explained-how-to-improve-your-ocr-accuracy/); [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- **OSD reliability.** OSD is unreliable on upside-down pages. With PSM 1, "upside down text is simply treated as right-side-up text, producing garbage results", and a single text line can fool OSD. OSD also needs the legacy-engine `osd.traineddata` ("OSD requires a model for the legacy engine" with `--oem 1`) — [tesseract-ocr Google Group threads](https://groups.google.com/g/tesseract-ocr/c/7aW1IJtAVrI); [pyimagesearch text orientation](https://pyimagesearch.com/2022/01/31/correcting-text-orientation-with-tesseract-and-python/); [tesseract issue 4172](https://www.github.com/tesseract-ocr/tesseract/issues/4172)
- **Inverted images.** Tesseract 4.x needs dark text on a light background, while 3.05 and older handled inverted images. This matters for dark coloured table cells — [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)

### Inferences
- **Rectification recipe** (no detectors):
  1. Downscale to about 1000 px.
  2. Bilateral filter, Canny, dilate.
  3. Find contours and keep the largest-area polygon from `approxPolyDP` with 4 vertices, at 2% perimeter tolerance.
  4. Fall back to a Hough-line quadrilateral, or a GrabCut/colour segmentation of paper vs background, when the page edge is occluded or torn.
  5. Warp to a fixed aspect ratio, then optionally apply page_dewarp for curl.
  - Tears break the 4-corner assumption. Use the convex hull of the page mask plus minimum-area rectangle as a fallback.
- **Features to feed the regressor alongside the image:**
  - Page area in pixels.
  - Estimated character height from the median connected-component height in the text mask of Q2. Tesseract quality depends on DPI and x-height, so pixels per character is a strong prior; feature value is inferred, not measured.
  - Skew angle (from Hough or minimum-area rectangles on text-line blobs).
  - Fraction of page outside the frame.
  - The text mask also yields the "f" denominator.
  - Feeding a rectified crop at fixed resolution plus these scalars should help most on the landscape/rotated test pages. This is an expectation, not evidence.
- **Orientation policy.** Check in the training labels whether photos taken sideways or upside down have near-zero usability.
  - If they do, the OCR does not auto-rotate. Augment with 90°/180° rotations only with a label transform: label → low value, estimated from the training photos of rotated pages. Alternatively, add an auxiliary orientation classifier head, whose targets are free from synthetic rotation.
  - If rotated training photos keep high labels, the pipeline uses OSD and rotation is label-invariant, so free augmentation applies. Even then, OSD's known failures on 180° pages argue for a small penalty.
  - Landscape pages are a separate question from rotated text. A landscape page photographed upright has readable text and is label-invariant to whether the photo is portrait or landscape.

### Gaps
- No study was found that quantifies how much rectified crops or pixels-per-character features improve OCR-quality *prediction*. The value is inferred from Tesseract's documented dependence on DPI and skew.
- DocAligner's need for a clean reference image might fit our 60 known pages if clean renderings exist, but it is a learned model with no licence, so it should be avoided.
- The competition's actual OCR engine and PSM/OSD settings are unknown.
