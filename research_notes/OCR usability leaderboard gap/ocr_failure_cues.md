# Why OCR fails on phone photos of documents, and which image-only cues predict CER

Scope: the mechanisms behind Tesseract 4/5 LSTM (and similar detect-then-recognise pipelines) CER on phone photos, mapped to image-only features and model designs that are legal under the Snap or Retake rules. The rules forbid OCR, OCR-derived features and pretrained text/layout detectors at prediction time. Classical image processing is allowed, and so are generic commercially-licensed weights.

Companion file: `research_notes/Document photo OCR usability prediction/diqa_ocr_prediction.md` (2026-11-24) already covers the DIQA dataset and SOTA numbers in depth (SOC, SmartDoc-QA, CG-DIQA, DocIQ, Krithika 2026, Q-Doc). Section 5 below summarises it and adds only what is new. It does not repeat it.

Source quality: most Tesseract behaviour comes from the official docs, maintainers on the tesseract-ocr Google Group, and GitHub issues. Very few peer-reviewed numbers exist on Tesseract skew or x-height tolerance. Where a claim rests on a search-result snippet or a forum post, it is flagged.

---

## 1. Tesseract and geometry: skew, rotation, upside-down, OSD

### Takeaway
Tesseract does not rectify the image. Its line finder fits local baselines, so it tolerates a few degrees of skew. The ImproveQuality docs say line segmentation "reduces significantly if a page is too skewed", and practitioner reports put noticeable errors above about 2° and sharp failure somewhere past about 5°. The default PSM 3 does **not** run orientation detection (OSD). So a page rotated 90°, 180° or 270° goes to the recogniser as-is unless the hidden pipeline runs OSD or rectifies first. On a rotated-document benchmark, Tesseract's accuracy fell from 49.06% to 24.06%. Rotation correction brought it back to 48.99%.

### Cited Findings
- "The quality of Tesseract's line segmentation reduces significantly if a page is too skewed, which severely impacts the quality of the OCR." The recommended fix is to rotate the page so text lines are horizontal. No angle threshold is given. — [Tesseract docs, ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- Tesseract does not deskew or alter the image. It "tries to find a local baseline to account for text that is skewed". The thread quotes the design intent: "The line finding algorithm is designed so that a skewed page can be recognized without having to de-skew", which avoids quality loss. A maintainer adds that low-order polynomial (spline) baselines handle some curl or distortion. — [tesseract-ocr Google Group, "Does Tesseract Actually Deskew the Image?"](https://groups.google.com/g/tesseract-ocr/c/yBsm8BWOVi4)
- Tesseract's textord code estimates a page-level skew and fits straight baselines, then splines and x-heights per block (BaselineDetect). — [Tesseract 5.3.3 source docs](https://digi.bib.uni-mannheim.de/tesseract/doc/tesseract-ocr.github.io/5.3.3/a04462.html); [baselinedetect.h](https://ccoderun.ca/programming/doxygen/tesseract/baselinedetect_8h_source.html)
- Practitioner test: skew beyond about ±2° "introduces non-trivial errors". This is a blog, not a benchmark. — [ccoderun.ca, Tesseract image rotation (2022)](https://ccoderun.ca/programming/2022-03-26_tesseract_image_rotation/)
- A patent describing commercial OCR systems says they generally perform well up to about 5° of rotation and drop sharply at larger angles. This is a secondary claim from a search summary. — [USPTO 8774558](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8774558)
- One user's Tesseract 5.3 test with jitter around multiples of 90° found that 93° gave far more errors than 87°, and saw a similar asymmetry around 0°, 180° and 270°. The reporter says ABBYY does much better. — [tesseract issue #4116](https://www.github.com/tesseract-ocr/tesseract/issues/4116)
- PSM 3 (the default) is "Fully automatic page segmentation, but no OSD". PSM 0 is OSD only, PSM 1 is automatic segmentation with OSD, and PSM 12 is sparse text with OSD. — [ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- **Rotation benchmark ("Seeing Straight", arXiv 2511.04161, 2025).** On ORB-En-SROIE field accuracy, Tesseract scores 49.06% on upright pages, 24.06% on rotated pages (0/90/180/270) and 48.99% after rotation correction. docTR scores 64.54%, 15.63% and 63.11%. The authors' orientation classifier is the Phi-3.5-Vision image encoder (about 304M parameters, a CLIP ViT-L/14-style design). It reaches 96.81% in the 4-class setting and 98.00% in the 12-class (30° step) setting on ORB-En. No license is stated, and the weights were "to be made available upon acceptance". — [arXiv 2511.04161 (HTML)](https://arxiv.org/html/2511.04161v2)
- Tesseract OSD reliability (forum and issue reports, no formal benchmark): one user said DetectOS works "in about 95% of the cases", and that a single misleading text line can fool it. Another user got orient_conf 0.068 on a hard case. Pages with little text may need `min_characters_to_try=200`. Tesseract 5.3.1 had a reported bug where DetectOrientationScript randomly failed on 90° scans. — [Google Group thread](https://groups.google.com/g/tesseract-ocr/c/CPTtW5bPqYc); [issue #4172](https://www.github.com/tesseract-ocr/tesseract/issues/4172); [issue #4062](https://www.Github.com/tesseract-ocr/tesseract/issues/4062). Which issue holds which report comes from a search summary and was not opened individually.
- On 90° text, a maintainer-level reply said "OSD can handle vertical text, I don't think it can handle rotated text". Users report that Tesseract groups characters vertically when it assumes rotated text. — [Google Group thread](https://groups.google.com/g/tesseract-ocr/c/CPTtW5bPqYc); [Google Group "Failure to recognize columns"](https://groups.google.com/g/tesseract-ocr/c/4JruAToLD84)
- Tesseract 4.x and later needs dark text on a light background. Version 3.05 handled inverted images, but 4.x does not. — [ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)

### Inferences
- The relationship between angle and usability is very non-monotone, roughly flat from 0 to 2°, falling between 2 and 10°, and close to 0 from about 10° to 170°. 180° is near 0 as well unless OSD runs, and if OSD does run, 90/180/270 can recover almost fully. The model therefore needs to see the angle explicitly. A CNN with heavy rotation augmentation learns the opposite, because it is trained to ignore rotation.
- **Important for training:** rotation or flip augmentation is **not label-preserving** for this target. Rotating by 90° or 180°, or flipping, changes what the OCR engine would output. Use such augmentation only if the label is changed with it (for example, label the rotated copy with the label of a real rotated training photo of the same page). Small rotations under about 1° are probably safe.
- Training labels can show whether the hidden pipeline runs OSD or deskew. Compare true usability on train photos that are rotated about 90° or 180° with upright photos of the same page. If rotated photos of good quality still score high, the engine rectifies, and the angle feature should get little weight. If they score near 0, the angle is close to a hard gate.
- The over-prediction on rotated pages is probably because global-pooled CNN features are close to rotation-invariant for "texture of text", while Tesseract is not. An explicit angle feature or angle head (Section 4) addresses that directly.

### Gaps
- I found no published curve of Tesseract LSTM CER against in-plane skew angle in 1° steps. The ±2° and ±5° figures come from a blog and a patent.
- Whether PSM 3 in Tesseract 5 recognises Latin text rotated by 90° through its vertical-text path was not confirmed from source code.
- I found no formal benchmark of Tesseract OSD accuracy on 180° pages.

---

## 2. Tesseract and photometry and scale: x-height, binarisation, shadows, blur, curl

### Takeaway
Character size **in pixels** governs Tesseract accuracy, not DPI. Below about 15 px x-height the docs say to rescale or retrain. Community tests put the best cap height at about 30-33 px. Tesseract binarises internally with global Otsu, which fails under uneven light and shadows. Tesseract 5 added Adaptive Otsu and Sauvola, but they are opt-in. Errors are threshold-like: per-word collapse, not gradual decline. At 2048 px long side on an A4 page, 7-9 pt fonts sit right at the knee.

### Cited Findings
- "Tesseract works best on images which have a DPI of at least 300 dpi." The docs point to a Willus Dotkom test on the optimal capital-letter height in pixels. — [ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- Text with x-height below about 15 px should be trained specifically or scaled up. — [Tesseract wiki, Training Tesseract (old revision)](https://github.com/tesseract-ocr/tesseract/wiki/Training-Tesseract/09d6e0da20463d876e49ae6cce4bdb2715740e5c) (via search summary)
- iDigBio guidance asks for x-height of at least 20 px and says x-height beats DPI as the measure. — [iDigBio Technical Issues](https://www.idigbio.org/wiki/index.php/Technical_Issues)
- Willus (Tesseract 4.0.0, 2018): error rate correlates most strongly with capital-letter height in pixels, regardless of DPI or point size, and is near zero at about 30-33 px. This is secondary: the Google Group thread did not render, and the figure comes from search snippets. — [Google Group thread](https://groups.google.com/g/tesseract-ocr/c/Wdh_JJwnw94); [willus.com k2pdfopt OCR help](https://willus.com/k2pdfopt/help/ocr.shtml)
- The Tesseract LSTM reportedly normalises each text line to a fixed height (36 px is cited) with linear interpolation and unsharp masking. This comes from a search snippet attributed to a low-resolution OCR paper and was not verified in the full text. — [arXiv 2105.04515](https://arxiv.org/pdf/2105.04515)
- In a Tesseract resolution sweep, CER approached 100% for about half the documents at about 21 dpi. Accuracy rose quickly between about 24 and 44 dpi, and performance degradation below that was "exponential". — [Boubehziz et al. 2025, UNT record](https://digital.library.unt.edu/ark:/67531/metadc2543322/) (summarised in the companion file)
- Binarisation: Tesseract uses Otsu internally, and "the result can be suboptimal, particularly if the page background is of uneven darkness". "Tesseract 5.0.0 added two new Leptonica based binarization methods: Adaptive Otsu and Sauvola" (see `tesseract --print-parameters | grep thresholding_`). — [ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- The default Tesseract thresholder "is not adaptive and thus is poor for images with changing background". — [SANE sanescan merge request](https://gitlab.com/sane-project/frontend/sanescan/-/merge_requests/18)
- Sauvola "is not well adapted to uneven illumination and to the presence of random noise". — [Lazzara & Géraud, IJDAR 2014](https://hal.archives-ouvertes.fr/hal-02181880/file/geraud.2014.ijdar.pdf). A method built for unevenly lit document photos beat Niblack and Sauvola on OCR accuracy. — [Michalak, JUCS 2019](https://www.jucs.org/jucs_25_6/fast_binarization_of_unevenly/jucs_25_06_0627_0646_michalak.pdf)
- "Certain types of noise cannot be removed by Tesseract in the binarisation step, which can cause accuracy rates to drop." Dark scan borders get misread as characters, and very large borders can cause an "empty page". — [ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- Blur: text-line OCR quality stays high for Gaussian σ < ~1.5 px and then decays fast. — [Li et al. 2019, arXiv 1906.01907](https://arxiv.org/abs/1906.01907). On SOC, FineReader output goes abruptly from perfect to word substitutions to garbage as focus blur grows. — [Rusiñol et al., DAS 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)
- Page curl: Tesseract's spline baselines tolerate some curvature. — [Google Group, deskew thread](https://groups.google.com/g/tesseract-ocr/c/yBsm8BWOVi4). I found no number for how much curl is tolerated.

### Inferences
- The controlling variable is the **ratio of blur width (or noise) to stroke width or x-height**, in source pixels. Over-prediction on blurred, dark or low-resolution photos fits a model that sees downsampled input, where small-but-sharp and large-but-blurred text look alike. Explicit x-height (px) and blur-width (px) features, or native-resolution tiles, fix that.
- With 2048 px on the long side and an A4 page (297 mm) filling about 85% of the frame, that is about 5.9 px/mm. A 10 pt font has x-height about 1.8-1.9 mm, or about 11 px. A 7 pt font is about 7-8 px, and 13 pt is about 14 px. This assumes x-height ≈ 0.5 em and 1 pt = 0.353 mm. If the page fills less of the frame, everything shrinks proportionally. So **most of this dataset is at or below Tesseract's 15 px x-height warning**, and pixels per character will be one of the strongest single predictors. Page-quad area and x-height are both cheap to estimate (Section 4).
- Low-light photos combine sensor noise, which ruins binarisation, with motion blur, which comes from long exposure. Both are invisible after downsampling, and the global brightness of a low-light photo can look fine after auto-exposure. Local noise variance in flat background areas is a direct cue.
- Shadow or illumination gradients hurt mostly through **global Otsu**. A useful feature is the share of text area that a global Otsu threshold would wrongly mark as foreground or background, computed against a local (Sauvola or background-normalised) binarisation. That is a classical operation and is rule-compatible.

### Gaps
- No peer-reviewed CER-vs-x-height or CER-vs-σ curve for Tesseract 5 LSTM on phone photos was found.
- I found no benchmark of `thresholding_method` = Sauvola vs Otsu on phone photos. It is also unknown which setting the hidden engine uses.
- No quantitative tolerance for page curl or perspective in Tesseract was found.

---

## 3. Layout, reading order, and how CER is computed (why tables can score about 0.3)

### Takeaway
CER is edit distance after the whole page is serialised. A reading-order mismatch is therefore counted as character errors even when every glyph is recognised correctly. Clausner et al. built "flexible character accuracy" because standard measures are "heavily impacted" by segmentation and reading order on multi-column and complex layouts. The docs acknowledge that Tesseract struggles with tables, and PSM 3 tends to read column by column. If the ground truth is row-major and Tesseract emits column-major text, the edit distance for a k-column table approaches (1 − 1/k) of the text length. **That predicts usability of about 0.33-0.5 for 2-3 column tables with perfect characters, which matches the observed 0.3-0.4 "clean table" failures.**

### Cited Findings
- Edit-distance OCR measures "need to first serialise the entire text", so character accuracy "can differ significantly merely due to differences in the detected reading order of paragraphs". For complex layouts, such measures are "heavily impacted by the performance of the page segmentation and text line detection steps". Flexible character accuracy compares substrings flexibly so that ordering variations are not penalised. It has been used in competitions since 2017. — [Clausner, Pletschacher, Antonacopoulos, Pattern Recognition Letters 2020](https://primaresearch.org/publications/PRL_Clausner_FlexibleCharacterAccuracy); [Salford repository record](https://salford-repository.worktribe.com/output/1361274)
- Because of gaps in specifications, OCR evaluation tools can return different results for the same output (whitespace, normalisation and so on). — [Neudecker et al. 2021, survey of OCR evaluation tools](https://salford-repository.worktribe.com/output/1334107/a-survey-of-ocr-evaluation-tools-and-metrics)
- "It is known tesseract has a problem to recognize text/data from tables ... without custom segmentation/layout analysis." — [ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- Users report PSM 3 output is column-first on tables and two-column pages. PSM 6 (single uniform block) often gives row order but can drop text. `textord_tabfind_find_tables 0` changed the block structure. PSM 4 is suggested for row-wise tables. — [Google Group "Failure to recognize columns"](https://groups.google.com/g/tesseract-ocr/c/4JruAToLD84); [Google Group "linewise/row-wise output"](https://groups.google.com/g/tesseract-ocr/c/WFRV06NhWcQ); [Google Group "Read 2 column image horizontally"](https://groups.google.com/g/tesseract-ocr/c/0vIBS-KP-Ss); [PyImageSearch, PSMs explained](https://pyimagesearch.com/2021/11/15/tesseract-page-segmentation-modes-psms-explained-how-to-improve-your-ocr-accuracy/)
- OCR engines "may read the words correctly but fail to group them into rows and columns". The standard fix is to cluster words by coordinates after OCR. — [PyImageSearch, multi-column table OCR](https://pyimagesearch.com/2022/02/28/multi-column-table-ocr/)
- Table ruling lines and dark borders can be misread as characters such as "|" or "l". The docs only state the borders case. — [ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)

### Inferences
- **Back-of-envelope (not from a source):** say the ground truth is row-major `A1 B1 C1 A2 B2 C2 ...` and the output is column-major `A1 A2 ... B1 B2 ... C1 C2 ...`. Levenshtein can keep only one column's run in order (the longest common subsequence is about 1/k of the text). The rest must be substituted, or deleted and re-inserted. CER is then about 1 − 1/k: about 0.5 for 2 columns (usability 0.5) and about 0.67 for 3 columns (usability 0.33). Two-column prose suffers the same if the ground truth is serialised differently from Tesseract's block order. If the ground truth is column-major, as is natural for prose, Tesseract usually matches it and the penalty disappears.
- **Directly testable without OCR, and allowed:** the training page texts are known. Simulate permutations of the ground-truth serialisation (row-major vs column-major for each table, swapped column blocks) and compute CER between ground truth and its permuted version. If that reproduces the 0.3-0.4 ceiling on table pages, the table error is a **layout-ceiling** effect. Image quality cannot explain it, and it must be predicted from layout cues. This only edits the known text and never runs OCR.
- That suggests a two-factor model: usability ≈ (layout ceiling) × (legibility term). The layout ceiling depends on the number of independent text columns and table columns, ruling lines, and how regular the row grid is. It is roughly page-identity-specific. Since test pages are unseen, it has to come from image layout cues, not page ID.
- Classical, rule-compatible layout cues:
  - number of vertical whitespace "rivers" or gutters, from a vertical projection profile of a binarised, deskewed page;
  - presence and count of long horizontal and vertical ruling lines, from morphological opening with long line kernels or Hough lines;
  - a row-grid regularity score, from the autocorrelation of the horizontal projection;
  - fraction of short text runs, since table cells are short;
  - mean line length relative to page width.
  A CNN can learn these too, but only if it sees the whole page at enough resolution to resolve gutters. A low-res global branch at about 512 px is enough for gutters.
- Receipts are usually single-column but have left- and right-aligned columns (item … price). Tesseract tends to read those row-wise, so they may not hit the same ceiling. Check this against training labels.

### Gaps
- The exact CER definition and serialisation used by the competition labeller (whitespace and newline handling, normalisation, clipping of CER above 1) is unknown. It decides whether the 1 − 1/k estimate holds.
- I found no published measurement of Tesseract CER on tables that separates reading-order loss from glyph errors.

---

## 4. Image-only estimators usable as auxiliary inputs or features (rule-compatible)

### Takeaway
Every major failure mode has a classical estimator with no OCR or text detector:
- skew: projection-profile or Radon/Hough skew;
- 0/180 flip: ascender/descender asymmetry;
- 90/270: horizontal vs vertical line-profile energy;
- scale: x-height from connected components or line-spacing autocorrelation;
- blur: CPBD, JNB and gradient-family focus measures;
- noise and lighting: background variance and illumination uniformity;
- framing: page-quad area.
They can be fed as scalars into the head, or used as auxiliary regression targets on synthetic augmentations where the true value is known by construction.

### Cited Findings
**Skew**
- The ICDAR 2013 skew contest (DISEC'13) has 1,550 images with ground truth. Methods fall into projection-profile, Hough, nearest-neighbour clustering and interline cross-correlation families. One entry uses Radon-based projection profiles per block. — [DISEC 2013 paper](https://typeset.io/pdf/icdar-2013-document-image-skew-estimation-contest-disec-2013-35ekfomhkb.pdf)
- A review found projection profiles give the best angle estimate but are the slowest. A 2022 adaptive deskew method reports 97.6% accuracy on DISEC'13 and 80.1% on PubLayNet. — [Overview of document skew detection (MJCS)](https://doi.org/10.22452/mjcs.vol36no4.1); [Adaptive deskewing algorithm, PMC9610931](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9610931/). A fast-Hough skew method is also available. — [arXiv 1912.02504](https://arxiv.org/pdf/1912.02504). A 2026 method uses Fourier-magnitude radial projection. — [arXiv 2603.05942](https://arxiv.org/html/2603.05942v1)

**Orientation (0/180 flip)**
- Bloomberg et al. (1995), followed by Caprari and Avila: Latin text has more ascenders than descenders. Ascenders and descenders are counted relative to x-height and baseline, and the page is upside down if descenders outnumber ascenders. Caprari's projection-profile asymmetry variant is sensitive to skew. Van Beusekom (SPIE 2009) fits ascender and descender lines to connected-component boxes, which gives resolution-independent skew and orientation. A trainable DFKI method that matches connected components against known-orientation shapes beats the ascender/descender ratio methods. — [van Beusekom et al., SPIE 2009](https://www-live.dfki.de/fileadmin/user_upload/import/4331_beusekom--resolution-independent-skew-and-orientation-detection-for-document-images--SPIE--2009.pdf); [DFKI orientation detection](https://www.dfki.de/fileadmin/user_upload/import/4645_publ-orientation-detection.pdf); [van Beusekom et al., IJDAR 2010](https://dfki.de/fileadmin/user_upload/import/4943_Joost-Orientation-Skew-Detection-IJDAR10.pdf)
- A learned orientation classifier (Phi-3.5-V encoder) reaches 96.81% (4-class) and 98.00% (12-class) on ORB-En. — [arXiv 2511.04161](https://arxiv.org/html/2511.04161v2). A small CNN fine-tuned from generic ImageNet weights on rotated training photos is the rule-compatible version.

**Blur and sharpness**
- CPBD (Narvekar & Karam, IEEE TIP 2011) estimates per-edge blur-detection probability from edge width relative to the just-noticeable-blur width, then pools it as a cumulative probability. MATLAB reference code and a Python port (`cpbd` on PyPI) exist. JNB (Ferzli & Karam) is its predecessor. — [ASU IVU Lab CPBD](https://ivulab.asu.edu/software/cpbd); [python-cpbd](https://github.com/sprt/python-cpbd); [JNBM](https://ivulab.asu.edu/software/jnbm/). The license asks for acknowledgement and citation. Check commercial terms before redistributing.
- For OCR on SOC, gradient-family focus measures work best: Gaussian derivative, gradient energy, squared gradient, plus histogram range. 2-4 measures fused with **combMIN** gave median LCC 0.9378, but **pooled** LCC was only 0.6467. CG-DIQA's std of Sobel gradients on MSER character patches gives pooled LCC/SROCC 0.9063/0.8565, and the number of MSER character candidates itself tracks OCR accuracy: 48 patches at 33.6%, 309 at 70.4%, 1,615 at 93.0%. Toggle-mapping local blur gives SROCC 0.892 (Tesseract) on SOC. — [Rusiñol et al., DAS 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf); [CG-DIQA, arXiv 1807.04047](https://arxiv.org/abs/1807.04047)
- 12 handcrafted features with XGBoost/RF on SmartDoc-QA reach Tesseract-label PCC 0.853, SROCC 0.825 and RMSE 0.146. The split may not be document-disjoint. — [Krithika et al., Frontiers in Signal Processing 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)

### Inferences
Candidate feature list. All items are classical or learned-generic, so all are rule-compatible.
1. **In-plane angle θ.** Use a Radon transform or a projection-profile variance sweep on a downsampled binarised page, over 0-180°. Output θ mod 180 and a peak-sharpness confidence. Add a **90-vs-0 score** (horizontal vs vertical profile peakiness) and a **flip score** from ascender/descender asymmetry of connected components after deskew. Encode as sin/cos of 2θ plus |θ_small|, the residual skew after snapping to the nearest multiple of 90°.
2. **x-height and pixels per character.**
   - After deskew, connected-component height histogram: the mode of small-letter heights is x-height. Plus the line-pitch period from autocorrelation of the horizontal projection.
   - Stroke width from the distance-transform median on foreground pixels. Classical SWT is allowed: it is a hand-crafted transform, not a pretrained detector.
   - Page-quad area fraction from the largest 4-point contour, Canny + approxPolyDP. Pixels per page-mm = sqrt(area / A4 area).
3. **Blur relative to scale.** Run CPBD, JNB-style edge widths, Laplacian variance and gradient energy on text-dense tiles only. Keep a percentile map (p10/p50) over tiles and the **ratio edge width / stroke width** or σ / x-height. The ratio is what matters physically (Section 2).
4. **Noise.** Robust std of a high-pass residual in background regions (MAD of the Laplacian on non-text pixels). Also the mean luminance of the page region (low light).
5. **Illumination uniformity and the binarisation risk.**
   - Background estimate by large-kernel morphological closing or median: coefficient of variation and min/max ratio.
   - Disagreement between global Otsu and Sauvola foreground masks inside the page quad. This approximates "what Tesseract's default thresholder would get wrong".
   - Specular or clipped-highlight fraction.
6. **Layout ceiling.** Gutter count, ruling-line count and length, cell-grid regularity, short-run fraction (Section 3).
7. **Text-weighting mask.** Otsu or MSER-based text-pixel density per tile, used for weighting and pooling. The companion file judged MSER and Otsu "plain classical image processing and should be safe". Pretrained text or layout detectors (DocLayout-YOLO, CTPN, DBNet) are **not** allowed under these rules.

Model designs:
- **Feature-augmented head:** concatenate the scalars above, z-scored, with CNN pooled features, or fit a GBM on [CNN prediction + features]. That gives the model direct access to angle and scale, which global CNN pooling throws away.
- **Auxiliary heads on synthetic geometry:** rotate, scale or blur training photos synthetically, where the transform parameters are known exactly. Train auxiliary heads to predict angle (sin/cos 2θ, flip), scale factor and blur σ. Keep the main usability label only where it stays valid, for example tiny transforms, or the label of a real photo with matching geometry. This is the "aux targets" idea the rules allow.
- **Gating or multiplicative output:** usability = ceiling(layout) × legibility(blur/x-height, noise) × geometry_gate(θ, flip). Each factor goes through a sigmoid, which matches the knee-shaped responses in Sections 1-2.
- **Rectify, then predict:** deskew and snap-to-0° with the classical estimator before the CNN, and pass the original angle as a feature. That keeps the CNN's legibility estimate independent of rotation while the angle feature carries the OCR penalty. It is valid only if the hidden engine sees the raw photo. If labels show the engine rectifies, the angle feature's weight should go to about 0 by itself.

### Gaps
- No paper reports accuracy for ascender/descender flip detection on phone photos of Hungarian text. Hungarian accents (á, é, ő, ű) add marks above the x-height and may bias the ascender count, so validate on train photos.
- No published correlation between CPBD or JNB and OCR accuracy on camera documents was found. Gradient-family measures are the ones validated (Rusiñol 2014).

---

## 5. DIQA / OCR-accuracy prediction SOTA (2014-2026) and patch-to-page pooling

### Takeaway
Under pooled, cross-document evaluation, the best OCR-accuracy predictors reach PLCC of about 0.85-0.92 on SmartDoc-QA (DocIQ 2025: 0.92 for character accuracy). Headline per-document SOC numbers (0.95-0.98) overstate this. Pooling is mostly mean-based. Text-area-weighted pooling and **pessimistic (min) fusion** give the documented gains, and no paper directly compares pooling schemes under cross-document RMSE. Zero-shot multimodal LLMs are poor (SRCC < 0.47).

### Cited Findings
- Kang et al. 2014 (ICIP): Otsu filters out non-text patches, a small CNN scores each patch, and patch scores are **averaged**. Every patch inherits the page label, which ignores variation within the page. — [ResearchGate](https://www.researchgate.net/publication/283825969_A_deep_learning_approach_to_document_image_quality_assessment); [Alaei et al. survey, ACM CSUR](https://dl.acm.org/doi/10.1145/3606692)
- Li et al. 2019 (ICDAR): text-line detector, per-line quality, **area-weighted** pooling (w_j = area_j / Σ area), with median pooling as the alternative. On SmartDoc-QA, LCC is 71.9 with CTPN, 69.0 with FASText and 63.6 with TextBoxes. This approach uses a pretrained detector, which the rules do not allow. — [arXiv 1906.01907](https://arxiv.org/abs/1906.01907)
- Rusiñol et al. 2014: **combMIN** fusion of z-scored focus measures is best (median LCC 0.9378 vs about 0.92 for sum, average or median). The per-document protocol inflates results: pooled LCC 0.6467 vs median per-document 0.9378. — [DAS 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)
- CG-DIQA (ICPR 2018): average-pools character-gradient std. The authors note weighted pooling "may be better". SOC median 0.9841/0.9429, pooled 0.9063/0.8565. — [arXiv 1807.04047](https://arxiv.org/abs/1807.04047)
- Peng & Wang 2020 (DAS): Siamese multi-patch ResNet with PLCC and SROCC losses. — [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692)
- DocIQ 2025: ResNet-50 at 1600×1600 plus a layout mask from DocLayout-YOLO (not allowed here). DIQA-5000 PLCC/SRCC 0.9083/0.8832. SmartDoc-QA character accuracy PLCC 0.9218 / SRCC 0.9086. Removing the layout path costs 0.0115 SRCC. — [arXiv 2509.17012](https://arxiv.org/abs/2509.17012)
- Krithika et al. 2026: handcrafted features + XGBoost, SmartDoc-QA Tesseract RMSE 0.146 (see Section 4). — [Frontiers 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)
- Q-Doc 2025: the best zero-shot MLLM on SmartDoc-QA reaches SRCC/PLCC 0.4474/0.3713. GPT-4o gets 0.1321/0.0610. — [arXiv 2511.11410](https://arxiv.org/abs/2511.11410)
- Full survey of the field. — [Alaei, Bui, Doermann, Pal, ACM Computing Surveys 2023](https://dl.acm.org/doi/10.1145/3606692)

### Inferences
- Page CER is a **character-weighted mean** of local error rates, so text-density-weighted mean pooling is the principled match. A low-percentile or min component catches the knee effect: one badly blurred or shadowed band can dominate CER on dense pages. Recommended pooling: concatenate the [text-weighted mean, text-weighted p10, p25] of tile scores and let the head learn the mix. Or use learned attention-MIL with a text-density prior. Pure min-pooling is too noisy on sparse forms, where many tiles are blank.
- No pooling scheme can fix the table and rotation errors, because those are **page-global** effects (reading order, angle). They need global features (Sections 3-4) alongside the patch branch. This matches DocIQ, where the layout input contributed measurable SRCC.
- The literature's pooled-evaluation ceiling of PLCC about 0.85-0.92 and the one comparable RMSE (0.146) are close to this project's current CV RMSE. Further gains are more likely from the page-global failure modes the DIQA literature mostly ignores (layout ceiling, rotation, OSD) than from better local-blur modelling.

### Gaps
- No published comparison of mean, area-weighted, percentile, min and attention pooling for OCR-accuracy prediction under document-disjoint evaluation was found.
- I found no DIQA paper that models reading-order or layout loss in the CER label. The DIQA datasets (SOC, SmartDoc-QA) are mostly single-column prose, letters and receipts.
- 2022-2026 transformer-based OCR-accuracy predictors other than DocIQ and the MLLM probes (Q-Doc) were not found in this session. The companion file reached the same conclusion on 2026-11-24.
