# Classical (GOFAI) document-image processing for OCR-usability regression

Scope: non-deep-learning preprocessing and quality measures for phone photos of printed pages, and how to use them in a DINOv2 regressor that predicts usability = 1 - CER. Rule constraints: no OCR engine or OCR-derived features, no pretrained text/layout detectors, no external data. Classical connected-component (CC) text finding is allowed.

Labelling convention used below:
- Anything with a link is a sourced fact.
- Anything in an "Inferences" block is my engineering judgement or a code recipe built on standard OpenCV/scikit-image APIs. These recipes have not been tested on our data. Parameters are given for a 2048 px long-side photo unless stated otherwise.

---

## Q1. What does the user-supplied Medium article (Hiadore) recommend, and how does it compare with standard OCR-prep guidance?

### Takeaway
The Medium article blocked automated fetches (HTTP 403), so only a search snippet was available. That snippet describes three classical steps: SIFT keypoint alignment to a reference image, deblurring/sharpening, and contrast/brightness adjustment. The alignment step needs a reference image, which we don't have at test time. The more useful canonical checklist is Tesseract's ImproveQuality page: rescale, binarise, denoise, dilate/erode, deskew, borders, page segmentation mode (PSM).

### Cited Findings
- The Hiadore article covers three non-DL steps in sequence: (1) SIFT-based alignment, matching keypoints between a reference and a target image; (2) blur removal or sharpening, which "may not make heavily degraded text legible"; (3) contrast and brightness adjustment after alignment and deblurring. The author concedes that severely degraded images remain a problem. This comes from a fragmentary search snippet only; WebFetch of the page returned 403 and the exact parameters were not recoverable. — [Medium, Hiadore](https://medium.com/@Hiadore/preprocessing-images-for-ocr-a-step-by-step-guide-to-quality-recovery-923b6b8f926b)
- Tesseract's official guidance:
  - Works best at "at least 300 dpi".
  - Tesseract 4.x expects dark text on a light background.
  - Its internal Otsu binarisation "can be suboptimal" with uneven background darkness. Tesseract 5.0.0 added Adaptive Otsu and Sauvola (`tesseract --print-parameters | grep thresholding_`).
  - Noise that survives binarisation lowers accuracy.
  - Erosion fixes ink bleed; dilation helps thin or serif characters.
  - "Heavy skew significantly degrades line segmentation."
  - Add about a 10 px white border when text is cropped tightly. Remove dark scanner borders, which get misread as characters. Too large a border can produce an "empty page" result.
  - The default PSM 3 is fully automatic layout analysis. PSM 4/6/11 assume a single column, a uniform block, or sparse text.
  - Recommended external tools: Leptonica, OpenCV, ScanTailor Advanced, ImageMagick, unpaper, ImageJ, PRLib.
  - [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- Character size, not dpi, drives Tesseract error. Willus Dotkom's forum tests found the error rate "most strongly correlated to the height of a capital letter in pixels, regardless of dpi or point size". He found an optimum rather than a monotone curve: oversized letters produce i→1 and f→t errors. Tesseract 4 is much better than 3.05 at low pixel heights. A forum user suggests a capital height of about 30–32 px as a target (anecdotal). — [tesseract-ocr Google Group thread](https://groups.google.com/g/tesseract-ocr/c/Wdh_JJwnw94) (thread content unavailable on direct fetch; figures from search snippets)
- "According to Tesseract, an x-height of 20 pixels or better is preferred." — [iDigBio wiki, Technical Issues](https://www-new.idigbio.org/wiki/index.php/Technical_Issues)
- OCRmyPDF runs preprocessing in a fixed order: rotate → remove background → deskew → clean (unpaper), whatever order the flags are given in.
  - `--rotate-pages` uses the OCR engine's orientation confidence ratio against `--rotate-pages-threshold`. The default is conservative; 2.0 is more aggressive and produces more false positives.
  - `--clean` uses unpaper on the image that goes to OCR only. `--clean-final` also writes the cleaned image to the output and "may remove content you need".
  - `--oversample DPI` upsamples before OCR.
  - Wrong declared resolution degrades OCR.
  - [OCRmyPDF cookbook](https://ocrmypdf.readthedocs.io/en/latest/cookbook.html)
- unpaper's stages include mask detection (a scan bar moving outward from a point until dark-pixel counts drop below `--mask-scan-threshold`), mask centering, border detection (a scan bar moving inward from the sheet edges, `--border-scan-size/step/threshold`) and border alignment. Its default unit conversion assumes 300 DPI. Filter and deskew defaults are not on that page. — [unpaper basic concepts](https://github.com/unpaper/unpaper/blob/main/doc/basic-concepts.md)
- The PreP-OCR pipeline (2025) is a "complete pipeline for document image restoration and enhanced OCR accuracy". It is cited as a related modern pipeline; I did not read its details. — [arXiv 2505.20429](https://arxiv.org/html/2505.20429v1)

### Inferences
- The standard OCR-prep pipeline is roughly: page crop → perspective rectification → orientation (0/90/180/270) → deskew → illumination flattening → binarisation → despeckle → rescale to a target x-height → PSM choice. Each stage exists because a Tesseract-like engine fails when that stage is missing. So each stage is also a detector of a failure mode. The amount of correction a stage would need (rotation angle, perspective ratio, background non-uniformity, x-height shortfall) is a candidate CER predictor.
- Key caveat for our task: the unknown OCR engine was presumably run on the raw photo. If we normalise away the very thing that makes OCR fail (rotation, shadows), the network loses the signal. Normalisations should be used only (a) to remove nuisance variation that the OCR engine also handles well, or (b) as a second view alongside the raw one, with the size of the correction passed as an explicit side input.
- The Hiadore SIFT-to-reference alignment is not usable at test time (there is no reference). In training, though, multiple photos of the same 60 pages could be aligned to each other by SIFT/ORB homography. That could supply a geometric pseudo-label (for example, the homography to a canonical "best" photo of the page). Treat this as an idea to be validated, not something the sources tested.

### Gaps
- The exact contents and parameters of the Hiadore article: the page returned 403, and a mirror fetch was denied by the permission classifier.
- Willus's original optimum-height plot and figures: the thread content was unavailable.

---

## Q2. Catalogue of classical stages: methods, OpenCV/skimage recipes and parameters, organised by OCR failure

### Takeaway
Each OCR failure mode has a mature classical detector or corrector:

| Failure mode | Classical tool |
|---|---|
| Geometry | largest-quad page detection + four-point warp; text-line cubic-sheet dewarp |
| Rotation | minAreaRect or projection profile on text pixels; ascender/descender asymmetry for 180° |
| Illumination | background estimation + division |
| Binarisation | Otsu / Sauvola / Wolf |
| Scale | x-height from CC statistics |
| Layout / tables | morphological line extraction; projection-profile column gutters |

Most of these run in milliseconds at 2048 px. The exception is the page-dewarp optimisation, which takes 5–25 s per image.

### Cited Findings

**Page detection and perspective**
- The PyImageSearch / Abecassis deskew approach thresholds the text, takes `cv2.minAreaRect` of the foreground coordinates, and corrects the returned angle: angles are in [-90, 0), so add 90 if below -45 (pre-OpenCV-4.5 convention). It then rotates with an affine warp. — [PyImageSearch text skew correction](https://pyimagesearch.com/2017/02/20/text-skew-correction-opencv-python/)
- OpenCV ships a sample, `text_skewness_correction.py`, implementing the same approach. — [OpenCV sample via Debian sources](https://sources.debian.org/src/opencv/4.10.0%2Bdfsg-7/samples/python/text_skewness_correction.py)
- A more robust variant dilates text into line blobs, takes `minAreaRect` per line contour, and uses the median angle. — [Dynamsoft deskew guide](https://www.dynamsoft.com/codepool/deskew-scanned-document.html)

**Curled-page dewarping (Matt Zucker, page_dewarp)**
- The page is cropped by fixed margins, not detected.
- Text mask: `cv2.adaptiveThreshold`, then dilation with a horizontal box (to join letters into lines), then erosion with a vertical box (to remove 1-px blips).
- CC filtering rejects blobs that are too tall for their width or too thick to be text. Each blob is fit with a PCA line segment.
- If too little horizontal text is found, the method falls back to horizontal rules.
- Spans are assembled greedily. Edge cost is a linear combination of distance and angle change; the cost is infinite for overlapping, far-apart or divergent blobs.
- About one keypoint is placed per 20 px of contour.
- Model:
  - Pose: rotation r and translation t, initialised with `cv2.solvePnP`.
  - Surface: each horizontal cross-section is a cubic with zero endpoints, controlled by slopes α and β.
  - Plus per-span y offsets and per-keypoint x offsets.
- Optimisation: `scipy.optimize.minimize(method='Powell')` on keypoint reprojection error. It takes 4–23 s of the 5–25 s total, for 89–554 keypoints and 104–600 parameters. Output is produced with `cv2.remap`.
- Limitations: models only vertical distortion; the non-arc-length spline compresses text where the slope is high; no quantitative accuracy is reported.
- [Zucker, Page dewarping blog](https://mzucker.github.io/2016/08/15/page-dewarping.html)

**Orientation (0/90/180/270) without OCR**
- The DFKI method (van Beusekom, Shafait, Breuel, IJDAR 2010) does combined orientation and skew detection by fitting geometric text-line models with ascender and descender lines. The page is declared upside down (180°) when the ascender-side evidence is weaker than the descender model fit, i.e. the asymmetry is reversed. It also uses projection profiles. Numbers were not retrieved (PDF returned 403). — [DFKI, Combined Orientation and Skew Detection, IJDAR 2010](https://www.dfki.de/fileadmin/user_upload/import/4943_Joost-Orientation-Skew-Detection-IJDAR10.pdf)
- Tesseract's OSD (PSM 0) reports rotation and script without full recognition. It is still the OCR engine, so it is disallowed for us. — [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)

**Binarisation**
- Sauvola threshold: T = m·(1 + k·(s/R − 1)), with R = 128 for 8-bit images. Common defaults are k = 0.2 and R = 125–128. Some studies prefer w = 14, k = 0.34. — [Academia: adaptive thresholding methods](https://www.academia.edu/47595829/Adaptive_thresholding_methods_for_documents_image_binarization)
- A DFKI degraded-document study found:
  - k = 0.2 gives a clean background but broken characters.
  - k = 0.05 keeps characters intact but leaves background noise.
  - k = 0.34 fails under blur or non-uniform illumination.
  - [DFKI 2009 IUPR](https://www.dfki.de/fileadmin/user_upload/import/4333_2009-IUPR-21Aug_1654.pdf)
- Sauvola is sensitive to window size relative to x-height. Lazzara & Géraud's multiscale Sauvola is "almost insensible to the window size", and is equal or better on low and medium x-height text and much better on large x-height text. — [Lazzara & Géraud, Efficient Multiscale Sauvola, IJDAR 2014](https://hal.archives-ouvertes.fr/hal-02181880)
- Tesseract's default global Otsu is weak under uneven illumination. — [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)

**Broken and touching characters**
- Broken characters and touching characters are "the two main contributing factors" to OCR errors on degraded text. — [Hartley & Crumpton, Quality of OCR for degraded text images](https://arxiv.org/pdf/cs/9902009)

### Inferences: concrete recipes

Throughout: `g` is the grayscale uint8 image at full 2048 px resolution, unless downscaled.

**A. Page quad and perspective (cheap and robust)**
1. Downscale to a 512 px long side and apply `cv2.GaussianBlur(5,5)`.
2. Run `cv2.Canny(g, 50, 150)`, then `cv2.dilate` with a 3×3 kernel, then `cv2.findContours(RETR_EXTERNAL)`.
3. Sort contours by area. For each, `approxPolyDP(c, 0.02*arcLength(c, True), True)`; take the first one with 4 vertices whose area exceeds 20% of the image.
4. Fallback when no quad is found: take the largest bright region from an Otsu threshold on the V channel, then `minAreaRect`.
5. Features:
   - page area fraction;
   - ratio of opposite edge lengths, max(top/bottom, left/right), as a foreshortening proxy;
   - max corner-angle deviation from 90°;
   - quad aspect ratio, to separate portrait from landscape page orientation;
   - whether the quad touches the image border (page cut off).
6. `cv2.getPerspectiveTransform` plus `warpPerspective` gives the rectified page view.
7. Validation: on our data, check the fraction of images where a quad is found. Torn or crumpled pages will often fail; fall back to `minAreaRect` of the page mask.

**B. Text mask via classical CCs (rule-compliant)**
1. Illumination flattening: `bg = cv2.morphologyEx(g, MORPH_CLOSE, ellipse(k))` with k about 3× the expected character height. At 2048 px, k is about 31–51 px. Alternatively, `bg = cv2.medianBlur(g, 51)` on a 2× downscaled image, then upsample.
2. `norm = cv2.divide(g, bg, scale=255)`.
3. Binarise. Either `skimage.filters.threshold_sauvola(norm, window_size=25..41, k=0.2)` or Otsu on `norm`. Inverted, text = 1.
4. `cv2.connectedComponentsWithStats(…, 8)`. Keep components with 4 ≤ h ≤ 80 px, 0.1 ≤ w/h ≤ 10, fill ratio (area / bbox) in 0.1–0.9, and that do not touch the border.
5. These text CCs feed sections C–F and H.

**C. In-plane rotation angle (the worst-case driver)**
1. Method 1: projection-profile search. Rotate the text mask (downscaled to about 1024 px) over θ ∈ [−90°, 90°) in 1° steps, refining to 0.1° around the maximum. Score each angle by the variance (or sum of squares) of row sums. The argmax is the text-line direction. The ratio of the peak score to the score at θ+90° is a confidence and also distinguishes 0/180 from 90/270.
2. Method 2: `minAreaRect` per dilated line blob. Use `cv2.dilate` with a (15,3) kernel, take the median angle, and weight by blob length.
3. Method 3 (fast and global): the dominant orientation of the structure tensor or of the gradient-angle histogram on text edges. `cv2.Sobel`, then a histogram of atan2 weighted by magnitude, folded modulo 180°.
4. Features:
   - skew = angle mod 90, folded to [−45, 45];
   - quadrant: lines horizontal or vertical in the frame;
   - confidence;
   - spread of per-line angles (crumpling or curl indicator);
   - photo aspect (landscape vs portrait) combined with the page-quad aspect.
5. 180° flip (ascender/descender, after the DFKI idea): deskew, then for each text line take its CC row profile. In Latin script, ascenders (b d f h k l t, capitals) are far more frequent than descenders (g j p q y). Mass above the x-band therefore exceeds mass below it. The sign of (above − below), aggregated over lines, gives 0 vs 180.
6. Hungarian accents (á é ő ű) add even more mass above the x-band, which helps with this.

**D. x-height / character scale (likely the most valuable scalar)**
- Take the mode of CC heights over text CCs, or better a KDE peak in the 4–40 px band. Small letters dominate prose, so the mode is about the x-height.
- Also compute the cap/ascender height as the second mode, the median stroke width, and the line pitch.
- Line pitch: autocorrelation of the row projection after deskew, or the median vertical distance between line-blob centroids.
- Stroke width: median of 2 × `cv2.distanceTransform(text_mask)` at skeleton pixels (`skimage.morphology.skeletonize`).
- Expected scale for our data: A4 is about 297 mm tall, so a page filling about 90% of 2048 px gives about 6.2 px/mm. A 10 pt font has an x-height of about 1.6–1.9 mm, so about 10–12 px; at 7 pt it is about 7–8 px.
- That is well below the "20 px x-height preferred" guidance, so x-height should strongly separate usable from unusable photos.
- Our network at 644–868 px input sees an x-height of only about 3–5 px. It therefore cannot measure x-height precisely, and the full-resolution x-height is information the network lacks.

**E. Illumination and shadow measures (from `bg` in recipe B)**
- Background non-uniformity:
  - `bg_cv = std(bg_page) / mean(bg_page)` inside the page quad;
  - `bg_range = (p95 − p5) / p95`;
  - shadow fraction = fraction of page pixels where `bg < 0.7 × median(bg)`.
- Local ink contrast: per tile (for example 128×128 px containing text CCs), `C = (median(bg) − median(ink)) / median(bg)`. Report its 10th percentile. This catches dark or low-contrast regions, which are where Otsu fails.
- Global-Otsu failure simulation (Tesseract's default front end):
  - Run `cv2.threshold(g, 0, 255, THRESH_OTSU)` on the raw grey image, not the flattened one.
  - Measure the fraction of the page area that is all black (a shadow swallowed into foreground).
  - Measure the fraction of text CCs from the flattened mask that vanish or merge in the Otsu mask (IoU per CC bbox).
  - Otsu separability η = σ_between² / σ_total² (Otsu's own criterion). Low η means a poor bimodal split.
- CLAHE (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))`) and homomorphic filtering are alternatives for display or normalisation views. For measurement, the division-by-background ratio is more interpretable.

**F. Broken, touching and speckle character statistics (Blando-style)**
- From the Otsu mask (the OCR-like front end), with h_x the x-height from D:
  - speckle fraction: CCs with area < (0.15·h_x)²;
  - broken fraction: CCs with h < 0.5·h_x located inside text-line bands, i.e. fragments;
  - merged fraction: CCs with w > 3·h_x and h ≈ h_x to 1.5·h_x (touching letters);
  - holes per CC (Euler number via `skimage.measure.regionprops`), since holes filled by blur or bleed lower the Euler-number spread.
- Compute these on both the Otsu and the Sauvola masks. Their disagreement is itself a degradation signal.

**G. Blur, noise and resolution (already partly tried, low marginal value)**
- Noise σ: `skimage.restoration.estimate_sigma(g, average_sigmas=True)` (wavelet median absolute deviation), or Immerkaer's 3×3 kernel [[1,-2,1],[-2,4,-2],[1,-2,1]]: σ = sqrt(π/2) / (6(W−2)(H−2)) · Σ|I∗N|, restricted to background regions.
- Text-edge blur:
  - edge width (Marziliano): mean distance between local extrema across Canny edges on text CCs, normalised by stroke width;
  - ΔDoM (Kumar);
  - CPBD / JNB.
  - Normalise any blur measure by x-height or stroke width. A 2 px edge spread matters for 8 px letters, not for 30 px letters.
- JPEG blockiness: an 8×8 boundary-difference ratio, if images are JPEG.

**H. Layout complexity, columns and tables (second worst-case driver)**
- Ruling lines: binarise inverted with `cv2.adaptiveThreshold(~g, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, 15, −2)`.
  - Horizontal lines: `cv2.morphologyEx(bw, MORPH_OPEN, getStructuringElement(MORPH_RECT, (W//30, 1)))`.
  - Vertical lines: the same with (1, H//30). This is the OpenCV "extract horizontal and vertical lines" tutorial recipe; the tutorial page returned 403 on fetch, so the W/30 divisor is from my recollection of it.
  - Do this after deskew, or open with rotated line kernels at the detected angle (or use `cv2.HoughLinesP(…, minLineLength=W/10, maxLineGap=10)` on the line masks).
- Table features:
  - total H-line length / W;
  - total V-line length / H;
  - number of H×V intersections, `bitwise_and(dilated H, dilated V)` CC count;
  - number of closed cells (contours of the inverted grid with area > 4·h_x²);
  - fraction of text CCs lying inside cells;
  - count of distinct V-lines spanning more than 30% of the table height (column count).
- Borderless tables and multi-column layouts:
  - Apply RLSA / horizontal smearing (dilate with (3·h_x, 1)) to get line blobs.
  - Take the vertical projection of the line blobs inside the page and count white gutters wider than 2·h_x. This gives the column count.
  - Measure the coefficient of variation of line lengths (receipts and forms: high; prose: low).
  - Measure x-alignment of line starts: number of distinct left-edge clusters, which separates tabular from columnar text.
- Coloured tables:
  - In HSV, the fraction of page pixels with S > 40 and V > 80 outside text CCs (coloured cell fills);
  - the number of distinct hue clusters;
  - text contrast inside coloured cells, measured as in recipe E.
  - Coloured fills shift the global Otsu threshold, so text on mid-tone fills can turn entirely into foreground.
- Sparse forms: text-CC area fraction of the page, plus line count from the row projection.

**I. Damage cues (test-set specific)**
- Tears: page-mask contour solidity (area / convex hull area) and polygon complexity (vertex count after `approxPolyDP` at 0.005·perimeter).
- Stains: low-saturation dark blobs much larger than h_x² that are non-text-like (fill ratio > 0.9, size > 5·h_x).
- Scribbles: CCs with high skeleton length / bbox diagonal, curvature, and a stroke width differing from the print stroke width; or colour (blue ink: hue 100–130 in OpenCV H scale).
- Crumpling: spread of local skew angles across line blobs, plus high-frequency background gradient energy in `bg`.

### Gaps
- Exact defaults for unpaper's deskew (scan range and step) and for ScanTailor's stages were not retrieved. ScanTailor's documented pipeline is Fix Orientation → Split Pages → Deskew → Select Content → Margins → Output (dewarping, despeckle, B/W); this is from memory and unverified this session.
- Wolf-Jolion, Su and Howe binarisation and DIBCO ranking tables were not retrieved. The searches surfaced only Sauvola-variant comparisons.
- Reported accuracy numbers for the DFKI orientation method were not retrieved.

---

## Q3. Which scalar measures correlate with OCR accuracy? Evidence from DIQA papers

### Takeaway
On DIQA benchmarks the published hand-crafted measures are mostly sharpness/focus measures. Learned codebook features (CORNIA) and character-patch gradients beat pure blur measures by a wide margin:

| Method | LCC | SROCC |
|---|---|---|
| ΔDoM | 0.56–0.80 | — |
| CORNIA | 0.88–0.97 | — |
| CG-DIQA | 0.984 | 0.943 |

A 2026 study using 12 focus/skew features plus XGBoost reached only RMSE 0.146 against Tesseract accuracy on SmartDoc-QA, which is worse than our NN's 0.105. This matches our failed sharpness-feature stack. The unexploited signals are character scale, broken/touching-character statistics (Blando 1995), skew and layout, not more blur measures.

### Cited Findings
- **DIQA dataset:** 175 colour phone images, with OCR accuracy from FineReader, Tesseract and Omnipage, scored with the ISRI evaluation tool. — [CG-DIQA, arXiv 1807.04047](https://arxiv.org/pdf/1807.04047)
- **CG-DIQA:** finds character patches with MSER, computes gradient features on them, and pools them. It gets median LCC 0.9841 / SROCC 0.9429 vs CORNIA 0.9747 / 0.9286 on DIQA (FineReader). The motivation is that character patches carry what OCR relies on. — [CG-DIQA abstract](https://arxiv.org/abs/1807.04047); numbers via search snippet of the [PDF](https://arxiv.org/pdf/1807.04047)
- **ΔDoM (Kumar et al. sharpness) vs CORNIA:**
  - in one setting, ΔDoM 0.64 / 0.65 vs CORNIA 0.89 / 0.87;
  - in another, ΔDoM 0.80 / 0.74 vs CORNIA 0.96 / 0.87 (dataset unclear from snippet);
  - on the SOC dataset, ΔDoM 0.56 / 0.62 vs CORNIA 0.88 / 0.85.
  - [Rai et al., Document Quality Estimation using Spatial Frequency Response, ICASSP](https://sigport.org/sites/default/files/docs/rai_ICASSP.pdf)
- **TextNet** (a CNN) reports median LCC 0.960 on DIQA with FineReader. — [TextNet, ICANN 2018](https://www.researchgate.net/publication/327873863_TextNet_for_Text-Related_Image_Quality_Assessment_27th_International_Conference_on_Artificial_Neural_Networks_Rhodes_Greece_October_4-7_2018_Proceedings_Part_II)
- **SmartDoc-QA** (Nayef et al., L3i La Rochelle): 4,260 images of 30 documents, with light, blur and perspective variation, and FineReader and Tesseract accuracies as ground truth. — [HAL hal-01319900](https://hal.archives-ouvertes.fr/hal-01319900); size per [arXiv 1906.01907](https://arxiv.org/pdf/1906.01907)
- **Frontiers 2026 hand-crafted DIQA study:**
  - 12 features: Tenengrad, Tenengrad variance, variance of Laplacian, modified Laplacian, LoG-modified Laplacian, Brenner, difference of median-filtered images, Vollath, gradient energy, squared gradient, histogram range, and skew angle.
  - Models: Lasso / Ridge / SVR / RF / XGBoost with default hyperparameters.
  - Results on SmartDoc-QA (2,130 images, 1,598/532 split), PCC / SROCC / RMSE:
    - Tesseract labels: XGBoost 0.853 / 0.825 / 0.146;
    - FineReader labels: RF 0.854 / 0.849 / 0.211;
    - PaddleOCR labels: 0.785 / 0.781 / 0.205;
    - Keras-OCR labels: 0.914 / 0.919 / 0.068.
  - Dropping the Tenengrad family hurt most (RMSE 0.0854 vs 0.0678). Dropping variance of Laplacian slightly improved RMSE (0.0670).
  - SHAP top features: gradient energy, skew angle, and "DOM".
  - On a small private set (100 images), PCC fell to 0.76 with Keras-OCR labels and 0.39 with PaddleOCR labels.
  - Internal inconsistencies: "10 focus, 1 sharpness, 1 skew" vs the listed 11 focus measures plus skew; the conclusion's 0.9239 vs Table 5's 0.9139; "DOM" is undefined.
  - [Frontiers in Signal Processing 2026, 10.3389/frsip.2026.1779355](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)
- **Blando, Kanai & Nartker (ICDAR 1995):** classify page OCR quality without OCR, using white speckle amount, broken-piece amount and overall size information. On 439 technical/scientific pages and 200 magazine pages across six OCR systems, about 85% of pages were correctly predicted for every system. This matched or exceeded a reject-marker baseline. — [Semantic Scholar](https://www.semanticscholar.org/paper/Prediction-of-OCR-accuracy-using-simple-image-Blando-Kanai/e0bfb21741ae1c0ade7de2832e558c29e5199b8f); [OSTI tech report](https://www.osti.gov/biblio/46719-prediction-ocr-accuracy-using-simple-image-features)
- **Ye & Doermann (ICPR 2012):** an unsupervised codebook with soft assignment and max-pooling (CORNIA-style) predicting OCR accuracy, reported to beat a baseline combining earlier hand-crafted features (no numbers retrieved). A later paper by Peng Ye et al. used an LDA generative quality model. — [ResearchGate](https://www.researchgate.net/publication/261311275_Learning_features_for_predicting_OCR_accuracy); [LDA paper](https://www.semanticscholar.org/paper/Document-image-OCR-accuracy-prediction-via-latent-Peng-Cao/2c7934bf04456d85558484b4a62806f4c7fdf5b0)
- **Generic natural-image no-reference metrics** (BRISQUE, NIQE, PIQE) behave oddly on documents, scoring ideal images worse than scanned ones. — [preprints.org 202107.0200](https://www.preprints.org/manuscript/202107.0200/v1/download)
- **Focus-measure combination:** gradient-based focus measures correlate best with OCR engine responses on mobile captures. — [Combining Focus Measure Operators to Predict OCR Accuracy](https://www.researchgate.net/publication/286603664_Combining_Focus_Measure_Operators_to_Predict_OCR_Accuracy_in_Mobile-Captured_Document_Images)
- A single image-level blur score can miss blur that varies within the image. — [same search result set; ResearchGate DIQA survey](https://www.researchgate.net/publication/261126971_Document_Image_Quality_Assessment_A_Brief_Survey)

### Inferences
- The DIQA and SmartDoc-QA benchmarks vary mainly blur, light and perspective on prose pages. That is why sharpness wins there. Our dataset varies layout (tables, receipts, forms), rotation and damage, where blur measures say nothing about reading-order failure. Our negative result with 30 sharpness features is consistent with the literature, so there is no reason to try more blur features.
- Candidate predictors not yet tried, ranked by expected value for our error modes (my judgement):
  1. in-plane rotation angle and quadrant (with confidence);
  2. table/ruling-line density and column count;
  3. x-height in px at native resolution (and its ratio to an optimum of about 20 px);
  4. Otsu-failure fraction under shadow / local ink contrast p10;
  5. broken/merged/speckle CC fractions on the Otsu mask;
  6. page-area fraction and foreshortening ratio;
  7. coloured-fill fraction;
  8. damage cues.
- CG-DIQA's main lesson is to measure on character patches, not on the whole image or square tiles. For us, compute all statistics over classical CC text regions (MSER is classical and allowed: `cv2.MSER_create(delta=5, min_area=10, max_area=2000)`).
- Expected magnitudes: none of these papers report per-feature correlations for skew, x-height or layout. Their value has to be established on our own out-of-fold residuals. The cheap test: compute each feature, then measure its Spearman correlation with the NN's OOF residual (y − ŷ) within GroupKFold. Only features with |ρ| > about 0.1 on residuals are worth fusing.

### Gaps
- No retrieved paper reports correlations for x-height, skew magnitude or layout complexity with CER on phone photos.
- Peng/Ye/Xu/Kang/Li numeric comparisons on DIQA beyond CORNIA and CG-DIQA were not obtained (the PDFs were not text-extractable here).
- The Clausner et al. DAS 2016 quality-prediction-for-digitisation paper could not be fetched (TLS certificate error).

---

## Q4. Does rectify-then-predict help? Evidence on geometric/illumination normalisation

### Takeaway
Strong evidence that geometric distortion is a first-order CER driver: dewarping roughly halves Tesseract CER on DocUNet. I found no direct study showing that rectifying before a quality-prediction CNN improves OCR-accuracy prediction. The closest support is that character-focused preprocessing (CG-DIQA) beats whole-image features. For our task, rectification should be an extra view, with the correction magnitude as a feature, not a replacement for the raw input.

### Cited Findings
- **DewarpNet** reduces CER by about 42% relative on the DocUNet OCR subset: DocUNet 0.4656 → DewarpNet (ref) 0.2692, with PyTesseract on 25 images. — [DewarpNet ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Das_DewarpNet_Single-Image_Document_Unwarping_With_Stacked_3D_and_2D_Regression_ICCV_2019_paper.pdf)
- **DocTr** reports CER 0.2002 on DocUNet, about 15 points absolute better than DewarpNet. Its illumination module gives 0.2022. — [DocTr arXiv 2110.12942](https://arxiv.org/pdf/2110.12942)
- **Independent re-evaluation** with Tesseract 5.3.0: distorted DocUNet images 0.3966 CER, DewarpNet 0.2100, DocTr 0.1744. — [DocReal WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Yu_DocReal_Robust_Document_Dewarping_of_Real-Life_Images_via_Attention-Enhanced_Control_WACV_2024_paper.pdf)
- The DocUNet OCR subset is usually 25 text-rich images, and CER comparisons are only valid within one paper's setup. — [Axis-Aligned Document Dewarping](https://arxiv.org/html/2507.15000)
- Tesseract: heavy skew significantly degrades line segmentation; uneven background breaks the default Otsu. — [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- CG-DIQA's preprocessing (MSER character patches) is what lets plain gradient features beat CORNIA. — [CG-DIQA](https://arxiv.org/abs/1807.04047)

### Inferences
- Since warp, skew and shadow cause CER, removing them from the network input would hide target-relevant signal. Recommended designs:
  1. **Two-view input, same backbone, late fusion.**
     - View A: the raw letterboxed photo (current).
     - View B: the page-quad-cropped, perspective-rectified, deskewed (but not orientation-corrected) and illumination-flattened page, resized so the page fills the 644–868 px frame.
     - Run both through the shared DINOv2 and concatenate the CLS tokens and mean patch tokens. Add an MLP over the scalar "correction magnitudes" (rotation angle, perspective ratio, bg non-uniformity, x-height).
     - View B increases effective pixels per character whenever the page fills only part of the photo. It also normalises layout appearance, so table vs prose recognition becomes easier. View A keeps the cues of the failure itself.
  2. **Binarised view as an image, not a channel.** Our previous failure, where sharpness maps were concatenated as channels and the stem treated them as colour, is avoided by rendering the Otsu-binarised raw photo (a simulation of the OCR front end) as a 3-channel grey image. Pass it through the backbone as a separate view, or a separate light branch, and fuse late. Where Otsu blacks out shadows or loses text, the binarised view shows the OCR's own failure.
  3. **Alignment-free TTA.** Average predictions over the raw view and the rectified view; or train with view-dropout so the head works with either.
- Ablate rectification-only first (view B alone vs view A alone) under GroupKFold by page. If view B alone is better on blurred, dark or low-resolution photos (currently over-predicted), that is evidence that resolution per character was the bottleneck.

### Gaps
- No paper found evaluating "rectify first, then predict OCR quality" against raw input for a quality regressor.
- No classical-dewarp (page_dewarp) CER numbers were found; Zucker reports only visual results.

---

## Q5. Our worst cases: classical estimates of table-ness, ruling-line density and in-plane rotation

### Takeaway
Both worst-case drivers are cheaply measurable without OCR:
- Rotation: a projection-profile or gradient-orientation search on a CC text mask gives the text-line angle, its quadrant and a confidence. Ascender/descender asymmetry resolves 180°.
- Tables: morphological opening with long kernels gives ruling-line lengths, intersections and cell counts. Gutter counting on smeared line blobs gives column count, including borderless tables.

These should be given to the network as explicit side inputs, because the network at 644–868 px currently confuses "clean table/rotated page" with "clean, hence high usability".

### Cited Findings
- Skew harms line segmentation. Tesseract's default fully automatic PSM 3 performs layout analysis, while PSM 4/6/11 assume simpler layouts. Layout assumptions therefore drive reading order. — [Tesseract ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- `minAreaRect` / median-line-angle deskew recipes. — [PyImageSearch](https://pyimagesearch.com/2017/02/20/text-skew-correction-opencv-python/), [Dynamsoft](https://www.dynamsoft.com/codepool/deskew-scanned-document.html)
- Orientation by ascender/descender line models and projection profiles. — [DFKI IJDAR 2010](https://www.dfki.de/fileadmin/user_upload/import/4943_Joost-Orientation-Skew-Detection-IJDAR10.pdf)
- page_dewarp falls back to horizontal rules when text is scarce (added for tables), and filters text blobs by aspect and thickness. — [Zucker](https://mzucker.github.io/2016/08/15/page-dewarping.html)
- Skew angle ranked among the top SHAP features for OCR-accuracy prediction even on SmartDoc-QA. — [Frontiers 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)

### Inferences: recommended feature block (about 25 scalars) and how to use it

Rotation features:

| Feature | Definition |
|---|---|
| `theta` | dominant text-line angle in the image frame, [−90, 90) |
| `skew` | theta folded to [−45, 45] |
| `is_vertical` | abs(theta) > 45 |
| `rot_conf` | peak/orthogonal projection-variance ratio |
| `flip_score` | ascender − descender mass |
| `local_angle_iqr` | spread of per-line angles |
| `photo_landscape` | photo aspect |
| `page_landscape` | page-quad aspect |

- Encode the angle as sin(2θ), cos(2θ) or sin(4θ), cos(4θ) to avoid wrap-around.
- Also add a flag for |skew| > about 5°. Tesseract-like engines often tolerate small skew but break line finding at larger skew; learn the threshold rather than assume it.

Table and layout features:

| Feature | Definition |
|---|---|
| `hline_len` | total H-line length / W |
| `vline_len` | total V-line length / H |
| `n_intersections` | H×V intersection count |
| `n_cells` | closed-cell count |
| `frac_text_in_cells` | fraction of text CCs inside cells |
| `n_columns_gutter` | white gutters wider than 2·h_x |
| `line_len_cv` | coefficient of variation of line lengths |
| `left_edge_clusters` | distinct left-edge clusters of line starts |
| `colour_fill_frac` | coloured cell-fill fraction |
| `text_density` | text-CC area fraction |
| `n_text_lines` | line count |

Scale and front-end features:

| Feature | Definition |
|---|---|
| `xheight_px` | x-height at native resolution |
| `stroke_w` | median stroke width |
| `line_pitch` | line pitch |
| `otsu_eta` | Otsu separability |
| `otsu_black_frac` | fraction of page blacked out by Otsu |
| `cc_vanish_frac` | text CCs lost or merged under Otsu |
| `broken_frac` | broken-character fraction |
| `merged_frac` | merged-character fraction |
| `speckle_frac` | speckle fraction |
| `bg_cv` | background coefficient of variation |
| `shadow_frac` | shadow fraction |
| `contrast_p10` | 10th percentile of local ink contrast |

Fusion (avoid the earlier failure mode of stacking LightGBM on the NN):
- (a) Standardise the features (fit on train folds only).
- (b) Feed them into the NN head, concatenated with the backbone embedding through a small MLP (64-d, dropout 0.2–0.3), trained end-to-end. The network can then learn interactions such as "clean-looking + table + vertical ⇒ low usability".
- (c) Alternatively, use them as a gating or multiplicative correction: ŷ = ŷ_NN · σ(MLP(f)), initialised at 1.
- (d) Validate only under GroupKFold by page (60 groups). Keep the feature MLP small; 1,841 images of 60 pages make page-level overfitting easy. For example, `n_cells` identifies a page and can therefore memorise its label.
- (e) Mitigation for that leakage: add feature noise or dropout, or use only "photographic" features (rotation, x-height, shadow, Otsu failure) when page identity is a risk. Page-intrinsic features (table-ness) carry layout information the NN can already see. Their value is mainly that they are rotation-invariant and resolution-invariant, so test them separately.

Test-shift relevance: the test set has more rotation and landscape photos, tears, stains, scribbles, crumpling, shadows and coloured tables. Classical rotation, shadow and colour measures are deterministic and transfer to the test set without depending on the limited training examples of those conditions. This is an advantage over purely learned cues, which see few such examples in training.

Augmentation link: since rotation drives CER, check whether rotation augmentation in training is label-preserving. It is not, if OCR on a rotated photo fails. Augmenting by rotation while keeping the label teaches the wrong invariance. Either drop rotation augmentation, or supply `theta` as an input so the head can condition on it.

### Gaps
- No published classical table-detection or rotation features evaluated as CER predictors were found. Their value must be measured on our OOF residuals.
- The rotation threshold at which a Tesseract-like engine's line finding breaks was not sourced. Tesseract only says "heavy skew".
