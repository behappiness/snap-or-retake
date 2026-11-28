# Document Image Quality Assessment (DIQA) and OCR-accuracy prediction from document photos

Scope note: this covers the DIQA / OCR-accuracy-prediction literature (2012-2026) and what transfers to "Snap or Retake" (predict 1 - CER of an unknown OCR engine from one phone photo; RMSE metric; unseen pages, layouts, phones and rooms at test time). Full-text PDFs were read for the Alaei et al. survey, CG-DIQA, Rusiñol et al. (DAS 2014), Li et al. (ICDAR 2019) and Boubehziz et al. (2025). Several others are summarized from abstracts or HTML pages only, and that is flagged where it matters.

## 1. Main DIQA datasets, label definitions, and SOTA numbers

### Takeaway
Only two OCR-labelled public camera-document benchmarks matter. SOC/"DIQA"/"DocImg-QA" (Kumar, Ye, Doermann 2013) has 175 images of 25 documents, with focal blur only. SmartDoc-QA (Nayef et al. 2015) has 4,260 images of 30 documents, with blur, lighting and perspective. Both are tiny in document count, like Snap or Retake (60 pages). Headline correlations on SOC (PLCC ~0.95-0.97) are inflated by a per-document evaluation protocol. On SmartDoc-QA and on pooled, cross-document evaluation, correlations drop to ~0.7-0.92. Newer datasets (2025) have human MOS labels, not OCR labels.

### Cited Findings
- **SOC / DIQA dataset (Kumar et al. 2013):** 175 camera-captured images of 25 documents (from the UW and Tobacco datasets), 6-8 shots per document with focal blur introduced by hand at capture. The survey lists it as "Not available" any more. — [Alaei et al., ACM CSUR survey](https://dl.acm.org/doi/10.1145/3606692) (PDF via [SCU portal](https://researchportal.scu.edu.au/view/pdfCoverPage?instCode=61SCU_INST&filePid=13116537480002368&download=true))
- SOC labels: ABBYY FineReader, Tesseract and Omnipage were each run on every image. Accuracy in [0,1] was computed with the ISRI OCR evaluation tool, so the labels are character-level accuracy (≈ 1 − CER). The three engines "have huge difference in accuracy", so many papers use the mean of the three. Resolution is 1840×3264. — [CG-DIQA, Li et al. 2018 (arXiv 1807.04047)](https://arxiv.org/abs/1807.04047); [Li et al. 2019 text-line DIQA (arXiv 1906.01907)](https://arxiv.org/abs/1906.01907)
- **SmartDoc-QA (Nayef et al., ICDAR/CBDAR 2015):** smartphone captures of 30 documents (modern documents, old administrative letters, receipts) under varying light, blur types and perspective. Ground truth is transcriptions, OCR outputs and capture parameters. It is free for research use (Zenodo, ~13.7 GB). — [HAL record](https://hal.archives-ouvertes.fr/hal-01319900); [Zenodo](https://zenodo.org/records/5293201)
- SmartDoc-QA labels: FineReader and Tesseract recognition accuracies, with 142 images per document at different resolutions and distortions. — [Li et al. 2019](https://arxiv.org/abs/1906.01907). DocIQ reports both character accuracy (CACC) and word accuracy (WACC) labels. — [DocIQ, arXiv 2509.17012](https://arxiv.org/abs/2509.17012)
- SmartDoc-QA composition: 4,260 images = 660 single-distortion (underexposure, motion blur, defocus, or none) + 3,600 combined distortions. — [Q-Doc, arXiv 2511.11410](https://arxiv.org/abs/2511.11410). **Conflict:** DocIQ and a 2026 Frontiers paper use 2,130 images ("after cleaning"; Frontiers says "30 documents from 71 angles"). — [DocIQ](https://arxiv.org/abs/2509.17012); [Krithika et al., Frontiers in Signal Processing 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)
- Critique of SmartDoc-QA: too few source pages to train or evaluate OCR, and fixed capture conditions (red background, limited set of blurs and lighting). — search summary of [Brno Mobile OCR paper](https://arxiv.org/abs/1907.01307) and others (secondary)
- **Other datasets (survey table):** 52,094 synthesized text lines (Li et al. 2019, machine-generated labels); 204 and 12,960 ID-card images with human opinion scores (2021, 2022); 335 historical images (VDIQA, not accessible). — [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692)
- **Brno Mobile OCR Dataset (2019):** 2,113 pages of scientific papers, 19,728 photos from 23 mobile devices, ~500k annotated text lines. Baseline CNN-RNN-CTC word error rates are 2% (easy), 22% (medium) and 73% (hard). It is OCR-training data rather than DIQA data, but is relevant as a phone-photo text corpus with text-line ground truth. — [arXiv 1907.01307](https://arxiv.org/abs/1907.01307)
- **DIQA-5000 (2025):** 5,000 enhanced document images (500 real captures with shadow, occlusion, blur, creases or moiré × 10 enhancement pipelines). Labels are MOS for overall quality, sharpness and color fidelity, from 15 raters per image. It was used for the **VQualA 2025 DIQA Challenge** (ICCV 2025 workshop): 120 registered participants, 16 teams, 183 submissions. — [DocIQ](https://arxiv.org/abs/2509.17012); [VQualA 2025 DIQA Challenge report](https://openaccess.thecvf.com/content/ICCV2025W/VQualA/html/Huang_VQualA_2025_Document_Image_Quality_Assessment_Challenge_ICCVW_2025_paper.html)
- **SOTA on SOC (survey Table 6, PLCC/SROCC %):**
  - Nayef & Ogier 2015 (metric-based): 88.7 / 82.7
  - Li et al. 2018 TextNet: 96.0 / 92.9
  - CG-DIQA 2018: 90.6 / 85.7
  - Peng et al. 2016 (sparse representation): 93.5 / 92.8
  - Kang et al. 2014 CNN: 95.0 / 89.8
  - **Lu & Dooms 2019 (transfer-learned deep CNN): 96.5 / 93.1 (best)**
  - Rusiñol et al. 2014 (focus measures): 93.8 / 96.4
  - Xu et al. 2016 (HOS): 96.0 / 90.9
  - Peng & Wang 2020 (Siamese ResNet): 95.7 / 93.6
  - Li et al. 2017 (attention RNN): 95.6 / 91.6
  - Li et al. 2019 (text-line framework, trained on synthetic data, tested on all of SOC): 90.89 / 87.23
  - Ye et al. 2013 (CORNIA-like filter learning): 92.6 / 85.4

  The survey's prose also says Lu & Dooms gives the best PLCC/SROCC (it quotes 96.30 / 93.10). — [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692)
- **SOTA on SmartDoc-QA (same table, PLCC/SROCC %):**
  - SEDIQA 2021: 84.63 / 85.82
  - TextNet: 68.4 / 67.3
  - Peng & Wang 2020 (80/10/10 split): 92.7 / 78.8
  - Li et al. 2017 RNN: 81.4 / 86.5
  - Li et al. 2019 (synthetic-trained): 74.33 / 75.72

  The survey notes that protocols differ, so the numbers are not directly comparable. — [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692)
- **Newer SmartDoc-QA numbers:**
  - DocIQ (ResNet-50 at 1600×1600 with a layout mask): CACC PLCC 0.9218 / SRCC 0.9086, WACC 0.9107 / 0.8989. — [DocIQ](https://arxiv.org/abs/2509.17012)
  - Krithika et al. 2026 (12 handcrafted features + XGBoost/RF, 1,598/532 split; the split type is not stated as document-disjoint): Tesseract labels PCC 0.853, SROCC 0.825, **RMSE 0.146**; FineReader labels PCC 0.854, SROCC 0.849, RMSE 0.211. The paper has internal inconsistencies (for example, PCC 0.9239 in the text vs 0.9139 in the table). — [Frontiers 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)
- **Protocol inflation:** most SOC results are *median per-document* LCC/SROCC over 25 documents, so each correlation only ranks the 6-8 blur levels of one page. For Rusiñol's focus measures the median per-document LCC is 0.9378, but **pooled LCC over all 175 images is only 0.6467**. The authors say the per-document protocol "is biased to produce overoptimistic results." — [Rusiñol, Chazalon, Ogier, DAS 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf). CG-DIQA likewise falls from median per-document LCC/SROCC 0.9841/0.9429 to pooled 0.9063/0.8565 (MetricNR pooled 0.8867/0.8207). — [CG-DIQA](https://arxiv.org/abs/1807.04047)

### Inferences
- The per-document protocol removes exactly the hard part of Snap or Retake: cross-page calibration (font size, layout density, page damage) on unseen layouts. Pooled-evaluation numbers (~0.65-0.92 PLCC) are the relevant reference. The literature has very few RMSE numbers. The only one found for a 0-1 OCR-accuracy target is RMSE 0.146 (Tesseract labels) to 0.211 (FineReader labels) on SmartDoc-QA with handcrafted features. That is roughly comparable to the competition's 0.143-0.21 range, but the distributions differ.
- Which OCR engine supplies the label changes the absolute level and spread of accuracy a lot, and therefore RMSE, even when correlations are similar. Because Snap or Retake uses one unknown engine, calibrating to that engine's label distribution, learned from the 1,841 training labels, matters for RMSE.

### Gaps
- The full SmartDoc-QA paper (HAL) was blocked by bot protection, so per-distortion OCR-accuracy statistics and the exact phone count were not verified.
- Lu & Dooms 2019 full text was not accessed. Only the abstract (fine-tuned ImageNet CNN base plus 3 new FC layers, two-stage training) and the survey's numbers are available. — [VUB portal](https://researchportal.vub.be/en/publications/a-deep-transfer-learning-approach-to-document-image-quality-asses-2/)
- No public leaderboard or team methods for the VQualA 2025 DIQA challenge were retrieved. It is MOS-based anyway.
- No 2020-2026 OCR-labelled DIQA dataset larger than SmartDoc-QA was found.

## 2. Which methods did best, and how patch scores are aggregated

### Takeaway
1. **Transfer-learned ImageNet CNNs** (Lu & Dooms 2019) and patch-based CNNs with correlation losses (Peng & Wang 2020) top the SOC tables.
2. **Text-aware pipelines** (detect text lines or characters, score them, pool them) generalize better on harder data.
3. Cheap **gradient-family focus measures** are competitive on blur-only data.

Aggregation is usually the mean of patch scores. Better variants are text-area-weighted pooling, median pooling, and "most pessimistic" (min) fusion of measures.

### Cited Findings
- **Kang et al. 2014 (ICIP):** the image is split into non-overlapping patches; non-informative patches are removed with Otsu binarization; a small CNN (2 conv layers, max-min pooling, ReLU FC layers) scores each patch; **patch scores are averaged** into the document score. A known weakness is that every patch is trained with the whole page's OCR accuracy, which ignores within-document variation. — [ResearchGate entry](https://www.researchgate.net/publication/283825969_A_deep_learning_approach_to_document_image_quality_assessment); [Buffalo record](https://researchconnect.buffalo.edu/en/publications/a-deep-learning-approach-to-document-image-quality-assessment/); [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692)
- **CORNIA / Ye et al. (2012-2013):** unsupervised codebook (soft-assignment encoding plus max pooling over raw patches) followed by regression. FineReader median LCC/SROCC on SOC is 0.9747/0.9286. Rusiñol et al. note it is heavy for mobile use and depends on training-set quality. — [CG-DIQA Table III](https://arxiv.org/abs/1807.04047); [Rusiñol et al. 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)
- **Lu & Dooms 2019 (ICDAR):** two-stage transfer from a CNN pretrained on natural images. The base is fine-tuned, then a 3-layer FC head is trained from scratch. It has the best SOC numbers in the survey (96.5/93.1). — [VUB portal](https://researchportal.vub.be/en/publications/a-deep-transfer-learning-approach-to-document-image-quality-asses-2/); [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692)
- **Peng & Wang 2020 (DAS):** Siamese network with a ResNet feature extractor. **Several patches from the same image are fed together** to learn per-patch quality and relations between patches. It adds **PLCC- and SROCC-based losses** for linearity and monotonicity. — [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692)
- **Li et al. 2017 (ICDAR), attention-based RNN:** CNN+RNN over "glimpse" regions, with reinforcement learning choosing salient glimpse locations; the image score is the **average of the selected patches' scores**. SmartDoc-QA 81.4/86.5. — [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692)
- **Li et al. 2018, TextNet:** encoder-decoder that detects text lines and scores them, pooled by weighted averaging. — [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692)
- **Li et al. 2019 (ICDAR), text-line framework:** three stages.
  1. A text-line detector (CTPN, FASText or TextBoxes; CTPN is best). The page is split into 4×6 tiles before detection to avoid harmful downsampling, which raises SmartDoc-QA LCC from 68.96 to 71.93.
  2. A CNN that predicts each line's quality.
  3. **Area-weighted pooling**, w_j = area_j / Σ area. Median pooling is the alternative.

  Training uses only 52,094 synthetic text lines (Chinese and English) labelled by a piece-wise function of Gaussian blur σ (quality decays fast for σ > 1.5). Results: SOC 91.44/85.67; SmartDoc-QA 71.93/74.64. — [arXiv 1906.01907](https://arxiv.org/abs/1906.01907)
- **CG-DIQA 2018 (ICPR):** training-free. MSER character candidates (aspect ratio 0.25-4) → Sobel gradient magnitude on character patches → **standard deviation of character gradients**, average-pooled. The authors note that weighted pooling may be better but is more nonlinear. Results: SOC median LCC/SROCC (mean of 3 engines) 0.9841/0.9429; pooled 0.9063/0.8565; per-engine median LCC FineReader 0.9523, Tesseract 0.9591, Omnipage 0.9247. — [arXiv 1807.04047](https://arxiv.org/abs/1807.04047)
- **DocIQ 2025:** ResNet-50 (ImageNet) at **1600×1600** input. A "Layout Fusion Downsampler" concatenates the image with a **text/table/figure layout mask** from pretrained DocLayout-YOLO/MinerU, followed by multi-scale feature fusion and per-rater regressors. Results: DIQA-5000 overall PLCC/SRCC 0.9083/0.8832, vs MUSIQ 0.8585/0.8554, TReS 0.8628/0.8080, HyperIQA 0.8437/0.8024; SmartDoc-QA CACC 0.92/0.91. Ablation: removing the layout path costs 0.0115 SRCC, removing feature fusion 0.0323. — [arXiv 2509.17012](https://arxiv.org/abs/2509.17012)
- **DeQA-Doc 2025:** adapts the MLLM-based DeQA-Score to documents. It uses soft labels, relaxes the resolution limits for large document images, and ensembles. Code: [github.com/Junjie-Gao19/DeQA-Doc](https://github.com/Junjie-Gao19/DeQA-Doc); the paper is CC BY 4.0, and the code license was not checked. — [arXiv 2507.12796](https://arxiv.org/abs/2507.12796)
- **Zero-shot MLLMs are weak DIQA scorers (Q-Doc 2025, on SmartDoc-QA):** best SRCC/PLCC 0.4474/0.3713 (DeepSeek-VL2), 0.4603/0.3886 with chain-of-thought. GPT-4o scored only 0.1321/0.0610. — [arXiv 2511.11410](https://arxiv.org/abs/2511.11410)
- **Natural-image NR-IQA features do not track OCR accuracy:** BRISQUE, NIQE, FRIQUEE and PIQA vary little across images whose OCR accuracy varies widely. — [Krithika et al. 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)

### Inferences
- Peng & Wang's multi-patch Siamese idea is close to multiple-instance learning (MIL): a bag of high-resolution patches from one image, trained against one image-level label. This fits our setup (one label per photo, fine blur only visible at native resolution).
- Average pooling is the default, but the target (CER over all characters) is a character-weighted average of local error. A pooling weighted by text amount (Li 2019's area weights) is principled. Rusiñol's combMIN result (section 5) suggests a pessimistic or low-percentile component also helps.
- A high-resolution input (DocIQ at 1600 px) is part of the recent recipe. The competition's 768 px ResNet-18 baseline probably discards fine-blur evidence.

### Gaps
- No published method combining a multi-patch high-resolution CNN with text-weighted MIL pooling, evaluated on pooled cross-document RMSE, was found.
- No 2022-2026 transformer or foundation-model DIQA paper with OCR labels was found beyond DocIQ and DeQA-Doc (MOS-oriented). Numbers for DeQA-Doc were not retrieved (abstract only).

## 3. Localizing text without OCR, and patch weighting (rules caveat)

### Takeaway
Papers use four levels of text localization:
1. Otsu binarization to drop blank patches (Kang 2014).
2. MSER character candidates (CG-DIQA).
3. Learned scene-text detectors such as CTPN, FASText, TextBoxes and DocLayout-YOLO (Li 2019, DocIQ).
4. Learned attention or glimpses (Li 2017).

Weighting is by text-line area, by character-patch pixel count, or learned attention. **Rules caveat:** a pretrained text detector or layout model is not an OCR engine and produces no text or OCR-derived scores. But it is "OCR-adjacent", so treat it as borderline and ask the course staff before using one. MSER, Otsu, edge density and stroke-width maps are plain classical image processing and should be safe.

### Cited Findings
- Kang 2014 filters non-informative patches with Otsu binarization before CNN scoring. — [ResearchGate entry](https://www.researchgate.net/publication/283825969_A_deep_learning_approach_to_document_image_quality_assessment)
- CG-DIQA uses MSER (Matas 2004) with pruning, plus a 0.25-4 aspect-ratio filter to remove broken strokes. **The number of detected character patches itself tracks quality:** 48 patches at 33.6% OCR accuracy, 309 at 70.4%, 1,615 at 93.0%. The authors argue that square patches "do not have visual meaning involving character/text", which adds noise. — [arXiv 1807.04047](https://arxiv.org/abs/1807.04047)
- Li 2019: "any text line detector can be directly borrowed". CTPN > FASText > TextBoxes on SmartDoc-QA (71.9 / 69.0 / 63.6 LCC). The weight is proportional to text-line area because "large text lines are supposed to contribute more". — [arXiv 1906.01907](https://arxiv.org/abs/1906.01907)
- DocIQ feeds a layout mask (text, tables, figures) from pretrained DocLayout-YOLO / MinerU as an extra input channel. — [arXiv 2509.17012](https://arxiv.org/abs/2509.17012)
- Rusiñol 2014 does simple page segmentation: a 31×31 median filter removes text, leaving the white page; then Otsu and the largest connected component give the page box. Metrics are computed inside it. — [DAS 2014 paper](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)
- An industrial patent (Eygs LLP, US 11,763,581 B1, 2023) trains a patch-level CNN whose patch targets come from dictionary-word matches of recognized text. The document score is the average of patch scores, and an optional "noise extractor" identifies text-bearing patches. — [Google Patents](https://patents.google.com/patent/US11763581B1/en). This needs OCR at training time only.

### Inferences
- For Snap or Retake, a rule-safe text-saliency map can be built with classical tools on the full-resolution grayscale image. Options: local adaptive-threshold ink density, MSER/connected-component density with aspect-ratio and size filters, horizontal-projection periodicity (text lines), and stroke-width transform. Use it to (a) sample high-resolution crops from text areas and (b) weight patch predictions.
- A learned text-saliency head is possible without any external detector. Train an MIL attention over patches end-to-end on the image label; attention usually learns "where text is". Alternatively, pseudo-label text versus background from the classical density map.
- CG-DIQA's observation that character-candidate count falls with degradation suggests "number of detectable characters" is itself a feature. It mixes text amount with degradation, so normalize it by page area or by a coarse layout estimate.

### Gaps
- No paper was found that directly compares pooling schemes (mean vs area-weighted vs percentile vs attention) for OCR-accuracy prediction under a pooled cross-document protocol. Li 2019 only shows qualitative examples of weighted vs median pooling.
- Whether the competition rules allow pretrained text detectors is not settled by the literature. This is a question for the organizers.

## 4. How OCR error scales with blur, resolution / x-height, JPEG and contrast

### Takeaway
OCR accuracy is a **threshold (knee) function** of degradation, not a linear one. It is roughly flat while characters are big and sharp enough, then collapses. Character size in *pixels* (cap height or x-height), not DPI, is the governing variable. Community tests put Tesseract 4's optimum near ~30-33 px capital height, with problems below ~15-20 px x-height. Blur and noise hurt far more than contrast.

### Cited Findings
- Tesseract official guidance: it "works best on images which have a DPI of at least 300 dpi". It references a test by Willus Dotkom on the "optimal height of capital letter in pixels" without giving the number. — [Tesseract docs, ImproveQuality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- Willus Dotkom's 2018 Tesseract 4.0.0 test (Google Groups thread): error rate is most strongly correlated with **capital-letter height in pixels**, regardless of DPI or point size, with errors near zero at ~30-33 px cap height. A replication by another user found a broad trough between 20 and 48 px for the letter "T" and needed ~92 px digits for zero errors. — [tesseract-ocr Google Group thread](https://groups.google.com/g/tesseract-ocr/c/Wdh_JJwnw94) (from search snippets; the thread did not render, so treat as secondary); [willus.com k2pdfopt OCR help](https://willus.com/k2pdfopt/help/ocr.shtml) confirms "an optimum letter height, in pixels"
- The Tesseract training wiki advises training for the size, or scaling the image, for text below ~15 px x-height. iDigBio guidance prefers ≥20 px x-height and notes that x-height beats DPI as a measure (16pt at 200 dpi beats 8pt at 300 dpi). A guide suggests 20-30 px x-height so that thin strokes are ~2 px wide. — [iDigBio Technical Issues](https://www.idigbio.org/wiki/index.php/Technical_Issues); [Tesseract wiki (old training page)](https://github.com/tesseract-ocr/tesseract/wiki/Training-Tesseract/09d6e0da20463d876e49ae6cce4bdb2715740e5c) (secondary, via search summary)
- Resolution sweep (Boubehziz, Koudoro-Parfait, Lejeune 2025; Tesseract; French Gallica scans downsampled to 30-100%): at ~30% (≈21 dpi) "CER approaching 100% for about half of the documents". Accuracy improves rapidly between 35% and 60% (≈24-44 dpi) and stabilizes beyond ~55% (≈39 dpi); "below that, performance degradation was exponential". The authors stress that the low-resolution behaviour "cannot be predicted solely by dpi but depends on document condition, typographic complexity, and image contrast". The study also cites earlier findings that Tesseract deteriorates below 200 dpi and that accuracy can dip at 600 dpi. — [UNT Digital Library record](https://digital.library.unt.edu/ark:/67531/metadc2543322/) (full PDF read)
- Synthetic blur labels: Li et al. 2019 model text-line quality as a piece-wise function of Gaussian σ. It stays high for σ < ~1.5 px, then decays fast, with low quality (< 0.3) for large σ. The best scaling configuration was chosen empirically. — [arXiv 1906.01907](https://arxiv.org/abs/1906.01907)
- Visual example from SOC: as focal blur grows, FineReader output on one sentence goes from perfect, to word-level substitutions ("El-conceived"), to garbage ("fcWtiBy < teact > vt to ntaby"). Errors are abrupt per word, not gradual. — [Rusiñol et al. 2014, Fig. 2](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)
- Noise and blur contribute most to accuracy loss, and contrast has relatively little effect (search summary of a related study, primary source not verified). An older NIST report found character error rates from ~1% to 74% as print and image quality degrade. — [NIST: Impact of image quality on machine-print OCR](https://www.nist.gov/publications/impact-image-quality-machine-print-optical-character-recognition)
- On SOC, the three engines differ hugely in absolute accuracy, yet focus-measure correlations are similar for ABBYY (0.9378) and Tesseract (0.9197). — [Rusiñol et al. 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)

### Inferences
- The decisive physical variable is **effective blur relative to stroke width or x-height**: a blur of σ px on 12 px x-height text is far worse than the same σ on 40 px text. A model should see blur and character size jointly. Candidate inputs: native-resolution crops (so the CNN sees the true pixel scale) and explicit scale features (estimated x-height in px, blur-width estimate, and their ratio).
- Because the OCR response is a knee, an output link such as a sigmoid of a latent "legibility margin", or a learned monotone calibration, should fit 1−CER better than linear regression. It also explains why the clipped target piles up near 1 and 0.
- Downsampling the photo to 768 px long side for the CNN changes the apparent x-height by ~2.7× for a 2048 px image. The network then can no longer tell "small but sharp" from "large but blurred" after resampling. That argues for full-resolution tiles.

### Gaps
- No peer-reviewed, quantitative CER-vs-Gaussian-σ curve for a modern engine (Tesseract LSTM, ABBYY, PaddleOCR) on phone photos was found. The same applies to JPEG quality vs CER. This could be measured locally only with an OCR engine offline at *training* time (if the rules permit using OCR for analysis, not prediction).
- The exact Willus plots and thresholds were not readable (the Google Groups content did not render).

## 5. Classical hand-crafted features that predict OCR accuracy

### Takeaway
Gradient-family focus measures (Tenengrad, gradient energy, squared gradient, Gaussian derivative), computed on text or page regions, are the strongest single cheap predictors. Taking the **minimum (most pessimistic)** of several z-normalized measures correlated best. Character-gradient statistics restricted to MSER character patches beat generic patches. A 2026 study again found that Tenengrad-family features matter most.

### Cited Findings
- Rusiñol, Chazalon, Ogier (DAS 2014) tested 24 focus operators from Pertuz et al.:
  - gradient family: Gaussian derivative, gradient energy, thresholded absolute gradient, squared gradient, Tenengrad, Tenengrad variance;
  - Laplacian family: energy, modified, diagonal and variance of Laplacian;
  - wavelet family: sum, variance and ratio of wavelet coefficients;
  - statistical: gray-level variance, local variance, normalized variance, histogram entropy, histogram range;
  - miscellaneous: Brenner, image curvature, Helmli-Scherer mean, steerable filters, spatial frequency, Vollath autocorrelation.

  They tried all >16M subsets × 4 normalizations × 6 fusions. Findings: the **best fusion is combMIN** (z-score: median LCC 0.9378, vs ~0.92 for sum/avg/median); the best subset is {Gaussian derivative, gradient energy, squared gradient, histogram range}; "the focus measures that worked the best were the ones from the gradient family"; 2-4 measures suffice. It runs in 0.61 s in unoptimized Matlab. On SOC: Q (SVD of local gradients) 0.8271/0.9370, DOM 0.8488/0.9524, CORNIA 0.9747/0.9286, proposed 0.9378/0.9643 (median LCC/SROCC). — [DAS 2014 paper](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)
- CG-DIQA: Sobel beat Scharr and Prewitt for character gradients. The score is the std of gradient magnitude over MSER character pixels. Smoothing should be avoided because it destroys blur evidence. Images larger than 1000×1000 were downsampled for speed. — [arXiv 1807.04047](https://arxiv.org/abs/1807.04047)
- Krithika et al. 2026: 10 Pertuz focus measures + 1 sharpness + 1 skew angle → XGBoost/RF. On SmartDoc-QA, best Tesseract-label RMSE 0.146 and PCC 0.853. Ablation: **removing the Tenengrad-family features gave the largest error increase**. — [Frontiers 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)
- Other classical DIQA features surveyed: entropy, gradient, strokes, speckle, connected components, fonts and noise. These are still useful for low-resource settings. MetricNR (Nayef & Ogier 2015) measures noise and character-shape preservation. A 2013 method used edge-gradient and height-width-ratio features of words and characters with SVR to predict word error rate. Local blur via toggle mapping (Chabardès & Marcotegui 2015) gives SROCC 0.892 (Tesseract) on SOC. — [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692); [CG-DIQA Table IV](https://arxiv.org/abs/1807.04047); [Rusiñol et al. 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf)
- The Kumar et al. 2013 sharpness work and Li et al. 2016 discrete-orthogonal-moment blur metrics are used for gradient-based DIQA. — references in [CG-DIQA](https://arxiv.org/abs/1807.04047)

### Inferences
- A cheap, strong, rule-safe feature block for a GBM or stacking model, computed at native resolution on text-masked regions and summarized by percentiles (p10/p50/p90) over tiles rather than a global mean:
  - Tenengrad and Tenengrad variance;
  - gradient energy;
  - variance of Laplacian;
  - std of Sobel magnitude on MSER/CC character pixels;
  - histogram range or contrast;
  - estimated x-height / stroke width in px (from CC heights or row-profile autocorrelation);
  - text-pixel fraction;
  - noise estimate (for example, median absolute deviation of a high-pass residual in flat regions);
  - glare fraction (saturated pixels within the page);
  - page-box coverage, as a cropping proxy.
- combMIN suggests a min-type or low-percentile aggregation over tiles: the worst region of text often dominates OCR failure.

### Gaps
- None of these papers tested features on deliberately damaged paper (creases, stains, faint print) or glare. Their evidence is mostly about blur. No sourced feature-importance results for glare or shadow vs OCR accuracy were found.

## 6. Industry phone-capture quality checks (accept / retake)

### Takeaway
Disclosed industry methods are mostly simple and threshold-based: Laplacian-variance blur, specular-highlight area for glare, corner or edge detection for framing. Some products now use small learned accept/retake classifiers trained on "caused downstream failure" examples. Few vendors disclose models or accuracy.

### Cited Findings
- Adobe patent US 10,630,905: real-time glare analysis on preview frames before capture. It compares contrast in the glare region to adjacent areas, and turns off the light source if glare exceeds a threshold. — [Google Patents](https://patents.google.com/patent/US10630905)
- US 8,582,862 (mobile check deposit): a battery of image-quality tests (including a warped-image test) that reject an image and prompt a retake. — [Google Patents](https://www.google.co.uk/patents/US8582862)
- "Fast Glare Detection in Document Images": a neural network that produces a glare heatmap for mobile captures. — [arXiv 1911.05189](https://arxiv.org/abs/1911.05189)
- The eKYC check table (practitioner page, thresholds illustrative) uses Laplacian variance for blur, a specular-highlight area limit for glare, and corner detection for framing. — [eKYC encyclopedia](https://nivratti.github.io/ekyc-encyclopedia/03-document-verification/document-capture-quality)
- Scanbot / Apryse Document Quality Analyzer: decides "whether a user-provided document image is of sufficient quality to proceed, or whether the user should be prompted to capture a better one". Custom training uses ~100 "good" and ~100 "bad" images, where bad = images that "caused downstream processing failures or required users to retake". The architecture is not disclosed. The docs note that text with poor contrast may be fine for OCR but hard for humans. — [Scanbot docs](https://docs.scanbot.io/ios/document-scanner-sdk/document-quality-analyzer/custom-model-training/)
- Onfido: blur, glare and cut-off edges were the most common causes of failed ID verifications. — [Onfido tech blog](https://medium.com/onfido-tech/helping-people-verify-their-identity-first-time-bc27587907b)
- Motivating use cases in academia: CG-DIQA is from ZhongAn (insurance), aiming to reject low-quality claim photos before information is lost. — [arXiv 1807.04047](https://arxiv.org/abs/1807.04047)

### Inferences
- The industry's dominant failure taxonomy (blur, glare, cut-off) matches the competition's degradations. A detected page-coverage or cut-off feature plus a glare-fraction feature, added to blur features, is a reasonable shortlist of hand features.

### Gaps
- No vendor disclosed quantitative accuracy of its accept/retake models against OCR accuracy.

## 7. Human-perceived quality vs OCR quality

### Takeaway
The two are related but not interchangeable. Human-readable images are often not machine-readable. Contrast or appearance changes that bother humans may not hurt OCR, and the reverse holds too. Models trained on MOS (most 2025 DIQA, DIQA-5000, VQualA) or generic NR-IQA metrics are therefore the wrong target for 1−CER, though they can serve as pretrained initializations.

### Cited Findings
- Image quality metrics designed to correlate with OCR accuracy "do not always correlate with human perception of image quality" (Obafemi-Ajayi et al.). — [Missouri State BearWorks](https://bearworks.missouristate.edu/articles-cnas/3168)
- "A document image which is human readable is often not machine readable." — [Buffalo, "Assessment of image quality to predict readability of documents"](https://researchconnect.buffalo.edu/en/publications/assessment-of-image-quality-to-predict-readability-of-documents/)
- Nayef et al. (DAS): human "quality" and "readability" ratings on camera images differ in distribution but reportedly correlate at 0.99 (search snippet; the HAL page was blocked, so not verified). — [HAL record](https://memsic.ccsd.cnrs.fr/LIRFAI/hal-01879782v1)
- Generic NR-IQA scores (BRISQUE, NIQE, FRIQUEE, PIQA) barely vary while OCR accuracy varies widely on SmartDoc-QA. — [Krithika et al. 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full)
- MLLM quality judgments correlate poorly with SmartDoc-QA quality signals (SRCC ≤ 0.46). — [Q-Doc](https://arxiv.org/abs/2511.11410)
- Scanbot: poor-contrast text may be fine for OCR but hard for humans. — [Scanbot docs](https://docs.scanbot.io/ios/document-scanner-sdk/document-quality-analyzer/custom-model-training/)
- Survey framing: natural-image IQA is linked to human perception, while document IQA is mostly tied to OCR accuracy. The survey splits DIQA into OCR-based and perception-based measures. — [Alaei et al. survey](https://dl.acm.org/doi/10.1145/3606692); [Ye & Doermann brief survey (2013)](https://www.researchgate.net/publication/261126971_Document_Image_Quality_Assessment_A_Brief_Survey)

### Inferences
- Damage that humans notice strongly (stains, creases, shadows on margins) may barely move CER if it avoids text, while fine blur that humans tolerate can wreck CER. This supports text-focused, high-resolution modelling over generic IQA backbones.

### Gaps
- No quantitative study was found that measures where human MOS and OCR CER disagree most (for example, by degradation type) on phone document photos.

## Actionable takeaways for Snap or Retake (ranked by expected impact)

### Takeaway
The biggest wins the literature points to are:
1. Keep native resolution for fine-blur evidence, with text-focused tiles and MIL pooling.
2. Validate with layout-grouped CV, because per-document protocols badly overstate performance.
3. Add cheap, rule-safe text-masked focus and scale features to a stacked model.
4. Calibrate to the knee-shaped, engine-specific 1−CER distribution.

### Cited Findings (basis for the ranking)
- Pooled vs per-document correlation gap (0.65 vs 0.94 LCC) — [Rusiñol et al. 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf). High-resolution (1600 px) input plus layout mask in the recent SOTA — [DocIQ](https://arxiv.org/abs/2509.17012). Tile-before-detect helps — [Li et al. 2019](https://arxiv.org/abs/1906.01907). Gradient-family and min-fusion features are best — [Rusiñol et al. 2014](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/das14-focus-camera-ready-2013-12-19-a_PREPRESS.pdf); [Krithika et al. 2026](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2026.1779355/full). Knee-shaped OCR response to resolution — [Boubehziz et al. 2025](https://digital.library.unt.edu/ark:/67531/metadc2543322/). Multi-patch training with PLCC/SROCC losses — [Peng & Wang 2020 via survey](https://dl.acm.org/doi/10.1145/3606692).

### Inferences (ranked ideas)
1. **Native-resolution text tiles + MIL pooling (highest expected impact).**
   - Sample K (for example, 16-64) crops of 256-512 px at **full resolution** from text-dense regions, using a classical ink, CC or MSER density map. Encode each with a pretrained CNN or ViT (ImageNet ResNet/ConvNeXt/EfficientNet).
   - Pool with gated attention or a learned mix of mean + low percentile (soft-min), and train on the image label (Peng & Wang-style multi-patch bags).
   - Optionally add a downscaled global view (512-768 px) for layout-scale problems: glare, shadow, cropping, perspective.
   - Rationale: fine blur is the top degradation, and its evidence disappears at 768 px. DocIQ's 1600 px input and Li 2019's tile-before-detect both point this way.
2. **Grouped CV by layout (not page, not photo).**
   - Hungarian and English versions share a layout, so group by the 30 layouts. Report pooled RMSE, never per-page correlations.
   - Also consider grouping by phone to mimic unseen phones.
   - The literature shows per-document metrics inflate correlation from ~0.65 to ~0.94.
3. **Hand-crafted text-masked feature block, stacked with CNN outputs.**
   - Features: Tenengrad/gradient energy/variance of Laplacian/Sobel-std on character pixels, as tile percentiles (p10, p50) plus combMIN of z-scored measures; estimated x-height and stroke width in px; the blur-to-x-height ratio; text-pixel fraction and CC count; saturated-pixel (glare) fraction inside the page; page coverage and cut-off (border CCs touching the image edge); low-light/noise residual.
   - Combine with OOF CNN predictions in a GBM (LightGBM/XGBoost).
   - All of this is classical image processing, so no OCR is involved.
4. **Character-count-weighted aggregation.** CER is a character-weighted average. Weight tile predictions by estimated text amount (ink or CC count per tile), as in Li 2019's area weighting. Keep a pessimistic term (low percentile), because OCR collapses abruptly once part of the page passes the knee.
5. **Output calibration for a knee-shaped, clipped target.**
   - Use a bounded output (sigmoid) and/or isotonic or monotone post-calibration on OOF predictions.
   - Consider a combined MSE + PLCC loss (Peng & Wang). With the clipped [0,1] target, the predicted spread matters directly for RMSE.
6. **Scale-aware augmentation and synthetic blur ranking (semi-supervised, uses allowed unlabeled test images).**
   - Following Li 2019's σ-labelled synthetic text lines and RankIQA-style ideas: add extra Gaussian/defocus blur or downsampling to a photo (train or *test* images, no labels needed) and require the predicted quality to decrease (a pairwise margin ranking loss).
   - This teaches monotonic blur and size sensitivity on unseen phones and rooms.
   - Avoid augmentations that change apparent sharpness or scale (heavy resize, blur, JPEG) unless the label is adjusted or a ranking loss is used. Geometric flips and rotations of tiles and color jitter are safer.
7. **Optional text-detector or layout mask channel (DocIQ-style): check the rules first.**
   - A pretrained detector such as DBNet, CTPN or DocLayout-YOLO gives a better text mask than MSER, and Li 2019 found that detector quality matters (63.6-71.9 LCC).
   - It is not an OCR recognizer, but it is borderline under "no OCR engine or OCR-derived features", so get explicit organizer approval. The classical masks in ideas 1 and 3 are the safe default.
8. **Don't bother with:** zero-shot MLLMs (SRCC ≤ 0.46 on SmartDoc-QA), generic NR-IQA scores (BRISQUE/NIQE track OCR poorly), or MOS-trained DIQA models as targets. MOS-pretrained backbones (for example, DIQA-5000 models, DeQA-Doc) might still be an initialization, but there is no evidence they beat ImageNet init for OCR targets.

### Gaps
- None of the literature reports RMSE on cross-document splits with damaged paper, glare or small-font variation at the scale of Snap or Retake. The gains of ideas 1-6 are therefore inferred, not measured, and need local ablation.
