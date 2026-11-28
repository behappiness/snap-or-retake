# Training, validation and ensembling tricks for small-data image regression under domain shift

Scope: tricks for predicting a bounded, skewed regression target (usability = 1 - CER, RMSE metric) from one phone photo, with 1841 training images (60 pages, 40 phones) and test data drawn from new layouts, phones and rooms. Evidence strength is labelled **[strong]** (peer-reviewed, controlled ablation), **[moderate]** (a reported gain on one or a few benchmarks, or consistent across top Kaggle write-ups), or **[folklore]** (practitioner lore with no controlled number).

Note on sourcing: I verified Kaggle write-up details through a secondary summary (zenn.dev), because Kaggle discussion pages render empty to automated fetch. I verified paper claims through arXiv, NeurIPS or ICML abstracts and summaries. Where a number comes from my prior knowledge of a well-known paper and was not re-read in this session, it says "(abstract-level, not re-verified this session)".

---

## 1. What did Kaggle solutions for small-data image regression under shift actually do (regression heads, losses)?

### Takeaway
The closest analogue, PetFinder Pawpularity (2021: about 10k photos, a noisy subjective target, RMSE), was won with **frozen pretrained features (several backbones plus CLIP) feeding an SVR head, with features chosen by hill-climbing on OOF RMSE**. Other top teams fine-tuned BEiT or Swin models with **BCE on the target rescaled to [0,1]**, light label smoothing, an auxiliary class target, and diverse ensembles. Under small data and a noisy target, a cheap head on strong frozen features is competitive with full fine-tuning and much less prone to overfitting. That is directly relevant here.

### Cited Findings
- **Pawpularity 1st place:** pretrained models were used as feature extractors without retraining. Features from several models, plus CLIP-derived features, were concatenated and fed to an **SVR**. Hill climbing selected the feature sets that minimised RMSE. — [zenn.dev summary of top solutions](https://zenn.dev/kohecchi/articles/efc6d291dec289), original threads [kaggle 300938](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/300938) and [kaggle 301686](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/301686) **[moderate]**
- **Pawpularity 3rd place:** BEiT was the best single model. Images were used at 224, 384 and 512. Augmentations were ColorJitter, RandomAffine, RandomCrop and HFlip, plus **label smoothing of 0.025** on the [0,1]-scaled target. — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289), [kaggle 301044](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/301044)
- **Pawpularity 6th place (Chris Deotte):** he screened every timm transformer family, and BEiT was best. **Square or centre-crop preprocessing gave a large improvement to both CV and LB.** The 224 models used only crop and flips; the 512 models used heavier colour and geometry augmentation. He added an **auxiliary dog/cat target**. His diversity levers were backbone, input size, CNN vs transformer, pretraining data, and loss type (regression vs BCE vs multiclass buckets, MAE vs MSE). — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289), [kaggle 301015](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/301015)
- **Pawpularity 9th place:** MixOut regularisation, **DLDL (Deep Label Distribution Learning)** to exploit the ordinal target, and the Ranger21 optimiser. — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289), [kaggle 300947](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/300947)
- **Hill-climbing / forward selection of OOF predictions** is the standard way to build the ensemble. The public notebook is [cdeotte "forward-selection OOF ensemble"](https://www.kaggle.com/cdeotte/forward-selection-oof-ensemble-0-942-private), referenced in [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289). **[moderate]**
- **BCE on target/100:** the PETS-SWINF paper (Swin plus metadata, Pawpularity) reports that BCE trained better than an RMSE loss on labels rescaled to [0,1], with RMSE kept as the validation metric. The exact delta was not extractable from the text I found. — [arXiv 2201.06061](https://arxiv.org/pdf/2201.06061) **[moderate]**
- The BCE-on-scaled-target recipe has spread to other regression competitions. For example, a Zindi CGIAR participant trained ConvNeXt V2 with BCE on extent/100, "adapted from the Pawpularity setup". — [Zindi discussion](https://zindi.africa/competitions/cgiar-eyes-on-the-ground-challenge/discussions/19274) **[folklore]**
- **CommonLit Readability (text regression, RMSE, small data, 1st place):** pseudo-labelled external data, then ensembled with a ridge model on top. — [1st place repo README](https://github.com/mathislucka/kaggle_clrp_1st_place_solution/blob/main/README.md). A competitor write-up reports LB changes after pseudo-labelling of Electra-large 0.468 to 0.481 and RoBERTa-large 0.465 to 0.468. Because RMSE is lower-is-better, as reported these are *worse*; either the numbers are mislabelled or pseudo-labelling hurt this competitor. Treat as ambiguous. — [blog summary](https://sblaizerwize.github.io/My-Professional-Portfolio/natural-language-processing/a-journey-through-text-data-competitions)
- **Document-image quality is a direct analogue in the literature.** Kang et al. (ICIP 2014) predict OCR accuracy with a CNN on patches: blank patches are discarded with Otsu binarisation and patch scores are averaged into a document score. **SmartDoc-QA** is the public smartphone-document benchmark labelled by OCR accuracy. — [Kang et al. via U. Buffalo](https://researchconnect.buffalo.edu/en/publications/a-deep-learning-approach-to-document-image-quality-assessment/), [SmartDoc-QA (HAL)](https://hal.archives-ouvertes.fr/hal-01319900), [DocIQ benchmark arXiv 2509.17012](https://arxiv.org/pdf/2509.17012) (uses a cleaned SmartDoc-QA of 2,130 images; Q-Doc has 4,260 images over 30 documents)

### Inferences
- Pawpularity is the best template: a noisy subjective target, RMSE, and big gains from stronger pretrained features rather than clever heads. The "frozen features + SVR/ridge, hill-climb the feature set" recipe is cheap and robust here. With only 60 distinct pages, full fine-tuning risks memorising the page or layout.
- Patch-based scoring (Kang et al.) is a useful inductive bias for OCR quality: CER depends on local legibility, so tiling the high-resolution photo and pooling patch features avoids the downscaling that destroys fine blur cues. This is also a natural "multi-resolution" ensemble axis.
- Chris Deotte's finding that crop preprocessing changed CV and LB a lot suggests that **input geometry and resolution choices may matter more than loss tricks**. For OCR, resolution almost certainly matters, because blur and low resolution are the defects.
- SmartDoc-QA is a possible source of synthetic or extra pretraining data. Check that the competition rules allow external labelled data: the brief allows pretrained weights and synthetic data, but labelled external data is not explicitly allowed.

### Gaps
- I could not fetch the Kaggle threads directly, so there are no per-trick CV/LB deltas for Pawpularity (for example how much SVR beat a fine-tuned head, or BCE vs MSE).
- I found no RSNA Bone Age, UW-Madison or HuBMAP write-up content in this session; those are mostly segmentation or detection and probably low value for regression-head tricks.
- I found no Kaggle or Zindi competition on document-photo quality or OCR-usability prediction itself.

---

## 2. Which loss and target choices suit a bounded, skewed [0,1] target?

### Takeaway
For a [0,1] target with mass near 1 and a tail toward 0, the practical default is a **sigmoid output trained with BCE-with-logits on the soft target** (Pawpularity-proven) or MSE on a sigmoid output; both keep predictions in range. Imbalanced-regression methods (LDS/FDS, RankSim) give consistent but modest gains, mostly in the rare-label region. That region matters here because the test labels are more spread out. Correlation or rank losses (PLCC, Norm-in-Norm) speed convergence and improve correlation, but RMSE also needs correct scale, so use them only as an auxiliary term next to MSE or BCE.

### Cited Findings
- **BCE on the [0,1] target outperformed an RMSE loss** for a Swin regressor on Pawpularity. — [arXiv 2201.06061](https://arxiv.org/pdf/2201.06061) **[moderate]**
- **LDS / FDS (Yang et al., ICML 2021):** LDS convolves the empirical label density with a kernel to get an "effective" density for reweighting. FDS smooths feature statistics across neighbouring target bins. The slides report that LDS/FDS "boosts results consistently" on IMDB-WIKI-DIR. On NYUD2-DIR either method alone improves overall results, LDS mostly helps the few-shot region, and combining them reduces overfitting to many-shot regions. Code is at [YyzHarry/imbalanced-regression](https://github.com/YyzHarry/imbalanced-regression). — [arXiv 2102.09554](https://arxiv.org/abs/2102.09554v2), [ICML slides](https://ICML.cc/media/icml-2021/Slides/9493.pdf) **[strong, but gains concentrated in rare-label bins]**
- **RankSim (ICML 2022)** regularises the feature space so that the neighbour ordering in feature space matches the ordering in label space. It is complementary to reweighting, two-stage training and LDS/FDS, and was SOTA on IMDB-WIKI-DIR, AgeDB-DIR and STS-B-DIR, with gains in zero-shot label regions. — [arXiv 2205.15236](https://arxiv.org/abs/2205.15236), [PMLR](https://proceedings.mlr.press/v162/gong22a.html), [code](https://github.com/BorealisAI/ranksim-imbalanced-regression) **[strong]**
- **Norm-in-Norm loss (IQA):** it normalises predictions and labels, then takes the norm of their difference. With p = q = 2 it equals the PLCC-induced loss (1 - rho)/2. On in-the-wild IQA it converged about 10x faster than MAE or MSE and gave better final performance. — [arXiv 2008.03889](https://arxiv.org/abs/2008.03889) **[strong for IQA correlation metrics]**
- **Hybrid IQA losses** (MSE + PLCC + pairwise rank, for example weights of 0.5 each with a softplus pairwise rank term) are common because "MSE alone optimizes absolute accuracy rather than rank consistency". — [arXiv 2606.02002](https://arxiv.org/pdf/2606.02002), [ASNA arXiv 2105.02531](https://arxiv.org/pdf/2105.02531) **[moderate]**
- **Ordinal / label-distribution approaches:** the Pawpularity 9th place used DLDL. Chris Deotte's 6th place used "multiclass buckets" as one loss variant for ensemble diversity. — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289) **[folklore/moderate]**
- **Label smoothing of 0.025** on the soft target (Pawpularity 3rd). — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289) **[folklore]**

### Inferences
- **BCE vs MSE here:** the BCE gradient with respect to the logit is (sigmoid(z) - y), so it does not vanish near 0 or 1 the way MSE-through-sigmoid does (whose gradient has a sigmoid'(z) factor). That likely helps fit the many near-1 targets and the tail. It is cheap to test as a single change.
- **Predicting logit(usability) or log(CER) with MSE** changes what is optimised: it up-weights errors near the boundaries, which RMSE in raw space does not reward. This probably hurts raw RMSE unless the predictions are calibrated back afterwards. Prefer losses in the metric's own space (MSE or BCE on raw usability).
- **Domain shift and spread-out test labels:** MSE-trained models shrink toward the training mean (0.748). If test labels are more spread out, shrinkage costs more on test than in CV. LDS reweighting, or a mild post-hoc linear "stretch" of predictions, partly counters this. **Calibration fitted on OOF only removes OOF shrinkage; it cannot know the test spread.** Fit isotonic or linear calibration on OOF, then shrink it halfway back to identity, or skip it if it barely helps OOF. Isotonic regression on 1841 points with group shift risks overfitting step artefacts; a 2-parameter linear fit (a + b*pred, clipped) is safer.
- A **PLCC or rank auxiliary term** is useful mostly because it fights "predict the mean" collapse, which is common with small, noisy, skewed targets. Its weight must stay small, because RMSE needs absolute scale.

### Gaps
- I found no study that directly compares BCE-with-logits vs MSE on a [0,1] regression target with numbers.
- I found no evidence on LDS/FDS when the *test* label distribution differs from train (label shift), which is the setting here.
- Exact LDS/FDS table numbers were not extracted; see the paper's tables.

---

## 3. Which fine-tuning recipes help (LLRD, warmup, EMA/SWA, SAM, drop path, mixup, epochs)?

### Takeaway
Under distribution shift, the best-supported levers are those that **preserve pretrained features and find flat minima**: linear-probe-then-fine-tune (LP-FT), weight averaging (SWA, SWAD, EMA, WiSE-FT interpolation toward the pretrained weights), and SAM. Plain mixup and CutMix did *not* help out-of-domain generalisation in DomainBed. C-Mixup, which mixes only label-similar pairs, is the regression-appropriate variant. With grouped CV, **fix the epoch count in advance** (or average a window of checkpoints) rather than early-stopping per fold.

### Cited Findings
- **LP-FT (Kumar et al., ICLR 2022):** across 10 distribution-shift datasets, full fine-tuning gave about 2% higher ID accuracy but **about 7% lower OOD accuracy** than linear probing, because a randomly initialised head distorts the pretrained features. LP-FT (train the head first, then fine-tune everything) changes features 10-100x less and beats both on ID and OOD. Fine-tuning can win OOD when pretrained features are weak. — [arXiv 2202.10054](https://arxiv.org/abs/2202.10054), [ICLR slides](https://iclr.cc/media/iclr-2022/Slides/5945.pdf) **[strong]**
- **WiSE-FT (Wortsman et al.):** linearly interpolating zero-shot and fine-tuned weights, theta = (1 - alpha) * theta_zs + alpha * theta_ft, gives **+2 to +10 pp OOD** on five ImageNet shifts while adding about +1 pp ID, and +2 to +15 pp on six further shifts, with no extra inference cost. — [arXiv 2109.01903](https://arxiv.org/abs/2109.01903v2) **[strong; shown for CLIP-type zero-shot models]**
- **Model soups:** averaging the weights of several fine-tuned models from the same initialisation improves accuracy and robustness at no inference cost. — [arXiv 2203.05482](https://arxiv.org/pdf/2203.05482) (abstract-level, not re-verified this session) **[strong]**
- **SWAD (NeurIPS 2021):** dense, per-iteration weight averaging over a validation-chosen window. It found flatter minima than SWA and was SOTA on 5 DomainBed benchmarks (PACS, VLCS, OfficeHome, TerraIncognita, DomainNet), about +1.6 pp average over prior methods. **In that paper, mixup and CutMix were not effective out-of-domain, while SWA and SAM helped both in- and out-of-domain.** — [arXiv 2102.08604](https://arxiv.org/pdf/2102.08604), [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/bcb41ccdc4363c6848a1d760f26c28a0-Abstract.html), [code](https://github.com/khanrc/swad) **[strong]**
- **SAM (Foret et al., 2020)** minimises loss sharpness and improves generalisation across many image benchmarks; see the SWAD comparison above for DG. — [arXiv 2010.01412](https://arxiv.org/abs/2010.01412) (abstract-level, not re-verified this session) **[strong]**
- **SWA (Izmailov et al., 2018):** averaging the weights along an SGD trajectory with a cyclic or constant LR generalises better than the final weights. — [arXiv 1803.05407](https://arxiv.org/abs/1803.05407) (abstract-level, not re-verified this session) **[strong]**
- **C-Mixup (Yao et al., NeurIPS 2022):** it samples mixup partners with probability based on label similarity, using a Gaussian kernel on label distance. Theory and experiments show lower MSE than vanilla mixup or feature-similarity mixup, plus OOD robustness through more domain-invariant representations. Reported improvements were 6.56% ID, 4.76% task generalisation and 5.82% OOD over the best prior method, across 11 datasets. The headline numbers came via a secondary summary; check the tables. — [arXiv 2210.05775](https://arxiv.org/abs/2210.05775), [code](https://github.com/huaxiuyao/C-Mixup) **[strong-moderate]**
- **DomainBed (Gulrajani & Lopez-Paz, 2020):** with careful tuning and fair model selection, plain ERM matches or beats most specialised DG algorithms; no algorithm beat ERM by more than about 1 pp on average. — [arXiv 2007.01434](https://arxiv.org/abs/2007.01434) (abstract-level, not re-verified this session) **[strong]**
- **Discriminative LR / layer-wise LR decay** comes from ULMFiT ([arXiv 1801.06146](https://arxiv.org/abs/1801.06146)) and is standard in BEiT fine-tuning ([arXiv 2106.08254](https://arxiv.org/abs/2106.08254)). For few-sample BERT, re-initialising the top layers, training longer and bias-corrected Adam stabilise fine-tuning ([Zhang et al. arXiv 2006.05987](https://arxiv.org/abs/2006.05987)). (Abstract-level, not re-verified this session.) **[moderate for vision small-data]**
- **Stochastic depth / drop path:** [Huang et al. arXiv 1603.09382](https://arxiv.org/abs/1603.09382). This is a standard regulariser in timm ViT and ConvNeXt recipes. **[moderate]**
- **Pawpularity winners' optimiser and regularisers:** Ranger21 and MixOut (9th place). — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289) **[folklore]**

### Inferences
- **LP-FT is a clean single-change experiment.** Fit a ridge or SVR head on frozen features (this is also the Pawpularity-1st baseline), then initialise the fine-tuning head from it. With 60 pages, the OOD argument applies strongly: the test set has new layouts and phones.
- **EMA of weights** (decay of about 0.999 per step at this data size) is the cheapest flat-minimum proxy, and it removes most checkpoint-selection noise. SWA over the last N epochs is the same idea. Both remove the need for per-fold early stopping, which leaks the validation fold and inflates OOF.
- **Mixup and CutMix risk for quality labels:** a CutMix of a sharp and a blurry page gives an image whose CER is not the area-weighted mean of the two labels, because OCR fails locally and nonlinearly. Vanilla mixup blends blur and glare in ways that do not occur naturally. **Avoid CutMix.** If mixup is used at all, use C-Mixup, which only mixes label-close pairs, so the label error stays small.
- **Augmentation label-safety:** flips, small rotations, and colour or brightness jitter within the natural range are probably label-safe. Blur, downscaling, JPEG compression, strong perspective warps, crops that cut off text, and shadow or glare overlays **change the true CER** and must not be used with the original label. They could be used with a *re-computed* label only if you can re-run OCR, which is not allowed at inference but may be allowed at training time; check the rules.
- **Epochs:** in grouped CV with about 460 validation images per fold, per-fold early stopping selects on noise. Choose a fixed epoch count (or an EMA/SWA window) from the mean OOF curve across folds, then use that same count for every fold and for the full-data model.

### Gaps
- I found no published ablation of LLRD, EMA or SAM specifically for small-data *regression* under group shift. The evidence is from classification DG.
- WiSE-FT was shown for zero-shot (CLIP) models. Interpolating toward an ImageNet-pretrained init with a new regression head is less studied; the head has no "zero-shot" counterpart, so you would interpolate the backbone only.

---

## 4. Do auxiliary and multi-task heads help (human ratings, defect tags, font size)?

### Takeaway
Top Pawpularity teams used auxiliary targets (dog/cat, breed), but no quantified gain is public. The general multi-task evidence is positive but not quantified for this setting. The auxiliary labels here (1-5 ratings and 7 defect tags on about a third of the images, plus font size for all of them) are unusually well aligned with CER causes, so they are a strong candidate. They require masked losses for the missing labels.

### Cited Findings
- **Pawpularity 6th place** used an auxiliary dog/cat classification target, and the summary lists breed prediction as another option. — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289) **[folklore/moderate]**
- **Pawpularity 1st place** used CLIP-derived "metadata" features as inputs to its SVR. This is a way to inject semantic priors without training on them. — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289)
- **IQA practice** routinely uses multi-component losses (MSE + PLCC + rank). — [arXiv 2606.02002](https://arxiv.org/pdf/2606.02002) **[moderate]**

### Inferences
- **Defect tags are near-causal for CER** (blur, low resolution and low light lower OCR accuracy), and **font size_pt** governs how much blur a page tolerates. Predicting font size forces the network to measure text scale, the key interaction term that the backbone otherwise has to infer from 60 pages. That should transfer to new layouts better than memorising page identity.
- **Implementation:** use a shared backbone, a main head (BCE on usability) and auxiliary heads: BCE per defect tag with masking where unlabelled, MSE or ordinal loss on rating/5 with masking, and regression or classification on size_pt for all images. Use small auxiliary weights (0.1-0.3) and tune the weight by OOF, as one change at a time.
- **Risk:** font and family are page-level, so auxiliary heads on them can encourage *page identification* features that do not generalise across group_strict folds. Check OOF. Size_pt is probably the safest auxiliary; family is the riskiest.
- **Alternative use:** auxiliary predictions as stacking features, as in CLIP metadata, or as a "two-stage" model.

### Gaps
- I found no quantitative public evidence (paper or Kaggle) of how much auxiliary heads improve the main regression target with about 2k images. This must be tested empirically.

---

## 5. How should unlabeled test images be used (pseudo-labelling, self-supervised pretraining, DANN, BN re-estimation, TTA rules)?

### Takeaway
The best-supported way to use unlabeled target-domain images is **continued self-supervised or contrastive pretraining on source + target images, then supervised fine-tuning**. It is theoretically and empirically competitive with dedicated UDA methods, and does not need domain-invariant features. Pseudo-labelling (Noisy Student style) helps when the teacher is decent and the pseudo-labels are soft. For regression with a shifted label distribution, it can reinforce shrinkage toward the train mean. Test-time adaptation that updates weights across the test stream (TENT) breaks the "one image in, one prediction out" rule. Per-image methods (single-image augmentation averaging) are fine.

### Cited Findings
- **"Connect, Not Collapse" (Shen et al., ICML 2022):** contrastive pretraining on unlabeled source + target data, followed by fine-tuning on labeled source, is **competitive with strong UDA methods** such as domain-adversarial training. It works *without* learning domain-invariant features, because augmentations "connect" same-class examples across domains. — [arXiv 2204.00570](https://arxiv.org/abs/2204.00570), [PMLR](https://proceedings.mlr.press/v162/shen22d.html) **[strong]**
- **Pseudo-labelling of external data** was part of the CommonLit 1st-place pipeline (text regression, RMSE). — [repo](https://github.com/mathislucka/kaggle_clrp_1st_place_solution/blob/main/README.md). The quantitative evidence from another competitor is ambiguous (see Q1). — [blog](https://sblaizerwize.github.io/My-Professional-Portfolio/natural-language-processing/a-journey-through-text-data-competitions) **[moderate]**
- **Noisy Student (Xie et al., 2019):** a teacher pseudo-labels unlabeled images and a larger, noised student (dropout, stochastic depth, RandAugment) is trained on them, iterated. It improved ImageNet accuracy and especially robustness benchmarks (ImageNet-A/C/P). — [arXiv 1911.04252](https://arxiv.org/abs/1911.04252) (abstract-level, not re-verified this session) **[strong for classification]**
- **Mean Teacher:** an EMA teacher provides consistency targets for a student. — [arXiv 1703.01780](https://arxiv.org/abs/1703.01780) (abstract-level, not re-verified) **[strong for SSL classification]**
- **DANN (Ganin & Lempitsky)** uses a gradient-reversal domain classifier. — [arXiv 1409.7495](https://arxiv.org/abs/1409.7495). Connect-not-Collapse argues that domain invariance is not needed. DomainBed shows that many DG and UDA-style methods do not beat tuned ERM. — [arXiv 2007.01434](https://arxiv.org/abs/2007.01434) **[moderate: DANN gains are fragile]**
- **TENT** adapts BN affine parameters by entropy minimisation over the test stream. — [arXiv 2006.10726](https://arxiv.org/abs/2006.10726). **AdaBN** re-estimates BN statistics on target data. — [arXiv 1603.04779](https://arxiv.org/abs/1603.04779). **MEMO** adapts on a *single* test point by minimising marginal entropy over its augmentations. — [arXiv 2110.09506](https://arxiv.org/abs/2110.09506). (All abstract-level, not re-verified.)

### Inferences
- **Rules check:**
  - TENT updates on the stream, so it uses cross-test-image information: **disallowed**.
  - AdaBN or BN re-estimation done *at training time* on test images, then frozen, is **allowed**: unlabeled test images may be used at training time and inference stays per-image. It only applies to BN backbones (ResNet, EfficientNet), not LayerNorm ones (ViT, ConvNeXt, Swin).
  - MEMO-style per-image adaptation is allowed in principle, but it is designed for classification entropy and adds latency. Low priority.
- **Highest-value use of the 1628 test photos:** continued SSL pretraining (DINO-style or SimCLR-style, or MAE for ViTs) on train + test photos for a short schedule before fine-tuning. Augmentations must not destroy the quality signal the SSL objective should keep. Avoid blur and heavy colour augmentation in the SSL views, otherwise the features become *invariant* to blur, the opposite of what's needed. Crops, flips and mild colour changes are fine.
- **Pseudo-labelling for regression:** use soft teacher predictions from a fold ensemble on the test images, add them with lower weight (for example 0.3-0.5), and **never validate on folds whose teacher saw the same images as labeled data**. The test images are new, so there is no OOF leakage, but the teacher must be the OOF ensemble. Risk: the pseudo-labels inherit the teacher's shrinkage toward 0.748, which fights the "test labels more spread out" fact. Possibly stretch the pseudo-labels, or keep only confident or extreme ones. OOF cannot measure pseudo-label benefit on test-domain images directly. OOF can only show that it does not hurt, so this is a "trust the prior" change.
- **DANN** is low priority given its fragility and the DomainBed evidence.

### Gaps
- I found no published result on pseudo-labelling *regression* targets under label-distribution shift.
- I found no evidence specific to SSL continued pretraining on about 1.6k target images, which is a very small SSL corpus. The gains may be small; a short schedule (a few epochs) with a low LR is the safe version.

---

## 6. Which ensembling and TTA methods are label-safe, and how should final submissions be chosen?

### Takeaway
Ensembles across seeds, folds, backbones and resolutions are the most reliable RMSE gain in Kaggle regression. Combine them with **OOF hill-climbing or non-negative ridge**, not the public LB. TTA should be limited to transforms that provably do not change the label (horizontal flip, maybe a tiny scale jitter). Pick final submissions by CV, and use the public LB (about 1/3 of test) only as a sanity check.

### Cited Findings
- **Hill climbing / forward selection on OOF** was used in Pawpularity, both by the 1st place for feature selection and in Deotte's public notebook. — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289), [cdeotte notebook](https://www.kaggle.com/cdeotte/forward-selection-oof-ensemble-0-942-private) **[moderate]**
- **Ridge stacking** of model outputs was used by the CommonLit 1st place. — [repo](https://github.com/mathislucka/kaggle_clrp_1st_place_solution/blob/main/README.md) **[moderate]**
- **Ensemble diversity levers** (backbone, input size, CNN vs transformer, pretraining dataset, loss type BCE vs MSE vs buckets): Pawpularity 6th. — [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289) **[moderate]**
- **Weight-space ensembling** (soups, WiSE-FT) gives ensemble-like robustness at the cost of a single model. — [arXiv 2109.01903](https://arxiv.org/abs/2109.01903v2), [arXiv 2203.05482](https://arxiv.org/pdf/2203.05482) **[strong]**
- **Shake-up lore:** a sound CV scheme is "the great discriminator", and with sound CV the public LB is "useless" or just an extra fold. There is disagreement about how much adaptive overfitting to the public LB actually occurs, and shake-ups are largest when competitors are tightly packed. — [Kaggle Book summary](https://alibakh62.github.io/pages/content/book_summary/the_kaggle_book/designing_good_validation.html), [Kaggle shake-up handbook](https://medium.com/global-maksimum-data-information-technologies/kaggle-handbook-tips-tricks-to-survive-a-kaggle-shake-up-23675beed05e), [Dauphine lecture](https://www.lamsade.dauphine.fr/~ebenhamou/Becoming_a_Kaggle_Master/static/slides/lec-3.pdf) **[folklore, conflicting]**

### Inferences
- **TTA:**
  - Horizontal and vertical flips and 90-degree rotations are label-safe for a CNN *feature* model only if training also saw them. Mirrored text is still equally (il)legible to a vision model, but OCR CER is computed on the real photo, and flips do not change blur or glare. Horizontal flip is safe. Vertical flip and 180-degree rotation are safe if the model was trained with them.
  - **Rescaling is NOT label-safe in principle**, because downscaling lowers effective resolution, which is exactly the low_resolution defect. Small multi-scale TTA *upward* or at native resolution is fine; multi-resolution belongs in the ensemble, not the TTA.
  - Colour jitter TTA adds noise for little gain.
- **Final selection with 5 submissions/day and an unreliable public LB:** choose (a) the best-OOF ensemble and (b) a "robust" variant: fewer members, stronger regularisation, no aggressive calibration stretch. Use the LB only to catch bugs, such as an LB far worse than the 0.275 constant baseline.
- **Constrain stacking weights** to be non-negative and sum to about 1. With 4 folds and correlated members, unconstrained ridge overfits OOF.
- **Weight averaging across folds** is not possible across different training sets, but EMA within a run plus seed ensembling is.

### Gaps
- I found no quantitative study of how much TTA helps quality regression specifically.
- No public shake-up data exists for course competitions with about 1/3 public split.

---

## 7. How noisy is grouped CV, and how big an OOF delta is meaningful?

### Takeaway
Variance from data splits, seeds and hyperparameters is large enough to flip conclusions in ML benchmarks. With 4 grouped folds over only 60 pages, a single-seed OOF delta of a few thousandths of RMSE is probably within noise. **Use repeated grouped CV (2-3 seeds or fold assignments) and a paired comparison on the same OOF rows** before claiming an improvement.

### Cited Findings
- **Bouthillier et al. (MLSys 2021):** data sampling, weight initialisation and hyperparameter choice each markedly affect benchmark results. Randomising *more* sources of variation in each run approximates the ideal estimator at **about 51x less compute** than fully re-running. They recommend statistical tests that account for these sources when comparing models. — [arXiv 2103.03098](https://arxiv.org/abs/2103.03098), [MLSys](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html) **[strong]**
- **Unreliable LB scores:** a sound CV scheme is the main defence. — [Kaggle Book summary](https://alibakh62.github.io/pages/content/book_summary/the_kaggle_book/designing_good_validation.html) **[folklore]**

### Inferences
- **Practical noise floor:**
  - Run the baseline with 3 seeds (ideally also varying fold assignment within the group_strict constraint) and take the std of OOF RMSE. Treat improvements smaller than about 2x that std as unconfirmed.
  - Also run a **group-level paired bootstrap**: resample the 60 pages, or the group_strict groups, with replacement, recompute RMSE_A - RMSE_B, and report the fraction of resamples where B wins.
  - Because the effective sample size is closer to 60 pages than to 1841 images, the CI will be much wider than an i.i.d. estimate suggests.
- **For the "4 sequential validated improvements" requirement:** each change should be a single diff that lowers OOF RMSE averaged over the same seeds. Keep the fold split fixed across experiments, so the comparison is paired.
- **Checkpoint selection must not use the validation fold.** Use a fixed epoch count or EMA/SWA, otherwise OOF is optimistically biased and the "improvements" are partly selection noise.
- **CV vs test gap:** CV is 0.230 for the constant predictor and test is 0.275 for the same constant. Since a constant predictor's RMSE is just the label std plus the squared mean offset, the difference is mostly *label spread*, not model failure. Absolute CV numbers will not transfer, but *rankings* of methods should transfer better if CV groups mimic the shift.

### Gaps
- I found no published guidance specific to grouped CV with about 6 strict groups. The noise level must be measured empirically on this dataset.

---

## Actionable takeaways for Snap or Retake

Ranked by expected impact relative to effort. Each step is one clean change on top of the previous best, so each can count as a logged validated improvement if OOF RMSE drops. Before step 1, measure the noise floor: run the current baseline with 3 seeds and the fixed group_strict folds, record mean and std of OOF RMSE, and set up a group-level paired bootstrap.

1. **Strong frozen-feature baseline + ridge/SVR head** (Pawpularity 1st-place recipe). *Impact high, effort low.*
   - Extract embeddings from 2-4 strong pretrained backbones (for example ConvNeXt or EVA/BEiT-class, plus CLIP or SigLIP and DINOv2), at native-ish resolution or with tiled patches and mean/max pooling.
   - Fit ridge or SVR on the OOF folds and clip to [0,1].
   - This gives a robust, hard-to-overfit floor and an LP init for step 3.
   - Sources: [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289), [LP-FT](https://arxiv.org/abs/2202.10054).
2. **Resolution / tiling choice.** *Impact high, effort low-med.* OCR quality lives in fine detail (Kang et al. patch CNN; Deotte's preprocessing gains). Compare a downscaled full image against higher-resolution or tiled patch pooling as one change.
3. **Fine-tune with LP-FT + sigmoid/BCE-with-logits on usability + EMA weights + fixed epochs.** *Impact high, effort medium.*
   - If you must split this into one change per step: (3a) BCE vs MSE, (3b) LP init for the head, (3c) EMA (or SWA over the last epochs).
   - Use layer-wise LR decay of about 0.7-0.8 and a short warmup. Do not early-stop per fold.
   - Sources: [arXiv 2201.06061](https://arxiv.org/pdf/2201.06061), [LP-FT](https://arxiv.org/abs/2202.10054), [SWAD](https://arxiv.org/pdf/2102.08604).
4. **Auxiliary heads: size_pt (all images) + masked defect tags + masked rating.** *Impact medium-high, effort medium.* Add one at a time, size_pt first, then defect tags. Auxiliary weights 0.1-0.3. Avoid font-family heads that encourage page identification.
5. **Label-safe augmentation audit.** *Impact medium, effort low.* Keep flips, small rotation and mild colour changes. Remove blur, downscale, JPEG, CutMix and strong crops that change the true CER. One change: delete the label-unsafe augmentations, if present.
6. **Continued self-supervised pretraining on train + test photos** (Connect-not-Collapse). *Impact medium (targets the domain shift directly, though OOF may not show it fully), effort medium-high.* Use a short DINO or SimCLR (or MAE) schedule with quality-preserving augmentations, then repeat the step-3 recipe. Source: [arXiv 2204.00570](https://arxiv.org/abs/2204.00570).
7. **Imbalanced-regression reweighting (LDS) or a small RankSim/PLCC auxiliary term.** *Impact low-medium, effort low.* Targets the tail toward 0 and the test spread. Sources: [LDS/FDS](https://arxiv.org/abs/2102.09554v2), [RankSim](https://arxiv.org/abs/2205.15236), [Norm-in-Norm](https://arxiv.org/abs/2008.03889).
8. **SAM optimizer or SWA instead of EMA.** *Impact low-medium, effort low.* These are flat-minima methods that help in- and out-of-domain in DomainBed. Source: [SWAD paper](https://arxiv.org/pdf/2102.08604).
9. **C-Mixup (label-similar pairs only)**, never CutMix. *Impact low-medium, effort low.* Source: [arXiv 2210.05775](https://arxiv.org/abs/2210.05775).
10. **Pseudo-labels on test from the OOF fold ensemble** (soft, down-weighted, possibly only confident or extreme ones). *Impact uncertain (OOF can only show it does no harm), effort medium.* Do it late. Sources: [Noisy Student](https://arxiv.org/abs/1911.04252), [CommonLit 1st](https://github.com/mathislucka/kaggle_clrp_1st_place_solution/blob/main/README.md).
11. **Ensemble** of seeds, then backbones, then resolutions, then loss variants (BCE/MSE/buckets). Combine with non-negative OOF hill-climbing or ridge. *Impact medium, effort low once models exist.* Sources: [cdeotte notebook](https://www.kaggle.com/cdeotte/forward-selection-oof-ensemble-0-942-private), [zenn.dev](https://zenn.dev/kohecchi/articles/efc6d291dec289).
12. **Post-hoc linear calibration (a + b*pred) fitted on OOF.** *Impact low, risky under shift.* Apply only if it clearly beats the noise floor, and consider shrinking it halfway toward identity. Avoid isotonic regression on 60 effective groups.
13. **TTA: horizontal flip only** (plus any rotations the model was trained on). No down-scaling TTA.

**Rules guardrails:**
- No TENT or stream adaptation at inference.
- AdaBN-style BN re-estimation on test images is allowed only at training time and then frozen.
- Unlabeled test images are allowed only for SSL, pseudo-labels or DA at training time.
- Check whether external labelled datasets such as SmartDoc-QA count as "synthetic or pretrained": they are probably *not* allowed as labelled training data unless the rules say so.

**Submission strategy:** final pick = best OOF ensemble plus a conservative variant (fewer members, no calibration stretch). Use the public LB only as a bug detector relative to the 0.275 constant baseline.
