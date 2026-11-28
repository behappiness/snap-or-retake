# Kaggle / small-data image-regression tricks for cutting RMSE (applied to usability = 1 - CER)

Scope note: Kaggle discussion pages render client-side, so WebFetch returned only titles for them. Pawpularity details below come from (a) search-engine extracts of the Kaggle write-ups, (b) a Japanese summary blog (Zenn, kohecchi) of the top solutions, and (c) an NVIDIA blog post. Treat per-component numbers as second-hand unless marked as coming from the write-up extract. Our setup for reference: OOF 0.1046, public LB 0.1286, leaders 0.103 (the CV-to-LB gap of ~0.024 is larger than the gap to the leaders).

## Q1. What moved the score most in winning Pawpularity and related image-regression write-ups

### Takeaway
In Pawpularity (10k images, RMSE, noisy target), the winner's biggest lever was not a better fine-tuned network. It was an RBF-SVR (cuML) on concatenated frozen embeddings from several pretrained models (CLIP + timm), chosen by hill climbing. On its own this scored CV 16.92 against 17.02 for a fine-tuned ViT/CNN ensemble and 17.38 for the best single fine-tuned BEiT-L. Blending the two gave CV 16.818 and private LB 16.8225, with CV and LB almost identical. Other top teams got smaller gains from BCE on the scaled target, label smoothing, square center crops, label-distribution learning, Mixout and wide architecture diversity.

### Cited Findings
- 1st place (Giba / Gilberto Titericz): final CV 16.818 and private LB 16.8225, which the write-up calls unusually close. The final model blends two approaches: (1) cuML SVR on concatenated embeddings from multiple timm and OpenAI CLIP models, CV 16.92 alone; (2) an ensemble of fine-tuned vision transformers and CNNs, CV 17.02. The best single fine-tuned model was BEiT-large at about 17.38 — [Kaggle 1st place write-up (search extract)](https://www.kaggle.com/competitions/petfinder-pawpularity-score/writeups/giba-rapids-svr-magic-1st-place-winning-solution-p)
- A public notebook using ImageNet embeddings with RAPIDS SVR alone (no fine-tuning) reports private LB 16.95393, already near the top — [Kaggle notebook: Imagenet embeddings plus RAPIDS SVR](https://www.kaggle.com/code/titericz/imagenet-embeddings-plus-rapids-svr/execution)
- 1st place used pretrained models without fine-tuning as feature extractors, concatenated features from several models, and used hill climbing to pick the feature/model set with the lowest RMSE. BEiT was the best single model — [Zenn summary of top solutions](https://zenn.dev/kohecchi/articles/efc6d291dec289) (links original posts [300938](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/300938) and [301686](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/301686))
- NVIDIA describes a common Pawpularity recipe: fine-tune a pretrained Swin backbone with an MLP head using BCE on the target scaled to [0,1] (found better than MSE for this target distribution), then freeze the backbone, fit an SVR head with MSE, and average the two heads. Averaging the MLP and SVR heads moved RMSE from 18.0 to 17.8 (about 1.1%). Typically only C needs tuning — [NVIDIA Developer Blog](https://developer.nvidia.com/blog/fast-fine-tuning-of-ai-transformers-using-rapids-machine-learning/)
- 2nd place (tentative write-up): stacked first-stage DNNs trained with BCE (e.g. swin_large_patch4_window12_384, swin_base_patch4_window12_384) into a second-stage GBDT that also used metadata — [Kaggle 2nd place discussion (search extract)](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/300929)
- 3rd place: ColorJitter, RandomAffine, RandomCrop, HFlip, and label smoothing of 0.025 (on the BCE target). BEiT was the best backbone — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289) ([discussion 301044](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/301044))
- 6th place: a square center crop instead of a distorting resize "substantially improved CV and LB". They used 512 px with heavy augmentation (crop, flips, transpose, colour, rotation, random erasing) alongside 224 px with light augmentation, and moved the loss from regression to BCE to multiclass (binned target). Auxiliary dog/cat prediction helped. They searched all timm models; diversity came from batch size, input size, backbone, CNN vs Transformer, pretraining dataset, loss and pooling — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289); [6th place discussion](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/301015)
- 6th place: best single BEiT CV 17.42 / private LB 17.00 — [search extract of 6th place post](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/301015)
- 9th place: Deep Label Distribution Learning (treating the target like ordinal age), Mixout regularisation, and the Ranger21 optimiser. Ranger21 reportedly helped private LB but hurt public LB for some people — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289) ([discussion 300947](https://www.kaggle.com/c/petfinder-pawpularity-score/discussion/300947))
- 18th place: Swin only, ordinal regression instead of the popular BCE — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289)
- One team's ablation log: a smoothing loss with coefficient 0.1 moved public LB from 17.89 to 17.85 (0.2%) — [search extract, repo list](https://github.com/oasidorshin/PawpularityContest) (attribution to that exact repo is uncertain; the search engine merged several results)
- 5th place used duplicate images from the earlier PetFinder 1 competition to recover undistributed metadata. That is an external-data exploit — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289)
- CommonLit Readability (small-data text regression, RMSE): pseudo-labelling was central to the 1st place solution (code released). Another write-up reports that pseudo-labels moved Electra-large public LB 0.468 to 0.481 (higher is worse on RMSE, so check the direction in the original) — [1st place repo](https://github.com/mathislucka/kaggle_clrp_1st_place_solution/blob/main/README.md); [portfolio write-up](https://sblaizerwize.github.io/My-Professional-Portfolio/natural-language-processing/a-journey-through-text-data-competitions)
- NTIRE IQA challenges: transformer-based quality models won (NTIRE 2021 LIPT, SRCC 0.799 on PIPAL; NTIRE 2022 AHIQ, SRCC 0.823 / PLCC 0.828). The 2025 T2I quality winners used ensembles, post-processing and external datasets. These rank on correlation, not RMSE — [NTIRE 2021 report](https://arxiv.org/pdf/2105.03072); [NTIRE 2022 report](https://arxiv.org/html/2206.11695.pdf); [NTIRE 2025 T2I report](https://arxiv.org/html/2505.16314v1)

### Inferences
- The most transferable lesson is the winner's two-branch blend: a low-variance kernel head on frozen multi-backbone embeddings plus the fine-tuned ensemble. The SVR branch alone beat the fine-tuned ensemble (16.92 vs 17.02), and the blend gained about 0.6% over the SVR branch and about 1.2% over the NN ensemble.
- The near-zero CV-LB gap of the frozen-feature branch suggests it generalises better under shift, which fits our CV 0.1046 vs LB 0.1286 gap. This is an inference: Pawpularity had no group shift.
- Our "cross-fitted ridge/LightGBM stacking" is not the same as the winner's recipe. The difference: RBF-SVR on L2-normalised, concatenated embeddings from several different frozen backbones (not our fine-tuned features), blended with the NN as a parallel model.
- Candidate commercial-licence backbones for frozen embeddings include DINOv2 (Apache-2.0), OpenAI CLIP (MIT), SigLIP (Apache-2.0) and BEiT (MIT). Document-specific backbones were not checked. Licences must be verified per checkpoint, since some timm/HF weights trained on LAION or JFT carry other terms.
- Gains from loss tricks (BCE, smoothing) in Pawpularity were around 0.2-1%, which is consistent with our finding that BCE and Huber did not help.
- The 6th-place square crop is a reminder to check preprocessing geometry. Pages are rotated and have varied aspect ratios, so letterbox/pad vs crop vs resize, and whether rotation-invariant TTA (90-degree rotations, not only mirror) helps, are cheap to test. Mirror TTA on text pages produces out-of-distribution mirrored text. Whether it helps here is unverified.

### Gaps
- Exact per-component numbers from the 2nd, 3rd and 9th place write-ups could not be retrieved (Kaggle pages do not render to the fetch tool).
- The SVR C, epsilon and kernel values used by the 1st place solution were not found. NVIDIA says only C usually needs tuning.
- No IQA competition scored on RMSE with group-shifted CV was found.

## Q2. SVR / kernel ridge / GP heads on embeddings: when do they help?

### Takeaway
They help most when labels are few and noisy and the backbone features already encode the relevant factor. In Pawpularity, an SVR on frozen concatenated embeddings matched or beat fine-tuning, and averaging it with the fine-tuned head gave about 1% RMSE.

### Cited Findings
- SVR on concatenated frozen timm + CLIP embeddings: CV 16.92 vs fine-tuned ensemble CV 17.02; blended CV 16.818 / LB 16.8225 — [1st place write-up extract](https://www.kaggle.com/competitions/petfinder-pawpularity-score/writeups/giba-rapids-svr-magic-1st-place-winning-solution-p)
- Fine-tuned Swin with BCE + MLP head, then an SVR on the frozen fine-tuned backbone, averaged with the MLP head: RMSE 18.0 to 17.8 — [NVIDIA blog](https://developer.nvidia.com/blog/fast-fine-tuning-of-ai-transformers-using-rapids-machine-learning/)
- cuML SVM notebooks were widely used in TReNDS Neuroimaging, CommonLit Readability and PetFinder — [NVIDIA blog](https://developer.nvidia.com/blog/fast-fine-tuning-of-ai-transformers-using-rapids-machine-learning/)
- Cross-entropy-trained networks gave better linear-probe features than MSE-trained ones, which suggests the training loss changes how useful the features are to a downstream head — [Farebrother et al. 2024](https://arxiv.org/html/2403.03950v1)

### Inferences
- Concrete recipe for us:
  - extract pooled (CLS + mean-patch) embeddings at 2-3 resolutions from several frozen backbones (DINOv2-L/G, CLIP ViT-L, SigLIP), plus our fine-tuned fold models (using only the fold-matched model for OOF);
  - L2-normalise and concatenate;
  - fit RBF-SVR or kernel ridge inside the same 4-fold group CV;
  - blend with the NN mean at a weight chosen on OOF;
  - also fit on test pseudo-labels if that helps CV.
- With only 60 distinct pages, a kernel head on frozen features may capture photo-quality cues (blur, perspective, lighting) that generalise across pages. Fine-tuned heads may instead memorise page identity. This is plausible but unverified.
- If our earlier ridge stack used the fine-tuned NN predictions or features only, it would mostly duplicate the NN. The winner's gain came from diverse frozen backbones, not from re-heading the same model.

### Gaps
- No source compares SVR vs kernel ridge vs GP heads head-to-head on image regression under group shift.

## Q3. Distributional / soft-binning / classification-as-regression heads

### Takeaway
HL-Gauss (cross-entropy on a Gaussian-smoothed histogram, predict the expectation) gives large gains in deep RL, most clearly with noisy or non-stationary targets and large networks. In supervised regression the evidence points to optimisation benefits. Careful age-estimation benchmarks find that the choice of loss or decision layer is negligible next to backbone, pretraining and resolution. Expect small gains, mainly when labels are noisy.

### Cited Findings
- HL-Gauss: each target is the mean of N(y, sigma^2), integrated over bins of width zeta; train with cross-entropy and predict the expectation. Recommended sigma/zeta = 0.75 (mass over about 6 neighbouring bins). Tested with 21/51/101/201 bins; the best sigma/zeta was roughly independent of bin count — [Farebrother et al., ICML 2024](https://arxiv.org/html/2403.03950v1)
- HL-Gauss vs MSE (RL): about 30% higher IQM in single-task Atari with SoftMoE, 1.8-2.1x in multi-task Atari ResNets, and 67% higher peak on robotic manipulation. It degrades more gracefully than MSE as reward noise grows and beats MSE under stochastic dynamics (sticky actions), but is comparable under deterministic dynamics. Two-Hot underperforms. Softmax parameterisation with MSE gave no gain, so the cross-entropy loss is the key — [Farebrother et al. 2024](https://arxiv.org/html/2403.03950v1); [PMLR](https://proceedings.mlr.press/v235/farebrother24a.html)
- That paper notes Imani & White (2018) showed HL-Gauss works on small supervised regression, though without a representational benefit over MSE there — [Farebrother et al. 2024](https://arxiv.org/html/2403.03950v1)
- "Investigating the Histogram Loss in Regression" (Imani et al., JMLR 2026): gains come from "improvements in optimization rather than modelling extra information", and it works without costly hyperparameter tuning — [arXiv 2402.13425](https://arxiv.org/abs/2402.13425)
- DLDL-v2 (age, label distribution learning + expectation loss): Morph MAE 1.969, the first result below 2. Training is more stable than plain metric regression. It is 36x smaller and 2.6x faster at inference than comparable models — [IJCAI 2018](https://www.ijcai.org/proceedings/2018/0099.pdf); [arXiv 2007.01771](https://arxiv.org/pdf/2007.01771)
- Paplham & Franc (CVPR 2024): under a unified benchmark, the effect of loss function and decision layer on age estimation is "negligible compared to other factors" (alignment, coverage, resolution, architecture, pretraining data). With pretraining, no specialised method significantly beat plain cross-entropy (the last point comes from a third-party summary). Earlier reported gains were attributed to inconsistent evaluation such as random splits — [arXiv 2307.04570](https://arxiv.org/abs/2307.04570); [CVPR page](https://openaccess.thecvf.com/content/CVPR2024/html/Paplham_A_Call_to_Reflect_on_Evaluation_Practices_for_Age_Estimation_CVPR_2024_paper.html); [Liner summary](https://liner.com/review/call-to-reflect-on-evaluation-practices-for-age-estimation-comparative)
- Brain-age regression: ordinal classification with distance regularisation beat both MSE and plain cross-entropy (MAE 2.56) — [arXiv 2403.10522](https://arxiv.org/html/2403.10522v2)
- Pawpularity 6th (multiclass bins) and 9th (DLDL) used distributional heads, and 18th used ordinal regression. Isolated gains were not reported in the retrievable text — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289)

### Inferences
- Applying HL-Gauss to usability in [0,1]:
  - use 51-101 bins on a support extended slightly beyond [0,1] (e.g. [-0.1, 1.1]), so the expectation can reach the clipped ends while true mass piles up near 1;
  - clip the expectation to [0,1];
  - set sigma/zeta = 0.75;
  - optionally add a small MSE term on the expectation so training stays RMSE-aligned.
- The motivating regime (noisy targets, large backbones) matches ours, and the prediction is the mean of a distribution, which is RMSE-optimal. Expect gains of 0-3%; our failed BCE is a nearby data point. HL-Gauss is a cheap head-only change, and it also adds ensemble diversity even when it does not improve a single model.
- A distributional head also gives a per-image predicted variance. That can be used to shrink uncertain predictions toward the mean or to weight models per image in the ensemble.

### Gaps
- No public image-regression benchmark with group-shifted CV and HL-Gauss vs MSE RMSE numbers was found.

## Q4. Mixup variants, SAM, SWA, R-Drop, stochastic depth, multi-sample dropout

### Takeaway
Vanilla mixup often hurts regression. C-Mixup (mixing pairs chosen by label similarity) gave consistent 2-14% RMSE gains over ERM on small regression benchmarks. Plain SAM is reported to struggle on skewed or imbalanced regression targets. No good measured evidence was found for SWA, R-Drop or multi-sample dropout on small image regression.

### Cited Findings
- C-Mixup: sample the mixing partner with probability proportional to a Gaussian kernel of label distance. Reported gains are 6.56% in-distribution, 4.76% task generalisation and 5.82% OOD over the best prior method — [C-Mixup, NeurIPS 2022](https://arxiv.org/abs/2210.05775)
- In-distribution RMSE (ERM, mixup, manifold mixup, C-Mixup):
  - Airfoil: 2.901, 3.730, 3.063, 2.717
  - NO2: 0.537, 0.528, 0.522, 0.509
  - Exchange-Rate: 0.0236, 0.0239, 0.0242, 0.0203
  - Electricity: 0.0581, 0.0585, 0.0583, 0.0570
  - Echo (video): 5.402, 5.393, 5.482, 5.177
  - So vanilla mixup was worse than ERM on Airfoil (+29%) — [C-Mixup ar5iv](https://ar5iv.labs.arxiv.org/html/2210.05775)
- Image tasks:
  - RCF-MNIST RMSE: ERM 0.162, mixup 0.176, C-Mixup 0.146 (-10%).
  - Pose-regression meta-learning MSE: ShapeNet1D 4.698 (MAML) to 4.024; PASCAL3D 2.370 to 1.995.
  - Performance is stable across a wide range of bandwidth; a very small bandwidth reduces to ERM and a very large one to vanilla mixup.
  - [C-Mixup ar5iv](https://ar5iv.labs.arxiv.org/html/2210.05775)
- Balanced SAM (ICCV 2025): plain SAM, despite its generalisation gains on classification, is problematic for imbalanced regression. The paper proposes a balanced variant evaluated with RMSE on image regression — [ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_Balanced_Sharpness-Aware_Minimization_for_Imbalanced_Regression_ICCV_2025_paper.pdf)
- Original SAM gains are on classification fine-tuning (Flowers, Cars, Pets) — [SAM, arXiv 2010.01412](https://arxiv.org/pdf/2010.01412.pdf)
- Pawpularity 9th used Mixout (regularising toward pretrained weights) — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289)

### Inferences
- For us, pixel-level mixup of two different page photos makes unrealistic images whose true CER is not the mixture of the two CERs, which explains why vanilla mixup hurts. C-Mixup on embeddings is the more plausible variant: mix within a batch in the pooled-feature space with label-kernel sampling (bandwidth about 0.05-0.1 in usability units). Pairing photos of the same page from different photographers is cleaner still.
- Our target is skewed toward 1, so plain SAM may hurt, per Balanced SAM. If SAM is tried, use a small rho (0.02-0.05) on the head and the top layers. This is untested.
- Since EMA did not help, SWA (a similar weight average) is unlikely to help much. Fold-model averaging already provides most of the variance reduction.

### Gaps
- No measured results were found for R-Drop, multi-sample dropout or stochastic-depth tuning on small image regression. No measured SWA gains on comparable tasks were found.

## Q5. Loss choice, target transforms, sample weighting and overfitting to 60 pages

### Takeaway
For an RMSE metric, the prediction should estimate the conditional mean. The published evidence favours keeping MSE-aligned outputs (a sigmoid/BCE expectation, or the expectation of a soft histogram) and investing in data, resolution and backbone choices rather than exotic losses. Label smoothing gave small Pawpularity gains (0.2%).

### Cited Findings
- BCE on the target scaled to [0,1] beat MSE for Pawpularity's skewed bounded target — [NVIDIA blog](https://developer.nvidia.com/blog/fast-fine-tuning-of-ai-transformers-using-rapids-machine-learning/)
- Label smoothing 0.025 (3rd place); a smoothing coefficient of 0.1 gave public LB 17.89 to 17.85 — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289); [search extract](https://github.com/oasidorshin/PawpularityContest)
- Losses matter less than other factors once pretraining is used, and random-split evaluation inflated past loss-function gains — [Paplham & Franc, CVPR 2024](https://arxiv.org/abs/2307.04570)
- Histogram/CE losses help with noisy targets mainly through optimisation — [Imani et al.](https://arxiv.org/abs/2402.13425); [Farebrother et al.](https://arxiv.org/html/2403.03950v1)

### Inferences
- Heteroscedastic noise (table and rotated pages fail unpredictably):
  - under MSE the optimal prediction for an image is still E[y|x], so per-sample down-weighting changes the estimand only if the noise is not mean-zero;
  - a better target is to replace each photo's noisy label with a denoised one, e.g. a blend of the raw label with the page-level mean usability over the other photographers of the same page (leave-one-out within fold);
  - this "label smoothing toward the page mean" is the regression analogue of Pawpularity's smoothing;
  - ancillary signal is fine, since it uses only training labels.
- The 60-page bottleneck is the main overfitting risk:
  - augmentations that change the page while keeping the label are not possible;
  - augmentations that preserve photo-quality cues are possible (crops, perspective, colour). Pawpularity 6th's heavy-aug 512 px plus light-aug 224 px split is a template;
  - frozen-backbone SVR is the most shift-robust component (Q1, Q2);
  - grouped CV is already in place, and Paplham & Franc show that random splits inflate gains.

### Gaps
- No source found quantifying per-sample loss weighting by label-noise estimate for image regression under RMSE.

## Q6. Ensembling and final-submission strategy

### Takeaway
Top Pawpularity teams used hill-climbing / forward selection on OOF predictions (cdeotte notebook), and the 1st place used it to choose which embeddings to concatenate. Diversity from backbone, pretraining data, resolution, loss and pooling was deliberate. Whether to retrain on full data or average fold models has no consensus. For small data, fold averaging is the competition default, and full-data refits help some model families but not others.

### Cited Findings
- Forward selection / hill climbing on OOF via cdeotte's notebook ("forward-selection-oof-ensemble-0-942-private") was the common Pawpularity ensembling tool — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289); [notebook](https://www.kaggle.com/cdeotte/forward-selection-oof-ensemble-0-942-private)
- 1st place hill-climbed the choice of embedding sets for the SVR — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289)
- 6th place diversity sources: batch size, input size, backbone, CNN vs Transformer, pretraining dataset, loss, pooling — [Zenn summary](https://zenn.dev/kohecchi/articles/efc6d291dec289)
- Practitioner advice: for competitions, train one model per fold and average. Others report full-data retrains doing as well (2nd vs 1st place in Plant Seedlings: full-data 0.98488 vs fold-average 0.98992) — [fast.ai forum](https://forums.fast.ai/t/kaggle-comp-plant-seedlings-classification/8212?page=9); [fast.ai forum, small X-ray regression](https://forums.fast.ai/t/question-about-ml-competition-with-small-training-set/73408)
- A 2026 tabular study: averaging 5 bagged models beat a single refit for RealMLP but not consistently for LightGBM; refitting 5 models was mostly better than bagging 5 — [arXiv 2606.30410 (search extract)](https://arxiv.org/pdf/2606.30410)

### Inferences
- With 4 group folds, each fold model sees about 75% of 60 pages (about 45 pages). A full-data refit sees all 60. More distinct pages is exactly the scarce resource, so for our setup 5 seeds of full-data refits (with the epoch count fixed from CV) may beat fold averaging. This must be judged on the public LB, since OOF cannot validate it. A hedge is to blend fold-average and full-refit predictions 50/50.
- Hill climbing over a few strong models on 1841 OOF rows with only 60 page-groups can overfit. Restrict it to non-negative weights, at most 5-8 candidates, and validate the weight-selection procedure with nested group CV. Diversity should come from frozen-SVR vs fine-tuned, HL-Gauss vs sigmoid-MSE heads, and resolution, rather than from seeds (seed averaging did not help).

### Gaps
- No source directly compared Caruana hill-climbing vs plain means under group or domain shift with measured gains.
- I found no well-sourced study of full-data refit vs fold averaging for fine-tuned ViTs on small image regression.

## Rule-compatibility notes
- Incompatible: Pawpularity 5th place's reuse of PetFinder 1 duplicates (external data); NTIRE 2025 winners' external datasets; any OCR or text detector at inference.
- Compatible if licences are checked: frozen embeddings from multiple commercial-licence backbones (DINOv2 Apache-2.0, CLIP MIT, SigLIP Apache-2.0, BEiT MIT; verify per checkpoint), SVR/KRR heads, HL-Gauss/DLDL heads, C-Mixup in embedding space, label denoising toward the page mean, hill-climbed or fixed-weight blends, full-data refits. All keep one image in and one prediction out.
