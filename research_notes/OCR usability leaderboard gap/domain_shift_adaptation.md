# Domain-shift handling and test-time / transductive adaptation for OCR-usability regression

Setting recap (from the assignment, not from sources): 1841 labelled train photos (60 pages, 40 photographers), 1628 unlabelled test photos of new pages, photographers and rooms, with more landscape shots and more damage. CV OOF RMSE is 0.1046 and public RMSE is 0.1286, and the extra ~0.073 RMSE (in quadrature) is the same for ResNet-18 and DINOv2. One round of soft pseudo-labels gave -0.004 to -0.009 OOF. Rounds 2 and 3 gave nothing. A ranking loss on synthetic degradations of test photos was neutral. Rules: SSL on test pixels and pseudo-labels are allowed. External data is not. Each test prediction may depend only on its own image. No OCR at prediction time.

Research budget note: about 18 tool calls. Some numbers below come from search-result summaries rather than full-text reads, and these are flagged.

## 1. Continued self-supervised pretraining (DINOv2 / MAE / iBOT) on target-domain images before supervised fine-tuning

### Takeaway
Continued SSL on in-domain images gives large gains for **frozen/linear-probe** features (+5 to +28 points) but small gains after **fine-tuning** (about +0 to +1.2 points for DINOv2 on WILDS/satellite data). Small runs (about 1000 images, 150 epochs, <10 min on one H100) are feasible at our ~3500-image scale. For strong DINO models on natural-image data, it can also hurt. In our setting it is a cheap, medium-probability experiment, not a sure win.

### Cited Findings
- **DIET-CP (2025)** is continued pretraining with a datum-index classification loss (cross-entropy where each image is its own class, linear head on CLS or mean-pooled tokens, label smoothing ~0.3). It freezes the backbone for the first 5% of epochs, then unfreezes the **last two transformer blocks**. It uses N=1000 unlabelled images (546 to 800 for small sets), AdamW wd 0.05, **150 epochs, lr 1e-4** with 10% warmup and cosine, batch 32, 224 px. Augmentations are RandomResizedCrop, hflip, ColorJitter(0.4,0.4,0.4,0.2) p=0.3, grayscale p=0.2 and GaussianBlur p=0.2. Compute is **under 10 minutes on one H100 for ViT-B**. — [DIET-CP, arXiv 2509.06990](https://arxiv.org/html/2509.06990)
- DIET-CP gains: on MedMNIST average F1, DINOv2 k-NN went from 53.06 to 70.82 and linear probe from 71.52 to 76.33. On Galaxy10 (out of domain), DINOv2 linear probe went from 49.30 to 64.31. MAE linear probe on MedMNIST went from 60.60 to 68.98. — [DIET-CP](https://arxiv.org/html/2509.06990)
- DIET-CP **hurt** DINOv2 on in-domain natural-image fine-grained tasks: linear probe -5.00 on FGVC-Aircraft and -8.25 on Food-101. The authors state that "DIET-CP does not improve fine-grained in-domain performance for the strong DINO models". The paper evaluates only k-NN and linear probing, not full fine-tuning. — [DIET-CP](https://arxiv.org/html/2509.06990)
- **ExPLoRA (2024)** continues the source model's own SSL objective (DINOv2 DINO+iBOT loss, or MAE reconstruction) on the new domain. It fully unfreezes one block (the last block for RGB), keeps the norm layers trainable, and adds LoRA rank 64 on Q and V of the other blocks, so about 5-6% of parameters are trained. For DINOv2 it uses lr 2e-3, AdamW, effective batch 1024 and about 200k iterations. For MAE it uses lr 4.5e-4, mask ratio 0.75 and 200 epochs. Linear-probe accuracy peaks around 100-150k iterations. — [ExPLoRA, arXiv 2406.10973](https://arxiv.org/html/2406.10973v2)
- ExPLoRA gains after **fine-tuning** (LoRA rank 8) are small:
  - fMoW-RGB: 78.08 to 79.15 (+1.07)
  - Camelyon17: 92.97 to 94.21 (+1.24)
  - iWildcam: 67.10 to 68.07 (+0.97)
  - RESISC-45: +0.05
  - SpaceNet and NAIP: 0

  Gains are much larger for linear probing (fMoW-RGB 69.00 to 77.48), but iWildcam linear probe got **worse** (66.04 to 62.95). On SpaceNet (5000 images) the benefit was "unclear". — [ExPLoRA](https://arxiv.org/html/2406.10973v2)
- In cell microscopy, the domain-adaptation (continued DINO) step had "a much smaller impact on model performance after fine-tuning" than the overall pipeline. — [Self-supervised Pretraining of Cell Segmentation Models, arXiv 2604.10609](https://arxiv.org/html/2604.10609v1) (search-summary level, not full-text read)
- In-domain ViT SSL pretraining on top of DINOv2 weights "consistently improves" over the baseline, and combining transfer learning with in-domain SSL beats either alone. — [Pre-train to Gain, arXiv 2511.20844](https://arxiv.org/pdf/2511.20844) (search-summary level)
- On retinal data, DINOv2 was strongest frozen but weakest when fine-tuned at small sample sizes. MAE lagged frozen but was stable under fine-tuning. — [arXiv 2609.12834](https://arxiv.org/pdf/2609.12834) (search-summary level)

### Inferences
- Our gap appears with both ResNet-18 and DINOv2, so it is probably label/content shift (new damage types, new pages) more than feature mismatch. Continued SSL mainly fixes feature mismatch, so expect at most a few thousandths of RMSE, not a closing of the 0.073 component.
- If we try it, follow the DIET-CP or ExPLoRA style:
  - Run on all ~3500 photos (train plus test, which is allowed).
  - Use the model's own objective (DINOv2 DINO+iBOT, or DIET's index-classification loss, which is simpler and needs no teacher).
  - Unfreeze only the last 1-2 blocks plus norm layers, and/or use LoRA.
  - Use lr 1e-4, about 100-150 epochs, at the same resolution and crops we fine-tune with.
  - Do **not** use colour jitter or blur strong enough to alter legibility. Those are label-relevant for 1 - CER, which matters here unlike in classification.
- Make the comparison honest: run the same supervised fine-tuning with and without the adapted init, on the same folds. CV stays honest because SSL uses no labels. The CV gain may understate the test gain, though, since the target pixels are test pixels.
- Use a high-resolution / text-aware view. OCR usability depends on stroke-level detail, so MAE pixel reconstruction at native resolution of crops may be more relevant than global DINO crops. This is untested speculation.

### Gaps
- I found no paper that does continued SSL with only ~3500 images and then reports **regression** (rather than classification) fine-tuning gains.
- No source gave DINOv2 continued-pretraining recipes from GitHub issues. I did not search DINOv2 repo issues within budget.
- I found no head-to-head of MAE vs DINO continued pretraining for fine-grained document/text-quality tasks.

## 2. Self-training / consistency for regression: Noisy Student, Mean Teacher, UCVME, uncertainty-weighted pseudo-labels; why rounds plateau

### Takeaway
In Noisy Student most of the gain is in round 1 (+0.6 to +1.1 points). Later rounds add about +0.3 to +0.5 each, and only when the student is noised (RandAugment + dropout + stochastic depth), at least as large as the teacher, and the unlabelled:labelled ratio grows. Without noise the student gains about nothing. In regression, confirmation bias is worse because MSE forces the student to fit wrong labels rigidly. The best recent SSR methods weight pseudo-labels by a learned per-sample uncertainty and gain only about 1-4% MAE over strong baselines.

### Cited Findings
- **Noisy Student iterations** (Table 7): round 1 reached 87.6% (student grows from B7 to L2), round 2 88.1% (+0.5, same L2), round 3 88.4% (+0.3, with the unlabelled:labelled batch ratio raised from 14:1 to 28:1). — [Xie et al., Noisy Student, CVPR 2020](https://ar5iv.labs.arxiv.org/html/1911.04252)
- **Noise ablation** (B5, 130M unlabelled):

  | Setting | Accuracy |
  |---|---|
  | Supervised | 84.0 |
  | Noisy Student | 85.1 |
  | Student without augmentation | 84.6 |
  | Student without augmentation, dropout and stochastic depth | 84.3 |

  On 1.3M images, the noise-free student was **83.2, below the 83.3 supervised baseline**. — [Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)
- A **noised teacher** when generating labels hurts: 85.1 to 84.4 (130M). The teacher should predict on clean inputs. — [Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)
- **Soft vs hard labels:** on low-confidence / out-of-domain unlabelled images, hard pseudo-labels can hurt while soft labels stay robust. — [Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)
- **Confidence filtering and balancing:** Noisy Student kept images with teacher confidence above 0.3 and balanced classes. Balancing helped small models by ~0.3 points and nearly vanished for larger ones (B2/B3). — [Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)
- **UCVME (AAAI 2023)** co-trains two Bayesian (MC-dropout) regressors. It adds a consistency loss on their predicted **aleatoric variances** (which should agree for the same input) and uses variational ensembling (multiple dropout samples from both models) to make the pseudo-labels. Age estimation at 10% labels: MAE 5.40 to 5.26. Ejection fraction with 1/4 of labels: MAE 4.37 vs 4.13 fully supervised. Code: github.com/xmed-lab/ucvme. — [UCVME, arXiv 2302.07579](https://arxiv.org/pdf/2302.07579); [repo](https://github.com/xmed-lab/ucvme)
- **Heteroscedastic pseudo-labels (NeurIPS 2025)**:
  - Method: pseudo-labelled samples get a Gaussian-NLL loss with a per-sample learned variance from a small MLP that sees the prediction and the pseudo-label. The MLP is trained bi-level, to minimise error on a held-out labelled batch.
  - UTKFace at 5% labels: MAE 5.639 vs RankUp 5.719 vs supervised 6.135.
  - IMDB-WIKI: 9.177 vs Mean Teacher 9.492 vs UCVME 9.730.
  - Ablation: the uncertainty learner **without** the bi-level step made results worse (9.914 vs 9.512 fixed-uncertainty baseline).
  - The authors argue MSE on pseudo-labels "enforces rigid fitting of incorrect pseudo-labels, thereby exacerbating confirmation bias", and that regression lacks the sharpenable discrete labels that make confidence filtering work in classification.

  — [arXiv 2510.15266](https://arxiv.org/html/2510.15266)
- **RankUp (2024)** adds an auxiliary pairwise-ranking classifier to semi-supervised regression. It reports BVCC MAE 0.460 vs UCVME 0.489. A newer contrastive / spectral-seriation method (GCLSS) reports 0.453. — [RankUp, arXiv 2410.22124](https://arxiv.org/pdf/2410.22124); [GCLSS, arXiv 2512.09267](https://arxiv.org/pdf/2512.09267) (numbers from search summary)

### Inferences
- **Why our rounds 2-3 plateaued** (inference from the findings above):
  - (a) Stronger teachers on the same 60 pages carry the same systematic bias on new damage types. The pseudo-label error on test is mostly bias, not variance, so a stronger teacher does not reduce it.
  - (b) If the student was not more heavily noised than in round 1, Noisy Student's data says it would add about nothing.
  - (c) Soft MSE targets already capture most of the "dark knowledge"; extra rounds just re-fit the same targets.
- **What could break the plateau, in order of expected value:**
  1. **Architecture diversity in the teacher.** Average CNN, DINOv2 and a third family, so the systematic errors are less correlated. The test bias that is shared across models is the 0.073 component, though, so expect modest gains.
  2. **Heavier student noise.** Use stochastic depth 0.1-0.2, dropout on the head, and strong *label-preserving* augmentation (geometric only: flips, small rotations, scale, perspective). Avoid blur, JPEG or noise, which change 1 - CER.
  3. **Per-sample uncertainty weighting** of pseudo-labels. Use the ensemble std across folds and models as variance, and weight each pseudo-label by 1/(sigma^2 + c), or use the Gaussian NLL. This down-weights exactly the out-of-distribution damaged photos where the teacher is least reliable.
  4. **Raise the unlabelled:labelled ratio** in each batch (Noisy Student raised it from 14:1 to 28:1 in round 3).
- Pseudo-labels cannot fix bias the teacher has on unseen damage types. Only labels, or priors that transfer, can. This is the main reason to expect diminishing returns.

### Gaps
- I did not fetch Mean Teacher-for-regression, CLSS or Meta Pseudo Labels results within budget.
- I found no source quantifying plateau mechanisms for regression specifically. The explanation above is inference.
- I found no Kaggle write-ups on multi-round pseudo-labelling for image regression within budget.

## 3. Unsupervised domain adaptation for regression (RSD, DARE-GRAM, adversarial alignment)

### Takeaway
Regression-specific UDA (RSD at ICML 2021, DARE-GRAM at CVPR 2023) beats DANN-style adversarial alignment on synthetic benchmarks (dSprites, MPI3D, Biwi). DARE-GRAM cuts the MPI3D sum-of-MAE from 0.280 (RSD) to 0.260. These benchmarks are synthetic shifts of a single factor, and the method is only cheap to try as an extra loss on our test features. Its applicability is uncertain because our shift likely includes label/conditional shift (new damage modes), which feature alignment cannot fix and can make worse.

### Cited Findings
- **DARE-GRAM** aligns the **inverse Gram matrices** of source and target features. It aligns their angles (principal subspaces) and their scale, so the OLS regressor fitted on source features stays valid on target features. It reports SOTA on dSprites, MPI3D and Biwi Kinect. On MPI3D (ResNet-18, sum of MAE) it gets 0.260 vs RSD 0.280, a reported >21.9% improvement on harder directions. — [DARE-GRAM, arXiv 2303.13325](https://arxiv.org/pdf/2303.13325) (numbers via search summary); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Nejjar_DARE-GRAM_Unsupervised_Domain_Adaptation_Regression_by_Aligning_Inverse_Gram_Matrices_CVPR_2023_paper.pdf); [code](https://github.com/ismailnejjar/DARE-GRAM)
- A 2024 follow-up reports dSprites average MAE of 0.164 for DARE-GRAM vs 0.237 for RSD, and proposes uncertainty-guided alignment for UDA regression. — [Uncertainty-Guided Alignment for UDA in Regression, arXiv 2401.13721](https://arxiv.org/pdf/2401.13721) (search-summary level)
- The DARE-GRAM code was tested on an RTX 3090 with PyTorch 1.12.1, and hyperparameters live in the `dare_gram.sh` scripts. — [DARE-GRAM README](https://github.com/ismailnejjar/DARE-GRAM/blob/main/README.md)
- In BIQA, **DGQA** does distortion-guided UDA from synthetic to authentic data, selecting source domains by similarity to the target. It reports +13.1% SRCC and +10.1% PLCC on LIVEC using 24% of the training data. — [DGQA, arXiv 2405.04167](https://arxiv.org/pdf/2405.04167) (search-summary level)

### Inferences
- **It is rule-compatible.** Alignment losses use test pixels only during training, and prediction stays per-image.
- **Implementation** is cheap: add a DARE-GRAM loss between train and test batches on the penultimate features (`code/dsprites` is a ready reference), with the loss weight tuned on CV.
- **Measurement caveat:** CV cannot measure the gain honestly, because the alignment target is the test set. A proxy is aligning to held-out-fold *train* photos, which measures nothing about the true shift. Public LB is then the only signal.
- **Risk:** test has more damage, so its marginal feature distribution *should* differ (lower-quality photos). Forcing alignment would squash real label-relevant variance. This is the classic failure under label shift. I rate this low priority.

### Gaps
- I could not read the DARE-GRAM tables or hyperparameters directly: the PDF was binary and no PDF parser was available locally. I have no source-only or DANN numbers.
- I found no evidence of RSD or DARE-GRAM on real-photo quality regression.

## 4. Importance weighting / covariate-shift reweighting with a domain classifier; group DRO with 60 pages

### Takeaway
For over-parameterised deep nets trained to fit the data, importance weights mostly wash out. Byrd & Lipton (ICML 2019) found that weight ratios from 1:256 to 256:1 became indistinguishable from unweighted ERM after enough epochs, unless training is regularised or early-stopped. Reweighting via a train-vs-test domain classifier is therefore most useful for **model selection / validation weighting** and for weighting a **lightweight head or GBM stacker**, not for the full fine-tune.

### Cited Findings
- Importance weighting has a significant effect early in training. Its effect diminishes as the network fits the training data. For weight ratios between 256:1 and 1:256, the result becomes indistinguishable from unweighted risk minimisation after sufficient epochs. L2 regularisation partly restores the effect, dropout does not, and batch norm interacts in unclear ways. — [Byrd & Lipton, ICML 2019](https://proceedings.mlr.press/v97/byrd19a.html); [arXiv 1812.03372](https://arxiv.org/abs/1812.03372)
- A theoretical follow-up ties this to the implicit bias of gradient descent. A 2025 study finds weighting gives no consistent benefit for over-parameterised networks on CIFAR-10. — [Xu & Ye, arXiv 2103.15209](https://arxiv.org/pdf/2103.15209); [arXiv 2505.03617](https://arxiv.org/html/2505.03617v1) (search-summary level)
- Group DRO likewise needs strong regularisation (heavy L2 or early stopping) to beat ERM on worst-group accuracy, because over-parameterised models drive all group training losses to near zero. — [Sagawa et al., Distributionally Robust Neural Networks, ICLR 2020, arXiv 1911.08731](https://arxiv.org/abs/1911.08731) (from prior knowledge; not re-fetched this session)
- Across DomainBed, carefully tuned ERM matched or beat most domain-generalisation algorithms. — [Gulrajani & Lopez-Paz, In Search of Lost Domain Generalization, arXiv 2007.01434](https://arxiv.org/abs/2007.01434) (from prior knowledge; not re-fetched this session)

### Inferences
- **Recipe 1 (domain-weighted CV)** is cheap and gives high diagnostic value:
  - Train a train-vs-test classifier on frozen features plus metadata (orientation, aspect ratio, colour stats).
  - Compute w = p(test|x)/p(train|x), clipped to [0.2, 5].
  - Report a **w-weighted OOF RMSE**. If it moves toward 0.1286, it tells us which train photos look like test. Use it for model and ensemble selection instead of plain OOF.
- **Recipe 2:** apply w as sample weights in the **stacker / ridge / GBM head** or in the last few epochs of fine-tuning, where weights still matter per Byrd & Lipton.
- **Recipe 3 (group DRO):** with only 60 pages, group DRO over pages or photographers is poorly identified (few groups, near-zero training loss per group). A softer option is to over-sample the train photos that are landscape or high-damage, using the domain classifier's top-k most test-like photos.

### Gaps
- I found no source that applies domain-classifier reweighting to image-quality regression with numbers.

## 5. Test-time augmentation and per-image test-time training

### Takeaway
The allowed per-image method with the strongest evidence is **TTT-MAE** (Gandelsman et al., NeurIPS 2022). It runs 20 SGD steps of MAE reconstruction on the single test image (with mask-randomised copies), then resets the weights. It gained about +11 points on ImageNet-C level 5 (32.1 to 43.3%, averaged by the extracting model from Table 2), +6.0 on ImageNet-A and +7.6 on ImageNet-R, but only +0.2 to +1.2 on the milder Portraits shift. TENT and the IQA-specific TTA-IQA rely on batch statistics or batch-level contrastive losses, which **violate our per-image rule** unless restricted to one image.

### Cited Findings
- **TTT-MAE procedure:**
  - Each test image starts from the same pretrained MAE encoder, decoder and frozen ViT-probe head.
  - Loss: 75% masking with masked-patch pixel MSE.
  - Updated parameters: encoder and decoder (plus class and mask tokens). The head is not updated.
  - Optimiser: SGD, momentum 0.9, wd 0.2, **lr 5e-3, 20 steps**, batch 128 made of differently masked copies of the same image. AdamW hurt with many steps.
  - No augmentation beyond masking. The same centre crop is used for TTT and for prediction.
  - Weights reset after each image, so it is fully single-sample.
  - The downstream head must be trained as "ViT probing" (frozen encoder), because end-to-end fine-tuning conflicted with TTT.

  — [TTT-MAE, ar5iv 2209.07522](https://ar5iv.labs.arxiv.org/html/2209.07522); [project page](https://yossigandelsman.github.io/ttt_mae/index.html)
- **TTT-MAE results:** ImageNet-C level-5 average from about 32.1% to about 43.3% (per-corruption +0.8 for brightness up to +19.1 for elastic). ImageNet-A 15.3 to 21.3 and ImageNet-R 31.3 to 38.9. Portraits +0.3 / +0.2 / +1.2. The paper gives no per-image latency, only that it is slower than the fixed model. — [TTT-MAE](https://ar5iv.labs.arxiv.org/html/2209.07522)
- **TTA-IQA (ICCV 2023)** adapts a BIQA model at test time with a **batch-level group contrastive loss** plus a **sample-level relative-rank loss** (rank of an image versus its own further-distorted versions), with gains attributed largely to updating BN statistics. It reports about 1-10% improvement on KonIQ-10k as target and notes that authentic-to-authentic shifts (KonIQ, LIVE-FB) are small, so gains there are small. — [Roy et al., TTA-IQA, arXiv 2307.14735](https://arxiv.org/abs/2307.14735) (exact tables not read)

### Inferences
- **Per-image compliant variants:**
  - (a) TTT-MAE on each test photo alone.
  - (b) A per-image version of the TTA-IQA rank loss: make k extra-degraded copies of the test image and fine-tune norm layers so predictions on the copies stay below the prediction on the original, then predict and reset. This uses only that image.
  - (c) Single-image BN/LN adaptation using statistics from augmented copies of the same image.

  TENT-style adaptation over test batches is disallowed. The rank-on-synthetic-degradation idea was already neutral as a *training* loss for us, which lowers the prior on (b).
- **TTT-MAE cost here:** 1628 images × 20 steps × batch 128 on ViT-B is roughly 4M forward/backward image-passes at reduced token count, around 1-3 GPU-hours (my estimate). It also requires an MAE-pretrained backbone with a probing head, which differs from our current DINOv2 fine-tune. I rate it a speculative, expensive experiment. The large ImageNet-C gains came from synthetic corruptions, and the milder real shift (Portraits) gave about +1 point.
- **Label-preserving TTA for 1 - CER** (inference, no source found):
  - Horizontal flip keeps blur, contrast and damage statistics but mirrors text. Most CNN/ViT quality features are roughly invariant to that, so it is probably safe.
  - Small rotations (±90° only when the model was trained with orientation augmentation; landscape photos are more common in test) are worth testing.
  - Multi-scale or resize TTA is risky: downscaling changes effective text resolution, which is the label.
  - Mild crops are risky if they cut off damaged regions that drive CER.
  - Check each TTA on OOF before keeping it.

### Gaps
- I found no published TTA ablation for document-quality or OCR-usability regression.
- I did not extract exact TTA-IQA SRCC tables, because the PDF exceeded the fetch limit.

## 6. Evidence from IQA cross-dataset generalisation literature

### Takeaway
In IQA, cross-dataset drops are large and are mostly reduced by (i) richer or more diverse training distortions and attribute-aware pretraining, (ii) relative/ranking-style objectives, and (iii) adapting to the target, which gives small gains for authentic-to-authentic shifts. Our "model-independent gap" mirrors the IQA finding that architecture choice matters less than training-distribution coverage.

### Cited Findings
- TTA-IQA notes that, since KonIQ-10k and LIVE-FB are both authentic datasets, the shift is "reasonably small, leading to smaller improvements using adaptation" (about 1-10%). — [TTA-IQA, arXiv 2307.14735](https://arxiv.org/pdf/2307.14735) (search-summary level)
- ATTIQA (attribute-aware pretraining on quality attributes) reports less cross-dataset decline across CLIVE, KonIQ, SPAQ and FLIVE than other methods. — [ATTIQA, arXiv 2406.01020](https://arxiv.org/html/2406.01020v2) (search-summary level)
- Chen et al. trained a Swin BIQA model on a large **pseudo-labelled** real-world set and, in cross-dataset tests, reportedly beat some SOTA methods trained directly on the target sets. — [arXiv 2309.14868](https://pdf.arxiv.org/pdf/2309.14868) (search-summary level)
- DGQA selects source data similar to the target to avoid negative transfer, giving +13.1% SRCC on LIVEC with 24% of the data. — [arXiv 2405.04167](https://arxiv.org/pdf/2405.04167) (search-summary level)
- KonX reports that the reasons for poor IQA cross-resolution and cross-dataset performance are under-studied, and that resolution mismatch is a key factor. — [KonX, arXiv 2212.05813](https://arxiv.org/pdf/2212.05813) (search-summary level)

### Inferences
- The "pseudo-labelled large real-world set" and "target-similar source selection" results both match what worked for us (round-1 soft pseudo-labels). They also point to **data coverage** of test-like damage as the lever, not architecture.
- Resolution mismatch (KonX) is relevant here: landscape photos change effective text size under fixed-size resizing. Check that train and test go through an identical resolution / aspect pipeline, for example by padding instead of squashing landscape photos, or by orientation-normalising.

### Gaps
- I did not find a systematic KonIQ to SPAQ study ranking interventions by cross-domain gain within budget.

## 7. Prioritised list for our setting (synthesis of the above)

### Takeaway
Ranked by expected gain on public RMSE per unit effort, given the cited evidence:
1. Uncertainty-weighted, architecture-diverse pseudo-labels with heavily noised students.
2. A domain-classifier-weighted validation metric, plus weighting in the stacker or head.
3. Checking the resolution/orientation pipeline for landscape photos.
4. Light continued SSL on train+test pixels (last blocks or LoRA, ~100-150 epochs).
5. DARE-GRAM feature alignment as an extra loss.
6. Per-image TTT-MAE (expensive, speculative).

Batch-level TENT and TTA-IQA are excluded by the per-image rule.

### Cited Findings
- Noisy Student: round 1 gives the bulk of the gain, later rounds need noise and a larger unlabelled ratio, and soft labels are robust on out-of-domain data. — [Noisy Student](https://ar5iv.labs.arxiv.org/html/1911.04252)
- Uncertainty-weighted pseudo-labels beat Mean Teacher and UCVME by ~1-4% MAE. — [arXiv 2510.15266](https://arxiv.org/html/2510.15266)
- Continued SSL gives about +0 to +1.2 after fine-tuning (ExPLoRA) and can hurt strong DINO on natural images (DIET-CP). — [ExPLoRA](https://arxiv.org/html/2406.10973v2); [DIET-CP](https://arxiv.org/html/2509.06990)
- Importance weights wash out in fully trained deep nets. — [Byrd & Lipton](https://proceedings.mlr.press/v97/byrd19a.html)
- TTT-MAE is single-image compliant, gains +11 points on synthetic corruptions and ~+1 on a mild real shift. — [TTT-MAE](https://ar5iv.labs.arxiv.org/html/2209.07522)

### Inferences (concrete recipes)
- **P1. Pseudo-label round 2, done differently:**
  - Teacher: per-fold ensemble across **at least 2 architecture families**, predicting on clean, un-augmented test images (no noised teacher).
  - Weights: per-test-image sigma = std across members. Use weight = 1/(sigma^2 + median(sigma)^2), or the Gaussian NLL with sigma fixed from the ensemble.
  - Student: same size or larger than the teacher, stochastic depth 0.1-0.2 and head dropout 0.2-0.5, strong geometric-only augmentation on pseudo-labelled images.
  - Unlabelled:labelled ratio about 1:1 to 2:1 per batch, versus round 1.
  - Keep folds honest: for fold k, the teacher must exclude fold-k labels.
  - Expected: a small gain at best (inference). The shared test bias is unaffected.
- **P2. Domain-classifier diagnostics and weighting:**
  - Classifier: logistic regression on frozen DINOv2 CLS features plus orientation, aspect ratio and colour stats, train vs test, 5-fold.
  - Weights: w = p/(1-p) × (n_train/n_test), clipped to [0.2, 5].
  - Use w-weighted OOF RMSE for all model, TTA and ensemble choices.
  - Add w as sample weights in the final ridge/GBM stacker and in the last 1-2 fine-tune epochs.
- **P3. Orientation and resolution audit:** compare OOF RMSE on portrait vs landscape train photos. If landscape is worse, add rotate-to-portrait normalisation or aspect-preserving padding. KonX motivates this (resolution mismatch drives IQA cross-dataset loss).
- **P4. Continued SSL:**
  - Data: all ~3469 photos.
  - DINOv2 ViT-B/S: DINO+iBOT loss or the DIET index loss, unfreeze the last 2 blocks plus norm layers (or LoRA r=64 on QV), lr 1e-4 AdamW wd 0.05, 100-150 epochs, batch 32-64, crops at our fine-tune resolution, augmentation limited to geometric plus mild colour.
  - Then run our standard fine-tune.
  - Judge on CV and public LB, one submission.
- **P5. DARE-GRAM:** add the alignment loss between train and test batches on penultimate features at a weight of about 0.1-1 relative to MSE. Only the LB can validate it. Risk of collapsing real quality differences.
- **P6. TTT-MAE:** only if an MAE-pretrained backbone is already in the pipeline. Per test image, run 20 SGD steps at lr 5e-3 on 75%-masked copies, predict, reset.

### Gaps
- No source quantifies how much of a model-independent CV-to-LB gap any of these methods closes for real-world image regression. All expected-gain rankings are inference.
