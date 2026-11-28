# Deep blind (no-reference) IQA and high-resolution strategies, applied to Snap or Retake

Scope: NR-IQA architectures from 2019 to 2026, the pretrained weights and licenses available, evidence on whether they transfer to OCR-relevant document quality, ways to handle high-resolution input (fragments, tiles, MIL and pooling), two-branch global+local designs, compute on a 12 GB laptop GPU or a Kaggle T4/P100, and tricks from recent IQA challenges.

Task context: predict 1-CER from one phone photo of a printed page (up to 2048 px long side). The signal is fine blur and small text. It is gone at 256 px and survives at 768 px. Damage only counts where there is text. The current baseline is ImageNet ResNet-18 at 768 px, about 0.143 CV RMSE.

---

## 1. SOTA NR-IQA methods: key ideas, available weights, licenses, pyiqa

### Takeaway
Almost every modern NR-IQA model was built for perceptual MOS on natural photos (KonIQ, SPAQ, LIVE-FB/PaQ-2-PiQ, KADID). Two of their design ideas are useful here: patch-weighted pooling (MANIQA, PaQ-2-PiQ, HyperIQA's local patches) and native-resolution, multi-scale inputs (MUSIQ). The weights are mostly ResNet-50, Swin or ViT backbones. Licenses vary a lot. MANIQA, ARNIQA, MUSIQ, FAST-VQA and timm are Apache-2.0. HyperIQA, LIQE, DBCNN, Re-IQA and DeQA-Score are MIT. CLIP-IQA and Q-Align are S-Lab (non-commercial), QualiCLIP is CC BY-NC 4.0, TReS is academic-only, and **pyiqa (IQA-PyTorch) itself is now PolyForm Noncommercial 1.0.0**.

### Cited Findings
**Pyiqa / IQA-PyTorch (the main toolbox)**
- The repo LICENSE file is the **PolyForm Noncommercial License 1.0.0**, "Copyright (c) 2022 Chaofeng Chen". The README also says the NTU S-Lab License applies to "applicable components" and ships a LICENSE-OpenAI-CLIP file. The GitHub sidebar showed an "MIT license" label that does not match the file, and the GitHub API reports `NOASSERTION`. — [LICENSE](https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/LICENSE); [repo](https://github.com/chaofengc/IQA-PyTorch)
- About 3.4k stars. The NR protocol trains on KonIQ-10k and tests on LIVE-C, KonIQ, TID2013 and SPAQ. Evaluation uses a single full-image input, with multi-patch testing only "when necessary". The efficiency benchmark uses 1080×800 inputs. The repo states that datasets are collected "for academic, research, and educational purposes" only. — [repo README](https://github.com/chaofengc/IQA-PyTorch)
- NR weight variants listed in the ModelCard ([ModelCard.md](https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/docs/ModelCard.md)):
  - `musiq` (KonIQ), `musiq-spaq`, `musiq-paq2piq`, `musiq-ava`
  - `topiq_nr` (KonIQ), `topiq_nr-flive`, `topiq_nr-spaq`, `topiq_nr-face`
  - `maniqa` (KonIQ), `maniqa-kadid`, `maniqa-pipal`
  - `tres`, `tres-flive`
  - `arniqa` (KonIQ) plus `-live/-csiq/-tid/-kadid/-clive/-flive/-spaq`
  - `qualiclip`, `qualiclip+` plus `-clive/-flive/-spaq`
  - `clipiqa`, `clipiqa+`, `clipiqa+_vitL14_512`, `clipiqa+_rn50_512`
  - `liqe`, `liqe_mix`
  - `qalign`, plus `qrealign-mini/-lite/-pro` (0.8B/4B/9B)
  - `dbcnn`, `hyperiqa`, `paq2piq`, `nima`, `cnniqa`, `wadiqam_nr`, `metaiqa`. The maintainers retrained these with their own weights because there are no official ones.
  - Classical (no backward pass): `niqe`, `brisque`, `piqe`, `ilniqe`, `nrqm`, `pi`
- The weights are hosted on Hugging Face. The README gives no license for the weights themselves. — [repo README](https://github.com/chaofengc/IQA-PyTorch)

**Upstream code licenses** (checked from the LICENSE files in each repo, Nov 2026)
- Permissive (Apache-2.0):
  - MANIQA — [IIGROUP/MANIQA](https://github.com/IIGROUP/MANIQA)
  - ARNIQA — [miccunifi/ARNIQA](https://github.com/miccunifi/ARNIQA)
  - MUSIQ, inside google-research — [google-research](https://github.com/google-research/google-research)
  - FAST-VQA/FasterVQA. Its `master` branch LICENSE is Apache-2.0, but the repo also contains an `S-Lab-LICENSE` (non-commercial), so it is ambiguous. — [FAST-VQA](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA)
  - VisualQuality-R1 — [TianheWu/VisualQuality-R1](https://github.com/TianheWu/VisualQuality-R1)
  - timm — [pytorch-image-models](https://github.com/huggingface/pytorch-image-models)
- Permissive (MIT):
  - HyperIQA — [SSL92/hyperIQA](https://github.com/SSL92/hyperIQA)
  - LIQE — [zwx8981/LIQE](https://github.com/zwx8981/LIQE)
  - DBCNN-PyTorch — [zwx8981/DBCNN-PyTorch](https://github.com/zwx8981/DBCNN-PyTorch)
  - Re-IQA — [avinabsaha/ReIQA](https://github.com/avinabsaha/ReIQA)
  - DeQA-Score — [zhiyuanyou/DeQA-Score](https://github.com/zhiyuanyou/DeQA-Score)
  - The Hugging Face model card for `q-future/one-align` is tagged MIT. — [HF one-align](https://huggingface.co/q-future/one-align)
- Non-commercial:
  - CLIP-IQA: S-Lab License 1.0, "use for non-commercial purpose" — [IceClear/CLIP-IQA](https://github.com/IceClear/CLIP-IQA)
  - Q-Align code: S-Lab License 1.0. This conflicts with the MIT tag on its HF weights. — [Q-Future/Q-Align](https://github.com/Q-Future/Q-Align)
  - QualiCLIP: CC BY-NC 4.0 — [miccunifi/QualiCLIP](https://github.com/miccunifi/QualiCLIP)
  - TReS: "Academic or non-profit organization noncommercial research use only" — [isalirezag/TReS](https://github.com/isalirezag/TReS)
- No LICENSE file found: CONTRIQUE, where the GitHub API returned `None` — [pavancm/CONTRIQUE](https://github.com/pavancm/CONTRIQUE). LoDa, DEIQT and UIQA could not be checked (GitHub API rate limit, no LICENSE at the guessed paths).

**Method key ideas** (primary papers)
- **DBCNN** (TCSVT 2020): two streams, a CNN pretrained on synthetic distortions plus a VGG pretrained on ImageNet, merged with bilinear pooling. — [arXiv 1907.02665](https://arxiv.org/abs/1907.02665)
- **HyperIQA** (CVPR 2020): a content-understanding hypernetwork generates the weights of the quality-prediction head. Multi-scale local features. Trains and tests on random 224 crops averaged over many patches. — [CVPR 2020 paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Su_Blindly_Assess_Image_Quality_in_the_Wild_Guided_by_a_CVPR_2020_paper.html)
- **PaQ-2-PiQ** (CVPR 2020, LIVE-FB, about 40k images plus 120k patches with patch-level MOS): region-based pooling produces local quality maps. This is the closest thing to "damage localised where it matters". — [arXiv 1912.10088](https://arxiv.org/abs/1912.10088)
- **MUSIQ** (ICCV 2021): a multi-scale patch transformer on native resolution and aspect ratio, with hash-based 2D spatial embedding and scale embedding. No fixed-size resize. — [arXiv 2108.05997](https://arxiv.org/abs/2108.05997)
- **TReS** (WACV 2022): CNN plus transformer, with a relative-ranking loss and a self-consistency loss under flips. — [arXiv 2108.06858](https://arxiv.org/abs/2108.06858)
- **MANIQA** (CVPRW 2022): ViT features, then transposed (channel) attention and Swin blocks for spatial attention. A **dual-branch head predicts a per-patch score and a per-patch weight**, and the final score is the weighted sum. It "ranked first place in the final testing phase" of the NTIRE 2022 NR track. — [arXiv 2204.08958](https://arxiv.org/abs/2204.08958)
- **CONTRIQUE** (TIP 2022): contrastive self-supervised learning, using synthetic distortion type and degree as pseudo-classes, then a linear regressor. — [arXiv 2110.13266](https://arxiv.org/abs/2110.13266)
- **CLIP-IQA / CLIP-IQA+** (AAAI 2023): zero-shot scoring with antonym prompt pairs ("Good photo."/"Bad photo."). CLIP-IQA+ fine-tunes the prompts. — [arXiv 2207.12396](https://arxiv.org/abs/2207.12396)
- **DEIQT** (AAAI 2023): data-efficient ViT IQA with an attention-panel decoder. — [arXiv 2212.00336](https://arxiv.org/abs/2212.00336)
- **QPT** (CVPR 2023): quality-aware contrastive pretraining on degradations. — [arXiv 2303.00521](https://arxiv.org/abs/2303.00521)
- **LIQE** (CVPR 2023): multitask CLIP over scene, distortion type and quality. — [arXiv 2303.14968](https://arxiv.org/abs/2303.14968)
- **Re-IQA** (CVPR 2023): MoCo-style quality-aware and content-aware encoders combined by linear regression. — [arXiv 2304.00451](https://arxiv.org/abs/2304.00451)
- **TOPIQ** (TIP 2024): top-down attention, where high-level semantics guide attention to low-level distortion features across a multi-scale ResNet-50 pyramid. — [arXiv 2308.03060](https://arxiv.org/abs/2308.03060)
- **LoDa** (CVPR 2024): a frozen ViT adapted with local-distortion CNN features through cross-attention. — [arXiv 2308.12001](https://arxiv.org/abs/2308.12001)
- **ARNIQA** (WACV 2024): self-supervised learning of a distortion manifold. Images with the same distortions are pulled together regardless of content. Linear regressor on top. — [arXiv 2310.14918](https://arxiv.org/abs/2310.14918)
- **QualiCLIP** (2024): a quality-aware CLIP trained without labels using synthetic degradation ranking. It was the best retrained baseline on UHD-IQA (test SRCC 0.770). — [arXiv 2403.11176](https://arxiv.org/abs/2403.11176); [AIM 2024 report](https://arxiv.org/abs/2409.16271)
- **Q-Instruct / Q-Align / OneAlign** (2023–24): large multimodal models (mPLUG-Owl2-based) taught to output discrete levels (excellent to bad). The score is the softmax-weighted level. OneAlign reaches SRCC/PLCC 0.941/0.950 on KonIQ and 0.932/0.935 on SPAQ. — [arXiv 2312.17090](https://arxiv.org/abs/2312.17090); [HF model card](https://huggingface.co/q-future/one-align); [Q-Instruct arXiv 2311.06783](https://arxiv.org/abs/2311.06783)
- **2025 LMM-based methods:**
  - DeQA-Score (CVPR 2025) regresses score distributions. — [arXiv 2501.11561](https://arxiv.org/abs/2501.11561)
  - VisualQuality-R1 uses RL fine-tuning of Qwen2.5-VL with reasoning-induced ranking. — [arXiv 2505.14460](https://arxiv.org/abs/2505.14460)
  - Q-ReAlign (0.8B/4B/9B) is in pyiqa. — [ModelCard](https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/main/docs/ModelCard.md)

### Inferences
- **LMM methods are impractical here.** Q-Align is about 7B, and Q-ReAlign starts at 0.8B to 9B. They run at 224 to 448 px internally, which is the downscaling regime where the label signal disappears. The Q-Doc evidence in section 2 also shows that LMMs are poor at judging document quality.
- **The most reusable ideas are structural, not the weights:**
  - MANIQA's per-patch score × weight head is learned attention pooling.
  - PaQ-2-PiQ shows that local quality maps work.
  - MUSIQ shows that native-resolution, multi-scale tokens work.
  - TOPIQ's idea of semantics guiding attention to low-level features matches the task's "text-ness guides where blur matters".
- KonIQ/SPAQ-trained weights encode a perceptual-MOS prior (colour, exposure, aesthetics), not text legibility. They are best used as **initialisations or extra feature inputs to compare in CV**, not as drop-in predictors.
- For a course competition, non-commercial licenses are probably acceptable in practice. Because the user prefers permissive licenses, the safest pretrained-IQA picks are MANIQA (Apache), ARNIQA (Apache), HyperIQA/DBCNN/LIQE/Re-IQA (MIT), and MUSIQ from google-research (Apache), loaded from upstream code rather than pyiqa.

### Gaps
- No license statement was found for the weights hosted by pyiqa on HF, or for the KonIQ/SPAQ/KADID datasets that the weights derive from.
- The licenses of LoDa, DEIQT and UIQA (the AIM 2024 winner) could not be verified, because the API was rate-limited and no LICENSE file was found at the guessed paths.
- When the pyiqa license changed to PolyForm was not established. Older pyiqa releases may carry a different license; check PyPI or the git history.
- KonIQ SRCC numbers for TOPIQ, LoDa and others were not re-verified in this pass; take them from the papers.

---

## 2. Do perceptual IQA models transfer to OCR-relevant (document) quality?

### Takeaway
Generic NR-IQA architectures do work on document-OCR quality **when retrained on OCR-labelled data**: SRCC of about 0.87–0.89 on SmartDoc-QA versus about 0.91 for a document-specific network. There is no evidence of good zero-shot transfer, and multimodal LLMs are poor zero-shot document-quality judges (SRCC ≤ 0.46). Document-specific methods share two ideas: score text-bearing patches only, and use a layout/text mask.

### Cited Findings
- **SmartDoc-QA** (Nayef et al., 2015/16): a benchmark of smartphone-captured documents with single and multiple distortions. The ground truth is objective OCR accuracy, released with OCR outputs and capture parameters. This is the closest public analogue to Snap or Retake. — [HAL hal-01319900](https://hal.archives-ouvertes.fr/hal-01319900)
- **DocIQ** (2025) benchmark, with every baseline retrained on each dataset. SRCC on SmartDoc-QA, character accuracy / word accuracy:
  - DBCNN 0.878 / 0.872
  - HyperIQA 0.883 / 0.856
  - MUSIQ 0.865 / 0.865
  - StairIQA 0.892 / 0.886
  - TReS 0.884 / 0.870
  - DocIQ 0.909 / 0.899

  On the subjective DIQA-5000 set the gap is larger, with DBCNN at only 0.54. — [arXiv 2509.17012](https://arxiv.org/html/2509.17012)
- DocIQ design:
  - Input 1600×1600, ResNet-50 (ImageNet).
  - A **dual-path downsampler**, where one path concatenates a **layout mask** (text/table/figure from a pretrained layout detector).
  - Multi-level feature fusion. Removing the fusion costs about 0.03 SRCC.
  - No code or license is stated. — [arXiv 2509.17012](https://arxiv.org/html/2509.17012)
- **Q-Doc** (Nov 2025) tests MLLMs zero-shot on SmartDoc-QA-derived quality levels (SRCC/PLCC):
  - DeepSeek-VL2 + CoT: 0.460 / 0.389 (best)
  - Co-Instruct: 0.384 / 0.269
  - GPT-4o: 0.132 / 0.061

  The authors' conclusion: LMMs show only "nascent" document-quality perception and misjudge distortion severity. — [arXiv 2511.11410](https://arxiv.org/html/2511.11410v1)
- **Kang et al. (2014)**, an early CNN DIQA: split the page into patches, **discard non-text patches using Otsu binarisation**, score each patch with a small CNN, and average to predict OCR accuracy. — [Buffalo record](https://researchconnect.buffalo.edu/en/publications/a-deep-learning-approach-to-document-image-quality-assessment/)
- A 2019 text-line method scores individual text lines with a CNN and aggregates them into a document score. — [arXiv 1906.01907](https://arxiv.org/pdf/1906.01907)
- A Siamese InceptionV3 approach reports SROCC 0.873 on SmartDoc-QA. — search-result snippet only, [article](https://jad.shahroodut.ac.ir/article_3804_611154ca49fd29a4e97a7a583d49ea9f.pdf) (not verified in full)

### Inferences
- For OCR-quality prediction the backbone choice matters less than (a) keeping fine detail at high resolution and (b) restricting or weighting the pooling to text regions. DocIQ at 1600 px with a layout mask beats generic IQA by about 0.02–0.03 SRCC.
- A cheap text mask without OCR fits the "no OCR at inference" rule. Options: Otsu/Sauvola binarisation, local variance or edge density, or a learned attention map. A small frozen text-detector backbone would also comply, but check the rules: it is "own frozen weights", but is it OCR-adjacent?
- KonIQ-pretrained IQA weights are probably worth little more than ImageNet weights for this label. The evidence is that every generic architecture lands within about 0.03 SRCC of the others once retrained.

### Gaps
- No paper was found reporting zero-shot or frozen-feature transfer of KonIQ-trained models (MUSIQ, TOPIQ, CLIP-IQA) to CER/OCR-accuracy prediction.
- No public result was found with RMSE on 1-CER specifically. The literature reports SRCC/PLCC.

---

## 3. High-resolution handling: UHD-IQA, fragments, tiling, MIL and pooling

### Takeaway
The AIM 2024 UHD-IQA challenge (4K photos, 50 GMAC budget) was won by models that **keep native-resolution detail through fragment / grid-mini-patch sampling**, combined with a downsampled global view. Fragment sampling (FAST-VQA) packs raw-resolution 32 px patches from a uniform grid into one small canvas. For a page with sparse text, it should be combined with text-aware patch selection and learned attention or top-k pooling, because damage only matters on text.

### Cited Findings
**UHD-IQA benchmark and challenge**
- UHD-IQA dataset: 6,073 UHD-1 (3840 px wide) photos, split 4,269 / 904 / 900. About 20 expert ratings per image, and "exclusive" test subsets from categories absent in training. Compute limit: < 50 GMACs per image. — [AIM 2024 report, arXiv 2409.16271](https://arxiv.org/html/2409.16271v1); [UHD-IQA benchmark arXiv 2406.17472](https://arxiv.org/abs/2406.17472)
- Final test results (RMSE / PLCC / SRCC / GMACs):

  | Team | RMSE | PLCC | SRCC | GMACs |
  |---|---|---|---|---|
  | **SJTU (1st)** | 0.0615 | 0.799 | 0.846 | 43.5 |
  | **SZU GS-PIQA (2nd)** | 0.0607 | 0.793 | 0.830 | 50.3 |
  | **CIPLAB (3rd)** | 0.0638 | 0.800 | 0.835 | 44 |
  | EQCNet | 0.0621 | 0.768 | 0.795 | 13.0 |
  | CLIP-IQA* | 0.0723 | — | 0.731 | — |
  | Baseline (MobileNetV3 on a 1280×720 resize) | 0.0733 | — | 0.746 | — |

  HyperIQA, retrained, scored the worst of the baselines (SRCC 0.553). — [AIM 2024 report](https://arxiv.org/html/2409.16271v1)
- **SJTU winner (UIQA)**: three separate Swin-T branches (AVA-pretrained), each fed a 480×480 input:
  - (1) a global downsample, for aesthetics and layout;
  - (2) a **fragment image built from 32×32 native-resolution patches sampled on a 15×15 grid**, for technical distortion;
  - (3) a centre/saliency crop.

  Features are concatenated into a 2-layer MLP. Loss is **MSE + fidelity (ranking) loss**. — [AIM report](https://arxiv.org/html/2409.16271v1); [arXiv 2409.00749](https://arxiv.org/abs/2409.00749); code [sunwei925/UIQA](https://github.com/sunwei925/UIQA)
- **GS-PIQA (2nd)**: Swin-B (ImageNet). Grid mini-patch sampling with a 16×16 grid of 24 px regions gives a 384×384 input. **Rank + PLCC loss**. **Averages 10 random samplings at inference**. Two-phase training, where phase 2 fine-tunes only the last layer. — [AIM report](https://arxiv.org/html/2409.16271v1)
- **CIPLAB (3rd)**: a ViT with large 224 px patches over MobileNetV3 features (ATTIQA-pretrained). **Multi-scale input** (full width, 1/4 width, 256 px). L1 loss. It ranked 2nd on the exclusive (out-of-distribution) split, suggesting it generalises better. — [AIM report](https://arxiv.org/html/2409.16271v1)
- Other entries:
  - NF-RegNet ensemble trained at three scales.
  - EQCNet: distillation from a VLM teacher, plus pseudo-labelling of the unlabelled validation set.
  - NF-RegNets also fine-tuned on pseudo-labelled validation data.

  Teams commonly used ensembles, distillation, multi-scale training and low-precision inference. — [AIM report](https://arxiv.org/html/2409.16271v1)

**Fragments (FAST-VQA / FasterVQA)**
- Grid Mini-patch Sampling keeps local quality by sampling patches at native resolution, and global quality through mini-patches on uniform grids. The patches are spliced into "fragments", and a Fragment Attention Network handles the discontinuities. The authors report about 10% better accuracy at 99.5% fewer FLOPs on 1080p video. — [arXiv 2207.02595](https://arxiv.org/abs/2207.02595)
- Repo configurations are listed as spatial fragments 7×32 (B) and 4×32 (M), i.e. a 7×7 grid of 32 px patches giving 224 px. FAST-VQA-B is 279 GMACs, FasterVQA 69 G, FAST-VQA-M 46 G. — [FAST-VQA repo](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA)

**MIL / attention pooling / patch selection** (general high-res literature)
- **Attention-based deep MIL** (Ilse et al., ICML 2018): a bag of instance embeddings is pooled by a learned attention a_k ∝ exp(wᵀ tanh(V h_k)). The **gated variant** multiplies in sigmoid(U h_k). The attention weights are interpretable. — [arXiv 1802.04712](https://arxiv.org/abs/1802.04712)
- **CLAM** (Lu et al., 2021) uses gated attention MIL on gigapixel slides, with instance-level clustering. — [arXiv 2004.09666](https://arxiv.org/abs/2004.09666)
- **Iterative Patch Selection (IPS)** (ICLR 2023): a cross-attention transformer picks the top-M salient patches and aggregates them. Memory is decoupled from image size; the authors report about 5 GB at batch 16 for a 16-gigapixel image. — [arXiv 2210.13007](https://arxiv.org/abs/2210.13007)
- **Attention sampling** (Katharopoulos & Fleuret, ICML 2019): a low-res attention map is used to sample high-res patches, giving an unbiased estimator for megapixel images. — [arXiv 1905.03711](https://arxiv.org/abs/1905.03711)
- **GeM pooling** (Radenović et al.): a learnable power mean, (mean x^p)^(1/p), that interpolates between average (p=1) and max (p→∞) pooling. — [arXiv 1711.02512](https://arxiv.org/abs/1711.02512)
- MANIQA's patch-weighted head is a learned attention pooling inside IQA. — [arXiv 2204.08958](https://arxiv.org/abs/2204.08958)

### Inferences
- **Fragments without text-awareness are risky here.** A uniform 15×15 grid on a page samples many margin patches with zero CER impact, which dilutes the signal. Variants worth trying:
  - (a) **text-biased fragment sampling**: sample patch centres from a cheap text-likelihood map (local variance, Sauvola foreground density) computed on a low-res copy;
  - (b) dense native-resolution tiling of the page (e.g. 2048 px split into 256 px tiles gives 8×6 = 48 tiles), scoring each tile with a shared CNN and aggregating with gated-attention MIL or score×weight pooling (MANIQA-style);
  - (c) an IPS-like top-k selection.
- **The label is roughly an average of character errors over all text**, so the ideal pooling is close to a *text-mass-weighted mean* of per-tile error. Two concrete heads:
  - two outputs per tile, q_k (local 1-CER) and w_k (text amount ≥ 0, softplus), with prediction = Σ w_k q_k / Σ w_k. This is MANIQA's head, interpretable as text-weighted.
  - "Damage where text is" also suggests that max or top-k terms help, because one smeared paragraph can dominate. Mean + top-k (or GeM with learnable p) should be compared in CV.
- Fragment and tile training also gives strong augmentation (new random patches every epoch), which matters with only 60 distinct pages.
- TTA: averaging several random fragment or tile samplings at inference (GS-PIQA averaged 10) is cheap and reduces variance.

### Gaps
- No published fragment or MIL results on document or OCR targets were found.
- The challenge report does not give ablations isolating how much the fragment branch adds over the downsampled branch for UIQA. This may be in arXiv 2409.00749's full text, which was not read.

---

## 4. Multi-scale input: low-res global view + high-res local tiles (two-branch)

### Takeaway
The top three UHD-IQA entries were all multi-view, combining a global downsample with native-resolution fragments, crops, or multi-scale inputs. DocIQ also fuses multi-level features and a layout mask. A two-branch design fits this task naturally:
- the **global branch** (about 384–512 px) sees page layout, crop and cut-off, shadows, perspective, and where the text is;
- the **local branch** (native-resolution tiles or fragments) sees blur and stroke sharpness.

### Cited Findings
- UIQA (1st): separate Swin-T branches for downsample, fragment and crop, concatenated into an MLP. — [arXiv 2409.00749](https://arxiv.org/abs/2409.00749); [AIM report](https://arxiv.org/html/2409.16271v1)
- CIPLAB (3rd): multi-scale inputs (full, 1/4, 256 px) and the best generalisation to unseen categories. — [AIM report](https://arxiv.org/html/2409.16271v1)
- MUSIQ: a native-resolution full image plus aspect-preserving downscaled versions as one multi-scale token sequence, with scale embeddings. — [arXiv 2108.05997](https://arxiv.org/abs/2108.05997)
- DocIQ: a dual-path downsampler (plain + layout-mask path) and multi-level fusion at 1600 px. — [arXiv 2509.17012](https://arxiv.org/html/2509.17012)
- TOPIQ: high-level semantic features guide attention over low-level distortion features ("top-down"). — [arXiv 2308.03060](https://arxiv.org/abs/2308.03060)
- Attention sampling: a low-res view decides where to sample high-res patches. — [arXiv 1905.03711](https://arxiv.org/abs/1905.03711)

### Inferences
- Suggested architecture (cost about 1.5–2× the current single-branch model):
  - **Global**: a ResNet-18/34 or EfficientNet-B0 at about 448 px on the whole page. It produces a global embedding g and a coarse spatial attention/text map A (e.g. 14×14).
  - **Local**: a shared CNN on N native-resolution tiles (e.g. 32–64 tiles of 192–256 px, chosen by A or by a text-likelihood heuristic). It outputs per-tile embeddings h_k.
  - **Fusion**: attention-MIL over h_k, conditioned on g (TOPIQ-style top-down gating: w_k = f(h_k, g)). Concatenate with g and regress through a sigmoid to [0, 1].
- The global branch can also take cheap hand-crafted extras, e.g. a Laplacian-variance map or text-density map as an extra channel (DocIQ's layout-mask idea, without OCR).
- Because CER is a page-level ratio, the global branch is also where to learn effects like "half the page is cut off". The local branch cannot see those.

### Gaps
- No direct evidence was found on whether a learned or a heuristic text map works better for guiding tile selection on document photos.

---

## 5. Practical compute: 1024–1536 px on a 12 GB laptop GPU or Kaggle T4/P100

### Takeaway
Activation memory grows with pixel count: 1536² is 4× 768², and 2048×1536 is about 5.3×. Three techniques keep single-image training at 1024–1536 px feasible on 12–16 GB: AMP (fp16/bf16), timm's `set_grad_checkpointing()`, and channels_last. **Tiling, fragments and MIL are the more scalable route**: memory is set by the number of tiles, not image size, and the tile count can be subsampled during training.

### Cited Findings
- timm (Apache-2.0) supports gradient checkpointing for its model families (ResNet, ConvNeXt, EfficientNet, ViT/Swin) through `model.set_grad_checkpointing()`. — [timm repo](https://github.com/huggingface/pytorch-image-models)
- Gradient checkpointing trades about one extra forward pass for O(√n) activation memory. — [Chen et al. 2016, arXiv 1604.06174](https://arxiv.org/abs/1604.06174)
- IPS shows memory can be fully decoupled from input size by running non-selected patches without gradients. — [arXiv 2210.13007](https://arxiv.org/abs/2210.13007)
- UHD-IQA entries ran 4K photos within 50 GMACs by using fragments (480×480 or 384×384 canvases), not full-resolution convolutions. — [AIM report](https://arxiv.org/html/2409.16271v1)

### Inferences (engineering estimates, not measured; verify locally)
- Scaling from the known-good ResNet-18 at 768 px: activations grow about 4× at 1536 and about 7× at 2048. ConvNeXt-T and EfficientNet-B3 have several times ResNet-18's activation footprint per pixel at high resolution. Expect batch 1–4 at 1536 px with AMP + checkpointing on 12 GB. Use gradient accumulation to an effective batch of 16–32, and replace BatchNorm with frozen BN or GroupNorm (or keep BN in eval mode) when the micro-batch is ≤ 4.
- T4 (16 GB, fp16 tensor cores, no bf16) and P100 (16 GB, no tensor cores, so fp16 AMP gives little speedup): use fp16 AMP with a GradScaler on the T4. On the P100, prefer smaller models or tiles.
- Tile-based recipe:
  - train with a random subset of about 16–24 text-biased tiles per image (micro-batch of 2 images = 32–48 tiles of 256²; roughly a 1–1.5 MP forward);
  - infer with all tiles under no_grad.
  - This keeps full native resolution and gives augmentation for free.
- Decode and resize cost: 2048 px JPEG decoding is CPU-bound. Pre-cache images at the working resolution (e.g. 1536 or native) as uint8 numpy/PNG, or use DALI/torchvision.io GPU decode.
- Since the test images (unlabelled) are allowed for training-time unsupervised use, self-supervised or contrastive pretraining of the tile encoder on train+test tiles (CONTRIQUE/ARNIQA-style: same-distortion-different-content positives) is feasible at tile scale.

### Gaps
- No published memory benchmarks for ConvNeXt or EfficientNet at 1536 px on 12 GB were found in this pass. Measure with `torch.cuda.max_memory_allocated()`.

---

## 6. NTIRE / AIM / CVPR IQA challenge winning tricks (2022–2025)

### Takeaway
The recurring winning recipe has four parts:
- (1) a strong pretrained transformer or CNN backbone, often several and ensembled;
- (2) a **loss mixing an absolute-error term (MSE/L1) with a correlation or ranking term** (PLCC, rank, fidelity);
- (3) multi-view or multi-scale inputs;
- (4) **TTA by averaging multiple crop or fragment samplings**.

Pseudo-labelling unlabelled validation or test images and two-stage fine-tuning also appear.

### Cited Findings
- **NTIRE 2022 Perceptual IQA (PIPAL, GAN-distorted images)** had an NR track (Track 2), with 179 registered and 8 final teams. — [Gu et al., arXiv 2206.11695](https://arxiv.org/abs/2206.11695). MANIQA ranked first in Track 2. — [arXiv 2204.08958](https://arxiv.org/abs/2204.08958). MSTRIQ, a Swin-based multi-stage fusion entry, reports 2nd place with a main score very close to the top. — [arXiv 2205.10101](https://arxiv.org/pdf/2205.10101)
- **AIM 2024 UHD-IQA**:
  - Winner: MSE + fidelity loss.
  - 2nd: Rank + PLCC loss, 10-sample TTA, last-layer fine-tune phase.
  - 3rd: L1 loss with multi-scale input.
  - Others: ensembles, KD from VLM teachers, pseudo-labelled validation data.

  — [arXiv 2409.16271](https://arxiv.org/html/2409.16271v1)
- **NTIRE 2025 XGC (video/talking-head QA)**:
  - UGC-video track champion SLCV used an ensemble of InternVL2.5-1B and 2B.
  - Runner-up SJTU-MoE-AI optimised **PLCC loss + MAE loss** "to improve both the precision and monotonicity".

  — [arXiv 2506.02875](https://arxiv.org/html/2506.02875v1)
- NTIRE 2025 Short-form UGC VQA report. — [arXiv 2504.13131](https://arxiv.org/html/2504.13131v1). Details not extracted in this pass.

### Inferences
- **These challenges rank on correlation (SRCC/PLCC); Snap or Retake ranks on RMSE.** Correlation losses help ordering but can mis-scale predictions. Keep MSE (or Huber) as the primary term and add a small PLCC/rank term (e.g. 0.1–0.3 weight). Then **post-hoc calibrate** with an isotonic or linear map fitted on OOF predictions. Validate both in grouped CV (group by page *and* phone).
- The output range is bounded, with probably many labels near 1.0. A sigmoid output, plus clipping or isotonic calibration, avoids RMSE penalties from predictions out of range.
- Pseudo-labelling the 1,628 unlabelled test photos is common in winning UHD-IQA entries and fits the competition rules (unsupervised or self-training use of test images). Be cautious: with unseen pages and phones, use confident or ensemble-averaged pseudo-labels and check against grouped CV.
- Ensembles of diverse inputs (different resolutions, global vs tile views) are the most consistent "free" gain across all these reports.

### Gaps
- The full NTIRE 2022 Track 2 table and the NTIRE 2025 UGC-VQA methods were not extracted.
- No NTIRE 2023 or 2024 image (not video) NR-IQA challenge report was retrieved. The 2024 NTIRE entries were mainly video and portrait quality, and were not verified here.

---

## Actionable takeaways for Snap or Retake (ranked by expected impact ÷ effort)

1. **Native-resolution tiles with text-weighted attention-MIL pooling (high impact, medium effort).**
   - Tile the page at native or near-native resolution (e.g. long side 1536–2048, 256 px tiles), using a shared ImageNet ResNet-18/34 or EfficientNet-B0 from timm (Apache-2.0).
   - Per tile, predict q_k (local quality) and w_k (softplus weight, MANIQA-style), or use gated attention (Ilse et al.).
   - Prediction = Σw·q/Σw, optionally concatenated with a top-k/GeM term.
   - Train on a random subset of about 16–32 tiles per image and infer on all tiles.

   This directly encodes "damage only matters where text is". It removes the 768 px cap and adds per-epoch augmentation. Sources: [Ilse 1802.04712](https://arxiv.org/abs/1802.04712), [MANIQA 2204.08958](https://arxiv.org/abs/2204.08958), [IPS 2210.13007](https://arxiv.org/abs/2210.13007).
2. **Text-biased patch sampling (high impact, low effort).**
   - Compute a cheap text-likelihood map on a 512 px copy (Sauvola/Otsu foreground density, local variance or edge density; no OCR).
   - Sample tiles or fragments in proportion to it, and/or feed it as w_k priors.
   - Kang et al.'s Otsu filtering of non-text patches is the precedent.

   Sources: [Kang 2014](https://researchconnect.buffalo.edu/en/publications/a-deep-learning-approach-to-document-image-quality-assessment/), [DocIQ layout mask](https://arxiv.org/html/2509.17012).
3. **Two-branch global + local model (medium-high impact, medium effort).**
   - Add a 384–512 px whole-page branch for crop/shadow/layout, plus the native-resolution tile branch.
   - Fuse them by concatenation, or let g gate the tile attention (TOPIQ-style).

   This mirrors all top-3 UHD-IQA solutions. Sources: [UIQA](https://arxiv.org/abs/2409.00749), [AIM report](https://arxiv.org/html/2409.16271v1).
4. **Fragment input as a cheap single-network alternative (medium impact, low effort).**
   - Build a 512×512 (or 768×768) canvas of 32–64 px native-resolution patches from a grid, preferably jittered and text-biased, and feed it to the existing ResNet-18 pipeline unchanged.
   - Resample every epoch, and average about 8–10 samplings at test time.

   Sources: [FAST-VQA 2207.02595](https://arxiv.org/abs/2207.02595), GS-PIQA's 10-sample TTA ([AIM report](https://arxiv.org/html/2409.16271v1)). Caveat: losing spatial context may hurt global effects, which the two-branch design (item 3) fixes.
5. **Loss and calibration for RMSE (medium impact, very low effort).**
   - Use a sigmoid output and an MSE/Huber loss plus a 0.1–0.3 × PLCC or rank term.
   - Fit isotonic or linear calibration on grouped-CV OOF predictions, and clip to [0, 1].

   Source: challenge losses in the [AIM report](https://arxiv.org/html/2409.16271v1) and [NTIRE 2025 XGC](https://arxiv.org/html/2506.02875v1).
6. **Ensemble and TTA across views and resolutions (medium impact, low effort once 1–4 exist).**
   - Average models at 768, 1024 and 1536 px, tile-MIL and fragment models, and 2–3 seeds or folds.
   - Add flip TTA, but note that horizontal flips of text are fine for blur statistics.

   Source: ensembles are used by most UHD-IQA entries ([AIM report](https://arxiv.org/html/2409.16271v1)).
7. **Higher resolution for the current single CNN, via AMP + gradient checkpointing + channels_last (medium impact, low effort, compute-bound).**
   - Try 1024 and 1280 px with timm `set_grad_checkpointing()`, frozen BN or GroupNorm, and grad accumulation.
   - This is the quickest check of whether more resolution still helps beyond 768.

   Source: [timm](https://github.com/huggingface/pytorch-image-models), [Chen 2016](https://arxiv.org/abs/1604.06174).
8. **Self-supervised tile pretraining on train + test images (uncertain impact, medium-high effort).**
   - Use CONTRIQUE/ARNIQA-style contrastive learning on synthetic blur/JPEG/noise applied to text tiles (positives = same degradation, different content), or pseudo-labelling the test set with the CV ensemble.
   - This is allowed by the rules and was used by UHD-IQA entries (pseudo-labels).

   Sources: [ARNIQA 2310.14918](https://arxiv.org/abs/2310.14918) (Apache-2.0), [CONTRIQUE 2110.13266](https://arxiv.org/abs/2110.13266) (no license file found), [AIM report](https://arxiv.org/html/2409.16271v1).
9. **Pretrained IQA weights as initialisation or feature extractors (low-medium impact, low effort, license-sensitive).**
   - Try MANIQA (Apache-2.0) or HyperIQA/DBCNN/LIQE (MIT) features, or MUSIQ (Apache-2.0, google-research), as an extra branch or init.
   - Expect a small gain at best: DocIQ shows retrained generic IQA models all land at SRCC 0.86–0.89 on OCR labels.
   - Avoid the pyiqa package (PolyForm Noncommercial), CLIP-IQA and Q-Align code (S-Lab NC), QualiCLIP (CC BY-NC) and TReS (academic-only) if permissive licensing matters.
10. **Skip LMM-based IQA (Q-Align, Q-ReAlign, VisualQuality-R1, DeQA-Score).** It is too heavy for offline inference, works at low internal resolution, and has poor zero-shot document-quality correlation (best SRCC 0.46 on SmartDoc-QA, [Q-Doc](https://arxiv.org/html/2511.11410v1)).
