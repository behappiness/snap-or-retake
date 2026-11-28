# High-resolution ViT fine-tuning on small data and commercially licensed backbones for fine text-stroke detail

Context: we regress OCR usability (1 - CER) from one phone photo of an A4 page (long side 2048 px, strokes a few px wide). We have 1841 photos of 60 pages. The current best is DINOv2-B/14-reg at 644 px, letterboxed, with avg+max token pooling. Two results matter most below. Going to 868 px gave nothing, and ViT-L was no better than ViT-B. Both suggest that resizing the whole page (and the downsampling that comes with it) is the bottleneck, not model capacity.

## Q1. Native aspect ratio / variable resolution (NaFlex, NaViT, FlexiViT, patch-n-pack, timm support) and whether keeping the aspect ratio helps fine-grained tasks

### Takeaway
timm's `NaFlexVit` (SigLIP2 NaFlex) is the ready-made way to train on variable resolution and aspect ratio. It can also load existing ViTs with `use_naflex=True`. MUSIQ showed that keeping the aspect ratio and feeding the full-resolution image both give measurable IQA gains. NaViT showed that variable-resolution packing plus token dropping is compute-efficient and copes well with resolution changes. For portrait A4 pages, letterboxing to a square wastes about 30% of the tokens on grey padding (A4 is 1:1.414). Native-aspect patching recovers those tokens for page content.

### Cited Findings
- SigLIP 2 ships a NaFlex variant that "supports multiple resolutions and preserves the native image aspect ratio". The fixed-resolution variant is a standard ViT with learned positional embeddings. — [SigLIP 2 paper, arXiv 2502.14786](https://arxiv.org/html/2502.14786v1)
- The timm checkpoint `timm/ViT-SO400M-16-SigLIP2-naflex` uses timm's NaFlexViT. It runs either with fixed-size preprocessing (default 384x384) or with the native NaFlex variable-aspect patch pipeline (default eval: 576 tokens at patch 16). — [HF model card](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-naflex)
- The timm changelog lists NaFlexViT support for NaFlex variable aspect and resolution (SigLIP-2), FlexiViT variable patch size, and NaViT fractional/factorized position embeddings. Existing ViT models load into it with `use_naflex=True` in `create_model`. `train.py`/`validate.py` take `--naflex-loader`, which must be used with a NaFlexVit model. Later releases added SigLIP-2 NaFlex weights and RoPE support for NaFlexViT. — [timm GitHub README / What's New](https://github.com/rwightman/timm); [timm changelog](https://huggingface.co/docs/timm/v1.0.28/changes.md)
- Ross Wightman's write-up describes how the timm NaFlex pipeline works:
  - Sequence-oriented transforms constrain image sizes to target sequence lengths.
  - The loader picks a sequence length and batch size per step. Batch size grows as sequence length shrinks, to keep the GPU busy.
  - It supports variable batch sizes per step and gradient scaling.
  - It has improved position-embedding interpolation.
  - It was labelled "alpha", with distributed support not yet well tested (April 2025).
  — [HF blog: NaFlex in timm](https://huggingface.co/blog/rwightman/timm-naflex)
- NaViT (patch n' pack):
  - It packs images of arbitrary resolution and aspect ratio into sequences. Padding is typically under 2% of tokens.
  - It matches the best ViT with about 4x less compute, and NaViT-L/16 processes about 5x more training images in the same budget.
  - At equal FLOPs, mixed-resolution training matched or beat fixed-resolution training in every case tested.
  - A NaViT fine-tuned on variable resolutions (64-512) matched one fine-tuned at a single resolution, and both clearly beat single-resolution ViT.
  - NaViT fine-tuned at resolution 64 still performed well when evaluated at higher resolutions.
  - On ADE20k, NaViT-L/16 at R=384 beat ViT-L/16 at R=512 and ran about twice as fast.
  — [NaViT, arXiv 2307.06304](https://arxiv.org/html/2307.06304)
- NaViT position embeddings: factorized x/y embeddings combined additively beat the standard ViT baseline and Pix2struct-style learned 2D embeddings. The 2D version struggled to generalize to higher resolutions. Fractional coordinates hide the aspect ratio. — [NaViT](https://arxiv.org/html/2307.06304)
- MUSIQ (IQA) on aspect ratio and native resolution:
  - On AVA, aspect-ratio-preserving (ARP) multi-scale input (512,384,224) gave SRCC 0.712 vs 0.706 for square resizing.
  - ARP with the full-resolution image plus (384,224) gave 0.726 / PLCC 0.738.
  - A hash-based 2D spatial embedding (0.726) beat none (0.704) and fixed-length (0.707).
  — [MUSIQ, arXiv 2108.05997 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2108.05997)
- MUSIQ, PaQ-2-PiQ full-size test (SRCC/PLCC), single scales and combinations:

  | Input scales | SRCC / PLCC |
  |---|---|
  | 224 | 0.600 / 0.667 |
  | 384 | 0.618 / 0.695 |
  | 512 | 0.620 / 0.691 |
  | full | 0.640 / 0.721 |
  | full + 384 + 224 | 0.646 / 0.739 |
  | average ensemble of separate full / 224 / 384 models | 0.640 / 0.710 |

  Fusing the scales in one model beat ensembling separate models. On KonIQ, the patch budget taken from the full-size image mattered: 128 patches gave SRCC 0.876, 256 gave 0.906, 512 gave 0.916. — [MUSIQ (ar5iv)](https://ar5iv.labs.arxiv.org/html/2108.05997)
- C-RADIO models also accept arbitrary, non-square input sizes. Dimensions must be multiples of `min_resolution_step`, and `get_nearest_supported_resolution(h, w)` returns the nearest valid size. The README reports better zero-shot classification when only the smaller dimension is fixed. — [NVlabs/RADIO README](https://github.com/NVlabs/RADIO)

### Inferences
- In our current setup, a 644x644 letterbox of an A4 portrait page puts only about 644x455 px of page content on the grid. NaFlex, or simply a non-square 644x910 input, would give about 41% more pixels per stroke at the same token count as a 768x768 square. DINOv2 needs position-embedding interpolation for non-square grids, and timm already handles this (`dynamic_img_size=True`). DINOv3 and EVA-02 use RoPE, which handles non-square grids more naturally.
- The 868 px result (−0.001) suggests that plain upscaling of the global view is saturating. MUSIQ's evidence points to adding a native-resolution view alongside the global view (Q3) rather than making the single global view larger.
- NaViT's finding that low-resolution fine-tuning transfers to high-resolution evaluation supports a curriculum: train most epochs at about 448-518, then run a short phase at the target resolution (a FixRes-style final phase).

### Gaps
- We found no published head-to-head on document or text-legibility regression comparing letterboxing with native aspect ratio. MUSIQ's ARP gain was measured on aesthetics (AVA), not technical quality.
- We did not fetch the FlexiViT paper itself. Its claims (patch-size randomisation, ability to run at patch 8 for finer detail) are unverified here.
- We did not verify the original FixRes (Touvron et al. 2019) numbers in this session.
- NaViT gives no token-dropping results for the fine-tuning stage.

## Q2. Token dropping / patch dropout and resolution curriculum to afford higher resolution

### Takeaway
Random patch dropout during fine-tuning is the best-sourced way to buy resolution within a fixed memory budget. PatchDropout reports at least 50% FLOPs/memory savings on ImageNet and 5x on high-resolution medical images, with equal or better accuracy. NaViT shows that a drop rate scheduled to decrease over training beats a constant rate. For our task, quality cues are spread across the whole page and are fairly redundant, which suits dropout. We should train with 50-75% of tokens dropped at about 1000-1288 px, then evaluate (and optionally fine-tune briefly) with all tokens kept.

### Cited Findings
- PatchDropout (Liu et al., WACV 2023) randomly drops input patches while training standard ViTs at high resolution:
  - It cuts FLOPs and memory by at least 50% on ImageNet-class datasets, and the savings grow with image size.
  - On the high-resolution medical dataset CSAW, it gives a 5x reduction in compute and memory along with a performance boost.
  - The authors frame it as a way to trade off resolution, hyperparameters and model size under a fixed budget.
  — [arXiv 2208.07220](https://arxiv.org/abs/2208.07220)
- FLIP randomly masks out and removes a large share of image patches during CLIP training. On 400M pairs it improves both accuracy and speed over the no-masking baseline. — [FLIP, arXiv 2212.00794](https://arxiv.org/abs/2212.00794)
- NaViT token-dropping details:
  - With packing, the drop rate can vary per image ("continuous token dropping"). Beta-distributed rates beat a constant rate.
  - Resolution-dependent rates (mean drop about 0.5, scaled with sequence length) improve further.
  - A schedule that decreases the rate over training (sigmoid from 0.8 to 0.2) improved ImageNet 10-shot accuracy at the same budget. Increasing the rate over training hurt.
  — [NaViT](https://arxiv.org/html/2307.06304)
- In timm, `NaFlexVit` is the model class that has the variable sequence-length machinery. — [timm changelog](https://huggingface.co/docs/timm/v1.0.28/changes.md)

### Inferences
- With ViT-B at patch 14, a 1288x910 portrait input has 92x65 = 5980 tokens. At 75% dropout, about 1500 tokens remain, which is close to the cost of today's 46x46 = 2116 run. That would give about 2x the linear resolution of the current run per stroke. Use a schedule that decreases the drop rate and a final epoch with no dropout, so train and test statistics match (FixRes-like).
- Dropout interacts with max-pooling (max over a random subset at train time vs all tokens at test time), so the train/test pooling statistics shift. Fix this with a short no-drop fine-tune, or switch to attention/GeM pooling.
- timm's ViT also has a `patch_drop_rate` argument (`PatchDropout` module), which lets this be tested with no code beyond a flag. We believe this from timm's source but did not cite it here, so check it locally.

### Gaps
- FLIP's exact masking ratios (50%/75%) and its "unmasked tuning" result were not confirmed from the fetched abstract.
- PatchDropout's per-ratio accuracy tables were not extracted.
- We found no study of patch dropout specifically for regression or IQA targets.

## Q3. Multi-crop / global+local fusion, especially Grid Mini-patch Sampling (fragments), for high-resolution quality assessment

### Takeaway
This is the strongest lever for our problem. Fragments keep native-resolution blur, noise and stroke cues at a fixed small input size. In the AIM 2024 UHD-IQA winner, a fragments branch alone beat a resized-image branch by +0.070 SRCC, and fusing fragments with a resized global view gave +0.090 over the resized view alone. SAMA shows that adding a coarser scale to the fragments improves further.

### Cited Findings
- FAST-VQA introduced Grid Mini-patch Sampling (GMS): raw-resolution mini-patches sampled on a uniform grid and spliced into "fragments". It argues that resize and crop discard quality information. On 1080P video it reports about 10% better accuracy than the prior state of the art with 99.5% fewer FLOPs. — [FAST-VQA, arXiv 2207.02595](https://arxiv.org/abs/2207.02595)
- UHD-IQA (AIM 2024 challenge winner, arXiv 2409.00749): the model has three Swin-T branches with unshared weights.
  - Aesthetic branch: shorter side resized to 512, then a 480x480 crop.
  - Distortion branch: a 15x15 grid with one 32x32 mini-patch per cell, assembled into a 480x480 fragment image.
  - Saliency branch: a 480 centre crop.

  Validation SRCC by branch combination:

  | Branches | SRCC |
  |---|---|
  | Aesthetic (resized) only | 0.721 |
  | Fragments only | 0.791 |
  | Saliency only | 0.696 |
  | Aesthetic + fragments | 0.811 |
  | All three | 0.817 |

  On test it reached SRCC 0.846 / PLCC 0.798, vs QualiCLIP's 0.770, at 43.5 GMACs vs 211-901 for the competing methods. — [arXiv 2409.00749](https://arxiv.org/html/2409.00749v1)
- SAMA (Scaling and Masking) builds a multi-scale pyramid, samples grid fragments at each scale, and interleaves them with a mask into the same input size. On Swin at 256 px (SRCC/PLCC):
  - KonIQ: 0.923/0.934 (fragments) → 0.930/0.942 (SAMA window mask)
  - SPAQ: 0.908/0.911 → 0.925/0.929
  - VQA on LSVQ-1080p: 0.766 → 0.782 SRCC

  The authors argue fragments alone burden the model with inferring global semantics. — [SAMA, arXiv 2401.02614](https://arxiv.org/html/2401.02614v1)
- MUSIQ: fusing the full-resolution image with 384 and 224 scales in one transformer gave SRCC 0.646 / PLCC 0.739 on PaQ-2-PiQ. Single scales scored lower (224: 0.600, full: 0.640), and an average ensemble of the per-scale models scored 0.640/0.710. — [MUSIQ](https://ar5iv.labs.arxiv.org/html/2108.05997)
- HRIQ (1120 images at 2880x2160 with lab MOS) argues that resizing changes perceived quality, so BIQA models trained on low-resolution databases may fail on high-resolution images. — [arXiv 2401.16087](https://arxiv.org/abs/2401.16087)

### Inferences
- Concrete recipe for our task, a two-view DINOv2-B with shared weights:
  - **Global view:** the current 644 px page view (or a native-aspect view).
  - **Fragment view:** for example a 23x23 grid of 28x28 native-resolution mini-patches (= 644x644, the same token count), taken from the 2048 px original. Mini-patch sizes should be multiples of the patch size (14 for DINOv2), so each patch token sees only one fragment.
  - **Fusion:** concatenate pooled features, or concatenate token sequences with a view embedding, as MUSIQ does with its scale embedding.
  - **Training:** re-sample fragment positions randomly at each training step (augmentation). At test time, average over several fragment samplings (per-image TTA, which our rules allow).
- Our earlier failure with 384 px tiles + gated-attention MIL (ConvNeXt-T) is different from fragments. MIL over large tiles loses the global layout and each instance sees little context. Fragments give dense, uniform coverage of the whole page at native resolution in a single forward pass. The fusion results above (UHD-IQA, SAMA) show that a global view should be kept alongside.
- Fragments drop the page-layout context between mini-patches. Text-region coverage could be improved by biasing the grid sampling towards non-background cells, using simple image statistics rather than a text detector, which our rules forbid.

### Gaps
- We did not fetch the TOPIQ, LIQE, Q-Align, DEQA-Score, FasterVQA or DOVER papers. Their benchmark numbers are not included here, and none is known (from these sources) to target native-resolution fine detail as directly as GMS.
- We did not fetch LLaVA-NeXT AnyRes tiling details in this session.
- We found no study applying fragments to document or text-legibility quality.

## Q4. PEFT (LoRA/DoRA/adapters) vs full fine-tuning on small data for regression and domain shift

### Takeaway
There is IQA-specific evidence that LoRA beats both a frozen backbone and full fine-tuning: rank-4 LoRA on SigLIP2 in a 2025 NR-IQA study. Evidence that PEFT reliably generalises better under domain shift is mixed and mostly comes from classification. With only 60 distinct pages, LoRA (or partial fine-tuning of attention only) is worth testing against our full fine-tune with layer decay of 0.75.

### Cited Findings
- Yadav et al. (WACV 2026) fine-tuned all backbones with rank-4 LoRA plus a 3-layer MLP head at 512x512. In their SigLIP2 ablation (Table S1), frozen and full fine-tuning both scored lower on average than LoRA. — [arXiv 2509.17374](https://arxiv.org/html/2509.17374v2)
- The same paper reports that replacing the head's first LeakyReLU with a Sigmoid helps on authentic-distortion sets: SigLIP2 KonIQ 0.932 → 0.938 and CLIVE 0.875 → 0.909. It hurts on synthetic distortions (KADID). A learnable gated mix keeps the low-data gain. — [arXiv 2509.17374](https://arxiv.org/html/2509.17374v2)
- Full fine-tuning on small data can reduce OOD robustness, more so for models pretrained on larger and richer data. — [arXiv 2410.21582](https://arxiv.org/pdf/2410.21582v3)
- LoRA is not automatically more robust. In a CLIP study, rank-128 LoRA showed degradation similar to full fine-tuning. — [arXiv 2501.15377](https://arxiv.org/html/2501.15377v1)
- On ViT-B/16 (IN-21k), fine-tuning only attention or only the FFN generally gave better robustness and OOD results (ImageNet-A/R/C) than full fine-tuning. — [arXiv 2312.15681](https://arxiv.org/pdf/2312.15681)

### Inferences
- LoRA also cuts optimizer-state memory, which can be put towards resolution or token count. That combines well with Q2 and Q3.
- Our layer-decay-0.75 full fine-tune is already a "soft PEFT". Expected gains from LoRA are modest. The cheapest test: LoRA r=8-16 on qkv+proj, with the head plus final norm fully trained, on the same GroupKFold-by-page splits.

### Gaps
- We found no direct study of LoRA vs full fine-tuning for ViT regression under domain shift. DoRA and adapters were not covered by the sources we found.

## Q5. Backbone licence status and fit (with timm/HF names)

### Takeaway
Under a strict Apache/MIT/BSD-only rule, the cleanest candidates are:
- SigLIP2 (Apache-2.0)
- EVA-02 (MIT)
- Perception Encoder (Apache-2.0 on its HF card)
- DiT (MIT, document-pretrained)
- ConvNeXt V2 (licence conflict, see the table)
- DINOv2 (Apache-2.0, current)

DINOv3 and C-RADIOv3/v4 allow commercial use but under custom licences: the DINOv3 License and the NVIDIA Open Model License. We need a user or competition decision on those. AIMv2, RADIOv2.5, Hiera weights and LayoutLMv3 are non-commercial and excluded.

### Cited Findings (per model)

| Model | Licence | Status for us | timm / HF name and notes |
|---|---|---|---|
| **DINOv3** | Custom "DINOv3 License" | Custom licence, needs a decision | See below |
| **C-RADIOv3 / C-RADIOv4** | NVIDIA Open Model License | Custom licence, needs a decision | See below |
| **RADIOv2.5 / RADIOv2 / E-RADIO** | NSCL | Excluded (non-commercial) | — |
| **AIMv2** | `apple-amlr` | Excluded (research only) | — |
| **Perception Encoder** | apache-2.0 on its HF card | Allowed | See below |
| **SigLIP2** | Apache-2.0 | Allowed | See below |
| **EVA-02** | MIT | Allowed | See below |
| **ConvNeXt V2** | Conflicting sources | Treat as risky | See below |
| **Hiera** | Weights CC-BY-NC 4.0 | Excluded | — |
| **DiT** | MIT | Allowed | `microsoft/dit-base` |
| **LayoutLMv3** | CC BY-NC-SA 4.0 | Excluded | — |

- **DINOv3:**
  - Licence: the grant is a "non-exclusive, worldwide, non-transferable and royalty-free limited license" to use, reproduce, distribute, modify and create derivatives. The word "commercial" does not appear.
  - Restrictions: trade-control and military uses are prohibited, there is a no-reverse-engineering clause, publications must acknowledge the use, and redistribution must include the licence.
  — [DINOv3 LICENSE.md](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
  - Meta and secondary sources describe it as commercially usable. A GitHub issue asks Meta to relicense to Apache, as happened with DINOv2, because the custom licence needs legal review. One derivative model card mislabels it "non-commercial". — [Meta DINOv3 licence page](https://ai.meta.com/resources/models-and-libraries/dinov3-license); [The Decoder](https://the-decoder.com/meta-makes-its-state-of-the-art-dinov3-image-analysis-model-available-for-commercial-projects/); [dinov3 issue #31](https://github.com/facebookresearch/dinov3/issues/31)
  - Models: ViT-S/S+/B/L/H+ distilled from a 7B teacher, plus ConvNeXt-T/S/B/L distilled. ViT patch size is 16, with 4 register tokens. Any input that is a multiple of 16 is accepted. — [HF facebook/dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)
  - timm: `vit_base_patch16_dinov3.lvd1689m` (85.6M params, RoPE, default 256 px; output of 261 tokens = 256 patches + CLS + 4 registers), plus `vit_small_plus_patch16_dinov3(.qkvb).lvd1689m` and ConvNeXt variants. — [timm card](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m)
- **C-RADIOv3 / C-RADIOv4:**
  - Licence: the NVIDIA Open Model License, which "enables commercial use cases". The `RADIO`- and `E-RADIO`-prefixed models use the non-commercial NSCL. — [NVlabs/RADIO](https://github.com/NVlabs/RADIO); [HF nvidia/C-RADIOv3-B](https://huggingface.co/nvidia/C-RADIOv3-B)
  - Models: C-RADIOv3 comes in B (90M), L (320M), H (653M) and g (about 1.1-1.2B). C-RADIOv4 (SO400M, H) is distilled from SigLIP2-g, DINOv3-7B and SAM3 teachers.
  - Resolution: patch 16, tested from 256 to 2048 px. The model outputs a `summary` vector plus `spatial_features`.
  - Loading: `AutoModel.from_pretrained('nvidia/C-RADIOv3-B', trust_remote_code=True)` or torch.hub. timm integration is not mentioned.
- **AIMv2:**
  - Licence: `apple-amlr`. The AMLR text limits use to "Research Purposes" and excludes "any commercial exploitation, product development or use in any commercial product or service", and the limit extends to derivatives. — [HF apple/aimv2-large-patch14-native](https://huggingface.co/apple/aimv2-large-patch14-native); [AMLR text in apple/AIM](https://huggingface.co/apple/AIM/raw/main/LICENSE)
  - Caveat: the AMLR text we read was in the AIM (v1) repo. The AIMv2 cards carry the same tag, but we did not read their LICENSE file.
- **Meta Perception Encoder (PE-Core):**
  - Licence: apache-2.0 on the HF card.
  - Models: B/16-224, L/14-336, G/14-448. It loads via the `perception_models` repo (`pe.CLIP.from_config`), and the card does not mention timm. — [HF facebook/PE-Core-B16-224](https://huggingface.co/facebook/PE-Core-B16-224)
- **SigLIP2:**
  - Licence: Apache-2.0.
  - timm names: e.g. `vit_base_patch16_siglip_512.v2_webli` (93.5M) and `ViT-SO400M-16-SigLIP2-naflex` (NaFlex). — [timm card](https://huggingface.co/timm/vit_base_patch16_siglip_512.v2_webli); [NaFlex card](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-naflex)
- **EVA-02:**
  - Licence: MIT.
  - Pretraining: MIM on IN-22k with an EVA-CLIP teacher, then fine-tuned on IN-22k and IN-1k.
  - timm names: `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` (87.1M, 448 px, 88.69% IN-1k top-1), the matching `eva02_large_patch14_448.*`, and `eva02_small/tiny_patch14_336.*`. — [timm card](https://huggingface.co/timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k)
- **ConvNeXt V2:**
  - The HF card for `facebook/convnextv2-base-22k-384` lists apache-2.0. — [HF](https://huggingface.co/facebook/convnextv2-base-22k-384)
  - This is contradicted by the official repo: the code is MIT "except ImageNet pre-trained and fine-tuned models which are licensed under a CC-BY-NC". — [GitHub ConvNeXt-V2](https://github.com/facebookresearch/ConvNeXt-V2)
  - Treat the FCMAE and IN weights as non-commercial unless clarified.
- **Hiera:**
  - Code is Apache-2.0, but "the model weights are licensed under the Creative Commons Attribution-NonCommercial 4.0 International License". — [GitHub hiera](https://github.com/facebookresearch/hiera)
- **DiT (Document Image Transformer):**
  - Licence: MIT on the HF card `microsoft/dit-base`.
  - Pretraining: self-supervised (BEiT-style MIM) on IIT-CDIP, 42M document images, patch 16. — [HF microsoft/dit-base](https://huggingface.co/microsoft/dit-base)
- **LayoutLMv3:**
  - Licence: CC BY-NC-SA 4.0. — [HF microsoft/layoutlmv3-base](https://huggingface.co/microsoft/layoutlmv3-base)

### Inferences
- **DiT** is the most interesting allowed document-specific backbone. It is MIM-pretrained on document scans (no OCR supervision), so it may be acceptable under our "no OCR-trained encoders" rule. That needs confirming with the user, because IIT-CDIP is a document corpus and some may count it as "text-adjacent". It is BEiT-architecture (relative position bias, patch 16, 224 pretraining), and high-resolution use needs position-bias interpolation.
- **EVA-02-B/14 at 448** is a good like-for-like with DINOv2-B/14. It uses RoPE, so it extrapolates better to non-square and high-resolution grids. MIM pretraining tends to keep more local detail than contrastive-only pretraining.
- **DINOv3-B/16:** if the user accepts the custom licence, its 7B-teacher distillation and RoPE make it the natural successor to DINOv2-B.
- **C-RADIOv3:** if the user accepts the NVIDIA licence, it was explicitly tested up to 2048 px.

### Gaps
- We did not verify licences for InternImage, Swin V2, MaxViT, CoAtNet or EfficientViT in this session. timm weights for these are generally trained on ImageNet by timm or Google, and the ImageNet terms are an ambiguity. Check each HF card.
- We did not read the PE GitHub LICENSE file, so whether PE-Spatial or other PE weights differ from the Apache card is unverified.
- We did not read the NVIDIA Open Model License text (attribution, guardrail clauses).

## Q6. Which backbones perform best on IQA benchmarks when fine-tuned (proxy for low-level quality sensitivity)

### Takeaway
In the only like-for-like 2025 comparison we found (rank-4 LoRA, 512x512), the ranking was SigLIP2-SO400M > DINOv3-H > CLIP-L ≈ PE-L > DINOv2-L on authentic-distortion IQA. DINOv2 was the weakest ViT, especially on CLIVE (0.688 vs 0.875 for SigLIP2). This conflicts with our own result (SigLIP2-B/16 at 768 worse than DINOv2-B at 644). Possible reasons are model size (SO400M vs B), task (OCR legibility vs perceptual MOS) or the fine-tuning recipe.

### Cited Findings
- Yadav et al., "Revisiting Vision-Language Foundations for NR-IQA" (WACV 2026). Setup: LoRA r=4, 3-layer MLP, 512x512 input. Backbones: SigLIP2-SO400M, CLIP-L/14, DINOv2-L, DINOv3-H/16, PE-L/14-336 (layer 20), ResNet-152. SRCC/PLCC:

  | Backbone | KonIQ | SPAQ | CLIVE (LIVE-itW) | KADID |
  |---|---|---|---|---|
  | SigLIP2 | .932/.943 | .927/.931 | .875/.905 | .961/.964 |
  | DINOv3 | .904/.920 | .914/.918 | .750/.801 | .939/.938 |
  | CLIP | .884/.906 | .916/.919 | .841/.872 | .963/.966 |
  | PE | .881/.897 | .912/.913 | .812/.845 | .957/.957 |
  | DINOv2 | .848/.875 | .905/.908 | .688/.744 | .931/.930 |
  | ResNet-152 | .287 (KonIQ SRCC) | — | — | — |

  SigLIP2 "consistently outperforms" other backbones within and across datasets. The authors attribute this to image-text contrastive pretraining, which is their hypothesis. — [arXiv 2509.17374](https://arxiv.org/html/2509.17374v2)
- Reference points from methods with native-resolution or fragment inputs:
  - MUSIQ multi-scale: KonIQ 0.916/0.928, SPAQ 0.917/0.921. — [MUSIQ](https://ar5iv.labs.arxiv.org/html/2108.05997)
  - SAMA-Swin: KonIQ 0.930/0.942, SPAQ 0.925/0.929. — [SAMA](https://arxiv.org/html/2401.02614v1)
- LoDa, which injects local distortion features into a frozen pretrained ViT, is described as achieving state-of-the-art on KADID-10k and KonIQ-10k. — cited in [arXiv 2509.17374](https://arxiv.org/html/2509.17374v2) (secondary mention; LoDa numbers not extracted)

### Inferences
- Among allowed backbones, IQA evidence favours SigLIP2 and DINOv3 over DINOv2. However, MOS benchmarks are dominated by semantic and aesthetic cues at 512 px. Our task depends on stroke-scale legibility, where DINOv2's dense features may matter more, which is consistent with our SigLIP2-B result. Treat IQA rankings as a weak prior. Expect bigger wins from the input design (fragments, native aspect, token dropping) than from swapping backbones.
- Suggested priority given our results:
  1. Two-view global + fragments (fragments at native 2048 px) on DINOv2-B.
  2. Native-aspect 644x910 (or NaFlex) global view.
  3. Patch dropout at 0.5-0.75 to reach about 1100-1300 px.
  4. Backbone swaps: EVA-02-B/14-448 (MIT) and DiT-B (MIT, pending a rule check), then DINOv3-B/16 or C-RADIOv3-B if their custom licences are accepted.
  5. LoRA vs full fine-tuning, plus a sigmoid-gated head.

### Gaps
- We found no fine-tuned IQA benchmark results for EVA-02, DiT, C-RADIO, AIMv2 or ConvNeXt V2 in a like-for-like setting.
- The Yadav study used large backbones only, with no B-size SigLIP2 or DINOv2 comparison.
- We did not fetch TOPIQ, LIQE, Q-Align or DEQA backbone numbers.
