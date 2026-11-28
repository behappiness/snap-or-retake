# Pretrained vision backbones for predicting OCR usability (1 - CER) from high-resolution document photos

Scope: which publicly available pretrained backbones suit fine-detail regression (stroke-level blur, small fonts, low resolution) plus global factors (glare, shadow, crop, exposure, damage) at 768-1536 px input, with licenses verified from primary sources (Hugging Face API `cardData.license` / model cards, GitHub LICENSE files) on 2026-11-24.

License legend: **P** = permissive (Apache-2.0 / MIT / BSD); **NC** = non-commercial (flag); **CUSTOM** = bespoke license (read terms).

---

## 1. CNN backbones (ResNet-D, EfficientNet/V2, ConvNeXt V1/V2, RegNet, NFNet, MobileNetV3/V4, EfficientViT, FastViT, RepViT, GhostNet, HGNetV2): licenses and high-res behavior

### Takeaway
Almost every timm CNN weight is Apache-2.0. The exceptions are **ConvNeXt V2 (all FCMAE-derived weights: CC-BY-NC-4.0)**, **RegNetY SWAG weights (CC-BY-NC-4.0)**, and **FastViT (Apple custom license)**. CNNs take arbitrary input sizes and their compute grows linearly with pixel count, so ImageNet-22k ConvNeXt V1 and EfficientNetV2 (in21k) are the cheapest strong options at 1024 px and above.

### Cited Findings
- License per timm weight (Hugging Face API `cardData.license`, queried 2026-11-24, model URLs `https://huggingface.co/timm/<name>`):
  - Apache-2.0: `resnet18.a1_in1k`, `resnet50.a1_in1k`, `resnet50d.ra4_e3600_r224_in1k`, `efficientnet_b3.ra2_in1k`, `tf_efficientnet_b4.ns_jft_in1k`, `efficientnet_b5.sw_in12k_ft_in1k`, `efficientnetv2_rw_s.ra2_in1k`, `tf_efficientnetv2_s.in21k_ft_in1k`, `tf_efficientnetv2_m.in21k_ft_in1k`, `convnext_{nano,tiny,small}.in12k_ft_in1k(_384)`, `convnext_{tiny,small,base}.fb_in22k_ft_in1k_384`, `convnext_{tiny,small}.fb_in22k`, `convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384`, `regnety_040.ra3_in1k`, `regnety_080.ra3_in1k`, `regnetz_d8.ra3_in1k`, `nfnet_l0.ra2_in1k`, `eca_nfnet_l1.ra2_in1k`, `mobilenetv3_large_100.ra_in1k`, `mobilenetv4_conv_medium.e500_r256_in1k`, `mobilenetv4_conv_large.e600_r384_in1k`, `mobilenetv4_hybrid_medium.ix_e550_r384_in1k`, `efficientvit_b2.r288_in1k`, `efficientvit_l2.r384_in1k`, `repvit_m1_5.dist_450e_in1k`, `ghostnetv2_100.in1k`, `hgnetv2_b4.ssld_stage2_ft_in1k`, `hgnetv2_b5.ssld_stage2_ft_in1k`, `maxvit_tiny_tf_512.in1k`, `caformer_s36.sail_in22k_ft_in1k_384`, `coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k`, `efficientformerv2_s2.snap_dist_in1k` — [HF API](https://huggingface.co/api/models/timm/convnext_tiny.fb_in22k_ft_in1k_384)
  - **CC-BY-NC-4.0 (flag):** `convnextv2_nano/tiny/base.fcmae_ft_in22k_in1k_384` (and all ConvNeXt V2 FCMAE weights), `regnety_160.swag_ft_in1k` (SWAG weights) — [timm convnextv2_base card](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384), [timm regnety_160.swag](https://huggingface.co/timm/regnety_160.swag_ft_in1k)
  - **CUSTOM (flag):** `fastvit_sa24.apple_in1k` is tagged `license: other`. The upstream repo uses the Apple sample-code license ("This Apple software is supplied to you by Apple Inc. in consideration of your agreement to the following terms...") — [timm fastvit](https://huggingface.co/timm/fastvit_sa24.apple_in1k), [apple/ml-fastvit LICENSE](https://github.com/apple/ml-fastvit/blob/main/LICENSE)
  - **CUSTOM (DINOv3 license, flag):** `convnext_tiny.dinov3_lvd1689m`, `convnext_small.dinov3_lvd1689m` (`license: other`) — [timm convnext_tiny.dinov3](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m)
- Primary-source confirmation for ConvNeXt V2: "This project is released under the MIT license except ImageNet pre-trained and fine-tuned models which are licensed under a CC-BY-NC." The LICENSE file contains the MIT text followed by the full "Attribution-NonCommercial 4.0 International" text — [ConvNeXt-V2 README](https://github.com/facebookresearch/ConvNeXt-V2), [LICENSE](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/LICENSE). ConvNeXt V1 repo: MIT — [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt)
- Params / native train resolution / GMACs (timm model cards and config.json `pretrained_cfg`):
  - `resnet50d.ra4_e3600_r224_in1k`: 25.6M, train 224 / test 288, 4.4 GMACs @224 — [card](https://huggingface.co/timm/resnet50d.ra4_e3600_r224_in1k)
  - `resnet18.a1_in1k`: 11.7M, 224/288 — [card](https://huggingface.co/timm/resnet18.a1_in1k)
  - `tf_efficientnetv2_s.in21k_ft_in1k`: 21.6M, train 300 / test 384, 5.4 GMACs @300, pretrain ImageNet-21k — [card](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k)
  - `tf_efficientnetv2_m.in21k_ft_in1k`: 54.4M, 384/480 — [card](https://huggingface.co/timm/tf_efficientnetv2_m.in21k_ft_in1k)
  - `convnext_tiny.fb_in22k_ft_in1k_384`: 28.6M, 384, 13.1 GMACs @384, pretrain ImageNet-22k — [card](https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k_384)
  - `convnext_small.fb_in22k_ft_in1k_384`: 50.2M, 384, 25.6 GMACs — [card](https://huggingface.co/timm/convnext_small.fb_in22k_ft_in1k_384)
  - `convnext_tiny.dinov3_lvd1689m`: 27.8M, 224, 4.5 GMACs, pretrain LVD-1689M (distilled from DINOv3 ViT-7B) — [card](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m)
  - `regnety_040.ra3_in1k`: 20.7M, 224/288 — [card](https://huggingface.co/timm/regnety_040.ra3_in1k)
  - `eca_nfnet_l1.ra2_in1k`: 41.4M, 256/320; `nfnet_l0.ra2_in1k`: 35.1M, 224/288 — [card](https://huggingface.co/timm/eca_nfnet_l1.ra2_in1k)
  - `mobilenetv4_conv_large.e600_r384_in1k`: 32.7M, 384/448, 6.4 GMACs @384; `mobilenetv4_hybrid_medium.ix_e550_r384_in1k`: 11.2M, 384/448 — [card](https://huggingface.co/timm/mobilenetv4_conv_large.e600_r384_in1k)
  - `efficientvit_l2.r384_in1k`: 63.7M, 384, 20.4 GMACs; `efficientvit_b2.r288_in1k`: 24.4M — [card](https://huggingface.co/timm/efficientvit_l2.r384_in1k)
  - `hgnetv2_b4.ssld_stage2_ft_in1k`: 19.8M, 224/288, 2.7 GMACs, pretrain ImageNet-22k (SSLD distillation, from PaddleClas) — [card](https://huggingface.co/timm/hgnetv2_b4.ssld_stage2_ft_in1k)
  - `maxvit_tiny_tf_512.in1k`: 31.1M, 512, 33.5 GMACs, 257.6M activations — [card](https://huggingface.co/timm/maxvit_tiny_tf_512.in1k)
  - `repvit_m1_5.dist_450e_in1k`: 14.7M, 224; `ghostnetv2_100.in1k`: 6.2M, 224; `fastvit_sa24.apple_in1k`: 21.6M, 256 — [HF API](https://huggingface.co/api/models/timm/repvit_m1_5.dist_450e_in1k)
- ConvNeXt reference drop-path values: tiny 0.1, small 0.4, base 0.5 (ImageNet-1k from scratch, lr 4e-3, batch 4096) — [ConvNeXt TRAINING.md](https://github.com/facebookresearch/ConvNeXt/blob/main/TRAINING.md)

### Inferences
- Estimated cost at 1024x1024, scaling the card GMACs by pixel ratio (CNN cost is roughly linear in pixels; these are my estimates, not measured): ResNet-50d ~92 GMACs, ConvNeXt-T ~93, ConvNeXt-S ~182, EfficientNetV2-S ~63, MobileNetV4-Conv-L ~46, HGNetV2-B4 ~56, EfficientViT-L2 ~145 (linear attention, so close to linear). All of these fit training at batch 4-8 on a 12 GB GPU with AMP and gradient checkpointing. EfficientNet-family activation memory is high relative to FLOPs (depthwise convs plus wide expansions), so expect the batch size to be capped by memory, not FLOPs.
- Fine detail: ConvNeXt (stride-4 patchify stem, 7x7 depthwise) and ResNet-D (3x3 deep stem) keep stride-4 feature maps, so character strokes at 1024 px (about 2-4 px wide) survive into stage 1. MobileNet, GhostNet and RepViT reduce resolution aggressively and are tuned for 224 px, so their benefit is speed, not detail.
- RepViT, GhostNet, FastViT and EfficientFormer bring little here. The GPU budget (30 h/week) is not tight enough to need mobile models, and FastViT's license is custom.
- ConvNeXt V2 weights are a strong architecture, but CC-BY-NC rules them out under the user's license preference. ConvNeXt V1 IN-22k weights (Apache) are the closest permissive substitute.

### Gaps
- I found no published benchmark comparing these CNNs specifically for blur or legibility regression on documents at 1024+ px. The ranking above comes from architecture reasoning and the general-IQA evidence in section 6.
- I did not measure peak training memory at 1024 px. It needs a quick profiling run in the project's Docker env (timm is not installed on the host).

---

## 2. ViTs and foundation models (DINOv2, DINOv3, SigLIP/SigLIP2, CLIP/OpenCLIP, EVA-02, MAE, Hiera, SAM/SAM2, plus RADIO/AIMv2/PE): licenses, 1024 px token cost, position embeddings, and whether frozen features capture blur

### Takeaway
DINOv2, SigLIP/SigLIP2, SAM/SAM2, OpenAI CLIP / OpenCLIP, EVA-02 and Meta Perception Encoder are permissive. **DINOv3 uses a custom "DINOv3 License"**: commercial use is not barred, but it adds military and other use restrictions and the HF repos are gated. **MAE and Hiera weights are CC-BY-NC.** **AIMv2 uses Apple's research license (apple-amlr).** DINOv2 and DINOv3 are pretrained with *explicit Gaussian-blur and color-jitter augmentation*, so their frozen features are pushed toward blur invariance, and a frozen-feature linear probe on KonIQ ranks DINOv2 last. Fully or LoRA fine-tuned at 512 px, SigLIP2 is the best foundation backbone for IQA in a 2025/26 benchmark.

### Cited Findings
- Licenses (HF API, 2026-11-24):
  - Apache-2.0: `facebook/dinov2-base`, `facebook/dinov2-with-registers-base`, timm `vit_{small,base}_patch14(_reg4)_dinov2.lvd142m`; `google/siglip-base-patch16-512`, `google/siglip2-base-patch16-512`, `google/siglip2-base-patch16-naflex`, `google/siglip2-so400m-patch16-512`, timm `vit_base_patch16_siglip_512.v2_webli`, `vit_base_patch16_siglip_gap_512.v2_webli`; `facebook/sam-vit-base`, `facebook/sam2-hiera-base-plus`, `facebook/sam2.1-hiera-base-plus`, timm `samvit_base_patch16.sa1b`; `facebook/PE-Core-B16-224`, `facebook/PE-Spatial-B16-512`; timm `vit_base_patch16_clip_384.laion2b_ft_in12k_in1k` — [HF API](https://huggingface.co/api/models/facebook/dinov2-base)
  - MIT: timm `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` / [baaivision/EVA](https://github.com/baaivision/EVA); [openai/CLIP](https://github.com/openai/CLIP); [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip/blob/main/LICENSE) (MIT-style text); `microsoft/Florence-2-base`
  - DINOv2 repo: Apache-2.0 — [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
  - **DINOv3 (CUSTOM, flag):** HF `facebook/dinov3-*` is `license: other, license_name: dinov3-license`, `gated: manual`. timm `vit_*_patch16_dinov3.lvd1689m` is `license: other` but not gated — [HF API](https://huggingface.co/api/models/facebook/dinov3-vitb16-pretrain-lvd1689m). License text: "a non-exclusive, worldwide, non-transferable and royalty-free limited license" to "use, reproduce, distribute, copy, create derivative works of, and make modifications"; must not be used for activities "related to military or warfare purposes, nuclear industries or applications, espionage"; must "provide a copy of this Agreement" on redistribution; publications "must acknowledge the use of DINO Materials"; patent-retaliation termination; Meta may modify terms — [DINOv3 LICENSE.md](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). No non-commercial clause, but it is not an OSI license.
  - **MAE (NC, flag):** repo LICENSE is "Attribution-NonCommercial 4.0 International" — [facebookresearch/mae LICENSE](https://github.com/facebookresearch/mae/blob/main/LICENSE). timm `vit_base_patch16_224.mae` is cc-by-nc-4.0 — [timm card](https://huggingface.co/timm/vit_base_patch16_224.mae). **Conflict:** the HF Transformers port `facebook/vit-mae-base` is tagged apache-2.0 — [HF API](https://huggingface.co/api/models/facebook/vit-mae-base). The upstream CC-BY-NC should be treated as authoritative.
  - **Hiera (NC, flag):** "The code ... is licensed under the Apache License, Version 2.0, while the model weights are licensed under the Creative Commons Attribution-NonCommercial 4.0" — [facebookresearch/hiera README](https://github.com/facebookresearch/hiera). timm `hiera_base_224.mae_in1k_ft_in1k` and HF `facebook/hiera-base-224-hf` are cc-by-nc-4.0. SAM2's Hiera image encoder weights, by contrast, are Apache-2.0 — [facebookresearch/sam2](https://github.com/facebookresearch/sam2)
  - **AIMv2 (CUSTOM research license, flag):** `apple/aimv2-large-patch14-native` is `apple-amlr` — [HF API](https://huggingface.co/api/models/apple/aimv2-large-patch14-native)
  - **NVIDIA RADIO (CUSTOM, flag):** `nvidia/C-RADIOv3-B` and `C-RADIOv2-B` use the "nvidia-open-model-license", `nvidia/RADIO-B` the "nvidia-source-code-license" — [HF API](https://huggingface.co/api/models/nvidia/C-RADIOv3-B)
- Params and resolution (timm cards):
  - `vit_small_patch14_dinov2.lvd142m`: 22.1M, 518 px, 46.8 GMACs @518
  - `vit_base_patch14_dinov2.lvd142m`: 86.6M, 518 px, 151.7 GMACs, 397.6M activations
  - `vit_small/base_patch16_dinov3.lvd1689m`: 21.6M / 85.6M, card size 256 px, 6.3 / 23.6 GMACs @256
  - `vit_base_patch16_siglip_512.v2_webli`: 93.5M (incl. attention-pool head), 512 px
  - `eva02_base_patch14_448...`: 87.1M, 448 px, 107.1 GMACs
  - `samvit_base_patch16.sa1b`: 89.7M, **native 1024x1024**, 486.4 GMACs, 1343M activations

  Sources: [timm dinov2-B](https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m), [timm dinov3-B](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m), [timm samvit](https://huggingface.co/timm/samvit_base_patch16.sa1b), [timm eva02](https://huggingface.co/timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k)
- DINOv3 resolution behavior: the ViTs use patch 16 and 2D RoPE plus a high-resolution adaptation stage with Gram anchoring, and "generalize well to a wide range of resolutions, even higher than those seen during training". The HF card says inputs must be multiples of 16, otherwise they are cropped to the nearest smaller multiple — [DINOv3 paper arXiv 2508.10104](https://arxiv.org/abs/2508.10104), [HF DINOv3 docs](https://huggingface.co/docs/transformers/model_doc/dinov3)
- DINOv2 and DINOv3 pretraining augmentations include `GaussianBlur(p=1.0)` on global view 1, `GaussianBlur(p=0.1)` plus `RandomSolarize(p=0.2)` on global view 2, `GaussianBlur(p=0.5)` on local crops, and `ColorJitter(brightness=0.4, contrast=0.4, ...)`, `RandomGrayscale(p=0.2)` — [dinov2 augmentations.py](https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/augmentations.py), [dinov3 augmentations.py](https://github.com/facebookresearch/dinov3/blob/main/dinov3/data/augmentations.py)
- Shallow DINOv2 layers can still separate low- from high-quality images. A restoration paper relies on this: "features extracted from shallow layers of DINOv2 ... can discern low- and high-quality images" — [arXiv 2312.01677](https://arxiv.org/html/2312.01677v3)

### Inferences
- Token cost at 1024 px (my estimates from ViT FLOP formulas, anchored to card GMACs): ViT-B/16 gives 4096 tokens, about 690 GMACs (about 380 linear + 310 attention); ViT-S/16 about 255 GMACs; DINOv2 ViT-B/14 at 1022 px gives 5329 tokens, about 1 TMAC. That is 7-10x ConvNeXt-T at the same resolution. With SDPA/flash attention the memory is manageable, but training ViT-B at 1024 on 12 GB needs batch 1-2, gradient checkpointing and bf16 (T4 has no bf16, so use fp16 AMP there).
- Position embeddings: DINOv2 and SigLIP have learned absolute position embeddings, and timm interpolates them when you pass `img_size=...` (or `dynamic_img_size=True`). Going 518 to 1022 (DINOv2) or 512 to 1024 (SigLIP2) is a 2x interpolation, which usually needs fine-tuning to recover. DINOv3 (RoPE) and SAM (absolute + windowed attention, native 1024) are structurally better suited to 1024 px.
- Because DINO-family SSL explicitly trains invariance to Gaussian blur and brightness/contrast jitter, a frozen DINOv2/v3 CLS embedding is a poor blur or exposure sensor. Fine-tune the network, or tap shallow or intermediate layers (`forward_intermediates` in timm). This matches the DP-IQA linear probe in section 6, where DINOv2 ranks last.
- SAM ViT-B is the only permissive foundation encoder natively trained at 1024 px with dense, edge-sensitive objectives. At ~486 GMACs and 1.3 G activations per image it is heavy for this budget; it suits frozen-feature extraction more than full fine-tuning.
- A practical way to use a ViT at native detail: tile 512 px (SigLIP2) or 518 px (DINOv2) crops at native resolution, encode each crop, and pool with attention or quantiles. Cost scales linearly with tile count, not quadratically.

### Gaps
- I found no paper that directly measures DINOv2/DINOv3 sensitivity to Gaussian blur level (for example linear probe vs blur sigma). The invariance claim is an inference from the augmentation pipeline plus the DP-IQA probe.
- timm version needed for the DINOv3 and SigLIP2-NaFlex models was not verified (DINOv3 needs a 2025+ timm release).
- I did not read the full RADIO and AIMv2 license terms. They are flagged as custom only.

---

## 3. Document-specific backbones (DiT, LayoutLMv3, Donut, Nougat, Pix2Struct, UDOP, TrOCR, Florence-2, PaddleOCR / docTR / DBNet / CRAFT detectors)

### Takeaway
Permissive document encoders exist: **DiT (MIT)**, **Donut Swin-B (MIT, native 2560x1920)**, **Pix2Struct (Apache-2.0)**, **UDOP (MIT)**, **Florence-2 (MIT)**, **PaddleOCR PP-OCRv5 detectors (Apache-2.0)** and **docTR (Apache-2.0)**. **LayoutLMv3 is CC-BY-NC-SA-4.0 and Nougat weights are CC-BY-NC-4.0 (flag both).** Donut, Nougat, TrOCR, Florence-2 and Pix2Struct encoders were *trained to read text*, so using them is borderline under the "no OCR at inference" rule even if only the encoder is fine-tuned for regression. Text-detection backbones are less borderline but still worth flagging.

### Cited Findings
- `microsoft/dit-base` / `dit-large` / `dit-base-finetuned-rvlcdip`: license MIT. "DiT ... pre-trained on IIT-CDIP ... 42 million document images ... identical to the architecture of BEiT". Config: image_size 224, patch 16, hidden 768, 12 layers, absolute position embeddings — [HF card](https://huggingface.co/microsoft/dit-base), [config](https://huggingface.co/microsoft/dit-base/raw/main/config.json), [unilm repo MIT](https://github.com/microsoft/unilm)
- `microsoft/layoutlmv3-base`: **cc-by-nc-sa-4.0** (125M params) — [HF API](https://huggingface.co/api/models/microsoft/layoutlmv3-base)
- `naver-clova-ix/donut-base`: license MIT; "vision encoder (Swin Transformer) and a text decoder (BART)" — [HF card](https://huggingface.co/naver-clova-ix/donut-base). Encoder config: `image_size [2560, 1920]`, depths [2,2,14,2], embed_dim 128 (Swin-B), window 10, patch 4 — [config.json](https://huggingface.co/naver-clova-ix/donut-base/raw/main/config.json). Code: MIT — [clovaai/donut](https://github.com/clovaai/donut)
- `facebook/nougat-base`: **cc-by-nc-4.0** weights (348.7M), although the code is MIT — [HF API](https://huggingface.co/api/models/facebook/nougat-base), [nougat README](https://github.com/facebookresearch/nougat)
- `google/pix2struct-base`: Apache-2.0, 282M — [HF API](https://huggingface.co/api/models/google/pix2struct-base)
- `microsoft/udop-large`: MIT, 742M — [HF API](https://huggingface.co/api/models/microsoft/udop-large)
- `microsoft/trocr-base-printed`: no license field on the HF card (333M). The unilm repo is MIT — [HF API](https://huggingface.co/api/models/microsoft/trocr-base-printed), [unilm](https://github.com/microsoft/unilm)
- `microsoft/Florence-2-base`: MIT, 232M — [HF API](https://huggingface.co/api/models/microsoft/Florence-2-base)
- PaddleOCR: repo Apache-2.0. `PaddlePaddle/PP-OCRv5_server_det` and `PP-OCRv5_mobile_det` are tagged apache-2.0 — [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [HF API](https://huggingface.co/api/models/PaddlePaddle/PP-OCRv5_server_det). The HGNetV2 family (the PP-OCR server backbone family) is also in timm as ImageNet classifiers under Apache-2.0 (`hgnetv2_b4.ssld_stage2_ft_in1k`) — [timm card](https://huggingface.co/timm/hgnetv2_b4.ssld_stage2_ft_in1k)
- docTR (DBNet / LinkNet / FAST detectors with ResNet/MobileNet backbones): Apache-2.0 — [mindee/doctr](https://github.com/mindee/doctr)
- CRAFT: code MIT. Pretrained weights are linked from Google Drive in the README without a separate weight license — [clovaai/CRAFT-pytorch](https://github.com/clovaai/CRAFT-pytorch). EasyOCR, which redistributes CRAFT-based detection, is Apache-2.0 — [JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR)
- Prior OCR-quality-prediction work: patch-based CNNs that predict OCR accuracy and average patch scores (ICIP 2014), transfer learning from natural-image DCNNs with an FC head, a text-line-based framework ([arXiv 1906.01907](https://arxiv.org/pdf/1906.01907)), and DocIQ ([arXiv 2509.17012](https://arxiv.org/pdf/2509.17012)), a 5,000-image document IQA dataset that also reports results on an OCR-accuracy-focused dataset — [Buffalo: learning features for predicting OCR accuracy](https://researchconnect.buffalo.edu/en/publications/learning-features-for-predicting-ocr-accuracy/), [VUB deep transfer learning DIQA](https://researchportal.vub.be/en/publications/a-deep-transfer-learning-approach-to-document-image-quality-asses/)

### Inferences
- The Donut Swin-B encoder is the most on-target pretrained encoder that exists. It is natively high-res (2560x1920, patch 4, windowed attention), and its pretraining objective (reading all text on synthetic and IIT-CDIP pages) makes its features legibility-sensitive by construction. But it is an OCR-trained encoder. Fine-tuning only the encoder with a regression head runs no recognizer at inference, yet it is arguably "using OCR knowledge". **Borderline: ask the course staff before using it.** The same applies more strongly to TrOCR (a pure recognizer) and Nougat (also NC).
- Text-detection backbones (PP-OCRv5 det, docTR DBNet, CRAFT) are less borderline: they localize text but do not recognize it. Using the backbone as a fine-tuned feature extractor runs no OCR. Still flag it. The ImageNet `hgnetv2_*` timm weights give the same architecture with no text training at all, so they are not borderline.
- DiT (MIT) is document-domain but trained at 224 px with BEiT masked-image modeling on scanned (not photographed) IIT-CDIP pages. Interpolating its position embeddings to 1024 (a 4.6x increase) is a large jump. DiT is probably most useful on 224-448 px tiles, as a document-domain alternative to ImageNet ViT-B.
- Pix2Struct (Apache) uses variable-resolution, aspect-preserving patching (patch 16, up to a few thousand patches), which suits document photos, but it is a big encoder-decoder (282M) trained for screenshot parsing. Its encoder alone is a viable but heavy option.

### Gaps
- I did not verify the exact Donut pretraining corpus size and objective from the paper (arXiv 2111.15664) in this pass. The claim that it reads text comes from general knowledge of the Donut paper and should be checked.
- The CRAFT weight license is unspecified. The competition rules' exact wording on "OCR at inference" was not available to me.

---

## 4. Low-level vision backbones (NAFNet, Restormer, Real-ESRGAN, blur-estimation nets)

### Takeaway
The main restoration encoders are permissive (**NAFNet MIT, Restormer MIT, Real-ESRGAN BSD-3, SwinIR Apache-2.0, BasicSR-based code**). Their features are, by design, sensitive to blur and noise, which ImageNet/SSL features suppress. But I found no direct evidence that they transfer to IQA regression better than fine-tuned classification backbones. The strongest "low-level prior" evidence is for diffusion (Stable Diffusion) features, and **IQA-PyTorch (pyiqa) is PolyForm Noncommercial**.

### Cited Findings
- NAFNet LICENSE: MIT (GitHub API reports NOASSERTION, but the file is MIT text) — [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet/blob/main/LICENSE)
- Restormer: MIT — [swz30/Restormer](https://github.com/swz30/Restormer)
- Real-ESRGAN: BSD-3-Clause — [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- SwinIR: Apache-2.0 — [JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR)
- **IQA-PyTorch (pyiqa): "PolyForm Noncommercial License 1.0.0" (flag)**. This covers the toolbox and its packaged IQA weights such as MUSIQ, TOPIQ, MANIQA ports — [chaofengc/IQA-PyTorch LICENSE](https://github.com/chaofengc/IQA-PyTorch/blob/main/LICENSE). Upstream originals are separately licensed: MANIQA Apache-2.0 ([IIGROUP/MANIQA](https://github.com/IIGROUP/MANIQA)), ARNIQA Apache-2.0 ([miccunifi/ARNIQA](https://github.com/miccunifi/ARNIQA)), LIQE MIT ([zwx8981/LIQE](https://github.com/zwx8981/LIQE))
- In DP-IQA's frozen linear probe, Stable Diffusion features beat all classification and SSL backbones (KonIQ PLCC 0.929 vs ResNet-50 0.837, CLIP 0.828). The authors attribute this to "rich low-level information" in the diffusion prior — [DP-IQA arXiv 2405.19996](https://arxiv.org/html/2405.19996)
- "Deep Degradation Representation" (DDR) features work as a blind IQA metric and as a deblurring/SR training objective — [arXiv 2406.08377](https://www.arxiv.org/pdf/2406.08377)
- For realistic-blur IQA, high-level features from the top layers of pretrained CNNs were found to be effective — [arXiv 1810.08169](https://arxiv.org/pdf/1810.08169)

### Inferences
- A cheap, permissive way to inject blur sensitivity: run a frozen NAFNet/Restormer deblurring model (MIT) on tiles and use the residual |deblur(x) - x| or its encoder features as extra input channels or a side branch next to a ConvNeXt/EfficientNet. Restormer at 1024 px is expensive (transformer at full resolution), and NAFNet is lighter. Treat this as an ablation, not a first try.
- Stable Diffusion features have strong IQA evidence but are heavy (UNet/VAE), and SD licenses (CreativeML OpenRAIL-M for SD 1.x/2.x) are not in the user's preferred set. Not recommended for this budget.

### Gaps
- I found no paper that transfers a pretrained deblurring encoder (NAFNet/Restormer) into NR-IQA or OCR-quality regression and compares it with ImageNet backbones.
- I found no maintained, permissively licensed pretrained *blur-estimation* network.

---

## 5. timm availability, weight names, per-weight licenses, and fine-tuning hyperparameters for small-data regression (comparison table)

### Takeaway
Every recommended candidate is loadable from timm by exact name. The table below consolidates license, params, pretraining data, native resolution and suitability. Known recipes: MAE/BEiT-style LLRD 0.65-0.75 with drop path 0.1-0.2 for ViT fine-tuning, and in the IQA benchmark LoRA (r=4) beat full fine-tuning for foundation ViTs (avg SRCC 0.844 vs 0.711).

### Cited Findings
- MAE fine-tune recipe (ImageNet): ViT-B `--blr 5e-4 --layer_decay 0.65 --weight_decay 0.05 --drop_path 0.1`, 100 epochs; ViT-L `--blr 1e-3 --layer_decay 0.75 --drop_path 0.2`, 50 epochs; lr = blr x batch/256 — [MAE FINETUNE.md](https://github.com/facebookresearch/mae/blob/main/FINETUNE.md)
- timm supports `layer_decay` (LLRD) directly in `create_optimizer_v2(..., layer_decay=...)` — [timm _optim_factory.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/optim/_optim_factory.py)
- IQA foundation-model recipe (WACV 2026): images resized to 512x512; LoRA rank 4 plus MLP head; Adam, base LR 1e-4, 30 epochs; constant LR on small datasets; effective batch 12 (2 x 6 accumulation); full-FT ablation with backbone LR 5e-6 / head 1e-4 gave avg SRCC 0.711 vs LoRA 0.844; sigmoid activation in the head outperformed ReLU/GELU on several benchmarks — [arXiv 2509.17374](https://arxiv.org/html/2509.17374v2), [WACV poster](https://wacv.thecvf.com/virtual/2026/poster/838)
- ConvNeXt drop path: T 0.1, S 0.4, B 0.5 (ImageNet from scratch) — [ConvNeXt TRAINING.md](https://github.com/facebookresearch/ConvNeXt/blob/main/TRAINING.md)

**Comparison table** (license from HF API / LICENSE files above; GMACs from timm cards at native size; "@1024" is my scaling estimate)

| Backbone (exact timm / HF name) | License | Params | Pretrain data | Native res -> 1024 behavior | Est. GMACs @1024 | Fine-detail regression suitability |
|---|---|---|---|---|---|---|
| `resnet18.a1_in1k` (baseline) | Apache-2.0 | 11.7M | IN-1k | any size (CNN) | ~38 | current baseline, 0.143 CV RMSE at 768 |
| `resnet50d.ra4_e3600_r224_in1k` | Apache-2.0 | 25.6M | IN-1k | any size | ~92 | good; deep stem; strong linear-probe IQA evidence for RN50 |
| `convnext_tiny.fb_in22k_ft_in1k_384` | Apache-2.0 | 28.6M | IN-22k | any size; stride-4 stem | ~93 | **very good**; best cost/quality CNN |
| `convnext_small.fb_in22k_ft_in1k_384` | Apache-2.0 | 50.2M | IN-22k | any size | ~182 | very good, 2x cost |
| `convnext_tiny.in12k_ft_in1k_384` | Apache-2.0 | 28.6M | IN-12k (timm) | any size | ~93 | alternative to fb_in22k |
| `convnextv2_tiny.fcmae_ft_in22k_in1k_384` | **CC-BY-NC-4.0** | 28.6M | IN-22k + FCMAE | any size | ~93 | strong (MAE pretraining keeps low-level info) but **NC** |
| `convnext_tiny.dinov3_lvd1689m` | **DINOv3 custom** | 27.8M | LVD-1689M (distilled) | any size | ~94 | promising; blur-invariant SSL teacher; license flag |
| `tf_efficientnetv2_s.in21k_ft_in1k` | Apache-2.0 | 21.6M | IN-21k | trained 300/384; any size | ~63 | very good, cheap; memory-hungry activations |
| `tf_efficientnetv2_m.in21k_ft_in1k` | Apache-2.0 | 54.4M | IN-21k | 384/480 | ~135 (est.) | good if budget allows |
| `eca_nfnet_l1.ra2_in1k` | Apache-2.0 | 41.4M | IN-1k | 256/320 | ~ (not computed) | good; no BN (helps tiny batches at high res) |
| `regnety_040.ra3_in1k` | Apache-2.0 | 20.7M | IN-1k | 224/288 | ~ (not computed) | ok |
| `hgnetv2_b4.ssld_stage2_ft_in1k` | Apache-2.0 | 19.8M | IN-22k SSLD | 224/288 | ~56 | good cheap option; PP-OCR server backbone family |
| `mobilenetv4_conv_large.e600_r384_in1k` | Apache-2.0 | 32.7M | IN-1k | 384/448 | ~46 | fast; weaker on detail |
| `efficientvit_l2.r384_in1k` | Apache-2.0 | 63.7M | IN-1k | 384; linear attention | ~145 | ok; global context cheap |
| `maxvit_tiny_tf_512.in1k` | Apache-2.0 | 31.1M | IN-1k | 512; window + grid attention | ~134 | good detail, high activation memory |
| `fastvit_sa24.apple_in1k` / `repvit_m1_5` / `ghostnetv2_100` | Apple custom / Apache / Apache | 21.6 / 14.7 / 6.2M | IN-1k | 224-256 | low | mobile-oriented; low priority |
| `vit_small_patch14_reg4_dinov2.lvd142m` | Apache-2.0 | 22.1M | LVD-142M | 518; abs-pos interp to 1022 | ~300 (est.) | good after fine-tune; frozen features blur-invariant |
| `vit_base_patch14_reg4_dinov2.lvd142m` | Apache-2.0 | 86.6M | LVD-142M | 518 | ~1000 (est.) | strong but expensive at 1024; use tiles |
| `vit_small_patch16_dinov3.lvd1689m` / `vit_base_patch16_dinov3.lvd1689m` | **DINOv3 custom** | 21.6 / 85.6M | LVD-1689M | RoPE; designed for high-res | ~255 / ~690 | best ViT for high-res dense features; license flag; beat DINOv2 in IQA |
| `vit_base_patch16_siglip_512.v2_webli` (or `_gap_512`) | Apache-2.0 | 93.5 / 86.4M | WebLI (SigLIP2) | 512; abs-pos interp | ~690 at 1024; ~120 at 512 | **best foundation backbone in IQA benchmark**; use 512 tiles or 768 |
| `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | MIT | 87.1M | IN-22k MIM (EVA-CLIP teacher) | 448; RoPE | ~(high) | good; MIM keeps low-level info |
| `vit_base_patch16_clip_384.laion2b_ft_in12k_in1k` | Apache-2.0 | ~86M | LAION-2B + IN-12k | 384 | ~690 at 1024 | good (CLIP strong in IQA) |
| `samvit_base_patch16.sa1b` | Apache-2.0 | 89.7M | SA-1B | **native 1024**, windowed attention | 486 | edge-sensitive dense features; heavy to fine-tune |
| `vit_base_patch16_224.mae` / `hiera_*` | **CC-BY-NC-4.0** | 86M / 51M | IN-1k MAE | 224 | — | **NC**, skip |
| `microsoft/dit-base` (HF, BEiT) | MIT | ~86M | IIT-CDIP 42M scanned docs | 224; abs-pos | — | document domain; low native res |
| `naver-clova-ix/donut-base` (encoder only) | MIT | Swin-B (~74M est.) | IIT-CDIP + SynthDoG, text reading | **native 2560x1920** | high | most on-target; **borderline (OCR-trained)** |
| `microsoft/layoutlmv3-base` | **CC-BY-NC-SA-4.0** | 125M | IIT-CDIP + OCR text | 224 | — | **NC**, and needs OCR input: skip |
| `facebook/nougat-base` | **CC-BY-NC-4.0** | 349M | arXiv PDFs | 896x672 | — | **NC** + OCR-trained: skip |
| `google/pix2struct-base` | Apache-2.0 | 282M (enc+dec) | web screenshots | variable-res patches | high | heavy; screenshot domain |
| PP-OCRv5_server_det (PaddlePaddle) / docTR `db_resnet50` | Apache-2.0 | — | text detection data | any size | — | text-sensitive; **borderline-lite**; Paddle to PyTorch conversion needed for PP |

### Inferences
- Small-data regression recipe for 1841 images / 60 pages (my synthesis; not a published recipe for this task): AdamW, wd 0.05; head lr ~1e-3; CNN backbone lr 1e-4 to 3e-4 with cosine decay and 1-2 epoch warmup; ViT backbone lr 2e-5 to 5e-5 with LLRD 0.75 (ViT-S/B) or LoRA r=4-16 on qkv/proj per the IQA benchmark; drop path 0.1 (T/S); EMA of weights; 15-30 epochs; GroupKFold by page (and phone) for CV; sigmoid output head for the [0,1] target (matches the WACV finding that sigmoid helps); no blur, JPEG or downscale augmentation (they change the label); allow flips, small rotations and mild photometric jitter only if exposure is not label-relevant (it is here, so keep jitter very light).
- Keep BN in eval mode, or use GroupNorm/LayerNorm backbones (ConvNeXt, NFNet), because high-res batches will be 2-8 images.

### Gaps
- GMACs at 1024 for NFNet, RegNetY, EfficientNetV2-M, EVA-02 and MaxViT were not computed. They need `timm.utils` / fvcore profiling in the project container.
- No published fine-tuning recipe exists for OCR-quality regression with these backbones.

---

## 6. Benchmarks of backbone choice for IQA transfer (KonIQ, SPAQ, CLIVE, KADID)

### Takeaway
The evidence is mixed and depends on protocol. **Frozen linear probe** (DP-IQA): ResNet-50 (supervised) 0.837 PLCC on KonIQ, at or above CLIP-B/16 0.828, both well above MAE 0.720 and DINOv2-B/14 0.701 (Stable Diffusion 0.929 best). **LoRA fine-tuning at 512 px** (WACV 2026): SigLIP2-SO400M best (avg SRCC 0.850), then CLIP-L 0.833, Perception 0.819, DINOv3-H 0.815, DINOv2-L 0.779, ResNet-152 0.546 (the ResNet number looks under-tuned). Language-supervised (SigLIP2/CLIP) and supervised features transfer to quality better than DINO-style SSL.

### Cited Findings
- DP-IQA Table VI (frozen backbone + linear regressor), CLIVE PLCC/SRCC and KonIQ PLCC/SRCC: CLIP b/16 0.758/0.765, 0.828/0.800; MAE b/16 0.640/0.618, 0.720/0.689; DINOv2 b/14 0.626/0.600, 0.701/0.665; ViT b/16 0.524/0.502, 0.682/0.646; **ResNet-50 0.770/0.767, 0.837/0.821**; Stable Diffusion 0.869/0.817, 0.929/0.908 — [DP-IQA arXiv 2405.19996](https://arxiv.org/html/2405.19996)
- WACV 2026 Table 1 (SRCC/PLCC, LoRA r4, 512 px):
  - SigLIP2-SO400M: SPAQ .927/.931, KonIQ .932/.943, KADID .961/.964, CLIVE .875/.905, avg .850/.884
  - CLIP-L/14: KonIQ .884/.906, avg .833/.872
  - DINOv3-H/16: KonIQ .904/.920, CLIVE .750/.801, avg .815/.857
  - DINOv2-L: KonIQ .848/.875, avg .779/.825
  - ResNet-152: KonIQ .287/.220, avg .546/.556

  Source: [arXiv 2509.17374](https://arxiv.org/html/2509.17374v2)
- Discrepancies noted in that paper: the text says full fine-tuning is "comparable" to LoRA, but Table S1 shows avg SRCC 0.711 (FT) vs 0.844 (LoRA). The text's ranking ("CLIP and DINOv3" second) does not match the averages, where Perception and CleanDIFT edge out DINOv3 — [arXiv 2509.17374](https://arxiv.org/html/2509.17374v2)
- Re-IQA argues that content-aware representations (MoCo-v2) and a separately trained quality-aware encoder are complementary for NR-IQA — [Re-IQA arXiv 2304.00451](https://ar5iv.labs.arxiv.org/html/2304.00451)

### Inferences
- The ResNet-152 collapse in the WACV study (KonIQ SRCC 0.287) conflicts with DP-IQA's strong frozen ResNet-50 and with decades of CNN-based IQA. It most likely reflects the LoRA/MLP-head protocol being unsuitable for CNNs, not CNN weakness. Do not read it as "CNNs are bad for IQA".
- Both studies use 224-512 px inputs on natural-image aesthetics/quality datasets. Our signal (character-stroke blur at 1024+ px) is finer-grained, which favors architectures that cheaply keep high resolution (CNNs, tiles) over 512-px global ViT embeddings. Expect a SigLIP2 or DINOv3 ViT to win only if it sees native-resolution tiles.
- Language-supervised models (SigLIP2/CLIP) were trained on web images with text, including many document and screenshot images, so their features likely encode "readable text vs not". This is plausible but unverified for our domain.

### Gaps
- I found no benchmark of backbones on document IQA / OCR-accuracy prediction (SmartDoc-QA-style) comparing modern foundation models.
- The two IQA studies use different protocols and sizes, so a clean apples-to-apples ranking of CNNs vs ViTs under full fine-tuning at high resolution is not available.

---

## Actionable takeaways for Snap or Retake

Ranked shortlist (all permissive unless flagged). Train with GroupKFold by page, sigmoid head, AMP, gradient checkpointing, and no blur or resize augmentation.

1. **`convnext_tiny.fb_in22k_ft_in1k_384`** (Apache-2.0, 28.6M, IN-22k) at **1024 px** (then try 1280-1536, or `convnext_small.fb_in22k_ft_in1k_384`). Why: stride-4 stem keeps stroke detail, LayerNorm is robust to batch 4-8, ~93 GMACs at 1024 (about 2.5x ResNet-18 cost at the same res), and it scales to any input. AdamW lr 2e-4 (backbone) / 1e-3 (head), drop path 0.1, EMA. This is the most likely large step below 0.143.
2. **`tf_efficientnetv2_s.in21k_ft_in1k`** (Apache-2.0, 21.6M, IN-21k) at **1280 px** (~100 GMACs est.). Why: the cheapest strong IN-21k CNN for very high resolution, a good diversity partner for ensembling with ConvNeXt. Watch activation memory (batch 2-4 on 12 GB).
3. **`vit_base_patch16_siglip_512.v2_webli`** (Apache-2.0, ~86-93M; or the `_gap_512` variant) on **native-resolution 512 px tiles** (for example a 2x3 or 3x4 grid from the ~1536-2048 px image) with attention or mean pooling across tiles, or a single 768 px input with position-embedding interpolation. Why: best backbone in the 2025/26 IQA benchmark (SigLIP2), language-supervised features likely text-aware. Use LoRA r=8-16 or LLRD 0.75 with backbone lr 3e-5.
4. **`vit_small_patch14_reg4_dinov2.lvd142m`** (Apache-2.0, 22.1M) at **~770-1022 px** (`dynamic_img_size=True`), fully fine-tuned with LLRD 0.75 and lr 5e-5, plus multi-layer features (`forward_intermediates`, shallow and deep). Why: cheap permissive foundation ViT, and shallow layers carry quality info, but **do not use frozen** (blur-augmented pretraining makes frozen features blur-invariant). If the DINOv3 custom license is acceptable, swap in **`vit_small_patch16_dinov3.lvd1689m`** at 1024 (RoPE, built for high-res, beat DINOv2 in IQA) or **`convnext_tiny.dinov3_lvd1689m`**, and flag the license in the write-up.
5. **`hgnetv2_b4.ssld_stage2_ft_in1k`** (Apache-2.0, 19.8M, IN-22k SSLD) at **1280-1536 px** (~56 GMACs at 1024), or **`resnet50d.ra4_e3600_r224_in1k`** at 1024. Why: a cheap high-res CNN for ensemble diversity. RN50 has the best frozen-probe IQA evidence among standard backbones, and HGNetV2 is the PP-OCR server backbone family without any text training (no borderline issue).
6. (Optional, **borderline: ask the course staff first**) **Donut Swin-B encoder from `naver-clova-ix/donut-base`** (MIT) at **1280x960 to 2560x1920**. Why: the only permissive encoder natively pretrained at document resolution to read text, so it should be the most legibility-sensitive. It is OCR-trained, so confirm it is allowed before relying on it.

Avoid or flag: ConvNeXt V2 (all FCMAE weights), MAE, Hiera, RegNetY-SWAG, Nougat (all CC-BY-NC); LayoutLMv3 (CC-BY-NC-SA, needs OCR text); AIMv2 (apple-amlr); FastViT (Apple custom); pyiqa-packaged weights (PolyForm Noncommercial); TrOCR or any recognizer (forbidden at inference).
