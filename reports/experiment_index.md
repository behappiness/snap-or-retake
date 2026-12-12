# Experiment index (combination series, 7-8 Dec)

Every run in `configs/combo/`, what it is, and its out-of-fold result against the run it builds on, from
`scripts/compare.py` (page bootstrap, 95% interval) on 7-8 Dec. "Single" is the out-of-fold RMSE of one model
averaged over seeds; "ens" is the seeds' ensemble. A diff inside its interval's reach of zero is "no effect shown".
Earlier single-trick screening (T01-T83) is in TRICKS.md; full-size runs before the combination are in EXPERIMENTS.md.

## Building blocks

| name | what it is |
|---|---|
| photo view | the whole photograph, letterboxed to 768 x 768 |
| rect view | the page cut out with SAM corners and warped flat (rectified), 768 x 768 unless stated |
| two views | both views through one shared backbone, pooled (avg + max), concatenated, one linear head (T15) |
| masks v4 / v5 | SAM page masks: v4 = SAM 1 with the ranker (T74); v5 = SAM 2.1 + point grid (T80) |
| p05 | whole photograph as the rect view when the ranker is unsure of its page (p < 0.5, T74b / c24) |
| oof views | training photographs' pages picked by a ranker fitted without their fold (T82) |
| bgaug | page-aware augmentation of the photo view: new background, page turn and shift, brightness (T77) |
| train flips | upside down half the time, plus the mirror (`train.rotate: "180"`, T60 / c23) |
| TTA flips4 | test-time average over the photograph, mirror, upside down and both (T60) |
| pseudo | pseudo-labelled test photographs from the views11 blend (T55) |
| calibrated | score after the nested linear map every final submission gets |

## 6-fold era (60 pages in 6 strict groups, seeds 7 8 9)

| run | built on | change | backbone | single | diff vs parent [95%] | calibrated diff | public | verdict |
|---|---|---|---|---|---|---|---|---|
| c6_proxy | proxy | reference: ImageNet ConvNeXt-T, photo view only | CNX-T IN22k | 0.1148 | | | | base |
| c6_combo | c6_proxy | + rect view (200 dpi, old corners) + pseudo-labels | CNX-T IN22k | 0.1067 | −0.0081 [−0.0108, −0.0054] | −0.0095 | | kept |
| c7_rectv4 | c6_combo | rect view from v4 corners at 1448 px | CNX-T IN22k | 0.1021 | −0.0046 [−0.0063, −0.0029] | −0.0046 | | kept |
| c8_dinov3 | c7_rectv4 | DINOv3 ConvNeXt-T, lr 2e-5 | CNX-T DINOv3 | 0.0998 | −0.0023 [−0.0048, −0.0002] | −0.0026 | | kept |
| c9_bgaug | c8_dinov3 | + bgaug on the photo view | CNX-T DINOv3 | 0.0987 | −0.0012 [−0.0025, +0.0001] | −0.0009 | 0.12769 (private 0.12707) | kept |
| c9 + linear | c9_bgaug | + linear calibration (upload only) | | | | | 0.12233 (private 0.12013) | test |
| c9_tta_mirror | c9_bgaug | + mirror at test time | | 0.0986 | −0.0000 [−0.0004, +0.0003] | −0.0001 | | no effect |
| c9_seeds2 | c9_bgaug | c9 on seeds 10 11 12 | | | (no shared seeds) | | | confirmation |
| c10_rect200 | c8_dinov3 | rect view at 200 dpi (2339 px) | | 0.1001 | +0.0002 [−0.0003, +0.0008] | +0.0000 | | dropped |
| c11_bgaug_rect200 | c9_bgaug | c9 + c10 (seed 7 only) | | 0.0991 | −0.0001 [−0.0014, +0.0012] | −0.0001 | | dropped |
| c12 (c12_nopseudo_ck) | c9_bgaug | without pseudo-labels | CNX-T DINOv3 | 0.0959 | −0.0028 [−0.0057, +0.0001] | −0.0012 | **0.11053** (private 0.10555) | kept |
| c12_tta_flips4 | c12 | + TTA flips4 | | 0.0942 | −0.0017 [−0.0031, −0.0003] | −0.0018 | | kept |
| c12_all | c12 | trained on every photograph, seeds 7 8 9 (no OOF) | | | | | 0.11150 (private 0.10643) | test |

## 4-fold era (4 strict-group folds, seeds 42 1 2): the current split

c19 = c12's config on 4 folds (c9_4fold without pseudo-labels): two views, bgaug, masks v4, DINOv3 ConvNeXt-T,
lr 2e-5, 12 epochs, 768 px. Rejected runs stopped after seed 42 and are compared on seed 42 only.

| run | built on | change | backbone | single | diff vs parent [95%] | calibrated diff | public | verdict |
|---|---|---|---|---|---|---|---|---|
| c19 | c9_4fold | base of the 4-fold era | CNX-T DINOv3 | 0.1007 | | | 0.11222 (private 0.10581) | base |
| c19_tta_flips4 | c19 | + TTA flips4 | | 0.0987 | −0.0020 [−0.0039, −0.0000] | −0.0021 | | kept |
| c13_cnx_small | c19 | ConvNeXt-S (seed 42) | CNX-S DINOv3 | 0.1011 | +0.0036 [−0.0003, +0.0071] | +0.0028 | | dropped |
| c14 | c19 | ViT-B/16, lr 5e-5, layer decay 0.75 | ViT-B DINOv3 | 0.0990 | −0.0017 [−0.0067, +0.0033] | **−0.0049** | | kept |
| c14_tta_flips4 | c19_tta_flips4 | c14 + TTA flips4 | ViT-B DINOv3 | 0.0965 | −0.0022 [−0.0063, +0.0018] | **−0.0049** | 0.10915 (private 0.10911) | base (ViT) |
| c15_pseudocal | c9_4fold | calibrated pseudo-labels | | | | | | parked (audit) |
| c16_swa | c19 | SWA, epochs 9-12 | | 0.1034 | +0.0026 [+0.0014, +0.0040] | +0.0037 | | worse |
| c17_layerdecay | c19 | layer decay 0.85 (seed 42) | | 0.1105 | +0.0130 [+0.0083, +0.0173] | +0.0122 | | rejected |
| c18_testspread | c19 | label-shift weights (fold 0) | | | +0.0168 (fold 0) | | | rejected |
| c21_photoonly | c19 | photo view only (seed 42) | | 0.1144 | +0.0169 [+0.0119, +0.0219] | +0.0145 | | rejected |
| c22_dinov2 | c19 | DINOv2 ViT-B/14 at 644 px (seed 42) | ViT-B DINOv2 | 0.1003 | +0.0028 [−0.0004, +0.0059] | +0.0020 | | dropped 8 Dec (blend weight 0.01 next to c32 + c33; seeds 1 2 removed from the queue) |
| c23_flips | c19 | train flips | | 0.0990 | −0.0018 [−0.0041, +0.0004] | −0.0018 | | kept |
| c23_tta_flips4 | c19_tta_flips4 | train flips + TTA flips4 | | 0.0988 | +0.0000 [−0.0016, +0.0017] | +0.0004 | | kept (no extra) |
| c24_lowp_frame | c19 | p05 (whole photo when unsure) | | 0.0998 | −0.0010 [−0.0024, +0.0005] | −0.0009 | | kept |
| c25_masks_v5 | c19 | masks v5 | | 0.0998 | −0.0009 [−0.0027, +0.0009] | −0.0012 | | kept |
| c26_rect_hires | c19 | rect view 1086 x 768 (A4 shape) | | 0.0998 | −0.0009 [−0.0026, +0.0008] | −0.0016 | | kept |
| c27_aux_defects | c19 | aux targets: rating + defects (seed 42) | | 0.1085 | +0.0110 [+0.0075, +0.0147] | +0.0119 | | rejected |
| h1_lr1e5 | c19 | lr 1e-5 | | 0.1044 | +0.0037 [+0.0007, +0.0063] | +0.0030 | | worse |
| h2_lr4e5 | c19 | lr 4e-5 | | 0.1037 | +0.0030 [+0.0014, +0.0049] | +0.0025 | | worse |
| h3_ep18 | c19 | 18 epochs | | 0.1000 | −0.0007 [−0.0029, +0.0014] | −0.0008 | | kept |
| h4_dp02 | c19 | drop-path 0.2 (seed 42) | | 0.1046 | +0.0071 [+0.0032, +0.0115] | +0.0042 | | worse |
| c28_vitb_all | c14_tta_flips4 | c14 + masks v5 + p05 + train flips + TTA flips4 | ViT-B DINOv3 | 0.0969 | +0.0004 [−0.0018, +0.0027] | −0.0001 | 0.11082 (private 0.11081) | no effect |
| c29_cnx_all | c19_tta_flips4 | c19 + masks v5 + p05 + train flips + TTA flips4 | CNX-T DINOv3 | 0.0980 | −0.0008 [−0.0024, +0.0009] | −0.0001 | | kept |
| c29_oofeval | c29 | c29's weights scored on the oof views | | 0.0981 | +0.0001 [−0.0002, +0.0004] | −0.0000 | | reference for c30 |
| c29_tta_cross | c29 | TTA: each view flipped on its own (16 pairs) | | 0.0980 | −0.0000 [−0.0000, +0.0000] | +0.0000 | | no effect |
| c31_tta_cross | c31 | the same on c31 (views trained with shared flips) | | 0.0987 | +0.0000 [−0.0000, +0.0000] | +0.0000 | | no effect: under a linear head the views' contributions add, so crossing their flips changes nothing |
| c30_cnx_oofviews | c29_oofeval | c29 trained on the oof views | | 0.0976 | −0.0005 [−0.0015, +0.0004] | −0.0011 [−0.0022, −0.0000] | | kept |
| c31_cnx_matched | c29 | views share their flips in training | | 0.0987 | +0.0007 [−0.0004, +0.0021] | +0.0011 | | dropped |
| **c32_cnx_all2** | c29 | + 18 epochs + rect view 1086 x 768 | CNX-T DINOv3 | **0.0939** | **−0.0041 [−0.0062, −0.0019]** | **−0.0050** | 0.11097 (private 0.10719) | **best single** |
| **c33_vitb_all2** | c28 | + 18 epochs + rect view 1088 x 768 | ViT-B DINOv3 | **0.0923** | **−0.0047 [−0.0073, −0.0025]** | −0.0044 | 0.10963 (private 0.10901) | **best single** (ens 0.0914; vs c32 −0.0017 [−0.0057, +0.0023]) |
| c32_oofeval | c32 | c32's weights scored on the oof views | | 0.0942 | +0.0003 [−0.0001, +0.0008] | +0.0002 | | reference for c34 |
| c34_cnx_all3 | c32_oofeval | c32 trained on the oof views | CNX-T DINOv3 | 0.0947 | +0.0005 [−0.0004, +0.0014] | +0.0003 | | no effect (oof views: c30 −0.0005, c34 +0.0005) |
| c35_cnx_photo1024 | c32 | photo view 1024 x 1024 | CNX-T DINOv3 | 0.0967 | +0.0028 [+0.0019, +0.0038] | +0.0039 | | worse |
| c36_cnx_rect1448 | c32 | rect view 1448 x 1024 | CNX-T DINOv3 | 0.0951 | +0.0012 [−0.0001, +0.0024] | +0.0007 [−0.0005, +0.0020] | | dropped (worse on every score, ensemble 0.0938 vs 0.0928) |
| c32_rerun | c32 | c32 fold 0 seed 42 trained again, same GPU and code | CNX-T DINOv3 | 0.0936 (fold 0) | predictions identical to c32's | | | determinism check: a run repeats bit for bit |
| c39_cnx_bright05 | c32 | brightness 0.95-1.05 instead of 0.9-1.1 (fold 0, seed 42 only) | CNX-T DINOv3 | 0.0942 (fold 0) | +0.0006 [−0.0017, +0.0027] (10 pages) | | | no effect shown; 0.9-1.1 stays |
| h32_lr3e5 | c32 | lr 3e-5 | | 0.0956 | +0.0017 [+0.0003, +0.0031] | +0.0019 | | worse |
| h32_dp0_b8 | c32 | drop-path 0, on the RTX 3070 (batch 8 x accum 2: other random draws, as a seed change) (seed 42) | CNX-T DINOv3 | 0.0947 | +0.0021 [−0.0006, +0.0050] | +0.0013 | | worse-leaning (weighted +0.0035): drop-path 0.1 stays |
| h33_lr3e5 | c33 | lr 3e-5 (seed 42) | ViT-B DINOv3 | 0.0990 | +0.0059 (seed 42) | | | rejected |
| h33_wu02 | c33 | warmup 0.2 of the steps instead of 0.1, rented 3090 (seed 42) | ViT-B DINOv3 | 0.0956 | +0.0025 [+0.0010, +0.0044] | +0.0025 | +0.0025 | worse |
| h32_wu02 | c32 | warmup 0.2 instead of 0.1, rented 3090 (seed 42) | CNX-T DINOv3 | 0.0941 | +0.0015 [+0.0000, +0.0029] | +0.0036 | +0.0014 | worse; warmup stays 0.1 |
| h33_ld065 | c33 | layer decay 0.65 instead of 0.75, rented 3090 (seed 42) | ViT-B DINOv3 | 0.1000 | +0.0069 [+0.0042, +0.0099] | +0.0070 | +0.0065 | worse; layer decay stays 0.75 |
| h33 lr 8e-5 / layer decay 0.65, 0.85 | c33 | sweep (gate passed: c33 vs c14 flips4 −0.0043 [−0.0071, −0.0016]) | | | | | | queued (after c40, c42) |
| c12_drop0-5 (nest) | c12 | T52 nested check: does training on more photographs help | | | drop-fold ensemble +0.0066 [+0.0023, +0.0112] vs 3 full-data seeds | | | done: final models are trained on every photograph |
| c9_4fold | c9 | c9 (with pseudo-labels) on 4 folds | | | | | | removed from the queue 8 Dec (user) |
| c37_cnx_pseudo | c32 | + pseudo-labels from the c32 + c33 calibrated blend (T55, `pseudo/c32c33_cal`) (seed 42) | CNX-T DINOv3 | 0.0917 | −0.0009 [−0.0031, +0.0015] | −0.0013 [−0.0038, +0.0012] | | promising, inside the noise; seeds 1 2 parked (balancing first) |
| c38_cnx_ep24 | c32 | 24 epochs (seed 42) | CNX-T DINOv3 | 0.0939 | +0.0013 [−0.0005, +0.0030] | +0.0009 [−0.0008, +0.0026] | | worse on the test-weighted score (+0.0028 [+0.0005, +0.0051]); seeds 1 2 parked, not worth resuming |
| c40_vitb_ep24 | c33 | 24 epochs (seed 42) | ViT-B DINOv3 | 0.0935 | +0.0004 [−0.0012, +0.0021] | +0.0002 [−0.0013, +0.0018] | | no effect (as c38 on the ConvNeXt): 18 epochs stay; seeds 1 2 last in the queue |
| c42_cnx_maskch | c32 | page mask as a second input channel (T12) | CNX-T DINOv3 | 0.0948 | +0.0009 [+0.0000, +0.0018] | +0.0007 [−0.0003, +0.0017] | | dropped: worse on the test-weighted score, +0.0014 [+0.0004, +0.0023]; ensemble 0.0931 vs 0.0928 |
| c32_tta_shift | c32 | test-time ±16 px shifts added to the four flips (T60), re-predicted | | 0.0937 | −0.0002 [−0.0005, +0.0001] | −0.0003 [−0.0005, −0.0000] | | no effect on the blend (0.0881 vs 0.0882): not adopted |
| c33_tta_shift | c33 | the same on the ViT | | 0.0926 | +0.0003 [+0.0000, +0.0006] | +0.0003 [+0.0001, +0.0006] | | worse |
| c32_fp16, c41_cnx_ssl | c32 | on Kaggle T4s in float16: c32, and c32 from the p1 backbone (T56 masked feature prediction on train + test pixels) | CNX-T DINOv3 | | | | | Kaggle (smoke test first) |
| c7_rectv4m3 | | config only (5 Dec), never run | | | | | | empty folder |
| c53_cnx_bal010max | c32 | bin balancing ratio 0.1, nothing downsampled (target max), seed 42 | CNX-T DINOv3 | 0.0977 | +0.0051 [+0.0035, +0.0065] | +0.0053 | | worse; bias below 0.2 +0.164 vs +0.138 |
| c54_cnx_bal005max | c32 | bin balancing ratio 0.05, nothing downsampled, seed 42 | CNX-T DINOv3 | 0.0980 | +0.0054 [+0.0034, +0.0072] | +0.0077 | | worse: every training-photo balancing (c48, c49, c53, c54) lost 0.005-0.006 |
| c51_cnx_lossw025 | c32 | balancing as loss weights (bins 0.05, ratio 0.25), seed 42 | CNX-T DINOv3 | 0.0979 | +0.0053 [+0.0030, +0.0076] | +0.0074 | +0.0045 | worse, like sampling balancing; slope 1.065 vs 1.021 |
| c58_cnx_selfpseudo | c32 | self-training: pseudo-labels from c32's own shift-corrected fold models (`pseudo/c32self_shift`), seed 42 | CNX-T DINOv3 | 0.0948 | +0.0022 [+0.0004, +0.0039] | +0.0028 | +0.0024 | worse: the blend teacher (c37) helps, the model's own labels do not |
| c59_vitb_selfpseudo | c33 | ViT self-training: pseudo-labels from c33's own shift-corrected fold models (`pseudo/c33self_shift`), seed 42, rented 3090 | ViT-B DINOv3 | 0.0917 | −0.0014 [−0.0027, −0.0001] | −0.0020 [−0.0033, −0.0006] | −0.0011 | better; with c32 0.0875 vs 0.0879, weighted −0.0009 [−0.0015, −0.0001]: error corr with c32 0.802 (c33 0.796), unlike the blend-taught c57 (0.879) |
| c60_cnx_pseudo_up | c37 | + upsampling the low pseudo-labelled test photos (`train.pseudo.bins` 0.05, ratio 0.25, target max), seed 42 | CNX-T DINOv3 | 0.0908 | −0.0009 [−0.0020, −0.0000] | −0.0008 | −0.0009 | slightly better than c37 but the low end is unchanged (bias below 0.2 +0.137 vs +0.137); with c33 0.0886 vs 0.0879 for c32 + c33 (logs/_c60.py); 10 Dec, seeds 42 + 1 (seed 1 on the RTX 3060): −0.0014 [−0.0021, −0.0007], weighted −0.0012 [−0.0024, −0.0001], calibrated −0.0016 [−0.0024, −0.0009] vs c37 |
| c41_cnx_ssl | c32 | from the p1 backbone (T56 masked feature prediction, Kaggle), seed 42 | CNX-T DINOv3 | 0.0925 | −0.0001 [−0.0024, +0.0019] | −0.0002 | | no effect |
| c55_cnx_quadrefit | c32 | rect corners fitted to the page mask (rectify --refine-iou, quad IoU 0.995), seed 42 | CNX-T DINOv3 | 0.0936 | +0.0010 [−0.0004, +0.0024] | +0.0009 | | worse-leaning (weighted +0.0019 [+0.0005, +0.0034]); rect_v5_p05 stays |
| c46_r50_arniqa | c32 | ResNet-50 from ARNIQA's quality-aware encoder (user: allowed), lr 1e-4 (seed 42) | ResNet-50 IQA | 0.1228 | +0.0302 [+0.0249, +0.0356] | +0.0257 | | rejected (> +0.02) |
| c47_r50_contrique | c32 | ResNet-50 from CONTRIQUE's encoder, lr 1e-4 | ResNet-50 IQA | 0.1307 (fold 0) | +0.0371 (fold 0) | | | rejected after fold 0 |
| c43_cnx_small_dinov3 | c32 | DINOv3 ConvNeXt-S | CNX-S DINOv3 | 0.0989 | +0.0063 [+0.0033, +0.0091] | +0.0081 | +0.0071 | worse; RTX 3060 (counts as a seed change), seed 42 |
| c56_vitb_ssl | c33 | from the p2 backbone (T56 masked feature prediction, cells 50%, 6 epochs on Kaggle T4s), seeds 42 1 2 | ViT-B DINOv3 | 0.0907 | −0.0015 [−0.0035, +0.0003] | −0.0029 [−0.0062, −0.0000] | −0.0012 | better on every seed (0.0914 / 0.0895 / 0.0912 vs 0.0931 / 0.0910 / 0.0926), mostly fold 3; with c32 0.0875 vs 0.0877, weighted 0.0970 vs 0.0980 (−0.0010 [−0.0026, +0.0004]); error corr with c32 0.831 vs 0.817 |
| p3_cnx / p3_vit | p1 / p2 | T56 pretraining on a 3090: 128-px blocks at 66%, 16 epochs (ConvNeXt lr 3e-5); fine-tuned as c63 / c62, 3 seeds | | | | | | p3_cnx loss 0.102 at epoch 13, 0.108 at 16 (EMA-teacher drift, hypothesis); epochs 10-16 kept: if c63 disappoints, try epoch 13 |
| c62_vitb_ssl3 | c33 | from the p3_vit backbone (66%, 8-cell blocks, 16 epochs), seed 2 only (vast.ai G, counts as a seed change) | ViT-B DINOv3 | 0.0939 | (seed 2: c33 0.0926, c56 0.0912) | | | worse than c33 and c56 on seed 2: the harder pretraining loses p2's gain |
| c63_cnx_ssl3 | c32 | from the p3_cnx backbone (final epoch 16), seed 42 | CNX-T DINOv3 | 0.0958 | +0.0032 [+0.0008, +0.0054] | +0.0025 | +0.0030 | worse; stopped after seed 42 |
| c66_cnx_ssl3e13 | c32 | from p3_cnx epoch 13 (the loss minimum), RTX 3060, seed 42 | CNX-T DINOv3 | 0.0971 | +0.0044 [+0.0020, +0.0068] | +0.0042 | +0.0040 | worse than every c32 seed (0.0926 / 0.0949 / 0.0942) and than c63 (+0.0032): p3_cnx dropped, early epoch does not rescue it |
| c70_cnx_data8 | c32 | c32 on the final page data (mask_final5, rect_v8_p05); nothing else differs (config diff), seeds 42 1 2 | CNX-T DINOv3 | 0.0952 | +0.0013 [+0.0003, +0.0024] | +0.0012 [−0.0002, +0.0025] | +0.0018 [+0.0007, +0.0029] | worse on every seed (+0.0021 / +0.0014 / +0.0004; c32 0.0926 / 0.0949 / 0.0942, c70 0.0947 / 0.0963 / 0.0946), ensemble 0.0928 → 0.0941. But only 15 of 1841 train masks differ (IoU < 0.999) and 1627 photos have identical rect corners, and those carry the loss (SSE +0.41 of +0.45; logs/_v8_loss.py): hypothesis, the change acts on the training run like a seed change rather than through worse inputs; with the seed spread (sd ~0.0012) the 3-seed difference is ~1.3 sd |
| c74_cnx_pn1 | c70 | from pn1_cnx (masked dense conv, cells 60%, lr 1e-5, 8 epochs, v8 data), seed 42 | CNX-T DINOv3 | 0.0957 | +0.0010 [−0.0013, +0.0034] | +0.0011 | +0.0002 | no effect shown |
| c75_cnx_pn2 | c70 | from pn2_cnx (as pn1, lr 5e-6), seed 42 | CNX-T DINOv3 | 0.0965 | +0.0017 [−0.0008, +0.0046] | +0.0017 | +0.0004 | no effect shown; Spearman 0.8800 vs 0.8938 (pn1 0.8875). Fourth ConvNeXt pretraining without a gain (p3, p3 e13, pn1, pn2): ConvNeXt pretraining stopped (10 Dec) |
| c76_cnx_tear | c70 | + the tear measure (SAM v8 raw outline vs its hull) as a side feature into the head (T14), seeds 42 1 2 (1 2 on rented L) | CNX-T DINOv3 | 0.0950 | −0.0002 [−0.0013, +0.0008] | −0.0001 [−0.0014, +0.0013] | −0.0002 [−0.0013, +0.0009] | no effect: seeds −0.0015 / −0.0008 / +0.0016 (seed 42 was luck); with c81 (no gain on v5) the tear measure is dropped (10 Dec, user) |
| c81_cnx_v5_tear | c32 | c32 (v5 data) + the tear measure, seed 42 (seed 1 stopped at fold 2 when the user chose v8b; rented N) | CNX-T DINOv3 | 0.0934 | +0.0008 [−0.0009, +0.0024] | +0.0003 | +0.0017 [−0.0000, +0.0034] | tear helps on v8 (c76 −0.0015) but not on v5: an interaction, or noise; seed-42 grid v5 0.0926 / v5+tear 0.0934 / v8 0.0947 / v8+tear 0.0932 |
| c78_cnx_pseudo | c70 | + pseudo-labels from the c70 + c72 blend, shift_gap-corrected, per-fold teachers (the c37 recipe on v8), seed 42 | CNX-T DINOv3 | 0.0907 | −0.0041 [−0.0061, −0.0019] | −0.0043 [−0.0070, −0.0015] | −0.0058 [−0.0083, −0.0034] | better on every fold (−0.0015 / −0.0013 / −0.0085 / −0.0034); in the pair with c72 (like for like, c70 seed 42): −0.0006 [−0.0017, +0.0005], weighted −0.0010 [−0.0024, +0.0004] (shift_gap); error corr with c72 0.806 → 0.878 (it learns the ViT); three members (c70 + c78 + c72): −0.0004 at best: no pair gain shown, as c37 |
| c83_cnx_pseudo_up | c78 | + the pseudo-labelled test photographs balanced by their labels (the c60 rule: bins below the largest lifted by ratio 0.25), seed 42 (rented L) | CNX-T DINOv3 | 0.0891 | −0.0016 [−0.0023, −0.0008] | −0.0014 [−0.0022, −0.0006] | −0.0019 [−0.0027, −0.0011] | better on every fold (−0.0030 / −0.0008 / −0.0016 / −0.0009), as c60 on c37 (−0.0014); vs c70 −0.0057; in the pair with c72 (shift_band, like for like): −0.0013 [−0.0025, −0.0001], weighted −0.0015 [−0.0031, +0.0001] (c78: −0.0005): the first ConvNeXt pseudo-label pair gain outside the noise; error corr with c72 0.884 |
| c79_vitb_selfpseudo | c72 | + its own pseudo-labels (c72 fold models, shift_band; the c59 recipe on v8 and pv1), seed 42 | ViT-B DINOv3 | 0.0922 | +0.0008 [−0.0004, +0.0021] | +0.0001 | +0.0011 [−0.0001, +0.0022] | no gain on the pretrained ViT (folds +0.0005 / −0.0007 / +0.0025 / +0.0005), unlike c59 on c33: hypothesis, the pv1 pretraining already adapted it to the test photographs |
| c103_vitb_iter2_student | c101 | the second pseudo-label iteration: c101 taught by the first-iteration student pair c100 + c101 (shift_gap, `data/work/pseudo/iter2_gap`: corr 0.9994 with the iteration-1 labels, typical change 0.010), all data, seeds 42 1 2 3 on rented 4090s, 4 on a 3090 | ViT-B DINOv3 | – | no fold run | – | alone **0.09978** (predicted 0.1050; c101 0.09999); private 0.10034 (c101 0.10000) | final pick 2 (user): equal to c101 within the board's noise |
| c102_cnx_iter2_student | c100 | the second iteration for the ConvNeXt (same labels as c103) | CNX-T DINOv3 | – | no fold run | – | – | parked (11 Dec 18:08, user): not submitted |
| c101_vitb_ocr_student | c98 | + pseudo-labels from the OCR teacher pair c99 + c98 (shift_gap, `final_ocr_gap`: corr 0.9995 with the c87 + c88 labels, typical change 0.008) + the c83 upsampling; all data, 5 seeds (rented 4090s) | ViT-B DINOv3 | – | no fold run (stand-in c94) | – | alone **0.09999** (predicted 0.1053; private 0.10000); with c100 **0.10016** (0.1031; private 0.10069) | final pick 2 candidates |
| c100_cnx_final_ocr_student | c99 | the c91 recipe with OCR: pseudo-labels from c99 + c98 (shift_gap), upsampled; all data, 5 seeds (4 on the 3090s, 1 rented) | CNX-T DINOv3 | – | no fold run (stand-in c83) | – | with c98 **0.10042** (predicted 0.1019; private 0.10032) | final pick 1 (selected) |
| c99_cnx_final_ocr | c88 | + the OCR auxiliary targets (0.01; config identical to c92); all data, 5 seeds (3 on a 3090, 2 rented) | CNX-T DINOv3 | – | fold version c92 | – | with c98 **0.10220** (predicted 0.1024; private 0.10132) | the OCR teacher half |
| c98_vitb_pv1b_ocr | c97 | + the OCR auxiliary targets (0.01); all data, 5 seeds (1 on a 3090, 4 rented) | ViT-B DINOv3 | – | no pv1b + OCR fold run (stand-in c93) | – | see c99, c100 | OCR on both (user, 11 Dec 12:40) |
| c97_vitb_pv1b | c72 | the ViT pretraining redone on the v8b views (`pv1b_vit`: loss 0.1618 vs pv1 0.1624 after 6 epochs), seed 42 | ViT-B DINOv3 | 0.0905 | −0.0009 [−0.0017, −0.0001]; weighted −0.0011 [−0.0020, −0.0003] | −0.0008 [−0.0016, +0.0000] | – | adopted: the base ViT (fold 0 −0.0004, the gain spread over the folds) |
| c96_cnx_vitpseudo_up | c83 | c83 taught by the ViT alone (`c72self_band`) instead of the pair, seed 42 on the RTX 3060 (c83: a 4090) | CNX-T DINOv3 | 0.0887 | −0.0004 [−0.0023, +0.0017]; weighted −0.0016 [−0.0039, +0.0008] | −0.0010 [−0.0033, +0.0014] | – | no: alone no effect shown, and in the pair with c97 worse (0.0878 vs c83 + c97 0.0870): its errors follow the ViT's (corr 0.919 vs 0.880) |
| c94_vitb_pairpseudo_up | c72 | the ViT taught by the pair (`c70c72_gap`) + the c83 upsampling, seed 42 | ViT-B DINOv3 | 0.0893 | −0.0021 [−0.0043, +0.0001]; weighted −0.0019 [−0.0039, +0.0000] | −0.0020 [−0.0042, −0.0001] | – | better alone, worse in the pair: c83 + c94 0.0881 vs c83 + c97 0.0870 (error corr with c83 0.935): two students of one teacher err alike; on the board the reverse (c101) |
| c93_vitb_ocraux | c72 | + auxiliary targets from training-time OCR (Tesseract 5 on each training page at 200 dpi in its language: word confidences, counts; r(conf_mean, usability) 0.834), weight 0.01, seeds 42 1 2 (rented 4090s: seed 42 one fold each, seeds 1 2 two folds each) | ViT-B DINOv3 | 0.0901 | −0.0006 [−0.0013, +0.0001] | −0.0008 [−0.0016, +0.0000] | −0.0006 [−0.0014, +0.0002] | every seed better (−0.0008 / −0.0008 / −0.0005), folds 0 and 1 better on all three seeds (−0.0018 to −0.0033), fold 2 about zero, fold 3 worse on all three (+0.0009 / +0.0007 / +0.0001); in the pair with c83 (3 seeds each) 0.0868 vs 0.0871; ensemble 0.0894 vs 0.0901. A consistent lean the 60 pages cannot separate from zero: not adopted by the agreed rule (interval below zero; 11 Dec 02:50), the base ViT goes on as c97 (pv1b, no OCR) |
| c90_vitb_selfpseudo_up | c72 | c79 + its pseudo-labelled test photographs upsampled by label (the c83 bin rule), seed 42 (4 rented 4090s, one fold each) | ViT-B DINOv3 | 0.0922 | +0.0008 [−0.0003, +0.0020] | +0.0004 [−0.0007, +0.0015] | +0.0010 [−0.0000, +0.0020] | no gain, as c79 (0.0922 both): upsampling does not rescue self-training on the pretrained ViT; in the pair with c83 0.0883 vs 0.0874 for c83 + c72 (11 Dec) |
| c92_cnx_ocraux | c85 | c85 + the OCR auxiliary targets (as c93, weight 0.01); seed 42 on the RTX 3060 (as c85), seed 1 of both on two rented 4090s (each fold pair on one machine) | CNX-T DINOv3 | 0.0918 | −0.0018 [−0.0037, +0.0002] | −0.0004 [−0.0024, +0.0017] | −0.0033 [−0.0055, −0.0009] | 2 seeds (42: −0.0002, 1: −0.0024); folds 2 and 3 better on both seeds (−0.0066 / −0.0071, −0.0014 / −0.0020), fold 1 worse on both (+0.0058 / +0.0034); ensemble 0.0912 vs 0.0928. Not adopted by the agreed rule (RMSE interval touches zero), but a stronger lean than c93 on the ViT and the calibrated interval is below zero: for the user (11 Dec 03:40) |
| c85_cnx_v8b | c70 | c70 on the v8b views (no low-p fallback, frame rule off; 61 train views change), seed 42 on the RTX 3060 (a seed change) | CNX-T DINOv3 | 0.0909 | −0.0039 [−0.0056, −0.0022] | −0.0042 | −0.0046 | better on every fold, but the 61 changed photos carry only −0.197 of the −1.288 SSE change (their RMSE 0.1195 → 0.1051); the rest is on unchanged photos, as a seed / GPU change: v8b genuinely fixes its photos (~−0.0006), the remainder is not attributable |
| c70_4090 | c70 | c70 itself, seed 42, on a rented RTX 4090 (the reference for c86): the GPU change alone | CNX-T DINOv3 | 0.0950 | +0.0003 [−0.0008, +0.0012] | −0.0000 | +0.0000 | folds +0.0017 / +0.0005 / −0.0014 (fold 3: −0.0014), overall almost nothing: a GPU change moves single folds by up to ~0.002 but the pooled score far less than c85 moved |
| c86_cnx_smartdoc | c70_4090 | + SmartDoc-QA as supplementary labelled data (620 photographs of documents 1-20, relabelled with Tesseract 5 on rectified pages: mean 0.784 vs ours 0.748; SAM v8 views), seed 42 on the same rented 4090 | CNX-T DINOv3 | 0.0974 | +0.0024 [−0.0017, +0.0065] | +0.0036 [−0.0005, +0.0077] | +0.0009 | worse: folds +0.0014 / −0.0009 / −0.0046 / +0.0121 (fold 3 beyond the one-fold noise), Spearman 0.8855 vs 0.8935, slope 1.054 vs 1.013 (more shrunk). SmartDoc dropped (10 Dec); hypothesis: lab photographs and best-of-eight labels pull predictions to the middle |
| c80_vitb_patchpool | c72 | the ViT pooled over its patch tokens only (`model.pool_tokens: patch`; the T38 head check), seeds 1 2 (rented K, I; seed 42 stopped at 3 folds on J) | ViT-B DINOv3 | 0.0904 | +0.0003 [+0.0000, +0.0006] | +0.0001 [−0.0002, +0.0004] | +0.0003 [+0.0000, +0.0006] | slightly worse on both seeds (+0.0004 / +0.0002): the legacy pooling (CLS and registers in the max) stays |
| c77_vitb_tear | c72 | + the tear measure as a side feature (as c76), seed 42 | ViT-B DINOv3 | 0.0914 | +0.0000 [−0.0010, +0.0009] | −0.0001 | +0.0001 | no effect (folds −0.0002 / +0.0002 / −0.0006 / +0.0006); tear dropped for both families |
| c72_vitb_pv1 | c33 (c71 pending) | from pv1_vit (p2 recipe: cells 50%, lr 1e-5, 6 epochs; on a 3090 and the v8 data), seed 42 | ViT-B DINOv3 | 0.0914 | −0.0017 [−0.0039, +0.0005] | −0.0032 | −0.0014 | same as c56 on seed 42 (diff −0.0000 [−0.0007, +0.0006]; predictions differ, up to 0.14 per photo); vs c33 this mixes the data change and the pretraining: c71 (v8 baseline) decides; 10 Dec, seeds 42 1 2 (1 on rented G, 2 on rented I: seed changes): 0.0914 / 0.0897 / 0.0910, as c56 on the old data (0.0914 / 0.0895 / 0.0912) |
| c44_cnx_small_in22k | c32 | ImageNet-22k ConvNeXt-S, lr 1e-4, drop path 0.2 (seed 42) | CNX-S IN22k | 0.1004 | +0.0078 [+0.0052, +0.0105] | +0.0095 | | dropped: blend weight 0 next to c32 + c33 (nnls) |
| c45_cnx_base_dinov3 | c32 | DINOv3 ConvNeXt-B | CNX-B DINOv3 | | | | | Kaggle T4, seed 42 |

## All-data models (T52: every photograph, no OOF; judged by their fold versions)

| folder | config | seeds | test predictions | used in |
|---|---|---|---|---|
| c32_all | c32_cnx_all2 | 42 1 2 | `data/work/allpreds/c32_all.csv` | c32_c33_all_linear (0.10465) |
| c33_all | c33_vitb_all2 | 42 1 2 | `data/work/allpreds/c33_all.csv` | c32_c33_all_linear (0.10465) |
| c32_all_3070 | c32_cnx_all2_b8 (batch 8 x accum 2, RTX 3070) | 3 4 5 | `allpreds/c32_all_3070.csv` (~21:40) | for the final ConvNeXt group |

## Blends (uploads)

| blend | members | OOF ens | public | private |
|---|---|---|---|---|
| c32 + c14 flips4, 50/50 | c32, c14_tta_flips4 | 0.0895 | 0.10752 | 0.10491 |
| c32 + c14 flips4, 50/50, nested linear calibration | c32, c14_tta_flips4 | 0.0904 | 0.10652 | 0.10364 |
| c32 + c33, 50/50, nested linear calibration (8 Dec) | c32, c33 fold models | 0.0882 (calibrated) | 0.10671 (predicted 0.1058) | 0.10336 |
| c33 alone (8 Dec) | c33 fold models | 0.0914 | 0.10963 (predicted 0.1093) | 0.10901 |
| c32 + c33 all-data, 50/50, linear calibration from the fold versions (8 Dec) | c32_all, c33_all | 0.0882 (fold stand-in) | **0.10465** (predicted 0.1059) | 0.10265 |
| c32 + c33 all-data, calibration weighted to the test labels' spread (T84, 8 Dec) | c32_all, c33_all | 0.0888 | **0.10370** (predicted 0.1055; best so far) | 0.10108 |
| c32 + c33, each half all-data, half fold models (8 Dec) | c32_all + c32, c33_all + c33 | 0.0882 (fold stand-in) | 0.10553 (predicted 0.1058): fold models dilute | 0.10286 |

Single uploads with their public score are in the tables above; every upload, its hypothesis and its predicted score
are rows of `reports/submissions.csv`. The 98 late submissions of 12 Dec are after the close. 84 take apart the final chain's
corrections, single models and pairs, then older fold models, early architectures and blends never uploaded. 14 look
for the simplest model as good as the picks: `simple_*`, with the runs of `configs/simple/`. They are
`configs/blends/late/` and the unuploaded files of `configs/blends/`; their analysis is EXPERIMENTS.md, "Late
submissions". `reports/private_ranking.md` ranks every upload by its private score.
