# Experiment index (combination series, 7 Dec)

Every run in `configs/combo/`, what it is, and its out-of-fold result against the run it builds on, from
`scripts/compare.py` (page bootstrap, 95% interval) on 7 Dec. "Single" is the out-of-fold RMSE of one model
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
| c9_bgaug | c8_dinov3 | + bgaug on the photo view | CNX-T DINOv3 | 0.0987 | −0.0012 [−0.0025, +0.0001] | −0.0009 | 0.12769 | kept |
| c9 + linear | c9_bgaug | + linear calibration (upload only) | | | | | 0.12233 | test |
| c9_tta_mirror | c9_bgaug | + mirror at test time | | 0.0986 | −0.0000 [−0.0004, +0.0003] | −0.0001 | | no effect |
| c9_seeds2 | c9_bgaug | c9 on seeds 10 11 12 | | | (no shared seeds) | | | confirmation |
| c10_rect200 | c8_dinov3 | rect view at 200 dpi (2339 px) | | 0.1001 | +0.0002 [−0.0003, +0.0008] | +0.0000 | | dropped |
| c11_bgaug_rect200 | c9_bgaug | c9 + c10 (seed 7 only) | | 0.0991 | −0.0001 [−0.0014, +0.0012] | −0.0001 | | dropped |
| c12 (c12_nopseudo_ck) | c9_bgaug | without pseudo-labels | CNX-T DINOv3 | 0.0959 | −0.0028 [−0.0057, +0.0001] | −0.0012 | **0.11053** | kept |
| c12_tta_flips4 | c12 | + TTA flips4 | | 0.0942 | −0.0017 [−0.0031, −0.0003] | −0.0018 | | kept |
| c12_all | c12 | trained on every photograph, seeds 7 8 9 (no OOF) | | | | | 0.11150 | test |

## 4-fold era (4 strict-group folds, seeds 42 1 2): the current split

c19 = c12's config on 4 folds (c9_4fold without pseudo-labels): two views, bgaug, masks v4, DINOv3 ConvNeXt-T,
lr 2e-5, 12 epochs, 768 px. Rejected runs stopped after seed 42 and are compared on seed 42 only.

| run | built on | change | backbone | single | diff vs parent [95%] | calibrated diff | public | verdict |
|---|---|---|---|---|---|---|---|---|
| c19 | c9_4fold | base of the 4-fold era | CNX-T DINOv3 | 0.1007 | | | 0.11222 | base |
| c19_tta_flips4 | c19 | + TTA flips4 | | 0.0987 | −0.0020 [−0.0039, −0.0000] | −0.0021 | | kept |
| c13_cnx_small | c19 | ConvNeXt-S (seed 42) | CNX-S DINOv3 | 0.1011 | +0.0036 [−0.0003, +0.0071] | +0.0028 | | dropped |
| c14 | c19 | ViT-B/16, lr 5e-5, layer decay 0.75 | ViT-B DINOv3 | 0.0990 | −0.0017 [−0.0067, +0.0033] | **−0.0049** | | kept |
| c14_tta_flips4 | c19_tta_flips4 | c14 + TTA flips4 | ViT-B DINOv3 | 0.0965 | −0.0022 [−0.0063, +0.0018] | **−0.0049** | 0.10915 | base (ViT) |
| c15_pseudocal | c9_4fold | calibrated pseudo-labels | | | | | | parked (audit) |
| c16_swa | c19 | SWA, epochs 9-12 | | 0.1034 | +0.0026 [+0.0014, +0.0040] | +0.0037 | | worse |
| c17_layerdecay | c19 | layer decay 0.85 (seed 42) | | 0.1105 | +0.0130 [+0.0083, +0.0173] | +0.0122 | | rejected |
| c18_testspread | c19 | label-shift weights (fold 0) | | | +0.0168 (fold 0) | | | rejected |
| c21_photoonly | c19 | photo view only (seed 42) | | 0.1144 | +0.0169 [+0.0119, +0.0219] | +0.0145 | | rejected |
| c22_dinov2 | c19 | DINOv2 ViT-B/14 at 644 px (seed 42) | ViT-B DINOv2 | 0.1003 | +0.0028 [−0.0004, +0.0059] | +0.0020 | | seeds 1 2 queued |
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
| c28_vitb_all | c14_tta_flips4 | c14 + masks v5 + p05 + train flips + TTA flips4 | ViT-B DINOv3 | 0.0969 | +0.0004 [−0.0018, +0.0027] | −0.0001 | 0.11082 | no effect |
| c29_cnx_all | c19_tta_flips4 | c19 + masks v5 + p05 + train flips + TTA flips4 | CNX-T DINOv3 | 0.0980 | −0.0008 [−0.0024, +0.0009] | −0.0001 | | kept |
| c29_oofeval | c29 | c29's weights scored on the oof views | | 0.0981 | +0.0001 [−0.0002, +0.0004] | −0.0000 | | reference for c30 |
| c29_tta_cross | c29 | TTA: each view flipped on its own (16 pairs) | | 0.0980 | −0.0000 [−0.0000, +0.0000] | +0.0000 | | no effect |
| c30_cnx_oofviews | c29_oofeval | c29 trained on the oof views | | 0.0976 | −0.0005 [−0.0015, +0.0004] | −0.0011 [−0.0022, −0.0000] | | kept |
| c31_cnx_matched | c29 | views share their flips in training | | 0.0987 | +0.0007 [−0.0004, +0.0021] | +0.0011 | | dropped |
| **c32_cnx_all2** | c29 | + 18 epochs + rect view 1086 x 768 | CNX-T DINOv3 | **0.0939** | **−0.0041 [−0.0062, −0.0019]** | **−0.0050** | 0.11097 | **best single** |
| **c33_vitb_all2** | c28 | + 18 epochs + rect view 1088 x 768 | ViT-B DINOv3 | **0.0923** | **−0.0047 [−0.0073, −0.0025]** | −0.0044 | | **best single** (ens 0.0914; vs c32 −0.0017 [−0.0057, +0.0023]) |
| c32_oofeval | c32 | c32's weights scored on the oof views | | 0.0942 | +0.0003 [−0.0001, +0.0008] | +0.0002 | | reference for c34 |
| c34_cnx_all3 | c32_oofeval | c32 trained on the oof views | CNX-T DINOv3 | 0.0947 | +0.0005 [−0.0004, +0.0014] | +0.0003 | | no effect (oof views: c30 −0.0005, c34 +0.0005) |
| c35_cnx_photo1024 | c32 | photo view 1024 x 1024 | CNX-T DINOv3 | 0.0967 | +0.0028 [+0.0019, +0.0038] | +0.0039 | | worse |
| c36_cnx_rect1448 | c32 | rect view 1448 x 1024 | CNX-T DINOv3 | | | | | queued |
| h32_lr3e5 | c32 | lr 3e-5 | | 0.0956 | +0.0017 [+0.0003, +0.0031] | +0.0019 | | worse |
| h32_dp0 | c32 | drop-path 0 | | | | | | queued |
| h33 lr 3e-5, 8e-5 / layer decay 0.65, 0.85 | c33 | sweep (gate passed: c33 vs c14 flips4 −0.0043 [−0.0071, −0.0016]) | | | | | | running / queued |
| c12_drop0-5 (nest) | c12 | T52 nested check: does training on more photographs help | | | | | | running |
| c9_4fold | c9 | c9 (with pseudo-labels) on 4 folds | | | | | | queued |

## Blends (uploads)

| blend | members | OOF ens | public |
|---|---|---|---|
| c32 + c14 flips4, 50/50 | c32, c14_tta_flips4 | 0.0895 | 0.10752 |
| c32 + c14 flips4, 50/50, nested linear calibration | c32, c14_tta_flips4 | 0.0904 | **0.10652** (best so far) |
