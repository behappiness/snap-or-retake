# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | reference, instructor's 768 px results | | `configs/reference.yaml` | 0.169 | 0.184 | 0.230 | 0.178 | 0.194 | yes |
| 0b | reference at 512 px, instructor's CPU baseline | four folds fit the lab on CPU | | 0.190 | 0.199 | 0.238 | 0.190 | 0.207 | no |
| 0c | reference, rerun on our machine (RTX 3090, PyTorch 2.15; lab 5 E1) | is the starting point the same here? | `configs/reference.yaml` | 0.1748 | 0.1822 | 0.2286 | 0.1757 | 0.1936 | yes (the chain's start) |
| 1 | learning rate 1e-3 at 512 px | smaller updates may reduce oscillation and improve convergence | `configs/lr1e-3.yaml` | 0.1924 | 0.2042 | 0.2367 | 0.2005 | 0.2108 | no |
| 2 | pretrained ResNet-18 (timm `resnet18.a1_in1k`, ImageNet-1k), lr 3e-4, wd 0.01, batch 16; 768 px | ImageNet features already detect edges and texture; 1841 photographs are too few to learn them from scratch (lab 6) | `configs/s1_resnet18_768.yaml` | 0.1295 | 0.1234 | 0.1560 | 0.1438 | 0.1412 | yes |
| 3 | row 2 at 1024 px, read from a lossless grey cache at native resolution | small type loses its strokes at 768 px | `configs/s2_resnet18_1024.yaml` | 0.1293 | 0.1357 | 0.1667 | 0.1385 | 0.1450 | no (seed 1: 0.1454, vs row 2 seed 1: 0.1473) |
| 4 | row 3 + EMA of the weights (decay 0.998) | average out the noisy last steps | `configs/v_resnet18_1024_ema.yaml` | 0.1302 | 0.1350 | 0.1669 | 0.1391 | 0.1453 | no |
| 5 | row 2 with BCE on the soft target instead of MSE | predictions are shrunk towards the mean; BCE's gradient does not vanish near 1 | `configs/v_resnet18_768_bce.yaml` | 0.1217 | 0.1283 | 0.1574 | 0.1435 | 0.1409 | no (within seed noise) |
| 6 | row 2 with ConvNeXt-T (timm `convnext_tiny.fb_in22k_ft_in1k_384`, ImageNet-22k), lr 1e-4, wd 0.05, drop path 0.1 | a stronger, ImageNet-22k-pretrained backbone; ResNet-18 overfits the 60 pages | `configs/v_convnext_t_768.yaml` | 0.1219 | 0.1221 | 0.1264 | 0.1054 | 0.1184 | yes |
| 7 | row 6 at 1024 px from the lossless native cache | a stronger backbone may use the extra pixels that ResNet-18 could not | `configs/v_convnext_t_1024.yaml` | 0.1228 | 0.1198 | 0.1294 | 0.1081 | 0.1199 | no |
| 8 | row 6 with colour input (RGB, ImageNet statistics) | glare, shadow and stains may show better in colour; the backbone was trained on colour | `configs/v_convnext_t_768_rgb.yaml` | 0.1208 | 0.1195 | 0.1243 | 0.1097 | 0.1183 | no (equal) |
| 9 | row 6 with ConvNeXt-S (ImageNet-22k), drop path 0.2 | more capacity | `configs/v_convnext_s_768.yaml` | 0.1161 | 0.1228 | 0.1221 | 0.1110 | 0.1176 | no (within seed noise, 2x the cost) |
| 10 | row 6 with EfficientNetV2-S (ImageNet-21k), lr 3e-4, wd 0.01 | another backbone family, cheap at high resolution | `configs/v_effv2s_768.yaml` | 0.1240 | 0.1208 | 0.1490 | 0.1146 | 0.1286 | no |
| 11 | row 6 with average and maximum pooling side by side | the maximum lets the worst region of the page count, not only the average (pessimistic pooling, as in the DIQA literature) | `configs/v_convnext_t_768_avgmax.yaml` | 0.1207 | 0.1160 | 0.1210 | 0.1096 | 0.1166 | yes (seed 1: 0.1149, vs row 6 seed 1: 0.1169) |
| 12 | row 6 + auxiliary training targets (font size, calibrated human rating, 8 defect-tag shares), weight 0.01 per group, masked where unknown | the human view and the font size are extra supervision on the same photographs | `configs/v_convnext_t_768_aux01.yaml` | 0.1259 | 0.1271 | 0.1298 | 0.1113 | 0.1230 | no (font size is constant per page: it rewards recognising the page) |
| 13 | row 11 with the head at lr 1e-3 and the backbone at 1e-4 (lecture 6) | a new head needs larger steps than pretrained weights | `configs/v_convnext_t_768_lrsplit.yaml` | 0.1253 | 0.1111 | 0.1209 | 0.1059 | 0.1156 | no (within seed noise of row 11) |
| 14 | row 11 with LP-FT: 2 epochs of the head alone (lr 1e-3) on the frozen backbone first (lecture 6) | a random head's first gradients distort pretrained features | `configs/v_convnext_t_768_lpft.yaml` | 0.1302 | 0.1148 | 0.1776 | 0.1372 | 0.1453 | no (the probe's sigmoid saturated: train RMSE 0.336; retry with a smaller probe lr) |
| 15 | row 11 + ranking loss on synthetic degradations of training pages (blur, lower resolution, noise, darkness must not raise the prediction; weight 1, half of each batch) | teaches the direction of every degradation without labels | `configs/v_convnext_t_768_rank.yaml` | 0.1213 | 0.1225 | 0.1214 | 0.1061 | 0.1170 | no (row 11 on the new stack: 0.1162) |
| 16 | row 11 with three input channels: grey + Laplacian energy + gradient energy, measured at native resolution before the resize (`configs/data_sharp.yaml`) | stroke-level sharpness that the resize to 768 px averages away survives as a brightness level | `configs/v_convnext_t_768_sharp.yaml` | 0.1311 | 0.1180 | 0.1358 | 0.1213 | 0.1272 | no (the pretrained stem reads the extra maps as colour) |
| 17 | row 11 + the 1628 unlabelled test photographs with soft pseudo-labels: the mean of six models' fold checkpoints (rows 7-11, row 11 with seed 1), mirror TTA; a fold run only uses the checkpoints of its own fold, which never saw its validation photographs (`scripts/pseudo.py`) | the test pages are new layouts, phones and rooms: training on their pixels, with a stronger teacher's labels, adapts the features to them | `configs/v_convnext_t_768_pseudo.yaml` | 0.1151 | 0.1164 | 0.1162 | 0.1047 | 0.1125 | yes (row 11 on this stack: 0.1162) |
| 18 | row 11 with Muon (orthogonalised momentum, `src/muon.py`, lr 0.002) for the backbone weight matrices, AdamW for the rest | equal-sized updates in every direction instead of the few largest-gradient ones | `configs/v_convnext_t_768_muon.yaml` | 0.1257 | 0.1179 | 0.1245 | 0.1127 | 0.1200 | no (row 11 on this stack: 0.1162) |
| 19 | row 15 + the same ranking loss on 8 unlabelled test pages per step (only "degraded <= original", no test label) | adapts the features to the test phones and rooms without labels | `configs/v_convnext_t_768_ranktest.yaml` | 0.1193 | 0.1203 | 0.1216 | 0.1098 | 0.1173 | no (row 11 on this stack: 0.1162; its benefit, if any, is on the test domain) |
| 20 | row 17 with EfficientNetV2-S (row 10's settings) | a second student of another family, for the ensemble | `configs/v_effv2s_768_pseudo.yaml` | 0.1186 | 0.1174 | 0.1261 | 0.1162 | 0.1199 | no (side branch; without pseudo-labels the same network scores 0.1286) |
| 21 | row 17 with DINOv2 ViT-B/14 with registers (timm `vit_base_patch14_reg4_dinov2.lvd142m`, self-supervised on LVD-142M, Apache-2.0) at 644 px (46 x 46 patches), colour, lr 3e-5, drop path 0.1, avg+max over the patch tokens | self-supervised features keep local texture and sharpness that label-supervised ImageNet features discard; attention sees the whole page at once | `configs/v_dinov2_b_644_pseudo.yaml` | 0.1120 | 0.1096 | 0.1116 | 0.0973 | 0.1070 | yes (vs row 17: -0.0055, page-bootstrap 95% [-0.0087, -0.0021]) |
| 22 | row 17 for 8 epochs instead of 12 (lab 4, early stopping) | the validation curves flatten by epoch 8 | `configs/p_ep8.yaml` | 0.1117 | 0.1162 | 0.1157 | 0.1071 | 0.1123 | no (equal to row 17, a third cheaper) |
| 23 | row 17 for 16 epochs (lab 4, longer training) | the pseudo-labelled set is twice as large | `configs/p_ep16.yaml` | 0.1163 | 0.1173 | 0.1159 | 0.1060 | 0.1132 | no |
| 24 | row 17 with the head at lr 1e-3 and the backbone at x0.3 (lab 6 E2) | row 13's split again, now with the larger pseudo-labelled set | `configs/p_lr03.yaml` | 0.1100 | 0.1137 | 0.1177 | 0.1062 | 0.1118 | no (side branch of row 17; -0.0007, P 0.69) |
| 25 | row 17 on round-2 pseudo-labels (mean of eight models: row 17's six teachers plus rows 17 and 20) | a stronger teacher gives cleaner labels | `configs/r2_convnext_t_768.yaml` | 0.1159 | 0.1200 | 0.1171 | 0.1030 | 0.1132 | no (the students add little to the teacher: same family, same labels) |
| 26 | row 17 with the Huber loss (delta 0.1) on the sigmoid instead of MSE | the OCR's CER is noisy; Huber caps the pull of the worst-labelled photographs | `configs/p_huber.yaml` | 0.1159 | 0.1192 | 0.1157 | 0.1048 | 0.1131 | no (the metric is RMSE: MSE is its own loss) |
| 27 | row 17 with ConvNeXt-S (row 9's network, drop path 0.2) | more capacity, now with twice the photographs | `configs/p_convnext_s.yaml` | 0.1114 | 0.1149 | 0.1129 | 0.1081 | 0.1115 | no (side branch of row 17: -0.0011, P 0.82; below row 21) |
| 28 | row 17 with SigLIP 2 ViT-B/16 (timm `vit_base_patch16_siglip_512.v2_webli`, Apache-2.0) at 768 px, lr 3e-5 | a ViT of another pretraining (image-text) for the ensemble | `configs/v_siglip2_b_768_pseudo.yaml` | 0.1167 | 0.1158 | 0.1162 | 0.1101 | 0.1144 | no (row 21's DINOv2 is better; the best blend with it, 0.1057, adds nothing on the public test) |
| 29 | row 21 on round-3 pseudo-labels: per fold, the weighted mean of row 21 (x3), row 24, row 9 and row 11 seed 1 (`scripts/pseudo.py ...:3`; the teacher's own OOF 0.1059 vs 0.1116 for row 17's) | a better teacher should give cleaner labels | `configs/r3_dinov2_b_644.yaml` | 0.1158 | 0.1102 | 0.1097 | 0.1007 | 0.1084 | no (+0.0014, P(better) 0.03; as with row 25, a second round only copies the teacher's own errors back) |
| 30 | row 21 with layer-wise learning-rate decay 0.75 (BEiT / MAE fine-tuning recipe; `src/optim.py`, timm's layer grouping), top lr 5e-5: the patch embedding learns at 1.6e-6, the last block and head at 5e-5 | low layers hold general features that 1841 photographs should change least; the top can move faster | `configs/d_dinov2_ld.yaml` | 0.1103 | 0.1119 | 0.1103 | 0.0957 | 0.1063 | yes (-0.0008 vs row 21, P(better) 0.81: lower, but within row 21's seed noise of 0.002) |
| 31 | row 21 at 868 px (62 x 62 patches instead of 46 x 46), 8 epochs (row 22) | finer strokes and table rules survive the resize | `configs/d_dinov2_b_868.yaml` | 0.1113 | 0.1056 | 0.1098 | 0.0990 | 0.1061 | no (vs row 30: equal within seed noise; 2x the cost; kept for the ensemble) |
| 32 | row 21 with DINOv2 ViT-L/14 with registers (304M parameters), drop path 0.2, 8 epochs | a larger self-supervised backbone | `configs/d_dinov2_l_644.yaml` | 0.1119 | 0.1079 | 0.1094 | 0.1024 | 0.1075 | no (+0.0005 vs row 21, 3x the cost) |
| 33 | row 30 with EVA-02 ViT-B/14 (timm `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`, MIT; masked-image-modelling pretraining) at 644 px | another backbone family for the ensemble | `configs/d_eva02_b_644_ld.yaml` | 0.1115 | 0.1177 | 0.1175 | 0.1020 | 0.1116 | no (worse than DINOv2; adds nothing to the ensemble) |
| 34 | row 30 with colour input and hue/saturation jitter (`colour_jitter: {hue: 20, sat: 0.3}`) | the test photographs lie on new tables under new white balances | `configs/d_dinov2_ld_rgbj.yaml` | 0.1131 | 0.1104 | 0.1094 | 0.0959 | 0.1064 | no (+0.0001, P(better) 0.45; the 6-model blend stays at 0.1045) |
| 35 | row 11 (ConvNeXt-T) on the rectified page (`scripts/rectify.py`: the page outline warped to a flat A4, as the labelling pipeline did with its markers before the OCR), letterboxed to 768 px, 180-degree turns | the label is measured on the rectified page; framing differs between train and test (a clean outline in 25% of training photographs, 45% of test ones) | `configs/c_rect768.yaml` | 0.1265 | 0.1176 | 0.1119 | 0.1135 | 0.1167 | no on its own (+0.0001), but a different view: averaged with row 11, 0.1121, against 0.1137 for row 11's two seeds |
| 36 | row 30 (layer decay) at 868 px, 8 epochs (rows 30 + 31 together) | the two changes that each matched row 21 | `configs/d_dinov2_b_868_ld.yaml` | 0.1102 | 0.1084 | 0.1080 | 0.0977 | 0.1054 | yes (vs row 30: -0.0008, P(better) 0.79, within seed noise) |
| 37 | row 35 at the page's own proportions, 1086 x 768 instead of a 768 square | 1.41x the pixels, no grey bars | `configs/c_recta4.yaml` | 0.1199 | 0.1208 | 0.1209 | 0.1165 | 0.1193 | no (+0.0027 vs row 11, P(better) 0.15; the square is better) |
| 38 | row 11 + a random quarter turn of the photograph | the labeller turned every page upright by its markers, so a turned photograph keeps its label | `configs/c_rot90.yaml` | 0.1196 | 0.1126 | 0.1331 | 0.1169 | 0.1217 | no (+0.0051, P(better) 0.01: the label is unchanged, but learning the invariance costs 1841 photographs more than it gives) |
| 39 | row 35 (rectified page) + synthetic tears, scribbles and stains on 30% of the training pages, the label scaled by the share of text destroyed (`src/damage.py`) | the test pages are more damaged than the training pages; the labeller's own rule is that damage costs the text it destroys | `configs/c_rect768_dmg.yaml` | 0.1242 | 0.1191 | 0.1123 | 0.1080 | 0.1149 | no (-0.0018 vs row 35, 95% [-0.0042, +0.0006], P(better) 0.93: within noise; with row 11 averaged 0.1110 against 0.1121) |
| 40 | row 11 (the photograph) + the synthetic damage of row 39 | as row 39, on the photograph instead of the rectified page | `configs/c_dmg.yaml` | 0.1202 | 0.1120 | 0.1255 | 0.1128 | 0.1181 | no (+0.0015, P(better) 0.24: on the photograph the damage does not help; with row 39 (-0.0018) synthetic damage is no measurable gain either way) |
| 41 | row 30 (DINOv2-B, layer decay) on the rectified page at A4 proportions, 910 x 644 (65 x 46 patches), 180-degree turns | the label is measured on the rectified page; row 35 showed the rectified view errs differently | `configs/d_dinov2_ld_rect.yaml` | 0.1094 | 0.1115 | 0.1020 | 0.1016 | 0.1052 | yes (vs row 30: -0.0010, P(better) 0.76, within noise; the best single model; unlike ConvNeXt (row 37) DINOv2 prefers the page's own proportions) |
| 42 | row 41 letterboxed to a 644 square | the square was better for ConvNeXt (rows 35, 37) | `configs/d_dinov2_ld_rect644.yaml` | 0.1106 | 0.1125 | 0.1044 | 0.1045 | 0.1073 | no (+0.0021 vs row 41; kept for the ensemble) |
| 43 | row 11 + page-aware background augmentation (`src/bgaug.py`, SAM page masks): the background changed (p 0.7), the page turned by any angle (p 0.5) or moved (p 0.2) at scale 1 on an L x L canvas, brightness 0.9-1.1; the page's pixels and their size never changed; uncertain masks left alone; 16 epochs | the labeller read only the rectified page, so everything around it and its angle are free; more variety from the same 60 pages | `configs/c_bgaug.yaml` | 0.1185 | 0.1164 | 0.1162 | 0.1044 | 0.1132 | yes (-0.0034 vs row 11, 95% [-0.0074, +0.0004], P(better) 0.96; against row 44, the same 16 epochs without it, -0.0021, P(better) 0.89: about two thirds of the gain is the augmentation) |
| 44 | row 11 for 16 epochs (the control of row 43) | separates row 43's longer training from its augmentation | `configs/c_ep16.yaml` | 0.1267 | 0.1198 | 0.1149 | 0.1044 | 0.1153 | no (-0.0013 vs row 11, P(better) 0.75: within noise) |
| 45 | row 41 at 1092 x 770 (78 x 55 patches), 8 epochs | more pixels per character on the rectified page | `configs/d_dinov2_ld_rect1092.yaml` | 0.1109 | 0.1075 | 0.1038 | 0.1027 | 0.1057 | no (+0.0005 vs row 41, P(better) 0.30; kept for the ensemble: the nine-model mean scores 0.1027 against 0.1031) |
| 46 | row 30 + the background augmentation of row 43, 12 epochs | as row 43, on DINOv2 | `configs/d_dinov2_ld_bgaug.yaml` | 0.1091 | 0.1113 | 0.1092 | 0.0989 | 0.1065 | no (+0.0002 vs row 30, P(better) 0.46; the ten-model mean 0.1028 against 0.1027 without it) |
| 47 | row 46 for 16 epochs | the ConvNeXt gain of row 43 came with 16 epochs; the augmented data may need more steps | `configs/d_dinov2_ld_bgaug16.yaml` | 0.1093 | 0.1109 | 0.1094 | 0.1002 | 0.1069 | no (+0.0006 vs row 30, P(better) 0.33; +0.0004 vs row 46; the ten-model mean 0.1028: the background augmentation helps ConvNeXt, not DINOv2) |
| 48 | row 41 with seed 1 | a second seed of the best single model: for the ensemble and to measure the seed noise of the rectified view | `configs/d_dinov2_ld_rect_s1.yaml` | 0.1069 | 0.1114 | 0.1012 | 0.1050 | 0.1055 | seed noise: +0.0003 vs row 41 (P(better) 0.35; folds differ by up to 0.0025); the two seeds averaged 0.1049; the ten-model mean 0.1026; the photograph-view mean (0.1042) and the rectified-view mean (0.1046), correlation 0.979, blended 50/50: 0.1025 |
| 49 | row 36 with seed 1 | a second seed of the best photograph model, for the ensemble | `configs/d_dinov2_b_868_ld_s1.yaml` | 0.1126 | 0.1063 | 0.1109 | 0.0988 | 0.1068 | seed noise: +0.0014 vs row 36 (P(better) 0.03): at 868 px with 8 epochs the seed moves the score by more than at 644 or on the rectified page; left out of the ensemble (the 50/50 view blend 0.1026 with it, 0.1025 without) |
| 50 | row 45 with seed 1 | a second seed of the 1092 px rectified view, for the ensemble | `configs/d_dinov2_ld_rect1092_s1.yaml` | 0.1118 | 0.1081 | 0.1030 | 0.1018 | 0.1055 | seed noise: -0.0002 vs row 45 (P(better) 0.67); the rectified-view mean of five 0.1044; blended 50/50 with the photograph-view mean of six (`logs/_views.py`): 0.1024 (flat from 0.4 to 0.6) |
| 51 | row 41 with seed 2 | a third seed of the rectified view, for the ensemble | `configs/d_dinov2_ld_rect_s2.yaml` | 0.1070 | 0.1134 | 0.1025 | 0.1073 | 0.1070 | seed noise: +0.0017 vs row 41 (P(better) 0.02); three seeds of one config span 0.1052-0.1070, so single-model differences below about 0.002 are not evidence; left out of the view blend (0.1025 with it, 0.1024 without) |
| 52 | row 30 with seed 1 | a second seed on the photograph, for the ensemble | `configs/d_dinov2_ld_s1.yaml` | 0.1154 | 0.1104 | 0.1104 | 0.0979 | 0.1078 | seed noise: +0.0015 vs row 30 (P(better) 0.02); left out (view blend 0.1025 with it). Of four configurations re-run with new seeds (rows 48-52), three were 0.0014-0.0017 worse than seed 42 and one equal: the kept seed-42 rows were chosen among many and carry some luck, so their OOF is optimistic by about 0.001 |
| 53 | row 45 with seed 2 | a third seed of the 1092 px rectified view | `configs/d_dinov2_ld_rect1092_s2.yaml` | 0.1143 | 0.1113 | 0.1043 | 0.1071 | 0.1087 | seed noise: +0.0029 vs row 45 (P(better) 0.00); left out (view blend 0.1026 with it). Seeds of one configuration now span up to 0.003 (rows 41/48/51: 0.1052-0.1070; rows 45/50/53: 0.1055-0.1087); the seed sets only the head's initialisation, drop path, the order and the augmentation, so the end point of training itself is noisy |
| 54 | row 41 with DINOv2 ViT-L/14 (as row 32: drop path 0.2, lr 3e-5, 8 epochs; layer decay 0.85 for 24 layers) | a larger backbone on the rectified page, where ViT-B is best | `configs/d_dinov2_l_rect.yaml` | 0.1094 | 0.1121 | 0.1045 | 0.1099 | 0.1086 | no (+0.0034 vs row 41, P(better) 0.01; the view blend 0.1024 with or without it; ViT-L loses on both views, rows 32 and 54, at 3x the cost) |
| 55 | row 41 + an exponential moving average of the weights, decay 0.998 | seeds of row 41 span 0.1052-0.1070: the end point is noisy, an average of the last ~500 steps should be steadier | `configs/d_dinov2_ld_rect_ema.yaml` | 0.1082 | 0.1109 | 0.1031 | 0.1021 | 0.1053 | no (+0.0001 vs row 41 with the same seed, P(better) 0.42; view blend unchanged at 0.1024). Also measured: a ConvNeXt (rows 11, 43, 44) as a third member of the view blend adds nothing at any weight (best 0.10239 at weight 0) |
| 56 | row 30 + EMA of the weights, decay 0.998 | the second configuration for row 55, to tell an EMA effect from seed noise | `configs/d_dinov2_ld_ema.yaml` | 0.1114 | 0.1118 | 0.1094 | 0.0960 | 0.1063 | no (0.0000 vs row 30, P(better) 0.55; with row 55: EMA does nothing for DINOv2 with a cosine schedule to zero, whose last steps are already small) |
| 57 | the combination confirmed on the 6-fold split (rows C1-C7 below: the photograph and its rectified page in one network, SAM corners chosen by a learned ranker, DINOv3 ConvNeXt-T at lr 2e-5, page-aware background augmentation, no pseudo-labels), on the 4-fold split; seeds 42 1 2 | each trick passed the screen and the 6-fold confirmation | `configs/combo/c19_nopseudo_4fold.yaml` | 0.0960 | 0.1044 | 0.1117 | 0.0903 | 0.1007 | yes (vs row 41: −0.0045) |
| 58 | row 57 + test-time flips (mirror, vertical, 180 degrees; the label never changes) | averages out the orientation the network was not trained to ignore | `configs/combo/c19_nopseudo_4fold.yaml` re-predicted: `scripts/repredict.py models/combo/c19_nopseudo_4fold models/combo/c19_tta_flips4 --set "predict.tta=[mirror, vflip, rot180]"` | 0.0944 | 0.1066 | 0.1046 | 0.0909 | 0.0987 | yes (−0.0020 [−0.0039, −0.0000]) |
| 59 | row 58 + the flips in training, the low-p frame rule, masks v5 and the high-resolution rect view together | each a small lean on the proxy | `configs/combo/c29_cnx_all.yaml` | 0.0944 | 0.1012 | 0.1054 | 0.0911 | 0.0980 | yes (−0.0008, within the noise) |
| 60 | row 59 with 18 epochs and the rect view at A4 proportions (1086 x 768) | the curves still fell at 12 epochs; no grey bars | `configs/combo/c32_cnx_all2.yaml` | 0.0947 | 0.1027 | 0.0948 | 0.0870 | 0.0939 | yes (−0.0041) |
| 61 | row 60 on the final page data v8 (one SAM 2.1 pipeline for every photograph, `rect_v8_p05`, `mask_final5`) | one pipeline, the same for training and test photographs | `configs/combo/c70_cnx_data8.yaml` | 0.0946 | 0.1040 | 0.0970 | 0.0884 | 0.0952 | adopted (+0.0013 [+0.0003, +0.0024]: worse, kept for the single pipeline; user, 10 Dec) |
| 62 | row 61 + the test photographs with pseudo-labels from the teacher pair (rows 61 + 71, shift_gap: `data/work/pseudo/c70c72_gap`); seed 42 | the 1628 test photographs teach the test domain | `configs/combo/c78_cnx_pseudo.yaml` | 0.0918 | 0.1025 | 0.0897 | 0.0832 | 0.0907 | yes (−0.0041 [−0.0061, −0.0019]) |
| 63 | row 62 with the rare low pseudo-labels upsampled (bins below the largest lifted by ratio 0.25) | the teacher's labels crowd near 0.85; the low ones are the hard cases | `configs/combo/c83_cnx_pseudo_up.yaml` | 0.0888 | 0.1017 | 0.0881 | 0.0823 | 0.0891 | yes (−0.0016 [−0.0023, −0.0008], every fold) |
| 64 | row 61 on the v8b views (no low-p fallback, frame rule off: 61 training views change); seeds 42 1 | the fallback framed whole photographs whose page SAM had found | `configs/combo/c85_cnx_v8b.yaml` | 0.0946 | 0.1018 | 0.0947 | 0.0867 | 0.0936 | yes (seed 42: −0.0039 [−0.0056, −0.0022]; the final views) |
| 65 | row 64 + auxiliary targets from training-time OCR of the training photographs (Tesseract word confidences and counts, weight 0.01); seeds 42 1 | what the OCR felt is close to the label (r 0.83) | `configs/combo/c92_cnx_ocraux.yaml` | 0.0944 | 0.1054 | 0.0879 | 0.0850 | 0.0918 | adopted (−0.0018 [−0.0037, +0.0002], calibrated −0.0033 [−0.0055, −0.0009]; user, 11 Dec) |
| 66 | row 57 with DINOv3 ViT-B/16 instead of ConvNeXt-T | a second family for the pair | `configs/combo/c14_vitb_dinov3.yaml` | 0.0964 | 0.1064 | 0.1008 | 0.0945 | 0.0990 | yes (−0.0017, within the noise; the ViT family) |
| 67 | row 66 + the test-time flips of row 58 | as row 58 | `configs/combo/c14_vitb_dinov3.yaml` re-predicted with the flips (`scripts/repredict.py`, as row 58) | 0.0939 | 0.1061 | 0.0995 | 0.0894 | 0.0965 | yes (−0.0025) |
| 68 | row 67 + the tricks of row 59 | as row 59 | `configs/combo/c28_vitb_all.yaml` | 0.0941 | 0.1031 | 0.0963 | 0.0958 | 0.0969 | yes (+0.0004, within the noise; kept for the next step) |
| 69 | row 68 with 18 epochs and the rect view at 1088 x 768 | as row 60 | `configs/combo/c33_vitb_all2.yaml` | 0.0906 | 0.1025 | 0.0885 | 0.0905 | 0.0923 | yes (−0.0046) |
| 70 | row 69 started from `pv1`: masked-feature pretraining of the backbone on the training and test pixels of our views (unsupervised) | the backbone learns the look of these pages before the labels | `configs/combo/c56_vitb_ssl.yaml` | 0.0899 | 0.1016 | 0.0895 | 0.0855 | 0.0907 | yes (−0.0015 [−0.0035, +0.0003]; every seed) |
| 71 | row 70 on the final page data v8 (as row 61) | one pipeline | `configs/combo/c72_vitb_pv1.yaml` | 0.0906 | 0.1014 | 0.0894 | 0.0853 | 0.0907 | yes (the base ViT, 10 Dec) |
| 72 | row 71 with the pretraining redone on the v8b views (`pv1b`); seed 42 | the pretraining should see the final views | `configs/combo/c97_vitb_pv1b.yaml` | 0.0887 | 0.1009 | 0.0905 | 0.0852 | 0.0905 | yes (seed 42: −0.0009 [−0.0017, −0.0001]) |
| 73 | row 71 + the OCR auxiliary targets of row 65 | as row 65 | `configs/combo/c93_vitb_ocraux.yaml` | 0.0881 | 0.1001 | 0.0894 | 0.0859 | 0.0901 | adopted (−0.0006 [−0.0013, +0.0001], every seed; user, 11 Dec) |
| 74 | row 71 + pseudo-labels from the teacher pair, upsampled (rows 62-63 for the ViT); seed 42 | as rows 62-63 | `configs/combo/c94_vitb_pairpseudo_up.yaml` | 0.0906 | 0.1003 | 0.0890 | 0.0817 | 0.0893 | yes alone (−0.0021 [−0.0043, +0.0001]); worse in the pair (row 80) |
| 75 | rows 60 + 69 averaged 50/50 with a nested linear calibration (an ensemble counts once) | two families err differently | `configs/blends/c32_c33_linear.yaml` | | | | | 0.0882 (calibrated) | yes |
| 76 | row 75 with the per-photograph correction `shift_gap` instead of the linear map: the prediction as a noisy reading of a test-like label mix, its noise from the two models' disagreement | the linear map shrinks every photograph alike | `configs/blends/c32_c33_all6_shiftgap.yaml` | | | | | 0.0875 | yes |
| 77 | row 76 on the v8 data: rows 61 + 71 (the teacher pair of rows 62 and 74) | one pipeline | `configs/blends/final_teachers_gap.yaml` | | | | | 0.0882 | adopted (as row 61) |
| 78 | row 77 with the ConvNeXt student of row 63 | the student gain, in the pair | `configs/blends/pick1_c91_c87_gap.yaml` (fold versions c83 + c72) | | | | | 0.0871 | yes (−0.0011) |
| 79 | row 78 with the pv1b ViT of row 72 (seed 42) | as row 72 | c83 + c97, shift_gap | | | | | 0.0870 | yes (−0.0001 against the seed-42 pair, 0.0874 → 0.0870) |
| 80 | row 79 with the ViT student of row 74 in place of the base ViT | both halves students | c83 + c94, shift_gap | | | | | 0.0881 | no (+0.0011: two students of one teacher err alike, error correlation 0.935 vs 0.880) |
| 81 | **final pick 1**: row 79 trained on every photograph, OCR targets on both families (rows 65, 73), v8b views, 5 seeds each; the teacher pair c99 + c98 labels the test photographs; members c100 (ConvNeXt student) + c98 (ViT, pv1b); public **0.10042**, private **0.10032** | rows 63, 64, 65, 72, 73 together | `configs/blends/final_pick1_ocr.yaml` (stand-in c83 + c93) | | | | | 0.0868 (weighted 0.0944) | **selected** |
| 82 | the teacher pair of row 81 without students: c99 + c98; public 0.10220, private 0.10132 | the hedge without pseudo-labels | `configs/blends/final_ocr_teachers_gap.yaml` (stand-in c92 + c93) | | | | | 0.0864 | not selected (0.0018 behind the students on the board) |
| 83 | row 81 with the ViT student c101 in place of c98 (as row 80, with OCR, all data, 5 seeds): c100 + c101, shift_gap; public 0.10016, private 0.10069 | row 74 on the full chain | `configs/blends/final_pick2_studentpair.yaml` (stand-in c83 + c94) | | | | | 0.0881 | not selected (row 80 on the folds; shares c100 with pick 1) |
| 84 | the ViT student c101 alone, shift_band; public 0.09999, private 0.10000 (our best private file) | the board favoured the ViT student | `configs/blends/final_pick2_vitstudent.yaml` (stand-in c94) | | | | | 0.0908 | not selected (c103, its second iteration, took its place) |
| 85 | **final pick 2**: row 84's ViT student taught a second time by the student pair c100 + c101: c103 alone, 5 seeds, shift_band; public **0.09978**, private 0.10034 | a second pseudo-label iteration; the board favoured the ViT student | `configs/blends/final_iter2_vitstudent.yaml` | | | | | no fold run (c94 as a proxy: 0.0908) | **selected** (user: a hedge between the folds and the board) |

Rows 57-85 (4-fold split, `group_strict`): a run's fold and out-of-fold columns are its *single* score, each photograph's squared error averaged over the run's seeds (42 1 2 unless the row names others), `eval_ok` rows; the differences in brackets are `scripts/compare.py` against the parent on the shared seeds, with the 95% page-bootstrap interval. Rows 75-85 are blends, scored after their nested correction; the final picks are trained on every photograph and have no out-of-fold rows of their own, so their columns show the fold stand-ins named in the config column. Every run of this period, including the ones off this chain, is in `reports/experiment_index.md`.

Learning-rate range test (lecture 5, lab 4 E2; `scripts/lr_range.py`, row 11's network, 150 steps from 1e-7 to 1e-1): the loss stays flat up to about 1e-3 and blows up from 2e-3, so a tenth of that, 1e-4 to 2e-4, is the ceiling; row 6's 1e-4 sits on it.

Seed noise: row 2 with seed 1 scores 0.1473 (seed 42: 0.1412), so single-seed differences below about 0.006 are not trusted for ResNet-18. ConvNeXt-T is steadier: row 6 with seed 1 scores 0.1169 (seed 42: 0.1184). DINOv2 ViT-B: row 21 with seed 1 scores 0.1089 (seed 42: 0.1070), so row 30's -0.0008 is within its seed noise. Mirror test-time augmentation on row 6's fold models: 0.1181.

Environment: from row 15 on, runs use PyTorch 2.15.0 / CUDA 13.4 / timm 1.0.31 (Dockerfile, requirements.txt); rows before ran on PyTorch 2.4.1 / CUDA 12.4 / timm 1.0.15. Row 11 rerun on the new stack: 0.1283 | 0.1139 | 0.1169 | 0.1080, OOF 0.1162 (old stack 0.1166), so the two stacks are comparable.

Second stage: the plain mean of six models' OOF predictions (rows 9-11, both seeds of row 11, row 10) is 0.1116; a cross-fitted ridge on them 0.1245 and LightGBM with 30 classical features 0.1182 (`scripts/stack.py`): fitted combiners do not transfer across page groups, the plain mean does. An RBF-SVR on frozen, pretrained DINOv2 embeddings (Pawpularity's winning head) scores 0.162 and only worsens row 21 when blended (0.1077 at weight 0.1): the frozen features do not hold the quality cues, fine-tuning is needed. Classical geometry and layout measures at native resolution (`scripts/layout_feats.py`: text angle by projection profiles, x-height and stroke width from connected components, ruling-line share, page share of the frame, background unevenness, Otsu-vs-Sauvola disagreement) follow the target (x-height rho 0.39, speckle -0.35) but hardly the four-DINOv2 ensemble's residual (|rho| <= 0.13); a cross-fitted residual corrector on them worsens the ensemble from 0.1046 to 0.1104 (LightGBM) or 0.1083 (ridge): the network already sees what they measure.

## The combination chain on the 6-fold split (from 5 Dec)

The tricks screened in TRICKS.md were combined and confirmed on a split that played no part in choosing
them: `split.n_folds: 6`, one strict group held out per fold, fresh seeds 7, 8, 9 (`configs/combo/`,
`models/combo/`). Its out-of-fold RMSE is **not comparable with the 4-fold rows above**: each fold model
trains on 5/6 of the pages instead of 3/4, and the same config scores about 0.0019 lower (c6_proxy 0.1148
here, the proxy 0.1167 on four folds). OOF = the *single* score (each photograph's squared error averaged
over the three seeds, eval_ok rows); the seed-mean ensemble in brackets; Δ with the page bootstrap
(`scripts/compare.py`) against the row it builds on.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | out-of-fold (ensemble) | kept? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | the proxy (row 11 without pseudo-labels; TRICKS.md) on the 6-fold split | the reference for the combination | `configs/combo/c6_proxy.yaml` | 0.1252 | 0.1146 | 0.0987 | 0.0928 | 0.1166 | 0.1353 | 0.1148 (0.1114) | yes (chain start) |
| C1 | T15 two streams: the photograph and its rectified page (SAM corners, T03; 200 dpi, T06) in one shared ConvNeXt-T; T55 pseudo-labels from the views11 blend | the four tricks confirmed one by one on the 4-fold proxy | `configs/combo/c6_combo.yaml` | 0.1127 | 0.1133 | 0.0855 | 0.0853 | 0.1133 | 0.1240 | 0.1067 (0.1056) | yes (−0.0081, 95% [−0.0108, −0.0054]) |
| C2 | the rect view from the v4 corners (SAM candidate chosen by the ranker learned from 1841 hand marks, uncertain masks kept; T74), at 1448 px | better corners: T74 −0.0055 against the v3 corners on the proxy. Two changes: the corners and the size (2339 → 1448 px; row C5 tests the size) | `configs/combo/c7_rectv4.yaml` | 0.1073 | 0.1134 | 0.0817 | 0.0794 | 0.1045 | 0.1192 | 0.1021 (0.1011) | yes (−0.0046, [−0.0063, −0.0029]) |
| C3 | the DINOv3 ConvNeXt-T (`convnext_tiny.dinov3_lvd1689m`, DINOv3 License), lr 2e-5 | T36: −0.0039 on the proxy; at lr 1e-4 it collapses. Two changes: backbone and learning rate (the ImageNet one is worse at 2e-5) | `configs/combo/c8_dinov3.yaml` | 0.1035 | 0.1095 | 0.0801 | 0.0801 | 0.1026 | 0.1175 | 0.0998 (0.0990) | yes (−0.0023, [−0.0048, −0.0002]) |
| C4 | the page-aware background augmentation of row 43 on the photo view only (the rect view keeps none), hand-marked masks (`mask_final`) | T77: −0.0030 on the proxy; on DINOv2 it did nothing (rows 46-47) | `configs/combo/c9_bgaug.yaml` | 0.1002 | 0.1069 | 0.0823 | 0.0805 | 0.1017 | 0.1166 | **0.0987 (0.0979)** | yes, small (−0.0012, [−0.0025, +0.0001], P 0.97; every seed better: −0.0004, −0.0016, −0.0015). Fresh seeds 10-12 (`c9_seeds2`): 0.0981 (seed sd 0.0003; ensemble 0.0972) vs c8 0.0998, −0.0018 [−0.0032, −0.0003], P 0.99; weighted −0.0021, calibrated −0.0013. The gain holds on seeds that played no part in choosing it (c8 has seeds 7-9 only, so the seeds are not paired) |
| C5 | row C3 with the rect view at 200 dpi (2339 px, lossless npy) from the v4 corners | T06's −0.0023 was on the old corners | `configs/combo/c10_rect200.yaml` | 0.1042 | 0.1086 | 0.0805 | 0.0806 | 0.1030 | 0.1179 | 0.1001 (0.0993) | no (+0.0002, [−0.0003, +0.0008]: the size does not matter on v4 corners) |
| C6 | row C4 + a linear map of its predictions fitted on its out-of-fold rows (T61), nested by fold | the predictions are shrunk to the mean (slope 1.09-1.13 in every fold) | `configs/blends/c9_linear.yaml` | | | | | | | 0.0971 (nested) | yes (−0.0008 OOF; public −0.0054: TRICKS.md "Test transfer") |
| C7 | row C4 without the pseudo-labelled test photographs (T55 ablation) | the views11 teacher is weaker (OOF 0.1031) and shrunk (slope 1.093); students copy its shrinkage (c6_proxy 1.047 → c6_combo 1.106), and c9's test predictions follow it (correlation 0.995 on test, 0.978 out of fold) | `configs/combo/c12_nopseudo.yaml` | 0.0968 | 0.1070 | 0.0753 | 0.0797 | 0.0989 | 0.1128 | **0.0959 (0.0939)** | yes, replaces C4 (−0.0028 against C4, [−0.0057, +0.0001], P 0.97; weighted −0.0069, [−0.0110, −0.0032]; calibrated −0.0012, [−0.0042, +0.0018]). Every seed better (−0.0058, −0.0011, −0.0014: seed 7 carries most of it), 5 of 6 folds, none worse. Slope 1.006 (C4 1.102): the gain is on labels below 0.5 (mean error +0.113 → +0.067). The linear map no longer helps (0.0949 nested vs 0.0939). Confirmation on fresh seeds and split: c19 vs c9_4fold |

c11 (C4 + C5) was stopped half way once C5 showed nothing. Two-model averages with C4 gain nothing out of
fold (c8, c10, c7, views11: TRICKS.md). After C7 (6 Dec, 20:30) the queue was rebased on no pseudo-labels:
c19 = C7 on four folds (seeds 42, 1, 2) is the new reference; c9_4fold (C4 on four folds) confirms C7 and
re-measures the 6-fold optimism; c13 / c14 (DINOv3 ConvNeXt-S / ViT-B), SWA, layer decay, label-shift
weights and the photo-only ablation build on c19; c15 (calibrated pseudo-labels) on c9_4fold. c9 on seeds
10-12 is running; T52 is now c12 trained on every photograph (`logs/c12_all.sh`) and its nested check
(`configs/combo/c12_drop*.yaml`).

**Joining the chain.** Rows 57-85 of the table at the top carry this combination on the 4-fold split to the two selected submissions (11 Dec).

## The 4-fold split (from 6 Dec)

Every 4-fold run (seeds 42, 1, 2), with what it changes and its result against its parent, is in
`reports/experiment_index.md` (7 Dec). Leaderboard checks of 7 Dec (public RMSE; predicted by
`scripts/public_fit.py` in brackets): c32 (DINOv3 ConvNeXt-T + masks v5 + p05 + train and test flips + 18
epochs + rect view 1086 x 768; OOF 0.0939, ensemble 0.0928) 0.11097 (0.1124); c14 + test flips (DINOv3
ViT-B/16; OOF 0.0965, ensemble 0.0957) 0.10915 (0.1149); the two averaged 50/50 (OOF ensemble 0.0895)
0.10752 (0.1098). All three beat their predictions, the ViT-B most (0.0058).
The same blend with the nested linear calibration (OOF 0.0904 vs 0.0895; weighted 0.0997 for both) 0.10652
(0.1087), the best public score so far: calibration -0.0010 on the same members (c9: -0.0054). c28 (ViT-B + all
tricks; OOF 0.0969) 0.11082 (0.1144): the second ViT-B also beats its prediction by more (0.0036) than the
ConvNeXt-T c32 (0.0014); a pattern on about 16 public pages, not a finding.
8 Dec: c32 + c33 50/50 with the nested linear calibration (OOF ensemble 0.0877, calibrated 0.0882) 0.10671
(0.1058; Kaggle 59561164), and c33 alone (DINOv3 ViT-B/16 + 18 epochs + rect view 1088 x 768; OOF ensemble 0.0914)
0.10963 (0.1093; Kaggle 59561166). Both within 0.001 of their predictions. Against the 7 Dec pair (c32 + c14,
calibrated, 0.10652) and c14 alone (0.10915) the public scores did not move, while OOF improved by 0.0022 and
0.0043: inside the public board's noise, so the choice stays with OOF.
The same pair trained on every photograph (T52; `scripts/all_data.sh`, seeds 42 1 2 each; calibration fitted on the fold
versions' OOF; `configs/blends/c32_c33_all_linear.yaml`) **0.10465** (0.1059; Kaggle 59563016), the best so far:
−0.0021 against its fold models (0.10671), whose test predictions it follows closely (correlation 0.999, rms
difference 0.011). The direction of the nested check (drop-fold ensemble +0.0066 [+0.0023, +0.0112] worse); c12's
all-data upload (6 Dec) was +0.0010. One paired comparison on about 16 pages.
Two more uploads of 8 Dec, both paired with the 0.10465 one (the same all-data models): its calibration fitted on rows
weighted to the test labels' spread (T84, `linear_test`; OOF +0.0006 plain, −0.0003 weighted) **0.10370** (predicted
0.1055; Kaggle 59570685), the best so far: −0.0010, the stretch toward the extremes helps on the test, as the test-weighted
score suggested and the plain one did not. Each family half all-data models, half fold models (`c32_c33_allfold_linear`)
0.10553 (0.1058; Kaggle 59570691): between all-data only (0.10465) and fold models only (0.10671), so the fold models
dilute the all-data ones; the final models are all-data only.

**Final models and compute (8 Dec).** The final submissions use models trained on every photograph (T52), each family's
seeds averaged, the two families 50/50, and the linear calibration fitted on the fold versions' out-of-fold
predictions (the all-data models have no OOF of their own). Every run on the 4-fold split is decided by its OOF against
its parent (`scripts/compare.py`); the public board only tests what the folds cannot (all-data training, calibration,
test transfer). Compute: two RTX 3090s (bfloat16; a rerun of a config and seed is bit-identical), an RTX 3070 (8 GB:
batch 8 x accum 2, the same 16 photographs per step; used for extra all-data seeds and the drop-path sweep, whose
draws differ as a seed change would), and Kaggle's T4s (float16, `train.amp: fp16`) for T56 pretraining and C-RADIO-B,
each with its own reference run on the same hardware. The derived training data reach Kaggle only as private datasets
(user, 8 Dec; deleted after the competition).

10 Dec, ConvNeXt pretraining on the test domain (T56): the test photographs are almost perfectly separable from the
training ones (T57), so pretraining on test pixels could help where the folds cannot look. Paired uploads, configs
identical but `model.init_backbone`, seed-42 fold models, shift_band each: c70 (no pretraining) OOF 0.0957 / weighted
0.1035, predicted 0.1115, public **0.10820**; c74 (pn1) OOF 0.0967 / 0.1049, predicted 0.1129, public **0.11102**.
c74 is 0.0028 worse on the public pages (OOF said 0.0010-0.0014): no test-domain gain; ConvNeXt pretraining stays out.
Both beat their prediction (by 0.0033 and 0.0026): a shared offset of the v8 data or of shift_band on a single model,
not a ranking.

10 Dec, late uploads. (A) the final all-data teacher pair c88 (ConvNeXt, v8b) + c87 (ViT, pv1, v8b), 3 seeds each,
shift_gap: fold-version OOF 0.0882 / weighted 0.0960, predicted 0.1038, public **0.10213** (best so far; old pair 0.10346 /
0.10392): v8b and the pv1 ViT carry over. (B) c83 alone (ConvNeXt fold models, pair-taught pseudo-labels + upsampling),
shift_band: predicted 0.1049, public **0.10373** vs 0.10820 for c70 alone the same afternoon (same seed and setup):
-0.0045 on the public pages (OOF -0.0065): pseudo-labels with upsampling carry over. (C) c87 alone (the final ViT,
all-data), shift_band: predicted 0.1053, public **0.10212**, equal to the pair (0.10213) and 0.0032 better than predicted,
while OOF puts the pair 0.0035 ahead of the ViT alone (0.0882 vs 0.0917): on these ~16 pages the ConvNeXt half adds
nothing; a 16-page result against a 60-page OOF one, so the picks stay with OOF (pair first), noted as a risk.

11 Dec, the final chain (fold runs in `reports/experiment_index.md`). On the folds: pv1b, the ViT pretraining redone on the
v8b views, c97 vs c72 −0.0009 [−0.0017, −0.0001] (adopted); OCR auxiliary targets from training-time Tesseract on the
training photographs only, ViT c93 −0.0006 [−0.0013, +0.0001] on 3 seeds, ConvNeXt c92 −0.0018 [−0.0037, +0.0002]
(calibrated −0.0033 [−0.0055, −0.0009]) on 2 seeds: neither interval below zero, adopted on both by the user's choice; a
ViT student of the pair, c94, −0.0021 [−0.0043, +0.0001] alone but worse in the pair (0.0881 vs 0.0870); a ConvNeXt taught
by the ViT alone, c96, no effect shown and worse in the pair (0.0878). The chain, all data, 5 seeds each: teachers c98
(ViT, pv1b, OCR) and c99 (ConvNeXt, OCR); their shift_gap blend labels the test photographs (`final_ocr_gap`: corr 0.9995
with the c87 + c88 labels); students c100 (ConvNeXt) and c101 (ViT), upsampled. Uploads, fold stand-in OOF / predicted /
**public**: c100 + c98 (`final_pick1_ocr`) 0.0868 / 0.1019 / **0.10042**; c99 + c98 (`final_ocr_teachers_gap`) 0.0864 /
0.1024 / **0.10220**; c100 + c101 0.0881 / 0.1031 / **0.10016**; c101 alone 0.0908 / 0.1053 / **0.09999**. The teacher pair
lands on its prediction; every file with a student beats its prediction, the more student the more (−0.0015, −0.0029,
−0.0053, beyond the fit's sd of about 0.002): the students' stand-ins (c83, c94: no OCR, v8, pv1) understate them, and
pseudo-labels on test pixels transfer in a way the training folds cannot see (hypothesis; only the private board tests
it). The three student files are within 0.0004 of each other, noise on ~16 pages.

Second pseudo-label iteration (user, 11 Dec 18:00): the first-iteration student pair c100 + c101 labels the test photographs again (`iter2_gap`, corr 0.9994 with the iteration-1 labels); c103, the ViT student on those labels (5 seeds, no fold run), alone with shift_band: predicted 0.1050, public **0.09978**, vs c101 alone 0.09999: equal within the noise of ~16 pages. The ConvNeXt half (c102) was parked, not submitted.

**Final selection (user, 11 Dec ~21:00):** `final_pick1_ocr` (c100 + c98: the most fold-backed student file, best weighted stand-in 0.0944, public 0.10042) and `final_iter2_vitstudent` (c103 alone: best public 0.09978, no fold run). Ranked by fold evidence, c103 is last and the teacher pair c99 + c98 first; the board ranks them the other way round. The two share no model, so the pair hedges between the folds and the board; this departs from the OOF-only rule for the second pick, by the user's choice.

**Private leaderboard (revealed after the close, 11 Dec).** The private board is the RMSE on the other two thirds of
the test pages; every upload's private score is now the `private` column of `reports/submissions.csv`. Pick 1
`final_pick1_ocr` **0.10032**, pick 2 `final_iter2_vitstudent` 0.10034; the better pick counts: **4th** on the course
leaderboard (1st 0.09704, 2nd 0.09904, 3rd 0.10016), well under the signature line (0.157). Our best private file was not
picked: `final_pick2_vitstudent` (c101 alone) 0.10000, which would have placed 3rd.

How the three scores agree, over the 28 uploads since c12 that have an OOF value: OOF vs public Pearson 0.76, OOF vs
private 0.78; public vs private 0.89 (Spearman 0.94). Over 31 pairs of uploads that test one decision each (the main
ones below), the public and private differences have the same sign 26 times, and they differ by 0.0014 (sd). The OOF fit (`scripts/public_fit.py`) predicted the
public score with a mean residual of −0.0025 (sd 0.0025) and the private one with −0.0044 (sd 0.0034): the test liked
our models more than the fit said, the private pages more so. Private minus public is −0.0015 to −0.0064 for every
upload with a ConvNeXt from c12 to the 9 Dec pairs (c12 −0.0050, c19 −0.0064, c32 −0.0038, c32 + c33 −0.0034) and
about zero for the ViT alone up to 8 Dec (c14 −0.0000, c28 −0.0000, c33 −0.0006): up to 9 Dec the public third of the
pages was harder for the ConvNeXt than the rest (why is not measured). Later the pattern breaks: c87, the 10 Dec ViT
alone, −0.0018; on the last day the gap closes (pick 1 −0.0001, c103 +0.0006).

Decisions as differences between uploads (B − A, negative is better; OOF of the fold versions or stand-ins):

| decision | B vs A | OOF | public | private | verdict |
|---|---|---|---|---|---|
| drop the pinning pseudo-labels | c12 vs c9 | −0.0040 | −0.0172 | **−0.0215** | right |
| linear calibration | c9_linear vs c9 | −0.0008 | −0.0054 | **−0.0069** | right |
| linear calibration on the blend | c32_c14_linear vs c32_c14_5050 | +0.0009 | −0.0010 | −0.0013 | right |
| ConvNeXt + ViT pair vs the ViT alone (fold models) | c32_c33_linear vs c33 | −0.0032 | −0.0029 | **−0.0057** | right |
| ConvNeXt + ViT pair vs the ConvNeXt alone (fold models) | c32_c14_5050 vs c32 | −0.0033 | −0.0034 | −0.0023 | right |
| ViT: 18 epochs, A4 rect view | c33 vs c28 | −0.0048 | −0.0012 | −0.0018 | right |
| correction weighted to the test labels (T84) | all_lintest vs all_linear | +0.0005 | −0.0010 | −0.0016 | right (the board's hypothesis, not OOF) |
| reject ConvNeXt pretraining on test pixels | c74 vs c70 | +0.0009 | +0.0028 | +0.0029 | right |
| pseudo-labels from the pair + upsampling | c83 vs c70 | −0.0066 | −0.0045 | **−0.0052** | right |
| plain pseudo-labels (not adopted) | c37 + c33 vs c32 + c33 | +0.0002 | −0.0003 | +0.0015 | right to leave out |
| v8b views + pv1 ViT, all-data teachers | final_teachers_gap vs all6_shiftgap | +0.0007 | −0.0018 | −0.0009 | right |
| the ConvNeXt student in place of its teacher | final_pick1_ocr vs final_ocr_teachers_gap | +0.0004 | −0.0018 | −0.0010 | right |
| all-data vs fold models (pair) | all_linear vs c32_c33_linear | 0 | −0.0021 | −0.0007 | gain a third of the public one |
| all-data vs fold models (c12) | c12_all vs c12 | 0 | +0.0010 | +0.0009 | no gain shown |
| six ConvNeXt seeds vs three | all6_lintest vs all_lintest | 0 | +0.0001 | +0.0001 | no effect |
| OCR teachers (+ pv1b, 5 seeds) vs the 10 Dec teachers | final_ocr_teachers_gap vs final_teachers_gap | −0.0018 | +0.0001 | +0.0004 | no gain shown |
| the 11 Dec chain on the ViT alone (OCR, pv1b, student, 5 seeds) | c101 vs c87 | 0 | −0.0021 | −0.0003 | no gain shown |
| pick 1 vs the 10 Dec ViT alone | final_pick1_ocr vs c87_alone_band | −0.0039 | −0.0017 | −0.0000 | no gain shown |
| second pseudo-label iteration | c103 vs c101 | 0 | −0.0002 | +0.0003 | no gain shown; chosen on the board |
| `shift_gap` vs `linear_test` | all6_shiftgap vs all6_lintest | −0.0013 | +0.0001 | **+0.0007** | wrong (on pairs; see 1.) |
| `shift_gap` vs `logit_test` | all6_shiftgap vs all6_logit | −0.0016 | +0.0005 | **+0.0010** | wrong (on pairs; see 1.) |
| `shift_band` on the pair vs `linear_test` | all6_shift vs all6_lintest | −0.0010 | +0.0002 | +0.0008 | wrong on a pair (right on single models; see 1.) |
| the ViT alone vs the teacher pair (10 Dec) | c87_alone_band vs final_teachers_gap | +0.0025 | −0.0000 | −0.0006 | folds wrong (teacher ConvNeXt; see 2.) |
| the ViT student alone vs the student pair | c101 vs final_pick2_studentpair | +0.0027 | −0.0002 | −0.0007 | folds wrong |

What was right: every large step the folds found carried to the private pages, often with more gain than on the folds
(unpinning the pseudo-labels, calibration, the two-family pair while the ViT was weak, upsampled pseudo-labels), and every
step the folds or the board rejected stayed rejected (test-domain ConvNeXt pretraining, plain pseudo-labels).

Where we misled ourselves:

1. **The correction on pairs.** `shift_gap` was chosen on 9 Dec by its OOF gain (−0.0013 vs `linear_test`, −0.0016 vs
   `logit_test`, row 76); on the old pair it is 0.0007 and 0.0010 worse on the private pages. The late submissions
   (below) repeat the test on every final pair: `logit_test` beats `shift_gap` on five of six pairs by 0.0002-0.0006
   (pick 1: 0.10000 vs 0.10032) and ties on the sixth, although the test-weighted OOF preferred `shift_gap` every time.
   For single models `shift_band` was right: on c87 and c101 it beats every other correction, by 0.0003 to 0.0035, and the
   test-weighted OOF picked it too. Pick 2's correction was right, pick 1's cost 0.0003.
2. **Which pair.** With fold models the pair beat the ViT alone by 0.0057 on the private pages, and the folds kept ranking
   pairs first. In the final form it depends on the ConvNeXt half: with a teacher ConvNeXt (c88, c99) the pair is
   0.0006-0.0012 worse than the ViT alone; with a student ConvNeXt (c91, c100) it is equal or better (c91 + c87 −0.0002
   with `shift_gap`, −0.0006 with `logit_test`; pick 1 +0.0002 against c98 alone). The stand-ins are fold models, so the
   folds could not see this.
3. **The last day was inside the noise.** The five files of 11 Dec span 0.10000-0.10132 on the private pages; pick 1
   (0.10032) equals c87 alone from 10 Dec (0.10033, 3 seeds, no OCR, no students). Neither ranking found the private
   order: the best OOF file (the OCR teacher pair) was 5th of these five, the best public file (c103) 3rd, and c101 (2nd
   public, 0.00021 behind c103) 1st. Replacing c101 by c103 on a 0.0002 public difference, a second iteration with no fold
   run, was the selection noise the rules warn about; it cost 0.0003, and with it 3rd place (c101's 0.10000 vs 0.10016).
   The late files show the whole 11 Dec chain was not needed: c91 + c87, ready at 01:28 on 11 Dec, scores 0.10015 with
   its planned `shift_gap` and 0.09972 with `logit_test`, the best private file we have.
4. **Who gains from pseudo-labels.** On 11 Dec the student files beat their predicted public scores, read as pseudo-labels
   transferring in a way the folds cannot see. The late files split it by family: pseudo-labels with upsampling gain
   0.0050 and 0.0059 on the ConvNeXt (c91 vs c88, c100 vs c99) and nothing on the ViT (c101 vs c98 −0.0001; the second
   iteration +0.0003). c87 alone, no student, beats its prediction by 0.0049, as c101 (0.0053): the all-data ViT beats
   the fit because its stand-ins (c72, c94: fold models) understate it.
5. **The OCR targets**, adopted on intervals that crossed zero, cost the ConvNeXt teacher 0.0014 (c99 vs c88) and the
   ConvNeXt student 0.0006 (c100 vs c91) on the private pages and did nothing for the ViT (c98 vs c97 +0.0001).

**Late submissions (12 Dec, after the close; they do not count).** Kaggle scores late uploads on both boards, so 35
files test the final models' parts (part 1; 49 more on earlier directions in part 2 below): `configs/blends/late/` (files in `submissions/late/`, rows in
`reports/submissions.csv`). Single models use `shift_band` on their nearest fold version; differences are B − A.

| question | B vs A | OOF w | public | private |
|---|---|---|---|---|
| correction, single ViT: `logit_test` / `linear_test` / none / `linear` / isotonic instead of `shift_band` | c101 variants vs c101 | +0.0006 / +0.0005 / +0.0002 / +0.0010 / +0.0027 | +0.0005 / +0.0009 / +0.0014 / +0.0021 / +0.0023 | +0.0003 / +0.0007 / +0.0014 / +0.0024 / +0.0035 |
| the same on c87 | c87 variants vs c87 | +0.0004 / +0.0007 / +0.0008 / +0.0011 / +0.0016 | +0.0006 / +0.0006 / +0.0015 / +0.0013 / +0.0010 | +0.0003 / +0.0003 / +0.0021 / +0.0017 / +0.0026 |
| correction, pick 1: `logit_test` / `linear_test` / `shift_band` / `linear` / none / isotonic instead of `shift_gap` | pick1 variants vs pick 1 | +0.0004 / +0.0006 / +0.0004 / +0.0011 / +0.0017 / +0.0032 | +0.0000 / +0.0003 / −0.0000 / +0.0009 / +0.0016 / +0.0008 | **−0.0003** / −0.0002 / +0.0000 / +0.0010 / +0.0020 / +0.0021 |
| `logit_test` instead of `shift_gap`, other pairs | c88+c87 / c91+c87 / c99+c98 / c100+c101 / pick 1 at 25/75 | +0.0011 / +0.0005 / +0.0001 / +0.0008 / +0.0005 | −0.0002 / +0.0000 / −0.0003 / −0.0000 / +0.0003 | −0.0006 / −0.0004 / −0.0006 / −0.0002 / +0.0000 |
| ConvNeXt v8b views instead of v8 | c88 vs c70 | +0.0000 | −0.0002 | −0.0002 |
| the 10 Dec ConvNeXt (v8b) vs the 9 Dec one (6 seeds) | c88 vs c32_all6 | +0.0016 | −0.0012 | +0.0006 |
| OCR targets, ConvNeXt teacher | c99 vs c88 | −0.0021 | +0.0016 | **+0.0014** |
| OCR targets, ConvNeXt student | c100 vs c91 | +0.0000 | −0.0001 | +0.0006 |
| OCR targets, ViT | c98 vs c97 | −0.0008 | −0.0003 | +0.0001 |
| pseudo-labels + upsampling, ConvNeXt | c91 vs c88 / c100 vs c99 | −0.0056 / −0.0035 | −0.0054 / −0.0071 | **−0.0050 / −0.0059** |
| pseudo-labels + upsampling, ViT | c101 vs c98 | +0.0008 | −0.0015 | −0.0001 |
| second pseudo-label iteration, ViT | c103 vs c101 | +0.0000 | −0.0002 | +0.0003 |
| pv1 pretraining + v8b views, ViT | c87 vs c33_all | −0.0021 | −0.0020 | **−0.0029** |
| pv1b instead of pv1 (5 seeds vs 3) | c97 vs c87 | +0.0002 | −0.0004 | −0.0003 |
| a 5th seed | c97 vs its 4 seeds / c103 vs its 4 seeds | 0 / 0 | −0.0003 / −0.0000 | +0.0001 / +0.0000 |
| pair vs the ViT alone, teacher ConvNeXt | c88+c87 vs c87 / c99+c98 vs c98 | −0.0016 / −0.0022 | +0.0000 / +0.0008 | +0.0006 / +0.0012 |
| pair vs the ViT alone, student ConvNeXt | c91+c87 vs c87 / pick 1 vs c98 | −0.0029 / −0.0027 | −0.0013 / −0.0010 | −0.0002 / +0.0002 |
| pick 1 with the ViT weighted 0.75 | `shift_gap` / `logit_test` | +0.0006 / +0.0007 | +0.0003 / +0.0006 | −0.0003 / +0.0000 |

Best private files: c91 + c87 `logit_test` **0.09972**, c97 (4 seeds) alone 0.09998, c101 alone, pick 1 with
`logit_test` and pick 1 at 25/75 0.10000. Over the 35 late files the test-weighted OOF ranks the private scores best
(Spearman 0.72), the public board next (0.70), the plain OOF worst (0.46).

**Late submissions, part 2: the earlier directions (12 Dec).** 49 more files score older fold models, early
architectures and 22 blends prepared but never uploaded (in `configs/blends/` and `configs/blends/late/`). The early
models' stored test predictions lack a seed column, so copies with it (each folder holds one seed) are in
`data/work/testpreds_late/`; the rebuilt views11 blend matches its 29 Nov upload exactly, and two blends that are the same
file (`pt_c70_s42`, `late/c70s42_band`) score identically. Seed repeats move a single-seed model by at most 0.0005 on the
private pages (rows 48 vs 41: −0.0000; 50 vs 45: +0.0000; avgmax seeds −0.0005).

| question | B vs A | OOF | OOF w | public | private |
|---|---|---|---|---|---|
| test-time flips (T60) | c12 / c19 with flips4 vs without | −0.0011 / −0.0011 | −0.0004 / −0.0004 | −0.0009 / −0.0015 | **−0.0000 / +0.0003** |
| `shift_band` vs uncalibrated, single fold models | c19, c32, c33, c28, c14 | −0.0000 to +0.0018 | −0.0002 to −0.0015 | −0.0003 to −0.0026 | **−0.0010 to −0.0039** |
| corrections vs uncalibrated, c32 + c33 fold pair: `linear` / `linear_test` / `logit_test` / `shift_band` / `shift_gap` | | +0.0005 / +0.0010 / +0.0014 / +0.0000 / −0.0002 | −0.0006 / −0.0009 / −0.0013 / −0.0014 / −0.0019 | −0.0014 / −0.0022 / −0.0026 / −0.0019 / −0.0020 | −0.0018 / −0.0034 / **−0.0037** / −0.0025 / −0.0026 |
| linear calibration, the DINOv2 views11 blend | views11_linear vs views11 | +0.0007 | −0.0020 | −0.0037 | −0.0054 |
| the 7 Dec ConvNeXt recipe (masks v5, p05, flips, 18 epochs, A4 rect 1086) | c32 vs c19, shift_band | −0.0067 | −0.0063 | −0.0026 | **+0.0002** |
| v8 page data, ConvNeXt | c70 vs c32 | +0.0018 | +0.0016 | −0.0012 | +0.0011 |
| trained on the oof views | c34 vs c32 | +0.0009 | +0.0011 | −0.0007 | −0.0004 |
| one seed instead of three | c32 / c70 | −0.0002 / +0.0007 | −0.0006 / +0.0008 | +0.0006 / +0.0000 | +0.0005 / +0.0017 |
| label-bin balancing (rejected) | c48 vs c32 seed 42 | +0.0067 | +0.0080 | +0.0037 | +0.0025 |
| plain pseudo-labels, alone / in the pair | c37 vs c32 | −0.0022 / +0.0003 | −0.0019 / +0.0003 | −0.0037 / −0.0004 | −0.0008 / +0.0015 |
| ViT: all tricks / 18 epochs + A4 rect | c28 vs c14 / c33 vs c28 | −0.0002 / −0.0052 | +0.0002 / −0.0052 | +0.0007 / −0.0014 | +0.0003 / −0.0012 |
| ViT: pv1 pretraining + v8 data | c72 (seed 42) vs c33 | +0.0003 | −0.0010 | −0.0028 | **−0.0041** |
| ViT self-training, alone (c79 / c90 upsampled) | vs c72 seed 42 | +0.0022 / +0.0020 | +0.0013 / +0.0014 | −0.0009 / −0.0016 | +0.0000 / −0.0001 |
| ViT self-training in the pair with c83 | c83 + c79 / c90 vs c83 + c72 | +0.0010 / +0.0009 | +0.0005 / +0.0006 | −0.0007 / −0.0009 | −0.0004 / −0.0004 |
| ViT vs ConvNeXt, 8 Dec | c33 vs c32, shift_band | −0.0019 | −0.0013 | −0.0024 | +0.0008 |
| pair vs the ViT alone, fold models | c32 + c33 vs c33 / c83 + c72 vs c72 | −0.0036 / −0.0043 | −0.0032 / −0.0037 | −0.0008 / −0.0010 | −0.0031 / −0.0003 |
| v8 + pv1 fold teacher pair | c70 + c72 vs c32 + c33, shift_gap | +0.0008 | +0.0001 | −0.0018 | −0.0011 |
| ImageNet ConvNeXt-S vs T (row 9 vs 6, rejected: cost; row 6's upload may lack the mirror TTA) | | −0.0008 | −0.0015 | +0.0001 | −0.0019 |
| head lr split (row 24 vs 17, rejected) | | −0.0007 | −0.0027 | −0.0006 | −0.0022 |
| DINOv2-B vs ConvNeXt-T students (row 21 vs 17) | | −0.0055 | −0.0097 | −0.0018 | −0.0019 |
| layer decay (row 30 vs 21, adopted) | | −0.0008 | +0.0011 | +0.0000 | +0.0002 |
| 868 px vs 644 (row 31 vs 21 / 36 vs 30, rejected: cost) | | −0.0010 / −0.0008 | −0.0004 / −0.0011 | −0.0012 / −0.0020 | −0.0016 / −0.0023 |
| DINOv2-L vs B (row 32 vs 21) / colour + jitter (row 34 vs 30) | | +0.0005 / +0.0001 | +0.0023 / +0.0001 | −0.0004 / −0.0000 | −0.0005 / −0.0002 |
| the rectified page, A4 910 x 644 (row 41 vs 30) | | −0.0010 | −0.0004 | −0.0050 | **−0.0071** |
| rect letterboxed to 644 / at 1092 x 770 (rows 42, 45 vs 41) | | +0.0021 / +0.0005 | +0.0038 / +0.0004 | +0.0010 / −0.0002 | +0.0007 / −0.0011 |

What part 2 adds:

- **The folds under-read every change that moves the test domain.** The rectified view (−0.0010 OOF, −0.0071 private),
  pv1 pretraining on our views of the training and test pixels (+0.0003, −0.0041), calibration of single models
  (plain OOF says worse, private −0.0010 to −0.0039) and pseudo-labels with upsampling (above) all gained far more on the
  test than on the folds. The test-weighted OOF read the calibrations right where the plain OOF did not.
- **The folds over-read in-domain refinements.** The 7 Dec ConvNeXt recipe gained 0.0067 on the folds and nothing on the
  private pages; test-time flips 0.0011-0.0020 and nothing. The v8 page data, kept although the folds said +0.0018 for the ConvNeXt,
  cost it 0.0011 privately (for the ViT it came with pv1: −0.0041 together).
  The ViT's 18 epochs + A4 view (−0.0052 OOF) kept a quarter of its gain (−0.0012).
- **On pairs, the test-weighted maps win again:** `logit_test` −0.0037 and `linear_test` −0.0034 against `shift_gap`
  −0.0026 on the c32 + c33 fold pair, as on the final pairs.
- **Rejected for cost, but they helped:** ConvNeXt-S (−0.0019), the head lr split (−0.0022) and 868 px DINOv2 (−0.0016,
  −0.0023); all were inside the fold noise, as their verdicts said, but the private pages favoured each.
- Over all 84 late files the public board ranks the private scores best (Spearman 0.93), the test-weighted OOF next
  (0.89), the plain OOF last (0.81).

**Late submissions, part 3: the simplest model as good as the picks (12 Dec).** Which parts of the final chain does a
model need to reach pick 1's 0.10032? 14 more files (`configs/blends/late/simple_*`), private (public):

- **Already uploaded:** one ViT on every photograph matches the picks. It has no ConvNeXt, no pseudo-labels and no OCR targets: c87 (pv1, 3 seeds) 0.10033 (0.10212);
  c97 (pv1b, 5 seeds) 0.10008 (0.10176), its first 4 seeds 0.09998 (0.10201).
- **Prediction-time parts** (inference only, from the c98 checkpoints, 5 seeds × flips × correction; c98 with everything on
  is 0.10014 (0.10145); `shift_band` fitted on its fold stand-in c93):

  | c98 | flips4, `shift_band` | flips4, uncalibrated | no TTA, `shift_band` | no TTA, uncalibrated |
  |---|---|---|---|---|
  | 5 seeds | 0.10014 (0.10145) | 0.10223 (0.10293) | 0.10111 (0.10178) | 0.10347 (0.10360) |
  | seed 42 | 0.10067 (0.10108) | 0.10311 (0.10301) | 0.10162 (0.10223) | 0.10398 (0.10408) |

  The correction is worth 0.0021-0.0024, the four flips 0.0009-0.0012, and five seeds instead of one 0.0005-0.0009. The
  three effects add up, each about the same with or without the others. Flips helped this ViT although they did not help the fold models of part 2
  (c12, c19; ConvNeXt).
- **Training-time parts** (new runs on every photograph, from c97's config, `configs/simple/`; flips4, `shift_band`
  fitted on c97's fold models for every run (the OOF columns of these ledger rows are c97's, not the runs' own):

  | run | change against c97 | seed 42 | seeds 42, 1, 2 |
  |---|---|---|---|
  | s0 | none (the reference) | 0.10070 (0.10227) | (c97: 0.10008 with 5 seeds) |
  | s1 | no pv1b pretraining | 0.10346 (0.10384) | |
  | s2 | no page-aware background augmentation (T77) | 0.10210 (0.10335) | 0.10119 (0.10357) |
  | s3 | neither: a plain fine-tune of the DINOv3 ViT-B/16 on the photograph and its rectified page | 0.10306 (0.10462); uncalibrated 0.10557 (0.10629) | 0.10309 (0.10399) |

  s0 repeats c98's seed 42 (0.10067) without the OCR targets: they added nothing here either. **pv1b is needed:** +0.0028 without it (s1 vs s0,
  one seed), +0.0010 / +0.0019 without it when the augmentation is also off (s3 vs s2, one / three seeds). **The
  background augmentation helps by about 0.001:** +0.0014 without it on one seed, and 0.10119 for three seeds against 0.10008 for c97's
  five (seeds alone are worth 0.0005-0.0009, above). It did not help without pv1b (s3 vs s1, −0.0004, one seed). Three seeds did not improve the plain run (0.10306 → 0.10309).
- **The rectified view stays:** it was not trained away here, since without it the ConvNeXt lost 0.0169 out of fold (c21) and DINOv2
  gained 0.0071 privately when it was added (part 2).

**Answer.** The simplest model as good as the picks is **one DINOv3 ViT-B/16 on the photograph and its rectified page,
with pv1b pretraining on our training and test views and the page-aware background augmentation, trained on every photograph,
four test-time flips, `shift_band`**:
- with 4-5 seeds: 0.09998-0.10008, 0.0002-0.0003 better than pick 1;
- with one seed: 0.10067-0.10070, 0.0004 worse.

Everything else in the final chain bought at most the noise on the private pages: the ConvNeXt partner, its pseudo-labels with
upsampling, the OCR targets, the ViT students and the second iteration. The best file of all, the pair c91 + c87 with
`logit_test` (0.09972), is 0.0003 below c97's four seeds. Each part of this model is needed:

| part dropped | private cost |
|---|---|
| the correction | about 0.0022 |
| pv1b | 0.0010-0.0028 |
| the four flips | about 0.0010 |
| the background augmentation | about 0.0011 |
| seeds, five down to one | 0.0005-0.0009 |

Only the correction needs fold models: the five residual sds of `shift_band` come from out-of-fold rows, here c97's four fold
models of seed 42.

Leaderboard checks (public RMSE): row 6 trained on all photographs 0.13643; row 6's four fold models averaged 0.13564; the 16 fold models of rows 6-9 averaged (OOF 0.1149) 0.13559; the 24 fold models of the six-model mean (OOF 0.1116) with mirror TTA 0.13085 (`submissions/mean6_24folds_tta.csv`); row 21's four fold models with mirror TTA 0.12939 (`submissions/dinov2_pseudo_4fold_tta.csv`); the weighted mean of row 21 (x3) and three ConvNeXt models (OOF 0.1059) 0.12969 (`submissions/blend_dinov2x3_cnx3_tta.csv`); row 2's ResNet-18, four fold models, as a diagnostic, 0.15902 (`submissions/resnet18_768_4fold.csv`); the mean of rows 21 and 30, eight fold models, mirror TTA (OOF 0.1053) 0.12923 (`submissions/dinov2_base_ld_8folds_tta.csv`); the mean of rows 21, 30, 31 and 32 (four DINOv2 students, sixteen fold models, mirror TTA; OOF 0.1046) 0.12864 (`submissions/dinov2x4_16folds_tta.csv`); the mean of six DINOv2 students (rows 21, 30, 31, 32, 34, 36; OOF 0.1042) 0.12837 (`submissions/dinov2x6_24folds_tta.csv`); the mean of eight DINOv2 students, the six plus rows 41 and 42 on rectified pages (OOF 0.1031), 0.12688 (`submissions/dinov2x8_rect_32folds_tta.csv`): the rectified view helps on the test set as in the folds. The mean of nine, adding row 45 (OOF 0.1027), 0.12632 (`submissions/dinov2x9_rect_36folds_tta.csv`). The 50/50 blend of the photograph-view mean (six) and the rectified-view mean (five: rows 41, 42, 45, 48, 50), OOF 0.1024, 0.12544 (`submissions/dinov2_views11_5050_tta.csv`). c9 (6 Dec; TRICKS.md "Combination confirmed": DINOv3 ConvNeXt-T, photo + rectified views, pseudo-labels, page-aware augmentation on the photo view; 18 fold models of the 6-fold split, no TTA; OOF 0.0987 single, 0.0979 seed ensemble) 0.12769 (`submissions/c9_bgaug_6fold.csv`, Kaggle 59452056): better OOF than the views11 blend by 0.0045, worse public score by 0.0023. c9 with the linear map of row C6, 0.12233 (`submissions/c9_linear.csv`, Kaggle 59452382). c12 (row C7, no pseudo-labels; 18 fold models, uncalibrated; OOF 0.0959 single, 0.0939 ensemble) **0.11053** (`submissions/c12_6fold.csv`, Kaggle 59458202), the best so far; c19 (c12's config on the 4-fold split, seeds 42/1/2, 12 fold models; OOF 0.1007 single, 0.0982 ensemble) 0.11222 (`submissions/c19_4fold.csv`, Kaggle 59461302), predicted 0.1187: unpinned models beat the fit again. c12 on every photograph (T52; seeds 7-9, 3 models) 0.11150 (`submissions/c12_all_3seeds.csv`, Kaggle 59461927): +0.0010 vs c12's fold ensemble, no effect shown: 0.0118 better than c9, and 0.0092 better than the OOF fit predicted (0.1197 ± 0.0020). Its test predictions are more spread out (sd 0.2405 vs c9 0.2087) and follow the views11 teacher less (correlation 0.973 vs 0.995): the pseudo-labels pinned c9's test predictions. Every DINOv2 upload since row 21 trained on pseudo-labels (the mean6 teacher; read from the checkpoints' configs), as did c9, so the OOF→public fit mostly describes pinned models. From 6 Dec every upload is a row of `reports/submissions.csv`, its public score predicted from its OOF before the upload (`scripts/public_fit.py`), the actual one after; TRICKS.md "Test transfer" has the analysis.

What the leaderboard checks say: from row 2 to row 21 the out-of-fold RMSE falls by 0.034 and the public one by 0.030, so the cross-validation's gains do transfer. Both have the same extra error on the public test: in quadrature sqrt(0.159^2 - 0.141^2) = sqrt(0.129^2 - 0.107^2) = 0.073, whatever the model. It is not a level shift: the two models' test means differ by 0.025. The worst out-of-fold photographs are mostly clean tables and rotated pages with low usability, where the OCR's reading order broke rather than the photograph.

Lab 5 submission: `submissions/lr1e-3.csv`, public RMSE 0.23777, Kaggle submission 58276384; the four fold checkpoints are in `models/lr1e-3/`.

**Selected submissions:** `submissions/final_pick1_ocr.csv` (c100 + c98, public 0.10042, private **0.10032**) and
`submissions/final_iter2_vitstudent.csv` (c103, public 0.09978, private 0.10034); the better of the two counts:
0.10032, 4th on the course board. Checkpoints: see the README; the analysis: "Private leaderboard" above.

## Course labs 3-6 on the reference pipeline (merged from `main`)

The labs' tasks and every extra, measured on the same four `group_strict`
folds with the course's reference pipeline (SmallCNN and torchvision
networks). Their own chain, numbered L, separate from the competition chain
above; the competition models above already go further.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| L0 | reference, instructor's 768 px results | | `configs/reference.yaml` | 0.169 | 0.184 | 0.230 | 0.178 | 0.194 | yes |
| L0b | reference at 512 px, instructor's CPU baseline | four folds fit the lab on CPU | | 0.190 | 0.199 | 0.238 | 0.190 | 0.207 | no |
| L1 | learning rate 1e-3 at 512 px | smaller updates may reduce oscillation and improve convergence | `configs/lr1e-3.yaml` | 0.1924 | 0.2042 | 0.2367 | 0.2005 | 0.2108 | no |
| L0c | reference, rerun on our machine (RTX 3090, PyTorch 2.4.1; lab 5 E1) | is the starting point the same here? | `configs/reference.yaml` | 0.1788 | 0.1821 | 0.2336 | 0.1745 | 0.1958 | yes (the chain's start) |
| L2 | pretrained ResNet-18 (torchvision, ImageNet), lab 4's [mean, max] head, 512 px, lr 3e-4, wd 0.01 (lab 6 TASK 1-3) | ImageNet features already detect edges and strokes; 1841 photographs are too few to learn them from scratch | `configs/resnet18.yaml` | 0.1376 | 0.1285 | 0.1573 | 0.1470 | 0.1450 | yes (vs row L0c: -0.051) |
| L3 | row L2 at 768 px (lab 6 E1) | fine blur needs pixels | `configs/resnet18_768.yaml` | 0.1344 | 0.1359 | 0.1632 | 0.1381 | 0.1448 | yes (lower than row L2, but within noise: page bootstrap -0.0003, P 0.51) |
| L4 | row L3 with ConvNeXt-tiny (torchvision, ImageNet), lr 3e-4 (lab 6 E3) | a stronger, more modern backbone | `configs/convnext_tiny_768.yaml` | 0.1258 | 0.1174 | 0.1234 | 0.1122 | 0.1194 | yes (vs row L3: -0.025; vs row L2 page bootstrap 95% [-0.036, -0.016]) |
| L5 | row L3 with EfficientNet-B0 (torchvision), lr 1e-3 (lab 6 E3) | another backbone family | `configs/efficientnet_b0_768.yaml` | 0.1346 | 0.1324 | 0.1566 | 0.1193 | 0.1366 | no (lower than row L3, but row L4 is lower still) |
| L6 | row L2 with the whole backbone frozen, only the head learns, lr 1e-3 (lab 6 E2) | lecture 6: frozen features + a new head | `configs/resnet18_frozen.yaml` | 0.2204 | 0.1911 | 0.1865 | 0.1769 | 0.1922 | no (ImageNet features alone are not enough) |
| L7 | row L2 with the trunk frozen, layer4 and the head learn (lab 6 E2) | the general early layers may stay | `configs/resnet18_trunk.yaml` | 0.1494 | 0.1448 | 0.1608 | 0.1341 | 0.1475 | no (+0.0025, P(better) 0.25) |
| L8 | row L2 from random weights (lab 6 E2) | how much is ImageNet worth? | `configs/resnet18_scratch.yaml` | 0.1767 | 0.1911 | 0.2488 | 0.1867 | 0.2057 | no (worse than the reference: the pretraining is the gain) |
| L9 | row L2 with the head at lr 1e-3 and the backbone at x0.3 (lab 6 E2, TASK 2b) | a new head needs larger steps than pretrained weights | `configs/resnet18_lr03.yaml` | 0.1337 | 0.1292 | 0.1632 | 0.1414 | 0.1445 | no (lower than row L2 but within noise, P 0.60; not continued) |
| L10 | row L0c, lr 4e-3 (lab 5 TASK 1 menu) | the training loss was still falling | `configs/ref_lr4e-3.yaml` | 0.1749 | 0.1788 | 0.2297 | 0.1759 | 0.1935 | no (lower than 0c, within noise: P 0.93; branch not continued) |
| L11 | row L0c, lr 1e-3 at 768 px (lab 5 menu) | smaller steps, the curves were noisy | `configs/ref_lr1e-3.yaml` | 0.1791 | 0.1890 | 0.2340 | 0.1821 | 0.1993 | no |
| L12 | row L0c without the shift (mirror only; lab 5 menu) | the shift may move text out of the frame | `configs/ref_shift0.yaml` | 0.1766 | 0.1873 | 0.2306 | 0.1751 | 0.1954 | no (equal) |
| L13 | row L0c with a 32 px shift (lab 5 menu) | more positional variety | `configs/ref_shift32.yaml` | 0.1693 | 0.1911 | 0.2352 | 0.1718 | 0.1954 | no (equal) |
| L14 | row L0c without weight decay (lab 5 menu) | 25 k weights hardly overfit | `configs/ref_wd0.yaml` | 0.1763 | 0.1839 | 0.2288 | 0.1780 | 0.1949 | no (equal) |
| L15 | row L0c, weight decay 0.2 (lab 5 menu) | stronger regularisation for 60 pages | `configs/ref_wd0.2.yaml` | 0.1725 | 0.1823 | 0.2325 | 0.1735 | 0.1940 | no (lower, within noise: P 0.96; not continued) |
| L16 | row L0c, weight decay 0.5 (lab 4 E3) | as row L15, further | `configs/ref_wd0.5.yaml` | 0.1754 | 0.1850 | 0.2272 | 0.1795 | 0.1948 | no (equal) |
| L17 | row L0c, dropout 0.3 before the head (lab 5 menu) | regularise the head | `configs/ref_dropout0.3.yaml` | 0.1737 | 0.1900 | 0.2294 | 0.1811 | 0.1966 | no |
| L18 | row L0c, 8 epochs (lab 5 menu) | the validation curves flatten early | `configs/ref_ep8.yaml` | 0.1725 | 0.1854 | 0.2315 | 0.1782 | 0.1955 | no (equal) |
| L19 | row L0c, 16 epochs (lab 5 menu, lab 4 homework 2) | does it overfit, and where? | `configs/ref_ep16.yaml` | 0.1716 | 0.1824 | 0.2278 | 0.1746 | 0.1925 | no (lower, within noise: -0.0033, P 0.96; no overfitting by 16 epochs) |
| L20 | row L0c at 512 px (lab 5 menu; row L0b rerun) | four times fewer pixels | `configs/ref_512.yaml` | 0.1841 | 0.1996 | 0.2417 | 0.1928 | 0.2078 | no (resolution matters: +0.012) |
| L21 | row L0c with every block twice as wide (lab 5 menu) | more capacity | `configs/ref_wide.yaml` | 0.1629 | 0.1791 | 0.2294 | 0.1828 | 0.1933 | no (lower, within noise: P 0.89) |
| L22 | row L0c without any augmentation (lab 4 E1) | the baseline for the safe augmentation | `configs/ref_noaug.yaml` | 0.1686 | 0.1852 | 0.2383 | 0.1778 | 0.1970 | no (+0.0012: the safe augmentation helps a little) |
| L23 | row L0c + brightness/contrast jitter (lab 4 E1) | the ImageNet recipe; it changes what the label measures | `configs/ref_jitter.yaml` | 0.1706 | 0.1862 | 0.2246 | 0.1883 | 0.1959 | no (equal: dim light costs the OCR little, lab 1) |
| L24 | row L0c + Gaussian blur on half the photographs (lab 4 E1) | the ImageNet recipe; it changes what the label measures | `configs/ref_blur.yaml` | 0.2108 | 0.2301 | 0.2214 | 0.2028 | 0.2152 | no (+0.019: blur is the label, a blurred copy keeps the sharp copy's label) |
| L25 | row L0c trained on shuffled labels (lab 4 E3, the fifth check) | must stay at the constant's score | `configs/ref_shuffled.yaml` | 0.2392 | 0.2401 | 0.2328 | 0.2222 | 0.2323 | no (0.232, near the training mean's 0.236: the check passes) |
| L26 | row L0c keeping the epoch the reported fold likes best (lab 4 E3) | measures how much peeking flatters | `configs/ref_selectbest.yaml` | 0.1749 | 0.1804 | 0.2150 | 0.1727 | 0.1879 | no (not a valid score: -0.008 of pure selection) |
| L27 | row L0c with the epoch chosen on an inner hold-out of the training groups (lab 3 / lab 4 homework) | early stopping done honestly | `configs/ref_inner.yaml` | 0.1754 | 0.2028 | 0.2435 | 0.2036 | 0.2106 | no (+0.015: one sixth fewer training pages costs more than the epoch choice gains) |
| L28 | row L0c with GroupNorm instead of BatchNorm (lab 4 E3) | batches of 32 photographs of few pages give noisy batch statistics | `configs/ref_groupnorm.yaml` | 0.1658 | 0.1815 | 0.2295 | 0.1784 | 0.1929 | no (lower, within noise: P 0.85) |
| L29 | row L0c with a pre-norm residual block in every stage (lab 4 E3, TASK star) | residual paths train deeper stacks | `configs/ref_resnet_small.yaml` | 0.1840 | 0.1864 | 0.2403 | 0.1946 | 0.2056 | no (+0.010) |
| L30 | lab 3's MLP on the raw 64 x 64 pixels, hidden [256, 64] | the first network | `configs/mlp_64.yaml` | 0.2180 | 0.2401 | 0.2256 | 0.2041 | 0.2203 | no (0.220: at 64 px a letter is under a pixel tall) |
| L31 | lab 3's baseline: seven handcrafted features + gradient boosting, the same folds | the score a network has to beat | `scripts/baseline.py` | 0.1643 | 0.1754 | 0.2418 | 0.1893 | 0.1992 | no (0.199, about the reference) |
| L32 | row L31 + the lab 3 homework features: sharpness of the most ink-rich tiles, ink-blob height | damage costs only where it falls on text (lab 1: 0.47 against 0.82) | `scripts/baseline.py --own` | 0.1586 | 0.1669 | 0.2350 | 0.1834 | 0.1927 | no (-0.0065 against row L31: the text-weighted features help) |

**Split check (lab 3, lab 5 stop 1).** Row 2's network on four folds dealt three ways: `group_strict` 0.1450, `group` 0.1436, photographs at random 0.1188 (`configs/resnet18_group.yaml`, `configs/resnet18_random.yaml`); the handcrafted baseline at random 0.1732 against 0.1992. A random split flatters by a fifth, as the course measured; `group` hardly differs from `group_strict` here.

**Learning-rate range test (lab 4 E2, `scripts/lr_range.py`).** The reference's loss never explodes up to lr 1 (BatchNorm and clipping keep it bounded); its lowest smoothed loss is at 3.2e-3, so the "tenth" rule says 3e-4, yet 2e-3 (row L0c) and 4e-3 (row L10) beat 1e-3 (row L11). ResNet-18: lowest at 1.4e-3, rule 1.4e-4; 3e-4 for the backbone (rows L2, 9) works. The rule is too cautious for these networks.

**Error breakdown (lab 3, `scripts/breakdown.py models/convnext_tiny_768`).** Worst: sparse forms 0.138 and tables 0.129 (receipts 0.108); Hungarian 0.128 against English 0.110; 7 pt type 0.180 with a +0.09 bias (the network thinks tiny type is more readable than the OCR finds it); photographs below 0.2 usability are predicted 0.19 too high: the predictions are shrunk towards the mean.

**The all run (lab 5 E2).** Row 2's config trained on every photograph (`--fold all`): `submissions/resnet18_all.csv`, against the four fold models averaged, `submissions/resnet18.csv`. Only the leaderboard can compare the two; both are checked and ready to upload.

**Lab 6 submission (TASK 3):** `submissions/resnet18.csv`, the four fold models of row L2 averaged (OOF 0.1450).

What the labs teach for the competition: pretraining is the big step (rows L2, 8); a stronger backbone the next (row L4); resolution matters for the small network (row L20) but not for ResNet-18 beyond 512 px (row L3); augmentations that touch sharpness or exposure are wrong for this label (rows L23, 24); epoch selection on the reported fold is worth 0.008 of fake improvement (row L26); and small hyper-parameter changes sit inside the page-bootstrap noise (rows L10-L21, L28).
