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

Learning-rate range test (lecture 5, lab 4 E2; `scripts/lr_range.py`, row 11's network, 150 steps from 1e-7 to 1e-1): the loss stays flat up to about 1e-3 and blows up from 2e-3, so a tenth of that, 1e-4 to 2e-4, is the ceiling; row 6's 1e-4 sits on it.

Seed noise: row 2 with seed 1 scores 0.1473 (seed 42: 0.1412), so single-seed differences below about 0.006 are not trusted for ResNet-18. ConvNeXt-T is steadier: row 6 with seed 1 scores 0.1169 (seed 42: 0.1184). DINOv2 ViT-B: row 21 with seed 1 scores 0.1089 (seed 42: 0.1070), so row 30's -0.0008 is within its seed noise. Mirror test-time augmentation on row 6's fold models: 0.1181.

Environment: from row 15 on, runs use PyTorch 2.15.0 / CUDA 13.4 / timm 1.0.31 (Dockerfile, requirements.txt); rows before ran on PyTorch 2.4.1 / CUDA 12.4 / timm 1.0.15. Row 11 rerun on the new stack: 0.1283 | 0.1139 | 0.1169 | 0.1080, OOF 0.1162 (old stack 0.1166), so the two stacks are comparable.

Second stage: the plain mean of six models' OOF predictions (rows 9-11, both seeds of row 11, row 10) is 0.1116; a cross-fitted ridge on them 0.1245 and LightGBM with 30 classical features 0.1182 (`scripts/stack.py`): fitted combiners do not transfer across page groups, the plain mean does. An RBF-SVR on frozen, pretrained DINOv2 embeddings (Pawpularity's winning head) scores 0.162 and only worsens row 21 when blended (0.1077 at weight 0.1): the frozen features do not hold the quality cues, fine-tuning is needed. Classical geometry and layout measures at native resolution (`scripts/layout_feats.py`: text angle by projection profiles, x-height and stroke width from connected components, ruling-line share, page share of the frame, background unevenness, Otsu-vs-Sauvola disagreement) follow the target (x-height rho 0.39, speckle -0.35) but hardly the four-DINOv2 ensemble's residual (|rho| <= 0.13); a cross-fitted residual corrector on them worsens the ensemble from 0.1046 to 0.1104 (LightGBM) or 0.1083 (ridge): the network already sees what they measure.

Leaderboard checks (public RMSE): row 6 trained on all photographs 0.13643; row 6's four fold models averaged 0.13564; the 16 fold models of rows 6-9 averaged (OOF 0.1149) 0.13559; the 24 fold models of the six-model mean (OOF 0.1116) with mirror TTA 0.13085 (`submissions/mean6_24folds_tta.csv`); row 21's four fold models with mirror TTA 0.12939 (`submissions/dinov2_pseudo_4fold_tta.csv`); the weighted mean of row 21 (x3) and three ConvNeXt models (OOF 0.1059) 0.12969 (`submissions/blend_dinov2x3_cnx3_tta.csv`); row 2's ResNet-18, four fold models, as a diagnostic, 0.15902 (`submissions/resnet18_768_4fold.csv`); the mean of rows 21 and 30, eight fold models, mirror TTA (OOF 0.1053) 0.12923 (`submissions/dinov2_base_ld_8folds_tta.csv`); the mean of rows 21, 30, 31 and 32 (four DINOv2 students, sixteen fold models, mirror TTA; OOF 0.1046) 0.12864 (`submissions/dinov2x4_16folds_tta.csv`).

What the leaderboard checks say: from row 2 to row 21 the out-of-fold RMSE falls by 0.034 and the public one by 0.030, so the cross-validation's gains do transfer. Both have the same extra error on the public test: in quadrature sqrt(0.159^2 - 0.141^2) = sqrt(0.129^2 - 0.107^2) = 0.073, whatever the model. It is not a level shift: the two models' test means differ by 0.025. The worst out-of-fold photographs are mostly clean tables and rotated pages with low usability, where the OCR's reading order broke rather than the photograph.

Lab 5 submission: `submissions/lr1e-3.csv`, public RMSE 0.23777, Kaggle submission 58276384; the four fold checkpoints are in `models/lr1e-3/`.

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.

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
