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
| 1 | learning rate 1e-3 at 512 px | smaller updates may reduce oscillation and improve convergence | `configs/lr1e-3.yaml` | 0.1924 | 0.2042 | 0.2367 | 0.2005 | 0.2108 | no |
| 0c | reference, rerun on our machine (RTX 3090, PyTorch 2.4.1; lab 5 E1) | is the starting point the same here? | `configs/reference.yaml` | 0.1788 | 0.1821 | 0.2336 | 0.1745 | 0.1958 | yes (the chain's start) |
| 2 | pretrained ResNet-18 (torchvision, ImageNet), lab 4's [mean, max] head, 512 px, lr 3e-4, wd 0.01 (lab 6 TASK 1-3) | ImageNet features already detect edges and strokes; 1841 photographs are too few to learn them from scratch | `configs/resnet18.yaml` | 0.1376 | 0.1285 | 0.1573 | 0.1470 | 0.1450 | yes (vs row 0c: -0.051) |
| 3 | row 2 at 768 px (lab 6 E1) | fine blur needs pixels | `configs/resnet18_768.yaml` | 0.1344 | 0.1359 | 0.1632 | 0.1381 | 0.1448 | yes (lower than row 2, but within noise: page bootstrap -0.0003, P 0.51) |
| 4 | row 3 with ConvNeXt-tiny (torchvision, ImageNet), lr 3e-4 (lab 6 E3) | a stronger, more modern backbone | `configs/convnext_tiny_768.yaml` | 0.1258 | 0.1174 | 0.1234 | 0.1122 | 0.1194 | yes (vs row 3: -0.025; vs row 2 page bootstrap 95% [-0.036, -0.016]) |
| 5 | row 3 with EfficientNet-B0 (torchvision), lr 1e-3 (lab 6 E3) | another backbone family | `configs/efficientnet_b0_768.yaml` | 0.1346 | 0.1324 | 0.1566 | 0.1193 | 0.1366 | no (lower than row 3, but row 4 is lower still) |
| 6 | row 2 with the whole backbone frozen, only the head learns, lr 1e-3 (lab 6 E2) | lecture 6: frozen features + a new head | `configs/resnet18_frozen.yaml` | 0.2204 | 0.1911 | 0.1865 | 0.1769 | 0.1922 | no (ImageNet features alone are not enough) |
| 7 | row 2 with the trunk frozen, layer4 and the head learn (lab 6 E2) | the general early layers may stay | `configs/resnet18_trunk.yaml` | 0.1494 | 0.1448 | 0.1608 | 0.1341 | 0.1475 | no (+0.0025, P(better) 0.25) |
| 8 | row 2 from random weights (lab 6 E2) | how much is ImageNet worth? | `configs/resnet18_scratch.yaml` | 0.1767 | 0.1911 | 0.2488 | 0.1867 | 0.2057 | no (worse than the reference: the pretraining is the gain) |
| 9 | row 2 with the head at lr 1e-3 and the backbone at x0.3 (lab 6 E2, TASK 2b) | a new head needs larger steps than pretrained weights | `configs/resnet18_lr03.yaml` | 0.1337 | 0.1292 | 0.1632 | 0.1414 | 0.1445 | no (lower than row 2 but within noise, P 0.60; not continued) |
| 10 | row 0c, lr 4e-3 (lab 5 TASK 1 menu) | the training loss was still falling | `configs/ref_lr4e-3.yaml` | 0.1749 | 0.1788 | 0.2297 | 0.1759 | 0.1935 | no (lower than 0c, within noise: P 0.93; branch not continued) |
| 11 | row 0c, lr 1e-3 at 768 px (lab 5 menu) | smaller steps, the curves were noisy | `configs/ref_lr1e-3.yaml` | 0.1791 | 0.1890 | 0.2340 | 0.1821 | 0.1993 | no |
| 12 | row 0c without the shift (mirror only; lab 5 menu) | the shift may move text out of the frame | `configs/ref_shift0.yaml` | 0.1766 | 0.1873 | 0.2306 | 0.1751 | 0.1954 | no (equal) |
| 13 | row 0c with a 32 px shift (lab 5 menu) | more positional variety | `configs/ref_shift32.yaml` | 0.1693 | 0.1911 | 0.2352 | 0.1718 | 0.1954 | no (equal) |
| 14 | row 0c without weight decay (lab 5 menu) | 25 k weights hardly overfit | `configs/ref_wd0.yaml` | 0.1763 | 0.1839 | 0.2288 | 0.1780 | 0.1949 | no (equal) |
| 15 | row 0c, weight decay 0.2 (lab 5 menu) | stronger regularisation for 60 pages | `configs/ref_wd0.2.yaml` | 0.1725 | 0.1823 | 0.2325 | 0.1735 | 0.1940 | no (lower, within noise: P 0.96; not continued) |
| 16 | row 0c, weight decay 0.5 (lab 4 E3) | as row 15, further | `configs/ref_wd0.5.yaml` | 0.1754 | 0.1850 | 0.2272 | 0.1795 | 0.1948 | no (equal) |
| 17 | row 0c, dropout 0.3 before the head (lab 5 menu) | regularise the head | `configs/ref_dropout0.3.yaml` | 0.1737 | 0.1900 | 0.2294 | 0.1811 | 0.1966 | no |
| 18 | row 0c, 8 epochs (lab 5 menu) | the validation curves flatten early | `configs/ref_ep8.yaml` | 0.1725 | 0.1854 | 0.2315 | 0.1782 | 0.1955 | no (equal) |
| 19 | row 0c, 16 epochs (lab 5 menu, lab 4 homework 2) | does it overfit, and where? | `configs/ref_ep16.yaml` | 0.1716 | 0.1824 | 0.2278 | 0.1746 | 0.1925 | no (lower, within noise: -0.0033, P 0.96; no overfitting by 16 epochs) |
| 20 | row 0c at 512 px (lab 5 menu; row 0b rerun) | four times fewer pixels | `configs/ref_512.yaml` | 0.1841 | 0.1996 | 0.2417 | 0.1928 | 0.2078 | no (resolution matters: +0.012) |
| 21 | row 0c with every block twice as wide (lab 5 menu) | more capacity | `configs/ref_wide.yaml` | 0.1629 | 0.1791 | 0.2294 | 0.1828 | 0.1933 | no (lower, within noise: P 0.89) |
| 22 | row 0c without any augmentation (lab 4 E1) | the baseline for the safe augmentation | `configs/ref_noaug.yaml` | 0.1686 | 0.1852 | 0.2383 | 0.1778 | 0.1970 | no (+0.0012: the safe augmentation helps a little) |
| 23 | row 0c + brightness/contrast jitter (lab 4 E1) | the ImageNet recipe; it changes what the label measures | `configs/ref_jitter.yaml` | 0.1706 | 0.1862 | 0.2246 | 0.1883 | 0.1959 | no (equal: dim light costs the OCR little, lab 1) |
| 24 | row 0c + Gaussian blur on half the photographs (lab 4 E1) | the ImageNet recipe; it changes what the label measures | `configs/ref_blur.yaml` | 0.2108 | 0.2301 | 0.2214 | 0.2028 | 0.2152 | no (+0.019: blur is the label, a blurred copy keeps the sharp copy's label) |
| 25 | row 0c trained on shuffled labels (lab 4 E3, the fifth check) | must stay at the constant's score | `configs/ref_shuffled.yaml` | 0.2392 | 0.2401 | 0.2328 | 0.2222 | 0.2323 | no (0.232, near the training mean's 0.236: the check passes) |
| 26 | row 0c keeping the epoch the reported fold likes best (lab 4 E3) | measures how much peeking flatters | `configs/ref_selectbest.yaml` | 0.1749 | 0.1804 | 0.2150 | 0.1727 | 0.1879 | no (not a valid score: -0.008 of pure selection) |
| 27 | row 0c with the epoch chosen on an inner hold-out of the training groups (lab 3 / lab 4 homework) | early stopping done honestly | `configs/ref_inner.yaml` | 0.1754 | 0.2028 | 0.2435 | 0.2036 | 0.2106 | no (+0.015: one sixth fewer training pages costs more than the epoch choice gains) |
| 28 | row 0c with GroupNorm instead of BatchNorm (lab 4 E3) | batches of 32 photographs of few pages give noisy batch statistics | `configs/ref_groupnorm.yaml` | 0.1658 | 0.1815 | 0.2295 | 0.1784 | 0.1929 | no (lower, within noise: P 0.85) |
| 29 | row 0c with a pre-norm residual block in every stage (lab 4 E3, TASK star) | residual paths train deeper stacks | `configs/ref_resnet_small.yaml` | 0.1840 | 0.1864 | 0.2403 | 0.1946 | 0.2056 | no (+0.010) |
| 30 | lab 3's MLP on the raw 64 x 64 pixels, hidden [256, 64] | the first network | `configs/mlp_64.yaml` | 0.2180 | 0.2401 | 0.2256 | 0.2041 | 0.2203 | no (0.220: at 64 px a letter is under a pixel tall) |
| 31 | lab 3's baseline: seven handcrafted features + gradient boosting, the same folds | the score a network has to beat | `scripts/baseline.py` | 0.1643 | 0.1754 | 0.2418 | 0.1893 | 0.1992 | no (0.199, about the reference) |
| 32 | row 31 + the lab 3 homework features: sharpness of the most ink-rich tiles, ink-blob height | damage costs only where it falls on text (lab 1: 0.47 against 0.82) | `scripts/baseline.py --own` | 0.1586 | 0.1669 | 0.2350 | 0.1834 | 0.1927 | no (-0.0065 against row 31: the text-weighted features help) |

**Split check (lab 3, lab 5 stop 1).** Row 2's network on four folds dealt three ways: `group_strict` 0.1450, `group` 0.1436, photographs at random 0.1188 (`configs/resnet18_group.yaml`, `configs/resnet18_random.yaml`); the handcrafted baseline at random 0.1732 against 0.1992. A random split flatters by a fifth, as the course measured; `group` hardly differs from `group_strict` here.

**Learning-rate range test (lab 4 E2, `scripts/lr_range.py`).** The reference's loss never explodes up to lr 1 (BatchNorm and clipping keep it bounded); its lowest smoothed loss is at 3.2e-3, so the "tenth" rule says 3e-4, yet 2e-3 (row 0c) and 4e-3 (row 10) beat 1e-3 (row 11). ResNet-18: lowest at 1.4e-3, rule 1.4e-4; 3e-4 for the backbone (rows 2, 9) works. The rule is too cautious for these networks.

**Error breakdown (lab 3, `scripts/breakdown.py models/convnext_tiny_768`).** Worst: sparse forms 0.138 and tables 0.129 (receipts 0.108); Hungarian 0.128 against English 0.110; 7 pt type 0.180 with a +0.09 bias (the network thinks tiny type is more readable than the OCR finds it); photographs below 0.2 usability are predicted 0.19 too high: the predictions are shrunk towards the mean.

**The all run (lab 5 E2).** Row 2's config trained on every photograph (`--fold all`): `submissions/resnet18_all.csv`, against the four fold models averaged, `submissions/resnet18.csv`. Only the leaderboard can compare the two; both are checked and ready to upload.

**Lab 6 submission (TASK 3):** `submissions/resnet18.csv`, the four fold models of row 2 averaged (OOF 0.1450).

What the labs teach for the competition: pretraining is the big step (rows 2, 8); a stronger backbone the next (row 4); resolution matters for the small network (row 20) but not for ResNet-18 beyond 512 px (row 3); augmentations that touch sharpness or exposure are wrong for this label (rows 23, 24); epoch selection on the reported fold is worth 0.008 of fake improvement (row 26); and small hyper-parameter changes sit inside the page-bootstrap noise (rows 10-21, 28).

Lab 5 submission: `submissions/lr1e-3.csv`, public RMSE 0.23777, Kaggle submission 58276384; the four fold checkpoints are in `models/lr1e-3/`.

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
