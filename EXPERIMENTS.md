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
| 2 | | | | | | | | | |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |

Lab 5 submission: `submissions/lr1e-3.csv`, public RMSE 0.23777, Kaggle submission 58276384; the four fold checkpoints are in `models/lr1e-3/`.

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
