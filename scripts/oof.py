"""Per-fold, per-seed and pooled out-of-fold RMSE of a model folder (eval_ok rows).

    python scripts/oof.py models/x
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src import tracking  # noqa: E402
from src.results import load_oof, scores  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("folder", type=Path, help="experiment folder with *_fold<k>_seed<s>_val.csv files")
folder = parser.parse_args().folder
df = load_oof(folder)
for (seed, fold), g in df.groupby(["seed", "fold"]):
    print(f"seed {seed} fold {fold}: RMSE {np.sqrt(((g['pred'] - g['usability']) ** 2).mean()):.4f} on {len(g)}")
s = scores(folder)
for seed, r in s["seeds"].items():
    print(f"seed {seed}: out-of-fold RMSE {r:.4f}")
print(f"out-of-fold RMSE {s['single']:.4f} on {s['n']} photographs"
      + (f" (mean of {len(s['seeds'])} seeds, sd {s['seed_sd']:.4f}; seed ensemble {s['ensemble']:.4f})"
         if len(s["seeds"]) > 1 else ""))
tracking.start({"out": str(folder)}, f"{folder.name}_oof", group=folder.name, job_type="oof")
tracking.finish({"oof_rmse": s["single"], "oof_rmse_seed_ensemble": s["ensemble"], "n_eval_ok": s["n"]})
