import argparse
from pathlib import Path

import pandas as pd

from src import tracking

parser = argparse.ArgumentParser(description="Report per-fold and pooled OOF RMSE for four validation files.")
parser.add_argument("folder", type=Path, help="experiment folder containing four *_val.csv files")
folder = parser.parse_args().folder
files = sorted(folder.glob("*_val.csv"))
if len(files) != 4:
    raise SystemExit(f"expected four *_val.csv files, found {len(files)}")
folds = [pd.read_csv(path) for path in files]
for path, df in zip(files, folds, strict=True):
    df = df[df["eval_ok"] == 1]
    score = ((df["pred"] - df["usability"]) ** 2).mean() ** 0.5
    print(f"{path.name}: RMSE {score:.4f} on {len(df)}")
df = pd.concat(folds)
df = df[df["eval_ok"] == 1]
score = ((df["pred"] - df["usability"]) ** 2).mean() ** 0.5
print(f"out-of-fold RMSE {score:.4f} on {len(df)} photographs")
tracking.start({"out": str(folder)}, f"{folder.name}_oof", group=folder.name, job_type="oof")
tracking.finish({"oof_rmse": float(score), "n_eval_ok": len(df)})
