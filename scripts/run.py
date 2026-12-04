"""Run one experiment: every seed (T49) x every fold, skipping runs already done, then its scores.

    python scripts/run.py configs/x.yaml models/x                 # the config's seeds (3 by default)
    python scripts/run.py configs/x.yaml models/x --seeds 42      # only these seeds
    python scripts/run.py configs/x.yaml models/x --folds 0       # only these folds (a quick look)

Each fold run is its own process (python -m src.train), so memory is returned
after every fold and a killed experiment resumes where it stopped. The
resolved config is written to <out>/config.yaml; rerunning into a folder
whose config differs is refused (--force overrides), so one folder always
holds one experiment.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, save_config  # noqa: E402
from src.results import scores  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--force", action="store_true", help="run into a folder whose saved config differs")
    a = ap.parse_args()

    cfg = load_config(a.config)
    seeds = a.seeds or cfg["seeds"]
    folds = a.folds if a.folds is not None else list(range(cfg["split"]["n_folds"]))
    saved = a.out / "config.yaml"
    resolved = {**cfg, "seeds": cfg["seeds"]}
    resolved.pop("seed", None)
    if saved.exists() and not a.force:
        old = yaml.safe_load(saved.read_text())
        if old != resolved:
            raise SystemExit(f"{saved} differs from {a.config}: another experiment lives there (--force to mix)")
    save_config(resolved, saved)

    for seed in seeds:
        for k in folds:
            if list(a.out.glob(f"*_fold{k}_seed{seed}_val.csv")):
                print(f"seed {seed} fold {k} done, skipped", flush=True)
                continue
            cmd = [sys.executable, "-m", "src.train", "--fold", str(k), "--config", a.config,
                   "--out", str(a.out), "--seed", str(seed)]
            subprocess.run(cmd, check=True, cwd=ROOT)
    try:
        s = scores(a.out)
    except SystemExit as e:                       # not every fold of any seed yet (--folds)
        print(e)
        return
    per = "  ".join(f"seed {k}: {v:.4f}" for k, v in s["seeds"].items())
    print(f"{a.out}: {per}")
    print(f"{a.out}: single-run OOF RMSE {s['single']:.4f} (seed sd {s['seed_sd']:.4f}), "
          f"seed ensemble {s['ensemble']:.4f}, {s['n']} photographs")


if __name__ == "__main__":
    main()
