"""Run one experiment: every seed (T49) x every fold, skipping runs already done, then its scores.

    python scripts/run.py configs/x.yaml models/x                 # the config's seeds (3 by default)
    python scripts/run.py configs/x.yaml models/x --seeds 42      # only these seeds
    python scripts/run.py configs/x.yaml models/x --folds 0       # only these folds (a quick look)
    python scripts/run.py configs/x.yaml models/x --ref models/tricks/proxy   # staged: stop early when clear

Staged testing (--ref, TRICKS.md "Staged testing"): during the first seed the
run is compared with the reference run of the same seed and folds.
  after fold 0        reject if its RMSE is >= --reject-fold (0.03) worse
  after the 1st seed  reject if the OOF RMSE is >= --reject (0.01) worse,
                      accept if it is >= --accept (0.01) better
Otherwise the remaining seeds run. The decision is written to
<out>/decision.txt, and a rerun respects it (--full ignores it). Without a
finished reference fold or seed no early decision is taken.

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

from src.config import load_config, same_config, save_config
from src.results import paired_rmse, scores


def decide(path: Path, text: str) -> None:
    if not path.exists():
        path.write_text(text + "\n")
    print(f"{path.parent}: {text}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--force", action="store_true", help="run into a folder whose saved config differs")
    ap.add_argument("--ref", type=Path, help="reference run for staged early decisions")
    ap.add_argument("--reject-fold", type=float, default=0.03)
    ap.add_argument("--reject", type=float, default=0.01)
    ap.add_argument("--accept", type=float, default=0.01)
    ap.add_argument("--full", action="store_true", help="run every seed even after an early decision")
    a = ap.parse_args()

    cfg = load_config(a.config)
    seeds = a.seeds or cfg["seeds"]
    folds = a.folds if a.folds is not None else list(range(cfg["split"]["n_folds"]))
    saved = a.out / "config.yaml"
    resolved = {**cfg, "seeds": cfg["seeds"]}
    resolved.pop("seed", None)
    if saved.exists() and not a.force:
        old = yaml.safe_load(saved.read_text())
        if not same_config(old, resolved):
            raise SystemExit(f"{saved} differs from {a.config}: another experiment lives there (--force to mix)")
    save_config(resolved, saved)
    if a.ref:
        (a.out / "ref.txt").write_text(f"{a.ref}\n")    # for scripts/promote.py

    decision = a.out / "decision.txt"
    if decision.exists() and not a.full:
        print(f"{a.out}: {decision.read_text().strip()} (decided earlier; --full to run every seed)")
        seeds = seeds[:1]
    for i, seed in enumerate(seeds):
        for k in folds:
            if list(a.out.glob(f"*_fold{k}_seed{seed}_val.csv")):
                print(f"seed {seed} fold {k} done, skipped", flush=True)
            else:
                cmd = [sys.executable, "-m", "src.train", "--fold", str(k), "--config", a.config,
                       "--out", str(a.out), "--seed", str(seed)]
                subprocess.run(cmd, check=True, cwd=ROOT)
            if a.ref and i == 0 and k == folds[0] and not a.full:
                r = paired_rmse(a.out, a.ref, seed, [k])
                if r and r[0] - r[1] >= a.reject_fold:
                    return decide(decision, f"rejected after fold {k} of seed {seed}: "
                                            f"{r[0]:.4f} vs {r[1]:.4f} ({a.ref}), {r[0] - r[1]:+.4f}")
        if a.ref and i == 0 and len(seeds) > 1 and not a.full:
            r = paired_rmse(a.out, a.ref, seed, folds)
            if r and r[0] - r[1] >= a.reject:
                return decide(decision, f"rejected after seed {seed}: OOF {r[0]:.4f} vs {r[1]:.4f} "
                                        f"({a.ref}), {r[0] - r[1]:+.4f}")
            if r and r[1] - r[0] >= a.accept:
                return decide(decision, f"accepted after seed {seed}: OOF {r[0]:.4f} vs {r[1]:.4f} "
                                        f"({a.ref}), {r[0] - r[1]:+.4f}")
            if r:
                print(f"{a.out}: seed {seed} {r[0] - r[1]:+.4f} vs {a.ref}: not clear, running every seed", flush=True)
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
