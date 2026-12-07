"""Re-predict a finished run's validation photographs with other prediction settings (T58, T60).

    python scripts/repredict.py models/tricks/proxy models/tricks/T60_rot180 --set "predict.tta=[mirror, rot180]"
    python scripts/repredict.py models/tricks/proxy models/tricks/T58_adapt \
        --set "predict.adapt={steps: 1, lr: 1.0e-4, views: [mirror], params: norm}"

Test-time tricks need no new training: every fold/seed checkpoint of the
source folder predicts the very photographs of its own *_val.csv again, with
the `--set` keys (yaml values) applied to its config, and the result is
written under the same file names in the new folder, so scripts/compare.py
compares the two directly. `data.views` may be set too (T82): the same weights
scored on other views of the same photographs. The new folder's config.yaml records the
settings; checkpoints are not copied.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.config import save_config  # noqa: E402
from src.data import cache_path, make_dataset  # noqa: E402
from src.evaluate import predict  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.results import VAL  # noqa: E402


def apply_set(cfg: dict, sets: list[str]) -> dict:
    for s in sets:
        key, _, val = s.partition("=")
        if not (key.startswith("predict.") or key == "data.views"):
            raise SystemExit(f"--set {key}: only predict.* keys and data.views (T82: other inputs, same weights) "
                             "change a prediction")
        cur = cfg
        parts = key.split(".")
        for k in parts[:-1]:
            cur = cur.setdefault(k, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", nargs="+", default=[], dest="sets")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    vals = sorted(f for f in a.src.glob("*_val.csv") if VAL.search(f.name))
    if not vals:
        raise SystemExit(f"{a.src}: no *_fold<k>_seed<s>_val.csv")
    for v in vals:
        dst = a.out / v.name
        if dst.exists():
            continue
        model, cfg = load_checkpoint(v.with_name(v.name.replace("_val.csv", ".pt")))
        cfg = apply_set(cfg, a.sets)
        rows = pd.read_csv(v)
        dl = DataLoader(make_dataset(cfg, [cache_path(cfg, "train", i) for i in rows["image_id"]]),
                        batch_size=a.batch_size, num_workers=cfg["train"]["num_workers"])
        pc = cfg.get("predict") or {}
        rows["pred"] = predict(model, dl, cfg["train"]["amp"], tta=pc.get("tta") or False, cfg=cfg)
        rows.to_csv(dst, index=False)
        ok = rows["eval_ok"] == 1
        print(f"{dst.name}: RMSE {((rows.loc[ok, 'pred'] - rows.loc[ok, 'usability']) ** 2).mean() ** 0.5:.4f}", flush=True)
    save_config(cfg, a.out / "config.yaml")
    (a.out / "ref.txt").write_text(f"{a.src}\n")       # compared with its source (scripts/promote.py)
    print(f"-> {a.out}; python scripts/compare.py {a.src} {a.out}")


if __name__ == "__main__":
    main()
