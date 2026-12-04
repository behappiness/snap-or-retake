"""The screen's verdicts, and queue lines that confirm its survivors on ConvNeXt (TRICKS.md, funnel step 2).

    python scripts/promote.py [--screen models/tricks_small] [--max-loss 0.005]
    python scripts/promote.py --screen models/tricks --table-only --out logs/confirm_summary.md

For every screened trick (a folder with ref.txt): its difference from its
reference on the seeds both have (single score; 1 seed if it was decided
early) and its early decision. A trick is promoted unless it was rejected or
lost by at least --max-loss: the screen only drops clear losers, since a
weak model's verdict may not transfer (rule fixed before the results).
Prints `heavy` queue lines for the ConvNeXt version, best screen result
first, then the tricks that only apply to pretrained backbones; writes the
table to --out. Tricks already decided on ConvNeXt are skipped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.results import load_oof, seed_matrix  # noqa: E402

PRETRAINED_ONLY = ["T36_dinov3_convnext", "T36_cradio_b", "T40_layers", "T41_last2", "T41_lora"]
STAGED = "--reject-fold 0.015 --reject 0.005 --accept 0.005"   # ConvNeXt: seed sd 0.0008 (TRICKS.md)


def delta(a: Path, b: Path) -> tuple[float, int] | None:
    """Single-score difference a - b on the seeds both finished, and how many seeds that is."""
    try:
        ya, Pa = seed_matrix(load_oof(a))
        _, Pb = seed_matrix(load_oof(b))
    except SystemExit:
        return None
    seeds = [s for s in Pa.columns if s in Pb.columns]
    ids = Pa.index.intersection(Pb.index)
    if not seeds:
        return None
    y = ya.loc[ids].to_numpy()[:, None]
    r = lambda P: float(np.sqrt(((P.loc[ids, seeds].to_numpy() - y) ** 2).mean()))  # noqa: E731
    return r(Pa) - r(Pb), len(seeds)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--screen", type=Path, default=Path("models/tricks_small"))
    ap.add_argument("--max-loss", type=float, default=0.005)
    ap.add_argument("--out", type=Path, default=Path("logs/screen_summary.md"))
    ap.add_argument("--table-only", action="store_true", help="the table, no queue lines")
    ap.add_argument("--only", nargs="*", help="queue lines for these tricks only (the rest are queued already)")
    a = ap.parse_args()
    rows = []
    for f in sorted(a.screen.iterdir()):
        if not (f / "ref.txt").exists():
            continue
        ref = Path((f / "ref.txt").read_text().strip())
        d = delta(f, ref)
        dec = (f / "decision.txt").read_text().split(":")[0] if (f / "decision.txt").exists() else ""
        keep = d is not None and not dec.startswith("rejected") and d[0] < a.max_loss
        rows.append((f.name, ref.name, d, dec, keep))
    lines = ["| trick | vs | Δ single | seeds | early decision | promoted |", "|---|---|---|---|---|---|"]
    for name, ref, d, dec, keep in sorted(rows, key=lambda r: r[2][0] if r[2] else 9):
        lines.append(f"| {name} | {ref} | {d[0]:+.4f} | {d[1]} | {dec} | {'yes' if keep else 'no'} |" if d
                     else f"| {name} | {ref} | – | 0 | {dec} | no (no result) |")
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), file=sys.stderr)
    if a.table_only:
        return
    big_ref = {"proxy_small": "proxy"}
    todo = [n for n, _, d, _, keep in sorted(rows, key=lambda r: r[2][0] if r[2] else 9) if keep]
    todo += [n for n in PRETRAINED_ONLY if Path(f"configs/tricks/{n}.yaml").exists()]
    refs = {n: big_ref.get(r, r) for n, r, *_ in rows}
    for n in todo:
        if a.only is not None and n not in a.only:
            continue
        if Path(f"models/tricks/{n}/decision.txt").exists() or not Path(f"configs/tricks/{n}.yaml").exists():
            continue
        print(f"heavy configs/tricks/{n}.yaml models/tricks/{n} --ref models/tricks/{refs.get(n, 'proxy')} {STAGED}")


if __name__ == "__main__":
    main()
