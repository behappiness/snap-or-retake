"""Decode and letterbox every cached photograph once, into one memory-mapped array per size.

    python scripts/build_tables.py --sizes 768 512 64 [--splits train test]

Writes <work>/<split>_<cache_size>_lb<size>.npy (uint8, N x size x size) and
its _ids.npy next to the resize cache. src/data.letterbox then returns rows
of it instead of decoding the JPEG again: the same pixels (it is built with
the same function), a fraction of the CPU. Regenerable; data/work is not in git.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.config import load_config
from src.data import _letterbox, cache_path, test_table, train_table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[768])
    ap.add_argument("--splits", nargs="+", default=["train"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cfg = load_config()
    for split in a.splits:
        ids = (train_table(cfg) if split == "train" else test_table(cfg))["image_id"].to_numpy()
        folder = cache_path(cfg, split, ids[0]).parent
        for size in a.sizes:
            out = folder.parent / f"{folder.name}_lb{size}.npy"
            arr = np.lib.format.open_memmap(out.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8,
                                            shape=(len(ids), size, size))
            def one(n, arr=arr, split=split, ids=ids, size=size):   # bound now: called in this iteration
                arr[n] = _letterbox(cache_path(cfg, split, ids[n]), size)
            with ThreadPoolExecutor(a.workers) as ex:
                list(ex.map(one, range(len(ids))))
            arr.flush()
            del arr
            out.with_suffix(".tmp.npy").rename(out)
            np.save(folder.parent / f"{folder.name}_lb{size}_ids.npy", ids.astype(str))
            print(f"{split} {size}: {len(ids)} photographs -> {out}", flush=True)


if __name__ == "__main__":
    main()
