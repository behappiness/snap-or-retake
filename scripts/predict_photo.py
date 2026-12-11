"""Photograph in, number out: the whole prediction pipeline of a final pick for one or more photographs.

    python scripts/predict_photo.py photo.jpg [more.jpg ...] [--pick pick1|pick2] [--out predictions.csv]

Runs, in a temporary workspace that holds only the given photographs, exactly the steps that made the submissions:
1. the page mask: SAM 2.1 large + a 16x16 point grid, the candidate chosen by the learned ranker
   (scripts/page_mask_sam.py, as logs/build_v8.sh; a generic segmenter, no text or layout detector);
2. the rectified page: the mask's quad warped to a 1448 px A4 view, v8b rules (scripts/rectify.py);
3. the reference view: the photograph with its long side at 1024 px (src.data.resize_photo);
4. every checkpoint of the pick's members, each with its own test-time flips (src.evaluate.predict), seeds averaged;
5. the pick's blend and correction, fitted on the members' out-of-fold rows (src.blend, the pick's yaml).
Each photograph is predicted on its own: one image in, one prediction out; no OCR anywhere.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
PICKS = {"pick1": "configs/blends/final_pick1_ocr.yaml",       # c100 + c98, public 0.10042
         "pick2": "configs/blends/final_iter2_vitstudent.yaml"}  # c103 alone, public 0.09978


def run(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--pick", choices=sorted(PICKS), default="pick1")
    ap.add_argument("--out", type=Path, help="also write image_id,usability here")
    ap.add_argument("--keep", type=Path, help="keep the workspace (masks, views) in this new folder")
    a = ap.parse_args()
    for p in a.photos:
        if not p.is_file():
            raise SystemExit(f"{p}: no such photograph")
    ids = [f"ph_{p.stem}" if not p.stem.startswith("ph_") else p.stem for p in a.photos]
    if len(set(ids)) != len(ids):
        raise SystemExit("two photographs share a file name")
    out = a.out.resolve() if a.out else None

    ws = Path(a.keep).resolve() if a.keep else Path(tempfile.mkdtemp(prefix="snap_"))
    if a.keep and ws.exists():
        raise SystemExit(f"{ws} exists: --keep needs a new folder")
    raw = ws / "data/raw/test"
    raw.mkdir(parents=True)
    for p, i in zip(a.photos, ids, strict=True):
        if p.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copyfile(p, raw / f"{i}.jpg")             # the bytes as taken: no re-encoding
        else:
            img = cv2.imread(str(p))
            if img is None:
                raise SystemExit(f"{p}: not an image OpenCV can read")
            cv2.imwrite(str(raw / f"{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    pd.DataFrame({"image_id": ids, "usability": 0.0}).to_csv(ws / "data/raw/sample_submission.csv", index=False)
    for d in ("src", "scripts", "configs", "models"):      # code, configs and checkpoints of this repository
        (ws / d).symlink_to(REPO / d)
    work = ws / "data/work"

    py = sys.executable
    run([py, "-m", "scripts.page_mask_sam", "--model", "facebook/sam2.1-hiera-large", "--grid", "16",
         "--ranker", str(REPO / "data/work/sam_ranker_s21g3.pkl"), "--no-vis", "--splits", "test",
         "--out", "data/work/mask_sam_v8"], ws)
    run([py, "scripts/rectify.py", "--corners", "sam", "--masks", "data/work/mask_sam_v8", "--use-uncertain",
         "--frame-touches", "5", "--splits", "test", "--out", "data/work/rect_v8b", "--workers", "1"], ws)

    os.chdir(ws)                                             # the checkpoints' configs name data/work/... relatively
    sys.path.insert(0, str(REPO))
    from torch.utils.data import DataLoader

    from src.blend import Blend
    from src.data import cache_path, make_dataset, resize_photo
    from src.evaluate import predict, tta_of
    from src.model import load_checkpoint

    blend_cfg = yaml.safe_load((REPO / PICKS[a.pick]).read_text())
    member_preds = {}
    for group, csv in blend_cfg["test_from"].items():
        folder = REPO / "models/combo" / Path(csv).stem      # data/work/allpreds/<x>.csv was predicted from models/combo/<x>
        cks = sorted(folder.glob("*_foldall_seed*.pt"))
        if not cks:
            raise SystemExit(f"{folder}: no checkpoints (see the README for the download)")
        preds = []
        for ck in cks:
            model, cfg = load_checkpoint(ck)
            for i in ids:                                    # the reference view at this checkpoint's cache size
                dst = cache_path(cfg, "test", i)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    resize_photo(raw / f"{i}.jpg", dst, cfg["data"]["cache_size"])
            dl = DataLoader(make_dataset(cfg, [cache_path(cfg, "test", i) for i in ids]), batch_size=8, num_workers=2)
            preds.append(predict(model, dl, cfg["train"]["amp"], tta=tta_of(cfg), cfg=cfg))
            print(f"{group}: {ck.name} done", flush=True)
        member_preds[group] = work / "allpreds" / f"{folder.name}.csv"
        member_preds[group].parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"image_id": ids, "usability": np.clip(np.mean(preds, axis=0), 0, 1)}).to_csv(
            member_preds[group], index=False)

    blend_cfg["test_from"] = {g: str(p) for g, p in member_preds.items()}
    tmp_yaml = ws / "pick.yaml"
    tmp_yaml.write_text(yaml.safe_dump(blend_cfg))
    os.chdir(REPO)                                           # the members' out-of-fold rows live here
    p = Blend.from_yaml(tmp_yaml).test().reindex(ids).round(5)
    res = pd.DataFrame({"image_id": ids, "photo": [str(x) for x in a.photos], "usability": p.to_numpy()})
    print(res.to_string(index=False))
    if out:
        res[["image_id", "usability"]].to_csv(out, index=False)
    if not a.keep:
        shutil.rmtree(ws)


if __name__ == "__main__":
    main()
