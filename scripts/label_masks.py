"""Hand checks of the SAM page masks in Label Studio, training photographs only.

    python scripts/label_masks.py prepare      # images + tasks for Label Studio (data/work/labelstudio)
    python scripts/label_masks.py read         # the export -> data/work/labelstudio/marks.csv
    python scripts/label_masks.py refresh --masks data/work/mask_sam_v2   # unmarked tasks: the new masks
    python -m scripts.label_masks apply --masks data/work/mask_sam_v3 --out data/work/mask_final

Test photographs are never shown: hand-marking them would be hand-labelling
test images (README, section 3). The marks tune scripts/page_mask_sam.py's
settings and measure them; a model never reads them.

prepare: each training photograph at 1024 px with its mask outline (red:
confident, yellow: uncertain), the background left as it is. The first 200
tasks are a stratified sample that answers three questions: are the masks
that fail only the edge-support check good (80), how bad are the other
uncertain ones (60), how many confident masks are wrong (60). The rest of
the training photographs follow, in random order.

read: one row per marked photograph: verdict (good / bad / no page),
problems, the page's corners if drawn (fractions of width and height), and
the mask round it was marked on.

refresh: after a new round of masks, every task that has no annotation yet
gets the new outline and info (and `confident`, to filter on in the Data
Manager); marked tasks keep the image they were marked on. Needs the Label
Studio API (credentials.txt) and the old images backed up first.

apply: a full mask folder (the layout of scripts/page_mask_sam.py) for the
caches: every marked training photograph gets its true page (the mask
marked good, or the polygon drawn on a bad one), confident; every other
photograph keeps the SAM round's mask. Test photographs are copied as they
are: their masks are SAM's alone.
"""
from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path("data/work/labelstudio")
MASKS = Path("data/work/mask_sam")


def fails(d: pd.DataFrame) -> pd.DataFrame:
    """Which trust checks of page_mask_sam.py (default settings) each mask fails."""
    return pd.DataFrame({"corners": d.corners != 4, "support": d.support < 0.6, "frame": d.frame > 0.25,
                         "aspect": ~d.aspect.between(1.1, 1.9), "paper": d.paper < 0.6, "text": d.text < 0.5})


def draw(i: str, masks: Path, confident: bool) -> None:
    """The training photograph at 1024 px with its mask outlined (red: confident, yellow: uncertain)."""
    im = cv2.imread(f"data/raw/train/{i}.jpg")
    s = 1024 / max(im.shape[:2])
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = cv2.imread(str(masks / "train_512" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(im, cnts, -1, (0, 0, 255) if confident else (0, 220, 255), 2)
    cv2.imwrite(str(ROOT / "files" / "images" / f"{i}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])


def info(i: str, d: pd.DataFrame, f: pd.DataFrame) -> str:
    failed = ", ".join(c for c in f.columns if f.at[i, c]) or "none"
    ranker = f" | ranker p {d.at[i, 'p']:.2f}" if "p" in d and d.at[i, "p"] == d.at[i, "p"] else ""
    return (f"{i} | {'confident' if d.at[i, 'confident'] else 'uncertain'} (checks fail: {failed}){ranker} "
            f"| page share {d.at[i, 'share']:.2f}")


def prepare() -> None:
    d = pd.read_csv(MASKS / "train_512.csv").set_index("image_id")
    f = fails(d)
    only_support = (~d.confident) & f["support"] & (f.sum(axis=1) == 1)
    groups = {"uncertain: edge support only": d.index[only_support],
              "uncertain: other checks": d.index[~d.confident & ~only_support],
              "confident": d.index[d.confident]}
    rng = np.random.default_rng(0)
    first = []
    for (name, ids), n in zip(groups.items(), (80, 60, 60), strict=True):
        first += [(i, name) for i in rng.choice(ids, size=min(n, len(ids)), replace=False)]
    rng.shuffle(first)
    seen = {i for i, _ in first}
    rest = [(i, "rest") for i in rng.permutation(d.index) if i not in seen]
    out = ROOT / "files" / "images"
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for i, group in first + rest:
        if not (out / f"{i}.jpg").exists():
            draw(i, MASKS, bool(d.at[i, "confident"]))
        tasks.append({"data": {"image": f"/data/local-files/?d=images/{i}.jpg", "image_id": i, "group": group,
                               "info": info(i, d, f)}})
    (ROOT / "tasks.json").write_text(json.dumps(tasks))
    print(f"{len(tasks)} tasks ({len(first)} in the sample first) -> {ROOT / 'tasks.json'}")


def read() -> None:
    rows = []
    for t in json.loads((ROOT / "export.json").read_text()):
        for ann in t.get("annotations", []):
            if ann.get("was_cancelled"):
                continue
            # masks: the round whose outline the photograph was marked on (a "good" verdict
            # makes that mask the truth); tasks from before `refresh` showed the first round
            r = {"image_id": t["data"]["image_id"], "group": t["data"]["group"], "verdict": None, "problems": "",
                 "corners": None, "masks": t["data"].get("masks", "mask_sam_v1"), "created": ann["created_at"]}
            for res in ann["result"]:
                v = res["value"]
                if res["from_name"] == "verdict":
                    r["verdict"] = v["choices"][0]
                elif res["from_name"] == "problem":
                    r["problems"] = ";".join(v["choices"])
                elif res["from_name"] == "page":
                    r["corners"] = json.dumps([[x / 100, y / 100] for x, y in v["points"]])
            rows.append(r)
    m = pd.DataFrame(rows)
    m.to_csv(ROOT / "marks.csv", index=False)
    print(f"{len(m)} marked photographs -> {ROOT / 'marks.csv'}")
    if len(m):
        print(pd.crosstab(m["group"], m["verdict"], margins=True).to_string())


def apply(masks: Path, out: Path) -> None:
    from scripts.page_mask_sam import truth_masks
    if out.exists():
        raise SystemExit(f"{out} exists: write a new folder, never over a mask round")
    for f in ("test_512", "test_512_raw"):
        shutil.copytree(masks / f, out / f)
    shutil.copy(masks / "test_512.csv", out / "test_512.csv")
    shutil.copytree(masks / "train_512_raw", out / "train_512_raw")
    d = pd.read_csv(masks / "train_512.csv").set_index("image_id")
    truth = truth_masks(ROOT / "marks.csv", 512)
    marks = pd.read_csv(ROOT / "marks.csv").set_index("image_id")
    (out / "train_512").mkdir()
    for i in d.index:
        m = cv2.imread(str(masks / "train_512" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        if i in truth:
            if truth[i].shape != m.shape:
                raise SystemExit(f"{i}: true page {truth[i].shape} vs mask {m.shape}")
            m = truth[i].astype(np.uint8) * 255
        cv2.imwrite(str(out / "train_512" / f"{i}.png"), m)
    d["hand"] = marks["verdict"].reindex(d.index).where(d.index.isin(list(truth)))
    d.loc[d["hand"].notna(), "confident"] = True
    d.to_csv(out / "train_512.csv")
    print(f"{out}: {len(truth)} of {len(d)} training masks from the hand marks "
          f"({d['hand'].value_counts().to_dict()}), the rest and every test mask from {masks}")


def api(path: str, body: dict | None = None):
    token = next(ln.split()[-1] for ln in (ROOT / "credentials.txt").read_text().splitlines() if "token" in ln.lower())
    req = urllib.request.Request(f"http://127.0.0.1:8080{path}", method="PATCH" if body else "GET",
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Token {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def refresh(masks: Path) -> None:
    d = pd.read_csv(masks / "train_512.csv").set_index("image_id")
    f = fails(d)
    tasks, page = [], 1
    while True:
        got = api(f"/api/tasks/?project=1&page={page}&page_size=500")
        batch = got["tasks"] if isinstance(got, dict) else got
        tasks += batch
        if len(batch) < 500:
            break
        page += 1
    todo = [t for t in tasks if not t.get("total_annotations")]
    for t in todo:
        i = t["data"]["image_id"]
        draw(i, masks, bool(d.at[i, "confident"]))
        api(f"/api/tasks/{t['id']}/", {"data": {**t["data"], "info": info(i, d, f), "confident": bool(d.at[i, "confident"]),
                                               "masks": masks.name}})
    print(f"{len(todo)} of {len(tasks)} tasks refreshed from {masks} ({len(tasks) - len(todo)} marked, left as they were); "
          f"uncertain among them: {int((~d.loc[[t['data']['image_id'] for t in todo], 'confident']).sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["prepare", "read", "refresh", "apply"])
    ap.add_argument("--masks", type=Path, default=MASKS, help="refresh, apply: the SAM round's masks")
    ap.add_argument("--out", type=Path, help="apply: the new mask folder")
    a = ap.parse_args()
    {"prepare": prepare, "read": read, "refresh": lambda: refresh(a.masks),
     "apply": lambda: apply(a.masks, a.out)}[a.step]()
