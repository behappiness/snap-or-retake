# ruff: noqa  (11 Dec: kept verbatim from logs/_ocr_train_features.py, the run that wrote data/work/features/ocr_train.csv)
# 10 Dec (user; OCR at training time allowed by the course lead, never on test photographs): what Tesseract "felt" on
# every TRAINING photograph, as auxiliary targets (train.aux ocr). The page as Lab 1 read it: rectified to A4 at 200 dpi
# from SAM v8's quad (v8b rules; data/work/rect_v8b_200dpi), illumination divided out, Tesseract 5 in the page's language
# (train.csv lang: hun / eng), read at 0 and 180 degrees (our pages have no orientation marker), the more confident kept.
# Per photograph: mean / 25th-percentile word confidence, share of words below 60, log words / characters / lines.
# Written row by row (data/work/features/ocr_train.csv), restartable.
import io, subprocess, sys, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
OUT = Path("data/work/features/ocr_train.csv")
lab = pd.read_csv("data/raw/train.csv").set_index("image_id")
def read(img, lang):
    ok, buf = cv2.imencode(".png", img)
    r = subprocess.run(["tesseract", "stdin", "stdout", "-l", lang, "tsv"], input=buf.tobytes(), capture_output=True,
                       env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    t = pd.read_csv(io.StringIO(r.stdout.decode("utf-8", "replace")), sep="\t", quoting=3, on_bad_lines="skip")
    w = t[(t.level == 5) & (t.conf >= 0)]
    w = w[w.text.astype(str).str.strip().str.len() > 0]
    return w
def one(i):
    page = cv2.imread(f"data/work/rect_v8b_200dpi/train_2339/{i}.jpg", cv2.IMREAD_GRAYSCALE)
    flat = cv2.divide(page, cv2.GaussianBlur(page, (0, 0), 40), scale=255)
    lang = {"hu": "hun", "en": "eng"}[lab.loc[i, "lang"]]
    best = None
    for rot in (0, 2):
        w = read(np.rot90(flat, rot).copy(), lang)
        c = w.conf.mean() if len(w) else 0.0
        if best is None or c > best[0]: best = (c, w, rot)
    c, w, rot = best
    conf = w.conf.to_numpy(float) if len(w) else np.zeros(1)
    lines = w.groupby(["block_num", "par_num", "line_num"]).ngroups if len(w) else 0
    return {"image_id": i, "ocr_conf_mean": float(conf.mean()), "ocr_conf_p25": float(np.percentile(conf, 25)),
            "ocr_lowconf": float((conf < 60).mean()), "ocr_words": float(np.log1p(len(w))),
            "ocr_chars": float(np.log1p(w.text.astype(str).str.len().sum() if len(w) else 0)), "ocr_lines": float(np.log1p(lines)),
            "rot": rot * 90}
if __name__ == "__main__":
    done = set(pd.read_csv(OUT).image_id) if OUT.exists() else set()
    todo = [i for i in lab.index if i not in done]
    print(len(todo), "to read", flush=True)
    first = not OUT.exists()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 14) as ex, open(OUT, "a") as f:
        for n, row in enumerate(ex.map(one, todo, chunksize=4), 1):
            if first: f.write(",".join(row) + "\n"); first = False
            f.write(",".join(str(v) for v in row.values()) + "\n"); f.flush()
            if n % 100 == 0: print(n, "done", flush=True)
    d = pd.read_csv(OUT).set_index("image_id").join(lab.usability)
    print(d.drop(columns="rot").corr()["usability"].round(3).to_string()); print("orientation kept:", d.rot.value_counts().to_dict())
