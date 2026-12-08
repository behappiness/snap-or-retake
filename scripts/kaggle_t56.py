"""T56 on Kaggle's two T4s (8 Dec, user): continued pretraining and its fine-tuning test, off our own GPUs.

Pushed as a script kernel (`kaggle kernels push --accelerator NvidiaTeslaT4`) with two private datasets
attached: snap-code (code.tar: src, scripts, configs, tests) and snap-data (data.tar: the label tables, the
cached photo and rect views, the page masks and the DINOv3 ConvNeXt-T weights; user, 8 Dec: a private
dataset, deleted after the competition). MODE is set at push time:

  smoke  30 pretraining steps, then one fine-tuning epoch of c41 from that backbone (GPU 0); one epoch of
         c32_fp16 (GPU 1). Checks the setup, memory and speed.
  full   GPU 0: p1 pretraining, then c41 folds 0-3; GPU 1: c32_fp16 folds 0-3; seed 42, as src.train runs them.
  pretrain  GPU 0: p1 (ConvNeXt-T, 10 epochs); GPU 1: p2 (ViT-B, 6 epochs); the backbones are fine-tuned on our
            GPUs (smoke, 8 Dec: a T4 epoch took 480-790 s against ~70 s on a 3090).

With one GPU (another accelerator) the two plans run one after the other.

Everything a run writes goes to /kaggle/working/out (models/ and logs/), so a timed-out session keeps the
finished folds.
"""
import glob
import os
import subprocess
import tarfile
from pathlib import Path

MODE = "smoke"
W, OUT = Path("/tmp/snap"), Path("/kaggle/working/out")
SEED = 42


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=W if W.exists() else None)


def setup() -> dict:
    sh("nvidia-smi; nproc; free -g; df -h /tmp /kaggle/working | tail -2; python --version")
    sh("pip install -q timm==1.0.31 2>&1 | tail -2")
    W.mkdir(parents=True, exist_ok=True)
    sh("find -L /kaggle/input -maxdepth 5 | head -40")
    # Kaggle may unpack an uploaded tar: take the tar if it is there, else the unpacked tree (found by a marker)
    for name, marker in (("code.tar", "src/pretrain.py"), ("data.tar", "data/raw/train.csv")):
        tars = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
        trees = [p[: -len(marker)] for p in glob.glob(f"/kaggle/input/**/{marker}", recursive=True)]
        if tars:
            with tarfile.open(tars[0]) as f:
                f.extractall(W, filter="data")
        elif len(trees) == 1 and name == "code.tar":
            sh(f"cp -r {trees[0]}/. {W}/")
        elif len(trees) == 1:       # the photographs read-only (training writes under models/)
            (W / "data").symlink_to(Path(trees[0]) / "data")
        else:
            raise SystemExit(f"{name}: no tar and {len(trees)} unpacked trees under /kaggle/input")
    for d in ("models", "logs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
        (W / d).symlink_to(OUT / d)
    # pretrained weights from the hub (public, internet on): the uploaded cache's symlinks do not survive a dataset
    env = dict(os.environ, PYTHONPATH=str(W), HF_HOME="/tmp/hf", WANDB_MODE="disabled")
    sh("python -c 'import torch, timm; print(torch.__version__, timm.__version__, torch.cuda.device_count())'")
    return env


def lane(gpu: int, cmds: list[str], env: dict, log: str) -> subprocess.Popen:
    """The commands one after another on one GPU (stop at the first failure), output to logs/<log>."""
    script = " && ".join(cmds)
    print(f"GPU {gpu}: {script}", flush=True)
    return subprocess.Popen(f"({script}) > logs/{log} 2>&1", shell=True, cwd=W,
                            env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)))


def folds(config: str, out: str) -> list[str]:
    return [f"python -m src.train --fold {k} --config {config} --seed {SEED} --out {out}" for k in range(4)]


def main() -> None:
    env = setup()
    if MODE == "smoke":
        (W / "configs/combo/smoke_c41.yaml").write_text("base: c41_cnx_ssl.yaml\ntrain: {epochs: 1}\n")
        (W / "configs/combo/smoke_c32.yaml").write_text("base: c32_fp16.yaml\ntrain: {epochs: 1}\n")
        pre = "python -m src.pretrain --config configs/pretrain/p1_cnx.yaml --out models/pretrain/p1_cnx --max-steps 30"
        one = "python -m src.train --fold 0 --config configs/combo/smoke_{}.yaml --seed {} --out models/smoke_{}"
        plans = [[pre, one.format("c41", SEED, "c41")], [one.format("c32", SEED, "c32")]]
    elif MODE == "full":
        plans = [["python -m src.pretrain --config configs/pretrain/p1_cnx.yaml --out models/pretrain/p1_cnx",
                  *folds("configs/combo/c41_cnx_ssl.yaml", "models/combo/c41_cnx_ssl")],
                 folds("configs/combo/c32_fp16.yaml", "models/combo/c32_fp16")]
    elif MODE == "pretrain":                   # T4s are CPU-bound (~9x a 3090): pretrain here, fine-tune at home
        plans = [["python -m src.pretrain --config configs/pretrain/p1_cnx.yaml --out models/pretrain/p1_cnx"],
                 ["python -m src.pretrain --config configs/pretrain/p2_vit.yaml --out models/pretrain/p2_vit"]]
    else:
        raise SystemExit(f"MODE must be smoke, full or pretrain, got {MODE!r}")
    import torch
    if torch.cuda.device_count() >= 2:                  # T4 x2: the two plans side by side
        jobs = [lane(k, cmds, env, f"gpu{k}.log") for k, cmds in enumerate(plans)]
        codes = [j.wait() for j in jobs]
    else:                                               # one GPU: one plan after the other
        codes = [lane(0, cmds, env, f"gpu{k}.log").wait() for k, cmds in enumerate(plans)]
    for log in ("gpu0.log", "gpu1.log"):
        sh(f"grep -v -i warn logs/{log} | tail -40")
    sh("nvidia-smi --query-gpu=memory.used --format=csv; ls -R models | head -60")
    if any(codes):
        raise SystemExit(f"lane exit codes {codes}")


if __name__ == "__main__":
    main()
