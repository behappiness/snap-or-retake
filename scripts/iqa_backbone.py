"""The ResNet-50 encoder of an image-quality model as a timm `resnet50` backbone for model.init_backbone (8 Dec).

    python scripts/iqa_backbone.py data/work/iqa/ARNIQA.pth data/work/iqa/arniqa_resnet50.pt
    python scripts/iqa_backbone.py data/work/iqa/CONTRIQUE_checkpoint25.tar data/work/iqa/contrique_resnet50.pt

ARNIQA (Agnolucci et al. 2024, the pyiqa mirror chaofengc/IQA-PyTorch-Weights) and CONTRIQUE (Madhusudana et al.
2022, the authors' release) both store a torchvision ResNet-50 as an nn.Sequential of its children under `model.` or
`encoder.` (0 conv1, 1 bn1, 4-7 layer1-4), next to a projector that is dropped. Both learned quality-aware features by
contrastive learning on distorted images (user, 8 Dec: allowed). Our input is grey: the first convolution's three
input channels are summed, as timm does for in_chans=1, so a grey image repeated three times gives the same response.
The result must load strictly into timm's resnet50 (num_classes 0, no pooling, one input channel), or this fails.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import timm
import torch

CHILDREN = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}


def convert(sd: dict) -> dict:
    prefix = next(p for p in ("model.", "encoder.") if any(k.startswith(p) for k in sd))
    out = {}
    for k, v in sd.items():
        if not k.startswith(prefix):
            continue                                   # the projector: not part of the encoder
        child, _, rest = k[len(prefix):].partition(".")
        out[f"{CHILDREN[child]}.{rest}"] = v
    out["conv1.weight"] = out["conv1.weight"].sum(1, keepdim=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    sd = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = convert(sd.get("state_dict", sd))
    bb = timm.create_model("resnet50", pretrained=False, num_classes=0, global_pool="", in_chans=1)
    bb.load_state_dict(sd)                             # strict: every key of the backbone, nothing else
    torch.save(bb.state_dict(), a.out)
    print(f"{a.checkpoint} -> {a.out}: {len(sd)} tensors, conv1 {tuple(sd['conv1.weight'].shape)}")


if __name__ == "__main__":
    main()
