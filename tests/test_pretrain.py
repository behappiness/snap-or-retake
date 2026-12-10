"""T56: masked feature prediction (src/pretrain.py), model.init_backbone and train.amp fp16.

    python -m pytest tests/test_pretrain.py -q
"""
from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from src.config import autocast
from src.model import TimmRegressor, load_backbone
from src.pretrain import block_mask, ema_update, mask_cells, masked_dense, masked_loss


def tiny(name="convnext_atto", **kw):
    return TimmRegressor(name, pretrained=False, in_chans=1, **kw)


def test_masking_greys_whole_cells_and_nothing_else():
    torch.manual_seed(0)
    x, fill = torch.rand(4, 1, 64, 96), torch.tensor(0.5).view(1, 1, 1, 1)
    xm, m = mask_cells(x, (2, 3), 0.5, fill)
    assert m.shape == (4, 2, 3) and 0 < m.float().mean() < 1
    for b in range(4):
        for i in range(2):
            for j in range(3):
                cell = (b, 0, slice(32 * i, 32 * i + 32), slice(32 * j, 32 * j + 32))
                want = torch.full_like(x[cell], 0.5) if m[b, i, j] else x[cell]
                assert torch.equal(xm[cell], want)


def test_block_masks_cover_the_ratio_with_whole_squares():
    torch.manual_seed(0)
    m = block_mask(6, (24, 34), 0.6, 4, "cpu")
    frac = m.float().mean(dim=(1, 2))
    assert m.shape == (6, 24, 34) and (frac >= 0.6).all() and (frac < 0.6 + 16 / (24 * 34) + 1e-9).all()
    for b in range(6):                            # every masked cell lies in a fully masked 4 x 4 square
        cov = torch.zeros(24, 34, dtype=torch.bool)
        for i in range(21):
            for j in range(31):
                if m[b, i:i + 4, j:j + 4].all():
                    cov[i:i + 4, j:j + 4] = True
        assert torch.equal(cov, m[b])


def test_block_one_is_the_old_cell_masking():
    x, fill = torch.rand(3, 1, 64, 96), torch.tensor(0.5).view(1, 1, 1, 1)
    torch.manual_seed(1)
    a = mask_cells(x, (2, 3), 0.5, fill)
    torch.manual_seed(1)
    b = mask_cells(x, (2, 3), 0.5, fill, block=1)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_masked_dense_empties_masked_cells_and_cleans_up():
    torch.manual_seed(0)
    bb = tiny().backbones[0].eval()
    x = torch.rand(2, 1, 128, 96)
    with torch.no_grad():
        plain = bb.forward_features(x)
        with masked_dense(bb, torch.ones(2, 4, 3, dtype=torch.bool)):      # all visible: nothing changes
            same = bb.forward_features(x)
        assert torch.allclose(plain, same)
        vis = torch.ones(2, 4, 3, dtype=torch.bool)
        vis[:, :2] = False                                                  # the top half masked
        seen = {}
        h = bb.stem.register_forward_hook(lambda m, i, o: seen.setdefault("stem", o))   # sees the stem before the mask
        with masked_dense(bb, vis):
            out = bb.stages[0].blocks[0](bb.stem(x))
        h.remove()
        assert seen["stem"][:, :, :16].abs().sum() > 0 and out[:, :, :16].abs().sum() == 0   # 128 / 4 = 32 rows, half masked
        assert torch.allclose(bb.forward_features(x), plain)               # hooks removed afterwards


def test_masked_dense_refuses_a_vit():
    vit = tiny("vit_tiny_patch16_224", timm_kwargs={"dynamic_img_size": True}).backbones[0]
    with pytest.raises(ValueError), masked_dense(vit, torch.ones(1, 2, 2, dtype=torch.bool)):
        pass


@pytest.mark.parametrize("name, kw", [("convnext_atto", {}),
                                      ("vit_tiny_patch16_224", {"timm_kwargs": {"dynamic_img_size": True}})])
def test_the_loss_trains_the_student_and_not_the_teacher(name, kw):
    torch.manual_seed(0)
    student = tiny(name, **kw)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    c = student.backbones[0].num_features
    predictor = nn.Conv2d(c, c, 1)
    loss = masked_loss(student, teacher, predictor, torch.rand(2, 1, 96, 128), 0.5)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.backbones[0].parameters())
    assert predictor.weight.grad is not None
    assert all(p.grad is None for p in teacher.parameters())


def test_sparse_loss_backpropagates_under_gradient_checkpointing():
    # 10 Dec: checkpointing reruns the forward during backward; the mask must still be on then (CheckpointError otherwise)
    torch.manual_seed(0)
    student = tiny()
    student.backbones[0].set_grad_checkpointing(True)
    student.train()
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    c = student.backbones[0].num_features
    predictor = nn.Conv2d(c, c, 1)
    x = torch.rand(2, 1, 96, 128, requires_grad=False)
    got = []
    loss = masked_loss(student, teacher, predictor, x, 0.6, 1, True, backward=lambda lv: (got.append(1), lv.backward()))
    assert got and torch.isfinite(loss) and not loss.requires_grad
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.backbones[0].parameters())
    assert all(p.grad is None for p in teacher.parameters())


def test_the_teacher_follows_the_student_by_the_momentum():
    s, t = nn.Linear(3, 3), nn.Linear(3, 3)
    before = t.weight.detach().clone()
    ema_update(t, s, 0.9)
    assert torch.allclose(t.weight, 0.9 * before + 0.1 * s.weight)
    ema_update(t, s, 1.0)                              # a frozen teacher stays put
    assert torch.allclose(t.weight, 0.9 * before + 0.1 * s.weight)


def test_init_backbone_loads_every_backbone_and_refuses_another_architecture(tmp_path):
    torch.manual_seed(0)
    src = tiny()
    torch.save(src.backbones[0].state_dict(), tmp_path / "backbone.pt")
    torch.manual_seed(1)
    dst = tiny(n_views=2, streams="separate")
    load_backbone(dst, tmp_path / "backbone.pt")
    for bb in dst.backbones:
        for a, b in zip(bb.state_dict().values(), src.backbones[0].state_dict().values(), strict=True):
            assert torch.equal(a, b)
    with pytest.raises(RuntimeError):
        load_backbone(tiny("convnext_femto"), tmp_path / "backbone.pt")


def test_a_disabled_scaler_steps_exactly_like_the_optimiser():
    """train.amp true / false keep the old updates: the scaler then passes the loss and the step through."""
    torch.manual_seed(0)
    a = nn.Linear(4, 1)
    b = copy.deepcopy(a)
    x, y = torch.rand(8, 4), torch.rand(8, 1)
    oa, ob = torch.optim.AdamW(a.parameters(), lr=0.1), torch.optim.AdamW(b.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    for _ in range(3):
        oa.zero_grad()
        ((a(x) - y) ** 2).mean().backward()
        oa.step()
        ob.zero_grad()
        scaler.scale(((b(x) - y) ** 2).mean()).backward()
        scaler.unscale_(ob)
        scaler.step(ob)
        scaler.update()
    assert torch.equal(a.weight, b.weight) and torch.equal(a.bias, b.bias)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fp16_autocast_is_float16_and_true_keeps_bfloat16():
    dev = torch.device("cuda")
    x = torch.rand(4, 4, device=dev)
    with autocast(dev, "fp16"):
        assert (x @ x).dtype == torch.float16
    with autocast(dev, True):
        want = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        assert (x @ x).dtype == want
