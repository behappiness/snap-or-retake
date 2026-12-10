"""Invariants of the trick switches (TRICKS.md): each one off must leave the network as before.

    python -m pytest tests/test_tricks.py -q
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.blend import Blend, Calibrator, combine, weights_for
from src.config import load_config, validate
from src.evaluate import tta_views
from src.finetune import LoRALinear, apply_finetune
from src.heads import Decoder, Pool
from src.loss import TargetTransform
from src.model import expand_input, legacy_keys


def test_every_config_loads():
    for f in sorted(Path("configs").rglob("*.yaml")):
        if f.parent.name == "blends":
            continue
        cfg = load_config(f)
        assert cfg["seeds"], f


def test_unknown_key_is_rejected():
    defaults = load_config("configs/proxy.yaml")
    with pytest.raises((ValueError, SystemExit)):
        validate({"train": {"epochz": 3}}, defaults)


@pytest.mark.parametrize("kind", ["none", "sqrt", "log"])
def test_target_transform_inverts(kind):
    t = TargetTransform(kind, 20.0)
    u = torch.linspace(0, 1, 101)
    assert torch.allclose(t.inverse(t(u)), u, atol=1e-5)
    assert t(torch.tensor(0.0)) == pytest.approx(0.0, abs=1e-6) and t(torch.tensor(1.0)) == pytest.approx(1.0, abs=1e-6)


def test_bins_decoder_starts_at_prior():
    d = Decoder({"kind": "bins", "n_bins": 10}, {})
    head = nn.Linear(4, d.n_out)
    d.init_head(head, 0.7)
    out = head(torch.zeros(1, 4))
    assert float(d.decode(out)) == pytest.approx(0.7, abs=0.05)


@pytest.mark.parametrize("kind", ["sigmoid", "bins"])
def test_decode_is_float32_under_autocast(kind):
    d = Decoder({"kind": kind, "n_bins": 10}, {})
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = d.decode(torch.randn(4, d.n_out).to(torch.bfloat16).squeeze(-1))
    assert out.dtype == torch.float32


def test_sigmoid_decoder_starts_at_prior_through_transform():
    d = Decoder({"kind": "sigmoid"}, {"transform": "sqrt"})
    head = nn.Linear(4, 1)
    d.init_head(head, 0.8)
    assert float(d.decode(head(torch.zeros(1, 4)).squeeze(1))) == pytest.approx(0.8, abs=1e-3)


def test_attention_pool_starts_as_average():
    p = Pool("attn", 8)
    f = torch.randn(2, 8, 5, 7)
    assert torch.allclose(p(f, None, nn.Identity()), f.mean((2, 3)), atol=1e-5)


def test_pool_tokens_patch_skips_the_prefix_tokens():
    """c80: with pool_tokens patch the CLS and register tokens no longer reach the avg/max; all is the legacy pooling."""
    bb = nn.Identity(); bb.num_prefix_tokens = 5
    f = torch.randn(2, 5 + 12, 8)
    f[:, :5] += 100.0                                     # prefix tokens that would own every maximum
    patch = Pool("avgmax", 8, tokens="patch")(f, None, bb)
    assert torch.allclose(patch, torch.cat([f[:, 5:].mean(1), f[:, 5:].amax(1)], 1))
    legacy = Pool("avgmax", 8)(f, None, bb)
    assert torch.allclose(legacy, torch.cat([f.mean(1), f.amax(1)], 1))
    with pytest.raises(ValueError):
        Pool("avgmax", 8, tokens="cls")


def test_expand_input_keeps_the_function():
    conv = nn.Sequential(nn.Conv2d(1, 4, 3))
    x = torch.randn(1, 1, 9, 9)
    before = conv(x)
    expand_input(conv, 2)
    after = conv(torch.cat([x, torch.randn(1, 2, 9, 9)], 1))
    assert torch.allclose(before, after, atol=1e-6)


def test_legacy_keys():
    sd = {"backbone.stem.weight": 1, "gem.p": 2, "head.weight": 3}
    out = legacy_keys(sd)
    assert out == {"backbones.0.stem.weight": 1, "pools.0.gem.p": 2, "head.weight": 3}


def test_lora_starts_as_identity_and_freezes_the_base():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(6, 6), nn.LayerNorm(6))
    m.qkv = nn.Linear(6, 6)
    x = torch.randn(3, 6)
    before = m.qkv(x)
    apply_finetune(m, {"mode": "lora", "rank": 2, "alpha": 4})
    assert isinstance(m.qkv, LoRALinear)
    assert torch.allclose(m.qkv(x), before, atol=1e-6)
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert "qkv.lora_a" in trainable and "qkv.base.weight" not in trainable and "1.weight" in trainable


def test_tta_views_shapes():
    x = torch.rand(2, 1, 32, 24)
    v = tta_views(x, ["mirror", "rot180", "shift", "scale"], shift=4, scales=(0.9, 1.1))
    assert len(v) == 1 + 1 + 1 + 2 + 2
    assert all(t.shape == x.shape for t in v)
    with pytest.raises(ValueError):
        tta_views(x, ["spin"])


def test_tta_flips_are_the_four_flips_of_the_image():
    x = torch.rand(1, 1, 4, 3)
    _, h, v, r = tta_views(x, ["mirror", "vflip", "rot180"])
    assert torch.equal(h, x.flip(-1)) and torch.equal(v, x.flip(-2)) and torch.equal(r, x.flip(-1).flip(-2))


def test_blend_rank_is_per_photograph():
    rng = np.random.default_rng(0)
    ref = rng.random((200, 2))
    w = np.array([0.5, 0.5])
    a = combine("rank", ref[:5], w, ref)
    b = combine("rank", np.vstack([ref[:5], rng.random((50, 2))]), w, ref)[:5]
    assert np.allclose(a, b)                     # other rows do not change a photograph's prediction


def test_blend_weights_sum_to_one():
    rng = np.random.default_rng(1)
    X, y = rng.random((100, 3)), rng.random(100)
    for m in ("mean", "nnls", "caruana"):
        assert weights_for(m, X, y, ["a", "b", "c"], {}).sum() == pytest.approx(1.0)


def test_blend_test_from_reads_all_data_predictions(tmp_path):
    """T52: a group's test predictions come from its all-data models; weights and calibration stay out of fold."""
    import pandas as pd
    csv = tmp_path / "x_all.csv"
    pd.DataFrame({"image_id": ["a", "b"], "usability": [0.2, 0.9]}).to_csv(csv, index=False)
    b = Blend({"groups": {"x": ["models/none"]}, "method": "fixed", "weights": {"x": 1.0}, "test_from": {"x": str(csv)}})
    b.w, b.names, b.ref, b.calibrator = np.array([1.0]), ["x"], np.zeros((1, 1)), Calibrator(None).fit(np.zeros(2), np.zeros(2))
    assert b.test().to_dict() == {"a": 0.2, "b": 0.9}
    with pytest.raises(SystemExit):
        b.test("fold0")
    with pytest.raises(SystemExit):
        Blend({"groups": {"x": ["m"]}, "test_from": {"y": str(csv)}})


def test_calibrator_none_is_identity():
    p = np.linspace(0, 1, 11)
    assert np.allclose(Calibrator(None).fit(p, p)(p), p)


# Switches measured worse (TRICKS.md, "Explicitly bad"): off in every combination config.
# A missing key or section counts as its off value.
REJECTED = {("data", "tiles"): None, ("model", "layers"): None, ("model", "head", "kind"): "sigmoid",
            ("train", "target", "transform"): "none", ("train", "sampling", "eval_ok0"): 1.0,
            ("train", "sampling", "label_power"): 0.0, ("train", "sampling", "adv_power"): 0.0,
            ("train", "sam"): None, ("train", "distill"): None,
            ("train", "sampling", "page_power"): 0.0, ("train", "page_pairs"): None}


@pytest.mark.parametrize("f", sorted(Path("configs/combo").glob("*.yaml")), ids=str)
def test_combination_has_no_rejected_trick(f):
    cfg = load_config(f)
    for path, off in REJECTED.items():
        v = cfg
        for k in path:
            v = v.get(k, off) if isinstance(v, dict) else off
        assert v == off, f"{f}: {'.'.join(path)} = {v}"
    assert "scale" not in cfg["predict"]["tta"]


def test_teacher_fold_is_the_one_that_never_saw_the_validation_fold():
    import pandas as pd

    from src.data import assign_folds
    from src.train import teacher_fold
    df = pd.DataFrame({"group_strict": np.repeat(list("abcdef"), [380, 373, 285, 284, 278, 241])})
    df["fold"] = assign_folds(df, "group_strict", 6)
    four = assign_folds(df, "group_strict", 4)
    for k in range(6):
        t = teacher_fold(df, k, "group_strict", 4)
        assert set(four[df["fold"] == k]) == {t}
    df["fold"] = four
    assert [teacher_fold(df, k, "group_strict", 4) for k in range(4)] == [0, 1, 2, 3]


def test_page_power_one_draws_every_page_equally():
    import pandas as pd

    from src.tricks import sample_weights
    rows = pd.DataFrame({"image_id": [f"p{i}" for i in range(60)], "page_id": np.repeat([1, 2, 3], [10, 20, 30]),
                         "eval_ok": 1, "usability": 0.5})
    w = sample_weights(rows, {"page_power": 1.0}, n_pseudo=5)
    per_page = pd.Series(w[:60]).groupby(rows["page_id"]).sum()
    assert np.allclose(per_page, per_page.iloc[0]) and np.allclose(w[60:], 1.0)


def test_page_batches_open_with_same_page_pairs():
    from src.tricks import PageBatches, page_pair_loss
    pages = np.repeat(np.arange(10), 5)
    weights = np.ones(len(pages) + 20)                 # 20 pseudo-labelled rows after the labelled ones
    s = PageBatches(pages, weights, batch_size=8, pairs=3, generator=torch.Generator().manual_seed(0))
    batches = list(s)
    assert len(batches) == len(s) == 70 // 8
    for b in batches:
        assert len(b) == 8 and all(pages[b[2 * k]] == pages[b[2 * k + 1]] and b[2 * k] != b[2 * k + 1] for k in range(3))
    again = list(PageBatches(pages, weights, 8, 3, torch.Generator().manual_seed(0)))
    assert again == batches
    y = torch.tensor([0.9, 0.5, 0.3, 0.3, 0.7, 0.2, 0.0, 0.0])
    assert float(page_pair_loss(y + 0.1, y, 3)) == pytest.approx(0.0, abs=1e-7)   # a shift costs nothing
    assert float(page_pair_loss(torch.full_like(y, 0.5), y, 3)) > 0


def test_a_view_can_turn_bgaug_off():
    from src.data import make_dataset
    cfg = load_config("configs/proxy.yaml")
    cfg["train"]["bgaug"] = {"background": {"p": 0.7}}
    cfg["data"]["views"] = [{}, {"work": "data/work/rect_v4_m0", "cache_size": 1448, "page_mask": "full", "bgaug": None}]
    ds = make_dataset(cfg, ["data/work/reference/train_1024/x.jpg"], [0.5], augment=True)
    assert ds.parts[0].page_aug is not None and ds.parts[1].page_aug is None


def test_swa_lr_floors_the_cosine_after_warmup():
    """T47 swa.lr: from the end of the warm-up the factor never drops below the floor; without it, the old cosine."""
    from src.optim import lr_at
    total, warm, floor = 1000, 0.1, 0.25
    assert lr_at(0, total, warm, floor) == lr_at(0, total, warm) < floor       # the warm-up is untouched
    assert lr_at(999, total, warm, floor) == floor > lr_at(999, total, warm)   # the end is held at the floor
    assert lr_at(500, total, warm, floor) == lr_at(500, total, warm) > floor   # mid-training follows the cosine


def test_test_spread_weights_follow_the_label_distance_from_the_mean():
    """sampling.test_spread: extremes are drawn more often; the labelled rows keep mean 1; pseudo rows keep their factor."""
    import pandas as pd

    from src.tricks import sample_weights
    rows = pd.DataFrame({"usability": [0.05, 0.75, 1.0], "eval_ok": [1, 1, 1], "image_id": ["a", "b", "c"], "page_id": [1, 1, 2]})
    w = sample_weights(rows, {"test_spread": True}, n_pseudo=2)
    assert w[0] > w[2] > w[1] and abs(w[:3].mean() - 1) < 1e-9 and (w[3:] == 1).all()


def test_test_preds_uses_a_repredict_folders_source_and_only_its_predict_settings(tmp_path):
    """T60: a repredict folder's upload is its source's checkpoints with its own predict section; any
    other difference (or a run without checkpoints, e.g. save_checkpoint: false with --ref) is refused."""
    import sys

    import yaml
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from test_preds import source_of
    src, tta, other = tmp_path / "src", tmp_path / "tta", tmp_path / "other"
    base = {"seeds": [7], "train": {"lr": 2e-5}, "predict": {"tta": []}}
    for f, cfg in ((src, base), (tta, {**base, "seed": 9, "predict": {"tta": ["mirror", "vflip"]}}),
                   (other, {**base, "train": {"lr": 4e-5}})):
        f.mkdir()
        (f / "config.yaml").write_text(yaml.safe_dump(cfg))
    (src / "m_fold0_seed7.pt").write_bytes(b"")
    for f in (tta, other):
        (f / "ref.txt").write_text(f"{src}\n")
    assert source_of(src) == (src, None)
    assert source_of(tta) == (src, {"tta": ["mirror", "vflip"]})
    with pytest.raises(SystemExit):
        source_of(other)


def test_a_saved_config_matches_when_only_new_default_keys_were_added():
    """scripts/run.py resumes a folder saved before a switch existed, but not one with another setting."""
    from src.config import load_config, same_config
    new = load_config("configs/combo/c32_cnx_all2.yaml")
    new.pop("seed", None)
    old = {k: v for k, v in new.items() if k != "pretrain"}
    old["model"] = {k: v for k, v in new["model"].items() if k != "init_backbone"}
    assert same_config(old, new)
    changed = {**new, "model": {**new["model"], "init_backbone": "x.pt"}}
    assert not same_config(old, changed)
    assert not same_config({**old, "train": {**old["train"], "epochs": 24}}, new)


def test_shift_band_pushes_away_from_the_train_mean_by_the_band_noise():
    """blend calibrate shift_band: low predictions move down, high ones stay below 1, more where the noise is larger."""
    import numpy as np

    from src.blend import Calibrator
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, 2000)
    p = np.clip(y + rng.normal(0, 0.1, len(y)), 0, 1)
    c = Calibrator("shift_band").fit(p, y)
    q = c(np.array([0.2, 0.5, 0.75, 0.97]))
    assert q[0] < 0.2 and q[1] < 0.5 and abs(q[2] - 0.75) < 0.02 and q[3] <= 1.0


def test_shift_gap_moves_disputed_photographs_further_and_needs_two_groups():
    """blend calibrate shift_gap: where the two families disagree more, the label-shift adjustment moves further."""
    import numpy as np
    import pytest

    from src.blend import Blend, Calibrator
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, 3000)
    gap = rng.uniform(0, 0.2, len(y))
    p = np.clip(y + rng.normal(0, 0.02 + gap), 0, 1)           # the noise grows with the gap
    c = Calibrator("shift_gap").fit(p, y, gap)
    q = c(np.array([0.3, 0.3]), np.array([0.0, 0.2]))
    assert q[1] < q[0] < 0.3                                   # below the mean: moved down, more where disputed
    with pytest.raises(ValueError):
        c(np.array([0.3]))
    with pytest.raises(SystemExit):
        Blend({"groups": {"a": ["x"]}, "calibrate": "shift_gap"})
