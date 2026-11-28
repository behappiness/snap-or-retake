"""The invariants of src/bgaug.py, on synthetic photographs (no data needed).

    python -m pytest tests/test_bgaug.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

from src.bgaug import AugConfig, PageAugmenter, Span, change_background, place
from src.data import fit


def photo(h: int = 1024, w: int = 576, seed: int = 0):
    """A textured background with a page (a lighter box with 'text' strokes) and the page's mask."""
    rng = np.random.default_rng(seed)
    x = rng.integers(40, 120, (h, w)).astype(np.uint8)
    page = np.zeros((h, w), bool)
    page[200:800, 100:480] = True
    x[page] = 230
    x[250:760:12, 130:450] = 20                     # lines of "text"
    return x, page


def page_area_at_input(mask: np.ndarray, size: int = 768) -> int:
    # 255 inside the page, 0 outside; the letterbox pads with 128, so > 200 is page only
    return int((fit(mask.astype(np.uint8) * 255, size) > 200).sum())


@pytest.mark.parametrize("angle", [0.0, 17.0, 45.0, 90.0, 133.0, 180.0])
def test_turning_keeps_the_page_size_at_the_input(angle):
    x, page = photo()
    placed = place(x, page, angle, np.random.default_rng(1), AugConfig().place)
    assert placed is not None
    out, moved = placed
    assert out.shape == (1024, 1024)                       # L x L, L the long side
    ratio = page_area_at_input(moved) / page_area_at_input(page)
    assert abs(ratio - 1) < 0.01, ratio


def test_a_page_that_cannot_fit_is_refused():
    x, page = photo(h=1024, w=1000)
    page[:] = False
    page[10:1014, 10:990] = True                           # fills the frame: 45 degrees cannot fit
    assert place(x, page, 45.0, np.random.default_rng(0), AugConfig().place) is None
    assert place(x, page, 180.0, np.random.default_rng(0), AugConfig().place) is not None


def test_background_edits_never_touch_the_page():
    x, page = photo()
    cfg = AugConfig.from_dict({"background": {"p": 1.0}}).background
    for op in ("gain", "blur", "noise", "flat"):
        c = AugConfig.from_dict({"background": {"ops": {op: 1}}}).background
        out = change_background(x, page, np.random.default_rng(3), c)
        assert np.array_equal(out[page], x[page]), op
        assert not np.array_equal(out[~page], x[~page]), op
    assert cfg.p == 1.0


def test_the_pipeline_is_reproducible_from_its_seed(tmp_path):
    x, page = photo()
    aug = PageAugmenter({"background": {"p": 1.0}, "place": {"rotate_p": 1.0}})
    a = aug.edit_around(x, page, np.random.default_rng(7))
    b = aug.edit_around(x, page, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_brightness_stays_in_its_range():
    x = np.full((64, 64), 100, np.uint8)
    aug = PageAugmenter({"brightness": {"p": 1.0, "factor": [0.9, 1.1]}})
    vals = [int(aug.brighten(x, np.random.default_rng(s))[0, 0]) for s in range(50)]
    assert 90 <= min(vals) and max(vals) <= 110


def test_without_a_mask_only_brightness_applies(tmp_path):
    x, _ = photo()
    aug = PageAugmenter({"brightness": {"p": 0.0}, "background": {"p": 1.0}, "place": {"rotate_p": 1.0}})
    out = aug(x, tmp_path / "train_1024" / "nothing.jpg", np.random.default_rng(0))
    assert np.array_equal(out, x)


@pytest.mark.parametrize("bad", [
    {"backgrund": {}},                                     # misspelt section
    {"background": {"pp": 0.5}},                           # misspelt key
    {"background": {"p": 1.5}},                            # not a probability
    {"background": {"ops": {"sparkle": 1}}},               # unknown edit
    {"background": {"ops": {"gain": 0, "blur": 0}}},       # all weights zero
    {"place": {"angle": [10, -10]}},                       # empty range
    {"place": {"border": {"mirror": 1}}},                  # would copy the page into the background
])
def test_bad_configs_are_rejected(bad):
    with pytest.raises(ValueError):
        AugConfig.from_dict(bad)


def test_defaults_and_overrides():
    c = AugConfig.from_dict({"place": {"angle": [-30, 30]}})
    assert c.place.angle == Span(-30.0, 30.0)
    assert c.background.p == 0.7 and c.brightness.factor == Span(0.9, 1.1)


def test_an_uncertain_mask_is_not_used(tmp_path):
    import cv2

    from src.bgaug import load_page
    img = tmp_path / "work" / "reference" / "train_1024" / "ph_x.jpg"
    mask = tmp_path / "work" / "mask_sam" / "train_512" / "ph_x.png"
    mask.parent.mkdir(parents=True)
    m = np.zeros((512, 288), np.uint8)
    m[100:400, 50:240] = 200                                 # marked uncertain by the masking
    cv2.imwrite(str(mask), m)
    assert load_page(img, (1024, 576)) is None
    m[m == 200] = 255                                        # confident
    cv2.imwrite(str(mask), m)
    assert load_page(img, (1024, 576)) is not None
