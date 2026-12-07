"""T83: views augmented together (train.match_views) and flipped apart at test time (predict.tta cross).

    python -m pytest tests/test_views.py -q
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch

from src.bgaug import PageAugmenter
from src.data import GREY, Photos, Views, letterbox
from src.evaluate import FLIPS, tta_views
from tests.test_bgaug import photo


def image(tmp_path):
    """An asymmetric grey photograph in a cache folder, so every flip changes it."""
    path = tmp_path / "train_32" / "ph_a.jpg"
    path.parent.mkdir(parents=True)
    x = np.zeros((32, 24), np.uint8)
    x[2:10, 3:8], x[20:30, 15:22] = 250, 120
    cv2.imwrite(str(path), x)
    return path


def photos(path, **kw):
    return Photos([path], [0.5], size=32, augment=True, max_shift=0, rotate="180", **kw)


def test_matched_views_share_their_flips(tmp_path):
    path = image(tmp_path)
    np.random.seed(0)
    together = Views([photos(path), photos(path)], match=True)
    assert all(torch.equal(*together[0][0]["views"]) for _ in range(20))
    apart = Views([photos(path), photos(path)])
    assert not all(torch.equal(*apart[0][0]["views"]) for _ in range(20))


class Stub:
    """A view that records the flips it is given and reports a page turn."""
    rotate = "180"

    def __init__(self, angle: float):
        self.angle, self.got = angle, []

    def item(self, i, flips=None):
        self.got.append(flips)
        return torch.zeros(1), torch.tensor(0.5), self.angle


@pytest.mark.parametrize("angle, turned", [(0.0, False), (60.0, False), (-120.0, True), (180.0, True),
                                           (300.0, False), (240.0, True)])
def test_a_later_view_turns_upside_down_with_the_first_views_page(angle, turned):
    first, second = Stub(angle), Stub(0.0)
    np.random.seed(1)
    for _ in range(10):
        Views([first, second], match=True)[0]
    for (m1, up1), (m2, up2) in zip(first.got, second.got):
        assert m1 == m2 and up2 == (up1 != turned)


def test_without_matching_the_draws_are_the_old_ones(tmp_path):
    """The default path draws upside down, mirror and shift in the old order: old runs stay reproducible."""
    path = image(tmp_path)
    np.random.seed(3)
    got, _ = Photos([path], [0.5], size=32, augment=True, max_shift=2, rotate="180")[0]
    np.random.seed(3)
    x = letterbox(path, 32)
    if np.random.rand() < 0.5:
        x = x[::-1, ::-1]
    if np.random.rand() < 0.5:
        x = x[:, ::-1]
    dy, dx = np.random.randint(0, 5, size=2)
    x = np.pad(x, 2, constant_values=GREY)[dy:dy + 32, dx:dx + 32]
    assert torch.equal(got[0], torch.from_numpy(np.ascontiguousarray(x)).float().div_(255))


def test_the_page_aware_augmentation_reports_its_turn():
    x, page = photo()
    off = {"background": {"p": 0.0}, "brightness": {"p": 0.0}}
    turned = PageAugmenter({**off, "place": {"rotate_p": 1.0, "move_p": 0.0}}).apply(x, page, np.random.default_rng(0))
    still = PageAugmenter({**off, "place": {"rotate_p": 0.0, "move_p": 0.0}}).apply(x, page, np.random.default_rng(0))
    assert turned[2] != 0.0 and still[2] == 0.0


def test_cross_tta_flips_each_view_on_its_own():
    a, b = torch.rand(1, 1, 4, 3), torch.rand(1, 1, 4, 3)
    out = tta_views({"views": [a, b]}, ["cross"])
    assert len(out) == 16
    assert torch.equal(out[0]["views"][0], a) and torch.equal(out[0]["views"][1], b)
    pairs = {(i, j) for v in out for i in range(4) for j in range(4)
             if torch.equal(v["views"][0], FLIPS[i](a)) and torch.equal(v["views"][1], FLIPS[j](b))}
    assert len(pairs) == 16
    with pytest.raises(ValueError):
        tta_views(a, ["cross"])
    with pytest.raises(ValueError):
        tta_views({"views": [a, b]}, ["cross", "mirror"])


@pytest.mark.parametrize("train", [{"damage": {"p": 0.3}}, {"match_views": True, "rotate": "90"}])
def test_views_refuse_what_they_cannot_share(train):
    from src.data import make_dataset
    with pytest.raises(ValueError):
        make_dataset({"data": {"views": [{}, {}]}, "train": train}, [])


def test_repredict_may_change_the_views_but_not_the_rest():
    from scripts.repredict import apply_set
    cfg = apply_set({"data": {"views": [{}]}}, ["data.views=[{}, {work: x}]", "predict.tta=[cross]"])
    assert cfg["data"]["views"] == [{}, {"work": "x"}] and cfg["predict"]["tta"] == ["cross"]
    with pytest.raises(SystemExit):
        apply_set({"data": {}}, ["data.work=x"])
