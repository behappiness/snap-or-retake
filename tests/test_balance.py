"""8 Dec: train.sampling.bins (tricks.BinBalanced), label bins balanced toward a target per epoch.

    python -m pytest tests/test_balance.py -q
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.tricks import BinBalanced


def labels():
    """A skewed label set like ours: few low, many near 1."""
    rng = np.random.default_rng(0)
    return np.concatenate([rng.uniform(0, 0.2, 30), rng.uniform(0.2, 0.9, 300), rng.uniform(0.95, 1, 400)])


def sampler(y, **kw):
    a = {"width": 0.05, "ratio": 0.25, "target": "same_steps", "min_bin": 10} | kw
    return BinBalanced(y, a["width"], a["ratio"], a["target"], a["min_bin"], torch.Generator().manual_seed(1))


def test_the_rule_downsamples_to_the_target_and_upsamples_partway():
    y = labels()
    s = sampler(y, target=50, ratio=0.5)
    for g, k in zip(s.groups, s.k, strict=True):
        want = 50 if len(g) > 50 else len(g) + 0.5 * (50 - len(g))
        assert k == round(want)
    assert all(len(g) >= 10 for g in s.groups) and sum(len(g) for g in s.groups) == len(y)


def test_same_steps_keeps_the_epoch_length():
    y = labels()
    assert abs(len(sampler(y)) - len(y)) <= len(sampler(y).groups)        # rounding per bin only


def test_each_epoch_has_the_planned_counts_and_spreads_copies_evenly():
    y = labels()
    s = sampler(y)
    for _ in range(3):
        e = s.epoch()
        assert len(e) == len(s)
        for g, k in zip(s.groups, s.k, strict=True):
            counts = np.bincount(e, minlength=len(y))[g]
            assert counts.sum() == k and counts.max() - counts.min() <= 1


def test_a_downsampled_bin_uses_every_photograph_over_the_epochs():
    y = labels()
    s = sampler(y)
    big = int(np.argmax([len(g) for g in s.groups]))
    g, k = s.groups[big], int(s.k[big])
    assert k < len(g)
    seen = set()
    for _ in range(-(-len(g) // k)):
        seen |= set(s.epoch()) & set(g.tolist())
    assert seen == set(g.tolist())


def test_the_same_seed_draws_the_same_and_bad_settings_fail():
    y = labels()
    assert np.array_equal(sampler(y).epoch(), sampler(y).epoch())
    with pytest.raises(ValueError):
        sampler(y, ratio=1.5)
    with pytest.raises(ValueError):
        sampler(y, target="big")


def test_target_max_downsamples_nothing_and_lifts_the_rest():
    y = labels()
    s = sampler(y, target="max", ratio=0.1)
    big = max(len(g) for g in s.groups)
    for g, k in zip(s.groups, s.k, strict=True):
        assert k >= len(g) and k == round(len(g) + 0.1 * (big - len(g)))
    assert len(s) > len(y)


def test_pseudo_balanced_keeps_the_labelled_once_and_lifts_low_pseudo_labels():
    from src.tricks import PseudoBalanced
    rng = np.random.default_rng(1)
    pseudo = np.concatenate([rng.uniform(0, 0.2, 40), rng.uniform(0.95, 1, 400)])
    s = PseudoBalanced(100, pseudo, 0.05, 0.25, "max", 10, torch.Generator().manual_seed(0))
    e = np.array(list(iter(s)))
    counts = np.bincount(e, minlength=540)
    assert len(e) == len(s) and (counts[:100] == 1).all()             # labelled: exactly once
    assert counts[100:140].mean() > 1.5 > counts[140:].mean() >= 1     # low pseudo-labels drawn more, none dropped
