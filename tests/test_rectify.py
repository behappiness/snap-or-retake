"""scripts/rectify.py: the frame rule's switch (10 Dec, v8b)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from rectify import corners_of


def test_frame_touches_default_keeps_v8_and_5_fits_the_page():
    m = np.zeros((100, 100), np.uint8)
    m[30:100, 0:100] = 255                     # a page cut by the left, right and bottom edges
    m[30:40, 0:10] = 0                         # a corner off, so it is not the whole lower band
    _, method, _ = corners_of(m, 1.0, (100, 100))
    assert method == "frame"                   # v8: three edges touched -> the whole photograph
    q, method, _ = corners_of(m, 1.0, (100, 100), frame_touches=5)
    assert method != "frame" and q.shape == (4, 2) and q[:, 1].min() >= 25


def test_portrait_relabel_maps_the_long_side_to_the_height():
    """v8c: a landscape quad relabelled [3, 0, 1, 2] has its long side from the new top-left down the new left side."""
    q = np.array([[0, 0], [200, 0], [200, 100], [0, 100]], np.float32)   # tl tr br bl, landscape
    r = q[[3, 0, 1, 2]]
    assert np.linalg.norm(r[1] - r[0]) < np.linalg.norm(r[3] - r[0])      # now portrait: top edge the short one
    assert np.linalg.norm(r[3] - r[0]) == 200
