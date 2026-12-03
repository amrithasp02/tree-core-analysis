"""rim_counts vs tile_counts on a synthetic CSV-style duct (disc inside an ignore ring).

run: python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import duct_matching as om                                   # noqa: E402
from eval_objects import rim_counts, tile_counts             # noqa: E402

THRS = [0.5]


def _disc(shape, cy, cx, r):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _csv_label(shape=(80, 80), cy=40, cx=40, r=6, rim=2):
    lab = np.zeros(shape, np.uint8)
    lab[_disc(shape, cy, cx, r + rim)] = 255                 # ignore ring ...
    lab[_disc(shape, cy, cx, r - rim)] = 1                   # ... around the shrunken disc
    return lab


def test_ring_fragment_is_not_a_false_positive():
    lab = _csv_label()
    prob = _disc(lab.shape, 40, 43, 10).astype(np.float32)   # the duct, drawn larger and off-centre
    std = tile_counts(lab, prob, 0.5, 10, THRS, 0.5, om)
    rim = rim_counts(lab, prob, 0.5, 10, THRS, 0.5, om)
    found, useful, n_g, n_p = std["ao"]
    assert (found, n_g) == (1, 1) and n_p == 2 and useful == 1          # inner piece + a fragment (false positive)
    assert rim["ao"] == (1, 1, 1, 1)                                    # one duct, one prediction, matched


def test_tiny_disc_is_found():
    lab = _csv_label(r=3)                                    # disc of radius 1: 5 px, below the 10-px speck filter
    prob = _disc(lab.shape, 40, 40, 8).astype(np.float32)
    std = tile_counts(lab, prob, 0.5, 10, THRS, 0.5, om)
    rim = rim_counts(lab, prob, 0.5, 10, THRS, 0.5, om)
    assert std["ao"][0] == 0 and std["ao"][3] == 1           # duct "missed", its outer part a false positive
    assert rim["ao"] == (1, 1, 1, 1)


def test_outlined_ducts_are_unchanged():
    lab = np.zeros((80, 80), np.uint8)
    lab[:, :8] = 255                                         # outside the labelled stretch
    lab[_disc(lab.shape, 40, 40, 6)] = 1
    lab[_disc(lab.shape, 20, 60, 5)] = 1
    prob = (_disc(lab.shape, 41, 41, 7) | _disc(lab.shape, 60, 20, 5)).astype(np.float32)
    std = tile_counts(lab, prob, 0.5, 10, THRS, 0.5, om)
    rim = rim_counts(lab, prob, 0.5, 10, THRS, 0.5, om)
    for k in ("ao", "oo", "gt_px", "pr_px", "inter", "union"):
        assert std[k] == rim[k]


def test_blob_only_on_the_ring_is_ignored():
    lab = _csv_label()
    prob = np.zeros(lab.shape, np.float32)
    prob[40, 46:48] = 1; prob[39:42, 45:48] = 1              # a few pixels inside the ignore ring only
    assert rim_counts(lab, prob, 0.5, 5, THRS, 0.5, om)["ao"] == (0, 0, 1, 0)
