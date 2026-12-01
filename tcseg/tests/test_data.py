"""Unit tests for tcseg.data on small synthetic cores (no real data needed).

run: python -m pytest tests -q
"""
import csv
import json

import numpy as np
import pytest
import torch

from tcseg.data import CoreStore, CropDataset, make_sampler, val_positions
from tcseg.data.splits import check_split, make_split

CROP = 128


def _make_core(root, name, H, W, known_x, tree, species="PILA", kind="roi", ducts=()):
    d = root / "cores" / name
    d.mkdir(parents=True)
    img = np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)
    duct = np.full((H, W), 255, np.uint8)
    duct[:, known_x[0]:known_x[1]] = 0
    for x, y in ducts:
        duct[y - 3:y + 4, x - 3:x + 4] = 1
    ring = duct.copy(); ring[ring == 1] = 0
    np.save(d / "image.npy", img); np.save(d / "duct.npy", duct); np.save(d / "ring.npy", ring)
    (d / "meta.json").write_text(json.dumps({"core": name, "duct_centers": [list(p) for p in ducts]}))
    return {"core": name, "species": species, "tree": tree, "include": "True",
            "duct_kind": kind, "n_ducts": len(ducts)}


@pytest.fixture
def root(tmp_path):
    rows = [
        _make_core(tmp_path, "C1A", 200, 1200, (0, 1200), "C1", ducts=[(100, 100), (900, 50)]),
        _make_core(tmp_path, "C1B", 180, 600, (100, 400), "C1"),            # same tree as C1A
        _make_core(tmp_path, "C2A", 160, 300, (0, 300), "C2", ducts=[(150, 80)]),
    ]
    with open(tmp_path / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    return tmp_path


def _in_bounds(store, pos):
    for ci, y0, x0 in pos:
        H, W = store[store.names[ci]].shape
        assert 0 <= y0 <= H - CROP and 0 <= x0 <= W - CROP


def test_store_valid_cells_and_cache(root):
    s = CoreStore(root, cell=16)
    assert len(s) == 3 and (root / "valid_cells_c16.npz").exists()
    assert s["C1B"].valid_px == pytest.approx(180 * 300, rel=0.05)    # only x in [100, 400) known
    s2 = CoreStore(root, cores=["C2A"], cell=16)                       # cache reused, not shrunk
    assert len(s2) == 1 and len(np.load(root / "valid_cells_c16.npz").files) == 3


def test_sliding_tiles_in_bounds_and_cover_far_edge(root):
    s = CoreStore(root, cell=16)
    sl = make_sampler("sliding", s, crop=CROP, stride=64)
    pos = sl.positions(0)
    _in_bounds(s, pos)
    c1 = pos[pos[:, 0] == 0]
    assert c1[:, 2].max() == 1200 - CROP and c1[:, 1].max() == 200 - CROP
    # C1B (known x in [100, 400)): every kept tile overlaps the known stretch, the last
    # tile (x0 = 472, entirely in the ignored right part) is dropped
    c2 = pos[pos[:, 0] == 1]
    assert (c2[:, 2] < 400).all() and (c2[:, 2] + CROP > 100).all()
    assert 600 - CROP not in c2[:, 2]


def test_random_is_reproducible_and_matches_sliding_count(root):
    s = CoreStore(root, cell=16)
    sl = make_sampler("sliding", s, crop=CROP, stride=64)
    r1 = make_sampler("random", s, crop=CROP, stride=64, seed=3)
    r2 = make_sampler("random", s, crop=CROP, stride=64, seed=3)
    assert len(r1) == len(sl)
    assert np.array_equal(r1.positions(5), r2.positions(5))
    assert not np.array_equal(r1.positions(5), r1.positions(6))
    _in_bounds(s, r1.positions(0))


def test_random_weights_cores_by_labelled_area(root):
    s = CoreStore(root, cell=16)
    r = make_sampler("random", s, crop=CROP, n=60000, seed=0)
    counts = np.bincount(r.positions(0)[:, 0], minlength=3) / 60000
    area = np.array([c.valid_px for c in s]); area /= area.sum()
    assert np.allclose(counts, area, atol=0.01)


def test_duct_oversampling_centres_on_ducts(root):
    s = CoreStore(root, cell=16)
    r = make_sampler("random", s, crop=CROP, n=2000, seed=0, p_duct=1.0)
    ds = CropDataset(s, r, augment=False)
    hits = np.mean([(ds[i]["duct"] == 1).any().item() for i in range(200)])
    assert hits > 0.95


def test_dataset_item_shapes_labels_and_flips(root):
    s = CoreStore(root, cell=16)
    sl = make_sampler("sliding", s, crop=CROP, stride=64)
    ds = CropDataset(s, sl, augment=True, seed=1)
    it = ds[0]
    assert it["image"].shape == (3, CROP, CROP) and it["duct"].shape == (CROP, CROP)
    assert it["image"].dtype == torch.float32 and it["duct"].dtype == torch.int64
    assert set(np.unique(it["duct"].numpy())) <= {0, 1, 255}
    a, b = ds[3], ds[3]
    assert np.array_equal(a["image"].numpy(), b["image"].numpy())      # same seed/epoch/index


def test_val_positions_fixed_and_non_overlapping(root):
    s = CoreStore(root, cell=16)
    p = val_positions(s, crop=CROP)
    q = val_positions(s, crop=CROP)
    assert np.array_equal(p, q)
    c1 = p[p[:, 0] == 0]
    xs = np.unique(c1[:, 2])
    assert all(b - a >= CROP or b == 1200 - CROP for a, b in zip(xs, xs[1:]))


def test_split_keeps_trees_together(root):
    sp = make_split(root / "manifest.csv", seed=0, f_val=0.0, f_test=0.5)
    check_split(sp)
    where = {c: k for k in ("train", "val", "test") for c in sp[k]}
    assert where["C1A"] == where["C1B"]


def test_sliding_default_order_unchanged_by_repeat_option(root):
    # existing runs must stay reproducible: one grid pass, same shuffle as before the option
    s = CoreStore(root, cell=16)
    sl = make_sampler("sliding", s, crop=CROP, stride=64, seed=7)
    rng = np.random.default_rng([7, 3])
    assert np.array_equal(sl.positions(3), sl.tiles[rng.permutation(len(sl.tiles))])


def test_sliding_repeat_fills_exact_crop_count(root):
    s = CoreStore(root, cell=16)
    base = make_sampler("sliding", s, crop=CROP, stride=CROP)                 # non-overlapping
    T = len(base.tiles)
    sl = make_sampler("sliding", s, crop=CROP, stride=CROP, epoch_crops=3 * T + 2, seed=1)
    pos = sl.positions(0)
    assert len(sl) == len(pos) == 3 * T + 2
    _, counts = np.unique(pos, axis=0, return_counts=True)
    assert len(counts) == T and counts.min() >= 3 and counts.max() <= 4      # every tile, evenly
    assert np.array_equal(pos, sl.positions(0)) and not np.array_equal(pos, sl.positions(1))


def test_sliding_match_uses_stride_256_grid_count(root):
    s = CoreStore(root, cell=16)
    ref = make_sampler("sliding", s, crop=CROP, stride=64)
    m = make_sampler("sliding", s, crop=CROP, stride=CROP, epoch_crops="match", match_stride=64)
    assert len(m) == len(ref) and len(m.tiles) < len(ref.tiles)
