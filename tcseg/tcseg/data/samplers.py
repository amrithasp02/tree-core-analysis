"""Crop samplers. Both return, per epoch, an int64 array of (core_index, y0, x0) crop origins.

* SlidingWindowSampler: the baseline. A fixed grid of crop x crop tiles with `stride`,
  keeping tiles whose valid fraction is >= min_valid; the order is reshuffled every epoch.
* RandomCropSampler: draw a valid pixel uniformly over all cores, centre the crop on it
  (clamped to the image). Drawing pixels, not cores, weights each core by its labelled
  area, which is how the sliding grid weights cores too, so the two runs differ only in
  where crops are placed. `p_duct` > 0 additionally centres that fraction of crops on a
  random annotated duct (oversampling ablation; off for the main comparison).

Positions depend only on (seed, epoch), so every run is reproducible.
"""
from __future__ import annotations

import numpy as np

from .store import CoreStore


class _Base:
    def __init__(self, store: CoreStore, crop: int, seed: int):
        self.store, self.crop, self.seed = store, crop, seed
        self.names = store.names
        for c in store:
            H, W = c.shape
            if H < crop or W < crop:
                raise ValueError(f"{c.name} is {H}x{W}, smaller than crop {crop}")

    def _rng(self, epoch: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, epoch])

    def positions(self, epoch: int) -> np.ndarray:
        raise NotImplementedError


class SlidingWindowSampler(_Base):
    def __init__(self, store: CoreStore, crop: int = 512, stride: int = 256,
                 min_valid: float = 0.1, shuffle: bool = True, seed: int = 0,
                 n_per_epoch: int | None = None):
        """n_per_epoch: crops per epoch. None = one pass over the grid (default). A larger value
        repeats the grid (every tile appears floor(n / tiles) times, plus a seeded random subset
        for the remainder), e.g. to give a non-overlapping grid the same number of training
        steps as an overlapping one."""
        super().__init__(store, crop, seed)
        self.stride, self.min_valid, self.shuffle = stride, min_valid, shuffle
        tiles = []
        for ci, c in enumerate(store):
            H, W = c.shape
            ii = np.pad(np.cumsum(np.cumsum(c.cells, 0), 1), ((1, 0), (1, 0)))   # integral image
            for y0 in _starts(H, crop, stride):
                for x0 in _starts(W, crop, stride):
                    a, b = y0 // c.cell, -(-(y0 + crop) // c.cell)
                    l, r = x0 // c.cell, -(-(x0 + crop) // c.cell)
                    frac = (ii[b, r] - ii[a, r] - ii[b, l] + ii[a, l]) / ((b - a) * (r - l))
                    if frac >= min_valid:
                        tiles.append((ci, y0, x0))
        self.tiles = np.asarray(tiles, np.int64).reshape(-1, 3)
        self.n_per_epoch = len(self.tiles) if n_per_epoch is None else int(n_per_epoch)

    def __len__(self) -> int:
        return self.n_per_epoch

    def positions(self, epoch: int) -> np.ndarray:
        T, n = len(self.tiles), self.n_per_epoch
        if n == T and not self.shuffle:
            return self.tiles.copy()
        rng = self._rng(epoch)
        k, r = divmod(n, T)
        idx = np.tile(np.arange(T), k)
        if r:
            idx = np.concatenate([idx, rng.choice(T, size=r, replace=False)])
        if self.shuffle:
            idx = rng.permutation(idx)          # n == T: same order as before this option existed
        return self.tiles[idx]


class RandomCropSampler(_Base):
    def __init__(self, store: CoreStore, n: int, crop: int = 512, seed: int = 0,
                 p_duct: float = 0.0, duct_jitter: int | None = None):
        super().__init__(store, crop, seed)
        # jitter < crop/2 keeps the chosen duct inside the crop
        self.n, self.p_duct = int(n), float(p_duct)
        self.duct_jitter = crop // 4 if duct_jitter is None else duct_jitter
        w, core_of, cell_of = [], [], []
        for ci, c in enumerate(store):
            f = c.cells.ravel()
            nz = np.flatnonzero(f)
            w.append(f[nz]); core_of.append(np.full(len(nz), ci, np.int32)); cell_of.append(nz)
        w = np.concatenate(w).astype(np.float64)
        self.p = w / w.sum()
        self.core_of, self.cell_of = np.concatenate(core_of), np.concatenate(cell_of)
        self.ducts = np.asarray([(ci, y, x) for ci, c in enumerate(store)
                                 for x, y in c.meta.get("duct_centers", [])], np.int64).reshape(-1, 3)
        if self.p_duct > 0 and len(self.ducts) == 0:
            raise ValueError("p_duct > 0 but no annotated ducts in this store")

    def __len__(self) -> int:
        return self.n

    def positions(self, epoch: int) -> np.ndarray:
        rng = self._rng(epoch)
        k = rng.choice(len(self.p), size=self.n, p=self.p)
        ci = self.core_of[k].astype(np.int64)
        cell = self.store[self.names[0]].cell
        gw = np.array([c.cells.shape[1] for c in self.store])[ci]
        cy, cx = np.divmod(self.cell_of[k], gw)
        py = cy * cell + rng.integers(0, cell, self.n)
        px = cx * cell + rng.integers(0, cell, self.n)
        if self.p_duct > 0:
            m = rng.random(self.n) < self.p_duct
            d = self.ducts[rng.integers(0, len(self.ducts), int(m.sum()))]
            ci[m] = d[:, 0]
            py[m] = d[:, 1] + rng.integers(-self.duct_jitter, self.duct_jitter + 1, len(d))
            px[m] = d[:, 2] + rng.integers(-self.duct_jitter, self.duct_jitter + 1, len(d))
        HW = np.array([c.shape for c in self.store])[ci]
        y0 = np.clip(py - self.crop // 2, 0, HW[:, 0] - self.crop)
        x0 = np.clip(px - self.crop // 2, 0, HW[:, 1] - self.crop)
        return np.stack([ci, y0, x0], 1).astype(np.int64)


def _starts(L: int, crop: int, stride: int) -> list[int]:
    s = list(range(0, L - crop + 1, stride))
    if s[-1] != L - crop:
        s.append(L - crop)                    # last tile flush with the far edge
    return s


def make_sampler(kind: str, store: CoreStore, crop: int = 512, seed: int = 0,
                 stride: int = 256, min_valid: float = 0.1, n: int | str = "match_sliding",
                 p_duct: float = 0.0, epoch_crops: int | str | None = None,
                 match_stride: int = 256) -> _Base:
    """kind: 'sliding' | 'random'. For 'random', n='match_sliding' uses the sliding grid's tile
    count, so both runs see the same number of crops per epoch.
    For 'sliding', epoch_crops=None is one pass over the grid; an int sets the crops per epoch;
    'match' uses the tile count of the grid with stride `match_stride` (the default stride-256
    grid), e.g. so a non-overlapping stride-512 grid trains for the same number of steps."""
    if kind == "sliding":
        if epoch_crops == "match":
            epoch_crops = len(SlidingWindowSampler(store, crop, match_stride, min_valid, False, seed))
        return SlidingWindowSampler(store, crop, stride, min_valid, True, seed, epoch_crops)
    if kind == "random":
        if n == "match_sliding":
            n = len(SlidingWindowSampler(store, crop, stride, min_valid, False, seed))
        return RandomCropSampler(store, int(n), crop, seed, p_duct)
    raise ValueError(f"unknown sampler {kind!r}")
