"""Crop dataset shared by every sampler, so augmentation and normalisation are identical.

Call `set_epoch(e)` before each epoch: positions are regenerated from the sampler and the
DataLoader workers (non-persistent) pick them up when they are re-created for the epoch.
Augmentation randomness is seeded by (seed, epoch, index), so a run is reproducible.

Item: {"image": float32 (3, C, C) ImageNet-normalised, "duct": int64 (C, C),
       "ring": int64 (C, C), "core": int, "y0": int, "x0": int}  (labels: 0/1, 255 = ignore)
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .samplers import _Base
from .store import CoreStore

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


class CropDataset(Dataset):
    def __init__(self, store: CoreStore, sampler: _Base | np.ndarray, augment: bool = True,
                 seed: int = 0, jitter: float = 0.1):
        """sampler: a sampler (positions per epoch) or a fixed (N, 3) array of positions."""
        self.store, self.sampler, self.augment, self.seed, self.jitter = store, sampler, augment, seed, jitter
        self.cores = [store[n] for n in store.names]
        self.crop = sampler.crop if isinstance(sampler, _Base) else None
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.pos = (self.sampler.positions(epoch) if isinstance(self.sampler, _Base)
                    else np.asarray(self.sampler, np.int64))

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, i: int) -> dict:
        ci, y0, x0 = (int(v) for v in self.pos[i])
        c = self.cores[ci]
        C = self.crop or 512
        img = np.asarray(c.image[y0:y0 + C, x0:x0 + C], np.float32)
        duct = np.asarray(c.duct[y0:y0 + C, x0:x0 + C])
        ring = np.asarray(c.ring[y0:y0 + C, x0:x0 + C])
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            if rng.random() < 0.5:                       # horizontal flip
                img, duct, ring = img[:, ::-1], duct[:, ::-1], ring[:, ::-1]
            if rng.random() < 0.5:                       # vertical flip
                img, duct, ring = img[::-1], duct[::-1], ring[::-1]
            j = self.jitter
            b, k, s = 1 + rng.uniform(-j, j, 3)          # brightness, contrast, saturation
            gray = img.mean(2, keepdims=True)
            img = gray + (img - gray) * s                # saturation
            img = (img - img.mean()) * k + img.mean()    # contrast
            img = np.clip(img * b, 0, 255)               # brightness
        img = ((img - MEAN) / STD).astype(np.float32)     # jitter factors are float64 scalars
        return {"image": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
                "duct": torch.from_numpy(np.ascontiguousarray(duct).astype(np.int64)),
                "ring": torch.from_numpy(np.ascontiguousarray(ring).astype(np.int64)),
                "core": ci, "y0": y0, "x0": x0}


def val_positions(store: CoreStore, crop: int = 512, min_valid: float = 0.1) -> np.ndarray:
    """Fixed non-overlapping tiles for validation (same every epoch, whatever trains)."""
    from .samplers import SlidingWindowSampler
    return SlidingWindowSampler(store, crop, crop, min_valid, shuffle=False).tiles
