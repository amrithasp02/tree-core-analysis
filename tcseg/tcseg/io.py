"""Image loading: every scan becomes uint8 RGB (some scans are 16-bit)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile


def load_rgb(path: str | Path) -> np.ndarray:
    im = tifffile.imread(str(path))
    if im.ndim == 2:
        im = np.stack([im] * 3, -1)
    im = im[..., :3]
    if im.dtype == np.uint16:
        im = (im >> 8).astype(np.uint8)
    elif im.dtype != np.uint8:
        lo, hi = float(im.min()), float(im.max())
        im = ((im.astype(np.float32) - lo) / max(hi - lo, 1) * 255).astype(np.uint8)
    return np.ascontiguousarray(im)
