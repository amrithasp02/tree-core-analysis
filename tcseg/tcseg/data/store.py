"""Memory-mapped access to the per-core arrays written by tcseg.labels.

PROCESSED/
  manifest.csv                 one row per core (tcseg.registry)
  cores/<core>/image.npy       uint8 (H, W, 3)
  cores/<core>/duct.npy        uint8 (H, W): 1 duct | 0 background | 255 ignore
  cores/<core>/ring.npy        uint8 (H, W): 1 boundary | 0 background | 255 ignore
  cores/<core>/meta.json
  valid_cells_c<CELL>.npz      cached coarse "valid" fractions (built on first use)

A pixel is *valid* when either label is known (not 255). Samplers work on a coarse grid of
CELL x CELL cells holding the valid fraction of each cell, so they never scan full masks.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IGNORE = 255


@dataclass
class Core:
    name: str
    tree: str
    species: str
    duct_kind: str
    image: np.ndarray                 # (H, W, 3) uint8, memmap
    duct: np.ndarray                  # (H, W) uint8, memmap
    ring: np.ndarray                  # (H, W) uint8, memmap
    cells: np.ndarray                 # (ceil(H/cell), ceil(W/cell)) float32 valid fraction
    cell: int
    meta: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.duct.shape

    @property
    def valid_px(self) -> float:
        """Approximate number of valid pixels (from the coarse grid)."""
        return float(self.cells.sum()) * self.cell * self.cell


def valid_cells(duct: np.ndarray, ring: np.ndarray, cell: int, rows: int = 2048) -> np.ndarray:
    """Fraction of valid pixels per cell, computed in row blocks to keep memory small."""
    H, W = duct.shape
    gh, gw = -(-H // cell), -(-W // cell)
    out = np.zeros((gh, gw), np.float32)
    rows -= rows % cell
    for y0 in range(0, H, rows):
        d = np.asarray(duct[y0:y0 + rows]); r = np.asarray(ring[y0:y0 + rows])
        v = ((d != IGNORE) | (r != IGNORE)).astype(np.float32)
        h = v.shape[0]
        ph, pw = (-h) % cell, (-W) % cell
        v = np.pad(v, ((0, ph), (0, pw)))
        g = v.reshape(v.shape[0] // cell, cell, v.shape[1] // cell, cell).mean((1, 3))
        out[y0 // cell:y0 // cell + g.shape[0]] = g
    return out


class CoreStore:
    """All used cores of a processed dataset, optionally restricted to a list of core names."""

    def __init__(self, root: str | Path, cores: list[str] | None = None, cell: int = 32,
                 in_ram: bool = False):
        self.root = Path(root)
        self.cell = cell
        rows = self._manifest()
        if cores is not None:
            missing = set(cores) - {r["core"] for r in rows}
            if missing:
                raise KeyError(f"cores not in manifest (or not used): {sorted(missing)}")
            rows = [r for r in rows if r["core"] in set(cores)]
        cache = self._load_cell_cache()
        dirty = False
        self.cores: dict[str, Core] = {}
        mode = None if in_ram else "r"
        for r in rows:
            d = self.root / "cores" / r["core"]
            duct = np.load(d / "duct.npy", mmap_mode=mode)
            ring = np.load(d / "ring.npy", mmap_mode=mode)
            if r["core"] not in cache or cache[r["core"]].shape != (-(-duct.shape[0] // cell), -(-duct.shape[1] // cell)):
                cache[r["core"]] = valid_cells(duct, ring, cell); dirty = True
            self.cores[r["core"]] = Core(
                name=r["core"], tree=r["tree"], species=r["species"], duct_kind=r["duct_kind"],
                image=np.load(d / "image.npy", mmap_mode=mode), duct=duct, ring=ring,
                cells=cache[r["core"]], cell=cell, meta=json.loads((d / "meta.json").read_text()))
        if dirty:
            self._save_cell_cache(cache)

    # ------------------------------------------------------------------ helpers
    def _manifest(self) -> list[dict]:
        with open(self.root / "manifest.csv") as fh:
            return [r for r in csv.DictReader(fh) if r["include"] == "True"]

    @property
    def _cache_path(self) -> Path:
        return self.root / f"valid_cells_c{self.cell}.npz"

    def _load_cell_cache(self) -> dict[str, np.ndarray]:
        p = self._cache_path
        if not p.exists():
            return {}
        with np.load(p) as z:
            return {k: z[k] for k in z.files}

    def _save_cell_cache(self, cache: dict[str, np.ndarray]) -> None:
        # merge with what is on disk so stores built on subsets never drop entries
        merged = self._load_cell_cache(); merged.update(cache)
        tmp = self._cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **merged)
        tmp.replace(self._cache_path)

    def __len__(self) -> int:
        return len(self.cores)

    def __iter__(self):
        return iter(self.cores.values())

    def __getitem__(self, name: str) -> Core:
        return self.cores[name]

    @property
    def names(self) -> list[str]:
        return list(self.cores)
