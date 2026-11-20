"""Parsers for the three annotation formats.

* ImageJ RoiSet zip  -> duct polygons (FREEHAND/POLYGON/OVAL...) + ring markers (POINT)
* ImageJ Results CSV -> duct circles (centroid + area) + ring markers (Area == 0 rows)
* CooRecorder .pos   -> ring boundaries (list of points per boundary), pith, dpi

All coordinates returned are full-resolution pixels of the core scan.

Units in the CSVs are NOT reliably indicated by the filename: many files without
"inches" in the name were measured with an inch calibration. Units are therefore
detected from the values themselves (see `csv_units`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import roifile

DPI = 2400.0


@dataclass
class Duct:
    cx: float
    cy: float
    area_px: float
    polygon: np.ndarray | None = None     # (N, 2) px; None -> render as circle
    mean: float | None = None             # ImageJ 'Mean' intensity (CSV only)


@dataclass
class DuctAnnotation:
    source: str                           # file it came from
    kind: str                             # "roi" | "csv"
    ducts: list[Duct] = field(default_factory=list)
    markers: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # ring markers (x, y) px
    note: str = ""


# --------------------------------------------------------------------------- ROI zips
_MARKER_MAX_AREA = 4.0   # px^2; freehand ROIs this small are clicks, not ducts


def _poly_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def read_roi_zip(path: Path) -> DuctAnnotation:
    rois = roifile.roiread(str(path))
    if not isinstance(rois, list):
        rois = [rois]
    ann = DuctAnnotation(source=path.name, kind="roi")
    markers = []
    for r in rois:
        c = np.asarray(r.coordinates(), dtype=np.float64)
        if c.ndim != 2 or len(c) == 0:
            continue
        if r.roitype.name == "POINT":
            markers.extend(c.tolist())
            continue
        if r.roitype.name in ("OVAL", "RECT") and len(c) < 3:
            continue
        area = _poly_area(c) if len(c) >= 3 else 0.0
        if area <= _MARKER_MAX_AREA:
            markers.append(c.mean(0).tolist())
            continue
        ann.ducts.append(Duct(float(c[:, 0].mean()), float(c[:, 1].mean()), area, c))
    ann.markers = np.asarray(markers, dtype=np.float64).reshape(-1, 2)
    return ann


# --------------------------------------------------------------------------- CSVs
def csv_units(df: pd.DataFrame) -> str:
    """'inch' or 'px'. Inch-calibrated files have areas ~1e-5 and coordinates < ~25."""
    a = pd.to_numeric(df["Area"], errors="coerce")
    a = a[a > 0]
    if len(a) and a.median() < 0.01:
        return "inch"
    if pd.to_numeric(df["X"], errors="coerce").max() < 30:
        return "inch"
    return "px"


def read_csv(path: Path) -> DuctAnnotation:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    ann = DuctAnnotation(source=path.name, kind="csv")
    units = csv_units(df)
    s = DPI if units == "inch" else 1.0
    a = pd.to_numeric(df["Area"], errors="coerce").to_numpy() * s * s
    x = pd.to_numeric(df["X"], errors="coerce").to_numpy() * s
    y = pd.to_numeric(df["Y"], errors="coerce").to_numpy() * s
    ok = np.isfinite(a) & np.isfinite(x) & np.isfinite(y)
    nocentroid = ok & (a > 0) & (x == 0) & (y == 0)
    if nocentroid.any():
        ann.note = f"{int(nocentroid.sum())} duct rows have X=Y=0 (centroid not measured)"
    mk = ok & (a <= _MARKER_MAX_AREA)
    ann.markers = np.stack([x[mk], y[mk]], 1)
    mean = pd.to_numeric(df.get("Mean", pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy()
    keep = ok & ~mk & ~nocentroid
    for xi, yi, ai, mi in zip(x[keep], y[keep], a[keep], mean[keep]):
        ann.ducts.append(Duct(float(xi), float(yi), float(ai), None, float(mi)))
    ann.note = (ann.note + f" units={units}").strip()
    return ann


def circle_radius(area_px: float) -> float:
    return math.sqrt(area_px / math.pi)


# --------------------------------------------------------------------------- .pos
@dataclass
class PosFile:
    path: Path
    dpi: float
    boundaries: list[list[tuple[float, float]]]   # px
    pith: tuple[float, float] | None              # px
    header: dict
    gaps: list[tuple[float, float]] = field(default_factory=list)  # gap points (px), in pairs


def read_pos(path: Path) -> PosFile:
    dpi, pith, header, bounds, gaps = DPI, None, {}, [], []
    lines = path.read_text(errors="replace").splitlines()
    for ln in lines:
        if ln.startswith("#DPI"):
            try:
                dpi = float(ln.split()[1])
            except (IndexError, ValueError):
                pass
    pxmm = dpi / 25.4
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            for kv in s.lstrip("#C ").split(";"):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    header[k.strip()] = v.strip()
            continue
        if s.startswith("SCALE"):
            continue
        s = s.split("#")[0].strip()              # inline comments, e.g. "#%gap"
        if s.startswith("D"):                    # gap (crack) marker pair
            try:
                gx, gy = map(float, s[1:].split()[0].split(",")[:2])
                gaps.append((gx * pxmm, gy * pxmm))
            except ValueError:
                pass
            continue
        pts = []
        for tok in s.split():
            try:
                xx, yy = map(float, tok.split(",")[:2])
            except ValueError:
                continue
            pts.append((xx * pxmm, yy * pxmm))
        if pts:
            bounds.append(pts)
    if "PithCoordinates" in header:
        try:
            px, py = map(float, header["PithCoordinates"].split(","))
            pith = (px * pxmm, py * pxmm)
        except ValueError:
            pass
    return PosFile(path, dpi, bounds, pith, header, gaps)


def intensity_agreement(ann: DuctAnnotation, gray: np.ndarray) -> float:
    """Pearson r between ImageJ's recorded duct 'Mean' and the mean of `gray` (our scan)
    inside the same circle. High (> ~0.6) => the CSV is in this scan's pixel frame."""
    H, W = gray.shape
    rec, ours = [], []
    for d in ann.ducts:
        if d.mean is None or not np.isfinite(d.mean):
            continue
        r = max(circle_radius(d.area_px), 1.5)
        x0, x1 = int(d.cx - r), int(d.cx + r) + 1
        y0, y1 = int(d.cy - r), int(d.cy + r) + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m = (xx - d.cx) ** 2 + (yy - d.cy) ** 2 <= r * r
        rec.append(d.mean); ours.append(float(gray[y0:y1, x0:x1][m].mean()))
    if len(rec) < 5 or np.std(rec) == 0:
        return float("nan")
    return float(np.corrcoef(rec, ours)[0, 1])


def marker_alignment(markers: np.ndarray, pos: PosFile) -> float:
    """Median |dx| (px) from each ring marker to the nearest .pos boundary point.

    Small (< ~25 px) means the annotation is in the same pixel frame as the full scan.
    """
    if len(markers) == 0 or not pos.boundaries:
        return float("nan")
    bx = np.array([p[0] for b in pos.boundaries for p in b])
    d = np.abs(markers[:, :1] - bx[None, :]).min(1)
    return float(np.median(d))
