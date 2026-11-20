"""Match scans, CooRecorder files and duct annotations per core and choose label sources.

usage: python -m tcseg.registry --raw data/raw --out data/processed/registry.json

Rules
-----
* Scan: the core's .tif/.tiff, excluding `*_label.tif` (annotations burned into pixels).
* Rings: the core's .pos file with the most boundaries.
* Ducts: the RoiSet zip if one exists (exact outlines, pixel units); otherwise every CSV
  for the core, merged (duplicates within DEDUP_PX removed); ducts drawn as circles of
  the measured area. A source is rejected if
    - its ducts fall outside the scan, or
    - its ring markers do not line up with the .pos boundaries (different pixel frame,
      e.g. coordinates measured on a cropped "part" image), or
    - a RoiSet holds far fewer ducts than the CSV (incomplete export).
* Extent: ducts are annotated from the bark end up to the ring at the marker farthest
  from the bark. Everything past it is unlabelled (ignore), not background.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import tifffile

from .annotations import (DuctAnnotation, intensity_agreement, marker_alignment,
                          read_csv, read_pos, read_roi_zip)
from .io import load_rgb

MIN_INTENSITY_R = 0.5
DEDUP_PX = 6.0

_ID_PATTERNS = [
    r"(SphinxCamp\d+_t\d+_PICO_(?:live|dead))",
    r"((?:PILA|PIMO)p(?:i)?lo?t_p\d+_(?:t\d+|PICO\d+)(?:_core[AB])?)",
    r"(P[A-Z]{2}\d{4}[AB]?)",
]


def core_id(name: str) -> str | None:
    name = Path(name).name.lstrip(".")
    name = re.sub(r"^(Results_|RoiSet_)", "", name)
    for pat in _ID_PATTERNS:
        m = re.search(pat, name)
        if m:
            cid = m.group(1).replace("PILAplot", "PILApilot").replace("PIMOplot", "PIMOpilot")
            if re.fullmatch(r"P[A-Z]{2}\d{4}", cid):
                cid += "A"                          # e.g. PLN0203 / PLN0210 -> ...A
            return cid
    return None


def discover(raw: Path) -> dict[str, dict[str, list[Path]]]:
    cores: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for p in raw.rglob("*"):
        if not p.is_file() or "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        cid = core_id(p.name)
        if cid is None:
            continue
        suf = p.suffix.lower()
        if suf in (".tif", ".tiff"):
            if "_label" in p.stem.lower():
                continue
            cores[cid]["tif"].append(p)
        elif suf == ".pos":
            cores[cid]["pos"].append(p)
        elif suf == ".zip" and "roiset" in p.name.lower():
            cores[cid]["roi"].append(p)
        elif suf == ".csv":
            cores[cid]["csv"].append(p)
    return cores


def tif_shape(p: Path) -> tuple[int, int]:
    with tifffile.TiffFile(p) as t:
        s = t.pages[0].shape
    return int(s[0]), int(s[1])


def _in_bounds(ann: DuctAnnotation, H: int, W: int) -> float:
    if not ann.ducts:
        return 0.0
    c = np.array([[d.cx, d.cy] for d in ann.ducts])
    return float(((c[:, 0] >= 0) & (c[:, 0] < W) & (c[:, 1] >= 0) & (c[:, 1] < H)).mean())


def _merge(anns: list[DuctAnnotation]) -> DuctAnnotation:
    out = DuctAnnotation(source="+".join(a.source for a in anns), kind="csv")
    cs = np.zeros((0, 2))
    for a in anns:
        for d in a.ducts:
            if len(cs) and np.hypot(*(cs - [d.cx, d.cy]).T).min() < DEDUP_PX:
                continue
            out.ducts.append(d)
            cs = np.vstack([cs, [d.cx, d.cy]])
    out.markers = np.vstack([a.markers for a in anns]) if anns else out.markers
    return out


def build(raw: Path) -> list[dict]:
    reg = []
    for cid, f in sorted(discover(raw).items()):
        rec = {"core": cid, "tif": None, "H": None, "W": None, "pos": None, "n_pos_bounds": 0,
               "pith": None, "bark_side": None, "duct_source": None, "duct_kind": None,
               "n_ducts": 0, "annot_side": None, "extent_x": None, "marker_pos_dx": None, "n_markers": 0, "rejected": [], "notes": []}
        tifs = sorted(f["tif"], key=lambda p: (p.suffix != ".tif", len(p.name)))
        if tifs:
            rec["tif"] = str(tifs[0].resolve()); rec["H"], rec["W"] = tif_shape(tifs[0])
            if len(tifs) > 1:
                rec["notes"].append(f"{len(tifs)} scans; using {tifs[0].name}")
        pos = None
        if f["pos"]:
            cands = [read_pos(p) for p in f["pos"]]
            pos = max(cands, key=lambda q: len(q.boundaries))
            rec["pos"] = str(pos.path.resolve()); rec["n_pos_bounds"] = len(pos.boundaries)
            rec["pith"] = pos.pith
        if pos is not None and pos.boundaries:
            # CooRecorder measures from the bark inward: first boundary is at the bark end
            x_first, x_last = pos.boundaries[0][0][0], pos.boundaries[-1][0][0]
            rec["bark_side"] = "left" if x_first < x_last else "right"

        # ---- duct annotation candidates
        gray = {}

        def scan_gray():
            if "g" not in gray:
                gray["g"] = load_rgb(rec["tif"]).astype(np.float32).mean(2)
            return gray["g"]

        def check(ann: DuctAnnotation) -> str | None:
            if not ann.ducts:
                return "no ducts"
            if rec["W"] is None:
                return "no scan"
            if _in_bounds(ann, rec["H"], rec["W"]) < 0.98:
                return "ducts outside scan"
            if ann.kind == "csv":
                r = intensity_agreement(ann, scan_gray())
                ann.note += f" intensity_r={r:.2f}"
                if np.isfinite(r) and r < MIN_INTENSITY_R:
                    return f"recorded duct intensities do not match this scan (r={r:.2f})"
            return None

        csvs = []
        for p in f["csv"]:
            a = read_csv(p)
            m = re.search(r"(\d+) duct rows have X=Y=0", a.note)
            if m and int(m.group(1)) > len(a.ducts):
                rec["rejected"].append(f"{p.name}: {m.group(1)} ducts have no centroid (X=Y=0)")
                continue
            why = check(a)
            (rec["rejected"].append(f"{p.name}: {why}") if why else csvs.append(a))
            if not why:
                rec["notes"].append(f"{p.name}: {a.note.strip()}")
        csv_ann = _merge(sorted(csvs, key=lambda a: -len(a.ducts))) if csvs else None

        rois = []
        for p in f["roi"]:
            a = read_roi_zip(p)
            why = check(a)
            if why is None and csv_ann and len(a.ducts) < 0.5 * len(csv_ann.ducts):
                why = f"incomplete RoiSet ({len(a.ducts)} ducts vs {len(csv_ann.ducts)} in CSV)"
            (rec["rejected"].append(f"{p.name}: {why}") if why else rois.append(a))

        chosen = max(rois, key=lambda a: len(a.ducts)) if rois else csv_ann
        if chosen is not None:
            if chosen.kind == "roi" and len(chosen.markers) < 3 and csv_ann is not None:
                chosen.markers = csv_ann.markers           # RoiSet saved without the points
            rec["duct_source"] = chosen.source; rec["duct_kind"] = chosen.kind
            rec["n_ducts"] = len(chosen.ducts); rec["n_markers"] = int(len(chosen.markers))
            if pos is not None and len(chosen.markers):
                rec["marker_pos_dx"] = round(marker_alignment(chosen.markers, pos), 1)
            # annotated stretch: from the scan end the annotation starts at, out to the
            # farthest marker or duct (independent of whether that end is bark or pith)
            xs = np.concatenate([chosen.markers[:, 0], [d.cx for d in chosen.ducts]])
            left = xs.min() < rec["W"] - xs.max()
            rec["annot_side"] = "left" if left else "right"
            rec["extent_x"] = float(xs.max() if left else xs.min())
            if len(chosen.markers) < 3:
                rec["notes"].append(f"only {len(chosen.markers)} ring markers: extent from ducts")
            rec["_ann"] = chosen
        reg.append(rec)
    return reg


def save(reg: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    js = []
    for r in reg:
        r = dict(r)
        ann = r.pop("_ann", None)
        if ann is not None:
            r["ducts"] = [{"cx": d.cx, "cy": d.cy, "area_px": d.area_px,
                           "polygon": None if d.polygon is None else np.round(d.polygon, 1).tolist()}
                          for d in ann.ducts]
            r["markers"] = np.round(ann.markers, 1).tolist()
        js.append(r)
    out.write_text(json.dumps(js, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/registry.json"))
    a = ap.parse_args()
    reg = build(a.raw)
    save(reg, a.out)
    print(f"{'core':34s} {'HxW':>12s} pos  ducts kind mk  extent_x side  bark  mk-pos-dx")
    for r in reg:
        hw = f"{r['H']}x{r['W']}" if r["H"] else "-"
        ex = f"{r['extent_x']:.0f}" if r["extent_x"] is not None else "-"
        print(f"{r['core']:34s} {hw:>12s} {r['n_pos_bounds']:3d} {r['n_ducts']:5d} "
              f"{r['duct_kind'] or '-':4s} {r['n_markers']:3d} {ex:>8s} {r['annot_side'] or '-':5s} {r['bark_side'] or '-':5s} {r['marker_pos_dx']}")
        for x in r["rejected"]:
            print(f"    rejected  {x}")
        if r.get("_ann") is not None and r["duct_kind"] == "csv":
            print(f"    csv       {r['_ann'].source}")
        for x in r["notes"]:
            print(f"    note      {x}")
    n = lambda k: sum(1 for r in reg if k(r))
    print(f"\ncores {len(reg)} | with scan {n(lambda r: r['tif'])} | rings (pos+scan) "
          f"{n(lambda r: r['tif'] and r['pos'])} | ducts {n(lambda r: r['duct_source'])} "
          f"(roi {n(lambda r: r['duct_kind'] == 'roi')}, csv {n(lambda r: r['duct_kind'] == 'csv')})")


if __name__ == "__main__":
    main()
