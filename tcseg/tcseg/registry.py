"""Match scans, CooRecorder files and duct annotations per core and choose label sources.

usage: python -m tcseg.registry --raw DATA/raw --out DATA/processed

Writes OUT/registry.json (full records incl. duct geometry), OUT/manifest.csv (one row per
core) and OUT/EXCLUDED.md (every core and file left out, with the reason).

Selection rules (agreed 2026-11-19)
-----------------------------------
* Scan: the core's .tif/.tiff, excluding `*_label.tif` (annotations burned into pixels).
* Rings: the core's .pos file with the most boundaries.
* Name rules, applied to the CSVs and RoiSets of a core separately:
    - ambiguous names (closeToPith, reconstructed, _end<N>, .xlsx exports): every file of
      that kind for the core is excluded;
    - multi-part annotations (part1 + part2 ..., or a lone part3 / part2-3 / part4_end):
      every file of that kind for the core is excluded;
    - overlapping versions (e.g. `partial1` vs full, `part1` vs `part1_19rings`):
      only the file with the most valid ducts is kept. Files are never merged.
* Manual picks in OVERRIDES win over the rules above.
* Ducts: the RoiSet if one survives (exact outlines); otherwise the CSV, drawn as circles
  of the measured area. Rows with Area == 0 (or a few px) are ring-boundary clicks, not
  ducts: they are kept as markers to find the annotated extent. A source is rejected if
    - its ducts fall outside the scan,
    - its recorded duct intensities do not match this scan (CSV in another pixel frame),
    - most rows have no centroid (X = Y = 0), or
    - a RoiSet holds far fewer ducts than the CSV (incomplete export).
* A core is used only if it has a scan and a surviving duct source.
* Extent: background is only asserted inside the annotated stretch (see labels.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile

from .annotations import (DuctAnnotation, intensity_agreement, marker_alignment,
                          read_csv, read_pos, read_roi_zip)
from .io import load_rgb

MIN_INTENSITY_R = 0.5
MIN_ROI_FRACTION = 0.5          # RoiSet with < this x CSV duct count = incomplete export

# manual picks: core -> {kind: substring of the file name to keep}
OVERRIDES = {
    "PLS0203A": {"roi": "RoiSet_PLS0203A_asn", "csv": "PLS0203A_asn"},
    "PLS0206A": {"roi": "RoiSet_PLS0206A_MosaicJstitch_bsl", "csv": "PLS0206A_MosaicJstitch_bsl"},
}

# decisions from the overlay review (2026-11-19 / 11-27)
EXCLUDE_CORES = {
    "PCN1106A": "duct outlines offset from visible ducts and ring traces on the mount "
                "(annotation likely made on a differently stitched image)",
}
# ring traces too poor to supervise the ring head: ring label all ignore, duct label kept
RING_IGNORE_CORES = {
    "PBN1102A": "zigzag traces across rings",
    "PLN0406A": "steeply tilted rings, traces wander diagonally",
    "PMN0607A": "chaotic overlapping traces",
    "PMN0908A": "chaotic overlapping traces",
    "PLS0209A": "only 9% of boundaries traced",
    "PILApilot_p01_t11": "rough sample, only 9% of boundaries traced",
}

AMBIGUOUS_RE =re.compile(r"closeToPith|reconstructed|_end\d+", re.I)
PART_RE = re.compile(r"part(\d+(?:-\d+)?(?:_end)?)", re.I)   # not "partial"

SPECIES_BY_LETTER = {"L": "PILA", "M": "PIMO", "C": "PICO", "B": "PIBA", "A": "PIAL"}

_ID_PATTERNS = [
    r"(SphinxCamp\d+_t\d+_PICO_(?:live|dead))",
    r"((?:PILA|PIMO)p(?:i)?lo?t_p\d+_(?:t\d+|PICO\d+)(?:_core[AB])?)",
    r"(P[A-Z]{2}\d{4}[AB]?)",
]


def core_id(name: str) -> str | None:
    name = Path(name).name.lstrip(".")
    name = re.sub(r"^(Results_|RoiSet_)\.?", "", name)
    for pat in _ID_PATTERNS:
        m = re.search(pat, name)
        if m:
            cid = m.group(1).replace("PILAplot", "PILApilot").replace("PIMOplot", "PIMOpilot")
            if re.fullmatch(r"P[A-Z]{2}\d{4}", cid):
                cid += "A"                          # e.g. PLN0203 / PLN0210 -> ...A
            return cid
    return None


def species(cid: str) -> str | None:
    if "PICO" in cid:                               # PIMOpilot_p02_PICO16, SphinxCamp*_PICO_*
        return "PICO"
    m = re.match(r"(PILA|PIMO|PIAL|PIBA)", cid)
    if m:
        return m.group(1)
    m = re.match(r"P([LMCBA])[A-Z]\d{4}", cid)
    return SPECIES_BY_LETTER[m.group(1)] if m else None


def tree_id(cid: str) -> str:
    """Cores A/B of one tree share a tree id, so they always land in the same split."""
    return re.sub(r"(_core[AB]|(?<=\d{4})[AB])$", "", cid)


def discover(raw: Path):
    cores: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    unmatched, skipped = [], []
    for p in sorted(raw.rglob("*")):
        if not p.is_file() or "__MACOSX" in p.parts or p.name.startswith("._") or p.name == ".DS_Store":
            continue
        cid = core_id(p.name)
        if cid is None:
            unmatched.append(p.name)
            continue
        suf, low = p.suffix.lower(), p.name.lower()
        if suf in (".tif", ".tiff"):
            if "_label" in p.stem.lower():
                skipped.append((cid, p.name, "scan with annotations burned in (_label)"))
                continue
            cores[cid]["tif"].append(p)
        elif suf == ".pos":
            cores[cid]["pos"].append(p)
        elif suf == ".zip" and "roiset" in low:
            cores[cid]["roi"].append(p)
        elif suf == ".csv":
            cores[cid]["csv"].append(p)
        elif ".csv" in low:                         # e.g. *.csv.xlsx exports
            cores[cid]["csv_other"].append(p)
        else:
            unmatched.append(p.name)
    return cores, unmatched, skipped


def name_rules(paths: list[Path], others: list[Path], override: str | None):
    """Apply the name-based rules to one kind of annotation file of one core.

    Returns (candidates, excluded[(name, reason)]).
    """
    if override:
        keep = [p for p in paths if override in p.name]
        if keep:
            return keep, [(p.name, f"manual pick: using the {override} file") for p in paths if p not in keep] + \
                [(p.name, "non-CSV export") for p in others]
    excl = [(p.name, "non-CSV export (ambiguous)") for p in others]
    amb = [p for p in paths + others if AMBIGUOUS_RE.search(p.name) or p in others]
    if amb:
        names = ", ".join(p.name for p in amb)
        return [], excl + [(p.name, "ambiguous name" if p in amb else f"core has ambiguous file(s): {names}")
                           for p in paths]
    tokens = {m.group(1).lower() for p in paths for m in [PART_RE.search(p.name)] if m}
    if len(tokens) >= 2 or any(t != "1" for t in tokens):
        return [], excl + [(p.name, f"multi-part annotation (parts: {', '.join(sorted(tokens))})") for p in paths]
    return list(paths), excl


def tif_shape(p: Path) -> tuple[int, int]:
    with tifffile.TiffFile(p) as t:
        s = t.pages[0].shape
    return int(s[0]), int(s[1])


def _in_bounds(ann: DuctAnnotation, H: int, W: int) -> float:
    if not ann.ducts:
        return 0.0
    c = np.array([[d.cx, d.cy] for d in ann.ducts])
    return float(((c[:, 0] >= 0) & (c[:, 0] < W) & (c[:, 1] >= 0) & (c[:, 1] < H)).mean())


def build(raw: Path):
    found, unmatched, skipped = discover(raw)
    reg = []
    for cid, f in sorted(found.items()):
        rec = {"core": cid, "species": species(cid), "tree": tree_id(cid), "include": False,
               "exclude_reason": None, "tif": None, "H": None, "W": None, "pos": None,
               "n_pos_bounds": 0, "pith": None, "bark_side": None, "duct_source": None,
               "duct_kind": None, "marker_source": None, "n_ducts": 0, "annot_side": None,
               "extent_x": None, "marker_pos_dx": None, "n_markers": 0,
               "rejected": [s[1:] for s in skipped if s[0] == cid], "notes": []}
        tifs = sorted(f["tif"], key=lambda p: (p.suffix != ".tif", len(p.name)))
        if tifs:
            rec["tif"] = str(tifs[0].resolve()); rec["H"], rec["W"] = tif_shape(tifs[0])
            for t in tifs[1:]:
                rec["rejected"].append((t.name, f"second scan; using {tifs[0].name}"))
        pos = None
        if f["pos"]:
            cands = [read_pos(p) for p in f["pos"]]
            pos = max(cands, key=lambda q: len(q.boundaries))
            rec["pos"] = str(pos.path.resolve()); rec["n_pos_bounds"] = len(pos.boundaries)
            rec["pith"] = pos.pith
            for q in cands:
                if q is not pos:
                    rec["rejected"].append((q.path.name, f"fewer ring boundaries than {pos.path.name}"))
        if pos is not None and pos.boundaries:
            # CooRecorder measures from the bark inward: first boundary is at the bark end
            x_first, x_last = pos.boundaries[0][0][0], pos.boundaries[-1][0][0]
            rec["bark_side"] = "left" if x_first < x_last else "right"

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

        ov = OVERRIDES.get(cid, {})

        # ---- CSVs: name rules, then validity checks, then keep the largest
        cand, excl = name_rules(f["csv"], f["csv_other"], ov.get("csv"))
        rec["rejected"] += excl
        csvs = []
        for p in cand:
            try:
                a = read_csv(p)
            except Exception as e:                       # malformed export
                rec["rejected"].append((p.name, f"unreadable CSV ({type(e).__name__})")); continue
            m = re.search(r"(\d+) duct rows have X=Y=0", a.note)
            if m and int(m.group(1)) > len(a.ducts):
                rec["rejected"].append((p.name, f"{m.group(1)} ducts have no centroid (X=Y=0)")); continue
            why = check(a)
            if why:
                rec["rejected"].append((p.name, why)); continue
            rec["notes"].append(f"{p.name}: {a.note.strip()}")
            csvs.append(a)
        csvs.sort(key=lambda a: -len(a.ducts))
        csv_ann = csvs[0] if csvs else None
        for a in csvs[1:]:
            rec["rejected"].append((a.source, f"overlaps larger file {csv_ann.source} "
                                              f"({len(a.ducts)} vs {len(csv_ann.ducts)} ducts)"))

        # ---- RoiSets: same rules
        cand, excl = name_rules(f["roi"], [], ov.get("roi"))
        rec["rejected"] += excl
        rois = []
        for p in cand:
            try:
                a = read_roi_zip(p)
            except Exception as e:
                rec["rejected"].append((p.name, f"unreadable RoiSet ({type(e).__name__})")); continue
            why = check(a)
            if why is None and csv_ann and len(a.ducts) < MIN_ROI_FRACTION * len(csv_ann.ducts):
                why = f"incomplete RoiSet ({len(a.ducts)} ducts vs {len(csv_ann.ducts)} in CSV)"
            (rec["rejected"].append((p.name, why)) if why else rois.append(a))
        rois.sort(key=lambda a: -len(a.ducts))
        for a in rois[1:]:
            rec["rejected"].append((a.source, f"overlaps larger file {rois[0].source} "
                                              f"({len(a.ducts)} vs {len(rois[0].ducts)} ducts)"))

        chosen = rois[0] if rois else csv_ann
        if chosen is not None:
            rec["marker_source"] = chosen.source
            if chosen.kind == "roi" and len(chosen.markers) < 3 and csv_ann is not None:
                chosen.markers = csv_ann.markers           # RoiSet saved without the points
                rec["marker_source"] = csv_ann.source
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
            if pos is None:
                rec["notes"].append("no .pos file: ring label is all ignore")
            rec["_ann"] = chosen

        rec["ring_ignore"] = RING_IGNORE_CORES.get(cid)
        if cid in EXCLUDE_CORES:
            rec["exclude_reason"] = f"manual exclusion: {EXCLUDE_CORES[cid]}"
        elif rec["tif"] is None:
            rec["exclude_reason"] = "no scan (.tif) for this core"
        elif chosen is None:
            had = f["csv"] or f["roi"] or f["csv_other"]
            rec["exclude_reason"] = ("no usable duct annotation (see file reasons)" if had
                                     else "no duct annotation (scan/.pos only)")
        else:
            rec["include"] = True
        reg.append(rec)
    return reg, unmatched


MANIFEST_COLS = ["core", "species", "tree", "include", "exclude_reason", "ring_ignore", "duct_kind",
                 "duct_source", "marker_source", "n_ducts", "n_markers", "n_pos_bounds",
                 "marker_pos_dx", "annot_side", "bark_side", "extent_x", "H", "W", "tif", "pos"]


def save(reg: list[dict], unmatched: list[str], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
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
    (out / "registry.json").write_text(json.dumps(js, indent=1))

    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, MANIFEST_COLS, extrasaction="ignore")
        w.writeheader()
        for r in reg:
            w.writerow({k: (Path(r[k]).name if k in ("tif", "pos") and r[k] else r[k]) for k in MANIFEST_COLS})

    inc = [r for r in reg if r["include"]]
    exc = [r for r in reg if not r["include"]]
    L = ["# Excluded data", "",
         "Generated by `python -m tcseg.registry`. Rules are in the module docstring.", "",
         f"**{len(inc)} cores used** ({sum(r['duct_kind'] == 'roi' for r in inc)} with ROI outlines, "
         f"{sum(r['duct_kind'] == 'csv' for r in inc)} with CSV circles), **{len(exc)} cores excluded**.", "",
         "## Cores excluded", "", "| core | species | reason | files and reasons |", "|---|---|---|---|"]
    for r in exc:
        files = "<br>".join(f"`{n}`: {why}" for n, why in r["rejected"]) or "-"
        L.append(f"| {r['core']} | {r['species'] or '-'} | {r['exclude_reason']} | {files} |")
    L += ["", "## Files excluded from cores that are used", "", "| core | file | reason |", "|---|---|---|"]
    for r in inc:
        for n, why in r["rejected"]:
            L.append(f"| {r['core']} | `{n}` | {why} |")
    L += ["", "## Cores used for ducts only (ring label all ignore)", "", "| core | reason |", "|---|---|"]
    L += [f"| {r['core']} | {r['ring_ignore']} |" for r in inc if r.get("ring_ignore")]
    L += ["", "## Files not matched to any core", ""] + [f"- `{n}`" for n in unmatched or ["(none)"]]
    (out / "EXCLUDED.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    a = ap.parse_args()
    reg, unmatched = build(a.raw)
    save(reg, unmatched, a.out)
    print(f"{'core':34s} {'sp':4s} {'HxW':>12s} pos  ducts kind mk  extent_x side  bark  mk-pos-dx")
    for r in reg:
        hw = f"{r['H']}x{r['W']}" if r["H"] else "-"
        ex = f"{r['extent_x']:.0f}" if r["extent_x"] is not None else "-"
        flag = "" if r["include"] else f"   EXCLUDED: {r['exclude_reason']}"
        print(f"{r['core']:34s} {r['species'] or '-':4s} {hw:>12s} {r['n_pos_bounds']:3d} {r['n_ducts']:5d} "
              f"{r['duct_kind'] or '-':4s} {r['n_markers']:3d} {ex:>8s} {r['annot_side'] or '-':5s} "
              f"{r['bark_side'] or '-':5s} {r['marker_pos_dx']}{flag}")
        for n, why in r["rejected"]:
            print(f"    rejected  {n}: {why}")
        for x in r["notes"]:
            print(f"    note      {x}")
    inc = [r for r in reg if r["include"]]
    print(f"\ncores found {len(reg)} | used {len(inc)} (roi {sum(r['duct_kind'] == 'roi' for r in inc)}, "
          f"csv {sum(r['duct_kind'] == 'csv' for r in inc)}) | used without .pos {sum(not r['pos'] for r in inc)}")
    print(f"wrote {a.out / 'registry.json'}, {a.out / 'manifest.csv'}, {a.out / 'EXCLUDED.md'}")


if __name__ == "__main__":
    main()
