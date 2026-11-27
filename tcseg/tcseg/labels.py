"""Build per-core training arrays from the registry and the traced ring labels.

usage: python -m tcseg.labels --registry data/processed/registry.json \
           --rings data/processed/rings --out data/processed/cores

OUT/<core>/
  image.npy   uint8 (H, W, 3)
  duct.npy    uint8 (H, W): 1 duct | 0 background | 255 ignore
  ring.npy    uint8 (H, W): 1 boundary | 0 background | 255 ignore
  meta.json
  qa.png      downsampled overlay of the labelled stretch (orange duct, green ring, grey ignore)

Duct label
----------
Annotators covered a run of rings (often the first ~20) and marked each boundary with a point.
Background (0) is only asserted *between the first and last marked boundary*. Each end of
that stretch follows the traced ring boundary through the end marker (rings are tilted and
curved, so a vertical cut would mislabel ducts near the end). If no trace matches, the cut
is vertical and moved CUT_MARGIN px inward. Annotated ducts are 1 wherever they are.
CSV-only ducts are circles of the measured area with a RIM px ignore band around them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .annotations import circle_radius, read_pos
from .io import load_rgb

CUT_MARGIN = 150      # px, used when the end boundary has no usable trace
MATCH_PX = 20         # marker-to-trace distance to accept a trace as "this boundary"
RIM = 2               # px ignore band around CSV circles
GAP_PAD = 30          # px ignore padding around CooRecorder gaps (cracks)


def _trace_for_marker(m, traces):
    """Traced boundary passing within MATCH_PX of marker m, as x(y) for every row."""
    best, bd = None, MATCH_PX
    for t in traces:
        if t["status"] == "missing" or len(t["trace_xy_px"]) < 30:
            continue
        p = np.asarray(t["trace_xy_px"], float)
        d = np.hypot(p[:, 0] - m[0], p[:, 1] - m[1]).min()
        if d < bd:
            best, bd = p, d
    return best


def _cut_x(m, trace, H, inward_sign):
    """Per-row x of the stretch end through marker m. inward_sign: +1 = known side is x > cut."""
    if trace is None:
        return np.full(H, m[0] + inward_sign * CUT_MARGIN)
    p = trace[np.argsort(trace[:, 1])]
    ys, idx = np.unique(p[:, 1].astype(int), return_index=True)
    xs = p[idx, 0]
    rows = np.arange(H)
    x = np.interp(rows, ys, xs)                 # holds the end values beyond the trace
    # beyond the traced rows the boundary is unknown: back off so we stay inside the stretch
    out = (rows < ys.min()) | (rows > ys.max())
    x[out] += inward_sign * CUT_MARGIN
    return x


def duct_label(rec, traces, H, W):
    lab = np.full((H, W), 255, np.uint8)
    mk = np.asarray(rec["markers"], float).reshape(-1, 2)
    left = rec["annot_side"] == "left"
    info = {}
    if len(mk) >= 2:
        order = np.argsort(mk[:, 0])
        m_lo, m_hi = mk[order[0]], mk[order[-1]]
        t_lo, t_hi = _trace_for_marker(m_lo, traces), _trace_for_marker(m_hi, traces)
        lo = _cut_x(m_lo, t_lo, H, +1)
        hi = _cut_x(m_hi, t_hi, H, -1)
        info = {"cut_lo": "trace" if t_lo is not None else "vertical",
                "cut_hi": "trace" if t_hi is not None else "vertical",
                "x_lo": float(m_lo[0]), "x_hi": float(m_hi[0])}
    else:   # no usable markers: from the annotated scan end to the farthest duct
        xs = np.array([d["cx"] for d in rec["ducts"]])
        lo = np.full(H, 0.0 if left else xs.min() + CUT_MARGIN)
        hi = np.full(H, xs.max() - CUT_MARGIN if left else W - 1.0)
        info = {"cut_lo": "ducts", "cut_hi": "ducts"}
    cols = np.arange(W)[None, :]
    lab[(cols >= lo[:, None]) & (cols <= hi[:, None])] = 0

    rim = np.zeros((H, W), np.uint8)
    duct = np.zeros((H, W), np.uint8)
    for d in rec["ducts"]:
        if d["polygon"] is not None and len(d["polygon"]) >= 3:
            cv2.fillPoly(duct, [np.round(np.asarray(d["polygon"])).astype(np.int32)], 1)
        else:
            r = circle_radius(d["area_px"])
            c = (int(round(d["cx"])), int(round(d["cy"])))
            cv2.circle(rim, c, int(round(r + RIM)), 1, -1)
            cv2.circle(duct, c, max(int(round(r - RIM)), 1), 1, -1)
    lab[rim > 0] = 255
    lab[duct > 0] = 1
    return lab, info


def ring_label(rec, rings_dir: Path, H, W):
    p = rings_dir / rec["core"] / f"{rec['core']}_ring_label.png"
    if not p.exists():
        return None, []
    lab = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    assert lab.shape == (H, W), (lab.shape, H, W)
    pos = read_pos(Path(rec["pos"]))
    g = pos.gaps
    for a, b in zip(g[0::2], g[1::2]):           # gap points come in (start, end) pairs
        x0, x1 = sorted([a[0], b[0]])
        lab[:, max(int(x0) - GAP_PAD, 0):int(x1) + GAP_PAD] = 255
    tj = rings_dir / rec["core"] / f"{rec['core']}_ring_traces.json"
    traces = json.loads(tj.read_text())["boundaries"] if tj.exists() else []
    return lab, traces


def qa_image(img, duct, ring, x0, x1, scale=0.25):
    v = img[:, x0:x1].astype(np.float32)
    d, r = duct[:, x0:x1], ring[:, x0:x1]
    v[d == 255] = v[d == 255] * 0.55 + 70
    v[r == 1] = (40, 200, 70)
    v[d == 1] = (255, 120, 0)
    v = cv2.resize(v.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # wrap into rows of ~2500 px for viewing
    w = 2500
    rows = [v[:, i:i + w] for i in range(0, v.shape[1], w)]
    rows = [np.pad(x, ((0, 6), (0, w - x.shape[1]), (0, 0)), constant_values=255) for x in rows]
    return np.vstack(rows)


def build_core(rec, rings_dir: Path, out: Path):
    H, W = rec["H"], rec["W"]
    d = out / rec["core"]
    d.mkdir(parents=True, exist_ok=True)
    img = load_rgb(rec["tif"])
    assert img.shape[:2] == (H, W)
    np.save(d / "image.npy", img)

    ring, traces = (ring_label(rec, rings_dir, H, W) if rec["pos"] else (None, []))
    if ring is None:
        ring = np.full((H, W), 255, np.uint8)
    if rec.get("ring_ignore"):
        # traces too poor to trust: no ring supervision, and duct-extent cuts fall back to vertical
        ring = np.full((H, W), 255, np.uint8)
        traces = []
    np.save(d / "ring.npy", ring)

    meta = {k: rec.get(k) for k in ("core", "H", "W", "tif", "pos", "duct_source", "duct_kind",
                                    "n_ducts", "n_markers", "annot_side", "bark_side", "ring_ignore")}
    if rec.get("ducts"):
        duct, info = duct_label(rec, traces, H, W)
        meta.update(info)
    else:
        duct = np.full((H, W), 255, np.uint8)
    np.save(d / "duct.npy", duct)

    meta["duct_known_px"] = int((duct != 255).sum())
    meta["duct_pos_px"] = int((duct == 1).sum())
    meta["ring_known_px"] = int((ring != 255).sum())
    meta["ring_pos_px"] = int((ring == 1).sum())
    meta["has_duct"] = meta["duct_known_px"] > 0 and meta["duct_pos_px"] > 0
    meta["has_ring"] = meta["ring_pos_px"] > 0
    # duct object centroids for crop sampling
    meta["duct_centers"] = [[round(x["cx"]), round(x["cy"])] for x in rec.get("ducts") or []]
    (d / "meta.json").write_text(json.dumps(meta, indent=1))

    if meta["has_duct"]:
        cols = np.where((duct != 255).any(0))[0]
        x0, x1 = max(cols.min() - 600, 0), min(cols.max() + 600, W)
    else:
        x0, x1 = 0, min(W, 10000)
    cv2.imwrite(str(d / "qa.png"), cv2.cvtColor(qa_image(img, duct, ring, x0, x1), cv2.COLOR_RGB2BGR))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=Path, default=Path("data/processed/registry.json"))
    ap.add_argument("--rings", type=Path, default=Path("data/processed/rings"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/cores"))
    ap.add_argument("--cores", nargs="*")
    a = ap.parse_args()
    reg = [r for r in json.loads(a.registry.read_text()) if r["include"]]
    if a.cores:
        reg = [r for r in reg if r["core"] in a.cores]
    for r in reg:
        m = build_core(r, a.rings, a.out)
        print(f"{m['core']:28s} duct {'Y' if m['has_duct'] else '-'} "
              f"known={m['duct_known_px'] / 1e6:6.2f}Mpx pos={m['duct_pos_px']:7d} "
              f"cuts={m.get('cut_lo', '-')}/{m.get('cut_hi', '-')}   "
              f"ring {'Y' if m['has_ring'] else '-'} known={m['ring_known_px'] / 1e6:6.2f}Mpx", flush=True)


if __name__ == "__main__":
    main()
