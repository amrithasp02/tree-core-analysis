"""Why do predicted rings have gaps? Ring diagnosis + a completeness metric that ignore labels can't hide.

usage: python scripts/diagnose_rings.py --runs RUNS/random_unet_s0 RUNS/random_segformer_s0 \
           --out OUT_DIR [--focus PLN0201A] [--windows 3]

Step 1 (diagnosis)
  * training-label orientation: share of traced boundary length per angle bin (train cores)
  * ring recall by boundary angle on val+test: traced label points (label == 1) whose 3-px
    neighbourhood has prob >= 0.5. Angle = boundary tangent vs vertical (0 = vertical rings).
  * focus core: picture panels of the worst-gap windows: image + ring label (green = boundary,
    grey = ignore), then each model's raw ring probability as a heat map.
Step 2 (completeness)
  Every real ring boundary crosses the core and has a CooRecorder click. For each click on a
  val/test core: take the predicted ring mask (prob >= t) near the click, keep the connected
  pieces within FOUND_PX of it, and measure the share of the core's height they cover.
  Reported for t = 0.5 / 0.3 / 0.2 and for the training label itself (label == 1), so we can tell
  missing predictions from missing labels. Core height comes from the ring label's known rows
  around the click; ring-ignored cores (no usable band) are skipped.

Writes OUT_DIR/{summary.txt, boundaries.csv, <focus>_window<k>.jpg, <focus>_overview.jpg}.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage

from compare_runs import load_run
from infer_core import stitch
from tcseg.data import CoreStore
from tcseg.data.splits import load_split
from tcseg.train import _resolve

BINS = [0, 15, 30, 45, 60, 90]
THRESH = [0.5, 0.3, 0.2]
FOUND_PX = 10          # a predicted piece must come this close to the click
WIN = 400              # half-width of the analysis window around a click (px)


def angle_bin(theta):
    return np.clip(np.digitize(theta, BINS[1:-1]), 0, len(BINS) - 2)


def trace_angles(xy, k=8):
    """Tangent angle vs vertical (deg, 0..90) at each point of a polyline."""
    xy = np.asarray(xy, np.float64)
    if len(xy) < 3:
        return np.zeros(len(xy))
    i = np.arange(len(xy)); a = np.clip(i - k, 0, len(xy) - 1); b = np.clip(i + k, 0, len(xy) - 1)
    d = xy[b] - xy[a]
    return np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1]) + 1e-9))


def load_traces(rings_dir: Path, core: str):
    p = rings_dir / core / f"{core}_ring_traces.json"
    return json.loads(p.read_text())["boundaries"] if p.exists() else []


def band_from_pred(union, cx, half=600, pct=(2, 98), min_px=200):
    """Core top/bottom around column cx from where either model predicts ring boundaries.

    Ring boundaries cross the whole core, so the rows they occupy over a wide window (several
    rings) give the core's extent; percentiles drop stray fragments on the mount. Used because
    the tracer's band (band_at) sometimes swallows the mounting stick."""
    H, W = union.shape
    x0, x1 = max(cx - half, 0), min(cx + half, W)
    ys = np.nonzero(union[:, x0:x1])[0]
    if len(ys) < min_px:
        return None
    lo, hi = np.percentile(ys, pct)
    return int(lo), int(hi)


def band_at(ring, cx, half=150):
    """Top/bottom of the labelled core band around column cx (rows where the ring label is known).
    This is the tracer's core band; it can include the mount (see band_from_pred)."""
    H, W = ring.shape
    x0, x1 = max(cx - half, 0), min(cx + half, W)
    known = (np.asarray(ring[:, x0:x1]) != 255).any(1)
    rows = np.flatnonzero(known)
    return (int(rows[0]), int(rows[-1])) if len(rows) > 20 else None


def coverage(mask, cx, cy, top, bot):
    """Share of band rows covered by the mask pieces that come within FOUND_PX of the click."""
    H, W = mask.shape
    x0, x1 = max(cx - WIN, 0), min(cx + WIN, W)
    m = mask[top:bot + 1, x0:x1]
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return False, 0.0
    yy, xx = cy - top, cx - x0
    r = FOUND_PX
    patch = lab[max(yy - r, 0):yy + r + 1, max(xx - r, 0):xx + r + 1]
    ids = np.unique(patch[patch > 0])
    if len(ids) == 0:
        return False, 0.0
    rows = np.isin(lab, ids).any(1)
    return True, float(rows.mean())


def heat(prob):
    h = cv2.applyColorMap((np.clip(prob, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(h, cv2.COLOR_BGR2RGB)


def bar(text, w):
    b = np.full((30, w, 3), 255, np.uint8)
    cv2.putText(b, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return b


def label_panel(img, ring):
    v = img.astype(np.float32)
    ig = ring == 255
    v[ig] = v[ig] * 0.45 + 70
    v[ring == 1] = (40, 210, 60)
    return v.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--focus", default="PLN0201A")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--sets", nargs="+", default=["val", "test"], choices=["val", "test"],
                    help="cores to evaluate (default val + test; use --sets val to keep test untouched)")
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [Path(r) for r in a.runs]
    names = [r.name for r in runs]
    models = {r.name: load_run(r, dev) for r in runs}
    cfg = models[names[0]][1]
    processed = _resolve(cfg["data"]["processed"]); rings_dir = processed / "rings"
    split = load_split(_resolve(cfg["data"]["split"]))
    L = []
    log = lambda s="": (print(s, flush=True), L.append(s))
    binlab = [f"{BINS[i]}-{BINS[i + 1]}°" for i in range(len(BINS) - 1)]

    # ---- 1a. training-label orientation
    tot = np.zeros(len(BINS) - 1)
    for core in split["train"]:
        for b in load_traces(rings_dir, core):
            if b["status"] == "missing" or len(b["trace_xy_px"]) < 3:
                continue
            np.add.at(tot, angle_bin(trace_angles(b["trace_xy_px"])), 1)
    log("1a. TRAINING RING LABELS by boundary angle (share of traced length; 0° = vertical)")
    log("    " + "  ".join(f"{l:>8s}" for l in binlab))
    log("    " + "  ".join(f"{100 * v / tot.sum():7.1f}%" for v in tot))

    # ---- inference on val + test cores
    eval_cores = [c for s_ in a.sets for c in split[s_]]
    set_txt = "+".join(a.sets)
    store = CoreStore(processed, cores=eval_cores)
    rec = {n: np.zeros((2, len(BINS) - 1)) for n in names}       # [hits, total] per angle bin
    rows = []
    focus_probs = {}
    for core in eval_cores:
        c = store[core]
        img = np.asarray(c.image); ring = np.asarray(c.ring)
        traces = load_traces(rings_dir, core)
        ring_ignored = bool(c.meta.get("ring_ignore"))
        probs = {}
        for n in names:
            p, _ = stitch(models[n][0], img, dev)
            probs[n] = p[1].astype(np.float32)
        if core == a.focus:
            focus_probs = probs
        H, W = ring.shape
        # 1b. recall by angle on labelled trace points
        if not ring_ignored:
            for n in names:
                hit_map = ndimage.maximum_filter(probs[n] >= 0.5, size=7)
                for b in traces:
                    xy = np.asarray(b["trace_xy_px"], np.int64)
                    if b["status"] == "missing" or len(xy) < 3:
                        continue
                    ok = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
                    xy, th = xy[ok], trace_angles(b["trace_xy_px"])[ok]
                    lab1 = ring[xy[:, 1], xy[:, 0]] == 1
                    xy, th = xy[lab1], th[lab1]
                    bins = angle_bin(th)
                    np.add.at(rec[n][0], bins, hit_map[xy[:, 1], xy[:, 0]])
                    np.add.at(rec[n][1], bins, 1)
        # 2. completeness per click
        if ring_ignored:
            continue
        masks = {(n, t): probs[n] >= t for n in names for t in THRESH}
        gt = ring == 1
        union = np.maximum.reduce([probs[n] for n in names]) >= 0.3
        for b in traces:
            for (x, y) in b["cooRecorder_points_px"]:
                cx, cy = int(round(x)), int(round(y))
                if not (0 <= cx < W and 0 <= cy < H):
                    continue
                band_t = band_at(ring, cx)
                band_p = band_from_pred(union, cx)
                if band_t is None or band_p is None or not (band_p[0] <= cy <= band_p[1]):
                    continue
                row = {"core": core, "boundary": b["boundary"], "trace_status": b["status"], "x": cx, "y": cy,
                       "band_top": band_p[0], "band_bot": band_p[1], "band_px": band_p[1] - band_p[0] + 1,
                       "tracer_band_top": band_t[0], "tracer_band_bot": band_t[1],
                       "tracer_band_px": band_t[1] - band_t[0] + 1}
                for k, m in [("label", gt)] + [(f"{n}@{t}", masks[(n, t)]) for n in names for t in THRESH]:
                    f, cov = coverage(m, cx, cy, *band_p)
                    row[f"{k}_found"], row[f"{k}_cov"] = int(f), round(cov, 3)
                    row[f"{k}_covT"] = round(coverage(m, cx, cy, *band_t)[1], 3)
                rows.append(row)
        print(f"  {core}: done", flush=True)

    log("")
    log(f"1b. RING RECALL BY BOUNDARY ANGLE on {set_txt} (labelled trace points with prob >= 0.5 within 3 px)")
    log(f"    {'model':22s} " + "  ".join(f"{l:>8s}" for l in binlab))
    for n in names:
        h, t = rec[n]
        log(f"    {n:22s} " + "  ".join(f"{(h[i] / t[i] if t[i] else float('nan')):8.3f}" for i in range(len(h))))
    log(f"    {'(labelled points)':22s} " + "  ".join(f"{int(v):8d}" for v in rec[names[0]][1]))

    with open(out / "boundaries.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)

    def summarize(sel, title):
        log(f"    {title}: {len(sel)} clicked boundaries")
        log(f"    {'source':26s} {'found':>7s} {'mean cov':>9s} {'cov>=0.9':>9s} {'cov<0.5':>8s}   "
            f"{'(old tracer band: mean cov)':>28s}")
        srcs = [("training label", "label")] + [(f"{n} @ {t}", f"{n}@{t}") for n in names for t in THRESH]
        for lab, k in srcs:
            fnd = np.array([r[f"{k}_found"] for r in sel]); cov = np.array([r[f"{k}_cov"] for r in sel])
            covT = np.array([r[f"{k}_covT"] for r in sel])
            log(f"    {lab:26s} {fnd.mean():7.3f} {cov.mean():9.3f} {(cov >= 0.9).mean():9.3f} {(cov < 0.5).mean():8.3f}"
                f"   {covT.mean():28.3f}")

    log("")
    log("2. RING COMPLETENESS (share of core height covered by the line through each CooRecorder click)")
    log("    core band = rows where either model predicts rings (p>=0.3) within +-600 px, 2nd-98th percentile")
    bp = np.array([r["band_px"] for r in rows]); bt = np.array([r["tracer_band_px"] for r in rows])
    log(f"    band height: median {np.median(bp):.0f} px (old tracer band {np.median(bt):.0f} px); "
        f"tracer band >20% taller at {(bt > 1.2 * bp).mean() * 100:.0f}% of clicks")
    summarize(rows, f"all {set_txt} cores (ring-ignored cores skipped)")
    log("")
    summarize([r for r in rows if r["core"] == a.focus], a.focus)
    log("")
    log("    per core (mean coverage):  label | " + " | ".join(f"{n}@0.5" for n in names))
    for core in dict.fromkeys(r["core"] for r in rows):
        sel = [r for r in rows if r["core"] == core]
        log(f"    {core:26s} n={len(sel):3d}  {np.mean([r['label_cov'] for r in sel]):.3f} | " +
            " | ".join(f"{np.mean([r[f'{n}@0.5_cov'] for r in sel]):.3f}" for n in names))

    # ---- 1c. focus core pictures: windows where the first model's coverage is lowest
    if focus_probs:
        c = store[a.focus]; img = np.asarray(c.image); ring = np.asarray(c.ring)
        H, W = ring.shape
        fr = [r for r in rows if r["core"] == a.focus]
        Ww = 2400
        scores = []
        for x0 in range(0, max(W - Ww, 1), Ww // 2):
            sel = [r for r in fr if x0 <= r["x"] < x0 + Ww]
            if len(sel) >= 3:
                scores.append((np.mean([r[f"{names[0]}@0.5_cov"] for r in sel]), x0))
        scores.sort()
        picked = []
        for s, x0 in scores:
            if all(abs(x0 - p) >= Ww for p in picked):
                picked.append(x0)
            if len(picked) == a.windows:
                break
        for k, x0 in enumerate(sorted(picked)):
            sl = slice(x0, x0 + Ww)
            lp = label_panel(img[:, sl], ring[:, sl])
            for r in fr:                                  # core band used per click: cyan new, magenta tracer
                if x0 <= r["x"] < x0 + Ww:
                    xl, xr = max(r["x"] - x0 - 40, 0), min(r["x"] - x0 + 40, Ww - 1)
                    for yb, col in [(r["band_top"], (0, 220, 255)), (r["band_bot"], (0, 220, 255)),
                                    (r["tracer_band_top"], (255, 0, 255)), (r["tracer_band_bot"], (255, 0, 255))]:
                        cv2.line(lp, (xl, yb), (xr, yb), col, 3)
            panels = [bar(f"{a.focus} x {x0}-{x0 + Ww}: ring LABEL (green = boundary, grey = ignore); core band per "
                          f"click: cyan = new, magenta = tracer", Ww), lp]
            for n in names:
                panels += [bar(f"{n}: raw ring probability (black 0 -> yellow 1); contour = 0.5", Ww)]
                hp = heat(focus_probs[n][:, sl])
                cnts, _ = cv2.findContours((focus_probs[n][:, sl] >= 0.5).astype(np.uint8), cv2.RETR_LIST,
                                           cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(hp, cnts, -1, (0, 255, 255), 1)
                panels.append(hp)
            cv2.imwrite(str(out / f"{a.focus}_window{k + 1}_x{x0}.jpg"),
                        cv2.cvtColor(np.vstack(panels), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        s = 0.25
        ov = [bar(f"{a.focus} overview (25%): label", int(W * s)),
              cv2.resize(label_panel(img, ring), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)]
        for n in names:
            ov += [bar(f"{n} ring probability", int(W * s)),
                   cv2.resize(heat(focus_probs[n]), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)]
        cv2.imwrite(str(out / f"{a.focus}_overview.jpg"), cv2.cvtColor(np.vstack(ov), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        log("")
        log(f"1c. {a.focus} worst-gap windows ({names[0]} coverage): x = {sorted(picked)}")

    (out / "summary.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
