"""Export side-by-side ground-truth | prediction images for every tile of a split.

usage: python scripts/export_predictions.py --run RUNS/random_segformer_s0 --out OUT_DIR [--split val]

OUT_DIR/<run>/<core>_y<Y>_x<X>.jpg   left = image + ground truth, right = image + prediction
OUT_DIR/<run>/tiles.csv              per-tile counts and scores (sort to find bad tiles)

Colours (same on both panels): ducts = orange fill with dark-orange outline, rings = green.
Shading: grey = no labels at all; blue tint = beyond the duct-annotated stretch (rings only).
The prediction panel shows predictions everywhere, including unlabelled areas.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage

from compare_runs import load_run, predict
from tcseg.data import CoreStore, CropDataset, val_positions
from tcseg.data.splits import load_split
from tcseg.train import _resolve
from tcseg.val_metrics import ValAccumulator

DUCT_FILL, DUCT_EDGE, RING = (255, 150, 30), (200, 70, 0), (40, 210, 60)


def shade(img, duct, ring, strength=1.0):
    v = img.astype(np.float32)
    both = (duct == 255) & (ring == 255)
    donly = (duct == 255) & (ring != 255)
    v[both] = v[both] * (1 - 0.5 * strength) + 50 * strength
    v[donly] = v[donly] * (1 - 0.3 * strength) + np.array([0, 20, 60], np.float32) * strength
    return v


def draw(v, duct_mask, ring_mask):
    v = v.copy()
    v[duct_mask] = v[duct_mask] * 0.35 + np.array(DUCT_FILL, np.float32) * 0.65
    out = v.clip(0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours(duct_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, DUCT_EDGE, 1)
    out[ring_mask] = RING
    return out


def tile_scores(pd_prob, pr_prob, duct, ring, th=0.5, min_px=10):
    acc = ValAccumulator(th, min_px, 3)
    p = np.stack([pd_prob, pr_prob]).astype(np.float32).clip(1e-6, 1 - 1e-6)[None]
    acc.update(torch.from_numpy(np.log(p / (1 - p))), torch.from_numpy(duct[None].astype(np.int64)),
               torch.from_numpy(ring[None].astype(np.int64)))
    return acc.c, acc.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--quality", type=int, default=92)
    a = ap.parse_args()
    run = Path(a.run)
    out = Path(a.out).expanduser() / run.name
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, cfg, epoch = load_run(run, dev)
    split = load_split(_resolve(cfg["data"]["split"]))
    store = CoreStore(_resolve(cfg["data"]["processed"]), cores=split[a.split])
    pos = val_positions(store, cfg["data"]["crop"], cfg["sampler"]["min_valid"])
    ds = CropDataset(store, pos, augment=False)
    probs = predict(model, ds, dev)
    C = cfg["data"]["crop"]

    rows, total = [], None
    for i, (ci, y0, x0) in enumerate(pos):
        c = store[store.names[ci]]
        img = np.asarray(c.image[y0:y0 + C, x0:x0 + C])
        duct = np.asarray(c.duct[y0:y0 + C, x0:x0 + C]); ring = np.asarray(c.ring[y0:y0 + C, x0:x0 + C])
        pd, pr = probs[i, 0].astype(np.float32), probs[i, 1].astype(np.float32)

        # prediction masks everywhere (small specks removed, as in the metrics)
        pdm = pd > a.threshold
        lab, n = ndimage.label(pdm)
        if n:
            sizes = ndimage.sum(pdm, lab, np.arange(1, n + 1))
            pdm = np.isin(lab, np.flatnonzero(sizes >= 10) + 1)
        prm = pr > a.threshold

        left = draw(shade(img, duct, ring), duct == 1, ring == 1)
        right = draw(shade(img, duct, ring, strength=0.5), pdm, prm)
        cnt, res = tile_scores(pd, pr, duct, ring, a.threshold)
        total = dict(cnt) if total is None else {k: total[k] + cnt[k] for k in total}
        ring_f1 = "" if cnt["rg_n"] == 0 and cnt["rp_n"] == 0 else f"{res['ring_F1']:.3f}"

        head = np.full((26, 2 * C + 8, 3), 255, np.uint8)
        txt = (f"{c.name}  y {y0}  x {x0}   |  ground truth: {cnt['dg_n']} ducts   |   "
               f"prediction ({run.name}, epoch {epoch}): {cnt['dp_n']} ducts, {cnt['dp_tp']} match"
               + (f", ring F1 {ring_f1}" if ring_f1 else ""))
        cv2.putText(head, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        body = np.hstack([left, np.full((C, 8, 3), 255, np.uint8), right])
        name = f"{c.name}_y{y0:05d}_x{x0:05d}.jpg"
        cv2.imwrite(str(out / name), cv2.cvtColor(np.vstack([head, body]), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        rows.append({"file": name, "core": c.name, "species": c.species, "label_kind": c.duct_kind,
                     "y0": y0, "x0": x0, "gt_ducts": cnt["dg_n"], "pred_ducts": cnt["dp_n"],
                     "pred_matched": cnt["dp_tp"], "gt_found": cnt["dg_found"],
                     "duct_F1": f"{res['duct_F1']:.3f}" if cnt["dg_n"] or cnt["dp_n"] else "",
                     "ring_F1": ring_f1})
    with open(out / "tiles.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)

    # overall metrics for the split (same definitions as training validation + strict ring check)
    agg = ValAccumulator(); agg.c = total; r = agg.result()
    from compare_runs import strict_ring
    ringv = np.stack([np.asarray(store[store.names[ci]].ring[y0:y0 + C, x0:x0 + C]) for ci, y0, x0 in pos])
    st = strict_ring(probs[:, 1].astype(np.float32), ringv)
    per_core = {}
    for row in rows:
        k = per_core.setdefault(row["core"], {"gt": 0, "pred": 0, "tp": 0, "found": 0})
        k["gt"] += row["gt_ducts"]; k["pred"] += row["pred_ducts"]
        k["tp"] += row["pred_matched"]; k["found"] += row["gt_found"]
    lines = [f"{run.name} (best epoch {epoch}) on the {a.split} split: {len(store)} cores, {len(pos)} tiles",
             f"  ducts: P {r['duct_P']:.3f}  R {r['duct_R']:.3f}  F1 {r['duct_F1']:.3f}  pixel Dice {r['duct_dice']:.3f}"
             f"  ({r['n_gt_ducts']} true, {r['n_pred_ducts']} predicted)",
             f"  rings: F1 {r['ring_F1']:.3f} (P {r['ring_P']:.3f} R {r['ring_R']:.3f}, 5-px label, 3 px tol)  |  "
             + "  ".join(f"skeleton F1 @{t}px {v[2]:.3f}" for t, v in st.items()),
             "  per core:  core / species / label kind / true ducts / duct P R F1"]
    for core, k in per_core.items():
        P = k["tp"] / k["pred"] if k["pred"] else float("nan"); R = k["found"] / k["gt"] if k["gt"] else float("nan")
        F = 2 * P * R / (P + R) if P + R > 0 else 0.0
        c = store[core]
        lines.append(f"    {core:26s} {c.species:5s} {c.duct_kind:4s} {k['gt']:5d}   P {P:.3f} R {R:.3f} F1 {F:.3f}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"{run.name}: wrote {len(rows)} images + tiles.csv to {out}", flush=True)


if __name__ == "__main__":
    main()
