"""Compare trained runs on the validation tiles: metric table, curves, prediction overlays.

usage: python scripts/compare_runs.py --runs RUNS/random_unet_s0 RUNS/random_segformer_s0 \
           --out ~/eecs542/logs/compare_bakeoff [--n-tiles 12]

Writes OUT/{summary.txt, curves.png, overlays.png, ring_strict.txt}.
Overlay colours (per tile, one column per run):
  ducts  green = predicted & true, red = missed true duct, yellow = false alarm
  rings  cyan  = predicted boundary, magenta = traced label (where the two overlap: white)
Also re-scores rings strictly: predicted boundary skeleton vs label centreline, 1 px and 3 px
tolerance, to check how lenient the 5-px-label / 3-px-tolerance training metric is.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.morphology import skeletonize

from tcseg.data import CoreStore, CropDataset, val_positions
from tcseg.data.splits import load_split
from tcseg.model import build_model
from tcseg.train import _resolve
from tcseg.val_metrics import ValAccumulator


def load_run(run: Path, dev):
    ck = torch.load(run / "best.pt", map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    m = build_model(cfg["model"]["decoder"], cfg["model"]["encoder"], weights=None).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    return m, cfg, ck["epoch"]


@torch.no_grad()
def predict(model, ds, dev, bs=8):
    probs = []
    for i in range(0, len(ds), bs):
        items = [ds[j] for j in range(i, min(i + bs, len(ds)))]
        x = torch.stack([it["image"] for it in items]).to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p = torch.sigmoid(model(x).float())
        probs.append(p.cpu().numpy().astype(np.float16))
    return np.concatenate(probs)


def strict_ring(prob_ring, ring, tols=(1, 3), th=0.5):
    """Skeleton of prediction vs centreline of the label, within the labelled area."""
    out = {t: [0, 0, 0, 0] for t in tols}
    for p, r in zip(prob_ring, ring):
        valid = r != 255
        ps = skeletonize((p > th) & valid)
        gs = skeletonize(r == 1)
        for t in tols:
            k = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
            gd = cv2.dilate(gs.astype(np.uint8), k) > 0
            pd = cv2.dilate(ps.astype(np.uint8), k) > 0
            o = out[t]
            o[0] += int((ps & gd).sum()); o[1] += int(ps.sum())
            o[2] += int((gs & pd).sum()); o[3] += int(gs.sum())
    res = {}
    for t, (a, b, c, d) in out.items():
        P, R = a / max(b, 1), c / max(d, 1)
        res[t] = (P, R, 2 * P * R / max(P + R, 1e-9))
    return res


def overlay(img, duct, ring, pd, pr, th=0.5):
    v = img.astype(np.float32)
    ign = (duct == 255) & (ring == 255)
    v[ign] = v[ign] * 0.5 + 50
    duct_only_ign = (duct == 255) & (ring != 255)       # beyond the duct-annotated stretch
    v[duct_only_ign] = v[duct_only_ign] * 0.7 + np.array([0, 20, 60], np.float32)   # blue tint
    pdm, gdm = (pd > th) & (duct != 255), duct == 1
    prm, grm = (pr > th) & (ring != 255), ring == 1
    v[grm] = (255, 0, 255); v[prm] = (0, 220, 255); v[prm & grm] = (255, 255, 255)
    v[gdm & ~pdm] = (255, 40, 40); v[pdm & ~gdm] = (255, 230, 0); v[pdm & gdm] = (40, 220, 40)
    return v.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-tiles", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [Path(r) for r in a.runs]
    names = [r.name for r in runs]

    # ---- curves from metrics.csv
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for r in runs:
        rows = list(csv.DictReader(open(r / "metrics.csv")))
        ep = [int(x["epoch"]) for x in rows]
        for k, key in enumerate(["duct_F1", "ring_F1", "train_loss"]):
            ax[k].plot(ep, [float(x[key]) for x in rows], marker="o", label=r.name)
            ax[k].set_title(key); ax[k].set_xlabel("epoch")
    for x in ax:
        x.grid(alpha=0.3); x.legend()
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=110); plt.close(fig)

    # ---- predictions on val tiles
    m0, cfg0, _ = load_run(runs[0], dev)
    split = load_split(_resolve(cfg0["data"]["split"]))
    store = CoreStore(_resolve(cfg0["data"]["processed"]), cores=split["val"])
    pos = val_positions(store, cfg0["data"]["crop"], cfg0["sampler"]["min_valid"])
    ds = CropDataset(store, pos, augment=False)
    duct = np.stack([ds[i]["duct"].numpy() for i in range(len(ds))]).astype(np.uint8)
    ring = np.stack([ds[i]["ring"].numpy() for i in range(len(ds))]).astype(np.uint8)
    lines, preds = [], {}
    for r in runs:
        m, cfg, ep = (m0, cfg0, None) if r == runs[0] else load_run(r, dev)
        ep = ep if ep is not None else torch.load(r / "best.pt", map_location="cpu", weights_only=False)["epoch"]
        p = predict(m, ds, dev); preds[r.name] = p
        acc = ValAccumulator(); acc.update(torch.from_numpy(np.log(p.astype(np.float32).clip(1e-6, 1 - 1e-6) /
                                         (1 - p.astype(np.float32).clip(1e-6, 1 - 1e-6)))),
                                         torch.from_numpy(duct.astype(np.int64)), torch.from_numpy(ring.astype(np.int64)))
        res = acc.result(); st = strict_ring(p[:, 1], ring)
        lines.append(f"{r.name:24s} best epoch {ep:2d} | duct P {res['duct_P']:.3f} R {res['duct_R']:.3f} "
                     f"F1 {res['duct_F1']:.3f} dice {res['duct_dice']:.3f} | ring F1 (train metric) {res['ring_F1']:.3f} | "
                     + " ".join(f"ring skeleton F1 @{t}px {v[2]:.3f} (P {v[0]:.2f} R {v[1]:.2f})" for t, v in st.items()))
        del m
        torch.cuda.empty_cache() if dev.type == "cuda" else None

    # ---- per-core breakdown
    lines += ["", "per core (val tiles):",
              f"  {'core':26s} {'species':7s} {'kind':4s} {'gt ducts':>8s}  " +
              "  ".join(f"{n[:18]:>18s} duct F1 / ring F1" for n in names)]
    core_of = pos[:, 0]
    for ci, cname in enumerate(store.names):
        sel = np.flatnonzero(core_of == ci)
        if len(sel) == 0:
            continue
        cells = []
        for n in names:
            p = preds[n][sel].astype(np.float32).clip(1e-6, 1 - 1e-6)
            acc = ValAccumulator()
            acc.update(torch.from_numpy(np.log(p / (1 - p))), torch.from_numpy(duct[sel].astype(np.int64)),
                       torch.from_numpy(ring[sel].astype(np.int64)))
            r = acc.result()
            ring_f1 = "  n/a" if r["ring_P"] != r["ring_P"] and r["ring_R"] != r["ring_R"] else f"{r['ring_F1']:.3f}"
            cells.append(f"{r['duct_F1']:.3f} / {ring_f1}")
            gt = r["n_gt_ducts"]
        c = store[cname]
        lines.append(f"  {cname:26s} {c.species:7s} {c.duct_kind:4s} {gt:8d}  " +
                     "  ".join(f"{x:>36s}" for x in cells))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    # ---- overlays: tiles with the most ducts + a few random ones (fixed seed)
    nd = (duct == 1).reshape(len(duct), -1).sum(1)
    rng = np.random.default_rng(0)
    pick = list(np.argsort(-nd)[: a.n_tiles // 2])
    rest = [i for i in range(len(ds)) if i not in pick and (ring[i] == 1).any()]
    pick += list(rng.choice(rest, size=min(a.n_tiles - len(pick), len(rest)), replace=False))
    rows = []
    for i in pick:
        ci, y0, x0 = pos[i]; c = store[store.names[ci]]
        img = np.asarray(c.image[y0:y0 + 512, x0:x0 + 512])
        cells = [img] + [overlay(img, duct[i], ring[i], preds[n][i, 0].astype(np.float32),
                                 preds[n][i, 1].astype(np.float32)) for n in names]
        cells = [cv2.resize(x, (384, 384), interpolation=cv2.INTER_AREA) for x in cells]
        lab = np.full((22, 384 * len(cells) + 4 * len(cells), 3), 255, np.uint8)
        cv2.putText(lab, f"{c.name}  (y {y0}, x {x0})   columns: image | " + " | ".join(names), (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        rows.append(np.vstack([lab, np.hstack([np.pad(x, ((0, 4), (0, 4), (0, 0)), constant_values=255) for x in cells])]))
    cv2.imwrite(str(out / "overlays.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
