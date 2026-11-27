"""Phase 2 check on the real data: sampler statistics, example crops, coverage maps, loader speed.

usage: python scripts/inspect_samplers.py --processed PROCESSED --split splits/split_v1.json \
           --out ~/eecs542/logs/phase2_inspect --workers 8

Writes OUT/{sliding_grid.png, random_grid.png, coverage.png, report.txt}.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from tcseg.data import CoreStore, CropDataset, make_sampler, val_positions
from tcseg.data.splits import load_split

CROP = 512


def label_stats(store, pos, k=800, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pos), size=min(k, len(pos)), replace=False)
    dk = dp = rk = rp = ign = any_duct = 0
    for i in idx:
        ci, y0, x0 = pos[i]; c = store[store.names[ci]]
        d = np.asarray(c.duct[y0:y0 + CROP, x0:x0 + CROP]); r = np.asarray(c.ring[y0:y0 + CROP, x0:x0 + CROP])
        dk += (d != 255).sum(); dp += (d == 1).sum(); rk += (r != 255).sum(); rp += (r == 1).sum()
        ign += ((d == 255) & (r == 255)).mean(); any_duct += (d == 1).any()
    n = len(idx)
    return {"duct_pos_of_known_%": 100 * dp / max(dk, 1), "ring_pos_of_known_%": 100 * rp / max(rk, 1),
            "fully_ignored_px_%": 100 * ign / n, "crops_with_a_duct_%": 100 * any_duct / n}


def crop_grid(store, pos, n=24, seed=0, tile=256):
    rng = np.random.default_rng(seed)
    tiles = []
    for i in rng.choice(len(pos), size=n, replace=False):
        ci, y0, x0 = pos[i]; c = store[store.names[ci]]
        v = np.asarray(c.image[y0:y0 + CROP, x0:x0 + CROP], np.float32)
        d = np.asarray(c.duct[y0:y0 + CROP, x0:x0 + CROP]); r = np.asarray(c.ring[y0:y0 + CROP, x0:x0 + CROP])
        both = (d == 255) & (r == 255)
        v[both] = v[both] * 0.45 + 60
        v[r == 1] = (60, 200, 80); v[d == 1] = (255, 120, 0)
        v = cv2.resize(v.astype(np.uint8), (tile, tile), interpolation=cv2.INTER_AREA)
        cv2.putText(v, c.name[:18], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(np.pad(v, ((2, 2), (2, 2), (0, 0)), constant_values=255))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, n, 6)]
    return cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)


def coverage(store, samplers, names, epochs=5, s=8):
    panels = []
    for name in names:
        ci = store.names.index(name); c = store[name]; H, W = c.shape
        base = cv2.resize(np.asarray(c.image[::s, ::s]), None, fx=1, fy=1)
        for label, smp in samplers.items():
            acc = np.zeros((-(-H // s), -(-W // s)), np.float32)
            for e in range(epochs):
                pe = smp.positions(e)
                for _, y0, x0 in pe[pe[:, 0] == ci]:
                    acc[y0 // s:(y0 + CROP) // s, x0 // s:(x0 + CROP) // s] += 1
            heat = cv2.applyColorMap((255 * acc / max(acc.max(), 1)).astype(np.uint8), cv2.COLORMAP_INFERNO)
            heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
            p = (0.45 * base[:heat.shape[0], :heat.shape[1]] + 0.55 * heat[:base.shape[0], :base.shape[1]]).astype(np.uint8)
            lab = np.full((22, p.shape[1], 3), 255, np.uint8)
            cv2.putText(lab, f"{name} - {label} (crops over {epochs} epochs)", (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            panels.append(np.vstack([lab, p]))
    w = max(p.shape[1] for p in panels)
    panels = [np.pad(p, ((0, 6), (0, w - p.shape[1]), (0, 0)), constant_values=255) for p in panels]
    return cv2.cvtColor(np.vstack(panels), cv2.COLOR_RGB2BGR)


def loader_speed(store, sampler, workers, batches=150, bs=8):
    dl = DataLoader(CropDataset(store, sampler, augment=True), batch_size=bs, num_workers=workers,
                    shuffle=False, pin_memory=False)
    warm = min(10, max(len(dl) // 3, 1))          # skip worker start-up
    t, n = None, 0
    for i, b in enumerate(dl):
        if i == warm:
            t = time.time()
        elif i > warm:
            n += len(b["core"])
        if i == warm + batches:
            break
    return n / (time.time() - t) if t and n else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    sp = load_split(a.split)
    rep = []
    log = lambda s="": (print(s, flush=True), rep.append(s))

    t = time.time()
    train = CoreStore(a.processed, cores=sp["train"])
    val = CoreStore(a.processed, cores=sp["val"])
    log(f"stores: train {len(train)} cores, val {len(val)} cores ({time.time() - t:.0f}s incl. valid-cell cache)")

    smp = {"sliding": make_sampler("sliding", train, crop=CROP, seed=0),
           "random": make_sampler("random", train, crop=CROP, seed=0)}
    vpos = val_positions(val, crop=CROP)
    log(f"crops per epoch: sliding {len(smp['sliding'])}, random {len(smp['random'])} | val tiles {len(vpos)}")

    area = np.array([c.valid_px for c in train]); area /= area.sum()
    log("\nper-core share of crops vs share of labelled area (5 epochs):")
    shares = {}
    for k, s in smp.items():
        cnt = np.bincount(np.concatenate([s.positions(e)[:, 0] for e in range(5)]), minlength=len(train))
        shares[k] = cnt / cnt.sum()
    log(f"  corr(share, area): sliding {np.corrcoef(shares['sliding'], area)[0, 1]:.3f}, "
        f"random {np.corrcoef(shares['random'], area)[0, 1]:.3f}")
    order = np.argsort(-area)
    log(f"  {'core':28s} {'area%':>6s} {'slide%':>7s} {'rand%':>7s}")
    for i in dict.fromkeys(list(order[:5]) + list(order[-3:])):
        log(f"  {train.names[i]:28s} {100 * area[i]:6.2f} {100 * shares['sliding'][i]:7.2f} {100 * shares['random'][i]:7.2f}")

    log("\nlabel content of crops (800 sampled crops each):")
    for k, s in smp.items():
        st = label_stats(train, s.positions(0))
        log(f"  {k:8s} " + "  ".join(f"{n} {v:.2f}" for n, v in st.items()))
    st = label_stats(val, vpos)
    log(f"  {'val':8s} " + "  ".join(f"{n} {v:.2f}" for n, v in st.items()))

    for k, s in smp.items():
        cv2.imwrite(str(out / f"{k}_grid.png"), crop_grid(train, s.positions(0)))
    big = train.names[int(order[0])]; mid = train.names[int(order[len(order) // 2])]
    cov_names = [big, mid] + (["PLS0206A"] if "PLS0206A" in train.names and "PLS0206A" not in (big, mid) else [])
    cv2.imwrite(str(out / "coverage.png"), coverage(train, smp, cov_names))

    log("\nloader speed (batch 8, augment on, random sampler):")
    for w in sorted({0, a.workers // 2, a.workers}):
        log(f"  workers {w:2d}: {loader_speed(train, smp['random'], w):6.1f} crops/s")
    log("  (A40 trains at ~24 crops/s with bf16, batch 8)")
    (out / "report.txt").write_text("\n".join(rep) + "\n")
    log(f"\nwrote {out}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
