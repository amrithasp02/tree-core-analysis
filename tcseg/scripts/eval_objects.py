"""Object-level duct scores under two matching criteria, plus area ratio, for tcseg runs.

Bridges the tile-level validation protocol of this repo to the object-level evaluator of the October
work (its matching code is vendored in scripts/duct_matching.py), so both sets of numbers sit in one table:
  * any-overlap  the training metric (ValAccumulator; Fabijanska & Cahalan 2023): a prediction is
                 a TP if it touches a GT duct, a GT duct is found if any prediction touches it
  * one-to-one   Hungarian matching on component IoU, TP if IoU >= --iou-thr (0.5), with a sweep
  * area ratio   predicted / annotated duct pixels inside the labelled area, and per matched pair
                 the median area and diameter ratio (does the model draw ducts too large?)
  * pixel IoU    for reference
Tiles, probability threshold and minimum component size are exactly those of training validation
(val_positions, val.threshold, val.min_duct_px), so the any-overlap numbers reproduce metrics.csv
at the checkpoint's epoch. Reported overall, for ROI-annotated cores only, per species, per core.

--rim-aware: CSV-only ducts are labelled as a small disc inside an ignore ring (labels.py, RIM). Dropping
predicted pixels on ignore BEFORE labelling components cuts a correctly predicted duct at that ring: the part
beyond the ring becomes its own component and is counted as a false positive, and an inner part under
min-px is discarded, so the duct also counts as missed. With --rim-aware the ring is kept for connectivity
(a predicted duct stays one object, the speck filter sees the whole blob) while overlap, IoU and pixel sums
are still taken on non-ignore pixels. ROI-outlined cores are unaffected. IoU-based numbers stay meaningless
on CSV cores (the disc is not an outline): read one-to-one F1 and area ratio from the ROI-annotated group.

usage: python scripts/eval_objects.py --runs RUNS/random_unet_s1 [RUNS/...] --splits val test --out DIR
       [--full-core [--stride 384]]   stitch whole cores, then match once per core
       [--rim-aware]        keep the ignore ring around CSV duct discs for connectivity (see above)
       [--processed PATH]   override the processed/ folder stored in the checkpoint's config
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import duct_matching as oct_mod                                 # noqa: E402
from compare_runs import load_run, predict                      # noqa: E402
from infer_core import stitch                                   # noqa: E402
from tcseg.data import CoreStore, CropDataset, val_positions    # noqa: E402
from tcseg.data.splits import load_split                        # noqa: E402
from tcseg.train import _resolve                                # noqa: E402
from tcseg.val_metrics import ValAccumulator                    # noqa: E402

class Acc:
    """Counters for one group of tiles (the split, one species, one core, ...)."""

    def __init__(self, thrs):
        self.thrs = thrs
        self.tp = dict.fromkeys(thrs, 0); self.fp = dict.fromkeys(thrs, 0); self.fn = dict.fromkeys(thrs, 0)
        self.ao_found = self.ao_gt = self.ao_useful = self.ao_pred = 0
        self.gt_px = self.pr_px = self.inter = self.union = 0
        self.pairs = []
        self.tiles = 0

    def update(self, c):
        for t in self.thrs:
            tp, fp, fn = c["oo"][t]
            self.tp[t] += tp; self.fp[t] += fp; self.fn[t] += fn
        f, u, g, p = c["ao"]
        self.ao_found += f; self.ao_useful += u; self.ao_gt += g; self.ao_pred += p
        self.gt_px += c["gt_px"]; self.pr_px += c["pr_px"]; self.inter += c["inter"]; self.union += c["union"]
        self.pairs += c["pairs"]; self.tiles += 1

    def result(self, main_thr, prf):
        r = {"tiles": self.tiles, "n_gt": self.ao_gt, "n_pred": self.ao_pred}
        ao_p = self.ao_useful / self.ao_pred if self.ao_pred else 0.0
        ao_r = self.ao_found / self.ao_gt if self.ao_gt else 0.0
        r["ao_P"], r["ao_R"] = ao_p, ao_r
        r["ao_F1"] = 2 * ao_p * ao_r / (ao_p + ao_r) if ao_p + ao_r else 0.0
        for t in self.thrs:
            p, rr, f = prf(self.tp[t], self.fp[t], self.fn[t])
            r[f"oo_F1@{t:g}"] = f
            if t == main_thr:
                r["oo_P"], r["oo_R"], r["oo_F1"] = p, rr, f
        r["area_ratio"] = self.pr_px / self.gt_px if self.gt_px else float("nan")
        r["pixel_iou"] = self.inter / self.union if self.union else float("nan")
        if self.pairs:
            a = np.array(self.pairs, dtype=np.float64)
            r["pair_area_ratio_median"] = float(np.median(a[:, 1] / a[:, 0]))
            r["pair_diam_ratio_median"] = float(np.median(np.sqrt(a[:, 1] / a[:, 0])))
            r["pair_iou_median"] = float(np.median(a[:, 2]))
        else:
            r["pair_area_ratio_median"] = r["pair_diam_ratio_median"] = r["pair_iou_median"] = float("nan")
        return r


def tile_counts(duct, prob, th, min_px, thrs, main_thr, oct_mod):
    """Everything about one tile: GT/pred components, both matchings, pixel sums."""
    dg = duct == 1
    dp = (prob > th) & (duct != 255)
    lp, n_p = ndimage.label(dp)
    if n_p:                                                   # drop specks, as the training metric does
        sizes = ndimage.sum(dp, lp, np.arange(1, n_p + 1))
        keep = np.flatnonzero(sizes >= min_px) + 1
        dp = np.isin(lp, keep)
        lp, n_p = ndimage.label(dp)                           # relabel 1..n so match_one's areas line up
    lg, n_g = ndimage.label(dg)
    found, useful, _ = oct_mod.any_overlap(lg, n_g, lp, n_p)
    oo, pairs = {}, []
    for t in thrs:
        tp, fp, fn, pr = oct_mod.match_one(lg, n_g, lp, n_p, t)
        oo[t] = (tp, fp, fn)
        if t == main_thr:
            pairs = pr
    return {"oo": oo, "pairs": pairs, "ao": (found, useful, n_g, n_p),
            "gt_px": int(dg.sum()), "pr_px": int(dp.sum()),
            "inter": int((dg & dp).sum()), "union": int((dg | dp).sum())}


RIM_REACH = 6     # px around an annotated duct within which ignore pixels belong to its ring (r-2 .. r+2)


def rim_counts(duct, prob, th, min_px, thrs, main_thr, oct_mod):
    """tile_counts with components labelled before the ignore ring around annotated ducts is masked."""
    dg = duct == 1
    scored = duct != 255
    rim = (~scored) & ndimage.binary_dilation(dg, structure=np.ones((3, 3), bool), iterations=RIM_REACH)
    conn = (prob > th) & (scored | rim)
    lc, n_c = ndimage.label(conn)
    if n_c:
        size = np.bincount(lc.ravel(), minlength=n_c + 1)             # whole blob, ring included
        n_scored = np.bincount(lc[scored], minlength=n_c + 1)
        keep = (size >= min_px) & (n_scored > 0); keep[0] = False     # a blob lying only on the ring is ignored
        remap = np.zeros(n_c + 1, np.int32); remap[keep] = np.arange(1, int(keep.sum()) + 1)
        lp, n_p = remap[lc], int(keep.sum())
    else:
        lp, n_p = lc, 0
    lp = np.where(scored, lp, 0)                                      # score on non-ignore pixels only
    dp = lp > 0
    lg, n_g = ndimage.label(dg)
    found, useful, _ = oct_mod.any_overlap(lg, n_g, lp, n_p)
    oo, pairs = {}, []
    for t in thrs:
        tp, fp, fn, pr = oct_mod.match_one(lg, n_g, lp, n_p, t)
        oo[t] = (tp, fp, fn)
        if t == main_thr:
            pairs = pr
    return {"oo": oo, "pairs": pairs, "ao": (found, useful, n_g, n_p),
            "gt_px": int(dg.sum()), "pr_px": int(dp.sum()),
            "inter": int((dg & dp).sum()), "union": int((dg | dp).sum())}


def fmt(v, nd=3):
    return "   -  " if v != v else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["train", "val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--sweep", default="0.1,0.3,0.5,0.7")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--processed", default=os.environ.get("PROCESSED"),
                    help="override cfg.data.processed (needed for checkpoints trained in another account)")
    ap.add_argument("--threshold", type=float, help="default: the run's val.threshold")
    ap.add_argument("--min-px", type=int, help="default: the run's val.min_duct_px")
    ap.add_argument("--max-tiles", type=int, help="debug: evaluate only the first N tiles")
    ap.add_argument("--full-core", action="store_true",
                    help="stitch each core from overlapping tiles and match once per core "
                         "(no ducts cut at tile borders) instead of scoring the validation tiles")
    ap.add_argument("--stride", type=int, default=384, help="--full-core: tile stride for stitching")
    ap.add_argument("--rim-aware", action="store_true",
                    help="label predicted components before masking the ignore ring around CSV duct discs, so a "
                         "predicted duct is one object instead of an inner piece plus false-positive fragments")
    ap.add_argument("--check", action="store_true",
                    help="also run the training ValAccumulator on the same tiles and compare")
    a = ap.parse_args()

    thrs = sorted({a.iou_thr} | {float(t) for t in a.sweep.split(",") if t})
    count = rim_counts if a.rim_aware else tile_counts
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    summary = {sp: [] for sp in a.splits}

    for run in map(Path, a.runs):
        model, cfg, epoch = load_run(run, dev)
        th = a.threshold if a.threshold is not None else cfg["val"]["threshold"]
        min_px = a.min_px if a.min_px is not None else cfg["val"]["min_duct_px"]
        processed = Path(a.processed) if a.processed else _resolve(cfg["data"]["processed"])
        split_def = load_split(_resolve(cfg["data"]["split"]))
        C = cfg["data"]["crop"]
        for split in a.splits:
            out = Path(a.out).expanduser() / split
            out.mkdir(parents=True, exist_ok=True)
            store = CoreStore(processed, cores=split_def[split])
            groups = {"all": Acc(thrs), "roi-annotated cores": Acc(thrs), "csv-annotated cores": Acc(thrs)}
            per_core = {}
            vacc = ValAccumulator(th, min_px, 3) if (a.check and not a.full_core and not a.rim_aware) else None

            def add(c, cnt):
                groups["all"].update(cnt)
                groups["roi-annotated cores" if c.duct_kind == "roi" else "csv-annotated cores"].update(cnt)
                groups.setdefault(f"species {c.species}", Acc(thrs)).update(cnt)
                per_core.setdefault(c.name, (c.species, c.duct_kind, Acc(thrs)))[2].update(cnt)

            if a.full_core:
                # Stitch each core from overlapping tiles (Hann blending), then label components and
                # match once per core: no duct is cut by a tile border. Only the duct-labelled area is
                # scored (duct != 255), exactly as in the tile protocol.
                n_tiles = 0
                for name in store.names:
                    c = store[name]
                    prob, nt = stitch(model, np.asarray(c.image), dev, C, a.stride)
                    n_tiles += nt
                    add(c, count(np.asarray(c.duct), prob[0], th, min_px, thrs, a.iou_thr, oct_mod))
                    print(f"  {run.name} {split} {name}: stitched {nt} tiles", flush=True)
                units = f"{len(store)} full cores stitched from {n_tiles} tiles (tile {C}, stride {a.stride}, Hann blending)"
            else:
                pos = val_positions(store, cfg["data"]["crop"], cfg["sampler"]["min_valid"])
                if a.max_tiles:
                    pos = pos[:a.max_tiles]
                probs = predict(model, CropDataset(store, pos, augment=False), dev)
                for i, (ci, y0, x0) in enumerate(pos):
                    c = store[store.names[ci]]
                    duct = np.asarray(c.duct[y0:y0 + C, x0:x0 + C])
                    add(c, count(duct, probs[i, 0].astype(np.float32), th, min_px, thrs, a.iou_thr, oct_mod))
                    if vacc is not None:                              # her metric on identical inputs
                        ring = np.asarray(c.ring[y0:y0 + C, x0:x0 + C])
                        p2 = probs[i].astype(np.float32).clip(1e-6, 1 - 1e-6)[None]
                        vacc.update(torch.from_numpy(np.log(p2 / (1 - p2))),
                                    torch.from_numpy(duct[None].astype(np.int64)),
                                    torch.from_numpy(ring[None].astype(np.int64)))
                units = f"{len(pos)} tiles"

            res = {g: acc.result(a.iou_thr, oct_mod.prf) for g, acc in groups.items()}
            cores = {n: {"species": sp, "kind": k, **acc.result(a.iou_thr, oct_mod.prf)}
                     for n, (sp, k, acc) in per_core.items()}
            head = (f"{run.name} (best epoch {epoch}) on {split}: {len(store)} cores, {units}, "
                    f"prob > {th}, min {min_px} px, device {dev.type}" + (", rim-aware components" if a.rim_aware else ""))
            lines = [head, f"  {'group':24s} {'gt':>5s} {'pred':>5s} | any-overlap  P     R     F1 | "
                           f"one-to-one@{a.iou_thr:g}  P     R     F1 | " +
                           " ".join(f"F1@{t:g}" for t in thrs) + " | area  pairA  pairD  pxIoU"]
            for g, r in res.items():
                lines.append(f"  {g:24s} {r['n_gt']:5d} {r['n_pred']:5d} |            {fmt(r['ao_P'])} {fmt(r['ao_R'])} {fmt(r['ao_F1'])} |"
                             f"                {fmt(r['oo_P'])} {fmt(r['oo_R'])} {fmt(r['oo_F1'])} | " +
                             " ".join(f"{r[f'oo_F1@{t:g}']:5.3f}" for t in thrs) +
                             f" | {fmt(r['area_ratio'])} {fmt(r['pair_area_ratio_median'])} {fmt(r['pair_diam_ratio_median'])} {fmt(r['pixel_iou'])}")
            lines.append(f"  per core ({len(cores)}): core / species / kind / gt / pred / any-overlap F1 / one-to-one F1 / area ratio")
            for n, r in sorted(cores.items(), key=lambda kv: kv[1]["oo_F1"]):
                lines.append(f"    {n:26s} {r['species']:5s} {r['kind']:4s} {r['n_gt']:5d} {r['n_pred']:5d}  "
                             f"{fmt(r['ao_F1'])}  {fmt(r['oo_F1'])}  {fmt(r['area_ratio'])}")
            if vacc is not None:
                v, r = vacc.result(), res["all"]
                ok = (v["n_pred_ducts"], v["n_gt_ducts"]) == (r["n_pred"], r["n_gt"]) and abs(v["duct_F1"] - r["ao_F1"]) < 1e-9
                lines.insert(2, f"  CHECK vs ValAccumulator: P {v['duct_P']:.4f} R {v['duct_R']:.4f} F1 {v['duct_F1']:.4f} "
                                f"pred {v['n_pred_ducts']} gt {v['n_gt_ducts']} -> {'OK, identical' if ok else 'MISMATCH'}")
            print("\n".join(lines), flush=True)

            tag = f"{run.name}" + ("_fullcore" if a.full_core else "") + ("_rim" if a.rim_aware else "")
            (out / f"{tag}.json").write_text(json.dumps(
                {"run": str(run), "epoch": epoch, "split": split, "threshold": th, "min_px": min_px,
                 "iou_thr": a.iou_thr, "device": dev.type, "rim_aware": a.rim_aware, "groups": res, "cores": cores},
                indent=1))
            with open(out / f"{tag}_per_core.csv", "w", newline="") as fh:
                keys = ["core", "species", "kind", "tiles", "n_gt", "n_pred", "ao_P", "ao_R", "ao_F1",
                        "oo_P", "oo_R", "oo_F1", "area_ratio", "pixel_iou"]
                w = csv.DictWriter(fh, keys, extrasaction="ignore"); w.writeheader()
                for n, r in cores.items():
                    w.writerow({"core": n, **r})
            (out / f"{tag}.txt").write_text("\n".join(lines) + "\n")
            summary[split].append((tag, epoch, res))

    # one table per split across runs, ready to paste
    for split, rows in summary.items():
        if not rows:
            continue
        species = [g for g in rows[0][2] if g.startswith("species")]
        print(f"\n[{split}] {'run':26s} ep | any-overlap F1 | one-to-one F1@{a.iou_thr:g} | area ratio | pixel IoU | "
              + " ".join(f"{g[8:]:>6s}" for g in species) + "  (one-to-one F1 per species)")
        for name, ep, res in rows:
            r = res["all"]
            print(f"{'':{len(split) + 3}s}{name:26s} {ep:2d} |     {r['ao_F1']:.3f}      |      {r['oo_F1']:.3f}       |"
                  f"   {fmt(r['area_ratio'])}    |  {fmt(r['pixel_iou'])}   | "
                  + " ".join(f"{res[g]['oo_F1']:6.3f}" if g in res else "     -" for g in species))
    print(f"\nwrote {Path(a.out).expanduser()}/<split>/")


if __name__ == "__main__":
    main()
