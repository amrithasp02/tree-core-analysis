"""Full-core inference: overlapping tiles -> blended probability map -> overlay on the original scan.

usage: python scripts/infer_core.py --core PIMOpilot_p02_t13 --runs RUNS/a RUNS/b --out OUT_DIR
           [--tile 512 --stride 384 --threshold 0.5]

Tiles overlap by tile - stride px and are blended with a smooth (Hann) weight, so predictions
near tile borders come from the tiles that see them best and a duct split by a border is not
counted twice (no NMS needed). Per run, writes to OUT_DIR:
  <core>_<run>_prediction.jpg   full-resolution scan with predicted ducts (orange) + rings (green)
  <core>_<run>_gt_vs_pred.jpg   ground truth (top) above prediction (bottom), same colours
  <core>_<run>_stats.txt        whole-core duct counts and metrics inside the labelled area
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage

from compare_runs import load_run, strict_ring
from export_predictions import draw, shade
from tcseg.data import CoreStore
from tcseg.data.dataset import MEAN, STD
from tcseg.data.samplers import _starts
from tcseg.train import _resolve
from tcseg.val_metrics import ValAccumulator


@torch.no_grad()
def stitch(model, image, dev, tile=512, stride=384, bs=8):
    H, W, _ = image.shape
    w1 = np.hanning(tile + 2)[1:-1].astype(np.float32)
    win = np.outer(w1, w1) + 1e-3                      # never exactly 0 at the core's own edges
    acc = np.zeros((2, H, W), np.float32); wsum = np.zeros((H, W), np.float32)
    origins = [(y, x) for y in _starts(H, tile, stride) for x in _starts(W, tile, stride)]
    for i in range(0, len(origins), bs):
        chunk = origins[i:i + bs]
        x = np.stack([(np.asarray(image[y:y + tile, x0:x0 + tile], np.float32) - MEAN) / STD
                      for y, x0 in chunk]).transpose(0, 3, 1, 2)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p = torch.sigmoid(model(torch.from_numpy(x).to(dev)).float()).cpu().numpy()
        for (y, x0), pi in zip(chunk, p):
            acc[:, y:y + tile, x0:x0 + tile] += pi * win
            wsum[y:y + tile, x0:x0 + tile] += win
    return acc / wsum, len(origins)


def duct_mask(prob, th, min_px=10):
    m = prob > th
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, np.arange(1, n + 1))
        m = np.isin(lab, np.flatnonzero(sizes >= min_px) + 1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--no-shade", action="store_true",
                    help="draw on the raw scan: no grey / blue shading of unlabelled areas")
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for run in map(Path, a.runs):
        model, cfg, epoch = load_run(run, dev)
        core = CoreStore(_resolve(cfg["data"]["processed"]), cores=[a.core])[a.core]
        img = np.asarray(core.image); duct = np.asarray(core.duct); ring = np.asarray(core.ring)
        prob, n_tiles = stitch(model, img, dev, a.tile, a.stride)
        pdm, prm = duct_mask(prob[0], a.threshold), prob[1] > a.threshold

        base = (lambda s: img.astype(np.float32)) if a.no_shade else (lambda s: shade(img, duct, ring, strength=s))
        pred = draw(base(0.4), pdm, prm)
        gt = draw(base(1.0), duct == 1, ring == 1)

        def label(im, text):
            bar = np.full((40, im.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
            return np.vstack([bar, im])
        tag = f"{a.core}_{run.name}" + ("_noshade" if a.no_shade else "")
        cv2.imwrite(str(out / f"{tag}_prediction.jpg"),
                    cv2.cvtColor(label(pred, f"{a.core} - prediction: {run.name} (epoch {epoch})  "
                                       "orange = ducts, green = ring boundaries"), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        gt_note = "(unlabelled areas not marked)" if a.no_shade else "(grey = unlabelled, blue tint = rings only)"
        both = np.vstack([label(gt, f"{a.core} - GROUND TRUTH  {gt_note}"),
                          np.full((12, img.shape[1], 3), 255, np.uint8),
                          label(pred, f"{a.core} - PREDICTION: {run.name} (epoch {epoch})")])
        cv2.imwrite(str(out / f"{tag}_gt_vs_pred.jpg"), cv2.cvtColor(both, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, a.quality])

        # whole-core numbers
        acc = ValAccumulator(a.threshold, 10, 3)
        p = prob.clip(1e-6, 1 - 1e-6)[None]
        acc.update(torch.from_numpy(np.log(p / (1 - p))), torch.from_numpy(duct[None].astype(np.int64)),
                   torch.from_numpy(ring[None].astype(np.int64)))
        r = acc.result(); st = strict_ring(prob[1][None], ring[None])
        n_all = ndimage.label(pdm)[1]
        known = duct != 255
        lines = [f"{a.core}  ({core.species}, {core.duct_kind} labels, {img.shape[0]} x {img.shape[1]} px)  "
                 f"model {run.name} best epoch {epoch}",
                 f"tiles: {n_tiles} of {a.tile} px, stride {a.stride} (overlap {a.tile - a.stride} px), Hann blending",
                 f"ducts predicted on the whole core: {n_all}  (inside the duct-labelled stretch: {r['n_pred_ducts']}; "
                 f"annotated there: {r['n_gt_ducts']})",
                 f"duct-labelled stretch covers {known.mean() * 100:.0f}% of the scan",
                 f"ducts in labelled stretch: P {r['duct_P']:.3f}  R {r['duct_R']:.3f}  F1 {r['duct_F1']:.3f}  "
                 f"pixel Dice {r['duct_dice']:.3f}",
                 f"rings: F1 {r['ring_F1']:.3f} (3 px tol)  skeleton F1 @1px {st[1][2]:.3f}  @3px {st[3][2]:.3f}"]
        (out / f"{tag}_stats.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
