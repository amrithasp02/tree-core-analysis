"""Per-epoch validation metrics on fixed tiles (full-core evaluation is Phase 5).

Ducts (object level): predicted mask = prob > threshold inside the labelled area; connected
  components smaller than min_px are dropped. A predicted component is a true positive if it
  touches a ground-truth duct; a ground-truth duct is found if any prediction touches it.
  precision = TP_pred / n_pred, recall = found_gt / n_gt. Also pixel Dice.
Rings (tolerance): a predicted boundary pixel is correct if a true boundary pixel lies within
  tol px; a true boundary pixel is found if a predicted one lies within tol px.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

IGNORE = 255


class ValAccumulator:
    def __init__(self, threshold=0.5, min_px=10, tol=3):
        self.th, self.min_px, self.tol = threshold, min_px, tol
        self.c = dict(dp_tp=0, dp_n=0, dg_found=0, dg_n=0, d_inter=0, d_sum=0,
                      rp_ok=0, rp_n=0, rg_found=0, rg_n=0)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, duct: torch.Tensor, ring: torch.Tensor) -> None:
        prob = torch.sigmoid(logits.float())
        # ---- rings on the device: tolerance via max-pool dilation
        rv = ring != IGNORE
        rp = (prob[:, 1] > self.th) & rv
        rg = (ring == 1)
        k = 2 * self.tol + 1
        dil = lambda x: F.max_pool2d(x.float()[:, None], k, 1, self.tol)[:, 0] > 0
        self.c["rp_ok"] += int((rp & dil(rg)).sum()); self.c["rp_n"] += int(rp.sum())
        self.c["rg_found"] += int((rg & dil(rp)).sum()); self.c["rg_n"] += int(rg.sum())
        # ---- ducts on the CPU: connected components
        dp_all = ((prob[:, 0] > self.th) & (duct != IGNORE)).cpu().numpy()
        dg_all = (duct == 1).cpu().numpy()
        for dp, dg in zip(dp_all, dg_all):
            self.c["d_inter"] += int((dp & dg).sum()); self.c["d_sum"] += int(dp.sum() + dg.sum())
            lp, n_p = ndimage.label(dp)
            if n_p:
                sizes = ndimage.sum(dp, lp, np.arange(1, n_p + 1))
                keep = np.flatnonzero(sizes >= self.min_px) + 1
                lp = np.where(np.isin(lp, keep), lp, 0)
                hit = np.unique(lp[dg & (lp > 0)])
                self.c["dp_tp"] += len(hit); self.c["dp_n"] += len(keep)
            lg, n_g = ndimage.label(dg)
            if n_g:
                found = np.unique(lg[(lp > 0) & (lg > 0)]) if n_p else []
                self.c["dg_found"] += len(found); self.c["dg_n"] += n_g

    def result(self) -> dict:
        c = self.c
        f = lambda a, b: a / b if b else float("nan")
        dp, dr = f(c["dp_tp"], c["dp_n"]), f(c["dg_found"], c["dg_n"])
        rp, rr = f(c["rp_ok"], c["rp_n"]), f(c["rg_found"], c["rg_n"])
        f1 = lambda p, r: 2 * p * r / (p + r) if p + r > 0 else 0.0
        return {"duct_P": dp, "duct_R": dr, "duct_F1": f1(dp, dr),
                "duct_dice": f(2 * c["d_inter"], c["d_sum"]),
                "ring_P": rp, "ring_R": rr, "ring_F1": f1(rp, rr),
                "n_pred_ducts": c["dp_n"], "n_gt_ducts": c["dg_n"]}
