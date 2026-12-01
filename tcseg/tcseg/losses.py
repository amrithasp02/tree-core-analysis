"""Masked losses: pixels labelled 255 contribute nothing.

Duct: Focal Tversky (Abraham & Khan 2019), TI = TP / (TP + alpha*FN + beta*FP), loss (1-TI)^gamma.
      alpha > beta penalises missed ducts more than false alarms.
      Ablation switch (config loss.duct): "tversky" (default) | "bce_dice" | "bce" (plain masked BCE,
      the loss of the prior ring/duct papers).
Ring: BCE + soft Dice on the thin-line boundary label.
Both are computed over all valid pixels of the batch; a batch with no valid pixels for a head
gives exactly 0 for that head (e.g. crops from ring-ignored cores).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = 255


def _valid(logits: torch.Tensor, target: torch.Tensor):
    m = target != IGNORE
    return logits.float()[m], (target[m] == 1).float(), m


def focal_tversky(logits, target, alpha=0.7, beta=0.3, gamma=0.75, eps=1.0, floor=1e-6):
    x, t, m = _valid(logits, target)
    if x.numel() == 0:
        return logits.sum() * 0.0
    p = torch.sigmoid(x)
    tp, fn, fp = (p * t).sum(), ((1 - p) * t).sum(), (p * (1 - t)).sum()
    ti = (tp + eps) / (tp + alpha * fn + beta * fp + eps)
    # d/dx x^gamma = gamma * x^(gamma-1) is infinite at x = 0 for gamma < 1. A (near-)perfect batch
    # makes 1 - TI round to exactly 0, giving NaN gradients that poison the weights. Flooring
    # changes the loss only where it is already < floor^gamma (~3e-5), with zero gradient there.
    return (1 - ti).clamp_min(floor) ** gamma


def bce_dice(logits, target, eps=1.0):
    x, t, m = _valid(logits, target)
    if x.numel() == 0:
        return logits.sum() * 0.0
    bce = F.binary_cross_entropy_with_logits(x, t)
    p = torch.sigmoid(x)
    dice = 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)
    return bce + dice


def bce(logits, target):
    x, t, m = _valid(logits, target)
    if x.numel() == 0:
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(x, t)


DUCT_LOSSES = {"tversky": focal_tversky, "bce_dice": bce_dice, "bce": bce}


class JointLoss(torch.nn.Module):
    def __init__(self, lambda_duct=1.0, lambda_ring=1.0, alpha=0.7, beta=0.3, gamma=0.75,
                 duct: str = "tversky"):
        super().__init__()
        if duct not in DUCT_LOSSES:
            raise ValueError(f"loss.duct must be one of {list(DUCT_LOSSES)}, got {duct!r}")
        self.ld, self.lr = lambda_duct, lambda_ring
        self.tv = dict(alpha=alpha, beta=beta, gamma=gamma)
        self.duct = duct

    def forward(self, logits, duct, ring):
        if self.duct == "tversky":
            l_duct = focal_tversky(logits[:, 0], duct, **self.tv)
        else:
            l_duct = DUCT_LOSSES[self.duct](logits[:, 0], duct)
        l_ring = bce_dice(logits[:, 1], ring)
        return self.ld * l_duct + self.lr * l_ring, {"duct": l_duct.detach(), "ring": l_ring.detach()}
