"""Object-level duct matching, copied verbatim from eecs542-treecore/src/evaluate.py (Jaemin, Oct 2026)
so that eval_objects.py needs nothing outside this repo and reports the same numbers as the October work.

  components   connected components (scipy.ndimage.label, 4-connectivity)
  match_one    one-to-one Hungarian matching on component IoU; TP if IoU >= iou_thr
  any_overlap  Fabijanska & Cahalan 2023 style: a duct is found if any prediction touches it
  prf          precision, recall, F1 from counts
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


def components(mask):
    lab, n = ndimage.label(mask)
    return lab, n


def match_one(gt_lab, n_gt, pr_lab, n_pr, iou_thr):
    """One-to-one Hungarian matching on component IoU.

    Returns (tp, fp, fn, [(gt_area, pred_area, iou), ...]) for matched pairs.
    """
    if n_gt == 0 and n_pr == 0:
        return 0, 0, 0, []
    if n_gt == 0:
        return 0, n_pr, 0, []
    if n_pr == 0:
        return 0, 0, n_gt, []

    gt_area = np.bincount(gt_lab.ravel(), minlength=n_gt + 1)[1:]
    pr_area = np.bincount(pr_lab.ravel(), minlength=n_pr + 1)[1:]

    # pairwise intersections in one pass over the overlapping pixels only
    both = (gt_lab > 0) & (pr_lab > 0)
    pair_idx = (gt_lab[both].astype(np.int64) - 1) * n_pr + (pr_lab[both].astype(np.int64) - 1)
    inter = np.bincount(pair_idx, minlength=n_gt * n_pr).reshape(n_gt, n_pr)

    union = gt_area[:, None] + pr_area[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)

    rows, cols = linear_sum_assignment(-iou)
    pairs = []
    tp = 0
    for r, c in zip(rows, cols):
        if iou[r, c] >= iou_thr:
            tp += 1
            pairs.append((int(gt_area[r]), int(pr_area[c]), float(iou[r, c])))
    return tp, n_pr - tp, n_gt - tp, pairs


def any_overlap(gt_lab, n_gt, pr_lab, n_pr):
    """Fabijanska & Cahalan style: detection = at least one pixel of overlap."""
    if n_gt == 0 and n_pr == 0:
        return 0, 0, 0
    both = (gt_lab > 0) & (pr_lab > 0)
    hit_gt = np.unique(gt_lab[both])
    hit_pr = np.unique(pr_lab[both])
    found = int(hit_gt.size)          # GT ducts touched by some prediction
    useful = int(hit_pr.size)         # predictions touching some GT
    return found, useful, 0
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f
