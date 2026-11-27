"""Train / val / test split by tree, stratified by species and label kind.

usage: python -m tcseg.data.splits --manifest PROCESSED/manifest.csv --out splits/split_v1.json

* Unit = tree: both cores of a tree (A/B) always land in the same set.
* Per species: n_val = round(f_val * n), n_test = round(f_test * n), with at least one test
  tree when a species has >= 2 trees and at least one val tree when it has >= 4.
* Within a species, test/val counts are shared between CSV-circle trees and ROI trees in
  proportion (largest remainder), so area-ratio metrics (ROI only) have test cores.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _alloc(total: int, sizes: list[int]) -> list[int]:
    """Split `total` across groups proportionally to `sizes` (largest remainder), capped by size."""
    if total == 0 or sum(sizes) == 0:
        return [0] * len(sizes)
    raw = [total * s / sum(sizes) for s in sizes]
    out = [min(int(r), s) for r, s in zip(raw, sizes)]
    for i in sorted(range(len(sizes)), key=lambda i: -(raw[i] - int(raw[i]))):
        if sum(out) >= total:
            break
        if out[i] < sizes[i]:
            out[i] += 1
    return out


def make_split(manifest: str | Path, seed: int = 0, f_val: float = 0.15, f_test: float = 0.15) -> dict:
    with open(manifest) as fh:
        rows = [r for r in csv.DictReader(fh) if r["include"] == "True"]
    trees: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        trees[r["tree"]].append(r)
    rng = np.random.default_rng(seed)
    assign: dict[str, str] = {}
    by_species: dict[str, list[str]] = defaultdict(list)
    for t, rs in sorted(trees.items()):
        by_species[rs[0]["species"]].append(t)
    for sp, ts in sorted(by_species.items()):
        n = len(ts)
        n_test = max(round(f_test * n), 1 if n >= 2 else 0)
        n_val = max(round(f_val * n), 1 if n >= 4 else 0)
        kinds = {"csv": [t for t in ts if any(r["duct_kind"] == "csv" for r in trees[t])]}
        kinds["roi"] = [t for t in ts if t not in kinds["csv"]]
        groups = [sorted(kinds["csv"]), sorted(kinds["roi"])]
        for g in groups:
            rng.shuffle(g)
        te = _alloc(n_test, [len(g) for g in groups])
        va = _alloc(n_val, [len(g) - k for g, k in zip(groups, te)])
        for g, a, b in zip(groups, te, va):
            for i, t in enumerate(g):
                assign[t] = "test" if i < a else "val" if i < a + b else "train"
    out = {"seed": seed, "fractions": {"val": f_val, "test": f_test}, "unit": "tree",
           "train": [], "val": [], "test": [], "core_tree": {}}
    for t, rs in sorted(trees.items()):
        for r in rs:
            out[assign[t]].append(r["core"]); out["core_tree"][r["core"]] = t
    for k in ("train", "val", "test"):
        out[k].sort()
    check_split(out)
    return out


def check_split(s: dict) -> None:
    seen: dict[str, str] = {}
    for k in ("train", "val", "test"):
        for c in s[k]:
            t = s["core_tree"][c]
            if seen.setdefault(t, k) != k:
                raise AssertionError(f"tree {t} is in both {seen[t]} and {k}")
    cores = s["train"] + s["val"] + s["test"]
    if len(cores) != len(set(cores)):
        raise AssertionError("a core appears in more than one set")


def load_split(path: str | Path) -> dict:
    s = json.loads(Path(path).read_text())
    check_split(s)
    return s


def summary(s: dict, manifest: str | Path) -> str:
    with open(manifest) as fh:
        info = {r["core"]: r for r in csv.DictReader(fh)}
    lines = []
    for k in ("train", "val", "test"):
        cs = s[k]
        sp = defaultdict(int)
        for c in cs:
            sp[info[c]["species"]] += 1
        n_csv = sum(info[c]["duct_kind"] == "csv" for c in cs)
        ducts = sum(int(info[c]["n_ducts"]) for c in cs)
        trees = len({s["core_tree"][c] for c in cs})
        lines.append(f"{k:5s}: {len(cs):2d} cores / {trees:2d} trees | {dict(sorted(sp.items()))} | "
                     f"csv-circle cores {n_csv} | ducts {ducts}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="splits/split_v1.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    s = make_split(a.manifest, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(s, indent=1))
    print(summary(s, a.manifest))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
