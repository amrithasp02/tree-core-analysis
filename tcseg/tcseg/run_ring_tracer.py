"""Run ring_tracer/ (CooRecorder points -> traced ring-boundary labels) on every core.

usage: python -m tcseg.run_ring_tracer --registry data/processed/registry.json \
           --out data/processed/rings --workers 4

Per core writes OUT/<core>/{<core>_ring_label.png, <core>_ring_traces.json,
<core>_ring_label_review.png, log.txt}; large intermediates are deleted.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

TRACER = Path(__file__).resolve().parents[2] / "ring_tracer" / "run_all.py"
HEAVY = ["E.npy", "features_raw.npz", "traces.npz"]


def run_one(core: str, tif: str, pos: str, out: Path, force: bool) -> tuple[str, str]:
    d = out / core
    if (d / f"{core}_ring_label.png").exists() and not force:
        return core, "cached"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "log.txt", "w") as log:
        r = subprocess.run([sys.executable, str(TRACER), tif, pos, str(d), core],
                           stdout=log, stderr=subprocess.STDOUT)
    for h in HEAVY:
        (d / h).unlink(missing_ok=True)
    if r.returncode != 0:
        return core, "FAILED (see log.txt)"
    status = [l for l in (d / "log.txt").read_text().splitlines() if l.startswith("{")]
    return core, status[-1] if status else "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=Path, default=Path("data/processed/registry.json"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/rings"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cores", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    reg = [r for r in json.loads(a.registry.read_text()) if r["include"] and r["pos"]]
    if a.cores:
        reg = [r for r in reg if r["core"] in a.cores]
    # biggest first so the long ones don't straggle at the end
    reg.sort(key=lambda r: -(r["H"] * r["W"]))
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, r["core"], str(Path(r["tif"]).resolve()),
                          str(Path(r["pos"]).resolve()), a.out.resolve(), a.force) for r in reg]
        for f in as_completed(futs):
            core, msg = f.result()
            print(f"{core:30s} {msg}", flush=True)


if __name__ == "__main__":
    main()
