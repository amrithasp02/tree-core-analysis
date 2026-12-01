"""Train the two-head duct + ring model.

usage: python -m tcseg.train --config configs/random_unet.yaml [--seed 1]
           [--set train.epochs=1 data.workers=0 ...] [--max-iters 20] [--resume]

Config files may name a `base:` file whose values they override. The run folder
OUT_ROOT/<name>_s<seed>/ gets: config.yaml, metrics.csv (one row per epoch), best.pt, last.pt.
`best.pt` = epoch with the best val.select metric: score (mean of duct F1 and ring F1, default),
duct (duct F1; for duct-only runs) or ring (ring F1; for ring-only runs).
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import CoreStore, CropDataset, make_sampler, val_positions
from .data.splits import load_split
from .losses import JointLoss
from .model import build_model, param_groups
from .val_metrics import ValAccumulator

PKG_ROOT = Path(__file__).resolve().parents[1]
# val.select: which validation number picks best.pt
SELECT = {"score": "score", "duct": "duct_F1", "ring": "ring_F1"}          # .../tcseg (configs/, splits/ live here)


# --------------------------------------------------------------------------- config
def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path, overrides: list[str] = ()) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        cfg = _merge(load_config(path.parent / cfg.pop("base")), cfg)
    for o in overrides:
        k, v = o.split("=", 1)
        d = cfg
        *parents, leaf = k.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = yaml.safe_load(v)
    return cfg


def _resolve(p: str) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else PKG_ROOT / p


# --------------------------------------------------------------------------- helpers
def pick_device(want: str = "auto") -> torch.device:
    if want != "auto":
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_lambda(warmup: int, total: int, power: float):
    def f(it):
        if it < warmup:
            return (it + 1) / warmup
        return max(1 - (it - warmup) / max(total - warmup, 1), 0.0) ** power
    return f


def _batch_to(b, dev):
    return (b["image"].to(dev, non_blocking=True), b["duct"].to(dev, non_blocking=True),
            b["ring"].to(dev, non_blocking=True))


@torch.no_grad()
def validate(model, loader, dev, amp_dtype, cfg) -> dict:
    model.eval()
    acc = ValAccumulator(cfg["val"]["threshold"], cfg["val"]["min_duct_px"], cfg["val"]["ring_tol_px"])
    crit = JointLoss(cfg["loss"]["lambda_duct"], cfg["loss"]["lambda_ring"],
                     duct=cfg["loss"].get("duct", "tversky"), **cfg["loss"]["tversky"])
    losses = []
    for b in loader:
        x, d, r = _batch_to(b, dev)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        loss, _ = crit(out, d, r)
        losses.append(float(loss)); acc.update(out, d, r)
    model.train()
    res = acc.result(); res["val_loss"] = float(np.mean(losses))
    return res


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.epochs=1")
    ap.add_argument("--max-iters", type=int, help="stop early (smoke tests)")
    ap.add_argument("--resume", action="store_true", help="continue from last.pt in the run folder")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    cfg = load_config(_resolve(a.config), a.set)
    if a.seed is not None:
        cfg["train"]["seed"] = a.seed
    seed = cfg["train"]["seed"]
    select = cfg["val"].get("select", "score")
    if select not in SELECT:
        raise ValueError(f"val.select must be one of {list(SELECT)}, got {select!r}")
    run = _resolve(cfg["out_root"]) / f"{cfg['name']}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.manual_seed(seed); np.random.seed(seed)

    dev = pick_device(a.device)
    amp_dtype = torch.bfloat16 if (cfg["train"]["amp"] == "bf16" and dev.type == "cuda") else None
    print(f"run {run} | device {dev} | amp {amp_dtype}", flush=True)

    # ---- data
    D = cfg["data"]
    split = load_split(_resolve(D["split"]))
    t0 = time.time()
    train_store = CoreStore(_resolve(D["processed"]), cores=split["train"])
    val_store = CoreStore(_resolve(D["processed"]), cores=split["val"])
    S = cfg["sampler"]
    sampler = make_sampler(S["kind"], train_store, crop=D["crop"], seed=seed, stride=S["stride"],
                           min_valid=S["min_valid"], n=S["n"], p_duct=S["p_duct"],
                           epoch_crops=S.get("epoch_crops"), match_stride=S.get("match_stride", 256))
    train_ds = CropDataset(train_store, sampler, augment=True, seed=seed)
    val_ds = CropDataset(val_store, val_positions(val_store, D["crop"], S["min_valid"]), augment=False)
    bs, nw = cfg["train"]["batch_size"], D["workers"]
    pin = dev.type == "cuda"
    train_dl = DataLoader(train_ds, bs, shuffle=False, num_workers=nw, drop_last=True, pin_memory=pin)
    val_dl = DataLoader(val_ds, bs, shuffle=False, num_workers=nw, pin_memory=pin)
    print(f"data: {len(train_store)} train / {len(val_store)} val cores, {len(train_ds)} train crops/epoch "
          f"({S['kind']}), {len(val_ds)} val tiles, {time.time() - t0:.0f}s", flush=True)

    # ---- model / optimisation
    M = cfg["model"]
    model = build_model(M["decoder"], M["encoder"], M["weights"]).to(dev)
    O = cfg["optim"]
    opt = torch.optim.AdamW(param_groups(model, O["lr"], O["head_lr_mult"], O["weight_decay"]), betas=(0.9, 0.999))
    epochs = cfg["train"]["epochs"]
    total = epochs * len(train_dl) if a.max_iters is None else min(a.max_iters, epochs * len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(O["warmup_iters"], total, O["poly_power"]))
    crit = JointLoss(cfg["loss"]["lambda_duct"], cfg["loss"]["lambda_ring"],
                     duct=cfg["loss"].get("duct", "tversky"), **cfg["loss"]["tversky"])

    start_epoch, it, best, skipped = 0, 0, -math.inf, 0
    if a.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, it, best = ck["epoch"] + 1, ck["iter"], ck["best"]
        print(f"resumed at epoch {start_epoch}, iter {it}, best {best:.4f}", flush=True)

    fields = ["epoch", "iter", "lr", "train_loss", "train_duct", "train_ring", "val_loss", "duct_P", "duct_R",
              "duct_F1", "duct_dice", "ring_P", "ring_R", "ring_F1", "n_pred_ducts", "n_gt_ducts",
              "score", "grad_norm_mean", "grad_norm_max", "skipped_steps", "epoch_min"]
    csv_path = run / "metrics.csv"
    if not (a.resume and csv_path.exists()):
        with open(csv_path, "w", newline="") as fh:
            csv.writer(fh).writerow(fields)

    log_every = cfg["train"]["log_every"]
    model.train()
    for epoch in range(start_epoch, epochs):
        train_ds.set_epoch(epoch)
        te = time.time(); sums = np.zeros(3); n = 0; gsum = 0.0; gmax = 0.0
        for b in train_dl:
            x, d, r = _batch_to(b, dev)
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(x)
            loss, parts = crit(out, d, r)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # safety net: never let a non-finite loss or gradient reach the weights
            # total grad norm in one call; max_norm=inf means nothing is clipped
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            finite = bool(torch.isfinite(loss) & torch.isfinite(gnorm))
            if finite:
                gsum += float(gnorm); gmax = max(gmax, float(gnorm))
                opt.step()
            else:
                skipped += 1
                print(f"WARNING ep {epoch} it {it}: non-finite loss/grad, update skipped "
                      f"({skipped} so far)", flush=True)
                opt.zero_grad(set_to_none=True)
                it += 1; sched.step()
                if it >= total:
                    break
                continue
            sched.step(); it += 1
            sums += [loss.item(), parts["duct"].item(), parts["ring"].item()]; n += 1
            if it % log_every == 0:
                m = sums / n
                print(f"ep {epoch} it {it}/{total} loss {m[0]:.4f} (duct {m[1]:.4f} ring {m[2]:.4f}) "
                      f"grad norm mean {gsum / n:.2f} max {gmax:.2f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {(time.time() - te) / n:.2f}s/it", flush=True)
            if it >= total:
                break
        res = validate(model, val_dl, dev, amp_dtype, cfg)
        res["score"] = (res["duct_F1"] + res["ring_F1"]) / 2
        m = sums / max(n, 1)
        row = {"epoch": epoch, "iter": it, "lr": sched.get_last_lr()[0], "train_loss": m[0], "train_duct": m[1],
               "train_ring": m[2], "epoch_min": (time.time() - te) / 60, "grad_norm_mean": gsum / max(n, 1),
               "grad_norm_max": gmax, "skipped_steps": skipped, **res}
        with open(csv_path, "a", newline="") as fh:
            csv.writer(fh).writerow([row.get(k) for k in fields])
        print("VAL ep {epoch}: duct P {duct_P:.3f} R {duct_R:.3f} F1 {duct_F1:.3f} dice {duct_dice:.3f} | "
              "ring P {ring_P:.3f} R {ring_R:.3f} F1 {ring_F1:.3f} | score {score:.4f}".format(**row), flush=True)
        state = {"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "iter": it, "metrics": res}
        sel_value = res[SELECT[select]]
        if sel_value > best:
            best = sel_value
            torch.save(state, run / "best.pt")
            print(f"  new best ({SELECT[select]} {best:.4f}) -> best.pt", flush=True)
        torch.save({**state, "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best}, run / "last.pt")
        if it >= total:
            break
    print(f"done: best score {best:.4f} | {run}", flush=True)


if __name__ == "__main__":
    main()
