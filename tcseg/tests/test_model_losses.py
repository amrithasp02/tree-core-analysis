"""Tests for losses (masking), validation metrics and model construction.

run: python -m pytest tests -q
"""
import numpy as np
import pytest
import torch

from tcseg.losses import JointLoss, bce, bce_dice, focal_tversky
from tcseg.model import build_model, param_groups
from tcseg.train import load_config, lr_lambda
from tcseg.val_metrics import ValAccumulator


def _toy():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 32, 32, generator=g)
    target = (torch.rand(2, 32, 32, generator=g) > 0.9).long()
    return logits, target


@pytest.mark.parametrize("fn", [focal_tversky, bce_dice, bce])
def test_ignored_pixels_do_not_change_loss(fn):
    logits, target = _toy()
    t = target.clone(); t[:, :8] = 255
    base = fn(logits, t)
    lg = logits.clone(); lg[:, :8] = 50.0                       # wild logits under the mask
    assert torch.allclose(fn(lg, t), base)


@pytest.mark.parametrize("fn", [focal_tversky, bce_dice, bce])
def test_all_ignored_gives_zero_with_grad(fn):
    logits, _ = _toy(); logits.requires_grad_(True)
    loss = fn(logits, torch.full((2, 32, 32), 255))
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None and torch.all(logits.grad == 0)


def test_focal_tversky_penalises_misses_more_than_false_alarms():
    t = torch.zeros(1, 10, 10, dtype=torch.long); t[0, :5, :5] = 1   # 25 positives
    miss = torch.full((1, 10, 10), -20.0)                            # predicts nothing
    fa = torch.full((1, 10, 10), -20.0); fa[0, :5, :5] = 20; fa[0, 5:, 5:] = 20   # 25 FP extra
    assert focal_tversky(miss, t) > focal_tversky(fa, t)


def test_joint_loss_combines_heads():
    logits = torch.randn(2, 2, 16, 16)
    d = (torch.rand(2, 16, 16) > 0.9).long(); r = torch.full((2, 16, 16), 255)
    loss, parts = JointLoss(1.0, 1.0)(logits, d, r)
    assert float(parts["ring"]) == 0.0 and torch.isclose(loss, parts["duct"])


@pytest.mark.parametrize("name,fn", [("bce_dice", bce_dice), ("bce", bce)])
def test_joint_loss_duct_switch(name, fn):
    logits = torch.randn(2, 2, 16, 16)
    d = (torch.rand(2, 16, 16) > 0.9).long(); d[:, :4] = 255
    r = (torch.rand(2, 16, 16) > 0.95).long()
    loss, parts = JointLoss(1.0, 1.0, duct=name)(logits, d, r)
    assert torch.isclose(parts["duct"], fn(logits[:, 0], d))
    assert torch.isclose(parts["ring"], bce_dice(logits[:, 1], r))      # ring head unchanged
    assert torch.isclose(loss, parts["duct"] + parts["ring"])
    with pytest.raises(ValueError):
        JointLoss(1.0, 1.0, duct="nope")


def test_bcedice_configs_differ_only_in_duct_loss():
    from tcseg.train import PKG_ROOT
    for dec in ["unet", "segformer"]:
        ref = load_config(PKG_ROOT / "configs" / f"random_{dec}.yaml")
        abl = load_config(PKG_ROOT / "configs" / f"random_{dec}_bcedice.yaml")
        assert ref["loss"]["duct"] == "tversky" and abl["loss"]["duct"] == "bce_dice"
        assert {k for k in ref if ref[k] != abl[k]} == {"name", "loss"}
        assert {k for k in ref["loss"] if ref["loss"][k] != abl["loss"][k]} == {"duct"}
    over = load_config(PKG_ROOT / "configs" / "random_unet.yaml", ["loss.duct=bce"])
    assert over["loss"]["duct"] == "bce" and over["loss"]["tversky"] == ref["loss"]["tversky"]


def test_val_metrics_perfect_and_empty():
    duct = torch.zeros(1, 64, 64, dtype=torch.long); duct[0, 10:16, 10:16] = 1; duct[0, 40:46, 40:46] = 1
    ring = torch.zeros(1, 64, 64, dtype=torch.long); ring[0, :, 30] = 1
    perfect = torch.stack([duct * 40.0 - 20, ring * 40.0 - 20], 1)
    acc = ValAccumulator(); acc.update(perfect, duct, ring); r = acc.result()
    assert r["duct_F1"] == 1.0 and r["ring_F1"] == 1.0 and r["n_gt_ducts"] == 2
    acc = ValAccumulator(); acc.update(torch.full((1, 2, 64, 64), -20.0), duct, ring); r = acc.result()
    assert r["duct_F1"] == 0.0 and r["duct_R"] == 0.0


def test_val_ring_tolerance():
    ring = torch.zeros(1, 32, 32, dtype=torch.long); ring[0, :, 10] = 1
    shifted = torch.full((1, 2, 32, 32), -20.0); shifted[0, 1, :, 12] = 20     # 2 px off
    acc = ValAccumulator(tol=3); acc.update(shifted, torch.zeros_like(ring), ring)
    assert acc.result()["ring_F1"] == 1.0
    acc = ValAccumulator(tol=1); acc.update(shifted, torch.zeros_like(ring), ring)
    assert acc.result()["ring_F1"] == 0.0


@pytest.mark.parametrize("decoder", ["unet", "segformer"])
def test_model_outputs_two_full_res_channels(decoder):
    m = build_model(decoder, weights=None)
    with torch.no_grad():
        out = m(torch.zeros(1, 3, 128, 128))
    assert out.shape == (1, 2, 128, 128)
    groups = param_groups(m, 6e-5, 10, 0.01)
    assert sorted({round(g["lr"], 12) for g in groups}) == pytest.approx([6e-5, 6e-4])
    assert sum(len(g["params"]) for g in groups) == len(list(m.parameters()))


def test_lr_schedule_warmup_then_poly():
    f = lr_lambda(10, 110, 1.0)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.5) and f(110) == 0.0


def test_configs_load_and_differ_only_in_sampler_and_decoder():
    from tcseg.train import PKG_ROOT
    cfgs = {n: load_config(PKG_ROOT / "configs" / f"{n}.yaml")
            for n in ["random_unet", "random_segformer", "sliding_unet", "sliding_segformer"]}
    strip = lambda c: {k: v for k, v in c.items() if k != "name"}
    ref = strip(cfgs["random_unet"])
    for n, c in cfgs.items():
        c = strip(c)
        diff = {k for k in ref if ref[k] != c[k]}
        assert diff <= {"sampler", "model"}, (n, diff)
        assert {k for k in ref["sampler"] if ref["sampler"][k] != c["sampler"][k]} <= {"kind"}
        assert {k for k in ref["model"] if ref["model"][k] != c["model"][k]} <= {"decoder"}
    over = load_config(PKG_ROOT / "configs" / "random_unet.yaml", ["train.epochs=1", "data.workers=0"])
    assert over["train"]["epochs"] == 1 and over["data"]["workers"] == 0


@pytest.mark.parametrize("logit", [-30.0, -60.0, -104.0])
def test_focal_tversky_confident_duct_free_batch_has_finite_grad(logit):
    # regression: before the floor, (1 - TI) rounded to 0 and x**0.75 gave NaN gradients
    t = torch.zeros(8, 64, 64, dtype=torch.long)
    x = torch.full((8, 64, 64), logit, requires_grad=True)
    loss = focal_tversky(x, t); loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()


def test_focal_tversky_perfect_batch_with_ducts_has_finite_grad():
    t = torch.zeros(2, 64, 64, dtype=torch.long); t[0, 10:16, 10:16] = 1
    x = torch.full((2, 64, 64), -40.0); x[0, 10:16, 10:16] = 40.0
    x.requires_grad_(True)
    loss = focal_tversky(x, t); loss.backward()
    assert loss.item() < 1e-4 and torch.isfinite(x.grad).all()


def test_focal_tversky_floor_does_not_change_ordinary_losses():
    logits, target = _toy()
    ti_loss = focal_tversky(logits, target)
    assert torch.isclose(ti_loss, focal_tversky(logits, target, floor=0.0))


def test_sliding512_config_differs_only_in_sampler_grid():
    from tcseg.train import PKG_ROOT
    a = load_config(PKG_ROOT / "configs" / "sliding_segformer.yaml")
    b = load_config(PKG_ROOT / "configs" / "sliding512_segformer.yaml")
    diff = {k for k in a if k != "name" and a[k] != b[k]}
    assert diff == {"sampler"}
    assert {k for k in a["sampler"] if a["sampler"][k] != b["sampler"][k]} == {"stride", "epoch_crops"}


@pytest.mark.parametrize("name,loss,select", [
    ("ductonly", {"lambda_ring": 0.0}, "duct"),
    ("ringonly", {"lambda_duct": 0.0}, "ring"),
    ("lring0p5", {"lambda_ring": 0.5}, "score"),
    ("lring2", {"lambda_ring": 2.0}, "score"),
])
def test_lambda_configs_differ_only_in_loss_weights(name, loss, select):
    from tcseg.train import PKG_ROOT, SELECT
    ref = load_config(PKG_ROOT / "configs" / "random_segformer.yaml")
    c = load_config(PKG_ROOT / "configs" / f"random_segformer_{name}.yaml")
    assert {k for k in ref if k != "name" and ref[k] != c[k]} <= {"loss", "val"}
    assert {k: c["loss"][k] for k in loss} == loss
    assert {k for k in ref["loss"] if ref["loss"][k] != c["loss"][k]} == set(loss)
    assert c["val"]["select"] == select and select in SELECT
    assert {k for k in ref["val"] if ref["val"][k] != c["val"][k]} <= {"select"}
