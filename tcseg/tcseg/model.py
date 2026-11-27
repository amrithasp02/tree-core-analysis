"""Shared MiT encoder + one decoder + two heads (channel 0 = duct logit, channel 1 = ring logit).

A 2-channel output layer on the shared decoder is two independent 1x1 heads (one weight row
each), matching the design on the slide. Decoder is a config choice:
  unet       full-resolution U-Net decoder with skip connections
  segformer  SegFormer all-MLP decoder (predicts at 1/4 resolution, upsampled)
"""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch

DECODERS = {"unet": smp.Unet, "segformer": smp.Segformer}
DUCT, RING = 0, 1


def build_model(decoder: str = "unet", encoder: str = "mit_b5",
                weights: str | None = "imagenet") -> torch.nn.Module:
    if decoder not in DECODERS:
        raise ValueError(f"decoder must be one of {list(DECODERS)}, got {decoder!r}")
    return DECODERS[decoder](encoder, encoder_weights=weights, classes=2)


def param_groups(model: torch.nn.Module, lr: float, head_lr_mult: float = 10.0,
                 weight_decay: float = 0.01) -> list[dict]:
    """Encoder at lr, decoder + heads at lr * head_lr_mult; no weight decay on 1-D params
    (norms, biases, positional terms), as in the previous mmseg SegFormer recipe."""
    groups = {(e, d): [] for e in (True, False) for d in (True, False)}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        groups[(name.startswith("encoder."), p.ndim > 1)].append(p)
    out = []
    for (is_enc, decay), ps in groups.items():
        if ps:
            out.append({"params": ps, "lr": lr if is_enc else lr * head_lr_mult,
                        "weight_decay": weight_decay if decay else 0.0,
                        "name": f"{'encoder' if is_enc else 'decoder+heads'}{'' if decay else ' (no decay)'}"})
    return out
