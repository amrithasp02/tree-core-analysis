"""Sanity check for the tcseg env on a GPU node: CUDA, pretrained MiT-B5 U-Net, step timing."""
import time

import torch
import segmentation_models_pytorch as smp

print(f"torch {torch.__version__} | cuda build {torch.version.cuda} | smp {smp.__version__}")
print(f"cuda available: {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "CUDA not available"
props = torch.cuda.get_device_properties(0)
print(f"gpu: {props.name} | {props.total_memory / 1e9:.1f} GB")

dev = "cuda"
model = smp.Unet("mit_b5", encoder_weights="imagenet", classes=2).to(dev)
print("pretrained MiT-B5 U-Net built (2 output channels: duct, ring)")

H = W = 512
B = 8
x = torch.randn(B, 3, H, W, device=dev)
y = (torch.rand(B, 2, H, W, device=dev) > 0.99).float()

for amp in (False, True):
    opt = torch.optim.AdamW(model.parameters(), 6e-5)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(8):
        torch.cuda.synchronize()
        t = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), y)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.time() - t)
    s = sum(times[3:]) / len(times[3:])
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"RESULT {H}x{W} bs{B} {'bf16' if amp else 'fp32'}: {s:.3f} s/step, "
          f"{B / s:.1f} img/s, peak mem {peak:.1f} GB, loss {loss.item():.4f}")

print("GPU CHECK PASSED")
