"""Step 1 of the CT-Mamba diagnostic: run CT-Mamba on this Mac and check it is the real model.

    python scripts/diagnostic_sanity.py [--device mps|cpu]

1. Loads the trained weights (dgx_results/best_from11.pth, epoch 237) through the repo wrapper,
   with the pure-PyTorch selective scan (ldct/diagnostic/cpu_scan.py). Tries "mps" first, falls
   back to "cpu" if an operation fails.
2. Times one 64x64 forward pass.
3. Checks the instrumented forward (ldct/diagnostic/trace.py) gives the SAME output as the
   unmodified wrapper on a real quarter-dose patch (max abs difference < 1e-4, unit space).
4. Denoises 3 real quarter-dose liver patches of training patient L067 and reports PSNR vs
   full dose (soft-tissue window -160..240 HU, ldct/metrics.py), to confirm sensible denoising.
Writes results/diagnostic/sanity.md. Exits 1 if a check fails.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldct.data import hu_to_unit, unit_to_hu   # noqa: E402
from ldct.diagnostic.cpu_scan import load_ct_mamba   # noqa: E402
from ldct.diagnostic.trace import trace   # noqa: E402
from ldct.metrics import score   # noqa: E402

WEIGHTS = "dgx_results/best_from11.pth"
# real liver patches of training patient L067 (slice, x, y): checked visually, mean 126-145 HU
LIVER = [(480, 96, 160), (500, 128, 128), (500, 96, 192)]


def patch(kind, sl, x, y):
    return np.load(f"data/mayo/L067/{kind}/L067_{sl:04d}.npy").astype(np.float32)[y:y + 64, x:x + 64]


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    dev = a.device if (a.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    lines, ok = ["# Step 1 sanity checks (CT-Mamba on this Mac)", ""], True
    x0 = torch.from_numpy(hu_to_unit(patch("quarter", *LIVER[0])))[None, None]
    try:
        model, meta = load_ct_mamba(WEIGHTS, dev)
        with torch.no_grad():
            model(x0.to(dev))
    except Exception as e:   # an op not supported on the Apple GPU -> CPU
        print(f"{dev} failed ({type(e).__name__}: {e}); falling back to cpu")
        dev = "cpu"
        model, meta = load_ct_mamba(WEIGHTS, dev)
    lines += [f"- Weights: `{WEIGHTS}` (epoch {meta.get('epoch')}), loaded with strict=True through "
              f"`ldct.models.build_model('ct_mamba')`; denoiser parameters: {sum(p.numel() for p in model.net.parameters()):,}",
              f"- Device: **{dev}** (PyTorch {torch.__version__}); selective scan: pure-PyTorch port of mamba_ssm's selective_scan_ref"]

    x = x0.to(dev)
    with torch.no_grad():
        model(x); sync(dev)                       # warm-up
        t = time.time(); y_wrap = model(x); sync(dev); dt = time.time() - t
        y_tr = trace(model, x)["output"]
    diff = float((y_wrap - y_tr).abs().max())
    lines += [f"- One 64x64 forward pass: **{dt:.2f} s**", "",
              "## Wrapper vs instrumented forward (same real quarter-dose patch)",
              f"max |difference| = **{diff:.2e}** in unit space (must be < 1e-4): {'PASS' if diff < 1e-4 else 'FAIL'}"]
    ok &= diff < 1e-4

    lines += ["", "## Denoising check on 3 real liver patches (L067, training patient)",
              "| patch (slice, x, y) | quarter dose PSNR | CT-Mamba PSNR | gain |", "|---|---|---|---|"]
    gains = []
    for sl, px, py in LIVER:
        q, f = patch("quarter", sl, px, py), patch("full", sl, px, py)
        with torch.no_grad():
            out = model(torch.from_numpy(hu_to_unit(q))[None, None].to(dev)).cpu().numpy()[0, 0]
        pq, po = score(q, f)["psnr"], score(unit_to_hu(out), f)["psnr"]
        gains.append(po - pq)
        lines.append(f"| {sl}, {px}, {py} | {pq:.2f} dB | {po:.2f} dB | {po - pq:+.2f} dB |")
    sensible = all(g > 1.0 for g in gains)
    lines += ["", f"Denoising is sensible (every patch gains > 1 dB): {'PASS' if sensible else 'FAIL'}"]
    ok &= sensible
    lines += ["", f"**Overall: {'ALL CHECKS PASSED' if ok else 'A CHECK FAILED'}**"]
    os.makedirs("results/diagnostic", exist_ok=True)
    open("results/diagnostic/sanity.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
