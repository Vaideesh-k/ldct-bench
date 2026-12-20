"""Tumour-footprint measurements (Step 4 of the diagnostic).

footprint at a stage = A - B (same noise in both, so the noise cancels and what is left is
what the tumour changed). Multi-channel stages: one number per pixel,
sqrt(sum over channels (A_c - B_c)^2). Masks for 32x32 stages: the 64x64 masks averaged over
2x2 blocks and used as weights (so small tumours never vanish to an empty mask).
"""
import numpy as np
import ptwt
import torch
import torch.nn.functional as F


def magnitude(a, b):
    """(B, C, H, W) x2 -> (B, H, W) per-pixel footprint magnitude."""
    return torch.sqrt(((a - b) ** 2).sum(1))


def weights(mask64, size):
    m = torch.from_numpy(mask64.astype(np.float32))[None, None]
    return m[0, 0] if size == 64 else F.avg_pool2d(m, 64 // size)[0, 0]


def wmean(img, w):
    """img (B, H, W), w (H, W) -> (B,) weighted mean; NaN if the mask is empty."""
    s = float(w.sum())
    return (img * w).sum((-1, -2)) / s if s > 0 else torch.full(img.shape[:1], float("nan"))


def band_shares(dA, dH, dV, dD, wavelet, region64):
    """Share of the tumour footprint carried by each band: inverse-DWT with ONLY that band's
    footprint kept (others zero), energy over the tumour region and over the whole patch,
    normalised over the four bands. Inputs: (B, C, 32, 32) band footprints."""
    z = torch.zeros_like(dA)
    parts = {"A": (dA, (z, z, z)), "H": (z, (dH, z, z)), "V": (z, (z, dV, z)), "D": (z, (z, z, dD))}
    w = torch.from_numpy(region64.astype(np.float32)).to(dA.device)
    e_reg, e_all = {}, {}
    for k, c in parts.items():
        img = ptwt.waverec2(c, wavelet)                    # (B, C, 64, 64)
        e = (img ** 2).sum(1)                               # (B, 64, 64)
        e_reg[k] = (e * w).sum((-1, -2)); e_all[k] = e.sum((-1, -2))
    tr, ta = sum(e_reg.values()), sum(e_all.values())
    return ({k: (v / tr).cpu().numpy() for k, v in e_reg.items()}, {k: (v / ta).cpu().numpy() for k, v in e_all.items()})
