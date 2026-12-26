"""Post-hoc methods on top of a frozen denoiser f (docs/success_criteria_lesion_posthoc.md).

All work in HU on (n, 64, 64) numpy arrays: y = noisy input, out = f(y).
  blend(y, out, t)            = (1-t) out + t y                       (the control)
  mf_gate(y, out, tau, stats) = out + g * (G_s * r)                   (M1, r = y - out)
  sos: needs the denoiser again, see run script                       (M2)
"""
import numpy as np
from scipy.ndimage import gaussian_filter

SIGMAS = (0.7, 1.1, 1.6, 2.4, 3.5)   # px, matched to 2-10 mm discs at 0.7 mm/px


def blend(y, out, t):
    return (1.0 - t) * out + t * y


def _filtered(r, sigma):
    return np.stack([gaussian_filter(ri, sigma, mode="reflect") for ri in r])


def residual_stats(r_free):
    """Noise std of the Gaussian-filtered residual at each scale, from lesion-free TUNE patches
    (centre 48x48 to avoid border effects)."""
    return {s: float(_filtered(r_free, s)[:, 8:-8, 8:-8].std()) for s in SIGMAS}


def mf_gate(y, out, tau, stats, width=0.5, return_gate=False):
    r = y - out
    best_z = np.full(r.shape, -np.inf)
    best_f = np.zeros_like(r)
    for s in SIGMAS:
        f = _filtered(r, s)
        z = np.abs(f) / stats[s]
        take = z > best_z
        best_z = np.where(take, z, best_z)
        best_f = np.where(take, f, best_f)
    g = 1.0 / (1.0 + np.exp(-(best_z - tau) / width))
    res = out + g * best_f
    return (res, g) if return_gate else res
