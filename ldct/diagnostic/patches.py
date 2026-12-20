"""Paired test patches for the CT-Mamba diagnostic.

Selection (decided with the user, 20 Dec): Mayo L067's liver is contrast-enhanced (126-145 HU),
so the spec's 40-90 HU rule picked thigh/pelvis muscle. Liver rule instead:
  full-dose 64x64 patch, mean 100-170 HU, std < 45 HU, slices 420-520 (where L067's liver is),
  patch centre in the image's left half (patient's right = liver side), at most one patch per
  slice, slices at least 2 apart (44 patches possible), random choice with a fixed seed. Every chosen patch is checked
  visually (results/diagnostic/patches_overview.png).
Training patient only (L067); L506 is never touched.

Tumour: disc at the patch centre (31.5, 31.5), soft sigmoid edge whose 10-90 % width is 1 px:
  t(d) = c * sigmoid((r - d) / s),  s = 1 / (2 ln 9) = 0.228 px
Pairs with IDENTICAL noise (real Mayo noise = quarter minus full dose at the same place):
  A = full + tumour + noise = quarter + tumour,   B = full + noise = quarter
  A0 = full + tumour,  B0 = full                  (no-noise control)
"""
import glob
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PIXEL_MM = 0.7          # no Mayo pixel-spacing metadata on this Mac: ASSUMED (spec default), logged
SIGMOID_S = 1.0 / (2 * np.log(9.0))
CENTRE = 31.5
RULE = dict(patient="L067", slices=(420, 520), mean=(100.0, 170.0), std_max=45.0, stride=16, min_gap=2)


def load(kind, sl, root="data/mayo", patient="L067"):
    return np.load(os.path.join(root, patient, kind, f"{patient}_{sl:04d}.npy")).astype(np.float32)


def candidates(root="data/mayo"):
    r = RULE
    out = []
    for f in sorted(glob.glob(os.path.join(root, r["patient"], "full", "*.npy"))):
        sl = int(os.path.basename(f)[-8:-4])
        if not r["slices"][0] <= sl <= r["slices"][1]:
            continue
        a = np.load(f).astype(np.float32)
        w = sliding_window_view(a, (64, 64))[::r["stride"], ::r["stride"]]
        m, s = w.mean((-1, -2)), w.std((-1, -2))
        ys, xs = np.nonzero((m > r["mean"][0]) & (m < r["mean"][1]) & (s < r["std_max"]))
        for y, x in zip(ys, xs):
            X, Y = int(x * r["stride"]), int(y * r["stride"])
            if X + 32 < 256:
                out.append((sl, X, Y, float(m[y, x]), float(s[y, x])))
    return out


def choose(n, seed=0, root="data/mayo"):
    """n patches, at most one per slice, slices >= min_gap apart, fixed seed."""
    cand = candidates(root)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cand))
    chosen, used = [], []
    for i in order:
        c = cand[i]
        if all(abs(c[0] - u) >= RULE["min_gap"] for u in used):
            chosen.append(c); used.append(c[0])
        if len(chosen) == n:
            break
    return chosen, len(cand)


def tumour(d_mm, c_hu, pixel_mm=PIXEL_MM, size=64):
    """Soft-edged disc (HU) and the masks used for measuring: distance map d (px) and radius r (px)."""
    r = d_mm / pixel_mm / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt((yy - CENTRE) ** 2 + (xx - CENTRE) ** 2)
    t = c_hu / (1.0 + np.exp(-(r - d) / SIGMOID_S))
    return t.astype(np.float32), d, r


def masks(d, r, ring_px=3.0):
    """64x64 masks: disc (d <= r), interior (d < r - ring/2), edge ring (|d - r| <= ring/2),
    region = disc plus the outer half of the ring (d <= r + ring/2)."""
    h = ring_px / 2.0
    return {"disc": d <= r, "interior": d < r - h, "ring": np.abs(d - r) <= h, "region": d <= r + h}
