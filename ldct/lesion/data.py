"""Patches and lesion pairs for the post-hoc lesion study (docs/success_criteria_lesion_posthoc.md).

Mayo L067 only. Split by slice: tune 420-459, test 470-530. Patches 64x64 in the liver
(full-dose mean 100-170 HU, std < 45 HU, left image half), non-overlapping within a slice
(centres >= 64 px apart in x or y), random order with a fixed seed.
"""
import numpy as np

from ldct.diagnostic import patches as P

SPLITS = {"tune": (420, 459), "test": (470, 530)}
SIZES_MM = (2, 3, 4, 6, 8, 10)
CONTRASTS = (-10, -20, -40)


def choose_split(split, seed=0, max_per_slice=None):
    lo, hi = SPLITS[split]
    old = dict(P.RULE)
    P.RULE["slices"] = (lo, hi)
    try:
        cand = P.candidates()
    finally:
        P.RULE.clear(); P.RULE.update(old)
    rng = np.random.default_rng(seed)
    chosen = []
    for i in rng.permutation(len(cand)):
        sl, x, y = cand[i][:3]
        same = [c for c in chosen if c[0] == sl]
        if max_per_slice and len(same) >= max_per_slice:
            continue
        if all(max(abs(x - c[1]), abs(y - c[2])) >= 64 for c in same):
            chosen.append((sl, x, y))
    return sorted(chosen)


def load_patch(sl, x, y):
    full = P.load("full", sl)[y:y + 64, x:x + 64]
    quarter = P.load("quarter", sl)[y:y + 64, x:x + 64]
    return full, quarter


def lesion(d_mm, c_hu):
    return P.tumour(d_mm, c_hu)[0]


def disc_mask(d_mm):
    t, d, r = P.tumour(d_mm, -1.0)
    return d <= r
