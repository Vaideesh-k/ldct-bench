"""Model observers for signal-known-exactly detection of a centred lesion.

Laguerre-Gauss channelized Hotelling observer (LG-CHO), as in the FDA LCD-CT tool and Mayo
CHO studies: channels u_j(r) = sqrt(2)/a * exp(-pi r^2 / a^2) * L_j(2 pi r^2 / a^2), j = 0..J-1,
centred on the lesion; a = channel width. Template w = S^-1 (mean_vA - mean_vB) with S the
average channel covariance of the two classes; d' = (mean tA - mean tB) / sqrt((var tA + var tB)/2)
on held-out images, computed per fold and averaged; AUC from the Mann-Whitney statistic.

Non-prewhitening matched filter (NPW): template = mean signal from the training fold, estimated
from the PAIRED differences A - B (identical noise, so the estimate is nearly noise-free),
applied to held-out images. The CHO's mean channel signal is estimated the same way.

Two-fold cross-validation over patches: template from one half, scored on the other, swapped,
pooled test-statistics. A and B images are paired (identical noise) but the observer treats them
as two classes, as in a standard 2AFC/ROC study.
"""
import numpy as np
from scipy.special import eval_laguerre

CENTRE = 31.5


def lg_channels(a_px, J=10, size=64):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    r2 = (yy - CENTRE) ** 2 + (xx - CENTRE) ** 2
    g = np.sqrt(2.0) / a_px * np.exp(-np.pi * r2 / a_px ** 2)
    U = np.stack([g * eval_laguerre(j, 2 * np.pi * r2 / a_px ** 2) for j in range(J)], -1)
    return U.reshape(size * size, J)


def _auc(tA, tB):
    from scipy.stats import mannwhitneyu
    return float(mannwhitneyu(tA, tB).statistic / (len(tA) * len(tB)))


def _dprime(tA, tB):
    return float((tA.mean() - tB.mean()) / np.sqrt(0.5 * (tA.var(ddof=1) + tB.var(ddof=1))))


def folds(n, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    return idx[: n // 2], idx[n // 2:]


def cho(A, B, a_px, J=10, fold_idx=None, ridge=1e-6):
    """A, B: (n, 64, 64) signal-present / absent images. Returns test statistics (tA, tB), d', AUC."""
    n = len(A)
    U = lg_channels(a_px, J, A.shape[-1])
    vA = A.reshape(n, -1) @ U
    vB = B.reshape(n, -1) @ U
    f1, f2 = fold_idx if fold_idx is not None else folds(n)
    tA, tB, ds, aucs = [], [], [], []
    for tr, te in ((f1, f2), (f2, f1)):
        dv = (vA[tr] - vB[tr]).mean(0)          # paired: identical noise cancels in the signal estimate
        S = 0.5 * (np.cov(vA[tr].T) + np.cov(vB[tr].T))
        S = S + ridge * np.trace(S) / J * np.eye(J)
        w = np.linalg.solve(S, dv)
        a_, b_ = vA[te] @ w, vB[te] @ w
        tA.append(a_); tB.append(b_); ds.append(_dprime(a_, b_)); aucs.append(_auc(a_, b_))
    # d' and AUC per fold, then averaged. (Fixed 26 Dec: pooling the two folds' statistics mixed two
    # templates with different scales/offsets and inflated the variance, so d' fell with lesion size.)
    return np.concatenate(tA), np.concatenate(tB), float(np.mean(ds)), float(np.mean(aucs))


def npw(A, B, fold_idx=None):
    n = len(A)
    a, b = A.reshape(n, -1), B.reshape(n, -1)
    f1, f2 = fold_idx if fold_idx is not None else folds(n)
    tA, tB, ds, aucs = [], [], [], []
    for tr, te in ((f1, f2), (f2, f1)):
        w = (a[tr] - b[tr]).mean(0)             # paired mean signal (noise cancels)
        a_, b_ = a[te] @ w, b[te] @ w
        tA.append(a_); tB.append(b_); ds.append(_dprime(a_, b_)); aucs.append(_auc(a_, b_))
    return np.concatenate(tA), np.concatenate(tB), float(np.mean(ds)), float(np.mean(aucs))


def channel_width(d_mm, pixel_mm=0.7):
    """LG width a: tied to the lesion diameter (a = diameter in px, min 3 px), the usual choice
    so the first channels cover the disc."""
    return max(3.0, d_mm / pixel_mm)
