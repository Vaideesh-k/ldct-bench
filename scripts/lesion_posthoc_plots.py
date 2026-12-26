"""Plots for the post-hoc lesion study from metrics_<split>.csv."""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "results/lesion_posthoc"
PRIMARY = [(2, -20), (3, -20), (4, -20)]
CHOSEN = {"mf_gate": 5.0, "sos": 0.5, "gate": 11.5}
NAMES = {"mf_gate": "M1 matched-filter gate (curve: tau 1-5; dot: tau 5)", "sos": "M2 SOS (rho 0.5)", "gate": "M3 learned gate (curve: k 0.5-2; dot: lam 0.01, k 1.5)"}
COL = {"mf_gate": "#2a78d6", "sos": "#d6762a", "gate": "#2aa36b"}


def main(split):
    R = list(csv.DictReader(open(f"{ROOT}/metrics_{split}.csv")))
    for r in R:
        for k in ("knob", "noise_std", "d_cho", "d_npw", "kept", "size_mm", "contrast"):
            r[k] = float(r[k])
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    def prim(meth, knob, key):
        v = [r[key] for r in R if r["method"] == meth and r["knob"] == knob and (r["size_mm"], r["contrast"]) in PRIMARY]
        return np.mean(v) if v else np.nan
    bl = sorted({r["knob"] for r in R if r["method"] == "blend"})
    ax[0].plot([prim("blend", t, "noise_std") for t in bl], [prim("blend", t, "d_cho") for t in bl], "-", color="#888", lw=2, label="blend with input (control)")
    for m in ("mf_gate", "sos", "gate"):
        ks = sorted({r["knob"] for r in R if r["method"] == m and (m != "gate" or 10 < r["knob"] < 20)})
        ax[0].plot([prim(m, k, "noise_std") for k in ks], [prim(m, k, "d_cho") for k in ks], "o-", ms=4, lw=1, color=COL[m], alpha=.5)
        ax[0].plot(prim(m, CHOSEN[m], "noise_std"), prim(m, CHOSEN[m], "d_cho"), "o", ms=10, color=COL[m], label=NAMES[m])
    ax[0].set_xlabel("noise std in output (HU)"); ax[0].set_ylabel("CHO d' (mean of 2, 3, 4 mm at -20 HU)")
    ax[0].set_title(f"Detectability vs noise ({split} slices)"); ax[0].legend(fontsize=8, frameon=False); ax[0].grid(alpha=.3)
    sizes = sorted({r["size_mm"] for r in R})
    def kept(meth, knob):
        return [np.mean([r["kept"] for r in R if r["method"] == meth and r["knob"] == knob and r["size_mm"] == s and r["contrast"] == -20] or [np.nan]) for s in sizes]
    ax[1].plot(sizes, kept("blend", 0.0), "o-", color="#444", label="CT-Mamba (unmodified)")
    ax[1].plot(sizes, kept("input", 0.0), "o--", color="#aaa", label="quarter-dose input")
    for m in ("mf_gate", "gate"):
        ax[1].plot(sizes, kept(m, CHOSEN[m]), "o-", color=COL[m], label=NAMES[m])
    ax[1].set_xlabel("lesion diameter (mm)"); ax[1].set_ylabel("fraction of -20 HU contrast kept")
    ax[1].set_ylim(0, None); ax[1].axhline(1, color="k", lw=.8, ls=":"); ax[1].set_title("Contrast kept vs size"); ax[1].legend(fontsize=8, frameon=False); ax[1].grid(alpha=.3)
    # CHO vs NPW: detectability kept by CT-Mamba (output d' / input d'), -20 HU
    for key, lab, col in (("d_cho", "CHO (prewhitening observer)", "#7a3fc0"), ("d_npw", "NPW (human-like, no prewhitening)", "#c03f5a")):
        ratio = [np.mean([r[key] for r in R if r["method"] == "blend" and r["knob"] == 0 and r["size_mm"] == s and r["contrast"] == -20]) /
                 np.mean([r[key] for r in R if r["method"] == "input" and r["size_mm"] == s and r["contrast"] == -20]) for s in sizes]
        ax[2].plot(sizes, ratio, "o-", color=col, label=lab)
    ax[2].plot(sizes, kept("blend", 0.0), "o:", color="#444", label="contrast kept")
    ax[2].axhline(1, color="k", lw=.8, ls=":"); ax[2].set_ylim(0, 1.1)
    ax[2].set_xlabel("lesion diameter (mm)"); ax[2].set_ylabel("CT-Mamba output / quarter-dose input")
    ax[2].set_title("What CT-Mamba keeps (-20 HU)"); ax[2].legend(fontsize=8, frameon=False); ax[2].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{ROOT}/plot_tradeoff_{split}.png", dpi=120)
    print("wrote", f"{ROOT}/plot_tradeoff_{split}.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tune")
