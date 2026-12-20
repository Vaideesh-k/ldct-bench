"""Step 5 of the CT-Mamba diagnostic: tables, plots and galleries from the saved measurements.

    python scripts/diagnostic_report.py

Reads results/diagnostic/{footprints.csv, band_shares.csv, patches.csv, cache/gallery_maps.npz}.
Writes summary.md, plot_stages.png, plot_branch_ratios.png, gallery_{2,4,10}mm.png,
patches_overview.png. Every number is mean +- std over the test patches (n given in each table).
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldct.diagnostic import patches as P   # noqa: E402
from ldct.diagnostic.trace import INNER, STAGES   # noqa: E402

OUT = os.environ.get("DIAG_OUT", "results/diagnostic")
SIZES, CONTRASTS = (2, 4, 6, 8, 10, 15), (-10, -20, -40)
MAIN = [k for k, _ in STAGES]
LAB = dict(STAGES + INNER)
RATIOS = [("cA", "cA_output"), ("cH", "H_output"), ("cV", "V_output"), ("cD", "D_output"), ("recon", "residual_sum"), ("input", "output")]


def f(v):
    return float(v) if v not in ("", None) else np.nan


def load():
    rows = list(csv.DictReader(open(os.path.join(OUT, "footprints.csv"))))
    T = {}
    for r in rows:
        T[(int(r["patch"]), int(r["size_mm"]), int(r["contrast_hu"]), r["noise"], r["stage"])] = {k: f(r[k]) for k in
            ("fp_disc", "fp_interior", "fp_ring", "fp_region", "noise_region", "hu_kept_disc", "hu_inserted_disc")}
    return T, sorted({k[0] for k in T})


def stat(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    return (np.nan, np.nan) if v.size == 0 else (float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0)


def ms(vals, fmt="{:.2f}"):
    m, s = stat(vals)
    return "–" if np.isnan(m) else (fmt + " ± " + fmt).format(m, s)


def per_patch(T, pts, fn):
    return [fn(p) for p in pts]


def main():
    T, pts = load()
    n = len(pts)
    L = ["# CT-Mamba diagnostic: summary tables", "",
         f"n = {n} liver patches (Mayo L067, training patient; rule in ldct/diagnostic/patches.py). "
         f"Pixel size {P.PIXEL_MM} mm (ASSUMED, no metadata). Every cell: mean ± std over the {n} patches. "
         "Footprint = A − B (identical noise); multi-channel stages: per-pixel sqrt(sum over channels). "
         "Region = tumour disc + outer half of a 3 px edge ring. Interior = more than 1.5 px inside the edge "
         "(none for 2 mm); edge ring = within 1.5 px of the edge.", ""]

    # ---- (a) footprint kept relative to the input, per stage x size
    def rel(p, d, c, nz, k, m="fp_region"):
        a, b = T[(p, d, c, nz, k)][m], T[(p, d, c, nz, "input")][m]
        return a / b if b else np.nan
    for c in CONTRASTS:
        L += [f"## (a) Footprint kept, relative to the input (noisy pairs, {c} HU)", "",
              "Raw feature scales differ between stages, so read this column-wise (sizes against each other) "
              "and between same-shape stages; the tumour-to-noise table below is scale-free.", "",
              "| stage | " + " | ".join(f"{d} mm" for d in SIZES) + " |", "|---" * (len(SIZES) + 1) + "|"]
        for k in MAIN + [k for k, _ in INNER]:
            L.append(f"| {LAB[k]} | " + " | ".join(ms(per_patch(T, pts, lambda p: rel(p, d, c, 'noisy', k))) for d in SIZES) + " |")
        L.append("")
    # tumour-to-noise
    L += ["## (a2) Tumour-to-noise ratio per stage (−20 HU, noisy pairs)", "",
          "Tumour footprint in the region divided by the noise footprint (B − B0, noisy minus clean, no tumour) in the "
          "same region, at the same stage. Scale-free, so it can be compared across stages: a drop means the network "
          "removes the tumour faster than the noise.", "",
          "| stage | " + " | ".join(f"{d} mm" for d in SIZES) + " |", "|---" * (len(SIZES) + 1) + "|"]
    tnr = lambda p, d, c, k: T[(p, d, c, "noisy", k)]["fp_region"] / T[(p, d, c, "noisy", k)]["noise_region"]
    for k in MAIN + [k for k, _ in INNER]:
        L.append(f"| {LAB[k]} | " + " | ".join(ms(per_patch(T, pts, lambda p: tnr(p, d, -20, k)), "{:.3f}") for d in SIZES) + " |")
    L.append("")
    # interior vs edge
    L += ["## (a3) Interior vs edge ring: footprint kept relative to the input's interior / ring (−20 HU, noisy)", "",
          "| stage | " + " | ".join(f"{d} mm interior | {d} mm edge" for d in SIZES[1:]) + " |", "|---" * (2 * len(SIZES) - 1) + "|"]
    for k in ["pfen", "cA", "cH", "cA_output", "H_output", "recon", "residual_sum", "pffn", "output"]:
        cells = []
        for d in SIZES[1:]:
            cells.append(ms(per_patch(T, pts, lambda p: rel(p, d, -20, "noisy", k, "fp_interior"))))
            cells.append(ms(per_patch(T, pts, lambda p: rel(p, d, -20, "noisy", k, "fp_ring"))))
        L.append(f"| {LAB[k]} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- (b) before/after ratios
    L += ["## (b) Before → after ratios of the tumour footprint (region), same-shape stage pairs", ""]
    for nz in ("noisy", "clean"):
        L += [f"### {nz} pairs", "", "| ratio | contrast | " + " | ".join(f"{d} mm" for d in SIZES) + " |", "|---" * (len(SIZES) + 2) + "|"]
        for a, b in RATIOS:
            for c in CONTRASTS:
                L.append(f"| {a} → {b} | {c} | " + " | ".join(ms(per_patch(T, pts, lambda p: T[(p, d, c, nz, b)]['fp_region'] / T[(p, d, c, nz, a)]['fp_region'])) for d in SIZES) + " |")
        L.append("")

    # ---- (c) image space
    L += ["## (c) Image space: mean HU contrast kept inside the tumour disc / contrast inserted", "",
          "Stage 0 (input) is 1.00 by construction (noise cancels in A − B). 'clean' = no-noise control.", "",
          "| pair | contrast | " + " | ".join(f"{d} mm" for d in SIZES) + " |", "|---" * (len(SIZES) + 2) + "|"]
    for nz in ("noisy", "clean"):
        for c in CONTRASTS:
            L.append(f"| output, {nz} | {c} | " + " | ".join(ms(per_patch(T, pts, lambda p: T[(p, d, c, nz, 'output')]['hu_kept_disc'] / T[(p, d, c, nz, 'output')]['hu_inserted_disc'])) for d in SIZES) + " |")
    L.append("")

    # ---- (d) band shares
    B = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(OUT, "band_shares.csv"))):
        B[(int(r["size_mm"]), int(r["contrast_hu"]), r["noise"], r["when"], r["measure"])].append([float(r[x]) for x in "AHVD"])
    L += ["## (d) Share of the tumour footprint carried by each wavelet band (tumour region, −20 HU)", "",
          "Inverse wavelet transform with only one band's footprint kept; energy in the tumour region, normalised over the 4 bands.", "",
          "| size | pair | when | A (low) | H | V | D |", "|---|---|---|---|---|---|---|"]
    for d in SIZES:
        for nz in ("noisy", "clean"):
            for when in ("input bands", "cleaned bands"):
                v = np.array(B[(d, -20, nz, when, "tumour region")])
                L.append(f"| {d} mm | {nz} | {when} | " + " | ".join(ms(v[:, i], "{:.3f}") for i in range(4)) + " |")
    L.append("")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")

    # ---- plots
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(SIZES)))
    xs = np.arange(len(MAIN))
    fig, ax = plt.subplots(3, 3, figsize=(20, 14))
    for j, c in enumerate(CONTRASTS):
        for i, d in enumerate(SIZES):
            m1 = [stat(per_patch(T, pts, lambda p: rel(p, d, c, "noisy", k)))[0] for k in MAIN]
            m2 = [stat(per_patch(T, pts, lambda p: tnr(p, d, c, k) / tnr(p, d, c, "input")))[0] for k in MAIN]
            ik = [k for k, _ in INNER]
            m3 = [stat(per_patch(T, pts, lambda p: T[(p, d, c, "noisy", k)]["fp_region"] / T[(p, d, c, "noisy", "cH")]["fp_region"]))[0] for k in ["cH"] + ik]
            ax[0, j].plot(xs, m1, "o-", color=colors[i], label=f"{d} mm")
            ax[1, j].plot(xs, m2, "o-", color=colors[i], label=f"{d} mm")
            ax[2, j].plot(np.arange(len(ik) + 1), m3, "o-", color=colors[i], label=f"{d} mm")
        ax[0, j].set_title(f"{c} HU: footprint relative to the input (raw scale)")
        ax[1, j].set_title(f"{c} HU: tumour-to-noise ratio relative to the input")
        ax[2, j].set_title(f"{c} HU: inside the H branch, relative to cH")
        for r_ in (0, 1):
            ax[r_, j].set_xticks(xs); ax[r_, j].set_xticklabels([LAB[k] for k in MAIN], rotation=60, ha="right", fontsize=8)
            ax[r_, j].set_yscale("log"); ax[r_, j].grid(alpha=.3)
        ax[2, j].set_xticks(np.arange(len(INNER) + 1)); ax[2, j].set_xticklabels(["2 cH"] + [l for _, l in INNER], rotation=45, ha="right", fontsize=8)
        ax[2, j].set_yscale("log"); ax[2, j].grid(alpha=.3)
    ax[0, 0].legend(); fig.suptitle(f"Where the tumour footprint goes inside CT-Mamba (noisy pairs, mean over {n} patches)", fontsize=14)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "plot_stages.png"), dpi=90); plt.close(fig)

    fig, ax = plt.subplots(1, len(RATIOS), figsize=(4.2 * len(RATIOS), 4.2), sharey=False)
    for i, (a, b) in enumerate(RATIOS):
        for c, col in zip(CONTRASTS, ("#2b8cbe", "#e6550d", "#31a354")):
            for nz, ls in (("noisy", "-"), ("clean", "--")):
                st = [stat(per_patch(T, pts, lambda p: T[(p, d, c, nz, b)]["fp_region"] / T[(p, d, c, nz, a)]["fp_region"])) for d in SIZES]
                ax[i].errorbar(SIZES, [s[0] for s in st], yerr=[s[1] for s in st], fmt="o" + ls, color=col, capsize=2,
                               label=f"{c} HU {nz}", alpha=.85 if nz == "noisy" else .5)
        ax[i].set_title(f"{a} → {b}"); ax[i].set_xlabel("tumour diameter (mm)"); ax[i].grid(alpha=.3)
    ax[0].set_ylabel("footprint after / before"); ax[0].legend(fontsize=7)
    fig.suptitle(f"Before → after ratio of the tumour footprint per branch (mean ± std over {n} patches; dashed = no-noise control)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "plot_branch_ratios.png"), dpi=90); plt.close(fig)

    # ---- galleries (mean footprint maps over patches, -20 HU)
    G = dict(np.load(os.path.join(OUT, "cache", "gallery_maps.npz")))
    keys = MAIN + [k for k, _ in INNER]
    for d in (2, 4, 10):
        fig, ax = plt.subplots(3, len(keys), figsize=(1.35 * len(keys), 4.8))
        for row, (nz, own) in enumerate((("noisy", False), ("noisy", True), ("clean", False))):
            maps = [G[f"{d}mm_{nz}_{k}"] / G[f"count_{d}mm_{nz}"] for k in keys]
            vmax = max(m.max() for m in maps)
            for j, (k, m) in enumerate(zip(keys, maps)):
                ax[row, j].imshow(m, cmap="magma", vmin=0, vmax=(m.max() if own else vmax)); ax[row, j].axis("off")
                if row == 0: ax[row, j].set_title(LAB[k], fontsize=6.5, rotation=60, ha="left")
        for row, t in enumerate(("noisy\nshared", "noisy\nown scale", "no noise\nshared")):
            ax[row, 0].text(-0.15, 0.5, t, transform=ax[row, 0].transAxes, rotation=90, va="center", ha="right", fontsize=7)
        fig.suptitle(f"{d} mm tumour, −20 HU: mean footprint |A − B| at every stage ({n} patches). "
                     "Row 1 and 3 share one colour scale per row; row 2 is scaled per panel to show shape.", fontsize=10, y=1.18)
        fig.savefig(os.path.join(OUT, f"gallery_{d}mm.png"), dpi=110, bbox_inches="tight"); plt.close(fig)

    # ---- patch overview
    rows = list(csv.DictReader(open(os.path.join(OUT, "patches.csv"))))
    cols = 11; nr = int(np.ceil(len(rows) / cols))
    fig, ax = plt.subplots(nr, cols, figsize=(cols * 2.1, nr * 2.3))
    for a_, r in zip(ax.flat, rows):
        sl, x, y = int(r["slice"]), int(r["x"]), int(r["y"])
        a_.imshow(np.clip(P.load("full", sl)[60:380, 20:340], -160, 240), cmap="gray")
        a_.add_patch(plt.Rectangle((x - 20, y - 60), 64, 64, ec="r", fc="none", lw=1.5)); a_.set_title(f"{r['patch']}: slice {sl}", fontsize=7)
    for a_ in ax.flat: a_.axis("off")
    fig.suptitle("Test patches (red), Mayo L067 full dose, window −160..240 HU", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "patches_overview.png"), dpi=60); plt.close(fig)
    print("written", OUT)


if __name__ == "__main__":
    main()
