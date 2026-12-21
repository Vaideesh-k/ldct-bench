"""Tables and plots for the CT-Mamba knock-out diagnostic (part 2).

Reads  results/diagnostic/knockout/{knockout.csv, netlow_footprints.csv, sanity_rows.csv, cache/gallery_maps.npz}
Writes summary.md, plot_tradeoff.png, plot_necessity.png, netlow_stages.png, gallery_2mm_netlow.png
(OUT can be changed with the KO_OUT environment variable). Every number: mean +- std over patches.
"""
import collections
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldct.diagnostic.knockout import LOW_STAGES   # noqa: E402

OUT = os.environ.get("KO_OUT", "results/diagnostic/knockout")
SIZES = (2, 4, 6, 10, 15)
TS = [round(0.1 * i, 1) for i in range(11)]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, TXT, TXT2 = "#8a8a8a", "#191919", "#666666"
KOV = [("K1", "HV"), ("K1", "HVD"), ("K1", "low"), ("K1", "all"), ("K2", "HV"), ("K2", "HVD"), ("K2", "low"), ("K2", "all"),
       ("K3", "HV"), ("K3", "HVD"), ("K3", "low"), ("K3", "all"), ("K4", "HV"), ("K4", "HVD"), ("K4", "low"), ("K4", "all"),
       ("K5_fft", "low"), ("K5_resnet", "low")]
KCOL = {"K1": SERIES[0], "K2": SERIES[1], "K3": SERIES[2], "K4": SERIES[3], "K5_fft": SERIES[4], "K5_resnet": SERIES[6]}
PMARK = {"HV": "o", "HVD": "s", "low": "^", "all": "D"}
DESC = {"K1": "8x8 scale zeroed", "K2": "16x16 scale zeroed", "K3": "both coarse scales zeroed",
        "K4": "no vote (coarse scales := fine scale)", "K5_fft": "Net_low FFT path zeroed", "K5_resnet": "Net_low ResNet path zeroed"}
PLACE = {"HV": "H+V branches", "HVD": "H+V+D branches", "low": "Net_low block", "all": "everywhere"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})


def load():
    V = collections.defaultdict(dict)        # (variant, placement, size, noise, metric) -> {patch: value}
    for r in csv.DictReader(open(os.path.join(OUT, "knockout.csv"))):
        s = int(r["size_mm"]) if r["size_mm"] else None
        V[(r["variant"], r["placement"], s, r["noise"], r["metric"])][int(r["patch"])] = float(r["value"])
    return V


def arr(V, key, pts):
    return np.array([V[key][p] for p in pts])


def ms(a, fmt="{:.2f}"):
    a = np.asarray(a, float)
    return fmt.format(a.mean()) + " ± " + fmt.replace("+", "").format(a.std(ddof=1) if len(a) > 1 else 0.0)


def blend_at(V, p, cost, size, noise="noisy"):
    """Contrast the blending control keeps at the given PSNR cost, for one patch: upper envelope
    of the blend curve (cost(t), kept(t)), linear interpolation; beyond t = 1 it stays at kept(1)."""
    b0 = V[("base", "none", None, "noisy", "psnr")][p]
    c = np.array([b0 - V[("blend", f"t={t}", None, "noisy", "psnr")][p] for t in TS])
    k = np.array([V[("blend", f"t={t}", size, noise, "kept")][p] for t in TS])
    o = np.argsort(c)
    c, k = c[o], np.maximum.accumulate(k[o])
    return float(np.interp(cost, c, k))


def main():
    V = load()
    pts = sorted(V[("base", "none", None, "noisy", "psnr")])
    n = len(pts)
    base_psnr = arr(V, ("base", "none", None, "noisy", "psnr"), pts)
    L = [f"# CT-Mamba knock-out diagnostic: summary tables\n",
         f"n = {n} liver patches (subset of the first diagnostic's 44, seed 0; Mayo L067, training patient), "
         "tumour contrast −20 HU, real Mayo noise. Pixel size 0.7 mm (ASSUMED). Every cell: mean ± std over the patches. "
         "Knock-outs act on the TRAINED network without retraining: they show which parts are involved, "
         "not what a retrained network would do.\n",
         "**kept** = mean HU difference (output A − output B) inside the tumour disc ÷ inserted HU (1 = fully kept). "
         "**PSNR / RMSE**: no-tumour output B vs the full-dose patch, window −160..240 HU. "
         "**noise std**: std over the patch of (output of B − output of B0), i.e. the noise the model leaves in. "
         "**cost** = PSNR of the unmodified model − PSNR of the variant (paired per patch; positive = worse).\n"]

    # ---- sanity
    S = list(csv.reader(open(os.path.join(OUT, "sanity_rows.csv"))))
    kd = [float(s[6]) for s in S if s[3] == "kept(output)"]
    fd = [float(s[6]) for s in S if s[3] not in ("kept(output)", "compose == forward (max abs, unit)")]
    cd = [float(s[6]) for s in S if s[3] == "compose == forward (max abs, unit)"]
    L += ["## Sanity check (no knock-out vs the first diagnostic)\n",
          f"- contrast kept in the output, {len(kd)} pair comparisons: max abs difference {max(kd):.1e} (limit 1e-3)",
          f"- tumour footprint at every stage, {len(fd)} comparisons: max relative difference {max(fd):.1e} (limit 1e-3)",
          f"- output rebuilt from the branch outputs (used for N1-N4) vs the full forward: max abs difference "
          f"{max(cd):.1e} in unit space (limit 1e-5)",
          f"- result: **{'PASS' if max(kd) < 1e-3 and max(fd) < 1e-3 and max(cd) < 1e-5 else 'FAIL'}**\n"]

    # ---- main table
    L += ["## Knock-outs: contrast kept, size selectivity and image-quality cost\n",
          "| variant | placement | kept 2 mm | 4 mm | 6 mm | 10 mm | 15 mm | 2 mm no noise | 10 mm no noise | "
          "selectivity 2/15 | PSNR (dB) | cost (dB) | RMSE (HU) | noise std (HU) |",
          "|" + "---|" * 14]
    rowsets = [("base", "none")] + KOV
    tradeoff = {}
    for v, pl in rowsets:
        kk = {d: arr(V, (v, pl, d, "noisy", "kept"), pts) for d in SIZES}
        kc = {d: arr(V, (v, pl, d, "clean", "kept"), pts) for d in (2, 10)}
        ps = arr(V, (v, pl, None, "noisy", "psnr"), pts)
        cost = base_psnr - ps
        sel = kk[2].mean() / kk[15].mean()
        tradeoff[(v, pl)] = (cost, kk)
        name = "unmodified" if v == "base" else v
        L.append(f"| {name} | {PLACE.get(pl, '—')} | " + " | ".join(ms(kk[d]) for d in SIZES) + " | " +
                 " | ".join(ms(kc[d]) for d in (2, 10)) + f" | {sel:.2f} | {ms(ps)} | {ms(cost)} | " +
                 ms(arr(V, (v, pl, None, 'noisy', 'rmse'), pts), '{:.1f}') + " | " +
                 ms(arr(V, (v, pl, None, 'noisy', 'noise_std'), pts), '{:.1f}') + " |")
    L.append("\nselectivity 2/15 = mean kept(2 mm) ÷ mean kept(15 mm); 1 would mean small and large tumours are kept "
             "equally. Negative kept = the tumour comes out brighter than its surroundings (inverted).\n")

    # ---- blending control
    L += ["## Blending control: out' = (1 − t)·output + t·input (unmodified model)\n",
          "| t | kept 2 mm | 4 mm | 10 mm | 15 mm | PSNR (dB) | cost (dB) | noise std (HU) |", "|" + "---|" * 8]
    for t in TS:
        k = lambda d: arr(V, ("blend", f"t={t}", d, "noisy", "kept"), pts)
        ps = arr(V, ("blend", f"t={t}", None, "noisy", "psnr"), pts)
        L.append(f"| {t:.1f} | {ms(k(2))} | {ms(k(4))} | {ms(k(10))} | {ms(k(15))} | {ms(ps)} | {ms(base_psnr - ps)} | "
                 f"{ms(arr(V, ('blend', f't={t}', None, 'noisy', 'noise_std'), pts), '{:.1f}')} |")

    # ---- selectivity test
    L += ["\n## Is a knock-out SELECTIVE? (compared with blending at the same PSNR cost, per patch)\n",
          "margin = kept(variant) − kept(blending at that patch's cost of the variant). A variant counts as "
          "**selective** only if the mean margin is positive, more than 2 standard errors above 0, and positive in at "
          "least 80 % of patches. Variants that invert the tumour (mean kept < 0 at 2 mm) are marked *broken*.\n",
          "| variant | placement | cost (dB) | 2 mm: kept | blend at same cost | margin | patches > 0 | 4 mm: margin | patches > 0 | verdict |",
          "|" + "---|" * 10]
    verdicts = {}
    for v, pl in KOV:
        cost, kk = tradeoff[(v, pl)]
        cells, ok = [], []
        for d in (2, 4):
            bl = np.array([blend_at(V, p, c, d) for p, c in zip(pts, cost)])
            mg = kk[d] - bl
            se = mg.std(ddof=1) / np.sqrt(n) if n > 1 else np.inf
            pos = int((mg > 0).sum())
            ok.append(mg.mean() > 0 and mg.mean() > 2 * se and pos >= 0.8 * n)
            cells.append((bl, mg, pos))
        broken = kk[2].mean() < 0
        verdict = "broken (inverts tumour)" if broken else ("**selective (2 and 4 mm)**" if all(ok) else
                  "**selective (2 mm only)**" if ok[0] else "selective (4 mm only)" if ok[1] else "not selective")
        verdicts[(v, pl)] = verdict
        L.append(f"| {v} | {PLACE[pl]} | {ms(cost)} | {ms(kk[2])} | {ms(cells[0][0])} | {ms(cells[0][1], '{:+.2f}')} | "
                 f"{cells[0][2]}/{n} | {ms(cells[1][1], '{:+.2f}')} | {cells[1][2]}/{n} | {verdict} |")

    # ---- necessity
    L += ["\n## Which branch's tumour information does the output depend on? (N1-N4)\n",
          "In the run WITH the tumour, one branch output is replaced by the same branch's output from the run WITHOUT "
          "the tumour (same noise), so that branch no longer carries the tumour. **change** = kept(swapped) − kept(unmodified): "
          "negative = the output needs that branch to keep the tumour; POSITIVE = the output keeps MORE of the tumour once that branch no longer sees it, i.e. the branch uses the tumour to cancel it (treats it as noise). **relative** = change ÷ kept(unmodified). The swap uses the tumour-free run, so it is an oracle test, not a buildable fix. "
          "\n",
          "| swapped branch | " + " | ".join(f"{d} mm change" for d in SIZES) + " | 2 mm relative | 15 mm relative | 2 mm no noise change | 10 mm no noise change |",
          "|" + "---|" * 10]
    nec = {}
    for nm, br in (("N1", "cA_output"), ("N2", "H_output"), ("N3", "V_output"), ("N4", "D_output")):
        lost = {d: arr(V, (nm, br, d, "noisy", "kept"), pts) - arr(V, ("base", "none", d, "noisy", "kept"), pts) for d in SIZES}
        lc = {d: arr(V, (nm, br, d, "clean", "kept"), pts) - arr(V, ("base", "none", d, "clean", "kept"), pts) for d in (2, 10)}
        nec[br] = lost
        sh = lambda d: lost[d].mean() / arr(V, ("base", "none", d, "noisy", "kept"), pts).mean()
        L.append(f"| {nm}: {br} | " + " | ".join(ms(lost[d], '{:+.2f}') for d in SIZES) +
                 f" | {sh(2):+.0%} | {sh(15):+.0%} | {ms(lc[2], '{:+.2f}')} | {ms(lc[10], '{:+.2f}')} |")

    # ---- Part 1: inside Net_low
    F = collections.defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(OUT, "netlow_footprints.csv"))):
        F[(int(r["size_mm"]), r["noise"], r["stage"])][int(r["patch"])] = r
    g = lambda d, nz, k, m: np.array([float(F[(d, nz, k)][p][m]) for p in pts])
    LS = [k for k, _ in LOW_STAGES]
    LL = dict(LOW_STAGES)
    L += ["\n## Part 1: the tumour footprint inside Net_low\n",
          "Footprint (tumour region) relative to Net_low's input cA. The FFT path sees channels 0-15 of cA and the ResNet "
          "path channels 16-31, so their rows are relative to their OWN input half (marked †). Raw feature scales differ "
          "between stages: compare sizes within a row; the tumour-to-noise table is scale-free.\n",
          "| stage | " + " | ".join(f"{d} mm" for d in SIZES) + " | 2 mm no noise | 10 mm no noise |", "|" + "---|" * 8]
    own_in = {"l_fft": "l_fft_in", "l_res": "l_res_in"}
    for k in LS:
        ref = own_in.get(k, "cA")
        cells = [ms(g(d, "noisy", k, "fp_region") / g(d, "noisy", ref, "fp_region")) for d in SIZES]
        cells += [ms(g(d, "clean", k, "fp_region") / g(d, "clean", ref, "fp_region")) for d in (2, 10)]
        L.append(f"| {LL[k]}{' †' if k in own_in else ''} | " + " | ".join(cells) + " |")
    L += ["\nTumour-to-noise ratio (footprint ÷ noise, both measured over the tumour region with the same paired method; "
          "higher = the tumour stands out more from the noise at that stage):\n",
          "| stage | " + " | ".join(f"{d} mm" for d in SIZES) + " | 2 mm ÷ 15 mm |", "|" + "---|" * 7]
    tnr = {}
    for k in ["input"] + LS:
        tnr[k] = {d: g(d, "noisy", k, "fp_region") / g(d, "noisy", k, "noise_region") for d in SIZES}
        L.append(f"| {LL.get(k, '0 input image')} | " + " | ".join(ms(tnr[k][d], '{:.3f}') for d in SIZES) +
                 f" | {tnr[k][2].mean() / tnr[k][15].mean():.2f} |")
    L += ["\nEdge ring vs interior (noisy, tumour footprint per pixel; 2 mm has no interior):\n",
          "| stage | 4 mm interior | 4 mm ring | 10 mm interior | 10 mm ring | 15 mm interior | 15 mm ring |", "|" + "---|" * 7]
    for k in LS:
        L.append(f"| {LL[k]} | " + " | ".join(f"{ms(g(d, 'noisy', k, 'fp_interior'))} | {ms(g(d, 'noisy', k, 'fp_ring'))}"
                                              for d in (4, 10, 15)) + " |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")

    # ---- plot_tradeoff
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, d in zip(axs, (2, 4)):
        bc = np.array([(base_psnr - arr(V, ("blend", f"t={t}", None, "noisy", "psnr"), pts)).mean() for t in TS])
        bk = np.array([arr(V, ("blend", f"t={t}", d, "noisy", "kept"), pts).mean() for t in TS])
        k0 = arr(V, ("base", "none", d, "noisy", "kept"), pts).mean()
        ins = ax.inset_axes([0.42, 0.40, 0.55, 0.55])
        for a_, zoom in ((ax, False), (ins, True)):
            a_.plot(bc, bk, color=GREY, lw=2, zorder=1)
            for t, c_, kb in zip(TS, bc, bk):
                if (t in (0.5, 1.0) and not zoom) or (t in (0.1, 0.2) and zoom):
                    a_.annotate(f"blend t={t}", (c_, kb), xytext=(4, -10), textcoords="offset points", fontsize=7, color=TXT2)
            a_.scatter([0], [k0], s=70, color=TXT, zorder=3, edgecolor="white", linewidth=1.5)
            seen = set()
            for v, pl in KOV:
                cost, kk = tradeoff[(v, pl)]
                x_, y_ = cost.mean(), kk[d].mean()
                a_.scatter(x_, y_, s=64, marker=PMARK[pl], color=KCOL[v], edgecolor="white", linewidth=1.5, zorder=3)
                near = x_ < 0.6
                if zoom != near or (v, round(x_, 2), round(y_, 2)) in seen:
                    continue
                if abs(x_) < 0.02 and abs(y_ - k0) < 0.01:
                    continue          # identical to the unmodified model: named in the table
                seen.add((v, round(x_, 2), round(y_, 2)))
                same = [q for vv, q in KOV if vv == v and abs(tradeoff[(vv, q)][0].mean() - x_) < 0.02
                        and abs(tradeoff[(vv, q)][1][d].mean() - y_) < 0.01]
                a_.annotate(f"{v.replace('K5_', 'K5 ')}·{'/'.join(same)}", (x_, y_), xytext=(5, 3),
                            textcoords="offset points", fontsize=7, color=TXT)
            a_.grid(alpha=0.25)
        ins.set_xlim(-0.05, 0.6); ins.set_ylim(min(k0, 0.15) - 0.03, max(bk[bc < 0.6].max(), 0.6 if d == 4 else 0.4) + 0.03)
        ins.tick_params(labelsize=7); ins.set_title("zoom: cost < 0.6 dB", fontsize=7.5, color=TXT2)
        ax.axhline(0, color="#dddddd", lw=1, zorder=0)
        ax.set_xlabel("PSNR cost vs the unmodified model (dB lost, no-tumour patch)")
        ax.set_ylabel(f"{d} mm tumour: contrast kept in the output")
        ax.set_title(f"{d} mm, −20 HU (mean over {n} patches). Above the grey line = better than blending", fontsize=9)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=GREY, lw=2, label="blending control"),
          Line2D([], [], marker="o", ls="", color=TXT, label="unmodified")]
    hs += [Line2D([], [], marker="o", ls="", color=KCOL[k], label=f"{k}: {DESC[k]}") for k in KCOL]
    hs += [Line2D([], [], marker=PMARK[p], ls="", color=GREY, label=f"{PLACE[p]}") for p in PMARK]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Knock-outs vs the blending control: does a knock-out keep more small-tumour contrast than simply "
                 "mixing the input back in, at the same image-quality cost?", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "plot_tradeoff.png"), dpi=110, bbox_inches="tight"); plt.close(fig)

    # ---- plot_necessity
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    labs = {"cA_output": "Net_low (low-frequency)", "H_output": "Net_H", "V_output": "Net_V", "D_output": "Net_D"}
    w = 0.2
    for j, br in enumerate(labs):
        m = np.array([nec[br][d].mean() for d in SIZES]); s = np.array([nec[br][d].std(ddof=1) for d in SIZES])
        ax.bar(np.arange(len(SIZES)) + (j - 1.5) * w, m, w * 0.9, yerr=s, color=SERIES[j], label=labs[br],
               error_kw=dict(ecolor=TXT2, lw=0.8, capsize=2))
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.set_xticks(range(len(SIZES))); ax.set_xticklabels([f"{d} mm" for d in SIZES])
    ax.set_ylabel("change in output contrast kept\n(positive = MORE tumour kept once the branch no longer sees it)", fontsize=8)
    ax.set_title(f"Remove the tumour from ONE branch only: how does the output contrast change? "
                 f"(−20 HU, noisy, mean ± std, {n} patches)", fontsize=9)
    ax.legend(fontsize=8, frameon=False); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "plot_necessity.png"), dpi=110); plt.close(fig)

    # ---- netlow_stages
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    xs = np.arange(len(LS))
    for j, d in enumerate(SIZES):
        rel = [(g(d, "noisy", k, "fp_region") / g(d, "noisy", own_in.get(k, "cA"), "fp_region")).mean() for k in LS]
        axs[0].plot(xs, rel, marker="o", ms=5, lw=2, color=SERIES[j], label=f"{d} mm")
        axs[1].plot(xs, [tnr[k][d].mean() for k in LS], marker="o", ms=5, lw=2, color=SERIES[j], label=f"{d} mm")
    axs[0].set_yscale("log"); axs[0].set_ylabel("tumour footprint ÷ footprint at Net_low input\n(FFT / ResNet rows: ÷ their own input half)")
    axs[1].set_ylabel("tumour-to-noise ratio at this stage")
    for ax in axs:
        ax.set_xticks(xs); ax.set_xticklabels([LL[k] for k in LS], rotation=55, ha="right", fontsize=7.5)
        ax.grid(alpha=0.25); ax.legend(fontsize=8, frameon=False, title="tumour", title_fontsize=8)
    fig.suptitle(f"Inside Net_low (low-frequency branch): tumour footprint at every step (−20 HU, noisy, mean over {n} patches)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "netlow_stages.png"), dpi=110); plt.close(fig)

    # ---- 2 mm gallery including Net_low's internal stages
    G = dict(np.load(os.path.join(OUT, "cache", "gallery_maps.npz")))
    keys = ["input", "cA"] + [k for k in LS if k != "cA"] + ["H_output", "V_output", "recon", "output"]
    lab = {"input": "0 input", "H_output": "5 H_output", "V_output": "5 V_output", "recon": "6 reconstructed", "output": "9 output", **LL}
    fig, ax = plt.subplots(3, len(keys), figsize=(1.35 * len(keys), 4.8))
    for row, (nz, own) in enumerate((("noisy", False), ("noisy", True), ("clean", False))):
        maps = [G[f"2mm_{nz}_{k}"] / G[f"count_2mm_{nz}"] for k in keys]
        vmax = max(m.max() for m in maps)
        for j, (k, m) in enumerate(zip(keys, maps)):
            ax[row, j].imshow(m, cmap="magma", vmin=0, vmax=(m.max() if own else vmax)); ax[row, j].axis("off")
            if row == 0:
                ax[row, j].set_title(lab[k], fontsize=6.5, rotation=60, ha="left")
    for row, t in enumerate(("noisy\nshared", "noisy\nown scale", "no noise\nshared")):
        ax[row, 0].text(-0.15, 0.5, t, transform=ax[row, 0].transAxes, rotation=90, va="center", ha="right", fontsize=7)
    fig.suptitle(f"2 mm tumour, −20 HU: mean footprint |A − B| at every stage incl. inside Net_low ({n} patches). "
                 "Rows 1 and 3 share one colour scale per row; row 2 is scaled per panel to show shape.", fontsize=10, y=1.18)
    fig.savefig(os.path.join(OUT, "gallery_2mm_netlow.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    print("REPORT_DONE", n, "patches")
    for k, v in verdicts.items():
        print(k, v)


if __name__ == "__main__":
    main()
