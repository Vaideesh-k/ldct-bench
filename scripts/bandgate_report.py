"""Tables and plot for the band keep-gate test (diagnostic part 3).
Reads results/diagnostic/bandgate/bandgate.csv; writes summary.md and plot_bandgate.png there."""
import collections
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402

OUT = "results/diagnostic/bandgate"
SIZES = (2, 4, 6, 10, 15)
TS = [round(0.1 * i, 1) for i in range(11)]
VARS = [("img_HV", "image: H+V bands toward input"), ("img_HVD", "image: H+V+D bands toward input"),
        ("img_A", "image: low band (A) toward input"), ("gate_HV", "network: Net_H + Net_V output × (1−t)"),
        ("gate_low", "network: Net_low output × (1−t)"), ("gate_all", "network: all branch outputs × (1−t)")]
COL = ["#257de0", "#00b894", "#f2a600", "#f47230", "#6a4ce2", "#ee7fac"]
GREY, TXT, TXT2 = "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c8c8", "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": TXT2, "ytick.color": TXT2})


def main():
    V = collections.defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(OUT, "bandgate.csv"))):
        s = int(r["size_mm"]) if r["size_mm"] else None
        V[(r["variant"], r["placement"], s, r["noise"], r["metric"])][int(r["patch"])] = float(r["value"])
    pts = sorted(V[("base", "t=0.0", None, "noisy", "psnr")])
    n = len(pts)
    a = lambda k: np.array([V[k][p] for p in pts])
    base = a(("base", "t=0.0", None, "noisy", "psnr"))
    ms = lambda x, f="{:.2f}": f.format(np.mean(x)) + " ± " + f.replace("+", "").format(np.std(x, ddof=1))

    def blend_at(p, cost, d):
        c = np.array([base[pts.index(p)] - V[("blend", f"t={t}", None, "noisy", "psnr")][p] for t in TS])
        k = np.array([V[("blend", f"t={t}", d, "noisy", "kept")][p] for t in TS])
        o = np.argsort(c)
        return float(np.interp(cost, c[o], np.maximum.accumulate(k[o])))

    L = ["# Band keep-gate test: summary tables\n",
         f"n = {n} liver patches (all of part 1; Mayo L067, training patient), −20 HU, real noise, base CT-Mamba (epoch 237), "
         "no retraining. kept, PSNR cost and noise std as in part 2. **margin** = kept(variant) − kept(whole-image blending at the "
         "same PSNR cost), per patch. A setting counts as **selective** if the mean margin > 0, > 2 standard errors, and positive "
         "in ≥ 80 % of patches.\n", open(os.path.join(OUT, "sanity.md")).read().replace("# Band keep-gate test: sanity check", "## Sanity check"),
         "## Whole-image blending (the control)\n", "| t | cost (dB) | kept 2 mm | 4 mm | 10 mm | 15 mm | noise std (HU) |", "|" + "---|" * 7]
    for t in TS:
        L.append(f"| {t:.1f} | {ms(base - a(('blend', f't={t}', None, 'noisy', 'psnr')))} | " +
                 " | ".join(ms(a(("blend", f"t={t}", d, "noisy", "kept"))) for d in (2, 4, 10, 15)) +
                 f" | {ms(a(('blend', f't={t}', None, 'noisy', 'noise_std')), '{:.1f}')} |")
    best = {}
    for v, lab in VARS:
        L += [f"\n## {v}: {lab}\n",
              "| t | cost (dB) | kept 2 mm | 4 mm | 10 mm | 15 mm | 2 mm no noise | noise std (HU) | 2 mm margin | > 0 | 4 mm margin | > 0 | verdict |",
              "|" + "---|" * 13]
        for t in TS[1:]:
            cost = base - a((v, f"t={t}", None, "noisy", "psnr"))
            cells, ok = [], []
            for d in (2, 4):
                kv = a((v, f"t={t}", d, "noisy", "kept"))
                mg = kv - np.array([blend_at(p, c, d) for p, c in zip(pts, cost)])
                pos = int((mg > 0).sum())
                ok.append(mg.mean() > 0 and mg.mean() > 2 * mg.std(ddof=1) / np.sqrt(n) and pos >= 0.8 * n)
                cells.append(f"{ms(mg, '{:+.3f}')} | {pos}/{n}")
                if d == 2:
                    best.setdefault(v, []).append((mg.mean(), t, cost.mean(), kv.mean(), ok[-1] if d == 2 else None))
            verdict = "**selective (2 and 4 mm)**" if all(ok) else "**selective (2 mm)**" if ok[0] else "selective (4 mm)" if ok[1] else "not selective"
            L.append(f"| {t:.1f} | {ms(cost)} | " + " | ".join(ms(a((v, f"t={t}", d, "noisy", "kept"))) for d in (2, 4, 10, 15)) +
                     f" | {ms(a((v, f't={t}', 2, 'clean', 'kept')))} | {ms(a((v, f't={t}', None, 'noisy', 'noise_std')), '{:.1f}')} | "
                     + " | ".join(cells) + f" | {verdict} |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, d in zip(axs, (2, 4)):
        bc = [np.mean(base - a(("blend", f"t={t}", None, "noisy", "psnr"))) for t in TS]
        ax.plot(bc, [a(("blend", f"t={t}", d, "noisy", "kept")).mean() for t in TS], color=GREY, lw=3, label="whole-image blending (control)", zorder=1)
        for (v, lab), c in zip(VARS, COL):
            xs = [np.mean(base - a((v, f"t={t}", None, "noisy", "psnr"))) for t in TS]
            ys = [a((v, f"t={t}", d, "noisy", "kept")).mean() for t in TS]
            ax.plot(xs, ys, color=c, lw=2, marker="o", ms=4, label=lab, zorder=2)
        ax.set_xlim(-0.2, 6.5)
        ax.set_xlabel("PSNR cost vs the unmodified model (dB lost, no-tumour patch)")
        ax.set_ylabel(f"{d} mm tumour: contrast kept in the output")
        ax.set_title(f"{d} mm, −20 HU, mean over {n} patches; dots = t 0, 0.1, …, 1", fontsize=9)
        ax.grid(alpha=0.25)
    axs[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Band keep-gates vs whole-image blending: above the grey line = more tumour contrast for the same image-quality cost", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "plot_bandgate.png"), dpi=110); plt.close(fig)
    for v, rows in best.items():
        m = max(rows)
        print(v, "best 2mm margin %+.3f at t=%.1f cost %.2f kept %.2f selective=%s" % m)


if __name__ == "__main__":
    main()
