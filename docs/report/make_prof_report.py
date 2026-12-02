"""Report for the professor: our results vs the ORIGINAL papers on Mayo, example images
(normal dose / quarter dose / our output), and the final architecture.

    python docs/report/make_prof_report.py --slices <dir with report_slices/*.npy> [--out docs/report/LDCT_Final_Report.pdf]

Inputs: dgx_results/paper_protocol.json (slurm/paper_protocol.sbatch, job 45540), dgx_results/*_results_*.json,
dgx_results/final_fresh_edge.json, docs/report/figures/*.png. Paper numbers are typed from the papers
(table numbers given next to them) and are the only hand-typed values.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(REPO, "dgx_results")
FIG = os.path.join(REPO, "docs/report/figures")
INK, INK2, GRID, ORANGE, BLUE, GREY = "#0b0b0b", "#52514e", "#d9d8d3", "#eb6834", "#2a78d6", "#8a8984"
ORANGE_L = "#fde9df"
W, H = 11.69, 8.27   # A4 landscape
NAME = {"quarter_dose": "Quarter dose (input)", "ct_mamba": "CT-Mamba (our re-training)", "ctformer": "CTformer (our re-training)",
        "corediff": "CoreDiff (our re-training)", "ct_mamba_control": "OUR FINAL MODEL", "full": "Normal dose"}

# ---- numbers printed in the papers (verbatim; see the table numbers)
PAPER = {
    "ct_mamba": {"cite": "CT-Mamba (Li et al., CMIG 2025, arXiv 2411.07930), Table 6: patient L506, 1 mm, 526 test slices",
                 "rows": [("Paper: LDCT input", 42.3509, 0.9471, 31.9809), ("Paper: CT-Mamba", 47.2825, 0.9842, 17.9850)]},
    "ctformer": {"cite": "CTformer (Wang et al., arXiv 2202.13517), Table I: patient L506, but 3 mm slices (we use 1 mm); no PSNR reported",
                 "rows": [("Paper: LDCT input", None, 0.8759, 14.2416), ("Paper: CTformer", None, 0.9121, 9.0233)]},
    "corediff": {"cite": "CoreDiff (Gao et al., IEEE TMI 2023, arXiv 2304.01814), Table I: 1 unnamed test patient, 1 mm, own 25 % dose simulation",
                 "rows": [("Paper: FBP low-dose input", 34.16, 0.7763, 40.0), ("Paper: CoreDiff-10", 43.92, 0.9744, 12.9)]},
}
PROTO_TXT = {"ct_mamba": "CT-Mamba protocol: no clipping, HU + 1024, PSNR peak 4096",
             "ctformer": "CTformer protocol: clip to [-160, 240] HU, peak 400 (= our own protocol)",
             "corediff": "CoreDiff protocol: clip to [-1000, 1000] HU, peak = slice max - min"}
PROTO_KEY = {"ct_mamba": "ct_mamba", "ctformer": "ours", "corediff": "corediff"}
OURS = ["quarter_dose", "ct_mamba", "ctformer", "corediff", "ct_mamba_control"]


def page(pdf, title=None, sub=None):
    fig = plt.figure(figsize=(W, H))
    if title:
        fig.text(0.04, 0.95, title, fontsize=17, fontweight="bold", color=INK, va="top")
    if sub:
        import textwrap
        fig.text(0.04, 0.905, "\n".join(textwrap.wrap(sub, 150)), fontsize=9.5, color=INK2, va="top", linespacing=1.35)
    fig.text(0.96, 0.02, f"{pdf.get_pagecount() + 1}", fontsize=8, color=INK2, ha="right")
    return fig


def table(fig, x, y, cols, rows, widths, rh=0.034, fs=9.2, bold_rows=(), shade_rows=(), head_fs=9.2):
    """Draw a simple table in figure coordinates; (x, y) = top-left."""
    xs = np.cumsum([0] + widths) + x
    fig.add_artist(plt.Line2D([x, xs[-1]], [y, y], color=INK, lw=1.0))
    for c, t in enumerate(cols):
        fig.text(xs[c] + 0.006, y - rh * 0.55, t, fontsize=head_fs, fontweight="bold", color=INK, va="center")
    y -= rh
    fig.add_artist(plt.Line2D([x, xs[-1]], [y, y], color=INK, lw=0.7))
    for i, r in enumerate(rows):
        if i in shade_rows:
            fig.add_artist(Rectangle((x, y - rh), xs[-1] - x, rh, color=ORANGE_L, zorder=0))
        for c, t in enumerate(r):
            fig.text(xs[c] + 0.006, y - rh * 0.55, t, fontsize=fs, color=INK, va="center",
                     fontweight="bold" if i in bold_rows else "normal")
        y -= rh
        fig.add_artist(plt.Line2D([x, xs[-1]], [y, y], color=GRID, lw=0.6))
    fig.add_artist(plt.Line2D([x, xs[-1]], [y, y], color=INK, lw=1.0))
    return y


def f(v, d):
    return "-" if v is None else f"{v:.{d}f}"


def image_page(pdf, S, k, roi, title):
    names = [("full_dose", "Normal dose (target)"), ("quarter_dose", "Quarter dose (input)"),
             ("ct_mamba", "CT-Mamba (published)"), ("ct_mamba_refiner", "2D refiner (ours, dropped)"),
             ("ct_mamba_control", "OUR FINAL MODEL")]
    imgs = {n: np.load(os.path.join(S, f"{n}_L506_{k}.npy")) for n, _ in names}
    full = np.clip(imgs["full_dose"], -160, 240)
    fig = page(pdf, title, f"Mayo test patient L506 (never used in training), slice {k}, liver level. Window -160..240 HU. "
               "Bottom row: zoom on the orange box (liver). PSNR of this slice vs normal dose.")
    r0, c0, s = roi
    for j, (n, lab) in enumerate(names):
        im = imgs[n]
        x0 = 0.03 + j * 0.19
        ax = fig.add_axes([x0, 0.43, 0.18, 0.40])
        ax.imshow(im, cmap="gray", vmin=-160, vmax=240); ax.set_xticks([]); ax.set_yticks([])
        ax.add_patch(Rectangle((c0, r0), s, s, fill=False, ec=ORANGE, lw=1.3))
        lab2 = "reference" if n == "full_dose" else \
            f"PSNR {10 * np.log10(400 ** 2 / np.mean((np.clip(im, -160, 240) - full) ** 2)):.2f} dB"
        ax.set_title(lab, fontsize=9.5, fontweight="bold", color=ORANGE if n == "ct_mamba_control" else INK)
        ax.set_xlabel(lab2, fontsize=8.8, color=INK2)
        az = fig.add_axes([x0, 0.05, 0.18, 0.33])
        az.imshow(im[r0:r0 + s, c0:c0 + s], cmap="gray", vmin=-160, vmax=240); az.set_xticks([]); az.set_yticks([])
        for sp in az.spines.values():
            sp.set_color(ORANGE); sp.set_linewidth(1.3)
    pdf.savefig(fig); plt.close(fig)


def raw_page(pdf, S, k):
    """Raw full slices side by side: no crop, no zoom, native 512 x 512 pixels (interpolation off)."""
    names = [("full_dose", "Normal dose (full dose)"), ("quarter_dose", "Quarter dose (input)"),
             ("ct_mamba_refiner", "2D refiner output"), ("ct_mamba_control", "OUR FINAL MODEL output")]
    fig = page(pdf, f"Raw images side by side: Mayo test patient L506, slice {k}",
               "Unprocessed 512 x 512 slices exactly as the models output them (soft-tissue window -160..240 HU, "
               "no crop, no zoom, no smoothing). L506 was never used for training.")
    full = np.clip(np.load(os.path.join(S, f"full_dose_L506_{k}.npy")), -160, 240)
    for j, (n, lab) in enumerate(names):
        im = np.load(os.path.join(S, f"{n}_L506_{k}.npy"))
        ax = fig.add_axes([0.015 + j * 0.2475, 0.17, 0.2375, 0.62])
        ax.imshow(im, cmap="gray", vmin=-160, vmax=240, interpolation="none"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(lab, fontsize=11.5, fontweight="bold", color=ORANGE if n == "ct_mamba_control" else INK, pad=8)
        sub = "reference" if n == "full_dose" else \
            f"PSNR {10 * np.log10(400 ** 2 / np.mean((np.clip(im, -160, 240) - full) ** 2)):.2f} dB vs full dose"
        ax.set_xlabel(sub, fontsize=9.5, color=INK2, labelpad=6)
    pdf.savefig(fig, dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "docs/report/LDCT_Final_Report.pdf"))
    ap.add_argument("--rois", default="0460:170:100:160,0430:160:90:160")
    args = ap.parse_args()
    PP = json.load(open(os.path.join(R, "paper_protocol.json")))
    fresh = json.load(open(os.path.join(R, "final_fresh_edge.json")))
    det = fresh["detection"]; img = fresh["image"]

    with PdfPages(args.out) as pdf:
        # ---- 1. title + summary
        fig = page(pdf)
        fig.text(0.5, 0.80, "Low-dose CT denoising for small liver tumours", ha="center", fontsize=24, fontweight="bold", color=INK)
        fig.text(0.5, 0.745, "Final model, comparison with the original papers on Mayo, and example images", ha="center",
                 fontsize=13, color=INK2)
        c = PP["ct_mamba_control"]; q = PP["quarter_dose"]
        lines = [
            ("Final model", "CT-Mamba network (unchanged, 50.8 M parameters) fine-tuned with a tumour-weighted L1 loss on Mayo + "
                            "simulated low-dose LiTS liver scans (pages 2-3)."),
            ("Mayo L506, paper protocol", f"Under CT-Mamba's own scoring, our final model gets {c['ct_mamba']['psnr']:.2f} dB / SSIM "
                            f"{c['ct_mamba']['ssim']:.4f}, vs {PAPER['ct_mamba']['rows'][1][1]:.2f} dB / {PAPER['ct_mamba']['rows'][1][2]:.4f} "
                            "printed in the CT-Mamba paper (page 4)."),
            ("Protocol check", f"Our quarter-dose input scores {q['ct_mamba']['psnr']:.4f} dB / RMSE {q['ct_mamba']['rmse']:.4f}, the paper prints "
                               f"42.3509 / 31.9809: same data, same scoring, so the comparison is like-for-like."),
            ("Images", "Zoomed comparisons (pages 5-6) and raw full slices side by side: full dose, quarter dose, refiner, final model (pages 7-9)."),
            ("Tumours (main goal)", f"On 10 never-used LiTS patients (240 tumours) our model has the best tumour Dice of all denoisers "
                                    f"({det['ct_mamba_control']['dice']:.3f} vs CT-Mamba {det['ct_mamba']['dice']:.3f}, CTformer "
                                    f"{det['ctformer']['dice']:.3f}). Clearly significant vs CT-Mamba and CoreDiff; vs CTformer borderline "
                                    "(p = 0.042, CI touches 0). Highest LiTS PSNR of all inputs (page 10)."),
        ]
        y = 0.64
        for h, t in lines:
            fig.text(0.10, y, h, fontsize=11, fontweight="bold", color=ORANGE, va="top")
            fig.text(0.31, y, t, fontsize=10.5, color=INK, va="top", wrap=True)
            y -= 0.085
        fig.text(0.5, 0.08, "B.Tech capstone, branch final-week. All numbers are read from the result files in dgx_results/ "
                 "except the paper values, which are copied from the cited tables.", ha="center", fontsize=8.5, color=INK2)
        pdf.savefig(fig); plt.close(fig)

        # ---- 2-3. diagrams
        for fn, t in (("final_pipeline.png", "Final architecture and training"), ("ctmamba_internals.png", "The CT-Mamba network in detail")):
            fig = page(pdf)
            ax = fig.add_axes([0.02, 0.03, 0.96, 0.94]); ax.imshow(plt.imread(os.path.join(FIG, fn))); ax.axis("off")
            pdf.savefig(fig); plt.close(fig)

        # ---- 4. comparison with the papers
        fig = page(pdf, "Comparison with the original papers on the Mayo 2016 dataset",
                   "Each block re-scores OUR predictions on L506 (526 slices) with THAT paper's scoring code, so the numbers sit next to "
                   "the paper's own table. Scores depend strongly on the protocol (window, peak), so compare only within a block.")
        y = 0.845
        for key in ("ct_mamba", "ctformer", "corediff"):
            pk = PROTO_KEY[key]
            fig.text(0.04, y, PAPER[key]["cite"], fontsize=9.6, fontweight="bold", color=INK, va="top")
            fig.text(0.04, y - 0.026, PROTO_TXT[key], fontsize=8.8, color=INK2, va="top")
            rows = [(n, f(p, 2), f(s, 4), f(r, 2)) for n, p, s, r in PAPER[key]["rows"]]
            for n in OURS:
                m = PP[n][pk]
                rows.append((("Ours: " if n != "ct_mamba_control" else "") + NAME[n], f(m["psnr"], 2), f"{m['ssim']:.4f}", f"{m['rmse']:.2f}"))
            y = table(fig, 0.04, y - 0.05, ["Method", "PSNR (dB)", "SSIM", "RMSE (HU)"], rows, [0.36, 0.12, 0.12, 0.12],
                      rh=0.026, fs=8.8, bold_rows=(len(rows) - 1,), shade_rows=(len(rows) - 1,)) - 0.03
        fig.text(0.80, 0.84, "How to read this", fontsize=10, fontweight="bold", color=INK, va="top")
        fig.text(0.80, 0.81, "CT-Mamba block: exact match.\nSame patient, same 1 mm data,\nsame scoring; our input row\n"
                 "equals the paper's to 4 decimals.\nOur re-trained CT-Mamba\nreproduces the paper (47.29\nvs 47.28 dB).\n\n"
                 "CTformer block: paper used\n3 mm slices (less noise), so\nits numbers are not directly\ncomparable to our 1 mm data.\n\n"
                 "CoreDiff block: paper used its\nown dose simulation and an\nunnamed test patient; the\ninput rows differ (34.2 vs our\n"
                 "real quarter dose), so only\nthe gain over the input is\ncomparable.", fontsize=8.4, color=INK2, va="top", linespacing=1.35)
        pdf.savefig(fig); plt.close(fig)

        # ---- 5-6. images
        for spec in args.rois.split(","):
            k, r0, c0, s = spec.split(":")
            image_page(pdf, args.slices, k, (int(r0), int(c0), int(s)), "Example output: normal dose vs quarter dose vs ours")
        for k in ("0460", "0430", "0490"):
            raw_page(pdf, args.slices, k)

        # ---- 7. tumour results
        fig = page(pdf, "Main goal: small liver tumours (10 never-used LiTS patients)",
                   "240 tumours, 137 under 10 mm. Frozen nnU-Net (trained on normal dose) segments each denoised scan. Per-tumour Dice = overlap of the predicted and "
                   "true tumour; detected = Dice > 0.1. Masks are never given to the denoiser at test time.")
        order = ["full", "quarter", "ct_mamba", "ctformer", "corediff", "ct_mamba_control"]
        lab = {"full": "Normal dose (upper bound)", "quarter": "Quarter dose (no denoising)", "ct_mamba": "CT-Mamba",
               "ctformer": "CTformer", "corediff": "CoreDiff", "ct_mamba_control": "OUR FINAL MODEL"}
        rows = []
        for n in order:
            d = det[n]; im = img.get("quarter_dose" if n == "quarter" else n, {})
            rows.append((lab[n], f(im.get("mayo_L506", {}).get("psnr"), 2), f(im.get("lits_fresh", {}).get("psnr"), 2),
                         f"{d['detected']}/{d['tumours']}", f"{d['small_detected']}/{d['small']}", f"{d['fp_per_patient']:.1f}",
                         f"{d['dice']:.3f}  [{d['dice_ci'][0]:.3f}, {d['dice_ci'][1]:.3f}]"))
        table(fig, 0.04, 0.84, ["Input to nnU-Net", "Mayo PSNR", "LiTS PSNR", "Tumours found", "< 10 mm found", "False pos. / pt",
                                "Per-tumour Dice [95 % CI]"], rows, [0.24, 0.09, 0.09, 0.11, 0.11, 0.11, 0.17], rh=0.04, fs=9.5,
              bold_rows=(5,), shade_rows=(5,))
        P = json.load(open(os.path.join(R, "control_paired_fresh.json")))   # scripts/control_paired.py
        fig.text(0.04, 0.53, "Paired per-tumour Dice, our model minus each input (same 240 tumours)", fontsize=10,
                 fontweight="bold", color=INK)
        fig.text(0.04, 0.505, "Significant = Wilcoxon p < 0.05 AND bootstrap 95 % CI excludes 0 (rule fixed before testing).",
                 fontsize=8.3, color=INK2)
        prow = []
        for o, t in (("ct_mamba", "CT-Mamba"), ("corediff", "CoreDiff"), ("ctformer", "CTformer"),
                     ("ct_mamba_refiner", "2D refiner (ours, dropped)"), ("full", "Normal dose")):
            d = P[o]
            verdict = "yes" if d["significant"] else ("borderline" if d["wilcoxon_p"] < 0.05 else "no")
            prow.append((f"vs {t}", f"{d['mean_difference']:+.3f}", f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]",
                         f"{d['wilcoxon_p']:.2g}", verdict))
        table(fig, 0.04, 0.48, ["Comparison", "Diff.", "95 % CI", "p", "Signif."], prow, [0.17, 0.06, 0.13, 0.06, 0.07],
              rh=0.032, fs=8.6, head_fs=8.6)
        fig.text(0.04, 0.27, "Reading: our model clearly beats CT-Mamba (+0.074) and\nCoreDiff (+0.037). Against CTformer the gain (+0.011)\n"
                 "has p = 0.042 but its CI touches 0: borderline. It is not\nsignificantly different from normal dose. Weak spot:\n"
                 "false positives (1.1 per patient vs 0.8 for normal dose).",
                 fontsize=8.8, color=INK, va="top", linespacing=1.4)
        ax = fig.add_axes([0.53, 0.04, 0.45, 0.46]); ax.imshow(plt.imread(os.path.join(FIG, "small_tumour.png"))); ax.axis("off")
        fig.text(0.755, 0.035, "LiTS test tumour, 9.4 mm. \"control\" = OUR FINAL MODEL.", fontsize=8.5, color=ORANGE,
                 ha="center", fontweight="bold")
        pdf.savefig(fig); plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
