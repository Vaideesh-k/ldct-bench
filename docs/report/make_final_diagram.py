"""Two diagrams of the FINAL model (ct_mamba_control = tumour-aware fine-tune of CT-Mamba):
    figures/final_pipeline.png   training stages + test-time path + evaluation
    figures/ctmamba_internals.png  the CT-Mamba network itself (third_party/CT-Mamba/model.py)
    python docs/report/make_final_diagram.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
GREY, BLUE, ORANGE, AQUA = "#8a8984", "#2a78d6", "#eb6834", "#1baf7a"
GREY_L, BLUE_L, ORANGE_L, AQUA_L = "#efeeea", "#e3eefb", "#fde9df", "#ddf3ea"


def canvas(w, h, W, H):
    fig = plt.figure(figsize=(w, h), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body="", fc=GREY_L, ec=GREY, ts=10.5, bs=8.4, tw="bold", r=0.8, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=2))
    if body:
        ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top", fontsize=ts, fontweight=tw, color=INK, zorder=3)
        ax.text(x + w / 2, y + h - 1.0 - ts * 0.19 * (1 + title.count("\n") * 0.62), body, ha="center", va="top", fontsize=bs, color=INK2,
                zorder=3, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, fontweight=tw, color=INK, zorder=3,
                linespacing=1.3)


def arrow(ax, p, q, color=INK2, lw=1.5, ls="-", text=None, tpos=0.5, toff=(0, 0.8), ts=8, conn="arc3"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, linestyle=ls,
                                 shrinkA=0, shrinkB=0, zorder=4, connectionstyle=conn))
    if text:
        x = p[0] + (q[0] - p[0]) * tpos + toff[0]; y = p[1] + (q[1] - p[1]) * tpos + toff[1]
        ax.text(x, y, text, ha="center", va="bottom", fontsize=ts, color=INK2, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.6))


def band(ax, y, h, label, color):
    ax.add_patch(FancyBboxPatch((1, y), 98, h, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=GRID, lw=1, zorder=1))
    ax.text(2.2, y + h - 1.1, label, ha="left", va="top", fontsize=11.5, fontweight="bold", color=color, zorder=3)


# ============================================================================ 1. pipeline
def pipeline():
    fig, ax = canvas(16, 11.2, 100, 70)
    ax.text(50, 68.6, "Final model: tumour-aware fine-tune of CT-Mamba (ct_mamba_control)", ha="center", va="top",
            fontsize=16, fontweight="bold", color=INK)
    ax.text(50, 66.3, "Same network as published CT-Mamba (50.8 M parameters). What we changed is the training data and the loss.",
            ha="center", va="top", fontsize=10.5, color=INK2)

    # ---- Stage 1
    band(ax, 50.5, 14, "STAGE 1  Pre-training on Mayo (official CT-Mamba recipe, reproduced)", GREY)
    box(ax, 3, 52, 19, 9.5, "Mayo 2016, 1 mm", "9 training patients\nL067 ... L333\nquarter dose -> normal dose\nL506 never used (test)")
    box(ax, 27, 52, 17, 9.5, "64 x 64 patches", "4 crops per slice\nHU scaled to [0, 1]\n(HU + 1024) / 4096")
    box(ax, 49, 52, 19, 9.5, "CT-Mamba", "wavelet + Mamba network\n(detail: next page)\n250 epochs, 1 full A100", fc=BLUE_L, ec=BLUE)
    box(ax, 73, 52, 24, 9.5, "Loss: Deep NPS loss", "L1 pixel loss\n+ noise-power-spectrum match\n+ ResNet-50 perceptual term\ncheckpoint: epoch 237 (lowest loss, ep >= 11)")
    arrow(ax, (22, 56.75), (27, 56.75)); arrow(ax, (44, 56.75), (49, 56.75)); arrow(ax, (68, 56.75), (73, 56.75))

    # ---- Stage 2
    band(ax, 22.5, 26.5, "STAGE 2  Tumour-aware fine-tune (OUR CONTRIBUTION -> final model)", ORANGE)
    box(ax, 3, 37, 21, 9, "Mayo patches (50 %)", "same 9 patients\nreal quarter dose\nkeeps Mayo image quality")
    box(ax, 3, 24, 21, 11.6, "LiTS patches (50 %)", "41 training patients (10 locked out)\nsimulated quarter dose:\nPoisson + Gaussian noise in\nprojection space, exposure I0\ncalibrated per patient to 48 HU\n30 % of patches centred on a tumour")
    box(ax, 29, 31, 18, 10, "Batch: 64 patches", "64 x 64 pixels each\n(2 x 32, gradient\naccumulation)\n+ tumour mask (dilated 3 px)")
    box(ax, 52, 31, 17, 10, "CT-Mamba", "initialised from the\nStage 1 checkpoint\n(epoch 237)\nall weights trained", fc=ORANGE_L, ec=ORANGE, lw=1.8)
    box(ax, 74, 35.5, 23, 11, "Tumour-weighted L1 loss", "L = mean |e| + 4 * mean(mask * |e|)\ne = output - normal dose\ntumour pixels count 5x\nmask used ONLY here, never at test",
        fc=ORANGE_L, ec=ORANGE)
    box(ax, 74, 24, 23, 9.8, "Optimiser", "AdamW, lr 2e-4 -> 1e-6 (cosine)\n30,000 iterations, 2g.10gb MIG\nbest = lowest 1000-iteration\nwindow loss -> iteration 28,000")
    arrow(ax, (24, 41.5), (29, 37.5)); arrow(ax, (24, 29.8), (29, 34.0))
    arrow(ax, (47, 36), (52, 36)); arrow(ax, (69, 38), (74, 40.5), text="output")
    arrow(ax, (85.5, 35.5), (85.5, 33.8))
    arrow(ax, (74, 37.2), (69, 35.0), color=ORANGE, ls="--", text="gradients", tpos=0.5, toff=(0, -2.4))
    arrow(ax, (58.5, 52), (60.5, 41), color=GREY, ls="--", text="weights", tpos=0.45, toff=(2.6, 0))

    # ---- Test
    band(ax, 1, 20, "TEST TIME (images only)  +  EVALUATION", BLUE)
    box(ax, 3, 3, 15, 13.5, "Quarter-dose\nslice", "512 x 512, HU\nMayo L506 or\nlocked LiTS patients")
    box(ax, 22, 3, 14, 13.5, "Tiling", "64 x 64 tiles\nstride 32\noverlaps averaged")
    box(ax, 40, 3, 15, 13.5, "Fine-tuned\nCT-Mamba", "Stage 2 weights\n~3.5 s per slice\non a 2g MIG slice", fc=ORANGE_L, ec=ORANGE, lw=1.8)
    box(ax, 59, 3, 13, 13.5, "Denoised\nslice", "512 x 512, HU")
    box(ax, 76, 10.5, 21, 7.5, "Image quality", "PSNR / SSIM / RMSE vs normal dose\nwindow -160..240 HU (+ papers' protocols)", ts=10, bs=8)
    box(ax, 76, 2, 21, 7.5, "Tumour quality", "frozen nnU-Net (trained on normal dose)\nsegments -> per-tumour Dice, detection", ts=10, bs=8)
    arrow(ax, (18, 9.75), (22, 9.75)); arrow(ax, (36, 9.75), (40, 9.75)); arrow(ax, (55, 9.75), (59, 9.75))
    arrow(ax, (72, 11), (76, 14.25)); arrow(ax, (72, 8.5), (76, 5.75))
    fig.savefig(os.path.join(OUT, "final_pipeline.png"), facecolor="white"); plt.close(fig)


# ============================================================================ 2. CT-Mamba internals
def internals():
    fig, ax = canvas(16, 12.8, 100, 80)
    ax.text(50, 79, "Inside CT-Mamba (unchanged network; third_party/CT-Mamba/model.py)", ha="center", va="top",
            fontsize=16, fontweight="bold", color=INK)
    ax.text(50, 76.6, "Lift the slice to 32 channels, split it into 4 wavelet sub-bands, clean each with its own Mamba branch, "
            "invert the wavelet, add the input back.", ha="center", va="top", fontsize=10, color=INK2)
    Y = 54.5
    box(ax, 1, Y - 5, 8, 10, "Input", "quarter dose\n1 x H x W", ts=10)
    box(ax, 12, Y - 5, 9.5, 10, "PFEN", "convs 1->4->8\n+ 8 copies of input\n-> 32 channels", ts=10, bs=7.8)
    box(ax, 24.5, Y - 5, 8.5, 10, "Haar\nDWT", "level 1\nH/2 x W/2", ts=10, bs=7.8, fc=AQUA_L, ec=AQUA)
    arrow(ax, (9, Y), (12, Y)); arrow(ax, (21.5, Y), (24.5, Y))
    rows = {"cA": 68, "cH": 59, "cV": 50, "cD": 41}
    names = {"cA": "cA  (low freq.)", "cH": "cH  (horizontal)", "cV": "cV  (vertical)", "cD": "cD  (diagonal)"}
    for k, y in rows.items():
        box(ax, 36, y - 2.6, 11, 5.2, names[k], ts=8.8, fc=AQUA_L, ec=AQUA)
        arrow(ax, (33, Y), (36, y), lw=1.1)
    box(ax, 51, 63.8, 20, 8.4, "Low-frequency layer", "channels split in half:\nFFT branch (amplitude + phase, SE)\n|| ResNet-10 branch, then MSC-Mamba",
        ts=9.5, bs=7.6, fc=BLUE_L, ec=BLUE)
    arrow(ax, (47, 68), (51, 68))
    box(ax, 50.5, 37.6, 9.5, 23.6, "Cross-band\nfusion", "3 small U-Nets\n(HFEN) share\ndetail between\nsub-bands:\n\nH in = cH\n+ HFEN(cD)\n\nV in = cV\n+ HFEN(cD)\n\nD in = cD\n+ HFEN(cV)\n+ HFEN(cA)",
        ts=9.2, bs=7.4)
    for k in ("cH", "cV", "cD"):
        arrow(ax, (47, rows[k]), (50.5, rows[k]), lw=1.1)
    arrow(ax, (41.5, 65.4), (50.5, 60.2), lw=1.0, color=GREY, ls="--")
    for k in ("cH", "cV", "cD"):
        box(ax, 63, rows[k] - 2.6, 8, 5.2, f"MSC-Mamba {k[1]}", ts=8.4, fc=BLUE_L, ec=BLUE)
        arrow(ax, (60, rows[k]), (63, rows[k]), lw=1.1)
    box(ax, 75, Y - 5, 8, 10, "Inverse\nHaar", "H x W\n32 channels", ts=10, bs=7.8, fc=AQUA_L, ec=AQUA)
    for y in (68, 59, 50, 41):
        arrow(ax, (71, y), (75, Y + (y - 54.5) / 4), lw=1.1)
    box(ax, 86, Y - 5, 6, 10, "+", "PFEN\nfeatures\n(skip 1)", ts=13, bs=7.4)
    box(ax, 86, 39.5, 6, 7, "PFFN", "32 -> 1", ts=9.5, bs=7.4)
    box(ax, 86, 30.5, 6, 6.5, "+", "input (skip 2)", ts=12, bs=7)
    box(ax, 93.5, 30.5, 5.5, 6.5, "Output", "denoised", ts=9, bs=7.4, fc=ORANGE_L, ec=ORANGE)
    arrow(ax, (83, Y), (86, Y)); arrow(ax, (89, Y - 5), (89, 46.5)); arrow(ax, (89, 39.5), (89, 37))
    arrow(ax, (92, 33.75), (93.5, 33.75))
    ax.plot([16.75, 16.75, 89, 89], [Y + 5, 74, 74, Y + 5], color=GREY, lw=1.1, ls="--", zorder=1)
    ax.text(52, 74.4, "skip 1: PFEN features added after the inverse wavelet", fontsize=8, color=INK2, ha="center")
    ax.plot([5, 5, 84], [Y - 5, 33.75, 33.75], color=GREY, lw=1.1, ls="--", zorder=1)
    arrow(ax, (84, 33.75), (86, 33.75), color=GREY, lw=1.1, ls="--")
    ax.text(27, 34.2, "skip 2: the network predicts a correction added to the noisy input (residual learning)",
            fontsize=8, color=INK2, ha="center", bbox=dict(fc="white", ec="none", pad=0.5))

    ax.add_patch(FancyBboxPatch((3, 2.5), 94, 25, boxstyle="round,pad=0,rounding_size=1", fc="white", ec=BLUE, lw=1.2, zorder=1))
    ax.text(4.5, 26.6, "MSC-Mamba block (multi-scale Mamba, used in every branch above)", fontsize=10.5, fontweight="bold",
            color=BLUE, va="top")
    C = 15.5
    box(ax, 6, C - 5, 10, 10, "ResBlock", "2 x (pad, conv3x3,\nnorm, PReLU)", ts=9.5, bs=7.6)
    box(ax, 20, C - 5, 10, 10, "CZSS", "zig-zag scan\nstate-space\n(32 px)", ts=9.5, bs=7.6, fc=BLUE_L, ec=BLUE)
    sc = [("Scale 1", "full resolution, 1 CZSS"), ("Scale 2", "patch-embed /2, 2 x CZSS (16 px), expand"),
          ("Scale 3", "patch-embed /4, 4 x CZSS (8 px), expand")]
    for i, (t, b) in enumerate(sc):
        yc = C + 5.6 - i * 5.6
        box(ax, 35, yc - 2.2, 28, 4.4, f"{t}: {b}", ts=8.2, tw="normal")
        arrow(ax, (30, C), (35, yc), lw=1.0); arrow(ax, (63, yc), (68, C), lw=1.0)
    box(ax, 68, C - 5, 11, 10, "Concat 3 scales", "conv3x3 x 2\n96 -> 32 ch", ts=9, bs=7.6)
    box(ax, 83, C - 5, 10, 10, "CZSS", "final global\nmixing", ts=9.5, bs=7.6, fc=BLUE_L, ec=BLUE)
    arrow(ax, (16, C), (20, C)); arrow(ax, (79, C), (83, C))
    ax.text(50, 3.4, "CZSS = LayerNorm + Mamba state-space scan over the image in zig-zag order + residual. "
            "Mamba gives every pixel a global view at linear cost (Transformer attention is quadratic).",
            fontsize=8, color=INK2, ha="center", va="bottom")
    fig.savefig(os.path.join(OUT, "ctmamba_internals.png"), facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    pipeline(); internals()
    print("wrote", OUT)
