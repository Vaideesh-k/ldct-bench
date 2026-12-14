import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from PIL import Image

OUT = "/private/tmp/claude-501/s/171676297761/scratchpad/study/"
RAW = "/Users/vaideeshk/sem7/ldct-bench/docs/report/figures/raw/"
OR, BL, GR, GN = "#eb6834", "#2a78d6", "#8a8984", "#1baf7a"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def box(ax, x, y, w, h, title, body="", ec=GR, fc="#f3f2ef", tsize=12, boff=0.55):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                ec=ec, fc=fc, lw=2))
    ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=tsize, weight="bold")
    if body:
        ax.text(x + w / 2, y + h - boff, body, ha="center", va="top", fontsize=9.5, color="#333",
                linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, c="#444", ls="-"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, ls=ls))


# 1. Haar wavelet on a real quarter-dose slice
img = np.asarray(Image.open(RAW + "L506_0460_2_quarter_dose.png").convert("L"), float)
img = img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]
a, b, c, d = img[0::2, 0::2], img[0::2, 1::2], img[1::2, 0::2], img[1::2, 1::2]
cA, cH, cV, cD = (a + b + c + d) / 2, (a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2
fig, axs = plt.subplots(1, 5, figsize=(17, 4))
for ax, im, t in zip(axs, [img, cA, cH, cV, cD],
                     ["Quarter-dose slice\n(input)", "cA: low frequency\nshape of organs",
                      "cH: horizontal detail\nedges + NOISE", "cV: vertical detail\nedges + NOISE",
                      "cD: diagonal detail\nmostly NOISE"]):
    if im is img or im is cA:
        ax.imshow(im, cmap="gray")
    else:
        v = np.percentile(np.abs(im), 99)
        ax.imshow(im, cmap="gray", vmin=-v, vmax=v)
    ax.set_title(t, fontsize=12); ax.axis("off")
fig.suptitle("Step 2 of CT-Mamba: the Haar wavelet splits the image into 4 half-size bands", weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(OUT + "f_wavelet.png", dpi=150); plt.close(fig)

# 2. Scan order: Z-order curve on 8x8
def morton(n):
    pts = []
    for i in range(n * n):
        x = y = 0
        for k in range(8):
            x |= ((i >> (2 * k)) & 1) << k
            y |= ((i >> (2 * k + 1)) & 1) << k
        pts.append((x, y))
    return np.array(pts)
p = morton(8)
fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
axs[0].plot(np.tile(np.r_[np.arange(8), np.arange(8)[::-1]], 4), np.repeat(np.arange(8), 8), "-o", c=GR, ms=4)
axs[0].set_title("Plain row-by-row scan (Vision Mamba)\nneighbours above/below end up 8 steps apart")
axs[1].plot(p[:, 0], p[:, 1], "-o", c=BL, ms=4)
axs[1].set_title("Z-order scan used by CT-Mamba (CZSS)\nnearby pixels stay nearby in the sequence")
for ax in axs:
    ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.plot(*p[0], "o", c=OR, ms=10);
fig.text(0.5, 0.02, "Mamba reads the image as a 1-D sequence of tokens. It runs 4 scans (Z, transposed Z, both reversed) "
         "and adds them, so every pixel gets context from the whole patch at linear cost.", ha="center", fontsize=10.5)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(OUT + "f_scan.png", dpi=150); plt.close(fig)

# 3. Why plain L1 ignores small tumours + our weight map
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
yy, xx = np.mgrid[:64, :64]
tum = ((xx - 34) ** 2 + (yy - 30) ** 2) < 3.5 ** 2
dil = np.zeros_like(tum)
for dy in range(-3, 4):
    for dx in range(-3, 4):
        dil |= np.roll(np.roll(tum, dy, 0), dx, 1)
rng = np.random.default_rng(0)
patch = 0.5 + 0.05 * rng.standard_normal((64, 64)); patch[tum] += 0.18
axs[0].imshow(patch, cmap="gray"); axs[0].set_title("64x64 training patch\nwith a 7 mm tumour"); axs[0].axis("off")
axs[1].imshow(dil, cmap="Oranges"); axs[1].set_title(f"Tumour mask dilated 3 px\n{dil.sum()} of 4096 pixels = {100*dil.mean():.1f} %"); axs[1].axis("off")
w = 1 + 4 * dil
axs[2].imshow(w, cmap="Oranges", vmin=0, vmax=5); axs[2].set_title("Loss weight per pixel\n1 outside, 5 on the tumour + edge"); axs[2].axis("off")
fig.suptitle("Plain L1: blurring the tumour away is only ~4 % of the loss.  Weighted: ~17 %, so the network must keep it.",
             weight="bold", fontsize=12.5)
fig.tight_layout(); fig.savefig(OUT + "f_loss.png", dpi=150); plt.close(fig)
print("tumour share", dil.mean(), "weighted share", (5 * dil.sum()) / (4096 + 4 * dil.sum()))

# 4. Idea timeline / decision tree
fig, ax = plt.subplots(figsize=(16, 8.2)); ax.set_xlim(0, 16); ax.set_ylim(1.4, 9.5); ax.axis("off")
box(ax, 0.3, 7.3, 4.2, 1.9, "0. Reproduce CT-Mamba", "official code, Mayo, 250 epochs\nL506: 29.42 dB = paper\nOK: setup is correct", BL, "#e3eefb")
box(ax, 5.2, 7.3, 5.2, 1.9, "FINDING", "best PSNR but tumour Dice 0.330 -> 0.260\nfinds 8 FEWER tumours than raw scan\n=> it smooths small tumours away", OR, "#fde8df")
box(ax, 11.1, 7.3, 4.6, 1.9, "Question", "what to change?\nthe NETWORK (architecture)\nor HOW it is trained?", GR)
arrow(ax, 4.5, 8.25, 5.2, 8.25); arrow(ax, 10.4, 8.25, 11.1, 8.25)
cols = [(0.2, "A. Hybrid attention", "swap Mamba blocks for\nCTformer attention\n(3 variants)\n\n59-198 M params\nneeds full retrain\nDROPPED (1 GPU, time)", GR, "#f3f2ef"),
        (3.4, "B. Tumour-aware\nfine-tune ('control')", "SAME network\n+ LiTS tumour data\n+ tumour-weighted loss\n\nDice 0.334, 132/240\n43 small found\nFINAL MODEL", OR, "#fde8df"),
        (6.6, "C. 2D refiner", "frozen CT-Mamba\n+ 2.1 M U-Net adds\na correction\n\nDice 0.322\nworse than B\nNOT kept", GR, "#f3f2ef"),
        (9.8, "D. 2.5D refiner", "C + neighbour slices\n(z-1, z, z+1)\n\nbest PSNR 31.62\nbut Dice 0.321\nNOT kept", GR, "#f3f2ef"),
        (13.0, "E. Edge loss", "B + loss on image\ngradients (anti-blur)\n\nDice 0.333 = B\nno effect\nNOT kept", GR, "#f3f2ef")]
for x, t, bdy, ec, fc in cols:
    box(ax, x, 2.2, 2.8, 3.4, t, bdy, ec, fc, tsize=11.5, boff=0.95)
    arrow(ax, 13.4, 7.3, x + 1.4, 5.65, c="#999")
ax.text(1.6, 1.75, "architecture change", ha="center", color=GR, fontsize=10)
ax.text(8.2, 1.75, "architecture ADD-ON (extra network)", ha="center", color=GR, fontsize=10)
ax.text(4.8, 1.75, "training change", ha="center", color=OR, fontsize=10, weight="bold")
ax.text(14.4, 1.75, "training change", ha="center", color=GR, fontsize=10)
ax.set_title("How we got to the final model: every idea we tried, and what happened", weight="bold", fontsize=15)
fig.savefig(OUT + "f_timeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 5. Refiner architecture
fig, ax = plt.subplots(figsize=(16, 6)); ax.set_xlim(0, 16); ax.set_ylim(0, 6); ax.axis("off")
box(ax, 0.2, 3.9, 2.6, 1.6, "Noisy slice", "quarter dose\n(2.5D: z-1, z, z+1)")
box(ax, 3.6, 3.9, 3.0, 1.6, "CT-Mamba", "FROZEN (not trained)\n'Stage A'", BL, "#e3eefb")
box(ax, 3.6, 0.5, 3.0, 1.8, "Stage-A image", "CT-Mamba output\n(smooth, PSNR 29.42)")
box(ax, 7.6, 1.6, 4.2, 3.0, "Small U-Net 'Stage B'", "4 levels 32/64/128/256 ch\nconv + GroupNorm + SiLU\nskip connections\n2.1 M params (CT-Mamba 50.8 M)\nlast layer starts at ZERO", OR, "#fde8df")
box(ax, 12.6, 2.0, 1.2, 2.2, "+", "", GR)
box(ax, 14.3, 2.0, 1.5, 2.2, "Output", "Stage A\n+ correction")
arrow(ax, 2.8, 4.7, 3.6, 4.7); arrow(ax, 5.1, 3.9, 5.1, 2.3)
arrow(ax, 1.5, 3.9, 7.6, 3.6, c=OR); ax.text(2.0, 3.45, "noisy input", color=OR, fontsize=10); ax.text(4.9, 3.1, "", fontsize=9)
arrow(ax, 6.6, 1.4, 7.6, 2.4, c=OR)
arrow(ax, 11.8, 3.1, 12.6, 3.1); arrow(ax, 13.8, 3.1, 14.3, 3.1)
ax.annotate("", (13.2, 2.0), (6.6, 0.9), arrowprops=dict(arrowstyle="-|>", color="#888", lw=1.5, ls="--", connectionstyle="arc3,rad=0.15"))
ax.text(10.5, 0.35, "skip: output = Stage-A image + U-Net correction (untrained refiner = exactly CT-Mamba)", fontsize=10, color="#555", ha="center")
ax.set_title("Ablations C/D: the refiner. Idea: keep CT-Mamba's clean image and let a small net put tumour detail back from the noisy input",
             weight="bold", fontsize=12.5)
fig.savefig(OUT + "f_refiner.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 6. Noise calibration
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.barh([1], [686 - 32], left=32, height=0.45, color=GR, alpha=0.7)
ax.barh([0], [51.9 - 45.9], left=45.9, height=0.45, color=OR)
ax.axvspan(37, 62, color=BL, alpha=0.12); ax.text(49.5, 1.45, "real Mayo\nquarter dose\n37-62 HU", ha="center", color=BL, fontsize=10)
ax.set_yticks([0, 1], ["per-patient calibrated\n(ours): 45.9-51.9 HU", "one fixed exposure:\n32-686 HU"])
ax.set_xscale("log"); ax.set_xticks([30, 50, 100, 200, 400, 700], ["30", "50", "100", "200", "400", "700"])
ax.set_xlabel("noise added to the liver (HU), across the 51 LiTS patients"); ax.set_ylim(-0.6, 2.0)
ax.set_title("Simulated low dose: why we calibrate each patient", weight="bold")
fig.tight_layout(); fig.savefig(OUT + "f_noise.png", dpi=150); plt.close(fig)

# 7. PSNR vs Dice (fresh set)
rows = [("quarter dose", 23.98, .330, GR), ("CT-Mamba", 29.96, .260, BL), ("CTformer", 28.77, .323, GR),
        ("CoreDiff", 29.60, .297, GR), ("2D refiner", 31.00, .322, "#b08b5a"), ("2.5D refiner", 31.62, .321, "#b08b5a"),
        ("Ours (final)", 31.22, .334, OR)]
fig, ax = plt.subplots(figsize=(10, 6))
for n, x, y, c in rows:
    ax.scatter(x, y, s=160 if n.startswith("Ours") else 90, c=c, zorder=3)
    ax.annotate(n, (x, y), (-20, -18) if n == "2D refiner" else (8, 6), textcoords="offset points", fontsize=11, weight="bold" if n.startswith("Ours") else None)
ax.axhline(.349, ls="--", c="#555"); ax.text(24.1, .351, "normal-dose scan 0.349", fontsize=10, color="#555")
ax.set_xlabel("Image quality: PSNR on LiTS (dB)  ->  better"); ax.set_ylabel("Tumour Dice (frozen nnU-Net)  ->  better")
ax.set_title("Image score and tumour score do NOT move together (fresh test set, 240 tumours)", weight="bold", fontsize=12)
ax.set_xlim(23.5, 32.6); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(OUT + "f_psnr_dice.png", dpi=150); plt.close(fig)

# 8. Hybrid variant schematic
fig, ax = plt.subplots(figsize=(15, 4.6)); ax.set_xlim(0, 15); ax.set_ylim(0, 4.6); ax.axis("off")
box(ax, 0.2, 0.6, 4.4, 3.4, "(a) low", "every Mamba block in the\nlow-frequency branch\n-> CTformer attention\n\n59.4 M params", BL, "#e3eefb")
box(ax, 5.3, 0.6, 4.4, 3.4, "(b) small", "only the coarsest scale\n(8x8 tokens) in all 4 branches\n-> attention\n\n197.9 M params (4x!)", BL, "#e3eefb")
box(ax, 10.4, 0.6, 4.4, 3.4, "(c) parallel", "Mamba AND attention side by side\nout = x + (1-w) Mamba + w Attn\nw learned by training\n\n61.7 M params", BL, "#e3eefb")
ax.set_title("Ablation A: hybrid CT-Mamba + CTformer attention (built and size-tested, full training dropped)", weight="bold", fontsize=12.5)
fig.savefig(OUT + "f_hybrid.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("ok")
