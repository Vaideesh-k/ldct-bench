import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
GREEN, GFILL = "#1A9E6E", "#E1F4EC"; ORANGE, OFILL = "#E8692F", "#FCE6DD"; GREY, GFILL2 = "#8A8780", "#F3F2EE"; BLUE, BFILL = "#2D6CB5", "#E3EDF8"
fig = plt.figure(figsize=(20, 11.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 200); ax.set_ylim(0, 115); ax.axis("off")
def box(x, y, w, h, title, body="", ec=GREY, fc=GFILL2, ts=13, bs=10.5, lw=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", ec=ec, fc=fc, lw=lw))
    ax.text(x + w/2, y + h - 2.2, title, ha="center", va="top", fontsize=ts, weight="bold")
    if body: ax.text(x + w/2, y + h - 6.2, body, ha="center", va="top", fontsize=bs, color="#333", linespacing=1.35)
def arrow(x1, y1, x2, y2, c="#444", ls="-", rad=0.0, lw=2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color=c, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"))
ax.text(100, 112, "Design F: joint CT-Mamba + 2.5D refiner, trained end to end (52.97 M trainable parameters)", ha="center", fontsize=18, weight="bold")

# ---------------- top: whole pipeline
ax.text(3, 104, "1. Whole model", fontsize=14, weight="bold", color="#555")
box(3, 80, 18, 20, "Input", "3 noisy\nquarter-dose slices\nz-1, z, z+1\n64x64 patches")
# CT-Mamba container
ax.add_patch(FancyBboxPatch((27, 66), 92, 36, boxstyle="round,pad=0.3,rounding_size=1", ec=GREEN, fc="#F4FBF8", lw=2.5))
ax.text(73, 100, "Stage A: CT-Mamba (unchanged network, 50.8 M, UNFROZEN: trained in F)", ha="center", va="top", fontsize=13, weight="bold", color=GREEN)
box(30, 76, 14, 16, "Lift", "\nconv\n1 -> 32\nchannels", ec=GREEN, fc=GFILL, ts=11.5, bs=10)
box(48, 76, 14, 16, "Wavelet\nsplit", "\n2D DWT\n4 bands", ec=GREEN, fc=GFILL, ts=11.5, bs=10)
for i, (b, d) in enumerate([("LL", "organ shape"), ("LH", "detail"), ("HL", "detail"), ("HH", "detail")]):
    box(65, 90 - i*6.3 - 4, 22, 5.2, "", ec=GREEN, fc=GFILL)
    ax.text(76, 90 - i*6.3 - 1.4, f"{b}: Mamba branch ({d})", ha="center", va="center", fontsize=8.8)
box(90, 76, 13, 16, "Inverse\nwavelet", "\nbands\nback\ntogether", ec=GREEN, fc=GFILL, ts=11.5, bs=10)
box(106, 76, 10, 16, "+ input", "\nlearns a\ncorrection", ec=GREEN, fc=GFILL, ts=11, bs=9.5)
arrow(21, 90, 30, 84); ax.text(23.5, 92, "slice z", fontsize=10, color=GREEN)
for a, b in [(44, 52), (62, 66), (86, 90), (103, 106)]: arrow(a, 84, b, 84)
box(124, 76, 18, 16, "Stage-A image", "\nCT-Mamba's\ndenoised\nslice z", ts=12)
arrow(116, 84, 124, 84)
box(147, 72, 24, 24, "2.5D U-Net refiner", "\n\n(detail below)\n4 input channels:\nz-1, z, z+1,\nStage-A image\n2.1 M params", ec=ORANGE, fc=OFILL, ts=12.5)
arrow(142, 84, 147, 84, c=ORANGE)
arrow(12, 80, 150, 72, c=ORANGE, rad=0.12); ax.text(70, 63.5, "all 3 noisy slices (neighbour information)", fontsize=10.5, color=ORANGE, ha="center")
box(176, 80, 8, 8, "+", ts=16)
arrow(171, 84, 176, 84, c=ORANGE); ax.text(173.5, 86, "correction", fontsize=9, color=ORANGE, ha="center")
arrow(133, 92.5, 180, 88.5, c=GREY, ls="--", rad=-0.42); ax.text(150, 104, "Stage-A image (skip)", fontsize=10, color=GREY, ha="center")
box(187, 78, 11, 12, "Output", "\ndenoised\nslice z", ts=12, bs=10)
arrow(184, 84, 187, 84)

# ---------------- bottom: U-Net detail
ax.text(3, 56, "2. Inside the 2.5D U-Net refiner (ldct/models/ct_mamba_refiner.py, in_channels = 4)", fontsize=14, weight="bold", color="#555")
ax.add_patch(FancyBboxPatch((3, 4), 165, 48, boxstyle="round,pad=0.3,rounding_size=1", ec=ORANGE, fc="#FFF8F5", lw=2.5))
lv = [(64, 32), (32, 64), (16, 128), (8, 256)]
xs_d = [12, 32, 52, 72]; ys = [38, 29, 20, 11]
box(5, 40, 10, 8, "in", "4 ch, 64x64", ts=10.5, bs=9)
for i, ((sz, ch), x, y) in enumerate(zip(lv, xs_d, ys)):
    box(x + 6, y, 14, 9, f"{ch} ch", f"{sz}x{sz}", ec=ORANGE, fc=OFILL, ts=11, bs=9.5)
    if i == 0: arrow(15, 44, x + 6, y + 6, c=ORANGE)
    else: arrow(xs_d[i-1] + 13, ys[i-1] - 0.3, x + 6, y + 4.5, c=ORANGE, rad=0.35); ax.text(xs_d[i-1] + 4, y + 2.5, "max-pool", fontsize=8.5, color="#777")
xs_u = [136, 116, 96]
for j, (x, y, (sz, ch)) in enumerate(zip(xs_u, ys[:3], lv[:3])):
    box(x, y, 14, 9, f"{ch} ch", f"{sz}x{sz}", ec=ORANGE, fc=OFILL, ts=11, bs=9.5)
    arrow(xs_d[j] + 20, y + 4.5, x, y + 4.5, c=BLUE, ls="--")
    ax.text((xs_d[j] + 20 + x)/2, y + 5.6, "skip (concatenate)", fontsize=8.5, color=BLUE, ha="center")
arrow(92, 15.5, 103, 20, c=ORANGE, rad=0.3); ax.text(99, 14, "up", fontsize=8.5, color="#777")
arrow(110, 24.5, 123, 29, c=ORANGE, rad=0.3); ax.text(119, 23, "up", fontsize=8.5, color="#777")
arrow(130, 33.5, 143, 38, c=ORANGE, rad=0.3); ax.text(139, 32, "up", fontsize=8.5, color="#777")
box(153, 36, 12, 12.5, "1x1 conv", "\n-> 1 ch\nZERO init", ec=ORANGE, fc=OFILL, ts=10.5, bs=9)
arrow(150, 42.5, 153, 42.5, c=ORANGE)
ax.text(86, 7, "Each box = 2 x (3x3 conv + GroupNorm + SiLU).  Up = bilinear upsample + 3x3 conv.  "
        "Zero-initialised head: at the start F outputs exactly CT-Mamba's image.", fontsize=10, ha="center", color="#444")

# ---------------- training box
box(171, 10, 27, 42, "3. Training (same as B)", "", ec=BLUE, fc=BFILL, ts=12.5)
ax.text(172.5, 44.5, "Loss on the final output:\n  mean|e| + 4 mean(mask |e|)\n  (tumour pixels count 5x,\n   mask widened 3 px)\n\n50% Mayo + 50% LiTS patches,\n30% centred on a tumour\n\n30,000 iterations, AdamW\n2e-4 -> 1e-6 (cosine)\n\nOne loss trains CT-Mamba\nAND the refiner together.\nMask used only in training.",
        fontsize=9.8, va="top", color="#222", linespacing=1.3)
fig.savefig("/private/tmp/claude-501/s/171676297761/scratchpad/study/f_detail.png", dpi=110)
