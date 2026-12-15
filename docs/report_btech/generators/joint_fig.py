import sys
sys.argv = ["x"]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
exec(open("/private/tmp/claude-501/s/171676297761/scratchpad/study/figs.py").read().split("# 1. Haar wavelet")[0])
fig, ax = plt.subplots(figsize=(16, 6)); ax.set_xlim(0, 16); ax.set_ylim(0, 6); ax.axis("off")
box(ax, 0.2, 3.9, 2.6, 1.6, "Noisy slices", "quarter dose\nz-1, z, z+1")
box(ax, 3.6, 3.9, 3.0, 1.6, "CT-Mamba", "TRAINED (unfrozen)\n50.8 M params\nsees slice z", GN, "#e2f5ec")
box(ax, 3.6, 0.5, 3.0, 1.8, "Stage-A image", "CT-Mamba output\nfor slice z")
box(ax, 7.6, 1.6, 4.2, 3.0, "2.5D U-Net refiner", "input: z-1, z, z+1 + Stage A\n4 levels 32/64/128/256 ch\n2.1 M params\nlast layer starts at ZERO\nTRAINED together", OR, "#fde8df")
box(ax, 12.6, 2.0, 1.2, 2.2, "+", "", GR)
box(ax, 14.3, 2.0, 1.5, 2.2, "Output", "Stage A\n+ correction")
arrow(ax, 2.8, 4.7, 3.6, 4.7); arrow(ax, 5.1, 3.9, 5.1, 2.3)
arrow(ax, 1.5, 3.9, 7.6, 3.6, c=OR); ax.text(2.0, 3.45, "neighbour slices", color=OR, fontsize=10)
arrow(ax, 6.6, 1.4, 7.6, 2.4, c=OR)
arrow(ax, 11.8, 3.1, 12.6, 3.1); arrow(ax, 13.8, 3.1, 14.3, 3.1)
ax.annotate("", (13.2, 2.0), (6.6, 0.9), arrowprops=dict(arrowstyle="-|>", color="#888", lw=1.5, ls="--", connectionstyle="arc3,rad=0.15"))
ax.text(10.5, 0.35, "one tumour-weighted loss on the output trains BOTH parts end to end  ·  52.97 M trainable parameters", fontsize=10.5, color="#555", ha="center")
ax.set_title("In progress: joint architecture. CT-Mamba is no longer frozen, so it can learn to keep tumours while the 2.5D refiner adds neighbour-slice detail",
             weight="bold", fontsize=12.5)
fig.savefig(OUT + "f_joint.png", dpi=150, bbox_inches="tight"); plt.close(fig)
