"""Eye-test sheets: can a human see synthetic small liver tumours in real Mayo quarter-dose noise?

Tumour = soft-edged disc, same formula as ldct/diagnostic/patches.py (-20 HU by default), added to
the quarter-dose and full-dose patch at the same place. Patients: L067 only (training patient).
Usage: python3 scripts/eyetest_sheets.py [contrast_HU]   (default -20)
Outputs (results/diagnostic/eyetest/<contrast>HU/):
  size_ladder.png        known tumour at the centre, full vs quarter dose, 2-15 mm
  blind_<d>mm.png        20 quarter-dose patches each, tumour in some of them at a random place
  answer_key.md          which blind patches hold a tumour and where (don't open before scoring)
No model is run here: this only asks what the scan itself shows.
"""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

ROOT = "data/mayo/L067"
PIXEL_MM = 0.7                       # assumed, as in the diagnostic
S = 1.0 / (2 * np.log(9.0))          # 10-90 % edge width = 1 px
C_HU = float(sys.argv[1]) if len(sys.argv) > 1 else -20.0
LEVEL, WIDTH = 130.0, 150.0          # narrow liver window for contrast-enhanced liver: 55..205 HU
LO, HI = LEVEL - WIDTH / 2, LEVEL + WIDTH / 2
SIZES = [2, 4, 6, 10, 15]
OUT = f"results/diagnostic/eyetest/{C_HU:+.0f}HU"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7 + int(abs(C_HU)))   # different layout per contrast


def load(kind, sl):
    return np.load(f"{ROOT}/{kind}/L067_{sl:04d}.npy").astype(np.float32)


def disc(d_mm, cy, cx, c=C_HU, size=64):
    r = d_mm / PIXEL_MM / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    return (c / (1.0 + np.exp(-(r - d) / S))).astype(np.float32)


# liver patches: same rule as the diagnostic (mean 100-170 HU, std < 45, slices 420-520, left half)
cands = []
for f in sorted(glob.glob(f"{ROOT}/full/*.npy")):
    sl = int(f[-8:-4])
    if not 420 <= sl <= 520:
        continue
    a = np.load(f).astype(np.float32)
    w = sliding_window_view(a, (64, 64))[::16, ::16]
    m, s = w.mean((-1, -2)), w.std((-1, -2))
    for y, x in zip(*np.nonzero((m > 100) & (m < 170) & (s < 45))):
        X, Y = int(x * 16), int(y * 16)
        if X + 32 < 256:
            cands.append((sl, Y, X))
order = rng.permutation(len(cands))
picked = []
for i in order:                       # non-overlapping patches; at least 3 slices apart if same place
    sl, Y, X = cands[i]
    if all(abs(sl - s2) >= 3 or abs(Y - y2) >= 64 or abs(X - x2) >= 64 for s2, y2, x2 in picked):
        picked.append(cands[i])
print(f"{len(cands)} candidate windows, {len(picked)} non-overlapping patches")
cache = {}


def patch(kind, p):
    sl, Y, X = p
    if (kind, sl) not in cache:
        cache[(kind, sl)] = load(kind, sl)
    return cache[(kind, sl)][Y:Y + 64, X:X + 64]


def show(ax, img, title=None, mark=None):
    ax.imshow(img, cmap="gray", vmin=LO, vmax=HI, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    if mark is not None:              # small ticks OUTSIDE the tumour, at the patch edges
        cy, cx = mark
        kw = dict(color="red", lw=1.5, clip_on=False)
        ax.plot([cx, cx], [-4, -0.5], **kw); ax.plot([cx, cx], [63.5, 67], **kw)
        ax.plot([-4, -0.5], [cy, cy], **kw); ax.plot([63.5, 67], [cy, cy], **kw)
    ax.set_xlim(-0.5, 63.5); ax.set_ylim(63.5, -0.5)   # ticks must not shrink the image
    if title:
        ax.set_title(title, fontsize=9)


# ---------- 1. size ladder: known tumour at the centre ----------
lad = picked[:3]
fig, axes = plt.subplots(9, 5, figsize=(10, 18.5))
for k, p in enumerate(lad):
    full, quart = patch("full", p), patch("quarter", p)
    for j, dmm in enumerate(SIZES):
        t = disc(dmm, 31.5, 31.5)
        rows = [(full + t, "full dose + tumour"), (quart + t, "quarter dose + tumour"),
                (quart, "quarter dose, NO tumour")]
        for i, (img, lab) in enumerate(rows):
            ax = axes[3 * k + i, j]
            show(ax, img, f"{dmm} mm" if i == 0 else None, mark=(31.5, 31.5) if i < 2 else None)
            if j == 0:
                ax.set_ylabel(f"patch {k+1}\n{lab}", fontsize=8)
fig.suptitle(f"Size ladder: synthetic tumour ({C_HU:+.0f} HU) at the centre (red ticks), real Mayo L067 noise\n"
             f"window {LO:.0f} to {HI:.0f} HU, each patch 64 px = {64*PIXEL_MM:.0f} mm (pixel {PIXEL_MM} mm assumed)",
             fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(f"{OUT}/size_ladder.png", dpi=130)
plt.close(fig)

# ---------- 2. blind sheets ----------
pool = picked[3:]
key = [f"# Answer key: blind eye test (tumour {C_HU:+.0f} HU, window {LO:.0f} to {HI:.0f} HU)\n",
       "Score yourself BEFORE opening this. Position = (row, column) in pixels, 0-63, from the top-left.\n"]
for dmm in [2, 4, 6, 10]:
    n_yes = int(rng.integers(8, 13))
    has = np.array([True] * n_yes + [False] * (20 - n_yes)); rng.shuffle(has)
    idx = rng.choice(len(pool), 20, replace=False)
    fig, axes = plt.subplots(4, 5, figsize=(11, 9.4))
    key.append(f"\n## {dmm} mm: {n_yes} of 20 have a tumour\n\n| patch | tumour? | position (row, col) | slice |\n|---|---|---|---|\n")
    for n in range(20):
        p = pool[idx[n]]
        img = patch("quarter", p).copy()
        pos = "-"
        if has[n]:
            cy, cx = rng.uniform(14, 50, size=2)
            img += disc(dmm, cy, cx)
            pos = f"({cy:.0f}, {cx:.0f})"
        if rng.random() < 0.5:           # flips so repeated anatomy is harder to recognise
            img = img[:, ::-1]
            if has[n]: pos = f"({cy:.0f}, {63 - cx:.0f})"
        ax = axes.flat[n]
        show(ax, img, f"{n+1}")
        key.append(f"| {n+1} | {'YES' if has[n] else 'no'} | {pos} | {p[0]} |\n")
    fig.suptitle(f"Blind test, {dmm} mm: quarter dose only. Which patches contain a darker round spot?\n"
                 f"Some do, some don't. Window {LO:.0f} to {HI:.0f} HU; each patch {64*PIXEL_MM:.0f} mm wide.",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{OUT}/blind_{dmm}mm.png", dpi=120)
    plt.close(fig)
open(f"{OUT}/answer_key.md", "w").write("".join(key))
print("done")
