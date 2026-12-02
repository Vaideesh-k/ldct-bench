"""Export raw example slices (no labels, no resizing): normal dose, quarter dose, and model outputs.

    python scripts/export_raw_slices.py --slices <dir of report_slices/*.npy> --out docs/report/figures/raw

For every slice k and image n it writes
  L506_<k>_<n>.png        512 x 512, 8-bit grey, soft-tissue window -160..240 HU (what radiologists view)
  L506_<k>_<n>_wide.png   512 x 512, 8-bit grey, wide window -1000..1000 HU
and, with --npy-out, the float32 HU arrays (not for git).
"""
import argparse
import glob
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RENAME = {"full_dose": "1_full_dose", "quarter_dose": "2_quarter_dose", "ct_mamba_control": "3_final_model",
          "ct_mamba_refiner": "4_refiner_2d", "ct_mamba": "5_ct_mamba", "ctformer": "6_ctformer", "corediff": "7_corediff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--npy-out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.npy_out:
        os.makedirs(a.npy_out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.slices, "*_L506_*.npy"))):
        n, k = re.match(r"(.+)_L506_(\d+)\.npy", os.path.basename(f)).groups()
        if n not in RENAME:
            continue
        x = np.load(f)
        assert x.shape == (512, 512), x.shape
        base = f"L506_{k}_{RENAME[n]}"
        plt.imsave(os.path.join(a.out, base + ".png"), np.clip(x, -160, 240), cmap="gray", vmin=-160, vmax=240)
        plt.imsave(os.path.join(a.out, base + "_wide.png"), np.clip(x, -1000, 1000), cmap="gray", vmin=-1000, vmax=1000)
        if a.npy_out:
            shutil.copy(f, os.path.join(a.npy_out, base + "_HU.npy"))
        print(base)


if __name__ == "__main__":
    main()
