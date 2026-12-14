"""Report/slide gallery: example slices of the locked LiTS test set, every input, with tumour outlines.

    python scripts/export_gallery.py --part pick                          -> comma list of slice names
    python scripts/export_gallery.py --part pack --pred-root DIR --out results/gallery

Slice rule (fixed before looking at any output): for each locked test patient that has a tumour, the
slice with the largest tumour area; plus the slice of the largest tumour under 10 mm (make_figures.py).
pack writes one float16 npz per slice: full, quarter, ct_mamba, ctformer, corediff, ct_mamba_control
(HU), gt (tumour mask) and seg_<input> (frozen nnU-Net tumour prediction on that input).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LITS = "data/lits"
INPUTS = ["full", "quarter", "ct_mamba", "ctformer", "corediff", "ct_mamba_control"]


def test_patients():
    return [f"lits_{k:03d}" for k in json.load(open("configs/lits_split.json"))["test"]]


def pick():
    from make_figures import pick_tumour
    names = []
    for pid in test_patients():
        files = sorted(glob.glob(os.path.join(LITS, pid, "mask", "*.npy")))
        area = [int((np.load(f) == 2).sum()) for f in files]
        if max(area) > 0:
            names.append(os.path.basename(files[int(np.argmax(area))])[:-4])
    small = pick_tumour(LITS, test_patients())[2]
    if small not in names:
        names.append(small)
    return names


def pack(pred_root, out):
    from detect_eval import load_volume
    os.makedirs(out, exist_ok=True)
    segs = {}
    for name in pick():
        pid, z = name.rsplit("_", 1)
        z = int(z)
        d = {"gt": (np.load(os.path.join(LITS, pid, "mask", name + ".npy")) == 2)}
        for src in INPUTS:
            if src in ("full", "quarter"):
                p = os.path.join(LITS, pid, src, name + ".npy")
            elif src == "ct_mamba_control":
                p = os.path.join(pred_root, "lits", pid, name + ".npy")
            else:
                p = os.path.join("runs", src, "predictions", "lits", pid, name + ".npy")
            d[src] = np.load(p).astype(np.float16)
            key = (src, pid)
            if key not in segs:
                segs[key] = load_volume(os.path.join("runs/nnunet", f"pred_test_{src}", pid + ".nii.gz")) == 2
            d["seg_" + src] = segs[key][z]
        np.savez_compressed(os.path.join(out, name + ".npz"), **d)
        print(name, int(d["gt"].sum()), "tumour px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["pick", "pack"], required=True)
    ap.add_argument("--pred-root")
    ap.add_argument("--out", default="results/gallery")
    a = ap.parse_args()
    if a.part == "pick":
        print(",".join(pick()))
    else:
        pack(a.pred_root, a.out)
