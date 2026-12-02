"""Re-score Mayo L506 under each paper's OWN metric protocol, so our numbers can sit next to theirs.

    python scripts/paper_protocol.py --pred <name>=<dir> ... --out results/paper_protocol.json \
        [--slices-out results/report_slices --keep 0150,0250,0350]

Protocols (read from the official code in third_party/):
  ours      clip [-160, 240] HU, data range 400            (ldct/metrics.py; also CTformer solver.py)
  ct_mamba  no clipping, HU + 1024, data range 4096        (CT-Mamba Predict.py)
  corediff  clip [-1000, 1000] HU, data range = full-dose max - min of the slice (CoreDiff corediff.py)
SSIM: Gaussian 11x11, sigma 1.5 (pytorch-ssim, used by all three papers). RMSE in HU after the clipping.
Predictions are float HU .npy files named like the data (L506_0000.npy); full/quarter come from data/mayo/L506.
"""
import argparse
import glob
import json
import os

import numpy as np
from skimage.metrics import structural_similarity


def ssim(a, b, rng):
    return structural_similarity(b, a, data_range=rng, gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False, win_size=11)


def protocols(pred, full):
    out = {}
    for name, lo, hi in (("ours", -160, 240), ("corediff", -1000, 1000)):
        p, f = np.clip(pred, lo, hi), np.clip(full, lo, hi)
        rng = (hi - lo) if name == "ours" else float(f.max() - f.min())
        mse = np.mean((p - f) ** 2)
        out[name] = (10 * np.log10(rng ** 2 / mse), ssim(p, f, rng), np.sqrt(mse))
    p, f = pred + 1024.0, full + 1024.0
    mse = np.mean((p - f) ** 2)
    out["ct_mamba"] = (10 * np.log10(4096.0 ** 2 / mse), ssim(p, f, 4096.0), np.sqrt(mse))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/mayo/L506")
    ap.add_argument("--pred", nargs="+", required=True, help="name=dir pairs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--slices-out")
    ap.add_argument("--keep", default="0150,0250,0350")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.data, "full", "*.npy")))
    srcs = {"quarter_dose": os.path.join(args.data, "quarter")}
    srcs.update(dict(p.split("=", 1) for p in args.pred))
    keep = [f"L506_{k}.npy" for k in args.keep.split(",")]
    if args.slices_out:
        os.makedirs(args.slices_out, exist_ok=True)
    res = {}
    for name, d in srcs.items():
        acc = {k: [] for k in ("ours", "ct_mamba", "corediff")}
        for f in files:
            b = os.path.basename(f)
            full = np.load(f).astype(np.float64)
            pred = np.load(os.path.join(d, b)).astype(np.float64)
            for k, v in protocols(pred, full).items():
                acc[k].append(v)
            if args.slices_out and b in keep:
                np.save(os.path.join(args.slices_out, f"{name}_{b}"), pred.astype(np.float32))
                if name == "quarter_dose":
                    np.save(os.path.join(args.slices_out, f"full_dose_{b}"), full.astype(np.float32))
        res[name] = {k: dict(zip(("psnr", "ssim", "rmse"), map(float, np.mean(v, axis=0))), slices=len(v))
                     for k, v in acc.items()}
        print(name, {k: [round(x, 4) for x in (r["psnr"], r["ssim"], r["rmse"])] for k, r in res[name].items()}, flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
