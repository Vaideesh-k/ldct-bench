"""Steps 2-4 of the CT-Mamba diagnostic: where inside CT-Mamba does a small liver tumour get lost?

    python scripts/diagnostic_run.py --n 5          # pilot
    python scripts/diagnostic_run.py --n 28         # full run (resumes: finished patches are skipped)
    python scripts/diagnostic_report.py             # tables, plots, galleries (Step 5)

For every test patch (ldct/diagnostic/patches.py) and every tumour size x contrast, the pair
A (with tumour) / B (without) shares IDENTICAL real Mayo noise; both go through the instrumented
CT-Mamba (ldct/diagnostic/trace.py) and every stage's footprint A - B is measured
(ldct/diagnostic/footprint.py). Also the no-noise pair (A0, B0).

Outputs (results/diagnostic/):
  patches.csv            the chosen patches (patient, slice, x, y, mean HU, std HU)
  patches_overview.png   every chosen patch drawn on its slice (visual check: inside the liver)
  footprints.csv         one row per pair x stage: footprint strength (disc / interior / edge
                         ring / region), the noise level at that stage, signed HU kept (image stages)
  band_shares.csv        one row per pair: each wavelet band's share of the footprint, before
                         and after cleaning
  cache/gallery_maps.npz mean footprint maps for the galleries (not committed)
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldct.data import hu_to_unit   # noqa: E402
from ldct.diagnostic import patches as P   # noqa: E402
from ldct.diagnostic.cpu_scan import load_ct_mamba   # noqa: E402
from ldct.diagnostic.footprint import band_shares, magnitude, weights, wmean   # noqa: E402
from ldct.diagnostic.trace import INNER, STAGES, trace   # noqa: E402

WEIGHTS = "dgx_results/best_from11.pth"
SIZES = (2, 4, 6, 8, 10, 15)
CONTRASTS = (-10, -20, -40)
GALLERY = (2, 4, 10)            # sizes for the galleries, at -20 HU
HU_SCALE = 4096.0               # unit -> HU difference (ldct/data.py: HU range 4096)
KEYS = [k for k, _ in STAGES] + [k for k, _ in INNER]
FIELDS = ["patch", "slice", "x", "y", "size_mm", "contrast_hu", "noise", "stage",
          "fp_disc", "fp_interior", "fp_ring", "fp_region", "noise_region", "hu_kept_disc", "hu_inserted_disc"]


def run_batch(model, xs, dev):
    x = torch.from_numpy(hu_to_unit(np.stack(xs)))[:, None].to(dev)
    return trace(model, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/diagnostic")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "cache"), exist_ok=True)
    dev = a.device if (a.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    model, _ = load_ct_mamba(WEIGHTS, dev)
    print(f"device {dev}; pixel size {P.PIXEL_MM} mm (ASSUMED: no Mayo pixel-spacing metadata on this Mac)", flush=True)

    chosen, n_cand = P.choose(a.n, a.seed)
    with open(os.path.join(a.out, "patches.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["patch", "patient", "slice", "x", "y", "mean_hu", "std_hu"])
        for i, (sl, x, y, m, s) in enumerate(chosen):
            w.writerow([i, P.RULE["patient"], sl, x, y, round(m, 1), round(s, 1)])
    print(f"{len(chosen)} patches chosen from {n_cand} candidates (rule {P.RULE}, seed {a.seed})", flush=True)

    fp_path, bs_path = os.path.join(a.out, "footprints.csv"), os.path.join(a.out, "band_shares.csv")
    done = set()
    if os.path.exists(fp_path):
        with open(fp_path) as f:
            done = {int(r["patch"]) for r in csv.DictReader(f)}
    cache = os.path.join(a.out, "cache", "gallery_maps.npz")
    gal = dict(np.load(cache)) if (done and os.path.exists(cache)) else {}
    new_fp, new_bs = not os.path.exists(fp_path), not os.path.exists(bs_path)
    fpf, bsf = open(fp_path, "a", newline=""), open(bs_path, "a", newline="")
    fpw, bsw = csv.DictWriter(fpf, FIELDS), csv.writer(bsf)
    if new_fp:
        fpw.writeheader()
    if new_bs:
        bsw.writerow(["patch", "size_mm", "contrast_hu", "noise", "when", "measure", "A", "H", "V", "D"])
    wavelet = model.net.wavelet
    tum = {(d, c): P.tumour(d, c) for d in SIZES for c in CONTRASTS}

    for pi, (sl, px, py, _, _) in enumerate(chosen):
        if pi in done:
            continue
        t0 = time.time()
        full = P.load("full", sl)[py:py + 64, px:px + 64]
        quarter = P.load("quarter", sl)[py:py + 64, px:px + 64]
        ref = run_batch(model, [quarter, full], dev)               # B (noisy), B0 (clean)
        B = {k: v[0:1] for k, v in ref.items()}
        B0 = {k: v[1:2] for k, v in ref.items()}
        noise_mag = {k: magnitude(B[k], B0[k]).cpu() for k in KEYS}
        jobs = [(d, c, nz) for d in SIZES for c in CONTRASTS for nz in ("noisy", "clean")]
        for j0 in range(0, len(jobs), a.batch):
            chunk = jobs[j0:j0 + a.batch]
            xs = [(quarter if nz == "noisy" else full) + tum[(d, c)][0] for d, c, nz in chunk]
            S = run_batch(model, xs, dev)
            for bi, (d, c, nz) in enumerate(chunk):
                t, dist, r = tum[(d, c)]
                M = P.masks(dist, r)
                ref_s = B if nz == "noisy" else B0
                for k in KEYS:
                    A_k = S[k][bi:bi + 1]
                    fp = magnitude(A_k, ref_s[k]).cpu()           # (1, H, W)
                    size = fp.shape[-1]
                    W = {m: weights(M[m], size) for m in ("disc", "interior", "ring", "region")}
                    row = {"patch": pi, "slice": sl, "x": px, "y": py, "size_mm": d, "contrast_hu": c, "noise": nz, "stage": k}
                    for m in ("disc", "interior", "ring", "region"):
                        row[f"fp_{m}"] = f"{float(wmean(fp, W[m])[0]):.6g}"
                    row["noise_region"] = f"{float(wmean(noise_mag[k], W['region'])[0]):.6g}" if nz == "noisy" else ""
                    if k in ("input", "output", "pffn"):               # single-channel image stages: signed HU
                        diff = ((A_k - ref_s[k]).cpu()[0, 0] * HU_SCALE).numpy()
                        row["hu_kept_disc"] = f"{float(diff[M['disc']].mean()):.6g}"
                        row["hu_inserted_disc"] = f"{float(t[M['disc']].mean()):.6g}"
                    else:
                        row["hu_kept_disc"] = row["hu_inserted_disc"] = ""
                    fpw.writerow(row)
                    if c == -20 and d in GALLERY:                   # mean footprint maps for the galleries
                        key = f"{d}mm_{nz}_{k}"
                        gal[key] = gal.get(key, 0) + fp[0].numpy()
                        gal[f"count_{d}mm_{nz}"] = gal.get(f"count_{d}mm_{nz}", 0) + (1 if k == "input" else 0)
                for when, (ka, kh, kv, kd) in (("input bands", ("cA", "cH", "cV", "cD")),
                                               ("cleaned bands", ("cA_output", "H_output", "V_output", "D_output"))):
                    dl = [S[kk][bi:bi + 1] - ref_s[kk] for kk in (ka, kh, kv, kd)]
                    reg, whole = band_shares(*dl, wavelet, M["region"])
                    for meas, sh in (("tumour region", reg), ("whole patch", whole)):
                        bsw.writerow([pi, d, c, nz, when, meas] + [round(float(sh[b][0]), 5) for b in "AHVD"])
        fpf.flush(); bsf.flush()
        np.savez_compressed(cache, **gal)
        print(f"patch {pi + 1}/{len(chosen)} (slice {sl}, x {px}, y {py}): {time.time() - t0:.0f} s", flush=True)
    fpf.close(); bsf.close()
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
