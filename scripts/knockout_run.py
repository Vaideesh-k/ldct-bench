"""CT-Mamba diagnostic, part 2: knock-out tests on the TRAINED network (no retraining).

    python scripts/knockout_run.py --n 20          # resumes: finished patches are skipped
    python scripts/knockout_report.py              # tables, plots, report numbers

Reuses the first diagnostic's setup: same model loading (dgx_results/best_from11.pth via
ldct/diagnostic/cpu_scan.py), same 44 liver patches (ldct/diagnostic/patches.py, seed 0), same
real-noise pairs and tumour discs. Here: 20 of the 44 patches (fixed seed 0), -20 HU,
sizes 2/4/6/10/15 mm with real noise, plus the no-noise control for 2 and 10 mm.

Per patch ONE batch of 9 images goes through each variant:
    B = quarter (no tumour), B0 = full (no tumour), A_d = quarter + tumour_d (5 sizes),
    A0_d = full + tumour_d (2 and 10 mm)
so the no-tumour runs B and B0 are computed once per patch per variant, not once per size.

Variants: base (no knock-out); K1-K4 in each placement HV / HVD / low / all; K5_fft, K5_resnet
(Net_low only). Necessity N1-N4: the base run's A outputs rebuilt with one branch output taken
from B instead (exact: the branches don't feed each other, see knockout.swap_output).
Blending control: out' = (1-t) out + t input for the base model, t = 0, 0.1, ..., 1.

Outputs (results/diagnostic/knockout/):
  patches.csv                 the 20 patches used
  knockout.csv                long format: patch, variant, placement, size_mm, noise, metric, value
  netlow_footprints.csv       Part 1: footprint at every stage inside Net_low (and the main stages)
  sanity.md                   base variant vs the first diagnostic (same patches, same numbers)
  cache/gallery_maps.npz      mean footprint maps for the 2 mm gallery (not committed)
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
from ldct.diagnostic.footprint import magnitude, weights, wmean   # noqa: E402
from ldct.diagnostic.knockout import KOS, LOW_STAGES, PLACEMENTS, forward, swap_output   # noqa: E402
from ldct.diagnostic.trace import STAGES   # noqa: E402

WEIGHTS = "dgx_results/best_from11.pth"
SIZES = (2, 4, 6, 10, 15)
CLEAN = (2, 10)
C_HU = -20
HU = 4096.0                          # unit -> HU difference (ldct/data.py: HU range 4096)
WIN = (-160.0, 240.0)                # PSNR / RMSE window
TS = [round(0.1 * i, 1) for i in range(11)]
VARIANTS = [("base", "none", None, (), None)] + \
           [(k, pl, k, PLACEMENTS[pl], None) for k in KOS for pl in PLACEMENTS] + \
           [("K5_fft", "low", None, (), "fft"), ("K5_resnet", "low", None, (), "resnet")]
BRANCHES = [("N1", "cA_output"), ("N2", "H_output"), ("N3", "V_output"), ("N4", "D_output")]
TRACE_KEYS = [k for k, _ in STAGES] + [k for k, _ in LOW_STAGES if k != "cA"]
GAL_KEYS = ["input", "cA"] + [k for k, _ in LOW_STAGES if k != "cA"] + ["H_output", "V_output", "recon", "output"]


def subset(n, seed):
    return sorted(int(i) for i in np.random.default_rng(seed).choice(44, n, replace=False))


def iq(outB, outB0, full_hu):
    """PSNR / RMSE of the no-tumour output against the full-dose patch (window WIN) and the
    noise left in the output: std over the patch of (output of noisy B - output of clean B0)."""
    o = np.clip(outB * HU - 1024.0, *WIN)          # unit -> HU (HU_MIN = -1024)
    g = np.clip(full_hu, *WIN)
    rmse = float(np.sqrt(np.mean((o - g) ** 2)))
    psnr = float(20 * np.log10((WIN[1] - WIN[0]) / rmse))
    return psnr, rmse, float(np.std((outB - outB0) * HU))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/diagnostic/knockout")
    ap.add_argument("--first", default="results/diagnostic/footprints.csv")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "cache"), exist_ok=True)
    dev = a.device if (a.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    model, _ = load_ct_mamba(WEIGHTS, dev)
    net = model.net
    all44, _ = P.choose(44, 0)
    sel = subset(a.n, a.seed)
    with open(os.path.join(a.out, "patches.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["patch", "patient", "slice", "x", "y", "mean_hu", "std_hu"])
        for i in sel:
            sl, x, y, m, s = all44[i]; w.writerow([i, P.RULE["patient"], sl, x, y, round(m, 1), round(s, 1)])
    print(f"device {dev}; {len(sel)} of the 44 patches (seed {a.seed}): {sel}", flush=True)

    # first diagnostic's numbers for the sanity check
    first = {}
    for r in csv.DictReader(open(a.first)):
        if int(r["contrast_hu"]) == C_HU:
            first[(int(r["patch"]), int(r["size_mm"]), r["noise"], r["stage"])] = r

    ko_path, nl_path = os.path.join(a.out, "knockout.csv"), os.path.join(a.out, "netlow_footprints.csv")
    done = set()
    if os.path.exists(ko_path):
        done = {int(r["patch"]) for r in csv.DictReader(open(ko_path))}
    gcache = os.path.join(a.out, "cache", "gallery_maps.npz")
    gal = dict(np.load(gcache)) if (done and os.path.exists(gcache)) else {}
    kof, nlf = open(ko_path, "a", newline=""), open(nl_path, "a", newline="")
    kow, nlw = csv.writer(kof), csv.writer(nlf)
    if not done:
        kow.writerow(["patch", "variant", "placement", "size_mm", "noise", "metric", "value"])
        nlw.writerow(["patch", "size_mm", "noise", "stage", "fp_disc", "fp_interior", "fp_ring", "fp_region", "noise_region"])
    tum = {d: P.tumour(d, C_HU) for d in SIZES}
    M = {d: P.masks(tum[d][1], tum[d][2]) for d in SIZES}
    sanity = []
    T0 = time.time()

    for pi in sel:
        if pi in done:
            continue
        t0 = time.time()
        sl, px, py, _, _ = all44[pi]
        full = P.load("full", sl)[py:py + 64, px:px + 64]
        quarter = P.load("quarter", sl)[py:py + 64, px:px + 64]
        imgs = [quarter, full] + [quarter + tum[d][0] for d in SIZES] + [full + tum[d][0] for d in CLEAN]
        names = ["B", "B0"] + [("noisy", d) for d in SIZES] + [("clean", d) for d in CLEAN]
        x = torch.from_numpy(hu_to_unit(np.stack(imgs)))[:, None].to(dev)
        rows = []

        def kept(o, d, nz):
            i, ref = names.index((nz, d)), (0 if nz == "noisy" else 1)
            diff = ((o[i, 0] - o[ref, 0]) * HU)
            disc = M[d]["disc"]
            return float(diff[disc].mean() / tum[d][0][disc].mean())

        for vname, place, ko, where, k5 in VARIANTS:
            rec = {} if vname == "base" else None
            out, parts = forward(model, x, ko, where, k5, rec=rec)
            o = out.cpu().numpy()
            for nz, ds in (("noisy", SIZES), ("clean", CLEAN)):
                for d in ds:
                    rows.append([pi, vname, place, d, nz, "kept", kept(o, d, nz)])
            psnr, rmse, nstd = iq(o[0, 0], o[1, 0], full)
            rows += [[pi, vname, place, "", "noisy", "psnr", psnr], [pi, vname, place, "", "noisy", "rmse", rmse],
                     [pi, vname, place, "", "noisy", "noise_std", nstd]]
            if vname != "base":
                continue
            # ---- Part 1: footprints at every stage (main + inside Net_low); sanity vs first diagnostic
            noise = {k: magnitude(rec[k][0:1], rec[k][1:2]).cpu() for k in TRACE_KEYS}
            for nz, ds in (("noisy", SIZES), ("clean", CLEAN)):
                for d in ds:
                    i, ref = names.index((nz, d)), (0 if nz == "noisy" else 1)
                    for k in TRACE_KEYS:
                        fp = magnitude(rec[k][i:i + 1], rec[k][ref:ref + 1]).cpu()
                        Wt = {m: weights(M[d][m], fp.shape[-1]) for m in ("disc", "interior", "ring", "region")}
                        v = {m: float(wmean(fp, Wt[m])[0]) for m in Wt}
                        nr = float(wmean(noise[k], Wt["region"])[0]) if nz == "noisy" else ""
                        nlw.writerow([pi, d, nz, k] + [f"{v[m]:.6g}" for m in ("disc", "interior", "ring", "region")] +
                                     [f"{nr:.6g}" if nr != "" else ""])
                        f0 = first.get((pi, d, nz, k))
                        if f0 is not None and f0["fp_region"]:
                            ref_v = float(f0["fp_region"])
                            sanity.append((pi, d, nz, k, ref_v, v["region"], abs(v["region"] - ref_v) / max(abs(ref_v), 1e-12)))
                        if d == 2 and k in GAL_KEYS:
                            key = f"2mm_{nz}_{k}"
                            gal[key] = gal.get(key, 0) + fp[0].numpy()
                    if d == 2:
                        gal[f"count_2mm_{nz}"] = gal.get(f"count_2mm_{nz}", 0) + 1
                    f0 = first.get((pi, d, nz, "output"))
                    if f0 is not None:
                        ref_k = float(f0["hu_kept_disc"]) / float(f0["hu_inserted_disc"])
                        k_now = kept(o, d, nz)
                        sanity.append((pi, d, nz, "kept(output)", ref_k, k_now, abs(k_now - ref_k)))
            # ---- Part 3: blending control, base model only
            inp = x.cpu().numpy()
            for t in TS:
                ob = (1 - t) * o + t * inp
                for nz, ds in (("noisy", SIZES), ("clean", CLEAN)):
                    for d in ds:
                        rows.append([pi, "blend", f"t={t}", d, nz, "kept", kept(ob, d, nz)])
                psnr, rmse, nstd = iq(ob[0, 0], ob[1, 0], full)
                rows += [[pi, "blend", f"t={t}", "", "noisy", "psnr", psnr], [pi, "blend", f"t={t}", "", "noisy", "rmse", rmse],
                         [pi, "blend", f"t={t}", "", "noisy", "noise_std", nstd]]
            # ---- Necessity N1-N4: replace one branch in the A runs by the same branch from B (noisy) / B0 (clean)
            for nname, br in BRANCHES:
                rep = parts[br].clone()
                for j, nm in enumerate(names):
                    if isinstance(nm, tuple):
                        rep[j] = parts[br][0 if nm[0] == "noisy" else 1]
                on = swap_output(model, parts, br, rep).cpu().numpy()
                for nz, ds in (("noisy", SIZES), ("clean", CLEAN)):
                    for d in ds:
                        rows.append([pi, nname, br, d, nz, "kept", kept(on, d, nz)])
            # sanity: the swap path with nothing swapped must reproduce the output exactly
            same = swap_output(model, parts, "H_output", parts["H_output"]).cpu().numpy()
            sanity.append((pi, 0, "-", "compose == forward (max abs, unit)", 0.0, float(np.abs(same - o).max()), float(np.abs(same - o).max())))

        for r in rows:
            kow.writerow(r[:6] + [f"{r[6]:.6g}"])
        kof.flush(); nlf.flush()
        np.savez_compressed(gcache, **gal)
        bad = [s for s in sanity if s[0] == pi and s[6] > (1e-3 if s[3] != "compose == forward (max abs, unit)" else 1e-5)]
        print(f"patch {pi} (slice {sl}): {time.time() - t0:.0f} s; sanity rows {sum(1 for s in sanity if s[0] == pi)}, "
              f"failing {len(bad)}; max kept diff {max(s[6] for s in sanity if s[0] == pi and s[3] == 'kept(output)'):.2e}", flush=True)
        if bad:
            print("SANITY_FAIL", bad[:5], flush=True)
            kof.close(); nlf.close()
            sys.exit(2)
        with open(os.path.join(a.out, "sanity_rows.csv"), "a", newline="") as f:
            csv.writer(f).writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in s] for s in sanity if s[0] == pi])
    kof.close(); nlf.close()
    print(f"RUN_DONE total {time.time() - T0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
