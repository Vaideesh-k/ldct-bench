"""CT-Mamba diagnostic, part 3: does a BAND keep-gate beat plain blending? (no retraining)

    python scripts/bandgate_run.py            # all 44 patches of part 1
    python scripts/bandgate_report.py

Same model, patches, noise pairs and tumours as parts 1-2 (-20 HU; 2/4/6/10/15 mm noisy, 2 and
10 mm no-noise). Per patch ONE normal forward pass of 9 images; every variant below is built from
it, for t = 0, 0.1, ..., 1:

  blend       whole image:   out' = (1-t) out + t in                      (the control, as in part 2)
  img_HV      image-level band blend: one-level Haar DWT of output and input; the H and V detail
              bands of the output are blended toward the input's, (1-t) out_band + t in_band; the
              other bands keep the output's; inverse DWT
  img_HVD     same, H, V and D bands
  img_A       same, only the low-frequency (A) band
  gate_HV     inside the network: Net_H and Net_V outputs scaled by (1-t) before the inverse DWT
              (a gate that turns those branches' corrections down), rest of the forward unchanged
  gate_low    Net_low's output scaled by (1-t)
  gate_all    all four branch outputs scaled by (1-t)

Outputs (results/diagnostic/bandgate/): bandgate.csv (patch, variant, placement="t=..", size_mm,
noise, metric, value), sanity.md
"""
import csv
import os
import sys
import time

import numpy as np
import ptwt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldct.data import hu_to_unit   # noqa: E402
from ldct.diagnostic import patches as P   # noqa: E402
from ldct.diagnostic.cpu_scan import load_ct_mamba   # noqa: E402
from ldct.diagnostic.knockout import compose, forward   # noqa: E402

WEIGHTS = "dgx_results/best_from11.pth"
SIZES = (2, 4, 6, 10, 15)
CLEAN = (2, 10)
C_HU = -20
HU = 4096.0
WIN = (-160.0, 240.0)
TS = [round(0.1 * i, 1) for i in range(11)]
OUT = "results/diagnostic/bandgate"


def iq(outB, outB0, full_hu):
    o = np.clip(outB * HU - 1024.0, *WIN)
    g = np.clip(full_hu, *WIN)
    rmse = float(np.sqrt(np.mean((o - g) ** 2)))
    return float(20 * np.log10((WIN[1] - WIN[0]) / rmse)), rmse, float(np.std((outB - outB0) * HU))


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _ = load_ct_mamba(WEIGHTS, dev)
    net = model.net
    chosen, _ = P.choose(44, 0)
    first = {}
    for r in csv.DictReader(open("results/diagnostic/footprints.csv")):
        if int(r["contrast_hu"]) == C_HU and r["stage"] == "output":
            first[(int(r["patch"]), int(r["size_mm"]), r["noise"])] = float(r["hu_kept_disc"]) / float(r["hu_inserted_disc"])
    tum = {d: P.tumour(d, C_HU) for d in SIZES}
    disc = {d: P.masks(tum[d][1], tum[d][2])["disc"] for d in SIZES}
    names = ["B", "B0"] + [("noisy", d) for d in SIZES] + [("clean", d) for d in CLEAN]
    f = open(os.path.join(OUT, "bandgate.csv"), "w", newline="")
    w = csv.writer(f)
    w.writerow(["patch", "variant", "placement", "size_mm", "noise", "metric", "value"])
    san_k, san_c = [], []
    T0 = time.time()
    for pi, (sl, px, py, _, _) in enumerate(chosen):
        full = P.load("full", sl)[py:py + 64, px:px + 64]
        quarter = P.load("quarter", sl)[py:py + 64, px:px + 64]
        imgs = [quarter, full] + [quarter + tum[d][0] for d in SIZES] + [full + tum[d][0] for d in CLEAN]
        x = torch.from_numpy(hu_to_unit(np.stack(imgs)))[:, None].to(dev)
        with torch.no_grad():
            out, parts = forward(model, x)
            iA, (iH, iV, iD) = ptwt.wavedec2(x, net.wavelet, level=1)
            oA, (oH, oV, oD) = ptwt.wavedec2(out, net.wavelet, level=1)

        def emit(variant, t, o):
            o = o.cpu().numpy() if torch.is_tensor(o) else o
            for nz, ds in (("noisy", SIZES), ("clean", CLEAN)):
                for d in ds:
                    i, ref = names.index((nz, d)), (0 if nz == "noisy" else 1)
                    k = float(((o[i, 0] - o[ref, 0]) * HU)[disc[d]].mean() / tum[d][0][disc[d]].mean())
                    w.writerow([pi, variant, f"t={t}", d, nz, "kept", f"{k:.6g}"])
                    if variant == "base":
                        if (pi, d, nz) in first:
                            san_k.append(abs(k - first[(pi, d, nz)]))
            ps, rm, ns = iq(o[0, 0], o[1, 0], full)
            for m, v in (("psnr", ps), ("rmse", rm), ("noise_std", ns)):
                w.writerow([pi, variant, f"t={t}", "", "noisy", m, f"{v:.6g}"])

        emit("base", 0.0, out)
        with torch.no_grad():
            for t in TS:
                mix = lambda a, b: (1 - t) * a + t * b
                emit("blend", t, mix(out, x))
                emit("img_HV", t, ptwt.waverec2((oA, (mix(oH, iH), mix(oV, iV), oD)), net.wavelet))
                emit("img_HVD", t, ptwt.waverec2((oA, (mix(oH, iH), mix(oV, iV), mix(oD, iD))), net.wavelet))
                emit("img_A", t, ptwt.waverec2((mix(oA, iA), (oH, oV, oD)), net.wavelet))
                g = 1 - t
                p = parts
                for name, sA, sH, sV, sD in (("gate_HV", 1, g, g, 1), ("gate_low", g, 1, 1, 1), ("gate_all", g, g, g, g)):
                    o2 = compose(net, p["input"], p["pfen"], sA * p["cA_output"], sH * p["H_output"], sV * p["V_output"], sD * p["D_output"])
                    if t == 0:
                        san_c.append(float((o2 - out).abs().max()))
                    emit(name, t, o2)
        f.flush()
        if pi % 11 == 10:
            print(f"patch {pi + 1}/44 {time.time() - T0:.0f} s", flush=True)
    f.close()
    ok = max(san_k) < 1e-3 and max(san_c) < 1e-5
    open(os.path.join(OUT, "sanity.md"), "w").write(
        "# Band keep-gate test: sanity check\n\n"
        f"- unmodified output vs part 1, contrast kept ({len(san_k)} comparisons, 44 patches): max abs difference {max(san_k):.1e} (limit 1e-3)\n"
        f"- gate variants at t = 0 vs the normal forward: max abs difference {max(san_c):.1e} in unit space (limit 1e-5)\n"
        f"- whole run: {time.time() - T0:.0f} s on {dev}\n- result: **{'PASS' if ok else 'FAIL'}**\n")
    print("SANITY", "PASS" if ok else "FAIL", max(san_k), max(san_c), f"total {time.time() - T0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
