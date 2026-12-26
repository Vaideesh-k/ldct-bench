"""Step 1 of the post-hoc lesion study: run CT-Mamba once on every image the study needs and cache
the outputs (results/lesion_posthoc/cache/, not committed).

Per patch (tune and test splits, see ldct/lesion/data.py):
  B  = quarter dose                      (lesion absent)
  A  = quarter + lesion, 6 sizes x 3 contrasts
  SOS (M2) for rho in RHOS, only for B and the primary conditions (2, 3, 4 mm at -20 HU):
       f(y + rho * f(y))
Outputs stored in HU. Resumable: patches already in the cache are skipped.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldct.data import hu_to_unit, unit_to_hu   # noqa: E402

from ldct.diagnostic.cpu_scan import load_ct_mamba   # noqa: E402
from ldct.lesion import data as D   # noqa: E402

WEIGHTS = "dgx_results/best_from11.pth"
OUT = "results/lesion_posthoc/cache"
RHOS = (0.5, 1.0)
PRIMARY = [(2, -20), (3, -20), (4, -20)]
BATCH = 8           # fastest on the M1 (1.5 s/patch); batch 16 thrashes memory (6.7 s/patch), a batch-32 run differed by up to 0.06 (unit) in one check, not followed up


def denoise(model, dev, imgs_hu):
    outs = []
    for i in range(0, len(imgs_hu), BATCH):
        x = torch.from_numpy(hu_to_unit(np.stack(imgs_hu[i:i + BATCH]))[:, None].astype(np.float32)).to(dev)
        with torch.no_grad():
            o = model(x)
        outs.append(unit_to_hu(o[:, 0].float().cpu().numpy()))
    return np.concatenate(outs).astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    model, _ = load_ct_mamba(WEIGHTS, "mps")
    dev = next(model.parameters()).device

    conds = [(s, c) for s in D.SIZES_MM for c in D.CONTRASTS]
    T0 = time.time()
    for split in ("tune", "test"):
        pts = D.choose_split(split)
        np.savetxt(f"{OUT}/../patches_{split}.csv", np.array(pts), fmt="%d", delimiter=",", header="slice,x,y")
        for k, (sl, x, y) in enumerate(pts):
            fn = f"{OUT}/{split}_{sl:04d}_{x:03d}_{y:03d}.npz"
            if os.path.exists(fn):
                continue
            full, quarter = D.load_patch(sl, x, y)
            imgs = [quarter] + [quarter + D.lesion(s, c) for s, c in conds]
            out = denoise(model, dev, imgs)
            prim_idx = [0] + [1 + conds.index(pc) for pc in PRIMARY]
            sos_in = [imgs[i] + rho * out[i] for rho in RHOS for i in prim_idx]
            sos_out = denoise(model, dev, sos_in)
            np.savez_compressed(fn, full=full, quarter=quarter, out=out, sos=sos_out,
                                conds=np.array(conds), prim_idx=np.array(prim_idx), rhos=np.array(RHOS))
            print(f"{split} {k + 1}/{len(pts)} slice {sl} ({time.time() - T0:.0f} s)", flush=True)
    print("DONE", f"{time.time() - T0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
