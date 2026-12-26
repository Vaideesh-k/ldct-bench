"""M3 of the post-hoc lesion study: a small learned correction on top of the frozen CT-Mamba.

F(y) = out + k * g([y, out, y - out])        g: 4-layer CNN, ~20k parameters, 3x3 convs
Trained ONLY on the tune split's cached outputs (slices 420-459): for every patch the lesion-absent
pair (quarter, out) and the 18 lesion-present pairs (quarter + lesion, out(quarter + lesion)).
Loss (Lantz et al. 2024 signal promoter, adapted):
  MSE(F(A), full + lesion) + MSE(F(B), full) - lam * < s_hat, F(A) - F(B) >_disc
with s_hat = lesion / ||lesion|| (sign included). Random 48x48 crops + flips/rotations so the
lesion is NOT always at the same place (no position cue). k is the strength knob at test time
(k = 1 is the trained model); the analysis sweeps k and compares against blending at equal noise.
Runs on the CPU (the GPU is busy with the cache run). Saves results/lesion_posthoc/gate.pt
(small, ~80 kB; committed? no: *.pt not committed - weights are re-made by this script).
"""
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldct.lesion import data as D   # noqa: E402

ROOT = "results/lesion_posthoc"
SCALE = 100.0     # HU -> network units


class Gate(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, 1, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, y, out):
        x = torch.cat([y, out, y - out], 1) / SCALE
        return out + self.net(x) * SCALE


def load_pairs(split):
    fs = sorted(glob.glob(f"{ROOT}/cache/{split}_*.npz"))
    Y, O, T = [], [], []
    for f in fs:
        z = np.load(f)
        conds = [tuple(int(v) for v in c) for c in z["conds"]]
        q, full, out = z["quarter"], z["full"], z["out"]
        Y.append(q); O.append(out[0]); T.append(full)
        for ci, (s, c) in enumerate(conds, start=1):
            les = D.lesion(s, c)
            Y.append(q + les); O.append(out[ci]); T.append(full + les)
    k = 1 + len(conds)
    Y, O, T = (torch.tensor(np.stack(a), dtype=torch.float32)[:, None] for a in (Y, O, T))
    return Y, O, T, k


def augment(rng, *xs):
    i, j = rng.integers(0, 17, 2)
    r = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2))
    out = []
    for x in xs:
        x = x[..., i:i + 48, j:j + 48]
        x = torch.rot90(x, r, (-2, -1))
        out.append(torch.flip(x, (-1,)) if fl else x)
    return out


def main(lam=0.05, iters=3000, seed=0, bs=16):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    torch.set_num_threads(4)
    Y, O, T, k = load_pairs("tune")
    n = len(Y) // k
    S = (T - (T.view(n, k, 1, 64, 64)[:, :1].expand(n, k, 1, 64, 64).reshape(-1, 1, 64, 64)))  # lesion images
    g = Gate(); opt = torch.optim.Adam(g.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time()
    for it in range(iters):
        p = torch.from_numpy(rng.integers(0, n, bs))
        c = torch.from_numpy(rng.integers(1, k, bs))
        iA = p * k + c; iB = p * k
        yA, oA, tA, yB, oB, tB, s = augment(rng, Y[iA], O[iA], T[iA], Y[iB], O[iB], T[iB], S[iA])
        FA, FB = g(yA, oA), g(yB, oB)
        mse = ((FA - tA) ** 2).mean() + ((FB - tB) ** 2).mean()
        sh = s / (s.flatten(1).norm(dim=1)[:, None, None, None] + 1e-6)
        promo = (sh * (FA - FB)).flatten(1).sum(1).mean()
        loss = mse / SCALE ** 2 - lam * promo / SCALE
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0 or it == iters - 1:
            print(f"it {it} mse {mse.item():.1f} promo {promo.item():.2f} ({time.time() - t0:.0f} s)", flush=True)
    torch.save(g.state_dict(), f"{ROOT}/gate_lam{lam}.pt")
    print("saved", f"{ROOT}/gate_lam{lam}.pt", sum(p.numel() for p in g.parameters()), "parameters")


if __name__ == "__main__":
    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    main(lam=lam)
