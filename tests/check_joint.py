"""Checks for the joint model (ldct/models/ct_mamba_joint.py) and its training mode. Needs the DGX
(CT-Mamba runs only with CUDA + mamba-ssm).

    python tests/check_joint.py
"""
import os
import sys

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from ldct.config import load_config, resolve   # noqa: E402
from ldct.data import load_input, neighbours, test_set_pairs   # noqa: E402
from ldct.infer import denoise_slice   # noqa: E402
from ldct.models import build_model   # noqa: E402
from ldct.tumour_train import MixedPatches, lits_train_patients   # noqa: E402
import train_tumour   # noqa: E402

failed = []


def check(label, ok):
    print(f"{label}: {bool(ok)}", flush=True)
    if not ok:
        failed.append(label)


dev = torch.device("cuda")
cfg = yaml.safe_load(open(resolve("configs/tumour_train.yaml")))
j, c = cfg["modes"]["joint"], cfg["modes"]["control"]
for k in ("patch", "batch", "accum", "init"):
    check(f"joint uses the control's {k}", j[k] == c[k])

# ---- model + initialisation
model = train_tumour.build("joint", cfg, dev)
mamba = build_model("ct_mamba").to(dev)
mamba.load_state_dict(torch.load(resolve(c["init"]), map_location=dev)["model"])
n_all = sum(p.numel() for p in model.parameters())
params = train_tumour.trainable(model, "joint")
n_train = sum(p.numel() for p in params)
n_mamba = sum(p.numel() for p in train_tumour.trainable(mamba, "control"))
n_ref = sum(p.numel() for p in model.refiner.parameters())
print(f"parameters: all {n_all:,}, trainable {n_train:,} = CT-Mamba {n_mamba:,} + refiner {n_ref:,}")
check("trainable = CT-Mamba denoiser + refiner (loss-side nets excluded)", n_train == n_mamba + n_ref)
check("CT-Mamba part loaded from best_from11.pth", all(torch.equal(a, b) for a, b in
      zip(model.mamba.state_dict().values(), mamba.state_dict().values())))

# ---- untrained joint model == CT-Mamba exactly (zero-initialised refiner head)
x = torch.rand(4, 3, 64, 64, device=dev)
model.eval(); mamba.eval()
with torch.no_grad():
    yj, ym = model(x), mamba(x[:, 1:2])
check("output shape (B, 1, 64, 64)", tuple(yj.shape) == (4, 1, 64, 64))
check("iteration 0: joint output == CT-Mamba(middle slice)", torch.allclose(yj, ym, atol=1e-6))

# ---- gradients reach BOTH parts (the head is zero, so one step first, as in training)
model.train()
opt = torch.optim.AdamW(params, lr=2e-4)
for _ in range(2):
    opt.zero_grad()
    loss = (model(x) - x[:, 1:2]).abs().mean()
    loss.backward()
    g_m = sum(float(p.grad.abs().sum()) for p in model.mamba.net.parameters() if p.grad is not None)
    g_r = sum(float(p.grad.abs().sum()) for p in model.refiner.parameters() if p.grad is not None)
    opt.step()
check("CT-Mamba is NOT frozen: it gets gradients", g_m > 0)
check("the refiner gets gradients", g_r > 0)
check("loss-side nets get no gradients", all(p.grad is None for p in model.nps.parameters()))

# ---- data: identical patch draws to the control, plus the neighbours
split = yaml.safe_load(open(resolve(cfg["lits_split"])))
kw = dict(n_items=100, tumour_share=cfg["tumour_share"], dilate=cfg["dilate"], seed=cfg["seed"],
          locked=[f"lits_{k:03d}" for k in split["test"]], stage_a=False, patch=64)
args = (resolve(cfg["mayo_root"]), cfg["mayo_patients"], resolve(cfg["lits_root"]), lits_train_patients(resolve(cfg["lits_split"])))
dj, dc = MixedPatches(*args, context=1, **kw), MixedPatches(*args, context=0, **kw)
same = True
for i in range(12):
    xj, yj_, mj, _ = dj[i]
    xc, yc, mc, _ = dc[i]
    same &= xj.shape == (3, 64, 64) and torch.equal(xj[1:2], xc) and torch.equal(yj_, yc) and torch.equal(mj, mc)
check("patches 0-11: 3 channels, middle = the control's input, same target and mask", same)

# ---- whole-slice inference the way predict.py runs it (3 noisy slices, 64x64 tiles)
pc = load_config("ct_mamba_joint")
check("inference config: context 1, 64 tiles, stride 32",
      pc["data"]["context"] == 1 and pc["infer"]["patch"] == 64 and pc["infer"]["stride"] == 32)
fresh = build_model("ct_mamba_joint").to(dev)
fresh.mamba.load_state_dict(mamba.state_dict())
pairs = test_set_pairs(pc["data"]["test_sets"]["mayo_L506"])[:2]
lows = neighbours(pairs, 1)[1]
s = torch.from_numpy(load_input(lows))[None].to(dev)
check("slice input has 3 channels", s.shape[1] == 3)
a = denoise_slice(fresh, s, pc)
b = denoise_slice(mamba, s[:, 1:2], load_config("ct_mamba"))
check(f"untrained joint slice == CT-Mamba slice (max diff {float((a - b).abs().max()):.2e})", torch.allclose(a, b, atol=1e-5))

print("ALL CHECKS PASSED" if not failed else f"FAILED: {failed}")
sys.exit(1 if failed else 0)
