"""Paired per-tumour Dice on lits_fresh: final model (ct_mamba_control) minus each other input.
    cd scripts && python control_paired.py --results ../results --out ../results/control_paired_fresh.json"""
import argparse, json
import numpy as np
from final_stats import load_detect, paired
ap = argparse.ArgumentParser(); ap.add_argument("--results"); ap.add_argument("--out"); a = ap.parse_args()
rng = np.random.default_rng(0)
C = load_detect(a.results, "fresh_ct_mamba_control")
out = {}
for o in ["ct_mamba", "ctformer", "corediff", "ct_mamba_refiner", "ct_mamba_refiner25d", "full", "quarter"]:
    D = load_detect(a.results, f"fresh_{o}")
    assert D["key"] == C["key"]
    out[o] = paired(C["dice"], D["dice"], rng); print(o, out[o])
json.dump(out, open(a.out, "w"), indent=1)
