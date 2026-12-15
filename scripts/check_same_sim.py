"""Check that re-made LiTS test inputs are the very simulation the baselines were scored on.

    python scripts/check_same_sim.py <converted root> <stored meta folder>

Compares, per patient, the calibrated I0, the seed, the kept slices and the measured liver noise
(<root>/lits_*/meta.json against <meta folder>/<patient>.json). Exit 1 on any mismatch.
"""
import glob
import json
import os
import sys

root, ref = sys.argv[1:3]
keep = lambda m: (round(m["simulation"]["I0"]), m["simulation"]["seed"], m["kept_slices"],
                  round(m["liver_added_noise_std_hu"]["median"], 2))
metas = sorted(glob.glob(os.path.join(root, "lits_*", "meta.json")))
bad = [p for p in metas if keep(json.load(open(p))) !=
       keep(json.load(open(os.path.join(ref, os.path.basename(os.path.dirname(p)) + ".json"))))]
if not metas or bad:
    print(f"SIM_MISMATCH {bad or 'no patients found'}")
    sys.exit(1)
print(f"{root}: {len(metas)} patients, simulation identical to {ref}")
