#!/bin/bash
# Joint model (CT-Mamba unfrozen + 2.5D refiner, end to end; docs/success_criteria_joint.md) in ONE
# GPU job, everything large on node-local scratch (home is at ~41 GB of 50; only small files and an
# fp16 best.pth reach it):
#   0. checks (tests/check_joint.py) + smoke run (40 iterations)
#   1. train ct_mamba_joint: the control's exact setup, 30,000 iterations
#   2. primary: Mayo L506 + lits_fresh (converted to scratch); then secondary: lits (locked 10) + lits_ext
# Baseline and control results on every set already exist (results/detect_*); they are not re-run.
#     sbatch slurm/joint_pipeline.sbatch
#SBATCH --job-name=joint_pipe
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000
#SBATCH --time=4-00:00:00
#SBATCH --output=/dgxa_home/se23uari128/ldct-bench/logs/joint_pipe_%j.out
#SBATCH --error=/dgxa_home/se23uari128/ldct-bench/logs/joint_pipe_%j.err
set -euo pipefail
cd ~/ldct-bench
RUN=ct_mamba_joint
SCR=${TMPDIR:-/tmp}/ldct_${USER}_${SLURM_JOB_ID}
mkdir -p "$SCR"
cleanup() { for l in runs/$RUN runs/${RUN}_smoke; do [ -L "$l" ] && rm "$l"; done; rm -rf "$SCR"; }
trap cleanup EXIT
free_gb=$(df --output=avail -BG "$SCR" | tail -1 | tr -dc 0-9)
echo "host: $(hostname) | date: $(date) | scratch $SCR (${free_gb} GB free)"; du -sh ~ | tail -1
[ "$free_gb" -ge 60 ] || { echo "SCRATCH_STOP: only ${free_gb} GB free on the node"; exit 3; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LDCT_LITS_FRESH_ROOT="$SCR/lits_fresh" LDCT_LITS_EXT_ROOT="$SCR/lits_ext"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ctmamba

# training run lives on scratch: runs/<run> is a symlink there for the job's lifetime
[ -e runs/$RUN ] && { echo "runs/$RUN exists; not overwriting"; exit 4; }
mkdir -p "$SCR/runs/main" "$SCR/runs/smoke" results/$RUN
ln -s "$SCR/runs/main" runs/$RUN
ln -s "$SCR/runs/smoke" runs/${RUN}_smoke

# ---- 0. checks + smoke
python tests/check_joint.py
python scripts/train_tumour.py --mode joint --run $RUN --smoke
python tests/check_infer.py | tail -1
echo "SMOKE_DONE $(date)"

# ---- 1. train
python scripts/train_tumour.py --mode joint --run $RUN
cp runs/$RUN/train_log.csv results/$RUN/train_log.csv
python - <<'PY'
import torch
ck = torch.load("runs/ct_mamba_joint/best.pth", map_location="cpu")
ck["model"] = {k: (v.half() if v.is_floating_point() else v) for k, v in ck["model"].items()}
torch.save(ck, "results/ct_mamba_joint/best_fp16.pth")
print("best.pth: iteration", ck["iteration"], "window loss", ck["train_loss"])
PY
du -sh ~ | tail -1; echo "TRAIN_DONE $(date)"

# ---- 2. evaluation
TARGET=$(python -c "import json; print(json.load(open('configs/lits_sim.json'))['target_added_noise_std_hu'])")
convert() {   # split out  (same call as slurm/edge_pipeline.sbatch)
  local ids; ids=$(python -c "import json,sys; print(' '.join(map(str, json.load(open(sys.argv[1]))['test'])))" "$1")
  echo "convert $1: $ids"
  python scripts/prep_lits.py --remote --order $ids --I0 9.167e5 --target-noise "$TARGET" --workers 16 \
      --out "$2" --raw "$SCR/raw" --home "$SCR" --max-used-gb 150
  rm -rf "$SCR/raw"
}
detect() {   # set tag split lits-root run
  conda deactivate
  LITS="$4" SPLIT="$3" TAG="$2" PRED_ROOT="$SCR/pred" SETNAME="$1" NNWORK="$SCR/nn" bash slurm/detect_all.sbatch $5
  source ~/miniforge3/etc/profile.d/conda.sh; conda activate ctmamba
  rm -rf "$SCR/nn"; du -sh ~ | tail -1
}
same_sim() {   # converted root, stored meta folder: same I0, seed, slices and measured liver noise per patient
  python - "$1" "$2" <<'PY'
import glob, json, os, sys
root, ref = sys.argv[1:]
keep = lambda m: (round(m["simulation"]["I0"]), m["simulation"]["seed"], m["kept_slices"], round(m["liver_added_noise_std_hu"]["median"], 2))
bad = [p for p in sorted(glob.glob(os.path.join(root, "lits_*", "meta.json")))
       if keep(json.load(open(p))) != keep(json.load(open(os.path.join(ref, os.path.basename(os.path.dirname(p)) + ".json"))))]
print(f"{root}: simulation identical to {ref}" if not bad else f"SIM_MISMATCH {bad}")
sys.exit(1 if bad else 0)
PY
}
one() {   # set tag split lits-root
  if [ ! -f "results/detect_$2$RUN.json" ]; then
    python scripts/predict.py --model ct_mamba_joint --run $RUN --sets "$1" --pred-root "$SCR/pred/$RUN"
    python scripts/evaluate.py --model ct_mamba_joint --run $RUN --sets "$1" --pred-root "$SCR/pred/$RUN"
    detect "$1" "$2" "$3" "$4" $RUN
  fi
  rm -rf "$SCR/pred/$RUN"
  cp runs/$RUN/*.json runs/$RUN/*.csv results/$RUN/ 2>/dev/null || true
  echo "DONE $1 $(date)"
}

python scripts/predict.py --model ct_mamba_joint --run $RUN --sets mayo_L506 --pred-root "$SCR/pred/mayo"
python scripts/evaluate.py --model ct_mamba_joint --run $RUN --sets mayo_L506 --pred-root "$SCR/pred/mayo"
rm -rf "$SCR/pred/mayo"
convert configs/lits_fresh_split.json "$SCR/lits_fresh"
same_sim "$SCR/lits_fresh" results/lits_fresh_meta   # the very simulation the baselines were scored on
one lits_fresh fresh_ configs/lits_fresh_split.json "$SCR/lits_fresh"
rm -rf "$SCR/lits_fresh"
echo "PRIMARY_DONE $(date)"

one lits "" configs/lits_split.json data/lits
convert configs/lits_ext_split.json "$SCR/lits_ext"
same_sim "$SCR/lits_ext" results/lits_ext_meta
one lits_ext ext_ configs/lits_ext_split.json "$SCR/lits_ext"
du -sh ~ | tail -1; echo "JOINT_PIPELINE_DONE $(date)"
