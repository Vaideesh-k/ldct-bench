#!/bin/bash
# Evaluation of the joint model after slurm/joint_handover.sbatch stopped the pipeline at the end of
# training. Same model, checkpoint, inference and scoring as slurm/joint_pipeline.sbatch; only the ORDER
# differs so the primary result arrives first: lits_fresh (pre-built by joint_prefresh) -> Mayo L506 ->
# lits (locked 10) -> lits_ext. If no handover happened, the pipeline did everything and this exits.
#     sbatch --dependency=afterany:47108 slurm/joint_eval.sbatch
#SBATCH --job-name=joint_eval
#SBATCH --partition=gpu_student
#SBATCH --nodelist=dgxa
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000
#SBATCH --time=1-00:00:00
#SBATCH --output=/dgxa_home/se23uari128/ldct-bench/logs/joint_eval_%j.out
#SBATCH --error=/dgxa_home/se23uari128/ldct-bench/logs/joint_eval_%j.err
set -euo pipefail
cd ~/ldct-bench
RUN=ct_mamba_joint
PRE=/tmp/ldct_${USER}_prefresh
[ -f "$PRE/best.pth" ] || { echo "NO_HANDOVER: the pipeline evaluated everything itself"; exit 0; }
SCR=${TMPDIR:-/tmp}/ldct_${USER}_${SLURM_JOB_ID}
mkdir -p "$SCR/run"
cleanup() { [ -L runs/$RUN ] && rm runs/$RUN; rm -rf "$SCR"; }
trap cleanup EXIT
echo "host: $(hostname) | date: $(date)"; du -sh ~ | tail -1
rm -rf /tmp/ldct_${USER}_47108                      # the cancelled pipeline's own scratch, if left
[ -L runs/$RUN ] && rm runs/$RUN                    # its stale symlink, if left
[ -e runs/$RUN ] && { echo "runs/$RUN exists and is not a symlink; stop"; exit 4; }
mv "$PRE/best.pth" "$SCR/run/best.pth"
ln -s "$SCR/run" runs/$RUN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ctmamba
mkdir -p results/$RUN

TARGET=$(python -c "import json; print(json.load(open('configs/lits_sim.json'))['target_added_noise_std_hu'])")
convert() {   # split out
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

# ---- 1. primary: fresh set
if [ -f "$PRE/FRESH_READY" ] && python scripts/check_same_sim.py "$PRE/lits_fresh" results/lits_fresh_meta; then
  FR="$PRE/lits_fresh"
else
  FR="$SCR/lits_fresh"; convert configs/lits_fresh_split.json "$FR"
  python scripts/check_same_sim.py "$FR" results/lits_fresh_meta
fi
export LDCT_LITS_FRESH_ROOT="$FR"
one lits_fresh fresh_ configs/lits_fresh_split.json "$FR"
echo "FRESH_DONE $(date)"

# ---- 2. Mayo L506
python scripts/predict.py --model ct_mamba_joint --run $RUN --sets mayo_L506 --pred-root "$SCR/pred/mayo"
python scripts/evaluate.py --model ct_mamba_joint --run $RUN --sets mayo_L506 --pred-root "$SCR/pred/mayo"
rm -rf "$SCR/pred/mayo"
cp runs/$RUN/*.json runs/$RUN/*.csv results/$RUN/ 2>/dev/null || true
echo "PRIMARY_DONE $(date)"
rm -rf "$PRE"

# ---- 3. secondary: locked 10, then the 20-patient set
one lits "" configs/lits_split.json data/lits
export LDCT_LITS_EXT_ROOT="$SCR/lits_ext"
convert configs/lits_ext_split.json "$SCR/lits_ext"
python scripts/check_same_sim.py "$SCR/lits_ext" results/lits_ext_meta
one lits_ext ext_ configs/lits_ext_split.json "$SCR/lits_ext"
du -sh ~ | tail -1; echo "JOINT_EVAL_DONE $(date)"
