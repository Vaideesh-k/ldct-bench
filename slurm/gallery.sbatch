#!/bin/bash
# Report gallery: final model on the chosen locked-test LiTS slices, packed with all other inputs
# and nnU-Net outlines into results/gallery/*.npz (small; not for git).
#     sbatch slurm/gallery.sbatch
#SBATCH --job-name=gallery
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --time=01:00:00
#SBATCH --output=/dgxa_home/se23uari128/ldct-bench/logs/gallery_%j.out
#SBATCH --error=/dgxa_home/se23uari128/ldct-bench/logs/gallery_%j.err
set -euo pipefail
cd ~/ldct-bench
SCR=${TMPDIR:-/tmp}/ldct_${USER}_${SLURM_JOB_ID}; mkdir -p "$SCR"; trap 'rm -rf "$SCR"' EXIT
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ctmamba
du -sh ~ | tail -1
export LDCT_ONLY_SLICES=$(python scripts/export_gallery.py --part pick)
echo "slices: $LDCT_ONLY_SLICES"
python scripts/predict.py --model ct_mamba --run ct_mamba_control --sets lits --pred-root "$SCR/control"
unset LDCT_ONLY_SLICES
python scripts/export_gallery.py --part pack --pred-root "$SCR/control" --out results/gallery
du -sh results/gallery ~ | tail -2; echo "done: $(date)"
