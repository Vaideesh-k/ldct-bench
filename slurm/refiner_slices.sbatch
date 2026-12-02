#!/bin/bash
# Raw report images: final model (ct_mamba_control) + 2D refiner on 3 liver slices of Mayo L506
# (LDCT_ONLY_SLICES) -> node scratch; only those slices reach results/report_slices.
#     sbatch slurm/refiner_slices.sbatch
#SBATCH --job-name=ref_slices
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --time=01:00:00
#SBATCH --output=/dgxa_home/se23uari128/ldct-bench/logs/ref_slices_%j.out
#SBATCH --error=/dgxa_home/se23uari128/ldct-bench/logs/ref_slices_%j.err
set -euo pipefail
cd ~/ldct-bench
SCR=${TMPDIR:-/tmp}/ldct_${USER}_${SLURM_JOB_ID}; mkdir -p "$SCR"; trap 'rm -rf "$SCR"' EXIT
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ctmamba
export LDCT_ONLY_SLICES=L506_0430,L506_0460,L506_0490
python scripts/predict.py --model ct_mamba --run ct_mamba_control --sets mayo_L506 --pred-root "$SCR/control"
python scripts/predict_refiner.py --run ct_mamba_refiner --sets mayo_L506 --live-check 3 --pred-root "$SCR/refiner"
mkdir -p results/report_slices
for k in 0430 0460 0490; do
  cp "$SCR/control/mayo_L506/L506/L506_$k.npy" "results/report_slices/ct_mamba_control_L506_$k.npy"
  cp "$SCR/refiner/mayo_L506/L506/L506_$k.npy" "results/report_slices/ct_mamba_refiner_L506_$k.npy"
done
ls results/report_slices; du -sh ~ | tail -1; echo "done: $(date)"
