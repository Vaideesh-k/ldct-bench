#!/bin/bash
# Report for the professor: final model (ct_mamba_control) on Mayo L506 -> node scratch, then every
# input re-scored under each paper's own metric protocol (scripts/paper_protocol.py) + 3 example slices.
#     sbatch slurm/paper_protocol.sbatch
#SBATCH --job-name=paper_prot
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --time=06:00:00
#SBATCH --output=/dgxa_home/se23uari128/ldct-bench/logs/paper_prot_%j.out
#SBATCH --error=/dgxa_home/se23uari128/ldct-bench/logs/paper_prot_%j.err
set -euo pipefail
cd ~/ldct-bench
SCR=${TMPDIR:-/tmp}/ldct_${USER}_${SLURM_JOB_ID}
mkdir -p "$SCR"
trap 'rm -rf "$SCR"' EXIT
echo "host: $(hostname) | date: $(date)"; du -sh ~ | tail -1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ctmamba
python scripts/predict.py --model ct_mamba --run ct_mamba_control --sets mayo_L506 --pred-root "$SCR/pred/ct_mamba_control"
P=runs; D=mayo_L506/L506
python scripts/paper_protocol.py --out results/paper_protocol.json --slices-out results/report_slices \
  --pred ct_mamba=$P/ct_mamba/predictions/$D ctformer=$P/ctformer/predictions/$D \
         corediff=$P/corediff/predictions/$D ct_mamba_control="$SCR/pred/ct_mamba_control/$D"
du -sh ~ | tail -1; echo "done: $(date)"
