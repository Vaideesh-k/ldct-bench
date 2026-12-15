#!/bin/bash
# Waits on dgxa for the joint pipeline (job $JOB, default 47108) to finish TRAINING, copies its final
# fp32 best.pth from the job's node scratch to /tmp/ldct_$USER_prefresh, and only then cancels that job,
# so slurm/joint_eval.sbatch can score the fresh set first (results before 10 am). If the copy cannot
# be verified, nothing is cancelled and the pipeline simply continues with its own evaluation.
#     sbatch --export=ALL,JOB=47108 slurm/joint_handover.sbatch
#SBATCH --job-name=joint_handover
#SBATCH --partition=cpu_student
#SBATCH --nodelist=dgxa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000
#SBATCH --time=1-00:00:00
#SBATCH --output=/dgxa_home/se23uari128/ldct-bench/logs/joint_handover_%j.out
#SBATCH --error=/dgxa_home/se23uari128/ldct-bench/logs/joint_handover_%j.err
set -uo pipefail
cd ~/ldct-bench
JOB=${JOB:-47108}
LOG=logs/joint_pipe_$JOB.out
SRC=/tmp/ldct_${USER}_$JOB/runs/main/best.pth
PRE=/tmp/ldct_${USER}_prefresh
mkdir -p "$PRE"
echo "host: $(hostname) | date: $(date) | waiting for TRAIN_DONE in $LOG"
until grep -q "^TRAIN_DONE" "$LOG"; do
  squeue -h -j "$JOB" | grep -q . || { echo "JOB_GONE before TRAIN_DONE: nothing to do"; exit 2; }
  sleep 20
done
echo "TRAIN_DONE seen $(date)"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ctmamba
if cp "$SRC" "$PRE/best.pth.tmp" && python - "$PRE/best.pth.tmp" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu")
assert ck["iteration"] > 0 and all(v.dtype != torch.float16 for v in ck["model"].values() if v.is_floating_point())
print("copied best.pth: iteration", ck["iteration"], "window loss", ck["train_loss"])
PY
then
  mv "$PRE/best.pth.tmp" "$PRE/best.pth"
  scancel "$JOB" && echo "HANDOVER_DONE: cancelled $JOB after training $(date)"
else
  rm -f "$PRE/best.pth.tmp"; echo "HANDOVER_FAILED: $JOB left running to do its own evaluation"
fi
