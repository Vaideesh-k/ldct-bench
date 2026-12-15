#!/bin/bash
# Build the fresh LiTS test set (configs/lits_fresh_split.json) AHEAD of time, on dgxa's node-local
# /tmp (not home: no quota use), so the joint model can be scored on it as soon as training ends
# (slurm/joint_eval.sbatch). Same conversion call as slurm/joint_pipeline.sbatch; checked against
# the stored simulation meta. CPU only.
#     sbatch slurm/joint_prefresh.sbatch
#SBATCH --job-name=joint_prefresh
#SBATCH --partition=cpu_student
#SBATCH --nodelist=dgxa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --time=06:00:00
#SBATCH --output=/dgxa_home/se23uari128/ldct-bench/logs/joint_prefresh_%j.out
#SBATCH --error=/dgxa_home/se23uari128/ldct-bench/logs/joint_prefresh_%j.err
set -euo pipefail
cd ~/ldct-bench
PRE=/tmp/ldct_${USER}_prefresh
mkdir -p "$PRE"
echo "host: $(hostname) | date: $(date) | TMPDIR=${TMPDIR:-unset} | $(df -h /tmp | tail -1)"; du -sh ~ | tail -1
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ctmamba
TARGET=$(python -c "import json; print(json.load(open('configs/lits_sim.json'))['target_added_noise_std_hu'])")
IDS=$(python -c "import json; print(' '.join(map(str, json.load(open('configs/lits_fresh_split.json'))['test'])))")
echo "convert fresh: $IDS"
python scripts/prep_lits.py --remote --order $IDS --I0 9.167e5 --target-noise "$TARGET" --workers 8 \
    --out "$PRE/lits_fresh" --raw "$PRE/raw" --home "$PRE" --max-used-gb 150
rm -rf "$PRE/raw"
python scripts/check_same_sim.py "$PRE/lits_fresh" results/lits_fresh_meta
touch "$PRE/FRESH_READY"
du -sh "$PRE" | tail -1; du -sh ~ | tail -1; echo "PREFRESH_DONE $(date)"
