#!/bin/bash
#SBATCH --job-name=wham-rhythm
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:25:00
#SBATCH --output=wham-rhythm-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load FFmpeg/7.1.1-GCCcore-14.2.0
export PYTHONPATH="$PWD/vendor/wham/vampnet:$PWD/.runtime/rhythm-deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
base=/mnt/autofs/longship-users/wmd548/wham-k32/runtime
"$base/venv/bin/python" rhythm_control.py /mnt/scratch/users/wmd548/wham-k32/run-38838164 "$base" /mnt/scratch/users/wmd548/wham-k32/rhythm-sources "autointerp/rhythm-$SLURM_JOB_ID"
