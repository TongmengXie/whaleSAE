#!/bin/bash
#SBATCH --job-name=wham-codas
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:25:00
#SBATCH --output=wham-codas-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load FFmpeg/7.1.1-GCCcore-14.2.0
export PYTHONPATH="$PWD/vendor/wham/vampnet"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
base=/mnt/autofs/longship-users/wmd548/wham-k32/runtime
"$base/venv/bin/python" whole_coda_screen.py /mnt/scratch/users/wmd548/wham-k32/run-38838164 "$base" assets/mapping/verified "autointerp/codas-$SLURM_JOB_ID"
