#!/bin/bash
#SBATCH --job-name=wham-interp
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH --output=wham-interp-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR="/tmp/mpl-wham-$SLURM_JOB_ID"
export OPENBLAS_NUM_THREADS=2
/mnt/autofs/longship-users/wmd548/wham-k32/runtime/venv/bin/python visual_autointerp.py /mnt/scratch/users/wmd548/wham-k32/run-38838164 "autointerp/visual-$SLURM_JOB_ID"
