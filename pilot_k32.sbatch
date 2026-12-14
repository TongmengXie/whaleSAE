#!/bin/bash
#SBATCH --job-name=wham-k32
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=wham-k32-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load FFmpeg/7.1.1-GCCcore-14.2.0
base=/mnt/autofs/longship-users/wmd548/wham-k32
py="$base/runtime/venv/bin/python"
out="/mnt/scratch/users/$USER/wham-k32/run-$SLURM_JOB_ID"
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/wham-k32-cache-$SLURM_JOB_ID"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export PYTHONPATH="$PWD/vendor/wham/vampnet"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"$py" train_wham_pilot.py "$base/runtime" "$out" --epochs "${EPOCHS:-100}"
"$py" wham_poc.py "$out/config.json" > "$out/validation_metrics.csv"
"$py" analyze_run.py "$out"
