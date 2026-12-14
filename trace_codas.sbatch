#!/bin/bash
#SBATCH --job-name=wham-trace
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:25:00
#SBATCH --output=wham-trace-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load FFmpeg/7.1.1-GCCcore-14.2.0
export PYTHONPATH="$PWD/vendor/wham/vampnet:$PWD/.runtime/rhythm-deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
base=/mnt/autofs/longship-users/wmd548/wham-k32/runtime
"$base/venv/bin/python" trace_codas.py prepare "$base" /mnt/scratch/users/wmd548/wham-k32/run-38838164
