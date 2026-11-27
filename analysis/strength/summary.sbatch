#!/bin/bash
#SBATCH --job-name=bj-strength-summary
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=summary-%j.log
set -eu
export MPLCONFIGDIR="$(mktemp -d)" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
exec python3 -B summarize.py
