#!/bin/bash
#SBATCH --job-name=bj-data-audit
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:35:00
#SBATCH --output=audit-%j.log
set -eu
export MPLCONFIGDIR="$(mktemp -d)" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python3 -B audit.py
