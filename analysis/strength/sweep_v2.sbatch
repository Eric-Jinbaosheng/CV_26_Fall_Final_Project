#!/bin/bash
#SBATCH --job-name=bj-b3-strength
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --array=0-4
#SBATCH --output=sweep-%A_%a.log
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
exec python3 -B sweep_v2.py "$SLURM_ARRAY_TASK_ID"
