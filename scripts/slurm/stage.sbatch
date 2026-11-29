#!/bin/bash
#SBATCH --job-name=cmapss
#SBATCH --partition=ZEN4
#SBATCH --qos=nu-zen4
#SBATCH --account=nu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=08:00:00

# Submitted by scripts/slurm/submit.sh, which sets STAGE, NUM_SHARDS and CMAPSS_ROOT.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$CMAPSS_ROOT/env/bin/activate"
export CMAPSS_DATA_DIR="$CMAPSS_ROOT/data/raw"
export CMAPSS_RUNS_DIR="$CMAPSS_ROOT/runs"
export CMAPSS_CKPT_DIR="$CMAPSS_ROOT/checkpoints"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/run.py --stage "$STAGE" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
    --num-shards "$NUM_SHARDS" --workers "$SLURM_CPUS_PER_TASK"
