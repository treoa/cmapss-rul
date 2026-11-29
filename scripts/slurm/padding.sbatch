#!/bin/bash
#SBATCH --job-name=cmapss-padding
#SBATCH --partition=ZEN4
#SBATCH --qos=nu-zen4
#SBATCH --account=nu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00

# Run after the reproduce experiment, from the repository root:
# sbatch --output=$CMAPSS_ROOT/logs/padding-%j.out scripts/slurm/padding.sbatch
set -euo pipefail
: "${CMAPSS_ROOT:?set CMAPSS_ROOT to the output directory}"
cd "$SLURM_SUBMIT_DIR"
source "$CMAPSS_ROOT/env/bin/activate"
export CMAPSS_DATA_DIR="$CMAPSS_ROOT/data/raw"
export CMAPSS_RUNS_DIR="$CMAPSS_ROOT/runs"
export CMAPSS_CKPT_DIR="$CMAPSS_ROOT/checkpoints"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/padding_study.py
