#!/bin/bash
# Submit both experiment stages. Stage 2 waits for stage 1 because it trains the settings
# that stage 1 selected.
# usage: CMAPSS_ROOT=/path/for/outputs bash scripts/slurm/submit.sh [shards]
set -euo pipefail
: "${CMAPSS_ROOT:?set CMAPSS_ROOT to the output directory}"
shards=${1:-6}
mkdir -p "$CMAPSS_ROOT/logs"

first=$(sbatch --parsable --array="0-$((shards - 1))" \
    --output="$CMAPSS_ROOT/logs/stage1-%A_%a.out" \
    --export=ALL,STAGE=1,NUM_SHARDS="$shards",CMAPSS_ROOT="$CMAPSS_ROOT" \
    scripts/slurm/stage.sbatch)
second=$(sbatch --parsable --dependency="afterok:$first" \
    --output="$CMAPSS_ROOT/logs/stage2-%j.out" \
    --export=ALL,STAGE=2,NUM_SHARDS=1,CMAPSS_ROOT="$CMAPSS_ROOT" \
    scripts/slurm/stage.sbatch)
echo "stage 1: $first   stage 2: $second"
