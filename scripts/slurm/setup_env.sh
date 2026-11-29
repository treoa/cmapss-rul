#!/bin/bash
# Create the CPU-only environment with uv. Run on a login node.
# usage: CMAPSS_ROOT=/path/for/outputs bash scripts/slurm/setup_env.sh
set -euo pipefail
: "${CMAPSS_ROOT:?set CMAPSS_ROOT to the output directory}"
export UV_CACHE_DIR="$CMAPSS_ROOT/uv_cache"
export UV_PYTHON_INSTALL_DIR="$CMAPSS_ROOT/python"
repo=$(cd "$(dirname "$0")/../.." && pwd)

uv venv --python 3.12 "$CMAPSS_ROOT/env"
python="$CMAPSS_ROOT/env/bin/python"
torch_line=$(grep '^torch==' "$repo/requirements.txt")
uv pip install --python "$python" "$torch_line" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$python" -r <(grep -v '^torch==' "$repo/requirements.txt")
uv pip list --python "$python" 2>/dev/null | grep -E '^(torch|xgboost|numpy|pandas|scikit-learn) '
