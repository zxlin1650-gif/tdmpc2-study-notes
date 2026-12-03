#!/usr/bin/env bash
# Usage: source scripts/activate_env.sh
set -euo pipefail

CONDA_SH="${CONDA_SH:-/base/mambaforge/etc/profile.d/conda.sh}"
TDMPC2_ENV="${TDMPC2_ENV:-/root/shared-nvme/envs/tdmpc2}"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "ERROR: Conda shell hook not found: $CONDA_SH" >&2
  return 1 2>/dev/null || exit 1
fi
if [[ ! -d "$TDMPC2_ENV" ]]; then
  echo "ERROR: TD-MPC2 environment not found: $TDMPC2_ENV" >&2
  return 1 2>/dev/null || exit 1
fi

unset PIP_CONSTRAINT || true
unset UV_CONSTRAINT || true
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$TDMPC2_ENV"

echo "CONDA_PREFIX=$CONDA_PREFIX"
echo "PYTHON=$(command -v python)"
python --version
