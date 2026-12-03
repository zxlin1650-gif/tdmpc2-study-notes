#!/usr/bin/env bash
set -euo pipefail

TDMPC2_REPO="${TDMPC2_REPO:-/root/shared-nvme/tdmpc2/repo}"
TRAIN_DIR="$TDMPC2_REPO/tdmpc2"

[[ -d "$TRAIN_DIR" ]] || { echo "ERROR: official repo not found: $TRAIN_DIR" >&2; exit 1; }
[[ -n "${CONDA_PREFIX:-}" ]] || { echo "ERROR: activate the TD-MPC2 environment first" >&2; exit 1; }

echo "=== Interpreter ==="
echo "CONDA_PREFIX=$CONDA_PREFIX"
command -v python
python --version

echo "=== GPU ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found"
fi

echo "=== Core imports ==="
python - <<'PY'
import torch
import gymnasium
import hydra
import dm_control
import mujoco
import tensordict
import torchrl
print("Required imports: OK")
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

python -m pip check

echo "=== DMControl dog-run ==="
cd "$TRAIN_DIR"
python - <<'PY'
from dm_control import suite
assert ("dog", "run") in suite.ALL_TASKS
env = suite.load(domain_name="dog", task_name="run")
time_step = env.reset()
print("Environment: OK")
print("Observation keys:", list(time_step.observation.keys()))
print("Action shape:", env.action_spec().shape)
PY

echo "Environment verification completed."
