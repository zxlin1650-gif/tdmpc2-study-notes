#!/usr/bin/env bash
set -euo pipefail

TDMPC2_REPO="${TDMPC2_REPO:-/root/shared-nvme/tdmpc2/repo}"
RECORDS_DIR="${RECORDS_DIR:-/root/shared-nvme/tdmpc2/records}"
TRAIN_DIR="$TDMPC2_REPO/tdmpc2"

[[ -f "$TRAIN_DIR/train.py" ]] || { echo "ERROR: train.py not found" >&2; exit 1; }
[[ -n "${CONDA_PREFIX:-}" ]] || { echo "ERROR: activate the TD-MPC2 environment first" >&2; exit 1; }

mkdir -p "$RECORDS_DIR"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
RUN_LOG="$RECORDS_DIR/smoke-dog-run-$RUN_STAMP.log"

cd "$TRAIN_DIR"
echo "Repository: $TDMPC2_REPO"
echo "Python: $(command -v python)"
echo "Log: $RUN_LOG"

set +e
MUJOCO_GL=glfw \
HYDRA_FULL_ERROR=1 \
python train.py \
  task=dog-run \
  obs=state \
  steps=6000 \
  eval_freq=3000 \
  eval_episodes=1 \
  enable_wandb=false \
  save_video=false \
  compile=false \
  save_agent=true \
  exp_name=smoke \
  2>&1 | tee "$RUN_LOG"
TRAIN_STATUS=${PIPESTATUS[0]}
set -e

echo "TRAIN_EXIT_CODE=$TRAIN_STATUS" | tee -a "$RUN_LOG"
[[ "$TRAIN_STATUS" -eq 0 ]] || { echo "Training failed: $RUN_LOG" >&2; exit "$TRAIN_STATUS"; }

WORK_DIR="$TRAIN_DIR/logs/dog-run/1/smoke"
CHECKPOINT="$WORK_DIR/models/final.pt"
EVAL_CSV="$WORK_DIR/eval.csv"
[[ -f "$CHECKPOINT" ]] || { echo "ERROR: checkpoint missing: $CHECKPOINT" >&2; exit 1; }
[[ -f "$EVAL_CSV" ]] || { echo "ERROR: eval CSV missing: $EVAL_CSV" >&2; exit 1; }

echo "Smoke test completed."
echo "Checkpoint: $CHECKPOINT"
echo "Evaluation CSV: $EVAL_CSV"
