#!/usr/bin/env bash
set -euo pipefail

TDMPC2_REPO="${TDMPC2_REPO:-/root/shared-nvme/tdmpc2/repo}"
RECORDS_DIR="${RECORDS_DIR:-/root/shared-nvme/tdmpc2/records}"
TRAIN_DIR="$TDMPC2_REPO/tdmpc2"
CHECKPOINT="${1:-$TRAIN_DIR/logs/dog-run/1/smoke/models/final.pt}"
EVAL_EPISODES="${EVAL_EPISODES:-5}"

[[ -f "$TRAIN_DIR/evaluate.py" ]] || { echo "ERROR: evaluate.py not found" >&2; exit 1; }
[[ -f "$CHECKPOINT" ]] || { echo "ERROR: checkpoint not found: $CHECKPOINT" >&2; exit 1; }
[[ -n "${CONDA_PREFIX:-}" ]] || { echo "ERROR: activate the TD-MPC2 environment first" >&2; exit 1; }

mkdir -p "$RECORDS_DIR"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
EVAL_LOG="$RECORDS_DIR/eval-dog-run-$RUN_STAMP.log"

cd "$TRAIN_DIR"
echo "Checkpoint: $CHECKPOINT"
echo "Episodes: $EVAL_EPISODES"
echo "Log: $EVAL_LOG"

set +e
MUJOCO_GL=glfw \
HYDRA_FULL_ERROR=1 \
python evaluate.py \
  task=dog-run \
  model_size=5 \
  checkpoint="$CHECKPOINT" \
  eval_episodes="$EVAL_EPISODES" \
  save_video=false \
  compile=false \
  2>&1 | tee "$EVAL_LOG"
EVAL_STATUS=${PIPESTATUS[0]}
set -e

echo "EVAL_EXIT_CODE=$EVAL_STATUS" | tee -a "$EVAL_LOG"
[[ "$EVAL_STATUS" -eq 0 ]] || { echo "Evaluation failed: $EVAL_LOG" >&2; exit "$EVAL_STATUS"; }
echo "Independent evaluation completed."
