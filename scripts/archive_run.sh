#!/usr/bin/env bash
set -euo pipefail

TDMPC2_REPO="${TDMPC2_REPO:-/root/shared-nvme/tdmpc2/repo}"
TRAIN_DIR="$TDMPC2_REPO/tdmpc2"
WORK_DIR="${WORK_DIR:-$TRAIN_DIR/logs/dog-run/1/smoke}"
ARCHIVE_DIR="${ARCHIVE_DIR:-/root/shared-nvme/tdmpc2/records/stage5-smoke-dog-run}"
CHECKPOINT="$WORK_DIR/models/final.pt"
EVAL_CSV="$WORK_DIR/eval.csv"

[[ -d "$TDMPC2_REPO/.git" ]] || { echo "ERROR: not a Git checkout: $TDMPC2_REPO" >&2; exit 1; }
[[ -f "$CHECKPOINT" ]] || { echo "ERROR: checkpoint missing: $CHECKPOINT" >&2; exit 1; }
[[ -f "$EVAL_CSV" ]] || { echo "ERROR: eval CSV missing: $EVAL_CSV" >&2; exit 1; }

mkdir -p "$ARCHIVE_DIR"
git -C "$TDMPC2_REPO" rev-parse HEAD > "$ARCHIVE_DIR/git-commit.txt"
git -C "$TDMPC2_REPO" status --short > "$ARCHIVE_DIR/git-status.txt"
nvidia-smi > "$ARCHIVE_DIR/nvidia-smi.txt"
python -m pip freeze > "$ARCHIVE_DIR/pip-freeze.txt"
conda env export --no-builds > "$ARCHIVE_DIR/conda-environment.yaml"
cp "$EVAL_CSV" "$ARCHIVE_DIR/training-eval.csv"
sha256sum "$CHECKPOINT" > "$ARCHIVE_DIR/checkpoint-sha256.txt"

if [[ -f "$WORK_DIR/.hydra/config.yaml" ]]; then
  cp "$WORK_DIR/.hydra/config.yaml" "$ARCHIVE_DIR/resolved-train-config.yaml"
else
  echo "WARNING: resolved Hydra config not found; it was not fabricated." >&2
fi

sync
echo "Archive updated: $ARCHIVE_DIR"
find "$ARCHIVE_DIR" -maxdepth 1 -type f -printf '%f  %s bytes\n' | sort
