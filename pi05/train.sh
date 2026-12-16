#!/usr/bin/env bash
# Fine-tune π0.5 (openpi, LoRA) on a prepared g2-recorder dataset.
#
#   pi05/train.sh <prepared-dataset> <run-dir> [steps] [more train_pi05.py options]
#
# Example:
#   pi05/train.sh /data/prepared/pick-cube-v1 /data/runs/pi05-pick-cube-001 10000
#
# Options (after steps): --batch-size 32  --action-horizon 30  --lr 2.5e-5  --full
#   --num-workers 4  --save-every 1000  --keep-every 5000  --resume  --max-frames N  --wandb
set -euo pipefail
if [ $# -lt 2 ]; then sed -n '2,10p' "$0"; exit 2; fi
DATASET="$1"; RUN_DIR="$2"; shift 2
STEPS=10000
if [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; then STEPS="$1"; shift; fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/third_party/openpi}"
PY="$OPENPI_DIR/.venv/bin/python"
[ -x "$PY" ] || { echo "openpi env missing — run scripts/setup_pi05.sh" >&2; exit 1; }
# Let JAX use most of the GPU (openpi's recommendation for training).
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
cd "$REPO_ROOT/pi05"
exec "$PY" train_pi05.py "$DATASET" "$RUN_DIR" --steps "$STEPS" "$@"
