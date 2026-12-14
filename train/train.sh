#!/usr/bin/env bash
# Fine-tune GR00T N1.7-3B on one or more prepared G2 datasets.
#
#   train/train.sh <prepared-dataset>[:<prepared-dataset>...] <output-dir> [max-steps]
#
# Example:
#   train/train.sh /data/prepared/pick-cube-v1 /data/runs/pick-cube-001 10000
#
# Hyperparameters are the baseline validated on a single 48 GB Ada GPU (L40S,
# same chip as the RTX 6000 Ada): micro-batch 2 per GPU x gradient accumulation
# 16 = effective batch 32, lr 1e-4, warmup 5 %. Keep the effective batch at 32
# when changing the GPU count (NUM_GPUS=2 -> accumulation 8, and so on).
#
# Optional env: NUM_GPUS (default 1), SAVE_EVERY (default 1000),
#               SAVE_LIMIT (default 2, each checkpoint is ~25 GB with optimizer state),
#               WANDB=1 (log to Weights & Biases; needs `wandb login`),
#               BASE_MODEL (default nvidia/GR00T-N1.7-3B; or a local copy of it).
set -euo pipefail

if [ $# -lt 2 ]; then
  sed -n '2,8p' "$0"; exit 2
fi
DATASETS="$1"
OUTPUT_DIR="$2"
MAX_STEPS="${3:-10000}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GROOT_DIR="${GROOT_DIR:-$REPO_ROOT/third_party/Isaac-GR00T}"
PY="$GROOT_DIR/.venv/bin/python"
MODALITY_CONFIG="$REPO_ROOT/embodiment/g2_modality_config.py"

BASE_MODEL="${BASE_MODEL:-nvidia/GR00T-N1.7-3B}"
NUM_GPUS="${NUM_GPUS:-1}"
MICRO_BATCH=2
TARGET_EFFECTIVE_BATCH=32
GLOBAL_BATCH=$(( MICRO_BATCH * NUM_GPUS ))
GRAD_ACCUM=$(( TARGET_EFFECTIVE_BATCH / GLOBAL_BATCH )); [ "$GRAD_ACCUM" -lt 1 ] && GRAD_ACCUM=1
SAVE_EVERY="${SAVE_EVERY:-1000}"; [ "$SAVE_EVERY" -gt "$MAX_STEPS" ] && SAVE_EVERY="$MAX_STEPS"
SAVE_LIMIT="${SAVE_LIMIT:-2}"

[ -x "$PY" ] || { echo "GR00T env missing — run scripts/setup_workstation.sh" >&2; exit 1; }
IFS=':' read -ra DS <<< "$DATASETS"
for d in "${DS[@]}"; do
  [ -f "$d/meta/modality.json" ] || { echo "$d is not prepared — run train/prepare_dataset.py" >&2; exit 1; }
done
mkdir -p "$OUTPUT_DIR"

if [ "$NUM_GPUS" -gt 1 ]; then
  LAUNCH=("$PY" -m torch.distributed.run "--nproc_per_node=$NUM_GPUS" --master_port=29500)
else
  LAUNCH=("$PY")
fi
EXTRA=()
[ "${WANDB:-0}" = "1" ] && EXTRA+=(--use-wandb --wandb-project=g2-groot)

cd "$GROOT_DIR"
set -x
"${LAUNCH[@]}" gr00t/experiment/launch_finetune.py \
  --base-model-path="$BASE_MODEL" \
  --dataset-path="$DATASETS" \
  --embodiment-tag=NEW_EMBODIMENT \
  --modality-config-path="$MODALITY_CONFIG" \
  --num-gpus="$NUM_GPUS" \
  --output-dir="$OUTPUT_DIR" \
  --max-steps="$MAX_STEPS" \
  --save-steps="$SAVE_EVERY" \
  --save-total-limit="$SAVE_LIMIT" \
  --global-batch-size="$GLOBAL_BATCH" \
  --gradient-accumulation-steps="$GRAD_ACCUM" \
  --learning-rate=1e-4 \
  --warmup-ratio=0.05 \
  --dataloader-num-workers=2 \
  "${EXTRA[@]}"
set +x

# Ship the deploy meta (start pose, action ranges) with the model.
cp "${DS[0]}/meta/g2_deploy.json" "$OUTPUT_DIR/g2_deploy.json"
echo "done: $OUTPUT_DIR (serve it with serve/serve.sh $OUTPUT_DIR)"
