#!/usr/bin/env bash
# One-time setup of the GPU workstation (x86_64, NVIDIA driver with CUDA >= 12.8).
# Creates ONE Python env (NVIDIA Isaac-GR00T, pinned) used for dataset
# preparation, training AND the policy server.
#
#   scripts/setup_workstation.sh
#
# Needs: git, git-lfs, ffmpeg (apt install ffmpeg git-lfs), uv
# (https://docs.astral.sh/uv/), ~40 GB free disk, a Hugging Face account
# that accepted the nvidia/Cosmos-Reason2-2B terms (see README).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GROOT_DIR="${GROOT_DIR:-$REPO_ROOT/third_party/Isaac-GR00T}"
# The commit this kit was validated against — train and serve MUST use the same one.
GROOT_REF="${GROOT_REF:-51d4c89f72fda44cbf77285c6a8114b52676b8a1}"

for tool in git ffmpeg uv; do
  command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done

if [ ! -d "$GROOT_DIR/.git" ]; then
  git clone https://github.com/NVIDIA/Isaac-GR00T "$GROOT_DIR"
fi
git -C "$GROOT_DIR" fetch --quiet origin
git -C "$GROOT_DIR" checkout --quiet --detach "$GROOT_REF"
echo "Isaac-GR00T @ $(git -C "$GROOT_DIR" rev-parse --short HEAD)"

# --frozen: exactly the versions in Isaac-GR00T's own uv.lock.
# TensorRT (4 GB) is only used by GR00T's TensorRT export scripts, never by
# fine-tuning or the PyTorch policy server, so it is skipped.
uv sync --project "$GROOT_DIR" --frozen --python 3.12 \
  --no-install-package tensorrt-cu12 \
  --no-install-package tensorrt-cu12-bindings \
  --no-install-package tensorrt-cu12-libs

# Policy server extras, installed into the same env.
uv pip install --python "$GROOT_DIR/.venv/bin/python" "fastapi>=0.115" "uvicorn>=0.30"

"$GROOT_DIR/.venv/bin/python" - <<'PY'
import torch, gr00t, flash_attn, fastapi  # noqa: F401
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
echo
echo "Setup done. Next: log in to Hugging Face once:"
echo "  $GROOT_DIR/.venv/bin/hf auth login"
