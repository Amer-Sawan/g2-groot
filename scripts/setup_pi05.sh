#!/usr/bin/env bash
# One-time setup of the π0.5 (openpi) environment on the GPU workstation (x86_64, NVIDIA
# driver with CUDA 12). Separate from the GR00T env: openpi uses JAX and its own pinned
# dependencies (including the LeRobot version that reads v2.1 datasets).
#
#   scripts/setup_pi05.sh
#
# Needs: git, uv, ~30 GB free disk (env + π0.5 base weights, downloaded at the first
# training run into ~/.cache/openpi).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/third_party/openpi}"
# The commit this kit was validated against — train and serve MUST use the same one.
OPENPI_REF="${OPENPI_REF:-215abfb217dbac7d5f1273282331b9b1866c0479}"

for tool in git uv; do
  command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done

if [ ! -d "$OPENPI_DIR/.git" ]; then
  git clone https://github.com/Physical-Intelligence/openpi.git "$OPENPI_DIR"
fi
git -C "$OPENPI_DIR" fetch --quiet origin
git -C "$OPENPI_DIR" checkout --quiet --detach "$OPENPI_REF"
echo "openpi @ $(git -C "$OPENPI_DIR" rev-parse --short HEAD)"

# --frozen: exactly the versions in openpi's own uv.lock (as in its README).
(cd "$OPENPI_DIR" && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen)

# Policy server extras (the same wire format as the GR00T server).
uv pip install --python "$OPENPI_DIR/.venv/bin/python" "fastapi>=0.115" "uvicorn>=0.30" "msgpack-numpy>=0.4.8"

"$OPENPI_DIR/.venv/bin/python" - <<'PY'
import jax, openpi, lerobot, fastapi, msgpack_numpy  # noqa: F401
print("jax", jax.__version__, "| devices:", jax.devices())
PY
echo
echo "Setup done. Next: pi05/train.sh <prepared-dataset> <run-dir> [steps]"
