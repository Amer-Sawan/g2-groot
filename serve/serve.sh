#!/usr/bin/env bash
# Start the GR00T policy server on the GPU workstation.
#
#   serve/serve.sh <checkpoint-dir> [--port 8100] [--host 0.0.0.0] [--denoising-steps N]
#
# <checkpoint-dir> is the train.sh output dir. Ready when
#   curl http://<workstation-ip>:8100/health
# answers (~1 min to load).
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,8p' "$0"; exit 2; }
CHECKPOINT="$1"; shift
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GROOT_DIR="${GROOT_DIR:-$REPO_ROOT/third_party/Isaac-GR00T}"
cd "$REPO_ROOT/serve"
exec "$GROOT_DIR/.venv/bin/python" server.py --checkpoint "$CHECKPOINT" "$@"
