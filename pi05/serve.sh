#!/usr/bin/env bash
# Serve a π0.5 run on the GPU workstation (same API as serve/serve.sh: the runner works unchanged).
#
#   pi05/serve.sh <run-dir> [--step N] [--port 8100] [--host 0.0.0.0] [--denoising-steps 10]
#
# Ready when `curl http://<workstation-ip>:8100/health` answers (load + JIT warm-up ~1–2 min).
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,6p' "$0"; exit 2; }
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/third_party/openpi}"
PY="$OPENPI_DIR/.venv/bin/python"
[ -x "$PY" ] || { echo "openpi env missing — run scripts/setup_pi05.sh" >&2; exit 1; }
# Inference needs far less than training; leave room for other GPU users.
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.5}"
cd "$REPO_ROOT/pi05"
exec "$PY" serve_pi05.py "$@"
