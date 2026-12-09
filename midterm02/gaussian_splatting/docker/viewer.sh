#!/usr/bin/env bash
# Interactive viewer for a Gaussian splatting run; open http://localhost:${PORT:-8080} in a browser. Ctrl+C stops it.
# Usage (in midterm02/gaussian_splatting/): docker/viewer.sh outputs/run/<run>
set -euo pipefail
GS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WS="$(cd -- "$GS/../.." && pwd)"
W=/workspace/midterm02/gaussian_splatting
PORT="${PORT:-8080}"
TTY=$([ -t 0 ] && echo "-it" || echo "-i")
exec docker run --rm $TTY --name midterm02_gsplat_viewer --gpus all --user "$(id -u):$(id -g)" -p "${PORT}:${PORT}" \
  -v "$WS:/workspace:ro" -v "$GS/outputs:$W/outputs:rw" \
  -w $W midterm02_gsplat:cu128 python3 scripts/gsplat_viewer.py "$1" --port "${PORT}"
