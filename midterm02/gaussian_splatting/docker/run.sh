#!/usr/bin/env bash
# Run one command in the gsplat container (throw-away container). Mounts sdc_ros2/ read-only (midterm02/data and
# git are read from there) and only gaussian_splatting/outputs/ writable.
# Usage (in midterm02/gaussian_splatting/): docker/run.sh python3 scripts/gsplat_scene.py --track 01
set -euo pipefail
GS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"      # midterm02/gaussian_splatting
WS="$(cd -- "$GS/../.." && pwd)"                                  # sdc_ros2
W=/workspace/midterm02/gaussian_splatting
exec docker run --rm --gpus all --shm-size 16g --user "$(id -u):$(id -g)" \
  -v "$WS:/workspace:ro" -v "$GS/outputs:$W/outputs:rw" \
  -e TORCH_HOME=$W/outputs/cache/torch -e HF_HOME=$W/outputs/cache/hf \
  -w $W midterm02_gsplat:cu128 "$@"
