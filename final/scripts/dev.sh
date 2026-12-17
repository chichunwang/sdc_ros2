#!/usr/bin/env bash
# Manage the Final Tracking container final_mot (does not touch midterm02 containers or the Docker daemon).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MOT_UID="$(id -u)" MOT_GID="$(id -g)"
export DISPLAY="${DISPLAY:-:0}"   # app / SSH sessions have no DISPLAY: use the local desktop
cd "$ROOT"
mkdir -p outputs/run outputs/cache/hf outputs/cache/torch outputs/cache/ultralytics
COMPOSE=(docker compose -p final_mot -f docker-compose.yml)
case "${1:-help}" in
  build) exec docker build -t final_mot:cu128 . ;;
  up)    exec "${COMPOSE[@]}" up -d ;;
  down)  exec "${COMPOSE[@]}" down ;;
  shell) exec "${COMPOSE[@]}" exec mot bash ;;
  exec)  shift; exec "${COMPOSE[@]}" exec -T mot "$@" ;;
  gpu)   exec "${COMPOSE[@]}" exec -T mot python scripts/gpu_check.py ;;
  test)  exec "${COMPOSE[@]}" exec -T mot python -m unittest discover -s tests -v ;;
  rviz)  # (re)start the RViz window
         exec "${COMPOSE[@]}" --profile rviz up -d --force-recreate rviz ;;
  rviz-stop) exec "${COMPOSE[@]}" --profile rviz rm -sf rviz ;;
  replay)  # replay a finished run: scripts/dev.sh replay outputs/run/<run> [--compare RUN] [--tag TAG] [--seq M02] [--start 0 --stop 50] [--fps 5]
         shift
         if [ -z "$(docker ps -q -f name=^final_mot_rviz$ -f status=running)" ]; then
           "${COMPOSE[@]}" --profile rviz up -d rviz; sleep 3
         fi
         docker exec final_mot_rviz pkill -f rviz_replay.py || true
         exec docker exec -d final_mot_rviz bash -c 'source /opt/ros/humble/setup.bash && exec python3 /workspace/final/scripts/rviz_replay.py "$@" > /tmp/roslog/replay.log 2>&1' replay "$@" ;;
  *) echo 'usage: scripts/dev.sh {build|up|down|shell|exec COMMAND...|gpu|test|rviz|rviz-stop|replay RUN [opts]}' ;;
esac
