#!/usr/bin/env bash
set -euo pipefail

# 1-command launcher for DataCrunch SSH (RTX A6000 48GB / A100 / H100)
# Usage:
#   bash start_docker_a6000.sh          # runs full pipeline (Slot 105m + CTC 100m + Ensemble)
#   bash start_docker_a6000.sh smoke    # 1-min GPU verification test
#   bash start_docker_a6000.sh slot     # Model 1 only
#   bash start_docker_a6000.sh ctc      # Model 2 only

MODE="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$SCRIPT_DIR/data" "$SCRIPT_DIR/outputs"

echo "[1/2] Building Docker image dv3-v5:latest ..."
docker build -t dv3-v5:latest "$SCRIPT_DIR"

echo "[2/2] Starting container dv3-v5 (mode=$MODE) ..."
docker rm -f dv3-v5 >/dev/null 2>&1 || true

KAGGLE_ARGS=()
if [ -d "$HOME/.kaggle" ]; then
    KAGGLE_ARGS+=(-v "$HOME/.kaggle:/root/.kaggle:ro")
fi
if [ -n "${KAGGLE_API_TOKEN:-}" ]; then
    KAGGLE_ARGS+=(-e "KAGGLE_API_TOKEN=$KAGGLE_API_TOKEN")
fi

docker run -d --name dv3-v5 --gpus all --shm-size=16g \
  -v "$SCRIPT_DIR/data:/app/data" \
  -v "$SCRIPT_DIR/outputs:/app/outputs" \
  "${KAGGLE_ARGS[@]}" \
  -e SLOT_MINUTES="${SLOT_MINUTES:-105}" \
  -e CTC_MINUTES="${CTC_MINUTES:-100}" \
  -e N_TTA_INFER="${N_TTA_INFER:-16}" \
  -e EPOCHS="${EPOCHS:-}" \
  -e MAX_TRAIN_MINUTES="${MAX_TRAIN_MINUTES:-}" \
  dv3-v5:latest "$MODE"

echo "Container dv3-v5 is running in background!"
echo "Watch live logs:   docker logs -f dv3-v5"
echo "Outputs persisted: $SCRIPT_DIR/outputs"
