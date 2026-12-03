#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}"
export DATA_DIR="${DATA_DIR:-/app/data}"
export OUT_DIR="${OUT_DIR:-/app/outputs}"
export PYTHONUNBUFFERED=1
mkdir -p "$DATA_DIR" "$OUT_DIR"

echo "============================================================"
echo "Datavidia 11.0 Task 3 — v5 100% Pure Neural Encoder-Only"
echo "Mode: $MODE | DATA_DIR: $DATA_DIR | OUT_DIR: $OUT_DIR"
echo "============================================================"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# 1. Ensure dataset is ready (zip auto-extract or optional Kaggle download)
if [ ! -f "$DATA_DIR/train.csv" ] || [ ! -f "$DATA_DIR/test.csv" ]; then
    if [ -f "$DATA_DIR/task-3-datavidia-11-0.zip" ]; then
        echo "[DATA] Extracting $DATA_DIR/task-3-datavidia-11-0.zip ..."
        python -c "import zipfile; zipfile.ZipFile('$DATA_DIR/task-3-datavidia-11-0.zip').extractall('$DATA_DIR')"
    elif [ -f "/root/.kaggle/kaggle.json" ] || [ -f "/root/.kaggle/access_token" ] || [ -n "${KAGGLE_API_TOKEN:-}" ]; then
        echo "[DATA] Downloading dataset via Kaggle CLI ..."
        kaggle competitions download -c task-3-datavidia-11-0 -p "$DATA_DIR"
        python -c "import zipfile; zipfile.ZipFile('$DATA_DIR/task-3-datavidia-11-0.zip').extractall('$DATA_DIR')"
    else
        echo "[ERROR] train.csv & test.csv not found in $DATA_DIR!"
        echo "        Mount -v /path/to/data:/app/data (with train.csv/test.csv/sample_submission.csv or task-3-datavidia-11-0.zip)."
        exit 1
    fi
fi

run_nb() {
    local nb_name="$1"
    local log_name="${nb_name%.ipynb}.log"
    echo "[RUN] Starting $nb_name (trace saved -> $OUT_DIR/$nb_name)"
    python -u /app/run_notebook_with_trace.py "/app/$nb_name" "$OUT_DIR/$nb_name" 2>&1 | tee "$OUT_DIR/$log_name"
}

case "$MODE" in
    smoke)
        export SMOKE_TEST=1
        export MAX_TRAIN_MINUTES=0
        run_nb "server_v5_eda18_conformer_slot.ipynb"
        run_nb "server_v5_raw_conformer_ctc.ipynb"
        echo "[SMOKE] Both v5 models passed full GPU smoke test!"
        ;;
    slot)
        export MAX_TRAIN_MINUTES="${MAX_TRAIN_MINUTES:-110}"
        run_nb "server_v5_eda18_conformer_slot.ipynb"
        ;;
    slot_ensemble)
        export N_TTA_INFER="${N_TTA_INFER:-16}"
        MAX_TRAIN_MINUTES="${SLOT_MINUTES:-135}" run_nb "server_v5_eda18_conformer_slot.ipynb"
        run_nb "server_v5_pure_neural_ensemble.ipynb"
        echo "============================================================"
        echo "[DONE] Slot + Pure Neural Ensemble saved in $OUT_DIR"
        ls -lh "$OUT_DIR"
        echo "============================================================"
        ;;
    ctc)
        export MAX_TRAIN_MINUTES="${MAX_TRAIN_MINUTES:-105}"
        run_nb "server_v5_raw_conformer_ctc.ipynb"
        ;;
    ensemble)
        run_nb "server_v5_pure_neural_ensemble.ipynb"
        ;;
    all)
        # Default tuned for ~$4 budget on RTX A6000 48GB (~4.2h total):
        #   Model 1 (FAQ#18 Conformer-Slot 12M, ~47M): max 105m + ~8m TTA=16
        #   Model 2 (Pure Raw Conformer-CTC, ~47M):    max 100m + ~8m TTA=16
        #   Ensemble (auto-fuses server + any local v4_*.pkl dropped in /app/outputs): ~2m
        export N_TTA_INFER="${N_TTA_INFER:-16}"
        MAX_TRAIN_MINUTES="${SLOT_MINUTES:-105}" run_nb "server_v5_eda18_conformer_slot.ipynb"
        MAX_TRAIN_MINUTES="${CTC_MINUTES:-100}"  run_nb "server_v5_raw_conformer_ctc.ipynb"
        run_nb "server_v5_pure_neural_ensemble.ipynb"
        echo "============================================================"
        echo "[DONE] All artifacts & executed .ipynb traces saved in $OUT_DIR"
        ls -lh "$OUT_DIR"
        echo "============================================================"
        ;;
    *)
        echo "Usage: run_server.sh [all|slot|ctc|ensemble|smoke]"
        exit 1
        ;;
esac
