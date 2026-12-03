#!/usr/bin/env bash
set -euo pipefail

# Zero-overhead bare-metal fallback (for DataCrunch PyTorch+CUDA preinstalled VM without Docker)
MODE="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
export OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/outputs}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$DATA_DIR" "$OUT_DIR"

pip install -q pandas nbformat kaggle

if [ ! -f "$DATA_DIR/train.csv" ] || [ ! -f "$DATA_DIR/test.csv" ]; then
    if [ -f "$DATA_DIR/task-3-datavidia-11-0.zip" ]; then
        python3 -c "import zipfile; zipfile.ZipFile('$DATA_DIR/task-3-datavidia-11-0.zip').extractall('$DATA_DIR')"
    else
        echo "[ERROR] Put train.csv/test.csv/sample_submission.csv or task-3-datavidia-11-0.zip in $DATA_DIR"
        exit 1
    fi
fi

run_nb() {
    local nb_name="$1"
    local log_name="${nb_name%.ipynb}.log"
    python3 -u "$SCRIPT_DIR/run_notebook_with_trace.py" "$SCRIPT_DIR/$nb_name" "$OUT_DIR/$nb_name" 2>&1 | tee "$OUT_DIR/$log_name"
}

case "$MODE" in
    smoke)
        export SMOKE_TEST=1 MAX_TRAIN_MINUTES=0
        run_nb "server_v5_eda18_conformer_slot.ipynb"
        run_nb "server_v5_raw_conformer_ctc.ipynb"
        ;;
    slot)
        MAX_TRAIN_MINUTES="${MAX_TRAIN_MINUTES:-110}" run_nb "server_v5_eda18_conformer_slot.ipynb"
        ;;
    ctc)
        MAX_TRAIN_MINUTES="${MAX_TRAIN_MINUTES:-105}" run_nb "server_v5_raw_conformer_ctc.ipynb"
        ;;
    ensemble)
        run_nb "server_v5_pure_neural_ensemble.ipynb"
        ;;
    all)
        export N_TTA_INFER="${N_TTA_INFER:-16}"
        MAX_TRAIN_MINUTES="${SLOT_MINUTES:-105}" run_nb "server_v5_eda18_conformer_slot.ipynb"
        MAX_TRAIN_MINUTES="${CTC_MINUTES:-100}"  run_nb "server_v5_raw_conformer_ctc.ipynb"
        run_nb "server_v5_pure_neural_ensemble.ipynb"
        ;;
    *)
        echo "Usage: bash run_baremetal.sh [all|slot|ctc|ensemble|smoke]"
        exit 1
        ;;
esac
