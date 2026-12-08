#!/usr/bin/env bash
# Predict the NEPTUNE test ROIs with one trained run and score them.
# Usage: bash scripts/predict_neptune.sh CONFIG RUN [GPU]
# Writes runs/neptune/<method>/runRUN/results/ and eval/neptune/<method>/runRUN/.
set -euo pipefail
CONFIG="${1:?Usage: bash scripts/predict_neptune.sh CONFIG RUN [GPU]}"
RUN="${2:?Missing run number (1, 2 or 3)}"
GPU="${3:-0}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

value() { sed -n "s/^$1[[:space:]]*=[[:space:]]*//p" "$CONFIG" | head -1; }
TRAINER="$(value trainer)"
OUT="$(value save_test_dir)"; OUT="${OUT/run1/run$RUN}"
CKPT="$OUT/best_val_f1.pth"
if [[ "$TRAINER" == pact ]]; then SCRIPT=src/predict_neptune_pact.py; else SCRIPT=src/predict_neptune_cnn.py; fi
CUDA_VISIBLE_DEVICES="$GPU" python "$SCRIPT" --config "$CONFIG" --reload_path "$CKPT" \
  --save_test_dir "$OUT" --match-task-folder
EVAL="eval/neptune/$(basename "$CONFIG" .cfg)/run$RUN"
python evaluation/evaluate_neptune.py --data-root data/NEPTUNE --pred-root "$OUT/results" --output "$EVAL"
python evaluation/surface_metrics.py --data-root data/NEPTUNE --pred-root "$OUT/results" --output "$EVAL"
