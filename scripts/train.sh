#!/usr/bin/env bash
# Train one run of any method.  Usage: bash scripts/train.sh CONFIG RUN [GPU]
#   RUN 1, 2, 3 -> random seed 1234, 2234, 3234 (as in our experiments);
#   checkpoints go to the config's save_train_dir with "run1" replaced by "runRUN".
set -euo pipefail
CONFIG="${1:?Usage: bash scripts/train.sh CONFIG RUN [GPU]}"
RUN="${2:?Missing run number (1, 2 or 3)}"
GPU="${3:-0}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

value() { sed -n "s/^$1[[:space:]]*=[[:space:]]*//p" "$CONFIG" | head -1; }
TRAINER="$(value trainer)"
OUT="$(value save_train_dir)"; OUT="${OUT/run1/run$RUN}"
SEED=$((1234 + 1000 * (RUN - 1)))
mkdir -p "$OUT"
echo "Training $CONFIG (run $RUN, seed $SEED) -> $OUT"
CUDA_VISIBLE_DEVICES="$GPU" python "src/train_${TRAINER}.py" --config "$CONFIG" \
  --random_seed "$SEED" --snapshot_dir "$OUT" --gpu 0 2>&1 | tee "$OUT/train.log"
