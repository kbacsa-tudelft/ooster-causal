#!/usr/bin/env bash
# Trains CUTS+ on Zeeland N_REPEATS times with the exact same --input-step and the exact same --seed
# every time (same flood-aware-split config as run_zeeland_flood_eval.sh/sweep_input_step.sh), all in
# parallel, to directly measure how much a single input_step value's AC@k/val_mse actually varies
# run-to-run - motivated by input_step=8 unexpectedly having the best AC@1 of the whole sweep
# (0.424, vs 0.410/0.400/0.374 for 1/6/10) and this project's own finding that cudnn.benchmark=True
# (the default - DETERMINISTIC=false below) silently overrides set_seed()'s determinism, which was
# enough on its own to swing AC@k ~10x between two otherwise-identical runs. Same seed + same input_step
# + 5 parallel trials isolates exactly that: if the spread across trials is still large, input_step=8's
# standout result is plausibly just a lucky draw, not a real effect of that input_step value.
#
# Set DETERMINISTIC=true (3rd positional arg) to pass --deterministic true to every trial instead -
# comparing a DETERMINISTIC=false run of this script against a DETERMINISTIC=true run is the direct
# test of whether that fix actually collapses the spread.
#
# flood_events_output/municipality_high/events.csv must already exist - see run_zeeland_flood_eval.sh's
# own header comment for how to build it.
#
# Usage:
#   cuts_plus_prototype/repeat_input_step.sh [input_step] [n_repeats] [deterministic] [total_epoch] [predict_chunk_size]
#
#   input_step          default 8
#   n_repeats           default 5
#   deterministic       default false (matches the sweep's own behavior - cudnn.benchmark=True active)
#   total_epoch         default 50 (matches run_zeeland_flood_eval.sh)
#   predict_chunk_size  default 32 (lower this if validation/scoring runs out of memory)
set -euo pipefail
cd "$(dirname "$0")/.."

INPUT_STEP="${1:-8}"
N_REPEATS="${2:-5}"
DETERMINISTIC="${3:-false}"
TOTAL_EPOCH="${4:-50}"
PREDICT_CHUNK_SIZE="${5:-32}"

DATA_DIR=cuts_plus_prototype/scratch/zeeland_flood_eval_dataset
FLOOD_EVENTS_CSV=flood_events_output/municipality_high/events.csv
FILL_POLICY=rate_0.1_after_10
LAMBDA_S_START=0.08
LAMBDA_S_END=0.08
END_TAU=1.0
VAL_RATIO=0.1
TEST_RATIO=0.1
HELD_OUT_EVAL_EVERY=2
FLOOD_MIN_ALERT=high

REPEAT_ROOT="cuts_plus_prototype/scratch/repeat_input_step/zeeland/input_step${INPUT_STEP}_deterministic${DETERMINISTIC}"

if [ ! -f "$FLOOD_EVENTS_CSV" ]; then
  echo "$FLOOD_EVENTS_CSV not found - build it first with:" >&2
  echo "  python3 cuts_plus_prototype/prepare_rws_waterinfo.py --input-dir rws_waterinfo --output-dir /tmp/wl_adapted" >&2
  echo "  python3 flood_events_municipality.py --data-dir /tmp/wl_adapted --out flood_events_output" >&2
  exit 1
fi

echo "=== Building Zeeland dataset -> $DATA_DIR ==="
cuts_plus_prototype/build_dataset.sh "$DATA_DIR" zeeland rws_waterinfo "" ""

pids=()
for trial in $(seq 1 "$N_REPEATS"); do
  run_dir="$REPEAT_ROOT/trial_$trial"
  mkdir -p "$run_dir"
  echo "=== input_step=$INPUT_STEP trial $trial/$N_REPEATS -> $run_dir (log: $run_dir/train.log) ==="
  python3 cuts_plus_prototype/cuts_plus_rca.py \
    --data-dir "$DATA_DIR" \
    --input-step "$INPUT_STEP" \
    --deterministic "$DETERMINISTIC" \
    --total-epoch "$TOTAL_EPOCH" \
    --predict-chunk-size "$PREDICT_CHUNK_SIZE" \
    --lambda-s-start "$LAMBDA_S_START" \
    --lambda-s-end "$LAMBDA_S_END" \
    --end-tau "$END_TAU" \
    --fill-policy "$FILL_POLICY" \
    --flood-events-csv "$FLOOD_EVENTS_CSV" \
    --flood-min-alert "$FLOOD_MIN_ALERT" \
    --flood-aware-split true \
    --val-ratio "$VAL_RATIO" \
    --test-ratio "$TEST_RATIO" \
    --held-out-eval-every "$HELD_OUT_EVAL_EVERY" \
    --save-dir "$run_dir/models" \
    --log-dir "$run_dir/runs" \
    > "$run_dir/train.log" 2>&1 &
  pids+=("$!")
done

echo "Waiting for all ${#pids[@]} parallel trials to finish..."
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if [ "$failed" = "1" ]; then
  echo "At least one trial failed - check the train.log files under $REPEAT_ROOT above." >&2
  exit 1
fi

echo "Done. Comparing trials:"
python3 cuts_plus_prototype/compare_repeated_runs.py --repeat-root "$REPEAT_ROOT"
