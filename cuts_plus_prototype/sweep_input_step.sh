#!/usr/bin/env bash
# Trains CUTS+ on Zeeland with the same flood-aware-split config as run_zeeland_flood_eval.sh, once per
# --input-step value, each into its own save-dir/log-dir, to measure how much real-world lookback the
# GRU predictor is given affects flood detection (root_cause_analysis's AC@k) - motivated by
# CUTSPlusRCAConfig.input_step defaulting to a single timestep (no usable recurrence - self.h0 resets
# every window regardless of input_step) until this change bumped the shared default to 6.
#
# Values below are counted in timesteps, not minutes - on this dataset's auto-detected 15-minute
# resampled grid (see cuts_plus_prototype/scratch/zeeland_flood_eval_dataset/*.parquet), 1/3/5/10 steps
# are 15/45/75/150 minutes of real lookback.
#
# flood_events_output/municipality_high/events.csv must already exist - see run_zeeland_flood_eval.sh's
# own header comment for how to build it.
#
# Usage:
#   cuts_plus_prototype/sweep_input_step.sh [total_epoch] [predict_chunk_size] [flood_min_alert]
#
#   total_epoch         default 50 (matches run_zeeland_flood_eval.sh)
#   predict_chunk_size  default 32 (lower this if validation/scoring runs out of memory)
#   flood_min_alert      default high (see run_zeeland_flood_eval.sh)
set -euo pipefail
cd "$(dirname "$0")/.."

TOTAL_EPOCH="${1:-50}"
PREDICT_CHUNK_SIZE="${2:-32}"
FLOOD_MIN_ALERT="${3:-high}"

DATA_DIR=cuts_plus_prototype/scratch/zeeland_flood_eval_dataset
FLOOD_EVENTS_CSV=flood_events_output/municipality_high/events.csv
FILL_POLICY=rate_0.1_after_10
LAMBDA_S_START=0.08
LAMBDA_S_END=0.08
END_TAU=1.0
VAL_RATIO=0.1
TEST_RATIO=0.1
HELD_OUT_EVAL_EVERY=2

SWEEP_ROOT=cuts_plus_prototype/scratch/input_step_sweep/zeeland

INPUT_STEPS=(1 3 5 10)

if [ ! -f "$FLOOD_EVENTS_CSV" ]; then
  echo "$FLOOD_EVENTS_CSV not found - build it first with:" >&2
  echo "  python3 cuts_plus_prototype/prepare_rws_waterinfo.py --input-dir rws_waterinfo --output-dir /tmp/wl_adapted" >&2
  echo "  python3 flood_events_municipality.py --data-dir /tmp/wl_adapted --out flood_events_output" >&2
  exit 1
fi

echo "=== Building Zeeland dataset -> $DATA_DIR ==="
cuts_plus_prototype/build_dataset.sh "$DATA_DIR" zeeland rws_waterinfo "" ""

for input_step in "${INPUT_STEPS[@]}"; do
  run_dir="$SWEEP_ROOT/input_step_$input_step"
  echo "=== input_step=$input_step -> $run_dir ==="
  python3 cuts_plus_prototype/cuts_plus_rca.py \
    --data-dir "$DATA_DIR" \
    --input-step "$input_step" \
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
    --log-dir "$run_dir/runs"
done

echo "Done. Flood detection (AC@k) was printed per flood score session, per input_step, above, and"
echo "logged to TensorBoard, along with held_out/val_mse every $HELD_OUT_EVAL_EVERY epochs. Compare"
echo "across input_step values with:"
logdir_spec=""
for input_step in "${INPUT_STEPS[@]}"; do
  logdir_spec="${logdir_spec:+$logdir_spec,}step_$input_step:$SWEEP_ROOT/input_step_$input_step/runs"
done
echo "  tensorboard --logdir_spec=$logdir_spec"
