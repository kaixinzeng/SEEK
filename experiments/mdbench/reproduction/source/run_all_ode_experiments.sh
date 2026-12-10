#!/usr/bin/env bash
set -euo pipefail

RESULT_DIR="${1:-result-fresh}"
N_JOBS="${N_JOBS:-4}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-1800}"

mkdir -p "$RESULT_DIR"

run_method() {
    local method="$1"
    local env_name="$2"
    echo "===== Running $method in $env_name ====="
    ./run.sh \
        --algorithm "$method" \
        --data_type ode \
        --dataset_path data \
        --result_dir "$RESULT_DIR" \
        --with_noise \
        --n_jobs "$N_JOBS" \
        --timeout "$TIMEOUT_SECONDS" \
        --env_name "$env_name" \
        2>&1 | tee -a "$RESULT_DIR/$method-run.log"
}

# MDBench iterates over datasets sequentially.  Run methods sequentially as
# well so that their wall-clock training times are comparable.
# run_method sindy dongming
# run_method esindy dongming
# run_method pysr dongming
# run_method operon dongming-numpy2
# run_method eql dongming-numpy2
# run_method dso dongming-dso
# run_method odeformer dongming-odeformer
# run_method e2e dongming-e2e
run_method seek mdbench-seek

conda run -n base python scripts/combine_results.py \
    --result_dir "$RESULT_DIR" \
    --output_dir "$RESULT_DIR"
conda run -n base python scripts/visualize_results.py \
    --results_dir "$RESULT_DIR" \
    --output_dir "$RESULT_DIR/figs"

echo "All methods finished."
echo "Combined results: $RESULT_DIR/combined.csv"
echo "Figure A10(a): $RESULT_DIR/figs/ode.pdf"
echo "Figure A11: $RESULT_DIR/figs/ode_train_time.png"

