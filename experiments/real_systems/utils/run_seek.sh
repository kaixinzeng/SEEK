#!/usr/bin/env bash
# Run SEEK on all 12 real-system configurations.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEK_PYTHON="${SEEK_PYTHON:-$(command -v python3 || command -v python)}"
SEEK_RESULT_NAME="${SEEK_RESULT_NAME:-SEEK}"
SEEK_WORKERS="${SEEK_WORKERS:-1}"
SEEK_SEED="${SEEK_SEED:-0}"
DRY_RUN="${DRY_RUN:-0}"
RUN_ID="${SEEK_RUN_ID:-seek_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${SEEK_LOG_DIR:-${ROOT_DIR}/logs/${RUN_ID}}"

if [[ ! -x "${SEEK_PYTHON}" ]]; then
    printf 'SEEK Python not found: %s\n' "${SEEK_PYTHON}" >&2
    exit 1
fi
if [[ "${SEEK_WORKERS}" != "1" ]]; then
    printf 'The 80/0/20 SEEK adapter currently requires SEEK_WORKERS=1.\n' >&2
    exit 1
fi

arguments=(
    "${SEEK_PYTHON}" "${ROOT_DIR}/utils/run_seek.py"
    --system all
    --all-dts
    --result-name "${SEEK_RESULT_NAME}"
    --train-ratio 0.8
    --selection-on-training
    --validation-fraction 0
    --workers "${SEEK_WORKERS}"
    --seed "${SEEK_SEED}"
    --max-windows 16
    --window-length 48
    --rollout-sim-dt 0.01
    --rollout-max-abs 1000
    --skip-existing
)

if [[ "${DRY_RUN}" == "1" ]]; then
    printf '%q ' "${arguments[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "${LOG_DIR}"
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 \
PYTHONUNBUFFERED=1 \
"${arguments[@]}" 2>&1 | tee "${LOG_DIR}/run.log"
