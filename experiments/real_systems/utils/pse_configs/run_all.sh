#!/usr/bin/env bash
# Run the PSRN/PSE baseline for all four real systems.
# Each operator group is fit for every state derivative using the first 80% only.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE_CONDA="${HOME}/kq/shijie/.miniforge3/bin/conda"
PSE_ENV="${PSE_ENV:-shijie}"
PSE_RESULT_NAME="${PSE_RESULT_NAME:-PSE}"
DRY_RUN="${DRY_RUN:-0}"
TIME_LIMIT="${PSE_TIME_LIMIT:-600}"
# Match the archived PSE operator configuration. This flat
# list is evaluated as one PSRN operator library for each state derivative.
OPERATOR_GROUPS="${PSE_OPERATOR_GROUPS:-['Add','Sub','Mul','SemiDiv','Identity','Pow2','Pow3','Sin','Cos','Tanh','Abs','Exp']}"
PSE_N_INPUTS="${PSE_N_INPUTS:-}"
N_DOWN_SAMPLE="${PSE_N_DOWN_SAMPLE:-3000}"
USE_CONSTANT="${PSE_USE_CONSTANT:-true}"
PSRN_TOPK="${PSE_PSRN_TOPK:-10}"
CPU_THREADS="${PSE_CPU_THREADS:-2}"
LOG_ROOT="${PSE_LOG_ROOT:-${ROOT_DIR}/logs/${PSE_RESULT_NAME}}"
PSE_SEPARATE_GPU_QUEUES="${PSE_SEPARATE_GPU_QUEUES:-0}"
PSE_GPU_PENDULUM="${PSE_GPU_PENDULUM:-9}"
PSE_GPU_FLAG="${PSE_GPU_FLAG:-0}"
PSE_GPU_NEURAL="${PSE_GPU_NEURAL:-9}"
PSE_GPU_WHEEL="${PSE_GPU_WHEEL:-0}"
PSE_GPU_FLAG_WHEEL_QUEUE="${PSE_GPU_FLAG_WHEEL_QUEUE:-0}"
PSE_GPU_PENDULUM_NEURAL_QUEUE="${PSE_GPU_PENDULUM_NEURAL_QUEUE:-9}"
WHEEL_TEST_DATA="${WHEEL_TEST_DATA:-${ROOT_DIR}/real systems/Wheel_shimmy/data/reference_trajectories.npy}"
WHEEL_TEST_DT="${WHEEL_TEST_DT:-0.005}"

if [[ -n "${CONDA_BIN:-}" ]]; then
    :
elif [[ -x "${WORKSPACE_CONDA}" ]]; then
    CONDA_BIN="${WORKSPACE_CONDA}"
elif command -v conda >/dev/null 2>&1; then
    CONDA_BIN="$(command -v conda)"
else
    printf 'Cannot find conda. Set CONDA_BIN to the conda executable path.\n' >&2
    exit 1
fi

if [[ ! -x "${CONDA_BIN}" ]]; then
    printf 'CONDA_BIN is not executable: %s\n' "${CONDA_BIN}" >&2
    exit 1
fi

run_pse() {
    local experiment="$1"
    local data_file="$2"
    local dt="$3"
    local default_n_inputs="$4"
    local test_file="$5"
    local test_dt="$6"
    local test_indices="${7:-}"
    local test_mean="${8:-}"
    local test_std="${9:-}"
    local n_inputs="${PSE_N_INPUTS:-${default_n_inputs}}"
    local result_dir="results/${PSE_RESULT_NAME}/dt${dt}"
    local test_arguments=(--train-ratio 0.8 --test-data "${test_file}" --test-dt "${test_dt}")
    [[ -z "${test_indices}" ]] || test_arguments+=(--test-trajectory-indices "${test_indices}")
    [[ -z "${test_mean}" ]] || test_arguments+=(--test-standardize-mean "${test_mean}")
    [[ -z "${test_std}" ]] || test_arguments+=(--test-standardize-std "${test_std}")

    if [[ ! -f "${test_file}" ]]; then
        printf 'Common high-resolution test file not found: %s\n' "${test_file}" >&2
        return 1
    fi

    printf '\n[PSE] %s, dt=%s\n' "${experiment}" "${dt}"
    if [[ "${DRY_RUN}" == "1" ]]; then
        printf '  %q run --no-capture-output -n %q python %q --experiment_name %q --datapath %q --dt %q --time_limit %q --gpu_index %q\n' \
            "${CONDA_BIN}" "${PSE_ENV}" "${ROOT_DIR}/PSE.py" \
            "${experiment}" "${data_file}" "${dt}" "${TIME_LIMIT}" "${GPU_INDEX}"
        return 0
    fi
    (
        cd "${ROOT_DIR}/real systems/${experiment}"
        if [[ -e "${result_dir}" ]]; then
            printf "Existing output retained: %s\n" "${result_dir}"
            return 0
        fi
        OMP_NUM_THREADS="${CPU_THREADS}" \
        MKL_NUM_THREADS="${CPU_THREADS}" \
        OPENBLAS_NUM_THREADS="${CPU_THREADS}" \
        PYTHONNOUSERSITE=1 "${CONDA_BIN}" run --no-capture-output -n "${PSE_ENV}" \
            python "${ROOT_DIR}/PSE.py" \
            --experiment_name "${experiment}" \
            --yaml_file result.yaml \
            --datapath "${data_file}" \
            --dt "${dt}" \
            --outdir "${ROOT_DIR}/real systems/${experiment}/results/${PSE_RESULT_NAME}" \
            --operators "${OPERATOR_GROUPS}" \
            --n_inputs "${n_inputs}" \
            --n_down_sample "${N_DOWN_SAMPLE}" \
            --use_constant "${USE_CONSTANT}" \
            --topk "${PSRN_TOPK}" \
            --probe None \
            --save_derivative_csv false \
            --time_limit "${TIME_LIMIT}" \
            --gpu_index "${GPU_INDEX}" \
            "${test_arguments[@]}"
    )
}

run_system() {
    case "$1" in
        Pendulum)
            run_pse Pendulum data/train_dt0.1.npy 0.1 3 "${ROOT_DIR}/real systems/Pendulum/data/reference_trajectory.npy" "0.008333333333333333"
            run_pse Pendulum data/train_dt0.2.npy 0.2 3 "${ROOT_DIR}/real systems/Pendulum/data/reference_trajectory.npy" "0.008333333333333333"
            run_pse Pendulum data/train_dt0.3.npy 0.3 3 "${ROOT_DIR}/real systems/Pendulum/data/reference_trajectory.npy" "0.008333333333333333"
            ;;
        Inverted_Flag)
            run_pse Inverted_Flag data/train_dt0.1.npy 0.1 4 "${ROOT_DIR}/real systems/Inverted_Flag/data/reference_trajectory.npy" "0.03333333333333333" "0"
            run_pse Inverted_Flag data/train_dt0.1666.npy 0.1666 4 "${ROOT_DIR}/real systems/Inverted_Flag/data/reference_trajectory.npy" "0.03333333333333333" "0"
            run_pse Inverted_Flag data/train_dt0.2.npy 0.2 4 "${ROOT_DIR}/real systems/Inverted_Flag/data/reference_trajectory.npy" "0.03333333333333333" "0"
            ;;
        Neural_integration)
            run_pse Neural_integration data/train_dt0.01.npy 0.01 3 "${ROOT_DIR}/real systems/Neural_integration/data/train_dt0.01.npy" "0.01"
            run_pse Neural_integration data/train_dt0.015.npy 0.015 3 "${ROOT_DIR}/real systems/Neural_integration/data/train_dt0.01.npy" "0.01"
            run_pse Neural_integration data/train_dt0.020.npy 0.020 3 "${ROOT_DIR}/real systems/Neural_integration/data/train_dt0.01.npy" "0.01"
            ;;
        Wheel_shimmy)
            run_pse Wheel_shimmy data/train_dt0.08.npy 0.08 3 "${WHEEL_TEST_DATA}" "${WHEEL_TEST_DT}"
            run_pse Wheel_shimmy data/train_dt0.095.npy 0.095 3 "${WHEEL_TEST_DATA}" "${WHEEL_TEST_DT}"
            run_pse Wheel_shimmy data/train_dt0.11.npy 0.11 3 "${WHEEL_TEST_DATA}" "${WHEEL_TEST_DT}"
            ;;
        *)
            printf 'Unknown system: %s\n' "$1" >&2
            return 2
            ;;
    esac
}

run_gpu_group() {
    local gpu_index="$1"
    shift
    local log_dir="${LOG_ROOT}/pse_gpu${gpu_index}"
    GPU_INDEX="${gpu_index}"
    mkdir -p "${log_dir}"

    for system in "$@"; do
        printf '[PSE] starting %s on physical GPU %s\n' "${system}" "${gpu_index}"
        run_system "${system}" >"${log_dir}/${system}.log" 2>&1
    done

    printf '[PSE] GPU %s queue completed.\n' "${gpu_index}"
}

pids=()
if [[ "${PSE_SEPARATE_GPU_QUEUES}" == "1" ]]; then
    mkdir -p \
        "${LOG_ROOT}/pse_gpu${PSE_GPU_PENDULUM}" \
        "${LOG_ROOT}/pse_gpu${PSE_GPU_FLAG}" \
        "${LOG_ROOT}/pse_gpu${PSE_GPU_NEURAL}" \
        "${LOG_ROOT}/pse_gpu${PSE_GPU_WHEEL}"
    run_gpu_group "${PSE_GPU_PENDULUM}" Pendulum \
        >"${LOG_ROOT}/pse_gpu${PSE_GPU_PENDULUM}/launcher.log" 2>&1 &
    pids+=("$!")
    run_gpu_group "${PSE_GPU_FLAG}" Inverted_Flag \
        >"${LOG_ROOT}/pse_gpu${PSE_GPU_FLAG}/launcher.log" 2>&1 &
    pids+=("$!")
    run_gpu_group "${PSE_GPU_NEURAL}" Neural_integration \
        >"${LOG_ROOT}/pse_gpu${PSE_GPU_NEURAL}/launcher.log" 2>&1 &
    pids+=("$!")
    run_gpu_group "${PSE_GPU_WHEEL}" Wheel_shimmy \
        >"${LOG_ROOT}/pse_gpu${PSE_GPU_WHEEL}/launcher.log" 2>&1 &
    pids+=("$!")
else
    if [[ "${PSE_GPU_FLAG_WHEEL_QUEUE}" == "${PSE_GPU_PENDULUM_NEURAL_QUEUE}" ]]; then
        mkdir -p "${LOG_ROOT}/pse_gpu${PSE_GPU_FLAG_WHEEL_QUEUE}"
        run_gpu_group "${PSE_GPU_FLAG_WHEEL_QUEUE}" \
            Inverted_Flag Wheel_shimmy Pendulum Neural_integration \
            >"${LOG_ROOT}/pse_gpu${PSE_GPU_FLAG_WHEEL_QUEUE}/launcher.log" 2>&1 &
        pids+=("$!")
    else
        mkdir -p \
            "${LOG_ROOT}/pse_gpu${PSE_GPU_FLAG_WHEEL_QUEUE}" \
            "${LOG_ROOT}/pse_gpu${PSE_GPU_PENDULUM_NEURAL_QUEUE}"
        run_gpu_group "${PSE_GPU_FLAG_WHEEL_QUEUE}" Inverted_Flag Wheel_shimmy \
            >"${LOG_ROOT}/pse_gpu${PSE_GPU_FLAG_WHEEL_QUEUE}/launcher.log" 2>&1 &
        pids+=("$!")
        run_gpu_group "${PSE_GPU_PENDULUM_NEURAL_QUEUE}" Pendulum Neural_integration \
            >"${LOG_ROOT}/pse_gpu${PSE_GPU_PENDULUM_NEURAL_QUEUE}/launcher.log" 2>&1 &
        pids+=("$!")
    fi
fi

failed=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        failed=1
    fi
done

if [[ "${failed}" -ne 0 ]]; then
    printf '\nSome PSE GPU queues failed. See logs in %s\n' "${LOG_ROOT}" >&2
    exit 1
fi

printf '\nAll PSE runs completed.\n'
