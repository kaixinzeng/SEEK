#!/bin/bash
# Source this file from any directory. All defaults are package-relative.
POWER_PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PY_HANDI="${PY_HANDI:-$POWER_PACKAGE_DIR/.envs/power/bin/python}"
export PY_PSE="${PY_PSE:-$PY_HANDI}"
export PY_SINDY="${PY_SINDY:-$POWER_PACKAGE_DIR/.envs/sparse/bin/python}"
export PY_WSINDY="${PY_WSINDY:-$PY_SINDY}"
export PY_PySR="${PY_PySR:-$POWER_PACKAGE_DIR/.envs/pysr/bin/python}"
export PY_EQL="${PY_EQL:-$POWER_PACKAGE_DIR/.envs/eql/bin/python}"
export PY_TOOLS="${PY_TOOLS:-$PY_HANDI}"
export PY_DATA="${PY_DATA:-$PY_TOOLS}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
if [ "${POWER_ALLOW_USER_SITE:-0}" != 1 ]; then export PYTHONNOUSERSITE=1; fi
export PYTHONPATH="$POWER_PACKAGE_DIR/utils/core/pse_overlay${POWER_EXTRA_PYTHONPATH:+:$POWER_EXTRA_PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export PYTHON_JULIAPKG_PROJECT="$POWER_PACKAGE_DIR/.runtime/julia"
if [ -n "${JULIA_BIN:-}" ]; then
  export PYTHON_JULIAPKG_EXE="$JULIA_BIN"
  export PYSR_JULIA_PATH="$JULIA_BIN"
fi
export KOOPMAN_RESOURCE_TIER=2 WSINDY_K_STEP=2 POLY_ORDERS=1
export PSE_TORCH_THREADS=1 PSE_TIME_LIMIT=20
