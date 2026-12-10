#!/bin/bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./benchmark_env.sh
"$PY_TOOLS" -B environments/check_runtime.py "$@"
