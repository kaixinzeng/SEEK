#!/bin/bash
#SBATCH --job-name=seek_preflight
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=validation/preflight-%j.out
#SBATCH --error=validation/preflight-%j.err
set -euo pipefail

# Submit from the power_system root. Slurm copies scripts to its spool, so do
# not derive the project directory from BASH_SOURCE inside a submitted job.
cd "${POWER_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit with sbatch from the power_system directory}}"
test -f SEEK.py
test -f benchmark_env.sh
export JULIA_BIN="${JULIA_BIN:-$HOME/julia_install/julia-1.10.3/bin/julia}"
BOOTSTRAP_PY="${BOOTSTRAP_PY:-$HOME/.conda/envs/power_env/bin/python}"
test -x "$BOOTSTRAP_PY"
test -x "$JULIA_BIN"
"$BOOTSTRAP_PY" -c 'import sys; assert sys.version_info >= (3,9), sys.version; print(sys.version)'
"$JULIA_BIN" --version
unset PY_HANDI PY_PSE PY_TOOLS PY_DATA PY_SINDY PY_WSINDY PY_PySR PY_EQL POWER_ALLOW_USER_SITE PYTHONPATH
export PYTHONNOUSERSITE=1

# First clean install: sbatch --export=ALL,INSTALL_ROLES=all ...
# Already installed: omit INSTALL_ROLES. Never overwrite a partial environment.
if [[ -n "${INSTALL_ROLES:-}" ]]; then
    IFS=',' read -r -a roles <<< "$INSTALL_ROLES"
    for role in "${roles[@]}"; do
        "$BOOTSTRAP_PY" -B environments/setup.py --role "$role" --julia "$JULIA_BIN"
    done
fi
source benchmark_env.sh
bash check_environment.sh --with-julia
"$PY_TOOLS" -B validate_package.py --report "validation/package_check_${SLURM_JOB_ID}.json"
"$PY_DATA" -B generate_data.py --check --all-dts
"$PY_TOOLS" -B tests/test_seek_precision.py
# PSRN is deliberately vendored, so pip distribution metadata may be absent.
# Imports and source identity are mandatory checks above; retain incomplete
# distribution-metadata observations without mistaking them for an import test.
"$PY_TOOLS" -B collect_environment_versions.py --allow-incomplete --output-dir "validation/environment_details_${SLURM_JOB_ID}"
"$PY_TOOLS" -B run_benchmarks.py --system all --all-dts --repeats 1 --dry-run
"$PY_TOOLS" -c 'import datetime,json,os,pathlib; job=os.environ["SLURM_JOB_ID"]; pathlib.Path("validation/server_preflight_"+job+".json").write_text(json.dumps({"passed":True,"job_id":job,"finished_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"training":False},indent=2)+"\n")'
echo 'PREFLIGHT PASSED; no model training was performed.'
