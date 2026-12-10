#!/bin/bash
#SBATCH --job-name=eql49_check
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=validation/eql49-%j.out
#SBATCH --error=validation/eql49-%j.err
set -euo pipefail
cd "${POWER_PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
source benchmark_env.sh
"$PY_TOOLS" -B evaluation/evaluate_model.py   --system 10_machine --dt 0.1   --equations power_systems/10_machine/results/EQL/dt0.1/seed49/equations_eval.txt   --output "validation/eql49-${SLURM_JOB_ID}.json"
