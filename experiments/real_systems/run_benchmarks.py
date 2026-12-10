#!/usr/bin/env python3
"""Run the four baseline methods and SEEK in configurable GPU queues."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
from utils._runner import SYSTEM_DATA, SYSTEM_TEST_CONFIG

SYSTEM_ROOT = ROOT / "real systems"


METHODS = ("EQL", "SINDy", "SEEK", "PySR", "WSINDy")
BASELINE_PYTHON = Path(os.environ.get("BASELINE_PYTHON", sys.executable))
SEEK_PYTHON = Path(os.environ.get("SEEK_PYTHON", os.environ.get("KODIS_PYTHON", sys.executable)))


@dataclass(frozen=True)
class Case:
    system: str
    dt_label: str
    train_path: Path
    test_path: Path
    test_dt: float
    test_indices: tuple[int, ...] | None


def cases() -> list[Case]:
    jobs = []
    for system, training_files in SYSTEM_DATA.items():
        reference = SYSTEM_TEST_CONFIG[system]
        for dt_label, train_path in training_files.items():
            jobs.append(
                Case(
                    system=system,
                    dt_label=dt_label,
                    train_path=train_path,
                    test_path=reference["data"],
                    test_dt=float(reference["dt"]),
                    test_indices=reference.get("trajectory_indices"),
                )
            )
    return jobs


def training_rollout_step(dt: float) -> float:
    for step in (0.01, 0.00833, 0.005):
        if math.isclose(round(dt / step) * step, dt, rel_tol=1e-9, abs_tol=1e-12):
            return step
    return dt / math.ceil(dt / 0.01)


def result_dir(method: str, case: Case, tag: str) -> Path:
    return SYSTEM_ROOT / case.system / "results" / method / "runs" / tag / f"dt{case.dt_label}"


def command(method: str, case: Case, tag: str) -> list[str]:
    if method == "SEEK":
        return [
            str(SEEK_PYTHON), str(ROOT / "utils/run_seek.py"),
            "--system", case.system, "--dt", case.dt_label,
            "--result-name", "SEEK", "--outdir", str(result_dir(method, case, tag)),
            "--train-ratio", "0.8", "--selection-on-training",
            "--validation-fraction", "0", "--workers", "1",
            "--rollout-sim-dt", "0.01", "--rollout-max-abs", "1000",
            "--skip-existing",
        ]

    entry = {
        "EQL": ROOT / "utils/eql_configs" / f"{case.system}.py",
        "PySR": ROOT / "PySR.py",
        "SINDy": ROOT / "SINDy.py",
        "WSINDy": ROOT / "WSINDy.py",
    }[method]
    args = [
        str(BASELINE_PYTHON), str(entry),
        "--data", str(case.train_path), "--dt", case.dt_label,
        "--test-data", str(case.test_path),
        "--test-dt", format(case.test_dt, ".17g"),
        "--train-ratio", "0.8",
        "--outdir", str(result_dir(method, case, tag)),
    ]
    if case.test_indices is not None:
        args.extend(("--test-trajectory-indices", ",".join(map(str, case.test_indices))))
    step = format(training_rollout_step(float(case.dt_label)), ".17g")
    args.extend(("--rollout_dt" if method == "WSINDy" else "--rollout-dt", step))
    if method in ("EQL", "PySR", "SINDy"):
        args.extend(("--complexity-lam", "0.1"))
    if method == "PySR":
        args.extend(("--n-jobs", "1"))
    return args


def run_lane(gpu: int, assigned: list[Case], methods: list[str], tag: str, log_dir: Path) -> list[str]:
    failed = []
    for method in methods:
        for case in assigned:
            destination = result_dir(method, case, tag)
            label = f"{method} {case.system} dt={case.dt_label}"
            if (destination / "metrics.json").is_file():
                print(f"[gpu{gpu}] skip {label}: metrics.json exists", flush=True)
                continue
            job_log = log_dir / f"gpu{gpu}_{method}_{case.system}_dt{case.dt_label}.log"
            args = command(method, case, tag)
            env = os.environ.copy()
            env.update({
                "CUDA_VISIBLE_DEVICES": str(gpu),
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                "JULIA_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            })
            env.pop("JAX_PLATFORMS", None)
            print(f"[gpu{gpu}] start {label} -> {job_log}", flush=True)
            with job_log.open("w", encoding="utf-8") as output:
                output.write(shlex.join(args) + "\n")
                output.flush()
                completed = subprocess.run(args, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
            if completed.returncode:
                failed.append(label)
                print(f"[gpu{gpu}] FAILED {label} (exit {completed.returncode})", flush=True)
            else:
                print(f"[gpu{gpu}] done {label}", flush=True)
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", default=os.environ.get("RUN_TAG") or datetime.now().strftime("benchmark_%Y%m%d_%H%M%S"))
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--gpus", default=os.environ.get("BENCHMARK_GPUS", "0"),
                        help="Comma-separated GPU IDs; one serial queue per GPU (default: 0)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_tag) or args.run_tag in (".", ".."):
        parser.error("--run-tag may contain only letters, numbers, dots, underscores and hyphens")
    methods = [part.strip() for part in args.methods.split(",") if part.strip()]
    if not methods or len(methods) != len(set(methods)) or set(methods) - set(METHODS):
        parser.error(f"--methods must list distinct names from {METHODS}")
    if any(method != "SEEK" for method in methods) and not BASELINE_PYTHON.is_file():
        parser.error(f"Baseline Python not found: {BASELINE_PYTHON}")
    if "SEEK" in methods and not SEEK_PYTHON.is_file():
        parser.error(f"SEEK Python not found: {SEEK_PYTHON}")

    try:
        gpus = tuple(int(value.strip()) for value in args.gpus.split(","))
    except ValueError:
        parser.error("--gpus must contain comma-separated integer GPU IDs")
    if not gpus or len(set(gpus)) != len(gpus) or any(gpu < 0 for gpu in gpus):
        parser.error("--gpus must contain distinct nonnegative GPU IDs")

    all_cases = cases()
    queues = {gpu: all_cases[index::len(gpus)] for index, gpu in enumerate(gpus)}
    total = len(all_cases) * len(methods)
    print(f"[schedule] {total} tasks, methods={methods}, tag={args.run_tag}")
    for gpu, assigned in queues.items():
        print(f"[gpu{gpu}] {len(assigned) * len(methods)} tasks: " + ", ".join(f"{case.system}:{case.dt_label}" for case in assigned))
        for method in methods:
            for case in assigned:
                built = command(method, case, args.run_tag)
                if args.dry_run:
                    print(f"[gpu{gpu}] {shlex.join(built)}")
    if args.dry_run:
        return 0

    log_dir = ROOT / "logs" / args.run_tag
    log_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_tag": args.run_tag,
        "methods": methods,
        "gpu_lanes": {str(gpu): [f"{case.system}:dt{case.dt_label}" for case in assigned] for gpu, assigned in queues.items()},
        "gpu_compute_method": "EQL",
        "cpu_only_methods": [method for method in methods if method != "EQL"],
        "max_concurrent_processes": len(gpus),
        "cpu_threads_per_process": 1,
        "seek_workers": 1,
        "pysr_n_jobs": 1,
        "pse_rerun": False,
    }
    (log_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = {gpu: executor.submit(run_lane, gpu, assigned, methods, args.run_tag, log_dir) for gpu, assigned in queues.items()}
        failed = [label for future in futures.values() for label in future.result()]
    print(f"[schedule] finished: {total - len(failed)} succeeded/skipped, {len(failed)} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
