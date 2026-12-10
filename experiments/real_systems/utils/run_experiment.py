"""Dispatch root-level method scripts to the bundled real-system settings."""

from __future__ import annotations

import argparse
import ast
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PYSR_PRESET = ROOT / "utils/pysr_configs/flag_dt0p2_paper.json"


def apply_paper_preset(command: list[str], method: str, case, name: str) -> list[str]:
    """Expose the archived retry protocol without changing identification code."""
    config = json.loads(PYSR_PRESET.read_text(encoding="utf-8"))
    if (name != config["preset"] or method != config["method"]
            or case.system != config["system"]
            or not abs(float(case.dt_label)-config["training_dt"]) < 1e-9):
        raise ValueError("This preset requires PySR, Inverted_Flag and --dt 0.2")
    tree = ast.parse((ROOT / "PySR.py").read_text(encoding="utf-8-sig"))
    grid = next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                and n.target.id == "PYSR_HYPERPARAMETER_GRID")
    if json.loads(json.dumps(grid)) != config["hyperparameter_grid"]:
        raise ValueError("Bundled PySR search grid differs from the archived preset")
    output = list(command)
    for flag, value in config["native_options"].items():
        if flag in output:
            index = output.index(flag)
            del output[index:index+2]
        output.extend((flag, value))
    output.append("--tune")
    return output


def dispatch(method: str) -> None:
    """Keep native data-file CLIs; route named-system calls through this adapter."""
    options = {arg.split("=", 1)[0] for arg in sys.argv[1:]}
    native = {"--data", "--input", "--datapath", "-q"}
    if "--system" in options or not options.intersection(native):
        raise SystemExit(main(method))


def pse_command(case, tag: str, gpu: int, cpu: bool) -> list[str]:
    from run_benchmarks import result_dir

    return [
        os.environ.get("PSE_PYTHON", sys.executable), str(ROOT / "PSE.py"),
        "--experiment_name", case.system, "--yaml_file", "result.yaml",
        "--datapath", str(case.train_path), "--dt", case.dt_label,
        "--outdir", str(result_dir("PSE", case, tag).parent),
        "--train-ratio", "0.8", "--test-data", str(case.test_path),
        "--test-dt", format(case.test_dt, ".17g"),
        "--operators", repr(["Add", "Sub", "Mul", "SemiDiv", "Identity", "Pow2",
                              "Pow3", "Sin", "Cos", "Tanh", "Abs", "Exp"]),
        "--n_inputs", "4" if case.system == "Inverted_Flag" else "3",
        "--n_down_sample", "3000", "--use_constant", "true", "--topk", "10",
        "--probe", "None", "--save_derivative_csv", "false", "--time_limit", "600",
        "--gpu_index", str(gpu), "--use_cpu", str(cpu).lower(),
        *(["--test-trajectory-indices", ",".join(map(str, case.test_indices))]
          if case.test_indices is not None else []),
    ]


def main(method: str) -> int:
    from run_benchmarks import cases, command, result_dir

    all_cases = cases()
    systems = tuple(dict.fromkeys(case.system for case in all_cases))
    parser = argparse.ArgumentParser(
        description=f"Run {method} with the bundled chronological 80/20 protocol."
    )
    parser.add_argument("--system", choices=(*systems, "all"))
    periods = parser.add_mutually_exclusive_group()
    periods.add_argument("--dt", type=float, help="One bundled training interval in seconds")
    periods.add_argument("--all-dts", action="store_true")
    parser.add_argument("--run-tag", default=datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--preset", choices=("paper-flag-pysr-dt0p2",),
                        help="Explicit archived Flag/PySR 0.2-s retry protocol")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="PSE only: use CPU execution")
    parser.add_argument("--dry-run", action="store_true", help="Check input paths and print commands only")
    args = parser.parse_args()
    if args.system is None:
        parser.print_help()
        return 0
    if args.dt is None and not args.all_dts:
        parser.error("Choose --dt or --all-dts.")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_tag) or args.run_tag in (".", ".."):
        parser.error("--run-tag must be a simple directory name, not '.' or '..'.")
    if args.gpu < 0 or (args.cpu and method != "PSE"):
        parser.error("--gpu must be nonnegative; --cpu is supported here only for PSE.")
    selected = [case for case in all_cases
                if (args.system == "all" or case.system == args.system)
                and (args.all_dts or abs(float(case.dt_label) - args.dt) < 1e-9)]
    if not selected:
        parser.error("No bundled configuration matches --system and --dt.")
    if args.preset and (method != "PySR" or len(selected) != 1
                        or selected[0].system != "Inverted_Flag"
                        or abs(float(selected[0].dt_label)-.2) >= 1e-9):
        parser.error("--preset paper-flag-pysr-dt0p2 requires PySR --system Inverted_Flag --dt 0.2")

    for case in selected:
        for source in (case.train_path, case.test_path):
            if not source.is_file():
                parser.error(f"Missing input: {source}")
        built = (pse_command(case, args.run_tag, args.gpu, args.cpu) if method == "PSE"
                 else command(method, case, args.run_tag))
        if args.preset:
            built = apply_paper_preset(built, method, case, args.preset)
        destination = result_dir(method, case, args.run_tag)
        if method == "PSE":
            destination = destination.parent / f"dt{float(case.dt_label):g}"
        print(shlex.join(built), flush=True)
        if args.dry_run:
            continue
        if destination.exists():
            parser.error(f"Output already exists: {destination}. Use a new --run-tag.")
        env = os.environ.copy()
        if method != "PSE":
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        threads = "2" if method == "PSE" else "1"
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = threads
        env.update(JULIA_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   XLA_PYTHON_CLIENT_PREALLOCATE="false")
        env.pop("JAX_PLATFORMS", None)
        completed = subprocess.run(built, cwd=ROOT, env=env)
        if destination.is_dir():
            configuration = dict(method=method, system=case.system, training_dt=float(case.dt_label),
                run_tag=args.run_tag, preset=args.preset, command=built,
                exit_code=completed.returncode, gpu=args.gpu)
            if args.preset:
                configuration["preset_sha256"] = hashlib.sha256(PYSR_PRESET.read_bytes()).hexdigest()
            (destination / "launcher_config.json").write_text(
                json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
        if completed.returncode:
            return completed.returncode
    return 0
