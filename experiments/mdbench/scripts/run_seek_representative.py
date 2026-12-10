"""Run one archived MDBench condition with the bundled SEEK engine."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    source = project / "reproduction" / "source"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="population-growth-naive")
    parser.add_argument("--snr", choices=("Clean", "40", "30", "20", "10"), default="Clean")
    parser.add_argument("--output", type=Path, default=project / "outputs" / "representative_case")
    args = parser.parse_args()

    suffix = "" if args.snr == "Clean" else f"_snr_{args.snr}"
    input_path = source / "data" / "ode" / args.dataset / f"{args.dataset}{suffix}.npz"
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    args.output.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(source))
    from mdbench.algorithms.ode.seek.regressor import Estimator

    with np.load(input_path, allow_pickle=False) as data:
        t = np.asarray(data["t"], dtype=float)
        u = np.asarray(data["u"], dtype=float)
        du_true = np.asarray(data["du"], dtype=float)
    n_train = int(0.8 * len(t))
    n_test = int(0.2 * len(t))
    config = json.loads((project / "configs" / "seek_mdbench.json").read_text(encoding="utf-8"))
    estimator = Estimator(
        symbol_names=[f"u{i}" for i in range(u.shape[1])],
        target_names=[f"u{i}" for i in range(u.shape[1])],
        random_seed=config["random_seed"],
        validation_fraction=config["validation_fraction"],
        max_windows=config["max_windows"],
        window_length=config["window_length"],
        max_active_per_dim=config["max_active_per_dim"],
    )
    started = time.perf_counter()
    estimator.fit(t[:n_train], u[:n_train], du_true[:n_train])
    seconds = time.perf_counter() - started
    prediction = estimator.predict(t[-n_test:], u[-n_test:])
    denominator = float(np.sum(du_true[-n_test:] ** 2) + 1e-10)
    nmse = float(np.sum((du_true[-n_test:] - prediction) ** 2) / denominator)
    equation = estimator.to_str()

    record = {
        "method": "SEEK",
        "dataset": args.dataset,
        "snr": args.snr,
        "input": input_path.relative_to(project).as_posix(),
        "input_sha256": sha256(input_path),
        "engine_sha256": sha256(source / "seek_engine.py"),
        "adapter_sha256": sha256(source / "mdbench" / "algorithms" / "ode" / "seek" / "regressor.py"),
        "config": config,
        "train_indices": [0, n_train - 1],
        "test_indices": [len(t) - n_test, len(t) - 1],
        "train_seconds": seconds,
        "test_derivative_nmse": nmse,
        "complexity": int(estimator.complexity()),
        "equation": equation,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "sympy", "matplotlib")
        },
    }
    (args.output / "seek_result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (args.output / "equation.txt").write_text(equation + "\n", encoding="utf-8")
    np.savetxt(
        args.output / "test_derivatives.csv",
        np.column_stack([t[-n_test:], du_true[-n_test:], prediction]),
        delimiter=",",
        header="time," + ",".join(f"true_du{i}" for i in range(u.shape[1])) + "," + ",".join(f"pred_du{i}" for i in range(u.shape[1])),
        comments="",
    )
    fig, axes = plt.subplots(u.shape[1], 1, figsize=(6.4, 2.5 * u.shape[1]), squeeze=False)
    for index, axis in enumerate(axes[:, 0]):
        axis.plot(t[-n_test:], du_true[-n_test:, index], label="Reference", color="#444444")
        axis.plot(t[-n_test:], prediction[:, index], label="SEEK", color="#2C6DA1", linestyle="--")
        axis.set_ylabel(f"du{index}/dt")
        axis.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False)
    axes[-1, 0].set_xlabel("t")
    fig.tight_layout()
    fig.savefig(args.output / "test_derivative_prediction.png", dpi=180)
    plt.close(fig)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
