"""Run the bundled SEEK identification engine on the archived HSPC rollout."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", default="5,6,10,15,30")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--output", type=Path, default=project / "outputs" / "identification")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    command = [
        sys.executable,
        str(project / "engine" / "seek_hspc_identification.py"),
        "--rollout", str(project / "data" / "bio" / "rollout30.npz"),
        "--h5ad", str(project / "data" / "bio" / "hspc_30.h5ad"),
        "--output", str(args.output.resolve()),
        "--rates", args.rates,
        "--parallel-workers", str(args.workers),
        "--seed", "11",
        "--split-seed", "1234567",
        "--validation-fraction", "0.25",
        "--resource-tier", "1",
        "--max-active-per-dim", "9",
        "--mdl-complexity-weight", "0.01",
        "--min-heldout-improvement-fraction", "0.8",
        "--export-coef-rel-floor", "0.005",
        "--structure-switch-delta-bic", "1.0",
    ]
    if args.force:
        command.append("--force")
    print(" ".join(f'"{part}"' if " " in part else part for part in command))
    if not args.dry_run:
        subprocess.run(command, check=True, cwd=project)


if __name__ == "__main__":
    main()
