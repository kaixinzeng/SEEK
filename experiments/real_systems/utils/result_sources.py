"""Resolve the 72 selected runs in this standalone SEEK bundle.

This package uses normalized method folders and includes the Flag/PySR
retry at 0.2 s; only the selected current SEEK results are used here.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
BUNDLE = ROOT / "real systems"
SOURCE_COMMIT = "fd3a365 + 032e964; archived PSE"

METHOD_RESULT_ROOTS = {
    "SEEK": "KODIS",
    "PSE": "PSE",
    "WSINDy": "WSINDy",
    "SINDy": "SINDy",
    "PySR": "PySR",
    "EQL": "EQL",
}

EQUATION_FILENAMES = {
    "SEEK": "equations.txt",
    "PSE": "result_equations.txt",
    "WSINDy": "equations.txt",
    "SINDy": "equations.txt",
    "PySR": "pysr_equations.txt",
    "EQL": "equations.txt",
}

SYSTEM_NAMES = ("Pendulum", "Wheel_shimmy", "Neural_integration", "Inverted_Flag")
SYSTEM_PERIODS = {"Pendulum": (.1, .2, .3), "Wheel_shimmy": (.08, .095, .11),
                  "Neural_integration": (.01, .015, .02), "Inverted_Flag": (.1, .1666, .2)}


@dataclass(frozen=True)
class SourceSelection:
    run_tag: str | None = None
    result_dir: Path | None = None
    system: str | None = None
    method: str | None = None
    training_dt: float | None = None

    def matches(self, system: str, method: str, period: float) -> bool:
        return (self.system in (None, system) and self.method in (None, method)
                and (self.training_dt is None or math.isclose(
                    self.training_dt, period, rel_tol=0.0, abs_tol=5e-9)))


_SELECTION: SourceSelection | None = None


def configure_result_selection(*, run_tag=None, result_dir=None, system=None,
                               method=None, training_dt=None) -> None:
    """Override explicit cases; every nonselected case keeps its archive."""
    global _SELECTION
    if run_tag is not None and result_dir is not None:
        raise ValueError("Choose a run tag or a result directory, not both")
    if run_tag is None and result_dir is None:
        if any(v is not None for v in (system, method, training_dt)):
            raise ValueError("Source selectors require --run-tag or --result-dir")
        _SELECTION = None
        return
    if system is not None and system not in SYSTEM_NAMES:
        raise ValueError(f"Unknown source system: {system}")
    if method is not None and method not in EQUATION_FILENAMES:
        raise ValueError(f"Unknown source method: {method}")
    if training_dt is not None and (not math.isfinite(training_dt) or training_dt <= 0):
        raise ValueError("Source sampling interval must be positive and finite")
    if training_dt is not None and not any(
        math.isclose(training_dt, dt, rel_tol=0, abs_tol=5e-9)
        for name in ([system] if system is not None else SYSTEM_NAMES)
        for dt in SYSTEM_PERIODS[name]
    ):
        raise ValueError("Source selectors do not match any bundled sampling interval")
    if run_tag is not None and (not re.fullmatch(r"[A-Za-z0-9._-]+", run_tag)
                                or run_tag in (".", "..")):
        raise ValueError("Run tag must be a simple directory name")
    directory = None if result_dir is None else Path(result_dir).resolve()
    if directory is not None:
        if any(v is None for v in (system, method, training_dt)):
            raise ValueError("--result-dir requires --source-system, --source-method and --source-dt")
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        metadata_path = directory / "metrics.json"
        if metadata_path.is_file():
            metadata = _read_json(metadata_path)
            actual_system = metadata.get("system", metadata.get("experiment"))
            actual_dt = metadata.get("training_dt", metadata.get("dt"))
            if actual_system is not None and actual_system != system:
                raise ValueError(f"Result metadata belongs to {actual_system}, not {system}")
            if actual_dt is not None and not math.isclose(float(actual_dt), training_dt,
                                                         rel_tol=0, abs_tol=5e-9):
                raise ValueError("Result metadata and --source-dt do not match")
    _SELECTION = SourceSelection(run_tag, directory, system, method, training_dt)


def add_source_arguments(parser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run-tag", help="Read selected cases from results/<method>/runs/TAG/dt*")
    group.add_argument("--result-dir", type=Path, help="Use one explicitly selected fitted-result directory")
    parser.add_argument("--source-system", choices=SYSTEM_NAMES)
    parser.add_argument("--source-method", choices=tuple(EQUATION_FILENAMES))
    parser.add_argument("--source-dt", type=float)


def configure_from_args(args) -> None:
    configure_result_selection(run_tag=args.run_tag, result_dir=args.result_dir,
        system=args.source_system, method=args.source_method, training_dt=args.source_dt)
    if _SELECTION is not None:
        print(f"[sources] selected override: {_SELECTION}; nonselected cases use archives", flush=True)


def display_path(path: Path, root: Path = ROOT) -> str:
    """Keep archived relative paths while allowing external fresh results."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path.resolve())


@dataclass(frozen=True)
class ResultArtifacts:
    system: str
    method: str
    training_dt: float
    result_dir: Path
    equation_file: Path
    test_file: Path
    test_dt: float
    equation_complexity: int
    train_time_seconds: float


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def result_root(system: str, method: str) -> Path:
    try:
        directory = METHOD_RESULT_ROOTS[method]
    except KeyError as exc:
        raise KeyError(f"No authoritative rerun is configured for {method}") from exc
    return BUNDLE / system / "results" / directory


def result_directory(system: str, method: str, training_dt: float | str) -> Path:
    """Return the unique ``dt*`` directory matching a numerical period.

    Numerical matching deliberately accepts both ``dt0.02`` and ``dt0.020``.
    """
    target = float(training_dt)
    root = result_root(system, method)
    if _SELECTION is not None and _SELECTION.matches(system, method, target):
        if _SELECTION.result_dir is not None:
            return _SELECTION.result_dir
        # New SEEK runs use SEEK; older tagged runs may retain KODIS.
        roots = [BUNDLE / system / "results" / method / "runs" / _SELECTION.run_tag]
        legacy = root / "runs" / _SELECTION.run_tag
        if legacy not in roots:
            roots.append(legacy)
    else:
        roots = [root]
    matches: list[Path] = []
    for selected_root in roots:
        for candidate in selected_root.glob("dt*"):
            if not candidate.is_dir():
                continue
            try:
                value = float(candidate.name[2:])
            except ValueError:
                continue
            if math.isclose(value, target, rel_tol=0.0, abs_tol=5.0e-9):
                matches.append(candidate)
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one dt directory for {system}/{method}/{target:g} in {roots}; found {matches}"
        )
    return matches[0]


def equation_path(system: str, method: str, training_dt: float | str) -> Path:
    path = result_directory(system, method, training_dt) / EQUATION_FILENAMES[method]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _pse_metadata(path: Path) -> tuple[float, int, float]:
    """Read the three scalar fields needed from PSE's compact YAML output."""
    text = path.read_text(encoding="utf-8")

    def one(pattern: str, label: str) -> str:
        found = re.search(pattern, text, flags=re.MULTILINE)
        if found is None:
            raise ValueError(f"Missing PSE {label} in {path}")
        return found.group(1)

    test_dt = float(one(r"^  test_dt:\s*([^\s#]+)", "test_dt"))
    train_time = float(
        one(
            r"^all_dimensions_train_time_cost_seconds:\s*([^\s#]+)",
            "training time",
        )
    )
    complexities = [
        int(value)
        for value in re.findall(r"^  complexity:\s*([0-9]+)\s*$", text, flags=re.MULTILINE)
    ]
    if not complexities:
        raise ValueError(f"Missing per-dimension PSE complexity in {path}")
    return test_dt, sum(complexities), train_time


def artifacts(system: str, method: str, training_dt: float | str) -> ResultArtifacts:
    directory = result_directory(system, method, training_dt)
    equation_file = equation_path(system, method, training_dt)
    test_file = directory / "test_trajectories.npy"
    if not test_file.is_file():
        raise FileNotFoundError(test_file)

    if method == "PSE":
        metrics = directory / "metrics.json"
        data = _read_json(metrics) if metrics.is_file() else {}
        if all(data.get(k) is not None for k in ("test_dt", "equation_complexity", "train_time_seconds")):
            test_dt = float(data["test_dt"])
            complexity = int(data["equation_complexity"])
            train_time = float(data["train_time_seconds"])
        else:
            test_dt, complexity, train_time = _pse_metadata(directory / "result.yaml")
    elif method in {"SINDy", "WSINDy", "EQL", "PySR"}:
        data = _read_json(directory / "params.json")
        test_dt = float(data["data_split"]["test_dt"])
        complexity = int(data["best_complexity"])
        train_time = float(data["total_elapsed_seconds"])
    else:
        data = _read_json(directory / "metrics.json")
        if "test_dt" in data:
            test_dt = float(data["test_dt"])
        else:
            test_dt = float(data["data_split"]["test_dt"])
        complexity = int(data["equation_complexity"])
        train_time = float(data["train_time_seconds"])

    return ResultArtifacts(
        system=system,
        method=method,
        training_dt=float(training_dt),
        result_dir=directory,
        equation_file=equation_file,
        test_file=test_file,
        test_dt=test_dt,
        equation_complexity=complexity,
        train_time_seconds=train_time,
    )
