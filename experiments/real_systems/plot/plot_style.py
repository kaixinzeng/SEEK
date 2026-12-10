"""Shared colors, method order, periods, and record indexing."""

METHODS = ("PSE", "WSINDy", "SINDy", "PySR", "EQL", "SEEK")

COLORS = {
    "SEEK": "#50AAD8",
    "PSE": "#D06569",
    "WSINDy": "#C9A1CB",
    "SINDy": "#D8A0A7",
    "PySR": "#F4B36B",
    "EQL": "#4AB4B2",
}

DT_ORDER = {
    "Pendulum": ("0.1", "0.2", "0.3"),
    "Inverted_Flag": ("0.1", "0.1666", "0.2"),
    "Neural_integration": ("0.01", "0.015", "0.02"),
    "Wheel_shimmy": ("0.08", "0.095", "0.11"),
}

MSE_DISPLAY_CAP = 1e3

def record_index(records: list[dict]) -> dict[tuple[str, str, str], dict]:
    return {(r["system"], r["dt"], r["method"]): r for r in records}
