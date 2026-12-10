#!/usr/bin/env python3
"""Pendulum entry point for the revised EQL tuning protocol."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from EQL import DEFAULT_EXPERIMENT_CONFIG, main


if __name__ == "__main__":
    main(DEFAULT_EXPERIMENT_CONFIG)
