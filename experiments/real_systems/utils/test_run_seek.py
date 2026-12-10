"""Fast checks for the SEEK real-system call adapter."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from run_seek import (
    adapt_for_training_selection,
    paired_selection_windows,
)


class SelectionAdapterTests(unittest.TestCase):
    def test_each_internal_split_gets_all_development_windows(self) -> None:
        for count in (2, 3, 16):
            windows = np.arange(count * 12, dtype=float).reshape(count, 4, 3)
            for seed in (0, 11, 3407):
                with self.subTest(count=count, seed=seed):
                    paired = paired_selection_windows(windows, seed)
                    indices = np.arange(len(paired))
                    np.random.default_rng(seed).shuffle(indices)
                    np.testing.assert_array_equal(paired[indices[:count]], windows)
                    np.testing.assert_array_equal(paired[indices[count:]], windows)

    def test_call_adapter_keeps_original_flow_source(self) -> None:
        module = SimpleNamespace()
        original = np.arange(24, dtype=float).reshape(2, 4, 3)

        def native_fit(values, dt, seed=11, val_split=0.25, **kwargs):
            self.assertEqual(val_split, 0.5)
            self.assertIs(kwargs["flow_source"], original)
            indices = np.arange(len(values))
            np.random.default_rng(seed).shuffle(indices)
            midpoint = len(values) // 2
            np.testing.assert_array_equal(
                values[indices[:midpoint]], values[indices[midpoint:]]
            )
            return {"fitted": True}

        def native_discover(values, dt, random_seed=11, validation_fraction=0.25, **kwargs):
            self.assertEqual(validation_fraction, 0.5)
            self.assertEqual(kwargs["parallel_workers"], 1)
            self.assertTrue(
                module.fit_koopman_dag(
                    values, dt, seed=random_seed, val_split=validation_fraction,
                    flow_source=original,
                )["fitted"]
            )
            return SimpleNamespace(hyperparameters={})

        module.fit_koopman_dag = native_fit
        module.discover_symbolic_dynamics = native_discover
        adapt_for_training_selection(module)
        result = module.discover_symbolic_dynamics(
            original, 0.1, random_seed=0, validation_fraction=0.0,
            selection_on_training=True, parallel_workers=1,
        )
        self.assertEqual(result.hyperparameters["effective_validation_fraction"], 0.0)
        self.assertEqual(result.diagnostics["parallel_workers"], 1)


if __name__ == "__main__":
    unittest.main()
