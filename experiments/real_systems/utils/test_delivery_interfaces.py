"""Checks for source selection, PSE state-test outputs and the retry preset."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import result_sources as sources
from utils.run_experiment import apply_paper_preset, PYSR_PRESET
from evaluation.run_evaluation import evaluate_test_rollouts, save_pse_test_outputs


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.scope = patch.object(sources, "BUNDLE", self.root)
        self.scope.start()
        sources.configure_result_selection()

    def tearDown(self):
        sources.configure_result_selection()
        self.scope.stop()
        self.temp.cleanup()

    def directory(self, method, suffix):
        path = self.root / "Pendulum/results" / method / suffix
        path.mkdir(parents=True)
        return path

    def test_default_still_reads_archive(self):
        old = self.directory("PSE", "dt0.3")
        self.directory("PSE", "runs/new/dt0.3")
        self.assertEqual(sources.result_directory("Pendulum", "PSE", .3), old)

    def test_tag_replaces_only_the_selected_case(self):
        old = self.directory("PSE", "dt0.1")
        new = self.directory("PSE", "runs/new/dt0.3")
        sources.configure_result_selection(run_tag="new", system="Pendulum", method="PSE", training_dt=.3)
        self.assertEqual(sources.result_directory("Pendulum", "PSE", .3), new)
        self.assertEqual(sources.result_directory("Pendulum", "PSE", .1), old)

    def test_missing_selected_run_does_not_silently_use_archive(self):
        self.directory("PSE", "dt0.3")
        sources.configure_result_selection(run_tag="missing", system="Pendulum", method="PSE", training_dt=.3)
        with self.assertRaises(FileNotFoundError):
            sources.result_directory("Pendulum", "PSE", .3)

    def test_new_seek_tag_and_legacy_archive_names(self):
        old = self.directory("KODIS", "dt0.3")
        new = self.directory("SEEK", "runs/new/dt0.3")
        self.assertEqual(sources.result_directory("Pendulum", "SEEK", .3), old)
        sources.configure_result_selection(run_tag="new", method="SEEK")
        self.assertEqual(sources.result_directory("Pendulum", "SEEK", .3), new)

    def test_external_directory_is_explicit_and_metadata_checked(self):
        external = self.root / "external"
        external.mkdir()
        (external / "metrics.json").write_text(json.dumps({"system":"Pendulum", "training_dt":.3}))
        sources.configure_result_selection(result_dir=external, system="Pendulum", method="PSE", training_dt=.3)
        self.assertEqual(sources.result_directory("Pendulum", "PSE", .3), external.resolve())
        self.assertEqual(sources.display_path(external, ROOT), str(external.resolve()))
        with self.assertRaises(ValueError):
            sources.configure_result_selection(result_dir=external, system="Inverted_Flag", method="PSE", training_dt=.2)

    def test_ambiguous_dt_directories_are_rejected(self):
        self.directory("PSE", "dt0.3")
        self.directory("PSE", "dt0.30")
        with self.assertRaises(FileNotFoundError):
            sources.result_directory("Pendulum", "PSE", .3)

    def test_invalid_or_incomplete_source_selection_is_rejected(self):
        variants = [dict(method="PSE"), dict(run_tag="../new"),
                    dict(run_tag="new",system="Pendulum",training_dt=.9),
                    dict(result_dir=self.root), dict(run_tag="new",result_dir=self.root)]
        for kwargs in variants:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sources.configure_result_selection(**kwargs)


class PSEMetricTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.equation = self.directory / "result_equations.txt"

    def tearDown(self):
        self.temp.cleanup()

    def test_metrics_and_saved_predictions_use_state_error(self):
        self.equation.write_text("dx(1)/dt = 1\n")
        test = np.arange(8, dtype=float).reshape(1, 8, 1) * .03
        metrics = save_pse_test_outputs(self.directory, self.equation, test, .03, .3, 2., "Pendulum")
        prediction = np.load(self.directory / "rollout_predictions.npy")
        self.assertLess(metrics["rollout_mse"], 1e-25)
        self.assertEqual(metrics["rollout_mse"], float(np.mean((prediction-test)**2)))
        np.testing.assert_array_equal(prediction[:,0], test[:,0])
        saved = json.loads((self.directory / "metrics.json").read_text())
        self.assertEqual(saved["method"], "PSE")
        self.assertFalse(saved["test_used_for_selection"])
        self.assertEqual(saved["test_dt"], .03)

    def test_one_divergent_record_makes_mean_invalid(self):
        self.equation.write_text("dx(1)/dt = 100*x1\n")
        test = np.zeros((2, 11, 1))
        test[0] = 1.
        metrics = save_pse_test_outputs(self.directory, self.equation, test, .1, .3, 2., "Pendulum")
        self.assertIsNone(metrics["rollout_mse"])
        self.assertEqual(metrics["rollout_valid_rate"], .5)
        self.assertEqual(metrics["rollout_evaluation_status"], "divergent")
        self.assertEqual((self.directory / "test_rollout_mse.txt").read_text().strip(), "inf")
        saved = (self.directory / "metrics.json").read_text()
        self.assertNotIn("Infinity", saved)
        self.assertTrue(np.isnan(np.load(self.directory / "rollout_predictions.npy")[0]).any())

    def test_incomplete_vector_field_is_not_zero_filled(self):
        self.equation.write_text("dx(1)/dt = x2\n")
        with self.assertRaises(ValueError):
            evaluate_test_rollouts(self.equation, np.zeros((1,5,2)), .01)


class PresetTests(unittest.TestCase):
    def test_preset_matches_recorded_search_not_only_the_winner(self):
        config = json.loads(PYSR_PRESET.read_text())
        archive = json.loads((ROOT / config["archive_source"]).read_text())
        self.assertEqual(config["hyperparameter_grid"], archive["hyperparameter_grid"])
        self.assertEqual(config["seed"], archive["seed"])
        self.assertEqual(config["archived_selected_hyperparameters"], archive["selected_hyperparameters"])
        command = apply_paper_preset(["python", "PySR.py", "--n-jobs", "4"], "PySR",
                                     SimpleNamespace(system="Inverted_Flag",dt_label="0.2"), config["preset"])
        self.assertIn("--tune", command)
        self.assertEqual(command[command.index("--seed")+1], "42")
        self.assertEqual(command[command.index("--n-jobs")+1], "1")

    def test_preset_rejects_another_case(self):
        with self.assertRaises(ValueError):
            apply_paper_preset([], "PySR", SimpleNamespace(system="Pendulum",dt_label="0.3"),
                              "paper-flag-pysr-dt0p2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
