"""Checks for archive protection, failed-run retry, and exact task coverage."""
from pathlib import Path
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_ablation as runner
from delivery_utils import clean_environment, protect_output


class DeliveryTests(unittest.TestCase):
    def test_complete_matrix_and_budget(self):
        tasks = runner.build_tasks()
        self.assertEqual(len(tasks), 540)
        for group, size in [('koopman', 120), ('weakflow', 120), ('pareto', 240), ('challenge', 60)]:
            rows = [r for r in tasks if r['experiment'] == group]
            self.assertEqual(len(rows), size)
            self.assertEqual(len({(r['system'], r['dt'], r['arm'], r['seed']) for r in rows}), size)
            self.assertTrue(all(Path(r['input']).is_file() and r['validation_fraction'] == .3 for r in rows))
        self.assertEqual({r['soft_budget_seconds'] for r in tasks if r['experiment'] == 'pareto' and r['arm'] == 'base'}, {0})
        self.assertEqual({r['soft_budget_seconds'] for r in tasks if r['experiment'] == 'pareto' and r['arm'] != 'base'}, {600})

    def test_archive_output_is_rejected(self):
        for name in ('dataset', '02_ablation', '03_hyperparameter_sensitivity'):
            with self.assertRaises(ValueError):
                protect_output(ROOT/name/'new_output')

    def test_environment_does_not_leak_other_ablations(self):
        with patch.dict(os.environ, {'ABL_KOOPMAN_OFF': '1', 'ABL_PARETO_DROP': '3', 'ABL_TIME_BUDGET': '1', 'SEED_PAIR_DIFF_TRIG': '1'}):
            env = clean_environment()
        self.assertFalse(any(k.startswith('ABL_') for k in env))
        self.assertNotIn('SEED_PAIR_DIFF_TRIG', env)

    def test_failed_attempt_retry_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/'run'
            args = ['run_ablation.py', '--experiment', 'koopman', '--only', 'duffing,0.1,base,0', '--output-dir', str(output)]
            with patch.object(sys, 'argv', args), patch.object(runner, 'run_logged', return_value=9), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as failure: runner.main()
            self.assertEqual(failure.exception.code, 1)
            self.assertEqual(json.loads((output/'run_report.json').read_text())['n_failures'], 1)
            def complete(command, log, env, timeout):
                target = Path(command[command.index('--output') + 1])
                target.write_text(json.dumps({'equations': ['dx1/dt = x2'], 'time_budget_limited': False}))
                return 0
            with patch.object(sys, 'argv', args+['--resume']), patch.object(runner, 'run_logged', side_effect=complete) as process, contextlib.redirect_stdout(io.StringIO()):
                runner.main()
                self.assertEqual(process.call_count, 1)
                runner.main()
                self.assertEqual(process.call_count, 1)
            self.assertEqual(len(list(output.rglob('*.meta.json'))), 2)
            self.assertEqual(json.loads((output/'run_report.json').read_text())['n_failures'], 0)

    def test_resume_rejects_changed_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/'run'; output.mkdir()
            (output/'plan.json').write_text('{}')
            args = ['run_ablation.py', '--experiment', 'koopman', '--only', 'duffing,0.1,base,0', '--output-dir', str(output), '--resume']
            with patch.object(sys, 'argv', args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                runner.main()
            self.assertEqual(failure.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
