"""Output protection and process handling shared by the delivery entry points."""
from pathlib import Path
import hashlib
import os
import signal
import subprocess

ROOT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protect_output(path):
    path = Path(path).resolve()
    for name in ('01_main_method', '02_ablation', '03_hyperparameter_sensitivity', 'dataset', 'configs', 'docs'):
        if path.is_relative_to(ROOT / name):
            raise ValueError(f'Output cannot be inside the fixed source/archive directory: {name}')
    if path == ROOT:
        raise ValueError('Use a separate output directory.')
    return path


def clean_environment():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith('ABL_') or key in ('SEED_PAIR_DIFF_TRIG', 'KOOPMAN_HARD_LIMIT'):
            env.pop(key)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def run_logged(command, log_path, env, timeout):
    """Keep failure logs; terminate the worker group on a timeout."""
    kwargs = {'start_new_session': True} if os.name != 'nt' else {}
    with Path(log_path).open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, **kwargs)
        try:
            return proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                               stdout=log, stderr=subprocess.STDOUT, check=False)
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()
            raise
