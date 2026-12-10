"""Read and audit saved six-method experiments. Never train or alter inputs."""
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

METHOD_ORDER = ['HANDI', 'PSE', 'WSINDy', 'SINDy', 'PySR', 'EQL']
colors = ['#50AAD8', '#d06569', '#C9A1CB', '#D8A0A7', '#F4B36B', '#4AB4B2']
COLORS = dict(zip(METHOD_ORDER, colors))
CASES = []  # The collecting command supplies the selected protocol explicitly.
TIME_FIELDS = {'HANDI': ('koopman.json', 'training_seconds'),
               'PSE': ('pse_result.yaml', 'all_dimensions_train_time_cost_seconds'),
               **{m: ('params.json', 'total_elapsed_seconds') for m in METHOD_ORDER[2:]}}
TIME_SCOPE = {
    'HANDI': 'Native discovery/search/selection/refit wall time; excludes loading/export/external test',
    'PSE': 'Sum of fit wall times over ALL operator groups and ALL state dimensions; excludes construction/preprocessing/export/external test',
    'WSINDy': 'Native tuning/refit/internal development evaluation wall time; excludes loading/export/external test',
    'SINDy': 'Native split/derivatives/tuning/refit/internal development evaluation wall time; excludes loading/export/external test',
    'PySR': 'Native split/derivatives/tuning/refit/internal development evaluation wall time; excludes import/loading/export/external test',
    'EQL': 'Native split/derivatives/tuning/refit/internal development evaluation wall time; excludes import/loading/export/external test'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12)


class Auditor:
    def __init__(self):
        self.hashes = {}

    def track(self, path):
        path = Path(path).resolve()
        value = sha(path)
        old = self.hashes.setdefault(str(path), value)
        require(old == value, f'Input changed during audit: {path}')
        return path

    def json(self, path):
        return read(self.track(path))

    def array(self, path):
        return np.load(self.track(path), allow_pickle=False)

    def unchanged(self):
        for path, value in self.hashes.items():
            require(sha(path) == value, f'Input changed during plotting: {path}')


def native_time(audit, run, method, seed, dt, dimension):
    filename, field = TIME_FIELDS[method]
    path = audit.track(run / filename)
    if method == 'PSE':
        import yaml
        payload = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
        require(close(payload['dt'], dt) and int(payload['hyperparameters']['seed']) == seed,
                f'Wrong PSE dt/seed: {path}')
        aliases = {'dx': 0, 'dy': 1, 'dz': 2}
        def index(v):
            return aliases[str(v).lower()] if str(v).lower() in aliases else int(v)
        dims = payload['dimensions']
        require([index(v) for v in payload['target_dims']] == list(range(dimension))
                and [index(d['target_dim']) for d in dims] == list(range(dimension)),
                f'PSE timing does not cover every dimension: {path}')
        value = float(payload[field])
        require(math.isclose(value, sum(float(d['all_operators_time_cost_seconds']) for d in dims),
                             rel_tol=1e-8, abs_tol=1e-5), f'PSE timing sum mismatch: {path}')
    else:
        payload = read(path)
        require(close(payload['time_step' if method == 'HANDI' else 'dt'], dt),
                f'Wrong native timing dt: {path}')
        saved_seed = payload['hyperparameters']['random_seed'] if method == 'HANDI' else payload.get('seed', seed)
        require(int(saved_seed) == seed, f'Wrong native timing seed: {path}')
        value = float(payload[field])
    require(math.isfinite(value) and value > 0, f'Missing/invalid native training time: {path}')
    return value, str(path), field

