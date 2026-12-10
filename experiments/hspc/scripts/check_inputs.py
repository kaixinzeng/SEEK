"""Verify the archived HSPC results and every reproducibility entry point."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RATES = ('05', '06', '10', '15', '30')


def missing_inputs(source_root, stage, project_root=None):
    project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    bio = Path(source_root) / 'bio'
    paths = [bio / 'hspc_30.h5ad']
    if stage == 'plots':
        paths += [bio / 'node.py', project_root / 'third_party/scDiffEq/src']
        paths += [bio / f'koopman_out_rate_{rate}.json' for rate in RATES]
    if stage == 'retrain':
        paths = [
            bio / 'rollout30.npz',
            bio / 'hspc_30.h5ad',
            project_root / 'engine/seek_hspc_identification.py',
        ]
    missing = [str(path) for path in paths if not path.exists()]
    return missing


def require_inputs(source_root, stage, project_root=None):
    missing = missing_inputs(source_root, stage, project_root=project_root)
    if missing:
        raise SystemExit('Cannot run this stage: required inputs are absent.\n' +
                         '\n'.join('  - ' + item for item in missing) +
                         '\nSee data/DATA.md. Archived figures and cache files remain available.')


def verify_archive(root, source_root):
    import numpy as np
    required = [root / 'figures/bio_celltype_legend.pdf']
    required += [root / f'figures/bio_streamlines_separate/bio_streamline_rate_{rate}.pdf' for rate in RATES]
    for path in required:
        if not path.is_file() or not path.read_bytes().startswith(b'%PDF'):
            raise ValueError(f'Missing or invalid archived PDF: {path}')
    with (root / 'results/bio_streamline_metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    records = json.loads((root / 'results/bio_streamline_metrics.json').read_text())
    assert len(rows) == len(records) == 5
    assert {str(row['rate']).zfill(2) for row in rows} == set(RATES)
    by_rate = {str(row['rate']).zfill(2): row for row in records}
    intervals = {'05': 1/5, '06': 1/6, '10': 1/10, '15': 1/15, '30': 1/30}
    for row in rows:
        rate = str(row['rate']).zfill(2)
        value = float(row['positive_direction_fraction'])
        assert 0 <= value <= 1
        assert np.isclose(float(row['sampling_interval']), intervals[rate])
        assert np.isclose(value, float(by_rate[rate]['positive_direction_fraction']))
        with np.load(root / f'results/bio_fields/rate_{rate}.npz', allow_pickle=False) as cache:
            grid, field, cells = cache['grid'], cache['field'], cache['v_umap']
            assert grid.shape == (2, 50) and field.shape == (2, 50, 50) and cells.shape == (3025, 2)
            assert np.isfinite(grid).all() and np.isfinite(field).any()
            assert (np.diff(grid, axis=1) > 0).all()
    availability = {
        stage: not missing_inputs(source_root, stage, project_root=root)
        for stage in ('metrics', 'plots', 'retrain')
    }
    return {
        'archive_integrity': 'passed',
        'rates': list(RATES),
        'figures': 6,
        'metric_recomputation_inputs': 'available' if availability['metrics'] else 'missing',
        'full_figure_redraw_inputs': 'available' if availability['plots'] else 'missing',
        'identification_rerun_inputs_and_engine': 'available' if availability['retrain'] else 'missing',
    }


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['archive', 'metrics', 'legend', 'plots', 'retrain'], default='archive')
    parser.add_argument('--source-root', type=Path, default=root / 'data')
    args = parser.parse_args()
    if args.stage == 'archive':
        print(json.dumps(verify_archive(root, args.source_root), indent=2))
    else:
        require_inputs(args.source_root, args.stage, project_root=root)
        print(f'{args.stage}: all required paths are present.')


if __name__ == '__main__':
    main()
