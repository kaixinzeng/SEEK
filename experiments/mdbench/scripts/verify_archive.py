"""Check local archive consistency; does not certify training reproducibility."""
from pathlib import Path
import json
import pandas as pd
from mdbench_utils import load_combined, load_ground_truth, dataset_slug


def main():
    root = Path(__file__).resolve().parents[1]
    combined = load_combined()
    truth = load_ground_truth()
    audit = pd.read_csv(root / 'results/mdbench_recovery_audit.csv')
    table = pd.read_csv(root / 'results/mdbench_full_table.csv', keep_default_na=False)
    summary = json.loads((root / 'results/mdbench_summary.json').read_text())
    own = combined[combined.method == 'SEEK']
    expected = {dataset_slug(row['name']) for row in truth}
    assert len(truth) == len(audit) == len(table) == 63
    assert set(audit.dataset) == expected and audit.id.is_unique
    assert not combined.duplicated(['method', 'dataset', 'snr']).any()
    assert len(own) == 315 and set(own.snr) == {'Clean', '40', '30', '20', '10'}
    assert own.groupby('snr').size().eq(63).all()
    clean = own[own.snr == 'Clean'].set_index('dataset')
    for row in audit.itertuples():
        assert str(row.discovered).strip() == str(clean.loc[row.dataset, 'equation']).strip(), row.dataset
    recovered = int(audit.full_recovery.sum())
    baseline = int((table.PySR == r'\checkmark').sum())
    assert recovered == int((table.SEEKResult == r'\checkmark').sum()) == summary['seek_full_recovery'] == 34
    assert baseline == summary['best_baseline_full_recovery'] == 14
    assert summary['absolute_recovery_gain'] == recovered - baseline
    assert len(pd.read_csv(root / 'results/Supplementary Data 1.csv')) == 63
    training_inputs = list((root / 'reproduction/source/data/ode').rglob('*.npz'))
    assert len(training_inputs) == 315
    print(json.dumps({'archive_integrity': 'passed', 'combined_rows': len(combined),
                      'own_records': len(own), 'systems': len(truth),
                      'recovery_including_recorded_manual_decisions': recovered,
                      'recorded_manual_decisions': int(audit.manual_full_recovery.sum()),
                      'pysr_recovery': baseline, 'training_inputs_available': True,
                      'training_input_files': len(training_inputs)}, indent=2))


if __name__ == '__main__':
    main()
