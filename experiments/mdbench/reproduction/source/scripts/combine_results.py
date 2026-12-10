from pathlib import Path
import json
import argparse

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", type=Path, required=True, default="result")
    parser.add_argument("--output_dir", type=Path, required=False)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.result_dir
    return args


def parse_result_file(result_file: Path):
    results = [json.loads(line) for line in open(result_file).readlines()]
    results = [x for x in results if not x.get('error')]
    results = [
        (
            x.get('nmse'),
            x.get('complexity'),
            x.get('dataset'),
            x.get('equation', ''),
            x.get('hyperparameters', ''),
            x.get('train_time'),
            x.get('n_state_variables'),
        )
        for x in results
    ]
    results = pd.DataFrame(
        results,
        columns=[
            'nmse',
            'complexity',
            'dataset',
            'equation',
            'hyperparameters',
            'train_time',
            'n_state_variables',
        ],
    )

    results.equation = results.equation.str.replace('\n', ' | ')

    # Each benchmark run writes one record per dataset. Keep the most recent
    # successful record if an interrupted run was resumed or rerun.
    results = results.drop_duplicates(subset='dataset', keep='last')

    noisy_rows = results.dataset.str.contains('snr')
    results['snr'] = 'Clean'
    results.loc[noisy_rows, 'snr'] = results.dataset[noisy_rows].str.split('_').str[-1]
    results.dataset = results.dataset.str.split('_snr').str[0]

    # Keep the existing leading columns stable for downstream users, while also
    # retaining the fields needed for runtime analyses such as Figure A11.
    return results[
        [
            'nmse',
            'complexity',
            'dataset',
            'snr',
            'hyperparameters',
            'equation',
            'train_time',
            'n_state_variables',
        ]
    ]

if __name__ == "__main__":
    args = parse_args()
    result_dir = args.result_dir
    output_path = args.output_dir / "combined.csv"

    combined_results = []
    data_types = ['pde', 'ode']
    for data_type in data_types:
        results_paths = list(result_dir.glob(f"*{data_type}.jsonl"))

        def get_method_name(path: Path):
            file_name = path.name
            method_name = ''.join(file_name.split('-')[:-1])
            return 'SEEK' if method_name.lower() == 'seek' else method_name
        if not results_paths:
            continue
        results = {get_method_name(p): parse_result_file(p) for p in results_paths}
        for method_name, result in results.items():
            result['method'] = method_name
        results = pd.concat(results.values())
        results['data_type'] = data_type
        combined_results.append(results)
    if not combined_results:
        raise ValueError(f"No result files found in {result_dir}")
    combined_results = pd.concat(combined_results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined_results.to_csv(output_path, index=False)
