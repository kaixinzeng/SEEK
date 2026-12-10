#!/usr/bin/env python3
"""Capture every method's exact original-MSE rollout without changing the evaluator."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,required=True)
    p.add_argument('--capture-dir',type=Path,required=True)
    p.add_argument('metric_args',nargs=argparse.REMAINDER)
    args = p.parse_args()
    arguments = args.metric_args[1:] if args.metric_args[:1] == ['--'] else args.metric_args
    path = args.project_dir.resolve()/'compute_mse.py'
    spec = importlib.util.spec_from_file_location('original_mse',path)
    metric = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metric)
    output = args.capture_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    manifest = {'completed':False,'metric_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'metric_args':arguments,'methods':{},'trajectories':[]}
    original_resolve = metric.resolve_method_files
    original_model = metric.create_learned_model
    original_simulate = metric.simulate_trajectory
    method_iterator, model_names, counts = None, {}, {}

    def resolve(options):
        nonlocal method_iterator
        methods = original_resolve(options)
        if len({name for name,_ in methods}) != len(methods):
            raise ValueError('Duplicate methods')
        method_iterator = iter([name for name,_ in methods])
        manifest['methods'] = {name:str(file) for name,file in methods}
        return methods

    def build(equations):
        name = next(method_iterator)
        model = original_model(equations)
        model_names[model] = name
        return model

    def simulate(model,x0,grid,stride,max_abs):
        prediction = original_simulate(model,x0,grid,stride,max_abs)
        name = model_names[model]
        index = counts.get(name,0)
        counts[name] = index+1
        times = np.asarray(grid)[::stride]
        if not (output/'time.npy').exists():
            np.save(output/'time.npy',times)
        else:
            np.testing.assert_array_equal(np.load(output/'time.npy'),times)
        valid = prediction is not None and prediction.shape == (len(times),len(x0)) and np.isfinite(prediction).all()
        file = f'{name.lower()}/test_{index}_prediction.npy' if valid else None
        if valid:
            (output/name.lower()).mkdir(exist_ok=True)
            np.save(output/file,prediction)
        manifest['trajectories'].append({'method':name,'test_index':index,
                                        'prediction_valid':bool(valid),'prediction_file':file})
        return prediction

    metric.resolve_method_files = resolve
    metric.create_learned_model = build
    metric.simulate_trajectory = simulate
    sys.argv = [str(path),*arguments]
    try:
        metric.main()
        manifest['completed'] = True
    finally:
        (output/'rollout_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
