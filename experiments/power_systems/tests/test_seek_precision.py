"""Native serialization regression tests; synthetic fixtures never count as training."""
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'utils/core'))
import koopman_symbolic_Sep02 as engine
from seek_model_io import serialize_result, load_native_model, roundtrip_check
from equation_tools import parse_and_prepare_equations, create_learned_model
from benchmark_support import normalize_equations, evaluation_equation_file
from compute_mse import simulate_trajectory


def term(op, *children):
    # Names intentionally contain no usable expression; execution must use children.
    support = (int(children[0]),) if op == 'x' else tuple(sorted({i for c in children if hasattr(c, 'support') for i in c.support}))
    return engine.Term('rounded_display_only', op, tuple(children), 1, support)


def result(terms, coefficients):
    d = coefficients.shape[1]
    return engine.DynamicsDiscoveryResult([f'dx{i+1}/dt = 0' for i in range(d)], .1, [], coefficients, terms, {})


class PrecisionTests(unittest.TestCase):
    def test_all_native_operations_and_nested_constants(self):
        x, y = term('x', 0), term('x', 1)
        inner = term('add', term('mul', term('c', 3.707063812345678), y), term('c', 10.841504123456789))
        terms = [term('const'), term('c', -.12345678901234567), x,
                 term('add', x, y), term('mul', x, y), term('div', x, y)]
        terms += [term(op, inner) for op in ('sin','cos','tanh','abs','exp','logabs','sqrtabs')]
        rng = np.random.default_rng(1)
        fixture = result(terms, rng.normal(size=(len(terms), 20)))
        states = rng.normal(size=(64,20)); states[:4,1] = [0, 1e-6, -1e-6, 100]
        graph, check = roundtrip_check(fixture, states, engine.predict_derivatives)
        self.assertTrue(check['derivative_array_equal'])
        self.assertEqual(check['max_absolute_derivative_error'], 0)
        constants = [n['args'][0] for n in graph['nodes'] if n['op']=='c']
        self.assertIn(float(3.707063812345678).hex(), constants)
        self.assertIn(float(10.841504123456789).hex(), constants)

    def test_twenty_state_cancellation_and_rk4_roundtrip(self):
        x = term('x', 0)
        terms = [x, term('mul', x, term('tanh', term('c', 30.0)))]
        coefficients = np.zeros((2,20))
        coefficients[:,0] = [3821473643.493235, -3821473641.8326025]
        fixture = result(terms, coefficients)
        native = lambda t,x: engine.predict_derivatives(fixture, x)
        decoded = load_native_model(json.loads(json.dumps(serialize_result(fixture))))
        states = np.zeros(20); states[0] = .3
        times = np.arange(41)*.005
        before = simulate_trajectory(native, states, times, 1, 1000)
        after = simulate_trajectory(decoded, states, times, 1, 1000)
        np.testing.assert_array_equal(before,after)
        rounded = copy.deepcopy(fixture); rounded.coefficient_matrix = coefficients.copy()
        rounded.coefficient_matrix[:,0] = [3821473600., -3821473600.]
        self.assertGreater(abs(native(0,states)[0] - engine.predict_derivatives(rounded,states)[0]), .4)

    def test_rejects_corrupt_or_unsupported_graphs(self):
        graph = serialize_result(result([term('x',0)], np.ones((1,20))))
        invalid_state=np.ones(20); invalid_state[0]=np.inf
        self.assertTrue(np.isnan(load_native_model(graph)(0,invalid_state)).all())
        for bad in ('schema','cycle','dimension','coefficient','semantics'):
            value = copy.deepcopy(graph)
            if bad=='schema': value['schema']='unknown'
            if bad=='cycle': value['nodes'][0].update(op='add',args=[0,0])
            if bad=='dimension': value['nodes'][0]['args']=[20]
            if bad=='coefficient': value['coefficient_hex'][0].pop()
            if bad=='semantics': value['semantics']['unary_clip']=100.
            with self.subTest(bad=bad), self.assertRaises(ValueError): load_native_model(value)

    def test_cli_normalization_and_evaluation_use_graph_not_display(self):
        fixture = result([term('x',0)], np.ones((1,20))*.12567890123456789)
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory); source=folder/'input.npy'; output=folder/'koopman.json'
            np.save(source,np.ones((2,8,20)))
            argv=['seek','--input',str(source),'--dt','.1','--output',str(output),'--parallel-workers','1']
            with patch.object(engine,'discover_symbolic_dynamics',return_value=fixture), patch.object(sys,'argv',argv):
                engine._cli_main()
            payload=json.loads(output.read_text())
            self.assertTrue(payload['serialization_check']['passed'])
            adapter=normalize_equations(output,folder/'equations_eval.txt',20,'HANDI')
            self.assertEqual(adapter['evaluation_variant'],'native_dag_float64')
            path=evaluation_equation_file(folder,'HANDI')
            model=create_learned_model(parse_and_prepare_equations(path,20))
            np.testing.assert_array_equal(model(0,np.ones(20)), engine.predict_derivatives(fixture,np.ones(20)))
            # Rounded display is separate; complexity input uses the full-precision formal RHS.
            display=create_learned_model(parse_and_prepare_equations(folder/'equations_display.txt',20))
            np.testing.assert_array_equal(display(0,np.ones(20)),np.zeros(20))
            formal=create_learned_model(parse_and_prepare_equations(folder/'equations_eval.txt',20))
            np.testing.assert_allclose(formal(0,np.ones(20)),model(0,np.ones(20)),rtol=1e-15,atol=0)
            path.unlink()
            with self.assertRaises(ValueError):evaluation_equation_file(folder,'HANDI')

    def test_legacy_archives_remain_explicit_legacy(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'equations.txt'
            path.write_text('\n'.join(f'dx({i})/dt = -0.5*x({i})' for i in range(1,21)))
            legacy=create_learned_model(parse_and_prepare_equations(path,20))
            self.assertFalse(hasattr(legacy,'payload'))
            np.testing.assert_allclose(legacy(0,np.ones(20)),np.full(20,-.5))

    def test_metric_clis_and_prediction_capture_use_native_json(self):
        import capture_multimethod_mse as capture
        import compute_nmse as nmse
        fixture=result([term('x',i) for i in range(20)],np.eye(20)*-.12567890123456789)
        graph=serialize_result(fixture)
        model=load_native_model(graph)
        times=np.arange(41)*.005
        truth=np.stack([simulate_trajectory(model,np.linspace(.01,.2,20)*scale,times,1,1000)
                        for scale in (1.,2.)])
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory); source=folder/'model.json'
            source.write_text(json.dumps({'equations':fixture.equations,'executable_model':graph}))
            np.save(folder/'truth.npy',truth)
            np.save(folder/'derivatives.npy',model.predict_derivatives(truth))
            common=['--system','precision_fixture','--training-dt','.1','--eval-dt','.005',
                    '--dim','20','--method',f'HANDI={source}']
            argv=['capture','--project-dir',str(ROOT/'utils/core'),'--capture-dir',str(folder/'capture'),
                  '--','--true_data',str(folder/'truth.npy'),'--output_dir',str(folder/'mse'),*common]
            with patch.object(sys,'argv',argv):capture.main()
            manifest=json.loads((folder/'capture/rollout_manifest.json').read_text())
            self.assertTrue(manifest['completed'])
            for entry in manifest['trajectories']:
                np.testing.assert_array_equal(np.load(folder/'capture'/entry['prediction_file']),truth[entry['test_index']])
            argv=['nmse','--state_data',str(folder/'truth.npy'),'--true_derivative_data',str(folder/'derivatives.npy'),
                  '--output_dir',str(folder/'nmse'),*common]
            with patch.object(sys,'argv',argv):nmse.main()
            path=next((folder/'nmse').glob('*average_nmse*'))
            with path.open(newline='') as stream: rows=list(csv.DictReader(stream))
            self.assertLess(float(rows[0]['NMSE_Average']),1e-28)


if __name__=='__main__': unittest.main(verbosity=2)
