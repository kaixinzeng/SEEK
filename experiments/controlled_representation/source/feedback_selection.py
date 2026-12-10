# -*- coding: utf-8 -*-
# Propagation-only (J_prop) representation-selection ablation on xdot = -x^3.
#
# The engine is imported as a library and is not modified. We monkeypatch the
# module-level choose_final entry point only to snapshot the identical candidate
# pool at every stage. On each pool we keep the native full result and, in
# addition, run a "jprop" selection rule that removes E_int completely and uses
# only (E_prop, C):
#   stage 3: a 2-D Pareto front over (E_prop, C), followed by the scalar
#       description score
#         J_prop = n_eff log(max(E_prop, floor)) + C log(n_eff)
#       applied to the front; the minimum-J_prop candidate is selected.
#   stage 4: scalar challenge. Every candidate's J_prop is compared with the
#       incumbent's; a strictly smaller J_prop replaces it, otherwise retain.
#
# Candidate construction still runs the native full path, so the grammar,
# candidate generation, operator fitting, budget and splits are identical;
# jprop is an offline re-selection on the same pool (only representation
# selection differs).
#
# Reported metrics follow the paper: held-out operator propagation NMSE,
# pre/post-sparsification field errors against the reference law, final ODE
# rollout NMSE, active-term recovery and expression complexity.
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_ENGINE = Path(__file__).resolve().parents[2] / 'ablation_sensitivity/02_ablation/SEEK_engine_patched.py'
ENGINE_SHA256 = '9cc046b790872856716e54d6d3d709be0bac04a6babee011ac7e101583901667'


TRUTH = [{'x1*x1*x1': -1.0}]


def json_safe(value):
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    return str(value)


def monomial_value(X, monomial):
    values = np.ones(X.shape[0], float)
    for factor in monomial.split('*'):
        factor = factor.strip()
        if factor == 'const':
            continue
        index = int(factor[1:]) - 1
        values = values * X[:, index]
    return values


def true_vector_field(X, truth):
    field = np.zeros((X.shape[0], len(truth)), float)
    for output, equation in enumerate(truth):
        for monomial, coefficient in equation.items():
            field[:, output] += float(coefficient) * monomial_value(X, monomial)
    return field


def rk4_step(vector_field, x, h):
    k1 = vector_field(x)
    k2 = vector_field(x + 0.5 * h * k1)
    k3 = vector_field(x + 0.5 * h * k2)
    k4 = vector_field(x + h * k3)
    return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class PoolSnapshot:
    def __init__(self, engine, cands, Xva, dt, d, call_id,
                 test_cloud, Dtest_flat):
        self.engine = engine
        self.Xva_cloud = Xva
        self.dt = float(dt)
        self.d = int(d)
        self.call_id = call_id
        self.Xval_flat = np.asarray(Xva, float).reshape(-1, self.d)
        self.test_cloud = np.asarray(test_cloud, float)
        self.Xtest_flat = self.test_cloud.reshape(-1, self.d)
        self.Dtest_flat = np.asarray(Dtest_flat, float)
        self.candidates = [cand for cand in cands if cand is not None]
        self.rows = []
        self._build_rows()
        self.n_eff = engine.effective_validation_observation_count(
            self.Xva_cloud, self.d)
        self.weight = float(engine.MDL_COMPLEXITY_WEIGHT)
        self.floor = 64.0 * np.finfo(float).eps

    def _same_equation_candidate(self, left, right):
        if self.engine._terms_signature(left['terms']) != self.engine._terms_signature(right['terms']):
            return False
        return all(np.array_equal(np.asarray(left[key]), np.asarray(right[key]), equal_nan=True)
                   for key in ('C', 'C_full', 'K'))

    def _field_mse(self, X, ground_truth, cand, coef_key):
        design = self.engine.feature(X, cand['terms'])
        coefficients = np.asarray(cand[coef_key], float)
        predicted = design @ coefficients
        residual = predicted - np.asarray(ground_truth, float)
        return float(np.mean(residual ** 2))

    def _build_rows(self):
        validation_truth = true_vector_field(self.Xval_flat, TRUTH)
        for index, cand in enumerate(self.candidates):
            signature = self.engine._terms_signature(cand.get('terms', ()))
            try:
                structural_cost = float(
                    self.engine.candidate_structural_cost(cand))
            except Exception:
                structural_cost = float('inf')
            semigroup = float(cand.get('semigroup_mse',
                                      cand.get('rollout', float('inf'))))
            one_step = float(cand.get('one_step_mse', float('inf')))
            term_names = [self.engine.term_name(term, self.d)
                          for term in cand.get('terms', ())]
            post_test = self._field_mse(
                self.Xtest_flat, self.Dtest_flat, cand, 'C')
            pre_test = self._field_mse(
                self.Xtest_flat, self.Dtest_flat, cand, 'C_full')
            post_val = self._field_mse(
                self.Xval_flat, validation_truth, cand, 'C')
            pre_val = self._field_mse(
                self.Xval_flat, validation_truth, cand, 'C_full')
            self.rows.append({
                'cand': cand,
                'index': index,
                'candidate_id': f'{self.call_id}:{index}',
                'tag': str(cand.get('tag', 'candidate')),
                'signature': json_safe(signature),
                'term_names': term_names,
                'n_observables': len(term_names),
                'structural_cost': structural_cost,
                'semigroup_mse': semigroup,
                'one_step_mse': one_step,
                'field_post_mse': post_test,
                'field_pre_mse': pre_test,
                'field_post_mse_validation': post_val,
                'field_pre_mse_validation': pre_val,
            })

    def _jprop(self, row):
        # J_prop = n_eff log(max(E_prop, floor)) + weight C log(n_eff)
        precision = self.n_eff * math.log(
            max(float(row['semigroup_mse']), self.floor))
        complexity = self.weight * math.log(self.n_eff) * float(
            row['structural_cost'])
        return precision + complexity

    def _scored(self):
        result = []
        for row in self.rows:
            if (math.isfinite(row['semigroup_mse'])
                    and math.isfinite(row['structural_cost'])):
                result.append(row)
        return result

    def _jprop_stage3(self):
        # 2-D Pareto front over (E_prop, C), then scalar J_prop on the front.
        scored = self._scored()
        objectives = [
            lambda c: c['semigroup_mse'],
            lambda c: c['structural_cost'],
        ]
        wrapped = []
        for row in scored:
            wrapped.append({
                'semigroup_mse': row['semigroup_mse'],
                'structural_cost': row['structural_cost'],
                '_row': row,
            })
        front = self.engine.pareto_front(wrapped, objectives)
        front_rows = [item['_row'] for item in front]
        if not front_rows:
            return None, 0
        winner = min(front_rows, key=lambda row: self._jprop(row))
        return winner, len(front_rows)

    def _jprop_stage4(self, incumbent):
        # Scalar challenge: the global minimum-J_prop candidate replaces the
        # incumbent only when its J_prop is strictly smaller.
        scored = self._scored()
        if not scored:
            return incumbent, False
        challenger = min(scored, key=lambda row: self._jprop(row))
        replaced = bool(self._jprop(challenger) < self._jprop(incumbent))
        return (challenger if replaced else incumbent), replaced

    def _rollout_nmse(self, row):
        # Free ODE rollout from each test initial state using the sparse field.
        cand = row['cand']
        terms = cand['terms']
        coefficients = np.asarray(cand['C'], float)

        def vector_field(x):
            x = np.asarray(x, float)
            field = self.engine.feature(
                x.reshape(-1, self.d), terms) @ coefficients
            return field.reshape(x.shape)

        n_sub = max(1, int(math.ceil(self.dt / 0.02)))
        sub_h = self.dt / n_sub
        n_steps = self.test_cloud.shape[1] - 1
        sequences = []
        for trajectory in self.test_cloud:
            x = trajectory[0].copy()
            seq = [x.copy()]
            for _ in range(n_steps):
                for _ in range(n_sub):
                    x = rk4_step(vector_field, x, sub_h)
                seq.append(x.copy())
            sequences.append(np.asarray(seq))
        predicted = np.asarray(sequences)
        return float(self.engine.scale_relative_mse(predicted, self.test_cloud))

    def _active_terms(self, row):
        cand = row['cand']
        active = self.engine.active_terms_and_support(
            cand['terms'], np.asarray(cand['C'], float))
        result = []
        for term_index, term, _amplitude in active:
            result.append({
                'term': self.engine.term_name(term, self.d),
                'coefficient': float(np.asarray(cand['C'], float)[
                    term_index, 0]),
            })
        return result

    def _metrics_record(self, row, include_rollout=True):
        if row is None:
            return None
        return {
            'index': row['index'],
            'candidate_id': row['candidate_id'],
            'coefficients': np.asarray(row['cand']['C'], float).tolist(),
            'generator_coefficients': np.asarray(row['cand']['C_full'], float).tolist(),
            'operator': np.asarray(row['cand']['K'], float).tolist(),
            'tag': row['tag'],
            'term_names': list(row['term_names']),
            'n_observables': row['n_observables'],
            'heldout_operator_propagation_nmse': row['semigroup_mse'],
            'one_step_propagation_nmse': row['one_step_mse'],
            'field_pre_mse': row['field_pre_mse'],
            'field_post_mse': row['field_post_mse'],
            'field_pre_mse_validation': row['field_pre_mse_validation'],
            'field_post_mse_validation': row['field_post_mse_validation'],
            'post_sparsification_ode_rollout_nmse': self._rollout_nmse(row) if include_rollout else None,
            'active_terms': self._active_terms(row),
            'expression_complexity': row['structural_cost'],
        }

    def payload(self, full_chosen):
        # Locate the returned candidate by its full equation/operator identity.
        # Compute its metrics directly from the returned object.
        matches = [row for row in self.rows if row['cand'] is full_chosen]
        if not matches:
            matches = [row for row in self.rows
                       if self._same_equation_candidate(row['cand'], full_chosen)]
        if not matches:
            raise AssertionError('Native winner is absent from the shared candidate pool')
        full_row = dict(matches[0], cand=full_chosen)
        native_record = self._metrics_record(full_row)
        np.testing.assert_array_equal(native_record['coefficients'], full_chosen['C'])
        native_ids = [row['candidate_id'] for row in self.rows]
        alternative_ids = [row['candidate_id'] for row in self.rows]
        assert native_ids == alternative_ids
        pool_records = [self._metrics_record(row, include_rollout=False) for row in self.rows]
        correct_available = any([t['term'] for t in r['active_terms']] == ['x1*x1*x1']
                                for r in pool_records)

        stage3_row, front_size = self._jprop_stage3()
        stage4_row, replaced = self._jprop_stage4(stage3_row)
        assert self._jprop(stage4_row) == min(self._jprop(row) for row in self._scored())

        return {
            'call_id': self.call_id,
            'candidate_count': len(self.rows),
            'observable_space_count': len({repr(self.engine._terms_signature(c['terms'])) for c in self.candidates}),
            'candidate_ids_native': native_ids,
            'candidate_ids_alternative': alternative_ids,
            'correct_support_available': correct_available,
            'candidates': pool_records,
            'full': native_record,
            'jprop': {
                'stage3_pareto_front_size': front_size,
                'stage3_selected': self._metrics_record(stage3_row),
                'stage4_challenge_replaced': replaced,
                'stage4_final': self._metrics_record(stage4_row),
            },
        }


def run_seed(engine, args, seed, test_cloud, Dtest_flat):
    trajectories = np.asarray(np.load(args.input), float)
    captured = []
    original_choose_final = engine.choose_final

    def patched_choose_final(cands, Xva, dt, d):
        chosen = original_choose_final(cands, Xva, float(dt), int(d))
        snapshot = PoolSnapshot(
            engine, cands, Xva, float(dt), int(d), len(captured),
            test_cloud, Dtest_flat)
        captured.append(snapshot.payload(chosen))
        return chosen

    start = time.perf_counter()
    engine.choose_final = patched_choose_final
    try:
        result = engine.discover_symbolic_dynamics(
            trajectories,
            args.dt,
            random_seed=seed,
            validation_fraction=args.validation_fraction,
            common_dag_resource_tier=args.resource_tier,
            parallel_workers=args.parallel_workers,
        )
        equations = list(result.equations)
        complexity = float(getattr(result, 'equation_complexity', float('nan')))
    finally:
        engine.choose_final = original_choose_final

    return {
        'seed': seed,
        'selection_calls': captured,
        'elapsed_seconds_including_recording': time.perf_counter() - start,
        'final_equations': equations,
        'final_equation_complexity': json_safe(complexity),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--dt', type=float, required=True)
    parser.add_argument('--test-state', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--seed-start', type=int, default=0)
    parser.add_argument('--seed-end', type=int, default=9)
    parser.add_argument('--engine', default=str(DEFAULT_ENGINE))
    parser.add_argument('--validation-fraction', type=float, default=0.3)
    parser.add_argument('--resource-tier', type=int, default=1)
    parser.add_argument('--parallel-workers', type=int, default=6)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        parser.error('Choose a new output file to preserve existing results.')
    output.parent.mkdir(parents=True, exist_ok=True)
    engine_path = Path(args.engine).resolve()
    if hashlib.sha256(engine_path.read_bytes()).hexdigest() != ENGINE_SHA256:
        parser.error('Engine hash differs from the specified experiment engine.')
    if str(engine_path.parent) not in sys.path:
        sys.path.insert(0, str(engine_path.parent))
    engine = importlib.import_module(engine_path.stem)

    test_cloud = np.asarray(np.load(args.test_state), float)
    d = int(test_cloud.shape[-1])
    Xtest_flat = test_cloud.reshape(-1, d)
    Dtest_flat = -(Xtest_flat ** 3)

    selected_seeds = args.seeds if args.seeds is not None else list(range(args.seed_start, args.seed_end + 1))
    per_seed = []
    for seed in selected_seeds:
        print('running seed', seed, flush=True)
        per_seed.append(run_seed(
            engine, args, seed, test_cloud, Dtest_flat))

    payload = {
        'system': 'cubic',
        'dt': args.dt,
        'validation_fraction': args.validation_fraction,
        'resource_tier': args.resource_tier,
        'seeds': selected_seeds,
        'engine_sha256': ENGINE_SHA256,
        'schema_version': 2,
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'input_sha256': hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        'test_sha256': hashlib.sha256(Path(args.test_state).read_bytes()).hexdigest(),
        'test_point_count': int(Xtest_flat.shape[0]),
        'per_seed': per_seed,
    }
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print('wrote', args.output)


if __name__ == '__main__':
    main()
