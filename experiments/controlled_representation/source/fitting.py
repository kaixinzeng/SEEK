"""State-only adapters to the archived SEEK engine; no reference law is used here.

Fixed dictionaries are a controlled ablation. Automatic discovery calls SEEK's
public entry point without altering its candidate or selection policies.
"""
from pathlib import Path
import hashlib
import importlib.util
import inspect
import sys
import numpy as np

ENGINE = Path(__file__).with_name('fixed_basis_engine.py')
ENGINE_SHA256 = '663cd81e0eb5806eded9fddd81a3c91adb349101d040823679bbfd3c5e88b031'


def load_engine():
    if hashlib.sha256(ENGINE.read_bytes()).hexdigest() != ENGINE_SHA256:
        raise RuntimeError('Archived engine changed; audit the adapter before rerunning.')
    name = 'cubic_archived_seek'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ENGINE)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        module._COMPUTE_WORKFLOW_WORKERS = 1
        module._KOOPMAN_PARALLEL_MAX_WORKERS = 1
    return sys.modules[name]


def split_states(X, seed, fraction=.25):
    order = np.arange(len(X))
    np.random.default_rng(seed).shuffle(order)
    n_valid = max(1, int(round(fraction * len(X))))
    return X[order[n_valid:]], X[order[:n_valid]], order[n_valid:], order[:n_valid]


def power(e, degree):
    if degree == 0:
        return e.const_one()
    term = e.state(0)
    for _ in range(degree - 1):
        term = e.mul(term, e.state(0))
    return term


def snapshot(terms, C):
    return {'terms': list(terms), 'C': np.asarray(C, float).copy()}


def operator_key(K):
    a = np.asarray(K, float)
    return a.shape, hashlib.sha256(a.tobytes()).hexdigest()


def operator_stages(e, Xtr, terms, dt):
    K, F0, _ = e.fit_K_with_features(Xtr, terms)
    info = {'terms': list(terms), 'K': K, 'F0': F0, 'stages': {}}
    try:
        L = e.certified_training_log(K, dt, F0)
        Cfull = L[:, 1:2]
        C, residual = e.sparse_generator_projection(Xtr, terms, Cfull, 1, F=F0)
        info['L'] = L
        info['stages']['generator'] = snapshot(terms, Cfull)
        info['stages']['sparse'] = snapshot(terms, C)
        info['projection_mse'] = residual
    except Exception as exc:
        info['generator_failure'] = repr(exc)
    return info


def fixed_refinement(e, candidate, Xtr, Xva, Xall, dt):
    """Native fixed-library flow kernels; held-out BIC chooses deletions.

    No added observables or reference coefficients. Preserve the support choice
    before the final all-discovery refit, and retain native numerical cutoff.
    """
    item = e._public_item(e, candidate, Xva, 1)
    block_steps = max(2, min(8, int(32 // max(1, int(np.ceil(dt / .02))))))
    block_steps = min(block_steps, Xall.shape[1]-1)
    base = e._candidate_flow_refit_score_item(item, list(Xtr), list(Xva), dt, 1, block_steps)
    path, deletions = e._candidate_flow_backward_support_path(
        base, list(Xtr), list(Xva), dt, 1, block_steps, stability_bounded=True)
    selected = min([base] + list(path), key=lambda item: (float(item[0]), int(np.count_nonzero(item[2]['mask']))))
    rotated = e._candidate_flow_rotating_state_space_item(selected, list(Xall), dt, 1, block_steps)
    row = rotated[2]
    fitted = e._latent_block_candidate_flow_fit(
        row['terms'], rotated[3]['coefficients'], row['mask'], list(Xall), dt, 1,
        block_steps=block_steps, max_substep=.02, max_nfev=60, stability_bounded=True)
    C = np.asarray(fitted['coefficients'], float).copy()
    C[np.abs(C) < e.COEF_TOL] = 0.0
    diagnostic = {'block_steps': block_steps, 'selected_validation_bic': selected[0],
                  'selected_validation_mse': selected[1], 'deletions': deletions,
                  'rotating_fold_mse': rotated[3]['rotating_state_space_fold_mse'],
                  'all_discovery_fit_mse': fitted['mse'],
                  'support_before_final_cutoff': np.asarray(row['mask'], bool).tolist()}
    return snapshot(row['terms'], C), diagnostic


def fit_fixed(X, dt, seed, degrees, validation_fraction=.25):
    e = load_engine()
    e.reset_search_caches()
    Xtr, Xva, train_ids, valid_ids = split_states(X, seed, validation_fraction)
    terms = [power(e, degree) for degree in degrees]
    info = operator_stages(e, Xtr, terms, dt)
    info.update(train_ids=train_ids, valid_ids=valid_ids)
    if 'generator_failure' not in info:
        candidate = {'terms': terms, 'K': info['K'],
                     'C_full': info['stages']['generator']['C'],
                     'C': info['stages']['sparse']['C'], 'tag': 'controlled_fixed_dictionary'}
        try:
            final, diagnostic = fixed_refinement(e, candidate, Xtr, Xva, X, dt)
            info['stages']['refined'] = final
            info['refinement'] = diagnostic
        except Exception as exc:
            info['refinement_failure'] = repr(exc)
    return info


def fit_auto(X, dt, seed, instrument=True, validation_fraction=.25):
    e = load_engine()
    original_candidate, original_build, original_choose = e.candidate, e.build_fit_result, e.choose_final
    catalog, captured = {}, {}

    def audit_candidate(*args, **kwargs):
        row = original_candidate(*args, **kwargs)
        if row is not None and 'K' in row:
            catalog[operator_key(row['K'])] = {
                'terms': list(row['terms']), 'K': np.asarray(row['K']).copy(),
                'C_full': np.asarray(row['C_full']).copy(), 'tag': row.get('tag')}
        return row

    def audit_build(final, Xtr, Xva, dt, d):
        captured.update(ancestor=catalog.get(operator_key(final.get('K'))),
                        final_tag=final.get('tag'), Xtr=Xtr.copy(), Xva=Xva.copy())
        return original_build(final, Xtr, Xva, dt, d)

    def audit_choose(*args, **kwargs):
        row = original_choose(*args, **kwargs)
        # First core selection is the explicit post-generator/sparse checkpoint.
        # Later native structural search may change both dictionary and support.
        frame = inspect.currentframe().f_back
        if frame.f_code.co_name == '_koopman_fit_core' and 'initial' not in captured:
            captured['initial'] = catalog.get(operator_key(row.get('K')))
            captured['initial_selected'] = snapshot(row['terms'], row['C'])
            captured['initial_tag'] = row.get('tag')
        return row

    try:
        if instrument:
            e.candidate, e.build_fit_result, e.choose_final = audit_candidate, audit_build, audit_choose
        result = e.discover_symbolic_dynamics(
            X, dt, random_seed=seed, validation_fraction=validation_fraction,
            common_dag_resource_tier=3, parallel_workers=1)
    finally:
        e.candidate, e.build_fit_result, e.choose_final = original_candidate, original_build, original_choose
    if not instrument:
        return result
    ancestor = captured.get('initial')
    Xtr, Xva, train_ids, valid_ids = split_states(X, seed, validation_fraction)
    if ancestor is None:
        # Never substitute the final equation support for an unknown dictionary.
        return {'stages': {'refined': snapshot(result.terms, result.coefficient_matrix)},
                'lineage_failure': 'Initial selected operator was not found among captured candidate operators',
                'train_ids': train_ids, 'valid_ids': valid_ids,
                'native_equations': result.equations, 'hyperparameters': result.hyperparameters}
    np.testing.assert_array_equal(captured['Xtr'], Xtr)
    np.testing.assert_array_equal(captured['Xva'], Xva)
    info = operator_stages(e, Xtr, ancestor['terms'], dt)
    np.testing.assert_allclose(info['K'], ancestor['K'], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(info['stages']['generator']['C'], ancestor['C_full'], rtol=1e-10, atol=1e-11)
    info['stages']['refined'] = snapshot(result.terms, result.coefficient_matrix)
    info.update(train_ids=train_ids, valid_ids=valid_ids, native_equations=result.equations,
                hyperparameters=result.hyperparameters, selected_source_tag=ancestor['tag'],
                final_tag=captured['final_tag'],
                initial_selected_equations=e.equation_lines(1, captured['initial_selected']['terms'], captured['initial_selected']['C'], tol=1e-12),
                final_operator_has_same_lineage=(captured.get('ancestor') is not None and operator_key(ancestor['K']) == operator_key(captured['ancestor']['K'])),
                stage_provenance='Raw and sparse stages replay the first core-selected operator dictionary on the identical training split. Final is the untouched native SEEK export after any subsequent structural search and refinement; a changed lineage is explicitly flagged.')
    return info
