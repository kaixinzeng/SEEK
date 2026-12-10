# -*- coding: utf-8 -*-
# Ablation-switch patcher.
# Takes the engine file supplied by the lab and writes a derived copy with all
# ablation switches injected. The source file is left untouched.
#
# Injected content:
#   ABL_KOOPMAN_OFF       A1: replace Koopman fitting with forward-difference direct regression
#   ABL_WEAK_FLOW_OFF     disable weak-flow consistency refinement (same-support / affine / flow challenge)
#   ABL_WEAK_DIFF_REPLACE A3: replace the Simpson weak-integration row with a differentiation row
#   ABL_CHALLENGE_OFF     A5: disable challenge validation (winner-anchored + install/install_signed_orbit)
#   ABL_PARETO_DROP       1/2/3: replace dimension i of the final 3-D Pareto with the constant 0
#   ABL_TIME_BUDGET       soft budget (s): when exceeded, skip the remaining refinement/challenge stages,
#                         hand in the current best and flag it
#   SEED_PAIR_DIFF_TRIG   pairwise-difference trig seeds sin/cos(x_i-x_j) (disabled by default)
#   KOOPMAN_HARD_LIMIT    hard overall time limit (s, default 36000; no output on timeout, exit code 124)
# Two fields, time_budget_limited and equation_complexity, are added to the output JSON.
#
# Usage:
#   python apply_ablation_switches.py <source file> <output file>
# Every patch requires its anchor to appear exactly once in the source, otherwise
# it exits with an error (to prevent silent failure).
import py_compile
import sys
from pathlib import Path

HEADER_BLOCK = '''

# Ablation switches (injected by the patcher; source file unchanged; generated
# by apply_ablation_switches.py).
ABL_KOOPMAN_OFF = os.environ.get('ABL_KOOPMAN_OFF', '0') == '1'
ABL_WEAK_FLOW_OFF = os.environ.get('ABL_WEAK_FLOW_OFF', '0') == '1'
ABL_WEAK_DIFF_REPLACE = os.environ.get('ABL_WEAK_DIFF_REPLACE', '0') == '1'
# A5: disable challenge validation (winner-anchored evidence challenge and the two install wrappers).
ABL_CHALLENGE_OFF = os.environ.get('ABL_CHALLENGE_OFF', '0') == '1'
# Pareto ablation: 1/2/3 replaces dimension i of the final 3-D Pareto with the constant 0.
ABL_PARETO_DROP = int(os.environ.get('ABL_PARETO_DROP', '0') or 0)
# Soft time budget (s): when > 0 and fitting exceeds the budget, skip the
# remaining refinement/challenge stages, pick the best from the existing
# candidate pool and mark time_budget_limited=True in the result.
ABL_TIME_BUDGET = float(os.environ.get('ABL_TIME_BUDGET', '0') or 0)
# Pairwise-difference trig seeds: coupling terms in power-grid/coupled systems
# look like sin/cos(x_i-x_j); when enabled, inject these seed sources directly.
SEED_PAIR_DIFF_TRIG = os.environ.get('SEED_PAIR_DIFF_TRIG', '0') == '1'
_FIT_STARTED_AT = [None]
_LAST_FIT_META = {'time_budget_limited': False}


def _budget_exceeded():
    # Whether fitting has exceeded ABL_TIME_BUDGET (always False when unset or <= 0).
    if ABL_TIME_BUDGET <= 0:
        return False
    t0 = _FIT_STARTED_AT[0]
    return t0 is not None and (time.perf_counter() - t0) > ABL_TIME_BUDGET
'''

PAIRDIFF_BLOCK = '''# Pairwise-difference trig seeds (injected by the patcher; disabled by default,
# SEED_PAIR_DIFF_TRIG=1 enables them).
# Rationale: coupling terms in power-grid/coupled-oscillator systems naturally
# look like sin/cos(x_i - x_j), but the generic seed funnel rarely lets them
# survive to depth two. When enabled, append sin/cos(x_i-x_j) for all i<j to
# the seed sources.
_BASE_PD_BUILD_SEEDS = build_common_dag_seed_source_descriptors

def build_common_dag_seed_source_descriptors(training_windows, dimension, resource_atoms, shallow_resource_atoms):
    sources = list(_BASE_PD_BUILD_SEEDS(training_windows, dimension, resource_atoms, shallow_resource_atoms))
    if SEED_PAIR_DIFF_TRIG and int(dimension) >= 2:
        pair_trig_terms = []
        for i in range(int(dimension)):
            for j in range(i + 1, int(dimension)):
                difference = add(state(i), mul(cval(-1.0), state(j)))
                pair_trig_terms.append(unary('sin', difference))
                pair_trig_terms.append(unary('cos', difference))
        sources.append((pair_trig_terms, 'resource_pairwise_difference_trig_seed', None))
    return sources

FINAL_SYNTHESIS_VERSION = 'KOOPMAN-SYMBOLIC\''''

PATCHES = [
    # P0 header: switch definitions
    ('P0 header switches',
     "import os\nimport threading\nfrom collections import defaultdict",
     "import os\nimport threading\nfrom collections import defaultdict" + HEADER_BLOCK),
    # P24 configurable hard limit
    ('P24 hard limit env',
     "_COMPUTE_RUN_LIMIT_SECONDS = 36000.0",
     "_COMPUTE_RUN_LIMIT_SECONDS = float(os.environ.get('KOOPMAN_HARD_LIMIT', '36000') or 36000)"),
    # P4 A1: Koopman fitting -> forward difference
    ('P4 A1 koopman_off',
     "        if operator_fit is None:\n            try:\n                (K, F0tr, _) = fit_K_with_features(Xtr, terms, Xva, dt)\n                L = certified_training_log(K, dt, F0tr)\n                Cfull = np.asarray(L[:, 1:1 + d], float)",
     "        if operator_fit is None:\n            try:\n                if ABL_KOOPMAN_OFF:\n                    # A1 ablation: replace Koopman fitting with direct differentiation (forward-difference regression)\n                    (X0, X1) = flatten_pairs(Xtr)\n                    F0tr = feature(X0, terms)\n                    dXdt = (X1 - X0) / float(dt)\n                    Cfull = scale_relative_ridge_solve(F0tr, dXdt)\n                    p = len(terms)\n                    L = np.zeros((p, p))\n                    L[:, 1:1 + d] = Cfull\n                    K = np.eye(p) + float(dt) * L\n                else:\n                    (K, F0tr, _) = fit_K_with_features(Xtr, terms, Xva, dt)\n                    L = certified_training_log(K, dt, F0tr)\n                    Cfull = np.asarray(L[:, 1:1 + d], float)"),
    # P5 A3: weak-integration row -> differentiation row
    ('P5 A3 weak_diff_replace',
     "        return (np.empty((0, basis.shape[1] if basis.ndim == 2 else 0), float), np.empty((0, values.shape[1] if values.ndim == 2 else 0), float))\n    weights = np.ones(lag + 1, float)",
     "        return (np.empty((0, basis.shape[1] if basis.ndim == 2 else 0), float), np.empty((0, values.shape[1] if values.ndim == 2 else 0), float))\n    if ABL_WEAK_DIFF_REPLACE:\n        # A3 replacement ablation: Simpson weak-integration row -> differentiation row (A = Phi(x_k), b = (x_{k+lag}-x_k)/(lag*dt))\n        design = np.asarray(basis[:-lag], float)\n        targets = (values[lag:] - values[:-lag]) / (float(lag) * float(dt))\n        finite = np.all(np.isfinite(design), axis=1) & np.all(np.isfinite(targets), axis=1)\n        return (np.asarray(design[finite], float), np.asarray(targets[finite], float))\n    weights = np.ones(lag + 1, float)"),
    # P6 Pareto ablation
    ('P6 pareto drop',
     "    front = pareto_front(scored, [lambda c: c['snapshot_quadrature_mse'], lambda c: c['final_structural_cost'], lambda c: c.get('final_semigroup_mse', c.get('rollout', np.inf))])",
     "    objectives = [lambda c: c['snapshot_quadrature_mse'], lambda c: c['final_structural_cost'], lambda c: c.get('final_semigroup_mse', c.get('rollout', np.inf))]\n    if ABL_PARETO_DROP in (1, 2, 3):\n        # Pareto ablation: the dropped dimension is replaced by the constant 0 (excluded from dominance; that term degenerates in knee scoring), while the other dimensions keep their position semantics.\n        objectives[ABL_PARETO_DROP - 1] = (lambda c: 0.0)\n    front = pareto_front(scored, objectives)"),
    # P7 A5: winner challenge
    ('P7 A5 winner_anchored',
     "def winner_anchored_evidence_challenge(incumbent, cands, Xva, dt, d, retain_multiple_knees=True):\n    if not bool(retain_multiple_knees):",
     "def winner_anchored_evidence_challenge(incumbent, cands, Xva, dt, d, retain_multiple_knees=True):\n    if ABL_CHALLENGE_OFF:\n        return (incumbent, {'accepted': False, 'skipped_reason': 'ablation_challenge_off'})\n    if not bool(retain_multiple_knees):"),
    # P8 A5: install
    ('P8 A5 install',
     "def install(engine):\n    if getattr(engine, '_GENERIC_JOINT_MULTIHORIZON_INSTALLED', False):",
     "def install(engine):\n    if ABL_CHALLENGE_OFF:\n        return engine\n    if getattr(engine, '_GENERIC_JOINT_MULTIHORIZON_INSTALLED', False):"),
    # P9 A5: install_signed_orbit
    ('P9 A5 install_signed_orbit',
     "def install_signed_orbit(engine):\n    if getattr(engine, '_GENERIC_SIGNED_ORBIT_INSTALLED', False):",
     "def install_signed_orbit(engine):\n    if ABL_CHALLENGE_OFF:\n        return engine\n    if getattr(engine, '_GENERIC_SIGNED_ORBIT_INSTALLED', False):"),
    # P10 weak-flow gate 1 (same-support refinement)
    ('P10 weakflow gate1',
     "    if not initial_search_resolution_certified and initial_foundational_resolution and np.isfinite(initial_direct_precheck_mse) and (float(initial_direct_precheck_mse) <= float(initial_direct_precheck_tolerance)):",
     "    if (not ABL_WEAK_FLOW_OFF) and (not _budget_exceeded()) and (not initial_search_resolution_certified) and initial_foundational_resolution and np.isfinite(initial_direct_precheck_mse) and (float(initial_direct_precheck_mse) <= float(initial_direct_precheck_tolerance)):"),
    # P11 budget gate: parameterized_binary
    ('P11 budget gate param_binary',
     "    if initial_search_resolution_certified:\n        parameterized_binary_candidates = []\n    else:\n        (parameterized_binary_candidates, _) = _operator_generic_parameterized_binary_stage(list(candidates), Xtr, Xva, float(dt), int(d))",
     "    if initial_search_resolution_certified:\n        parameterized_binary_candidates = []\n    elif _budget_exceeded():\n        parameterized_binary_candidates = []\n    else:\n        (parameterized_binary_candidates, _) = _operator_generic_parameterized_binary_stage(list(candidates), Xtr, Xva, float(dt), int(d))"),
    # P12 budget gate: composition
    ('P12 budget gate composition',
     "    composition_needed = bool(not initial_search_resolution_certified and (not candidate_closure_certified(final, Xva, dt, d)))",
     "    composition_needed = bool(not initial_search_resolution_certified and (not candidate_closure_certified(final, Xva, dt, d)) and (not _budget_exceeded()))"),
    # P13 budget gate: depth_two
    ('P13 budget gate depth_two',
     "    depth_two_needed = bool(not initial_search_resolution_certified and (not candidate_closure_certified(final, Xva, dt, d)))",
     "    depth_two_needed = bool(not initial_search_resolution_certified and (not candidate_closure_certified(final, Xva, dt, d)) and (not _budget_exceeded()))"),
    # P14 weak-flow/budget gate: affine
    ('P14 weakflow/budget gate affine',
     "    affine_argument_needed = bool(composition_needed and (not pre_affine_numerical_closure) and (not pre_affine_absolute_multievidence_resolution) and (not pre_affine_rotating_weak_resolution) and pre_affine_direct_affine_unary_anchor)\n    if affine_argument_needed:",
     "    affine_argument_needed = bool(composition_needed and (not pre_affine_numerical_closure) and (not pre_affine_absolute_multievidence_resolution) and (not pre_affine_rotating_weak_resolution) and pre_affine_direct_affine_unary_anchor)\n    if ABL_WEAK_FLOW_OFF or _budget_exceeded():\n        affine_argument_needed = False\n    if affine_argument_needed:"),
    # P15 budget gate: reflection
    ('P15 budget gate reflection',
     "    reflection_round_needed = bool(affine_argument_needed and (not post_affine_absolute_multievidence_resolution))",
     "    reflection_round_needed = bool(affine_argument_needed and (not post_affine_absolute_multievidence_resolution) and (not _budget_exceeded()))"),
    # P16 budget gate: terminal
    ('P16 budget gate terminal',
     "    terminal_needed = bool(not initial_search_resolution_certified and (not candidate_closure_certified(final, Xva, dt, d)) and (not post_affine_absolute_multievidence_resolution))",
     "    terminal_needed = bool(not initial_search_resolution_certified and (not candidate_closure_certified(final, Xva, dt, d)) and (not post_affine_absolute_multievidence_resolution) and (not _budget_exceeded()))"),
    # P17 budget gate: winner challenge
    ('P17 budget gate winner',
     "    if initial_search_resolution_certified:\n        pass\n    else:\n        (final, _) = winner_anchored_evidence_challenge(final, list(selection_pool) + [final], Xva, dt, d, retain_multiple_knees=True)",
     "    if initial_search_resolution_certified or _budget_exceeded():\n        pass\n    else:\n        (final, _) = winner_anchored_evidence_challenge(final, list(selection_pool) + [final], Xva, dt, d, retain_multiple_knees=True)"),
    # P18 weak-flow/budget gate: flow challenge + stamp
    ('P18 weakflow/budget gate flow + stamp',
     "    if pre_flow_closure_certified:\n        pass\n    else:\n        (final, _) = koopman_candidate_flow_challenge_operator_generic(final, list(selection_pool) + [final], flow_source, Xva, float(dt), int(d))\n    return build_fit_result(final, Xtr, Xva, dt, d)",
     "    if pre_flow_closure_certified or ABL_WEAK_FLOW_OFF or _budget_exceeded():\n        pass\n    else:\n        (final, _) = koopman_candidate_flow_challenge_operator_generic(final, list(selection_pool) + [final], flow_source, Xva, float(dt), int(d))\n    final = dict(final)\n    final['time_budget_limited'] = bool(_budget_exceeded())\n    _LAST_FIT_META['time_budget_limited'] = bool(final['time_budget_limited'])\n    return build_fit_result(final, Xtr, Xva, dt, d)"),
    # P19 fit start stamp
    ('P19 fit start stamp',
     "def _koopman_fit_core(X, dt, seed=11, val_split=0.25, common_dag_resource_tier=None, flow_source=None):\n    reset_search_caches()",
     "def _koopman_fit_core(X, dt, seed=11, val_split=0.25, common_dag_resource_tier=None, flow_source=None):\n    reset_search_caches()\n    _FIT_STARTED_AT[0] = time.perf_counter()\n    _LAST_FIT_META['time_budget_limited'] = False"),
    # P20 build_fit_result passthrough
    ('P20 build_fit_result passthrough',
     "    return {'algorithm': 'unified_koopman_expression_dag', 'terms': export_terms, 'C': export_C, 'equations': eqs, 'canonical_equations': eqs, 'export_tolerance': float(export_tol)}",
     "    return {'algorithm': 'unified_koopman_expression_dag', 'terms': export_terms, 'C': export_C, 'equations': eqs, 'canonical_equations': eqs, 'export_tolerance': float(export_tol), 'time_budget_limited': bool(seed.get('time_budget_limited', False)), 'physical_structure_cost': float(candidate_structural_cost({'terms': list(export_terms), 'C': np.asarray(export_C, float)}))}"),
    # P21 discovery result attach
    ('P21 discovery result attach',
     "    return DynamicsDiscoveryResult(equations=equations, time_step=dt, active_terms=active_terms, coefficient_matrix=coefficients, terms=terms, hyperparameters=effective_hyperparameters)",
     "    result = DynamicsDiscoveryResult(equations=equations, time_step=dt, active_terms=active_terms, coefficient_matrix=coefficients, terms=terms, hyperparameters=effective_hyperparameters)\n    result.time_budget_limited = bool(fit.get('time_budget_limited', False))\n    result.equation_complexity = float(fit.get('physical_structure_cost', float('nan')))\n    return result"),
    # P22 main payload
    ('P22 main payload',
     "        'ram_memory': ram_monitor.report(),\n    }",
     "        'ram_memory': ram_monitor.report(),\n        'time_budget_limited': bool(getattr(result, 'time_budget_limited', False)),\n        'equation_complexity': float(getattr(result, 'equation_complexity', float('nan'))),\n    }"),
    # P23 pair-diff seed wrapper
    ('P23 pair-diff seed wrapper',
     "        _FLOW_EVIDENCE_CONTEXT.reset(token)\nFINAL_SYNTHESIS_VERSION = 'KOOPMAN-SYMBOLIC'",
     "        _FLOW_EVIDENCE_CONTEXT.reset(token)\n" + PAIRDIFF_BLOCK),
    # P25 Windows temp-dir cleanup retry (mmap release race; numeric semantics unchanged)
    ('P25 tempdir cleanup retry',
     "    def close(self):\n        self.directory.cleanup()",
     "    def close(self):\n        import gc as _gc, time as _time\n        for _attempt in range(6):\n            try:\n                self.directory.cleanup()\n                return\n            except PermissionError:\n                _gc.collect()\n                _time.sleep(1.0)\n        try:\n            self.directory.cleanup()\n        except Exception:\n            pass  # In the ablation environment a leftover temp directory is acceptable; avoid a whole batch crashing on a cleanup race."),
]


def apply(src: Path, dst: Path):
    text = src.read_text(encoding='utf-8')
    ok = 0
    for name, old, new in PATCHES:
        n = text.count(old)
        if n != 1:
            print(f'[FAIL] {name}: anchor appears {n} times (exactly 1 required), not applied', flush=True)
            print(f'       first 80 chars of the anchor: {old[:80]!r}', flush=True)
            sys.exit(2)
        text = text.replace(old, new, 1)
        ok += 1
        print(f'[ok] {name}', flush=True)
    dst.write_text(text, encoding='utf-8')
    py_compile.compile(str(dst), doraise=True)
    print(f'\nall {ok} patches applied successfully and syntax compilation passed: {dst}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    apply(Path(sys.argv[1]), Path(sys.argv[2]))
