from __future__ import annotations
FIXED_COMPOSITE_PRODUCTION_WHITELIST = ('shared_child_closure', 'state_carrier_x_i_times_u_q', 'shared_argument_product_u1_q_times_u2_q')
GENERIC_DAG_GRAMMAR_OPERATORS = ('registered_unary', 'add', 'multiply', 'divide')
import math
import hashlib
import heapq
import weakref
import sys
import inspect
import os
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache, wraps
from itertools import combinations, product as cartesian_product
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from scipy.linalg import expm, logm, lstsq as scipy_lstsq
from scipy.optimize import least_squares, minimize, minimize_scalar
from scipy.sparse import block_diag as sparse_block_diag, csr_matrix, hstack as sparse_hstack, lil_matrix, vstack as sparse_vstack
from scipy.sparse.linalg import LinearOperator
EPS = 1e-08
_CANDIDATE_CACHE = {}
_CANDIDATE_REJECT = object()
_OPERATOR_FIT_CACHE = {}
_OPERATOR_FIT_REJECT = object()
_WINDOW_LOSS_CACHE = {}
_NECESSITY_CACHE = {}
_TERM_VALUE_CACHE = {}
_SAFE_TERM_VALUE_CACHE = {}
_SAFE_TERM_VALUE_REJECT = object()
_TERM_STATS_CACHE = {}
_TERM_STATS_REJECT = object()
_FEATURE_CACHE = {}
_WEAK_SIMPSON_OPERATOR_CACHE = {}
_TARGET_RMS_SCALE_CACHE = {}
_SEMIGROUP_TARGET_SCALE_CACHE = {}
_EXPORT_COMPLEXITY_CACHE = {}
_FLATTEN_CACHE = {}
_STATE_ARRAY_IDENTITIES = {}
_STATE_VIEW_KEYS = {}
_STATE_ARRAY_NEXT_TOKEN = 0
_PARALLEL_BATCH_CHECKPOINT_DIRECTORY = None
_PARALLEL_BATCH_CHECKPOINT_NAMESPACE = None
_DEPENDENCY_CLOSURE_NAME_CACHE = {}
_CLOSURE_EXPAND_NAME_CACHE = {}
_INTERNAL_SUBEXPRESSION_NAME_CACHE = {}
_DAG_REUSE_WEIGHT_NAME_CACHE = {}
_OPERATOR_COMPLEXITY_NAME_CACHE = {}
_TERM_DAG_NODE_COUNT_CACHE = {}
_NODE_CONSTRUCTOR_CACHE = {}

def configure_parallel_batch_checkpoint(directory=None, namespace=None):
    global _PARALLEL_BATCH_CHECKPOINT_DIRECTORY, _PARALLEL_BATCH_CHECKPOINT_NAMESPACE
    previous = (_PARALLEL_BATCH_CHECKPOINT_DIRECTORY, _PARALLEL_BATCH_CHECKPOINT_NAMESPACE)
    if directory is None:
        _PARALLEL_BATCH_CHECKPOINT_DIRECTORY = None
        _PARALLEL_BATCH_CHECKPOINT_NAMESPACE = None
    else:
        import os
        _PARALLEL_BATCH_CHECKPOINT_DIRECTORY = os.path.abspath(os.fspath(directory))
        _PARALLEL_BATCH_CHECKPOINT_NAMESPACE = '' if namespace is None else str(namespace)
    return previous

CACHE_MAX_ITEMS = 6000
STRUCTURE_CACHE_MAX_ITEMS = 200000
EQL_PRIMITIVES = ('id', 'square', 'cube', 'sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs')
GENERIC_COMPOSITION_PRIMITIVES = EQL_PRIMITIVES
COMPACT_EQUIV_OPS = ('sin', 'cos', 'tanh', 'exp', 'logabs', 'sqrtabs', 'abs')
PRIMITIVE_SIGN_SYMMETRY = {'id': 'odd', 'square': 'even', 'cube': 'odd', 'sin': 'odd', 'cos': 'even', 'tanh': 'odd', 'abs': 'even', 'exp': 'none', 'logabs': 'even', 'sqrtabs': 'even'}
RIDGE_LAMBDA = 1e-10
SCALE_CORRECT_NUMERIC_BASIS = True
INTERNAL_VALIDATION_SPLIT_SEED = 11
FINAL_SYNTHESIS_VERSION = 'KOOPMAN-SYMBOLIC'
COEF_TOL = 0.0005
EQUATION_TOL = 0.0001
MIN_STRUCTURE_SWITCH_DELTA_BIC = 2.0
MIN_PREDICTIVE_AIC_RELATIVE_LIKELIHOOD = 0.1
EXPORT_COEF_REL_FLOOR = 0.005
MDL_COMPLEXITY_WEIGHT = 1.0
MIN_HELDOUT_IMPROVEMENT_FRACTION = 1.0
GENERATOR_SCALE_MAX = 1000000.0
MAX_ACTIVE_PER_DIM = 9
PRODUCT_ATOM_RESOURCE_CAP = 180
COMMON_PRODUCT_DAG_RESOURCE_CAP = 220
GENERIC_DEPTH2_BASE_CAP = 8
GENERIC_DEPTH2_ROOT_CAP = 256
GENERIC_TERMINAL_PARENT_MAX_NODES = 4
GENERIC_COMPOSITION_BEAM = 24
GENERIC_COMPOSITION_PARENT_CAP = 16
GENERIC_COMPOSITION_AFFINE_CAP = 12
GENERIC_COMPOSITION_CARRIER_CAP = 256
GENERIC_COMPOSITION_TRANSFORMED_CAP = 1152
GENERIC_COMPOSITION_TERMINAL_CAP = 4
GENERIC_COMPOSITION_GROUP_CAP = 256
GENERIC_COMPOSITION_GROUP_WIDTH = 4
GENERIC_COMPOSITION_LAYERED_CAP = 48
GENERIC_COMPOSITION_ORBIT_PRODUCTION_CAP = 16384
GENERIC_AFFINE_FORM_MAXITER = 16
GENERIC_SHARED_CHILD_RADIAL_GRID = 17
_KOOPMAN_PARALLEL_WORKERS = None
_KOOPMAN_PARALLEL_MAX_WORKERS = 4
_PROCESS_PARALLEL_MIN_WORK_UNITS = 50000
_MATRIX_FREE_NONLINEAR_JACOBIAN_MIN_BYTES = 48 * 1024 * 1024
_FLOW_INTERNAL_PARALLEL_MIN_WORK_UNITS = 400000
_FLOW_PARALLEL_SPARSE_MIN_NONZEROS = 2000000
_FLOW_INTERNAL_THREAD_POOL = None
_FLOW_SUBPROCESS_THREAD_WORKERS = 1
_ANCHORED_PARALLEL_STATE = None
_ANCHORED_PARALLEL_NUMERICAL_CONTEXT = None
_PARAMETERIZED_PARALLEL_STATE = None
_PARAMETERIZED_PARALLEL_NUMERICAL_CONTEXT = None
_CROSSFIT_PARALLEL_STATE = None
_CROSSFIT_PARALLEL_NUMERICAL_CONTEXT = None
_AFFINE_PARALLEL_STATE = None
_AFFINE_IN_SUBPROCESS = False
_AFFINE_ISOLATED_SINGLE_EXECUTOR = None
_ORTHOGONAL_PARALLEL_STATE = None
_SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR = 0
_AFFINE_PARALLEL_NUMERICAL_CONTEXT = None
_AFFINE_WEAK_RESULT_CACHE = {}
_AFFINE_PROJECTION_RESULT_CACHE = {}
_AFFINE_PROFILE_RESULT_CACHE = {}
_AFFINE_STATE_REFIT_RESULT_CACHE = {}
_AFFINE_SHARED_WEAK_SUPPORT_CACHE = {}

# Computation-only runtime. No candidate, statistical, solver or selection policy
# is defined here. Serial and process execution call the same numerical kernels.
import atexit as _compute_atexit
import time as _compute_time
from collections import OrderedDict as _ComputeOrderedDict
from itertools import islice as _compute_islice

_COMPUTE_OPTIMIZATION_VERSION = 'compute-only-20260920-v2-adaptive'
_COMPUTE_POOL = None
_COMPUTE_POOL_SIZE = 0
_COMPUTE_POOL_LOCK = threading.RLock()
_COMPUTE_CHILD_SESSION = None
_COMPUTE_IN_WORKER = False
_COMPUTE_DISPATCH_STATS = []
_COMPUTE_RUN_STARTED = None
_COMPUTE_RUN_LIMIT_SECONDS = 36000.0
_COMPUTE_LAST_PROGRESS = None
_COMPUTE_ORIGINAL_LSTSQ = np.linalg.lstsq
_COMPUTE_ORIGINAL_LEAST_SQUARES = least_squares
_COMPUTE_CACHE_ENABLED = True
_COMPUTE_BLAS_LOCAL = threading.local()


class ComputeBudgetExceeded(BaseException):
    """Abort the run, not a candidate: never convert this into model rejection."""


class _ComputeExactCache:
    """Process-local, byte-bounded LRU. Keys contain exact input bytes."""
    def __init__(self, byte_limit=64 * 1024 * 1024, item_limit=2048):
        self.byte_limit = int(byte_limit)
        self.item_limit = int(item_limit)
        self.entries = _ComputeOrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.lock = threading.RLock()

    def get(self, key):
        with self.lock:
            item = self.entries.get(key)
            if item is None:
                self.misses += 1
                return None
            self.hits += 1
            self.entries.move_to_end(key)
            return item[0]

    def put(self, key, value, size):
        size = int(size)
        if size > self.byte_limit:
            return
        with self.lock:
            old = self.entries.pop(key, None)
            if old is not None:
                self.bytes -= old[1]
            while self.entries and (self.bytes + size > self.byte_limit or len(self.entries) >= self.item_limit):
                _, item = self.entries.popitem(last=False)
                self.bytes -= item[1]
            self.entries[key] = (value, size)
            self.bytes += size

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.bytes = 0

    def report(self):
        with self.lock:
            return {'entries': len(self.entries), 'bytes': self.bytes,
                    'hits': self.hits, 'misses': self.misses}


_COMPUTE_WEAK_BASIS_CACHE = _ComputeExactCache()
_COMPUTE_LSTSQ_CACHE = _ComputeExactCache()
_COMPUTE_DISPLAY_CACHE = _ComputeExactCache(byte_limit=8 * 1024 * 1024)


def _compute_array_key(values):
    values = np.asarray(values)
    # Strides are included: even the original LAPACK input layout must match.
    return (values.shape, values.strides, values.dtype.str, values.tobytes(order='A'))


def _compute_weak_basis(values, terms, cache_term_values=False):
    """Reuse only exactly identical observed inputs; never cache evolving RK states."""
    evaluator = feature if cache_term_values else feature_uncached
    if not _COMPUTE_CACHE_ENABLED:
        return evaluator(values, terms)
    array_key = _compute_array_key(values)
    key = (array_key, _terms_signature(terms), bool(cache_term_values), float(EPS))
    result = _COMPUTE_WEAK_BASIS_CACHE.get(key)
    if result is None:
        result = evaluator(values, terms)
        _COMPUTE_WEAK_BASIS_CACHE.put(key, result, len(array_key[-1]) + int(result.nbytes) + 256 + 32 * len(terms))
    return result


def _compute_exact_lstsq(matrix, target, rcond=None):
    """Memoize the original NumPy SVD solve, without changing solver or grouping."""
    if not _COMPUTE_CACHE_ENABLED:
        return _COMPUTE_ORIGINAL_LSTSQ(matrix, target, rcond=rcond)
    akey, bkey = _compute_array_key(matrix), _compute_array_key(target)
    key = (akey, bkey, rcond)
    result = _COMPUTE_LSTSQ_CACHE.get(key)
    if result is None:
        result = _COMPUTE_ORIGINAL_LSTSQ(matrix, target, rcond=rcond)
        result = tuple(value.copy() if isinstance(value, np.ndarray) else value for value in result)
        size = len(akey[-1]) + len(bkey[-1]) + 512 + sum(value.nbytes for value in result if isinstance(value, np.ndarray))
        _COMPUTE_LSTSQ_CACHE.put(key, result, size)
    # Callers are allowed to mutate a solution; cached results remain private.
    return tuple(value.copy() if isinstance(value, np.ndarray) else value for value in result)


def _compute_reset_exact_caches():
    for cache in (_COMPUTE_WEAK_BASIS_CACHE, _COMPUTE_LSTSQ_CACHE, _COMPUTE_DISPLAY_CACHE):
        cache.clear()


def _compute_check_budget(remaining_seconds=None):
    started = _compute_budget_started()
    if started is None:
        return
    elapsed = _compute_time.perf_counter() - started
    projected = elapsed + max(0.0, float(remaining_seconds or 0.0))
    if projected > _COMPUTE_RUN_LIMIT_SECONDS:
        raise ComputeBudgetExceeded(
            'Computation stopped without exporting a partial model: '
            f'elapsed={elapsed:.3f}s, projected_lower_scope_total={projected:.3f}s, '
            f'limit={_COMPUTE_RUN_LIMIT_SECONDS:.3f}s. '
            'The projection covers the current dispatch, not unvisited search branches.')


def _compute_emit(event, **fields):
    global _COMPUTE_LAST_PROGRESS
    _COMPUTE_LAST_PROGRESS = {'event': str(event), **fields}
    # Only the coordinator writes the main JSONL. Workers return timing records.
    if not _COMPUTE_IN_WORKER and globals().get('_COMPUTE_MONITOR_ENABLED', False):
        emitter = globals().get('_progress_emit')
        if emitter is not None:
            emitter(event, **fields)


def _compute_worker_limit(task_count, requested=None):
    configured = _KOOPMAN_PARALLEL_WORKERS
    workflow_workers = globals().get('_COMPUTE_WORKFLOW_WORKERS')
    limit = int(_KOOPMAN_PARALLEL_MAX_WORKERS if workflow_workers is None else workflow_workers)
    available = int(limit if configured is None else configured)
    if requested is not None:
        available = min(available, int(requested))
    if (globals().get('_COMPUTE_SERIAL_BATCH_LOCAL') is not None and getattr(_COMPUTE_SERIAL_BATCH_LOCAL, 'active', False)) or _COMPUTE_IN_WORKER or _AFFINE_IN_SUBPROCESS or (globals().get('_COMPUTE_THREAD_LOCAL') is not None and getattr(_COMPUTE_THREAD_LOCAL, 'active', False)):
        return 1
    return max(1, min(available, limit, _compute_cpu_capacity(), max(1, int(task_count))))


def _compute_blas_context():
    from contextlib import contextmanager, nullcontext
    if _COMPUTE_IN_WORKER:
        return nullcontext()  # initializer owns a lifetime one-thread BLAS limit
    @contextmanager
    def limited():
        depth = int(getattr(_COMPUTE_BLAS_LOCAL, 'depth', 0))
        _COMPUTE_BLAS_LOCAL.depth = depth + 1
        try:
            if depth:
                yield
            else:
                try:
                    from threadpoolctl import threadpool_limits
                    context = threadpool_limits(limits=1, user_api='blas')
                except ImportError:
                    context = nullcontext()
                with context:
                    yield
        finally:
            _COMPUTE_BLAS_LOCAL.depth = depth
    return limited()


def _compute_right_svd(matrix):
    # Keep the complete right null space for wide matrices. The left singular
    # vectors are unused at both call sites; tall full U is unnecessary.
    return np.linalg.svd(matrix, full_matrices=bool(matrix.shape[0] < matrix.shape[1]))


def _compute_memoize_shared_display(function):
    @wraps(function)
    def cached(rhs_list, d):
        key = ('shared_display', tuple(str(rhs) for rhs in rhs_list), int(d))
        value = _COMPUTE_DISPLAY_CACHE.get(key) if _COMPUTE_CACHE_ENABLED else None
        if value is None:
            value = tuple(function(rhs_list, d))
            if _COMPUTE_CACHE_ENABLED:
                size = 512 + sum(len(x.encode('utf-8')) for x in key[1] + value)
                _COMPUTE_DISPLAY_CACHE.put(key, value, size)
        return list(value)
    return cached


def _compute_safe_least_squares(*args, **kwargs):
    try:
        return _COMPUTE_ORIGINAL_LEAST_SQUARES(*args, **kwargs)
    except IndexError:
        if kwargs.get('method') != 'trf':
            raise
        retry = dict(kwargs)
        retry['method'] = 'dogbox'
        return _COMPUTE_ORIGINAL_LEAST_SQUARES(*args, **retry)


def _compute_runtime_configuration():
    configuration = dict(_affine_parallel_configuration())
    configuration['_KOOPMAN_PARALLEL_WORKERS'] = _KOOPMAN_PARALLEL_WORKERS
    configuration['_compute_safe_trust_region'] = getattr(least_squares, '__name__', '') in (
        'one_dimensional_trust_region_fallback', 'dimension_safe_least_squares', '_compute_safe_least_squares')
    configuration['_COMPUTE_CACHE_ENABLED'] = bool(_COMPUTE_CACHE_ENABLED)
    context = globals().get('_FLOW_EVIDENCE_CONTEXT')
    configuration['_compute_flow_context'] = None if context is None else context.get()
    return configuration


def _compute_apply_runtime_configuration(configuration):
    global least_squares
    for name, value in configuration.items():
        if name not in ('_compute_safe_trust_region', '_compute_flow_context'):
            globals()[name] = value
    context = globals().get('_FLOW_EVIDENCE_CONTEXT')
    if context is not None:
        context.set(configuration.get('_compute_flow_context'))
    least_squares = _compute_safe_least_squares if configuration.get('_compute_safe_trust_region') else _COMPUTE_ORIGINAL_LEAST_SQUARES


def _compute_worker_initializer():
    global _COMPUTE_IN_WORKER, _AFFINE_IN_SUBPROCESS, _FLOW_SUBPROCESS_THREAD_WORKERS
    _COMPUTE_IN_WORKER = True
    _AFFINE_IN_SUBPROCESS = True
    _FLOW_SUBPROCESS_THREAD_WORKERS = 1
    _affine_parallel_limit_blas()
    for name in ('candidate', 'fit_K_with_features', 'safe_log', 'sparse_generator_projection',
                 '_candidate_weak_integral_validation_bic', '_latent_block_candidate_flow_fit',
                 '_latent_block_candidate_flow_score', 'optimize_generic_crossfit_topology'):
        _progress_wrap(name, 'worker:' + name, False)


def _compute_pool(workers):
    global _COMPUTE_POOL, _COMPUTE_POOL_SIZE, _COMPUTE_STARTUP_SECONDS
    if _COMPUTE_IN_WORKER:
        raise RuntimeError('Nested process pools are not permitted')
    with _COMPUTE_POOL_LOCK:
        if _COMPUTE_POOL is not None and _COMPUTE_POOL_SIZE < int(workers):
            _compute_shutdown_pool()
        if _COMPUTE_POOL is None:
            workers = _compute_worker_limit(max(int(workers), int(_KOOPMAN_PARALLEL_MAX_WORKERS), int(globals().get('_COMPUTE_WORKFLOW_WORKERS') or 0)))
            startup_started = _compute_time.perf_counter()
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            # Never fork a parent containing BLAS, progress or RAM-monitor threads.
            context = multiprocessing.get_context('spawn')
            # Limits must be inherited before NumPy is imported by a fresh worker.
            names = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
            previous = {name: os.environ.get(name) for name in names}
            try:
                for name in names:
                    os.environ[name] = '1'
                _COMPUTE_POOL = ProcessPoolExecutor(max_workers=int(workers), mp_context=context, initializer=_compute_worker_initializer)
                # Pool workers are created lazily on submit. These warmups force
                # their creation while the inherited numerical environment is set.
                import tempfile
                from pathlib import Path
                with tempfile.TemporaryDirectory(prefix='koopman-startup-') as startup:
                    release_path = str(Path(startup) / 'release')
                    warmups = [_COMPUTE_POOL.submit(_compute_worker_ready, release_path) for _ in range(int(workers))]
                    deadline = _compute_time.monotonic() + 120.0
                    while len(list(Path(startup).glob('ready-*'))) < int(workers):
                        _compute_check_budget()
                        for future in warmups:
                            if future.done() and future.exception() is not None:
                                future.result()
                        if _compute_time.monotonic() >= deadline:
                            raise TimeoutError('Not all pool workers reached the startup barrier')
                        _compute_time.sleep(0.005)
                    Path(release_path).touch()
                    for future in warmups:
                        future.result(timeout=120.0)
            except BaseException:
                _compute_shutdown_pool(abort=True)
                raise
            finally:
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
            _COMPUTE_POOL_SIZE = int(workers)
            _COMPUTE_STARTUP_SECONDS = _compute_time.perf_counter() - startup_started
        return _COMPUTE_POOL


def _compute_worker_ready(release_path=None):
    if release_path is not None:
        from pathlib import Path
        release = Path(release_path)
        (release.parent / ('ready-' + str(os.getpid()))).touch()
        deadline = _compute_time.monotonic() + 120.0
        while not release.exists():
            if _compute_time.monotonic() > deadline:
                raise TimeoutError('Worker startup barrier expired')
            _compute_time.sleep(0.01)
    return os.getpid()


def _compute_shutdown_pool(abort=False):
    global _COMPUTE_POOL, _COMPUTE_POOL_SIZE
    executor = _COMPUTE_POOL
    _COMPUTE_POOL = None
    _COMPUTE_POOL_SIZE = 0
    if executor is None:
        return
    if abort:
        # Python 3.10-3.13 do not expose terminate_workers(). Do not wait on a
        # broken executor whose running numerical calls may never return.
        processes = tuple((getattr(executor, '_processes', None) or {}).values())
        for process in processes:
            try:
                if process.is_alive():
                    process.terminate()
            except (OSError, ValueError):
                pass
        for process in processes:
            try:
                process.join(timeout=1.0)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=1.0)
            except (OSError, ValueError):
                pass
        executor.shutdown(wait=False, cancel_futures=True)
    else:
        executor.shutdown(wait=True, cancel_futures=True)


class _ComputeSession:
    """Write one DAG pickle and one shared, copy-on-write numerical buffer bank."""
    def __init__(self, kind, mode, payload, configuration=None):
        import tempfile
        import pickle
        import json
        from pathlib import Path
        self.directory = tempfile.TemporaryDirectory(prefix='koopman-compute-')
        self.root = Path(self.directory.name)
        offsets = []
        self.buffer_bytes = 0
        bundle = (str(kind), str(mode), payload, configuration or _compute_runtime_configuration())
        try:
            with (self.root / 'buffers.bin').open('wb') as buffers:
                def collect(buffer):
                    raw = buffer.raw()
                    if raw.nbytes < 65536:
                        return True  # small buffers stay inside the DAG pickle
                    offset = buffers.tell()
                    buffers.write(raw)
                    offsets.append((int(offset), int(raw.nbytes)))
                    self.buffer_bytes += raw.nbytes
                    return None
                with (self.root / 'payload.pkl').open('wb') as stream:
                    pickle.dump(bundle, stream, protocol=5, buffer_callback=collect)
            (self.root / 'buffers.json').write_text(json.dumps(offsets), encoding='utf-8')
            self.metadata_bytes = int((self.root / 'payload.pkl').stat().st_size)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.directory.cleanup()


def _compute_load_session(path):
    global _COMPUTE_CHILD_SESSION
    import json
    import mmap
    import pickle
    from pathlib import Path
    if _COMPUTE_CHILD_SESSION is not None and _COMPUTE_CHILD_SESSION[0] == path:
        return _COMPUTE_CHILD_SESSION[1]
    # Release old array caches before changing banks. Python ndarray.base keeps
    # a mapping alive as long as an in-flight returned array still references it.
    reset_search_caches()
    root = Path(path)
    offsets = json.loads((root / 'buffers.json').read_text(encoding='utf-8'))
    views = []
    mapping = None
    if offsets:
        with (root / 'buffers.bin').open('rb') as stream:
            mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
        views = [memoryview(mapping)[int(offset):int(offset) + int(size)] for offset, size in offsets]
    with (root / 'payload.pkl').open('rb') as stream:
        bundle = pickle.load(stream, buffers=views)
    _compute_apply_runtime_configuration(bundle[3])
    _COMPUTE_CHILD_SESSION = (str(path), bundle, mapping)
    return bundle


def _compute_task_status(path, index, state):
    import json
    from pathlib import Path
    root = Path(path)
    destination = root / ('worker_' + str(os.getpid()) + '.json')
    temporary = root / ('worker_' + str(os.getpid()) + '.tmp')
    try:
        temporary.write_text(json.dumps({'pid': os.getpid(), 'task_position': int(index),
            'state': str(state), 'monotonic': _compute_time.monotonic()}), encoding='utf-8')
        os.replace(temporary, destination)
    except OSError:
        pass


def _compute_execute_local(kind, mode, payload, task):
    global _AFFINE_PARALLEL_STATE, _ORTHOGONAL_PARALLEL_STATE, _FLOW_SUBPROCESS_THREAD_WORKERS
    if kind == 'calls':
        return _compute_call_task(payload, task)
    if kind == 'affine':
        previous = _AFFINE_PARALLEL_STATE
        previous_flow_workers = _FLOW_SUBPROCESS_THREAD_WORKERS
        if _COMPUTE_IN_WORKER:
            _FLOW_SUBPROCESS_THREAD_WORKERS = max(1, int(payload.get('_flow_subprocess_thread_workers', 1)))
        _AFFINE_PARALLEL_STATE = (str(mode), payload)
        try:
            return _affine_parallel_worker(task)
        finally:
            _AFFINE_PARALLEL_STATE = previous
            _FLOW_SUBPROCESS_THREAD_WORKERS = previous_flow_workers
    if kind == 'crossfit':
        return _generic_crossfit_score_batch(payload['batches'][int(task)], payload['context'], return_column_digests=payload['return_column_digests'])
    if kind == 'parameterized':
        return optimize_generic_crossfit_topology(payload['roots'][int(task)], payload['state_cloud'], payload['context'], maxiter=payload['maxiter'])
    if kind == 'anchored':
        return _anchored_weak_product_output(task, payload['pairs'], payload['finite'], payload['folds'], payload['values_count'], payload['resolution_floor'])
    if kind == 'orthogonal':
        previous = _ORTHOGONAL_PARALLEL_STATE
        _ORTHOGONAL_PARALLEL_STATE = (payload['common_state'], str(mode), payload['payload'])
        try:
            return _orthogonal_process_worker(task)
        finally:
            _ORTHOGONAL_PARALLEL_STATE = previous
    raise ValueError(f'Unsupported compute task kind: {kind!r}')


def _compute_process_task(path, position, task):
    started = _compute_time.perf_counter()
    cpu_started = _compute_time.process_time()
    kind, mode, payload, configuration = _compute_load_session(path)
    _compute_task_status(path, position, 'running')
    before = {name: (row['calls'], row['seconds']) for name, row in _PROGRESS_STATS.items()}
    result = _compute_execute_local(kind, mode, payload, task)
    stages = {name: {'calls': int(row['calls'] - before.get(name, (0, 0.0))[0]),
                     'seconds': float(row['seconds'] - before.get(name, (0, 0.0))[1])}
              for name, row in _PROGRESS_STATS.items()
              if row['calls'] > before.get(name, (0, 0.0))[0]}
    elapsed = _compute_time.perf_counter() - started
    cpu_elapsed = _compute_time.process_time() - cpu_started
    _compute_task_status(path, position, 'idle')
    return (int(position), result, {'pid': os.getpid(), 'seconds': elapsed, 'cpu_seconds': cpu_elapsed, 'stages': stages})


def _compute_process_chunk(path, entries):
    started = _compute_time.perf_counter()
    kind, mode, payload, configuration = _compute_load_session(path)
    before = {name: (row['calls'], row['seconds']) for name, row in _PROGRESS_STATS.items()}
    output = []
    _compute_task_status(path, entries[0][0], 'running')
    last_status = _compute_time.perf_counter()
    for position, task in entries:
        if _compute_time.perf_counter() - last_status >= 1.0:
            _compute_task_status(path, position, 'running')
            last_status = _compute_time.perf_counter()
        task_started, cpu_started = _compute_time.perf_counter(), _compute_time.process_time()
        value = _compute_execute_local(kind, mode, payload, task)
        output.append((int(position), value, {'pid': os.getpid(),
                      'seconds': _compute_time.perf_counter() - task_started,
                      'cpu_seconds': _compute_time.process_time() - cpu_started}))
    if output:
        output[-1][2]['stages'] = {
            name: {'calls': int(row['calls'] - before.get(name, (0, 0.0))[0]),
                   'seconds': float(row['seconds'] - before.get(name, (0, 0.0))[1])}
            for name, row in _PROGRESS_STATS.items()
            if row['calls'] > before.get(name, (0, 0.0))[0]}
    _compute_task_status(path, entries[-1][0], 'idle')
    return output


def _compute_running_tasks(session):
    if session is None:
        return []
    import json
    now = _compute_time.monotonic()
    rows = []
    for path in session.root.glob('worker_*.json'):
        try:
            row = json.loads(path.read_text(encoding='utf-8'))
            if row['state'] == 'running':
                row['task_seconds'] = max(0.0, now - row.pop('monotonic'))
                rows.append(row)
        except (ValueError, OSError):
            continue
    return sorted(rows, key=lambda row: -row['task_seconds'])


def _compute_ordered_map_raw(kind, mode, tasks, payload, workers, session=None, chunk_size=1):
    """Bounded dynamic dispatch, completion-order telemetry, input-order results."""
    global _COMPUTE_LAST_RAW_REPORT
    from concurrent.futures import wait, FIRST_COMPLETED
    tasks = list(tasks)
    if not tasks:
        return []
    _compute_check_budget()
    started = _compute_time.perf_counter()
    workers = _compute_worker_limit(len(tasks), workers)
    results = [None] * len(tasks)
    completed = set()
    timings = []
    owned_session = session is None
    report = {'kind': str(kind), 'mode': str(mode), 'task_count': len(tasks), 'workers': workers,
              'backend': 'serial' if workers == 1 else 'persistent_spawn_shared_buffers', 'fallback': None,
              'task_chunk_size': int(chunk_size)}
    def progress(force=False):
        elapsed = _compute_time.perf_counter() - started
        count = len(completed)
        estimate = elapsed * len(tasks) / count if count else None
        _compute_emit('compute_dispatch_progress', **report, completed_tasks=count,
                      stage_seconds=elapsed, estimated_current_dispatch_seconds=estimate,
                      worker_cpu_seconds=sum(row['cpu_seconds'] for row in timings),
                      running_tasks=_compute_running_tasks(session))
        if count >= min(len(tasks), max(8, 2 * workers)):
            _compute_check_budget(max(0.0, (estimate or elapsed) - elapsed))
    try:
        if workers > 1:
            pending = {}
            submitted = 0
            try:
                if session is None:
                    session = _ComputeSession(kind, mode, payload)
                report['payload_metadata_bytes'] = session.metadata_bytes
                report['payload_shared_buffer_bytes'] = session.buffer_bytes
                executor = _compute_pool(workers)
                _compute_emit('compute_dispatch_start', **report)
                last_progress = _compute_time.perf_counter()
                while len(completed) < len(tasks):
                    _compute_check_budget()
                    while submitted < len(tasks) and len(pending) < workers:
                        stop = min(len(tasks), submitted + max(1, int(chunk_size)))
                        entries = tuple((index, tasks[index]) for index in range(submitted, stop))
                        future = executor.submit(_compute_process_chunk, str(session.root), entries)
                        pending[future] = tuple(range(submitted, stop))
                        submitted = stop
                    ready, _ = wait(tuple(pending), timeout=1.0, return_when=FIRST_COMPLETED)
                    for future in ready:
                        expected_positions = pending.pop(future)
                        returned = future.result()
                        if len(returned) != len(expected_positions):
                            raise RuntimeError('Worker chunk cardinality mismatch')
                        for expected, (position, result, timing) in zip(expected_positions, returned):
                            if int(position) != expected:
                                raise RuntimeError('Worker task position mismatch')
                            results[expected] = result
                            completed.add(expected)
                            timings.append(timing)
                    if _compute_time.perf_counter() - last_progress >= 10.0:
                        progress()
                        last_progress = _compute_time.perf_counter()
            except ComputeBudgetExceeded:
                _compute_shutdown_pool(abort=True)
                raise
            except Exception as exc:
                # Preserve every completed answer, retry only unfinished work.
                # A failed process must not silently remove a candidate.
                report['fallback'] = repr(exc)
                _compute_emit('compute_parallel_fallback', **report, completed_tasks=len(completed))
                import warnings
                warnings.warn(f'Koopman {mode}: parallel failure; retrying only unfinished tasks serially: {exc!r}', RuntimeWarning)
                _compute_shutdown_pool(abort=True)
            except BaseException:
                _compute_shutdown_pool(abort=True)
                raise
        if len(completed) < len(tasks):
            with _compute_blas_context():
                for position, task in enumerate(tasks):
                    if position in completed:
                        continue
                    _compute_check_budget()
                    task_started, cpu_started = _compute_time.perf_counter(), _compute_time.process_time()
                    results[position] = _compute_execute_local(kind, mode, payload, task)
                    timings.append({'pid': os.getpid(), 'seconds': _compute_time.perf_counter() - task_started,
                                    'cpu_seconds': _compute_time.process_time() - cpu_started})
                    completed.add(position)
                    if position == len(tasks) - 1 or _compute_time.perf_counter() - task_started >= 10.0:
                        progress()
        stage_totals = {}
        for timing in timings:
            for name, row in timing.get('stages', {}).items():
                total = stage_totals.setdefault(name, {'calls': 0, 'seconds': 0.0})
                total['calls'] += row['calls']
                total['seconds'] += row['seconds']
        report['worker_substages'] = stage_totals
        report.update({'completed_tasks': len(completed), 'seconds': _compute_time.perf_counter() - started,
            'worker_cpu_seconds': sum(row['cpu_seconds'] for row in timings),
            'worker_pids': sorted({int(row['pid']) for row in timings}),
            'maximum_task_seconds': max((row['seconds'] for row in timings), default=0.0)})
        _COMPUTE_LAST_RAW_REPORT = dict(report)
        _compute_emit('compute_dispatch_end', **report)
        return results
    finally:
        if owned_session and session is not None:
            session.close()


# Runtime-only scheduling; none of these quantities enter a statistical score.
_COMPUTE_SCHEDULE_HISTORY = {}
_COMPUTE_SCHEDULE_OVERRIDE = None   # internal validation hook: None / serial / parallel
_COMPUTE_SERIAL_BATCH_LOCAL = threading.local()


def _compute_serial_batch_context():
    from contextlib import contextmanager
    @contextmanager
    def retained_serial():
        old = getattr(_COMPUTE_SERIAL_BATCH_LOCAL, 'active', False)
        _COMPUTE_SERIAL_BATCH_LOCAL.active = True
        try:
            yield
        finally:
            _COMPUTE_SERIAL_BATCH_LOCAL.active = old
    return retained_serial()

_COMPUTE_STARTUP_SECONDS = 3.0
_COMPUTE_LAST_RAW_REPORT = None
_COMPUTE_CPU_CAPACITY = None


def _compute_cpu_capacity():
    global _COMPUTE_CPU_CAPACITY
    if _COMPUTE_CPU_CAPACITY is not None:
        return _COMPUTE_CPU_CAPACITY
    count = int(os.cpu_count() or 1)
    try:
        count = min(count, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    # Respect both CPU affinity and Linux cgroup quotas. workers is an upper
    # bound, not permission to oversubscribe a four-core container 48 times.
    try:
        from pathlib import Path
        quotas = []
        for root in (Path('/sys/fs/cgroup'),):
            paths = [root]
            membership = Path('/proc/self/cgroup').read_text().splitlines()
            for line in membership:
                if line.startswith('0::'):
                    relative = line.split('::', 1)[1].lstrip('/')
                    p = root / relative
                    while p != root and root in p.parents:
                        paths.append(p)
                        p = p.parent
            for path in paths:
                try:
                    quota, period = (path / 'cpu.max').read_text().split()[:2]
                    if quota != 'max':
                        quotas.append(max(1, int(math.ceil(int(quota) / int(period)))))
                except (OSError, ValueError, ZeroDivisionError):
                    continue
            try:
                q = int((root / 'cpu/cpu.cfs_quota_us').read_text())
                p = int((root / 'cpu/cpu.cfs_period_us').read_text())
                if q > 0 and p > 0:
                    quotas.append(max(1, int(math.ceil(q / p))))
            except (OSError, ValueError):
                pass
        if quotas:
            count = min(count, min(quotas))
    except (OSError, ValueError):
        pass
    _COMPUTE_CPU_CAPACITY = max(1, count)
    return _COMPUTE_CPU_CAPACITY


def _compute_work_signature(kind, mode, payload, task_count):
    # Workload, not model quality: array shapes/layouts, DAG sizes, and integer
    # dimensions. Call argument tuples must be traversed, not just their name.
    shapes = []
    visited = set()
    def visit(value, depth=0):
        if len(shapes) >= 24 or depth > 9 or id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, np.ndarray):
            shapes.append(('array', value.ndim, tuple(int(x).bit_length() for x in value.shape), value.dtype.str))
        elif isinstance(value, globals().get('Term', ())):
            shapes.append(('term', value.op, int(term_dag_node_count(value)).bit_length(), len(value.support)))
        elif isinstance(value, dict):
            for key in sorted(value, key=str)[:16]:
                if not str(key).startswith('_'):
                    visit(value[key], depth + 1)
        elif isinstance(value, tuple):
            if len(value) == 5 and isinstance(value[0], str) and isinstance(value[1], tuple) and isinstance(value[2], dict):
                shapes.append(('call', value[0]))
                visit(value[1], depth + 1)
                visit(value[2], depth + 1)
            else:
                shapes.append(('tuple', len(value).bit_length()))
                for entry in value[:10]:
                    visit(entry, depth + 1)
        elif isinstance(value, list) and value:
            shapes.append(('list', len(value).bit_length()))
            for index in dict.fromkeys((0, (len(value)-1)//2, len(value)-1)):
                visit(value[index], depth + 1)
        elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            shapes.append(('integer_size', abs(int(value)).bit_length()))
    visit(payload)
    return (str(kind), str(mode), int(task_count).bit_length(), tuple(shapes))


def _compute_payload_bytes(payload):
    # A cheap lower-bound transport estimate. Pickle serializes shared objects
    # once; count ndarray storage once as well. No extra input copies/hashes.
    seen, total, stack = set(), 0, [payload]
    visited = 0
    while stack and visited < 4096:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj)); visited += 1
        if isinstance(obj, np.ndarray):
            total += int(obj.nbytes)
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
    return total


def _compute_call_task(payload, task):
    name, args, kwargs, use_engine, catch = payload['calls'][int(task)]
    try:
        function = globals()[str(name)]
        if use_engine:
            value = function(_ENGINE, *args, **kwargs)
        else:
            value = function(*args, **kwargs)
        return (True, value) if catch else value
    except Exception as exc:
        if not catch:
            raise
        return (False, repr(exc))


def _compute_calls(mode, calls):
    """Calls are independent; merge only after every result, in input order.

    A call is (global function name, args, kwargs, prepend engine, catch errors).
    All calls and shared data are pickled as ONE object graph, preserving scalar
    identity within a DAG. The numerical functions do not know the scheduler.
    """
    calls = list(calls)
    workers = _compute_worker_limit(len(calls))
    if workers <= 1 or _COMPUTE_SCHEDULE_OVERRIDE == 'serial':
        payload = {'calls': calls}
        top_level = not _COMPUTE_IN_WORKER and not _AFFINE_IN_SUBPROCESS and not getattr(_COMPUTE_BLAS_LOCAL, 'depth', 0)
        started = _compute_time.perf_counter() if top_level else 0.0
        with _compute_blas_context():
            values = []
            for index in range(len(calls)):
                _compute_check_budget()
                values.append(_compute_call_task(payload, index))
        if top_level and len(calls) > 1:
            elapsed = _compute_time.perf_counter() - started
            signature = _compute_work_signature('calls', mode, payload, len(calls))
            _COMPUTE_SCHEDULE_HISTORY.setdefault(signature, {})['serial_per_task'] = max(elapsed / len(calls), 1e-9)
        return values
    return _compute_ordered_map('calls', str(mode), range(len(calls)),
                                {'calls': calls}, workers)


def _compute_ordered_map(kind, mode, tasks, payload, workers, session=None):
    """Measured-cost scheduling with serial retention for unprofitable work.

    Unknown workloads time a bounded, stratified sample of actual tasks once.
    Startup, IPC and small batches are charged to parallel execution. Subsequent
    batches use stage/shape-local throughput history; no duplicate model search,
    no changed candidate set, and no change to reduction or selection order.
    """
    global _COMPUTE_LAST_RAW_REPORT
    tasks = list(tasks)
    if not tasks:
        return []
    cap = _compute_worker_limit(len(tasks), workers)
    # Worker-local calls remain direct: never spawn nested process pools or
    # adapt their state-space mathematics based on worker completion order.
    if _COMPUTE_IN_WORKER or _AFFINE_IN_SUBPROCESS or getattr(_COMPUTE_SERIAL_BATCH_LOCAL, 'active', False):
        return [_compute_execute_local(kind, mode, payload, task) for task in tasks]
    signature = _compute_work_signature(kind, mode, payload, len(tasks))
    history = _COMPUTE_SCHEDULE_HISTORY.setdefault(signature, {})
    override = _COMPUTE_SCHEDULE_OVERRIDE
    requested = cap
    was_cold = _COMPUTE_POOL is None or _COMPUTE_POOL_SIZE < cap
    prefix = {}
    pilot_seconds = 0.0
    reason = 'requested_serial' if cap == 1 else 'measured_parallel_gain'
    started = _compute_time.perf_counter()
    baseline_per_task = history.get('serial_per_task')
    if override == 'serial':
        cap = 1
        reason = 'validation_serial'
    elif override != 'parallel' and cap > 1:
        if history.get('disabled') and history.get('parallel_workers', cap) >= cap and not (history.get('was_cold') and _COMPUTE_POOL is not None):
            cap = 1
            reason = 'serial_retained_measured_no_gain'
        else:
            if baseline_per_task is None:
                # The pilot is not a synthetic approximation or an old-code
                # run: it is part of this new-code batch, and never rerun.
                sample_positions = list(dict.fromkeys((0, (len(tasks) - 1) // 2, len(tasks) - 1)))
                with _compute_blas_context(), _compute_serial_batch_context():
                    t0 = _compute_time.perf_counter()
                    for position in sample_positions:
                        _compute_check_budget()
                        prefix[position] = _compute_execute_local(kind, mode, payload, tasks[position])
                        pilot_seconds = _compute_time.perf_counter() - t0
                        if pilot_seconds >= 0.05 or len(prefix) >= max(1, len(tasks) // 4):
                            break
                baseline_per_task = max(pilot_seconds / len(prefix), 1e-9)
                if len(tasks) == 1:
                    cap = 1
                else:
                    cap = min(cap, len(tasks) - 1)
            remaining = len(tasks) - len(prefix)
            serial_prediction = float(baseline_per_task) * remaining
            transport = 0.03 + _compute_payload_bytes(payload) / (250.0 * 1024**2)
            cold = _COMPUTE_POOL is None or _COMPUTE_POOL_SIZE < cap
            startup = max(0.5, _COMPUTE_STARTUP_SECONDS) if cold else 0.0
            # A measured task cost must amortize fixed overhead with headroom.
            expected_parallel = serial_prediction / max(1, cap) + transport + startup
            # Cheap DAG root scores were slower when spread across processes
            # in bounded serial/parallel stage tests. Their object transport and
            # duplicated cache warming need more headroom than dense arrays.
            # These are execution-cost guards, not search/model thresholds.
            task_cost_floor = {'dag_prefit_numeric': 0.001,
                               'depth_two_parent_ranking': 0.01}.get(str(mode), 0.0)
            if (cap <= 1 or float(baseline_per_task) < task_cost_floor
                    or serial_prediction < max(0.15, 4.0 * transport)
                    or serial_prediction < 1.35 * expected_parallel):
                cap = 1
                reason = 'serial_retained_startup_or_small_batch'
    else:
        reason = 'validation_parallel' if override == 'parallel' and cap > 1 else reason
    remaining_positions = [index for index in range(len(tasks)) if index not in prefix]
    rest = [tasks[index] for index in remaining_positions]
    if rest:
        estimated_cost = max(0.0001, float(baseline_per_task or 0.003))
        chunk_size = min(64, max(1, int(0.02 / estimated_cost)), max(1, len(rest) // max(1, 4 * cap))) if cap > 1 else 1
        if cap == 1:
            # A retained-serial stage should not pay nested scheduling/pilot
            # overhead once per child. No numerical work is skipped.
            with _compute_serial_batch_context():
                values = _compute_ordered_map_raw(kind, mode, rest, payload, cap, session=session, chunk_size=chunk_size)
        else:
            values = _compute_ordered_map_raw(kind, mode, rest, payload, cap, session=session, chunk_size=chunk_size)
        raw = dict(_COMPUTE_LAST_RAW_REPORT or {})
    else:
        values = []
        raw = {'kind': str(kind), 'mode': str(mode), 'backend': 'serial',
               'workers': 1, 'seconds': 0.0, 'worker_cpu_seconds': 0.0,
               'worker_pids': [os.getpid()], 'completed_tasks': 0, 'fallback': None}
    elapsed = _compute_time.perf_counter() - started
    raw.update({'task_count': len(tasks), 'completed_tasks': len(tasks),
                'requested_workers': requested, 'workers': cap,
                'scheduling_reason': reason, 'serial_pilot_tasks': len(prefix),
                'serial_pilot_seconds': pilot_seconds, 'serial_pilot_positions': tuple(prefix), 'seconds': elapsed,
                'parallel_gain_is_full_pipeline_claim': False})
    if cap == 1 and not raw.get('fallback'):
        history['serial_per_task'] = max(elapsed / len(tasks), 1e-9)
        if history.get('disabled'):
            raw['parallel_disabled_for_matching_workload'] = True
    elif cap > 1 and not raw.get('fallback'):
        # Feedback is local to this mode, task-count bucket and payload shape.
        # Use the whole observed batch including startup/transport, not just
        # worker CPU time. An estimate from a pilot is explicitly labelled.
        reference = None if baseline_per_task is None else baseline_per_task * len(tasks)
        raw['serial_reference_seconds'] = reference
        raw['serial_reference_kind'] = 'prior_serial_batch' if not prefix else 'bounded_stratified_task_extrapolation'
        if reference is not None:
            gain = reference / max(elapsed, 1e-12)
            raw['observed_speedup_against_reference'] = gain
            history['parallel_seconds'] = elapsed
            history['parallel_workers'] = cap
            history['was_cold'] = was_cold
            history['disabled'] = bool(gain <= 1.20)
            if history['disabled']:
                raw['next_matching_dispatch'] = 'serial'
    if prefix and baseline_per_task is not None and 'serial_per_task' not in history:
        history['serial_per_task'] = baseline_per_task
    if len(_COMPUTE_SCHEDULE_HISTORY) > 512:
        for key in list(_COMPUTE_SCHEDULE_HISTORY)[:64]:
            _COMPUTE_SCHEDULE_HISTORY.pop(key, None)
    _COMPUTE_DISPATCH_STATS.append(raw)
    if len(_COMPUTE_DISPATCH_STATS) > 256:
        del _COMPUTE_DISPATCH_STATS[:-256]
    _compute_emit('compute_schedule_decision', **raw)
    combined = [None] * len(tasks)
    for position, value in prefix.items():
        combined[position] = value
    for position, value in zip(remaining_positions, values):
        combined[position] = value
    return combined


def compute_optimization_report():
    """Runtime-only diagnostics; not used by model selection."""
    return {'version': _COMPUTE_OPTIMIZATION_VERSION,
            'dispatches': list(_COMPUTE_DISPATCH_STATS),
            'weak_basis_cache': _COMPUTE_WEAK_BASIS_CACHE.report(),
            'lstsq_cache': _COMPUTE_LSTSQ_CACHE.report(),
            'display_cache': _COMPUTE_DISPLAY_CACHE.report()}


_compute_atexit.register(_compute_shutdown_pool)


def _compute_prefit_numeric(term, residual_data, with_conditioning):
    X0, R = residual_data
    stats = _safe_term_stats(term, X0)
    if stats is None:
        return None
    y, _, _, ys = stats
    fit = float(np.max(np.abs(ys.reshape(1, -1) @ R)) / max(1, len(y)))
    comp = operator_complexity(term)
    cond = 0.0
    if with_conditioning:
        try:
            cond = float(np.log1p(min(np.linalg.cond(np.column_stack([np.ones_like(y), ys])), 1000000000000.0)))
        except Exception:
            cond = 30.0
    return (fit, comp, cond)


def _compute_complete_residual_score(terms, residual_data):
    X0, residual = residual_data
    columns = []
    for term in dedupe(terms):
        stats = _safe_term_stats(term, X0)
        if stats is not None:
            columns.append(np.asarray(stats[3], float).reshape(-1))
    if not columns:
        return 0.0
    try:
        design = np.column_stack(columns)
        coefficients = np.linalg.lstsq(design, residual, rcond=None)[0]
        remainder = residual - design @ coefficients
        denominator = float(np.sum(np.asarray(residual, float) ** 2)) + np.finfo(float).tiny
        return max(0.0, 1.0 - float(np.sum(remainder * remainder)) / denominator)
    except Exception:
        return 0.0


def _compute_depth_two_numeric(descendants, residual_data):
    rows = prefit_term_rows(descendants, residual_data)
    rows = sorted(rows, key=lambda row: (-(row[0] / (1.0 + 0.06 * row[1] + 0.01 * row[2])), row[1], row[2], row[3].name))
    if not rows:
        return None
    selected = [row[3] for row in rows[:8]]
    lookup = {term_structural_key(term): index for index, term in enumerate(descendants)}
    indices = [lookup[term_structural_key(term)] for term in selected]
    return (_compute_complete_residual_score(selected, residual_data), indices)


def _compute_weak_rows(trajectory, terms, dt, d, maximum_lag, cache_term_values=False):
    values = np.asarray(trajectory, float)
    if values.ndim != 2 or values.shape[1] != int(d):
        return ([], [], [], [])
    maximum_even_lag = min(2 * ((values.shape[0] - 1) // 2), 2 * (int(maximum_lag) // 2))
    if maximum_even_lag < 2:
        return ([], [], [], [])
    basis = _compute_weak_basis(values, terms, cache_term_values=bool(cache_term_values))
    design_rows, target_rows, lags, state_rows = [], [], [], []
    for lag in range(2, maximum_even_lag + 1, 2):
        integrals, targets = _candidate_weak_integral_simpson_rows(values, basis, float(dt), int(lag))
        if integrals.shape[0]:
            design_rows.append(integrals)
            target_rows.append(targets)
            lags.append(int(lag))
            state_rows.append(values)
    return (design_rows, target_rows, lags, state_rows)


def _compute_weak_scoring_rows(trajectory, terms, coefficients, dt, d, maximum_lag, cache_term_values=False):
    values = np.asarray(trajectory, float)
    if values.ndim != 2 or values.shape[1] != int(d):
        return ([], None, [])
    residual_rows, lags = [], []
    maximum_even_lag = min(2 * ((values.shape[0] - 1) // 2), 2 * (int(maximum_lag) // 2))
    if maximum_even_lag < 2:
        return ([], values, [])
    basis = _compute_weak_basis(values, terms, cache_term_values=bool(cache_term_values))
    for lag in range(2, maximum_even_lag + 1, 2):
        integrals, targets = _candidate_weak_integral_simpson_rows(values, basis, float(dt), int(lag))
        if not integrals.shape[0]:
            continue
        predictions = np.asarray(integrals, float) @ coefficients
        finite = np.all(np.isfinite(predictions), axis=1) & np.all(np.isfinite(targets), axis=1)
        if np.any(finite):
            residual_rows.append(predictions[finite] - targets[finite])
            lags.append(int(lag))
    return (residual_rows, values, lags)


def _compute_weak_support_solve(design, targets, support, output_indices):
    active_rows = np.asarray(support, dtype=int)
    output_design = design[:, active_rows]
    if len(output_indices) == 1:
        response = targets[:, int(output_indices[0])]
    else:
        response = targets[:, np.asarray(output_indices, dtype=int)]
    solution, _, rank, _ = _compute_exact_lstsq(output_design, response, rcond=None)
    solution = np.asarray(solution, float).reshape(len(active_rows), len(output_indices))
    return (solution, int(rank))


def _compute_shared_evidence_item(trajectory, union_terms, dt, d, maximum_lag):
    values = np.asarray(trajectory, float)
    if values.ndim != 2 or values.shape[1] != int(d):
        raise ValueError('invalid weak-integral evidence trajectory')
    maximum_even_lag = min(2 * ((values.shape[0] - 1) // 2), 2 * (int(maximum_lag) // 2))
    if maximum_even_lag < 2:
        raise ValueError('weak-integral evidence block is too short')
    basis = feature_uncached(values, union_terms)
    design_rows, target_rows, used_lags = [], [], []
    for lag in range(2, maximum_even_lag + 1, 2):
        weights = np.ones(int(lag) + 1, float)
        weights[1:-1:2] = 4.0
        weights[2:-1:2] = 2.0
        windows = np.lib.stride_tricks.sliding_window_view(basis, int(lag) + 1, axis=0)
        integrals = float(dt) / 3.0 * np.einsum('nfl,l->nf', windows, weights, optimize=True)
        targets = values[int(lag):] - values[:-int(lag)]
        if integrals.shape[0]:
            design_rows.append(np.asarray(integrals, float))
            target_rows.append(np.asarray(targets, float))
            used_lags.append(int(lag))
    if not design_rows:
        raise ValueError('no shared weak-integral evidence rows')
    return {'design': np.concatenate(design_rows, axis=0), 'targets': np.concatenate(target_rows, axis=0), 'states': values, 'used_lags': tuple(used_lags)}


def _compute_candidate_variants_one(seed, Xtr, Xva, dt, d, sparse_only):
    sparse = sparse_export_mdl_variants(seed, Xtr, d)
    family = sparse if sparse_only else [seed] + sparse + scale_support_candidate_variants(seed, Xtr, Xva, dt, d)
    return [candidate for candidate in family if candidate is not None]


def _compute_final_candidate_metrics(c, Xva, dt, d):
    losses = candidate_rhs_window_losses(c, Xva, dt, d)
    if not losses.size or not np.all(np.isfinite(losses)):
        return None
    cc = dict(c)
    cc['snapshot_quadrature_mse'] = float(np.mean(losses))
    cc['rhs_worst_window_mse'] = float(np.max(losses))
    return (losses, candidate_structural_cost(cc, Xva))


def _compute_public_flow_row(source, Xva, d, source_index):
    terms, coefficients, mask, key = _public_flow_structure(source, Xva, int(d))
    public = {'terms': list(terms), 'C': coefficients}
    row = {'source': source, 'terms': list(terms), 'coefficients': np.asarray(coefficients, float).copy(), 'mask': np.asarray(mask, bool).copy(), 'key': key, 'parameter_count': int(np.count_nonzero(mask)), 'complexity': float(candidate_structural_cost(public)), 'source_index': int(source_index)}
    ordering = (float(source.get('one_step_mse', float('inf'))), float(source.get('semigroup_mse', source.get('rollout', float('inf')))), float(row['complexity']), int(source_index))
    row['ordering'] = ordering
    return row


def _compute_parameterized_projection(root, Xtr, Xva, dt, d, observed):
    try:
        required_key = term_structural_key(root)
        row = candidate(Xtr, Xva, float(dt), int(d), [root], 'operator_generic_parameterized_binary_dag')
        if row is None or candidate_has_observed_domain_pole(row, observed):
            return (None, None)
        row['declares_internal_scalar_leaf_model'] = True
        active_keys = {term_structural_key(term) for (_, term, _) in active_terms_and_support(row['terms'], row['C'])}
        if required_key not in active_keys:
            return (None, None)
        return (row, None)
    except Exception as exc:
        return (None, {'root': str(root.name), 'error': repr(exc)})


_COMPUTE_THREAD_HISTORY = {}
_COMPUTE_THREAD_LOCAL = threading.local()


def _compute_thread_map(mode, function, tasks, workers):
    """Retain numerical task boundaries; choose threads only for measured work.

    This is for existing thread-safe, read-only numeric closures, never for a
    shared affine dispatcher state or a candidate-selection loop.
    """
    tasks = list(tasks)
    if not tasks:
        return []
    cap = _compute_worker_limit(len(tasks), workers)
    if getattr(_COMPUTE_THREAD_LOCAL, 'active', False):
        cap = 1
    override = _COMPUTE_SCHEDULE_OVERRIDE
    if override == 'serial':
        cap = 1
    closure = {name: cell.cell_contents for name, cell in zip(getattr(function.__code__, 'co_freevars', ()), getattr(function, '__closure__', ()) or ())}
    key = _compute_work_signature('numeric_threads', mode, {'tasks': tasks, 'closure': closure}, len(tasks))
    history = _COMPUTE_THREAD_HISTORY.setdefault(key, {})
    prefix = []
    started = _compute_time.perf_counter()
    baseline = history.get('serial_per_task')
    reason = 'serial'
    if cap > 1 and override != 'parallel':
        if history.get('disabled'):
            cap = 1
            reason = 'serial_retained_measured_no_gain'
        else:
            if baseline is None:
                t0 = _compute_time.perf_counter()
                prefix = [function(tasks[0])]
                baseline = _compute_time.perf_counter() - t0
            remaining = len(tasks) - len(prefix)
            serial_prediction = float(baseline) * remaining
            if remaining < 2 or serial_prediction < 0.004 + 1.2 * serial_prediction / cap:
                cap = 1
                reason = 'serial_retained_small_numeric_batch'
    error_policy = np.geterr()
    def timed(task):
        previous = getattr(_COMPUTE_THREAD_LOCAL, 'active', False)
        _COMPUTE_THREAD_LOCAL.active = True
        try:
            with np.errstate(**error_policy):
                return function(task)
        finally:
            _COMPUTE_THREAD_LOCAL.active = previous
    if cap > 1:
        pool = _flow_internal_thread_pool(cap)
        values = list(pool.map(timed, tasks[len(prefix):]))
        reason = 'numeric_threads'
    else:
        values = [function(task) for task in tasks[len(prefix):]]
    elapsed = _compute_time.perf_counter() - started
    if cap == 1:
        history['serial_per_task'] = max(elapsed / len(tasks), 1e-12)
    elif baseline is not None:
        history['disabled'] = bool(elapsed >= 0.95 * baseline * len(tasks))
    if len(_COMPUTE_THREAD_HISTORY) > 256:
        for old in list(_COMPUTE_THREAD_HISTORY)[:32]:
            _COMPUTE_THREAD_HISTORY.pop(old, None)
    return prefix + values


def _compute_cached_parameter_batch(mode, cache, vectors, function_name, shared_args):
    # Every point is already prescribed by the original grid/start list. This
    # only evaluates those independent points early; optimizer steps stay serial.
    pending = {}
    for values in vectors:
        values = np.asarray(values, float).reshape(-1)
        key = values.tobytes()
        if key not in cache:
            pending.setdefault(key, values)
    results = _compute_calls(mode, [
        (function_name, (values,) + tuple(shared_args), {}, False, False)
        for values in pending.values()])
    for key, value in zip(pending, results):
        cache[key] = value


def _compute_affine_argument_objective(parameters, start, terms, coefficients, mask,
                                        fitting, scoring, dt, d, maximum_lag, arguments):
    parameters = np.asarray(parameters, float).reshape(-1)
    if parameters.shape != start.shape or not np.all(np.isfinite(parameters)) or np.max(np.abs(parameters)) > 16.0:
        return (1e+100, None, None)
    try:
        trial_terms = _replace_affine_arguments_in_terms(terms, arguments, parameters)
        score = _candidate_weak_integral_validation_bic(trial_terms, coefficients, mask, fitting, scoring, float(dt), int(d), maximum_lag=int(maximum_lag))
        penalized_bic = float(score['bic']) + float(start.size * math.log(max(2, int(score['observation_count']))))
        return (float(penalized_bic), trial_terms, score)
    except Exception:
        return (1e+100, None, None)


def _compute_scalar_leaf_objective(parameters, start, terms, parameterization,
                                  coefficients, mask, inner_fitting, inner_scoring,
                                  dt, d, maximum_lag, rotating_folds, cache_term_values):
    parameters = np.asarray(parameters, float).reshape(-1)
    if parameters.shape != start.shape or not np.all(np.isfinite(parameters)) or np.max(np.abs(parameters)) > 16.0:
        return (1e+100, None, None)
    try:
        trial_terms = _operator_generic_replace_scalar_leaves(terms, parameterization, parameters)
        if rotating_folds:
            score = _candidate_weak_integral_rotating_crossfit_bic(trial_terms, coefficients, mask, rotating_folds, float(dt), int(d), maximum_lag=int(maximum_lag), extra_parameter_count=int(start.size), cache_term_values=bool(cache_term_values))
            penalized = float(score['bic'])
        else:
            score = _candidate_weak_integral_validation_bic(trial_terms, coefficients, mask, inner_fitting, inner_scoring, float(dt), int(d), maximum_lag=int(maximum_lag), cache_term_values=bool(cache_term_values))
            penalized = float(score['bic']) + float(start.size * math.log(max(2, int(score['observation_count']))))
        return (float(penalized), trial_terms, score)
    except Exception:
        return (1e+100, None, None)


def _compute_prefront_scalar_topology(row, fitting_states, fitting, scoring, rotating_folds, dt, d, block_steps):
    try:
        parameterization = _operator_generic_scalar_leaf_parameterization(row['terms'], row['coefficients'], row['mask'], fitting_states)
        if parameterization is None or int(parameterization['projected_sensitivity_rank']) <= 0:
            return None
        internal_count = int(parameterization['projected_sensitivity_rank'])
        start_crossfit = _candidate_weak_integral_rotating_crossfit_bic(row['terms'], row['coefficients'], row['mask'], rotating_folds, float(dt), int(d), maximum_lag=int(block_steps), extra_parameter_count=int(internal_count))
        (refined_terms, _, weak_score, refinement) = _weak_integral_refine_operator_generic_scalar_leaves(row['terms'], row['coefficients'], row['mask'], fitting, scoring, float(dt), int(d), int(block_steps))
        crossfit_score = _candidate_weak_integral_rotating_crossfit_bic(refined_terms, weak_score['coefficients'], row['mask'], rotating_folds, float(dt), int(d), maximum_lag=int(block_steps), extra_parameter_count=int(refinement['internal_parameter_count']))
        if int(internal_count) == 1 and float(crossfit_score['bic']) >= float(start_crossfit['bic']):
            try:
                (retry_terms, _, retry_weak_score, retry_refinement) = _weak_integral_refine_operator_generic_scalar_leaves(row['terms'], row['coefficients'], row['mask'], fitting, scoring, float(dt), int(d), int(block_steps), rotating_folds=rotating_folds)
                retry_crossfit = _candidate_weak_integral_rotating_crossfit_bic(retry_terms, retry_weak_score['coefficients'], row['mask'], rotating_folds, float(dt), int(d), maximum_lag=int(block_steps), extra_parameter_count=int(retry_refinement['internal_parameter_count']))
                if float(retry_crossfit['bic']) < float(crossfit_score['bic']):
                    refined_terms = retry_terms
                    weak_score = retry_weak_score
                    refinement = retry_refinement
                    crossfit_score = retry_crossfit
            except Exception:
                pass
        refined_key = tuple(((term_structural_key(term), tuple((int(value) for value in row['mask'][index]))) for (index, term) in enumerate(refined_terms)))
        source = dict(row['source'])
        source['tag'] = str(source.get('tag', 'candidate')) + '_prefront_dag_scalar'
        internal_count = int(refinement['internal_parameter_count'])
        refined_row = dict(row)
        refined_row.update({'source': source, 'terms': list(refined_terms), 'coefficients': np.asarray(crossfit_score['coefficients'], float).copy(), 'key': refined_key, 'fixed_topology_parameter_count': int(internal_count), 'parameter_count': int(np.count_nonzero(row['mask']) + internal_count), 'complexity': float(candidate_structural_cost({'terms': list(refined_terms), 'C': np.asarray(crossfit_score['coefficients'], float)}))})
        return (float(crossfit_score['bic']), float(crossfit_score['mse']), refined_row, crossfit_score)
    except Exception:
        return None


_COMPUTE_WORKFLOW_STARTED = None
_COMPUTE_WORKFLOW_WORKERS = None
_COMPUTE_BUDGET_WATCHDOG = None


def _compute_budget_started():
    starts = [value for value in (_COMPUTE_RUN_STARTED, _COMPUTE_WORKFLOW_STARTED) if value is not None]
    return min(starts) if starts else None


def _compute_start_budget_watchdog():
    """A native numeric call cannot prevent the single-file hard deadline.

    Only this module's process-pool children are killed. The watchdog never
    exports a partial candidate set or a partly searched model as a result.
    """
    global _COMPUTE_BUDGET_WATCHDOG
    if _COMPUTE_IN_WORKER:
        return
    if _COMPUTE_BUDGET_WATCHDOG is not None and _COMPUTE_BUDGET_WATCHDOG.is_alive():
        return
    def watch():
        while True:
            _compute_time.sleep(0.25)
            start = _compute_budget_started()
            if start is None or _compute_time.perf_counter() - start < _COMPUTE_RUN_LIMIT_SECONDS:
                continue
            executor = _COMPUTE_POOL
            processes = tuple((getattr(executor, '_processes', None) or {}).values()) if executor is not None else ()
            for process in processes:
                try:
                    process.kill()
                except (OSError, ValueError, AttributeError):
                    pass
            try:
                os.write(2, b'Koopman: hard runtime budget exceeded; stopping without a partial model.\n')
            finally:
                os._exit(124)
    _COMPUTE_BUDGET_WATCHDOG = threading.Thread(target=watch, name='koopman-hard-runtime-budget', daemon=True)
    _COMPUTE_BUDGET_WATCHDOG.start()


def _single_blas_thread(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with _compute_blas_context():
            return function(*args, **kwargs)
    return wrapped

def _flow_internal_parallel_ranges(block_count, dimension, tangent_width):
    configured = _KOOPMAN_PARALLEL_WORKERS
    workers = int(_KOOPMAN_PARALLEL_MAX_WORKERS if configured is None else configured)
    if _AFFINE_IN_SUBPROCESS:
        workers = min(int(workers), int(_FLOW_SUBPROCESS_THREAD_WORKERS))
    work_units = int(block_count) * int(dimension) * max(int(dimension), int(tangent_width), 1)
    if workers <= 1 or int(block_count) < 2 or work_units < _FLOW_INTERNAL_PARALLEL_MIN_WORK_UNITS:
        return ((0, int(block_count)),)
    workers = min(int(workers), int(block_count), _compute_cpu_capacity())
    edges = np.linspace(0, int(block_count), workers + 1, dtype=int)
    return tuple((int(edges[index]), int(edges[index + 1])) for index in range(workers) if int(edges[index]) < int(edges[index + 1]))

def _flow_internal_thread_pool(workers):
    global _FLOW_INTERNAL_THREAD_POOL
    from concurrent.futures import ThreadPoolExecutor
    workers = max(1, int(workers))
    if _FLOW_INTERNAL_THREAD_POOL is None or int(_FLOW_INTERNAL_THREAD_POOL._max_workers) < workers:
        if _FLOW_INTERNAL_THREAD_POOL is not None:
            _FLOW_INTERNAL_THREAD_POOL.shutdown(wait=True)
        _FLOW_INTERNAL_THREAD_POOL = ThreadPoolExecutor(max_workers=workers)
    return _FLOW_INTERNAL_THREAD_POOL

def _shutdown_flow_internal_thread_pool():
    global _FLOW_INTERNAL_THREAD_POOL
    if _FLOW_INTERNAL_THREAD_POOL is not None:
        _FLOW_INTERNAL_THREAD_POOL.shutdown(wait=True)
        _FLOW_INTERNAL_THREAD_POOL = None

def _contiguous_csr_row_views(matrix, workers):
    matrix = matrix.tocsr(copy=False)
    edges = np.linspace(0, int(matrix.shape[0]), int(workers) + 1, dtype=int)
    views = []
    for (start, stop) in zip(edges[:-1], edges[1:]):
        first = int(matrix.indptr[int(start)])
        last = int(matrix.indptr[int(stop)])
        views.append(csr_matrix((matrix.data[first:last], matrix.indices[first:last], matrix.indptr[int(start):int(stop) + 1] - first), shape=(int(stop - start), int(matrix.shape[1])), copy=False))
    return tuple(views)

_COMPUTE_CSR_POLICY = {}

class _ParallelCSRLinearOperator(LinearOperator):
    def __init__(self, matrix, workers):
        self.matrix = matrix.tocsr(copy=False)
        self.executor = _flow_internal_thread_pool(workers)
        self.forward_parts = _contiguous_csr_row_views(self.matrix, workers)
        self.reverse = self.matrix.transpose()
        super().__init__(dtype=self.matrix.dtype, shape=self.matrix.shape)

    def _matvec(self, vector):
        futures = [self.executor.submit(part.dot, vector) for part in self.forward_parts]
        return np.concatenate([future.result() for future in futures])

    def _rmatvec(self, vector):
        return self.reverse.dot(vector)

    def _matmat(self, matrix):
        futures = [self.executor.submit(part.dot, matrix) for part in self.forward_parts]
        return np.concatenate([future.result() for future in futures], axis=0)

def _parallel_flow_sparse_operator(matrix, stability_bounded):
    configured = _KOOPMAN_PARALLEL_WORKERS
    workers = int(_KOOPMAN_PARALLEL_MAX_WORKERS if configured is None else configured)
    if _AFFINE_IN_SUBPROCESS:
        workers = min(int(workers), int(_FLOW_SUBPROCESS_THREAD_WORKERS))
    if isinstance(matrix, LinearOperator):
        return matrix
    if (not stability_bounded) or workers <= 1 or int(matrix.nnz) < _FLOW_PARALLEL_SPARSE_MIN_NONZEROS:
        return matrix
    workers = min(workers, int(matrix.shape[0]), int(matrix.shape[1]), _compute_cpu_capacity())
    if workers <= 1 or _COMPUTE_SCHEDULE_OVERRIDE == 'serial':
        return matrix
    key = (tuple(matrix.shape), int(matrix.nnz).bit_length(), int(workers), matrix.dtype.str)
    retained = _COMPUTE_CSR_POLICY.get(key)
    if retained is False:
        return matrix
    if retained is True:
        return _ParallelCSRLinearOperator(matrix, workers)
    probe = np.ones(int(matrix.shape[1]), dtype=matrix.dtype)
    t0 = _compute_time.perf_counter()
    expected = matrix.dot(probe)
    serial_seconds = _compute_time.perf_counter() - t0
    t0 = _compute_time.perf_counter()
    try:
        operator = _ParallelCSRLinearOperator(matrix, workers)
        actual = operator.matvec(probe)
    except Exception:
        _COMPUTE_CSR_POLICY[key] = False
        return matrix
    parallel_seconds = _compute_time.perf_counter() - t0
    equal = expected.shape == actual.shape and expected.tobytes() == actual.tobytes()
    keep = bool(equal and parallel_seconds < 0.85 * serial_seconds)
    _COMPUTE_CSR_POLICY[key] = keep
    _compute_emit('csr_parallel_calibration', shape=list(matrix.shape), nnz=int(matrix.nnz),
                  workers=workers, serial_seconds=serial_seconds,
                  parallel_seconds=parallel_seconds, bit_equal=equal, retained=keep)
    if len(_COMPUTE_CSR_POLICY) > 128:
        _COMPUTE_CSR_POLICY.pop(next(iter(_COMPUTE_CSR_POLICY)))
    return operator if keep else matrix

@dataclass(frozen=True)
class Term:
    name: str
    op: str
    children: Tuple[Any, ...]
    complexity: int
    support: Tuple[int, ...]
    role: str = 'rhs'
    structural_key: bytes = field(default=b'', init=False, repr=False, compare=False, hash=False)

    def __post_init__(self):
        digest = hashlib.blake2b(digest_size=20, person=b'koopman-term-v1')
        digest.update(str(self.op).encode('utf-8'))
        digest.update(b'\x00')
        for child in self.children:
            if isinstance(child, Term):
                digest.update(b'T')
                digest.update(child.structural_key)
            elif isinstance(child, (float, np.floating)):
                digest.update(b'F')
                digest.update(np.float64(child).tobytes())
            elif isinstance(child, (int, np.integer)):
                digest.update(b'I')
                digest.update(np.int64(child).tobytes())
            else:
                digest.update(b'R')
                digest.update(type(child).__name__.encode('utf-8'))
                digest.update(b'\x00')
                digest.update(repr(child).encode('utf-8'))
        digest.update(b'S')
        digest.update(np.asarray(self.support, dtype=np.int64).tobytes())
        object.__setattr__(self, 'structural_key', digest.digest())

    def eval(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if self.op == 'const':
            return np.ones(n)
        if self.op == 'c':
            return np.ones(n) * float(self.children[0])
        if self.op == 'x':
            return X[:, int(self.children[0])]
        if self.op == 'add':
            with np.errstate(over='ignore', invalid='ignore'):
                return self.children[0].eval(X) + self.children[1].eval(X)
        if self.op == 'mul':
            with np.errstate(over='ignore', invalid='ignore'):
                return self.children[0].eval(X) * self.children[1].eval(X)
        if self.op == 'div':
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                den = self.children[1].eval(X)
                den = np.where(np.abs(den) < 0.0001, np.sign(den + 1e-30) * 0.0001, den)
                return self.children[0].eval(X) / den
        z = self.children[0].eval(X)
        zc = np.clip(z, -60.0, 60.0)
        if self.op == 'sin':
            return np.sin(zc)
        if self.op == 'cos':
            return np.cos(zc)
        if self.op == 'tanh':
            return np.tanh(zc)
        if self.op == 'abs':
            return np.sqrt(z * z + EPS)
        if self.op == 'exp':
            return np.exp(np.clip(z, -25.0, 25.0))
        if self.op == 'logabs':
            return np.log(np.sqrt(z * z + EPS) + 0.0001)
        if self.op == 'sqrtabs':
            return np.sqrt(np.sqrt(z * z + EPS) + EPS)
        raise ValueError(self.op)

def const_one(role='base') -> Term:
    return Term('1', 'const', tuple(), 1, tuple(), role)

def cval(v: float, role='rhs') -> Term:
    return Term(f'{float(v):.6g}', 'c', (float(v),), 1, tuple(), role)

def state(i: int, role='base') -> Term:
    return Term(f'x{i + 1}', 'x', (int(i),), 1, (int(i),), role)

def term_structural_key(t: Term):
    return t.structural_key

def same_term(a: Term, b: Term) -> bool:
    return term_structural_key(a) == term_structural_key(b)

def term_key_set(terms: Sequence[Term]) -> set:
    return {term_structural_key(term) for term in terms}

def mul(a: Term, b: Term, role='rhs') -> Term:
    if term_structural_key(a) > term_structural_key(b) and a.op != 'c' and (b.op != 'c'):
        (a, b) = (b, a)
    key = ('mul', id(a), id(b), str(role))
    cached = _NODE_CONSTRUCTOR_CACHE.get(key)
    if cached is not None:
        return cached
    value = Term(f'({a.name}*{b.name})', 'mul', (a, b), max(a.complexity, b.complexity) + 1, tuple(sorted(set(a.support) | set(b.support))), role)
    _structure_cache_put(_NODE_CONSTRUCTOR_CACHE, key, value)
    return value

def add(a: Term, b: Term, role='rhs') -> Term:
    if term_structural_key(a) > term_structural_key(b):
        (a, b) = (b, a)
    key = ('add', id(a), id(b), str(role))
    cached = _NODE_CONSTRUCTOR_CACHE.get(key)
    if cached is not None:
        return cached
    value = Term(f'({a.name}+{b.name})', 'add', (a, b), max(a.complexity, b.complexity) + 1, tuple(sorted(set(a.support) | set(b.support))), role)
    _structure_cache_put(_NODE_CONSTRUCTOR_CACHE, key, value)
    return value

def div(a: Term, b: Term, role='rhs') -> Term:
    key = ('div', id(a), id(b), str(role))
    cached = _NODE_CONSTRUCTOR_CACHE.get(key)
    if cached is not None:
        return cached
    value = Term(f'({a.name}/{b.name})', 'div', (a, b), max(a.complexity, b.complexity) + 1, tuple(sorted(set(a.support) | set(b.support))), role)
    _structure_cache_put(_NODE_CONSTRUCTOR_CACHE, key, value)
    return value

def unary(op: str, q: Term, role='rhs') -> Term:
    if op == 'id':
        return q
    if op == 'square':
        return mul(q, q, role)
    if op == 'cube':
        return mul(mul(q, q, role), q, role)
    key = ('unary', str(op), id(q), str(role))
    cached = _NODE_CONSTRUCTOR_CACHE.get(key)
    if cached is not None:
        return cached
    value = Term(f'{op}({q.name})', op, (q,), q.complexity + 1, q.support, role)
    _structure_cache_put(_NODE_CONSTRUCTOR_CACHE, key, value)
    return value

def affine_term(xs: Sequence[Term], weights: np.ndarray, intercept: float=0.0) -> Term:
    weights = np.asarray(weights, float).reshape(-1)
    out = cval(float(intercept)) if float(intercept) != 0.0 else None
    for (weight, coordinate) in zip(weights, xs):
        if float(weight) == 0.0:
            continue
        atom = mul(cval(float(weight)), coordinate)
        out = atom if out is None else add(out, atom)
    return out if out is not None else cval(0.0)

def affine_form(t: Term):
    if not isinstance(t, Term):
        return None
    if t.op == 'const':
        return ({}, 1.0)
    if t.op == 'c':
        return ({}, float(t.children[0]))
    if t.op == 'x':
        return ({int(t.children[0]): 1.0}, 0.0)
    if t.op == 'add':
        left = affine_form(t.children[0])
        right = affine_form(t.children[1])
        if left is None or right is None:
            return None
        weights = dict(left[0])
        for (index, value) in right[0].items():
            weights[index] = weights.get(index, 0.0) + float(value)
        weights = {index: value for (index, value) in weights.items() if value != 0.0}
        return (weights, float(left[1]) + float(right[1]))
    if t.op == 'mul':
        (left, right) = t.children
        if isinstance(left, Term) and left.op in ('c', 'const'):
            factor = 1.0 if left.op == 'const' else float(left.children[0])
            parsed = affine_form(right)
        elif isinstance(right, Term) and right.op in ('c', 'const'):
            factor = 1.0 if right.op == 'const' else float(right.children[0])
            parsed = affine_form(left)
        else:
            return None
        if parsed is None:
            return None
        return ({index: factor * value for (index, value) in parsed[0].items() if factor * value != 0.0}, factor * float(parsed[1]))
    return None

def pure_affine_unary_info(t: Term):
    if not isinstance(t, Term) or t.op not in COMPACT_EQUIV_OPS:
        return None
    parsed = affine_form(t.children[0])
    if parsed is None or not parsed[0]:
        return None
    return (str(t.op), parsed[0], float(parsed[1]))

def affine_unary_descendants(t: Term) -> List[Term]:
    if pure_affine_unary_info(t) is not None:
        return [t]
    found = []
    for child in getattr(t, 'children', ()):
        if isinstance(child, Term):
            found.extend(affine_unary_descendants(child))
    return dedupe(found)

def primitive_affine_variants(op: str, q: Term) -> List[Term]:
    symmetry = PRIMITIVE_SIGN_SYMMETRY.get(str(op))
    if symmetry not in ('even', 'odd', 'none'):
        raise ValueError(f'missing sign symmetry for primitive {op!r}')
    if symmetry in ('even', 'odd'):
        return [q]
    return dedupe([q, mul(cval(-1.0), q)])

def dedupe(ts: Sequence[Term]) -> List[Term]:
    out = []
    seen = set()
    for t in ts:
        key = term_structural_key(t)
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out

def dependency_closure(t: Term) -> Tuple[Term, ...]:
    key = term_structural_key(t)
    cached = _DEPENDENCY_CLOSURE_NAME_CACHE.get(key)
    if cached is not None:
        return cached
    out = []

    visited_ids = set()

    def rec(u):
        if not isinstance(u, Term) or id(u) in visited_ids:
            return
        visited_ids.add(id(u))
        for c in u.children:
            rec(c)
        if u.op not in ('const', 'c'):
            out.append(u)
    rec(t)
    out_tuple = tuple(dedupe(out))
    _structure_cache_put(_DEPENDENCY_CLOSURE_NAME_CACHE, key, out_tuple)
    return out_tuple

def _closure_expand_cached(ts: Tuple[Term, ...], max_items: int) -> Tuple[Term, ...]:
    key = (tuple((term_structural_key(t) for t in ts)), int(max_items))
    cached = _CLOSURE_EXPAND_NAME_CACHE.get(key)
    if cached is not None:
        return cached
    out = []
    for t in ts:
        dep = list(dependency_closure(t))
        dep = sorted(dep, key=lambda u: (operator_complexity(u), u.name))[:max_items]
        out.extend(dep)
        out.append(t)
    out_tuple = tuple(dedupe(out))
    _structure_cache_put(_CLOSURE_EXPAND_NAME_CACHE, key, out_tuple)
    return out_tuple

def closure_expand(ts: Sequence[Term], max_items: int=8) -> List[Term]:
    return list(_closure_expand_cached(tuple(ts), int(max_items)))

def internal_subexpression_map(t: Term) -> Dict[Any, Term]:
    key = term_structural_key(t)
    cached = _INTERNAL_SUBEXPRESSION_NAME_CACHE.get(key)
    if cached is not None:
        return cached
    out = {}

    visited_ids = set()

    def rec(u):
        if not isinstance(u, Term) or id(u) in visited_ids:
            return
        visited_ids.add(id(u))
        for c in u.children:
            rec(c)
        if u.op not in ('const', 'c', 'x'):
            out.setdefault(term_structural_key(u), u)
    rec(t)
    _structure_cache_put(_INTERNAL_SUBEXPRESSION_NAME_CACHE, key, out)
    return out

def dag_reuse_weight(a: Term, b: Term) -> float:
    key = tuple(sorted((term_structural_key(a), term_structural_key(b)), key=repr))
    cached = _DAG_REUSE_WEIGHT_NAME_CACHE.get(key)
    if cached is not None:
        return float(cached)
    da = internal_subexpression_map(a)
    db = internal_subexpression_map(b)
    shared_keys = sorted(set(da).intersection(db))
    weight = math.fsum((1.0 + 0.06 * min(float(da[name].complexity), float(db[name].complexity)) for name in shared_keys))
    _structure_cache_put(_DAG_REUSE_WEIGHT_NAME_CACHE, key, float(weight))
    return float(weight)

def flatten_pairs(X):
    try:
        arr = np.asarray(X)
        key = state_cloud_cache_key(arr)
        cached = _FLATTEN_CACHE.get(key)
        if cached is not None:
            return cached
        pair = (arr[:, :-1].reshape(-1, arr.shape[-1]), arr[:, 1:].reshape(-1, arr.shape[-1]))
        _cache_put(_FLATTEN_CACHE, key, pair)
        return pair
    except Exception:
        return (X[:, :-1].reshape(-1, X.shape[-1]), X[:, 1:].reshape(-1, X.shape[-1]))

def _term_values_cached_with_state_key(t: Term, X: np.ndarray, state_key) -> np.ndarray:
    key = (state_key, term_structural_key(t))
    y = _TERM_VALUE_CACHE.get(key)
    if y is not None:
        return y
    try:
        n = X.shape[0]
        if t.op == 'const':
            y = np.ones(n)
        elif t.op == 'c':
            y = np.ones(n) * float(t.children[0])
        elif t.op == 'x':
            y = X[:, int(t.children[0])]
        elif t.op == 'add':
            with np.errstate(over='ignore', invalid='ignore'):
                y = _term_values_cached_with_state_key(t.children[0], X, state_key) + _term_values_cached_with_state_key(t.children[1], X, state_key)
        elif t.op == 'mul':
            with np.errstate(over='ignore', invalid='ignore'):
                y = _term_values_cached_with_state_key(t.children[0], X, state_key) * _term_values_cached_with_state_key(t.children[1], X, state_key)
        elif t.op == 'div':
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                den = _term_values_cached_with_state_key(t.children[1], X, state_key)
                den = np.where(np.abs(den) < 0.0001, np.sign(den + 1e-30) * 0.0001, den)
                y = _term_values_cached_with_state_key(t.children[0], X, state_key) / den
        else:
            z = _term_values_cached_with_state_key(t.children[0], X, state_key)
            zc = np.clip(z, -60.0, 60.0)
            if t.op == 'sin':
                y = np.sin(zc)
            elif t.op == 'cos':
                y = np.cos(zc)
            elif t.op == 'tanh':
                y = np.tanh(zc)
            elif t.op == 'abs':
                y = np.sqrt(z * z + EPS)
            elif t.op == 'exp':
                y = np.exp(np.clip(z, -25.0, 25.0))
            elif t.op == 'logabs':
                y = np.log(np.sqrt(z * z + EPS) + 0.0001)
            elif t.op == 'sqrtabs':
                y = np.sqrt(np.sqrt(z * z + EPS) + EPS)
            else:
                y = t.eval(X)
        y = np.asarray(y, float)
    except Exception:
        y = np.asarray(t.eval(X), float)
    max_items = CACHE_MAX_ITEMS
    if max_items > 0:
        if len(_TERM_VALUE_CACHE) >= max_items and key not in _TERM_VALUE_CACHE:
            drop = max(1, max_items // 8)
            for old in tuple(_compute_islice(_TERM_VALUE_CACHE, drop)):
                _TERM_VALUE_CACHE.pop(old, None)
        _TERM_VALUE_CACHE[key] = y
    return y

def term_values_cached(t: Term, X: np.ndarray) -> np.ndarray:
    return _term_values_cached_with_state_key(t, X, state_cloud_cache_key(X))

def term_values_uncached(t: Term, X: np.ndarray, memo: Dict[Any, np.ndarray]=None) -> np.ndarray:
    key = term_structural_key(t)
    if memo is not None and key in memo:
        return memo[key]
    try:
        n = X.shape[0]
        if t.op == 'const':
            y = np.ones(n)
        elif t.op == 'c':
            y = np.ones(n) * float(t.children[0])
        elif t.op == 'x':
            y = X[:, int(t.children[0])]
        elif t.op == 'add':
            y = term_values_uncached(t.children[0], X, memo) + term_values_uncached(t.children[1], X, memo)
        elif t.op == 'mul':
            y = term_values_uncached(t.children[0], X, memo) * term_values_uncached(t.children[1], X, memo)
        elif t.op == 'div':
            den = term_values_uncached(t.children[1], X, memo)
            den = np.where(np.abs(den) < 0.0001, np.sign(den + 1e-30) * 0.0001, den)
            y = term_values_uncached(t.children[0], X, memo) / den
        else:
            z = term_values_uncached(t.children[0], X, memo)
            zc = np.clip(z, -60.0, 60.0)
            if t.op == 'sin':
                y = np.sin(zc)
            elif t.op == 'cos':
                y = np.cos(zc)
            elif t.op == 'tanh':
                y = np.tanh(zc)
            elif t.op == 'abs':
                y = np.sqrt(z * z + EPS)
            elif t.op == 'exp':
                y = np.exp(np.clip(z, -25.0, 25.0))
            elif t.op == 'logabs':
                y = np.log(np.sqrt(z * z + EPS) + 0.0001)
            elif t.op == 'sqrtabs':
                y = np.sqrt(np.sqrt(z * z + EPS) + EPS)
            else:
                y = t.eval(X)
        y = np.asarray(y, float)
    except Exception:
        y = np.asarray(t.eval(X), float)
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=1000000.0, neginf=-1000000.0).clip(-1000000.0, 1000000.0)
    if memo is not None:
        memo[key] = y
    return y

def _structure_cache_put(cache: Dict[Any, Any], key: Any, val: Any):
    max_items = STRUCTURE_CACHE_MAX_ITEMS
    if max_items <= 0:
        return
    if len(cache) >= max_items and key not in cache:
        drop = max(1, max_items // 16)
        for old in tuple(_compute_islice(cache, drop)):
            cache.pop(old, None)
    cache[key] = val

def state_cloud_cache_key(X: np.ndarray):
    global _STATE_ARRAY_NEXT_TOKEN
    arr = np.asarray(X)
    view_id = id(arr)
    cached_view = _STATE_VIEW_KEYS.get(view_id)
    if cached_view is not None and cached_view[0]() is arr:
        return cached_view[1]
    anchor = arr
    while isinstance(getattr(anchor, 'base', None), np.ndarray):
        anchor = anchor.base
    object_id = id(anchor)
    entry = _STATE_ARRAY_IDENTITIES.get(object_id)
    if entry is not None and entry[0]() is anchor:
        token = int(entry[1])
    else:
        _STATE_ARRAY_NEXT_TOKEN += 1
        token = int(_STATE_ARRAY_NEXT_TOKEN)

        def release(_reference, identity=object_id, generation=token):
            current = _STATE_ARRAY_IDENTITIES.get(identity)
            if current is not None and int(current[1]) == generation:
                _STATE_ARRAY_IDENTITIES.pop(identity, None)
        try:
            reference = weakref.ref(anchor, release)
        except TypeError:
            reference = lambda : anchor
        _STATE_ARRAY_IDENTITIES[object_id] = (reference, token)
    try:
        data_ptr = int(arr.__array_interface__['data'][0])
    except Exception:
        data_ptr = 0
    key = (token, data_ptr, tuple(arr.shape), tuple(arr.strides), arr.dtype.str)
    try:

        def release_view(_reference, identity=view_id):
            current = _STATE_VIEW_KEYS.get(identity)
            if current is not None and current[0] is _reference:
                _STATE_VIEW_KEYS.pop(identity, None)
        reference = weakref.ref(arr, release_view)
        _STATE_VIEW_KEYS[view_id] = (reference, key)
    except TypeError:
        pass
    return key

def numeric_view_cache_key(X: np.ndarray):
    return state_cloud_cache_key(np.asarray(X))

def target_rms_scale(target: np.ndarray):
    source = np.asarray(target)
    key = numeric_view_cache_key(source)
    cached = _TARGET_RMS_SCALE_CACHE.get(key)
    if cached is not None:
        return cached
    target = np.asarray(source, float)
    flat_target = target.reshape(-1, target.shape[-1])
    scale = np.sqrt(np.mean(flat_target * flat_target, axis=0))
    scale = np.where(np.isfinite(scale) & (scale > np.finfo(float).tiny), scale, 1.0)
    _cache_put(_TARGET_RMS_SCALE_CACHE, key, scale)
    return scale

def feature(X, terms):
    state_key = state_cloud_cache_key(X)
    fkey = (state_key, tuple((term_structural_key(t) for t in terms)))
    F = _FEATURE_CACHE.get(fkey)
    if F is not None:
        return F
    F = np.column_stack([_term_values_cached_with_state_key(t, X, state_key) for t in terms])
    try:
        if not np.all(np.isfinite(F)):
            F = np.nan_to_num(F, nan=0.0, posinf=1000000.0, neginf=-1000000.0).clip(-1000000.0, 1000000.0)
    except Exception:
        F = np.nan_to_num(F, nan=0.0, posinf=1000000.0, neginf=-1000000.0).clip(-1000000.0, 1000000.0)
    max_items = CACHE_MAX_ITEMS
    if max_items > 0:
        if len(_FEATURE_CACHE) >= max_items and fkey not in _FEATURE_CACHE:
            drop = max(1, max_items // 8)
            for old in tuple(_compute_islice(_FEATURE_CACHE, drop)):
                _FEATURE_CACHE.pop(old, None)
        _FEATURE_CACHE[fkey] = F
    return F

def feature_uncached(X, terms):
    simple = _simple_feature_values_uncached(X, terms)
    if simple is not None and np.all(np.isfinite(simple)):
        return simple
    if all((t.op in ('x', 'const', 'c') for t in terms)):
        cols = []
        n = X.shape[0]
        for t in terms:
            if t.op == 'x':
                cols.append(X[:, int(t.children[0])])
            elif t.op == 'const':
                cols.append(np.ones(n))
            else:
                cols.append(np.ones(n) * float(t.children[0]))
        return np.column_stack(cols) if cols else np.zeros((n, 0), float)
    memo = {}
    F = np.column_stack([term_values_uncached(t, X, memo) for t in terms])
    return F

def _simple_feature_values_uncached(X, terms):
    unary_operations = {'sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs'}
    for term in terms:
        if term.op in ('const', 'c', 'x'):
            continue
        if term.op not in unary_operations or len(term.children) != 1 or getattr(term.children[0], 'op', None) not in ('const', 'c', 'x'):
            return None
    X = np.asarray(X, float)
    n = int(X.shape[0])
    values = np.empty((n, len(terms)), float)
    for term_index, term in enumerate(terms):
        if term.op == 'const':
            column = np.ones(n, float)
        elif term.op == 'c':
            column = np.full(n, float(term.children[0]), float)
        elif term.op == 'x':
            column = X[:, int(term.children[0])]
        else:
            child_term = term.children[0]
            if child_term.op == 'const':
                child = np.ones(n, float)
            elif child_term.op == 'c':
                child = np.full(n, float(child_term.children[0]), float)
            else:
                child = X[:, int(child_term.children[0])]
            clipped = np.clip(child, -60.0, 60.0)
            if term.op == 'sin':
                column = np.sin(clipped)
            elif term.op == 'cos':
                column = np.cos(clipped)
            elif term.op == 'tanh':
                column = np.tanh(clipped)
            elif term.op == 'abs':
                column = np.sqrt(child * child + EPS)
            elif term.op == 'exp':
                column = np.exp(np.clip(child, -25.0, 25.0))
            elif term.op == 'logabs':
                column = np.log(np.sqrt(child * child + EPS) + 0.0001)
            else:
                column = np.sqrt(np.sqrt(child * child + EPS) + EPS)
        values[:, int(term_index)] = column
    return values

def _finite_clipped_array(values):
    values = np.asarray(values, float)
    if np.all(np.isfinite(values)) and float(np.max(values, initial=0.0)) <= 1000000.0 and float(np.min(values, initial=0.0)) >= -1000000.0:
        return values
    return np.nan_to_num(values, nan=0.0, posinf=1000000.0, neginf=-1000000.0).clip(-1000000.0, 1000000.0)

def _simple_feature_values_for_state_flow_uncached(X, terms):
    unary_operations = {'sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs'}
    for term in terms:
        if term.op in ('const', 'c', 'x'):
            continue
        if term.op not in unary_operations or len(term.children) != 1 or getattr(term.children[0], 'op', None) not in ('const', 'c', 'x'):
            return None
    X = np.asarray(X, float)
    n = int(X.shape[0])
    values = np.empty((n, len(terms)), float)
    sanitized_X = _finite_clipped_array(X)
    for term_index, term in enumerate(terms):
        if term.op == 'const':
            column = np.ones(n, float)
        elif term.op == 'c':
            column = np.full(n, float(term.children[0]), float)
        elif term.op == 'x':
            column = sanitized_X[:, int(term.children[0])]
        else:
            child_term = term.children[0]
            if child_term.op == 'const':
                child = np.ones(n, float)
            elif child_term.op == 'c':
                child = np.full(n, float(child_term.children[0]), float)
            else:
                child = sanitized_X[:, int(child_term.children[0])]
            if child_term.op in ('const', 'c'):
                child = _finite_clipped_array(child)
            clipped = np.clip(child, -60.0, 60.0)
            if term.op == 'sin':
                column = np.sin(clipped)
            elif term.op == 'cos':
                column = np.cos(clipped)
            elif term.op == 'tanh':
                column = np.tanh(clipped)
            elif term.op == 'abs':
                column = np.sqrt(child * child + EPS)
            elif term.op == 'exp':
                column = np.exp(np.clip(child, -25.0, 25.0))
            elif term.op == 'logabs':
                column = np.log(np.sqrt(child * child + EPS) + 0.0001)
            else:
                column = np.sqrt(np.sqrt(child * child + EPS) + EPS)
        values[:, int(term_index)] = column
    return _finite_clipped_array(values)

def _feature_values_for_state_flow_uncached(X, terms):
    X = np.asarray(X, float)
    simple = _simple_feature_values_for_state_flow_uncached(X, terms)
    if simple is not None:
        return simple
    memo = {}

    def evaluate(term):
        key = term_structural_key(term)
        cached = memo.get(key)
        if cached is not None:
            return cached
        n = int(X.shape[0])
        if term.op == 'const':
            values = np.ones(n, float)
        elif term.op == 'c':
            values = np.full(n, float(term.children[0]), float)
        elif term.op == 'x':
            values = X[:, int(term.children[0])]
        elif term.op == 'add':
            values = evaluate(term.children[0]) + evaluate(term.children[1])
        elif term.op == 'mul':
            values = evaluate(term.children[0]) * evaluate(term.children[1])
        elif term.op == 'div':
            numerator = evaluate(term.children[0])
            raw_denominator = evaluate(term.children[1])
            denominator = np.where(np.abs(raw_denominator) >= 0.0001, raw_denominator, np.sign(raw_denominator + 1e-30) * 0.0001)
            values = numerator / denominator
        else:
            child = evaluate(term.children[0])
            clipped = np.clip(child, -60.0, 60.0)
            if term.op == 'sin':
                values = np.sin(clipped)
            elif term.op == 'cos':
                values = np.cos(clipped)
            elif term.op == 'tanh':
                values = np.tanh(clipped)
            elif term.op == 'abs':
                values = np.sqrt(child * child + EPS)
            elif term.op == 'exp':
                values = np.exp(np.clip(child, -25.0, 25.0))
            elif term.op == 'logabs':
                values = np.log(np.sqrt(child * child + EPS) + 0.0001)
            elif term.op == 'sqrtabs':
                values = np.sqrt(np.sqrt(child * child + EPS) + EPS)
            else:
                values = np.asarray(term.eval(X), float)
        values = np.nan_to_num(np.asarray(values, float), nan=0.0, posinf=1000000.0, neginf=-1000000.0).clip(-1000000.0, 1000000.0)
        memo[key] = values
        return values

    if not terms:
        return np.zeros((X.shape[0], 0), float)
    return np.column_stack([evaluate(term) for term in terms])

def _simple_feature_with_state_jacobian_uncached(X, terms, dimension):
    unary_operations = {'sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs'}
    for term in terms:
        if term.op in ('const', 'c', 'x'):
            continue
        if term.op not in unary_operations or len(term.children) != 1 or getattr(term.children[0], 'op', None) not in ('const', 'c', 'x'):
            return None
    X = np.asarray(X, float)
    dimension = int(dimension)
    n = int(X.shape[0])
    values = np.empty((n, len(terms)), float)
    jacobian = np.zeros((n, len(terms), dimension), float)
    sanitized_X = _finite_clipped_array(X)
    for term_index, term in enumerate(terms):
        if term.op == 'const':
            column = np.ones(n, float)
        elif term.op == 'c':
            column = np.full(n, float(term.children[0]), float)
        elif term.op == 'x':
            coordinate = int(term.children[0])
            column = sanitized_X[:, coordinate]
            jacobian[:, int(term_index), coordinate] = 1.0
        else:
            child_term = term.children[0]
            if child_term.op == 'const':
                child = np.ones(n, float)
                child_coordinate = None
            elif child_term.op == 'c':
                child = np.full(n, float(child_term.children[0]), float)
                child_coordinate = None
            else:
                child_coordinate = int(child_term.children[0])
                child = sanitized_X[:, child_coordinate]
            if child_coordinate is None:
                child = _finite_clipped_array(child)
            clipped = np.clip(child, -60.0, 60.0)
            if term.op == 'sin':
                column = np.sin(clipped)
                slope = np.cos(clipped) * (np.abs(child) < 60.0)
            elif term.op == 'cos':
                column = np.cos(clipped)
                slope = -np.sin(clipped) * (np.abs(child) < 60.0)
            elif term.op == 'tanh':
                column = np.tanh(clipped)
                slope = (1.0 - column * column) * (np.abs(child) < 60.0)
            elif term.op == 'abs':
                column = np.sqrt(child * child + EPS)
                slope = child / column
            elif term.op == 'exp':
                column = np.exp(np.clip(child, -25.0, 25.0))
                slope = column * (np.abs(child) < 25.0)
            elif term.op == 'logabs':
                root = np.sqrt(child * child + EPS)
                column = np.log(root + 0.0001)
                slope = child / (root * (root + 0.0001))
            else:
                root = np.sqrt(child * child + EPS)
                column = np.sqrt(root + EPS)
                slope = child / (2.0 * root * column)
            if child_coordinate is not None:
                jacobian[:, int(term_index), child_coordinate] = slope
        values[:, int(term_index)] = column
    values = _finite_clipped_array(values)
    jacobian = _finite_clipped_array(jacobian)
    return (values, jacobian)

def _feature_with_state_jacobian_uncached(X, terms, dimension):
    X = np.asarray(X, float)
    dimension = int(dimension)
    simple = _simple_feature_with_state_jacobian_uncached(X, terms, dimension)
    if simple is not None:
        return simple
    memo = {}

    def evaluate(term):
        key = term_structural_key(term)
        cached = memo.get(key)
        if cached is not None:
            return cached
        n = int(X.shape[0])
        gradient = np.zeros((n, dimension), float)
        if term.op == 'const':
            values = np.ones(n, float)
        elif term.op == 'c':
            values = np.full(n, float(term.children[0]), float)
        elif term.op == 'x':
            coordinate = int(term.children[0])
            values = X[:, coordinate]
            gradient[:, coordinate] = 1.0
        elif term.op == 'add':
            (left, left_gradient) = evaluate(term.children[0])
            (right, right_gradient) = evaluate(term.children[1])
            values = left + right
            gradient = left_gradient + right_gradient
        elif term.op == 'mul':
            (left, left_gradient) = evaluate(term.children[0])
            (right, right_gradient) = evaluate(term.children[1])
            values = left * right
            gradient = left_gradient * right[:, None] + right_gradient * left[:, None]
        elif term.op == 'div':
            (numerator, numerator_gradient) = evaluate(term.children[0])
            (raw_denominator, raw_denominator_gradient) = evaluate(term.children[1])
            regular = np.abs(raw_denominator) >= 0.0001
            denominator = np.where(regular, raw_denominator, np.sign(raw_denominator + 1e-30) * 0.0001)
            denominator_gradient = raw_denominator_gradient * regular[:, None]
            values = numerator / denominator
            gradient = (numerator_gradient * denominator[:, None] - numerator[:, None] * denominator_gradient) / denominator[:, None] ** 2
        else:
            (child, child_gradient) = evaluate(term.children[0])
            clipped = np.clip(child, -60.0, 60.0)
            if term.op == 'sin':
                values = np.sin(clipped)
                slope = np.cos(clipped) * (np.abs(child) < 60.0)
            elif term.op == 'cos':
                values = np.cos(clipped)
                slope = -np.sin(clipped) * (np.abs(child) < 60.0)
            elif term.op == 'tanh':
                values = np.tanh(clipped)
                slope = (1.0 - values * values) * (np.abs(child) < 60.0)
            elif term.op == 'abs':
                values = np.sqrt(child * child + EPS)
                slope = child / values
            elif term.op == 'exp':
                exp_argument = np.clip(child, -25.0, 25.0)
                values = np.exp(exp_argument)
                slope = values * (np.abs(child) < 25.0)
            elif term.op == 'logabs':
                root = np.sqrt(child * child + EPS)
                values = np.log(root + 0.0001)
                slope = child / (root * (root + 0.0001))
            elif term.op == 'sqrtabs':
                root = np.sqrt(child * child + EPS)
                values = np.sqrt(root + EPS)
                slope = child / (2.0 * root * values)
            else:
                values = np.asarray(term.eval(X), float)
                slope = None
            if slope is not None:
                gradient = child_gradient * slope[:, None]
            elif dimension:
                perturbation = np.cbrt(np.finfo(float).eps) * np.maximum(np.std(X, axis=0), 1.0)
                for coordinate in range(dimension):
                    plus = X.copy()
                    minus = X.copy()
                    plus[:, coordinate] += perturbation[coordinate]
                    minus[:, coordinate] -= perturbation[coordinate]
                    gradient[:, coordinate] = (np.asarray(term.eval(plus), float) - np.asarray(term.eval(minus), float)) / (2.0 * perturbation[coordinate])
        values = np.nan_to_num(np.asarray(values, float), nan=0.0, posinf=1000000.0, neginf=-1000000.0).clip(-1000000.0, 1000000.0)
        gradient = np.nan_to_num(np.asarray(gradient, float), nan=0.0, posinf=1000000.0, neginf=-1000000.0).clip(-1000000.0, 1000000.0)
        memo[key] = (values, gradient)
        return memo[key]
    rows = [evaluate(term) for term in terms]
    if not rows:
        return (np.zeros((X.shape[0], 0), float), np.zeros((X.shape[0], 0, dimension), float))
    return (np.column_stack([row[0] for row in rows]), np.stack([row[1] for row in rows], axis=1))

def scale_relative_ridge_solve(F, Y, lam=RIDGE_LAMBDA):
    F = np.asarray(F, float)
    Y = np.asarray(Y, float)
    one_dimensional = Y.ndim == 1
    if one_dimensional:
        Y = Y[:, None]
    if F.ndim != 2 or Y.ndim != 2 or int(F.shape[0]) < 1 or (int(F.shape[1]) < 1) or (int(Y.shape[0]) != int(F.shape[0])) or (int(Y.shape[1]) < 1) or (not np.all(np.isfinite(F))) or (not np.all(np.isfinite(Y))):
        raise ValueError('ridge design and target must be finite nonempty rows')
    predictor_scale = np.sqrt(np.mean(F * F, axis=0))
    target_scale = np.sqrt(np.mean(Y * Y, axis=0))
    predictor_scale[~np.isfinite(predictor_scale) | (predictor_scale <= np.finfo(float).tiny)] = 1.0
    target_scale[~np.isfinite(target_scale) | (target_scale <= np.finfo(float).tiny)] = 1.0
    normalized_F = F / predictor_scale[None, :]
    normalized_Y = Y / target_scale[None, :]
    gram = normalized_F.T @ normalized_F + float(lam) * np.eye(normalized_F.shape[1])
    normalized_coef = np.linalg.solve(gram, normalized_F.T @ normalized_Y)
    coefficient = normalized_coef * target_scale[None, :] / predictor_scale[:, None]
    return coefficient[:, 0] if one_dimensional else coefficient

def numeric_ridge_solve(F, Y, lam=RIDGE_LAMBDA):
    if SCALE_CORRECT_NUMERIC_BASIS:
        return scale_relative_ridge_solve(F, Y, lam)
    F = np.asarray(F, float)
    Y = np.asarray(Y, float)
    return np.linalg.solve(F.T @ F + float(lam) * np.eye(F.shape[1]), F.T @ Y)

def fit_snapshot_koopman_operator(F0, F1, terms, lam=RIDGE_LAMBDA):
    F0 = np.asarray(F0, float)
    F1 = np.asarray(F1, float)
    K = numeric_ridge_solve(F0, F1, lam)
    if terms and getattr(terms[0], 'op', '') in ('const', 'c'):
        K[:, 0] = 0.0
        K[0, 0] = 1.0
    return K

def fit_K_with_features(X, terms, Xselect=None, dt=None):
    (X0, X1) = flatten_pairs(X)
    F0 = feature(X0, terms)
    F1 = feature(X1, terms)
    K = fit_snapshot_koopman_operator(F0, F1, terms, RIDGE_LAMBDA)
    return (K, F0, F1)

def _certified_real_log_from_eigenspaces(A):
    n = int(A.shape[0])
    (values, vectors) = np.linalg.eig(A)
    spectral_scale = max(1.0, float(np.max(np.abs(values))))
    real_tol = 1e-09 * spectral_scale
    used = np.zeros(n, dtype=bool)
    basis = []
    blocks = []
    for (index, value) in enumerate(values):
        if used[index] or abs(float(np.imag(value))) > real_tol:
            continue
        center = float(np.real(value))
        cluster = [j for (j, item) in enumerate(values) if not used[j] and abs(float(np.imag(item))) <= real_tol and (abs(float(np.real(item)) - center) <= 1e-07 * max(1.0, abs(center)))]
        used[cluster] = True
        multiplicity = len(cluster)
        if abs(center) <= np.finfo(float).eps * spectral_scale:
            raise ValueError('singular matrix has no logarithm')
        (_, singular, vh) = np.linalg.svd(A - center * np.eye(n), full_matrices=True)
        rank_tol = max(A.shape) * np.finfo(float).eps * max(1.0, float(singular[0]))
        nullity = int(np.sum(singular <= rank_tol))
        if nullity < multiplicity:
            raise ValueError('real eigenspace is numerically defective')
        eigenspace = np.asarray(vh[-multiplicity:].T, float)
        if center > 0.0:
            for column in range(multiplicity):
                basis.append(eigenspace[:, column])
                blocks.append(np.array([[math.log(center)]], float))
        else:
            if multiplicity % 2:
                raise ValueError('unpaired negative real eigenvalue')
            alpha = math.log(abs(center))
            for column in range(0, multiplicity, 2):
                basis.extend((eigenspace[:, column], eigenspace[:, column + 1]))
                blocks.append(np.array([[alpha, -math.pi], [math.pi, alpha]], float))
    for (index, value) in enumerate(values):
        if used[index] or float(np.imag(value)) <= real_tol:
            continue
        partner = min((j for (j, item) in enumerate(values) if not used[j] and j != index), key=lambda j: abs(values[j] - np.conjugate(value)), default=None)
        if partner is None or abs(values[partner] - np.conjugate(value)) > 1e-07 * max(1.0, abs(value)):
            raise ValueError('unpaired complex eigenvalue')
        used[index] = True
        used[partner] = True
        vector = np.asarray(vectors[:, index], complex)
        real = np.real(vector)
        imag = np.imag(vector)
        if np.linalg.matrix_rank(np.column_stack([real, imag])) < 2:
            raise ValueError('degenerate complex eigenspace')
        basis.extend((real, imag))
        alpha = math.log(abs(value))
        theta = math.atan2(float(np.imag(value)), float(np.real(value)))
        blocks.append(np.array([[alpha, -theta], [theta, alpha]], float))
    if not np.all(used) or len(basis) != n:
        raise ValueError('incomplete real logarithm basis')
    transform = np.column_stack(basis)
    condition = float(np.linalg.cond(transform))
    if not np.isfinite(condition) or condition > 100000000.0:
        raise ValueError('ill-conditioned real logarithm basis')
    block_matrix = np.zeros((n, n), float)
    offset = 0
    for block in blocks:
        width = block.shape[0]
        block_matrix[offset:offset + width, offset:offset + width] = block
        offset += width
    return np.asarray(np.real_if_close(transform @ block_matrix @ np.linalg.inv(transform), tol=1000), float)

def _certified_principal_real_log_from_eigendecomposition(A, dt):
    (values, vectors) = np.linalg.eig(np.asarray(A, float))
    spectral_scale = max(1.0, float(np.max(np.abs(values))))
    if np.any(np.abs(values) <= np.finfo(float).eps * spectral_scale):
        raise ValueError('singular eigendecomposition')
    vector_condition = float(np.linalg.cond(vectors))
    if not np.isfinite(vector_condition) or vector_condition > 1000000.0:
        raise ValueError('ill-conditioned eigenvector basis')
    diagonal_log = np.diag(np.log(np.asarray(values, complex)))
    left = vectors @ diagonal_log
    principal = np.linalg.solve(vectors.T, left.T).T / float(dt)
    imag_ratio = float(np.linalg.norm(np.imag(principal))) / (float(np.linalg.norm(principal)) + 1e-15)
    if imag_ratio > 1e-10:
        raise ValueError('principal logarithm is not real')
    principal_real = np.asarray(np.real(principal), float)
    reconstruction = float(np.linalg.norm(expm(principal_real * float(dt)) - A) / (np.linalg.norm(A) + 1e-15))
    if not np.all(np.isfinite(principal_real)) or reconstruction > 1e-08:
        raise ValueError('eigendecomposition logarithm failed reconstruction')
    return principal_real

def safe_log(K, dt):
    A = np.asarray(K, float)
    dt = float(dt)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError('matrix logarithm requires a square operator')
    if dt <= 0.0 or not np.all(np.isfinite(A)):
        raise ValueError('matrix logarithm requires finite data and positive dt')
    condition = float(np.linalg.cond(A))
    if not np.isfinite(condition) or condition > 10000000.0:
        raise ValueError('operator is singular or too ill-conditioned for a certified logarithm')
    try:
        return _certified_principal_real_log_from_eigendecomposition(A, dt)
    except Exception:
        pass
    raw = logm(A, disp=False)
    log_value = raw[0] if isinstance(raw, tuple) else raw
    principal = log_value / dt
    imag_ratio = float(np.linalg.norm(np.imag(principal))) / (float(np.linalg.norm(principal)) + 1e-15)
    if imag_ratio <= 1e-09:
        principal_real = np.asarray(np.real(principal), float)
        reconstruction = float(np.linalg.norm(expm(principal_real * dt) - A) / (np.linalg.norm(A) + 1e-15))
        if reconstruction <= 1e-08:
            return principal_real
    candidate = _certified_real_log_from_eigenspaces(A) / dt
    reconstruction = float(np.linalg.norm(expm(candidate * dt) - A) / (np.linalg.norm(A) + 1e-15))
    if candidate.shape != A.shape or not np.all(np.isfinite(candidate)) or reconstruction > 1e-08:
        raise ValueError('no certified real matrix logarithm')
    return candidate

def safe_log_in_feature_basis(K, F0, dt):
    K = np.asarray(K, float)
    F0 = np.asarray(F0, float)
    if K.ndim != 2 or K.shape[0] != K.shape[1] or F0.ndim != 2 or (F0.shape[1] != K.shape[0]):
        raise ValueError('feature-basis logarithm shape mismatch')
    scale = np.sqrt(np.mean(F0 * F0, axis=0))
    scale = np.where(np.isfinite(scale) & (scale > np.finfo(float).tiny), scale, 1.0)
    normalized_K = scale[:, None] * K / scale[None, :]
    normalized_L = safe_log(normalized_K, dt)
    if normalized_L.shape != K.shape or not np.all(np.isfinite(normalized_L)):
        raise ValueError('feature-basis logarithm is not finite')
    return normalized_L * scale[None, :] / scale[:, None]

def certified_training_log(K, dt, F0=None):
    if F0 is None:
        return safe_log(K, dt)
    return safe_log_in_feature_basis(K, F0, dt)

def scale_relative_mse(prediction, target):
    prediction = np.asarray(prediction, float)
    source_target = np.asarray(target)
    if prediction.shape != source_target.shape or prediction.ndim < 1:
        return float('inf')
    scale = target_rms_scale(source_target)
    target = np.asarray(source_target, float)
    residual = (prediction - target) / scale.reshape((1,) * (target.ndim - 1) + (-1,))
    return float(np.mean(residual * residual))

def dynamic_state_mse(prediction, target):
    return scale_relative_mse(prediction, target)

def semigroup_target_scales(X):
    source = np.asarray(X)
    key = state_cloud_cache_key(source)
    cached = _SEMIGROUP_TARGET_SCALE_CACHE.get(key)
    if cached is not None:
        return cached
    scales = tuple((target_rms_scale(source[:, k]) for k in range(1, source.shape[1])))
    _cache_put(_SEMIGROUP_TARGET_SCALE_CACHE, key, scales)
    return scales

def koopman_semigroup_mse(X, terms, K):
    try:
        Z = feature(X[:, 0], terms)
        target_scales = semigroup_target_scales(X)
        err = 0.0
        cnt = 0
        for k in range(1, X.shape[1]):
            Z = Z @ K
            Xhat = Z[:, 1:1 + X.shape[-1]]
            if not np.all(np.isfinite(Xhat)):
                return float('inf')
            target = X[:, k]
            residual = (Xhat - target) / target_scales[k - 1]
            err += float(np.mean(residual * residual))
            cnt += 1
        return err / max(cnt, 1)
    except Exception:
        return float('inf')

def one_step_state_mse(X, terms, K):
    try:
        (X0, X1) = flatten_pairs(X)
        F0 = feature(X0, terms)
        Xhat = (F0 @ K)[:, 1:1 + X.shape[-1]]
        return dynamic_state_mse(Xhat, X1)
    except Exception:
        return float('inf')

def _sparsify_export_coefficients(coef_all, terms, d, feature_rms=None):
    m = len(terms)
    C = np.zeros((m, d))
    tol = COEF_TOL
    weights = np.array([max(1.0, operator_complexity(t)) for t in terms], float)
    gate = np.full_like(weights, tol, dtype=float)
    denom = np.sqrt(weights) + 1e-12
    if feature_rms is None:
        feature_rms = np.ones(m, float)
    feature_rms = np.asarray(feature_rms, float).reshape(-1)
    if feature_rms.size != m:
        feature_rms = np.ones(m, float)
    feature_rms = np.where(np.isfinite(feature_rms) & (feature_rms > np.finfo(float).tiny), feature_rms, 1.0)
    for j in range(d):
        coef = np.array(coef_all[:, j], copy=True)
        if SCALE_CORRECT_NUMERIC_BASIS:
            contribution = np.abs(coef) * feature_rms
            max_contribution = float(np.max(contribution)) if contribution.size else 0.0
            if np.isfinite(max_contribution) and max_contribution > 0.0:
                coef[contribution < EXPORT_COEF_REL_FLOOR * max_contribution] = 0.0
        else:
            coef[np.abs(coef) < gate] = 0.0
            max_abs = float(np.max(np.abs(coef))) if coef.size else 0.0
            if np.isfinite(max_abs) and max_abs > 0.0:
                rel_gate = max(tol, EXPORT_COEF_REL_FLOOR * max_abs)
                coef[np.abs(coef) < rel_gate] = 0.0
        active = np.where(np.abs(coef) > 0)[0]
        max_active = MAX_ACTIVE_PER_DIM
        if len(active) > max_active:
            strength = np.abs(coef) * feature_rms if SCALE_CORRECT_NUMERIC_BASIS else np.abs(coef)
            order = active[np.argsort(-(strength[active] / denom[active]))]
            keep = set(order[:max_active].tolist())
            for ii in active:
                if int(ii) not in keep:
                    coef[ii] = 0.0
        C[:, j] = coef
    return C

def _refit_export_support(F, Y, C):
    C = np.asarray(C, float).copy()
    if C.size == 0:
        return C
    F = np.asarray(F, float)
    Y = np.asarray(Y, float)
    lam = RIDGE_LAMBDA
    for j in range(min(C.shape[1], Y.shape[1])):
        active = np.where(np.abs(C[:, j]) > 0.0)[0]
        if active.size == 0:
            continue
        FA = F[:, active]
        try:
            vals = numeric_ridge_solve(FA, Y[:, j], lam)
            vals = np.asarray(vals, float)
            vals[~np.isfinite(vals)] = 0.0
            C[:, j] = 0.0
            C[active, j] = vals
        except Exception:
            continue
    if not SCALE_CORRECT_NUMERIC_BASIS:
        C[np.abs(C) < COEF_TOL] = 0.0
    return C

def sparse_generator_projection(Xtr, terms, Cfull, d, F=None):
    if F is None:
        (X0, _) = flatten_pairs(Xtr)
        F = feature(X0, terms)
    m = len(terms)
    if m <= 0:
        return (np.zeros((m, d)), float('inf'))
    lam = RIDGE_LAMBDA
    Y = F @ Cfull[:, :d]
    coef_all = numeric_ridge_solve(F, Y, lam)
    feature_rms = np.sqrt(np.mean(np.asarray(F, float) * np.asarray(F, float), axis=0))
    C = _sparsify_export_coefficients(coef_all, terms, d, feature_rms=feature_rms)
    C = _refit_export_support(F, Y, C)
    residual = F @ C - Y
    return (C, float(np.mean(residual * residual)))

def _terms_signature(terms: Sequence[Term]) -> Tuple[Any, ...]:
    return tuple((term_structural_key(t) for t in terms))

def canonical_candidate_terms(extra: Sequence[Term], d: int) -> List[Term]:
    base = [const_one('base')] + [state(i, 'base') for i in range(d)]
    base_keys = term_key_set(base)
    rows = []
    for t in dedupe([u for u in extra if isinstance(u, Term)]):
        if term_structural_key(t) not in base_keys:
            rows.append(t)
    rows = sorted(rows, key=lambda t: (round(float(operator_complexity(t)), 8), len(t.support), tuple(t.support), t.name))
    return base + rows

def _cache_put(cache: Dict[Any, Any], key: Any, val: Any):
    max_items = CACHE_MAX_ITEMS
    if max_items <= 0:
        return
    if len(cache) >= max_items and key not in cache:
        drop = max(1, max_items // 8)
        for old in tuple(_compute_islice(cache, drop)):
            cache.pop(old, None)
    cache[key] = val

def _coef_signature(C: np.ndarray) -> Tuple[Tuple[int, ...], bytes]:
    A = np.ascontiguousarray(np.asarray(C, float))
    digest = hashlib.blake2b(A.tobytes(), digest_size=20, person=b'koopman-coef-v1').digest()
    return (A.shape, digest)

def candidate(Xtr, Xva, dt, d, extra, tag, generator_screen=False, projection_only=False):
    terms = canonical_candidate_terms(extra, d)
    cache_key = (state_cloud_cache_key(Xtr), state_cloud_cache_key(Xva), round(float(dt), 12), int(d), bool(generator_screen), bool(projection_only), _terms_signature(terms))
    cached = _CANDIDATE_CACHE.get(cache_key)
    if cached is _CANDIDATE_REJECT:
        return None
    if cached is not None:
        cc = dict(cached)
        cc['tag'] = tag
        return cc
    try:
        operator_key = (state_cloud_cache_key(Xtr), round(float(dt), 12), int(d), _terms_signature(terms))
        operator_fit = _OPERATOR_FIT_CACHE.get(operator_key)
        if operator_fit is _OPERATOR_FIT_REJECT:
            _cache_put(_CANDIDATE_CACHE, cache_key, _CANDIDATE_REJECT)
            return None
        if operator_fit is None:
            try:
                (K, F0tr, _) = fit_K_with_features(Xtr, terms, Xva, dt)
                L = certified_training_log(K, dt, F0tr)
                Cfull = np.asarray(L[:, 1:1 + d], float)
                if SCALE_CORRECT_NUMERIC_BASIS:
                    state_scale = np.sqrt(np.mean(np.asarray(Xtr, float).reshape(-1, int(d)) ** 2, axis=0))
                    state_scale = np.where(np.isfinite(state_scale) & (state_scale > np.finfo(float).tiny), state_scale, 1.0)
                    feature_scale = np.sqrt(np.mean(np.asarray(F0tr, float) ** 2, axis=0))
                    feature_scale = np.where(np.isfinite(feature_scale) & (feature_scale > np.finfo(float).tiny), feature_scale, 1.0)
                    dimensionless_generator = np.abs(Cfull[:, :int(d)]) * feature_scale[:, None] / state_scale[None, :]
                    gen_scale = float(np.max(dimensionless_generator)) if dimensionless_generator.size else 0.0
                    dimensionless_closure = np.abs(L) * feature_scale[:, None] / feature_scale[None, :]
                    closure_scale = float(np.max(dimensionless_closure)) if dimensionless_closure.size else 0.0
                else:
                    gen_scale = float(np.max(np.abs(Cfull))) if Cfull.size else 0.0
                    closure_scale = float(np.max(np.abs(L))) if L.size else 0.0
                operator_fit = (K, F0tr, Cfull, gen_scale, closure_scale)
                _cache_put(_OPERATOR_FIT_CACHE, operator_key, operator_fit)
            except Exception:
                _cache_put(_OPERATOR_FIT_CACHE, operator_key, _OPERATOR_FIT_REJECT)
                raise
        else:
            (K, F0tr, Cfull, gen_scale, closure_scale) = operator_fit
        if not np.isfinite(gen_scale) or gen_scale >= GENERATOR_SCALE_MAX or closure_scale >= 0.5 * GENERATOR_SCALE_MAX:
            _cache_put(_CANDIDATE_CACHE, cache_key, _CANDIDATE_REJECT)
            return None
        if generator_screen:
            out = {'terms': terms, 'C': Cfull, 'C_full': Cfull, 'K': K, 'generator_scale': gen_scale, 'tag': tag}
            _cache_put(_CANDIDATE_CACHE, cache_key, dict(out))
            return out
        (C, proj) = sparse_generator_projection(Xtr, terms, Cfull, d, F=F0tr)
        if projection_only:
            out = {'terms': terms, 'C': C, 'C_full': Cfull, 'K': K, 'export_projection_error': proj, 'generator_scale': gen_scale, 'tag': tag}
            _cache_put(_CANDIDATE_CACHE, cache_key, dict(out))
            return out
        (export_terms, export_C) = canonical_export_rhs(terms, C, int(d), max(EQUATION_TOL, COEF_TOL))
        if export_terms:
            (X0, _) = flatten_pairs(Xtr)
            export_features = feature(X0, export_terms)
            feature_rms = np.sqrt(np.mean(export_features * export_features, axis=0))
            rhs_values = export_features @ export_C
            rhs_rms = np.sqrt(np.mean(rhs_values * rhs_values, axis=0))
            rhs_floor = np.finfo(float).eps * np.maximum(1.0, np.max(np.abs(export_features), axis=0).max(initial=1.0))
            normalized_links = np.abs(export_C) * feature_rms[:, None] / np.maximum(rhs_rms[None, :], rhs_floor)
            dimensionless_link_cost = float(np.sum(np.log1p(normalized_links * normalized_links)))
        else:
            dimensionless_link_cost = 0.0
        semi = koopman_semigroup_mse(Xva, terms, K)
        one = one_step_state_mse(Xva, terms, K)
        if not np.isfinite(semi):
            _cache_put(_CANDIDATE_CACHE, cache_key, _CANDIDATE_REJECT)
            return None
        score = semi + 0.05 * one
        out = {'terms': terms, 'C': C, 'C_full': Cfull, 'K': K, 'rollout': score, 'semigroup_mse': semi, 'one_step_mse': one, 'export_projection_error': proj, 'generator_scale': gen_scale, 'dimensionless_link_cost': dimensionless_link_cost, 'tag': tag}
        _cache_put(_CANDIDATE_CACHE, cache_key, dict(out))
        return out
    except Exception:
        _cache_put(_CANDIDATE_CACHE, cache_key, _CANDIDATE_REJECT)
        return None

def null_snapshot_candidate(Xva, dt, d):
    terms = canonical_candidate_terms([], int(d))
    K = np.eye(len(terms), dtype=float)
    L = certified_training_log(K, float(dt), feature(np.asarray(Xva, float).reshape(-1, int(d)), terms))
    Cfull = np.asarray(L[:, 1:1 + int(d)], float)
    C = np.zeros((len(terms), int(d)), float)
    return {'terms': terms, 'C': C, 'C_full': Cfull, 'K': K, 'rollout': float(koopman_semigroup_mse(Xva, terms, K)), 'semigroup_mse': float(koopman_semigroup_mse(Xva, terms, K)), 'one_step_mse': float(one_step_state_mse(Xva, terms, K)), 'export_projection_error': 0.0, 'generator_scale': 0.0, 'tag': 'certified_identity_null'}

def terms_require_time(terms, d) -> bool:
    try:
        return any((t.support and max((int(i) for i in t.support)) >= int(d) for t in terms))
    except Exception:
        return False

def candidate_snapshot_quadrature_mse(c: Dict[str, Any], X, dt, d) -> float:
    try:
        terms = c['terms']
        C = np.asarray(c['C'], float)
        sig = (state_cloud_cache_key(X), round(float(dt), 12), int(d), _terms_signature(terms), _coef_signature(C))
        cached_sig = c.get('snapshot_quadrature_signature', None)
        cached = c.get('snapshot_quadrature_mse', None)
        if cached is not None and (cached_sig is None or cached_sig == sig):
            val = float(cached)
            if np.isfinite(val):
                c['snapshot_quadrature_signature'] = sig
                return val
        losses = candidate_rhs_window_losses(c, X, dt, d)
        val = float(np.mean(losses)) if losses.size else float('inf')
        c['snapshot_quadrature_mse'] = val
        c['snapshot_quadrature_signature'] = sig
        return val
    except Exception:
        return float('inf')

def rhs_snapshot_mse(X, dt, terms, C, d) -> float:
    return candidate_snapshot_quadrature_mse({'terms': list(terms), 'C': np.asarray(C, float)}, X, dt, d)

def candidate_export_snapshot_quadrature_mse(c: Dict[str, Any], X, dt, d) -> float:
    try:
        export_tol = max(EQUATION_TOL, min(max(EQUATION_TOL, COEF_TOL), float(c.get('export_tolerance', max(EQUATION_TOL, COEF_TOL)))))
        (terms, coefficients) = canonical_export_rhs(c['terms'], c['C'], d, export_tol)
        return rhs_snapshot_mse(X, dt, terms, coefficients, d)
    except Exception:
        return float('inf')

def candidate_closure_certified(c: Dict[str, Any], X, dt, d) -> bool:
    floor = math.sqrt(np.finfo(float).eps)
    internal = candidate_snapshot_quadrature_mse(c, X, dt, d)
    exported = candidate_export_snapshot_quadrature_mse(c, X, dt, d)
    return np.isfinite(internal) and np.isfinite(exported) and (internal <= floor) and (exported <= floor)

def candidate_snapshot_semigroup_resolution_certified(c: Dict[str, Any], X, dt, d) -> bool:

    def metrics(terms, coefficients):
        values = np.asarray(X, float)
        coefficients = np.asarray(coefficients, float)
        if values.ndim != 3 or values.shape[-1] != int(d):
            return tuple()
        if len(terms) == 0 or coefficients.shape[0] == 0:
            rhs = np.zeros_like(values)
        else:
            rhs = (feature(values.reshape(-1, int(d)), terms) @ coefficients[:, :int(d)]).reshape(values.shape)
        rows = []
        for lag in (2, 4):
            if lag >= values.shape[1]:
                continue
            target = values[:, lag:] - values[:, :-lag]
            if lag == 2:
                simpson = float(dt) / 3.0 * (rhs[:, :-2] + 4.0 * rhs[:, 1:-1] + rhs[:, 2:])
                trapezoid = float(dt) * (0.5 * rhs[:, :-2] + rhs[:, 1:-1] + 0.5 * rhs[:, 2:])
                operation_count = 8.0
            else:
                simpson = float(dt) / 3.0 * (rhs[:, :-4] + 4.0 * rhs[:, 1:-3] + 2.0 * rhs[:, 2:-2] + 4.0 * rhs[:, 3:-1] + rhs[:, 4:])
                trapezoid = float(dt) * (0.5 * rhs[:, :-4] + rhs[:, 1:-3] + rhs[:, 2:-2] + rhs[:, 3:-1] + 0.5 * rhs[:, 4:])
                operation_count = 16.0
            scale = np.sqrt(np.mean(target * target, axis=(0, 1)))
            scale = np.where(np.isfinite(scale) & (scale > np.finfo(float).tiny), scale, 1.0)
            normalized_residual = (simpson - target) / scale.reshape(1, 1, -1)
            normalized_disagreement = (simpson - trapezoid) / scale.reshape(1, 1, -1)
            gamma = operation_count * np.finfo(float).eps
            normalized_magnitude = (np.abs(target) + np.abs(simpson) + np.abs(trapezoid)) / scale.reshape(1, 1, -1)
            arithmetic_floor = float(np.mean((gamma * normalized_magnitude) ** 2))
            residual = float(np.mean(normalized_residual ** 2))
            disagreement = float(np.mean(normalized_disagreement ** 2))
            rows.append((int(lag), residual, max(disagreement, arithmetic_floor)))
        return tuple(rows)
    try:
        internal = metrics(c['terms'], c['C'])
        export_tol = max(EQUATION_TOL, min(max(EQUATION_TOL, COEF_TOL), float(c.get('export_tolerance', max(EQUATION_TOL, COEF_TOL)))))
        (export_terms, export_coefficients) = canonical_export_rhs(c['terms'], c['C'], d, export_tol)
        exported = metrics(export_terms, export_coefficients)
        c['snapshot_resolution_internal'] = internal
        c['snapshot_resolution_exported'] = exported
        return bool(internal and exported and (len(internal) == len(exported)) and all((np.isfinite(residual) and np.isfinite(floor) and (residual <= floor) for (_, residual, floor) in internal + exported)))
    except Exception:
        return False

def candidate_rhs_window_losses(c: Dict[str, Any], X, dt, d) -> np.ndarray:
    try:
        terms = c['terms']
        C = np.asarray(c['C'], float)
        key = (state_cloud_cache_key(X), round(float(dt), 12), int(d), _terms_signature(terms), _coef_signature(C))
        cached = _WINDOW_LOSS_CACHE.get(key)
        if cached is not None:
            return np.asarray(cached, float).copy()
        values = np.asarray(X, float)
        if values.ndim != 3 or values.shape[-1] != int(d):
            return np.asarray([], float)
        if len(terms) == 0 or C.shape[0] == 0:
            rhs = np.zeros_like(values)
        else:
            rhs = (feature(values.reshape(-1, int(d)), terms) @ C[:, :int(d)]).reshape(values.shape)
        per_lag = []
        for lag in (1, 2, 4):
            if lag >= values.shape[1]:
                continue
            left = values[:, :-lag]
            right = values[:, lag:]
            target = (right - left).reshape(-1, int(d))
            if lag == 1:
                prediction = 0.5 * float(dt) * (rhs[:, :-1] + rhs[:, 1:])
            elif lag == 2:
                prediction = float(dt) / 3.0 * (rhs[:, :-2] + 4.0 * rhs[:, 1:-1] + rhs[:, 2:])
            else:
                prediction = float(dt) / 3.0 * (rhs[:, :-4] + 4.0 * rhs[:, 1:-3] + 2.0 * rhs[:, 2:-2] + 4.0 * rhs[:, 3:-1] + rhs[:, 4:])
            prediction = prediction.reshape(-1, int(d))
            scale = np.sqrt(np.mean(target * target, axis=0))
            scale = np.where(np.isfinite(scale) & (scale > np.finfo(float).tiny), scale, 1.0)
            residual = ((prediction - target) / scale[None, :]).reshape(values.shape[0], -1, int(d))
            per_lag.append(np.mean(residual * residual, axis=(1, 2)))
        if not per_lag:
            return np.asarray([], float)
        losses = np.asarray(np.mean(np.column_stack(per_lag), axis=1), float)
        _cache_put(_WINDOW_LOSS_CACHE, key, losses.copy())
        return losses
    except Exception:
        return np.asarray([], float)

def _candidate_flow_map(terms, coefficients, initial, dt, max_substep=0.02):
    state = np.asarray(initial, float).copy()
    substeps = max(1, int(math.ceil(abs(float(dt)) / max(float(max_substep), 1e-12))))
    step = float(dt) / float(substeps)

    def rhs(values):
        if not terms:
            return np.zeros_like(values)
        result = feature_uncached(values, terms) @ coefficients
        result = np.asarray(result, float)
        if not np.all(np.isfinite(result)):
            raise FloatingPointError('non-finite candidate flow')
        return result
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        for _ in range(substeps):
            k1 = rhs(state)
            k2 = rhs(state + 0.5 * step * k1)
            k3 = rhs(state + 0.5 * step * k2)
            k4 = rhs(state + step * k3)
            state = state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return state

def _flow_source_trajectories(source, d):
    if source is None:
        return []
    values = np.asarray(source, float)
    if values.ndim == 2:
        values = values[None, :, :]
    if values.ndim != 3 or values.shape[-1] != int(d):
        return []
    out = []
    for trajectory in values:
        finite = np.all(np.isfinite(trajectory), axis=1)
        trajectory = np.asarray(trajectory[finite], float)
        if trajectory.shape[0] >= 9:
            out.append(trajectory)
    return out

def _public_flow_structure(candidate_row, reference, d):
    (terms, coefficients) = dimensionless_public_export_rhs(list(candidate_row.get('terms', [])), np.asarray(candidate_row.get('C', []), float), reference, int(d))
    coefficients = np.asarray(coefficients, float)[:, :int(d)]
    active_rows = np.flatnonzero(np.any(coefficients != 0.0, axis=1))
    if active_rows.size:
        terms = [terms[int(index)] for index in active_rows]
        coefficients = coefficients[active_rows]
    else:
        terms = []
        coefficients = np.zeros((0, int(d)), float)
    mask = np.asarray(coefficients != 0.0, bool)
    key = tuple(((term_structural_key(term), tuple((int(value) for value in mask[index]))) for (index, term) in enumerate(terms)))
    return (list(terms), coefficients, mask, key)

def _candidate_flow_numerical_evidence_mse_floor(max_substep):
    step = min(0.02, abs(float(max_substep)))
    return max(1024.0 * np.finfo(float).eps, float(step ** 8))

def _candidate_weak_integral_simpson_rows(values, basis, dt, lag):
    values = np.asarray(values, float)
    basis = np.asarray(basis, float)
    lag = int(lag)
    if values.ndim != 2 or basis.ndim != 2 or lag < 2 or (values.shape[0] != basis.shape[0]) or (values.shape[0] <= lag):
        return (np.empty((0, basis.shape[1] if basis.ndim == 2 else 0), float), np.empty((0, values.shape[1] if values.ndim == 2 else 0), float))
    weights = np.ones(lag + 1, float)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    operator_key = (int(values.shape[0]), int(lag))
    operator = _WEAK_SIMPSON_OPERATOR_CACHE.get(operator_key)
    operator_entries = int(values.shape[0] - lag) * int(values.shape[0])
    if operator is None and operator_entries <= 2000000:
        row_count = int(values.shape[0] - lag)
        operator = np.zeros((row_count, int(values.shape[0])), float)
        rows = np.arange(row_count, dtype=int)[:, None]
        columns = rows + np.arange(lag + 1, dtype=int)[None, :]
        operator[rows, columns] = weights[None, :]
        if len(_WEAK_SIMPSON_OPERATOR_CACHE) >= 64:
            for old_key in tuple(_compute_islice(_WEAK_SIMPSON_OPERATOR_CACHE, 8)):
                _WEAK_SIMPSON_OPERATOR_CACHE.pop(old_key, None)
        _WEAK_SIMPSON_OPERATOR_CACHE[operator_key] = operator
    if operator is not None:
        weighted_basis = operator @ basis
    else:
        windows = np.lib.stride_tricks.sliding_window_view(basis, lag + 1, axis=0)
        weighted_basis = windows @ weights
    integrals = float(dt) / 3.0 * weighted_basis
    targets = values[lag:] - values[:-lag]
    finite = np.all(np.isfinite(integrals), axis=1) & np.all(np.isfinite(targets), axis=1)
    return (np.asarray(integrals[finite], float), np.asarray(targets[finite], float))

def _candidate_weak_integral_coefficient_initialization(terms, initial_coefficients, mask, trajectories, dt, d, maximum_lag, cache_term_values=False):
    design_rows = []
    target_rows = []
    used_lags = set()
    trajectory_results = _compute_calls('weak_fitting_evidence_blocks', [
        ('_compute_weak_rows', (trajectory, terms, dt, d, maximum_lag, cache_term_values), {}, False, False)
        for trajectory in trajectories])
    for designs, targets_block, lags, _ in trajectory_results:
        design_rows.extend(designs)
        target_rows.extend(targets_block)
        used_lags.update(lags)
    if not design_rows:
        raise ValueError('no weak-integral equations for candidate support')
    design = np.concatenate(design_rows, axis=0)
    targets = np.concatenate(target_rows, axis=0)
    coefficients = np.asarray(initial_coefficients, float).copy()
    mask = np.asarray(mask, bool)
    output_ranks = [0 for _ in range(int(d))]
    support_groups = {}
    for output_index in range(int(d)):
        active_rows = np.flatnonzero(mask[:, output_index])
        support_groups.setdefault(tuple((int(value) for value in active_rows)), []).append(int(output_index))
    groups = [(support, outputs) for support, outputs in support_groups.items() if support]
    solved = _compute_calls('weak_support_lstsq', [
        ('_compute_weak_support_solve', (design, targets, support, outputs), {}, False, False)
        for support, outputs in groups])
    for (support, output_indices), (solution, rank) in zip(groups, solved):
        active_rows = np.asarray(support, dtype=int)
        for column_index, output_index in enumerate(output_indices):
            output_ranks[int(output_index)] = int(rank)
            output_solution = solution[:, int(column_index)]
            if int(rank) == int(active_rows.size) and np.all(np.isfinite(output_solution)):
                coefficients[active_rows, int(output_index)] = output_solution
    return (coefficients, {'equation_count': int(design.shape[0]), 'used_even_lags': tuple(sorted((int(value) for value in used_lags))), 'output_design_ranks': tuple((int(value) for value in output_ranks))})

def _candidate_weak_integral_validation_bic(terms, initial_coefficients, mask, fitting_trajectories, scoring_trajectories, dt, d, maximum_lag, cache_term_values=False):
    (coefficients, initialization) = _candidate_weak_integral_coefficient_initialization(terms, initial_coefficients, mask, fitting_trajectories, float(dt), int(d), maximum_lag=int(maximum_lag), cache_term_values=bool(cache_term_values))
    residual_rows = []
    all_scoring_states = []
    used_lags = set()
    scoring_results = _compute_calls('weak_scoring_evidence_blocks', [
        ('_compute_weak_scoring_rows', (trajectory, terms, coefficients, dt, d, maximum_lag, cache_term_values), {}, False, False)
        for trajectory in scoring_trajectories])
    for residual_block, values, lags in scoring_results:
        residual_rows.extend(residual_block)
        if values is not None:
            all_scoring_states.append(values)
        used_lags.update(lags)
    if not residual_rows or not all_scoring_states:
        raise ValueError('no held-out weak-integral equations')
    state_scale = np.std(np.concatenate(all_scoring_states, axis=0), axis=0)
    state_scale = np.where(np.isfinite(state_scale) & (state_scale > 1e-12), state_scale, 1.0)
    normalized = np.concatenate(residual_rows, axis=0) / state_scale[None, :]
    residual = normalized.reshape(-1)
    mse = float(np.mean(residual * residual))
    observation_count = max(2, int(residual.size))
    parameter_count = int(np.count_nonzero(mask))
    bic = observation_count * math.log(max(mse, np.finfo(float).tiny)) + parameter_count * math.log(observation_count)
    return {'coefficients': np.asarray(coefficients, float), 'mse': float(mse), 'bic': float(bic), 'observation_count': int(observation_count), 'parameter_count': int(parameter_count), 'used_even_lags': tuple(sorted((int(value) for value in used_lags))), 'initialization': initialization}

def _candidate_flow_observed_start_prescreen(terms, coefficients, mask, trajectories, dt, d, block_steps, max_substep=0.02):
    block_rows = []
    for trajectory in trajectories:
        values = np.asarray(trajectory, float)
        starts = np.arange(0, max(0, values.shape[0] - int(block_steps)), int(block_steps) + 1, dtype=int)
        block_rows.extend((values[int(start):int(start) + int(block_steps) + 1] for start in starts if int(start) + int(block_steps) < values.shape[0]))
    if not block_rows:
        raise ValueError('no complete observed-start prescreen blocks')
    blocks = np.stack(block_rows)
    all_states = np.concatenate([np.asarray(trajectory, float) for trajectory in trajectories], axis=0)
    scale = np.std(all_states, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    predicted = np.asarray(blocks[:, 0, :], float).copy()
    residual_rows = []
    for step_index in range(1, int(block_steps) + 1):
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            predicted = _candidate_flow_map(terms, np.asarray(coefficients, float), predicted, float(dt), max_substep=float(max_substep))
        residual_rows.append(((predicted - blocks[:, step_index, :]) / scale).reshape(-1))
    if not residual_rows:
        raise ValueError('empty observed-start prescreen residual')
    residual = np.concatenate(residual_rows)
    if not np.all(np.isfinite(residual)):
        raise FloatingPointError('non-finite observed-start prescreen')
    safe_square_limit = math.sqrt(np.finfo(float).max / max(1, int(residual.size)))
    if float(np.max(np.abs(residual))) > safe_square_limit:
        raise FloatingPointError('overflow-scale observed-start prescreen')
    mse = float(np.mean(residual * residual))
    observation_count = max(2, int(residual.size))
    parameter_count = int(np.count_nonzero(mask))
    bic = float(observation_count * math.log(max(mse, np.finfo(float).tiny)) + parameter_count * math.log(observation_count))
    return {'bic': float(bic), 'mse': float(mse), 'observation_count': int(observation_count), 'parameter_count': int(parameter_count), 'max_internal_substep': float(max_substep)}

def _candidate_flow_deterministic_ssa_estimate(values):
    values = np.asarray(values, float)
    if values.ndim != 2 or values.shape[0] < 9:
        raise ValueError('insufficient states for deterministic SSA estimate')
    sample_count = int(values.shape[0])
    window = min(24, max(8, sample_count // 3), sample_count - 1)
    column_count = int(sample_count - window + 1)
    estimate = np.empty_like(values)
    for coordinate in range(values.shape[1]):
        hankel = np.column_stack([values[start:start + window, coordinate] for start in range(column_count)])
        (left, singular, right) = np.linalg.svd(hankel, full_matrices=False)
        aspect = float(min(window, column_count) / max(window, column_count))
        optimal_hard_threshold = 0.56 * aspect ** 3 - 0.95 * aspect ** 2 + 1.82 * aspect + 1.43
        threshold = optimal_hard_threshold * float(np.median(singular))
        rank = max(1, int(np.count_nonzero(singular > threshold)))
        reconstructed = left[:, :rank] * singular[None, :rank] @ right[:rank]
        sums = np.zeros(sample_count, float)
        counts = np.zeros(sample_count, float)
        for column in range(column_count):
            sums[column:column + window] += reconstructed[:, column]
            counts[column:column + window] += 1.0
        estimate[:, coordinate] = sums / np.maximum(counts, 1.0)
    return estimate

def _candidate_flow_compact_weak_scaled_solve(design, target, support):
    if not support:
        return np.asarray([], float)
    active = np.asarray(support, int)
    matrix = np.asarray(design[:, active], float)
    column_scale = np.sqrt(np.mean(matrix * matrix, axis=0))
    column_scale = np.where(np.isfinite(column_scale) & (column_scale > 1e-12), column_scale, 1.0)
    normalized = matrix / column_scale[None, :]
    (solution, _, rank, _) = np.linalg.lstsq(normalized, np.asarray(target, float), rcond=None)
    if int(rank) != len(support) or not np.all(np.isfinite(solution)):
        raise np.linalg.LinAlgError('rank deficient compact weak support')
    return np.asarray(solution, float) / column_scale

def _candidate_flow_compact_weak_support_score(folds, support, output):
    support = tuple((int(value) for value in support))
    cell_losses = []
    for (heldout_index, heldout) in enumerate(folds):
        fitting = [fold for (index, fold) in enumerate(folds) if int(index) != int(heldout_index)]
        design = np.vstack([fold['design'] for fold in fitting])
        target = np.vstack([fold['targets'] for fold in fitting])[:, int(output)]
        try:
            coefficients = _candidate_flow_compact_weak_scaled_solve(design, target, support)
        except np.linalg.LinAlgError:
            return None
        score_target = heldout['targets'][:, int(output)]
        prediction = heldout['design'][:, support] @ coefficients if support else np.zeros_like(score_target)
        for group in sorted(set(heldout['groups'])):
            group_mask = np.asarray([item == group for item in heldout['groups']], bool)
            residual = prediction[group_mask] - score_target[group_mask]
            null_energy = float(np.mean(score_target[group_mask] ** 2))
            loss = float(np.mean(residual * residual)) / max(null_energy, np.finfo(float).tiny)
            cell_losses.append(max(loss, np.finfo(float).tiny))
    if not cell_losses:
        return None
    cell_losses = np.asarray(cell_losses, float)
    evidence_units = int(cell_losses.size)
    criterion = float(np.mean(np.log(cell_losses))) + float(len(support) * math.log(max(2, evidence_units)) / evidence_units)
    return {'criterion': float(criterion), 'cell_losses': cell_losses, 'median_loss': float(np.median(cell_losses)), 'improves_null_fraction': float(np.mean(cell_losses < 1.0)), 'evidence_units': int(evidence_units)}

def _candidate_flow_coefficient_parameterization(initial_coefficients, mask, coefficient_ties=None):
    initial_coefficients = np.asarray(initial_coefficients, float)
    mask = np.asarray(mask, bool)
    active = np.argwhere(mask)
    tie_lookup = {}
    for record in tuple(coefficient_ties or ()):
        if len(record) != 4:
            raise ValueError('coefficient tie must be row,output,group,multiplier')
        (row, output, group, multiplier) = record
        key = (int(row), int(output))
        multiplier = float(multiplier)
        if key in tie_lookup or not np.isfinite(multiplier) or multiplier == 0.0 or (int(row) < 0) or (int(row) >= mask.shape[0]) or (int(output) < 0) or (int(output) >= mask.shape[1]) or (not bool(mask[int(row), int(output)])):
            raise ValueError('invalid coefficient tie entry')
        tie_lookup[key] = (str(group), multiplier)
    group_lookup = {}
    group_indices = []
    multipliers = []
    member_values = []
    for (row, output) in active:
        key = (int(row), int(output))
        tied = tie_lookup.get(key)
        if tied is None:
            group_key = ('free', int(row), int(output))
            multiplier = 1.0
        else:
            group_key = ('tied', str(tied[0]))
            multiplier = float(tied[1])
        group_index = group_lookup.get(group_key)
        if group_index is None:
            group_index = len(group_lookup)
            group_lookup[group_key] = int(group_index)
            member_values.append([])
        group_indices.append(int(group_index))
        multipliers.append(float(multiplier))
        value = float(initial_coefficients[int(row), int(output)])
        if np.isfinite(value):
            member_values[int(group_index)].append(value / multiplier)
    parameter_start = np.asarray([float(np.mean(values)) if values else 0.0 for values in member_values], float)
    return (np.asarray(active, int), np.asarray(group_indices, int), np.asarray(multipliers, float), parameter_start)

def _candidate_flow_state_only_residual(terms, coefficients, latent_parameters, blocks, scale, dt, block_steps, max_substep, tangent_width):
    blocks = np.asarray(blocks, float)
    latent_parameters = np.asarray(latent_parameters, float)
    coefficients = np.asarray(coefficients, float)
    scale = np.asarray(scale, float)
    block_count = int(blocks.shape[0])
    dimension = int(blocks.shape[2])
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / float(max_substep))))
    internal_step = float(dt) / float(internal_steps)
    parallel_ranges = _flow_internal_parallel_ranges(block_count, dimension, int(tangent_width))

    def integrate_range(bounds):
        (range_start, range_stop) = bounds
        local_blocks = blocks[int(range_start):int(range_stop)]
        predicted = latent_parameters[int(range_start):int(range_stop)].copy()
        local_residual_rows = [(predicted - local_blocks[:, 0]) / scale]

        def rhs(values):
            basis = _feature_values_for_state_flow_uncached(values, terms)
            return np.asarray(basis, float) @ coefficients

        for observed_step in range(1, int(block_steps) + 1):
            for _ in range(internal_steps):
                k1 = rhs(predicted)
                k2 = rhs(predicted + 0.5 * internal_step * k1)
                k3 = rhs(predicted + 0.5 * internal_step * k2)
                k4 = rhs(predicted + internal_step * k3)
                predicted += internal_step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            local_residual_rows.append((predicted - local_blocks[:, int(observed_step)]) / scale)
        return local_residual_rows

    if len(parallel_ranges) == 1:
        integrated_ranges = [integrate_range(parallel_ranges[0])]
    else:
        integrated_ranges = _compute_thread_map('flow_initial_residual_blocks', integrate_range, parallel_ranges, len(parallel_ranges))
    return np.concatenate([
        np.concatenate([rows[int(observed_step)] for rows in integrated_ranges], axis=0).reshape(-1)
        for observed_step in range(int(block_steps) + 1)
    ])

@_single_blas_thread
def _latent_block_candidate_flow_fit(terms, initial_coefficients, mask, trajectories, dt, d, block_steps=8, max_substep=0.02, max_nfev=60, stability_bounded=False, coefficient_ties=None):
    block_rows = []
    for trajectory in trajectories:
        starts = np.arange(0, max(0, trajectory.shape[0] - int(block_steps)), int(block_steps) + 1, dtype=int)
        block_rows.extend((trajectory[start:start + int(block_steps) + 1] for start in starts if start + int(block_steps) < trajectory.shape[0]))
    if not block_rows:
        raise ValueError('no complete candidate-flow blocks')
    blocks = np.stack(block_rows)
    all_states = np.concatenate(trajectories, axis=0)
    scale = np.std(all_states, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    coefficient_ties = tuple(coefficient_ties or ())
    if coefficient_ties:
        (active, active_group_indices, active_multipliers, coefficient_start) = _candidate_flow_coefficient_parameterization(initial_coefficients, mask, coefficient_ties)
    else:
        active = np.argwhere(np.asarray(mask, bool))
        active_group_indices = np.arange(active.shape[0], dtype=int)
        active_multipliers = np.ones(active.shape[0], float)
        coefficient_start = np.asarray([initial_coefficients[int(row), int(output)] for (row, output) in active], float)
    coefficient_parameter_count = int(coefficient_start.size)
    active_rows = np.asarray(active[:, 0], int) if active.size else np.empty(0, int)
    active_outputs = np.asarray(active[:, 1], int) if active.size else np.empty(0, int)
    forcing_pairs_are_unique = len(set(zip(active_outputs.tolist(), active_group_indices.tolist()))) == int(active.shape[0])

    def unpack(values):
        coefficients = np.zeros((len(terms), int(d)), float)
        if coefficient_ties:
            for (active_index, (row, output)) in enumerate(active):
                coefficients[int(row), int(output)] = float(active_multipliers[int(active_index)] * values[active_group_indices[int(active_index)]])
        else:
            for (value, (row, output)) in zip(values, active):
                coefficients[int(row), int(output)] = float(value)
        return coefficients
    coefficient_start = np.where(np.isfinite(coefficient_start), coefficient_start, 0.0)
    weak_integral_coefficients = None
    weak_integral_diagnostics = None
    try:
        (weak_integral_coefficients, weak_integral_diagnostics) = _candidate_weak_integral_coefficient_initialization(terms, initial_coefficients, mask, trajectories, float(dt), int(d), maximum_lag=int(block_steps))
    except Exception as exc:
        weak_integral_diagnostics = {}
    latent_start = blocks[:, 0, :].reshape(-1)
    start = np.concatenate((coefficient_start, latent_start))
    lower_bounds = np.full(start.size, -np.inf, float)
    upper_bounds = np.full(start.size, np.inf, float)
    if stability_bounded and active.shape[0]:
        term_values = feature_uncached(all_states, terms)
        term_scale = np.sqrt(np.mean(np.asarray(term_values, float) ** 2, axis=0))
        term_scale = np.where(np.isfinite(term_scale) & (term_scale > 1e-12), term_scale, 1.0)
        stability_radius = 2.5
        coefficient_limit = np.asarray([stability_radius * float(scale[int(output)]) / (float(term_scale[int(row)]) * max(float(max_substep), 1e-12)) for (row, output) in active], float)
        coefficient_limit = np.where(np.isfinite(coefficient_limit) & (coefficient_limit > 0.0), coefficient_limit, 1.0)
        parameter_limit = np.full(coefficient_parameter_count, np.inf, float)
        for (active_index, group_index) in enumerate(active_group_indices):
            parameter_limit[int(group_index)] = min(float(parameter_limit[int(group_index)]), float(coefficient_limit[int(active_index)]) / abs(float(active_multipliers[int(active_index)])))
        parameter_limit = np.where(np.isfinite(parameter_limit) & (parameter_limit > 0.0), parameter_limit, 1.0)
        lower_bounds[:coefficient_parameter_count] = -parameter_limit
        upper_bounds[:coefficient_parameter_count] = parameter_limit
        start[:coefficient_parameter_count] = np.clip(start[:coefficient_parameter_count], lower_bounds[:coefficient_parameter_count], upper_bounds[:coefficient_parameter_count])
    if stability_bounded and latent_start.size:
        latent_lower_coordinate = np.min(all_states, axis=0) - scale
        latent_upper_coordinate = np.max(all_states, axis=0) + scale
        latent_lower = np.tile(latent_lower_coordinate, int(blocks.shape[0]))
        latent_upper = np.tile(latent_upper_coordinate, int(blocks.shape[0]))
        lower_bounds[coefficient_parameter_count:] = latent_lower
        upper_bounds[coefficient_parameter_count:] = latent_upper
        start[coefficient_parameter_count:] = np.clip(start[coefficient_parameter_count:], latent_lower, latent_upper)
    invalid_residual_magnitude = 1000000.0
    block_count = int(blocks.shape[0])
    initial_row_count = int(block_count * int(d))
    initial_csr_indptr = np.arange(0, initial_row_count * int(d) + 1, int(d), dtype=np.int64)
    initial_csr_indices = (
        np.repeat(np.arange(block_count, dtype=np.int64), int(d) * int(d)) * int(d)
        + np.tile(np.arange(int(d), dtype=np.int64), initial_row_count)
    )
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / float(max_substep))))
    internal_step = float(dt) / float(internal_steps)
    evaluation_cache = {'key': None, 'residual': None, 'jacobian': None}

    affine_descriptions = tuple(affine_form(term) for term in terms)
    matrix_free_affine = bool(
        stability_bounded
        and coefficient_parameter_count
        and all(description is not None for description in affine_descriptions)
    )
    if matrix_free_affine:
        affine_constants = np.asarray(
            [float(description[1]) for description in affine_descriptions],
            float,
        )
        affine_weights = np.zeros((len(terms), int(d)), float)
        for (term_index, description) in enumerate(affine_descriptions):
            for (coordinate, value) in description[0].items():
                affine_weights[int(term_index), int(coordinate)] = float(value)

        def affine_basis(values):
            return np.asarray(values, float) @ affine_weights.T + affine_constants[None, :]

        def unpack_direction(values):
            direction = np.zeros((len(terms), int(d)), float)
            direction[active_rows, active_outputs] = (
                active_multipliers * np.asarray(values, float)[active_group_indices]
            )
            return direction

        def pack_coefficient_gradient(matrix):
            gradient = np.zeros(coefficient_parameter_count, float)
            np.add.at(
                gradient,
                active_group_indices,
                active_multipliers * np.asarray(matrix, float)[active_rows, active_outputs],
            )
            return gradient

        def matrix_free_affine_evaluate(coefficients, latent_parameters):
            coefficients = np.asarray(coefficients, float)
            predicted = np.asarray(latent_parameters, float).copy()
            state_jacobian = (affine_weights.T @ coefficients).T
            residual_rows = [(predicted - blocks[:, 0]) / scale]
            step_tape = []
            for observed_step in range(1, int(block_steps) + 1):
                for _ in range(internal_steps):
                    basis1 = affine_basis(predicted)
                    k1 = basis1 @ coefficients
                    stage2 = predicted + 0.5 * internal_step * k1
                    basis2 = affine_basis(stage2)
                    k2 = basis2 @ coefficients
                    stage3 = predicted + 0.5 * internal_step * k2
                    basis3 = affine_basis(stage3)
                    k3 = basis3 @ coefficients
                    stage4 = predicted + internal_step * k3
                    basis4 = affine_basis(stage4)
                    k4 = basis4 @ coefficients
                    predicted += internal_step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
                    step_tape.append((basis1, basis2, basis3, basis4))
                residual_rows.append((predicted - blocks[:, int(observed_step)]) / scale)
            values = np.concatenate([row.reshape(-1) for row in residual_rows])
            def tangent_rhs(state_direction, basis, coefficient_direction):
                return state_direction @ state_jacobian.T + basis @ coefficient_direction

            def matvec(direction):
                direction = np.asarray(direction, float).reshape(-1)
                coefficient_direction = unpack_direction(direction[:coefficient_parameter_count])
                state_direction = direction[coefficient_parameter_count:].reshape(block_count, int(d)).copy()
                rows = [(state_direction / scale).reshape(-1)]
                tape_index = 0
                for _ in range(1, int(block_steps) + 1):
                    for _ in range(internal_steps):
                        (basis1, basis2, basis3, basis4) = step_tape[int(tape_index)]
                        tape_index += 1
                        k1 = tangent_rhs(state_direction, basis1, coefficient_direction)
                        k2 = tangent_rhs(state_direction + 0.5 * internal_step * k1, basis2, coefficient_direction)
                        k3 = tangent_rhs(state_direction + 0.5 * internal_step * k2, basis3, coefficient_direction)
                        k4 = tangent_rhs(state_direction + internal_step * k3, basis4, coefficient_direction)
                        state_direction += internal_step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
                    rows.append((state_direction / scale).reshape(-1))
                return np.concatenate(rows)

            def rmatvec(weights):
                weights = np.asarray(weights, float).reshape(int(block_steps) + 1, block_count, int(d))
                state_adjoint = weights[-1] / scale
                coefficient_gradient = np.zeros((len(terms), int(d)), float)

                def reverse_rhs(basis, output_adjoint):
                    nonlocal coefficient_gradient
                    coefficient_gradient += basis.T @ output_adjoint
                    return output_adjoint @ state_jacobian

                for observed_step in range(int(block_steps), 0, -1):
                    for internal_index in range(internal_steps - 1, -1, -1):
                        tape_index = (int(observed_step) - 1) * internal_steps + int(internal_index)
                        (basis1, basis2, basis3, basis4) = step_tape[int(tape_index)]
                        next_adjoint = state_adjoint
                        state_adjoint = next_adjoint.copy()
                        k1_adjoint = (internal_step / 6.0) * next_adjoint
                        k2_adjoint = (internal_step / 3.0) * next_adjoint
                        k3_adjoint = (internal_step / 3.0) * next_adjoint
                        k4_adjoint = (internal_step / 6.0) * next_adjoint
                        stage4_adjoint = reverse_rhs(basis4, k4_adjoint)
                        state_adjoint += stage4_adjoint
                        k3_adjoint += internal_step * stage4_adjoint
                        stage3_adjoint = reverse_rhs(basis3, k3_adjoint)
                        state_adjoint += stage3_adjoint
                        k2_adjoint += 0.5 * internal_step * stage3_adjoint
                        stage2_adjoint = reverse_rhs(basis2, k2_adjoint)
                        state_adjoint += stage2_adjoint
                        k1_adjoint += 0.5 * internal_step * stage2_adjoint
                        state_adjoint += reverse_rhs(basis1, k1_adjoint)
                    state_adjoint += weights[int(observed_step) - 1] / scale
                return np.concatenate((
                    pack_coefficient_gradient(coefficient_gradient),
                    state_adjoint.reshape(-1),
                ))

            operator = LinearOperator(
                shape=(int(values.size), int(start.size)),
                matvec=matvec,
                rmatvec=rmatvec,
                dtype=float,
            )
            return (values, operator)

    explicit_coefficient_jacobian_bytes = int(
        (int(block_steps) + 1)
        * block_count
        * int(d)
        * coefficient_parameter_count
        * np.dtype(float).itemsize
    )
    matrix_free_nonlinear = bool(
        coefficient_parameter_count
        and not matrix_free_affine
        and explicit_coefficient_jacobian_bytes
        >= _MATRIX_FREE_NONLINEAR_JACOBIAN_MIN_BYTES
    )
    if matrix_free_nonlinear:
        def nonlinear_unpack_direction(values):
            direction = np.zeros((len(terms), int(d)), float)
            direction[active_rows, active_outputs] = (
                active_multipliers * np.asarray(values, float)[active_group_indices]
            )
            return direction

        def nonlinear_pack_coefficient_gradient(matrix):
            gradient = np.zeros(coefficient_parameter_count, float)
            np.add.at(
                gradient,
                active_group_indices,
                active_multipliers * np.asarray(matrix, float)[active_rows, active_outputs],
            )
            return gradient

        def matrix_free_nonlinear_evaluate(coefficients, latent_parameters):
            coefficients = np.asarray(coefficients, float)
            predicted = np.asarray(latent_parameters, float).copy()
            residual_rows = [(predicted - blocks[:, 0]) / scale]
            step_tape = []

            def nonlinear_stage(values):
                (basis, basis_jacobian) = _feature_with_state_jacobian_uncached(
                    values, terms, int(d)
                )
                basis = np.asarray(basis, float)
                state_jacobian = (
                    basis_jacobian.transpose(0, 2, 1).reshape(-1, len(terms))
                    @ coefficients
                ).reshape(block_count, int(d), int(d)).transpose(0, 2, 1)
                return (basis, state_jacobian, basis @ coefficients)

            for observed_step in range(1, int(block_steps) + 1):
                for _ in range(internal_steps):
                    (basis1, state_jacobian1, k1) = nonlinear_stage(predicted)
                    (basis2, state_jacobian2, k2) = nonlinear_stage(
                        predicted + 0.5 * internal_step * k1
                    )
                    (basis3, state_jacobian3, k3) = nonlinear_stage(
                        predicted + 0.5 * internal_step * k2
                    )
                    (basis4, state_jacobian4, k4) = nonlinear_stage(
                        predicted + internal_step * k3
                    )
                    predicted += internal_step * (
                        k1 + 2.0 * k2 + 2.0 * k3 + k4
                    ) / 6.0
                    step_tape.append((
                        (basis1, state_jacobian1),
                        (basis2, state_jacobian2),
                        (basis3, state_jacobian3),
                        (basis4, state_jacobian4),
                    ))
                residual_rows.append((predicted - blocks[:, int(observed_step)]) / scale)
            values = np.concatenate([row.reshape(-1) for row in residual_rows])

            def tangent_rhs(state_direction, basis, state_jacobian, coefficient_direction):
                return (
                    np.einsum('bij,bj->bi', state_jacobian, state_direction, optimize=True)
                    + basis @ coefficient_direction
                )

            def matvec(direction):
                direction = np.asarray(direction, float).reshape(-1)
                coefficient_direction = nonlinear_unpack_direction(
                    direction[:coefficient_parameter_count]
                )
                state_direction = direction[coefficient_parameter_count:].reshape(
                    block_count, int(d)
                ).copy()
                rows = [(state_direction / scale).reshape(-1)]
                tape_index = 0
                for _ in range(1, int(block_steps) + 1):
                    for _ in range(internal_steps):
                        stage_tape = step_tape[int(tape_index)]
                        tape_index += 1
                        (basis1, state_jacobian1) = stage_tape[0]
                        (basis2, state_jacobian2) = stage_tape[1]
                        (basis3, state_jacobian3) = stage_tape[2]
                        (basis4, state_jacobian4) = stage_tape[3]
                        k1 = tangent_rhs(
                            state_direction, basis1, state_jacobian1, coefficient_direction
                        )
                        k2 = tangent_rhs(
                            state_direction + 0.5 * internal_step * k1,
                            basis2,
                            state_jacobian2,
                            coefficient_direction,
                        )
                        k3 = tangent_rhs(
                            state_direction + 0.5 * internal_step * k2,
                            basis3,
                            state_jacobian3,
                            coefficient_direction,
                        )
                        k4 = tangent_rhs(
                            state_direction + internal_step * k3,
                            basis4,
                            state_jacobian4,
                            coefficient_direction,
                        )
                        state_direction += internal_step * (
                            k1 + 2.0 * k2 + 2.0 * k3 + k4
                        ) / 6.0
                    rows.append((state_direction / scale).reshape(-1))
                return np.concatenate(rows)

            def rmatvec(weights):
                weights = np.asarray(weights, float).reshape(
                    int(block_steps) + 1, block_count, int(d)
                )
                state_adjoint = weights[-1] / scale
                coefficient_gradient = np.zeros((len(terms), int(d)), float)

                def reverse_rhs(basis, state_jacobian, output_adjoint):
                    nonlocal coefficient_gradient
                    coefficient_gradient += basis.T @ output_adjoint
                    return np.einsum(
                        'bji,bj->bi', state_jacobian, output_adjoint, optimize=True
                    )

                for observed_step in range(int(block_steps), 0, -1):
                    for internal_index in range(internal_steps - 1, -1, -1):
                        tape_index = (
                            (int(observed_step) - 1) * internal_steps
                            + int(internal_index)
                        )
                        stage_tape = step_tape[int(tape_index)]
                        (basis1, state_jacobian1) = stage_tape[0]
                        (basis2, state_jacobian2) = stage_tape[1]
                        (basis3, state_jacobian3) = stage_tape[2]
                        (basis4, state_jacobian4) = stage_tape[3]
                        next_adjoint = state_adjoint
                        state_adjoint = next_adjoint.copy()
                        k1_adjoint = (internal_step / 6.0) * next_adjoint
                        k2_adjoint = (internal_step / 3.0) * next_adjoint
                        k3_adjoint = (internal_step / 3.0) * next_adjoint
                        k4_adjoint = (internal_step / 6.0) * next_adjoint
                        stage4_adjoint = reverse_rhs(
                            basis4, state_jacobian4, k4_adjoint
                        )
                        state_adjoint += stage4_adjoint
                        k3_adjoint += internal_step * stage4_adjoint
                        stage3_adjoint = reverse_rhs(
                            basis3, state_jacobian3, k3_adjoint
                        )
                        state_adjoint += stage3_adjoint
                        k2_adjoint += 0.5 * internal_step * stage3_adjoint
                        stage2_adjoint = reverse_rhs(
                            basis2, state_jacobian2, k2_adjoint
                        )
                        state_adjoint += stage2_adjoint
                        k1_adjoint += 0.5 * internal_step * stage2_adjoint
                        state_adjoint += reverse_rhs(
                            basis1, state_jacobian1, k1_adjoint
                        )
                    state_adjoint += weights[int(observed_step) - 1] / scale
                return np.concatenate((
                    nonlinear_pack_coefficient_gradient(coefficient_gradient),
                    state_adjoint.reshape(-1),
                ))

            def rmatmat(weight_matrix):
                weight_matrix = np.asarray(weight_matrix, float)
                if weight_matrix.ndim == 1:
                    return rmatvec(weight_matrix).reshape(-1, 1)
                direction_count = int(weight_matrix.shape[1])
                weights = weight_matrix.reshape(
                    int(block_steps) + 1, block_count, int(d), direction_count
                )
                state_adjoint = weights[-1] / scale[None, :, None]
                coefficient_gradient = np.zeros(
                    (len(terms), int(d), direction_count), float
                )

                def reverse_rhs_matrix(basis, state_jacobian, output_adjoint):
                    nonlocal coefficient_gradient
                    coefficient_gradient += np.einsum(
                        'bt,bdk->tdk', basis, output_adjoint, optimize=True
                    )
                    return np.einsum(
                        'bji,bjk->bik', state_jacobian, output_adjoint, optimize=True
                    )

                for observed_step in range(int(block_steps), 0, -1):
                    for internal_index in range(internal_steps - 1, -1, -1):
                        tape_index = (
                            (int(observed_step) - 1) * internal_steps
                            + int(internal_index)
                        )
                        stage_tape = step_tape[int(tape_index)]
                        (basis1, state_jacobian1) = stage_tape[0]
                        (basis2, state_jacobian2) = stage_tape[1]
                        (basis3, state_jacobian3) = stage_tape[2]
                        (basis4, state_jacobian4) = stage_tape[3]
                        next_adjoint = state_adjoint
                        state_adjoint = next_adjoint.copy()
                        k1_adjoint = (internal_step / 6.0) * next_adjoint
                        k2_adjoint = (internal_step / 3.0) * next_adjoint
                        k3_adjoint = (internal_step / 3.0) * next_adjoint
                        k4_adjoint = (internal_step / 6.0) * next_adjoint
                        stage4_adjoint = reverse_rhs_matrix(
                            basis4, state_jacobian4, k4_adjoint
                        )
                        state_adjoint += stage4_adjoint
                        k3_adjoint += internal_step * stage4_adjoint
                        stage3_adjoint = reverse_rhs_matrix(
                            basis3, state_jacobian3, k3_adjoint
                        )
                        state_adjoint += stage3_adjoint
                        k2_adjoint += 0.5 * internal_step * stage3_adjoint
                        stage2_adjoint = reverse_rhs_matrix(
                            basis2, state_jacobian2, k2_adjoint
                        )
                        state_adjoint += stage2_adjoint
                        k1_adjoint += 0.5 * internal_step * stage2_adjoint
                        state_adjoint += reverse_rhs_matrix(
                            basis1, state_jacobian1, k1_adjoint
                        )
                    state_adjoint += (
                        weights[int(observed_step) - 1] / scale[None, :, None]
                    )
                packed_gradient = np.zeros(
                    (coefficient_parameter_count, direction_count), float
                )
                np.add.at(
                    packed_gradient,
                    active_group_indices,
                    active_multipliers[:, None]
                    * coefficient_gradient[active_rows, active_outputs, :],
                )
                return np.concatenate((
                    packed_gradient,
                    state_adjoint.reshape(-1, direction_count),
                ), axis=0)

            operator = LinearOperator(
                shape=(int(values.size), int(start.size)),
                matvec=matvec,
                rmatvec=rmatvec,
                rmatmat=rmatmat,
                dtype=float,
            )
            return (values, operator)

    def variational_evaluate(parameters):
        parameters = np.asarray(parameters, float)
        cache_key = parameters.tobytes()
        if evaluation_cache['key'] == cache_key:
            return (evaluation_cache['residual'], evaluation_cache['jacobian'])
        if matrix_free_affine:
            try:
                coefficient_values = parameters[:coefficient_parameter_count]
                coefficients = unpack(coefficient_values)
                latent_parameters = parameters[coefficient_parameter_count:].reshape(block_count, int(d))
                (values, sparse_jacobian) = matrix_free_affine_evaluate(coefficients, latent_parameters)
                if not np.all(np.isfinite(values)) or float(np.max(np.abs(values), initial=0.0)) >= invalid_residual_magnitude:
                    raise FloatingPointError('non-finite or overflow-scale matrix-free flow residual')
            except Exception:
                values = np.full(blocks.size, invalid_residual_magnitude, float)
                sparse_jacobian = LinearOperator(
                    shape=(int(blocks.size), int(start.size)),
                    matvec=lambda vector: np.zeros(int(blocks.size), float),
                    rmatvec=lambda vector: np.zeros(int(start.size), float),
                    dtype=float,
                )
            evaluation_cache.update({'key': cache_key, 'residual': values, 'jacobian': sparse_jacobian})
            return (values, sparse_jacobian)
        if matrix_free_nonlinear:
            try:
                coefficient_values = parameters[:coefficient_parameter_count]
                coefficients = unpack(coefficient_values)
                latent_parameters = parameters[coefficient_parameter_count:].reshape(block_count, int(d))
                (values, sparse_jacobian) = matrix_free_nonlinear_evaluate(
                    coefficients, latent_parameters
                )
                if not np.all(np.isfinite(values)) or float(np.max(np.abs(values), initial=0.0)) >= invalid_residual_magnitude:
                    raise FloatingPointError('non-finite or overflow-scale matrix-free nonlinear flow residual')
            except Exception:
                values = np.full(blocks.size, invalid_residual_magnitude, float)
                sparse_jacobian = LinearOperator(
                    shape=(int(blocks.size), int(start.size)),
                    matvec=lambda vector: np.zeros(int(blocks.size), float),
                    rmatvec=lambda vector: np.zeros(int(start.size), float),
                    dtype=float,
                )
            evaluation_cache.update({'key': cache_key, 'residual': values, 'jacobian': sparse_jacobian})
            return (values, sparse_jacobian)
        try:
            coefficient_values = parameters[:coefficient_parameter_count]
            coefficients = unpack(coefficient_values)
            latent_parameters = parameters[coefficient_parameter_count:].reshape(block_count, int(d))
            parallel_ranges = _flow_internal_parallel_ranges(block_count, int(d), coefficient_parameter_count)

            def integrate_range(bounds):
                (range_start, range_stop) = bounds
                local_blocks = blocks[int(range_start):int(range_stop)]
                local_count = int(range_stop) - int(range_start)
                predicted = latent_parameters[int(range_start):int(range_stop)].copy()
                coefficient_sensitivity = np.zeros((local_count, int(d), coefficient_parameter_count), float)
                initial_sensitivity = np.broadcast_to(np.eye(int(d), dtype=float), (local_count, int(d), int(d))).copy()
                local_residual_rows = []
                local_coefficient_rows = []
                local_initial_rows = []

                def record_local(observed_step):
                    local_residual_rows.append((predicted - local_blocks[:, int(observed_step)]) / scale)
                    local_coefficient_rows.append(coefficient_sensitivity / scale[None, :, None])
                    local_initial_rows.append(initial_sensitivity / scale[None, :, None])

                def augmented_rhs(values, coefficient_tangent, initial_tangent):
                    (basis, basis_jacobian) = _feature_with_state_jacobian_uncached(values, terms, int(d))
                    field = np.asarray(basis, float) @ coefficients
                    state_jacobian = (basis_jacobian.transpose(0, 2, 1).reshape(-1, len(terms)) @ coefficients).reshape(local_count, int(d), int(d)).transpose(0, 2, 1)
                    coefficient_rate = np.matmul(state_jacobian, coefficient_tangent)
                    if forcing_pairs_are_unique:
                        coefficient_rate[:, active_outputs, active_group_indices] += basis[:, active_rows] * active_multipliers[None, :]
                    else:
                        for active_index in range(int(active.shape[0])):
                            coefficient_rate[:, int(active_outputs[active_index]), int(active_group_indices[active_index])] += float(active_multipliers[active_index]) * basis[:, int(active_rows[active_index])]
                    initial_rate = np.matmul(state_jacobian, initial_tangent)
                    return (field, coefficient_rate, initial_rate)

                record_local(0)
                for observed_step in range(1, int(block_steps) + 1):
                    for _ in range(internal_steps):
                        (k1x, k1c, k1i) = augmented_rhs(predicted, coefficient_sensitivity, initial_sensitivity)
                        (k2x, k2c, k2i) = augmented_rhs(predicted + 0.5 * internal_step * k1x, coefficient_sensitivity + 0.5 * internal_step * k1c, initial_sensitivity + 0.5 * internal_step * k1i)
                        (k3x, k3c, k3i) = augmented_rhs(predicted + 0.5 * internal_step * k2x, coefficient_sensitivity + 0.5 * internal_step * k2c, initial_sensitivity + 0.5 * internal_step * k2i)
                        (k4x, k4c, k4i) = augmented_rhs(predicted + internal_step * k3x, coefficient_sensitivity + internal_step * k3c, initial_sensitivity + internal_step * k3i)
                        predicted += internal_step * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0
                        coefficient_sensitivity += internal_step * (k1c + 2.0 * k2c + 2.0 * k3c + k4c) / 6.0
                        initial_sensitivity += internal_step * (k1i + 2.0 * k2i + 2.0 * k3i + k4i) / 6.0
                    record_local(observed_step)
                return (local_residual_rows, local_coefficient_rows, local_initial_rows)

            if len(parallel_ranges) == 1:
                integrated_ranges = [integrate_range(parallel_ranges[0])]
            else:
                integrated_ranges = _compute_thread_map('flow_variational_blocks', integrate_range, parallel_ranges, len(parallel_ranges))
            residual_rows = []
            jacobian_rows = []
            for observed_step in range(int(block_steps) + 1):
                residual_rows.append(np.concatenate([row[0][int(observed_step)] for row in integrated_ranges], axis=0).reshape(-1))
                if coefficient_parameter_count:
                    normalized_coefficient = np.concatenate([row[1][int(observed_step)] for row in integrated_ranges], axis=0)
                    coefficient_block = csr_matrix(normalized_coefficient.reshape(block_count * int(d), -1))
                else:
                    coefficient_block = csr_matrix((block_count * int(d), 0), dtype=float)
                normalized_initial = np.concatenate([row[2][int(observed_step)] for row in integrated_ranges], axis=0)
                initial_block = csr_matrix(
                    (
                        np.ascontiguousarray(normalized_initial).reshape(-1),
                        initial_csr_indices,
                        initial_csr_indptr,
                    ),
                    shape=(initial_row_count, initial_row_count),
                    copy=False,
                )
                jacobian_rows.append(sparse_hstack((coefficient_block, initial_block), format='csr'))
            values = np.concatenate(residual_rows)
            sparse_jacobian = sparse_vstack(jacobian_rows, format='csr')
            if not np.all(np.isfinite(values)) or not np.all(np.isfinite(sparse_jacobian.data)) or float(np.max(np.abs(values), initial=0.0)) >= invalid_residual_magnitude:
                raise FloatingPointError('non-finite or overflow-scale variational flow residual')
        except Exception:
            values = np.full(blocks.size, invalid_residual_magnitude, float)
            sparse_jacobian = csr_matrix((int(blocks.size), int(start.size)), dtype=float)
        evaluation_cache.update({'key': cache_key, 'residual': values, 'jacobian': sparse_jacobian})
        return (values, sparse_jacobian)

    def residual(parameters):
        return variational_evaluate(parameters)[0]

    def variational_jacobian(parameters):
        return _parallel_flow_sparse_operator(variational_evaluate(parameters)[1], stability_bounded)

    def optimize(values):
        operator_jacobian = bool(matrix_free_affine or matrix_free_nonlinear)
        if operator_jacobian and not stability_bounded:
            initial_operator = variational_jacobian(values)
            probe_count = min(8, int(initial_operator.shape[0]))
            generator = np.random.RandomState(0)
            signs = generator.randint(
                0, 2, size=(int(probe_count), int(initial_operator.shape[0]))
            ).astype(float).T
            signs *= 2.0
            signs -= 1.0
            transpose_products = np.asarray(initial_operator.rmatmat(signs), float)
            scale_squared = np.sum(transpose_products * transpose_products, axis=1)
            scale_inverse = np.sqrt(scale_squared / float(probe_count))
            scale_inverse = np.where(
                np.isfinite(scale_inverse) & (scale_inverse > np.finfo(float).tiny),
                scale_inverse,
                1.0,
            )
            solver_scale = 1.0 / scale_inverse
        else:
            solver_scale = 1.0 if stability_bounded else 'jac'
        optimization = least_squares(residual, values, method='trf', jac=variational_jacobian, x_scale=solver_scale, loss='linear', max_nfev=int(max_nfev), bounds=(lower_bounds, upper_bounds))
        fitted = residual(optimization.x)
        fitted_mse = float(np.mean(fitted * fitted))
        if not np.isfinite(fitted_mse):
            raise FloatingPointError('non-finite candidate-flow optimum')
        return (optimization, fitted, fitted_mse)
    initialization_rows = [('koopman_export', start)]
    if weak_integral_coefficients is not None:
        weak_member_values = [[] for _ in range(coefficient_parameter_count)]
        for (active_index, (row, output)) in enumerate(active):
            value = float(weak_integral_coefficients[int(row), int(output)]) / float(active_multipliers[int(active_index)])
            if np.isfinite(value):
                weak_member_values[int(active_group_indices[int(active_index)])].append(value)
        weak_coefficient_start = np.asarray([float(np.mean(values)) if values else 0.0 for values in weak_member_values], float)
        weak_start = np.concatenate((weak_coefficient_start, latent_start))
        weak_start[:coefficient_parameter_count] = np.clip(weak_start[:coefficient_parameter_count], lower_bounds[:coefficient_parameter_count], upper_bounds[:coefficient_parameter_count])
        initialization_rows.append(('weak_integral', weak_start))
    initialization_residual_mse = {}
    for (label, values) in initialization_rows:
        try:
            initial_coefficients = unpack(values[:coefficient_parameter_count])
            initial_latent = values[coefficient_parameter_count:].reshape(block_count, int(d))
            initial_residual = _candidate_flow_state_only_residual(terms, initial_coefficients, initial_latent, blocks, scale, float(dt), int(block_steps), float(max_substep), coefficient_parameter_count)
            if not np.all(np.isfinite(initial_residual)) or float(np.max(np.abs(initial_residual), initial=0.0)) >= invalid_residual_magnitude:
                raise FloatingPointError('non-finite or overflow-scale initial flow residual')
            with np.errstate(over='ignore', invalid='ignore'):
                initial_mse = float(np.mean(initial_residual * initial_residual))
            initialization_residual_mse[label] = float(initial_mse) if np.isfinite(initial_mse) else float('inf')
        except Exception:
            initialization_residual_mse[label] = float('inf')
    initialization_rows.sort(key=lambda row: (initialization_residual_mse.get(row[0], float('inf')), 0 if row[0] == 'koopman_export' else 1))
    optimizer_evaluations = 0
    optimization = None
    fitted_residual = None
    mse = float('inf')
    coefficient_initialization = None
    for (label, values) in initialization_rows:
        try:
            (optimization, fitted_residual, mse) = optimize(values)
            optimizer_evaluations += int(optimization.nfev)
            if mse >= 10000000000.0:
                raise FloatingPointError(f'unusable {label} coefficient start')
            coefficient_initialization = str(label)
            break
        except Exception:
            optimization = None
            continue
    if optimization is None:
        neutral_start = np.concatenate((np.zeros_like(coefficient_start), latent_start))
        (optimization, fitted_residual, mse) = optimize(neutral_start)
        optimizer_evaluations += int(optimization.nfev)
        coefficient_initialization = 'zero_coefficient_fallback'
    observation_count = max(2, int(fitted_residual.size))
    coefficient_count = int(coefficient_parameter_count)
    nuisance_count = int(latent_start.size)
    evidence_mse_floor = _candidate_flow_numerical_evidence_mse_floor(max_substep)
    bic = observation_count * math.log(max(mse, evidence_mse_floor)) + (coefficient_count + nuisance_count) * math.log(observation_count)
    coefficients = unpack(optimization.x[:coefficient_count])
    result = {'coefficients': coefficients, 'scale': np.asarray(scale, float), 'mse': mse, 'evidence_mse_floor': float(evidence_mse_floor), 'bic': float(bic), 'observation_count': int(observation_count), 'coefficient_count': int(coefficient_count), 'nuisance_count': int(nuisance_count), 'optimizer_evaluations': int(optimizer_evaluations), 'coefficient_initialization': coefficient_initialization, 'coefficient_initialization_residual_mse': dict(initialization_residual_mse), 'weak_integral_initialization': weak_integral_diagnostics, 'block_count': int(blocks.shape[0])}
    return result

@_single_blas_thread
def _latent_block_candidate_flow_score(terms, coefficients, mask, trajectories, dt, d, scale, block_steps=8, max_substep=0.02, max_nfev=60, stability_bounded=False, coefficient_ties=None):
    block_rows = []
    for trajectory in trajectories:
        starts = np.arange(0, max(0, trajectory.shape[0] - int(block_steps)), int(block_steps) + 1, dtype=int)
        block_rows.extend((trajectory[start:start + int(block_steps) + 1] for start in starts if start + int(block_steps) < trajectory.shape[0]))
    if not block_rows:
        raise ValueError('no complete held-out candidate-flow blocks')
    blocks = np.stack(block_rows)
    coefficients = np.asarray(coefficients, float)
    scale = np.asarray(scale, float)
    latent_start = blocks[:, 0, :].reshape(-1)
    invalid_residual_magnitude = 1000000.0

    block_count = int(blocks.shape[0])
    initial_row_count = int(block_count * int(d))
    initial_csr_indptr = np.arange(0, initial_row_count * int(d) + 1, int(d), dtype=np.int64)
    initial_csr_indices = (
        np.repeat(np.arange(block_count, dtype=np.int64), int(d) * int(d)) * int(d)
        + np.tile(np.arange(int(d), dtype=np.int64), initial_row_count)
    )
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / float(max_substep))))
    internal_step = float(dt) / float(internal_steps)
    evaluation_cache = {'key': None, 'residual': None, 'jacobian': None}

    def variational_evaluate(parameters):
        parameters = np.asarray(parameters, float)
        cache_key = parameters.tobytes()
        if evaluation_cache['key'] == cache_key:
            return (evaluation_cache['residual'], evaluation_cache['jacobian'])
        try:
            latent_parameters = parameters.reshape(block_count, int(d))
            parallel_ranges = _flow_internal_parallel_ranges(block_count, int(d), int(d))

            def integrate_range(bounds):
                (range_start, range_stop) = bounds
                local_blocks = blocks[int(range_start):int(range_stop)]
                local_count = int(range_stop) - int(range_start)
                predicted = latent_parameters[int(range_start):int(range_stop)].copy()
                initial_sensitivity = np.broadcast_to(np.eye(int(d), dtype=float), (local_count, int(d), int(d))).copy()
                local_residual_rows = []
                local_initial_rows = []

                def record_local(observed_step):
                    local_residual_rows.append((predicted - local_blocks[:, int(observed_step)]) / scale)
                    local_initial_rows.append(initial_sensitivity / scale[None, :, None])

                def augmented_rhs(values, tangent):
                    (basis, basis_jacobian) = _feature_with_state_jacobian_uncached(values, terms, int(d))
                    field = np.asarray(basis, float) @ coefficients
                    state_jacobian = (basis_jacobian.transpose(0, 2, 1).reshape(-1, len(terms)) @ coefficients).reshape(local_count, int(d), int(d)).transpose(0, 2, 1)
                    tangent_rate = np.matmul(state_jacobian, tangent)
                    return (field, tangent_rate)

                record_local(0)
                for observed_step in range(1, int(block_steps) + 1):
                    for _ in range(internal_steps):
                        (k1x, k1i) = augmented_rhs(predicted, initial_sensitivity)
                        (k2x, k2i) = augmented_rhs(predicted + 0.5 * internal_step * k1x, initial_sensitivity + 0.5 * internal_step * k1i)
                        (k3x, k3i) = augmented_rhs(predicted + 0.5 * internal_step * k2x, initial_sensitivity + 0.5 * internal_step * k2i)
                        (k4x, k4i) = augmented_rhs(predicted + internal_step * k3x, initial_sensitivity + internal_step * k3i)
                        predicted += internal_step * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0
                        initial_sensitivity += internal_step * (k1i + 2.0 * k2i + 2.0 * k3i + k4i) / 6.0
                    record_local(observed_step)
                return (local_residual_rows, local_initial_rows)

            if len(parallel_ranges) == 1:
                integrated_ranges = [integrate_range(parallel_ranges[0])]
            else:
                integrated_ranges = _compute_thread_map('flow_heldout_blocks', integrate_range, parallel_ranges, len(parallel_ranges))
            residual_rows = []
            jacobian_rows = []
            for observed_step in range(int(block_steps) + 1):
                residual_rows.append(np.concatenate([row[0][int(observed_step)] for row in integrated_ranges], axis=0).reshape(-1))
                normalized = np.concatenate([row[1][int(observed_step)] for row in integrated_ranges], axis=0)
                jacobian_rows.append(csr_matrix((np.ascontiguousarray(normalized).reshape(-1), initial_csr_indices, initial_csr_indptr), shape=(initial_row_count, initial_row_count), copy=False))
            values = np.concatenate(residual_rows)
            sparse_jacobian = sparse_vstack(jacobian_rows, format='csr')
            if not np.all(np.isfinite(values)) or not np.all(np.isfinite(sparse_jacobian.data)) or float(np.max(np.abs(values), initial=0.0)) >= invalid_residual_magnitude:
                raise FloatingPointError('non-finite or overflow-scale held-out flow residual')
        except Exception:
            values = np.full(blocks.size, invalid_residual_magnitude, float)
            sparse_jacobian = csr_matrix((int(blocks.size), int(latent_start.size)), dtype=float)
        evaluation_cache.update({'key': cache_key, 'residual': values, 'jacobian': sparse_jacobian})
        return (values, sparse_jacobian)

    def residual(parameters):
        return variational_evaluate(parameters)[0]

    def variational_jacobian(parameters):
        return _parallel_flow_sparse_operator(variational_evaluate(parameters)[1], stability_bounded)
    if stability_bounded and latent_start.size:
        heldout_states = blocks.reshape(-1, int(d))
        latent_lower = np.tile(np.min(heldout_states, axis=0) - scale, int(blocks.shape[0]))
        latent_upper = np.tile(np.max(heldout_states, axis=0) + scale, int(blocks.shape[0]))
        latent_bounds = (latent_lower, latent_upper)
        latent_start = np.clip(latent_start, latent_lower, latent_upper)
    else:
        latent_bounds = (-np.inf, np.inf)
    optimization = least_squares(residual, latent_start, method='trf', jac=variational_jacobian, x_scale=1.0 if stability_bounded else 'jac', loss='linear', max_nfev=int(max_nfev), bounds=latent_bounds)
    fitted_residual = residual(optimization.x)
    mse = float(np.mean(fitted_residual * fitted_residual))
    observation_count = max(2, int(fitted_residual.size))
    (_, _, _, coefficient_parameter_start) = _candidate_flow_coefficient_parameterization(coefficients, mask, coefficient_ties)
    coefficient_count = int(coefficient_parameter_start.size)
    nuisance_count = int(latent_start.size)
    evidence_mse_floor = _candidate_flow_numerical_evidence_mse_floor(max_substep)
    bic = observation_count * math.log(max(mse, evidence_mse_floor)) + (coefficient_count + nuisance_count) * math.log(observation_count)
    return {'coefficients': coefficients, 'scale': scale, 'mse': mse, 'evidence_mse_floor': float(evidence_mse_floor), 'bic': float(bic), 'observation_count': int(observation_count), 'coefficient_count': int(coefficient_count), 'nuisance_count': int(nuisance_count), 'optimizer_evaluations': int(optimization.nfev), 'block_count': int(blocks.shape[0])}

def _candidate_flow_backward_support_path(seed_item, fitting_trajectories, scoring_trajectories, dt, d, block_steps, stability_bounded=False, likelihood_delta=None):
    (_, _, seed_row, seed_fit) = seed_item
    if likelihood_delta is None:
        likelihood_delta = float(-2.0 * math.log(MIN_PREDICTIVE_AIC_RELATIVE_LIKELIHOOD))
    terms = list(seed_row['terms'])
    coefficients = np.asarray(seed_fit['coefficients'], float).copy()
    mask = np.asarray(seed_row['mask'], bool).copy()
    fitting_states = np.concatenate(fitting_trajectories, axis=0)
    state_scale = np.std(fitting_states, axis=0)
    state_scale = np.where(np.isfinite(state_scale) & (state_scale > 1e-12), state_scale, 1.0)
    screened_supports = []
    def prescreen_support(candidate_terms, inherited_coefficients, candidate_mask):
        coefficient_trials = [('inherited_state_space', np.asarray(inherited_coefficients, float).copy())]
        weak_error = None
        try:
            weak = _candidate_weak_integral_validation_bic(candidate_terms, inherited_coefficients, candidate_mask, fitting_trajectories, scoring_trajectories, float(dt), int(d), maximum_lag=int(block_steps), cache_term_values=False)
            weak_coefficients = np.asarray(weak['coefficients'], float).copy()
            if not np.array_equal(weak_coefficients, np.asarray(inherited_coefficients, float)):
                coefficient_trials.append(('heldout_weak_integral', weak_coefficients))
        except Exception as exc:
            weak_error = repr(exc)
        scored_trials = []
        trial_results = []
        for (trial_index, (initialization, trial_coefficients)) in enumerate(coefficient_trials):
            try:
                score = _candidate_flow_observed_start_prescreen(candidate_terms, trial_coefficients, candidate_mask, scoring_trajectories, float(dt), int(d), block_steps=int(block_steps), max_substep=0.02)
                trial_results.append((int(trial_index), score, None))
            except Exception as exc:
                trial_results.append((int(trial_index), None, repr(exc)))
        for (trial_index, score, _) in trial_results:
            if score is None:
                continue
            (initialization, trial_coefficients) = coefficient_trials[int(trial_index)]
            scored_trials.append((float(score['bic']), float(score['mse']), str(initialization), trial_coefficients, score))
        if not scored_trials:
            return (np.asarray(inherited_coefficients, float).copy(), {'bic': float('inf'), 'mse': float('inf'), 'observation_count': 0, 'parameter_count': int(np.count_nonzero(candidate_mask)), 'max_internal_substep': 0.02}, 'unscored', weak_error)
        best = min(scored_trials, key=lambda row: (float(row[0]), float(row[1]), str(row[2])))
        return (np.asarray(best[3], float).copy(), dict(best[4]), str(best[2]), weak_error)
    (baseline_coefficients, baseline_screen, _, _) = prescreen_support(terms, coefficients, mask)
    coefficients = np.asarray(baseline_coefficients, float).copy()
    screened_supports.append({'is_seed': True, 'terms': list(terms), 'coefficients': coefficients.copy(), 'mask': mask.copy(), 'screen': dict(baseline_screen)})
    initial_term_values = feature_uncached(fitting_states, terms)
    initial_term_scale = np.sqrt(np.mean(np.asarray(initial_term_values, float) ** 2, axis=0))
    initial_term_scale = np.where(np.isfinite(initial_term_scale) & (initial_term_scale > 1e-12), initial_term_scale, 1.0)
    term_scale_by_key = {term_structural_key(term): float(initial_term_scale[index]) for (index, term) in enumerate(terms)}
    deletions = []
    while np.count_nonzero(mask) > 0:
        term_scale = np.asarray([term_scale_by_key[term_structural_key(term)] for term in terms], float)
        active = np.argwhere(mask)
        ordered = []
        for (row_index, output_index) in active:
            contribution = abs(float(coefficients[int(row_index), int(output_index)])) * float(term_scale[int(row_index)]) / float(state_scale[int(output_index)])
            ordered.append((float(contribution), term_structural_key(terms[int(row_index)]), int(output_index), int(row_index)))
        (_, deleted_term_key, deleted_output, deleted_row) = min(ordered)
        mask[int(deleted_row), int(deleted_output)] = False
        coefficients[int(deleted_row), int(deleted_output)] = 0.0
        retained_rows = np.flatnonzero(np.any(mask, axis=1))
        if retained_rows.size:
            reduced_terms = [terms[int(index)] for index in retained_rows]
            reduced_coefficients = coefficients[retained_rows]
            reduced_mask = mask[retained_rows]
        else:
            reduced_terms = []
            reduced_coefficients = np.zeros((0, int(d)), float)
            reduced_mask = np.zeros((0, int(d)), bool)
        (screened_coefficients, screen, initialization, weak_error) = prescreen_support(reduced_terms, reduced_coefficients, reduced_mask)
        support_key = tuple(((term_structural_key(term), tuple((int(value) for value in reduced_mask[index]))) for (index, term) in enumerate(reduced_terms)))
        screened_supports.append({'is_seed': False, 'terms': list(reduced_terms), 'coefficients': np.asarray(screened_coefficients, float).copy(), 'mask': np.asarray(reduced_mask, bool).copy(), 'key': support_key, 'screen': dict(screen), 'initialization': str(initialization), 'weak_error': weak_error, 'deletion_index': int(len(deletions))})
        deletions.append({'term_key': str(deleted_term_key), 'output': int(deleted_output), 'remaining_parameter_count': int(np.count_nonzero(reduced_mask)), 'observed_start_bic': float(screen['bic']), 'observed_start_mse': float(screen['mse']), 'coefficient_initialization': str(initialization), 'weak_integral_error': weak_error, 'selected_for_state_space': False})
        terms = list(reduced_terms)
        coefficients = np.asarray(screened_coefficients, float).copy()
        mask = np.asarray(reduced_mask, bool).copy()
    finite_screened = [item for item in screened_supports if np.isfinite(float(item['screen']['bic']))]
    if not finite_screened:
        return ([], deletions)
    best_screen_bic = min((float(item['screen']['bic']) for item in finite_screened))
    state_front = [item for item in finite_screened if not bool(item['is_seed']) and float(item['screen']['bic']) <= best_screen_bic + float(likelihood_delta)]
    for support in state_front:
        deletions[int(support['deletion_index'])]['selected_for_state_space'] = True
    state_payload = {'supports': state_front, 'seed_row': seed_row, 'fitting': fitting_trajectories, 'scoring': scoring_trajectories, 'dt': float(dt), 'dimension': int(d), 'block_steps': int(block_steps), 'stability_bounded': bool(stability_bounded)}
    trajectory_points = int(sum((np.asarray(values).shape[0] for values in list(fitting_trajectories) + list(scoring_trajectories))))
    largest_parameter_count = max((int(np.count_nonzero(np.asarray(support['mask'], bool))) for support in state_front), default=0)
    work_units = int(trajectory_points * int(block_steps) * (int(d) + max(1, largest_parameter_count)))
    minimum_parallel_tasks = 2 if work_units >= _PROCESS_PARALLEL_MIN_WORK_UNITS else int(len(state_front)) + 1
    state_results = _deterministic_affine_parallel_map('backward_support_fit', range(len(state_front)), state_payload, minimum_parallel_tasks=minimum_parallel_tasks)
    path = []
    for (support_index, state_item, error) in state_results:
        support = state_front[int(support_index)]
        deletion = deletions[int(support['deletion_index'])]
        if state_item is not None:
            path.append(state_item)
            deletion['heldout_bic'] = float(state_item[3]['bic'])
            deletion['heldout_state_space_mse'] = float(state_item[3]['mse'])
        elif error is not None:
            deletion['state_space_error'] = str(error)
    return (path, deletions)

def _candidate_flow_refit_score_item(item, fitting_trajectories, scoring_trajectories, dt, d, block_steps):
    (_, _, row, prior_fit) = item
    initial = np.asarray(prior_fit['coefficients'], float)
    stability_bounded = bool(row['source'].get('koopman_constructed_subexpression_library', False))
    coefficient_ties = tuple(row.get('coefficient_ties', ()))
    train_fit = _latent_block_candidate_flow_fit(row['terms'], initial, row['mask'], fitting_trajectories, float(dt), int(d), block_steps=block_steps, max_substep=0.02, max_nfev=60, stability_bounded=stability_bounded, coefficient_ties=coefficient_ties)
    heldout_fit = _latent_block_candidate_flow_score(row['terms'], train_fit['coefficients'], row['mask'], scoring_trajectories, float(dt), int(d), train_fit['scale'], block_steps=block_steps, max_substep=0.02, max_nfev=60, stability_bounded=stability_bounded, coefficient_ties=coefficient_ties)
    heldout_fit['optimizer_evaluations'] += int(train_fit['optimizer_evaluations'])
    heldout_fit['coefficient_initialization'] = str(train_fit.get('coefficient_initialization', 'koopman_export'))
    fixed_topology_parameter_count = int(row.get('fixed_topology_parameter_count', 0))
    if fixed_topology_parameter_count > 0:
        heldout_fit['linear_coefficient_count'] = int(heldout_fit['coefficient_count'])
        heldout_fit['fixed_topology_parameter_count'] = int(fixed_topology_parameter_count)
        heldout_fit['coefficient_count'] = int(heldout_fit['coefficient_count'] + fixed_topology_parameter_count)
        heldout_fit['bic'] = float(heldout_fit['bic'] + fixed_topology_parameter_count * math.log(max(2, int(heldout_fit['observation_count']))))
    return (float(heldout_fit['bic']), float(heldout_fit['mse']), dict(row), heldout_fit)

def _candidate_flow_rotating_state_space_item(item, trajectories, dt, d, block_steps, fold_count=5):
    segments = []
    for trajectory in trajectories:
        values = np.asarray(trajectory, float)
        starts = np.arange(0, max(0, values.shape[0] - int(block_steps)), int(block_steps) + 1, dtype=int)
        segments.extend((values[int(start):int(start) + int(block_steps) + 1] for start in starts if int(start) + int(block_steps) < values.shape[0]))
    actual_fold_count = min(int(fold_count), len(segments))
    if actual_fold_count < 2:
        raise ValueError('insufficient blocks for rotating state-space EIV')
    payload = {'item': item, 'segments': segments, 'fold_count': int(actual_fold_count), 'dt': float(dt), 'dimension': int(d), 'block_steps': int(block_steps)}
    work_units = int(len(segments) * int(block_steps) * (int(d) + max(1, int(np.count_nonzero(np.asarray(item[2]['mask'], bool))))))
    minimum_parallel_tasks = 2 if work_units >= _PROCESS_PARALLEL_MIN_WORK_UNITS else int(actual_fold_count) + 1
    fold_results = _deterministic_affine_parallel_map('rotating_state_fold', range(actual_fold_count), payload, minimum_parallel_tasks=minimum_parallel_tasks)
    fold_items = []
    for (_, fold_item, error) in fold_results:
        if error is not None:
            raise RuntimeError(str(error))
        if fold_item is not None:
            fold_items.append(fold_item)
    if len(fold_items) < 2:
        raise ValueError('insufficient usable rotating state-space folds')
    observation_count = int(sum((int(fold_item[3]['observation_count']) for fold_item in fold_items)))
    weighted_sse = float(sum((float(fold_item[3]['mse']) * int(fold_item[3]['observation_count']) for fold_item in fold_items)))
    pooled_mse = float(weighted_sse / max(1, observation_count))
    aggregate_bic = float(sum((float(fold_item[3]['bic']) for fold_item in fold_items)))
    aggregate_aic = float(sum((int(fold_item[3]['observation_count']) * math.log(max(float(fold_item[3]['mse']), float(fold_item[3].get('evidence_mse_floor', np.finfo(float).tiny)))) + 2.0 * (int(fold_item[3]['coefficient_count']) + int(fold_item[3]['nuisance_count'])) for fold_item in fold_items)))
    fold_coefficients = np.stack([np.asarray(fold_item[3]['coefficients'], float) for fold_item in fold_items])
    coefficients = np.mean(fold_coefficients, axis=0)
    active_mask = np.asarray(item[2]['mask'], bool)
    active_fold_coefficients = fold_coefficients[:, active_mask]
    if active_fold_coefficients.shape[1] > 0:
        active_fold_means = np.mean(active_fold_coefficients, axis=0)
        active_fold_standard_errors = np.std(active_fold_coefficients, axis=0, ddof=1) / math.sqrt(max(1, active_fold_coefficients.shape[0]))
        active_fold_t = np.abs(active_fold_means) / np.maximum(active_fold_standard_errors, np.finfo(float).tiny)
        mean_signs = np.sign(active_fold_means)
        active_fold_sign_agreement = np.mean(np.sign(active_fold_coefficients) == mean_signs[None, :], axis=0)
        minimum_active_fold_t = float(np.min(active_fold_t))
        minimum_active_fold_sign_agreement = float(np.min(active_fold_sign_agreement))
    else:
        active_fold_t = np.asarray([], float)
        active_fold_sign_agreement = np.asarray([], float)
        minimum_active_fold_t = None
        minimum_active_fold_sign_agreement = None
    aggregate_fit = dict(fold_items[-1][3])
    aggregate_fit.update({'coefficients': np.asarray(coefficients, float), 'mse': float(pooled_mse), 'bic': float(aggregate_bic), 'crossvalidated_state_space_aic': float(aggregate_aic), 'observation_count': int(observation_count), 'coefficient_count': int(sum((int(fold_item[3]['coefficient_count']) for fold_item in fold_items))), 'nuisance_count': int(sum((int(fold_item[3]['nuisance_count']) for fold_item in fold_items))), 'optimizer_evaluations': int(sum((int(fold_item[3]['optimizer_evaluations']) for fold_item in fold_items))), 'rotating_state_space_fold_count': int(len(fold_items)), 'rotating_state_space_fold_bic': tuple((float(fold_item[3]['bic']) for fold_item in fold_items)), 'rotating_state_space_fold_mse': tuple((float(fold_item[3]['mse']) for fold_item in fold_items)), 'rotating_state_space_fold_coefficients': tuple((tuple((tuple((float(value) for value in output_row)) for output_row in coefficient_matrix)) for coefficient_matrix in fold_coefficients)), 'rotating_state_space_active_fold_t': tuple((float(value) for value in active_fold_t)), 'rotating_state_space_active_fold_sign_agreement': tuple((float(value) for value in active_fold_sign_agreement)), 'rotating_state_space_minimum_active_fold_t': float(minimum_active_fold_t) if minimum_active_fold_t is not None else None, 'rotating_state_space_minimum_active_fold_sign_agreement': float(minimum_active_fold_sign_agreement) if minimum_active_fold_sign_agreement is not None else None})
    return (float(aggregate_bic), float(pooled_mse), dict(item[2]), aggregate_fit)

def _candidate_flow_rotating_weak_state_space_item(item, trajectories, dt, d, block_steps, fold_count=5):
    if tuple(item[2].get('coefficient_ties', ())):
        return _candidate_flow_rotating_state_space_item(item, trajectories, dt, d, block_steps, fold_count=fold_count)
    segments = []
    for trajectory in trajectories:
        values = np.asarray(trajectory, float)
        starts = np.arange(0, max(0, values.shape[0] - int(block_steps)), int(block_steps) + 1, dtype=int)
        segments.extend((values[int(start):int(start) + int(block_steps) + 1] for start in starts if int(start) + int(block_steps) < values.shape[0]))
    actual_fold_count = min(int(fold_count), len(segments))
    if actual_fold_count < 2:
        raise ValueError('insufficient blocks for rotating weak state flow')
    row = item[2]
    payload = {'item': item, 'segments': segments, 'fold_count': int(actual_fold_count), 'dt': float(dt), 'dimension': int(d), 'block_steps': int(block_steps)}
    work_units = int(len(segments) * int(block_steps) * (int(d) + max(1, int(np.count_nonzero(np.asarray(row['mask'], bool))))))
    minimum_parallel_tasks = 2 if work_units >= _PROCESS_PARALLEL_MIN_WORK_UNITS else int(actual_fold_count) + 1
    fold_results = _deterministic_affine_parallel_map('rotating_weak_state_fold', range(actual_fold_count), payload, minimum_parallel_tasks=minimum_parallel_tasks)
    fold_items = []
    weak_failures = []
    for (heldout_fold, fold_item, error) in fold_results:
        if fold_item is not None:
            fold_items.append(fold_item)
        elif error is not None:
            weak_failures.append({'heldout_fold': int(heldout_fold), 'error': str(error)})
    if len(fold_items) < 2:
        raise ValueError('insufficient usable rotating weak state-flow folds: ' + repr(weak_failures))
    observation_count = int(sum((int(fold_item[3]['observation_count']) for fold_item in fold_items)))
    weighted_sse = float(sum((float(fold_item[3]['mse']) * int(fold_item[3]['observation_count']) for fold_item in fold_items)))
    pooled_mse = float(weighted_sse / max(1, observation_count))
    aggregate_bic = float(sum((float(fold_item[3]['bic']) for fold_item in fold_items)))
    aggregate_aic = float(sum((int(fold_item[3]['observation_count']) * math.log(max(float(fold_item[3]['mse']), float(fold_item[3].get('evidence_mse_floor', np.finfo(float).tiny)))) + 2.0 * (int(fold_item[3]['coefficient_count']) + int(fold_item[3]['nuisance_count'])) for fold_item in fold_items)))
    fold_coefficients = np.stack([np.asarray(fold_item[3]['coefficients'], float) for fold_item in fold_items])
    coefficients = np.mean(fold_coefficients, axis=0)
    active_mask = np.asarray(row['mask'], bool)
    active_fold_coefficients = fold_coefficients[:, active_mask]
    if active_fold_coefficients.shape[1] > 0:
        active_fold_means = np.mean(active_fold_coefficients, axis=0)
        active_fold_standard_errors = np.std(active_fold_coefficients, axis=0, ddof=1) / math.sqrt(max(1, active_fold_coefficients.shape[0]))
        active_fold_t = np.abs(active_fold_means) / np.maximum(active_fold_standard_errors, np.finfo(float).tiny)
        mean_signs = np.sign(active_fold_means)
        active_fold_sign_agreement = np.mean(np.sign(active_fold_coefficients) == mean_signs[None, :], axis=0)
        minimum_active_fold_t = float(np.min(active_fold_t))
        minimum_active_fold_sign_agreement = float(np.min(active_fold_sign_agreement))
    else:
        active_fold_t = np.asarray([], float)
        active_fold_sign_agreement = np.asarray([], float)
        minimum_active_fold_t = None
        minimum_active_fold_sign_agreement = None
    aggregate_fit = dict(fold_items[-1][3])
    aggregate_fit.update({'coefficients': np.asarray(coefficients, float), 'mse': float(pooled_mse), 'bic': float(aggregate_bic), 'crossvalidated_state_space_aic': float(aggregate_aic), 'observation_count': int(observation_count), 'coefficient_count': int(sum((int(fold_item[3]['coefficient_count']) for fold_item in fold_items))), 'nuisance_count': int(sum((int(fold_item[3]['nuisance_count']) for fold_item in fold_items))), 'optimizer_evaluations': int(sum((int(fold_item[3]['optimizer_evaluations']) for fold_item in fold_items))), 'rotating_state_space_fold_count': int(len(fold_items)), 'rotating_state_space_fold_bic': tuple((float(fold_item[3]['bic']) for fold_item in fold_items)), 'rotating_state_space_fold_mse': tuple((float(fold_item[3]['mse']) for fold_item in fold_items)), 'rotating_state_space_fold_coefficients': tuple((tuple((tuple((float(value) for value in output_row)) for output_row in coefficient_matrix)) for coefficient_matrix in fold_coefficients)), 'rotating_state_space_active_fold_t': tuple((float(value) for value in active_fold_t)), 'rotating_state_space_active_fold_sign_agreement': tuple((float(value) for value in active_fold_sign_agreement)), 'rotating_state_space_minimum_active_fold_t': float(minimum_active_fold_t) if minimum_active_fold_t is not None else None, 'rotating_state_space_minimum_active_fold_sign_agreement': float(minimum_active_fold_sign_agreement) if minimum_active_fold_sign_agreement is not None else None, 'rotating_coefficient_estimator': 'independent_weak_integral_crossfit_then_small_step_state_score', 'rotating_weak_failure_count': int(len(weak_failures)), 'rotating_weak_failures': tuple(weak_failures), 'max_internal_substep': 0.02})
    return (float(aggregate_bic), float(pooled_mse), dict(row), aggregate_fit)

def _active_affine_arguments_for_flow(terms, mask):
    arguments = []
    for (row_index, term) in enumerate(terms):
        if row_index >= np.asarray(mask).shape[0] or not np.any(mask[row_index]):
            continue
        for root in affine_unary_descendants(term):
            if not root.children or not isinstance(root.children[0], Term):
                continue
            argument = root.children[0]
            if affine_form(argument) is not None and term_scalar_leaf_values(argument):
                arguments.append(argument)
    return dedupe(arguments)

def _replace_affine_arguments_in_terms(terms, arguments, values):
    values = np.asarray(values, float).reshape(-1)
    rebuilt = list(terms)
    cursor = 0
    for argument in arguments:
        count = len(term_scalar_leaf_values(argument))
        if count <= 0 or cursor + count > values.size:
            raise ValueError('invalid affine-argument parameter vector')
        replacement = term_with_scalar_leaf_values(argument, values[cursor:cursor + count])
        rebuilt = [replace_shared_subexpression(term, argument, replacement) for term in rebuilt]
        cursor += count
    if cursor != values.size:
        raise ValueError('unused affine-argument parameters')
    return rebuilt

def _weak_integral_refine_affine_arguments(terms, coefficients, mask, fitting_trajectories, scoring_trajectories, dt, d, maximum_lag, maxiter=48):
    arguments = _active_affine_arguments_for_flow(terms, mask)
    start_parts = [np.asarray(term_scalar_leaf_values(argument), float) for argument in arguments]
    if not start_parts or any((part.size == 0 for part in start_parts)):
        raise ValueError('no tunable active affine argument')
    start = np.concatenate(start_parts)
    if not np.all(np.isfinite(start)):
        raise ValueError('non-finite affine-argument initialization')
    evidence_units = int(len(fitting_trajectories) * int(d))
    if int(start.size) >= max(2, evidence_units):
        raise ValueError('insufficient independent evidence for affine leaves')
    cache = {}

    def objective(parameters):
        parameters = np.asarray(parameters, float).reshape(-1)
        key = parameters.tobytes()
        if key in cache:
            return cache[key][0]
        if parameters.shape != start.shape or not np.all(np.isfinite(parameters)) or np.max(np.abs(parameters)) > 16.0:
            cache[key] = (1e+100, None, None)
            return cache[key][0]
        try:
            trial_terms = _replace_affine_arguments_in_terms(terms, arguments, parameters)
            score = _candidate_weak_integral_validation_bic(trial_terms, coefficients, mask, fitting_trajectories, scoring_trajectories, float(dt), int(d), maximum_lag=int(maximum_lag))
            penalized_bic = float(score['bic']) + float(start.size * math.log(max(2, int(score['observation_count']))))
            cache[key] = (float(penalized_bic), trial_terms, score)
        except Exception:
            cache[key] = (1e+100, None, None)
        return cache[key][0]
    def prefill(vectors):
        _compute_cached_parameter_batch('affine_argument_grid', cache, vectors,
            '_compute_affine_argument_objective', (start, terms, coefficients, mask,
            fitting_trajectories, scoring_trajectories, dt, d, maximum_lag, arguments))
    start_penalized_bic = float(objective(start))
    (_, start_terms, start_score) = cache.get(start.tobytes(), (1e+100, None, None))
    numerical_weak_floor = float(64.0 * np.finfo(float).eps)
    if start_terms is not None and start_score is not None and (float(start_score['mse']) <= numerical_weak_floor):
        return (list(start_terms), np.asarray(start, float), dict(start_score), {'argument_count': int(len(arguments)), 'internal_parameter_count': int(start.size), 'start_parameters': tuple((float(value) for value in start)), 'refined_parameters': tuple((float(value) for value in start)), 'start_penalized_weak_integral_bic': float(start_penalized_bic), 'penalized_weak_integral_bic': float(start_penalized_bic), 'weak_integral_mse': float(start_score['mse']), 'numerical_weak_integral_mse_floor': numerical_weak_floor, 'stopped_at_numerical_weak_integral_floor': True})
    sign = np.where(start < 0.0, -1.0, 1.0)
    starts = [start]
    starts.extend((sign * magnitude for magnitude in (0.5, 1.0, 2.0)))
    prefill(starts)
    best = min((np.asarray(values, float) for values in starts), key=lambda values: (float(objective(values)), values.tobytes()))
    best_bic = float(objective(best))
    if int(start.size) == 1:
        radius = float(min(16.0, max(4.0, 2.0 * abs(float(start[0])))))
        coarse_values = np.linspace(-radius, radius, 2 * GENERIC_SHARED_CHILD_RADIAL_GRID + 1)
        prefill([np.asarray([value], float) for value in coarse_values])
        coarse_rows = [(float(objective(np.asarray([value], float))), float(value)) for value in coarse_values]
        coarse_rows.sort(key=lambda row: (row[0], abs(row[1]), row[1]))
        (coarse_bic, coarse_best) = coarse_rows[0]
        if coarse_bic < best_bic:
            best = np.asarray([coarse_best], float)
            best_bic = float(coarse_bic)
        spacing = float(coarse_values[1] - coarse_values[0])
        lower = max(-radius, coarse_best - spacing)
        upper = min(radius, coarse_best + spacing)
        if upper > lower:
            try:
                scalar_result = minimize_scalar(lambda value: objective(np.asarray([value], float)), bounds=(lower, upper), method='bounded', options={'xatol': 1e-08, 'maxiter': 64})
                scalar = float(scalar_result.x)
                scalar_bic = float(objective(np.asarray([scalar], float)))
                if scalar_bic < best_bic:
                    best = np.asarray([scalar], float)
                    best_bic = float(scalar_bic)
            except Exception:
                pass
    else:
        joint_anchor = np.asarray(best, float).copy()
        coordinate_best = np.asarray(best, float).copy()
        coordinate_bic = float(best_bic)
        coordinate_cycles = 2
        for _ in range(coordinate_cycles):
            changed = False
            for coordinate in range(int(coordinate_best.size)):
                center = float(coordinate_best[coordinate])
                radius = float(min(4.0, max(0.25, 0.25 * abs(center))))
                grid = np.linspace(center - radius, center + radius, 17)
                trials = []
                for value in grid:
                    trial = coordinate_best.copy()
                    trial[coordinate] = float(value)
                    trials.append(trial)
                prefill(trials)
                rows = [(float(objective(trial)), float(value)) for trial, value in zip(trials, grid)]
                rows.sort(key=lambda row: (row[0], abs(row[1]), row[1]))
                (local_bic, local_value) = rows[0]
                spacing = float(grid[1] - grid[0])
                lower = max(-16.0, local_value - spacing)
                upper = min(16.0, local_value + spacing)
                if upper > lower:
                    try:
                        scalar_result = minimize_scalar(lambda value: objective(np.asarray([value if index == coordinate else coordinate_best[index] for index in range(coordinate_best.size)], float)), bounds=(lower, upper), method='bounded', options={'xatol': 1e-08, 'maxiter': 64})
                        scalar_value = float(scalar_result.x)
                        trial = coordinate_best.copy()
                        trial[coordinate] = scalar_value
                        scalar_bic = float(objective(trial))
                        if scalar_bic < local_bic:
                            (local_bic, local_value) = (scalar_bic, scalar_value)
                    except Exception:
                        pass
                if local_bic < coordinate_bic:
                    coordinate_best[coordinate] = float(local_value)
                    coordinate_bic = float(local_bic)
                    changed = True
            if not changed:
                break
        if coordinate_bic < best_bic:
            best = coordinate_best
            best_bic = float(coordinate_bic)
    joint_starts = [np.asarray(best, float)]
    if int(start.size) > 1:
        joint_starts.insert(0, np.asarray(joint_anchor, float))
    unique_joint_starts = {np.asarray(values, float).tobytes(): np.asarray(values, float) for values in joint_starts}
    for joint_start in unique_joint_starts.values():
        try:
            result = minimize(objective, np.clip(joint_start, -16.0, 16.0), method='Powell', bounds=[(-16.0, 16.0)] * int(best.size), options={'maxiter': int(maxiter), 'xtol': 1e-06, 'ftol': 1e-10, 'disp': False})
            values = np.asarray(result.x if np.all(np.isfinite(result.x)) else joint_start, float)
            value = float(objective(values))
            if value < best_bic:
                (best, best_bic) = (values, value)
        except Exception:
            pass
    (_, refined_terms, score) = cache.get(best.tobytes(), (1e+100, None, None))
    if refined_terms is None or score is None or (not np.isfinite(best_bic)):
        raise FloatingPointError('affine weak-integral refinement failed')
    return (refined_terms, np.asarray(best, float), dict(score), {'argument_count': int(len(arguments)), 'internal_parameter_count': int(start.size), 'start_parameters': tuple((float(value) for value in start)), 'refined_parameters': tuple((float(value) for value in best)), 'start_penalized_weak_integral_bic': float(start_penalized_bic), 'penalized_weak_integral_bic': float(best_bic), 'weak_integral_mse': float(score['mse'])})

def _converged_same_support_affine_refinement(incumbent, Xva, trajectories, fitting_trajectories, scoring_trajectories, frozen_incumbent_fit, numerical_flow_mse_floor, dt, d, block_steps):
    diagnostics = {'triggered': False, 'accepted': False}
    try:
        (terms, coefficients, mask, _) = _public_flow_structure(incumbent, Xva, int(d))
        arguments = _active_affine_arguments_for_flow(terms, mask)
    except Exception as exc:
        return (None, diagnostics)
    if not arguments:
        diagnostics['skipped_reason'] = 'no_tunable_active_affine_argument'
        return (None, diagnostics)
    active_unary_ops = set()
    for (row_index, term) in enumerate(terms):
        if row_index >= np.asarray(mask).shape[0] or not np.any(mask[row_index]):
            continue
        for root in affine_unary_descendants(term):
            if root.children and isinstance(root.children[0], Term) and (affine_form(root.children[0]) is not None) and term_scalar_leaf_values(root.children[0]):
                active_unary_ops.add(str(root.op))
    if active_unary_ops.intersection({'abs', 'sqrtabs'}):
        diagnostics['skipped_reason'] = 'nonsmooth_affine_scale_not_separately_identifiable'
        return (None, diagnostics)
    if not float(frozen_incumbent_fit['mse']) > float(numerical_flow_mse_floor):
        diagnostics['skipped_reason'] = 'incumbent_already_at_numerical_flow_evidence_floor'
        return (None, diagnostics)
    if len(fitting_trajectories) < 3 or not scoring_trajectories:
        diagnostics['skipped_reason'] = 'insufficient_independent_trajectories'
        return (None, diagnostics)
    diagnostics['triggered'] = True
    inner_split = max(1, int(math.floor(0.8 * len(fitting_trajectories))))
    inner_fit = list(fitting_trajectories[:inner_split])
    inner_score = list(fitting_trajectories[inner_split:])
    try:
        (refined_terms, _, _, refinement) = _weak_integral_refine_affine_arguments(terms, coefficients, mask, inner_fit, inner_score, float(dt), int(d), maximum_lag=int(block_steps))
        diagnostics.update(refinement)
        start_parameters = np.asarray(refinement['start_parameters'], float)
        refined_parameters = np.asarray(refinement['refined_parameters'], float)
        parameter_resolution = float(math.sqrt(np.finfo(float).eps) * (1.0 + np.linalg.norm(start_parameters)))
        diagnostics['affine_parameter_displacement'] = float(np.linalg.norm(refined_parameters - start_parameters))
        if not diagnostics['affine_parameter_displacement'] > parameter_resolution:
            diagnostics['skipped_reason'] = 'affine_parameter_change_below_numerical_resolution'
            return (None, diagnostics)
        if not float(refinement['penalized_weak_integral_bic']) + MIN_STRUCTURE_SWITCH_DELTA_BIC < float(refinement['start_penalized_weak_integral_bic']):
            diagnostics['skipped_reason'] = 'no_positive_heldout_weak_bic_for_inner_parameters'
            return (None, diagnostics)
        (weak_coefficients, weak_initialization) = _candidate_weak_integral_coefficient_initialization(refined_terms, coefficients, mask, fitting_trajectories, float(dt), int(d), maximum_lag=int(block_steps))
        refinement_substep = float(min(0.02, max(abs(float(dt)) / 4.0, np.finfo(float).eps)))
        refinement_payload = {'terms': terms, 'coefficients': coefficients, 'mask': mask, 'scoring': scoring_trajectories, 'scale': np.asarray(frozen_incumbent_fit['scale'], float), 'refined_terms': refined_terms, 'weak_coefficients': weak_coefficients, 'fitting': fitting_trajectories, 'dt': float(dt), 'dimension': int(d), 'block_steps': int(block_steps), 'substep': float(refinement_substep), 'stability_bounded': bool(incumbent.get('koopman_constructed_subexpression_library', False)), '_parallel_worker_cap': 2, '_flow_subprocess_thread_workers': 2}
        refinement_points = int(sum((np.asarray(trajectory).shape[0] for trajectory in list(fitting_trajectories) + list(scoring_trajectories))))
        refinement_work = int(refinement_points * int(block_steps) * int(d) * (int(d) + max(1, int(np.count_nonzero(mask)))))
        refinement_parallel_minimum = 2 if refinement_work >= _PROCESS_PARALLEL_MIN_WORK_UNITS else 3
        refinement_results = _deterministic_affine_parallel_map('affine_refinement_pair', range(2), refinement_payload, minimum_parallel_tasks=refinement_parallel_minimum)
        refinement_lookup = {int(index): (result, error) for (index, result, error) in refinement_results}
        (fine_incumbent, fine_error) = refinement_lookup.get(0, (None, "RuntimeError('missing incumbent refinement score')"))
        (refined_train, train_error) = refinement_lookup.get(1, (None, "RuntimeError('missing refined training fit')"))
        if fine_error is not None or fine_incumbent is None:
            raise RuntimeError(str(fine_error))
        if train_error is not None or refined_train is None:
            raise RuntimeError(str(train_error))
        refined_heldout = _latent_block_candidate_flow_score(refined_terms, refined_train['coefficients'], mask, scoring_trajectories, float(dt), int(d), refined_train['scale'], block_steps=int(block_steps), max_substep=refinement_substep, max_nfev=60, stability_bounded=bool(incumbent.get('koopman_constructed_subexpression_library', False)))
        internal_count = int(refinement['internal_parameter_count'])
        refined_bic = float(refined_heldout['bic']) + float(internal_count * math.log(max(2, int(refined_heldout['observation_count']))))
    except Exception as exc:
        diagnostics['skipped_reason'] = 'same_support_affine_refinement_failed'
        return (None, diagnostics)
    if not (np.isfinite(refined_bic) and refined_bic < float(fine_incumbent['bic'])):
        diagnostics['skipped_reason'] = 'no_positive_fine_flow_bic_evidence'
        return (None, diagnostics)
    try:
        all_fit = _latent_block_candidate_flow_fit(refined_terms, refined_train['coefficients'], mask, trajectories, float(dt), int(d), block_steps=int(block_steps), max_substep=refinement_substep, max_nfev=60, stability_bounded=bool(incumbent.get('koopman_constructed_subexpression_library', False)))
    except Exception as exc:
        diagnostics['skipped_reason'] = 'same_support_all_block_refit_failed'
        return (None, diagnostics)
    final_coefficients = np.asarray(all_fit['coefficients'], float).copy()
    final_coefficients[np.abs(final_coefficients) < COEF_TOL] = 0.0
    out = dict(incumbent)
    out['terms'] = list(refined_terms)
    out['C'] = final_coefficients
    out['C_full'] = final_coefficients.copy()
    out['tag'] = str(out.get('tag', 'candidate')) + '_same_support_affine_weak_flow_eiv'
    out['flow_integral_refit'] = True
    out['flow_integral_refit_source'] = np.asarray(trajectories, float)
    diagnostics['accepted'] = True
    return (out, diagnostics)

def _operator_generic_flow_split(trajectories, block_steps):
    fitting = []
    scoring = []
    if len(trajectories) >= 5:
        split = max(1, int(math.floor(0.8 * len(trajectories))))
        split = min(split, len(trajectories) - 1)
        return (list(trajectories[:split]), list(trajectories[split:]), 'independent_trajectory')
    for trajectory in trajectories:
        block_index = 0
        starts = np.arange(0, max(0, trajectory.shape[0] - int(block_steps)), int(block_steps) + 1, dtype=int)
        for start in starts:
            stop = int(start) + int(block_steps) + 1
            if stop > trajectory.shape[0]:
                continue
            segment = np.asarray(trajectory[int(start):stop], float)
            if block_index % 5 == 4:
                scoring.append(segment)
            else:
                fitting.append(segment)
            block_index += 1
    if fitting and scoring:
        return (fitting, scoring, 'stratified_nonoverlapping_time_block_within_each_trajectory')
    fitting = []
    scoring = []
    for trajectory in trajectories:
        split = int(math.floor(0.8 * trajectory.shape[0]))
        if split >= int(block_steps) + 1 and trajectory.shape[0] - split >= int(block_steps) + 1:
            fitting.append(np.asarray(trajectory[:split], float))
            scoring.append(np.asarray(trajectory[split:], float))
    return (fitting, scoring, 'contiguous_time_fallback')

def _operator_generic_rotating_flow_folds(trajectories, block_steps, maximum_folds=5):
    trajectories = [np.asarray(row, float) for row in trajectories]
    evidence_units = []
    if len(trajectories) >= 5:
        evidence_units = list(trajectories)
        heldout_axis = 'independent_trajectory_rotation'
    else:
        for trajectory in trajectories:
            starts = np.arange(0, max(0, trajectory.shape[0] - int(block_steps)), int(block_steps) + 1, dtype=int)
            for start in starts:
                stop = int(start) + int(block_steps) + 1
                if stop <= trajectory.shape[0]:
                    evidence_units.append(np.asarray(trajectory[int(start):stop], float))
        heldout_axis = 'nonoverlapping_time_block_rotation_within_each_trajectory'
    fold_count = min(int(maximum_folds), int(len(evidence_units)))
    if fold_count < 2:
        return ([], heldout_axis)
    folds = []
    for fold_index in range(int(fold_count)):
        scoring = [row for (index, row) in enumerate(evidence_units) if int(index) % int(fold_count) == int(fold_index)]
        fitting = [row for (index, row) in enumerate(evidence_units) if int(index) % int(fold_count) != int(fold_index)]
        if fitting and scoring:
            folds.append((fitting, scoring))
    return (folds, heldout_axis)

def _candidate_weak_integral_rotating_crossfit_bic(terms, initial_coefficients, mask, folds, dt, d, maximum_lag, extra_parameter_count=0, cache_term_values=False):
    scores = []
    squared_error = 0.0
    observation_count = 0
    fold_scores = _compute_calls('rotating_weak_folds', [
        ('_candidate_weak_integral_validation_bic', (terms, initial_coefficients, mask, fitting, scoring, float(dt), int(d)),
         {'maximum_lag': int(maximum_lag), 'cache_term_values': bool(cache_term_values)}, False, False)
        for fitting, scoring in folds])
    for score in fold_scores:
        count = int(score['observation_count'])
        squared_error += float(score['mse']) * float(count)
        observation_count += int(count)
        scores.append(score)
    if not scores or observation_count < 2:
        raise ValueError('insufficient rotating weak-integral folds')
    mse = float(squared_error / float(observation_count))
    parameter_count = int(np.count_nonzero(mask) + int(extra_parameter_count))
    bic = float(observation_count * math.log(max(mse, np.finfo(float).tiny)) + parameter_count * math.log(observation_count))
    representative = min(scores, key=lambda row: (float(row['bic']), float(row['mse'])))
    return {'coefficients': np.asarray(representative['coefficients'], float).copy(), 'mse': float(mse), 'bic': float(bic), 'observation_count': int(observation_count), 'parameter_count': int(parameter_count), 'fold_count': int(len(scores)), 'fold_bic': tuple((float(row['bic']) for row in scores)), 'fold_mse': tuple((float(row['mse']) for row in scores))}

@_single_blas_thread
def _operator_generic_shared_rotating_weak_scores(public_rows, folds, dt, d, maximum_lag, parallel_worker_cap=None):
    _AFFINE_SHARED_WEAK_SUPPORT_CACHE.clear()
    term_catalog = {}
    for row in public_rows:
        for term in row['terms']:
            key = term_structural_key(term)
            if key not in term_catalog:
                term_catalog[key] = term
    union_terms = list(term_catalog.values())
    union_index = {term_structural_key(term): int(index) for (index, term) in enumerate(union_terms)}
    if not union_terms:
        return ([None for _ in public_rows], [{'source_index': int(row.get('source_index', index)), 'error': "ValueError('empty shared weak-integral term bank')"} for (index, row) in enumerate(public_rows)], {'unique_term_count': 0, 'evidence_block_count': 0, 'fold_count': int(len(folds))})
    unique_trajectories = {}
    for fitting, scoring in folds:
        for trajectory in list(fitting) + list(scoring):
            unique_trajectories.setdefault(id(trajectory), trajectory)
    evidence_results = _compute_calls('shared_weak_bank_preparation', [
        ('_compute_shared_evidence_item', (trajectory, union_terms, dt, d, maximum_lag), {}, False, False)
        for trajectory in unique_trajectories.values()])
    evidence_bank = {}
    for (identity, trajectory), item in zip(unique_trajectories.items(), evidence_results):
        item['trajectory'] = trajectory
        evidence_bank[identity] = item
    def evidence_item(trajectory):
        return evidence_bank[id(trajectory)]
    fold_banks = []
    for (fitting, scoring) in folds:
        fitting_items = [evidence_item(row) for row in fitting]
        scoring_items = [evidence_item(row) for row in scoring]
        if not fitting_items or not scoring_items:
            raise ValueError('insufficient shared rotating weak folds')
        scoring_states = np.concatenate([item['states'] for item in scoring_items], axis=0)
        scoring_scale = np.std(scoring_states, axis=0)
        scoring_scale = np.where(np.isfinite(scoring_scale) & (scoring_scale > 1e-12), scoring_scale, 1.0)
        fold_banks.append({'fitting_design': np.concatenate([item['design'] for item in fitting_items], axis=0), 'fitting_targets': np.concatenate([item['targets'] for item in fitting_items], axis=0), 'scoring_design': np.concatenate([item['design'] for item in scoring_items], axis=0), 'scoring_targets': np.concatenate([item['targets'] for item in scoring_items], axis=0), 'state_scale': scoring_scale, 'fitting_lags': tuple(sorted({lag for item in fitting_items for lag in item['used_lags']})), 'scoring_lags': tuple(sorted({lag for item in scoring_items for lag in item['used_lags']}))})
    results = []
    failures = []
    shared_weak_payload = {'public_rows': public_rows, 'union_index': union_index, 'fold_banks': fold_banks, 'dimension': int(d)}
    if parallel_worker_cap is not None:
        shared_weak_payload['_parallel_worker_cap'] = max(1, int(parallel_worker_cap))
    shared_weak_results = _deterministic_affine_parallel_map('shared_weak', range(len(public_rows)), shared_weak_payload)
    for (public_index, result, error) in shared_weak_results:
        results.append(result)
        if error is not None:
            failures.append({'source_index': int(public_rows[int(public_index)].get('source_index', public_index)), 'error': str(error)})
    return (results, failures, {'unique_term_count': int(len(union_terms)), 'evidence_block_count': int(len(evidence_bank)), 'fold_count': int(len(fold_banks)), 'candidate_count': int(len(public_rows)), 'design_reuse': 'one_simpson_bank_per_unique_term_and_evidence_block'})

def _operator_generic_public_flow_rows(candidate_rows, Xva, d):
    candidate_rows = list(candidate_rows)
    unique = {}
    failures = []
    results = _compute_calls('public_flow_structures', [
        ('_compute_public_flow_row', (source, Xva, d, index), {}, False, True)
        for index, source in enumerate(candidate_rows)])
    for source_index, (ok, value) in enumerate(results):
        if not ok:
            failures.append({'source_index': int(source_index), 'error': value})
            continue
        row = value
        row['source'] = candidate_rows[source_index]
        old = unique.get(row['key'])
        if old is None or row['ordering'] < old['ordering']:
            unique[row['key']] = row
    return (list(unique.values()), failures)

def _operator_generic_preweak_global_evidence_front(public_rows, incumbent_key):
    rows = list(public_rows)
    objectives = []
    finite_evidence = []
    for row in rows:
        ordering = tuple(row.get('ordering', ()))
        one_step = float(ordering[0] if len(ordering) > 0 else float('inf'))
        semigroup = float(ordering[1] if len(ordering) > 1 else float('inf'))
        complexity = float(row.get('complexity', float('inf')))
        parameter_count = int(row.get('parameter_count', 0))
        objectives.append((one_step, semigroup, complexity, parameter_count))
        finite_evidence.append(bool(np.isfinite(one_step) and np.isfinite(semigroup) and np.isfinite(complexity)))
    pareto_indices = []
    finite_indices = [index for (index, finite) in enumerate(finite_evidence) if finite]
    for index in finite_indices:
        objective = objectives[index]
        dominated = False
        for other_index in finite_indices:
            if other_index == index:
                continue
            other = objectives[other_index]
            if all((left <= right for (left, right) in zip(other, objective))) and any((left < right for (left, right) in zip(other, objective))):
                dominated = True
                break
        if not dominated:
            pareto_indices.append(int(index))
    unresolved_indices = [int(index) for (index, finite) in enumerate(finite_evidence) if not finite]
    internal_scalar_indices = [int(index) for (index, row) in enumerate(rows) if bool(row.get('source', {}).get('declares_internal_scalar_leaf_model', False))]
    incumbent_indices = [int(index) for (index, row) in enumerate(rows) if row.get('key') == incumbent_key]
    primary_indices = set(pareto_indices + unresolved_indices + internal_scalar_indices + incumbent_indices)
    retained_source_indices = {int(rows[index].get('source_index', -1)) for index in primary_indices}
    additive_closure_indices = [int(index) for (index, row) in enumerate(rows) if bool(row.get('witnessed_additive_completion', False)) and int(row.get('source_index', -1)) in retained_source_indices]
    retained_indices = sorted(primary_indices | set(additive_closure_indices))
    if not retained_indices:
        retained_indices = list(range(len(rows)))
    retained = [rows[index] for index in retained_indices]
    return (retained, {'input_structure_count': int(len(rows)), 'finite_upstream_evidence_count': int(sum(finite_evidence)), 'global_pareto_count': int(len(pareto_indices)), 'unresolved_upstream_evidence_count': int(len(unresolved_indices)), 'internal_scalar_topology_count': int(len(internal_scalar_indices)), 'incumbent_structure_count': int(len(incumbent_indices)), 'retained_source_count': int(len(retained_source_indices)), 'retained_additive_closure_count': int(len(additive_closure_indices)), 'retained_structure_count': int(len(retained)), 'selection_policy': 'global_nondomination_in_common_upstream_one_step_semigroup_public_description_and_parameter_dimension_plus_unresolved_evidence_declared_internal_scalar_topologies_incumbent_and_witnessed_additive_closures_of_retained_sources'})

def _operator_generic_witnessed_additive_completion_rows(public_rows, d):
    link_catalog = {}
    for row in public_rows:
        coefficients = np.asarray(row['coefficients'], float)
        mask = np.asarray(row['mask'], bool)
        for (term_index, term) in enumerate(row['terms']):
            if term.op not in ('const', 'x'):
                continue
            key = term_structural_key(term)
            record = link_catalog.setdefault(key, {'term': term, 'values': [[] for _ in range(int(d))]})
            for output in range(int(d)):
                if term_index < mask.shape[0] and bool(mask[int(term_index), int(output)]) and (abs(float(coefficients[int(term_index), int(output)])) > 0.0):
                    record['values'][int(output)].append(float(coefficients[int(term_index), int(output)]))
    if not link_catalog:
        return ([], {'witnessed_additive_link_count': 0, 'completed_structure_count': 0})
    completed = []
    seen = {row['key'] for row in public_rows}
    witnessed_link_count = int(sum((1 for record in link_catalog.values() for values in record['values'] if values)))
    for row in public_rows:
        if not any((term.op not in ('const', 'c', 'x') for term in row['terms'])):
            continue
        terms = list(row['terms'])
        coefficients = np.asarray(row['coefficients'], float).copy()
        mask = np.asarray(row['mask'], bool).copy()
        index_by_key = {term_structural_key(term): int(index) for (index, term) in enumerate(terms)}
        changed = False
        for (key, record) in sorted(link_catalog.items(), key=lambda item: item[0]):
            term_index = index_by_key.get(key)
            if term_index is None:
                terms.append(record['term'])
                coefficients = np.vstack((coefficients, np.zeros((1, int(d)), float)))
                mask = np.vstack((mask, np.zeros((1, int(d)), bool)))
                term_index = len(terms) - 1
                index_by_key[key] = int(term_index)
            for (output, values) in enumerate(record['values']):
                if not values or bool(mask[int(term_index), int(output)]):
                    continue
                ordered_values = sorted((float(value) for value in values))
                coefficients[int(term_index), int(output)] = float(np.median(np.asarray(ordered_values, float)))
                if coefficients[int(term_index), int(output)] == 0.0:
                    coefficients[int(term_index), int(output)] = float(ordered_values[0])
                mask[int(term_index), int(output)] = True
                changed = True
        if not changed:
            continue
        key = tuple(((term_structural_key(term), tuple((int(value) for value in mask[index]))) for (index, term) in enumerate(terms)))
        if key in seen:
            continue
        seen.add(key)
        source = dict(row['source'])
        source['tag'] = str(source.get('tag', 'candidate')) + '_witnessed_additive_completion'
        public = {'terms': list(terms), 'C': coefficients}
        completed.append({**row, 'source': source, 'terms': list(terms), 'coefficients': coefficients, 'mask': mask, 'key': key, 'parameter_count': int(np.count_nonzero(mask)), 'complexity': float(candidate_structural_cost(public)), 'witnessed_additive_completion': True})
    return (completed, {'witnessed_additive_link_count': int(witnessed_link_count), 'completed_structure_count': int(len(completed))})

def _operator_generic_witness_library(candidate_rows, Xva, d):
    catalog = {}
    votes = {}
    for source in candidate_rows:
        try:
            (terms, coefficients, mask, _) = _public_flow_structure(source, Xva, int(d))
        except Exception:
            continue
        coefficients = np.asarray(coefficients, float)
        mask = np.asarray(mask, bool)
        for (row_index, term) in enumerate(terms):
            active_outputs = []
            if row_index < mask.shape[0]:
                active_outputs = [int(output) for output in range(int(d)) if bool(mask[int(row_index), int(output)]) and abs(float(coefficients[int(row_index), int(output)])) > 0.0]
            if not active_outputs:
                continue
            seen_inside_root = set()
            for node in term_dag_nodes(term):
                if node.op == 'c':
                    continue
                key = term_structural_key(node)
                if key in seen_inside_root:
                    continue
                seen_inside_root.add(key)
                ordering = (float(operator_complexity(node)), key)
                old = catalog.get(key)
                if old is None or ordering < old[0]:
                    catalog[key] = (ordering, node)
                counts = votes.setdefault(key, np.zeros(int(d), int))
                for output in active_outputs:
                    counts[int(output)] += 1
    ordered = [value[1] for (_, value) in sorted(catalog.items(), key=lambda item: item[1][0])]
    return (ordered, {key: tuple((int(np.sum(counts)) for _ in range(int(d)))) for (key, counts) in votes.items()})

def _operator_generic_weak_design(terms, trajectories, dt, d, maximum_lag):
    design_rows = []
    target_rows = []
    state_rows = []
    used_lags = set()
    evidence = _compute_calls('dag_weak_design_blocks', [
        ('_compute_weak_rows', (trajectory, terms, dt, d, maximum_lag, False), {}, False, False)
        for trajectory in trajectories])
    for designs, targets, lags, states in evidence:
        design_rows.extend(designs)
        target_rows.extend(targets)
        state_rows.extend(states)
        used_lags.update(lags)
    if not design_rows:
        raise ValueError('no weak-integral equations for DAG library')
    return (np.concatenate(design_rows, axis=0), np.concatenate(target_rows, axis=0), np.concatenate(state_rows, axis=0), tuple(sorted((int(value) for value in used_lags))))

def _candidate_flow_batched_witnessed_dag_augmentations(seed_item, witness_library, output_votes, fitting_trajectories, scoring_trajectories, dt, d, block_steps, likelihood_delta, state_space_enabled=True, global_weak_bic_limit=None, shared_weak_design_cache=None, shared_observed_start_cache=None, global_observed_start_bic_limit=None, shared_global_proposal_pool=None, allowed_proposal_keys=None, evaluate_observed_start=True):
    (_, _, seed_row, seed_fit) = seed_item
    seed_terms = list(seed_row['terms'])
    seed_mask = np.asarray(seed_row['mask'], bool).copy()
    term_by_key = {term_structural_key(term): term for term in witness_library}
    for term in seed_terms:
        term_by_key.setdefault(term_structural_key(term), term)
    for term in witness_library:
        term_by_key.setdefault(term_structural_key(term), term)
    all_terms = list(term_by_key.values())
    all_index = {term_structural_key(term): index for (index, term) in enumerate(all_terms)}
    seed_to_all = np.asarray([all_index[term_structural_key(term)] for term in seed_terms], int)
    design_key = tuple((term_structural_key(term) for term in all_terms))
    cached_designs = shared_weak_design_cache.get(design_key) if shared_weak_design_cache is not None else None
    if cached_designs is None:
        fitting_bundle = _operator_generic_weak_design(all_terms, fitting_trajectories, float(dt), int(d), int(block_steps))
        scoring_bundle = _operator_generic_weak_design(all_terms, scoring_trajectories, float(dt), int(d), int(block_steps))
        cached_designs = (fitting_bundle, scoring_bundle)
        if shared_weak_design_cache is not None:
            shared_weak_design_cache[design_key] = cached_designs
    (fitting_design, fitting_targets, _, fitting_lags) = cached_designs[0]
    (scoring_design, scoring_targets, scoring_states, scoring_lags) = cached_designs[1]
    state_scale = np.std(scoring_states, axis=0)
    state_scale = np.where(np.isfinite(state_scale) & (state_scale > 1e-12), state_scale, 1.0)
    row_count = int(scoring_design.shape[0])
    observation_count = max(2, int(row_count * int(d)))
    base_coefficients = np.zeros((len(all_terms), int(d)), float)
    base_predictions = np.zeros_like(scoring_targets)
    fitting_models = {}
    for output in range(int(d)):
        active_seed = np.flatnonzero(seed_mask[:, int(output)])
        active_all = seed_to_all[active_seed]
        if active_all.size:
            matrix = fitting_design[:, active_all]
            inverse = np.linalg.pinv(matrix, rcond=np.sqrt(np.finfo(float).eps))
            solution = inverse @ fitting_targets[:, int(output)]
            base_coefficients[active_all, int(output)] = solution
            base_predictions[:, int(output)] = scoring_design[:, active_all] @ solution
        else:
            matrix = np.zeros((fitting_design.shape[0], 0), float)
            inverse = np.zeros((0, fitting_design.shape[0]), float)
        fitting_models[int(output)] = (active_all, matrix, inverse)
    base_normalized = (base_predictions - scoring_targets) / state_scale[None, :]
    base_sse_by_output = np.sum(base_normalized * base_normalized, axis=0)
    base_sse = float(np.sum(base_sse_by_output))
    base_parameter_count = int(np.count_nonzero(seed_mask))
    base_mse = float(base_sse / observation_count)
    base_bic = float(observation_count * math.log(max(base_mse, np.finfo(float).tiny)) + base_parameter_count * math.log(observation_count))
    proposals = []
    failures = []
    seed_index = {term_structural_key(term): index for (index, term) in enumerate(seed_terms)}
    for output in range(int(d)):
        (active_all, matrix, inverse) = fitting_models[int(output)]
        target = fitting_targets[:, int(output)]
        if active_all.size:
            fitting_residual = target - matrix @ (inverse @ target)
        else:
            fitting_residual = target.copy()
        candidate_indices = []
        candidate_terms = []
        for term in witness_library:
            key = term_structural_key(term)
            votes = output_votes.get(key, tuple((0 for _ in range(int(d)))))
            if output >= len(votes) or int(votes[output]) < 1:
                continue
            existing = seed_index.get(key)
            if existing is not None and bool(seed_mask[int(existing), int(output)]):
                continue
            candidate_indices.append(int(all_index[key]))
            candidate_terms.append(term)
        if not candidate_indices:
            continue
        candidate_indices_array = np.asarray(candidate_indices, int)
        fitting_columns = fitting_design[:, candidate_indices_array]
        if active_all.size:
            projection = inverse @ fitting_columns
            conditional_columns = fitting_columns - matrix @ projection
        else:
            projection = np.zeros((0, len(candidate_indices)), float)
            conditional_columns = fitting_columns.copy()
        denominator = np.sum(conditional_columns * conditional_columns, axis=0)
        tolerance = float(np.finfo(float).eps * max(conditional_columns.shape) * max(1.0, float(np.max(denominator, initial=0.0))))
        valid = np.isfinite(denominator) & (denominator > tolerance)
        addition = np.zeros(len(candidate_indices), float)
        addition[valid] = conditional_columns[:, valid].T @ fitting_residual / denominator[valid]
        for (local_index, (term_index, term)) in enumerate(zip(candidate_indices, candidate_terms)):
            if not bool(valid[int(local_index)]) or not np.isfinite(addition[int(local_index)]):
                continue
            active_solution = inverse @ target if active_all.size else np.asarray([], float)
            if active_all.size:
                active_solution = active_solution - projection[:, int(local_index)] * addition[int(local_index)]
            score_prediction = scoring_design[:, active_all] @ active_solution if active_all.size else np.zeros(row_count, float)
            score_prediction = score_prediction + scoring_design[:, int(term_index)] * addition[int(local_index)]
            residual = (score_prediction - scoring_targets[:, int(output)]) / float(state_scale[int(output)])
            child_output_sse = float(residual @ residual)
            child_sse = float(base_sse - base_sse_by_output[int(output)] + child_output_sse)
            child_mse = float(child_sse / observation_count)
            child_parameter_count = int(base_parameter_count + 1)
            child_bic = float(observation_count * math.log(max(child_mse, np.finfo(float).tiny)) + child_parameter_count * math.log(observation_count))
            proposals.append({'bic': float(child_bic), 'mse': float(child_mse), 'output': int(output), 'term': term, 'term_index': int(term_index), 'active_solution': np.asarray(active_solution, float).copy(), 'conditional_column': np.asarray(conditional_columns[:, int(local_index)], float).copy(), 'addition': float(addition[int(local_index)]), 'witness_count': int(output_votes[term_structural_key(term)][int(output)])})
    improving = [row for row in proposals if float(row['bic']) < float(base_bic)]
    if not improving:
        return ([], failures, {'base_weak_bic': float(base_bic), 'proposal_count': int(len(proposals)), 'positive_bic_count': 0, 'relative_likelihood_count': 0, 'function_rank_count': 0, 'global_weak_evidence_count': 0, 'retained_best_weak_bic': float('inf'), 'screen_only': bool(not state_space_enabled), 'fitting_lags': fitting_lags, 'scoring_lags': scoring_lags})
    best_bic = min((float(row['bic']) for row in improving))
    plausible = [row for row in improving if float(row['bic']) <= best_bic + float(likelihood_delta)]
    plausible.sort(key=lambda row: (float(row['bic']), float(operator_complexity(row['term'])), term_structural_key(row['term']), int(row['output'])))
    retained = []
    basis_by_output = {int(output): [] for output in range(int(d))}
    first_norm = None
    rank_tolerance = float(math.sqrt(np.finfo(float).eps) * max(1, fitting_design.shape[0] * int(d)))
    for row in plausible:
        output = int(row['output'])
        residual = np.asarray(row['conditional_column'], float).copy()
        for direction in basis_by_output[output]:
            residual -= direction * float(direction @ residual)
        norm = float(np.linalg.norm(residual))
        if first_norm is None and np.isfinite(norm) and (norm > 0.0):
            first_norm = norm
        if first_norm is None or not np.isfinite(norm) or norm <= rank_tolerance * first_norm:
            continue
        basis_by_output[output].append(residual / norm)
        retained.append(row)
    local_rank_count = int(len(retained))
    retained_best_weak_bic = float(min((row['bic'] for row in retained), default=float('inf')))
    if global_weak_bic_limit is not None:
        retained = [row for row in retained if float(row['bic']) <= float(global_weak_bic_limit)]
    seed_support_key = seed_row.get('key')
    for proposal in retained:
        proposal_key = (seed_support_key, term_structural_key(proposal['term']), int(proposal['output']))
        proposal['global_proposal_key'] = proposal_key
        if shared_global_proposal_pool is not None:
            shared_global_proposal_pool.append({'key': proposal_key, 'bic': float(proposal['bic']), 'output': int(proposal['output']), 'term': proposal['term'], 'conditional_column': np.asarray(proposal['conditional_column'], float).copy()})
    if allowed_proposal_keys is not None:
        retained = [row for row in retained if row['global_proposal_key'] in allowed_proposal_keys]
    observed_start_rows = []
    for proposal in retained if bool(evaluate_observed_start) else ():
        term = proposal['term']
        key = term_structural_key(term)
        output = int(proposal['output'])
        cache_key = (seed_support_key, key, int(output))
        cached_observed = shared_observed_start_cache.get(cache_key) if shared_observed_start_cache is not None else None
        if cached_observed is None:
            existing = seed_index.get(key)
            observed_terms = list(seed_terms)
            observed_mask = seed_mask.copy()
            observed_coefficients = np.asarray(base_coefficients[seed_to_all], float).copy()
            active_seed = np.flatnonzero(seed_mask[:, int(output)])
            observed_coefficients[active_seed, int(output)] = np.asarray(proposal['active_solution'], float)
            if existing is None:
                observed_terms.append(term)
                observed_mask = np.vstack((observed_mask, np.zeros((1, int(d)), bool)))
                observed_mask[-1, int(output)] = True
                added = np.zeros((1, int(d)), float)
                added[0, int(output)] = float(proposal['addition'])
                observed_coefficients = np.vstack((observed_coefficients, added))
            else:
                observed_mask[int(existing), int(output)] = True
                observed_coefficients[int(existing), int(output)] = float(proposal['addition'])
            try:
                observed = _candidate_flow_observed_start_prescreen(observed_terms, observed_coefficients, observed_mask, scoring_trajectories, float(dt), int(d), int(block_steps), max_substep=0.02)
                cached_observed = (float(observed['bic']), float(observed['mse']))
            except Exception:
                cached_observed = (float('inf'), float('inf'))
            if shared_observed_start_cache is not None:
                shared_observed_start_cache[cache_key] = cached_observed
        proposal['observed_start_bic'] = float(cached_observed[0])
        proposal['observed_start_mse'] = float(cached_observed[1])
        observed_start_rows.append(proposal)
    retained_best_observed_start_bic = float(min((row['observed_start_bic'] for row in observed_start_rows if np.isfinite(float(row['observed_start_bic']))), default=float('inf')))
    if not bool(evaluate_observed_start):
        retained = list(retained)
    elif global_observed_start_bic_limit is not None:
        retained = [row for row in observed_start_rows if float(row['observed_start_bic']) <= float(global_observed_start_bic_limit)]
    else:
        retained = list(observed_start_rows)
    if not bool(state_space_enabled):
        screen_diagnostics = {'proposal_count': int(len(proposals)), 'retained_best_weak_bic': float(retained_best_weak_bic), 'retained_best_observed_start_bic': float(retained_best_observed_start_bic), 'fitting_lags': fitting_lags, 'scoring_lags': scoring_lags}
        return ([], failures, screen_diagnostics)
    state_payload = {'proposals': retained, 'seed_terms': seed_terms, 'seed_mask': seed_mask, 'seed_index': seed_index, 'seed_row': seed_row, 'base_coefficients': base_coefficients, 'seed_to_all': seed_to_all, 'fitting': fitting_trajectories, 'scoring': scoring_trajectories, 'dt': float(dt), 'dimension': int(d), 'block_steps': int(block_steps)}
    trajectory_points = int(sum((np.asarray(values).shape[0] for values in list(fitting_trajectories) + list(scoring_trajectories))))
    work_units = int(trajectory_points * int(block_steps) * (int(d) + max(1, int(base_parameter_count + 1))))
    minimum_parallel_tasks = 2 if work_units >= _PROCESS_PARALLEL_MIN_WORK_UNITS else int(len(retained)) + 1
    state_results = _deterministic_affine_parallel_map('augmentation_state_fit', range(len(retained)), state_payload, minimum_parallel_tasks=minimum_parallel_tasks)
    rows = []
    for (_, state_row, error) in state_results:
        if state_row is not None:
            rows.append(state_row)
        elif error is not None:
            failures.append(error)
    return (rows, failures, {'base_weak_bic': float(base_bic), 'proposal_count': int(len(proposals)), 'positive_bic_count': int(len(improving)), 'relative_likelihood_count': int(len(plausible)), 'function_rank_count': int(local_rank_count), 'global_weak_evidence_count': int(len(retained)), 'retained_best_weak_bic': float(retained_best_weak_bic), 'observed_start_count': int(len(observed_start_rows)), 'retained_best_observed_start_bic': float(retained_best_observed_start_bic), 'global_weak_bic_limit': None if global_weak_bic_limit is None else float(global_weak_bic_limit), 'global_observed_start_bic_limit': None if global_observed_start_bic_limit is None else float(global_observed_start_bic_limit), 'screen_only': False, 'state_space_count': int(len(rows)), 'fitting_lags': fitting_lags, 'scoring_lags': scoring_lags})

def _operator_generic_scalar_leaf_parameterization(terms, coefficients, mask, fitting_states, workspace=None):
    terms = list(terms)
    coefficients = np.asarray(coefficients, float)
    mask = np.asarray(mask, bool)
    fitting_states = np.asarray(fitting_states, float)
    local_workspace = {} if workspace is None else workspace
    invariants = local_workspace.get('invariants')
    if invariants is None:
        row_records = []
        records = []
        for (row_index, term) in enumerate(terms):
            if row_index >= mask.shape[0] or not np.any(mask[row_index]):
                continue
            values = np.asarray(term_scalar_leaf_values(term), float)
            if values.size == 0 or not np.all(np.isfinite(values)):
                continue
            row_records.append((int(row_index), values.copy()))
            for (local_index, value) in enumerate(values):
                records.append((int(row_index), int(local_index), float(value)))
        if not records:
            return None
        base_values = feature_uncached(fitting_states, terms)
        row_lookup = {row_index: values for (row_index, values) in row_records}
        derivatives = []
        for (row_index, local_index, value) in records:
            step = float(1e-05 * (1.0 + abs(value)))
            plus = row_lookup[row_index].copy()
            minus = row_lookup[row_index].copy()
            plus[int(local_index)] += step
            minus[int(local_index)] -= step
            plus_term = term_with_scalar_leaf_values(terms[row_index], plus)
            minus_term = term_with_scalar_leaf_values(terms[row_index], minus)
            derivative = (np.asarray(plus_term.eval(fitting_states), float) - np.asarray(minus_term.eval(fitting_states), float)) / (2.0 * step)
            derivatives.append(np.asarray(derivative, float))
        derivative_matrix = np.column_stack(derivatives)
        invariants = (tuple(row_records), tuple(records), np.asarray(base_values, float), np.asarray(derivative_matrix, float))
        local_workspace['invariants'] = invariants
    (row_records, records, base_values, derivative_matrix) = invariants
    sample_count = int(fitting_states.shape[0])
    output_count = int(mask.shape[1])
    row_lookup = {row_index: values for (row_index, values) in row_records}
    sensitivity_blocks = np.empty((sample_count, output_count, len(records)), float)
    for record_index, (row_index, _, _) in enumerate(records):
        sensitivity_blocks[:, :, int(record_index)] = derivative_matrix[:, int(record_index), None] * coefficients[int(row_index)][None, :]
    qr_cache = local_workspace.setdefault('qr', {})
    for output in range(output_count):
        active_rows = np.flatnonzero(mask[:, int(output)])
        if not active_rows.size:
            continue
        block = sensitivity_blocks[:, int(output), :]
        if not np.any(block):
            continue
        qr_key = tuple((int(value) for value in active_rows))
        output_q = qr_cache.get(qr_key)
        if output_q is None:
            output_outer = np.asarray(base_values[:, active_rows], float)
            (output_q, _) = np.linalg.qr(output_outer, mode='reduced')
            qr_cache[qr_key] = output_q
        sensitivity_blocks[:, int(output), :] = block - output_q @ (output_q.T @ block)
    sensitivity = sensitivity_blocks.reshape(sample_count * output_count, len(records))
    norms = np.linalg.norm(sensitivity, axis=0)
    finite = np.isfinite(norms) & (norms > np.finfo(float).tiny)
    if not np.any(finite):
        return None
    residual = sensitivity.copy()
    selected = []
    first_norm = None
    rank_tolerance = float(math.sqrt(np.finfo(float).eps) * max(sensitivity.shape))
    available = set((int(index) for index in np.flatnonzero(finite)))
    while available:
        pivot = min(available, key=lambda index: (-float(np.linalg.norm(residual[:, int(index)])), records[int(index)][0], records[int(index)][1]))
        pivot_norm = float(np.linalg.norm(residual[:, int(pivot)]))
        if first_norm is None:
            first_norm = pivot_norm
        if not np.isfinite(pivot_norm) or pivot_norm <= rank_tolerance * first_norm:
            break
        direction = residual[:, int(pivot)] / pivot_norm
        selected.append(int(pivot))
        available.remove(int(pivot))
        for index in tuple(available):
            residual[:, int(index)] -= direction * float(direction @ residual[:, int(index)])
    if not selected:
        return None
    start = np.asarray([records[index][2] for index in selected], float)
    return {'records': tuple(records), 'selected_indices': tuple(selected), 'start': start, 'row_values': {key: value.copy() for (key, value) in row_lookup.items()}, 'projected_sensitivity_rank': int(len(selected)), 'projected_sensitivity_norms': tuple((float(norms[index]) for index in selected))}

def _operator_generic_replace_scalar_leaves(terms, parameterization, values):
    terms = list(terms)
    values = np.asarray(values, float).reshape(-1)
    selected = parameterization['selected_indices']
    if values.size != len(selected):
        raise ValueError('invalid generic scalar parameter vector')
    row_values = {int(row): np.asarray(row_data, float).copy() for (row, row_data) in parameterization['row_values'].items()}
    records = parameterization['records']
    for (parameter_index, record_index) in enumerate(selected):
        (row_index, local_index, _) = records[int(record_index)]
        row_values[int(row_index)][int(local_index)] = float(values[int(parameter_index)])
    for (row_index, leaf_values) in row_values.items():
        terms[int(row_index)] = term_with_scalar_leaf_values(terms[int(row_index)], leaf_values)
    return terms

def _weak_integral_refine_operator_generic_scalar_leaves(terms, coefficients, mask, fitting_trajectories, scoring_trajectories, dt, d, maximum_lag, maxiter=32, rotating_folds=None, cache_term_values=False):
    fitting_states = np.concatenate(fitting_trajectories, axis=0)
    parameterization = _operator_generic_scalar_leaf_parameterization(terms, coefficients, mask, fitting_states)
    if parameterization is None:
        raise ValueError('no identifiable scalar leaf')
    start = np.asarray(parameterization['start'], float)
    evidence_units = int(len(fitting_trajectories) * int(d))
    if int(start.size) >= max(2, evidence_units):
        raise ValueError('insufficient independent evidence for scalar leaves')
    inner_split = max(1, int(math.floor(0.75 * len(fitting_trajectories))))
    inner_split = min(inner_split, len(fitting_trajectories) - 1)
    if inner_split < 1:
        raise ValueError('insufficient inner trajectories for scalar profile')
    inner_fitting = list(fitting_trajectories[:inner_split])
    inner_scoring = list(fitting_trajectories[inner_split:])
    if not inner_fitting or not inner_scoring:
        raise ValueError('empty inner scalar-profile split')
    cache = {}
    rotating_folds = list(rotating_folds or [])
    rotating_profile = bool(rotating_folds)

    def objective(parameters):
        parameters = np.asarray(parameters, float).reshape(-1)
        key = parameters.tobytes()
        if key in cache:
            return cache[key][0]
        if parameters.shape != start.shape or not np.all(np.isfinite(parameters)) or np.max(np.abs(parameters)) > 16.0:
            cache[key] = (1e+100, None, None)
            return cache[key][0]
        try:
            trial_terms = _operator_generic_replace_scalar_leaves(terms, parameterization, parameters)
            if rotating_profile:
                score = _candidate_weak_integral_rotating_crossfit_bic(trial_terms, coefficients, mask, rotating_folds, float(dt), int(d), maximum_lag=int(maximum_lag), extra_parameter_count=int(start.size), cache_term_values=bool(cache_term_values))
                penalized = float(score['bic'])
            else:
                score = _candidate_weak_integral_validation_bic(trial_terms, coefficients, mask, inner_fitting, inner_scoring, float(dt), int(d), maximum_lag=int(maximum_lag), cache_term_values=bool(cache_term_values))
                penalized = float(score['bic']) + float(start.size * math.log(max(2, int(score['observation_count']))))
            cache[key] = (float(penalized), trial_terms, score)
        except Exception:
            cache[key] = (1e+100, None, None)
        return cache[key][0]
    starts = [start]
    for coordinate in range(int(start.size)):
        for factor in (0.5, 2.0):
            trial = start.copy()
            trial[int(coordinate)] *= float(factor)
            if trial[int(coordinate)] == start[int(coordinate)]:
                trial[int(coordinate)] = float(factor - 1.0)
            starts.append(trial)
    _compute_cached_parameter_batch('scalar_leaf_coarse_starts', cache, starts,
        '_compute_scalar_leaf_objective', (start, terms, parameterization,
        coefficients, mask, inner_fitting, inner_scoring, dt, d, maximum_lag,
        rotating_folds, cache_term_values))
    coarse_best = min(starts, key=lambda values: (float(objective(values)), values.tobytes()))
    best = np.asarray(coarse_best, float)
    best_inner_bic = float(objective(best))
    try:
        result = minimize(objective, np.clip(best, -16.0, 16.0), method='Nelder-Mead', options={'maxiter': int(max(int(maxiter), 48 * int(start.size))), 'xatol': 1e-06, 'fatol': 1e-06, 'adaptive': True, 'disp': False})
        values = np.asarray(result.x if np.all(np.isfinite(result.x)) else best, float)
        value = float(objective(values))
        if value < best_inner_bic:
            best = values
            best_inner_bic = value
    except Exception:
        pass
    try:
        refined_terms = _operator_generic_replace_scalar_leaves(terms, parameterization, best)
        score = _candidate_weak_integral_validation_bic(refined_terms, coefficients, mask, fitting_trajectories, scoring_trajectories, float(dt), int(d), maximum_lag=int(maximum_lag), cache_term_values=bool(cache_term_values))
        outer_penalized_bic = float(score['bic']) + float(start.size * math.log(max(2, int(score['observation_count']))))
    except Exception:
        (refined_terms, score, outer_penalized_bic) = (None, None, float('inf'))
    if refined_terms is None or score is None or (not np.isfinite(best_inner_bic)) or (not np.isfinite(outer_penalized_bic)):
        raise FloatingPointError('generic scalar leaf refinement failed')
    return (list(refined_terms), np.asarray(best, float), dict(score), {'internal_parameter_count': int(start.size), 'projected_sensitivity_rank': int(parameterization['projected_sensitivity_rank']), 'projected_sensitivity_norms': tuple(parameterization['projected_sensitivity_norms']), 'start_parameters': tuple((float(value) for value in start)), 'refined_parameters': tuple((float(value) for value in best)), 'inner_profile_fitting_trajectory_count': int(len(inner_fitting)), 'inner_profile_scoring_trajectory_count': int(len(inner_scoring)), 'inner_profile_penalized_weak_integral_bic': float(best_inner_bic), 'scalar_profile_mode': 'rotating_out_of_fold_weak_integral' if rotating_profile else 'nested_primary_split_weak_integral', 'rotating_profile_fold_count': int(len(rotating_folds)), 'penalized_weak_integral_bic': float(outer_penalized_bic), 'weak_integral_mse': float(score['mse']), 'exact_term_value_cache': bool(cache_term_values), 'parameterization': 'all_active_dag_scalar_leaves_projected_against_outer_coefficient_span'})

def koopman_candidate_flow_challenge_operator_generic(incumbent, candidates, flow_source, Xva, dt, d):
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    block_steps = max(2, min(8, int(32 // internal_steps)))
    likelihood_delta = float(-2.0 * math.log(MIN_PREDICTIVE_AIC_RELATIVE_LIKELIHOOD))
    diagnostics = {'triggered': False, 'accepted': False}
    trajectories = _flow_source_trajectories(flow_source, int(d))
    if not trajectories:
        diagnostics['skipped_reason'] = 'no_ordered_raw_trajectory'
        return (dict(incumbent), diagnostics)
    (fitting, scoring, _) = _operator_generic_flow_split(trajectories, int(block_steps))
    (rotating_folds, _) = _operator_generic_rotating_flow_folds(trajectories, int(block_steps))
    if not fitting or not scoring or (not rotating_folds):
        diagnostics['skipped_reason'] = 'insufficient_heldout_flow_blocks'
        return (dict(incumbent), diagnostics)
    diagnostics['triggered'] = True
    try:
        (incumbent_terms, incumbent_coefficients, incumbent_mask, incumbent_key) = _public_flow_structure(incumbent, Xva, int(d))
        fitting_states = np.concatenate(fitting, axis=0)
        fitting_scale = np.std(fitting_states, axis=0)
        fitting_scale = np.where(np.isfinite(fitting_scale) & (fitting_scale > 1e-12), fitting_scale, 1.0)
        frozen = _latent_block_candidate_flow_score(incumbent_terms, incumbent_coefficients, incumbent_mask, scoring, float(dt), int(d), fitting_scale, block_steps=int(block_steps), max_substep=0.02, max_nfev=60)
    except Exception as exc:
        diagnostics['skipped_reason'] = 'frozen_incumbent_score_unavailable'
        return (dict(incumbent), diagnostics)
    candidate_rows = [incumbent] + [row for row in candidates if row is not None]
    (public_rows, _) = _operator_generic_public_flow_rows(candidate_rows, Xva, int(d))
    (completion_rows, _) = _operator_generic_witnessed_additive_completion_rows(public_rows, int(d))
    public_rows.extend(completion_rows)
    preweak_input_rows = list(public_rows)
    (public_rows, _) = _operator_generic_preweak_global_evidence_front(public_rows, incumbent_key)
    weak_items = []
    (weak_scores, _, _) = _operator_generic_shared_rotating_weak_scores(public_rows, rotating_folds, float(dt), int(d), maximum_lag=int(block_steps))
    for (row, weak) in zip(public_rows, weak_scores):
        if weak is not None:
            weak_row = dict(row)
            weak_row['coefficients'] = np.asarray(weak['coefficients'], float).copy()
            weak_items.append((float(weak['bic']), float(weak['mse']), weak_row, weak))
    if not weak_items:
        diagnostics['skipped_reason'] = 'no_weak_scoreable_public_structure'
        return (dict(incumbent), diagnostics)
    weak_item_by_key = {item[2]['key']: item for item in weak_items}
    scalar_topology_rows = []
    for row in public_rows:
        if not bool(row['source'].get('declares_internal_scalar_leaf_model', False)):
            continue
        internal_roots = [term for term in row['terms'] if term.op not in ('const', 'c') and len(term_scalar_leaf_values(term)) >= 2]
        if len(internal_roots) != 1:
            continue
        initial_item = weak_item_by_key.get(row['key'])
        if initial_item is None:
            continue
        scalar_topology_rows.append((float(initial_item[0]), float(initial_item[1]), internal_roots[0], row))
    scalar_topology_rows.sort(key=lambda item: (float(item[0]), operator_complexity(item[2]), term_structural_key(item[2])))
    scalar_topology_alias_representatives = _operator_generic_exact_observed_alias_representatives(scalar_topology_rows, fitting_states)
    scalar_topology_pareto = _operator_generic_evidence_complexity_pareto(scalar_topology_alias_representatives)
    scalar_topology_front = _operator_generic_function_rank_front(scalar_topology_pareto, fitting_states)
    prefront_scalar_items = []
    scalar_results = _compute_calls('prefront_scalar_topologies', [
        ('_compute_prefront_scalar_topology', (row, fitting_states, fitting, scoring, rotating_folds, dt, d, block_steps), {}, False, False)
        for _, _, scalar_root, row in scalar_topology_front])
    prefront_scalar_items.extend(item for item in scalar_results if item is not None)
    weak_items.extend(prefront_scalar_items)
    minimum_weak_bic = min((float(item[0]) for item in weak_items))
    weak_front = [item for item in weak_items if float(item[0]) <= minimum_weak_bic + likelihood_delta or item[2]['key'] == incumbent_key]
    _release_completed_search_memoization()
    state_items = []
    state_payload = {'items': weak_front, 'fitting': fitting, 'scoring': scoring, 'dt': float(dt), 'dimension': int(d), 'block_steps': int(block_steps), 'evidence_key': _affine_weak_evidence_key(fitting, scoring, np.empty((0, int(d)), float), float(dt), int(d), int(block_steps))}
    state_results = _deterministic_affine_parallel_map('state_refit', range(len(weak_front)), state_payload, minimum_parallel_tasks=2)
    for (_, state_item, _) in state_results:
        if state_item is not None:
            state_items.append(state_item)
    if not state_items:
        diagnostics['skipped_reason'] = 'no_state_space_scoreable_structure'
        return (dict(incumbent), diagnostics)
    compressed_best = min(state_items, key=lambda item: (float(item[0]), float(item[1])))
    compressed_candidate = {'terms': list(compressed_best[2]['terms']), 'C': np.asarray(compressed_best[3]['coefficients'], float).copy()}
    compressed_resolution_floor = float(max(EPS, _candidate_flow_numerical_evidence_mse_floor(min(0.02, abs(float(dt))))))
    compressed_foundational = bool(_generic_foundational_dag_resolution(compressed_candidate, int(d), observed_windows=fitting))
    compressed_multievidence_scores = None
    compressed_multievidence_resolved = False
    compressed_direct_mse = []
    compressed_weak_mse = []
    try:
        compressed_multievidence_scores = _dual_label_free_scores(_ENGINE, compressed_candidate, flow_source, Xva, float(dt), int(d))
        compressed_direct_mse = [float(row['mse']) for row in compressed_multievidence_scores.get('direct_multihorizon', ()) if np.isfinite(float(row.get('mse', float('inf'))))]
        compressed_weak_mse = [float(value) for value in compressed_multievidence_scores.get('weak_fold_mse', ()) if np.isfinite(float(value))]
        compressed_multievidence_resolved = bool(int(compressed_multievidence_scores.get('parameter_count', 0)) > 0 and len(compressed_direct_mse) >= 3 and compressed_weak_mse and all((value <= compressed_resolution_floor for value in compressed_direct_mse)) and all((value <= compressed_resolution_floor for value in compressed_weak_mse)))
    except Exception:
        pass
    if len(public_rows) < len(preweak_input_rows) and (not compressed_foundational) and (not compressed_multievidence_resolved):
        try:
            (complete_weak_scores, _, _) = _operator_generic_shared_rotating_weak_scores(preweak_input_rows, rotating_folds, float(dt), int(d), maximum_lag=int(block_steps))
            complete_weak_items = []
            for (row, weak) in zip(preweak_input_rows, complete_weak_scores):
                if weak is None:
                    continue
                weak_row = dict(row)
                weak_row['coefficients'] = np.asarray(weak['coefficients'], float).copy()
                complete_weak_items.append((float(weak['bic']), float(weak['mse']), weak_row, weak))
            complete_weak_items.extend(prefront_scalar_items)
            complete_by_key = {}
            for item in complete_weak_items:
                key = item[2]['key']
                old = complete_by_key.get(key)
                if old is None or (float(item[0]), float(item[1])) < (float(old[0]), float(old[1])):
                    complete_by_key[key] = item
            complete_weak_items = list(complete_by_key.values())
            if complete_weak_items:
                complete_minimum_weak_bic = min((float(item[0]) for item in complete_weak_items))
                complete_weak_front = [item for item in complete_weak_items if float(item[0]) <= complete_minimum_weak_bic + likelihood_delta or item[2]['key'] == incumbent_key]
                complete_state_items = []
                complete_state_payload = {'items': complete_weak_front, 'fitting': fitting, 'scoring': scoring, 'dt': float(dt), 'dimension': int(d), 'block_steps': int(block_steps), 'evidence_key': state_payload['evidence_key']}
                complete_state_results = _deterministic_affine_parallel_map('state_refit', range(len(complete_weak_front)), complete_state_payload, minimum_parallel_tasks=2)
                for (_, state_item, _) in complete_state_results:
                    if state_item is not None:
                        complete_state_items.append(state_item)
                if complete_state_items:
                    public_rows = list(preweak_input_rows)
                    weak_items = list(complete_weak_items)
                    weak_front = list(complete_weak_front)
                    state_items = list(complete_state_items)
                    minimum_weak_bic = float(complete_minimum_weak_bic)
        except Exception:
            pass
    _release_completed_search_memoization()
    (witness_library, output_votes) = _operator_generic_witness_library(candidate_rows, Xva, int(d))
    initial_best_state_bic = min((float(item[0]) for item in state_items))
    predeletion_front = [item for item in state_items if float(item[0]) <= initial_best_state_bic + likelihood_delta]
    predeletion_seeds = [item for item in predeletion_front if int(item[2].get('fixed_topology_parameter_count', 0)) == 0 and (not tuple(item[2].get('coefficient_ties', ())))]
    predeletion_items = []
    predeletion_tail_complete_item_ids = set()
    predeletion_results = _compute_calls('predeletion_seed_paths', [
        ('_candidate_flow_backward_support_path', (seed_item, fitting, scoring, float(dt), int(d), int(block_steps)),
         {'stability_bounded': bool(seed_item[2]['source'].get('koopman_constructed_subexpression_library', False))}, False, True)
        for seed_item in predeletion_seeds])
    for seed_item, (ok, result) in zip(predeletion_seeds, predeletion_results):
        if ok:
            path, _ = result
            predeletion_items.extend(path)
            predeletion_tail_complete_item_ids.add(id(seed_item))
            predeletion_tail_complete_item_ids.update(id(item) for item in path)
    state_items.extend(predeletion_items)
    augmentation_weak_design_cache = {}
    augmentation_observed_start_cache = {}
    current_front = list(state_items)
    seen_supports = {item[2]['key'] for item in state_items if id(item) not in predeletion_tail_complete_item_ids}
    while current_front:
        _release_completed_search_memoization()
        best_state_bic = min((float(item[0]) for item in current_front))
        seeds = [item for item in current_front if float(item[0]) <= best_state_bic + likelihood_delta]
        generated = []
        screened_seeds = []
        global_proposal_pool = []
        for seed_item in seeds:
            (_, _, screen) = _candidate_flow_batched_witnessed_dag_augmentations(seed_item, witness_library, output_votes, fitting, scoring, float(dt), int(d), int(block_steps), float(likelihood_delta), state_space_enabled=False, shared_weak_design_cache=augmentation_weak_design_cache, shared_observed_start_cache=augmentation_observed_start_cache, shared_global_proposal_pool=global_proposal_pool, evaluate_observed_start=False)
            weak_bic = float(screen.get('retained_best_weak_bic', float('inf')))
            if np.isfinite(weak_bic):
                screened_seeds.append((float(weak_bic), seed_item))
        if not screened_seeds:
            break
        global_best_weak_bic = min((row[0] for row in screened_seeds))
        global_weak_bic_limit = float(global_best_weak_bic + float(likelihood_delta))
        globally_evidenced_seeds = [seed_item for (weak_bic, seed_item) in screened_seeds if float(weak_bic) <= global_weak_bic_limit]
        eligible_proposals = [row for row in global_proposal_pool if float(row['bic']) <= global_weak_bic_limit]
        unique_proposals = {}
        for row in eligible_proposals:
            previous = unique_proposals.get(row['key'])
            if previous is None or float(row['bic']) < float(previous['bic']):
                unique_proposals[row['key']] = row
        ranked_proposals = sorted(unique_proposals.values(), key=lambda row: (float(row['bic']), float(operator_complexity(row['term'])), repr(row['key'])))
        global_basis_by_output = {int(output): [] for output in range(int(d))}
        global_first_norm_by_output = {int(output): None for output in range(int(d))}
        allowed_proposal_keys = set()
        global_rank_tolerance = float(math.sqrt(np.finfo(float).eps) * max(1, fitting[0].shape[0] if fitting else 1))
        for row in ranked_proposals:
            output = int(row['output'])
            residual = np.asarray(row['conditional_column'], float).copy()
            for direction in global_basis_by_output[output]:
                residual -= direction * float(direction @ residual)
            norm = float(np.linalg.norm(residual))
            first_norm = global_first_norm_by_output[output]
            if first_norm is None and np.isfinite(norm) and (norm > 0.0):
                first_norm = norm
                global_first_norm_by_output[output] = float(norm)
            if first_norm is None or not np.isfinite(norm) or norm <= global_rank_tolerance * float(first_norm):
                continue
            global_basis_by_output[output].append(residual / norm)
            allowed_proposal_keys.add(row['key'])
        if not allowed_proposal_keys:
            break
        observed_start_screens = []
        for seed_item in globally_evidenced_seeds:
            (_, _, observed_screen) = _candidate_flow_batched_witnessed_dag_augmentations(seed_item, witness_library, output_votes, fitting, scoring, float(dt), int(d), int(block_steps), float(likelihood_delta), state_space_enabled=False, global_weak_bic_limit=float(global_weak_bic_limit), shared_weak_design_cache=augmentation_weak_design_cache, shared_observed_start_cache=augmentation_observed_start_cache, allowed_proposal_keys=allowed_proposal_keys, evaluate_observed_start=True)
            observed_start_screens.append(observed_screen)
        observed_start_bics = [float(screen.get('retained_best_observed_start_bic', float('inf'))) for screen in observed_start_screens]
        finite_observed_start_bics = [value for value in observed_start_bics if np.isfinite(value)]
        global_observed_start_bic_limit = min(finite_observed_start_bics) + float(likelihood_delta) if finite_observed_start_bics else None
        for seed_item in globally_evidenced_seeds:
            (rows, _, _) = _candidate_flow_batched_witnessed_dag_augmentations(seed_item, witness_library, output_votes, fitting, scoring, float(dt), int(d), int(block_steps), float(likelihood_delta), state_space_enabled=True, global_weak_bic_limit=float(global_weak_bic_limit), shared_weak_design_cache=augmentation_weak_design_cache, shared_observed_start_cache=augmentation_observed_start_cache, global_observed_start_bic_limit=global_observed_start_bic_limit, allowed_proposal_keys=allowed_proposal_keys)
            generated.extend((row for row in rows if row[2]['key'] not in seen_supports))
        if not generated:
            break
        for item in generated:
            seen_supports.add(item[2]['key'])
        old_best = min((float(item[0]) for item in current_front))
        new_best = min((float(item[0]) for item in generated))
        state_items.extend(generated)
        if not new_best < old_best:
            break
        current_front = generated
        augmentation_weak_design_cache.clear()
        augmentation_observed_start_cache.clear()
    best_state_bic = min((float(item[0]) for item in state_items))
    best_coordinate_item = min(state_items, key=lambda item: (float(item[0]), int(item[2]['parameter_count']), float(item[2]['complexity']), str(item[2]['key'])))
    deletion_seeds = [best_coordinate_item]
    deletion_items = []
    for seed_item in deletion_seeds:
        if id(seed_item) in predeletion_tail_complete_item_ids:
            continue
        try:
            (path, _) = _candidate_flow_backward_support_path(seed_item, fitting, scoring, float(dt), int(d), int(block_steps), stability_bounded=False)
            deletion_items.extend(path)
        except Exception:
            continue
    state_items.extend(deletion_items)
    best_state_bic = min((float(item[0]) for item in state_items))
    scalar_seeds = [min(state_items, key=lambda item: (float(item[0]), int(item[2]['parameter_count']), float(item[2]['complexity']), str(item[2]['key'])))]
    scalar_items = []
    for item in scalar_seeds:
        (_, _, row, fit) = item
        try:
            (refined_terms, _, weak_score, refinement) = _weak_integral_refine_operator_generic_scalar_leaves(row['terms'], fit['coefficients'], row['mask'], fitting, scoring, float(dt), int(d), int(block_steps))
            train_fit = _latent_block_candidate_flow_fit(refined_terms, weak_score['coefficients'], row['mask'], fitting, float(dt), int(d), block_steps=int(block_steps), max_substep=0.02, max_nfev=60, stability_bounded=True)
            heldout = _latent_block_candidate_flow_score(refined_terms, train_fit['coefficients'], row['mask'], scoring, float(dt), int(d), train_fit['scale'], block_steps=int(block_steps), max_substep=0.02, max_nfev=60, stability_bounded=True)
            internal_count = int(refinement['internal_parameter_count'])
            heldout['linear_coefficient_count'] = int(heldout['coefficient_count'])
            heldout['fixed_topology_parameter_count'] = int(internal_count)
            heldout['coefficient_count'] = int(heldout['coefficient_count'] + internal_count)
            heldout['bic'] = float(heldout['bic'] + internal_count * math.log(max(2, int(heldout['observation_count']))))
            refined_key = tuple(((term_structural_key(term), tuple((int(value) for value in row['mask'][index]))) for (index, term) in enumerate(refined_terms)))
            source = dict(row['source'])
            source['tag'] = str(source.get('tag', 'candidate')) + '_dag_scalar'
            refined_public = {'terms': list(refined_terms), 'C': np.asarray(heldout['coefficients'], float)}
            scalar_row = dict(row)
            scalar_row.update({'source': source, 'terms': list(refined_terms), 'coefficients': np.asarray(heldout['coefficients'], float).copy(), 'fixed_topology_parameter_count': int(internal_count), 'parameter_count': int(np.count_nonzero(row['mask']) + internal_count), 'key': refined_key, 'complexity': float(candidate_structural_cost(refined_public))})
            scalar_items.append((float(heldout['bic']), float(heldout['mse']), scalar_row, heldout))
        except Exception:
            continue
    state_items.extend(scalar_items)
    best = min(state_items, key=lambda item: (float(item[0]), int(item[2]['parameter_count']), float(item[2]['complexity']), str(item[2]['key'])))
    same_structure = bool(best[2]['key'] == incumbent_key)
    required_delta = 0.0 if same_structure else float(MIN_STRUCTURE_SWITCH_DELTA_BIC)
    if not (np.isfinite(best[0]) and float(best[0]) + required_delta < float(frozen['bic'])):
        diagnostics['skipped_reason'] = 'no_positive_heldout_state_space_evidence'
        return (dict(incumbent), diagnostics)
    row = best[2]
    try:
        all_fit = _latent_block_candidate_flow_fit(row['terms'], best[3]['coefficients'], row['mask'], trajectories, float(dt), int(d), block_steps=int(block_steps), max_substep=0.02, max_nfev=60, stability_bounded=True)
    except Exception as exc:
        diagnostics['skipped_reason'] = 'all_span_refit_failed'
        return (dict(incumbent), diagnostics)
    final_coefficients = np.asarray(all_fit['coefficients'], float).copy()
    final_coefficients[np.abs(final_coefficients) < COEF_TOL] = 0.0
    out = dict(row['source'])
    out['terms'] = list(row['terms'])
    out['C'] = final_coefficients
    out['C_full'] = final_coefficients.copy()
    out['tag'] = str(out.get('tag', 'candidate')) + '_operator_generic_flow'
    out['flow_integral_refit'] = True
    out['flow_integral_refit_source'] = np.asarray(flow_source, float)
    diagnostics['accepted'] = True
    return (out, diagnostics)

@lru_cache(maxsize=200000)
def scalar_description_cost(v: float) -> float:
    try:
        vv = abs(float(v))
        if not np.isfinite(vv) or vv < 1e-12:
            return 2.0
        return 0.22 * abs(math.log10(vv))
    except Exception:
        return 2.0

def operator_complexity(t: Term) -> float:
    key = term_structural_key(t)
    cached = _OPERATOR_COMPLEXITY_NAME_CACHE.get(key)
    if cached is not None:
        return float(cached)
    if t.op in ('const', 'x'):
        out = 1.0
    elif t.op == 'c':
        out = 1.0 + scalar_description_cost(float(t.children[0]))
    elif t.op == 'add':
        out = operator_complexity(t.children[0]) + operator_complexity(t.children[1]) + 0.6
    elif t.op == 'mul':
        (a, b) = t.children
        (ca, cb) = (operator_complexity(a), operator_complexity(b))
        out = ca + cb + 1.35 + 0.18 * len(t.support) ** 2
    elif t.op == 'div':
        (a, b) = t.children
        reuse = min(3.2, 0.9 * dag_reuse_weight(a, b))
        out = max(1.0, operator_complexity(a) + operator_complexity(b) + 4.2 + 0.55 * len(t.support) - reuse)
    elif t.op in ('sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs'):
        q = t.children[0]
        unary_pen = {'sin': 1.55, 'cos': 1.55, 'tanh': 1.55, 'abs': 1.45, 'sqrtabs': 1.55, 'logabs': 1.75, 'exp': 2.0}.get(t.op, 1.7)
        nested = 0.6 if q.op in ('sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs') else 0.0
        out = operator_complexity(q) + unary_pen + nested
    else:
        out = float(t.complexity) + 2.0
    _structure_cache_put(_OPERATOR_COMPLEXITY_NAME_CACHE, key, float(out))
    return float(out)

def active_terms_and_support(terms, C):
    tol = COEF_TOL
    active = []
    for (i, t) in enumerate(terms):
        if i >= C.shape[0]:
            continue
        amp = float(np.max(np.abs(C[i])))
        if amp > tol:
            active.append((i, t, amp))
    return active

def canonical_active_terms_and_amplitudes(terms, C, tol=None):
    if tol is None:
        tol = COEF_TOL
    accum: Dict[Any, np.ndarray] = {}
    cores: Dict[Any, Term] = {}
    C = np.asarray(C, float)
    for (i, t) in enumerate(terms):
        if i >= C.shape[0]:
            continue
        row = np.asarray(C[i], float)
        if not np.any(np.abs(row) > tol):
            continue
        for (sc, core) in display_linear_atoms(t):
            key = term_structural_key(core)
            if key not in accum:
                accum[key] = np.zeros(C.shape[1], float)
                cores[key] = core
            accum[key] += float(sc) * row
    active = []
    for (key, row) in accum.items():
        amp = float(np.max(np.abs(row)))
        if amp > tol:
            active.append((cores[key], amp))
    return sorted(active, key=lambda z: (operator_complexity(z[0]), z[0].name))

def canonical_active_term_rows(terms, C, tol=None) -> Dict[Any, Tuple[Term, np.ndarray]]:
    if tol is None:
        tol = COEF_TOL
    accum: Dict[Any, np.ndarray] = {}
    cores: Dict[Any, Term] = {}
    C = np.asarray(C, float)
    for (i, t) in enumerate(terms):
        if i >= C.shape[0]:
            continue
        row = np.asarray(C[i], float)
        if not np.any(np.abs(row) > tol):
            continue
        for (sc, core) in display_linear_atoms(t):
            key = term_structural_key(core)
            if key not in accum:
                accum[key] = np.zeros(C.shape[1], float)
                cores[key] = core
            accum[key] += float(sc) * row
    out = {}
    for (key, row) in accum.items():
        if np.any(np.abs(row) > tol):
            out[key] = (cores[key], row)
    return out

def term_dag_nodes(t: Term):
    nodes = {}

    def visit(u):
        if not isinstance(u, Term):
            return
        key = term_structural_key(u)
        if key in nodes:
            return
        nodes[key] = u
        for ch in u.children:
            visit(ch)
    visit(t)
    return list(nodes.values())

def term_dag_node_count(t: Term) -> int:
    key = term_structural_key(t)
    cached = _TERM_DAG_NODE_COUNT_CACHE.get(key)
    if cached is not None:
        return int(cached)
    value = len(term_dag_nodes(t))
    _structure_cache_put(_TERM_DAG_NODE_COUNT_CACHE, key, int(value))
    return int(value)

def operator_node_complexity(t: Term) -> float:
    if t.op in ('const', 'c'):
        if t.op == 'c':
            return 0.7 + scalar_description_cost(float(t.children[0]))
        return 0.7
    if t.op == 'x':
        return 0.35
    if t.op == 'add':
        return 0.6
    if t.op == 'mul':
        return 1.35 + 0.18 * len(t.support) ** 2
    if t.op == 'div':
        return 4.2 + 0.55 * len(t.support)
    if t.op in ('sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs'):
        unary_pen = {'sin': 1.55, 'cos': 1.55, 'tanh': 1.55, 'abs': 1.45, 'sqrtabs': 1.55, 'logabs': 1.75, 'exp': 2.0}.get(t.op, 1.7)
        q = t.children[0]
        nested = 0.6 if isinstance(q, Term) and q.op in ('sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs') else 0.0
        return unary_pen + nested
    return 1.0 + 0.4 * float(t.complexity)

def shared_dag_operator_cost(active_terms) -> float:
    nodes = {}
    for t in active_terms:
        for u in term_dag_nodes(t):
            nodes.setdefault(term_structural_key(u), u)
    cost = 0.0
    for u in nodes.values():
        cost += operator_node_complexity(u) + 0.003 * len(u.name)
    return float(cost)

def complexity_cost(terms, C):
    active = canonical_active_terms_and_amplitudes(terms, C)
    active_term_list = [t for (t, _) in active]
    cost = shared_dag_operator_cost(active_term_list)
    canonical_rows = canonical_active_term_rows(terms, C)
    for (t, amp) in active:
        base_cost = 0.0
        if t.op == 'const':
            base_cost = 1.2
        cost += base_cost + 0.002 * len(t.name) + 0.65 * math.log1p(amp * amp)
    for (key, (t, row)) in canonical_rows.items():
        used = int(np.sum(np.abs(row) > COEF_TOL))
        if used > 0:
            cost += float(0.28) * float(used) * max(1.0, operator_complexity(t))
    cost += 0.85 * len(active)
    return float(cost)

def candidate_structural_cost(c, reference=None) -> float:
    try:
        if reference is None and 'final_structural_cost' in c:
            cached_final = float(c.get('final_structural_cost', float('inf')))
            if np.isfinite(cached_final):
                return cached_final
        terms = c['terms']
        C = np.asarray(c['C'], float)
        d = int(C.shape[1]) if C.ndim == 2 else 1
        (export_terms, export_C) = canonical_export_rhs(terms, C, d, max(EQUATION_TOL, COEF_TOL))
        if reference is None:
            link_cost = float(c.get('dimensionless_link_cost', 0.0))
            key = ('shared_export_dag', d, _terms_signature(export_terms), _coef_signature(export_C), None, np.float64(link_cost).tobytes())
            cached = _EXPORT_COMPLEXITY_CACHE.get(key)
            if cached is not None:
                return float(cached)
        elif export_terms:
            reference_array = np.asarray(reference, float)
            key = ('shared_export_dag', d, _terms_signature(export_terms), _coef_signature(export_C), state_cloud_cache_key(reference_array))
            cached = _EXPORT_COMPLEXITY_CACHE.get(key)
            if cached is not None:
                return float(cached)
            if reference_array.ndim == 3:
                (reference_states, _) = flatten_pairs(reference_array)
            elif reference_array.ndim == 2:
                reference_states = reference_array
            else:
                return float('inf')
            if reference_states.shape[0] == 0:
                return float('inf')
            export_features = feature(reference_states, export_terms)
            feature_rms = np.sqrt(np.mean(export_features * export_features, axis=0))
            rhs_values = export_features @ export_C
            rhs_rms = np.sqrt(np.mean(rhs_values * rhs_values, axis=0))
            rhs_floor = np.finfo(float).eps * max(1.0, float(np.max(np.abs(export_features), initial=1.0)))
            normalized_links = np.abs(export_C) * feature_rms[:, None] / np.maximum(rhs_rms[None, :], rhs_floor)
            link_cost = float(np.sum(np.log1p(normalized_links * normalized_links)))
        else:
            link_cost = 0.0
            key = ('shared_export_dag', d, (), _coef_signature(export_C), None)
            cached = _EXPORT_COMPLEXITY_CACHE.get(key)
            if cached is not None:
                return float(cached)
        if not np.isfinite(link_cost):
            return float('inf')
        if not export_terms:
            value = 1.0
        else:
            nodes = {}
            for term in export_terms:
                for node in term_dag_nodes(term):
                    nodes.setdefault(term_structural_key(node), node)
            support = np.abs(export_C) >= max(EQUATION_TOL, COEF_TOL)
            coefficient_links = int(np.count_nonzero(support))
            sum_links = sum((max(0, int(np.count_nonzero(support[:, output])) - 1) for output in range(d)))
            value = float(len(nodes) + coefficient_links + sum_links + link_cost)
        _cache_put(_EXPORT_COMPLEXITY_CACHE, key, value)
        return value
    except Exception:
        return float('inf')

def _export_equation_complexity_for_candidate(terms: Sequence[Term], C: np.ndarray, d: int) -> float:
    try:
        C_arr = np.asarray(C, float)
        key = (int(d), _terms_signature(terms), _coef_signature(C_arr))
        cached = _EXPORT_COMPLEXITY_CACHE.get(key)
        if cached is not None:
            return float(cached)
    except Exception:
        C_arr = np.asarray(C, float)
        key = None
    try:
        (export_terms, export_C) = canonical_export_rhs(terms, C_arr, int(d), max(EQUATION_TOL, COEF_TOL))
        if len(export_terms) == 0:
            value = 1.0
            if key is not None:
                _cache_put(_EXPORT_COMPLEXITY_CACHE, key, float(value))
            return float(value)
        value = float(complexity_cost(export_terms, export_C))
        if key is not None:
            _cache_put(_EXPORT_COMPLEXITY_CACHE, key, value)
        return float(value)
    except Exception:
        try:
            value = float(complexity_cost(terms, C_arr))
            if key is not None and np.isfinite(value):
                _cache_put(_EXPORT_COMPLEXITY_CACHE, key, value)
            return value
        except Exception:
            return float('inf')

def pareto_front(cands, objectives, eps=None):
    finite = []
    for c in cands:
        if c is None:
            continue
        vals = []
        ok = True
        for obj in objectives:
            v = float(obj(c))
            if not np.isfinite(v):
                ok = False
                break
            vals.append(v)
        if ok:
            cc = dict(c)
            cc['_pareto_values'] = tuple(vals)
            finite.append(cc)
    if not finite:
        return []
    eps = eps or [0.0] * len(objectives)
    front = []
    for (i, c) in enumerate(finite):
        vc = c['_pareto_values']
        dominated = False
        for (j, o) in enumerate(finite):
            if i == j:
                continue
            vo = o['_pareto_values']
            if all((vo[k] <= vc[k] * (1.0 + eps[k]) + eps[k] for k in range(len(vc)))) and any((vo[k] < vc[k] * (1.0 - eps[k]) - eps[k] for k in range(len(vc)))):
                dominated = True
                break
        if not dominated:
            front.append(c)
    return front

def knee_select(front):
    if not front:
        return None
    best = None
    best_score = float('inf')
    numerical_floor = 64.0 * np.finfo(float).eps
    for c in front:
        vals = c['_pareto_values']
        mse = float(vals[0])
        comp = float(vals[1])
        n_obs = max(2.0, float(c.get('mdl_observation_count', 2.0)))
        description = max(0.0, comp)
        score = n_obs * math.log(max(mse, numerical_floor)) + float(MDL_COMPLEXITY_WEIGHT) * math.log(n_obs) * description
        tie = (float(c.get('final_semigroup_mse', c.get('semigroup_mse', np.inf))), float(c.get('one_step_mse', np.inf)), comp, str(c.get('tag', 'candidate')))
        if score < best_score or (score == best_score and (best is None or tie < best[0])):
            best_score = score
            best = (tie, c)
    return None if best is None else best[1]

class ParetoKneeRequirementError(RuntimeError):
    pass

def _distinct_pareto_point_key(row):
    return tuple((float(value).hex() for value in row['_pareto_values']))

def knee_select_multiple(front):
    rows = [dict(row) for row in front if row is not None]
    if not rows:
        return []
    distinct_rows = []
    seen_points = set()
    for row in rows:
        point = _distinct_pareto_point_key(row)
        if point in seen_points:
            continue
        seen_points.add(point)
        distinct_rows.append(row)
    rows = distinct_rows
    if len(rows) == 1:
        return rows
    values = np.asarray([tuple((float(value) for value in row['_pareto_values'])) for row in rows], float)
    finite = np.all(np.isfinite(values), axis=1)
    rows = [row for (row, keep) in zip(rows, finite) if bool(keep)]
    values = values[finite]
    if not rows:
        return []
    if len(rows) == 1:
        return rows
    transformed = values.copy()
    numerical_floor = 64.0 * np.finfo(float).eps
    for column in range(transformed.shape[1]):
        if np.all(transformed[:, column] >= 0.0):
            transformed[:, column] = np.log(np.maximum(transformed[:, column], numerical_floor))
    lower = np.min(transformed, axis=0)
    upper = np.max(transformed, axis=0)
    width = np.where(upper > lower, upper - lower, 1.0)
    normalized = (transformed - lower) / width
    anchor = knee_select(rows)
    anchor_index = 0 if anchor is None else next((index for (index, row) in enumerate(rows) if row.get('_pareto_values') == anchor.get('_pareto_values') and str(row.get('tag', 'candidate')) == str(anchor.get('tag', 'candidate'))), 0)
    ideal_index = int(np.argmin(np.sum(normalized * normalized, axis=1)))
    minimax_index = int(np.argmin(np.max(normalized, axis=1)))
    selected = []
    for index in (anchor_index, ideal_index, minimax_index):
        if index not in selected:
            selected.append(index)
    target_count = min(3, len(rows))
    while len(selected) < target_count:
        remaining = [index for index in range(len(rows)) if index not in selected]
        if not selected:
            chosen = remaining[0]
        else:
            distances = []
            for index in remaining:
                separation = min((float(np.linalg.norm(normalized[index] - normalized[old])) for old in selected))
                distances.append((-separation, float(np.sum(normalized[index] * normalized[index])), float(candidate_structural_cost(rows[index])), str(rows[index].get('tag', 'candidate')), index))
            chosen = min(distances)[-1]
        selected.append(int(chosen))
    retained = [rows[index] for index in selected[:target_count]]
    required_count = min(2, len(rows))
    if len(retained) < required_count:
        raise ParetoKneeRequirementError('terminal Pareto front collapsed below the mandatory multi-knee count')
    return retained

@lru_cache(maxsize=2048)
def _support_balanced_pairs(d: int, budget: int) -> List[Tuple[int, int]]:
    if d <= 1 or budget <= 0:
        return []
    total = d * (d - 1) // 2
    if total <= budget:
        return [(i, j) for i in range(d) for j in range(i + 1, d)]
    out = []
    seen = set()

    def add(i, j):
        if i == j:
            return
        if i > j:
            (i, j) = (j, i)
        key = (int(i), int(j))
        if key not in seen:
            seen.add(key)
            out.append(key)
    strides = []
    (a, b) = (1, 2)
    while a < d and len(strides) < 10:
        strides.append(a)
        (a, b) = (b, a + b)
    for stride in strides:
        for i in range(d):
            add(i, (i + stride) % d)
            if len(out) >= budget:
                return out[:budget]
    step = max(1, 2 * int(math.sqrt(max(2, d))) + 1)
    while math.gcd(step, d) != 1:
        step += 2
    rounds = max(1, min(d, budget))
    for r in range(rounds):
        offset = 1 + r * step % (d - 1)
        for i in range(d):
            add(i, (i + offset) % d)
            if len(out) >= budget:
                return out[:budget]
    return out[:budget]

def _safe_term_values(t, X0):
    key = (state_cloud_cache_key(X0), term_structural_key(t))
    cached = _SAFE_TERM_VALUE_CACHE.get(key)
    if cached is _SAFE_TERM_VALUE_REJECT:
        return None
    if cached is not None:
        return cached
    try:
        y = np.asarray(term_values_cached(t, X0), float)
        if np.all(np.isfinite(y)):
            _cache_put(_SAFE_TERM_VALUE_CACHE, key, y)
            return y
        y = np.nan_to_num(y, nan=0.0, posinf=1000000.0, neginf=-1000000.0).clip(-1000000.0, 1000000.0)
        if np.all(np.isfinite(y)):
            _cache_put(_SAFE_TERM_VALUE_CACHE, key, y)
            return y
        _cache_put(_SAFE_TERM_VALUE_CACHE, key, _SAFE_TERM_VALUE_REJECT)
        return None
    except Exception:
        _cache_put(_SAFE_TERM_VALUE_CACHE, key, _SAFE_TERM_VALUE_REJECT)
        return None

def _safe_term_stats(t, X0):
    key = (state_cloud_cache_key(X0), term_structural_key(t))
    cached = _TERM_STATS_CACHE.get(key)
    if cached is _TERM_STATS_REJECT:
        return None
    if cached is not None:
        return cached
    y = _safe_term_values(t, X0)
    if y is None:
        _cache_put(_TERM_STATS_CACHE, key, _TERM_STATS_REJECT)
        return None
    try:
        mean = float(np.mean(y))
        std = float(np.std(y))
        if not np.isfinite(std) or std < 1e-12:
            _cache_put(_TERM_STATS_CACHE, key, _TERM_STATS_REJECT)
            return None
        yn = (y - mean) / (std + 1e-12)
        out = (y, mean, std, yn)
        _cache_put(_TERM_STATS_CACHE, key, out)
        return out
    except Exception:
        _cache_put(_TERM_STATS_CACHE, key, _TERM_STATS_REJECT)
        return None

def linear_snapshot_residual(Xtr, d):
    (X0, X1) = flatten_pairs(Xtr)
    base = [const_one('base')] + [state(i, 'base') for i in range(d)]
    Fbase = feature(X0, base)
    try:
        B = np.linalg.lstsq(Fbase, X1, rcond=None)[0]
        R = X1 - Fbase @ B
    except Exception:
        R = X1 - np.mean(X1, axis=0)
    if SCALE_CORRECT_NUMERIC_BASIS:
        residual_scale = np.sqrt(np.mean(np.asarray(R, float) ** 2, axis=0))
        residual_scale = np.where(np.isfinite(residual_scale) & (residual_scale > np.finfo(float).tiny), residual_scale, 1.0)
        R = R / residual_scale[None, :]
    return (X0, R)

def prefit_term_rows(bank, residual_data, with_conditioning=False, row_cache=None):
    bank = list(bank)
    pending = []
    pending_indices = []
    numeric_rows = [None] * len(bank)
    for index, term in enumerate(bank):
        key = (term_structural_key(term), bool(with_conditioning))
        if row_cache is not None and key in row_cache:
            numeric_rows[index] = row_cache[key]
        else:
            pending_indices.append(index)
            pending.append(('_compute_prefit_numeric', (term, residual_data, bool(with_conditioning)), {}, False, False))
    results = _compute_calls('dag_prefit_numeric', pending)
    for index, values in zip(pending_indices, results):
        numeric_rows[index] = values
        if row_cache is not None:
            row_cache[(term_structural_key(bank[index]), bool(with_conditioning))] = values
    return [(*values, term) for term, values in zip(bank, numeric_rows) if values is not None]

def select_by_snapshot_residual(Xtr, bank, d, k, residual_data=None):
    data = residual_data if residual_data is not None else linear_snapshot_residual(Xtr, d)
    return rank_residual_prefit_rows(prefit_term_rows(bank, data))[:k]

def budget_snapshot_support_frontier(Xtr, d, frontier, max_terms, top_per_output=1):
    try:
        d = int(d)
        max_terms = max(1, int(max_terms))
        top_per_output = max(1, int(top_per_output))
        full_terms = canonical_candidate_terms(frontier, d)
        if len(full_terms) <= max_terms:
            return dedupe(list(frontier))
        (X0, X1) = flatten_pairs(Xtr)
        state_keys = term_key_set([state(i) for i in range(d)])
        selected = dedupe([term for term in frontier if len(term.support) <= 1 and term_structural_key(term) not in state_keys])
        support_sizes = sorted({len(term.support) for term in frontier if len(term.support) >= 2})
        for support_size in support_sizes:
            pool = dedupe([term for term in frontier if len(term.support) == support_size])
            if not pool:
                continue
            lower_terms = canonical_candidate_terms(selected, d)
            F_lower = feature(X0, lower_terms)
            F_pool = feature(X0, pool)
            F = np.column_stack([F_lower, F_pool])
            coef = scipy_lstsq(F, X1, cond=1e-10, lapack_driver='gelsd')[0]
            pool_coef = np.asarray(coef[len(lower_terms):], float)
            chosen = set()
            for output in range(d):
                order = np.argsort(-np.abs(pool_coef[:, output]))
                chosen.update((int(index) for index in order[:top_per_output]))
            admitted = [pool[index] for index in sorted(chosen)]
            selected = dedupe(selected + admitted)
        return selected
    except Exception:
        return []

def overlap_evidence_statistics(X):
    values = np.asarray(X, float)
    if values.ndim != 3 or values.shape[0] < 1 or values.shape[1] < 2:
        return (1, 0, 1)
    n_windows = int(values.shape[0])
    parent = list(range(n_windows))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left = find(left)
        right = find(right)
        if left != right:
            parent[right] = left
    owners = {}
    for window_index in range(n_windows):
        for row in np.ascontiguousarray(values[window_index]):
            key = row.tobytes()
            previous = owners.get(key)
            if previous is None:
                owners[key] = window_index
            elif previous != window_index:
                union(previous, window_index)
    independent_components = len({find(index) for index in range(n_windows)})
    pairs = np.concatenate((values[:, :-1], values[:, 1:]), axis=2).reshape(-1, 2 * values.shape[-1])
    packed = np.ascontiguousarray(pairs).view(np.dtype((np.void, pairs.dtype.itemsize * pairs.shape[1]))).reshape(-1)
    unique_transitions = int(np.unique(packed).size)
    transitions_per_window = max(1, int(values.shape[1]) - 1)
    full_window_units = int(math.ceil(float(unique_transitions) / float(transitions_per_window)))
    return (independent_components, unique_transitions, full_window_units)

def effective_validation_observation_count(X, d) -> float:
    (independent_components, _, full_window_units) = overlap_evidence_statistics(X)
    independent_units = max(independent_components, full_window_units)
    return float(max(2, independent_units * max(1, int(d))))

def novel_snapshot_increment_runs(X):
    values = np.asarray(X, dtype=float)
    seen = set()
    runs = []
    width = values.shape[-1]
    pair_dtype = np.dtype((np.void, values.dtype.itemsize * 2 * width))
    for window in values:
        pairs = np.ascontiguousarray(np.concatenate((window[:-1], window[1:]), axis=1)).view(pair_dtype).reshape(-1)
        increments = np.diff(window, axis=0)
        current = []
        for (key, increment) in zip(pairs, increments):
            packed = bytes(key)
            if packed in seen:
                if current:
                    runs.append(np.asarray(current, dtype=float))
                    current = []
                continue
            seen.add(packed)
            current.append(np.asarray(increment, dtype=float))
        if current:
            runs.append(np.asarray(current, dtype=float))
    return runs

def initial_positive_sequence_ess(values) -> float:
    series = np.asarray(values, dtype=float).reshape(-1)
    count = int(series.size)
    if count <= 1:
        return float(count)
    centered = series - float(np.mean(series))
    energy = float(np.dot(centered, centered))
    reference = float(np.dot(series, series))
    if not np.isfinite(energy) or energy <= np.finfo(float).eps * max(1.0, reference):
        return 1.0
    autocorrelation = np.correlate(centered, centered, mode='full')[count - 1:] / energy
    positive_pairs = 0.0
    lag = 1
    while lag < count:
        pair = float(autocorrelation[lag])
        if lag + 1 < count:
            pair += float(autocorrelation[lag + 1])
        if not np.isfinite(pair) or pair <= 0.0:
            break
        positive_pairs += pair
        lag += 2
    autocorrelation_time = max(1.0, 1.0 + 2.0 * positive_pairs)
    return float(min(count, max(1.0, count / autocorrelation_time)))

def second_difference_evidence_count(X, d) -> float:
    runs = novel_snapshot_increment_runs(X)
    count = sum((initial_positive_sequence_ess(np.diff(run[:, output])) for run in runs if run.shape[0] > 1 for output in range(max(1, int(d)))))
    return float(max(2.0, count))

def final_pareto_candidates(cands, Xva, dt, d):
    cands = [c for c in cands if c is not None]
    scored = []
    mdl_observation_count = None
    metrics = _compute_calls('final_candidate_evidence', [
        ('_compute_final_candidate_metrics', (c, Xva, dt, d), {}, False, False)
        for c in cands])
    for c, metric in zip(cands, metrics):
        if metric is not None:
            losses, structural_cost = metric
            if mdl_observation_count is None:
                mdl_observation_count = effective_validation_observation_count(Xva, d)
            r = float(np.mean(losses))
            cc = dict(c)
            cc['snapshot_quadrature_mse'] = r
            cc['rhs_worst_window_mse'] = float(np.max(losses))
            cc['final_structural_cost'] = structural_cost
            cc['final_semigroup_mse'] = float(c.get('semigroup_mse', c.get('rollout', float('inf'))))
            cc['mdl_observation_count'] = mdl_observation_count
            scored.append(cc)
    if not scored:
        raise RuntimeError('No finite snapshot-quadrature candidate')
    front = pareto_front(scored, [lambda c: c['snapshot_quadrature_mse'], lambda c: c['final_structural_cost'], lambda c: c.get('final_semigroup_mse', c.get('rollout', np.inf))])
    return front

def _candidate_selector_core(cands, Xva, dt, d):
    front = final_pareto_candidates(cands, Xva, dt, d)
    if not front:
        raise RuntimeError('No finite final Pareto candidate')
    chosen = knee_select(front)
    if chosen is None:
        raise RuntimeError('No finite MDL knee candidate')
    (challenged, _) = winner_anchored_evidence_challenge(dict(chosen), cands, Xva, dt, d, retain_multiple_knees=True)
    return challenged
choose_final = _candidate_selector_core

def winner_anchored_evidence_challenge(incumbent, cands, Xva, dt, d, retain_multiple_knees=True):
    if not bool(retain_multiple_knees):
        raise ParetoKneeRequirementError('Pareto multi-knee retention is a mandatory global contract and cannot be disabled by a caller')
    diagnostics = {'accepted': False}
    try:
        front = final_pareto_candidates(cands, Xva, dt, d)
        evidence_count = second_difference_evidence_count(Xva, d)
        evidence_front = []
        for row in front:
            candidate_row = dict(row)
            candidate_row['mdl_observation_count'] = evidence_count
            evidence_front.append(candidate_row)
        challengers = knee_select_multiple(evidence_front)
        distinct_front_count = len({_distinct_pareto_point_key(row) for row in evidence_front})
        required_knee_count = min(2, int(distinct_front_count))
        pareto_selection_applicable = bool(distinct_front_count > 0)
        if len(challengers) < required_knee_count:
            raise ParetoKneeRequirementError('terminal Pareto selection violated the mandatory multi-knee contract')
        if not challengers:
            return (dict(incumbent), diagnostics)
        incumbent_losses = candidate_rhs_window_losses(incumbent, Xva, dt, d)
        numerical_floor = 64.0 * np.finfo(float).eps
        incumbent_mean_loss = float(np.mean(incumbent_losses)) if incumbent_losses.size and np.all(np.isfinite(incumbent_losses)) else float('inf')
        incumbent_evidence_mdl = float(evidence_count) * math.log(max(incumbent_mean_loss, numerical_floor)) + float(MDL_COMPLEXITY_WEIGHT) * math.log(max(2.0, float(evidence_count))) * max(0.0, float(candidate_structural_cost(incumbent, Xva)))
        challenge_rows = []
        resolved_rows = []
        winner_payload = {'challengers': challengers, 'reference': Xva, 'dt': float(dt), 'dimension': int(d)}
        winner_results = _deterministic_affine_parallel_map('winner_evidence', range(len(challengers)), winner_payload)
        for (index, challenger_losses, challenger_structural_cost, error) in winner_results:
            if error is not None:
                raise RuntimeError(str(error))
            challenger = challengers[int(index)]
            challenger_mean_loss = float(np.mean(challenger_losses)) if challenger_losses.size and np.all(np.isfinite(challenger_losses)) else float('inf')
            challenger_evidence_mdl = float(evidence_count) * math.log(max(challenger_mean_loss, numerical_floor)) + float(MDL_COMPLEXITY_WEIGHT) * math.log(max(2.0, float(evidence_count))) * max(0.0, challenger_structural_cost)
            common_evidence_preferred = bool(np.isfinite(challenger_evidence_mdl) and challenger_evidence_mdl <= incumbent_evidence_mdl)
            comparable = bool(incumbent_losses.size > 0 and challenger_losses.shape == incumbent_losses.shape and np.all(np.isfinite(incumbent_losses)) and np.all(np.isfinite(challenger_losses)))
            improved = challenger_losses < incumbent_losses if comparable else np.zeros(0, dtype=bool)
            nonworse = challenger_losses <= incumbent_losses if comparable else np.zeros(0, dtype=bool)
            improvement_fraction = float(np.mean(improved)) if improved.size else 0.0
            nonworse_fraction = float(np.mean(nonworse)) if nonworse.size else 0.0
            aggregate_loss_no_worse = bool(comparable and challenger_mean_loss <= incumbent_mean_loss)
            resolved = bool(comparable and np.any(improved) and nonworse_fraction >= float(MIN_HELDOUT_IMPROVEMENT_FRACTION) and aggregate_loss_no_worse and common_evidence_preferred)
            row = {'index': int(index), 'tag': str(challenger.get('tag', 'candidate')), 'losses': tuple((float(value) for value in challenger_losses)), 'mean_loss': float(challenger_mean_loss), 'worst_loss': float(np.max(challenger_losses)) if challenger_losses.size else float('inf'), 'structural_cost': float(challenger_structural_cost), 'evidence_mdl': float(challenger_evidence_mdl), 'common_evidence_mdl_no_worse': bool(common_evidence_preferred), 'heldout_improvement_fraction': float(improvement_fraction), 'heldout_nonworse_fraction': float(nonworse_fraction), 'required_heldout_nonworse_fraction': float(MIN_HELDOUT_IMPROVEMENT_FRACTION), 'aggregate_loss_no_worse': bool(aggregate_loss_no_worse), 'passes_heldout_improvement_gate': bool(resolved), 'dominates_incumbent_every_window': bool(comparable and nonworse.size > 0 and np.all(nonworse) and np.any(improved))}
            challenge_rows.append(row)
            if resolved:
                resolved_rows.append((float(row['mean_loss']), float(row['worst_loss']), float(row['structural_cost']), str(row['tag']), int(index), challenger, challenger_losses))
        if not resolved_rows:
            return (dict(incumbent), diagnostics)
        winner = min(resolved_rows)
        challenger = winner[5]
        challenger_losses = winner[6]
        diagnostics['accepted'] = True
        return (dict(challenger), diagnostics)
    except ParetoKneeRequirementError:
        raise
    except Exception as exc:
        return (dict(incumbent), diagnostics)

def rank_pareto_prefit_rows(rows):
    if not rows:
        return []
    front = []
    for (i, a) in enumerate(rows):
        dominated = False
        for (j, b) in enumerate(rows):
            if i == j:
                continue
            if (b[0] >= a[0] and b[1] <= a[1] and (b[2] <= a[2])) and (b[0] > a[0] or b[1] < a[1] or b[2] < a[2]):
                dominated = True
                break
        if not dominated:
            front.append(a)
    front = sorted(front, key=lambda z: -(z[0] / (1.0 + 0.05 * z[1] + 0.01 * z[2])))
    fallback = sorted(rows, key=lambda z: -(z[0] / (1.0 + 0.06 * z[1] + 0.01 * z[2])))
    out = [z[3] for z in front]
    out_keys = term_key_set(out)
    for z in fallback:
        key = term_structural_key(z[3])
        if key not in out_keys:
            out.append(z[3])
            out_keys.add(key)
    return out

def final_projection_polish(final, Xtr, dt, d, Xva=None):
    if bool(final.get('flow_integral_refit', False)):
        return dict(final)
    try:
        terms = final['terms']
        K = np.asarray(final.get('K'), float)
        Cfull = np.asarray(final.get('C_full'), float)
        if K.shape != (len(terms), len(terms)) or Cfull.shape[0] != len(terms) or Cfull.shape[1] < d:
            (K, F0tr, _) = fit_K_with_features(Xtr, terms, Xva, dt)
            L = certified_training_log(K, dt, F0tr)
            Cfull = np.asarray(L[:, 1:1 + d], float)
        else:
            (X0, _) = flatten_pairs(Xtr)
            F0tr = feature(X0, terms)
        (C, proj) = sparse_generator_projection(Xtr, terms, Cfull, d, F=F0tr)
        if not np.all(np.isfinite(C)) or not np.isfinite(proj):
            return final
        selected_C = np.asarray(final.get('C'), float)
        if selected_C.shape == C.shape:
            selected = np.abs(selected_C) > COEF_TOL
            C = np.where(selected, np.where(np.abs(C) > COEF_TOL, C, selected_C), 0.0)
            target = F0tr @ Cfull[:, :d]
            C = _refit_export_support(F0tr, target, C)
            residual = F0tr @ C - target
            proj = float(np.mean(residual * residual))
        out = dict(final)
        out['K'] = K
        out['C_full'] = Cfull
        out['C'] = C
        out['export_projection_error'] = float(proj)
        return out
    except Exception:
        return final

def scale_support_candidate_variants(cand: Dict[str, Any], Xtr, Xva, dt, d) -> List[Dict[str, Any]]:
    try:
        terms = list(cand.get('terms', []))
        Cfull = np.asarray(cand.get('C_full'), float)
        Cbase = np.asarray(cand.get('C'), float)
        m = len(terms)
        if m <= 0 or Cfull.ndim != 2 or Cbase.shape != (m, int(d)):
            return []
        active_rows = active_terms_and_support(terms, Cbase)
        if len(active_rows) > 4:
            return []
    except Exception:
        return []
    try:
        (X0, _) = flatten_pairs(Xtr)
        F = feature(X0, terms)
        if F.ndim != 2 or F.shape[1] != m:
            return []
        Y = F @ Cfull[:, :int(d)]
        gram = F.T @ F + RIDGE_LAMBDA * np.eye(m)
        coef_all = np.linalg.solve(gram, F.T @ Y)
        rms = np.sqrt(np.mean(np.asarray(F, float) * np.asarray(F, float), axis=0))
        rms = np.where(np.isfinite(rms) & (rms > 1e-12), rms, 1.0)
        weights = np.array([max(1.0, operator_complexity(t)) for t in terms], float)
        support = np.abs(Cbase) > 0.0
        admitted = np.zeros_like(support, dtype=bool)
        for j in range(int(d)):
            raw = np.asarray(coef_all[:, j], float)
            contrib = np.abs(raw) * rms
            max_contrib = float(np.max(contrib)) if contrib.size else 0.0
            if not np.isfinite(max_contrib) or max_contrib <= 0.0:
                continue
            slots = max(0, min(int(2), MAX_ACTIVE_PER_DIM - int(np.sum(support[:, j]))))
            if slots <= 0:
                continue
            mask = ~support[:, j] & (np.abs(raw) >= float(0.0001)) & (contrib >= float(0.05) * max_contrib) & np.isfinite(raw) & np.isfinite(contrib) & (weights <= 24.0)
            idx = np.where(mask)[0]
            if idx.size == 0:
                continue
            order = idx[np.argsort(-(contrib[idx] / (np.sqrt(weights[idx]) + 1e-12)))]
            for ii in order[:slots]:
                support[int(ii), j] = True
                admitted[int(ii), j] = True
        if not np.any(admitted):
            return []
        Cnew = np.zeros_like(Cbase, dtype=float)
        for j in range(int(d)):
            active = np.where(support[:, j])[0]
            if active.size == 0:
                continue
            FA = F[:, active]
            vals = np.linalg.solve(FA.T @ FA + RIDGE_LAMBDA * np.eye(active.size), FA.T @ Y[:, j])
            vals = np.asarray(vals, float)
            vals[~np.isfinite(vals)] = 0.0
            Cnew[active, j] = vals
            for ii in active:
                if admitted[int(ii), j]:
                    if abs(float(Cnew[int(ii), j])) < EQUATION_TOL:
                        Cnew[int(ii), j] = 0.0
                        admitted[int(ii), j] = False
                elif abs(float(Cnew[int(ii), j])) < COEF_TOL:
                    Cnew[int(ii), j] = 0.0
                    support[int(ii), j] = False
        if not np.any(admitted):
            return []
        r0 = float(candidate_snapshot_quadrature_mse(cand, Xva, dt, int(d)))
        r1 = rhs_snapshot_mse(Xva, dt, terms, Cnew, int(d))
        if not np.isfinite(r1) or r1 > 0.0001:
            return []
        if not (np.isfinite(r0) and np.isfinite(r1) and (r1 < float(0.25) * max(r0, 1e-18))):
            return []
        base_export_cost = _export_equation_complexity_for_candidate(terms, Cbase, int(d))
        variant_export_cost = _export_equation_complexity_for_candidate(terms, Cnew, int(d))
        if np.isfinite(base_export_cost) and np.isfinite(variant_export_cost) and (variant_export_cost > base_export_cost + 1e-12):
            return []
        cc = dict(cand)
        for key in ('snapshot_quadrature_mse', 'final_structural_cost', '_pareto_values'):
            cc.pop(key, None)
        cc['C'] = Cnew
        cc['export_projection_error'] = float(np.mean((F @ Cnew - Y) * (F @ Cnew - Y)))
        cc['tag'] = str(cand.get('tag', 'candidate')) + '_scale_support'
        cc['export_tolerance'] = float(EQUATION_TOL)
        cc['scale_support_admitted_terms'] = int(np.sum(admitted))
        cc['scale_support_base_rollout'] = float(r0)
        cc['scale_support_variant_rollout'] = float(r1)
        return [cc]
    except Exception:
        return []

def sparse_export_mdl_variants(cand: Dict[str, Any], Xtr, d) -> List[Dict[str, Any]]:
    out = []
    try:
        terms = list(cand.get('terms', []))
        Cbase = np.asarray(cand.get('C'), float)
        Cfull = np.asarray(cand.get('C_full'), float)
        m = len(terms)
        d = int(d)
        if m <= 0 or Cbase.shape != (m, d) or Cfull.ndim != 2 or (Cfull.shape[0] < m):
            return []
        active_total = int(np.sum(np.abs(Cbase) > COEF_TOL))
        if active_total <= 3:
            return []
        (X0, _) = flatten_pairs(Xtr)
        F = feature(X0, terms)
        if F.ndim != 2 or F.shape[1] != m:
            return []
        Y = F @ Cfull[:, :d]
        rms = np.sqrt(np.mean(np.asarray(F, float) * np.asarray(F, float), axis=0))
        rms = np.where(np.isfinite(rms) & (rms > 1e-12), rms, 1.0)
        weights = np.array([max(1.0, operator_complexity(t)) for t in terms], float)
        denom = np.sqrt(weights) + 1e-12
        base_support = np.abs(Cbase) > COEF_TOL
        base_signature = tuple((tuple(np.where(base_support[:, j])[0].tolist()) for j in range(d)))
        export_cap_ceiling = max(2, MAX_ACTIVE_PER_DIM - 1)
        cap_rows = sorted({max(2, min(export_cap_ceiling, 4)), max(2, min(export_cap_ceiling, 3)), max(2, min(export_cap_ceiling, 2))}, reverse=True)
        rel_rows = sorted({float(EXPORT_COEF_REL_FLOOR), float(4.0 * EXPORT_COEF_REL_FLOOR)})
        sparse_schedules = [(int(cap), float(rel)) for cap in cap_rows for rel in rel_rows]
        aggressive_pair = (1, float(8.0 * EXPORT_COEF_REL_FLOOR))
        if aggressive_pair not in sparse_schedules:
            sparse_schedules.append(aggressive_pair)
        seen = {base_signature}
        for (cap, rel) in sparse_schedules:
            support = np.array(base_support, copy=True)
            for j in range(d):
                coef = np.asarray(Cbase[:, j], float)
                active = np.where(support[:, j])[0]
                if active.size == 0:
                    continue
                if SCALE_CORRECT_NUMERIC_BASIS:
                    contribution = np.abs(coef) * rms
                    max_contribution = float(np.max(contribution[active]))
                    if np.isfinite(max_contribution) and max_contribution > 0.0:
                        support[:, j] &= contribution >= float(rel) * max_contribution
                else:
                    max_abs = float(np.max(np.abs(coef[active])))
                    if np.isfinite(max_abs) and max_abs > 0.0:
                        floor = max(float(COEF_TOL), float(rel) * max_abs)
                        support[:, j] &= np.abs(coef) >= floor
                active = np.where(support[:, j])[0]
                if active.size > int(cap):
                    score = np.abs(coef[active]) * rms[active] / denom[active]
                    order = active[np.argsort(-score)]
                    keep = set(order[:int(cap)].tolist())
                    for ii in active:
                        if int(ii) not in keep:
                            support[int(ii), j] = False
            sig = tuple((tuple(np.where(support[:, j])[0].tolist()) for j in range(d)))
            if sig in seen or sum((len(s) for s in sig)) <= 0:
                continue
            seen.add(sig)
            Cnew = np.zeros_like(Cbase)
            for j in range(d):
                active = np.where(support[:, j])[0]
                if active.size:
                    Cnew[active, j] = Cbase[active, j]
            Cnew = _refit_export_support(F, Y, Cnew)
            Cnew[np.abs(Cnew) < COEF_TOL] = 0.0
            if not np.any(np.abs(Cnew) > COEF_TOL):
                continue
            if np.array_equal(np.abs(Cnew) > COEF_TOL, base_support):
                continue
            resid = F @ Cnew - Y
            proj = float(np.mean(resid * resid))
            if not np.isfinite(proj):
                continue
            cc = dict(cand)
            for key in ('snapshot_quadrature_mse', 'final_structural_cost', '_pareto_values'):
                cc.pop(key, None)
            cc['C'] = Cnew
            cc['export_projection_error'] = proj
            cc['tag'] = str(cand.get('tag', 'candidate')) + f'_sparse_mdl_cap{int(cap)}_rel{rel:.4g}'
            cc['sparse_export_cap_per_dim'] = int(cap)
            cc['sparse_export_rel_floor'] = float(rel)
            out.append(cc)
    except Exception:
        return []
    return out

def alias_support_pareto_variants(cand: Dict[str, Any], Xtr, d, beam_cap: int=24) -> List[Dict[str, Any]]:
    try:
        terms = list(cand.get('terms', []))
        Cbase = np.asarray(cand.get('C'), float)
        Cfull = np.asarray(cand.get('C_full'), float)
        d = int(d)
        m = len(terms)
        if m <= 1 or Cbase.shape != (m, d) or Cfull.ndim != 2 or (Cfull.shape[0] < m):
            return []
        support0 = np.abs(Cbase) > COEF_TOL
        active_rows = np.where(np.any(support0, axis=1))[0]
        if active_rows.size <= 1:
            return []
        (X0, _) = flatten_pairs(Xtr)
        F = feature(X0, terms)
        if F.ndim != 2 or F.shape[1] != m or (not np.all(np.isfinite(F))):
            return []
        active_values = np.asarray(F[:, active_rows], float)
        norms = np.linalg.norm(active_values, axis=0)
        valid = np.isfinite(norms) & (norms > 0.0)
        if int(np.sum(valid)) <= 1:
            return []
        certified_rows = active_rows[valid]
        normalized = active_values[:, valid] / norms[valid]
        (_, singular_values, right) = _compute_right_svd(normalized)
        if singular_values.size == 0:
            return []
        machine_rank_tol = float(np.max(singular_values)) * float(max(normalized.shape)) * float(np.finfo(float).eps)
        evaluator_rank_tol = float(np.max(singular_values)) * math.sqrt(max(float(EPS), float(np.finfo(float).eps)))
        rank_tol = max(machine_rank_tol, evaluator_rank_tol)
        rank = int(np.sum(singular_values > rank_tol))
        if rank >= normalized.shape[1]:
            return []
        null_basis = np.asarray(right[rank:, :], float)
        involvement = np.linalg.norm(null_basis, axis=0)
        involvement_tol = float(max(normalized.shape)) * float(np.finfo(float).eps) * max(1.0, float(np.max(involvement)))
        alias_rows = certified_rows[involvement > involvement_tol]
        if alias_rows.size <= 1:
            return []
        variable_links = [(int(row), int(output)) for row in alias_rows for output in range(d) if support0[int(row), int(output)]]
        if len(variable_links) <= 1:
            return []
        Y = F @ Cfull[:, :d]
        target_scale = np.sqrt(np.mean(np.asarray(Y, float) ** 2, axis=0))
        target_scale = np.where(np.isfinite(target_scale) & (target_scale > 0.0), target_scale, 1.0)
        (projection_C, _) = sparse_generator_projection(Xtr, terms, Cfull, d, F=F)
        export_tol = max(EQUATION_TOL, COEF_TOL)

        def polished_public_link_count(selected_C):
            selected_C = np.asarray(selected_C, float)
            selected = np.abs(selected_C) > COEF_TOL
            polished_C = np.where(selected, np.where(np.abs(projection_C) > COEF_TOL, projection_C, selected_C), 0.0)
            polished_C = _refit_export_support(F, Y, polished_C)
            (_, export_C) = canonical_export_rhs(terms, polished_C, d, export_tol)
            return int(np.count_nonzero(np.abs(export_C) >= export_tol))
        base_public_links = polished_public_link_count(Cbase)

        def support_candidate(mask, depth):
            Cseed = np.where(mask, Cbase, 0.0)
            Cnew = _refit_export_support(F, Y, Cseed)
            Cnew[np.abs(Cnew) < COEF_TOL] = 0.0
            public_links = polished_public_link_count(Cnew)
            if public_links >= base_public_links:
                return None
            residual = (F @ Cnew - Y) / target_scale.reshape(1, -1)
            projection = float(np.mean(residual * residual))
            if not np.isfinite(projection):
                return None
            row = dict(cand)
            for key in ('snapshot_quadrature_mse', 'final_structural_cost', '_pareto_values'):
                row.pop(key, None)
            row['C'] = Cnew
            row['export_projection_error'] = projection
            row['tag'] = str(cand.get('tag', 'candidate')) + f'_alias_support_depth{int(depth)}'
            row['alias_support_rank'] = int(rank)
            row['alias_support_nullity'] = int(normalized.shape[1] - rank)
            row['alias_support_link_count'] = int(len(variable_links))
            cost = float(candidate_structural_cost(row, Xtr))
            if not np.isfinite(cost):
                return None
            return (projection, cost, row, np.array(mask, copy=True))

        def nondominated(rows):
            front = []
            for (index, current) in enumerate(rows):
                dominated = False
                for (other_index, other) in enumerate(rows):
                    if index == other_index:
                        continue
                    if other[0] <= current[0] and other[1] <= current[1] and (other[0] < current[0] or other[1] < current[1]):
                        dominated = True
                        break
                if not dominated:
                    front.append(current)
            if len(front) <= int(beam_cap):
                return sorted(front, key=lambda row: (row[0], row[1], row[2]['tag']))
            low_error = sorted(front, key=lambda row: (row[0], row[1], row[2]['tag']))
            low_cost = sorted(front, key=lambda row: (row[1], row[0], row[2]['tag']))
            kept = []
            seen_keys = set()
            for row in low_error[:int(beam_cap) // 2] + low_cost[:int(beam_cap) - int(beam_cap) // 2]:
                key = tuple(row[3].reshape(-1).tolist())
                if key not in seen_keys:
                    kept.append(row)
                    seen_keys.add(key)
            return kept
        frontier = [(0.0, float(candidate_structural_cost(cand, Xtr)), cand, support0)]
        seen = {tuple(support0.reshape(-1).tolist())}
        variant_records = []
        max_depth = len(variable_links) - 1
        for depth in range(1, max_depth + 1):
            generated = []
            for (_, _, _, support) in frontier:
                for (row_index, output) in variable_links:
                    if not support[row_index, output]:
                        continue
                    trial_support = np.array(support, copy=True)
                    trial_support[row_index, output] = False
                    if not np.any(trial_support[:, output]):
                        continue
                    key = tuple(trial_support.reshape(-1).tolist())
                    if key in seen:
                        continue
                    seen.add(key)
                    trial = support_candidate(trial_support, depth)
                    if trial is not None:
                        generated.append(trial)
            if not generated:
                break
            frontier = nondominated(generated)
            variant_records.extend(frontier)
        global_front = nondominated(variant_records)
        global_front_count = int(len(global_front))
        generated_record_count = int(len(variant_records))
        unique = []
        seen_coefficients = set()
        base_signature = _coef_signature(Cbase)
        for (projection, cost, row, _) in global_front:
            signature = _coef_signature(np.asarray(row['C'], float))
            if signature == base_signature or signature in seen_coefficients:
                continue
            seen_coefficients.add(signature)
            row = dict(row)
            row['alias_support_complete_path_candidate_count'] = int(generated_record_count)
            row['alias_support_global_pareto_count'] = int(global_front_count)
            row['alias_support_global_pareto_projection'] = float(projection)
            row['alias_support_global_pareto_cost'] = float(cost)
            unique.append(row)
        return unique
    except Exception:
        return []

def collect_candidate_variants(seeds: Sequence[Dict[str, Any]], Xtr, Xva, dt, d, sparse_only: bool=False) -> List[Dict[str, Any]]:
    seeds = [seed for seed in seeds if seed is not None]
    families = _compute_calls('candidate_variant_families', [
        ('_compute_candidate_variants_one', (seed, Xtr, Xva, dt, d, sparse_only), {}, False, False)
        for seed in seeds])
    variants = []
    for seed, family in zip(seeds, families):
        for row in family:
            row['terms'] = seed['terms']
        variants.extend(family)
    return variants

def canonical_export_rhs(terms: Sequence[Term], C: np.ndarray, d: int, tol: float | None=None) -> Tuple[List[Term], np.ndarray]:
    tol = max(EQUATION_TOL, COEF_TOL) if tol is None else float(tol)
    numeric_tol = 1e-12
    C = np.asarray(C, float)
    out_dim = int(d)
    if C.ndim == 2 and C.shape[1] > 0:
        out_dim = int(C.shape[1])
    accum: Dict[Any, np.ndarray] = {}
    cores: Dict[Any, Term] = {}
    order: List[Any] = []
    for (i, t) in enumerate(terms):
        if i >= C.shape[0]:
            continue
        row = np.asarray(C[i], float)
        if row.ndim == 0:
            row = row.reshape(1)
        if not np.any(np.abs(row) > numeric_tol):
            continue
        for (sc, core) in display_linear_atoms(t):
            key = term_structural_key(core)
            if key not in accum:
                accum[key] = np.zeros(out_dim, float)
                cores[key] = core
                order.append(key)
            accum[key] += float(sc) * row[:out_dim]
    if not order:
        return ([], np.zeros((0, out_dim), float))
    export_terms: List[Term] = []
    rows: List[np.ndarray] = []
    for key in order:
        row = np.asarray(accum[key], float)
        row[np.abs(row) < tol] = 0.0
        if np.any(np.abs(row) >= tol):
            export_terms.append(cores[key])
            rows.append(row.copy())
    if not rows:
        return ([], np.zeros((0, out_dim), float))
    return (export_terms, np.vstack(rows))

def dimensionless_public_export_rhs(terms, C, Xtr, d):
    (export_terms, export_C) = canonical_export_rhs(terms, C, d, np.finfo(float).tiny)
    if not export_terms:
        return (export_terms, export_C)
    (X0, _) = flatten_pairs(Xtr)
    values = feature(X0, export_terms)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        return canonical_export_rhs(terms, C, d, max(EQUATION_TOL, COEF_TOL))
    feature_rms = np.sqrt(np.mean(values * values, axis=0))
    link_rms = np.abs(export_C) * feature_rms[:, None]
    rhs_values = values @ export_C
    rhs_rms = np.sqrt(np.mean(rhs_values * rhs_values, axis=0))
    roundoff_floor = np.finfo(float).eps * float(max(values.shape)) * np.maximum(np.max(link_rms, axis=0), np.finfo(float).tiny)
    denominator = np.maximum(rhs_rms, roundoff_floor)
    activity = link_rms / denominator[None, :]
    support = activity > max(float(EXPORT_COEF_REL_FLOOR), math.sqrt(np.finfo(float).eps))
    filtered = np.where(support, export_C, 0.0)
    active_rows = np.any(support, axis=1)
    if not np.any(active_rows):
        return ([], np.zeros((0, int(d)), float))
    return ([term for (term, keep) in zip(export_terms, active_rows) if keep], np.asarray(filtered[active_rows], float))

def finalize_public_candidate(seed, Xtr, Xva, dt, d):
    if bool(seed.get('flow_integral_refit', False)):
        return (dict(seed), float(np.finfo(float).tiny), list(seed.get('terms', [])), np.asarray(seed.get('C', []), float))
    polished = final_projection_polish(seed, Xtr, dt, d, Xva=Xva)
    trials = collect_candidate_variants([seed] + ([] if polished is seed else [polished]), Xtr, Xva, dt, d)
    try:
        final = choose_final(trials, Xva, dt, d) or seed if len(trials) > 1 else seed
    except Exception:
        final = seed
    export_tol = max(EQUATION_TOL, min(max(EQUATION_TOL, COEF_TOL), float(final.get('export_tolerance', max(EQUATION_TOL, COEF_TOL)))))
    (export_terms, export_C) = canonical_export_rhs(final['terms'], final['C'], d, export_tol)
    return (final, float(export_tol), export_terms, export_C)

def choose_public_stage_final(candidates, Xtr, Xva, dt, d):
    seeds = [candidate for candidate in candidates if candidate is not None]
    public_rows = []
    for (source_index, seed) in enumerate(seeds):
        try:
            (finalized, export_tolerance, terms, coefficients) = finalize_public_candidate(seed, Xtr, Xva, dt, d)
        except Exception:
            continue
        row = dict(finalized)
        row['terms'] = list(terms)
        row['C'] = np.asarray(coefficients, float)
        row['export_tolerance'] = float(export_tolerance)
        row['_public_stage_source_index'] = int(source_index)
        row['tag'] = f"public_stage_{source_index}_{row.get('tag', 'candidate')}"
        public_rows.append(row)
    if not public_rows:
        return choose_final(seeds, Xva, dt, d)
    chosen = choose_final(public_rows, Xva, dt, d)
    return dict(seeds[int(chosen['_public_stage_source_index'])])

def build_fit_result(final, Xtr, Xva, dt, d):
    seed = final
    (final, export_tol, export_terms, export_C) = finalize_public_candidate(seed, Xtr, Xva, dt, d)
    baseline_public_links = int(np.count_nonzero(np.abs(export_C) >= export_tol))
    alias_family = [final]
    public_alias_ambiguous = False
    try:
        (X0, _) = flatten_pairs(Xtr)
        for output in range(d):
            active_public = np.where(np.abs(export_C[:, int(output)]) >= export_tol)[0]
            if active_public.size <= 1:
                continue
            public_values = feature(X0, [export_terms[int(index)] for index in active_public])
            public_norms = np.linalg.norm(public_values, axis=0)
            valid_public = np.isfinite(public_norms) & (public_norms > 0.0)
            normalized_public = public_values[:, valid_public] / public_norms[valid_public]
            public_rank = int(normalized_public.shape[1])
            if normalized_public.shape[1] > 1:
                public_singular = np.linalg.svd(normalized_public, compute_uv=False)
                public_rank_tol = max(float(np.max(public_singular)) * float(max(normalized_public.shape)) * float(np.finfo(float).eps), float(np.max(public_singular)) * math.sqrt(max(float(EPS), float(np.finfo(float).eps))))
                public_rank = int(np.sum(public_singular > public_rank_tol))
            public_alias_ambiguous = bool(public_alias_ambiguous or public_rank < normalized_public.shape[1])
    except Exception:
        public_alias_ambiguous = False
    alias_candidates = alias_support_pareto_variants(seed, Xtr, d) if public_alias_ambiguous else []
    flow_identified_alias_reference = None
    if alias_candidates and bool(seed.get('flow_integral_refit', False)):
        try:
            alias_flow_fitting = _flow_source_trajectories(Xtr, d)
            alias_flow_scoring = _flow_source_trajectories(Xva, d)
            alias_flow_block_steps = min(4, min((int(trajectory.shape[0]) - 1 for trajectory in alias_flow_fitting + alias_flow_scoring)))
            if alias_flow_block_steps >= 1:
                seed_alias_mask = np.asarray(seed['C'], float) != 0.0
                alias_fitting_states = np.concatenate(alias_flow_fitting, axis=0)
                alias_flow_scale = np.std(alias_fitting_states, axis=0)
                alias_flow_scale = np.where(np.isfinite(alias_flow_scale) & (alias_flow_scale > 1e-12), alias_flow_scale, 1.0)
                flow_identified_alias_reference = _latent_block_candidate_flow_score(seed['terms'], np.asarray(seed['C'], float), seed_alias_mask, alias_flow_scoring, float(dt), int(d), alias_flow_scale, block_steps=int(alias_flow_block_steps), max_substep=0.02, max_nfev=60)
        except Exception:
            flow_identified_alias_reference = None
    for alias_candidate in alias_candidates:
        alias_flow_evidence = None
        if bool(seed.get('flow_integral_refit', False)):
            if flow_identified_alias_reference is None:
                continue
            try:
                alias_flow_mask = np.asarray(alias_candidate['C'], float) != 0.0
                (alias_flow_coefficients, _) = _candidate_weak_integral_coefficient_initialization(alias_candidate['terms'], np.asarray(alias_candidate['C'], float), alias_flow_mask, alias_flow_fitting, float(dt), int(d), maximum_lag=int(alias_flow_block_steps))
                alias_flow_evidence = _latent_block_candidate_flow_score(alias_candidate['terms'], alias_flow_coefficients, alias_flow_mask, alias_flow_scoring, float(dt), int(d), alias_flow_scale, block_steps=int(alias_flow_block_steps), max_substep=0.02, max_nfev=60)
            except Exception:
                continue
            refitted_alias_candidate = dict(alias_candidate)
            refitted_alias_candidate['C'] = np.asarray(alias_flow_coefficients, float)
            alias_resolution_certified = bool(candidate_snapshot_semigroup_resolution_certified(refitted_alias_candidate, Xva, float(dt), int(d)))
            if not (float(alias_flow_evidence['bic']) <= float(flow_identified_alias_reference['bic']) or (alias_resolution_certified and int(alias_flow_evidence['coefficient_count']) < int(flow_identified_alias_reference['coefficient_count']))):
                continue
            alias_candidate = refitted_alias_candidate
            alias_candidate['flow_identified_alias_support'] = True
            alias_candidate['flow_identified_alias_bic'] = float(alias_flow_evidence['bic'])
            alias_candidate['flow_identified_alias_mse'] = float(alias_flow_evidence['mse'])
            alias_candidate['flow_identified_alias_max_substep'] = 0.02
        alias_tol = max(EQUATION_TOL, min(max(EQUATION_TOL, COEF_TOL), float(alias_candidate.get('export_tolerance', max(EQUATION_TOL, COEF_TOL)))))
        (_, alias_export_C) = canonical_export_rhs(alias_candidate['terms'], alias_candidate['C'], d, alias_tol)
        alias_public_links = int(np.count_nonzero(np.abs(alias_export_C) >= alias_tol))
        if alias_public_links < baseline_public_links:
            alias_family.append(alias_candidate)
    if len(alias_family) > 1:
        try:
            alias_final = choose_final(alias_family, Xva, dt, d)
        except Exception:
            alias_final = None
        if alias_final is not None:
            final = alias_final
            if bool(final.get('flow_identified_alias_support', False)):
                alias_final_mask = np.asarray(final['C'], float) != 0.0
                alias_final_fit = _latent_block_candidate_flow_fit(final['terms'], np.asarray(final['C'], float), alias_final_mask, list(alias_flow_fitting) + list(alias_flow_scoring), float(dt), int(d), block_steps=int(alias_flow_block_steps), max_substep=0.02, max_nfev=60, stability_bounded=True)
                final = dict(final)
                final['C'] = np.asarray(alias_final_fit['coefficients'], float).copy()
                final['C_full'] = np.asarray(alias_final_fit['coefficients'], float).copy()
                final['flow_integral_refit'] = True
                final['flow_integral_refit_source'] = np.asarray(list(alias_flow_fitting) + list(alias_flow_scoring), float)
                final['flow_identified_alias_all_span_mse'] = float(alias_final_fit['mse'])
            export_tol = max(EQUATION_TOL, min(max(EQUATION_TOL, COEF_TOL), float(final.get('export_tolerance', max(EQUATION_TOL, COEF_TOL)))))
            (export_terms, export_C) = canonical_export_rhs(final['terms'], final['C'], d, export_tol)
    if bool(final.get('flow_integral_refit', False)):
        export_terms = list(final.get('terms', []))
        export_C = np.asarray(final.get('C', []), float)
    else:
        export_source = np.asarray(Xtr, float)
        (export_terms, export_C) = dimensionless_public_export_rhs(final['terms'], final['C'], export_source, d)
    export_tol = float(np.finfo(float).tiny)
    eqs = equation_lines(d, export_terms, export_C, export_tol)
    return {'algorithm': 'unified_koopman_expression_dag', 'terms': export_terms, 'C': export_C, 'equations': eqs, 'canonical_equations': eqs, 'export_tolerance': float(export_tol)}

def reset_search_caches():
    _compute_reset_exact_caches()
    _STATE_ARRAY_IDENTITIES.clear()
    _STATE_VIEW_KEYS.clear()
    _CANDIDATE_CACHE.clear()
    _OPERATOR_FIT_CACHE.clear()
    _WINDOW_LOSS_CACHE.clear()
    _NECESSITY_CACHE.clear()
    _TERM_VALUE_CACHE.clear()
    _SAFE_TERM_VALUE_CACHE.clear()
    _TERM_STATS_CACHE.clear()
    _FEATURE_CACHE.clear()
    _WEAK_SIMPSON_OPERATOR_CACHE.clear()
    _TARGET_RMS_SCALE_CACHE.clear()
    _SEMIGROUP_TARGET_SCALE_CACHE.clear()
    _EXPORT_COMPLEXITY_CACHE.clear()
    _FLATTEN_CACHE.clear()
    _NODE_CONSTRUCTOR_CACHE.clear()
    _AFFINE_WEAK_RESULT_CACHE.clear()
    _AFFINE_PROJECTION_RESULT_CACHE.clear()
    _AFFINE_PROFILE_RESULT_CACHE.clear()
    _AFFINE_STATE_REFIT_RESULT_CACHE.clear()
    _AFFINE_SHARED_WEAK_SUPPORT_CACHE.clear()

def _release_completed_search_memoization():
    reset_search_caches()
    import gc
    gc.collect()

def resource_expression_dag_frontiers(d: int, cap: int | None=None, resource_tier: int | None=None) -> Tuple[List[Term], List[Term]]:
    cap = int(cap if cap is not None else 96)
    max_support = 2
    resource_tier = max(1, int(resource_tier if resource_tier is not None else 3))
    xs = [state(i) for i in range(d)]
    anchors = list(xs)
    unary_terms = []
    affine_variant_keys = set()
    for q in anchors:
        if len(q.support) > max_support:
            continue
        for op in EQL_PRIMITIVES:
            if op == 'id':
                continue
            for qq in primitive_affine_variants(op, q):
                try:
                    u = unary(op, qq)
                    if len(u.support) <= max_support and operator_complexity(u) <= 18.0:
                        if not same_term(qq, q):
                            affine_variant_keys.add(term_structural_key(u))
                        unary_terms.append(u)
                except Exception:
                    continue

    def assemble(unary_pool, variant_names):
        terms = list(common_product_dag_resources(d, resource_tier)) + list(unary_pool)
        compact = sorted(dedupe(unary_pool), key=lambda t: (operator_complexity(t), t.name))[:max(12, 4 * d + 8)]
        for x in xs:
            for u in compact:
                if len(set(x.support) | set(u.support)) <= max_support:
                    terms.append(mul(x, u))
        terms = [t for t in dedupe(terms) if len(t.support) <= max_support and operator_complexity(t) <= 24.0]
        reserved = sorted([t for t in terms if term_structural_key(t) in variant_names], key=lambda t: (operator_complexity(t), len(t.support), t.name))[:12]
        ordered = sorted([t for t in terms if term_structural_key(t) not in variant_names], key=lambda t: (operator_complexity(t), len(t.support), t.name))[:max(1, cap)]
        return dedupe(ordered + reserved)
    canonical_unary = [term for term in unary_terms if term_structural_key(term) not in affine_variant_keys]
    canonical = assemble(canonical_unary, set())
    extended = assemble(unary_terms, affine_variant_keys)
    return (extended, canonical)

def generic_depth_two_joint_sources(Xtr, d, residual_data=None):
    d = max(1, int(d))
    max_support = min(3, d)
    residual_data = residual_data if residual_data is not None else linear_snapshot_residual(Xtr, d)
    base = dedupe([const_one('base')] + common_product_dag_resources(d, 2))

    def finite(rows):
        return dedupe([term for term in rows if term.op not in ('const', 'c') and len(term.support) <= max_support and (term_dag_node_count(term) <= 14) and (operator_complexity(term) <= 28.0)])

    def ranked(rows):
        scored = prefit_term_rows(finite(rows), residual_data)
        return sorted(scored, key=lambda row: (-(row[0] / (1.0 + 0.06 * row[1] + 0.01 * row[2])), row[1], row[2], row[3].name))
    if len(base) > 24:
        base = [const_one('base')] + [row[3] for row in ranked(base)[:23]]
        base = dedupe(base)
    depth_one = []
    for q in base:
        for op in GENERIC_COMPOSITION_PRIMITIVES:
            if op == 'id':
                continue
            for variant in primitive_affine_variants(op, q):
                depth_one.append(unary(op, variant))
    for (index, left) in enumerate(base):
        for right in base[index:]:
            depth_one.extend((add(left, right), add(left, mul(cval(-1.0), right)), mul(left, right), div(left, right)))
            if not same_term(left, right):
                depth_one.append(div(right, left))
    depth_one = finite(depth_one)
    if len(depth_one) > 192:
        depth_one = [row[3] for row in ranked(depth_one)[:192]]
    parent_descriptors = []
    for parent in depth_one:
        descendants = []
        for op in GENERIC_COMPOSITION_PRIMITIVES:
            if op == 'id':
                continue
            for variant in primitive_affine_variants(op, parent):
                descendants.append(unary(op, variant))
        for atom in base:
            descendants.extend((add(parent, atom), add(parent, mul(cval(-1.0), atom)), mul(parent, atom), div(parent, atom), div(atom, parent)))
        descendants = finite(descendants)
        parent_descriptors.append((parent, descendants))
    parent_scores = _compute_calls('depth_two_parent_ranking', [
        ('_compute_depth_two_numeric', (descendants, residual_data), {}, False, False)
        for parent, descendants in parent_descriptors])
    parent_rows = []
    for (parent, descendants), result in zip(parent_descriptors, parent_scores):
        if result is not None:
            score, indices = result
            selected = [descendants[index] for index in indices]
            parent_rows.append((float(score), term_structural_key(parent), parent, selected))
    parent_rows = sorted(parent_rows, key=lambda row: (-row[0], row[1]))[:16]
    groups = [dedupe([parent] + selected) for (_, _, parent, selected) in parent_rows]
    roots = dedupe([term for group in groups for term in group])
    return (roots, groups)

def generic_compositional_data_frontier(Xtr, d: int, residual_data=None, rounds: int=4, beam: int=192, parent_cap: int=72, max_support: int=3, return_terminal: bool=False):
    d = max(1, int(d))
    rounds = max(1, int(rounds))
    beam = max(8, int(beam))
    parent_cap = max(8, int(parent_cap))
    max_support = max(1, min(d, int(max_support)))
    affine_atom_cap = GENERIC_COMPOSITION_AFFINE_CAP
    carrier_cap = GENERIC_COMPOSITION_CARRIER_CAP
    transformed_cap = GENERIC_COMPOSITION_TRANSFORMED_CAP
    terminal_atom_cap = GENERIC_COMPOSITION_TERMINAL_CAP
    joint_group_cap = GENERIC_COMPOSITION_GROUP_CAP
    joint_group_width = GENERIC_COMPOSITION_GROUP_WIDTH
    residual_data = residual_data if residual_data is not None else linear_snapshot_residual(Xtr, d)
    prefit_row_cache = {}
    seeds = dedupe(common_product_dag_resources(d, min(2, rounds)))
    bank = list(seeds)
    seen = term_key_set(seeds)

    def production_signature(term):
        child_ops = tuple((child.op for child in term.children if isinstance(child, Term)))
        return str(term.op) + ':' + ':'.join(child_ops)

    def structural_key(term):
        return (tuple(term.support), production_signature(term), term_dag_node_count(term))

    def admissible_rows(rows):
        return dedupe([term for term in rows if term.op not in ('const', 'c') and len(term.support) <= max_support and (term_dag_node_count(term) <= 14) and (operator_complexity(term) <= 28.0)])

    def complete_set_residual_score(terms):
        return _compute_complete_residual_score(terms, residual_data)

    def shared_child_context_signature(root, child_key):
        paths = []

        def rec(node, path):
            if not isinstance(node, Term):
                return
            for (child_index, child) in enumerate(node.children):
                if not isinstance(child, Term):
                    continue
                next_path = path + ((str(node.op), int(child_index)),)
                if term_structural_key(child) == child_key:
                    paths.append(next_path)
                else:
                    rec(child, next_path)
        rec(root, tuple())
        return tuple(sorted(paths))

    def finite_rows(rows):
        out = []
        for term in dedupe(rows):
            if term_structural_key(term) in seen or term.op in ('const', 'c'):
                continue
            if len(term.support) > max_support or term_dag_node_count(term) > 14:
                continue
            if operator_complexity(term) > 28.0:
                continue
            out.append(term)
        return out

    def residual_keep(rows, limit, per_cell=3):
        rows = prefit_term_rows(finite_rows(rows), residual_data, row_cache=prefit_row_cache)
        ranked = sorted(rows, key=lambda row: (-(row[0] / (1.0 + 0.06 * row[1])), row[1], row[3].name))
        global_keep = [row[3] for row in ranked[:max(8, limit // 2)]]
        lineages: Dict[str, List[Tuple[float, float, float, Term]]] = {}
        for row in ranked:
            lineages.setdefault(production_signature(row[3]), []).append(row)
        lineage_keep = []
        for key in sorted(lineages, key=lambda name: -(lineages[name][0][0] / (1.0 + 0.06 * lineages[name][0][1]))):
            lineage_keep.extend((row[3] for row in lineages[key][:2]))
        cells: Dict[Tuple[Tuple[int, ...], str, int], List[Tuple[float, float, float, Term]]] = {}
        for row in ranked:
            cells.setdefault(structural_key(row[3]), []).append(row)
        diverse = []
        for key in sorted(cells, key=lambda item: -(cells[item][0][0] / (1.0 + 0.06 * cells[item][0][1]))):
            diverse.extend((row[3] for row in cells[key][:per_cell]))
        selected = []
        streams = [global_keep, lineage_keep, diverse]
        index = 0
        while len(selected) < limit and any((index < len(stream) for stream in streams)):
            for stream in streams:
                if index < len(stream):
                    term = stream[index]
                    if all((not same_term(term, old) for old in selected)):
                        selected.append(term)
                        if len(selected) >= limit:
                            break
            index += 1
        return selected
    atoms = [state(i) for i in range(d)]
    affine_atoms = dedupe(seeds)
    if len(affine_atoms) > affine_atom_cap:
        affine_rows = prefit_term_rows(affine_atoms, residual_data, row_cache=prefit_row_cache)
        affine_atoms = [row[3] for row in sorted(affine_rows, key=lambda row: (-(row[0] / (1.0 + 0.06 * row[1])), row[1], row[3].name))[:affine_atom_cap]]
    affine_cap = carrier_cap
    carriers = []

    def add_carrier_orbit(q):
        for term in (q, add(q, const_one('base')), add(q, cval(-1.0))):
            if len(term.support) <= max_support:
                carriers.append(term)
    for q in affine_atoms:
        add_carrier_orbit(q)
        if len(carriers) >= affine_cap:
            break
    if len(carriers) < affine_cap:
        for (i, a) in enumerate(affine_atoms):
            for b in affine_atoms[i + 1:]:
                for signed_b in (b, mul(cval(-1.0), b)):
                    add_carrier_orbit(add(a, signed_b))
                    if len(carriers) >= affine_cap:
                        break
                if len(carriers) >= affine_cap:
                    break
            if len(carriers) >= affine_cap:
                break
    if len(carriers) < affine_cap:
        stop = False
        for (i, a) in enumerate(affine_atoms):
            for j in range(i + 1, len(affine_atoms)):
                for k in range(j + 1, len(affine_atoms)):
                    for sign_b in (1.0, -1.0):
                        for sign_c in (1.0, -1.0):
                            b = affine_atoms[j] if sign_b > 0 else mul(cval(-1.0), affine_atoms[j])
                            c = affine_atoms[k] if sign_c > 0 else mul(cval(-1.0), affine_atoms[k])
                            add_carrier_orbit(add(add(a, b), c))
                            if len(carriers) >= affine_cap:
                                stop = True
                                break
                        if stop:
                            break
                    if stop:
                        break
                if stop:
                    break
            if stop:
                break
    carriers = dedupe(carriers)[:affine_cap]
    transformed = []
    for q in carriers:
        for op in GENERIC_COMPOSITION_PRIMITIVES:
            if op == 'id':
                continue
            for qq in primitive_affine_variants(op, q):
                transformed.append(unary(op, qq))
    transformed = finite_rows(transformed)
    if len(transformed) > transformed_cap:
        transformed = residual_keep(transformed, transformed_cap, per_cell=4)
    terminal = list(transformed)
    terminal_atoms = list(atoms)
    if len(terminal_atoms) > terminal_atom_cap:
        terminal_atoms = select_by_snapshot_residual(Xtr, terminal_atoms, d, terminal_atom_cap, residual_data)
    terminal_atoms = terminal_atoms + [const_one('base')]
    for u in transformed:
        for a in terminal_atoms:
            terminal.append(add(u, a))
            terminal.append(add(u, mul(cval(-1.0), a)))
            terminal.append(mul(u, a))
            terminal.append(div(u, a))
            terminal.append(div(a, u))
        terminal.extend((add(u, const_one('base')), add(u, cval(-1.0))))
    layered_cap = max(beam, GENERIC_COMPOSITION_LAYERED_CAP)
    layered_keep = residual_keep(terminal, layered_cap, per_cell=4)
    terminal_rows = prefit_term_rows(finite_rows(terminal), residual_data, row_cache=prefit_row_cache)
    terminal_row_map = {term_structural_key(row[3]): row for row in terminal_rows}
    shared_groups: Dict[Any, List[Term]] = {}
    for term in finite_rows(terminal):
        for child in term.children:
            if isinstance(child, Term) and child.op not in ('const', 'c', 'x'):
                shared_groups.setdefault(term_structural_key(child), []).append(term)
    joint_rows = []
    for (child_name, terms) in shared_groups.items():
        ranked_terms = sorted(dedupe(terms), key=lambda term: -(terminal_row_map.get(term_structural_key(term), (0.0, 0.0, 0.0, term))[0] / (1.0 + 0.06 * terminal_row_map.get(term_structural_key(term), (0.0, 0.0, 0.0, term))[1])))[:joint_group_width]
        if len(ranked_terms) < 2:
            continue
        scores = []
        for term in ranked_terms[:joint_group_width]:
            row = terminal_row_map.get(term_structural_key(term))
            if row is not None:
                scores.append(row[0] / (1.0 + 0.06 * row[1]))
        if scores:
            joint_rows.append((sum(scores), child_name, ranked_terms))
    joint_rows = sorted(joint_rows, key=lambda row: (-row[0], row[1]))[:joint_group_cap]
    joint_sets = [row[2] for row in joint_rows]
    joint_terms = dedupe([term for group in joint_sets for term in group])
    for term in dedupe(carriers + layered_keep + joint_terms):
        key = term_structural_key(term)
        if key not in seen:
            seen.add(key)
            bank.append(term)
    first_raw = []
    for q in atoms:
        for op in GENERIC_COMPOSITION_PRIMITIVES:
            if op == 'id':
                continue
            for qq in primitive_affine_variants(op, q):
                first_raw.append(unary(op, qq))
    for a in atoms:
        for b in atoms + [const_one('base')]:
            first_raw.append(add(a, b))
            first_raw.append(add(a, mul(cval(-1.0), b)))
            first_raw.append(mul(a, b))
            first_raw.append(div(a, b))
            first_raw.append(div(b, a))
    first = finite_rows(first_raw)
    first_cap = max(512, beam)
    if len(first) > first_cap:
        first_rows = prefit_term_rows(first, residual_data, row_cache=prefit_row_cache)
        first_ranked = sorted(first_rows, key=lambda row: (-(row[0] / (1.0 + 0.06 * row[1])), row[1], row[3].name))
        first = [row[3] for row in first_ranked[:first_cap]]
    active = dedupe(seeds + first + layered_keep)
    round_roots = dedupe(first + layered_keep)
    for term in active:
        seen.add(term_structural_key(term))
    bank.extend(active)
    for _ in range(max(0, rounds - 1)):
        parents = sorted(dedupe(bank + [const_one('base')]), key=lambda term: (term_dag_node_count(term), operator_complexity(term), len(term.support), term.name))[:parent_cap]
        active_nodes = sorted(dedupe(active), key=lambda term: (term_dag_node_count(term), operator_complexity(term), len(term.support), term.name))[:max(parent_cap, beam)]
        raw = []
        for q in active_nodes:
            for op in GENERIC_COMPOSITION_PRIMITIVES:
                if op == 'id':
                    continue
                for qq in primitive_affine_variants(op, q):
                    raw.append(unary(op, qq))
        for a in active_nodes:
            for b in parents:
                raw.append(add(a, b))
                raw.append(add(a, mul(cval(-1.0), b)))
                raw.append(mul(a, b))
                raw.append(div(a, b))
                raw.append(div(b, a))
        fresh = finite_rows(raw)
        rows = prefit_term_rows(fresh, residual_data, row_cache=prefit_row_cache)
        if not rows:
            break
        ranked = sorted(rows, key=lambda row: (-(row[0] / (1.0 + 0.06 * row[1])), row[1], row[3].name))
        global_keep = [row[3] for row in ranked[:max(8, beam // 2)]]
        cells: Dict[Tuple[Tuple[int, ...], str, int], List[Tuple[float, float, float, Term]]] = {}
        for row in ranked:
            cells.setdefault(structural_key(row[3]), []).append(row)
        diverse = []
        for key in sorted(cells, key=lambda item: (len(item[0]), item[0], item[1], item[2])):
            diverse.extend((row[3] for row in cells[key][:3]))
        selected = dedupe(global_keep + diverse)[:beam]
        if not selected:
            break
        for term in selected:
            seen.add(term_structural_key(term))
        bank.extend(selected)
        round_roots.extend(selected)
        active = selected
    orbit_atoms = dedupe([const_one('base')] + affine_atoms)
    first_orbit_raw = []
    for atom in orbit_atoms:
        for op in GENERIC_COMPOSITION_PRIMITIVES:
            if op == 'id':
                continue
            for variant in primitive_affine_variants(op, atom):
                first_orbit_raw.append(unary(op, variant))
    for (atom_index, left) in enumerate(orbit_atoms):
        for right in orbit_atoms[atom_index:]:
            first_orbit_raw.extend((add(left, right), add(left, mul(cval(-1.0), right)), add(right, mul(cval(-1.0), left)), mul(left, right), div(left, right)))
            if not same_term(left, right):
                first_orbit_raw.append(div(right, left))
    first_orbit = admissible_rows(first_orbit_raw)
    per_parent_productions = 2 * (len(GENERIC_COMPOSITION_PRIMITIVES) - 1) + 6 * len(orbit_atoms)
    remaining_productions = max(0, GENERIC_COMPOSITION_ORBIT_PRODUCTION_CAP - len(first_orbit))
    second_parent_cap = min(len(first_orbit), remaining_productions // max(1, per_parent_productions))
    second_parents = first_orbit
    if len(second_parents) > second_parent_cap:
        second_rows = prefit_term_rows(second_parents, residual_data, row_cache=prefit_row_cache)
        ranked_second = sorted(second_rows, key=lambda row: (-(row[0] / (1.0 + 0.06 * row[1])), row[1], term_structural_key(row[3])))
        global_second = [row[3] for row in ranked_second[:max(1, second_parent_cap // 2)]]
        structural_cells: Dict[Any, List[Tuple[float, float, float, Term]]] = {}
        for row in ranked_second:
            structural_cells.setdefault(structural_key(row[3]), []).append(row)
        diverse_second = []
        for rank in range(4):
            for cell in sorted(structural_cells, key=lambda key: -(structural_cells[key][0][0] / (1.0 + 0.06 * structural_cells[key][0][1]))):
                if rank < len(structural_cells[cell]):
                    diverse_second.append(structural_cells[cell][rank][3])
        second_parents = []
        stream_index = 0
        streams = (global_second, diverse_second)
        while len(second_parents) < second_parent_cap and any((stream_index < len(stream) for stream in streams)):
            for stream in streams:
                if stream_index < len(stream):
                    term = stream[stream_index]
                    if all((not same_term(term, old) for old in second_parents)):
                        second_parents.append(term)
                        if len(second_parents) >= second_parent_cap:
                            break
            stream_index += 1
    second_orbit_raw = []
    for parent in second_parents:
        for op in GENERIC_COMPOSITION_PRIMITIVES:
            if op == 'id':
                continue
            for variant in primitive_affine_variants(op, parent):
                second_orbit_raw.append(unary(op, variant))
        for atom in orbit_atoms:
            second_orbit_raw.extend((add(parent, atom), add(parent, mul(cval(-1.0), atom)), add(atom, mul(cval(-1.0), parent)), mul(parent, atom), div(parent, atom), div(atom, parent)))
    complete_orbit = dedupe(first_orbit + admissible_rows(second_orbit_raw))
    context_root_pool = dedupe(round_roots + complete_orbit)
    context_row_map = {term_structural_key(row[3]): row for row in prefit_term_rows(context_root_pool, residual_data, row_cache=prefit_row_cache)}
    shared_internal: Dict[Any, Tuple[Term, List[Term]]] = {}
    for root in context_root_pool:
        root_key = term_structural_key(root)
        for (child_key, child) in internal_subexpression_map(root).items():
            if child_key == root_key:
                continue
            shared_internal.setdefault(child_key, (child, []))[1].append(root)
    shared_context_rows = []
    for (child_key, (child, child_roots)) in shared_internal.items():
        context_groups: Dict[Any, List[Term]] = {}
        for root in dedupe(child_roots):
            context = shared_child_context_signature(root, child_key)
            if context:
                context_groups.setdefault(context, []).append(root)
        for (context, context_roots) in context_groups.items():
            context_roots = dedupe(context_roots)
            if len(context_roots) < 2:
                continue
            context_roots = sorted(context_roots, key=lambda root: (-(context_row_map.get(term_structural_key(root), (0.0, 0.0, 0.0, root))[0] / (1.0 + 0.06 * context_row_map.get(term_structural_key(root), (0.0, 0.0, 0.0, root))[1])), term_structural_key(root)))[:joint_group_width]
            closure = dedupe([child] + context_roots)
            shared_context_rows.append((None, (child_key, context), closure))
    context_scores = _compute_calls('compositional_shared_context_score', [
        ('_compute_complete_residual_score', (row[2], residual_data), {}, False, False)
        for row in shared_context_rows])
    shared_context_rows = [(score, row[1], row[2]) for score, row in zip(context_scores, shared_context_rows)]
    shared_context_rows = sorted(shared_context_rows, key=lambda row: (-row[0], row[1]))[:joint_group_cap]
    completed_context_rows = []
    for (base_score, row_key, group) in shared_context_rows:
        completed = list(group)
        for _ in range(2):
            alternatives = []
            for atom in affine_atoms:
                if any((same_term(atom, term) for term in completed)):
                    continue
                trial = dedupe(completed + [atom])
                alternatives.append((None, operator_complexity(atom), term_structural_key(atom), trial))
            alternative_scores = _compute_calls('compositional_completion_alternatives', [
                ('_compute_complete_residual_score', (row[3], residual_data), {}, False, False)
                for row in alternatives])
            alternatives = [(score, row[1], row[2], row[3]) for score, row in zip(alternative_scores, alternatives)]
            if alternatives:
                completed = min(alternatives, key=lambda row: (-row[0], row[1], row[2]))[3]
        completed_context_rows.append((complete_set_residual_score(completed), base_score, row_key, completed))
    completed_context_rows = sorted(completed_context_rows, key=lambda row: (-row[0], -row[1], row[2]))[:joint_group_cap]
    joint_signatures = {tuple(sorted((term_structural_key(term) for term in group))) for group in joint_sets}
    for (_, _, _, group) in completed_context_rows:
        signature = tuple(sorted((term_structural_key(term) for term in group)))
        if signature not in joint_signatures:
            joint_signatures.add(signature)
            joint_sets.append(group)
    full_bank = dedupe(bank)
    if return_terminal:
        return (full_bank, dedupe(round_roots), joint_sets)
    return full_bank

def _compute_terminal_group_score(shared_child, rows, pair_X0, split_a, split_b, singleton_crossfit_contexts, crossfit_folds):
    """Numerical group scores only; DAG generation and heap ordering remain in the coordinator."""
    def crossfit_gain(design):
        design = np.asarray(design, float)
        if design.ndim == 1:
            design = design.reshape(-1, 1)
        directional = []
        for (context, fold) in zip(singleton_crossfit_contexts, crossfit_folds):
            (train, valid, normalized_base_train, normalized_base_valid, normalized_target_train, normalized_target_valid, target_scale, base_gram, normalized_base_coef, baseline_prediction, base_error) = context
            train_values = design[train]
            valid_values = design[valid]
            value_scale = np.sqrt(np.mean(train_values * train_values, axis=0))
            value_scale = np.where(np.isfinite(value_scale) & (value_scale > np.finfo(float).tiny), value_scale, 1.0)
            normalized_train_values = train_values / value_scale[None, :]
            normalized_valid_values = valid_values / value_scale[None, :]
            cross_gram = normalized_base_train.T @ normalized_train_values
            solved_cross = np.linalg.solve(base_gram, cross_gram)
            candidate_gram = normalized_train_values.T @ normalized_train_values
            candidate_gram.flat[::candidate_gram.shape[0] + 1] += float(RIDGE_LAMBDA)
            schur = candidate_gram - cross_gram.T @ solved_cross
            candidate_rhs = normalized_train_values.T @ normalized_target_train
            candidate_rhs -= cross_gram.T @ normalized_base_coef
            try:
                candidate_coef = np.linalg.solve(schur, candidate_rhs)
                residualized_valid = normalized_valid_values - normalized_base_valid @ solved_cross
                normalized_prediction = baseline_prediction + residualized_valid @ candidate_coef
                raw_residual = (normalized_target_valid - normalized_prediction) * target_scale[None, :]
                augmented_error = float(np.sum(raw_residual * raw_residual))
            except np.linalg.LinAlgError:
                (train_mask, valid_mask, base_train, base_valid, target_train, target_valid, _) = fold
                augmented_train = np.column_stack((base_train, design[train_mask]))
                augmented_valid = np.column_stack((base_valid, design[valid_mask]))
                augmented_coef = numeric_ridge_solve(augmented_train, target_train)
                augmented_error = float(np.sum((target_valid - augmented_valid @ augmented_coef) ** 2))
            directional.append(1.0 - augmented_error / base_error)
        return min(directional)

    def crossfit_singleton_gains(design, batch_size=256):
        design = np.asarray(design, float)
        if design.ndim == 1:
            design = design.reshape(-1, 1)
        gains = np.full(design.shape[1], -np.inf, float)
        for start in range(0, design.shape[1], int(batch_size)):
            stop = min(design.shape[1], start + int(batch_size))
            block = design[:, start:stop]
            directional = []
            for context in singleton_crossfit_contexts:
                (train, valid, normalized_base_train, normalized_base_valid, normalized_target_train, normalized_target_valid, target_scale, base_gram, normalized_base_coef, baseline_prediction, base_error) = context
                train_values = block[train]
                valid_values = block[valid]
                value_scale = np.sqrt(np.mean(train_values * train_values, axis=0))
                value_scale = np.where(np.isfinite(value_scale) & (value_scale > np.finfo(float).tiny), value_scale, 1.0)
                normalized_train_values = train_values / value_scale[None, :]
                normalized_valid_values = valid_values / value_scale[None, :]
                cross_gram = normalized_base_train.T @ normalized_train_values
                solved_cross = np.linalg.solve(base_gram, cross_gram)
                schur = np.sum(normalized_train_values * normalized_train_values, axis=0) + float(RIDGE_LAMBDA) - np.sum(cross_gram * solved_cross, axis=0)
                candidate_rhs = normalized_train_values.T @ normalized_target_train
                candidate_rhs -= cross_gram.T @ normalized_base_coef
                candidate_coef = np.divide(candidate_rhs, schur[:, None], out=np.zeros_like(candidate_rhs), where=np.isfinite(schur[:, None]) & (np.abs(schur[:, None]) > np.finfo(float).tiny))
                residualized_valid = normalized_valid_values - normalized_base_valid @ solved_cross
                normalized_prediction = baseline_prediction[:, None, :] + residualized_valid[:, :, None] * candidate_coef[None, :, :]
                raw_residual = (normalized_target_valid[:, None, :] - normalized_prediction) * target_scale[None, None, :]
                error = np.sum(raw_residual * raw_residual, axis=(0, 2))
                directional.append(1.0 - error / base_error)
            block_gain = np.minimum(directional[0], directional[1])
            gains[start:stop] = np.where(np.isfinite(block_gain), block_gain, -np.inf)
        return gains

    def score_group(shared_child, rows):
        if int(np.sum(split_a)) < 2 or int(np.sum(split_b)) < 2:
            return None
        finite_rows = []
        for (_, term) in rows:
            raw = _safe_term_values(term, pair_X0)
            if raw is not None:
                values = np.asarray(raw, float).reshape(-1)
                finite_rows.append((term, values))
        if not finite_rows:
            return None
        design = np.column_stack([row[1] for row in finite_rows])
        singleton_rows = []
        for ((term, values), gain) in zip(finite_rows, crossfit_singleton_gains(design)):
            if np.isfinite(gain):
                singleton_rows.append((float(gain), float(operator_complexity(term)), term, values))
        if not singleton_rows:
            return None
        singleton_rows = sorted(singleton_rows, key=lambda row: (-row[0], row[1], term_structural_key(row[2])))
        sparse_front = singleton_rows[:8]
        finite_terms = [row[2] for row in sparse_front]
        sparse_design = np.column_stack([row[3] for row in sparse_front])
        joint_gain = float(crossfit_gain(sparse_design))
        best_singleton_gain = float(sparse_front[0][0])
        gain = max(best_singleton_gain, joint_gain if np.isfinite(joint_gain) else -float('inf'))
        cost = float(shared_dag_operator_cost(finite_terms))
        return (gain / (1.0 + 0.01 * cost), gain, cost, term_structural_key(shared_child), finite_terms)

    return score_group(shared_child, rows)

def _compute_terminal_root_numeric(term, X0, residual):
    for node in term_dag_nodes(term):
        if node.op != 'div' or len(node.children) != 2 or (not isinstance(node.children[1], Term)):
            continue
        denominator = _safe_term_values(node.children[1], X0)
        if denominator is None:
            return (False, None)
        denominator = np.asarray(denominator, float).reshape(-1)
        scale = max(float(np.sqrt(np.mean(denominator * denominator))), np.finfo(float).tiny)
        if float(np.min(np.abs(denominator))) <= math.sqrt(np.finfo(float).eps) * scale:
            return (False, None)
        if float(np.min(denominator)) < 0.0 < float(np.max(denominator)):
            return (False, None)
    stats = _safe_term_stats(term, X0)
    if stats is None:
        return (True, None)
    values = stats[3]
    fit = float(np.max(np.abs(values.reshape(1, -1) @ residual)) / max(1, len(values)))
    complexity = float(operator_complexity(term))
    quality = fit / (1.0 + 0.06 * complexity)
    return (True, (quality, complexity))

def generic_streamed_depth_two_terminal_roots(Xtr, d, residual_data=None, base_cap=GENERIC_DEPTH2_BASE_CAP, root_cap=GENERIC_DEPTH2_ROOT_CAP):
    d = max(1, int(d))
    base_cap = max(1, int(base_cap))
    root_cap = max(8, int(root_cap))
    residual_data = residual_data if residual_data is not None else linear_snapshot_residual(Xtr, d)
    (X0, residual) = residual_data
    (pair_X0, pair_X1) = flatten_pairs(Xtr)
    transition_phase = np.tile(np.arange(max(0, Xtr.shape[1] - 1)), Xtr.shape[0]) % 4
    split_a = transition_phase == 0
    split_b = transition_phase == 2
    state_scale = np.sqrt(np.mean(pair_X1 * pair_X1, axis=0))
    state_scale = np.where(np.isfinite(state_scale) & (state_scale > np.finfo(float).tiny), state_scale, 1.0)
    cross_base = np.column_stack((np.ones(len(pair_X0)), pair_X0 / state_scale[None, :]))
    cross_target = pair_X1 / state_scale[None, :]
    crossfit_folds = []
    singleton_crossfit_contexts = []
    for (train, valid) in ((split_a, split_b), (split_b, split_a)):
        base_train = cross_base[train]
        base_valid = cross_base[valid]
        target_train = cross_target[train]
        target_valid = cross_target[valid]
        base_coef = numeric_ridge_solve(base_train, target_train)
        base_error = float(np.sum((target_valid - base_valid @ base_coef) ** 2)) + np.finfo(float).tiny
        crossfit_folds.append((train, valid, base_train, base_valid, target_train, target_valid, base_error))
        base_scale = np.sqrt(np.mean(base_train * base_train, axis=0))
        target_scale = np.sqrt(np.mean(target_train * target_train, axis=0))
        base_scale = np.where(np.isfinite(base_scale) & (base_scale > np.finfo(float).tiny), base_scale, 1.0)
        target_scale = np.where(np.isfinite(target_scale) & (target_scale > np.finfo(float).tiny), target_scale, 1.0)
        normalized_base_train = base_train / base_scale[None, :]
        normalized_base_valid = base_valid / base_scale[None, :]
        normalized_target_train = target_train / target_scale[None, :]
        normalized_target_valid = target_valid / target_scale[None, :]
        base_gram = normalized_base_train.T @ normalized_base_train
        base_gram.flat[::base_gram.shape[0] + 1] += float(RIDGE_LAMBDA)
        base_rhs = normalized_base_train.T @ normalized_target_train
        normalized_base_coef = np.linalg.solve(base_gram, base_rhs)
        baseline_prediction = normalized_base_valid @ normalized_base_coef
        singleton_crossfit_contexts.append((train, valid, normalized_base_train, normalized_base_valid, normalized_target_train, normalized_target_valid, target_scale, base_gram, normalized_base_coef, baseline_prediction, base_error))


    all_seeds = dedupe(common_product_dag_resources(d, 5))
    low_order = dedupe(common_product_dag_resources(d, 2))
    if len(low_order) >= base_cap:
        seeds = low_order[:base_cap]
    else:
        low_order_keys = term_key_set(low_order)
        remaining = [term for term in all_seeds if term_structural_key(term) not in low_order_keys]
        rows = prefit_term_rows(remaining, residual_data)
        ranked = sorted(rows, key=lambda row: (-(row[0] / (1.0 + 0.06 * row[1])), row[1], term_structural_key(row[3])))
        seeds = low_order + [row[3] for row in ranked[:max(0, base_cap - len(low_order))]]
    one = const_one('base')
    layer_one_raw = list(seeds)
    for q in seeds:
        for op in GENERIC_COMPOSITION_PRIMITIVES:
            if op == 'id':
                continue
            for child in primitive_affine_variants(op, q):
                layer_one_raw.append(unary(op, child))
    first_pool = seeds + [one]
    for (left_index, left) in enumerate(first_pool):
        for right in first_pool[left_index:]:
            layer_one_raw.extend((add(left, right), add(left, mul(cval(-1.0), right)), add(right, mul(cval(-1.0), left)), mul(left, right), div(left, right), div(right, left)))
    layer_one = []
    for term in dedupe(layer_one_raw):
        if not term.support:
            continue
        if term_dag_node_count(term) > 12 or operator_complexity(term) > 28.0:
            continue
        if _safe_term_stats(term, X0) is None:
            continue
        layer_one.append(term)
    layer_one_keys = term_key_set(layer_one)
    global_heap = []
    group_rows = []
    pending_group_calls = []
    terminal_parents = []
    emitted = set()
    counter = [0]
    generated = [0]

    pending_numeric = []

    def flush_numeric():
        if not pending_numeric:
            return
        results = _compute_calls('terminal_root_numerics', [
            ('_compute_terminal_root_numeric', (term, X0, residual), {}, False, False)
            for term, _ in pending_numeric])
        for (term, owner_rows), (domain_valid, scores) in zip(pending_numeric, results):
            if not domain_valid:
                continue
            generated[0] += 1
            if scores is None:
                continue
            quality, complexity = scores
            counter[0] += 1
            row = (quality, -complexity, counter[0], term)
            if len(global_heap) < root_cap:
                heapq.heappush(global_heap, row)
            elif row[:3] > global_heap[0][:3]:
                heapq.heapreplace(global_heap, row)
            key = term_structural_key(term)
            node_count = int(term_dag_node_count(term))
            if node_count <= GENERIC_TERMINAL_PARENT_MAX_NODES and key not in layer_one_keys:
                terminal_parents.append(row)
            if owner_rows is not None:
                owner_rows.append((quality, term))
        pending_numeric.clear()

    def consider(term, owner_rows=None):
        key = term_structural_key(term)
        if key in emitted:
            return
        emitted.add(key)
        if not term.support:
            return
        if term_dag_node_count(term) > 14 or operator_complexity(term) > 32.0:
            return
        pending_numeric.append((term, owner_rows))
        # A transport chunk, not a candidate cap: every admitted root is scored.
        if len(pending_numeric) >= 2048:
            flush_numeric()

    for term in layer_one:
        consider(term)
    for active in layer_one:
        active_rows = []
        for op in GENERIC_COMPOSITION_PRIMITIVES:
            if op == 'id':
                continue
            for child in primitive_affine_variants(op, active):
                consider(unary(op, child), active_rows)
        for parent in first_pool:
            for root in (add(active, parent), add(active, mul(cval(-1.0), parent)), add(parent, mul(cval(-1.0), active)), mul(active, parent), div(active, parent), div(parent, active)):
                consider(root, active_rows)
        pending_group_calls.append((active, active_rows))
    flush_numeric()
    terminal_parent_rows = sorted(terminal_parents, key=lambda row: (-row[0], row[1], row[2]))
    terminal_parent_terms = dedupe([row[3] for row in terminal_parent_rows])
    for active in terminal_parent_terms:
        active_rows = []
        for op in GENERIC_COMPOSITION_PRIMITIVES:
            if op == 'id':
                continue
            for child in primitive_affine_variants(op, active):
                consider(unary(op, child), active_rows)
        for parent in first_pool:
            for root in (add(active, parent), add(active, mul(cval(-1.0), parent)), add(parent, mul(cval(-1.0), active)), mul(active, parent), div(active, parent), div(parent, active)):
                consider(root, active_rows)
        pending_group_calls.append((active, active_rows))
    flush_numeric()
    # Group evidence has no influence on candidate enumeration, consider(),
    # the residual heap, or the terminal-parent list. Evaluate the same groups
    # independently after enumeration and reattach their original Term objects.
    numerical_groups = _compute_calls('terminal_group_scores', [
        ('_compute_terminal_group_score', (active, rows, pair_X0, split_a, split_b,
                                           singleton_crossfit_contexts, crossfit_folds), {}, False, False)
        for active, rows in pending_group_calls])
    for (_, original_rows), group_row in zip(pending_group_calls, numerical_groups):
        if group_row is not None:
            original_by_key = {term_structural_key(term): term for _, term in original_rows}
            group_rows.append((*group_row[:4], [original_by_key[term_structural_key(term)] for term in group_row[4]]))
    selected = [row[3] for row in sorted(global_heap, reverse=True)]
    roots = dedupe(selected)
    ranked_groups = sorted(group_rows, key=lambda row: (-row[0], -row[1], row[2], row[3]))
    groups = [row[4] for row in ranked_groups]
    return (roots, groups, {'base_count': len(seeds), 'layer_one_count': len(layer_one), 'generated_root_count': int(generated[0]), 'retained_root_count': len(roots), 'residual_root_count': len(selected), 'terminal_parent_count': len(terminal_parent_terms), 'shared_group_count': len(group_rows), 'retained_group_count': len(groups), 'grammar_rule_count': 15})



def term_scalar_leaf_values(term):
    values = []
    visited = set()

    def visit(node):
        identity = id(node)
        if identity in visited:
            return
        visited.add(identity)
        if node.op == 'const':
            values.append(1.0)
        elif node.op == 'c':
            values.append(float(node.children[0]))
        else:
            for child in node.children:
                if isinstance(child, Term):
                    visit(child)
    visit(term)
    return values

def term_with_scalar_leaf_values(term, values):
    values = np.asarray(values, float).reshape(-1)
    cursor = [0]
    memo = {}

    def rebuild(node):
        identity = id(node)
        if identity in memo:
            return memo[identity]
        if node.op in ('const', 'c'):
            if cursor[0] >= values.size:
                raise ValueError('missing scalar leaf')
            value = float(values[cursor[0]])
            cursor[0] += 1
            rebuilt = cval(value, node.role)
            memo[identity] = rebuilt
            return rebuilt
        if node.op == 'x':
            memo[identity] = node
            return node
        children = tuple((rebuild(child) if isinstance(child, Term) else child for child in node.children))
        if node.op == 'add':
            rebuilt = add(children[0], children[1], node.role)
        elif node.op == 'mul':
            rebuilt = mul(children[0], children[1], node.role)
        elif node.op == 'div':
            rebuilt = div(children[0], children[1], node.role)
        elif len(children) == 1 and isinstance(children[0], Term):
            rebuilt = unary(node.op, children[0], node.role)
        else:
            raise ValueError(f'unsupported DAG node {node.op!r}')
        memo[identity] = rebuilt
        return rebuilt
    rebuilt = rebuild(term)
    if cursor[0] != values.size:
        raise ValueError('unused scalar leaf')
    return rebuilt

def generic_term_topology_key(term, _memo=None):
    if _memo is None:
        _memo = {}
    identity = id(term)
    cached = _memo.get(identity)
    if cached is not None:
        return cached
    digest = hashlib.blake2b(digest_size=20, person=b'koop-topology-v1')
    if term.op in ('const', 'c'):
        digest.update(b'scalar')
    elif term.op == 'x':
        digest.update(b'x')
        digest.update(np.int64(term.children[0]).tobytes())
    else:
        digest.update(str(term.op).encode('utf-8'))
        digest.update(b'\x00')
        children = [generic_term_topology_key(child, _memo) if isinstance(child, Term) else hashlib.blake2b(type(child).__name__.encode('utf-8'), digest_size=20, person=b'koop-literal-v1').digest() for child in term.children]
        if term.op in ('add', 'mul'):
            children.sort()
        for child_key in children:
            digest.update(child_key)
    key = digest.digest()
    _memo[identity] = key
    return key

def unique_generic_topologies(terms):
    (out, seen) = ([], set())
    memo = {}
    for term in terms:
        key = generic_term_topology_key(term, memo)
        if key not in seen:
            seen.add(key)
            out.append(term)
    return out

def generic_crossfit_context(training):
    split = max(1, len(training) // 2)
    first = np.asarray(training[:split], float)
    second = np.asarray(training[split:], float)
    if len(second) == 0:
        second = first
    (a0, a1) = flatten_pairs(first)
    (b0, b1) = flatten_pairs(second)
    ba = np.column_stack((np.ones(len(a0)), a0))
    bb = np.column_stack((np.ones(len(b0)), b0))
    pinv_a = np.linalg.pinv(ba, rcond=np.sqrt(np.finfo(float).eps))
    pinv_b = np.linalg.pinv(bb, rcond=np.sqrt(np.finfo(float).eps))
    (coef_a, coef_b) = (pinv_a @ a1, pinv_b @ b1)
    (residual_a, residual_b) = (a1 - ba @ coef_a, b1 - bb @ coef_b)
    (residual_b_from_a, residual_a_from_b) = (b1 - bb @ coef_a, a1 - ba @ coef_b)
    base_b = np.mean(residual_b_from_a * residual_b_from_a, axis=0) + 1e-15
    base_a = np.mean(residual_a_from_b * residual_a_from_b, axis=0) + 1e-15
    return (a0, b0, ba, bb, pinv_a, pinv_b, residual_a, residual_b_from_a, residual_b, residual_a_from_b, base_a, base_b)

def _generic_crossfit_score_batch(batch, context, return_column_digests=False):
    (a0, b0, ba, bb, pinv_a, pinv_b, residual_a, residual_b_from_a, residual_b, residual_a_from_b, base_a, base_b) = context
    try:
        (values_a, values_b) = (feature(a0, batch), feature(b0, batch))
    except Exception:
        return ([], {}) if return_column_digests else []
    finite = np.all(np.isfinite(values_a), axis=0) & np.all(np.isfinite(values_b), axis=0)
    if not np.any(finite):
        return ([], {}) if return_column_digests else []
    (va, vb) = (values_a[:, finite], values_b[:, finite])
    (beta_a, beta_b) = (pinv_a @ va, pinv_b @ vb)
    (qa, qb) = (va - ba @ beta_a, vb - bb @ beta_b)
    (qb_from_a, qa_from_b) = (vb - bb @ beta_a, va - ba @ beta_b)
    (norm_a, norm_b) = (np.sum(qa * qa, axis=0), np.sum(qb * qb, axis=0))
    valid = (norm_a > 1e-12) & (norm_b > 1e-12)
    if not np.any(valid):
        return ([], {}) if return_column_digests else []
    alpha_a = qa[:, valid].T @ residual_a / norm_a[valid, None]
    alpha_b = qb[:, valid].T @ residual_b / norm_b[valid, None]
    error_b = np.mean((residual_b_from_a[:, None, :] - qb_from_a[:, valid, None] * alpha_a[None, :, :]) ** 2, axis=0)
    error_a = np.mean((residual_a_from_b[:, None, :] - qa_from_b[:, valid, None] * alpha_b[None, :, :]) ** 2, axis=0)
    gain = np.max(np.minimum((base_b[None, :] - error_b) / base_b[None, :], (base_a[None, :] - error_a) / base_a[None, :]), axis=1)
    columns = np.flatnonzero(finite)[np.flatnonzero(valid)]
    rows = [(term_structural_key(batch[int(column)]), float(score)) for (column, score) in zip(columns, gain) if np.isfinite(score)]
    if not return_column_digests:
        return rows
    digests = {}
    for column in columns:
        column = int(column)
        key = term_structural_key(batch[column])
        observed_column = np.ascontiguousarray(np.concatenate((values_a[:, column], values_b[:, column])).astype(np.float64, copy=False))
        digests[key] = hashlib.sha256(observed_column.tobytes()).digest()
    return (rows, digests)

def _crossfit_parallel_limit_blas():
    global _CROSSFIT_PARALLEL_NUMERICAL_CONTEXT
    try:
        from threadpoolctl import threadpool_limits
        _CROSSFIT_PARALLEL_NUMERICAL_CONTEXT = threadpool_limits(limits=1, user_api='blas')
        _CROSSFIT_PARALLEL_NUMERICAL_CONTEXT.__enter__()
    except ImportError:
        _CROSSFIT_PARALLEL_NUMERICAL_CONTEXT = None

def _crossfit_spawn_initializer(context, return_column_digests):
    global _CROSSFIT_PARALLEL_STATE
    _CROSSFIT_PARALLEL_STATE = (None, context, bool(return_column_digests))
    _crossfit_parallel_limit_blas()

def _crossfit_spawn_worker(batch):
    if _CROSSFIT_PARALLEL_STATE is None:
        raise RuntimeError('crossfit parallel worker was not initialized')
    _, context, return_column_digests = _CROSSFIT_PARALLEL_STATE
    return _generic_crossfit_score_batch(batch, context, return_column_digests=return_column_digests)

def _crossfit_fork_initializer():
    _crossfit_parallel_limit_blas()

def _crossfit_fork_worker(batch_index):
    if _CROSSFIT_PARALLEL_STATE is None:
        raise RuntimeError('crossfit parallel worker was not initialized')
    batches, context, return_column_digests = _CROSSFIT_PARALLEL_STATE
    return _generic_crossfit_score_batch(batches[int(batch_index)], context, return_column_digests=return_column_digests)

def generic_crossfit_scores(terms, context, batch_size=256, return_column_digests=False):
    terms = dedupe(terms)
    batches = [terms[start:start + int(batch_size)] for start in range(0, len(terms), int(batch_size))]
    payload = {'batches': batches, 'context': context, 'return_column_digests': bool(return_column_digests)}
    workers = _compute_worker_limit(len(batches))
    if workers == 1:
        with _compute_blas_context():
            batch_results = [_generic_crossfit_score_batch(batch, context, return_column_digests=bool(return_column_digests)) for batch in batches]
    else:
        batch_results = _compute_ordered_map('crossfit', 'crossfit_score_batch', range(len(batches)), payload, workers)
    scores = {}
    column_digests = {}
    for result in batch_results:
        if return_column_digests:
            rows, digests = result
            column_digests.update(digests)
        else:
            rows = result
        for key, score in rows:
            scores[key] = float(score)
    return (scores, column_digests) if return_column_digests else scores

def generic_crossfit_score(term, context):
    scores = generic_crossfit_scores([term], context, batch_size=1)
    return float(scores.get(term_structural_key(term), -1000000000000.0))

def scalar_leaf_parameterization(term, X0):
    (starts, scales) = ([], [])
    visited = set()

    def visit(node, parent=None, sibling=None):
        identity = id(node)
        if identity in visited:
            return
        visited.add(identity)
        if node.op in ('const', 'c'):
            value = 1.0 if node.op == 'const' else float(node.children[0])
            scale = 1.0
            if isinstance(parent, Term) and parent.op == 'add' and isinstance(sibling, Term) and sibling.support:
                values = _safe_term_values(sibling, X0)
                if values is not None:
                    trial = float(np.sqrt(np.mean(np.asarray(values, float) ** 2)))
                    if np.isfinite(trial) and trial > np.finfo(float).tiny:
                        scale = trial
            starts.append(value / scale)
            scales.append(scale)
            return
        children = [child for child in node.children if isinstance(child, Term)]
        for (index, child) in enumerate(children):
            visit(child, node, children[1 - index] if len(children) == 2 else None)
    visit(term)
    return (np.asarray(starts, float), np.asarray(scales, float))

def replace_shared_subexpression(root, old, new):
    old_key = term_structural_key(old)
    memo = {}

    def rebuild(node):
        key = term_structural_key(node)
        if key == old_key:
            return new
        if key in memo:
            return memo[key]
        if node.op in ('const', 'c', 'x'):
            memo[key] = node
            return node
        children = tuple((rebuild(child) if isinstance(child, Term) else child for child in node.children))
        if node.op == 'add':
            value = add(children[0], children[1], node.role)
        elif node.op == 'mul':
            value = mul(children[0], children[1], node.role)
        elif node.op == 'div':
            value = div(children[0], children[1], node.role)
        elif len(children) == 1 and isinstance(children[0], Term):
            value = unary(node.op, children[0], node.role)
        else:
            raise ValueError(node.op)
        memo[key] = value
        return value
    return rebuild(root)

def optimize_generic_crossfit_topology(root, state_cloud, context, maxiter=GENERIC_AFFINE_FORM_MAXITER):
    (start, scales) = scalar_leaf_parameterization(root, state_cloud)
    if start.size == 0 or start.size > 6:
        return (root, generic_crossfit_score(root, context))
    cache = {}

    def instantiate(values):
        values = np.asarray(values, float)
        if values.shape != start.shape or not np.all(np.isfinite(values)) or np.max(np.abs(values)) > 8.0:
            return None
        try:
            return term_with_scalar_leaf_values(root, values * scales)
        except Exception:
            return None

    def objective(values):
        values = np.asarray(values, float)
        key = values.tobytes()
        if key not in cache:
            term = instantiate(values)
            cache[key] = 1000000000000.0 if term is None else -generic_crossfit_score(term, context)
        return cache[key]
    sign = np.where(start < 0.0, -1.0, 1.0)
    starts = [start] + [sign * magnitude for magnitude in (0.5, 1.0, 2.0)]
    (best_loss, best) = min(((float(objective(values)), np.asarray(values, float)) for values in starts), key=lambda row: (row[0], row[1].tobytes()))
    try:
        result = minimize(objective, best, method='Powell', bounds=[(-8.0, 8.0)] * len(best), options={'maxiter': int(maxiter), 'xtol': 0.001, 'ftol': 1e-05, 'disp': False})
        values = np.asarray(result.x if np.all(np.isfinite(result.x)) else best, float)
        loss = float(objective(values))
        if loss < best_loss:
            (best_loss, best) = (loss, values)
    except Exception:
        pass
    term = instantiate(best)
    return (root if term is None else term, -float(best_loss))

def _parameterized_parallel_initializer(state_cloud, context, maxiter):
    global _PARAMETERIZED_PARALLEL_STATE, _PARAMETERIZED_PARALLEL_NUMERICAL_CONTEXT
    _PARAMETERIZED_PARALLEL_STATE = (state_cloud, context, int(maxiter))
    try:
        from threadpoolctl import threadpool_limits
        _PARAMETERIZED_PARALLEL_NUMERICAL_CONTEXT = threadpool_limits(limits=1, user_api='blas')
        _PARAMETERIZED_PARALLEL_NUMERICAL_CONTEXT.__enter__()
    except ImportError:
        _PARAMETERIZED_PARALLEL_NUMERICAL_CONTEXT = None

def _parameterized_parallel_worker(root):
    if _PARAMETERIZED_PARALLEL_STATE is None:
        raise RuntimeError('parameterized parallel worker was not initialized')
    state_cloud, context, maxiter = _PARAMETERIZED_PARALLEL_STATE
    return optimize_generic_crossfit_topology(root, state_cloud, context, maxiter=maxiter)

def _deterministic_parameterized_calibration_map(roots, state_cloud, context, maxiter):
    roots = list(roots)
    workers = _compute_worker_limit(len(roots))
    payload = {'roots': roots, 'state_cloud': state_cloud, 'context': context, 'maxiter': int(maxiter)}
    results = _compute_ordered_map('parameterized', 'continuous_topology_parameters', range(len(roots)), payload, workers)
    if roots:
        workers = int(_COMPUTE_DISPATCH_STATS[-1].get('workers', workers))
    backend = 'serial' if workers == 1 else 'deterministic_processes'
    if roots and _COMPUTE_DISPATCH_STATS[-1].get('fallback'):
        backend, workers = 'serial_fallback', 1
    return (results, workers, backend)

def _source_projection_core(sources, Xtr, Xva, dt, d):
    sources = list(sources)
    payload = {'sources': sources, 'Xtr': Xtr, 'Xva': Xva, 'dt': float(dt), 'dimension': int(d)}
    projected = _deterministic_affine_parallel_map('source_projection', range(len(sources)), payload, minimum_parallel_tasks=2)
    for (source_index, cand) in projected:
        if cand is not None:
            shared_terms = canonical_candidate_terms(sources[int(source_index)][0], int(d))
            if _terms_signature(shared_terms) == _terms_signature(cand.get('terms', ())):
                cand = dict(cand)
                cand['terms'] = shared_terms
            yield cand
project_candidate_sources = _source_projection_core

def candidate_has_observed_domain_pole(cand, X) -> bool:
    try:
        cloud = np.asarray(X, float).reshape(-1, X.shape[-1])
        active = [term for (_, term, _) in active_terms_and_support(cand['terms'], cand['C'])]
        for root in active:
            for node in term_dag_nodes(root):
                if node.op != 'div' or len(node.children) < 2 or (not isinstance(node.children[1], Term)):
                    continue
                values = np.asarray(term_values_cached(node.children[1], cloud), float).reshape(-1)
                if values.size == 0 or not np.all(np.isfinite(values)):
                    return True
                lo = float(np.min(values))
                hi = float(np.max(values))
                scale = max(1.0, float(np.sqrt(np.mean(values * values))))
                floor = float(np.sqrt(np.finfo(float).eps)) * scale
                if lo < 0.0 < hi or float(np.min(np.abs(values))) <= floor:
                    return True
        return False
    except Exception:
        return True

def build_resource_bank_pools(d, resource_tier):
    (bank, base) = resource_expression_dag_frontiers(d, resource_tier=resource_tier)
    pools = [(bank, '', None)]
    if _terms_signature(base) != _terms_signature(bank):
        base_keys = term_key_set(base)
        novel_terms = [term for term in bank if term_structural_key(term) not in base_keys]
        novel_keys = term_key_set(novel_terms)
        novel_roots = frozenset((term_structural_key(term) for term in novel_terms if not any((term_structural_key(node) in novel_keys and (not same_term(node, term)) for node in dependency_closure(term)))))
        pools = [(base, '', None), (bank, '', novel_roots)]
    return (bank, pools)

def ordered_ranked_sources(Xtr, d, bank_pools, topks, residual_data=None):
    data = residual_data if residual_data is not None else linear_snapshot_residual(Xtr, d)
    ranked_pools = []
    for (bank, tag_suffix, required_novel_names) in bank_pools:
        rows = prefit_term_rows(bank, data, with_conditioning=True)
        residual_ranked = rank_residual_prefit_rows(rows)
        pareto_ranked = rank_pareto_prefit_rows(rows)
        ranked_pools.append((bank, residual_ranked, tag_suffix, required_novel_names))
        for k in topks:
            kk = min(k, len(bank))
            if kk <= 0:
                continue
            selected = residual_ranked[:kk]
            yield from ((selected, f'resource_residual_top{kk}{tag_suffix}', required_novel_names), (closure_expand(selected, max_items=5), f'resource_residual_top{kk}_closure{tag_suffix}', required_novel_names), (pareto_ranked[:kk], f'resource_term_pareto_top{kk}{tag_suffix}', required_novel_names))
    for (bank, residual_ranked, tag_suffix, required_novel_names) in ranked_pools:
        yield from ((closure_expand([term], max_items=5), f'resource_single_closure{tag_suffix}', required_novel_names) for term in residual_ranked[:min(10, len(bank))])

def _operator_generic_active_atom_groups(candidate_rows, Xva, d, public_structure_cache=None):
    groups = {}
    source_failures = []
    structure_cache = {} if public_structure_cache is None else public_structure_cache
    for (source_index, source) in enumerate(candidate_rows):
        try:
            cache_key = id(source)
            cached = structure_cache.get(cache_key)
            if cached is None or cached[0] is not source:
                cached = (source, _public_flow_structure(source, Xva, int(d)))
                structure_cache[cache_key] = cached
            (terms, coefficients, mask, _) = cached[1]
            coefficients = np.asarray(coefficients, float)
            mask = np.asarray(mask, bool)
        except Exception as exc:
            source_failures.append({'source_index': int(source_index), 'error': repr(exc)})
            continue
        for output in range(int(d)):
            active = []
            for (row_index, term) in enumerate(terms):
                if row_index < mask.shape[0] and output < mask.shape[1] and bool(mask[int(row_index), int(output)]) and (abs(float(coefficients[int(row_index), int(output)])) > 0.0):
                    active.append(term)
            active = dedupe(active)
            local_groups = [(term,) for term in active]
            local_groups.extend(combinations(active, 2))
            for local in local_groups:
                atoms = dedupe([const_one('base')] + list(local))
                signature = tuple(sorted((term_structural_key(term) for term in atoms), key=repr))
                record = groups.setdefault(signature, {'atoms': atoms, 'witness_count': 0, 'outputs': np.zeros(int(d), int)})
                record['witness_count'] += 1
                record['outputs'][int(output)] += 1
    ordered = sorted(groups.values(), key=lambda record: (-int(record['witness_count']), sum((float(operator_complexity(term)) for term in record['atoms'])), tuple((term_structural_key(term) for term in record['atoms']))))
    return (ordered, source_failures)

def _operator_generic_parameterized_sum(atoms, seed_variant):
    atoms = list(atoms)
    if not atoms:
        raise ValueError('empty operator-generic atom span')
    pieces = []
    for (index, atom) in enumerate(atoms):
        if int(seed_variant) == 0:
            scalar = 1.0
        else:
            scalar = (1.0, 0.5, 1.5)[int(index) % 3]
        if atom.op in ('const', 'c'):
            piece = cval(float(scalar))
        else:
            piece = mul(cval(float(scalar)), atom)
        pieces.append(piece)
    root = pieces[0]
    for piece in pieces[1:]:
        root = add(root, piece)
    return root

def _operator_generic_parameterized_binary_roots(atom_groups):
    roots = []
    for record in atom_groups:
        atoms = list(record['atoms'])
        if not atoms:
            continue
        full_mask = (1 << len(atoms)) - 1
        forms = {}
        for mask_value in range(1, full_mask + 1):
            subset = [atom for (index, atom) in enumerate(atoms) if mask_value & 1 << int(index)]
            forms[int(mask_value), 0] = _operator_generic_parameterized_sum(subset, 0)
            forms[int(mask_value), 1] = _operator_generic_parameterized_sum(subset, 1)
        for left_mask in range(1, full_mask + 1):
            for right_mask in range(1, full_mask + 1):
                if int(left_mask) | int(right_mask) != int(full_mask):
                    continue
                left = forms[int(left_mask), 0]
                right = forms[int(right_mask), 1]
                roots.extend((add(left, right), mul(left, right), div(left, right), div(right, left)))
    return unique_generic_topologies(dedupe(roots))

def _operator_generic_crossfit_bic_delta(score, parameter_count, observation_count):
    score = float(score)
    if not np.isfinite(score) or score <= 0.0 or score >= 1.0:
        return float('inf') if score <= 0.0 else -float('inf')
    observations = max(2, int(observation_count))
    return float(observations * math.log(max(1.0 - score, np.finfo(float).tiny)) + int(parameter_count) * math.log(observations))

def _operator_generic_evidence_complexity_pareto(ranked_roots):
    prepared = []
    for row in ranked_roots:
        try:
            root = row[2]
            evidence = float(row[0])
            complexity = float(operator_complexity(root))
            scalar_count = int(len(term_scalar_leaf_values(root)))
        except Exception:
            continue
        if not np.isfinite(evidence) or not np.isfinite(complexity):
            continue
        prepared.append((evidence, complexity, scalar_count, term_structural_key(root), row))
    prepared.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    front = []
    front_metrics = []
    for (evidence, complexity, scalar_count, _, row) in prepared:
        dominated = False
        for previous in front_metrics:
            no_worse = previous[0] <= evidence and previous[1] <= complexity and (previous[2] <= scalar_count)
            strictly_better = previous[0] < evidence or previous[1] < complexity or previous[2] < scalar_count
            if no_worse and strictly_better:
                dominated = True
                break
        if dominated:
            continue
        front.append(row)
        front_metrics.append((evidence, complexity, scalar_count))
    return front

def _operator_generic_exact_observed_alias_representatives(ranked_roots, state_cloud, column_digests=None):
    state_cloud = np.asarray(state_cloud, float)
    if state_cloud.ndim != 2 or state_cloud.shape[0] < 1:
        return []
    if column_digests:
        digest_groups = {}
        unresolved = []
        for row in ranked_roots:
            digest = column_digests.get(term_structural_key(row[2]))
            if digest is None:
                unresolved.append(row)
            else:
                digest_groups.setdefault(digest, []).append(row)
        representatives = []
        for group in digest_groups.values():
            if len(group) == 1:
                representatives.append(group[0])
                continue
            exact = _operator_generic_exact_observed_alias_representatives(group, state_cloud, column_digests=None)
            representatives.extend(exact)
        if unresolved:
            representatives.extend(_operator_generic_exact_observed_alias_representatives(unresolved, state_cloud, column_digests=None))
        representatives.sort(key=lambda row: (float(row[0]), operator_complexity(row[2]), len(term_scalar_leaf_values(row[2])), term_structural_key(row[2])))
        return representatives
    representatives = {}
    for row in ranked_roots:
        try:
            root = row[2]
            column = np.asarray(root.eval(state_cloud), dtype=np.float64)
            column = np.ascontiguousarray(column.reshape(-1))
        except Exception:
            continue
        if column.size != len(state_cloud) or not np.all(np.isfinite(column)):
            continue
        signature = column.tobytes()
        ordering = (float(operator_complexity(root)), int(len(term_scalar_leaf_values(root))), float(row[0]), term_structural_key(root))
        incumbent = representatives.get(signature)
        if incumbent is None or ordering < incumbent[0]:
            representatives[signature] = (ordering, row)
    rows = [item[1] for item in representatives.values()]
    rows.sort(key=lambda row: (float(row[0]), operator_complexity(row[2]), len(term_scalar_leaf_values(row[2])), term_structural_key(row[2])))
    return rows

def _operator_generic_observed_domain_minimum_description_root(root, state_cloud, allow_fitted_scalar_leaves=False, memo=None):
    state_cloud = np.asarray(state_cloud, float)
    memo = {} if memo is None else memo

    def rebuild(node):
        identity = id(node)
        if identity in memo:
            return memo[identity]
        if node.op in ('const', 'c', 'x'):
            memo[identity] = node
            return node
        children = tuple((rebuild(child) if isinstance(child, Term) else child for child in node.children))
        if node.op == 'add':
            value = add(children[0], children[1], node.role)
        elif node.op == 'mul':
            value = mul(children[0], children[1], node.role)
        elif node.op == 'div':
            value = div(children[0], children[1], node.role)
        elif len(children) == 1 and isinstance(children[0], Term):
            value = unary(node.op, children[0], node.role)
        else:
            raise ValueError(f'unsupported DAG node {node.op!r}')
        if value.op == 'abs' and isinstance(value.children[0], Term) and (bool(allow_fitted_scalar_leaves) or not term_scalar_leaf_values(value.children[0])):
            try:
                child_values = np.asarray(value.children[0].eval(state_cloud), float).reshape(-1)
                if child_values.size == len(state_cloud) and np.all(np.isfinite(child_values)) and np.all(child_values >= 0.0):
                    value = value.children[0]
            except Exception:
                pass
        memo[identity] = value
        return value
    return rebuild(root)

def _operator_generic_function_rank_front(ranked_roots, state_cloud):
    state_cloud = np.asarray(state_cloud, float)
    if state_cloud.ndim != 2 or state_cloud.shape[0] < 2:
        return []
    base = np.column_stack((np.ones(len(state_cloud)), state_cloud))
    try:
        (q, _) = np.linalg.qr(base, mode='reduced')
    except Exception:
        q = np.zeros((len(state_cloud), 0), float)
    retained = []
    reference_norm = None
    tolerance = float(np.finfo(float).eps * max(state_cloud.shape))
    for row in ranked_roots:
        if q.shape[1] >= len(state_cloud):
            break
        root = row[2]
        try:
            column = np.asarray(root.eval(state_cloud), float).reshape(-1)
        except Exception:
            continue
        if column.size != len(state_cloud) or not np.all(np.isfinite(column)):
            continue
        residual = column.copy()
        if q.shape[1]:
            residual -= q @ (q.T @ residual)
            residual -= q @ (q.T @ residual)
        norm = float(np.linalg.norm(residual))
        raw_norm = float(np.linalg.norm(column))
        if reference_norm is None and np.isfinite(raw_norm) and (raw_norm > 0.0):
            reference_norm = raw_norm
        scale = max(np.finfo(float).tiny, raw_norm, 1.0 if reference_norm is None else float(reference_norm))
        if not np.isfinite(norm) or norm <= tolerance * scale:
            continue
        q = np.column_stack((q, residual / norm))
        retained.append(row)
    return retained

def _operator_generic_parameterized_binary_stage(candidate_rows, Xtr, Xva, dt, d):
    (groups, failures) = _operator_generic_active_atom_groups(candidate_rows, Xva, int(d))
    raw_roots = _operator_generic_parameterized_binary_roots(groups)
    observed = np.concatenate((Xtr, Xva), axis=0)
    observed_cloud = np.asarray(observed, float).reshape(-1, int(d))
    roots = dedupe([_operator_generic_observed_domain_minimum_description_root(root, observed_cloud) for root in raw_roots])
    context = generic_crossfit_context(Xtr)
    coarse_scores, coarse_column_digests = generic_crossfit_scores(roots, context, return_column_digests=True)
    (state_cloud, _) = flatten_pairs(Xtr)
    observation_count = max(2, int(state_cloud.shape[0] * int(d)))
    evidence_roots = []
    for root in roots:
        key = term_structural_key(root)
        score = coarse_scores.get(key)
        if score is None:
            continue
        parameter_count = int(len(term_scalar_leaf_values(root)))
        delta = _operator_generic_crossfit_bic_delta(score, parameter_count, observation_count)
        if np.isfinite(delta) and delta < 0.0:
            evidence_roots.append((float(delta), float(score), root))
    evidence_roots.sort(key=lambda row: (row[0], operator_complexity(row[2]), term_structural_key(row[2])))
    evidence_alias_representatives = _operator_generic_exact_observed_alias_representatives(evidence_roots, state_cloud, column_digests=coarse_column_digests)
    evidence_pareto = _operator_generic_evidence_complexity_pareto(evidence_alias_representatives)
    rank_roots = _operator_generic_function_rank_front(evidence_pareto, state_cloud)
    calibrated = []
    calibration_results, _, _ = _deterministic_parameterized_calibration_map([root for (_, _, root) in rank_roots], state_cloud, context, maxiter=24)
    for trial, score in calibration_results:
        parameter_count = int(len(term_scalar_leaf_values(trial)))
        delta = _operator_generic_crossfit_bic_delta(score, parameter_count, observation_count)
        if np.isfinite(delta) and delta < 0.0:
            calibrated.append((float(delta), float(score), trial))
    calibrated.sort(key=lambda row: (row[0], operator_complexity(row[2]), term_structural_key(row[2])))
    calibrated_roots = dedupe([row[2] for row in calibrated])
    projected = []
    projection_failures = []
    projection_results = _compute_calls('calibrated_binary_projection', [
        ('_compute_parameterized_projection', (root, Xtr, Xva, dt, d, observed), {}, False, False)
        for root in calibrated_roots])
    for root, (row, failure) in zip(calibrated_roots, projection_results):
        if row is not None:
            row['terms'] = canonical_candidate_terms([root], int(d))
            projected.append(row)
        if failure is not None:
            projection_failures.append(failure)
    return (projected, {'child_atoms': 'arbitrary_public_generator_co_witnessed_dag_terms', 'binary_operators': ('add', 'mul', 'div_left_right', 'div_right_left'), 'atom_group_count': int(len(groups)), 'atom_group_source_failure_count': int(len(failures)), 'pre_domain_minimum_description_topology_count': int(len(raw_roots)), 'raw_topology_count': int(len(roots)), 'observed_domain_minimum_description_policy': 'exact_real_abs_identity_for_scalar_free_nonnegative_subexpressions_on_all_observed_states', 'coarse_scored_count': int(len(coarse_scores)), 'coarse_bic_evidence_count': int(len(evidence_roots)), 'coarse_exact_observed_alias_representative_count': int(len(evidence_alias_representatives)), 'coarse_exact_observed_alias_policy': 'byte_exact_full_state_cloud_function_values_then_minimum_public_dag_complexity_scalar_dimension_and_heldout_evidence', 'coarse_global_pareto_count': int(len(evidence_pareto)), 'coarse_global_pareto_policy': 'nondominated_crossfit_bic_public_dag_complexity_and_scalar_leaf_dimension_without_grammar_family_cells_or_quota', 'coarse_function_rank_count': int(len(rank_roots)), 'calibrated_bic_evidence_count': int(len(calibrated_roots)), 'koopman_projected_candidate_count': int(len(projected)), 'projection_failure_count': int(len(projection_failures))})

def _koopman_fit_core(X, dt, seed=11, val_split=0.25, common_dag_resource_tier=None, flow_source=None):
    reset_search_caches()
    X = np.asarray(X, float)
    clip_abs = 900000.0
    valid_mask = np.all(np.isfinite(X), axis=(1, 2)) & (np.max(np.abs(X), axis=(1, 2)) < clip_abs)
    if int(np.sum(valid_mask)) >= 4:
        X = X[valid_mask]
    d = int(X.shape[-1])
    rng = np.random.default_rng(int(seed))
    indices = np.arange(X.shape[0])
    rng.shuffle(indices)
    validation_count = max(1, int(round(val_split * X.shape[0])))
    if validation_count >= X.shape[0]:
        validation_count = max(1, X.shape[0] - 1)
    Xva = X[indices[:validation_count]]
    Xtr = X[indices[validation_count:]]
    if Xtr.shape[0] < 1:
        Xtr = Xva
    resource_tier = max(1, int(3 if common_dag_resource_tier is None else common_dag_resource_tier))
    ordinary_product_catalog_requirement = int(d + d * (d + 1) // 2)
    resource_catalog_can_cover_ordinary_products = bool(ordinary_product_catalog_requirement <= int(COMMON_PRODUCT_DAG_RESOURCE_CAP))
    if resource_catalog_can_cover_ordinary_products:
        (_, bank_pools) = build_resource_bank_pools(d, resource_tier)
        resource_atoms = common_product_dag_resources(d, resource_tier)
        low_order_atoms = common_product_dag_resources(d, min(2, resource_tier))
        residual_data = linear_snapshot_residual(Xtr, d)
        source_descriptors = build_common_dag_seed_source_descriptors(Xtr, d, resource_atoms, low_order_atoms)
        source_descriptors.extend(ordered_ranked_sources(Xtr, d, bank_pools, (4, 8, 12, 18), residual_data))
    else:
        resource_atoms = common_product_dag_resources(d, resource_tier)
        low_order_atoms = common_product_dag_resources(d, min(2, resource_tier))
        source_descriptors = build_common_dag_seed_source_descriptors(Xtr, d, resource_atoms, low_order_atoms)
        resource_repair_context = _FLOW_EVIDENCE_CONTEXT.get()
        resource_repair_resolved = bool(resource_repair_context is not None and resource_repair_context.get('repair_all_outputs_resolved', False))
        if not resource_repair_resolved:
            (_, bank_pools) = build_resource_bank_pools(d, resource_tier)
            residual_data = linear_snapshot_residual(Xtr, d)
            source_descriptors.extend(ordered_ranked_sources(Xtr, d, bank_pools, (4, 8, 12, 18), residual_data))
    resource_repair_context = _FLOW_EVIDENCE_CONTEXT.get()
    null_candidate = null_snapshot_candidate(Xva, dt, d)
    candidates = [null_candidate]
    candidates.extend(project_candidate_sources(source_descriptors, Xtr, Xva, dt, d))
    resource_repair_snapshot_resolved = bool(resource_repair_context is not None and resource_repair_context.get('repair_candidate_snapshot_resolved', False))
    if SCALE_CORRECT_NUMERIC_BASIS and (not resource_repair_snapshot_resolved):
        candidates.extend(collect_candidate_variants(candidates, Xtr, Xva, dt, d, sparse_only=True))
    selection_pool = list(candidates)
    final = choose_final(selection_pool, Xva, dt, d)
    initial_koopman_final = dict(final)
    initial_closure_certified = candidate_closure_certified(final, Xva, dt, d)
    initial_foundational_resolution = bool(_generic_foundational_dag_resolution(final, int(d), Xva))
    initial_direct_precheck_mse = float('inf')
    initial_direct_precheck_horizon = 0
    initial_direct_precheck_tolerance = float(math.sqrt(max(float(EPS), float(_candidate_flow_numerical_evidence_mse_floor(0.02)))))
    if not initial_closure_certified and initial_foundational_resolution:
        try:
            initial_trajectories = _flow_source_trajectories(flow_source, int(d))
            initial_item = _public_item(_ENGINE, final, Xva, int(d))
            initial_states = np.concatenate(initial_trajectories, axis=0)
            initial_scale = np.std(initial_states, axis=0)
            initial_scale = np.where(np.isfinite(initial_scale) & (initial_scale > 1e-12), initial_scale, 1.0)
            initial_internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
            initial_direct_precheck_horizon = max(2, min(8, int(32 // initial_internal_steps)))
            initial_direct_precheck_mse = _direct_fixed_flow_mse(_ENGINE, initial_item[2]['terms'], initial_item[3]['coefficients'], initial_trajectories, float(dt), int(d), int(initial_direct_precheck_horizon), initial_scale)
        except Exception:
            pass
    initial_same_support_diagnostics = {'triggered': False, 'accepted': False, 'skipped_reason': 'initial_support_not_foundational_or_already_closed'}
    initial_search_resolution_certified = bool(initial_closure_certified)
    if not initial_search_resolution_certified and initial_foundational_resolution and np.isfinite(initial_direct_precheck_mse) and (float(initial_direct_precheck_mse) <= float(initial_direct_precheck_tolerance)):
        (refined_initial, initial_same_support_diagnostics) = _numerically_closed_same_support_refit(_ENGINE, final, flow_source, Xva, float(dt), int(d))
        if bool(initial_same_support_diagnostics.get('accepted', False)):
            final = dict(refined_initial)
            selection_pool.append(final)
            initial_search_resolution_certified = True
    repair_signature = resource_repair_context.get('repair_term_signature') if resource_repair_context is not None else None
    repair_support_matches = bool(repair_signature is not None and _terms_signature(final.get('terms', ())) == repair_signature)
    if not initial_search_resolution_certified and resource_repair_snapshot_resolved and repair_support_matches:
        initial_search_resolution_certified = True
        initial_same_support_diagnostics = {'triggered': False, 'accepted': True}
    if initial_search_resolution_certified:
        parameterized_binary_candidates = []
    else:
        (parameterized_binary_candidates, _) = _operator_generic_parameterized_binary_stage(list(candidates), Xtr, Xva, float(dt), int(d))
        selection_pool.extend(parameterized_binary_candidates)
        final = choose_final(selection_pool, Xva, dt, d)
    observed_states = np.concatenate([Xtr, Xva], axis=0)
    composition_needed = bool(not initial_search_resolution_certified and (not candidate_closure_certified(final, Xva, dt, d)))
    if composition_needed:
        (_, roots, joint_sets) = generic_compositional_data_frontier(Xtr, d, residual_data=residual_data, rounds=4, beam=GENERIC_COMPOSITION_BEAM, parent_cap=GENERIC_COMPOSITION_PARENT_CAP, max_support=min(3, d), return_terminal=True)
        sources = [([root], 'operator_generic_compositional_root', {term_structural_key(root)}) for root in roots]
        sources.extend(((list(group), 'operator_generic_compositional_joint', term_key_set(group)) for group in joint_sets if group))
        projected = list(project_candidate_sources(sources, Xtr, Xva, dt, d))
        projected = [row for row in projected if not candidate_has_observed_domain_pole(row, observed_states)]
        if projected:
            selection_pool.extend(projected)
            final = choose_final(selection_pool, Xva, dt, d)
    depth_two_needed = bool(not initial_search_resolution_certified and (not candidate_closure_certified(final, Xva, dt, d)))
    if depth_two_needed:
        (roots, groups) = generic_depth_two_joint_sources(Xtr, d, residual_data=residual_data)
        sources = [([root], 'operator_generic_depth_two_root', {term_structural_key(root)}) for root in roots]
        sources.extend(((list(group), 'operator_generic_depth_two_joint', term_key_set(group)) for group in groups if group))
        projected = list(project_candidate_sources(sources, Xtr, Xva, dt, d))
        projected = [row for row in projected if not candidate_has_observed_domain_pole(row, observed_states)]
        if projected:
            selection_pool.extend(projected)
            final = choose_final(selection_pool, Xva, dt, d)
    affine_argument_needed = False
    affine_argument_candidates = []
    pre_affine_stage_final = final
    try:
        pre_affine_numerical_closure = bool(_BASE_CANDIDATE_CLOSURE_CERTIFIED(final, Xva, float(dt), int(d)))
    except Exception:
        pre_affine_numerical_closure = False
    pre_affine_absolute_multievidence_resolution = False
    pre_affine_rotating_weak_resolution = False
    if composition_needed and (not pre_affine_numerical_closure):
        try:
            pre_affine_scores = _ENGINE._dual_label_free_scores(_ENGINE, final, flow_source, Xva, float(dt), int(d))
            pre_affine_absolute_multievidence_resolution = bool(_dual_absolute_multievidence_resolution(_ENGINE, pre_affine_scores))
            pre_affine_weak_fold_mse = [float(value) for value in pre_affine_scores.get('weak_fold_mse', ()) if np.isfinite(float(value)) and float(value) >= 0.0]
            pre_affine_weak_tolerance = float(max(_ENGINE._candidate_flow_numerical_evidence_mse_floor(0.02), float(_ENGINE.EPS)))
            pre_affine_rotating_weak_resolution = bool(int(pre_affine_scores.get('parameter_count', 0)) > 0 and pre_affine_weak_fold_mse and all((value <= pre_affine_weak_tolerance for value in pre_affine_weak_fold_mse)))
        except Exception:
            pass
    pre_affine_direct_affine_unary_anchor_current = bool(_generic_has_direct_affine_unary_anchor(final))
    pre_affine_direct_affine_unary_anchor_initial = bool(_generic_has_direct_affine_unary_anchor(initial_koopman_final))
    pre_affine_direct_affine_unary_anchor = bool(pre_affine_direct_affine_unary_anchor_current or pre_affine_direct_affine_unary_anchor_initial)
    affine_argument_needed = bool(composition_needed and (not pre_affine_numerical_closure) and (not pre_affine_absolute_multievidence_resolution) and (not pre_affine_rotating_weak_resolution) and pre_affine_direct_affine_unary_anchor)
    if affine_argument_needed:
        (affine_argument_candidates, _) = _generic_uniform_binary_dag_scalar_profile_candidates(final, list(selection_pool), flow_source, Xva, float(dt), int(d), root_budget=8000, weak_profile_beam=32, profile_iterations=20, enable_co_witnessed_affine_reflection=False, affine_unary_first_round=True)
        if affine_argument_candidates:
            selection_pool.extend(affine_argument_candidates)
            final = choose_final(selection_pool, Xva, float(dt), int(d))
    affine_stage_final = final

    def post_affine_multievidence(candidate):
        try:
            post_affine_scores = _ENGINE._dual_label_free_scores(_ENGINE, candidate, flow_source, Xva, float(dt), int(d))
            return bool(_dual_absolute_multievidence_resolution(_ENGINE, post_affine_scores))
        except Exception:
            return False
    post_affine_absolute_multievidence_resolution = False
    if affine_argument_candidates:
        post_affine_absolute_multievidence_resolution = post_affine_multievidence(final)
    reflection_round_needed = bool(affine_argument_needed and (not post_affine_absolute_multievidence_resolution))
    reflection_round_candidates = []
    if reflection_round_needed:
        (reflection_round_candidates, _) = _generic_uniform_binary_dag_scalar_profile_candidates(final, list(selection_pool), flow_source, Xva, float(dt), int(d), root_budget=8000, weak_profile_beam=32, profile_iterations=20, enable_co_witnessed_affine_reflection=True, affine_unary_first_round=True)
        if reflection_round_candidates:
            affine_argument_candidates.extend(reflection_round_candidates)
            selection_pool.extend(reflection_round_candidates)
            final = choose_final(selection_pool, Xva, float(dt), int(d))
            affine_stage_final = final
            post_affine_absolute_multievidence_resolution = post_affine_multievidence(final)
    terminal_needed = bool(not initial_search_resolution_certified and (not candidate_closure_certified(final, Xva, dt, d)) and (not post_affine_absolute_multievidence_resolution))
    if terminal_needed:
        (roots, groups, _) = generic_streamed_depth_two_terminal_roots(Xtr, d, residual_data=residual_data)
        context_atoms = dedupe(low_order_atoms)
        if len(context_atoms) > GENERIC_DEPTH2_BASE_CAP:
            context_atoms = budget_snapshot_support_frontier(Xtr, d, context_atoms, GENERIC_DEPTH2_BASE_CAP, top_per_output=1)
        root_sources = [(dedupe(context_atoms + [root]), 'operator_generic_terminal_root', {term_structural_key(root)}) for root in roots]
        group_sources = [(dedupe(context_atoms + list(group)), 'operator_generic_terminal_joint', term_key_set(group)) for group in groups if group]
        root_candidates = list(project_candidate_sources(root_sources, Xtr, Xva, dt, d))
        group_candidates = list(project_candidate_sources(group_sources, Xtr, Xva, dt, d))
        root_candidates = [row for row in root_candidates if not candidate_has_observed_domain_pole(row, observed_states)]
        group_candidates = [row for row in group_candidates if not candidate_has_observed_domain_pole(row, observed_states)]
        refined = []
        refined_sources = [([root], 'operator_generic_terminal_scalar_seed', {term_structural_key(root)}) for (_, root) in refined]
        refined_candidates = list(project_candidate_sources(refined_sources, Xtr, Xva, dt, d))
        refined_candidates = [row for row in refined_candidates if not candidate_has_observed_domain_pole(row, observed_states)]
        projected = root_candidates + group_candidates + refined_candidates
        if projected:
            selection_pool.extend(projected)
            final = choose_final(selection_pool, Xva, dt, d)
    final = choose_public_stage_final([pre_affine_stage_final, affine_stage_final, final], Xtr, Xva, float(dt), int(d))
    if initial_search_resolution_certified:
        pass
    else:
        (final, _) = winner_anchored_evidence_challenge(final, list(selection_pool) + [final], Xva, dt, d, retain_multiple_knees=True)
    pre_flow_closure_certified = bool(initial_search_resolution_certified or candidate_closure_certified(final, Xva, float(dt), int(d)))
    if pre_flow_closure_certified:
        pass
    else:
        (final, _) = koopman_candidate_flow_challenge_operator_generic(final, list(selection_pool) + [final], flow_source, Xva, float(dt), int(d))
    return build_fit_result(final, Xtr, Xva, dt, d)
fit_koopman_dag = _koopman_fit_core

def split_scalar_factor(t: Term):
    if t.op == 'c':
        return (float(t.children[0]), const_one())
    if t.op == 'mul':
        (a, b) = t.children
        (sca, corea) = split_scalar_factor(a) if isinstance(a, Term) else (1.0, a)
        (scb, coreb) = split_scalar_factor(b) if isinstance(b, Term) else (1.0, b)
        if isinstance(corea, Term) and corea.op == 'const':
            return (float(sca) * float(scb), coreb)
        if isinstance(coreb, Term) and coreb.op == 'const':
            return (float(sca) * float(scb), corea)
        if isinstance(corea, Term) and isinstance(coreb, Term):
            return (float(sca) * float(scb), mul(corea, coreb))
        return (float(sca) * float(scb), t)
    if t.op == 'div':
        (a, b) = t.children
        (sca, corea) = split_scalar_factor(a) if isinstance(a, Term) else (1.0, a)
        (scb, coreb) = split_scalar_factor(b) if isinstance(b, Term) else (1.0, b)
        if abs(float(scb)) > 1e-12 and isinstance(corea, Term) and isinstance(coreb, Term):
            return (float(sca) / float(scb), div(corea, coreb))
    if t.op == 'abs':
        (sc, core) = split_scalar_factor(t.children[0])
        if abs(float(sc) - 1.0) > 1e-12 and isinstance(core, Term):
            return (abs(float(sc)), Term(f'abs({core.name})', 'abs', (core,), core.complexity + 1, core.support, t.role))
    return (1.0, t)

def display_linear_atoms(t: Term):
    (sc, core) = split_scalar_factor(t)
    if core.op == 'add':
        rows = []
        for child in core.children:
            for (csc, ct) in display_linear_atoms(child):
                rows.append((sc * csc, ct))
        return rows
    return [(sc, core)]

def _fmt(v, nd=8):
    v = float(v)
    v = 0.0 if abs(v) < 5e-13 else v
    return f'{v:.{nd}g}'

def term_name(t, d):
    if t.op == 'const':
        return '1'
    if t.op == 'c':
        return _fmt(float(t.children[0]))
    if t.op == 'x':
        idx = int(t.children[0])
        return 't' if idx == int(d) else f'x{idx + 1}'
    if t.op in ('sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs'):
        return f'{t.op}({term_name(t.children[0], d)})'
    if t.op == 'mul':
        (a, b) = t.children
        return f'{term_name(a, d)}*{term_name(b, d)}'
    if t.op == 'add':
        return f'({term_name(t.children[0], d)} + {term_name(t.children[1], d)})'.replace('+ -', '- ')
    if t.op == 'div':
        return f'{term_name(t.children[0], d)}/({term_name(t.children[1], d)})'
    return t.name

def _display_expr_complexity(expr) -> int:
    try:
        import sympy as sp
        return int(sum((1 for _ in sp.preorder_traversal(expr))))
    except Exception:
        return 10 ** 9

def _display_prune_small_additive_terms(expr, tolerance: float):
    try:
        import sympy as sp
        kept = []
        for term in sp.Add.make_args(sp.expand(expr)):
            (coefficient, _) = term.as_coeff_Mul()
            if coefficient.is_number and abs(float(coefficient)) < float(tolerance):
                continue
            kept.append(term)
        return sp.Add(*kept) if kept else sp.Integer(0)
    except Exception:
        return expr

@_compute_memoize_shared_display
def _shared_display_equation_lines(rhs_list: Sequence[str], d: int) -> List[str]:
    try:
        import sympy as sp
        symbols = {f'x{i + 1}': sp.Symbol(f'x{i + 1}') for i in range(int(d))}
        symbols['t'] = sp.Symbol('t')
        local = dict(symbols)
        local.update({'sin': sp.sin, 'cos': sp.cos, 'tanh': sp.tanh, 'exp': sp.exp, 'abs': sp.Abs, 'Abs': sp.Abs, 'logabs': sp.Function('logabs'), 'sqrtabs': sp.Function('sqrtabs')})
        exprs = [sp.sympify(str(rhs).replace('^', '**'), locals=local) for rhs in rhs_list]
        base_complexity = sum((_display_expr_complexity(e) for e in exprs))
        (repls, reduced) = sp.cse(exprs, symbols=sp.numbered_symbols('s'))
        if not repls:
            return [f'dx{j + 1}/dt = {rhs_list[j]}' for j in range(len(rhs_list))]
        cse_complexity = sum((_display_expr_complexity(e) for (_, e) in repls))
        cse_complexity += sum((_display_expr_complexity(e) for e in reduced))
        if cse_complexity >= base_complexity:
            return [f'dx{j + 1}/dt = {rhs_list[j]}' for j in range(len(rhs_list))]
        lines = [f"{name} = {str(expr).replace('**', '^')}" for (name, expr) in repls]
        lines.extend((f"dx{j + 1}/dt = {str(expr).replace('**', '^')}" for (j, expr) in enumerate(reduced)))
        return lines
    except Exception:
        return [f'dx{j + 1}/dt = {rhs_list[j]}' for j in range(len(rhs_list))]

def equation_lines(d, terms, C, tol=0.003):
    rhs_list = []
    for j in range(d):
        accum = {}
        cores = {}
        order = []
        for (i, t) in enumerate(terms):
            if i < C.shape[0] and abs(float(C[i, j])) >= tol:
                for (sc, core) in display_linear_atoms(t):
                    key = term_structural_key(core)
                    if key not in accum:
                        accum[key] = 0.0
                        cores[key] = core
                        order.append((operator_complexity(core), repr(key), key))
                    accum[key] += float(C[i, j]) * sc
        parts = []
        for (_, _, key) in sorted(order):
            cf = accum.get(key, 0.0)
            if abs(cf) >= tol:
                display = term_name(cores[key], d)
                parts.append(f'{_fmt(cf)}' if display == '1' else f'{_fmt(cf)}*{display}')
        rhs = ' + '.join(parts).replace('+ -', '- ') if parts else '0'
        rhs = _canonical_display_rhs(rhs, d)
        rhs_list.append(rhs)
    return _shared_display_equation_lines(rhs_list, d)

@dataclass
class DynamicsDiscoveryResult:
    equations: List[str]
    time_step: float
    active_terms: List[str]
    coefficient_matrix: np.ndarray
    terms: List[Any]
    hyperparameters: Dict[str, Any]

def _public_sliding_windows(values, max_windows=16, window_length=48):
    x = np.asarray(values, float)
    if x.ndim != 2:
        raise ValueError('single trajectory must have shape (n_steps, n_state)')
    n_time = x.shape[0]
    if n_time < 6:
        raise ValueError('at least six time samples are required')
    if window_length is None:
        length = min(64, max(6, n_time // 3))
    else:
        length = int(window_length)
    length = min(max(3, length), n_time // 2)
    count = min(max(2, int(max_windows)), n_time // length)
    starts = np.linspace(0, n_time - length, count, dtype=int)
    return np.stack([x[start:start + length] for start in starts], axis=0)

def _as_public_trajectory_array(trajectories, max_windows=16, window_length=48):
    values = np.asarray(trajectories, float)
    if values.ndim == 2:
        values = _public_sliding_windows(values, max_windows=max_windows, window_length=window_length)
    elif values.ndim == 3 and values.shape[0] == 1:
        values = _public_sliding_windows(values[0], max_windows=max_windows, window_length=window_length)
    if values.ndim != 3:
        raise ValueError('trajectories must have shape (n_trajectories, n_steps, n_state)')
    if values.shape[0] < 2 or values.shape[1] < 3 or values.shape[2] < 1:
        raise ValueError('trajectory array is too small for train/validation Koopman search')
    if not np.all(np.isfinite(values)):
        raise ValueError('trajectories contain non-finite values')
    return values

def _public_eval_term(term, states):
    if hasattr(term, 'eval'):
        values = term.eval(states)
    elif hasattr(term, 'evaluate'):
        values = term.evaluate(states)
    else:
        raise TypeError(f'term does not provide eval/evaluate: {term!r}')
    values = np.asarray(values, float).reshape(-1)
    values[~np.isfinite(values)] = 0.0
    return values

def _discovery_core(trajectories, time_step, *, random_seed=11, validation_fraction=0.25, **resource_options):
    dt = float(time_step)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError('time_step must be a positive finite number')
    max_windows = int(resource_options.pop('max_windows', 16))
    raw_window_length = resource_options.pop('window_length', 48)
    window_length = None if raw_window_length is None else int(raw_window_length)
    raw_common_dag_resource_tier = resource_options.pop('common_dag_resource_tier', None)
    common_dag_resource_tier = None if raw_common_dag_resource_tier is None else int(raw_common_dag_resource_tier)
    raw_max_active_per_dim = resource_options.pop('max_active_per_dim', None)
    max_active_per_dim = None if raw_max_active_per_dim is None else max(1, int(raw_max_active_per_dim))
    raw_mdl_complexity_weight = resource_options.pop('mdl_complexity_weight', None)
    mdl_complexity_weight = None if raw_mdl_complexity_weight is None else float(raw_mdl_complexity_weight)
    raw_min_heldout_improvement_fraction = resource_options.pop('min_heldout_improvement_fraction', None)
    min_heldout_improvement_fraction = None if raw_min_heldout_improvement_fraction is None else float(raw_min_heldout_improvement_fraction)
    raw_export_coef_rel_floor = resource_options.pop('export_coef_rel_floor', None)
    export_coef_rel_floor = None if raw_export_coef_rel_floor is None else float(raw_export_coef_rel_floor)
    raw_structure_switch_delta_bic = resource_options.pop('structure_switch_delta_bic', None)
    structure_switch_delta_bic = None if raw_structure_switch_delta_bic is None else float(raw_structure_switch_delta_bic)
    raw_parallel_workers = resource_options.pop('parallel_workers', None)
    parallel_workers = None if raw_parallel_workers is None else int(raw_parallel_workers)
    if not 0.0 < float(validation_fraction) < 1.0:
        raise ValueError('validation_fraction must be between 0 and 1')
    if mdl_complexity_weight is not None and (not np.isfinite(mdl_complexity_weight) or mdl_complexity_weight < 0.0):
        raise ValueError('mdl_complexity_weight must be a nonnegative finite number')
    if min_heldout_improvement_fraction is not None and (not np.isfinite(min_heldout_improvement_fraction) or not 0.0 <= min_heldout_improvement_fraction <= 1.0):
        raise ValueError('min_heldout_improvement_fraction must be between 0 and 1')
    if export_coef_rel_floor is not None and (not np.isfinite(export_coef_rel_floor) or not 0.0 <= export_coef_rel_floor < 1.0):
        raise ValueError('export_coef_rel_floor must be in [0, 1)')
    if structure_switch_delta_bic is not None and (not np.isfinite(structure_switch_delta_bic) or structure_switch_delta_bic < 0.0):
        raise ValueError('structure_switch_delta_bic must be a nonnegative finite number')
    if parallel_workers is not None and parallel_workers < 1:
        raise ValueError('parallel_workers must be at least 1')
    forbidden_scale_options = ('scale_relative_dynamic_loss', 'scale_correct_numeric_basis', 'state_coordinate_scaling')
    supplied_scale_options = [name for name in forbidden_scale_options if name in resource_options]
    if supplied_scale_options:
        raise TypeError('coordinate scaling is an invariant part of the universal pipeline; remove non-configurable options: ' + ', '.join(supplied_scale_options))
    raw_values = np.asarray(trajectories, float)
    flow_source = raw_values[None, :, :] if raw_values.ndim == 2 else raw_values
    x = _as_public_trajectory_array(trajectories, max_windows=max_windows, window_length=window_length)
    effective_hyperparameters = {
        'random_seed': int(random_seed),
        'validation_fraction': float(validation_fraction),
        'common_dag_resource_tier': int(3 if common_dag_resource_tier is None else common_dag_resource_tier),
        'max_active_per_dim': int(MAX_ACTIVE_PER_DIM if max_active_per_dim is None else max_active_per_dim),
        'mdl_complexity_weight': float(MDL_COMPLEXITY_WEIGHT if mdl_complexity_weight is None else mdl_complexity_weight),
        'min_heldout_improvement_fraction': float(MIN_HELDOUT_IMPROVEMENT_FRACTION if min_heldout_improvement_fraction is None else min_heldout_improvement_fraction),
        'export_coef_rel_floor': float(EXPORT_COEF_REL_FLOOR if export_coef_rel_floor is None else export_coef_rel_floor),
        'structure_switch_delta_bic': float(MIN_STRUCTURE_SWITCH_DELTA_BIC if structure_switch_delta_bic is None else structure_switch_delta_bic),
        'parallel_workers': int(_KOOPMAN_PARALLEL_MAX_WORKERS if parallel_workers is None else parallel_workers),
    }
    tunable_globals = {
        'MAX_ACTIVE_PER_DIM': max_active_per_dim,
        'MDL_COMPLEXITY_WEIGHT': mdl_complexity_weight,
        'MIN_HELDOUT_IMPROVEMENT_FRACTION': min_heldout_improvement_fraction,
        'EXPORT_COEF_REL_FLOOR': export_coef_rel_floor,
        'MIN_STRUCTURE_SWITCH_DELTA_BIC': structure_switch_delta_bic,
        '_KOOPMAN_PARALLEL_MAX_WORKERS': parallel_workers,
    }
    previous_values = {name: globals().get(name) for name in tunable_globals}
    try:
        for name, value in tunable_globals.items():
            if value is not None and previous_values[name] is not None:
                globals()[name] = value
        fit = fit_koopman_dag(x, dt, seed=int(random_seed), val_split=float(validation_fraction), common_dag_resource_tier=common_dag_resource_tier, flow_source=flow_source)
    finally:
        for name, value in previous_values.items():
            if value is not None:
                globals()[name] = value
    terms = list(fit.get('terms', []))
    coefficients = np.asarray(fit.get('C', np.zeros((len(terms), x.shape[-1]))), float)
    equations = list(fit.get('equations', []))
    active_terms = [getattr(term, 'name', str(term)) for (i, term) in enumerate(terms) if i < coefficients.shape[0] and np.max(np.abs(coefficients[i])) > 0.0]
    return DynamicsDiscoveryResult(equations=equations, time_step=dt, active_terms=active_terms, coefficient_matrix=coefficients, terms=terms, hyperparameters=effective_hyperparameters)
discover_symbolic_dynamics = _discovery_core

def discover_dynamics(trajectories, dt, **kwargs):
    return discover_symbolic_dynamics(trajectories, dt, **kwargs)

def _public_rhs_from_result(result, flat_states):
    flat = np.asarray(flat_states, float)
    out_dim = int(np.asarray(result.coefficient_matrix).shape[1])
    if terms_require_time(result.terms, out_dim):
        raise ValueError('explicit time terms are not part of the autonomous mainline')
    features = np.column_stack([_public_eval_term(term, flat) for term in result.terms]) if result.terms else np.empty((flat.shape[0], 0), float)
    rhs = features @ np.asarray(result.coefficient_matrix, float)
    rhs = np.asarray(rhs, float)
    rhs[~np.isfinite(rhs)] = 0.0
    return rhs

def predict_derivatives(result, states):
    values = np.asarray(states, float)
    if values.ndim < 1:
        raise ValueError('states must have at least one dimension')
    leading = values.shape[:-1]
    flat = values.reshape(-1, values.shape[-1])
    rhs = _public_rhs_from_result(result, flat)
    return rhs.reshape(leading + (rhs.shape[-1],))
import time

def _shared_backward_weak_bank(engine, rows, folds, dt, dimension, maximum_lag):
    term_catalog = {}
    for row in rows:
        for term in row['terms']:
            key = engine.term_structural_key(term)
            if key not in term_catalog:
                term_catalog[key] = term
    union_terms = list(term_catalog.values())
    union_index = {engine.term_structural_key(term): int(index) for (index, term) in enumerate(union_terms)}
    if not union_terms:
        raise ValueError('empty backward weak-integral term bank')
    evidence_bank = {}

    def evidence_item(trajectory):
        cache_key = id(trajectory)
        cached = evidence_bank.get(cache_key)
        if cached is not None and cached['trajectory'] is trajectory:
            return cached
        (design, targets, states, used_lags) = engine._operator_generic_weak_design(union_terms, [trajectory], float(dt), int(dimension), int(maximum_lag))
        item = {'trajectory': trajectory, 'design': design, 'targets': targets, 'states': states, 'used_lags': used_lags}
        evidence_bank[cache_key] = item
        return item

    fold_banks = []
    for (fitting, scoring) in folds:
        fitting_items = [evidence_item(trajectory) for trajectory in fitting]
        scoring_items = [evidence_item(trajectory) for trajectory in scoring]
        if not fitting_items or not scoring_items:
            raise ValueError('insufficient shared backward weak folds')
        scoring_states = np.concatenate([item['states'] for item in scoring_items], axis=0)
        state_scale = np.std(scoring_states, axis=0)
        state_scale = np.where(np.isfinite(state_scale) & (state_scale > 1e-12), state_scale, 1.0)
        fold_banks.append({'fitting_design': np.concatenate([item['design'] for item in fitting_items], axis=0), 'fitting_targets': np.concatenate([item['targets'] for item in fitting_items], axis=0), 'scoring_design': np.concatenate([item['design'] for item in scoring_items], axis=0), 'scoring_targets': np.concatenate([item['targets'] for item in scoring_items], axis=0), 'state_scale': state_scale})
    return {'union_index': union_index, 'fold_banks': fold_banks}

def _backward_delete(engine, row, initial, folds, dt, dimension, maximum_lag, shared_weak_bank=None):
    terms = list(row['terms'])
    term_count = int(len(terms))
    mask = np.asarray(row['mask'], bool).copy()
    current = dict(initial)
    path = []
    fold_banks = []
    if shared_weak_bank is not None:
        indices = np.asarray([shared_weak_bank['union_index'][engine.term_structural_key(term)] for term in terms], int)
        for bank in shared_weak_bank['fold_banks']:
            fitting_design = np.asarray(bank['fitting_design'], float)[:, indices]
            scoring_design = np.asarray(bank['scoring_design'], float)[:, indices]
            fold_banks.append({'fitting_design': fitting_design, 'fitting_targets': bank['fitting_targets'], 'scoring_design': scoring_design, 'scoring_targets': bank['scoring_targets'], 'state_scale': bank['state_scale'], 'observation_count': max(2, int(scoring_design.shape[0] * int(dimension)))})
    else:
        for (fitting, scoring) in folds:
            (fitting_design, fitting_targets, _, _) = engine._operator_generic_weak_design(terms, fitting, float(dt), int(dimension), int(maximum_lag))
            (scoring_design, scoring_targets, _, _) = engine._operator_generic_weak_design(terms, scoring, float(dt), int(dimension), int(maximum_lag))
            scoring_states = np.concatenate([np.asarray(trajectory, float) for trajectory in scoring if np.asarray(trajectory).ndim == 2 and np.asarray(trajectory).shape[1] == int(dimension)], axis=0)
            state_scale = np.std(scoring_states, axis=0)
            state_scale = np.where(np.isfinite(state_scale) & (state_scale > 1e-12), state_scale, 1.0)
            fold_banks.append({'fitting_design': fitting_design, 'fitting_targets': fitting_targets, 'scoring_design': scoring_design, 'scoring_targets': scoring_targets, 'state_scale': state_scale, 'observation_count': max(2, int(scoring_design.shape[0] * int(dimension)))})
    def output_record(output, support, initial_column):
        support = tuple((int(value) for value in support))
        active = np.asarray(support, int)
        coefficient_columns = []
        squared_errors = []
        initial_sensitive = False
        for (fold_index, bank) in enumerate(fold_banks):
            coefficient_column = np.asarray(initial_column, float).copy()
            inactive = np.ones(term_count, bool)
            inactive[active] = False
            coefficient_column[inactive] = 0.0
            if active.size:
                fitting_matrix = bank['fitting_design'][:, active]
                solution, _, rank, _ = _compute_exact_lstsq(fitting_matrix, bank['fitting_targets'][:, int(output)], rcond=None)
                solution = np.asarray(solution, float).reshape(active.size)
            else:
                solution = np.zeros(0, float)
                rank = 0
            full_rank = bool(int(rank) == int(active.size) and np.all(np.isfinite(solution)))
            if full_rank:
                coefficient_column[active] = solution
                prediction = bank['scoring_design'][:, active] @ solution if active.size else np.zeros(bank['scoring_design'].shape[0], float)
                residual = (prediction - bank['scoring_targets'][:, int(output)]) / float(bank['state_scale'][int(output)])
                if not np.all(np.isfinite(residual)):
                    raise FloatingPointError('non-finite backward weak-integral residual')
                squared_error = float(residual @ residual)
            else:
                initial_sensitive = True
                prediction = bank['scoring_design'][:, active] @ coefficient_column[active] if active.size else np.zeros(bank['scoring_design'].shape[0], float)
                residual = (prediction - bank['scoring_targets'][:, int(output)]) / float(bank['state_scale'][int(output)])
                if not np.all(np.isfinite(residual)):
                    raise FloatingPointError('non-finite backward weak-integral residual')
                squared_error = float(residual @ residual)
            coefficient_columns.append(coefficient_column)
            squared_errors.append(float(squared_error))
        return {'support': support, 'coefficient_columns': tuple(coefficient_columns), 'squared_errors': tuple(squared_errors), 'initial_sensitive': bool(initial_sensitive)}

    fast_states = [None for _ in range(int(dimension))]
    support_groups = {}
    for output in range(int(dimension)):
        support = tuple((int(value) for value in np.flatnonzero(mask[:, int(output)])))
        support_groups.setdefault(support, []).append(int(output))
    for (support, outputs) in support_groups.items():
        active = np.asarray(support, int)
        grouped_states = {int(output): [] for output in outputs}
        usable = True
        for bank in fold_banks:
            if active.size:
                fitting_matrix = bank['fitting_design'][:, active]
                targets = bank['fitting_targets'][:, np.asarray(outputs, int)]
                solutions, _, rank, _ = _compute_exact_lstsq(fitting_matrix, targets, rcond=None)
                solutions = np.asarray(solutions, float).reshape(active.size, len(outputs))
            else:
                fitting_matrix = np.zeros((bank['fitting_design'].shape[0], 0), float)
                solutions = np.zeros((0, len(outputs)), float)
                rank = 0
            if int(rank) != int(active.size) or not np.all(np.isfinite(solutions)):
                usable = False
                break
            if active.size:
                reduced_r = np.linalg.qr(fitting_matrix, mode='reduced')[1]
                identity = np.eye(active.size, dtype=float)
                inverse = np.linalg.solve(reduced_r, np.linalg.solve(reduced_r.T, identity))
                inverse = 0.5 * (inverse + inverse.T)
                diagonal = np.diag(inverse)
                if not np.all(np.isfinite(inverse)) or np.any(diagonal <= 0.0):
                    usable = False
                    break
                directions = inverse / diagonal[None, :]
                delete_effect = bank['scoring_design'][:, active] @ directions
            else:
                inverse = np.zeros((0, 0), float)
                directions = np.zeros((0, 0), float)
                delete_effect = np.zeros((bank['scoring_design'].shape[0], 0), float)
            for (column_index, output) in enumerate(outputs):
                beta = np.asarray(solutions[:, int(column_index)], float).copy()
                coefficient_column = np.zeros(term_count, float)
                coefficient_column[active] = beta
                prediction = bank['scoring_design'][:, active] @ beta if active.size else np.zeros(bank['scoring_design'].shape[0], float)
                residual = (prediction - bank['scoring_targets'][:, int(output)]) / float(bank['state_scale'][int(output)])
                if not np.all(np.isfinite(residual)):
                    usable = False
                    break
                grouped_states[int(output)].append({'support': support, 'beta': beta, 'inverse': inverse, 'directions': directions, 'delete_effect': delete_effect, 'residual': residual, 'coefficient_column': coefficient_column})
            if not usable:
                break
        if usable:
            for output in outputs:
                fast_states[int(output)] = tuple(grouped_states[int(output)])

    def fast_output_front(output):
        states = fast_states[int(output)]
        if states is None:
            return None
        support = tuple((int(value) for value in np.flatnonzero(mask[:, int(output)])))
        if any(tuple(state['support']) != support for state in states):
            return None
        variants = {int(term_index): {'support': tuple((value for value in support if int(value) != int(term_index))), 'coefficient_columns': [], 'squared_errors': [], 'initial_sensitive': False} for term_index in support}
        base_columns = []
        base_errors = []
        for (fold_index, state) in enumerate(states):
            bank = fold_banks[int(fold_index)]
            active = np.asarray(support, int)
            beta = np.asarray(state['beta'], float)
            inverse = np.asarray(state['inverse'], float)
            directions = np.asarray(state.get('directions'), float)
            delete_effect = np.asarray(state.get('delete_effect'), float)
            if active.size and (directions.shape != inverse.shape or delete_effect.shape != (bank['scoring_design'].shape[0], active.size)):
                diagonal = np.diag(inverse)
                if not np.all(np.isfinite(diagonal)) or np.any(diagonal <= 0.0):
                    return None
                directions = inverse / diagonal[None, :]
                delete_effect = bank['scoring_design'][:, active] @ directions
                state['directions'] = directions
                state['delete_effect'] = delete_effect
            residual = np.asarray(state['residual'], float)
            base_columns.append(np.asarray(state['coefficient_column'], float))
            base_errors.append(float(residual @ residual))
            if not active.size:
                continue
            scaled_effect = delete_effect / float(bank['state_scale'][int(output)])
            variant_residuals = residual[:, None] - scaled_effect * beta[None, :]
            variant_errors = np.sum(variant_residuals * variant_residuals, axis=0)
            variant_betas = beta[:, None] - directions * beta[None, :]
            for (position, term_index) in enumerate(support):
                coefficient_column = np.zeros(term_count, float)
                coefficient_column[active] = variant_betas[:, int(position)]
                coefficient_column[int(term_index)] = 0.0
                variants[int(term_index)]['coefficient_columns'].append(coefficient_column)
                variants[int(term_index)]['squared_errors'].append(float(variant_errors[int(position)]))
        base = {'support': support, 'coefficient_columns': tuple(base_columns), 'squared_errors': tuple(base_errors), 'initial_sensitive': False}
        for variant in variants.values():
            variant['coefficient_columns'] = tuple(variant['coefficient_columns'])
            variant['squared_errors'] = tuple(variant['squared_errors'])
        proposal_terms = np.asarray(tuple(variants), int)
        proposal_squared_errors = np.asarray([variants[int(term_index)]['squared_errors'] for term_index in proposal_terms], float)
        return {'base': base, 'variants': variants, 'proposal_terms': proposal_terms, 'proposal_squared_errors': proposal_squared_errors, 'initial_sensitive': False, 'fast': True}

    def promote_fast_state(output, term_index):
        states = fast_states[int(output)]
        if states is None:
            return False
        promoted = []
        for (fold_index, state) in enumerate(states):
            support = tuple(state['support'])
            if int(term_index) not in support:
                return False
            position = int(support.index(int(term_index)))
            keep = np.ones(len(support), bool)
            keep[position] = False
            beta = np.asarray(state['beta'], float)
            inverse = np.asarray(state['inverse'], float)
            directions = np.asarray(state['directions'], float)
            delete_effect = np.asarray(state['delete_effect'], float)
            denominator = float(inverse[position, position])
            if not np.isfinite(denominator) or denominator <= 0.0:
                return False
            updated_beta_full = beta - directions[:, position] * float(beta[position])
            updated_beta = np.asarray(updated_beta_full[keep], float)
            updated_inverse = inverse[np.ix_(keep, keep)] - np.outer(inverse[keep, position], inverse[position, keep]) / denominator
            updated_inverse = 0.5 * (updated_inverse + updated_inverse.T)
            updated_residual = np.asarray(state['residual'], float) - delete_effect[:, position] * float(beta[position]) / float(fold_banks[int(fold_index)]['state_scale'][int(output)])
            updated_support = tuple((value for value in support if int(value) != int(term_index)))
            coefficient_column = np.zeros(term_count, float)
            if updated_support:
                coefficient_column[np.asarray(updated_support, int)] = updated_beta
            promoted.append({'support': updated_support, 'beta': updated_beta, 'inverse': updated_inverse, 'directions': np.empty((0, 0), float), 'delete_effect': np.empty((0, 0), float), 'residual': updated_residual, 'coefficient_column': coefficient_column})
        fast_states[int(output)] = tuple(promoted)
        return True

    def output_front(output, parallel_variants=False):
        fast_front = fast_output_front(int(output))
        if fast_front is not None:
            return fast_front
        support = tuple((int(value) for value in np.flatnonzero(mask[:, int(output)])))
        initial_column = np.asarray(current['coefficients'], float)[:, int(output)]
        base = output_record(int(output), support, initial_column)
        variants = {}
        initial_sensitive = bool(base['initial_sensitive'])

        def build_variant(term_index):
            reduced = tuple((int(value) for value in support if int(value) != int(term_index)))
            variant_initial = initial_column.copy()
            variant_initial[int(term_index)] = 0.0
            try:
                variant = output_record(int(output), reduced, variant_initial)
            except Exception:
                variant = None
            return (int(term_index), variant)
        if bool(parallel_variants) and len(support) >= 4 and _compute_worker_limit(len(support)) > 1:
            variant_rows = _compute_thread_map('backward_support_alternatives', build_variant, support, _compute_worker_limit(len(support)))
        else:
            variant_rows = [build_variant(term_index) for term_index in support]
        for (term_index, variant) in variant_rows:
            variants[int(term_index)] = variant
            if variant is not None:
                initial_sensitive = bool(initial_sensitive or variant['initial_sensitive'])
        proposal_terms = np.asarray([int(term_index) for (term_index, variant) in variants.items() if variant is not None], int)
        proposal_squared_errors = np.asarray([variants[int(term_index)]['squared_errors'] for term_index in proposal_terms], float)
        return {'base': base, 'variants': variants, 'proposal_terms': proposal_terms, 'proposal_squared_errors': proposal_squared_errors, 'initial_sensitive': bool(initial_sensitive), 'fast': False}

    fronts = [None for _ in range(int(dimension))]

    def refresh_fronts(outputs):
        pending = [int(output) for output in outputs]
        if not pending:
            return
        workers = _compute_worker_limit(len(pending))
        with _compute_blas_context():
            if workers == 1:
                refreshed = [output_front(output, parallel_variants=False) for output in pending]
            else:
                refreshed = _compute_thread_map('backward_output_fronts', output_front, pending, workers)
        for output, front in zip(pending, refreshed):
            fronts[int(output)] = front

    total_observations = int(sum((int(bank['observation_count']) for bank in fold_banks)))
    floating_tiny = float(np.finfo(float).tiny)
    log_total_observations = math.log(total_observations) if total_observations >= 2 else 0.0

    def selected_score(term_index, output, fold_squared_errors, selected_record=None):
        selected_records = [fronts[index]['base'] for index in range(int(dimension))]
        selected_records[int(output)] = selected_record if selected_record is not None else fronts[int(output)]['variants'].get(int(term_index))
        if selected_records[int(output)] is None:
            return None
        parameter_count = int(np.count_nonzero(mask) - 1)
        fold_mse = []
        fold_bic = []
        for (fold_index, bank) in enumerate(fold_banks):
            squared_error = float(fold_squared_errors[int(fold_index)])
            observation_count = int(bank['observation_count'])
            mse = float(squared_error / observation_count)
            bic = float(observation_count * math.log(max(mse, floating_tiny)) + parameter_count * math.log(observation_count))
            fold_mse.append(mse)
            fold_bic.append(bic)
        if total_observations < 2:
            return None
        total_squared_error = float(np.asarray(fold_squared_errors, float).sum())
        mse = float(total_squared_error / total_observations)
        bic = float(total_observations * math.log(max(mse, floating_tiny)) + parameter_count * log_total_observations)
        representative_fold = min(range(len(fold_banks)), key=lambda index: (float(fold_bic[int(index)]), float(fold_mse[int(index)])))
        coefficients = np.column_stack([record['coefficient_columns'][int(representative_fold)] for record in selected_records])
        return {'coefficients': np.asarray(coefficients, float), 'mse': float(mse), 'bic': float(bic), 'observation_count': int(total_observations), 'parameter_count': int(parameter_count), 'fold_count': int(len(fold_banks)), 'fold_bic': tuple((float(value) for value in fold_bic)), 'fold_mse': tuple((float(value) for value in fold_mse))}

    refresh_fronts(range(int(dimension)))
    while np.any(mask):
        base_squared_errors = np.asarray([[fronts[output]['base']['squared_errors'][fold_index] for output in range(int(dimension))] for fold_index in range(len(fold_banks))], float)
        base_fold_totals = np.sum(base_squared_errors, axis=1)
        base_without_output = base_fold_totals[:, None] - base_squared_errors
        parameter_count = int(np.count_nonzero(mask) - 1)
        penalty = float(parameter_count * log_total_observations)
        best = None
        best_key = None
        for output in range(int(dimension)):
            proposal_terms = np.asarray(fronts[int(output)]['proposal_terms'], int)
            if not proposal_terms.size:
                continue
            proposal_fold_errors = np.asarray(fronts[int(output)]['proposal_squared_errors'], float) + base_without_output[:, int(output)][None, :]
            aggregate_mse = np.asarray(proposal_fold_errors.sum(axis=1) / total_observations, float)
            aggregate_bic = np.fromiter((float(total_observations * math.log(max(float(value), floating_tiny)) + penalty) for value in aggregate_mse), dtype=float, count=int(proposal_terms.size))
            minimum_bic = float(np.min(aggregate_bic))
            tied = np.flatnonzero(aggregate_bic == minimum_bic)
            selected_position = int(tied[np.argmin(proposal_terms[tied])])
            term_index = int(proposal_terms[selected_position])
            proposal_key = (float(minimum_bic), int(term_index), int(output))
            if best_key is None or proposal_key < best_key:
                best_key = proposal_key
                best = (float(minimum_bic), int(term_index), int(output), np.asarray(proposal_fold_errors[selected_position], float).copy())
        if best is None:
            break
        if not float(best[0]) < float(current['bic']):
            break
        proposal_mask = mask.copy()
        proposal_mask[int(best[1]), int(best[2])] = False
        selected_record = fronts[int(best[2])]['variants'].get(int(best[1]))
        score = selected_score(int(best[1]), int(best[2]), best[3], selected_record=selected_record)
        if score is None:
            break
        previous_coefficients = np.asarray(current['coefficients'], float)
        was_fast = bool(fronts[int(best[2])].get('fast', False))
        mask = proposal_mask
        current = dict(score)
        path.append((str(engine.term_name(row['terms'][best[1]], int(dimension))), int(best[2]), float(current['bic'])))
        if was_fast and not promote_fast_state(int(best[2]), int(best[1])):
            fast_states[int(best[2])] = None
        refresh = [int(best[2])]
        current_coefficients = np.asarray(current['coefficients'], float)
        for output in range(int(dimension)):
            if output == int(best[2]):
                continue
            front = fronts[int(output)]
            if bool(front['initial_sensitive']) and not np.array_equal(previous_coefficients[:, int(output)], current_coefficients[:, int(output)]):
                refresh.append(int(output))
        refresh_fronts(refresh)
    coefficients = np.asarray(current['coefficients'], float).copy()
    coefficients[~mask] = 0.0
    out = dict(row)
    out.update({'coefficients': coefficients, 'mask': mask, 'parameter_count': int(np.count_nonzero(mask)), 'complexity': float(engine.candidate_structural_cost({'terms': list(row['terms']), 'C': coefficients})), 'key': _support_key(engine, row['terms'], mask)})
    return (float(current['bic']), float(current['mse']), out, current, tuple(path))

def _primary_heldout_state_space_item(engine, item, trajectories, dt, dimension, block_steps):
    (fitting, scoring, heldout_axis) = engine._operator_generic_flow_split(trajectories, int(block_steps))
    if not fitting or not scoring:
        raise ValueError('insufficient primary heldout flow blocks')
    fitted = engine._candidate_flow_refit_score_item(item, fitting, scoring, float(dt), int(dimension), int(block_steps))
    return (fitted, str(heldout_axis))

def _primary_heldout_weak_state_space_item(engine, item, trajectories, dt, dimension, block_steps):
    (fitting, scoring, heldout_axis) = engine._operator_generic_flow_split(trajectories, int(block_steps))
    if not fitting or not scoring:
        raise ValueError('insufficient primary heldout weak-flow blocks')
    (_, _, row, prior_fit) = item
    initial = np.asarray(prior_fit['coefficients'], float)
    (coefficients, weak_diagnostics) = engine._candidate_weak_integral_coefficient_initialization(row['terms'], initial, row['mask'], fitting, float(dt), int(dimension), maximum_lag=int(block_steps))
    fitting_states = np.concatenate(fitting, axis=0)
    scale = np.std(fitting_states, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    heldout = engine._latent_block_candidate_flow_score(row['terms'], coefficients, row['mask'], scoring, float(dt), int(dimension), scale, block_steps=int(block_steps), max_substep=0.02, max_nfev=60, stability_bounded=bool(row['source'].get('koopman_constructed_subexpression_library', False)), coefficient_ties=tuple(row.get('coefficient_ties', ())))
    heldout['coefficient_initialization'] = 'primary_weak_integral_state_screen'
    heldout['weak_integral_initialization'] = dict(weak_diagnostics)
    fixed_topology_parameter_count = int(row.get('fixed_topology_parameter_count', 0))
    if fixed_topology_parameter_count > 0:
        heldout['linear_coefficient_count'] = int(heldout['coefficient_count'])
        heldout['fixed_topology_parameter_count'] = int(fixed_topology_parameter_count)
        heldout['coefficient_count'] = int(heldout['coefficient_count'] + fixed_topology_parameter_count)
        heldout['bic'] = float(heldout['bic'] + fixed_topology_parameter_count * math.log(max(2, int(heldout['observation_count']))))
    return ((float(heldout['bic']), float(heldout['mse']), dict(row), heldout), str(heldout_axis))

def _direct_fixed_heldout_flow_bic(engine, fitted_item, scoring_trajectories, dt, dimension, horizon):
    (_, _, row, fitted) = fitted_item
    coefficients = np.asarray(fitted['coefficients'], float)
    scale = np.asarray(fitted.get('scale'), float)
    if scale.size != int(dimension) or not np.all(np.isfinite(scale)):
        states = np.concatenate(scoring_trajectories, axis=0)
        scale = np.std(states, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    horizon = int(horizon)
    starts = []
    targets = []
    for trajectory in scoring_trajectories:
        values = np.asarray(trajectory, float)
        indices = np.arange(0, max(0, values.shape[0] - horizon), horizon + 1, dtype=int)
        for start in indices:
            stop = int(start) + horizon
            if stop < values.shape[0]:
                starts.append(values[int(start)])
                targets.append(values[int(stop)])
    if not starts:
        raise ValueError('no nonoverlapping heldout endpoint pair')
    predicted = np.asarray(starts, float)
    observed = np.asarray(targets, float)
    for _ in range(horizon):
        predicted = engine._candidate_flow_map(row['terms'], coefficients, predicted, float(dt), max_substep=0.02)
    residual = (predicted - observed) / scale[None, :]
    mse = float(np.mean(residual * residual))
    observation_count = max(2, int(residual.size))
    parameter_count = int(np.count_nonzero(row['mask']))
    numerical_floor = float(engine._candidate_flow_numerical_evidence_mse_floor(0.02) * max(1.0, (horizon * abs(float(dt))) ** 2))
    bic = float(observation_count * math.log(max(mse, numerical_floor)) + parameter_count * math.log(observation_count))
    return {'block_steps': int(horizon), 'span': float(horizon) * float(dt), 'bic': float(bic), 'mse': float(mse), 'observation_count': int(observation_count), 'parameter_count': int(parameter_count), 'numerical_mse_floor': float(numerical_floor), 'equations': tuple(engine.equation_lines(int(dimension), row['terms'], coefficients)), 'max_internal_substep': 0.02}

def _multihorizon_bic_consensus(comparisons, improvement_key, evidence_threshold):
    rows = tuple(comparisons)
    threshold = float(evidence_threshold)
    improvements = tuple((float(row[improvement_key]) for row in rows))
    support_count = int(sum((value > threshold for value in improvements)))
    contradiction_count = int(sum((value < -threshold for value in improvements)))
    inconclusive_count = int(len(improvements) - support_count - contradiction_count)
    pooled_improvement = float(sum(improvements))
    accepted = bool(len(rows) >= 2 and support_count >= 1 and (contradiction_count == 0) and (pooled_improvement > threshold))
    return {'accepted': bool(accepted), 'evaluable_horizon_count': int(len(rows)), 'decisive_support_count': int(support_count), 'decisive_contradiction_count': int(contradiction_count), 'inconclusive_horizon_count': int(inconclusive_count), 'pooled_bic_improvement': float(pooled_improvement), 'evidence_threshold': float(threshold), 'policy': 'absolute_bic_improvement_at_or_below_the_predeclared_threshold_is_inconclusive;_require_at_least_two_evaluable_horizons_at_least_one_decisive_supporting_horizon_positive_pooled_improvement_and_no_decisive_contradiction'}

def _numerically_closed_same_support_refit(engine, incumbent, flow_source, x_valid, dt, dimension):
    diagnostics = {'triggered': False, 'accepted': False}
    trajectories = engine._flow_source_trajectories(flow_source, int(dimension))
    if not trajectories:
        diagnostics['skipped_reason'] = 'no_ordered_raw_trajectory'
        return (dict(incumbent), diagnostics)
    try:
        item = _public_item(engine, incumbent, x_valid, int(dimension))
    except Exception as exc:
        diagnostics['skipped_reason'] = 'incumbent_public_structure_failed'
        return (dict(incumbent), diagnostics)
    if int(item[2]['parameter_count']) <= 0:
        diagnostics['skipped_reason'] = 'no_active_coefficient_to_refit'
        return (dict(incumbent), diagnostics)
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    block_steps = max(2, min(8, int(32 // internal_steps)))
    diagnostics['triggered'] = True
    diagnostics['block_steps'] = int(block_steps)
    numerical_floor = float(engine._candidate_flow_numerical_evidence_mse_floor(0.02))
    try:
        (primary, primary_axis) = _primary_heldout_state_space_item(engine, item, trajectories, float(dt), int(dimension), int(block_steps))
    except Exception as exc:
        diagnostics['skipped_reason'] = 'same_support_primary_refit_failed'
        return (dict(incumbent), diagnostics)
    if not (np.isfinite(primary[1]) and float(primary[1]) <= float(numerical_floor)):
        diagnostics['skipped_reason'] = 'same_support_primary_not_at_numerical_flow_resolution'
        return (dict(incumbent), diagnostics)
    rotating_item = (float(primary[0]), float(primary[1]), item[2], primary[3])
    try:
        rotating = engine._candidate_flow_rotating_state_space_item(rotating_item, trajectories, float(dt), int(dimension), int(block_steps))
    except Exception as exc:
        diagnostics['skipped_reason'] = 'same_support_rotating_refit_failed'
        return (dict(incumbent), diagnostics)
    if not (np.isfinite(rotating[1]) and float(rotating[1]) <= float(numerical_floor)):
        diagnostics['skipped_reason'] = 'same_support_not_at_numerical_flow_resolution'
        return (dict(incumbent), diagnostics)
    try:
        all_fit = engine._latent_block_candidate_flow_fit(item[2]['terms'], rotating[3]['coefficients'], item[2]['mask'], trajectories, float(dt), int(dimension), block_steps=int(block_steps), max_substep=0.02, max_nfev=60, stability_bounded=True)
    except Exception as exc:
        diagnostics['skipped_reason'] = 'same_support_all_span_refit_failed'
        return (dict(incumbent), diagnostics)
    coefficients = np.asarray(all_fit['coefficients'], float).copy()
    coefficients[np.abs(coefficients) < engine.COEF_TOL] = 0.0
    out = dict(incumbent)
    out['terms'] = list(item[2]['terms'])
    out['C'] = coefficients
    out['C_full'] = coefficients.copy()
    out['tag'] = str(out.get('tag', 'candidate')) + '_numerically_closed_same_support_flow'
    out['flow_integral_refit'] = True
    out['flow_integral_refit_source'] = np.asarray(flow_source, float)
    diagnostics['accepted'] = True
    return (out, diagnostics)

def _guard_structural_switch(engine, baseline, proposed, flow_source, x_valid, dt, dimension):
    diagnostics = {'triggered': False, 'proposed_kept': True}
    trajectories = engine._flow_source_trajectories(flow_source, int(dimension))
    if not trajectories:
        diagnostics['skipped_reason'] = 'no_ordered_raw_trajectory'
        return (dict(proposed), diagnostics)
    try:
        baseline_item = _public_item(engine, baseline, x_valid, int(dimension))
        proposed_item = _public_item(engine, proposed, x_valid, int(dimension))
    except Exception as exc:
        diagnostics['skipped_reason'] = 'public_structure_failed'
        return (dict(baseline), diagnostics)
    if proposed_item[2]['key'] == baseline_item[2]['key']:
        diagnostics['skipped_reason'] = 'same_public_structure'
        return (dict(proposed), diagnostics)
    diagnostics['triggered'] = True
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    block_steps = max(2, min(8, int(32 // internal_steps)))
    (fitting, scoring, heldout_axis) = engine._operator_generic_flow_split(trajectories, int(block_steps))
    if not fitting or not scoring:
        diagnostics['skipped_reason'] = 'insufficient_primary_heldout_flow_blocks'
        return (dict(baseline), diagnostics)
    try:
        primary_pair = _compute_calls('structural_switch_primary_pair', [
            ('_primary_heldout_weak_state_space_item', (item, trajectories, float(dt), int(dimension), int(block_steps)), {}, True, False)
            for item in (baseline_item, proposed_item)])
        (baseline_primary, _), (proposed_primary, _) = primary_pair
    except Exception as exc:
        diagnostics['skipped_reason'] = 'primary_coefficient_fit_failed'
        return (dict(baseline), diagnostics)
    baseline_fits = {int(block_steps): baseline_primary}
    proposed_fits = {int(block_steps): proposed_primary}
    baseline_scores = {}
    proposed_scores = {}
    baseline_horizons = []
    proposed_horizons = []
    horizon_heldout_axes = {}
    horizon_calls = []
    horizon_roles = []
    for multiplier in (1, 2, 4):
        horizon = int(block_steps) * int(multiplier)
        try:
            (_, horizon_scoring, horizon_heldout_axis) = engine._operator_generic_flow_split(trajectories, int(horizon))
            if not horizon_scoring:
                raise ValueError('insufficient horizon-specific heldout flow blocks')
            horizon_heldout_axes[int(horizon)] = str(horizon_heldout_axis)
        except Exception as exc:
            baseline_horizons.append({'block_steps': int(horizon), 'error': repr(exc)})
            proposed_horizons.append({'block_steps': int(horizon), 'error': repr(exc)})
            continue
        for role, item in (('baseline', baseline_primary), ('proposed', proposed_primary)):
            horizon_roles.append((role, horizon))
            horizon_calls.append(('_direct_fixed_heldout_flow_bic', (item, horizon_scoring, float(dt), int(dimension), int(horizon)), {}, True, True))
    horizon_results = _compute_calls('structural_switch_direct_horizons', horizon_calls)
    for (role, horizon), (ok, value) in zip(horizon_roles, horizon_results):
        scores = baseline_scores if role == 'baseline' else proposed_scores
        rows = baseline_horizons if role == 'baseline' else proposed_horizons
        if ok:
            scores[int(horizon)] = value
            rows.append(dict(value))
        else:
            rows.append({'block_steps': int(horizon), 'error': value})
    common = sorted(set(baseline_scores).intersection(proposed_scores))
    required_delta = float(engine.MIN_STRUCTURE_SWITCH_DELTA_BIC)
    comparisons = tuple(({'block_steps': int(horizon), 'proposed_bic': float(proposed_scores[horizon]['bic']), 'baseline_bic': float(baseline_scores[horizon]['bic']), 'bic_improvement': float(baseline_scores[horizon]['bic'] - proposed_scores[horizon]['bic']), 'passes': bool(float(proposed_scores[horizon]['bic']) + required_delta < float(baseline_scores[horizon]['bic']))} for horizon in common))
    diagnostics['common_horizon_comparisons'] = comparisons
    diagnostics['_baseline_state_fit_cache'] = baseline_fits
    diagnostics['_proposed_state_fit_cache'] = proposed_fits
    consensus = _multihorizon_bic_consensus(comparisons, 'bic_improvement', required_delta)
    keep = bool(consensus['accepted'])
    diagnostics['proposed_kept'] = bool(keep)
    if not keep:
        return (dict(baseline), diagnostics)
    return (dict(proposed), diagnostics)

def _joint_challenge(engine, incumbent, candidates, flow_source, x_valid, dt, dimension, incumbent_state_fit_cache=None):
    diagnostics = {'triggered': False, 'accepted': False}
    trajectories = engine._flow_source_trajectories(flow_source, int(dimension))
    if not trajectories:
        diagnostics['skipped_reason'] = 'no_ordered_raw_trajectory'
        return (dict(incumbent), diagnostics)
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    block_steps = max(2, min(8, int(32 // internal_steps)))
    (folds, heldout_axis) = engine._operator_generic_rotating_flow_folds(trajectories, int(block_steps))
    if not folds:
        diagnostics['skipped_reason'] = 'insufficient_rotating_weak_blocks'
        return (dict(incumbent), diagnostics)
    diagnostics['triggered'] = True
    try:
        incumbent_item = _public_item(engine, incumbent, x_valid, int(dimension))
    except Exception as exc:
        diagnostics['skipped_reason'] = 'incumbent_public_structure_failed'
        return (dict(incumbent), diagnostics)
    incumbent_mask = np.asarray(incumbent_item[2]['mask'], bool)
    incumbent_nonlinear_count = int(sum((1 for (index, term) in enumerate(incumbent_item[2]['terms']) if term.op not in ('const', 'c', 'x') and index < incumbent_mask.shape[0] and np.any(incumbent_mask[index]))))
    if incumbent_nonlinear_count > 1:
        diagnostics['skipped_reason'] = 'incumbent_outside_single_nonlinear_witness_closure'
        return (dict(incumbent), diagnostics)
    candidate_rows = [incumbent] + [row for row in candidates if row is not None]
    (library, output_votes) = engine._operator_generic_witness_library(candidate_rows, x_valid, int(dimension))
    rows = []
    for witness in library:
        if witness.op in ('const', 'c', 'x'):
            continue
        terms = engine.canonical_candidate_terms([witness], int(dimension))
        witness_key = engine.term_structural_key(witness)
        if not any((engine.term_structural_key(term) == witness_key for term in terms)):
            continue
        mask = np.ones((len(terms), int(dimension)), bool)
        coefficients = np.zeros_like(mask, dtype=float)
        row = {'source': {'tag': 'generic_joint_single_koopman_witness', 'koopman_constructed_subexpression_library': True}, 'terms': list(terms), 'coefficients': coefficients, 'mask': mask, 'parameter_count': int(np.count_nonzero(mask)), 'complexity': float(engine.candidate_structural_cost({'terms': list(terms), 'C': coefficients})), 'key': _support_key(engine, terms, mask), 'witness_term': witness, 'witness_name': str(engine.term_name(witness, int(dimension))), 'witness_votes': tuple((int(value) for value in output_votes.get(witness_key, tuple((0 for _ in range(int(dimension)))))))}
        rows.append(row)
    if not rows:
        diagnostics['skipped_reason'] = 'no_nonlinear_koopman_witness'
        return (dict(incumbent), diagnostics)
    (scores, failures, shared) = engine._operator_generic_shared_rotating_weak_scores(rows, folds, float(dt), int(dimension), maximum_lag=int(block_steps))
    dense_items = [(float(score['bic']), float(score['mse']), row, score) for (row, score) in zip(rows, scores) if score is not None]
    if not dense_items:
        diagnostics['skipped_reason'] = 'no_weak_scoreable_joint_candidate'
        return (dict(incumbent), diagnostics)
    best_dense_bic = min((float(item[0]) for item in dense_items))
    screened = []
    for item in dense_items:
        refundable_penalty = float(item[2]['parameter_count'] * math.log(max(2, int(item[3]['observation_count']))))
        if float(item[0]) <= best_dense_bic + refundable_penalty:
            screened.append(item)
    state_cloud = np.concatenate(trajectories, axis=0)
    tolerance = float(64.0 * np.finfo(float).eps * max(1.0, abs(best_dense_bic)))
    ranked = [(float(item[0]), float(item[1]), item[2]['witness_term'], item) for item in screened]
    ranked.sort(key=lambda item: (int(np.floor((item[0] - best_dense_bic) / tolerance + 0.5)), engine.operator_complexity(item[2]), item[0], engine.term_structural_key(item[2])))
    rank_front = [item[3] for item in engine._operator_generic_function_rank_front(ranked, state_cloud)]
    backward_items = []
    backward_payload = {'items': rank_front, 'folds': folds, 'dt': float(dt), 'dimension': int(dimension), 'block_steps': int(block_steps)}
    try:
        backward_payload['shared_weak_bank'] = _shared_backward_weak_bank(engine, [item[2] for item in rank_front], folds, float(dt), int(dimension), int(block_steps))
    except Exception:
        pass
    backward_results = _deterministic_affine_parallel_map('dense_backward_delete', range(len(rank_front)), backward_payload, minimum_parallel_tasks=2)
    for (_, result, error) in backward_results:
        if error is None and result is not None:
            backward_items.append(result)
    unique = {}
    for item in backward_items:
        old = unique.get(item[2]['key'])
        if old is None or (item[0], item[1]) < (old[0], old[1]):
            unique[item[2]['key']] = item
    backward_items = list(unique.values())
    if not backward_items:
        diagnostics['skipped_reason'] = 'no_backward_scoreable_candidate'
        return (dict(incumbent), diagnostics)
    best_backward_bic = min((float(item[0]) for item in backward_items))
    tie_tolerance = float(64.0 * np.finfo(float).eps * max(1.0, abs(best_backward_bic)))
    challenger = min(backward_items, key=lambda item: (int(np.floor((float(item[0]) - best_backward_bic) / tie_tolerance + 0.5)), float(item[2]['complexity']), int(item[2]['parameter_count']), float(item[0]), engine.term_structural_key(item[2]['witness_term'])))
    challenger_item = challenger[:4]
    same_structure = bool(challenger[2]['key'] == incumbent_item[2]['key'])
    required_delta = 0.0 if same_structure else float(engine.MIN_STRUCTURE_SWITCH_DELTA_BIC)
    candidate_horizons = []
    incumbent_horizons = []
    candidate_fits = {}
    incumbent_fits = dict(incumbent_state_fit_cache or {})
    state_heldout_axes = {}
    horizons = [int(block_steps) * int(multiplier) for multiplier in (1, 2, 4)]
    state_requests = []
    for horizon in horizons:
        state_requests.append({'role': 'candidate', 'horizon': int(horizon), 'item': challenger_item})
        if int(horizon) not in incumbent_fits:
            state_requests.append({'role': 'incumbent', 'horizon': int(horizon), 'item': incumbent_item})
    state_payload = {'requests': state_requests, 'trajectories': trajectories, 'dt': float(dt), 'dimension': int(dimension), '_flow_subprocess_thread_workers': 1}
    state_points = int(sum((np.asarray(trajectory).shape[0] for trajectory in trajectories)))
    state_work = int(state_points * max(horizons, default=1) * int(dimension) * int(dimension))
    state_parallel_minimum = 2 if state_work >= _PROCESS_PARALLEL_MIN_WORK_UNITS else len(state_requests) + 1
    state_results = _deterministic_affine_parallel_map('joint_primary_weak_state', range(len(state_requests)), state_payload, minimum_parallel_tasks=state_parallel_minimum)
    state_lookup = {(str(role), int(horizon)): (fitted, heldout_axis, error) for (_, role, horizon, fitted, heldout_axis, error) in state_results}
    for horizon in horizons:
        (fitted, heldout_axis, error) = state_lookup.get(('candidate', int(horizon)), (None, None, "RuntimeError('missing candidate state result')"))
        if error is None and fitted is not None:
            candidate_fits[int(horizon)] = fitted
            state_heldout_axes[int(horizon)] = str(heldout_axis)
            candidate_horizons.append(_render_state(engine, fitted, int(dimension), int(horizon), float(dt)))
        else:
            candidate_horizons.append({'block_steps': int(horizon), 'error': str(error)})
        if int(horizon) not in incumbent_fits:
            (fitted, heldout_axis, error) = state_lookup.get(('incumbent', int(horizon)), (None, None, "RuntimeError('missing incumbent state result')"))
            if error is None and fitted is not None:
                incumbent_fits[int(horizon)] = fitted
                state_heldout_axes[int(horizon)] = str(heldout_axis)
        if int(horizon) in incumbent_fits:
            incumbent_horizons.append(_render_state(engine, incumbent_fits[int(horizon)], int(dimension), int(horizon), float(dt)))
        else:
            incumbent_error = state_lookup.get(('incumbent', int(horizon)), (None, None, "RuntimeError('missing incumbent state result')"))[2]
            incumbent_horizons.append({'block_steps': int(horizon), 'error': str(incumbent_error)})
    common = sorted(set(candidate_fits).intersection(incumbent_fits))
    comparisons = tuple(({'block_steps': int(horizon), 'challenger_bic': float(candidate_fits[horizon][0]), 'incumbent_bic': float(incumbent_fits[horizon][0]), 'bic_improvement': float(incumbent_fits[horizon][0] - candidate_fits[horizon][0]), 'passes': bool(float(candidate_fits[horizon][0]) + required_delta < float(incumbent_fits[horizon][0]))} for horizon in common))
    diagnostics['common_horizon_comparisons'] = comparisons
    consensus = _multihorizon_bic_consensus(comparisons, 'bic_improvement', required_delta)
    refit_horizon = int(block_steps) * 2
    if not bool(consensus['accepted']):
        mixed_horizon_tradeoff = bool(int(consensus.get('evaluable_horizon_count', 0)) >= 2 and int(consensus.get('decisive_support_count', 0)) >= 1 and (int(consensus.get('decisive_contradiction_count', 0)) >= 1))
        mixed_pareto_diagnostics = {'triggered': False, 'accepted': False}
        if mixed_horizon_tradeoff and common:
            try:
                coefficient_horizon = int(refit_horizon) if int(refit_horizon) in candidate_fits else int(max(common))
                alternative_coefficients = np.asarray(candidate_fits[coefficient_horizon][3]['coefficients'], float).copy()
                alternative = dict(incumbent)
                alternative.update({'terms': list(challenger[2]['terms']), 'C': alternative_coefficients, 'C_full': alternative_coefficients.copy(), 'tag': str(incumbent.get('tag', 'candidate')) + '_mixed_horizon_pareto_knee', 'semigroup_mse': float(candidate_fits[coefficient_horizon][1]), 'one_step_mse': float(candidate_fits[coefficient_horizon][1])})
                (retained_winner, retained_diagnostics) = winner_anchored_evidence_challenge(incumbent, [incumbent, alternative], x_valid, float(dt), int(dimension), retain_multiple_knees=True)
                alternative_selected = bool(str(retained_winner.get('tag', '')) == str(alternative.get('tag', '')))
                mixed_pareto_diagnostics.update({'triggered': True, 'accepted': bool(alternative_selected)})
                if not alternative_selected:
                    diagnostics['skipped_reason'] = 'mixed_horizon_challenger_failed_independent_complete_window_pareto_challenge'
                    return (dict(incumbent), diagnostics)
                consensus = dict(consensus)
                consensus['accepted'] = True
                consensus['accepted_via_complete_window_multi_knee'] = True
            except ParetoKneeRequirementError:
                raise
            except Exception as exc:
                diagnostics['skipped_reason'] = 'mixed_horizon_multi_knee_evaluation_failed'
                return (dict(incumbent), diagnostics)
        else:
            diagnostics['skipped_reason'] = 'no_unanimous_multihorizon_state_space_improvement'
            return (dict(incumbent), diagnostics)
    final_row = dict(challenger[2])
    final_candidate_fits = dict(candidate_fits)
    nested_diagnostics = {'triggered': False, 'accepted': False}
    challenger_mask = np.asarray(challenger[2]['mask'], bool)
    active_positions = np.argwhere(challenger_mask)
    deletable_positions = [(int(row_index), int(output)) for (row_index, output) in active_positions if int(np.count_nonzero(challenger_mask[:, int(output)])) > 1]
    if deletable_positions and len(common) >= 2:
        try:
            state_cloud = np.concatenate(trajectories, axis=0)
            feature_values = np.asarray(engine.feature_uncached(state_cloud, challenger[2]['terms']), float)
            feature_rms = np.sqrt(np.mean(feature_values * feature_values, axis=0))
            feature_rms = np.where(np.isfinite(feature_rms), feature_rms, np.inf)
            output_scale = np.std(state_cloud, axis=0)
            output_scale = np.where(np.isfinite(output_scale) & (output_scale > 1e-12), output_scale, 1.0)
            link_rows = []
            for (row_index, output) in deletable_positions:
                values = np.asarray([candidate_fits[int(horizon)][3]['coefficients'][int(row_index), int(output)] for horizon in common], float)
                signs = np.sign(values)
                positive = int(np.count_nonzero(signs > 0.0))
                negative = int(np.count_nonzero(signs < 0.0))
                sign_agreement = float(max(positive, negative) / max(1, len(values)))
                contributions = np.abs(values) * float(feature_rms[int(row_index)]) / float(output_scale[int(output)])
                link_rows.append({'row': int(row_index), 'output': int(output), 'term': str(engine.term_name(challenger[2]['terms'][int(row_index)], int(dimension))), 'coefficients': tuple((float(value) for value in values)), 'sign_agreement': float(sign_agreement), 'maximum_scale_normalized_contribution': float(np.max(contributions)), 'median_scale_normalized_contribution': float(np.median(contributions))})
            link_rows.sort(key=lambda row: (float(row['sign_agreement']), float(row['maximum_scale_normalized_contribution']), float(row['median_scale_normalized_contribution']), int(row['row']), int(row['output'])))
            proposal = link_rows[0]
            nested_mask = challenger_mask.copy()
            nested_mask[int(proposal['row']), int(proposal['output'])] = False
            nested_initialization = np.asarray(candidate_fits.get(refit_horizon, challenger_item)[3]['coefficients'], float).copy()
            nested_initialization[~nested_mask] = 0.0
            nested_row = dict(challenger[2])
            nested_row.update({'coefficients': nested_initialization, 'mask': nested_mask, 'parameter_count': int(np.count_nonzero(nested_mask)), 'complexity': float(engine.candidate_structural_cost({'terms': list(challenger[2]['terms']), 'C': nested_initialization})), 'key': _support_key(engine, challenger[2]['terms'], nested_mask)})
            nested_item = (float(challenger[0]), float(challenger[1]), nested_row, {'coefficients': nested_initialization})
            nested_fits = {}
            nested_horizons = []
            nested_axis = 'not_evaluated'
            nested_requests = [{'role': 'nested', 'horizon': int(horizon), 'item': nested_item} for horizon in common]
            nested_payload = {'requests': nested_requests, 'trajectories': trajectories, 'dt': float(dt), 'dimension': int(dimension), '_flow_subprocess_thread_workers': 1}
            nested_points = int(sum((np.asarray(trajectory).shape[0] for trajectory in trajectories)))
            nested_work = int(nested_points * max(common, default=1) * int(dimension) * int(dimension))
            nested_parallel_minimum = 2 if nested_work >= _PROCESS_PARALLEL_MIN_WORK_UNITS else len(nested_requests) + 1
            nested_results = _deterministic_affine_parallel_map('joint_primary_weak_state', range(len(nested_requests)), nested_payload, minimum_parallel_tasks=nested_parallel_minimum)
            nested_lookup = {int(horizon): (fitted, heldout_axis, error) for (_, _, horizon, fitted, heldout_axis, error) in nested_results}
            for horizon in common:
                (fitted, heldout_axis, error) = nested_lookup.get(int(horizon), (None, None, "RuntimeError('missing nested state result')"))
                if error is not None or fitted is None:
                    raise RuntimeError(str(error))
                nested_axis = str(heldout_axis)
                nested_fits[int(horizon)] = fitted
                nested_horizons.append(_render_state(engine, fitted, int(dimension), int(horizon), float(dt)))
            nested_comparisons = tuple(({'block_steps': int(horizon), 'nested_bic': float(nested_fits[horizon][0]), 'full_bic': float(candidate_fits[horizon][0]), 'bic_improvement': float(candidate_fits[horizon][0] - nested_fits[horizon][0]), 'passes': bool(float(nested_fits[horizon][0]) < float(candidate_fits[horizon][0]))} for horizon in common))
            nested_accept = bool(len(nested_comparisons) >= 2 and all((bool(row['passes']) for row in nested_comparisons)))
            nested_diagnostics.update({'triggered': True, 'accepted': bool(nested_accept)})
            if nested_accept:
                final_row = nested_row
                final_candidate_fits = nested_fits
        except Exception as exc:
            nested_diagnostics['skipped_reason'] = 'nested_state_support_evaluation_failed'
    else:
        nested_diagnostics['skipped_reason'] = 'no_deletable_link_or_fewer_than_two_common_horizons'
    initialization = np.asarray(final_candidate_fits.get(refit_horizon, challenger_item)[3]['coefficients'], float)
    try:
        all_fit = engine._latent_block_candidate_flow_fit(final_row['terms'], initialization, final_row['mask'], trajectories, float(dt), int(dimension), block_steps=int(refit_horizon), max_substep=0.02, max_nfev=60, stability_bounded=True)
    except Exception as exc:
        diagnostics['skipped_reason'] = 'all_span_middle_horizon_refit_failed'
        return (dict(incumbent), diagnostics)
    final_coefficients = np.asarray(all_fit['coefficients'], float).copy()
    final_coefficients[np.abs(final_coefficients) < engine.COEF_TOL] = 0.0
    out = dict(incumbent)
    out['terms'] = list(final_row['terms'])
    out['C'] = final_coefficients
    out['C_full'] = final_coefficients.copy()
    out['tag'] = str(out.get('tag', 'candidate')) + '_generic_joint_multihorizon'
    out['flow_integral_refit'] = True
    out['flow_integral_refit_source'] = np.asarray(flow_source, float)
    diagnostics['accepted'] = True
    return (out, diagnostics)

def install(engine):
    if getattr(engine, '_GENERIC_JOINT_MULTIHORIZON_INSTALLED', False):
        return engine
    scipy_least_squares = engine.least_squares

    def one_dimensional_trust_region_fallback(*args, **kwargs):
        try:
            return scipy_least_squares(*args, **kwargs)
        except IndexError:
            if kwargs.get('method') != 'trf':
                raise
            retry = dict(kwargs)
            retry['method'] = 'dogbox'
            return scipy_least_squares(*args, **retry)
    original = engine.koopman_candidate_flow_challenge_operator_generic
    engine._GENERIC_JOINT_MULTIHORIZON_PREDECESSOR = original

    def extended(incumbent, candidates, flow_source, x_valid, dt, dimension):
        engine.least_squares = one_dimensional_trust_region_fallback
        try:
            (numerical_out, numerical_diagnostics) = _numerically_closed_same_support_refit(engine, incumbent, flow_source, x_valid, float(dt), int(dimension))
        except Exception as exc:
            numerical_out = dict(incumbent)
            numerical_diagnostics = {'triggered': True, 'accepted': False, 'skipped_reason': 'numerical_same_support_exception'}
        finally:
            engine.least_squares = scipy_least_squares
        if numerical_diagnostics.get('accepted', False):
            diagnostics = {'triggered': True, 'accepted': True, 'generic_joint_witness_multihorizon': {'triggered': False, 'accepted': False, 'skipped_reason': 'incumbent_same_support_reached_numerical_flow_resolution'}}
            return (numerical_out, diagnostics)
        predecessor_token = (id(incumbent), id(candidates), id(flow_source), id(x_valid), float(dt), int(dimension))
        predecessor_cache = getattr(engine, '_GENERIC_JOINT_ONE_SHOT_PREDECESSOR_RESULT', None)
        if isinstance(predecessor_cache, dict) and predecessor_cache.get('token') == predecessor_token:
            (original_out, original_diagnostics) = predecessor_cache['result']
            delattr(engine, '_GENERIC_JOINT_ONE_SHOT_PREDECESSOR_RESULT')
        else:
            (original_out, original_diagnostics) = original(incumbent, candidates, flow_source, x_valid, dt, dimension)
        engine.least_squares = one_dimensional_trust_region_fallback
        guarded_out = dict(incumbent)
        try:
            try:
                (guarded_out, guard_diagnostics) = _guard_structural_switch(engine, incumbent, original_out, flow_source, x_valid, float(dt), int(dimension))
            except Exception as exc:
                guard_diagnostics = {'triggered': True, 'proposed_kept': False}
            if guard_diagnostics.get('proposed_kept', True):
                incumbent_state_fit_cache = guard_diagnostics.pop('_proposed_state_fit_cache', {})
                guard_diagnostics.pop('_baseline_state_fit_cache', None)
            else:
                incumbent_state_fit_cache = guard_diagnostics.pop('_baseline_state_fit_cache', {})
                guard_diagnostics.pop('_proposed_state_fit_cache', None)
            guard_comparisons = tuple(guard_diagnostics.get('common_horizon_comparisons', ()))
            guard_unanimous_accept = bool(guard_diagnostics.get('triggered', False) and len(guard_comparisons) >= 2 and all((bool(row.get('passes', False)) for row in guard_comparisons)))
            guard_unanimous_rollback = bool(guard_diagnostics.get('triggered', False) and len(guard_comparisons) >= 2 and (not any((bool(row.get('passes', False)) for row in guard_comparisons))))
            same_public_structure = bool(not guard_diagnostics.get('triggered', False) and guard_diagnostics.get('skipped_reason') == 'same_public_structure')
            guard_accept_foundational_resolution = False
            if guard_unanimous_accept:
                try:
                    guard_accept_foundational_resolution = bool(_generic_foundational_dag_resolution(guarded_out, int(dimension), observed_windows=flow_source))
                except Exception:
                    guard_accept_foundational_resolution = False
            if same_public_structure:
                out = dict(guarded_out)
                diagnostics = {'triggered': False, 'accepted': False, 'skipped_reason': 'frozen_flow_preserved_incumbent_public_structure'}
            elif guard_unanimous_accept and guard_accept_foundational_resolution or guard_unanimous_rollback:
                out = dict(guarded_out)
                diagnostics = {'triggered': False, 'accepted': False, 'skipped_reason': 'primary_heldout_multihorizon_unanimous_accept' if guard_unanimous_accept and guard_accept_foundational_resolution else 'primary_heldout_multihorizon_unanimous_rollback'}
            elif guard_unanimous_accept and (not guard_accept_foundational_resolution):
                out = dict(guarded_out)
                diagnostics = {'triggered': False, 'accepted': False, 'skipped_reason': 'unanimous_nonfoundational_switch_requires_narrow_multiroot_closure_before_broad_joint_search'}
            else:
                try:
                    (out, diagnostics) = _joint_challenge(engine, guarded_out, [original_out] + list(candidates), flow_source, x_valid, float(dt), int(dimension), incumbent_state_fit_cache=incumbent_state_fit_cache)
                except Exception as exc:
                    out = dict(guarded_out)
                    diagnostics = {'triggered': True, 'accepted': False, 'skipped_reason': 'extension_exception'}
        except ParetoKneeRequirementError:
            raise
        except BaseException as exc:
            if isinstance(exc, ComputeBudgetExceeded):
                raise
            out = dict(guarded_out)
            guard_diagnostics = {'triggered': True, 'proposed_kept': False}
            diagnostics = {'triggered': True, 'accepted': False, 'skipped_reason': 'extension_exception'}
        finally:
            engine.least_squares = scipy_least_squares
        combined = dict(original_diagnostics)
        combined['numerically_closed_same_support_refit'] = dict(numerical_diagnostics)
        combined['original_structural_switch_multihorizon_guard'] = dict(guard_diagnostics)
        combined['generic_joint_witness_multihorizon'] = dict(diagnostics)
        combined['accepted'] = bool(original_diagnostics.get('accepted', False) and guard_diagnostics.get('proposed_kept', True) or diagnostics.get('accepted', False))
        return (out, combined)
    engine.koopman_candidate_flow_challenge_operator_generic = extended
    engine._GENERIC_JOINT_MULTIHORIZON_INSTALLED = True
    return engine

def _support_key(engine, terms, mask):
    return tuple(((engine.term_structural_key(term), tuple((int(value) for value in mask[index]))) for (index, term) in enumerate(terms)))

def _public_item(engine, candidate, reference, dimension):
    (terms, coefficients, mask, key) = engine._public_flow_structure(candidate, reference, int(dimension))
    row = {'source': dict(candidate), 'terms': list(terms), 'coefficients': np.asarray(coefficients, float).copy(), 'mask': np.asarray(mask, bool).copy(), 'parameter_count': int(np.count_nonzero(mask)), 'complexity': float(engine.candidate_structural_cost({'terms': list(terms), 'C': np.asarray(coefficients, float)}, reference)), 'key': key}
    return (float('nan'), float('nan'), row, {'coefficients': np.asarray(coefficients, float).copy()})

def _signed_coordinate_cycle(dimension):
    dimension = int(dimension)
    transform = np.zeros((dimension, dimension), float)
    for input_index in range(dimension - 1):
        transform[input_index + 1, input_index] = 1.0
    transform[0, dimension - 1] = -1.0
    return transform

def _orthogonal_plane_pairs(dimension):
    return tuple((first, second) for first in range(int(dimension)) for second in range(first + 1, int(dimension)))

def _right_plane_rotation(values, first, second, cosine, coordinate_axis=1):
    source = np.asarray(values, float)
    rotated = source.copy()
    first_slice = [slice(None)] * source.ndim
    second_slice = [slice(None)] * source.ndim
    first_slice[int(coordinate_axis)] = int(first)
    second_slice[int(coordinate_axis)] = int(second)
    first_slice = tuple(first_slice)
    second_slice = tuple(second_slice)
    first_values = np.asarray(source[first_slice], float)
    second_values = np.asarray(source[second_slice], float)
    rotated[first_slice] = float(cosine) * (first_values + second_values)
    rotated[second_slice] = float(cosine) * (-first_values + second_values)
    return rotated

def _plane_rotation_matrix(dimension, first, second, cosine):
    transform = np.eye(int(dimension), dtype=float)
    transform[int(first), int(first)] = float(cosine)
    transform[int(first), int(second)] = -float(cosine)
    transform[int(second), int(first)] = float(cosine)
    transform[int(second), int(second)] = float(cosine)
    return transform

def _closed_signed_orbits(engine, terms, parameter_rows, parameter_outputs, states, dimension):
    transform = _signed_coordinate_cycle(int(dimension))
    transformed_states = np.asarray(states, float) @ transform
    ordinary_values = engine.feature_uncached(states, terms)
    transformed_values = engine.feature_uncached(transformed_states, terms)
    lookup = {(int(row), int(output)): int(index) for (index, (row, output)) in enumerate(zip(parameter_rows, parameter_outputs))}
    tolerance = float(128.0 * np.finfo(float).eps * max(1, int(states.shape[0]), int(len(terms))))
    mapping = {}
    match_errors = []
    for (parameter_index, (row_index, output_index)) in enumerate(zip(parameter_rows, parameter_outputs)):
        output_column = transform[:, int(output_index)]
        transformed_output = int(np.argmax(np.abs(output_column)))
        output_sign = float(output_column[transformed_output])
        target = np.asarray(transformed_values[:, int(row_index)], float)
        target_norm = max(float(np.linalg.norm(target)), 1.0)
        matches = []
        for candidate_row in range(len(terms)):
            candidate_parameter = lookup.get((int(candidate_row), int(transformed_output)))
            if candidate_parameter is None:
                continue
            values = np.asarray(ordinary_values[:, candidate_row], float)
            plus_error = float(np.linalg.norm(target - values)) / target_norm
            minus_error = float(np.linalg.norm(target + values)) / target_norm
            if plus_error <= minus_error:
                (error, scalar_sign) = (plus_error, 1.0)
            else:
                (error, scalar_sign) = (minus_error, -1.0)
            matches.append((float(error), float(engine.operator_complexity(terms[candidate_row])), int(candidate_parameter), float(scalar_sign)))
        if not matches:
            continue
        best = min(matches)
        if float(best[0]) <= tolerance:
            mapping[int(parameter_index)] = (int(best[2]), float(output_sign * best[3]))
            match_errors.append(float(best[0]))
    order = 2 * int(dimension)
    catalog = {}
    for start in sorted(mapping):
        members = {int(start): 1.0}
        current = int(start)
        consistent = True
        for _ in range(order):
            edge = mapping.get(current)
            if edge is None:
                consistent = False
                break
            (target_index, multiplier) = edge
            expected = float(members[current] * multiplier)
            if target_index in members:
                if abs(float(members[target_index]) - expected) > tolerance:
                    consistent = False
                current = int(target_index)
                break
            members[int(target_index)] = expected
            current = int(target_index)
        if not consistent or current != int(start):
            continue
        anchor = min(members)
        scale = float(members[anchor])
        normalized = tuple(sorted(((int(index), float(value / scale)) for (index, value) in members.items())))
        catalog.setdefault(tuple((index for (index, _) in normalized)), normalized)
    groups = list(catalog.values())
    return (groups, {'signed_coordinate_cycle': transform.tolist(), 'cycle_order': int(order), 'matching_tolerance': float(tolerance), 'matched_parameter_count': int(len(mapping)), 'closed_orbit_count': int(len(groups)), 'maximum_match_error': float(max(match_errors, default=0.0))})

def _orthogonal_sparse_group_components(engine, terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, first, second, cosine):
    transformed_terms = engine.feature_uncached(_right_plane_rotation(states, first, second, cosine), terms)
    transformed_groups = []
    for group in groups:
        components = {}
        for (parameter_index, multiplier) in group:
            row_index = parameter_rows[int(parameter_index)]
            output_index = int(parameter_outputs[int(parameter_index)])
            values = float(multiplier) * transformed_terms[:, row_index]
            components[output_index] = values if output_index not in components else components[output_index] + values
        transformed_groups.append(components)
    expected_groups = []
    residual_groups = []
    for (transformed, ordinary) in zip(transformed_groups, ordinary_groups):
        expected = {int(output): values for (output, values) in ordinary.items() if int(output) not in (int(first), int(second))}
        if int(first) in ordinary or int(second) in ordinary:
            first_values = ordinary.get(int(first), 0.0)
            second_values = ordinary.get(int(second), 0.0)
            expected[int(first)] = float(cosine) * (first_values + second_values)
            expected[int(second)] = float(cosine) * (-first_values + second_values)
        residual = {}
        for output in set(transformed).union(expected):
            values = transformed.get(output, 0.0) - expected.get(output, 0.0)
            if np.ndim(values) > 0:
                residual[int(output)] = np.asarray(values, float)
        expected_groups.append(expected)
        residual_groups.append(residual)
    return (transformed_groups, expected_groups, residual_groups)

def _orthogonal_sparse_group_library(ordinary_terms, groups, parameter_rows, parameter_outputs):
    ordinary_groups = []
    for group in groups:
        components = {}
        for (parameter_index, multiplier) in group:
            row_index = parameter_rows[int(parameter_index)]
            output_index = int(parameter_outputs[int(parameter_index)])
            values = float(multiplier) * ordinary_terms[:, row_index]
            components[output_index] = values if output_index not in components else components[output_index] + values
        ordinary_groups.append(components)
    return tuple(ordinary_groups)

def _orthogonal_sparse_dot(first, second):
    return float(sum((np.asarray(values, float) @ np.asarray(second[output], float) for (output, values) in first.items() if output in second), 0.0))

def _orthogonal_sparse_squares(fields):
    values = []
    owners = []
    for (field_index, field) in enumerate(fields):
        for component in field.values():
            values.append(np.asarray(component, float))
            owners.append(int(field_index))
    squares = np.zeros(len(fields), float)
    if values:
        matrix = np.column_stack(values)
        component_squares = np.einsum('ij,ij->j', matrix, matrix, optimize=True)
        np.add.at(squares, np.asarray(owners, int), component_squares)
    return squares

def _orthogonal_sparse_gram(fields):
    gram = np.zeros((len(fields), len(fields)), float)
    output_entries = {}
    for (field_index, field) in enumerate(fields):
        for (output_index, values) in field.items():
            output_entries.setdefault(int(output_index), []).append((int(field_index), np.asarray(values, float)))
    for entries in output_entries.values():
        indices = np.asarray([entry[0] for entry in entries], int)
        matrix = np.column_stack([entry[1] for entry in entries])
        gram[np.ix_(indices, indices)] += matrix.T @ matrix
    return gram

def _orthogonal_sparse_combination_square(first, second, first_coefficient, second_coefficient):
    square = 0.0
    for output in set(first).union(second):
        first_values = first.get(output, 0.0)
        second_values = second.get(output, 0.0)
        combined = float(first_coefficient) * first_values + float(second_coefficient) * second_values
        if np.ndim(combined) > 0:
            square += float(np.asarray(combined, float) @ np.asarray(combined, float))
    return float(square)

def _orthogonal_parallel_workers(task_count):
    return _compute_worker_limit(task_count)

def _orthogonal_process_initializer(common_state, mode, payload):
    global _ORTHOGONAL_PARALLEL_STATE
    _ORTHOGONAL_PARALLEL_STATE = (common_state, str(mode), payload)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1, user_api='blas')
    except ImportError:
        pass

def _orthogonal_process_worker(task):
    if _ORTHOGONAL_PARALLEL_STATE is None:
        raise RuntimeError('orthogonal parallel worker was not initialized')
    (common_state, mode, payload) = _ORTHOGONAL_PARALLEL_STATE
    (terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, cosine, dimension) = common_state
    if mode == 'constraint_gram_batch':
        gram = np.zeros((len(groups), len(groups)), float)
        for (first, second) in task:
            (_, _, residual) = _orthogonal_sparse_group_components(sys.modules[__name__], terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, first, second, cosine)
            gram += _orthogonal_sparse_gram(residual)
        return gram
    if mode == 'projected_error_batch':
        (projected_coefficients, ordinary_field) = payload
        maximum_error = 0.0
        for (first, second) in task:
            transformed_field = feature_uncached(_right_plane_rotation(states, first, second, cosine), terms) @ projected_coefficients
            expected_field = _right_plane_rotation(ordinary_field, first, second, cosine, coordinate_axis=1)
            denominator = max(float(np.linalg.norm(transformed_field)), float(np.linalg.norm(expected_field)), np.finfo(float).tiny)
            maximum_error = max(maximum_error, float(np.linalg.norm(transformed_field - expected_field) / denominator))
        return float(maximum_error)
    if mode == 'pair_statistics':
        (transform_index, (first, second)) = task
    else:
        (first, second) = task
    (transformed, expected, residual) = _orthogonal_sparse_group_components(sys.modules[__name__], terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, first, second, cosine)
    if mode == 'single_errors':
        numerator = np.sqrt(np.maximum(_orthogonal_sparse_squares(residual), 0.0))
        expected_norm = np.sqrt(np.maximum(_orthogonal_sparse_squares(expected), 0.0))
        observed_norm = np.sqrt(np.maximum(_orthogonal_sparse_squares(transformed), 0.0))
        return numerator / np.maximum(np.maximum(expected_norm, observed_norm), np.finfo(float).tiny)
    if mode == 'pair_statistics':
        (screening_transform_indices, screening_state_indices, screening_output_indices) = payload
        screen = None
        if int(transform_index) in screening_transform_indices:
            screen = np.zeros((len(screening_state_indices), len(groups)), float)
            for (group_index, components) in enumerate(residual):
                for (output_index, values) in components.items():
                    positions = np.flatnonzero(screening_output_indices == int(output_index))
                    if len(positions):
                        screen[positions, group_index] = values[screening_state_indices[positions]]
        return (_orthogonal_sparse_squares(residual), screen)
    if mode == 'pair_r_factors':
        (surviving_pairs, column_norms) = payload
        local_factors = []
        for (_, _, first_group, second_group) in surviving_pairs:
            first_field = residual[int(first_group)]
            second_field = residual[int(second_group)]
            blocks = []
            for output_index in sorted(set(first_field).union(second_field)):
                first_values = first_field.get(output_index)
                second_values = second_field.get(output_index)
                if first_values is None:
                    first_values = np.zeros_like(second_values)
                if second_values is None:
                    second_values = np.zeros_like(first_values)
                blocks.append(np.column_stack((first_values / column_norms[int(first_group)], second_values / column_norms[int(second_group)])))
            local_factors.append(np.asarray(np.linalg.qr(np.vstack(blocks), mode='r'), float))
        return tuple(local_factors)
    if mode == 'candidate_errors':
        errors = []
        for candidate in payload:
            (first_group, second_group) = candidate['group_indices']
            (first_coefficient, second_coefficient) = candidate['group_coefficients']
            numerator = math.sqrt(max(0.0, _orthogonal_sparse_combination_square(residual[int(first_group)], residual[int(second_group)], first_coefficient, second_coefficient)))
            observed_norm = math.sqrt(max(0.0, _orthogonal_sparse_combination_square(transformed[int(first_group)], transformed[int(second_group)], first_coefficient, second_coefficient)))
            expected_norm = math.sqrt(max(0.0, _orthogonal_sparse_combination_square(expected[int(first_group)], expected[int(second_group)], first_coefficient, second_coefficient)))
            errors.append(float(numerator / max(observed_norm, expected_norm, np.finfo(float).tiny)))
        return np.asarray(errors, float)
    raise ValueError(f'unknown orthogonal worker mode: {mode}')

def _orthogonal_process_results(common_state, mode, payload, tasks, workers):
    try:
        bundle = {'common_state': common_state, 'payload': payload}
        return _compute_ordered_map('orthogonal', str(mode), tasks, bundle, int(workers))
    except Exception:
        return None

def _orthogonally_equivariant_single_groups(engine, terms, groups, parameter_rows, parameter_outputs, states, dimension):
    states = np.asarray(states, float)
    dimension = int(dimension)
    ordinary_terms = engine.feature_uncached(states, terms)
    ordinary_groups = _orthogonal_sparse_group_library(ordinary_terms, groups, parameter_rows, parameter_outputs)
    cosine = float(math.sqrt(0.5))
    transform_pairs = _orthogonal_plane_pairs(dimension)
    tolerance = float(512.0 * np.finfo(float).eps * max(1, int(states.shape[0]), len(terms), len(groups)))
    rows = []
    if not transform_pairs:
        return (tuple(), {'transform_count': 0, 'relative_tolerance': float(tolerance), 'candidate_count': 0})
    nonlinear_groups = []
    maximum_errors = np.zeros(len(groups), float)
    for (group_index, group) in enumerate(groups):
        nonlinear_groups.append(bool(any((engine.affine_form(terms[parameter_rows[int(parameter_index)]]) is None for (parameter_index, _) in group))))
    def transform_errors(transform_pair):
        (first, second) = transform_pair
        (transformed, expected, residual) = _orthogonal_sparse_group_components(engine, terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, first, second, cosine)
        numerator = np.sqrt(np.maximum(_orthogonal_sparse_squares(residual), 0.0))
        expected_norm = np.sqrt(np.maximum(_orthogonal_sparse_squares(expected), 0.0))
        observed_norm = np.sqrt(np.maximum(_orthogonal_sparse_squares(transformed), 0.0))
        denominator = np.maximum(np.maximum(expected_norm, observed_norm), np.finfo(float).tiny)
        return numerator / denominator
    workers = _orthogonal_parallel_workers(len(transform_pairs))
    if workers == 1:
        error_rows = map(transform_errors, transform_pairs)
        for errors in error_rows:
            maximum_errors = np.maximum(maximum_errors, errors)
    else:
        common_state = (terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, cosine, dimension)
        process_rows = _orthogonal_process_results(common_state, 'single_errors', None, transform_pairs, workers)
        if process_rows is not None:
            for errors in process_rows:
                maximum_errors = np.maximum(maximum_errors, errors)
        else:
            from concurrent.futures import ThreadPoolExecutor
            try:
                from threadpoolctl import threadpool_limits
            except ImportError:
                from contextlib import nullcontext
                threadpool_limits = lambda **_: nullcontext()
            with threadpool_limits(limits=1, user_api='blas'):
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    for errors in executor.map(transform_errors, transform_pairs):
                        maximum_errors = np.maximum(maximum_errors, errors)
    for (group_index, group) in enumerate(groups):
        if not nonlinear_groups[int(group_index)]:
            continue
        maximum_error = float(maximum_errors[int(group_index)])
        if maximum_error > tolerance:
            continue
        group_terms = [terms[parameter_rows[int(parameter_index)]] for (parameter_index, _) in group]
        rows.append({'group_index': int(group_index), 'member_count': int(len(group)), 'maximum_relative_equivariance_error': float(maximum_error), 'structural_complexity': float(max((engine.operator_complexity(term) for term in group_terms))), 'members': tuple(({'term': str(terms[parameter_rows[int(parameter_index)]].name), 'output': int(parameter_outputs[int(parameter_index)]), 'multiplier': float(multiplier)} for (parameter_index, multiplier) in group))})
    rows.sort(key=lambda row: (int(row['member_count']), float(row['structural_complexity']), float(row['maximum_relative_equivariance_error']), int(row['group_index'])))
    return (tuple(rows), {'transform_count': int(len(transform_pairs)), 'relative_tolerance': float(tolerance), 'candidate_count': int(len(rows))})

def _project_item_to_orthogonal_equivariance(engine, item, states, dimension):
    (_, _, row, fitted) = item
    states = np.asarray(states, float)
    dimension = int(dimension)
    terms = list(row['terms'])
    mask = np.asarray(row['mask'], bool)
    coefficients = np.asarray(fitted['coefficients'], float).copy()
    active = [(int(term_index), int(output_index)) for term_index in range(min(len(terms), mask.shape[0])) for output_index in range(dimension) if output_index < mask.shape[1] and bool(mask[term_index, output_index])]
    if not active:
        raise ValueError('no active coefficient for equivariant projection')
    ordinary = engine.feature_uncached(states, terms)
    cosine = float(math.sqrt(0.5))
    transform_pairs = _orthogonal_plane_pairs(dimension)
    if not transform_pairs:
        raise ValueError('orthogonal projection requires multiple states')
    if dimension >= 8:
        active_groups = tuple(((parameter_index, 1.0),) for parameter_index in range(len(active)))
        active_rows = tuple((term_index for (term_index, _) in active))
        active_outputs = tuple((output_index for (_, output_index) in active))
        ordinary_groups = _orthogonal_sparse_group_library(ordinary, active_groups, active_rows, active_outputs)
        workers = _orthogonal_parallel_workers(len(transform_pairs))
        batch_size = max(1, int(math.ceil(len(transform_pairs) / max(1, workers * 8))))
        transform_batches = tuple(tuple(transform_pairs[start:start + batch_size]) for start in range(0, len(transform_pairs), batch_size))
        common_state = (terms, active_groups, active_rows, active_outputs, states, ordinary_groups, cosine, dimension)
        gram_rows = _orthogonal_process_results(common_state, 'constraint_gram_batch', None, transform_batches, workers) if workers > 1 else None
        if gram_rows is None:
            constraint_gram = np.zeros((len(active), len(active)), float)
            for transform_batch in transform_batches:
                for (first, second) in transform_batch:
                    (_, _, residual) = _orthogonal_sparse_group_components(engine, terms, active_groups, active_rows, active_outputs, states, ordinary_groups, first, second, cosine)
                    constraint_gram += _orthogonal_sparse_gram(residual)
        else:
            constraint_gram = np.zeros((len(active), len(active)), float)
            for gram in gram_rows:
                constraint_gram += np.asarray(gram, float)
        column_scale = np.sqrt(np.maximum(np.diag(constraint_gram), 0.0))
        ordinary_scale = np.asarray([max(float(np.linalg.norm(ordinary[:, term_index])), np.finfo(float).tiny) for (term_index, _) in active], float)
        column_scale = np.maximum(column_scale, ordinary_scale)
        scaled_gram = constraint_gram / column_scale[:, None] / column_scale[None, :]
        scaled_gram = 0.5 * (scaled_gram + scaled_gram.T)
        (eigenvalues, eigenvectors) = np.linalg.eigh(scaled_gram)
        order = np.argsort(eigenvalues)[::-1]
        singular_values = np.sqrt(np.maximum(np.asarray(eigenvalues[order], float), 0.0))
        right_columns = np.asarray(eigenvectors[:, order], float)
        largest = float(max(singular_values, default=0.0))
        constraint_row_count = int(len(transform_pairs) * states.shape[0] * dimension)
        rank_tolerance = float(max(constraint_row_count, len(active)) * np.finfo(float).eps * max(1.0, largest) * 64.0)
        rank = int(np.sum(singular_values > rank_tolerance))
        nullspace = right_columns[:, rank:]
        if nullspace.shape[1] <= 0:
            raise ValueError('equivariant coefficient nullspace is empty')
        parameter = np.asarray([coefficients[term_index, output_index] for (term_index, output_index) in active], float)
        scaled_parameter = parameter * column_scale
        projected_scaled = nullspace @ (nullspace.T @ scaled_parameter)
        projected = projected_scaled / column_scale
        projected_coefficients = np.zeros_like(coefficients)
        for (value, (term_index, output_index)) in zip(projected, active):
            projected_coefficients[term_index, output_index] = float(value)
        projected_coefficients[np.abs(projected_coefficients) < engine.COEF_TOL] = 0.0
        ordinary_field = ordinary @ projected_coefficients
        error_rows = _orthogonal_process_results(common_state, 'projected_error_batch', (projected_coefficients, ordinary_field), transform_batches, workers) if workers > 1 else None
        if error_rows is None:
            relative_errors = []
            for (first, second) in transform_pairs:
                transformed_field = engine.feature_uncached(_right_plane_rotation(states, first, second, cosine), terms) @ projected_coefficients
                expected_field = _right_plane_rotation(ordinary_field, first, second, cosine, coordinate_axis=1)
                denominator = max(float(np.linalg.norm(transformed_field)), float(np.linalg.norm(expected_field)), np.finfo(float).tiny)
                relative_errors.append(float(np.linalg.norm(transformed_field - expected_field) / denominator))
            maximum_error = float(max(relative_errors, default=float('inf')))
        else:
            maximum_error = float(max(error_rows, default=float('inf')))
        representation_tolerance = float(4096.0 * np.finfo(float).eps * max(1, states.shape[0], len(terms), len(active)))
        if not np.isfinite(maximum_error) or maximum_error > representation_tolerance:
            raise ValueError(f'projected vector field is not numerically equivariant: {maximum_error} > {representation_tolerance}')
        projected_fit = dict(fitted)
        projected_fit['coefficients'] = projected_coefficients
        projected_item = (float(item[0]), float(item[1]), dict(row), projected_fit)
        return (projected_item, {'active_parameter_count': int(len(active)), 'constraint_rank': int(rank), 'equivariant_parameter_dimension': int(nullspace.shape[1]), 'rank_tolerance': float(rank_tolerance), 'maximum_relative_equivariance_error': float(maximum_error), 'representation_tolerance': float(representation_tolerance), 'uses_transition_targets': False})
    def constraint_block(first, second):
        transform = _plane_rotation_matrix(dimension, first, second, cosine)
        transformed = engine.feature_uncached(_right_plane_rotation(states, first, second, cosine), terms)
        block = np.zeros((states.shape[0], dimension, len(active)), float)
        for (parameter_index, (term_index, output_index)) in enumerate(active):
            block[:, output_index, parameter_index] += transformed[:, term_index]
            for target_output in range(dimension):
                block[:, target_output, parameter_index] -= ordinary[:, term_index] * float(transform[output_index, target_output])
        return block.reshape(-1, len(active))
    column_square_sums = np.zeros(len(active), float)
    for (first, second) in transform_pairs:
        flattened = constraint_block(first, second)
        column_square_sums += np.einsum('ij,ij->j', flattened, flattened, optimize=True)
    column_scale = np.sqrt(np.maximum(column_square_sums, 0.0))
    ordinary_scale = np.asarray([max(float(np.linalg.norm(ordinary[:, term_index])), np.finfo(float).tiny) for (term_index, _) in active], float)
    column_scale = np.maximum(column_scale, ordinary_scale)
    r_factor = None
    for (first, second) in transform_pairs:
        scaled_block = constraint_block(first, second) / column_scale[None, :]
        local_r = np.asarray(np.linalg.qr(scaled_block, mode='r'), float)
        r_factor = local_r if r_factor is None else np.asarray(np.linalg.qr(np.vstack((r_factor, local_r)), mode='r'), float)
    (_, singular_values, right) = _compute_right_svd(r_factor)
    largest = float(max(singular_values, default=0.0))
    constraint_row_count = int(len(transform_pairs) * states.shape[0] * dimension)
    rank_tolerance = float(max(constraint_row_count, len(active)) * np.finfo(float).eps * max(1.0, largest) * 64.0)
    rank = int(np.sum(singular_values > rank_tolerance))
    nullspace = np.asarray(right[rank:, :], float).T
    if nullspace.shape[1] <= 0:
        raise ValueError('equivariant coefficient nullspace is empty')
    parameter = np.asarray([coefficients[term_index, output_index] for (term_index, output_index) in active], float)
    scaled_parameter = parameter * column_scale
    projected_scaled = nullspace @ (nullspace.T @ scaled_parameter)
    projected = projected_scaled / column_scale
    projected_coefficients = np.zeros_like(coefficients)
    for (value, (term_index, output_index)) in zip(projected, active):
        projected_coefficients[term_index, output_index] = float(value)
    projected_coefficients[np.abs(projected_coefficients) < engine.COEF_TOL] = 0.0
    ordinary_field = ordinary @ projected_coefficients
    relative_errors = []
    for (first, second) in transform_pairs:
        transformed_field = engine.feature_uncached(_right_plane_rotation(states, first, second, cosine), terms) @ projected_coefficients
        expected_field = _right_plane_rotation(ordinary_field, first, second, cosine, coordinate_axis=1)
        denominator = max(float(np.linalg.norm(transformed_field)), float(np.linalg.norm(expected_field)), np.finfo(float).tiny)
        relative_errors.append(float(np.linalg.norm(transformed_field - expected_field) / denominator))
    maximum_error = float(max(relative_errors, default=float('inf')))
    representation_tolerance = float(4096.0 * np.finfo(float).eps * max(1, states.shape[0], len(terms), len(active)))
    if not np.isfinite(maximum_error) or maximum_error > representation_tolerance:
        raise ValueError(f'projected vector field is not numerically equivariant: {maximum_error} > {representation_tolerance}')
    projected_fit = dict(fitted)
    projected_fit['coefficients'] = projected_coefficients
    projected_item = (float(item[0]), float(item[1]), dict(row), projected_fit)
    return (projected_item, {'active_parameter_count': int(len(active)), 'constraint_rank': int(rank), 'equivariant_parameter_dimension': int(nullspace.shape[1]), 'rank_tolerance': float(rank_tolerance), 'maximum_relative_equivariance_error': float(maximum_error), 'representation_tolerance': float(representation_tolerance), 'uses_transition_targets': False})

def _orthogonally_equivariant_pair_groups(engine, terms, groups, parameter_rows, parameter_outputs, states, dimension, single_group_indices=()):
    states = np.asarray(states, float)
    dimension = int(dimension)
    single_group_indices = {int(value) for value in single_group_indices}
    ordinary_terms = engine.feature_uncached(states, terms)
    ordinary_groups = _orthogonal_sparse_group_library(ordinary_terms, groups, parameter_rows, parameter_outputs)
    cosine = float(math.sqrt(0.5))
    transform_pairs = _orthogonal_plane_pairs(dimension)
    if not transform_pairs or len(groups) < 2:
        return (tuple(), {'pair_count_tested': 0, 'candidate_count': 0})
    column_square_sums = np.zeros(len(groups), float)
    screening_blocks = []
    screening_transform_indices = set(np.linspace(0, len(transform_pairs) - 1, num=min(32, len(transform_pairs)), dtype=int).tolist())
    screening_row_indices = np.linspace(0, states.shape[0] * dimension - 1, num=min(64, states.shape[0] * dimension), dtype=int)
    screening_state_indices = screening_row_indices // dimension
    screening_output_indices = screening_row_indices % dimension
    def transform_statistics(task):
        (transform_index, (first, second)) = task
        (_, _, residual) = _orthogonal_sparse_group_components(engine, terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, first, second, cosine)
        screen = None
        if transform_index in screening_transform_indices:
            screen = np.zeros((len(screening_row_indices), len(groups)), float)
            for (group_index, components) in enumerate(residual):
                for (output_index, values) in components.items():
                    positions = np.flatnonzero(screening_output_indices == int(output_index))
                    if len(positions):
                        screen[positions, group_index] = values[screening_state_indices[positions]]
        return (_orthogonal_sparse_squares(residual), screen)
    indexed_transforms = tuple(enumerate(transform_pairs))
    workers = _orthogonal_parallel_workers(len(indexed_transforms))
    common_state = (terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, cosine, dimension)
    if workers == 1:
        statistic_rows = map(transform_statistics, indexed_transforms)
        for (squares, screen) in statistic_rows:
            column_square_sums += squares
            if screen is not None:
                screening_blocks.append(screen)
    else:
        process_rows = _orthogonal_process_results(common_state, 'pair_statistics', (screening_transform_indices, screening_state_indices, screening_output_indices), indexed_transforms, workers)
        if process_rows is not None:
            for (squares, screen) in process_rows:
                column_square_sums += squares
                if screen is not None:
                    screening_blocks.append(screen)
        else:
            from concurrent.futures import ThreadPoolExecutor
            try:
                from threadpoolctl import threadpool_limits
            except ImportError:
                from contextlib import nullcontext
                threadpool_limits = lambda **_: nullcontext()
            with threadpool_limits(limits=1, user_api='blas'):
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    for (squares, screen) in executor.map(transform_statistics, indexed_transforms):
                        column_square_sums += squares
                        if screen is not None:
                            screening_blocks.append(screen)
    column_norms = np.sqrt(np.maximum(column_square_sums, 0.0))
    ordinary_norm = float(math.sqrt(max(0.0, float(np.sum(_orthogonal_sparse_squares(ordinary_groups))))))
    absolute_floor = float(512.0 * np.finfo(float).eps * max(1, states.shape[0], len(terms), len(groups)) * max(1.0, ordinary_norm))
    relative_tolerance = float(512.0 * np.finfo(float).eps * max(1, states.shape[0], len(terms), len(groups)))
    eligible = [int(index) for index in range(len(groups)) if int(index) not in single_group_indices and column_norms[int(index)] > absolute_floor]
    if len(eligible) < 2:
        return (tuple(), {'pair_count_tested': 0, 'candidate_count': 0, 'relative_tolerance': float(relative_tolerance), 'absolute_zero_column_floor': float(absolute_floor), 'uses_transition_targets': False})
    eligible_indices = np.asarray(eligible, int)
    eligible_norms = column_norms[eligible_indices]
    screening_rows = np.vstack(screening_blocks)
    normalized_screen = np.asarray(screening_rows[:, eligible_indices] / eligible_norms[None, :], float)
    screen_tolerance = float(math.sqrt(2.0) * relative_tolerance + 256.0 * np.finfo(float).eps * max(normalized_screen.shape))
    projection_screen_tolerance = float(math.sqrt(2.0) * screen_tolerance + 64.0 * np.finfo(float).eps * math.sqrt(max(1, normalized_screen.shape[0])))
    surviving_pairs = []
    tested = 0
    for first_position, first in enumerate(eligible):
        for second_position in range(first_position + 1, len(eligible)):
            second = int(eligible[second_position])
            tested += 1
            first_column = normalized_screen[:, first_position]
            second_column = normalized_screen[:, second_position]
            first_square = float(first_column @ first_column)
            second_square = float(second_column @ second_column)
            if first_square <= np.finfo(float).tiny or second_square <= np.finfo(float).tiny:
                minimum_projection_residual = 0.0
            else:
                cross = float(first_column @ second_column)
                first_residual = float(np.linalg.norm(first_column - (cross / second_square) * second_column))
                second_residual = float(np.linalg.norm(second_column - (cross / first_square) * first_column))
                minimum_projection_residual = min(first_residual, second_residual)
            if minimum_projection_residual <= projection_screen_tolerance:
                surviving_pairs.append((int(first_position), int(second_position), int(first), int(second)))
    if not surviving_pairs:
        return (tuple(), {'pair_count_tested': int(tested), 'candidate_count': 0, 'relative_tolerance': float(relative_tolerance), 'absolute_zero_column_floor': float(absolute_floor), 'uses_transition_targets': False})
    pair_r_factors = [None for _ in surviving_pairs]
    def transform_pair_r_factors(transform_pair):
        (first, second) = transform_pair
        (_, _, residual) = _orthogonal_sparse_group_components(engine, terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, first, second, cosine)
        local_factors = []
        for (_, _, first_group, second_group) in surviving_pairs:
            first_field = residual[int(first_group)]
            second_field = residual[int(second_group)]
            output_indices = sorted(set(first_field).union(second_field))
            blocks = []
            for output_index in output_indices:
                first_values = first_field.get(output_index)
                second_values = second_field.get(output_index)
                if first_values is None:
                    first_values = np.zeros_like(second_values)
                if second_values is None:
                    second_values = np.zeros_like(first_values)
                blocks.append(np.column_stack((first_values / column_norms[int(first_group)], second_values / column_norms[int(second_group)])))
            scaled_pair = np.vstack(blocks)
            local_factors.append(np.asarray(np.linalg.qr(scaled_pair, mode='r'), float))
        return tuple(local_factors)
    if workers == 1:
        factor_rows = map(transform_pair_r_factors, transform_pairs)
        for local_factors in factor_rows:
            for pair_number, local_r in enumerate(local_factors):
                old_r = pair_r_factors[int(pair_number)]
                pair_r_factors[int(pair_number)] = local_r if old_r is None else np.asarray(np.linalg.qr(np.vstack((old_r, local_r)), mode='r'), float)
    else:
        process_rows = _orthogonal_process_results(common_state, 'pair_r_factors', (surviving_pairs, column_norms), transform_pairs, workers)
        if process_rows is not None:
            for local_factors in process_rows:
                for pair_number, local_r in enumerate(local_factors):
                    old_r = pair_r_factors[int(pair_number)]
                    pair_r_factors[int(pair_number)] = local_r if old_r is None else np.asarray(np.linalg.qr(np.vstack((old_r, local_r)), mode='r'), float)
        else:
            from concurrent.futures import ThreadPoolExecutor
            try:
                from threadpoolctl import threadpool_limits
            except ImportError:
                from contextlib import nullcontext
                threadpool_limits = lambda **_: nullcontext()
            with threadpool_limits(limits=1, user_api='blas'):
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    for local_factors in executor.map(transform_pair_r_factors, transform_pairs):
                        for pair_number, local_r in enumerate(local_factors):
                            old_r = pair_r_factors[int(pair_number)]
                            pair_r_factors[int(pair_number)] = local_r if old_r is None else np.asarray(np.linalg.qr(np.vstack((old_r, local_r)), mode='r'), float)
    provisional = []
    for (pair_number, (first_position, second_position, first, second)) in enumerate(surviving_pairs):
        pair_indices = np.asarray((first, second), int)
        pair = np.asarray(pair_r_factors[int(pair_number)], float)
        (_, singular_values, right) = np.linalg.svd(pair, full_matrices=False)
        if len(singular_values) < 2:
            continue
        relative_singular = float(singular_values[-1] / max(float(singular_values[0]), np.finfo(float).tiny))
        if relative_singular > relative_tolerance:
            continue
        normalized_coefficients = np.asarray(right[-1], float)
        coefficients = normalized_coefficients / column_norms[pair_indices]
        coefficient_scale = float(np.max(np.abs(coefficients)))
        if not np.isfinite(coefficient_scale) or coefficient_scale <= 0.0:
            continue
        coefficients = coefficients / coefficient_scale
        nonzero_scale = float(np.min(np.abs(coefficients)))
        if nonzero_scale <= math.sqrt(np.finfo(float).eps):
            continue
        largest_position = int(np.argmax(np.abs(coefficients)))
        if coefficients[largest_position] < 0.0:
            coefficients = -coefficients
        group_indices = (int(first), int(second))
        nonlinear = any((engine.affine_form(terms[parameter_rows[int(parameter_index)]]) is None for group_index in group_indices for (parameter_index, _) in groups[group_index]))
        if not nonlinear:
            continue
        provisional.append({'group_indices': group_indices, 'group_coefficients': np.asarray(coefficients, float), 'relative_smallest_singular_value': float(relative_singular), 'maximum_relative_equivariance_error': 0.0})
    if provisional:
        def transform_candidate_errors(transform_pair):
            (first, second) = transform_pair
            (transformed, expected, residual) = _orthogonal_sparse_group_components(engine, terms, groups, parameter_rows, parameter_outputs, states, ordinary_groups, first, second, cosine)
            errors = []
            for candidate in provisional:
                (first_group, second_group) = candidate['group_indices']
                (first_coefficient, second_coefficient) = candidate['group_coefficients']
                def combined_square(fields):
                    first_field = fields[int(first_group)]
                    second_field = fields[int(second_group)]
                    return _orthogonal_sparse_combination_square(first_field, second_field, first_coefficient, second_coefficient)
                numerator = math.sqrt(max(0.0, combined_square(residual)))
                observed_norm = math.sqrt(max(0.0, combined_square(transformed)))
                expected_norm = math.sqrt(max(0.0, combined_square(expected)))
                denominator = max(observed_norm, expected_norm, np.finfo(float).tiny)
                errors.append(float(numerator / denominator))
            return np.asarray(errors, float)
        maximum_candidate_errors = np.zeros(len(provisional), float)
        if workers == 1:
            candidate_error_rows = map(transform_candidate_errors, transform_pairs)
            for errors in candidate_error_rows:
                maximum_candidate_errors = np.maximum(maximum_candidate_errors, errors)
        else:
            process_rows = _orthogonal_process_results(common_state, 'candidate_errors', provisional, transform_pairs, workers)
            if process_rows is not None:
                for errors in process_rows:
                    maximum_candidate_errors = np.maximum(maximum_candidate_errors, errors)
            else:
                from concurrent.futures import ThreadPoolExecutor
                try:
                    from threadpoolctl import threadpool_limits
                except ImportError:
                    from contextlib import nullcontext
                    threadpool_limits = lambda **_: nullcontext()
                with threadpool_limits(limits=1, user_api='blas'):
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        for errors in executor.map(transform_candidate_errors, transform_pairs):
                            maximum_candidate_errors = np.maximum(maximum_candidate_errors, errors)
        for (candidate, maximum_error) in zip(provisional, maximum_candidate_errors):
            candidate['maximum_relative_equivariance_error'] = float(maximum_error)
    rows = []
    for candidate in provisional:
        maximum_error = float(candidate['maximum_relative_equivariance_error'])
        if maximum_error > relative_tolerance:
            continue
        group_indices = tuple(candidate['group_indices'])
        coefficients = np.asarray(candidate['group_coefficients'], float)
        relative_singular = float(candidate['relative_smallest_singular_value'])
        group_terms = [terms[parameter_rows[int(parameter_index)]] for group_index in group_indices for (parameter_index, _) in groups[group_index]]
        rows.append({'group_indices': group_indices, 'group_coefficients': tuple((float(value) for value in coefficients)), 'member_count': int(sum((len(groups[index]) for index in group_indices))), 'maximum_relative_equivariance_error': float(maximum_error), 'relative_smallest_singular_value': float(relative_singular), 'structural_complexity': float(sum((engine.operator_complexity(term) for term in group_terms))), 'members': tuple(({'group_index': int(group_index), 'group_coefficient': float(coefficients[local_index]), 'term': str(terms[parameter_rows[int(parameter_index)]].name), 'output': int(parameter_outputs[int(parameter_index)]), 'multiplier': float(multiplier)} for (local_index, group_index) in enumerate(group_indices) for (parameter_index, multiplier) in groups[group_index]))})
    rows.sort(key=lambda row: (int(row['member_count']), float(row['structural_complexity']), float(row['maximum_relative_equivariance_error']), tuple(row['group_indices'])))
    return (tuple(rows), {'pair_count_tested': int(tested), 'candidate_count': int(len(rows)), 'relative_tolerance': float(relative_tolerance), 'absolute_zero_column_floor': float(absolute_floor), 'uses_transition_targets': False})

def _integrate_group_sensitivity(engine, base_terms, base_coefficients, terms, groups, parameter_rows, parameter_outputs, starts, dt, state_scale, max_substep=0.02):
    starts = np.asarray(starts, float)
    dimension = int(starts.shape[1])
    group_count = int(len(groups))
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / float(max_substep))))
    step = float(dt) / float(internal_steps)
    state = starts.copy()
    perturbation = np.cbrt(np.finfo(float).eps) * np.maximum(np.asarray(state_scale, float), 1.0)

    def state_stage(values):
        base_values = engine.feature_uncached(values, base_terms)
        field = np.asarray(base_values, float) @ base_coefficients
        jacobian = np.empty((values.shape[0], dimension, dimension), float)
        for input_index in range(dimension):
            plus = values.copy()
            minus = values.copy()
            plus[:, input_index] += perturbation[input_index]
            minus[:, input_index] -= perturbation[input_index]
            plus_field = engine.feature_uncached(plus, base_terms) @ base_coefficients
            minus_field = engine.feature_uncached(minus, base_terms) @ base_coefficients
            jacobian[:, :, input_index] = (np.asarray(plus_field, float) - np.asarray(minus_field, float)) / (2.0 * perturbation[input_index])
        candidate_values = np.asarray(engine.feature_uncached(values, terms), float)
        return (np.asarray(field, float), jacobian, candidate_values)

    sensitivity = np.zeros((state.shape[0], dimension, group_count), float)
    bytes_per_group = max(8, int(state.shape[0]) * int(dimension) * 8)
    workspace_bytes = 256 * 1024 ** 2
    block_size = max(1, min(group_count, int(workspace_bytes) // (8 * bytes_per_group)))

    def tangent_stage(jacobian, candidate_values, tangent, block_groups):
        tangent_rate = np.einsum('nij,njg->nig', jacobian, tangent, optimize=True)
        for (group_index, group) in enumerate(block_groups):
            for (parameter_index, multiplier) in group:
                row_index = parameter_rows[int(parameter_index)]
                output_index = parameter_outputs[int(parameter_index)]
                tangent_rate[:, int(output_index), int(group_index)] += float(multiplier) * np.asarray(candidate_values, float)[:, int(row_index)]
        return np.asarray(tangent_rate, float)

    for _ in range(internal_steps):
        (k1x, j1, v1) = state_stage(state)
        (k2x, j2, v2) = state_stage(state + 0.5 * step * k1x)
        (k3x, j3, v3) = state_stage(state + 0.5 * step * k2x)
        (k4x, j4, v4) = state_stage(state + step * k3x)
        for first in range(0, group_count, block_size):
            last = min(group_count, first + block_size)
            block_groups = groups[first:last]
            tangent = sensitivity[:, :, first:last]
            k1s = tangent_stage(j1, v1, tangent, block_groups)
            k2s = tangent_stage(j2, v2, tangent + 0.5 * step * k1s, block_groups)
            k3s = tangent_stage(j3, v3, tangent + 0.5 * step * k2s, block_groups)
            k4s = tangent_stage(j4, v4, tangent + step * k3s, block_groups)
            tangent += step * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) / 6.0
        state += step * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0
    return (state, sensitivity, int(internal_steps))

def _ordinary_forward_backward(design, response):
    design = np.asarray(design, float)
    response = np.asarray(response, float)
    observations = max(2, int(response.size))

    def score(support):
        support = tuple(sorted((int(value) for value in support)))
        if support:
            (solution, _, rank, _) = np.linalg.lstsq(design[:, support], response, rcond=None)
            if int(rank) != len(support):
                return None
            residual = design[:, support] @ solution - response
        else:
            solution = np.asarray([], float)
            residual = -response
        mse = float(np.mean(residual * residual))
        bic = float(observations * math.log(max(mse, np.finfo(float).tiny)) + len(support) * math.log(observations))
        return (bic, mse, solution)
    support = tuple()
    current = score(support)
    path = [{'operation': 'start', 'support': support, 'bic': float(current[0]), 'mse': float(current[1])}]
    while True:
        proposals = []
        for addition in range(design.shape[1]):
            if int(addition) in support:
                continue
            proposal_support = tuple(sorted(support + (int(addition),)))
            proposal = score(proposal_support)
            if proposal is not None:
                proposals.append((float(proposal[0]), int(addition), proposal_support, proposal))
        if not proposals:
            break
        best = min(proposals)
        if not float(best[0]) < float(current[0]):
            break
        (support, current) = (best[2], best[3])
        path.append({'operation': 'add', 'changed_group': int(best[1]), 'support': support, 'bic': float(current[0]), 'mse': float(current[1])})
    while support:
        proposals = []
        for removed in support:
            proposal_support = tuple((value for value in support if int(value) != int(removed)))
            proposal = score(proposal_support)
            if proposal is not None:
                proposals.append((float(proposal[0]), int(removed), proposal_support, proposal))
        if not proposals:
            break
        best = min(proposals)
        if not float(best[0]) < float(current[0]):
            break
        (support, current) = (best[2], best[3])
        path.append({'operation': 'delete', 'changed_group': int(best[1]), 'support': support, 'bic': float(current[0]), 'mse': float(current[1])})
    return (support, current, tuple(path))

def _ordinary_linear_support_score(design, response, support):
    support = tuple((int(index) for index in support))
    observation_count = max(2, int(np.asarray(response).size))
    if support:
        matrix = np.asarray(design[:, support], float)
        (coefficients, _, _, _) = np.linalg.lstsq(matrix, np.asarray(response, float), rcond=None)
        residual = np.asarray(response, float) - matrix @ coefficients
    else:
        coefficients = np.asarray([], float)
        residual = np.asarray(response, float)
    mse = float(np.mean(residual * residual))
    bic = float(observation_count * math.log(max(mse, np.finfo(float).tiny)) + len(support) * math.log(observation_count))
    return (bic, mse, np.asarray(coefficients, float))

def _render_state(engine, fitted, dimension, horizon, dt):
    return {'block_steps': int(horizon), 'span': float(horizon) * float(dt), 'bic': float(fitted[0]), 'mse': float(fitted[1]), 'equations': tuple(engine.equation_lines(int(dimension), fitted[2]['terms'], np.asarray(fitted[3]['coefficients'], float)))}

def _deterministic_trajectory_split(trajectories):
    rows = [np.asarray(trajectory, float) for trajectory in trajectories]
    if len(rows) < 4:
        raise ValueError('signed-orbit validation requires four trajectories')
    scoring = [row for (index, row) in enumerate(rows) if index % 4 == 0]
    fitting = [row for (index, row) in enumerate(rows) if index % 4 != 0]
    if not fitting or not scoring:
        raise ValueError('empty deterministic trajectory split')
    return (fitting, scoring)

def _latent_fit_without_coarse_weak_start(engine, *args, **kwargs):
    original = engine._candidate_weak_integral_coefficient_initialization

    def unavailable(*unused_args, **unused_kwargs):
        raise RuntimeError('coarse-grid weak initialization disabled in signed-orbit fit')
    engine._candidate_weak_integral_coefficient_initialization = unavailable
    try:
        return engine._latent_block_candidate_flow_fit(*args, **kwargs)
    finally:
        engine._candidate_weak_integral_coefficient_initialization = original

def _split_state_space_item(engine, item, fitting, scoring, dt, dimension, horizon):
    (_, _, row, prior_fit) = item
    initial = np.asarray(prior_fit['coefficients'], float)
    stability_bounded = bool(row['source'].get('koopman_constructed_subexpression_library', False))
    train_fit = _latent_fit_without_coarse_weak_start(engine, row['terms'], initial, row['mask'], fitting, float(dt), int(dimension), block_steps=int(horizon), max_substep=0.02, max_nfev=40, stability_bounded=stability_bounded)
    heldout_fit = engine._latent_block_candidate_flow_score(row['terms'], train_fit['coefficients'], row['mask'], scoring, float(dt), int(dimension), train_fit['scale'], block_steps=int(horizon), max_substep=0.02, max_nfev=24, stability_bounded=stability_bounded)
    heldout_fit['optimizer_evaluations'] = int(heldout_fit['optimizer_evaluations'] + train_fit['optimizer_evaluations'])
    heldout_fit['coefficient_initialization'] = str(train_fit.get('coefficient_initialization', 'koopman_export'))
    return (float(heldout_fit['bic']), float(heldout_fit['mse']), dict(row), heldout_fit)

def _fixed_state_space_item(engine, item, scoring, dt, dimension, horizon):
    (_, _, row, fitted) = item
    coefficients = np.asarray(fitted['coefficients'], float)
    if 'scale' in fitted:
        scale = np.asarray(fitted['scale'], float)
    else:
        scale = np.std(np.concatenate([np.asarray(trajectory, float) for trajectory in scoring], axis=0), axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    stability_bounded = bool(row['source'].get('koopman_constructed_subexpression_library', False))
    score = engine._latent_block_candidate_flow_score(row['terms'], coefficients, row['mask'], scoring, float(dt), int(dimension), scale, block_steps=int(horizon), max_substep=0.02, max_nfev=24, stability_bounded=stability_bounded)
    return (float(score['bic']), float(score['mse']), dict(row), score)

def _direct_fixed_flow_mse(engine, terms, coefficients, trajectories, dt, dimension, horizon, scale):
    starts = []
    targets = []
    horizon = int(horizon)
    for trajectory in trajectories:
        values = np.asarray(trajectory, float)
        if values.shape[0] <= horizon:
            continue
        starts.append(values[:-horizon])
        targets.append(values[horizon:])
    if not starts:
        raise ValueError('no direct fixed-flow endpoint pair')
    predicted = np.concatenate(starts, axis=0)
    observed = np.concatenate(targets, axis=0)
    for _ in range(horizon):
        predicted = engine._candidate_flow_map(terms, coefficients, predicted, float(dt), max_substep=0.02)
    residual = (observed - predicted) / np.asarray(scale, float)[None, :]
    return float(np.mean(residual * residual))

def _direct_fixed_flow_multihorizon_mse(engine, terms, coefficients, trajectories, dt, dimension, horizons, scale):
    groups = []
    for horizon in tuple((int(value) for value in horizons)):
        starts = []
        targets = []
        for trajectory in trajectories:
            values = np.asarray(trajectory, float)
            if values.shape[0] <= int(horizon):
                continue
            starts.append(values[:-int(horizon)])
            targets.append(values[int(horizon):])
        if not starts:
            raise ValueError('no direct fixed-flow endpoint pair')
        groups.append({'horizon': int(horizon), 'predicted': np.concatenate(starts, axis=0), 'observed': np.concatenate(targets, axis=0)})
    if not groups:
        return tuple()
    for step_index in range(max((int(group['horizon']) for group in groups))):
        active = [group for group in groups if int(step_index) < int(group['horizon'])]
        counts = [int(group['predicted'].shape[0]) for group in active]
        state = np.concatenate([group['predicted'] for group in active], axis=0)
        mapped = engine._candidate_flow_map(terms, coefficients, state, float(dt), max_substep=0.02)
        cursor = 0
        for (group, count) in zip(active, counts):
            group['predicted'] = mapped[int(cursor):int(cursor) + int(count)]
            cursor += int(count)
    normalized_scale = np.asarray(scale, float)[None, :]
    return tuple((float(np.mean(((group['observed'] - group['predicted']) / normalized_scale) ** 2)) for group in groups))

def _signed_orbit_challenge(engine, baseline, comparator, candidates, flow_source, reference, dt, dimension):
    diagnostics = {'triggered': False, 'accepted': False}
    dimension = int(dimension)
    if dimension < 2:
        diagnostics['skipped_reason'] = 'signed_orbit_requires_multistate_flow'
        return (dict(comparator), diagnostics)
    trajectories = engine._flow_source_trajectories(flow_source, dimension)
    if not trajectories:
        diagnostics['skipped_reason'] = 'no_ordered_raw_trajectory'
        return (dict(comparator), diagnostics)
    try:
        comparator_item = _public_item(engine, comparator, reference, dimension)
    except Exception as exc:
        diagnostics['skipped_reason'] = 'public_structure_failed'
        return (dict(comparator), diagnostics)
    states_for_direct_guard = np.concatenate(trajectories, axis=0)
    direct_scale = np.std(states_for_direct_guard, axis=0)
    direct_scale = np.where(np.isfinite(direct_scale) & (direct_scale > 1e-12), direct_scale, 1.0)
    internal_base_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    base_horizon = max(2, min(8, int(32 // internal_base_steps)))
    evidence_floor = float(engine._candidate_flow_numerical_evidence_mse_floor(0.02))
    direct_rows = []
    try:
        horizons = tuple((int(base_horizon) * int(multiplier) for multiplier in (1, 2, 4) if any((np.asarray(trajectory).shape[0] > int(base_horizon) * int(multiplier) for trajectory in trajectories))))
        direct_mse = _direct_fixed_flow_multihorizon_mse(engine, comparator_item[2]['terms'], np.asarray(comparator_item[3]['coefficients'], float), trajectories, float(dt), dimension, horizons, direct_scale)
        for (horizon, mse) in zip(horizons, direct_mse):
            span = float(horizon) * abs(float(dt))
            direct_rows.append({'block_steps': int(horizon), 'span': float(span), 'resolution_mse_floor': float(evidence_floor * max(1.0, span) ** 2), 'mse': float(mse)})
    except Exception as exc:
        pass
    if len(direct_rows) >= 2 and all((float(row['mse']) <= float(row['resolution_mse_floor']) * (1.0 + 1024.0 * np.finfo(float).eps) for row in direct_rows)):
        diagnostics['triggered'] = True
        diagnostics['skipped_reason'] = 'comparator_direct_multihorizon_at_numerical_floor'
        return (dict(comparator), diagnostics)
    signed_cycle = _signed_coordinate_cycle(dimension)
    transformed_support_states = np.asarray(states_for_direct_guard, float) @ signed_cycle
    observed_minimum = np.min(states_for_direct_guard, axis=0)
    observed_maximum = np.max(states_for_direct_guard, axis=0)
    transformed_minimum = np.min(transformed_support_states, axis=0)
    transformed_maximum = np.max(transformed_support_states, axis=0)
    support_scale = np.maximum.reduce((np.ones(dimension, float), np.abs(observed_minimum), np.abs(observed_maximum), np.abs(transformed_minimum), np.abs(transformed_maximum)))
    support_tolerance = 128.0 * np.finfo(float).eps * support_scale
    overlap_minimum = np.maximum(observed_minimum, transformed_minimum)
    overlap_maximum = np.minimum(observed_maximum, transformed_maximum)
    intersecting_coordinates = overlap_minimum <= overlap_maximum + support_tolerance
    if not bool(np.all(intersecting_coordinates)):
        diagnostics['skipped_reason'] = 'proposed_signed_cycle_has_empirically_disjoint_transformed_state_support'
        return (dict(comparator), diagnostics)
    comparator_mask = np.asarray(comparator_item[2]['mask'], bool)
    active_complexities = [float(engine.operator_complexity(term)) for (index, term) in enumerate(comparator_item[2]['terms']) if term.op not in ('const', 'c', 'x') and index < comparator_mask.shape[0] and np.any(comparator_mask[index])]
    comparator_has_active_nonlinearity = bool(active_complexities)
    candidate_rows = [baseline, comparator] + list(candidates)
    initialization_trajectories = [np.asarray(trajectory, float) for (index, trajectory) in enumerate(trajectories) if index % 4 != 0]
    affine_warm_items = {}
    for candidate_row in candidate_rows:
        try:
            warm_item = _public_item(engine, candidate_row, reference, dimension)
        except Exception:
            continue
        warm_mask = np.asarray(warm_item[2]['mask'], bool)
        warm_has_active_nonlinearity = any((index < warm_mask.shape[0] and np.any(warm_mask[index]) and (engine.affine_form(term) is None) for (index, term) in enumerate(warm_item[2]['terms'])))
        if warm_has_active_nonlinearity:
            continue
        affine_warm_items.setdefault(warm_item[2]['key'], warm_item)
    affine_warm_scores = []
    for warm_item in affine_warm_items.values():
        try:
            warm_mse = _direct_fixed_flow_mse(engine, warm_item[2]['terms'], np.asarray(warm_item[3]['coefficients'], float), initialization_trajectories, float(dt), dimension, int(base_horizon), direct_scale)
        except Exception:
            continue
        affine_warm_scores.append((float(warm_mse), int(warm_item[2]['parameter_count']), float(warm_item[2]['complexity']), str(warm_item[2]['key']), warm_item))
    if affine_warm_scores:
        affine_warm_scores.sort(key=lambda row: row[:4])
        affine_warm_item = affine_warm_scores[0][4]
    else:
        affine_warm_item = comparator_item
    (library, votes) = engine._operator_generic_witness_library(candidate_rows, reference, dimension)
    witnessed_complexities = [float(engine.operator_complexity(term)) for term in library if engine.affine_form(term) is None]
    if not witnessed_complexities:
        diagnostics['skipped_reason'] = 'no_witnessed_nonlinear_root'
        return (dict(comparator), diagnostics)
    complexity_ceiling = float(max(active_complexities) if comparator_has_active_nonlinearity else max(witnessed_complexities))
    complexity_tolerance = float(128.0 * np.finfo(float).eps * max(1.0, abs(complexity_ceiling)))
    eligible = [term for term in library if term.op not in ('const', 'c', 'x') and float(engine.operator_complexity(term)) <= complexity_ceiling + complexity_tolerance]
    terms = engine.canonical_candidate_terms(eligible + [term for term in comparator_item[2]['terms'] if term.op not in ('const', 'c', 'x')], dimension)
    term_index = {engine.term_structural_key(term): int(index) for (index, term) in enumerate(terms)}
    comparator_on_union = np.zeros((len(terms), dimension), float)
    for (index, term) in enumerate(affine_warm_item[2]['terms']):
        union_index = term_index.get(engine.term_structural_key(term))
        if union_index is not None:
            comparator_on_union[int(union_index)] += np.asarray(affine_warm_item[3]['coefficients'], float)[int(index)]
    parameter_rows = []
    parameter_outputs = []
    for (row_index, term) in enumerate(terms):
        term_votes = votes.get(engine.term_structural_key(term), tuple((0 for _ in range(dimension))))
        for output_index in range(dimension):
            if term.op in ('const', 'x') or (output_index < len(term_votes) and int(term_votes[output_index]) > 0) or abs(comparator_on_union[row_index, output_index]) > 0.0:
                parameter_rows.append(int(row_index))
                parameter_outputs.append(int(output_index))
    independent_transition_scalar_count = int(sum((max(0, int(np.asarray(trajectory).shape[0]) - 1) * int(dimension) for trajectory in trajectories)))
    if not comparator_has_active_nonlinearity and len(parameter_rows) > independent_transition_scalar_count and (not bool(getattr(engine, '_SIGNED_ORBIT_POST_REDUCTION_FINAL', False))):
        diagnostics.update({'triggered': True, 'skipped_reason': 'affine_preflight_link_space_exceeds_independent_transition_scalar_evidence_deferred'})
        return (dict(comparator), diagnostics)
    states = np.concatenate(trajectories, axis=0)
    (groups, _) = _closed_signed_orbits(engine, terms, parameter_rows, parameter_outputs, states, dimension)
    (equivariant_groups, _) = _orthogonally_equivariant_single_groups(engine, terms, groups, parameter_rows, parameter_outputs, states, dimension) if groups else (tuple(), {})
    (equivariant_pairs, _) = _orthogonally_equivariant_pair_groups(engine, terms, groups, parameter_rows, parameter_outputs, states, dimension, single_group_indices=tuple((int(row['group_index']) for row in equivariant_groups))) if groups else (tuple(), {})
    equivariant_supports = tuple(equivariant_groups) + tuple(equivariant_pairs)
    diagnostics.update({'triggered': True})
    if not groups:
        diagnostics['skipped_reason'] = 'no_closed_signed_coordinate_orbit'
        return (dict(comparator), diagnostics)
    if not comparator_has_active_nonlinearity and (not equivariant_supports):
        diagnostics['skipped_reason'] = 'affine_comparator_has_no_exact_orthogonal_equivariant_orbit'
        return (dict(comparator), diagnostics)
    structurally_nonlinear_equivariant_supports = []
    for equivariant_row in equivariant_supports:
        if 'group_indices' in equivariant_row:
            group_indices = tuple((int(value) for value in equivariant_row['group_indices']))
            tied_coefficients = np.asarray(equivariant_row['group_coefficients'], float)
        else:
            group_indices = (int(equivariant_row['group_index']),)
            tied_coefficients = np.ones(1, float)
        tied_matrix = np.zeros((len(terms), dimension), float)
        for (local_index, group_index) in enumerate(group_indices):
            for (parameter_index, multiplier) in groups[int(group_index)]:
                tied_matrix[parameter_rows[int(parameter_index)], parameter_outputs[int(parameter_index)]] += float(tied_coefficients[local_index]) * float(multiplier)
        try:
            tied_public = _public_item(engine, {'terms': list(terms), 'C': tied_matrix}, reference, dimension)
            tied_mask = np.asarray(tied_public[2]['mask'], bool)
            tied_has_active_nonlinearity = any((index < tied_mask.shape[0] and np.any(tied_mask[index]) and (engine.affine_form(term) is None) for (index, term) in enumerate(tied_public[2]['terms'])))
        except Exception:
            tied_has_active_nonlinearity = False
        if tied_has_active_nonlinearity:
            structural_row = dict(equivariant_row)
            structural_row['_tied_field_vector'] = np.asarray(engine.feature_uncached(states, terms) @ tied_matrix, float).reshape(-1)
            structurally_nonlinear_equivariant_supports.append(structural_row)
    structurally_nonlinear_equivariant_supports.sort(key=lambda row: (int(row['member_count']), float(row['structural_complexity']), tuple((int(value) for value in (row['group_indices'] if 'group_indices' in row else (row['group_index'],))))))
    structural_rank_relative_tolerance = float(math.sqrt(np.finfo(float).eps) * max(1.0, math.sqrt(max(1, states.size))))
    structural_rank_supports = []
    structural_orthonormal = np.empty((states.size, 0), float)
    for row in structurally_nonlinear_equivariant_supports:
        field = np.asarray(row['_tied_field_vector'], float)
        field_norm = float(np.linalg.norm(field))
        if not np.isfinite(field_norm) or field_norm <= np.finfo(float).tiny:
            continue
        unit = field / field_norm
        if structural_orthonormal.shape[1]:
            residual = unit - structural_orthonormal @ (structural_orthonormal.T @ unit)
        else:
            residual = unit
        residual_norm = float(np.linalg.norm(residual))
        if residual_norm <= structural_rank_relative_tolerance:
            continue
        clean_row = {key: value for (key, value) in row.items() if not str(key).startswith('_')}
        structural_rank_supports.append(clean_row)
        structural_orthonormal = np.column_stack((structural_orthonormal, residual / residual_norm))
    if not comparator_has_active_nonlinearity and (not structural_rank_supports):
        diagnostics['skipped_reason'] = 'affine_comparator_has_no_rank_independent_nonlinear_equivariant_support'
        return (dict(comparator), diagnostics)
    starts = np.concatenate([np.asarray(trajectory[:-1], float) for trajectory in trajectories if len(trajectory) >= 2], axis=0)
    targets = np.concatenate([np.asarray(trajectory[1:], float) for trajectory in trajectories if len(trajectory) >= 2], axis=0)
    state_scale = np.std(states, axis=0)
    state_scale = np.where(np.isfinite(state_scale) & (state_scale > 1e-12), state_scale, 1.0)
    if comparator_has_active_nonlinearity:
        sensitivity_group_indices = tuple(range(len(groups)))
    else:
        sensitivity_group_indices = tuple(sorted({int(group_index) for row in structural_rank_supports for group_index in (tuple((int(value) for value in row['group_indices'])) if 'group_indices' in row else (int(row['group_index']),))}))
    sensitivity_groups = [groups[int(index)] for index in sensitivity_group_indices]
    (predicted, sensitivity, _) = _integrate_group_sensitivity(engine, comparator_item[2]['terms'], np.asarray(comparator_item[3]['coefficients'], float), terms, sensitivity_groups, parameter_rows, parameter_outputs, starts, float(dt), state_scale, max_substep=0.02)
    response = ((targets - predicted) / state_scale[None, :]).reshape(-1)
    np.divide(sensitivity, state_scale[None, :, None], out=sensitivity)
    restricted_design = sensitivity.reshape(-1, len(sensitivity_groups))
    if sensitivity_group_indices == tuple(range(len(groups))):
        design = restricted_design
    else:
        design = np.zeros((restricted_design.shape[0], len(groups)), float)
        if sensitivity_group_indices:
            design[:, np.asarray(sensitivity_group_indices, int)] = restricted_design
    equivariant_linear_rows = []
    for equivariant_row in structural_rank_supports:
        if 'group_indices' in equivariant_row:
            group_indices = tuple((int(value) for value in equivariant_row['group_indices']))
            tied_group_coefficients = np.asarray(equivariant_row['group_coefficients'], float)
        else:
            group_indices = (int(equivariant_row['group_index']),)
            tied_group_coefficients = np.ones(1, float)
        score = _ordinary_linear_support_score(design, response, group_indices)
        amplitude = float(np.dot(np.asarray(score[2], float), tied_group_coefficients) / max(float(np.dot(tied_group_coefficients, tied_group_coefficients)), np.finfo(float).tiny))
        state_initial_coefficients = amplitude * tied_group_coefficients
        direction = design[:, np.asarray(group_indices, int)] @ np.asarray(score[2], float)
        direction_norm = float(np.linalg.norm(direction))
        equivariant_linear_rows.append({'row': equivariant_row, 'group_indices': group_indices, 'bic': float(score[0]), 'mse': float(score[1]), 'linear_coefficients': np.asarray(score[2], float), 'state_initial_coefficients': np.asarray(state_initial_coefficients, float), 'direction': np.asarray(direction, float), 'direction_norm': float(direction_norm), 'member_count': int(equivariant_row['member_count']), 'structural_complexity': float(equivariant_row['structural_complexity'])})
    equivariant_linear_rows.sort(key=lambda row: (float(row['bic']), int(row['member_count']), float(row['structural_complexity']), row['group_indices']))
    linear_null_score = _ordinary_linear_support_score(design, response, tuple())
    if equivariant_linear_rows:
        evidence_screened = [row for row in equivariant_linear_rows if float(row['bic']) < float(linear_null_score[0])]
    else:
        evidence_screened = []
    rank_front = []
    orthonormal_directions = np.empty((response.size, 0), float)
    rank_relative_tolerance = float(math.sqrt(np.finfo(float).eps) * max(1.0, math.sqrt(max(1, response.size))))
    for row in evidence_screened:
        norm = float(row['direction_norm'])
        if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
            continue
        unit = np.asarray(row['direction'], float) / norm
        if orthonormal_directions.shape[1]:
            residual_direction = unit - orthonormal_directions @ (orthonormal_directions.T @ unit)
        else:
            residual_direction = unit
        residual_norm = float(np.linalg.norm(residual_direction))
        if residual_norm <= rank_relative_tolerance:
            continue
        rank_front.append(row)
        orthonormal_directions = np.column_stack((orthonormal_directions, residual_direction / residual_norm))
    equivariant_state_supports = tuple(structural_rank_supports)
    equivariant_state_initials = {tuple((int(value) for value in row['group_indices'])): np.asarray(row['state_initial_coefficients'], float) for row in equivariant_linear_rows}
    (support, linear_score, _) = _ordinary_forward_backward(design, response)
    if not support:
        diagnostics['skipped_reason'] = 'no_orbit_group_improves_endpoint_bic'
        return (dict(comparator), diagnostics)

    def candidate_item_from_groups(group_indices, group_coefficients):
        coefficients = comparator_on_union.copy()
        mask = np.asarray(np.abs(comparator_on_union) > 0.0, bool)
        for (affine_index, affine_term) in enumerate(terms):
            if affine_term.op in ('const', 'x'):
                mask[int(affine_index), :] = True
        for (local_index, group_index) in enumerate(group_indices):
            group_index = int(group_index)
            group_coefficient = float(group_coefficients[int(local_index)])
            for (parameter_index, multiplier) in groups[group_index]:
                row_index = parameter_rows[int(parameter_index)]
                output_index = parameter_outputs[int(parameter_index)]
                if abs(comparator_on_union[row_index, output_index]) == 0.0:
                    coefficients[row_index, output_index] = group_coefficient * float(multiplier)
                mask[row_index, output_index] = True
        active_rows = np.flatnonzero(np.any(mask, axis=1))
        active_terms = [terms[int(index)] for index in active_rows]
        active_coefficients = coefficients[active_rows]
        active_mask = mask[active_rows]
        row = {'source': {'tag': 'generic_signed_coordinate_orbit_support', 'koopman_constructed_subexpression_library': True}, 'terms': active_terms, 'coefficients': active_coefficients, 'mask': active_mask, 'parameter_count': int(np.count_nonzero(active_mask)), 'complexity': float(engine.candidate_structural_cost({'terms': active_terms, 'C': active_coefficients})), 'key': _support_key(engine, active_terms, active_mask)}
        return (float(linear_score[0]), float(linear_score[1]), row, {'coefficients': active_coefficients})

    def candidate_item(kept_positions, linear_coefficients):
        return candidate_item_from_groups(tuple((int(support[int(position)]) for position in kept_positions)), linear_coefficients)
    all_positions = tuple(range(len(support)))
    support_hypotheses = [('full_orbit_support', all_positions)] + [(f'delete_orbit_position_{removed}', tuple((position for position in all_positions if int(position) != int(removed)))) for removed in all_positions]
    ranked_hypotheses = []
    for (label, kept_positions) in support_hypotheses:
        kept_groups = tuple((int(support[int(position)]) for position in kept_positions))
        prefit = _ordinary_linear_support_score(design, response, kept_groups)
        ranked_hypotheses.append((float(prefit[0]), float(prefit[1]), str(label), tuple(kept_positions), np.asarray(prefit[2], float)))
    ranked_hypotheses.sort(key=lambda row: (float(row[0]), len(row[3]), float(row[1]), str(row[2])))
    try:
        (fitting_trajectories, scoring_trajectories) = _deterministic_trajectory_split(trajectories)
    except Exception as exc:
        diagnostics['skipped_reason'] = 'trajectory_holdout_split_failed'
        return (dict(comparator), diagnostics)
    fixed_state_cache = {}

    def fixed_state_space_item(item, horizon):
        cache_key = (id(item), int(horizon))
        cached = fixed_state_cache.get(cache_key)
        if cached is None or cached[0] is not item:
            cached = (item, _fixed_state_space_item(engine, item, scoring_trajectories, float(dt), dimension, int(horizon)))
            fixed_state_cache[cache_key] = cached
        return cached[1]

    state_rows = []
    equivariance_search_stopped_at_numerical_floor = False
    equivariant_state_trials = []
    for equivariant_row in equivariant_state_supports:
        if 'group_indices' in equivariant_row:
            group_indices = tuple((int(value) for value in equivariant_row['group_indices']))
            group_coefficients = np.asarray(equivariant_row['group_coefficients'], float)
        else:
            group_indices = (int(equivariant_row['group_index']),)
            group_coefficients = np.ones(1, float)
        group_coefficients = np.asarray(equivariant_state_initials.get(group_indices, group_coefficients), float)
        label = 'orthogonally_equivariant_groups_' + '_'.join((str(value) for value in group_indices))
        equivariant_state_trials.append({'item': candidate_item_from_groups(group_indices, group_coefficients), 'group_count': int(len(group_indices)), 'label': str(label)})
    signed_orbit_batch_width = max(4, min(32, int(_KOOPMAN_PARALLEL_MAX_WORKERS)))
    equivariant_payload = {'items': [row['item'] for row in equivariant_state_trials], 'fitting': fitting_trajectories, 'scoring': scoring_trajectories, 'dt': float(dt), 'dimension': int(dimension), 'horizon': int(base_horizon), 'projection_states': states, '_project_and_fix_equivariance': True, '_parallel_worker_cap': int(signed_orbit_batch_width), '_flow_subprocess_thread_workers': 1}
    def project_and_score_equivariant_batch(batch_results, dispatch):
        projected_tasks = []
        final_results = [None] * len(batch_results)
        for (position, result) in enumerate(batch_results):
            (trial_index, unconstrained_fitted, error) = result
            if error is not None or unconstrained_fitted is None:
                final_results[int(position)] = (int(trial_index), None, error)
                continue
            try:
                (projected_fitted, _) = _project_item_to_orthogonal_equivariance(engine, unconstrained_fitted, states, dimension)
                projected_tasks.append((int(position), ('fixed', int(trial_index), projected_fitted)))
            except Exception as exc:
                final_results[int(position)] = (int(trial_index), None, repr(exc))
        if projected_tasks:
            fixed_results = dispatch([task for (_, task) in projected_tasks])
            for ((position, _), fixed_result) in zip(projected_tasks, fixed_results):
                final_results[int(position)] = fixed_result
        return final_results
    equivariant_state_points = int(sum((np.asarray(values).shape[0] for values in list(fitting_trajectories) + list(scoring_trajectories))))
    equivariant_state_parameters = max((int(row['item'][2]['parameter_count']) for row in equivariant_state_trials), default=0)
    equivariant_state_work = int(equivariant_state_points * int(base_horizon) * (int(dimension) + max(1, equivariant_state_parameters)))
    equivariant_parallel_minimum = 2 if equivariant_state_work >= _PROCESS_PARALLEL_MIN_WORK_UNITS else 3
    equivariant_batches = [range(int(batch_start), min(int(batch_start) + int(signed_orbit_batch_width), len(equivariant_state_trials))) for batch_start in range(0, len(equivariant_state_trials), int(signed_orbit_batch_width))]
    equivariant_batch_results = _deterministic_affine_parallel_batches('signed_orbit_state_fit', equivariant_batches, equivariant_payload, minimum_parallel_tasks=equivariant_parallel_minimum)
    try:
        for batch_results in equivariant_batch_results:
            for (trial_index, fitted, error) in batch_results:
                if error is not None or fitted is None:
                    continue
                trial = equivariant_state_trials[int(trial_index)]
                try:
                    state_rows.append((float(fitted[0]), float(fitted[1]), int(trial['group_count']), str(trial['label']), fitted))
                    if float(fitted[1]) <= evidence_floor * (1.0 + 1024.0 * np.finfo(float).eps):
                        equivariance_search_stopped_at_numerical_floor = True
                        break
                except Exception:
                    continue
            if equivariance_search_stopped_at_numerical_floor:
                break
    finally:
        equivariant_batch_results.close()
    exact_multihorizon_unanimous = False
    if state_rows:
        exact_best = min(state_rows, key=lambda row: (float(row[0]), int(row[2]), float(row[1]), str(row[3])))
        exact_candidate_fits = {int(base_horizon): exact_best[4]}
        exact_comparator_fits = {}
        for multiplier in (1, 2, 4):
            horizon = int(base_horizon) * int(multiplier)
            if horizon not in exact_candidate_fits:
                try:
                    exact_candidate_fits[horizon] = fixed_state_space_item(exact_best[4], int(horizon))
                except Exception:
                    pass
            try:
                exact_comparator_fits[horizon] = fixed_state_space_item(comparator_item, int(horizon))
            except Exception:
                pass
        exact_common = sorted(set(exact_candidate_fits).intersection(exact_comparator_fits))
        exact_required_delta = float(engine.MIN_STRUCTURE_SWITCH_DELTA_BIC)
        exact_multihorizon_unanimous = bool(len(exact_common) >= 2 and all((float(exact_candidate_fits[horizon][0]) + exact_required_delta < float(exact_comparator_fits[horizon][0]) for horizon in exact_common)))
    minimum_hypothesis_group_count = min((len(row[3]) for row in ranked_hypotheses))
    ranked_state_trials = []
    for (_, _, label, kept_positions, linear_coefficients) in tuple() if equivariance_search_stopped_at_numerical_floor or exact_multihorizon_unanimous or (not comparator_has_active_nonlinearity) else ranked_hypotheses:
        ranked_state_trials.append({'item': candidate_item(kept_positions, linear_coefficients), 'group_count': int(len(kept_positions)), 'label': str(label)})
    ranked_payload = {'items': [row['item'] for row in ranked_state_trials], 'fitting': fitting_trajectories, 'scoring': scoring_trajectories, 'dt': float(dt), 'dimension': int(dimension), 'horizon': int(base_horizon), '_parallel_worker_cap': int(signed_orbit_batch_width), '_flow_subprocess_thread_workers': 1}
    ranked_state_parameters = max((int(row['item'][2]['parameter_count']) for row in ranked_state_trials), default=0)
    ranked_state_work = int(equivariant_state_points * int(base_horizon) * (int(dimension) + max(1, ranked_state_parameters)))
    ranked_parallel_minimum = 2 if ranked_state_work >= _PROCESS_PARALLEL_MIN_WORK_UNITS else 3
    ranked_search_stopped_at_numerical_floor = False
    ranked_batches = [range(int(batch_start), min(int(batch_start) + int(signed_orbit_batch_width), len(ranked_state_trials))) for batch_start in range(0, len(ranked_state_trials), int(signed_orbit_batch_width))]
    ranked_batch_results = _deterministic_affine_parallel_batches('signed_orbit_state_fit', ranked_batches, ranked_payload, minimum_parallel_tasks=ranked_parallel_minimum)
    try:
        for batch_results in ranked_batch_results:
            for (trial_index, fitted, error) in batch_results:
                if error is not None or fitted is None:
                    continue
                trial = ranked_state_trials[int(trial_index)]
                try:
                    state_rows.append((float(fitted[0]), float(fitted[1]), int(trial['group_count']), str(trial['label']), fitted))
                    if int(trial['group_count']) == minimum_hypothesis_group_count and float(fitted[1]) <= evidence_floor * (1.0 + 1024.0 * np.finfo(float).eps):
                        ranked_search_stopped_at_numerical_floor = True
                        break
                except Exception:
                    continue
            if ranked_search_stopped_at_numerical_floor:
                break
    finally:
        ranked_batch_results.close()
    if not state_rows:
        diagnostics['skipped_reason'] = 'no_state_scoreable_orbit_support'
        return (dict(comparator), diagnostics)
    best = min(state_rows, key=lambda row: (float(row[0]), int(row[2]), float(row[1]), str(row[3])))
    challenger_item = best[4]
    candidate_fits = {int(base_horizon): challenger_item}
    comparator_fits = {}
    for multiplier in (1, 2, 4):
        horizon = int(base_horizon) * int(multiplier)
        if horizon not in candidate_fits:
            try:
                candidate_fits[horizon] = fixed_state_space_item(challenger_item, int(horizon))
            except Exception:
                pass
        try:
            comparator_fits[horizon] = fixed_state_space_item(comparator_item, int(horizon))
        except Exception:
            pass
    common = sorted(set(candidate_fits).intersection(comparator_fits))
    required_delta = float(engine.MIN_STRUCTURE_SWITCH_DELTA_BIC)
    if len(common) < 2 or not all((float(candidate_fits[horizon][0]) + required_delta < float(comparator_fits[horizon][0]) for horizon in common)):
        diagnostics['skipped_reason'] = 'no_unanimous_multihorizon_state_space_improvement'
        return (dict(comparator), diagnostics)
    refit_horizon = int(base_horizon) * 2
    refit_item = candidate_fits.get(refit_horizon, challenger_item)
    selected_exact_equivariance = bool(str(best[3]).startswith('orthogonally_equivariant_groups_'))
    all_horizons_at_floor = bool(common and all((float(candidate_fits[horizon][1]) <= evidence_floor * (1.0 + 1024.0 * np.finfo(float).eps) for horizon in common)))
    if selected_exact_equivariance:
        all_fit = {'coefficients': np.asarray(refit_item[3]['coefficients'], float).copy(), 'mse': float(refit_item[1])}
    elif all_horizons_at_floor:
        all_fit = {'coefficients': np.asarray(refit_item[3]['coefficients'], float).copy(), 'mse': float(refit_item[1])}
    else:
        try:
            all_fit = _latent_fit_without_coarse_weak_start(engine, refit_item[2]['terms'], np.asarray(refit_item[3]['coefficients'], float), np.asarray(refit_item[2]['mask'], bool), trajectories, float(dt), dimension, block_steps=int(refit_horizon), max_substep=0.02, max_nfev=60, stability_bounded=True)
        except Exception as exc:
            diagnostics['skipped_reason'] = 'all_span_middle_horizon_refit_failed'
            return (dict(comparator), diagnostics)
    final_coefficients = np.asarray(all_fit['coefficients'], float).copy()
    final_coefficients[np.abs(final_coefficients) < engine.COEF_TOL] = 0.0
    if selected_exact_equivariance:
        try:
            projected_public = _public_item(engine, {'terms': list(refit_item[2]['terms']), 'C': final_coefficients}, reference, dimension)
            projected_mask = np.asarray(projected_public[2]['mask'], bool)
            projected_has_active_nonlinearity = any((index < projected_mask.shape[0] and np.any(projected_mask[index]) and (engine.affine_form(term) is None) for (index, term) in enumerate(projected_public[2]['terms'])))
        except Exception as exc:
            diagnostics['skipped_reason'] = 'projected_public_structure_failed'
            return (dict(comparator), diagnostics)
        if not projected_has_active_nonlinearity:
            diagnostics['skipped_reason'] = 'equivariant_projection_collapsed_to_affine_public_structure'
            return (dict(comparator), diagnostics)
    out = dict(comparator)
    out['terms'] = list(refit_item[2]['terms'])
    out['C'] = final_coefficients
    out['C_full'] = final_coefficients.copy()
    out['tag'] = str(out.get('tag', 'candidate')) + '_generic_signed_orbit_multihorizon'
    out['flow_integral_refit'] = True
    out['flow_integral_refit_source'] = np.asarray(flow_source, float)
    diagnostics.update({'accepted': True})
    return (out, diagnostics)

def install_signed_orbit(engine):
    if getattr(engine, '_GENERIC_SIGNED_ORBIT_INSTALLED', False):
        return engine
    original = engine.koopman_candidate_flow_challenge_operator_generic
    pre_joint = getattr(engine, '_GENERIC_JOINT_MULTIHORIZON_PREDECESSOR', None)
    if not getattr(engine, '_FLOW_IDENTIFIED_ALIAS_GUARD_INSTALLED', False):
        original_alias_variants = engine.alias_support_pareto_variants

        def flow_identified_alias_guard(seed, *args, **kwargs):
            return original_alias_variants(seed, *args, **kwargs)
        engine.alias_support_pareto_variants = flow_identified_alias_guard
        engine._FLOW_IDENTIFIED_ALIAS_GUARD_INSTALLED = True

    def has_only_affine_active_terms(candidate, reference, dimension):
        try:
            item = _public_item(engine, candidate, reference, dimension)
        except Exception:
            return False
        mask = np.asarray(item[2]['mask'], bool)
        for (index, term) in enumerate(item[2]['terms']):
            if index < mask.shape[0] and np.any(mask[index]) and (engine.affine_form(term) is None):
                return False
        return True

    def extended(incumbent, candidates, flow_source, reference, dt, dimension):
        preflight_diagnostics = None
        pre_frozen_diagnostics = None
        pre_result = None
        if pre_joint is not None and int(dimension) >= 2 and has_only_affine_active_terms(incumbent, reference, int(dimension)):
            try:
                (pre_frozen_out, pre_frozen_diagnostics) = _signed_orbit_challenge(engine, incumbent, incumbent, candidates, flow_source, reference, float(dt), int(dimension))
                early_floor = bool(pre_frozen_diagnostics.get('skipped_reason') == 'comparator_direct_multihorizon_at_numerical_floor')
                if pre_frozen_diagnostics.get('accepted', False) or early_floor:
                    combined = {'generic_joint_witness_multihorizon': {'triggered': False, 'accepted': False, 'max_internal_substep': 0.02, 'skipped_reason': 'pre_frozen_equivariant_closure_accepted' if pre_frozen_diagnostics.get('accepted', False) else 'pre_frozen_comparator_at_numerical_floor', 'frozen_predecessor_executed': False, 'scheduling_policy': 'exact_koopman_witnessed_equivariant_closure_precedes_frozen_and_broader_joint_search'}, 'generic_signed_coordinate_orbit_multiroot': dict(pre_frozen_diagnostics), 'accepted': bool(pre_frozen_diagnostics.get('accepted', False))}
                    return (pre_frozen_out, combined)
            except Exception as exc:
                pre_frozen_diagnostics = {'triggered': True, 'accepted': False, 'skipped_reason': 'pre_frozen_affine_preflight_exception'}
            try:
                pre_result = pre_joint(incumbent, candidates, flow_source, reference, dt, dimension)
                if isinstance(pre_result, tuple):
                    (pre_out, pre_original_diagnostics) = pre_result
                else:
                    (pre_out, pre_original_diagnostics) = (pre_result, {})
                if has_only_affine_active_terms(pre_out, reference, int(dimension)):
                    (pre_out, preflight_diagnostics) = _signed_orbit_challenge(engine, incumbent, pre_out, candidates, flow_source, reference, float(dt), int(dimension))
                    terminal_floor = bool(preflight_diagnostics.get('skipped_reason') == 'comparator_direct_multihorizon_at_numerical_floor')
                    if preflight_diagnostics.get('accepted', False) or terminal_floor:
                        combined = dict(pre_original_diagnostics)
                        combined['generic_joint_witness_multihorizon'] = {'triggered': False, 'accepted': False, 'max_internal_substep': 0.02, 'skipped_reason': 'pre_joint_equivariant_closure_accepted' if preflight_diagnostics.get('accepted', False) else 'pre_joint_comparator_at_numerical_floor', 'scheduling_policy': 'exact_koopman_witnessed_equivariant_closure_precedes_broader_joint_structure_search'}
                        combined['generic_signed_coordinate_orbit_multiroot'] = dict(preflight_diagnostics)
                        if pre_frozen_diagnostics is not None:
                            combined['generic_signed_pre_frozen_affine_preflight'] = dict(pre_frozen_diagnostics)
                        combined['accepted'] = bool(pre_original_diagnostics.get('accepted', False) or preflight_diagnostics.get('accepted', False))
                        return (pre_out, combined)
            except Exception as exc:
                preflight_diagnostics = {'triggered': True, 'accepted': False, 'skipped_reason': 'pre_joint_affine_preflight_exception'}
        predecessor_token = None
        if pre_result is not None:
            predecessor_token = (id(incumbent), id(candidates), id(flow_source), id(reference), float(dt), int(dimension))
            engine._GENERIC_JOINT_ONE_SHOT_PREDECESSOR_RESULT = {'token': predecessor_token, 'result': pre_result}
        try:
            original_result = original(incumbent, candidates, flow_source, reference, dt, dimension)
        finally:
            predecessor_cache = getattr(engine, '_GENERIC_JOINT_ONE_SHOT_PREDECESSOR_RESULT', None)
            if predecessor_token is not None and isinstance(predecessor_cache, dict) and (predecessor_cache.get('token') == predecessor_token):
                delattr(engine, '_GENERIC_JOINT_ONE_SHOT_PREDECESSOR_RESULT')
        if isinstance(original_result, tuple):
            (original_out, original_diagnostics) = original_result
        else:
            (original_out, original_diagnostics) = (original_result, {})
        joint = dict(original_diagnostics.get('generic_joint_witness_multihorizon', {}))
        narrow_before_broad_reason = 'unanimous_nonfoundational_switch_requires_narrow_multiroot_closure_before_broad_joint_search'
        signed_entry_reasons = {'incumbent_outside_single_nonlinear_witness_closure', 'frozen_flow_preserved_incumbent_public_structure', 'no_unanimous_multihorizon_state_space_improvement', 'primary_heldout_multihorizon_unanimous_rollback', narrow_before_broad_reason}
        fallback_joint_diagnostics = None
        affine_foundational_guard_accept = bool(joint.get('skipped_reason') == 'primary_heldout_multihorizon_unanimous_accept' and has_only_affine_active_terms(original_out, reference, int(dimension)))
        if joint.get('skipped_reason') not in signed_entry_reasons and (not affine_foundational_guard_accept):
            signed_diagnostics = {'triggered': False, 'accepted': False, 'skipped_reason': 'upstream_not_eligible_for_signed_or_equivariance_closure'}
            out = dict(original_out)
        else:
            previous_post_reduction_final = bool(getattr(engine, '_SIGNED_ORBIT_POST_REDUCTION_FINAL', False))
            try:
                engine._SIGNED_ORBIT_POST_REDUCTION_FINAL = True
                (out, signed_diagnostics) = _signed_orbit_challenge(engine, incumbent, original_out, candidates, flow_source, reference, float(dt), int(dimension))
            except Exception as exc:
                out = dict(original_out)
                signed_diagnostics = {'triggered': True, 'accepted': False, 'skipped_reason': 'signed_orbit_extension_exception'}
            finally:
                engine._SIGNED_ORBIT_POST_REDUCTION_FINAL = bool(previous_post_reduction_final)
            signed_terminal = bool(signed_diagnostics.get('accepted', False) or signed_diagnostics.get('skipped_reason') == 'comparator_direct_multihorizon_at_numerical_floor')
            if joint.get('skipped_reason') == narrow_before_broad_reason and (not signed_terminal):
                try:
                    (fallback_out, fallback_joint_diagnostics) = _joint_challenge(engine, out, [incumbent] + list(candidates), flow_source, reference, float(dt), int(dimension))
                    if fallback_joint_diagnostics.get('accepted', False):
                        out = dict(fallback_out)
                except Exception as exc:
                    fallback_joint_diagnostics = {'triggered': True, 'accepted': False, 'skipped_reason': 'post_signed_broad_joint_fallback_exception'}
        combined = dict(original_diagnostics)
        if pre_frozen_diagnostics is not None:
            combined['generic_signed_pre_frozen_affine_preflight'] = dict(pre_frozen_diagnostics)
        if preflight_diagnostics is not None:
            combined['generic_signed_pre_joint_affine_preflight'] = dict(preflight_diagnostics)
        combined['generic_signed_coordinate_orbit_multiroot'] = dict(signed_diagnostics)
        if fallback_joint_diagnostics is not None:
            combined['generic_joint_witness_multihorizon_post_signed_fallback'] = dict(fallback_joint_diagnostics)
        combined['accepted'] = bool(original_diagnostics.get('accepted', False) or signed_diagnostics.get('accepted', False) or (fallback_joint_diagnostics is not None and fallback_joint_diagnostics.get('accepted', False)))
        return (out, combined)
    engine.koopman_candidate_flow_challenge_operator_generic = extended
    engine._GENERIC_SIGNED_ORBIT_INSTALLED = True
    return engine

def _dual_public_row(engine, candidate, reference, dimension):
    (terms, coefficients, mask, key) = engine._public_flow_structure(candidate, reference, int(dimension))
    coefficients = np.asarray(coefficients, float)
    mask = np.asarray(mask, bool)
    return {'terms': list(terms), 'coefficients': coefficients, 'mask': mask, 'key': key, 'parameter_count': int(np.count_nonzero(mask)), 'complexity': float(engine.candidate_structural_cost({'terms': list(terms), 'C': coefficients}, reference))}

def _dual_label_free_scores(engine, candidate, flow_source, reference, dt, dimension):
    row = _dual_public_row(engine, candidate, reference, int(dimension))
    trajectories = engine._flow_source_trajectories(flow_source, int(dimension))
    if not trajectories:
        raise ValueError('no ordered raw trajectory')
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    base_horizon = max(2, min(8, int(32 // internal_steps)))
    (folds, heldout_axis) = engine._operator_generic_rotating_flow_folds(trajectories, int(base_horizon), maximum_folds=5)
    weak = engine._candidate_weak_integral_rotating_crossfit_bic(row['terms'], row['coefficients'], row['mask'], folds, float(dt), int(dimension), maximum_lag=int(base_horizon))
    states = np.concatenate(trajectories, axis=0)
    scale = np.std(states, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    horizons = tuple((int(base_horizon) * int(multiplier) for multiplier in (1, 2, 4) if any((np.asarray(trajectory).shape[0] > int(base_horizon) * int(multiplier) for trajectory in trajectories))))
    direct_mse = _direct_fixed_flow_multihorizon_mse(engine, row['terms'], row['coefficients'], trajectories, float(dt), int(dimension), horizons, scale)
    direct = [{'block_steps': int(horizon), 'mse': float(mse)} for (horizon, mse) in zip(horizons, direct_mse)]
    return {'independent_trajectory_count': int(len(trajectories)), 'parameter_count': int(row['parameter_count']), 'structural_complexity': float(row['complexity']), 'rotating_heldout_axis': str(heldout_axis), 'weak_crossfit_bic': float(weak['bic']), 'weak_crossfit_mse': float(weak['mse']), 'weak_fold_mse': tuple((float(value) for value in weak['fold_mse'])), 'direct_multihorizon': tuple(direct), 'public_key': str(row['key'])}

def _dual_cross_evidence_dominance(baseline, challenger):
    baseline_direct = tuple(baseline['direct_multihorizon'])
    challenger_direct = tuple(challenger['direct_multihorizon'])
    paired_direct = list(zip(baseline_direct, challenger_direct))
    direct_unanimous = bool(len(paired_direct) >= 2 and all((int(baseline_row['block_steps']) == int(challenger_row['block_steps']) and float(challenger_row['mse']) < float(baseline_row['mse']) for (baseline_row, challenger_row) in paired_direct)))
    paired_folds = list(zip(tuple(baseline['weak_fold_mse']), tuple(challenger['weak_fold_mse'])))
    fold_wins = int(sum((float(challenger_value) < float(baseline_value) for (baseline_value, challenger_value) in paired_folds)))
    fold_majority = bool(paired_folds and fold_wins > len(paired_folds) / 2.0)
    nonincreasing_dimension = bool(int(challenger['parameter_count']) <= int(baseline['parameter_count']))
    nonincreasing_description = bool(float(challenger['structural_complexity']) <= float(baseline['structural_complexity']))
    strictly_simpler = bool(int(challenger['parameter_count']) < int(baseline['parameter_count']) or float(challenger['structural_complexity']) < float(baseline['structural_complexity']))
    challenger_mse = [float(row['mse']) for row in challenger_direct if np.isfinite(float(row['mse'])) and float(row['mse']) > 0.0]
    noise_floor_plateau = bool(len(challenger_mse) >= 3 and challenger_mse[-1] <= math.sqrt(2.0) * challenger_mse[0])
    return {'direct_multihorizon_unanimous_improvement': bool(direct_unanimous), 'weak_fold_win_count': int(fold_wins), 'weak_fold_count': int(len(paired_folds)), 'strict_weak_fold_majority': bool(fold_majority), 'unanimous_weak_fold_improvement': bool(paired_folds and fold_wins == len(paired_folds)), 'nonincreasing_parameter_dimension': bool(nonincreasing_dimension), 'nonincreasing_structural_description': bool(nonincreasing_description), 'strictly_simpler': bool(strictly_simpler), 'fourfold_horizon_noise_floor_plateau': bool(noise_floor_plateau), 'strict_structural_dominance': bool(direct_unanimous and fold_majority and nonincreasing_dimension and nonincreasing_description and strictly_simpler), 'stable_rescue_dominance': bool(direct_unanimous and (noise_floor_plateau or (paired_folds and fold_wins == len(paired_folds))))}

def _dual_at_numerical_floor(engine, scores, dt):
    evidence_floor = float(engine._candidate_flow_numerical_evidence_mse_floor(0.02))
    rows = tuple(scores['direct_multihorizon'])
    return bool(len(rows) >= 2 and all((float(row['mse']) <= evidence_floor * max(1.0, (float(row['block_steps']) * abs(float(dt))) ** 2) for row in rows)))

def _dual_absolute_multievidence_resolution(engine, scores):
    direct_mse = [float(row['mse']) for row in tuple(scores.get('direct_multihorizon', ())) if np.isfinite(float(row.get('mse', float('inf')))) and float(row.get('mse', float('inf'))) >= 0.0]
    weak_fold_mse = [float(value) for value in scores.get('weak_fold_mse', ()) if np.isfinite(float(value)) and float(value) >= 0.0]
    normalized_tolerance = float(max(engine._candidate_flow_numerical_evidence_mse_floor(0.02), float(engine.EPS)))
    return bool(int(scores.get('parameter_count', 0)) > 0 and len(direct_mse) >= 3 and all((value <= normalized_tolerance for value in direct_mse)) and bool(weak_fold_mse) and all((value <= normalized_tolerance for value in weak_fold_mse)))
def rank_residual_prefit_rows(rows, diversity_policy=None):
    ranked = sorted(rows, key=lambda row: (-(row[0] / (1.0 + 0.06 * row[1])), row[1], row[3].name))
    return [row[3] for row in ranked]
import sys as _standalone_sys
install(_standalone_sys.modules[__name__])
install_signed_orbit(_standalone_sys.modules[__name__])
_ENGINE = _standalone_sys.modules[__name__]
_generic_search_with_symmetry = koopman_candidate_flow_challenge_operator_generic

def _generic_registered_primitive_exact_normal_form(expr):
    import sympy as sp
    transformed = expr
    sqrtabs = sp.Function('sqrtabs')
    replacements = {}
    real_power_bases = []
    for node in sorted(transformed.atoms(sqrtabs), key=lambda item: str(item)):
        if len(node.args) != 1 or not isinstance(node.args[0], sp.Pow):
            continue
        (base, exponent) = node.args[0].as_base_exp()
        if exponent == 2:
            replacements[node] = sp.Abs(base)
            real_power_bases.append(base)
    if replacements:
        transformed = transformed.xreplace(replacements)
        power_replacements = {}
        for power in sorted(transformed.atoms(sp.Pow), key=lambda item: str(item)):
            (base, exponent) = power.as_base_exp()
            if base not in real_power_bases or not bool(exponent.is_Integer) or int(exponent) < 2:
                continue
            integer = int(exponent)
            power_replacements[power] = sp.Abs(base) ** integer if integer % 2 == 0 else base * sp.Abs(base) ** (integer - 1)
        transformed = transformed.xreplace(power_replacements)
    if _display_expr_complexity(transformed) <= 96:
        variants = [transformed]
        try:
            variants.append(sp.Add(*(sp.cancel(term) for term in sp.Add.make_args(sp.expand(transformed)))))
        except Exception:
            pass
        try:
            variants.append(sp.cancel(transformed))
        except Exception:
            pass
        for atom in sorted(transformed.atoms(sp.Function), key=lambda item: str(item)):
            try:
                variants.append(sp.apart(transformed, atom))
            except Exception:
                pass
        transformed = min(variants, key=lambda candidate: (_display_expr_complexity(candidate), str(candidate)))
    return transformed

def _generic_arithmetic_canonical_display_rhs(rhs: str, d: int) -> str:
    cache_key = ('rhs', str(rhs), int(d), float(EQUATION_TOL))
    cached = _COMPUTE_DISPLAY_CACHE.get(cache_key) if _COMPUTE_CACHE_ENABLED else None
    if cached is not None:
        return cached
    try:
        import sympy as sp
        symbols = {f'x{i + 1}': sp.Symbol(f'x{i + 1}') for i in range(int(d))}
        symbols['t'] = sp.Symbol('t')
        local = dict(symbols)
        local.update({'sin': sp.sin, 'cos': sp.cos, 'tanh': sp.tanh, 'exp': sp.exp, 'abs': sp.Abs, 'Abs': sp.Abs, 'logabs': sp.Function('logabs'), 'sqrtabs': sp.Function('sqrtabs')})
        expr = sp.sympify(str(rhs).replace('^', '**'), locals=local)
        expr = _display_prune_small_additive_terms(expr, EQUATION_TOL)
        expr = _generic_registered_primitive_exact_normal_form(expr)
        rendered = str(expr).replace('**', '^')
        if _COMPUTE_CACHE_ENABLED:
            _COMPUTE_DISPLAY_CACHE.put(cache_key, rendered, len(str(rhs).encode('utf-8')) + len(rendered.encode('utf-8')) + 256)
        return rendered
    except Exception:
        return rhs
_BASE_CANDIDATE_CLOSURE_CERTIFIED = _ENGINE.candidate_closure_certified

def _generic_multievidence_required_closure_certified(candidate, validation_windows, dt, dimension):
    try:
        return bool(_BASE_CANDIDATE_CLOSURE_CERTIFIED(candidate, validation_windows, float(dt), int(dimension)) and _generic_foundational_dag_resolution(candidate, int(dimension), validation_windows))
    except Exception:
        return False
candidate_closure_certified = _generic_multievidence_required_closure_certified

def _generic_fixed_support_internal_parameter_refinement(candidate, flow_source, reference, dt, dimension):
    diagnostic = {'triggered': False, 'accepted': False}
    trajectories = _ENGINE._flow_source_trajectories(flow_source, int(dimension))
    if not trajectories:
        diagnostic['skipped_reason'] = 'no_ordered_raw_trajectory'
        return (None, diagnostic)
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    block_steps = max(1, min(8, int(32 // internal_steps)))
    (fitting, scoring, _) = _ENGINE._operator_generic_flow_split(trajectories, int(block_steps))
    if not fitting or not scoring:
        diagnostic['skipped_reason'] = 'insufficient_heldout_flow_blocks'
        return (None, diagnostic)
    try:
        (terms, coefficients, mask, _) = _ENGINE._public_flow_structure(candidate, reference, int(dimension))
        fitting_states = np.concatenate(fitting, axis=0)
        scale = np.std(fitting_states, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
        frozen = _ENGINE._latent_block_candidate_flow_score(terms, coefficients, mask, scoring, float(dt), int(dimension), scale, block_steps=int(block_steps), max_substep=0.02, max_nfev=60)
    except Exception as exc:
        diagnostic['skipped_reason'] = 'frozen_support_score_unavailable'
        return (None, diagnostic)
    numerical_floor = max(1024.0 * np.finfo(float).eps, float(min(0.02, abs(float(dt))) ** 8))
    convergence_tolerance = max(float(numerical_floor), float(_ENGINE.EPS))
    if not float(numerical_floor) < float(frozen['mse']) <= float(convergence_tolerance):
        diagnostic['skipped_reason'] = 'support_not_in_parameter_refinement_resolution_band'
        return (None, diagnostic)
    (refined, refinement) = _ENGINE._converged_same_support_affine_refinement(candidate, reference, trajectories, fitting, scoring, frozen, float(numerical_floor), float(dt), int(dimension), int(block_steps))
    diagnostic.update(refinement)
    return (refined, diagnostic)

def _generic_scalar_zero_algebraic_simplify(node):
    if not isinstance(node, _ENGINE.Term):
        return node
    if node.op in ('const', 'c', 'x'):
        return node
    children = tuple((_generic_scalar_zero_algebraic_simplify(child) if isinstance(child, _ENGINE.Term) else child for child in node.children))

    def scalar_value(value):
        if isinstance(value, _ENGINE.Term) and value.op == 'const':
            return 1.0
        if isinstance(value, _ENGINE.Term) and value.op == 'c':
            return float(value.children[0])
        return None
    if node.op == 'add':
        (left, right) = children
        left_scalar = scalar_value(left)
        right_scalar = scalar_value(right)
        if left_scalar == 0.0:
            return right
        if right_scalar == 0.0:
            return left
        return _ENGINE.add(left, right, node.role)
    if node.op == 'mul':
        (left, right) = children
        left_scalar = scalar_value(left)
        right_scalar = scalar_value(right)
        if left_scalar == 0.0 or right_scalar == 0.0:
            return _ENGINE.cval(0.0, node.role)
        if isinstance(left, _ENGINE.Term) and left.op == 'const':
            return right
        if isinstance(right, _ENGINE.Term) and right.op == 'const':
            return left
        return _ENGINE.mul(left, right, node.role)
    if node.op == 'div':
        (left, right) = children
        left_scalar = scalar_value(left)
        right_scalar = scalar_value(right)
        if left_scalar == 0.0:
            return _ENGINE.cval(0.0, node.role)
        if isinstance(right, _ENGINE.Term) and right.op == 'const':
            return left
        return _ENGINE.div(left, right, node.role)
    if len(children) == 1 and isinstance(children[0], _ENGINE.Term):
        return _ENGINE.unary(node.op, children[0], node.role)
    raise ValueError('unsupported generic DAG node during scalar deletion')

def _generic_parameterized_witnessed_shared_child(child, dimension):
    parsed = _ENGINE.affine_form(child)
    if parsed is None or not parsed[0]:
        if _ENGINE.term_scalar_leaf_values(child):
            return child
        return _ENGINE.mul(_ENGINE.cval(1.0), child)
    (weights, intercept) = parsed
    pieces = []
    for coordinate in sorted((int(index) for index in weights)):
        value = float(weights[int(coordinate)])
        if value == 0.0:
            continue
        pieces.append(_ENGINE.mul(_ENGINE.cval(value), _ENGINE.state(int(coordinate))))
    if not pieces:
        return _ENGINE.mul(_ENGINE.cval(1.0), child)
    rebuilt = pieces[0]
    for piece in pieces[1:]:
        rebuilt = _ENGINE.add(rebuilt, piece)
    rebuilt = _ENGINE.add(rebuilt, _ENGINE.cval(float(intercept)))
    return rebuilt

def _generic_is_multicoordinate_unary_of_shared_child(root):
    if not isinstance(root, _ENGINE.Term) or root.op in ('const', 'c', 'x', 'add', 'mul', 'div') or len(root.children) != 1 or (not isinstance(root.children[0], _ENGINE.Term)):
        return False
    parsed = _ENGINE.affine_form(root.children[0])
    if parsed is None:
        return False
    (weights, _) = parsed
    return sum((abs(float(value)) > 0.0 for value in weights.values())) >= 2

def _generic_is_affine_unary_of_shared_child(root):
    if not isinstance(root, _ENGINE.Term) or root.op in ('const', 'c', 'x', 'add', 'mul', 'div') or len(root.children) != 1 or (not isinstance(root.children[0], _ENGINE.Term)):
        return False
    parsed = _ENGINE.affine_form(root.children[0])
    if parsed is None:
        return False
    (weights, _) = parsed
    return any((abs(float(value)) > 0.0 for value in weights.values()))

def _generic_has_direct_affine_unary_anchor(candidate):
    try:
        coefficients = np.asarray(candidate['C'], float)
        return any((isinstance(term, _ENGINE.Term) and _generic_is_affine_unary_of_shared_child(term) for (term, _) in _ENGINE.canonical_active_terms_and_amplitudes(candidate['terms'], coefficients)))
    except Exception:
        return False

def _generic_affine_unary_resolution_support(candidate):
    try:
        coefficients = np.asarray(candidate['C'], float)
        nonlinear_count = 0
        direct_affine_unary_count = 0
        for (term, _) in _ENGINE.canonical_active_terms_and_amplitudes(candidate['terms'], coefficients):
            if not isinstance(term, _ENGINE.Term):
                return False
            if term.op in ('const', 'c', 'x'):
                continue
            if _generic_is_affine_unary_of_shared_child(term):
                nonlinear_count += 1
                direct_affine_unary_count += 1
                continue
            if term.op == 'mul' and len(term.children) == 2:
                (left, right) = term.children
                if isinstance(left, _ENGINE.Term) and isinstance(right, _ENGINE.Term) and (left.op == 'x' and _generic_is_affine_unary_of_shared_child(right) or (right.op == 'x' and _generic_is_affine_unary_of_shared_child(left))):
                    nonlinear_count += 1
                    continue
            return False
        return nonlinear_count > 0 and direct_affine_unary_count > 0
    except Exception:
        return False

def _generic_contains_shared_argument_unary_product(root):
    if not isinstance(root, _ENGINE.Term):
        return False
    if root.op == 'mul' and len(root.children) == 2:
        (left, right) = root.children
        if all((isinstance(node, _ENGINE.Term) and node.op not in ('const', 'c', 'x', 'add', 'mul', 'div') and (len(node.children) == 1) and isinstance(node.children[0], _ENGINE.Term) for node in (left, right))):
            if _ENGINE.generic_term_topology_key(left.children[0]) == _ENGINE.generic_term_topology_key(right.children[0]):
                return True
    return any((_generic_contains_shared_argument_unary_product(child) for child in root.children if isinstance(child, _ENGINE.Term)))

def _generic_contains_shared_argument_unary_self_product(root):
    if not isinstance(root, _ENGINE.Term):
        return False
    if root.op == 'mul' and len(root.children) == 2:
        (left, right) = root.children
        if all((isinstance(node, _ENGINE.Term) and node.op not in ('const', 'c', 'x', 'add', 'mul', 'div') and (len(node.children) == 1) and isinstance(node.children[0], _ENGINE.Term) for node in (left, right))):
            if str(left.op) == str(right.op) and _ENGINE.generic_term_topology_key(left.children[0]) == _ENGINE.generic_term_topology_key(right.children[0]):
                return True
    return any((_generic_contains_shared_argument_unary_self_product(child) for child in root.children if isinstance(child, _ENGINE.Term)))

def _generic_has_reused_parameterized_subdag(root):
    counts = {}

    def visit(node, is_root=False):
        if not isinstance(node, _ENGINE.Term):
            return
        if not is_root and node.op not in ('const', 'c', 'x') and _ENGINE.term_scalar_leaf_values(node):
            key = _ENGINE.term_structural_key(node)
            counts[key] = int(counts.get(key, 0)) + 1
        for child in node.children:
            if isinstance(child, _ENGINE.Term):
                visit(child, False)
    visit(root, True)
    return any((int(value) >= 2 for value in counts.values()))

def _generic_witnessed_multiplication_continuation_sources(witness_library, fitting_array, scoring_array, reference, dt, dimension, proposal_cap=24, source_cap=8):
    diagnostic = {'triggered': False}
    existing_topologies = {_ENGINE.generic_term_topology_key(term) for term in witness_library if isinstance(term, _ENGINE.Term)}
    coordinates = [_ENGINE.state(index) for index in range(int(dimension))]
    raw = []
    for witnessed in witness_library:
        if not isinstance(witnessed, _ENGINE.Term) or witnessed.op in ('const', 'c'):
            continue
        for coordinate in coordinates:
            product = _generic_canonical_product(witnessed, coordinate)
            if _ENGINE.generic_term_topology_key(product) in existing_topologies:
                continue
            raw.append(product)
    raw = _ENGINE.unique_generic_topologies(_ENGINE.dedupe(raw))
    if not raw:
        diagnostic['skipped_reason'] = 'no_novel_witnessed_multiplication'
        return ([], diagnostic)
    context = _ENGINE.generic_crossfit_context(fitting_array)
    scores = _ENGINE.generic_crossfit_scores(raw, context)
    ranked = []
    for root in raw:
        key = _ENGINE.term_structural_key(root)
        score = scores.get(key)
        if score is None or not np.isfinite(score):
            continue
        ranked.append((-float(score), float(_ENGINE.operator_complexity(root)), int(len(_ENGINE.term_scalar_leaf_values(root))), key, root))
    ranked.sort(key=lambda row: row[:4])
    evidence_width = max(1, int(proposal_cap) // 2)
    description_width = max(1, int(proposal_cap) - evidence_width)
    proposal_catalog = {row[3]: row for row in ranked[:min(evidence_width, len(ranked))]}
    for row in sorted(ranked, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:min(description_width, len(ranked))]:
        proposal_catalog.setdefault(row[3], row)
    retained = sorted(proposal_catalog.values(), key=lambda row: row[:4])
    projected_rows = []
    for (_, _, _, root_key, root) in retained:
        try:
            projected = _ENGINE.candidate(fitting_array, scoring_array, float(dt), int(dimension), [root], 'operator_generic_witnessed_multiplication_continuation', projection_only=True)
            if projected is None:
                continue
            (terms, coefficients, mask, public_key) = _ENGINE._public_flow_structure(projected, reference, int(dimension))
            coefficients = np.asarray(coefficients, float)
            mask = np.asarray(mask, bool)
            active_keys = {_ENGINE.term_structural_key(term) for (row_index, term) in enumerate(terms) if row_index < mask.shape[0] and np.any(mask[int(row_index)]) and np.any(np.abs(coefficients[int(row_index)]) > 0.0)}
            if root_key not in active_keys:
                continue
            snapshot_mse = float(_ENGINE.candidate_snapshot_quadrature_mse(projected, reference, float(dt), int(dimension)))
            public_cost = float(_ENGINE.candidate_structural_cost({'terms': list(terms), 'C': coefficients}))
            parameter_count = int(np.count_nonzero(mask))
            if np.isfinite(snapshot_mse) and np.isfinite(public_cost):
                projected_rows.append((snapshot_mse, parameter_count, public_cost, str(public_key), root_key, projected))
        except Exception:
            continue
    projected_rows.sort(key=lambda row: row[:4])
    source_evidence_width = max(1, int(source_cap) // 2)
    source_description_width = max(1, int(source_cap) - source_evidence_width)
    source_catalog = {row[3]: row for row in projected_rows[:min(source_evidence_width, len(projected_rows))]}
    for row in sorted(projected_rows, key=lambda item: (int(item[1]), float(item[2]), float(item[0]), item[3]))[:min(source_description_width, len(projected_rows))]:
        source_catalog.setdefault(row[3], row)
    selected = sorted(source_catalog.values(), key=lambda row: row[:4])
    diagnostic['triggered'] = bool(selected)
    return ([row[5] for row in selected], diagnostic)

def _affine_parallel_limit_blas():
    global _AFFINE_PARALLEL_NUMERICAL_CONTEXT
    try:
        from threadpoolctl import threadpool_limits
        _AFFINE_PARALLEL_NUMERICAL_CONTEXT = threadpool_limits(limits=1, user_api='blas')
        _AFFINE_PARALLEL_NUMERICAL_CONTEXT.__enter__()
    except ImportError:
        _AFFINE_PARALLEL_NUMERICAL_CONTEXT = None

def _affine_parallel_configuration():
    names = ('EPS', 'RIDGE_LAMBDA', 'SCALE_CORRECT_NUMERIC_BASIS', 'COEF_TOL', 'EQUATION_TOL', 'MIN_STRUCTURE_SWITCH_DELTA_BIC', 'MIN_PREDICTIVE_AIC_RELATIVE_LIKELIHOOD', 'EXPORT_COEF_REL_FLOOR', 'MDL_COMPLEXITY_WEIGHT', 'MIN_HELDOUT_IMPROVEMENT_FRACTION', 'GENERATOR_SCALE_MAX', 'MAX_ACTIVE_PER_DIM', '_KOOPMAN_PARALLEL_MAX_WORKERS')
    return {name: globals()[name] for name in names}

def _affine_parallel_apply_configuration(payload):
    for name, value in payload.get('_parallel_configuration', {}).items():
        globals()[str(name)] = value

def _affine_parallel_initializer(mode, payload):
    global _AFFINE_PARALLEL_STATE, _AFFINE_IN_SUBPROCESS, _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR, _FLOW_SUBPROCESS_THREAD_WORKERS
    _AFFINE_PARALLEL_STATE = (str(mode), payload)
    _AFFINE_IN_SUBPROCESS = True
    _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR = 0
    _FLOW_SUBPROCESS_THREAD_WORKERS = max(1, int(payload.get('_flow_subprocess_thread_workers', 1)))
    _AFFINE_SHARED_WEAK_SUPPORT_CACHE.clear()
    _affine_parallel_apply_configuration(payload)
    _affine_parallel_limit_blas()

def _affine_isolated_single_initializer():
    global _AFFINE_IN_SUBPROCESS, _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR, _FLOW_SUBPROCESS_THREAD_WORKERS
    _AFFINE_IN_SUBPROCESS = True
    _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR = 0
    _FLOW_SUBPROCESS_THREAD_WORKERS = 1
    _affine_parallel_limit_blas()

def _affine_isolated_single_worker(call):
    global _AFFINE_PARALLEL_STATE, _FLOW_SUBPROCESS_THREAD_WORKERS
    (mode, payload, task) = call
    reset_search_caches()
    _AFFINE_SHARED_WEAK_SUPPORT_CACHE.clear()
    _affine_parallel_apply_configuration(payload)
    _FLOW_SUBPROCESS_THREAD_WORKERS = max(1, int(_KOOPMAN_PARALLEL_MAX_WORKERS))
    _AFFINE_PARALLEL_STATE = (str(mode), payload)
    try:
        return _affine_parallel_worker(task)
    finally:
        _AFFINE_PARALLEL_STATE = None
        reset_search_caches()
        _shutdown_flow_internal_thread_pool()
        import gc
        gc.collect()

def _affine_isolated_single_executor():
    global _AFFINE_ISOLATED_SINGLE_EXECUTOR
    if _AFFINE_ISOLATED_SINGLE_EXECUTOR is None:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        _AFFINE_ISOLATED_SINGLE_EXECUTOR = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_affine_isolated_single_initializer,
            max_tasks_per_child=16,
        )
    return _AFFINE_ISOLATED_SINGLE_EXECUTOR

def _shutdown_affine_isolated_single_executor():
    global _AFFINE_ISOLATED_SINGLE_EXECUTOR
    executor = _AFFINE_ISOLATED_SINGLE_EXECUTOR
    _AFFINE_ISOLATED_SINGLE_EXECUTOR = None
    if executor is not None:
        executor.shutdown(wait=True, cancel_futures=False)

def _affine_parallel_fork_initializer():
    global _AFFINE_IN_SUBPROCESS, _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR, _FLOW_SUBPROCESS_THREAD_WORKERS
    _AFFINE_IN_SUBPROCESS = True
    _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR = 0
    _FLOW_SUBPROCESS_THREAD_WORKERS = max(1, int(_AFFINE_PARALLEL_STATE[1].get('_flow_subprocess_thread_workers', 1))) if _AFFINE_PARALLEL_STATE is not None else 1
    _AFFINE_SHARED_WEAK_SUPPORT_CACHE.clear()
    if _AFFINE_PARALLEL_STATE is not None:
        _affine_parallel_apply_configuration(_AFFINE_PARALLEL_STATE[1])
    _affine_parallel_limit_blas()

def _affine_approved_projection_task(task):
    payload = _AFFINE_PARALLEL_STATE[1]
    (kind, index) = task
    fitting_array = payload['fitting_array']
    scoring_array = payload['scoring_array']
    dt = float(payload['dt'])
    dimension = int(payload['dimension'])
    observed_cloud = payload['observed_cloud']
    try:
        if str(kind) == 'joint':
            roots = list(payload['joint_roots'][int(index)])
            tag = 'operator_generic_approved_shared_child_joint_projection'
        else:
            roots = [payload['atomic_roots'][int(index)]]
            tag = 'operator_generic_approved_atomic_production'
        projected = _ENGINE.candidate(fitting_array, scoring_array, dt, dimension, roots, tag)
        if projected is None or _ENGINE.candidate_has_observed_domain_pole(projected, observed_cloud):
            return (str(kind), int(index), None, None)
        return (str(kind), int(index), projected, None)
    except Exception as exc:
        return (str(kind), int(index), None, repr(exc))

def _affine_source_projection_task(source_index):
    global _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR
    payload = _AFFINE_PARALLEL_STATE[1]
    if _AFFINE_IN_SUBPROCESS and _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR >= 64:
        _CANDIDATE_CACHE.clear()
        _OPERATOR_FIT_CACHE.clear()
        _WINDOW_LOSS_CACHE.clear()
        _NECESSITY_CACHE.clear()
        _TERM_VALUE_CACHE.clear()
        _SAFE_TERM_VALUE_CACHE.clear()
        _TERM_STATS_CACHE.clear()
        _FEATURE_CACHE.clear()
        _TARGET_RMS_SCALE_CACHE.clear()
        _SEMIGROUP_TARGET_SCALE_CACHE.clear()
        _EXPORT_COMPLEXITY_CACHE.clear()
        _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR = 0
    _SOURCE_PROJECTION_TASKS_SINCE_CACHE_CLEAR += 1
    (terms, tag, required_novel_names) = payload['sources'][int(source_index)]
    cand = _ENGINE.candidate(payload['Xtr'], payload['Xva'], float(payload['dt']), int(payload['dimension']), terms, tag)
    if cand is not None and required_novel_names and (not any((term.role != 'base' and _ENGINE.term_structural_key(term) in required_novel_names for (_, term, _) in _ENGINE.active_terms_and_support(cand['terms'], cand['C'])))):
        cand = None
    return (int(source_index), cand)

def _affine_weak_evidence_key(tuning_fit, tuning_score, state_cloud, dt, dimension, block_steps):
    digest = hashlib.sha256()
    digest.update(repr((float(dt), int(dimension), int(block_steps))).encode('ascii'))
    for group in (tuning_fit, tuning_score, (state_cloud,)):
        digest.update(repr(len(group)).encode('ascii'))
        for values in group:
            array = np.ascontiguousarray(np.asarray(values, float))
            digest.update(repr(array.shape).encode('ascii'))
            digest.update(array.dtype.str.encode('ascii'))
            digest.update(array.tobytes())
    return digest.digest()

def _affine_root_output_weak_batch(root, payload):
    dimension = int(payload['dimension'])
    fitting_trajectories = payload['tuning_fit']
    scoring_trajectories = payload['tuning_score']
    dt = float(payload['dt'])
    maximum_lag = int(payload['block_steps'])
    terms = _ENGINE.canonical_candidate_terms([root], dimension)
    base_count = len(terms) - 1
    design_rows = []
    target_rows = []
    fitting_lags = set()
    for trajectory in fitting_trajectories:
        values = np.asarray(trajectory, float)
        if values.ndim != 2 or values.shape[1] != dimension:
            continue
        maximum_even_lag = min(2 * ((values.shape[0] - 1) // 2), 2 * (maximum_lag // 2))
        if maximum_even_lag < 2:
            continue
        basis = _compute_weak_basis(values, terms, cache_term_values=True)
        for lag in range(2, maximum_even_lag + 1, 2):
            (integrals, targets) = _ENGINE._candidate_weak_integral_simpson_rows(values, basis, dt, int(lag))
            if integrals.shape[0]:
                design_rows.append(integrals)
                target_rows.append(targets)
                fitting_lags.add(int(lag))
    if not design_rows:
        raise ValueError('no weak-integral equations for candidate support')
    design = np.concatenate(design_rows, axis=0)
    targets = np.concatenate(target_rows, axis=0)
    base_design = design[:, :base_count]
    base_coefficients = np.zeros((base_count, dimension), float)
    full_coefficients = np.zeros((len(terms), dimension), float)
    base_ranks = [-1 for _ in range(dimension)]
    full_ranks = [-1 for _ in range(dimension)]
    solve_failures = [None for _ in range(dimension)]
    try:
        (solution, _, rank, _) = _compute_exact_lstsq(base_design, targets, rcond=None)
        solution = np.asarray(solution, float).reshape(base_count, dimension)
        for output_index in range(dimension):
            base_ranks[int(output_index)] = int(rank)
            output_solution = solution[:, int(output_index)]
            if int(rank) == int(base_count) and np.all(np.isfinite(output_solution)):
                base_coefficients[:, int(output_index)] = output_solution
    except Exception as exc:
        solve_failures = [repr(exc) for _ in range(dimension)]
    full_solve_failures = [None for _ in range(dimension)]
    try:
        (solution, _, rank, _) = _compute_exact_lstsq(design, targets, rcond=None)
        solution = np.asarray(solution, float).reshape(len(terms), dimension)
        for output_index in range(dimension):
            full_ranks[int(output_index)] = int(rank)
            output_solution = solution[:, int(output_index)]
            if int(rank) == int(len(terms)) and np.all(np.isfinite(output_solution)):
                full_coefficients[:, int(output_index)] = output_solution
    except Exception as exc:
        full_solve_failures = [repr(exc) for _ in range(dimension)]
    scoring_rows = []
    all_scoring_states = []
    scoring_lags = set()
    for trajectory in scoring_trajectories:
        values = np.asarray(trajectory, float)
        if values.ndim != 2 or values.shape[1] != dimension:
            continue
        all_scoring_states.append(values)
        maximum_even_lag = min(2 * ((values.shape[0] - 1) // 2), 2 * (maximum_lag // 2))
        if maximum_even_lag < 2:
            continue
        basis = _compute_weak_basis(values, terms, cache_term_values=True)
        for lag in range(2, maximum_even_lag + 1, 2):
            (integrals, scoring_targets) = _ENGINE._candidate_weak_integral_simpson_rows(values, basis, dt, int(lag))
            if integrals.shape[0]:
                scoring_rows.append((integrals, scoring_targets))
                scoring_lags.add(int(lag))
    if not scoring_rows or not all_scoring_states:
        raise ValueError('no held-out weak-integral equations')
    state_scale = np.std(np.concatenate(all_scoring_states, axis=0), axis=0)
    state_scale = np.where(np.isfinite(state_scale) & (state_scale > 1e-12), state_scale, 1.0)
    results = []
    for active_output in range(dimension):
        required_failure = full_solve_failures[int(active_output)]
        if required_failure is None:
            required_failure = next((solve_failures[index] for index in range(dimension) if index != int(active_output) and solve_failures[index] is not None), None)
        if required_failure is not None:
            results.append((None, str(required_failure)))
            continue
        coefficients = np.zeros((len(terms), dimension), float)
        coefficients[:base_count, :] = base_coefficients
        coefficients[:, int(active_output)] = full_coefficients[:, int(active_output)]
        output_ranks = list(base_ranks)
        output_ranks[int(active_output)] = int(full_ranks[int(active_output)])
        residual_rows = []
        for (integrals, scoring_targets) in scoring_rows:
            predictions = np.asarray(integrals, float) @ coefficients
            finite = np.all(np.isfinite(predictions), axis=1) & np.all(np.isfinite(scoring_targets), axis=1)
            if np.any(finite):
                residual_rows.append(predictions[finite] - scoring_targets[finite])
        if not residual_rows:
            results.append((None, "ValueError('no held-out weak-integral equations')"))
            continue
        normalized = np.concatenate(residual_rows, axis=0) / state_scale[None, :]
        residual = normalized.reshape(-1)
        mse = float(np.mean(residual * residual))
        observation_count = max(2, int(residual.size))
        mask = np.ones((len(terms), dimension), bool)
        mask[-1, :] = False
        mask[-1, int(active_output)] = True
        parameter_count = int(np.count_nonzero(mask))
        bic = observation_count * math.log(max(mse, np.finfo(float).tiny)) + parameter_count * math.log(observation_count)
        initialization = {'equation_count': int(design.shape[0]), 'used_even_lags': tuple(sorted((int(value) for value in fitting_lags))), 'output_design_ranks': tuple((int(value) for value in output_ranks))}
        weak = {'coefficients': coefficients, 'mse': float(mse), 'bic': float(bic), 'observation_count': int(observation_count), 'parameter_count': int(parameter_count), 'used_even_lags': tuple(sorted((int(value) for value in scoring_lags))), 'initialization': initialization}
        results.append(((terms, mask, weak), None))
    return results

def _affine_initial_weak_task(root_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    root = payload['roots'][int(root_index)]
    dimension = int(payload['dimension'])
    state_cloud = payload['state_cloud']
    evidence_key = payload.get('evidence_key')
    cache_key = None if evidence_key is None else (evidence_key, _ENGINE.term_structural_key(root))
    if cache_key is not None:
        cached = _AFFINE_WEAK_RESULT_CACHE.get(cache_key)
        if cached is not None:
            return (int(root_index), cached)
    records = []
    try:
        batched = _affine_root_output_weak_batch(root, payload)
    except Exception as exc:
        records = [(None, repr(exc)) for _ in range(dimension)]
        if cache_key is not None:
            _AFFINE_WEAK_RESULT_CACHE[cache_key] = records
        return (int(root_index), records)
    parameterization_workspace = {}
    for output_index, (batch_row, batch_error) in enumerate(batched):
        try:
            if batch_row is None:
                records.append((None, batch_error))
                continue
            (terms, mask, weak) = batch_row
            coefficients = np.asarray(weak['coefficients'], float)
            parameterization = _ENGINE._operator_generic_scalar_leaf_parameterization(terms, coefficients, mask, state_cloud, workspace=parameterization_workspace)
            if parameterization is None:
                records.append((None, None))
                continue
            scalar_count = int(len(parameterization['start']))
            penalized = float(weak['bic']) + float(scalar_count * math.log(max(2, int(weak['observation_count']))))
            profile_key = repr((_ENGINE.term_structural_key(root), int(output_index)))
            row = (float(penalized), float(_ENGINE.operator_complexity(root)), int(scalar_count), profile_key, root, terms, coefficients, mask, parameterization)
            records.append((row, None))
        except Exception as exc:
            records.append((None, repr(exc)))
    if cache_key is not None:
        if len(_AFFINE_WEAK_RESULT_CACHE) >= 4096:
            for old_key in tuple(_compute_islice(_AFFINE_WEAK_RESULT_CACHE, 512)):
                _AFFINE_WEAK_RESULT_CACHE.pop(old_key, None)
        _AFFINE_WEAK_RESULT_CACHE[cache_key] = records
    return (int(root_index), records)

def _affine_scalar_zero_task(row_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    row = payload['beam'][int(row_index)]
    (_, _, _, _, _, terms, _, profile_mask, parameterization) = row
    dimension = int(payload['dimension'])
    tuning_fit = payload['tuning_fit']
    tuning_score = payload['tuning_score']
    dt = float(payload['dt'])
    block_steps = int(payload['block_steps'])
    state_cloud = payload['state_cloud']
    neighbors = []
    failures = []
    start = np.asarray(parameterization['start'], float)
    for scalar_index in range(int(start.size)):
        deleted = start.copy()
        deleted[int(scalar_index)] = 0.0
        try:
            deleted_terms = _ENGINE._operator_generic_replace_scalar_leaves(terms, parameterization, deleted)
            deleted_root = _generic_scalar_zero_algebraic_simplify(deleted_terms[-1])
            deleted_terms = _ENGINE.canonical_candidate_terms([deleted_root], dimension)
            deleted_mask = np.zeros((len(deleted_terms), dimension), bool)
            deleted_mask[:-1, :] = True
            active_outputs = np.flatnonzero(profile_mask[-1])
            if active_outputs.size:
                deleted_mask[-1, active_outputs] = True
            deleted_initial = np.zeros((len(deleted_terms), dimension), float)
            deleted_weak = _ENGINE._candidate_weak_integral_validation_bic(deleted_terms, deleted_initial, deleted_mask, tuning_fit, tuning_score, dt, dimension, maximum_lag=block_steps, cache_term_values=True)
            deleted_coefficients = np.asarray(deleted_weak['coefficients'], float)
            deleted_parameterization = _ENGINE._operator_generic_scalar_leaf_parameterization(deleted_terms, deleted_coefficients, deleted_mask, state_cloud)
            if deleted_parameterization is None:
                continue
            deleted_scalar_count = int(len(deleted_parameterization['start']))
            deleted_penalized = float(deleted_weak['bic']) + float(deleted_scalar_count * math.log(max(2, int(deleted_weak['observation_count']))))
            neighbors.append((float(deleted_penalized), float(_ENGINE.operator_complexity(deleted_root)), int(deleted_scalar_count), repr((_ENGINE.term_structural_key(deleted_root), tuple((int(value) for value in active_outputs)))), deleted_root, deleted_terms, deleted_coefficients, deleted_mask, deleted_parameterization))
        except Exception as exc:
            failures.append(repr(exc))
    return (int(row_index), neighbors, failures)

def _affine_scalar_profile_task(row_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    row = payload['beam'][int(row_index)]
    (_, _, _, _, root, terms, coefficients, mask, parameterization) = row
    tuning_fit = payload['tuning_fit']
    tuning_score = payload['tuning_score']
    fitting = payload['fitting']
    scoring = payload['scoring']
    dt = float(payload['dt'])
    dimension = int(payload['dimension'])
    block_steps = int(payload['block_steps'])
    observed_cloud = payload['observed_cloud']
    joint_continuation_root_keys = payload['joint_continuation_root_keys']
    profile_iterations = int(payload['profile_iterations'])
    cache_key = None
    if payload.get('evidence_key') is not None:
        cache_key = (payload['evidence_key'], str(row[3]), bool(_ENGINE.term_structural_key(root) in joint_continuation_root_keys), int(profile_iterations))
        cached = _AFFINE_PROFILE_RESULT_CACHE.get(cache_key)
        if cached is not None:
            return (int(row_index), cached[0], int(cached[1]), cached[2])

    def finish(refined_row, postfit_count, error):
        result = (refined_row, int(postfit_count), error)
        if cache_key is not None:
            if len(_AFFINE_PROFILE_RESULT_CACHE) >= 1024:
                for old_key in tuple(_compute_islice(_AFFINE_PROFILE_RESULT_CACHE, 128)):
                    _AFFINE_PROFILE_RESULT_CACHE.pop(old_key, None)
            _AFFINE_PROFILE_RESULT_CACHE[cache_key] = result
        return (int(row_index), refined_row, int(postfit_count), error)
    start = np.asarray(parameterization['start'], float)
    cache = {}

    def objective(values):
        values = np.asarray(values, float).reshape(-1)
        key = values.tobytes()
        if key in cache:
            return cache[key]
        if values.shape != start.shape or not np.all(np.isfinite(values)) or np.max(np.abs(values)) > 16.0:
            cache[key] = 1e+100
            return cache[key]
        try:
            trial_terms = _ENGINE._operator_generic_replace_scalar_leaves(terms, parameterization, values)
            score = _ENGINE._candidate_weak_integral_validation_bic(trial_terms, coefficients, mask, tuning_fit, tuning_score, dt, dimension, maximum_lag=block_steps, cache_term_values=True)
            cache[key] = float(score['bic']) + float(len(values) * math.log(max(2, int(score['observation_count']))))
        except Exception:
            cache[key] = 1e+100
        return cache[key]
    try:
        profile_start = np.asarray(start, float).copy()
        nonconvex_shared_profile = bool(_generic_is_multicoordinate_unary_of_shared_child(root) or (isinstance(root, _ENGINE.Term) and root.op not in ('const', 'c', 'x', 'add', 'mul', 'div') and (len(root.children) == 1) and isinstance(root.children[0], _ENGINE.Term) and bool(_ENGINE.term_scalar_leaf_values(root.children[0]))) or (_ENGINE.term_structural_key(root) in joint_continuation_root_keys and _generic_has_reused_parameterized_subdag(root)))
        adaptive_lowdimensional_profile = bool(nonconvex_shared_profile or int(start.size) <= 2)
        if adaptive_lowdimensional_profile:
            root_row_index = next((int(index) for (index, term) in enumerate(terms) if _ENGINE.term_structural_key(term) == _ENGINE.term_structural_key(root)), int(len(terms) - 1))
            selected_records = [parameterization['records'][int(record_index)] for record_index in parameterization['selected_indices']]
            signed_positions = [int(index) for (index, record) in enumerate(selected_records) if int(record[0]) == root_row_index]
            signed_starts = [profile_start.copy()]
            if len(signed_positions) <= 4:
                for pattern in range(1, 1 << len(signed_positions)):
                    trial_start = profile_start.copy()
                    for (bit, parameter_index) in enumerate(signed_positions):
                        if pattern & 1 << bit:
                            trial_start[int(parameter_index)] *= -1.0
                    signed_starts.append(trial_start)
            elif signed_positions:
                trial_start = profile_start.copy()
                trial_start[signed_positions] *= -1.0
                signed_starts.append(trial_start)
                for parameter_index in signed_positions:
                    trial_start = profile_start.copy()
                    trial_start[int(parameter_index)] *= -1.0
                    signed_starts.append(trial_start)
            profile_start = min(signed_starts, key=lambda values: (float(objective(values)), values.tobytes())).copy()
            for _ in range(2):
                changed = False
                for parameter_index in signed_positions:
                    reference_magnitude = max(abs(float(start[int(parameter_index)])), 0.25)
                    scale_starts = []
                    for sign in (-1.0, 1.0):
                        for factor in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
                            trial_start = profile_start.copy()
                            trial_start[int(parameter_index)] = float(sign * reference_magnitude * factor)
                            scale_starts.append(trial_start)
                    best_scale_start = min(scale_starts, key=lambda values: (float(objective(values)), values.tobytes()))
                    if objective(best_scale_start) < objective(profile_start):
                        profile_start = best_scale_start.copy()
                        changed = True
                if not changed:
                    break
        if adaptive_lowdimensional_profile:
            optimization = _ENGINE.minimize(objective, np.clip(profile_start, -16.0, 16.0), method='Nelder-Mead', options={'maxiter': max(profile_iterations, 60 * int(start.size)), 'xatol': 1e-06, 'fatol': 1e-07, 'adaptive': True, 'disp': False})
        elif int(start.size) > 1:
            optimization = _ENGINE.minimize(objective, np.clip(profile_start, -16.0, 16.0), method='Powell', bounds=[(-16.0, 16.0)] * int(start.size), options={'maxiter': profile_iterations, 'xtol': 1e-05, 'ftol': 1e-07, 'disp': False})
        else:
            optimization = _ENGINE.minimize(objective, np.clip(profile_start, -16.0, 16.0), method='Nelder-Mead', options={'maxiter': profile_iterations, 'xatol': 1e-05, 'fatol': 1e-05, 'adaptive': True, 'disp': False})
        values = np.asarray(optimization.x if np.all(np.isfinite(optimization.x)) and objective(optimization.x) <= objective(profile_start) else profile_start, float)
        trial_terms = _ENGINE._operator_generic_replace_scalar_leaves(terms, parameterization, values)
        profiled_root = _ENGINE._operator_generic_observed_domain_minimum_description_root(trial_terms[-1], observed_cloud, allow_fitted_scalar_leaves=True)
        postfit_count = 0
        if _ENGINE.term_structural_key(profiled_root) != _ENGINE.term_structural_key(trial_terms[-1]):
            active_outputs = np.flatnonzero(mask[-1])
            trial_terms = _ENGINE.canonical_candidate_terms([profiled_root], dimension)
            profiled_mask = np.ones((len(trial_terms), dimension), bool)
            profiled_mask[-1, :] = False
            profiled_mask[-1, active_outputs] = True
            mask = profiled_mask
            postfit_count = 1
        outer = _ENGINE._candidate_weak_integral_validation_bic(trial_terms, coefficients, mask, fitting, scoring, dt, dimension, maximum_lag=block_steps, cache_term_values=True)
        penalized = float(outer['bic']) + float(len(values) * math.log(max(2, int(outer['observation_count']))))
        refined_root = trial_terms[-1]
        candidate_row = {'terms': list(trial_terms), 'C': np.asarray(outer['coefficients'], float), 'C_full': np.asarray(outer['coefficients'], float), 'tag': 'operator_generic_uniform_binary_dag_weak_profile', 'koopman_constructed_subexpression_library': True}
        if _ENGINE.candidate_has_observed_domain_pole(candidate_row, observed_cloud):
            return finish(None, postfit_count, None)
        refined = (float(penalized), float(outer['mse']), refined_root, candidate_row, tuple((float(value) for value in values)))
        return finish(refined, postfit_count, None)
    except Exception as exc:
        return finish(None, 0, repr(exc))

def _affine_post_profile_zero_task(row_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    refined_row = payload['rows'][int(row_index)]
    (_, _, _, refined_candidate, _) = refined_row
    dimension = int(payload['dimension'])
    fitting = payload['fitting']
    scoring = payload['scoring']
    dt = float(payload['dt'])
    block_steps = int(payload['block_steps'])
    state_cloud = payload['state_cloud']
    observed_cloud = payload['observed_cloud']
    deleted_rows = []
    failures = []
    postfit_count = 0
    try:
        terms = list(refined_candidate['terms'])
        coefficients = np.asarray(refined_candidate['C'], float)
        mask = np.abs(coefficients) > 0.0
        parameterization = _ENGINE._operator_generic_scalar_leaf_parameterization(terms, coefficients, mask, state_cloud)
        if parameterization is None:
            return (int(row_index), deleted_rows, int(postfit_count), failures)
        start = np.asarray(parameterization['start'], float)
        for scalar_index in range(int(start.size)):
            deleted = start.copy()
            deleted[int(scalar_index)] = 0.0
            deleted_terms = _ENGINE._operator_generic_replace_scalar_leaves(terms, parameterization, deleted)
            deleted_root = _generic_scalar_zero_algebraic_simplify(deleted_terms[-1])
            normalized_deleted_root = _ENGINE._operator_generic_observed_domain_minimum_description_root(deleted_root, observed_cloud, allow_fitted_scalar_leaves=True)
            if _ENGINE.term_structural_key(normalized_deleted_root) != _ENGINE.term_structural_key(deleted_root):
                deleted_root = normalized_deleted_root
                postfit_count += 1
            deleted_terms = _ENGINE.canonical_candidate_terms([deleted_root], dimension)
            deleted_mask = np.zeros((len(deleted_terms), dimension), bool)
            deleted_mask[:-1, :] = True
            active_outputs = np.flatnonzero(mask[-1])
            if active_outputs.size:
                deleted_mask[-1, active_outputs] = True
            deleted_score = _ENGINE._candidate_weak_integral_validation_bic(deleted_terms, coefficients, deleted_mask, fitting, scoring, dt, dimension, maximum_lag=block_steps, cache_term_values=True)
            deleted_coefficients = np.asarray(deleted_score['coefficients'], float)
            deleted_parameterization = _ENGINE._operator_generic_scalar_leaf_parameterization(deleted_terms, deleted_coefficients, deleted_mask, state_cloud)
            remaining_count = 0 if deleted_parameterization is None else int(len(deleted_parameterization['start']))
            deleted_penalized = float(deleted_score['bic']) + float(remaining_count * math.log(max(2, int(deleted_score['observation_count']))))
            deleted_candidate = {'terms': list(deleted_terms), 'C': deleted_coefficients, 'C_full': deleted_coefficients, 'tag': 'operator_generic_uniform_binary_dag_post_profile_scalar_deletion', 'koopman_constructed_subexpression_library': True}
            if not _ENGINE.candidate_has_observed_domain_pole(deleted_candidate, observed_cloud):
                deleted_rows.append((float(deleted_penalized), float(deleted_score['mse']), deleted_root, deleted_candidate, tuple((float(value) for value in deleted))))
    except Exception as exc:
        failures.append(repr(exc))
    return (int(row_index), deleted_rows, int(postfit_count), failures)

def _affine_additive_projection_task(subset_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    subset = payload['subsets'][int(subset_index)]
    if len(subset) < 2:
        return (int(subset_index), None, None)
    try:
        projected = _ENGINE.candidate(payload['fitting_array'], payload['scoring_array'], float(payload['dt']), int(payload['dimension']), subset, 'operator_generic_uniform_profile_additive_support')
        if projected is None or _ENGINE.candidate_has_observed_domain_pole(projected, payload['observed_cloud']):
            return (int(subset_index), None, None)
        return (int(subset_index), projected, None)
    except Exception as exc:
        return (int(subset_index), None, repr(exc))

def _affine_additive_weak_task(projected_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    projected = payload['projected'][int(projected_index)]
    try:
        (terms, coefficients, mask, public_key) = _ENGINE._public_flow_structure(projected, payload['reference'], int(payload['dimension']))
        weak = _ENGINE._candidate_weak_integral_validation_bic(terms, coefficients, mask, payload['tuning_fit'], payload['tuning_score'], float(payload['dt']), int(payload['dimension']), maximum_lag=int(payload['block_steps']), cache_term_values=True)
        arguments = _ENGINE._active_affine_arguments_for_flow(terms, mask)
        internal_count = int(sum((len(_ENGINE.term_scalar_leaf_values(argument)) for argument in arguments)))
        penalized = float(weak['bic']) + float(internal_count * math.log(max(2, int(weak['observation_count']))))
        row = (float(penalized), float(_ENGINE.candidate_structural_cost(projected)), int(internal_count), str(public_key), projected, terms, coefficients, mask)
        return (int(projected_index), row, None)
    except Exception as exc:
        return (int(projected_index), None, repr(exc))

def _affine_additive_refine_task(row_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    row = payload['rows'][int(row_index)]
    (_, _, _, _, _, terms, coefficients, mask) = row
    try:
        (refined_terms, _, _, _) = _ENGINE._weak_integral_refine_affine_arguments(terms, coefficients, mask, payload['tuning_fit'], payload['tuning_score'], float(payload['dt']), int(payload['dimension']), maximum_lag=int(payload['block_steps']), maxiter=20)
        outer = _ENGINE._candidate_weak_integral_validation_bic(refined_terms, coefficients, mask, payload['fitting'], payload['scoring'], float(payload['dt']), int(payload['dimension']), maximum_lag=int(payload['block_steps']), cache_term_values=True)
        refined_candidate = {'terms': list(refined_terms), 'C': np.asarray(outer['coefficients'], float), 'C_full': np.asarray(outer['coefficients'], float), 'tag': 'operator_generic_fixed_additive_support_profile', 'koopman_constructed_subexpression_library': True}
        if _ENGINE.candidate_has_observed_domain_pole(refined_candidate, payload['observed_cloud']):
            return (int(row_index), None, None)
        return (int(row_index), refined_candidate, None)
    except Exception as exc:
        return (int(row_index), None, repr(exc))

def _affine_multievidence_task(challenger_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    challenger = payload['challengers'][int(challenger_index)]
    dimension = int(payload['dimension'])
    try:
        terms = list(challenger.get('terms', ()))
        coefficients = np.asarray(challenger.get('C', ()), float)
        if coefficients.ndim != 2:
            raise ValueError('continuation challenger has invalid C')
        coefficients = coefficients[:, :dimension]
        active_rows = np.flatnonzero(np.any(coefficients != 0.0, axis=1))
        terms = [terms[int(row)] for row in active_rows]
        coefficients = coefficients[active_rows]
        mask = np.asarray(coefficients != 0.0, bool)
        precomputed_weak_scores = payload.get('precomputed_weak_scores')
        weak = None if precomputed_weak_scores is None else precomputed_weak_scores[int(challenger_index)]
        if weak is None:
            weak = _ENGINE._candidate_weak_integral_rotating_crossfit_bic(terms, coefficients, mask, payload['folds'], float(payload['dt']), dimension, maximum_lag=int(payload['base_horizon']))
        horizons = tuple((int(payload['base_horizon']) * int(multiplier) for multiplier in (1, 2, 4) if any((np.asarray(trajectory).shape[0] > int(payload['base_horizon']) * int(multiplier) for trajectory in payload['trajectories']))))
        direct_mse = _direct_fixed_flow_multihorizon_mse(_ENGINE, terms, coefficients, payload['trajectories'], float(payload['dt']), dimension, horizons, payload['scale'])
        direct = [{'block_steps': int(horizon), 'mse': float(mse)} for (horizon, mse) in zip(horizons, direct_mse)]
        public_key = tuple(((_ENGINE.term_structural_key(term), tuple((int(value) for value in mask[row_index]))) for (row_index, term) in enumerate(terms)))
        scores = {'independent_trajectory_count': int(len(payload['trajectories'])), 'parameter_count': int(np.count_nonzero(mask)), 'structural_complexity': float(_ENGINE.candidate_structural_cost({'terms': list(terms), 'C': coefficients}, payload['reference'])), 'rotating_heldout_axis': str(payload['heldout_axis']), 'weak_crossfit_bic': float(weak['bic']), 'weak_crossfit_mse': float(weak['mse']), 'weak_fold_mse': tuple((float(value) for value in weak['fold_mse'])), 'direct_multihorizon': tuple(direct), 'public_key': str(public_key)}
        dominance = _ENGINE._dual_cross_evidence_dominance(payload['baseline'], scores)
        at_floor = bool(_ENGINE._dual_at_numerical_floor(_ENGINE, scores, float(payload['dt'])))
        direct_mse = tuple((float(row['mse']) for row in scores.get('direct_multihorizon', ()) if np.isfinite(float(row.get('mse', float('inf'))))))
        row = {'index': int(challenger_index), 'candidate': challenger, 'scores': dict(scores), 'dominance': dict(dominance), 'at_numerical_floor': bool(at_floor), 'worst_direct_mse': float(max(direct_mse) if direct_mse else float('inf'))}
        return (int(challenger_index), row, None)
    except Exception as exc:
        return (int(challenger_index), None, repr(exc))

def _affine_winner_evidence_task(challenger_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    challenger = payload['challengers'][int(challenger_index)]
    try:
        losses = candidate_rhs_window_losses(challenger, payload['reference'], float(payload['dt']), int(payload['dimension']))
        structural_cost = float(candidate_structural_cost(challenger, payload['reference']))
        return (int(challenger_index), np.asarray(losses, float), float(structural_cost), None)
    except Exception as exc:
        return (int(challenger_index), None, None, repr(exc))

def _affine_shared_weak_task(public_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    row = payload['public_rows'][int(public_index)]
    dimension = int(payload['dimension'])
    try:
        terms = list(row['terms'])
        indices = np.asarray([payload['union_index'][_ENGINE.term_structural_key(term)] for term in terms], dtype=int)
        initial_coefficients = np.asarray(row['coefficients'], float).copy()
        mask = np.asarray(row['mask'], bool)
        fold_scores = []
        pooled_squared_error = 0.0
        pooled_observation_count = 0
        for (fold_index, bank) in enumerate(payload['fold_banks']):
            fitting_design = bank['fitting_design'][:, indices]
            fitting_targets = bank['fitting_targets']
            fitting_finite = np.all(np.isfinite(fitting_design), axis=1) & np.all(np.isfinite(fitting_targets), axis=1)
            if not np.any(fitting_finite):
                raise ValueError('no finite fitting weak-integral rows')
            design = fitting_design[fitting_finite]
            targets = fitting_targets[fitting_finite]
            coefficients = initial_coefficients.copy()
            output_ranks = [0 for _ in range(dimension)]
            finite_key = np.packbits(fitting_finite).tobytes()
            support_groups = {}
            for output_index in range(dimension):
                active_rows = np.flatnonzero(mask[:, output_index])
                if not active_rows.size:
                    continue
                global_support = tuple((int(value) for value in indices[active_rows]))
                support_groups.setdefault(global_support, []).append((int(output_index), active_rows))
            for global_support, grouped_outputs in support_groups.items():
                output_indices = tuple((int(item[0]) for item in grouped_outputs))
                active_rows = np.asarray(grouped_outputs[0][1], int)
                support_key = (int(fold_index), output_indices, finite_key, global_support)
                cached_support = _AFFINE_SHARED_WEAK_SUPPORT_CACHE.get(support_key)
                if cached_support is None:
                    (solution, _, rank, _) = _compute_exact_lstsq(design[:, active_rows], targets[:, np.asarray(output_indices, int)], rcond=None)
                    solution = np.asarray(solution, float).reshape(len(active_rows), len(output_indices))
                    cached_support = (np.asarray(solution, float).copy(), int(rank))
                    _AFFINE_SHARED_WEAK_SUPPORT_CACHE[support_key] = cached_support
                else:
                    (solution, rank) = cached_support
                for (column_index, output_index) in enumerate(output_indices):
                    output_ranks[int(output_index)] = int(rank)
                    output_solution = np.asarray(solution, float)[:, int(column_index)]
                    if int(rank) == int(active_rows.size) and np.all(np.isfinite(output_solution)):
                        coefficients[active_rows, int(output_index)] = output_solution
            scoring_design = bank['scoring_design'][:, indices]
            scoring_targets = bank['scoring_targets']
            predictions = np.asarray(scoring_design, float) @ coefficients
            scoring_finite = np.all(np.isfinite(predictions), axis=1) & np.all(np.isfinite(scoring_targets), axis=1)
            if not np.any(scoring_finite):
                raise ValueError('no finite held-out weak-integral rows')
            residual = (predictions[scoring_finite] - scoring_targets[scoring_finite]) / np.asarray(bank['state_scale'], float)[None, :]
            flat_residual = np.asarray(residual, float).reshape(-1)
            mse = float(np.mean(flat_residual * flat_residual))
            observation_count = max(2, int(flat_residual.size))
            parameter_count = int(np.count_nonzero(mask))
            bic = float(observation_count * math.log(max(mse, np.finfo(float).tiny)) + parameter_count * math.log(observation_count))
            score = {'coefficients': np.asarray(coefficients, float), 'mse': float(mse), 'bic': float(bic), 'observation_count': int(observation_count), 'parameter_count': int(parameter_count), 'used_even_lags': tuple(bank['scoring_lags']), 'initialization': {'equation_count': int(design.shape[0]), 'used_even_lags': tuple(bank['fitting_lags']), 'output_design_ranks': tuple(output_ranks)}}
            fold_scores.append(score)
            pooled_squared_error += float(mse) * observation_count
            pooled_observation_count += int(observation_count)
        if not fold_scores or pooled_observation_count < 2:
            raise ValueError('insufficient rotating weak-integral folds')
        pooled_mse = float(pooled_squared_error / float(pooled_observation_count))
        parameter_count = int(np.count_nonzero(mask))
        pooled_bic = float(pooled_observation_count * math.log(max(pooled_mse, np.finfo(float).tiny)) + parameter_count * math.log(pooled_observation_count))
        representative = min(fold_scores, key=lambda score: (float(score['bic']), float(score['mse'])))
        result = {'coefficients': np.asarray(representative['coefficients'], float).copy(), 'mse': float(pooled_mse), 'bic': float(pooled_bic), 'observation_count': int(pooled_observation_count), 'parameter_count': int(parameter_count), 'fold_count': int(len(fold_scores)), 'fold_bic': tuple((float(score['bic']) for score in fold_scores)), 'fold_mse': tuple((float(score['mse']) for score in fold_scores))}
        return (int(public_index), result, None)
    except Exception as exc:
        return (int(public_index), None, repr(exc))

def _affine_state_refit_task(item_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    item = payload['items'][int(item_index)]
    cache_key = None
    if payload.get('evidence_key') is not None:
        row = item[2]
        prior_fit = item[3]
        coefficient_array = np.ascontiguousarray(np.asarray(prior_fit['coefficients'], float))
        mask_array = np.ascontiguousarray(np.asarray(row['mask'], bool))
        item_digest = hashlib.sha256()
        item_digest.update(repr(tuple((_ENGINE.term_structural_key(term) for term in row['terms']))).encode('utf-8'))
        item_digest.update(mask_array.tobytes())
        item_digest.update(coefficient_array.tobytes())
        item_digest.update(repr(tuple(row.get('coefficient_ties', ()))).encode('utf-8'))
        item_digest.update(repr(bool(row['source'].get('koopman_constructed_subexpression_library', False))).encode('ascii'))
        cache_key = (payload['evidence_key'], item_digest.digest())
        cached = _AFFINE_STATE_REFIT_RESULT_CACHE.get(cache_key)
        if cached is not None:
            return (int(item_index), cached, None)
    try:
        result = _candidate_flow_refit_score_item(item, payload['fitting'], payload['scoring'], float(payload['dt']), int(payload['dimension']), int(payload['block_steps']))
        if cache_key is not None:
            if len(_AFFINE_STATE_REFIT_RESULT_CACHE) >= 512:
                for old_key in tuple(_compute_islice(_AFFINE_STATE_REFIT_RESULT_CACHE, 64)):
                    _AFFINE_STATE_REFIT_RESULT_CACHE.pop(old_key, None)
            _AFFINE_STATE_REFIT_RESULT_CACHE[cache_key] = result
        return (int(item_index), result, None)
    except Exception as exc:
        return (int(item_index), None, repr(exc))

def _affine_rotating_state_fold_task(heldout_fold):
    payload = _AFFINE_PARALLEL_STATE[1]
    fold_count = int(payload['fold_count'])
    segments = payload['segments']
    fitting = [segment for (index, segment) in enumerate(segments) if index % fold_count != int(heldout_fold)]
    scoring = [segment for (index, segment) in enumerate(segments) if index % fold_count == int(heldout_fold)]
    if not fitting or not scoring:
        return (int(heldout_fold), None, None)
    try:
        result = _candidate_flow_refit_score_item(payload['item'], fitting, scoring, float(payload['dt']), int(payload['dimension']), int(payload['block_steps']))
        return (int(heldout_fold), result, None)
    except Exception as exc:
        return (int(heldout_fold), None, repr(exc))

def _affine_rotating_weak_state_fold_task(heldout_fold):
    payload = _AFFINE_PARALLEL_STATE[1]
    fold_count = int(payload['fold_count'])
    segments = payload['segments']
    fitting = [segment for (index, segment) in enumerate(segments) if index % fold_count != int(heldout_fold)]
    scoring = [segment for (index, segment) in enumerate(segments) if index % fold_count == int(heldout_fold)]
    if not fitting or not scoring:
        return (int(heldout_fold), None, None)
    item = payload['item']
    row = item[2]
    initial = np.asarray(item[3]['coefficients'], float)
    try:
        (coefficients, weak_diagnostics) = _candidate_weak_integral_coefficient_initialization(row['terms'], initial, row['mask'], fitting, float(payload['dt']), int(payload['dimension']), maximum_lag=int(payload['block_steps']))
        fitting_states = np.concatenate(fitting, axis=0)
        scale = np.std(fitting_states, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
        heldout_fit = _latent_block_candidate_flow_score(row['terms'], coefficients, row['mask'], scoring, float(payload['dt']), int(payload['dimension']), scale, block_steps=int(payload['block_steps']), max_substep=0.02, max_nfev=60, stability_bounded=bool(row['source'].get('koopman_constructed_subexpression_library', False)))
        fixed_topology_parameter_count = int(row.get('fixed_topology_parameter_count', 0))
        if fixed_topology_parameter_count > 0:
            heldout_fit['linear_coefficient_count'] = int(heldout_fit['coefficient_count'])
            heldout_fit['fixed_topology_parameter_count'] = int(fixed_topology_parameter_count)
            heldout_fit['coefficient_count'] = int(heldout_fit['coefficient_count'] + fixed_topology_parameter_count)
            heldout_fit['bic'] = float(heldout_fit['bic'] + fixed_topology_parameter_count * math.log(max(2, int(heldout_fit['observation_count']))))
        heldout_fit['coefficient_initialization'] = 'rotating_weak_integral_crossfit'
        heldout_fit['weak_integral_initialization'] = dict(weak_diagnostics)
        result = (float(heldout_fit['bic']), float(heldout_fit['mse']), dict(row), heldout_fit)
        return (int(heldout_fold), result, None)
    except Exception as exc:
        return (int(heldout_fold), None, repr(exc))

def _affine_augmentation_state_fit_task(proposal_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    proposal = payload['proposals'][int(proposal_index)]
    term = proposal['term']
    key = _ENGINE.term_structural_key(term)
    output = int(proposal['output'])
    seed_mask = np.asarray(payload['seed_mask'], bool)
    terms = list(payload['seed_terms'])
    mask = seed_mask.copy()
    coefficients = np.asarray(np.asarray(payload['base_coefficients'], float)[np.asarray(payload['seed_to_all'], int)], float).copy()
    active_seed = np.flatnonzero(seed_mask[:, int(output)])
    coefficients[active_seed, int(output)] = np.asarray(proposal['active_solution'], float)
    existing = payload['seed_index'].get(key)
    if existing is None:
        terms.append(term)
        mask = np.vstack((mask, np.zeros((1, int(payload['dimension'])), bool)))
        mask[-1, int(output)] = True
        added = np.zeros((1, int(payload['dimension'])), float)
        added[0, int(output)] = float(proposal['addition'])
        coefficients = np.vstack((coefficients, added))
    else:
        mask[int(existing), int(output)] = True
        coefficients[int(existing), int(output)] = float(proposal['addition'])
    try:
        train_fit = _latent_block_candidate_flow_fit(terms, coefficients, mask, payload['fitting'], float(payload['dt']), int(payload['dimension']), block_steps=int(payload['block_steps']), max_substep=0.02, max_nfev=60)
        heldout = _latent_block_candidate_flow_score(terms, train_fit['coefficients'], mask, payload['scoring'], float(payload['dt']), int(payload['dimension']), train_fit['scale'], block_steps=int(payload['block_steps']), max_substep=0.02, max_nfev=60)
        support_key = tuple(((_ENGINE.term_structural_key(item), tuple((int(value) for value in mask[index]))) for (index, item) in enumerate(terms)))
        source = dict(payload['seed_row']['source'])
        source['tag'] = str(source.get('tag', 'candidate')) + '_batched_dag_add'
        public = {'terms': terms, 'C': heldout['coefficients']}
        child_row = dict(payload['seed_row'])
        child_row.update({'source': source, 'terms': list(terms), 'coefficients': np.asarray(heldout['coefficients'], float).copy(), 'mask': np.asarray(mask, bool).copy(), 'key': support_key, 'parameter_count': int(np.count_nonzero(mask)), 'complexity': float(candidate_structural_cost(public)), 'dag_augmentation_term': str(term.name), 'dag_augmentation_output': int(output)})
        result = (float(heldout['bic']), float(heldout['mse']), child_row, heldout)
        return (int(proposal_index), result, None)
    except Exception as exc:
        return (int(proposal_index), None, {'term': str(term.name), 'output': int(output), 'error': repr(exc)})

def _affine_backward_support_fit_task(support_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    support = payload['supports'][int(support_index)]
    try:
        train_fit = _latent_block_candidate_flow_fit(support['terms'], support['coefficients'], support['mask'], payload['fitting'], float(payload['dt']), int(payload['dimension']), block_steps=int(payload['block_steps']), max_substep=0.02, max_nfev=60, stability_bounded=bool(payload['stability_bounded']))
        heldout_fit = _latent_block_candidate_flow_score(support['terms'], train_fit['coefficients'], support['mask'], payload['scoring'], float(payload['dt']), int(payload['dimension']), train_fit['scale'], block_steps=int(payload['block_steps']), max_substep=0.02, max_nfev=60, stability_bounded=bool(payload['stability_bounded']))
        heldout_fit['optimizer_evaluations'] += int(train_fit['optimizer_evaluations'])
        heldout_fit['coefficient_initialization'] = str(train_fit.get('coefficient_initialization', 'koopman_export'))
        source = dict(payload['seed_row']['source'])
        source['tag'] = str(source.get('tag', 'candidate')) + '_weak_screened_backward_support_bic'
        public_row = {'terms': list(support['terms']), 'C': np.asarray(heldout_fit['coefficients'], float)}
        row = dict(payload['seed_row'])
        row.update({'source': source, 'terms': list(support['terms']), 'coefficients': np.asarray(heldout_fit['coefficients'], float).copy(), 'mask': np.asarray(support['mask'], bool).copy(), 'key': support['key'], 'parameter_count': int(np.count_nonzero(support['mask'])), 'complexity': float(candidate_structural_cost(public_row))})
        row.pop('coefficient_ties', None)
        result = (float(heldout_fit['bic']), float(heldout_fit['mse']), row, heldout_fit)
        return (int(support_index), result, None)
    except Exception as exc:
        return (int(support_index), None, repr(exc))

def _affine_dense_backward_delete_task(item_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    item = payload['items'][int(item_index)]
    try:
        result = _backward_delete(_ENGINE, item[2], item[3], payload['folds'], float(payload['dt']), int(payload['dimension']), int(payload['block_steps']), shared_weak_bank=payload.get('shared_weak_bank'))
        return (int(item_index), result, None)
    except Exception as exc:
        return (int(item_index), None, repr(exc))

def _affine_boundary_vector_screen_task(trial_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    trial = payload['trials'][int(trial_index)]
    try:
        score = _latent_block_candidate_flow_score(trial['terms'], trial['coefficients'], trial['mask'], payload['scoring'], float(payload['dt']), int(payload['dimension']), payload['scale'], block_steps=int(payload['block_steps']), max_substep=0.02, max_nfev=60, stability_bounded=True)
        return (int(trial_index), score, None)
    except Exception as exc:
        return (int(trial_index), None, repr(exc))

def _affine_boundary_vector_fit_task(screen_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    screen = payload['screens'][int(screen_index)]
    terms = list(screen['terms'])
    coefficients = np.asarray(screen['C'], float)
    mask = np.asarray(screen['boundary_vector_mask'], bool)
    try:
        train_fit = _latent_block_candidate_flow_fit(terms, coefficients, mask, payload['fitting'], float(payload['dt']), int(payload['dimension']), block_steps=int(payload['block_steps']), max_substep=0.02, max_nfev=60, stability_bounded=True)
        heldout = _latent_block_candidate_flow_score(terms, train_fit['coefficients'], mask, payload['scoring'], float(payload['dt']), int(payload['dimension']), train_fit['scale'], block_steps=int(payload['block_steps']), max_substep=0.02, max_nfev=60, stability_bounded=True)
        row = {'terms': terms, 'C': np.asarray(heldout['coefficients'], float), 'C_full': np.asarray(heldout['coefficients'], float), 'tag': 'operator_generic_boundary_zero_joint_dag', 'koopman_constructed_subexpression_library': True}
        return (int(screen_index), (float(heldout['bic']), float(heldout['mse']), row), None)
    except Exception as exc:
        return (int(screen_index), None, repr(exc))

def _affine_boundary_root_screen_task(trial_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    trial = payload['trials'][int(trial_index)]
    terms = trial['terms']
    mask = trial['mask']
    coefficients = np.zeros((len(terms), int(payload['dimension'])), float)
    try:
        (weak_coefficients, _) = _candidate_weak_integral_coefficient_initialization(terms, coefficients, mask, payload['fitting'], float(payload['dt']), int(payload['dimension']), maximum_lag=int(payload['block_steps']))
        score = _latent_block_candidate_flow_score(terms, weak_coefficients, mask, payload['scoring'], float(payload['dt']), int(payload['dimension']), payload['scale'], block_steps=int(payload['block_steps']), max_substep=0.02, max_nfev=60, stability_bounded=True)
        return (int(trial_index), np.asarray(weak_coefficients, float), score, None)
    except Exception as exc:
        return (int(trial_index), None, None, repr(exc))

def _affine_signed_orbit_state_fit_task(item_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    if isinstance(item_index, tuple) and len(item_index) == 3 and item_index[0] == 'fixed':
        (_, item_index, item) = item_index
        try:
            fitted = _fixed_state_space_item(_ENGINE, item, payload['scoring'], float(payload['dt']), int(payload['dimension']), int(payload['horizon']))
            return (int(item_index), fitted, None)
        except Exception as exc:
            return (int(item_index), None, repr(exc))
    item = payload['items'][int(item_index)]
    try:
        unconstrained = _split_state_space_item(_ENGINE, item, payload['fitting'], payload['scoring'], float(payload['dt']), int(payload['dimension']), int(payload['horizon']))
        if bool(payload.get('_project_and_fix_equivariance', False)):
            (projected, _) = _project_item_to_orthogonal_equivariance(_ENGINE, unconstrained, payload['projection_states'], int(payload['dimension']))
            fitted = _fixed_state_space_item(_ENGINE, projected, payload['scoring'], float(payload['dt']), int(payload['dimension']), int(payload['horizon']))
            return (int(item_index), fitted, None)
        return (int(item_index), unconstrained, None)
    except Exception as exc:
        return (int(item_index), None, repr(exc))

def _affine_joint_primary_weak_state_task(request_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    request = payload['requests'][int(request_index)]
    role = str(request['role'])
    horizon = int(request['horizon'])
    try:
        (fitted, heldout_axis) = _primary_heldout_weak_state_space_item(_ENGINE, request['item'], payload['trajectories'], float(payload['dt']), int(payload['dimension']), int(horizon))
        return (int(request_index), role, int(horizon), fitted, str(heldout_axis), None)
    except Exception as exc:
        return (int(request_index), role, int(horizon), None, None, repr(exc))

def _affine_refinement_pair_task(task_index):
    payload = _AFFINE_PARALLEL_STATE[1]
    try:
        if int(task_index) == 0:
            result = _latent_block_candidate_flow_score(payload['terms'], payload['coefficients'], payload['mask'], payload['scoring'], float(payload['dt']), int(payload['dimension']), payload['scale'], block_steps=int(payload['block_steps']), max_substep=float(payload['substep']), max_nfev=60, stability_bounded=bool(payload['stability_bounded']))
        elif int(task_index) == 1:
            result = _latent_block_candidate_flow_fit(payload['refined_terms'], payload['weak_coefficients'], payload['mask'], payload['fitting'], float(payload['dt']), int(payload['dimension']), block_steps=int(payload['block_steps']), max_substep=float(payload['substep']), max_nfev=60, stability_bounded=bool(payload['stability_bounded']))
        else:
            raise IndexError('invalid affine refinement pair task')
        return (int(task_index), result, None)
    except Exception as exc:
        return (int(task_index), None, repr(exc))

def _affine_parallel_worker(task):
    if _AFFINE_PARALLEL_STATE is None:
        raise RuntimeError('affine parallel worker was not initialized')
    mode = _AFFINE_PARALLEL_STATE[0]
    if mode == 'approved_projection':
        return _affine_approved_projection_task(task)
    if mode == 'source_projection':
        return _affine_source_projection_task(task)
    if mode == 'initial_weak':
        return _affine_initial_weak_task(task)
    if mode == 'scalar_zero':
        return _affine_scalar_zero_task(task)
    if mode == 'scalar_profile':
        return _affine_scalar_profile_task(task)
    if mode == 'post_profile_zero':
        return _affine_post_profile_zero_task(task)
    if mode == 'additive_projection':
        return _affine_additive_projection_task(task)
    if mode == 'additive_weak':
        return _affine_additive_weak_task(task)
    if mode == 'additive_refine':
        return _affine_additive_refine_task(task)
    if mode == 'multievidence':
        return _affine_multievidence_task(task)
    if mode == 'winner_evidence':
        return _affine_winner_evidence_task(task)
    if mode == 'shared_weak':
        return _affine_shared_weak_task(task)
    if mode == 'state_refit':
        return _affine_state_refit_task(task)
    if mode == 'rotating_state_fold':
        return _affine_rotating_state_fold_task(task)
    if mode == 'rotating_weak_state_fold':
        return _affine_rotating_weak_state_fold_task(task)
    if mode == 'augmentation_state_fit':
        return _affine_augmentation_state_fit_task(task)
    if mode == 'backward_support_fit':
        return _affine_backward_support_fit_task(task)
    if mode == 'dense_backward_delete':
        return _affine_dense_backward_delete_task(task)
    if mode == 'boundary_vector_screen':
        return _affine_boundary_vector_screen_task(task)
    if mode == 'boundary_vector_fit':
        return _affine_boundary_vector_fit_task(task)
    if mode == 'boundary_root_screen':
        return _affine_boundary_root_screen_task(task)
    if mode == 'signed_orbit_state_fit':
        return _affine_signed_orbit_state_fit_task(task)
    if mode == 'joint_primary_weak_state':
        return _affine_joint_primary_weak_state_task(task)
    if mode == 'affine_refinement_pair':
        return _affine_refinement_pair_task(task)
    raise ValueError(f'unsupported affine parallel mode {mode!r}')

def _affine_multievidence_shared_weak_scores(payload):
    dimension = int(payload['dimension'])
    public_rows = []
    for (challenger_index, challenger) in enumerate(payload['challengers']):
        terms = list(challenger.get('terms', ()))
        coefficients = np.asarray(challenger.get('C', ()), float)
        if coefficients.ndim != 2:
            raise ValueError('continuation challenger has invalid C')
        coefficients = coefficients[:, :dimension]
        active_rows = np.flatnonzero(np.any(coefficients != 0.0, axis=1))
        terms = [terms[int(row)] for row in active_rows]
        coefficients = coefficients[active_rows]
        public_rows.append({'terms': list(terms), 'coefficients': np.asarray(coefficients, float), 'mask': np.asarray(coefficients != 0.0, bool), 'source_index': int(challenger_index)})
    (scores, _, _) = _ENGINE._operator_generic_shared_rotating_weak_scores(public_rows, payload['folds'], float(payload['dt']), dimension, int(payload['base_horizon']))
    return list(scores) if len(scores) == len(public_rows) else None

def _deterministic_affine_parallel_map(mode, tasks, payload, minimum_parallel_tasks=4):
    tasks = list(tasks)
    payload = dict(payload)
    if str(mode) == 'multievidence' and payload.get('precomputed_weak_scores') is None:
        try:
            scores = _affine_multievidence_shared_weak_scores(payload)
        except Exception:
            scores = None
        if scores is not None:
            payload['precomputed_weak_scores'] = scores
    payload['_parallel_configuration'] = _affine_parallel_configuration()
    workers = _compute_worker_limit(len(tasks), payload.get('_parallel_worker_cap'))
    # This cache is indexed within a bank, not by the evidence data themselves.
    if str(mode) == 'shared_weak':
        _AFFINE_SHARED_WEAK_SUPPORT_CACHE.clear()
    return _compute_ordered_map('affine', str(mode), tasks, payload, workers)

def _deterministic_affine_parallel_batches(mode, task_batches, payload, minimum_parallel_tasks=2, batch_result_transform=None):
    global _AFFINE_PARALLEL_STATE
    import os
    batches = tuple(tuple(batch) for batch in task_batches)
    if not batches:
        return
    payload = dict(payload)
    payload['_parallel_configuration'] = _affine_parallel_configuration()
    maximum_batch_size = max((len(batch) for batch in batches), default=0)
    configured = _KOOPMAN_PARALLEL_WORKERS
    available = int(os.cpu_count() or 1) if configured is None else int(configured)
    workers = max(1, min(int(available), int(_KOOPMAN_PARALLEL_MAX_WORKERS), int(maximum_batch_size)))
    workers = min(int(workers), max(1, int(payload.get('_parallel_worker_cap', workers))))

    workers = _compute_worker_limit(maximum_batch_size, workers)

    checkpoint_key = None
    checkpoint_directory = _PARALLEL_BATCH_CHECKPOINT_DIRECTORY
    if checkpoint_directory is not None:
        try:
            import pickle
            checkpoint_material = pickle.dumps(
                (
                    1,
                    str(_PARALLEL_BATCH_CHECKPOINT_NAMESPACE or ''),
                    str(mode),
                    batches,
                    payload,
                ),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            checkpoint_key = hashlib.sha256(checkpoint_material).hexdigest()
            os.makedirs(checkpoint_directory, exist_ok=True)
        except Exception:
            checkpoint_key = None

    def checkpoint_path(batch_index):
        if checkpoint_key is None:
            return None
        return os.path.join(checkpoint_directory, checkpoint_key + '.batch_' + str(int(batch_index)).zfill(4) + '.pkl')

    def load_checkpoint(batch_index):
        path = checkpoint_path(batch_index)
        if path is None or not os.path.isfile(path):
            return None
        try:
            import pickle
            with open(path, 'rb') as stream:
                record = pickle.load(stream)
            if not isinstance(record, dict):
                return None
            if int(record.get('schema', -1)) != 1 or str(record.get('key', '')) != str(checkpoint_key):
                return None
            if int(record.get('batch_index', -1)) != int(batch_index) or str(record.get('mode', '')) != str(mode):
                return None
            return list(record['results'])
        except Exception:
            return None

    def store_checkpoint(batch_index, results):
        path = checkpoint_path(batch_index)
        if path is None:
            return
        temporary_path = path + '.' + str(os.getpid()) + '.tmp'
        try:
            import pickle
            with open(temporary_path, 'wb') as stream:
                pickle.dump(
                    {
                        'schema': 1,
                        'key': str(checkpoint_key),
                        'mode': str(mode),
                        'batch_index': int(batch_index),
                        'results': list(results),
                    },
                    stream,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, path)
        except Exception:
            try:
                if os.path.isfile(temporary_path):
                    os.remove(temporary_path)
            except Exception:
                pass

    session = None
    try:
        for batch_index, batch in enumerate(batches):
            _compute_check_budget()
            results = load_checkpoint(batch_index)
            if results is None:
                def evaluate(tasks):
                    return _compute_ordered_map('affine', str(mode), tasks, payload, workers, session=session)
                results = evaluate(batch)
                if batch_result_transform is not None:
                    results = list(batch_result_transform(results, evaluate))
                store_checkpoint(batch_index, results)
            # Preserve the original batch/transform/yield barrier and ordering.
            yield results
    finally:
        if session is not None:
            session.close()

def _generic_uniform_binary_dag_scalar_profile_candidates(incumbent, candidates, flow_source, reference, dt, dimension, root_budget=8000, weak_profile_beam=96, profile_iterations=20, enable_witnessed_multiplication_continuation=False, enable_co_witnessed_affine_reflection=True, affine_unary_first_round=False):
    diagnostic = {'triggered': False}
    trajectories = _ENGINE._flow_source_trajectories(flow_source, int(dimension))
    if len(trajectories) < 3:
        diagnostic['skipped_reason'] = 'insufficient_independent_profile_spans'
        return ([], diagnostic)
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    block_steps = max(2, min(8, int(32 // internal_steps)))
    (fitting, scoring, heldout_axis) = _ENGINE._operator_generic_flow_split(trajectories, int(block_steps))
    if len(fitting) < 3 or not scoring:
        diagnostic['skipped_reason'] = 'insufficient_outer_profile_split'
        return ([], diagnostic)
    tuning_count = max(1, int(math.floor(0.75 * len(fitting))))
    tuning_count = min(tuning_count, len(fitting) - 1)
    tuning_fit = list(fitting[:tuning_count])
    tuning_score = list(fitting[tuning_count:])
    if not tuning_fit or not tuning_score:
        diagnostic['skipped_reason'] = 'insufficient_inner_profile_split'
        return ([], diagnostic)
    try:
        fitting_array = np.stack([np.asarray(row, float) for row in fitting])
        scoring_array = np.stack([np.asarray(row, float) for row in scoring])
        observed_cloud = np.concatenate(trajectories, axis=0)
    except Exception as exc:
        diagnostic['skipped_reason'] = 'nonrectangular_profile_spans'
        return ([], diagnostic)
    public_structure_cache = {}

    def cached_public_flow_structure(source):
        cache_key = id(source)
        cached = public_structure_cache.get(cache_key)
        if cached is None or cached[0] is not source:
            cached = (source, _ENGINE._public_flow_structure(source, reference, int(dimension)))
            public_structure_cache[cache_key] = cached
        return cached[1]

    all_source_rows = [incumbent] + [row for row in candidates if row is not None]
    source_scored = []
    for source in all_source_rows:
        try:
            (terms, coefficients, mask, public_key) = cached_public_flow_structure(source)
            coefficients = np.asarray(coefficients, float)
            parameter_count = int(np.count_nonzero(np.asarray(mask, bool)))
            public_cost = float(_ENGINE.candidate_structural_cost({'terms': list(terms), 'C': coefficients}))
            snapshot_mse = float(_ENGINE.candidate_snapshot_quadrature_mse(source, reference, float(dt), int(dimension)))
            if np.isfinite(snapshot_mse) and np.isfinite(public_cost):
                source_scored.append((snapshot_mse, parameter_count, public_cost, str(public_key), source))
        except Exception:
            continue
    source_scored.sort(key=lambda row: row[:4])
    source_width = 32
    source_evidence_width = source_width // 2
    source_description_width = source_width - source_evidence_width
    source_catalog = {row[3]: row for row in source_scored[:min(source_evidence_width, len(source_scored))]}
    for row in sorted(source_scored, key=lambda item: (int(item[1]), float(item[2]), float(item[0]), item[3]))[:min(source_description_width, len(source_scored))]:
        source_catalog.setdefault(row[3], row)
    selected_source_rows = sorted(source_catalog.values(), key=lambda row: row[:4])
    source_rows = [row[4] for row in selected_source_rows]
    (witness_library, _) = _ENGINE._operator_generic_witness_library(all_source_rows, reference, int(dimension))
    affine_unary_witnesses = []
    for node in witness_library if bool(enable_co_witnessed_affine_reflection) else []:
        try:
            if not isinstance(node, _ENGINE.Term) or node.op in ('const', 'c', 'x', 'add', 'mul', 'div') or len(node.children) != 1 or (not isinstance(node.children[0], _ENGINE.Term)):
                continue
            parsed = _ENGINE.affine_form(node.children[0])
            if parsed is None or not parsed[0]:
                continue
            weights = np.zeros(int(dimension), float)
            for (coordinate_index, value) in parsed[0].items():
                if 0 <= int(coordinate_index) < int(dimension):
                    weights[int(coordinate_index)] = float(value)
            weight_norm = float(np.linalg.norm(weights))
            if not np.isfinite(weight_norm) or weight_norm <= 0.0:
                continue
            affine_unary_witnesses.append((str(node.op), weights / weight_norm, float(parsed[1]) / weight_norm, _ENGINE.term_structural_key(node), node))
        except Exception:
            continue
    affine_unary_witnesses.sort(key=lambda row: (float(_ENGINE.operator_complexity(row[4])), row[0], row[3]))
    reflected_pair_catalog = {}
    reflection_tolerance = float(math.sqrt(np.finfo(float).eps))
    for (left_index, left_row) in enumerate(affine_unary_witnesses):
        for right_row in affine_unary_witnesses[left_index + 1:]:
            if left_row[0] != right_row[0]:
                continue
            direction_scale = max(1.0, float(np.max(np.abs(left_row[1]))), float(np.max(np.abs(right_row[1]))))
            if float(np.max(np.abs(left_row[1] - right_row[1]))) > reflection_tolerance * direction_scale:
                continue
            offset_scale = max(1.0, abs(float(left_row[2])), abs(float(right_row[2])))
            if abs(float(left_row[2]) + float(right_row[2])) > reflection_tolerance * offset_scale:
                continue
            if max(abs(float(left_row[2])), abs(float(right_row[2]))) <= reflection_tolerance * offset_scale:
                continue
            pair = sorted((left_row[4], right_row[4]), key=_ENGINE.term_structural_key)
            pair_key = tuple((_ENGINE.term_structural_key(root) for root in pair))
            reflected_pair_catalog.setdefault(pair_key, pair)
    reflected_pair_rows = []
    for (pair_key, pair) in reflected_pair_catalog.items():
        try:
            projected = _ENGINE.candidate(fitting_array, scoring_array, float(dt), int(dimension), list(pair), 'operator_generic_co_witnessed_affine_reflection_support')
            if projected is None or _ENGINE.candidate_has_observed_domain_pole(projected, observed_cloud):
                continue
            (public_terms, public_coefficients, public_mask, public_key) = cached_public_flow_structure(projected)
            snapshot_mse = float(_ENGINE.candidate_snapshot_quadrature_mse(projected, reference, float(dt), int(dimension)))
            public_cost = float(_ENGINE.candidate_structural_cost({'terms': list(public_terms), 'C': np.asarray(public_coefficients, float)}))
            parameter_count = int(np.count_nonzero(np.asarray(public_mask, bool)))
            if np.isfinite(snapshot_mse) and np.isfinite(public_cost):
                reflected_pair_rows.append((snapshot_mse, parameter_count, public_cost, str(public_key), pair_key, projected))
        except Exception:
            continue
    reflected_pair_rows.sort(key=lambda row: row[:5])
    reflected_pair_cap = 16
    reflected_pair_width = min(int(reflected_pair_cap), len(reflected_pair_rows))
    reflected_pair_evidence_width = reflected_pair_width // 2
    reflected_pair_description_width = reflected_pair_width - reflected_pair_evidence_width
    if len(reflected_pair_rows) <= int(reflected_pair_cap):
        reflected_pair_front = {row[3]: row for row in reflected_pair_rows}
    else:
        reflected_pair_front = {row[3]: row for row in reflected_pair_rows[:reflected_pair_evidence_width]}
        for row in sorted(reflected_pair_rows, key=lambda item: (float(item[2]), int(item[1]), float(item[0]), item[3], item[4]))[:reflected_pair_description_width]:
            reflected_pair_front.setdefault(row[3], row)
    reflected_pair_sources = [row[5] for row in sorted(reflected_pair_front.values(), key=lambda row: row[:5])]
    multiplication_sources = []
    if bool(enable_witnessed_multiplication_continuation):
        (continuation_witness_library, _) = _ENGINE._operator_generic_witness_library(source_rows, reference, int(dimension))
        (multiplication_sources, _) = _generic_witnessed_multiplication_continuation_sources(continuation_witness_library, fitting_array, scoring_array, reference, float(dt), int(dimension))
        source_rows = list(source_rows) + list(multiplication_sources)
    shared_catalog = {}
    for node in witness_library:
        if node.op in ('const', 'c', 'x', 'add', 'mul', 'div') or len(node.children) != 1 or (not isinstance(node.children[0], _ENGINE.Term)):
            continue
        child = node.children[0]
        child_key = _ENGINE.generic_term_topology_key(child)
        node_key = _ENGINE.generic_term_topology_key(node)
        ordering = (float(_ENGINE.operator_complexity(node)), _ENGINE.term_structural_key(node))
        previous = shared_catalog.setdefault(child_key, {}).get(node_key)
        if previous is None or ordering < previous[0]:
            shared_catalog[child_key][node_key] = (ordering, node)
    shared_groups = []
    for (child_key, catalog) in shared_catalog.items():
        nodes = [row[1] for row in catalog.values()]
        if not nodes:
            continue
        child = min((node.children[0] for node in nodes), key=lambda value: (float(_ENGINE.operator_complexity(value)), _ENGINE.term_structural_key(value)))
        shared_groups.append((float(_ENGINE.operator_complexity(child)), repr(child_key), child, sorted(nodes, key=lambda value: (float(_ENGINE.operator_complexity(value)), _ENGINE.term_structural_key(value)))))
    shared_groups.sort(key=lambda row: (row[0], row[1]))
    production_shared_groups = list(shared_groups)
    if bool(affine_unary_first_round):
        production_shared_groups = []
        for row in shared_groups:
            try:
                parsed_child = _ENGINE.affine_form(row[2])
                if parsed_child is not None and any((abs(float(value)) > 0.0 for value in parsed_child[0].values())):
                    production_shared_groups.append(row)
            except Exception:
                continue
    approved_shared_sources = []
    approved_raw_roots = []
    approved_joint_shared_child_root_groups = []
    approved_multicoordinate_unary_root_keys = set()
    approved_atomic_unary_root_keys = set()
    approved_unary_and_carrier_root_keys = set()
    approved_self_product_root_keys = set()
    approved_joint_context = _ENGINE.generic_crossfit_context(fitting_array)
    shared_group_limit = 16
    for (_, _, child, witnessed_nodes) in production_shared_groups[:shared_group_limit]:
        try:
            shared_child = _generic_parameterized_witnessed_shared_child(child, int(dimension))
            unary_nodes = []
            for operator in _ENGINE.GENERIC_COMPOSITION_PRIMITIVES:
                node = _ENGINE.unary(str(operator), shared_child)
                if _ENGINE.same_term(node, shared_child):
                    continue
                if len(node.children) != 1 or not isinstance(node.children[0], _ENGINE.Term):
                    continue
                unary_nodes.append(node)
            unary_nodes = _ENGINE.dedupe(unary_nodes)
            joint_shared_child = child
            if not _ENGINE.term_scalar_leaf_values(joint_shared_child):
                joint_shared_child = _ENGINE.mul(_ENGINE.cval(1.0), joint_shared_child)
            witnessed_unary_nodes = _ENGINE.dedupe([_ENGINE.unary(str(node.op), joint_shared_child) for node in witnessed_nodes])
            witnessed_unary_scores = _ENGINE.generic_crossfit_scores(witnessed_unary_nodes, approved_joint_context)
            witnessed_unary_rows = [(float(witnessed_unary_scores.get(_ENGINE.term_structural_key(node), -1e+100)), float(_ENGINE.operator_complexity(node)), _ENGINE.term_structural_key(node), node) for node in witnessed_unary_nodes]
            witnessed_unary_catalog = {row[2]: row for row in sorted(witnessed_unary_rows, key=lambda row: (-row[0], row[1], row[2]))[:2]}
            for row in sorted(witnessed_unary_rows, key=lambda row: (row[1], row[2], -row[0]))[:2]:
                witnessed_unary_catalog.setdefault(row[2], row)
            witnessed_unary_nodes = [row[3] for row in sorted(witnessed_unary_catalog.values(), key=lambda row: (-row[0], row[1], row[2]))]
            if any((_generic_is_multicoordinate_unary_of_shared_child(node) for node in unary_nodes)):
                approved_multicoordinate_unary_root_keys.update((_ENGINE.term_structural_key(node) for node in unary_nodes))
            coordinate_nodes = [_ENGINE.state(index) for index in range(int(dimension))]
            carrier_nodes = _ENGINE.dedupe([_ENGINE.mul(coordinate, node) for node in unary_nodes for coordinate in coordinate_nodes])
            approved_unary_and_carrier_root_keys.update((_ENGINE.term_structural_key(node) for node in list(unary_nodes) + list(carrier_nodes)))
            approved_atomic_unary_root_keys.update((_ENGINE.term_structural_key(node) for node in unary_nodes))
            product_nodes = _ENGINE.dedupe([_ENGINE.mul(left, right) for (left_index, left) in enumerate(unary_nodes) for right in unary_nodes[left_index:]])
            approved_self_product_root_keys.update((_ENGINE.term_structural_key(node) for node in product_nodes if _generic_contains_shared_argument_unary_self_product(node)))
            approved_raw_roots.extend(list(unary_nodes) + list(carrier_nodes) + list(product_nodes))
            if len(witnessed_unary_nodes) >= 2:
                for (left_index, left) in enumerate(witnessed_unary_nodes):
                    for right in witnessed_unary_nodes[left_index + 1:]:
                        approved_joint_shared_child_root_groups.append(_ENGINE.unique_generic_topologies(_ENGINE.dedupe([left, right, _ENGINE.mul(left, left), _ENGINE.mul(left, right), _ENGINE.mul(right, right)])))
        except Exception:
            continue
    approved_reflection_evidence_roots = _ENGINE.dedupe(approved_raw_roots) if bool(enable_co_witnessed_affine_reflection) else []
    approved_raw_roots = _ENGINE.unique_generic_topologies(_ENGINE.dedupe(approved_raw_roots))
    affine_unary_keys = {row[3] for row in affine_unary_witnesses}
    for node in approved_reflection_evidence_roots:
        try:
            if not isinstance(node, _ENGINE.Term) or node.op in ('const', 'c', 'x', 'add', 'mul', 'div') or len(node.children) != 1 or (not isinstance(node.children[0], _ENGINE.Term)) or (_ENGINE.term_structural_key(node) in affine_unary_keys):
                continue
            parsed = _ENGINE.affine_form(node.children[0])
            if parsed is None or not parsed[0]:
                continue
            weights = np.zeros(int(dimension), float)
            for (coordinate_index, value) in parsed[0].items():
                if 0 <= int(coordinate_index) < int(dimension):
                    weights[int(coordinate_index)] = float(value)
            weight_norm = float(np.linalg.norm(weights))
            if not np.isfinite(weight_norm) or weight_norm <= 0.0:
                continue
            affine_unary_witnesses.append((str(node.op), weights / weight_norm, float(parsed[1]) / weight_norm, _ENGINE.term_structural_key(node), node))
            affine_unary_keys.add(_ENGINE.term_structural_key(node))
        except Exception:
            continue
    affine_unary_witnesses.sort(key=lambda row: (float(_ENGINE.operator_complexity(row[4])), row[0], row[3]))
    reflected_parameter_initialization_keys = set()
    for (left_index, left_row) in enumerate(affine_unary_witnesses):
        for right_row in affine_unary_witnesses[left_index + 1:]:
            if left_row[0] != right_row[0]:
                continue
            direction_scale = max(1.0, float(np.max(np.abs(left_row[1]))), float(np.max(np.abs(right_row[1]))))
            same_direction = bool(float(np.max(np.abs(left_row[1] - right_row[1]))) <= reflection_tolerance * direction_scale)
            opposite_direction = bool(float(np.max(np.abs(left_row[1] + right_row[1]))) <= reflection_tolerance * direction_scale)
            offset_scale = max(1.0, abs(float(left_row[2])), abs(float(right_row[2])))
            opposite_offset = bool(abs(float(left_row[2]) + float(right_row[2])) <= reflection_tolerance * offset_scale)
            if not opposite_offset:
                continue
            if max(abs(float(left_row[2])), abs(float(right_row[2]))) <= reflection_tolerance * offset_scale:
                continue
            pair = None
            reflected_parameter_initialization = False
            if same_direction:
                pair = sorted((left_row[4], right_row[4]), key=_ENGINE.term_structural_key)
            elif opposite_direction:
                try:
                    left_values = _ENGINE.feature(observed_cloud, [left_row[4]]).reshape(-1)
                    right_values = _ENGINE.feature(observed_cloud, [right_row[4]]).reshape(-1)
                    value_scale = max(1.0, float(np.max(np.abs(left_values))), float(np.max(np.abs(right_values))))
                    empirical_sign_invariance = bool(np.all(np.isfinite(left_values)) and np.all(np.isfinite(right_values)) and (float(np.max(np.abs(left_values - right_values))) <= reflection_tolerance * value_scale))
                    parsed_right = _ENGINE.affine_form(right_row[4].children[0])
                    if empirical_sign_invariance and parsed_right is not None:
                        physical = np.zeros(int(dimension), float)
                        for (coordinate_index, value) in parsed_right[0].items():
                            if 0 <= int(coordinate_index) < int(dimension):
                                physical[int(coordinate_index)] = float(value)
                        reflected_child = _ENGINE.affine_term([_ENGINE.state(index) for index in range(int(dimension))], physical, -float(parsed_right[1]))
                        reflected_root = _ENGINE.unary(str(right_row[4].op), reflected_child)
                        pair = sorted((left_row[4], reflected_root), key=_ENGINE.term_structural_key)
                        reflected_parameter_initialization = True
                except Exception:
                    pair = None
            if pair is None:
                continue
            pair_key = tuple((_ENGINE.term_structural_key(root) for root in pair))
            if pair_key in reflected_pair_catalog:
                continue
            reflected_pair_catalog[pair_key] = pair
            if reflected_parameter_initialization:
                reflected_parameter_initialization_keys.add(pair_key)
            try:
                projected = _ENGINE.candidate(fitting_array, scoring_array, float(dt), int(dimension), list(pair), 'operator_generic_co_witnessed_affine_reflection_support')
                if projected is None or _ENGINE.candidate_has_observed_domain_pole(projected, observed_cloud):
                    continue
                (public_terms, public_coefficients, public_mask, public_key) = cached_public_flow_structure(projected)
                snapshot_mse = float(_ENGINE.candidate_snapshot_quadrature_mse(projected, reference, float(dt), int(dimension)))
                public_cost = float(_ENGINE.candidate_structural_cost({'terms': list(public_terms), 'C': np.asarray(public_coefficients, float)}))
                parameter_count = int(np.count_nonzero(np.asarray(public_mask, bool)))
                if np.isfinite(snapshot_mse) and np.isfinite(public_cost):
                    reflected_pair_rows.append((snapshot_mse, parameter_count, public_cost, str(public_key), pair_key, projected))
            except Exception:
                continue
    reflected_pair_rows.sort(key=lambda row: row[:5])
    incumbent_reflection_metrics = None
    try:
        (incumbent_public_terms, incumbent_public_coefficients, incumbent_public_mask, _) = cached_public_flow_structure(incumbent)
        incumbent_reflection_metrics = (float(_ENGINE.candidate_snapshot_quadrature_mse(incumbent, reference, float(dt), int(dimension))), int(np.count_nonzero(np.asarray(incumbent_public_mask, bool))), float(_ENGINE.candidate_structural_cost({'terms': list(incumbent_public_terms), 'C': np.asarray(incumbent_public_coefficients, float)})))
    except Exception:
        incumbent_reflection_metrics = None
    reflected_pair_evidence_rows = []
    for row in reflected_pair_rows:
        dominated_by_incumbent = False
        if incumbent_reflection_metrics is not None and all((np.isfinite(value) for value in incumbent_reflection_metrics)):
            (incumbent_mse, incumbent_parameters, incumbent_cost) = incumbent_reflection_metrics
            dominated_by_incumbent = bool(float(incumbent_mse) <= float(row[0]) and int(incumbent_parameters) <= int(row[1]) and (float(incumbent_cost) <= float(row[2])) and (float(incumbent_mse) < float(row[0]) or int(incumbent_parameters) < int(row[1]) or float(incumbent_cost) < float(row[2])))
        if not dominated_by_incumbent:
            reflected_pair_evidence_rows.append(row)
    reflected_pair_width = min(int(reflected_pair_cap), len(reflected_pair_evidence_rows))
    reflected_pair_evidence_width = reflected_pair_width // 2
    reflected_pair_description_width = reflected_pair_width - reflected_pair_evidence_width
    if len(reflected_pair_evidence_rows) <= int(reflected_pair_cap):
        reflected_pair_front = {row[3]: row for row in reflected_pair_evidence_rows}
    else:
        reflected_pair_front = {row[3]: row for row in reflected_pair_evidence_rows[:reflected_pair_evidence_width]}
        for row in sorted(reflected_pair_evidence_rows, key=lambda item: (float(item[2]), int(item[1]), float(item[0]), item[3], item[4]))[:reflected_pair_description_width]:
            reflected_pair_front.setdefault(row[3], row)
    reflected_pair_sources = [row[5] for row in sorted(reflected_pair_front.values(), key=lambda row: row[:5])]
    approved_context = _ENGINE.generic_crossfit_context(fitting_array)
    approved_scores = _ENGINE.generic_crossfit_scores(approved_raw_roots, approved_context)
    (approved_state_cloud, _) = _ENGINE.flatten_pairs(fitting_array)
    approved_rows = []
    for root in approved_raw_roots:
        score = approved_scores.get(_ENGINE.term_structural_key(root))
        if score is None or not np.isfinite(score):
            continue
        approved_rows.append((float(score), float(_ENGINE.operator_complexity(root)), int(len(_ENGINE.term_scalar_leaf_values(root))), _ENGINE.term_structural_key(root), root))
    approved_rows.sort(key=lambda row: row[:4])
    approved_fixed_coverage_rows = [row for row in approved_rows if row[3] in approved_unary_and_carrier_root_keys]
    approved_projection_cap = max(384, len(approved_fixed_coverage_rows))
    approved_beam_catalog = {row[3]: row for row in approved_fixed_coverage_rows}
    remaining_projection_cap = max(0, approved_projection_cap - len(approved_beam_catalog))
    approved_evidence_width = remaining_projection_cap // 2
    approved_description_width = remaining_projection_cap - approved_evidence_width
    ordinary_approved_rows = [row for row in approved_rows if row[3] not in approved_beam_catalog]
    for row in ordinary_approved_rows[:approved_evidence_width]:
        approved_beam_catalog.setdefault(row[3], row)
    for row in sorted(ordinary_approved_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:approved_description_width]:
        approved_beam_catalog.setdefault(row[3], row)
    approved_beam = sorted(approved_beam_catalog.values(), key=lambda row: row[:4])
    approved_joint_public_keys = set()
    approved_atomic_roots = [row[4] for row in approved_beam]
    approved_projection_tasks = [('joint', index) for index in range(len(approved_joint_shared_child_root_groups))]
    approved_projection_tasks.extend((('atomic', index) for index in range(len(approved_atomic_roots))))
    approved_projection_payload = {'joint_roots': approved_joint_shared_child_root_groups, 'atomic_roots': approved_atomic_roots, 'fitting_array': fitting_array, 'scoring_array': scoring_array, 'dt': float(dt), 'dimension': int(dimension), 'observed_cloud': observed_cloud}
    projection_evidence_key = _affine_weak_evidence_key((fitting_array,), (scoring_array,), observed_cloud, float(dt), int(dimension), 0)
    projection_keys = []
    pending_projection_tasks = []
    pending_projection_keys = set()
    for task in approved_projection_tasks:
        (kind, index) = task
        roots = approved_joint_shared_child_root_groups[int(index)] if str(kind) == 'joint' else [approved_atomic_roots[int(index)]]
        cache_key = (projection_evidence_key, str(kind), tuple((_ENGINE.term_structural_key(root) for root in roots)))
        projection_keys.append(cache_key)
        if cache_key not in _AFFINE_PROJECTION_RESULT_CACHE and cache_key not in pending_projection_keys:
            pending_projection_tasks.append(task)
            pending_projection_keys.add(cache_key)
    pending_projection_results = _deterministic_affine_parallel_map('approved_projection', pending_projection_tasks, approved_projection_payload)
    fresh_projection_results = {}
    for (kind, index, projected, error) in pending_projection_results:
        roots = approved_joint_shared_child_root_groups[int(index)] if str(kind) == 'joint' else [approved_atomic_roots[int(index)]]
        cache_key = (projection_evidence_key, str(kind), tuple((_ENGINE.term_structural_key(root) for root in roots)))
        fresh_projection_results[cache_key] = (projected, error)
    approved_projection_results = []
    for task, cache_key in zip(approved_projection_tasks, projection_keys):
        (projected, error) = fresh_projection_results.get(cache_key, _AFFINE_PROJECTION_RESULT_CACHE[cache_key] if cache_key in _AFFINE_PROJECTION_RESULT_CACHE else (None, "KeyError('missing approved projection result')"))
        approved_projection_results.append((str(task[0]), int(task[1]), projected, error))
    _AFFINE_PROJECTION_RESULT_CACHE.update(fresh_projection_results)
    if len(_AFFINE_PROJECTION_RESULT_CACHE) > 4096:
        for old_key in tuple(_compute_islice(_AFFINE_PROJECTION_RESULT_CACHE, len(_AFFINE_PROJECTION_RESULT_CACHE) - 4096)):
            _AFFINE_PROJECTION_RESULT_CACHE.pop(old_key, None)
    for (kind, index, projected, error) in approved_projection_results:
        if error is not None:
            continue
        if projected is None:
            continue
        approved_shared_sources.append(projected)
        if str(kind) == 'joint':
            try:
                approved_joint_public_keys.add(str(cached_public_flow_structure(projected)[3]))
            except Exception:
                pass
    approved_shared_catalog = {}
    for projected in approved_shared_sources:
        try:
            public_key = cached_public_flow_structure(projected)[3]
        except Exception:
            public_key = repr(tuple((_ENGINE.term_structural_key(term) for term in projected.get('terms', ()))))
        approved_shared_catalog.setdefault(public_key, projected)
    approved_shared_sources = list(approved_shared_catalog.values())
    approved_parameterized_roots = [row[4] for row in approved_beam if _ENGINE.term_scalar_leaf_values(row[4])]
    for projected in approved_shared_sources:
        try:
            coefficients = np.asarray(projected['C'], float)
            for (_, active_term, _) in _ENGINE.active_terms_and_support(projected['terms'], coefficients):
                if _ENGINE.term_scalar_leaf_values(active_term):
                    approved_parameterized_roots.append(active_term)
        except Exception:
            continue
    approved_parameterized_roots = _ENGINE.unique_generic_topologies(_ENGINE.dedupe(approved_parameterized_roots))
    approved_continuation_rows = []
    approved_product_continuation_keys = set()
    approved_self_product_continuation_keys = set()
    for projected in approved_shared_sources:
        try:
            (terms, coefficients, mask, public_key) = cached_public_flow_structure(projected)
            public_cost = float(_ENGINE.candidate_structural_cost({'terms': list(terms), 'C': np.asarray(coefficients, float)}))
            snapshot_mse = float(_ENGINE.candidate_snapshot_quadrature_mse(projected, reference, float(dt), int(dimension)))
            parameter_count = int(np.count_nonzero(np.asarray(mask, bool)))
            if np.isfinite(snapshot_mse) and np.isfinite(public_cost):
                approved_continuation_rows.append((snapshot_mse, parameter_count, public_cost, str(public_key), projected))
                if any((_generic_contains_shared_argument_unary_product(term) for term in terms)):
                    approved_product_continuation_keys.add(str(public_key))
                if any((_generic_contains_shared_argument_unary_self_product(term) for term in terms)):
                    approved_self_product_continuation_keys.add(str(public_key))
        except Exception:
            continue
    approved_continuation_rows.sort(key=lambda row: row[:4])
    approved_continuation_width = 8
    approved_joint_continuation_rows = [row for row in approved_continuation_rows if row[3] in approved_joint_public_keys]
    approved_continuation_catalog = {row[3]: row for row in approved_joint_continuation_rows[:approved_continuation_width // 2]}
    for row in sorted(approved_joint_continuation_rows, key=lambda item: (int(item[1]), float(item[2]), float(item[0]), item[3]))[:approved_continuation_width - approved_continuation_width // 2]:
        approved_continuation_catalog.setdefault(row[3], row)
    remaining_continuation_width = max(0, approved_continuation_width - len(approved_continuation_catalog))
    approved_continuation_evidence_width = remaining_continuation_width // 2
    approved_continuation_description_width = remaining_continuation_width - approved_continuation_evidence_width
    for row in approved_continuation_rows[:approved_continuation_evidence_width]:
        approved_continuation_catalog.setdefault(row[3], row)
    for row in sorted(approved_continuation_rows, key=lambda item: (int(item[1]), float(item[2]), float(item[0]), item[3]))[:approved_continuation_description_width]:
        approved_continuation_catalog.setdefault(row[3], row)
    approved_continuation_sources = [row[4] for row in sorted(approved_continuation_catalog.values(), key=lambda item: item[:4])]
    source_rows = list(source_rows) + list(approved_continuation_sources)
    approved_joint_continuation_sources = [row[4] for row in approved_continuation_catalog.values() if row[3] in approved_joint_public_keys]
    (groups, _) = _ENGINE._operator_generic_active_atom_groups(source_rows, reference, int(dimension), public_structure_cache=public_structure_cache)
    (global_atom_cloud, _) = _ENGINE.flatten_pairs(fitting_array)
    resource_atom_keys = {_ENGINE.term_structural_key(node) for node in _generic_coordinate_product_dag_resources(int(dimension))}
    global_atom_candidates = _ENGINE.dedupe(list(_generic_coordinate_product_dag_resources(int(dimension))) + list(witness_library))
    global_atom_rows = []
    for node in global_atom_candidates:
        if not isinstance(node, _ENGINE.Term) or node.op in ('const', 'c') or int(_ENGINE.term_dag_node_count(node)) > int(_GENERIC_COORDINATE_PRODUCT_NODE_LIMIT) or (float(_ENGINE.operator_complexity(node)) > float(_GENERIC_COORDINATE_PRODUCT_DESCRIPTION_LIMIT)):
            continue
        global_atom_rows.append((float(_ENGINE.operator_complexity(node)), float(_ENGINE.operator_complexity(node)), node))
    global_atom_rows.sort(key=lambda row: (float(row[0]), _ENGINE.term_structural_key(row[2])))
    resource_atom_rows = [row for row in global_atom_rows if _ENGINE.term_structural_key(row[2]) in resource_atom_keys]
    witness_atom_rows = [row for row in global_atom_rows if _ENGINE.term_structural_key(row[2]) not in resource_atom_keys]
    resource_atom_rank = _ENGINE._operator_generic_function_rank_front(resource_atom_rows, global_atom_cloud)
    witness_atom_rank = _ENGINE._operator_generic_function_rank_front(witness_atom_rows, global_atom_cloud)
    coordinate_atoms = [_ENGINE.state(index) for index in range(int(dimension))]
    common_global_atom_budget = 16
    global_atom_width = min(int(common_global_atom_budget), len(coordinate_atoms) + len(resource_atom_rank) + len(witness_atom_rank))
    if len(coordinate_atoms) >= int(common_global_atom_budget):
        global_atoms = []
        global_atom_width = 0
    else:
        global_atoms = list(_ENGINE.dedupe(coordinate_atoms))
    rank_streams = (resource_atom_rank, witness_atom_rank)
    rank_indices = [0, 0]
    while len(global_atoms) < global_atom_width:
        added = False
        for (stream_index, stream) in enumerate(rank_streams):
            while rank_indices[stream_index] < len(stream):
                node = stream[rank_indices[stream_index]][2]
                rank_indices[stream_index] += 1
                key = _ENGINE.term_structural_key(node)
                if any((_ENGINE.term_structural_key(existing) == key for existing in global_atoms)):
                    continue
                global_atoms.append(node)
                added = True
                break
            if len(global_atoms) >= global_atom_width:
                break
        if not added:
            break
    existing_group_keys = {tuple(sorted((_ENGINE.term_structural_key(term) for term in record['atoms']), key=repr)) for record in groups}
    global_groups = []
    for (left_index, left) in enumerate(global_atoms):
        for right in global_atoms[left_index + 1:]:
            atoms = _ENGINE.dedupe([_ENGINE.const_one('base'), left, right])
            signature = tuple(sorted((_ENGINE.term_structural_key(term) for term in atoms), key=repr))
            if signature in existing_group_keys:
                continue
            existing_group_keys.add(signature)
            global_groups.append({'atoms': atoms, 'witness_count': 1, 'outputs': np.ones(int(dimension), int)})
    groups = list(groups) + list(global_groups)
    resource_global_groups = [record for record in global_groups if all((atom.op == 'const' or _ENGINE.term_structural_key(atom) in resource_atom_keys for atom in record['atoms']))]
    minimum_description_memo = {}
    resource_global_roots = _ENGINE.unique_generic_topologies(_ENGINE.dedupe([_ENGINE._operator_generic_observed_domain_minimum_description_root(root, observed_cloud, memo=minimum_description_memo) for root in _ENGINE._operator_generic_parameterized_binary_roots(resource_global_groups)]))
    resource_global_root_keys = {_ENGINE.term_structural_key(root) for root in resource_global_roots}
    (joint_continuation_groups, _) = _ENGINE._operator_generic_active_atom_groups(approved_joint_continuation_sources, reference, int(dimension), public_structure_cache=public_structure_cache)
    joint_continuation_roots = _ENGINE.unique_generic_topologies(_ENGINE.dedupe([_ENGINE._operator_generic_observed_domain_minimum_description_root(root, observed_cloud, memo=minimum_description_memo) for root in _ENGINE._operator_generic_parameterized_binary_roots(joint_continuation_groups)]))
    joint_continuation_root_keys = {_ENGINE.term_structural_key(root) for root in joint_continuation_roots}
    roots = _ENGINE._operator_generic_parameterized_binary_roots(groups)
    ordinary_roots = _ENGINE.unique_generic_topologies(_ENGINE.dedupe([_ENGINE._operator_generic_observed_domain_minimum_description_root(root, observed_cloud, memo=minimum_description_memo) for root in roots]))
    approved_root_keys = {_ENGINE.term_structural_key(root) for root in approved_parameterized_roots}
    roots = _ENGINE.unique_generic_topologies(_ENGINE.dedupe(list(approved_parameterized_roots) + list(ordinary_roots)))
    roots.sort(key=lambda root: (float(_ENGINE.operator_complexity(root)), _ENGINE.term_structural_key(root)))
    if len(roots) > int(root_budget):
        approved_roots = [root for root in roots if _ENGINE.term_structural_key(root) in approved_root_keys]
        ordinary_budget = max(0, int(root_budget) - len(approved_roots))
        roots = _ENGINE.dedupe(approved_roots + [root for root in roots if _ENGINE.term_structural_key(root) not in approved_root_keys][:ordinary_budget])
    else:
        pass
    if bool(affine_unary_first_round):
        roots = [root for root in roots if _generic_is_affine_unary_of_shared_child(root)]
    if not roots:
        diagnostic['skipped_reason'] = 'no_witnessed_affine_unary_topology' if bool(affine_unary_first_round) else 'no_operator_generic_binary_topology'
        return ([], diagnostic)
    snapshot_context = _ENGINE.generic_crossfit_context(fitting_array)
    snapshot_scores = _ENGINE.generic_crossfit_scores(roots, snapshot_context)
    (state_cloud, _) = _ENGINE.flatten_pairs(fitting_array)
    observation_count = max(2, int(state_cloud.shape[0] * int(dimension)))
    snapshot_positive = []
    for root in roots:
        score = snapshot_scores.get(_ENGINE.term_structural_key(root))
        if score is None:
            continue
        scalar_count = int(len(_ENGINE.term_scalar_leaf_values(root)))
        delta = _ENGINE._operator_generic_crossfit_bic_delta(score, scalar_count, observation_count)
        approved_parameterized = _ENGINE.term_structural_key(root) in approved_root_keys
        joint_continuation_witnessed = _ENGINE.term_structural_key(root) in joint_continuation_root_keys
        if scalar_count > 0 and (approved_parameterized or joint_continuation_witnessed or (np.isfinite(delta) and delta < 0.0)):
            snapshot_positive.append((float(delta), float(score), root))
    snapshot_positive.sort(key=lambda row: (float(row[0]), float(_ENGINE.operator_complexity(row[2])), int(len(_ENGINE.term_scalar_leaf_values(row[2]))), _ENGINE.term_structural_key(row[2])))
    snapshot_weak_cap = max(384, int(weak_profile_beam) * 3)
    snapshot_rank_rows = _ENGINE._operator_generic_function_rank_front(sorted(snapshot_positive, key=lambda item: (float(_ENGINE.operator_complexity(item[2])), int(len(_ENGINE.term_scalar_leaf_values(item[2]))), float(item[0]), _ENGINE.term_structural_key(item[2]))), state_cloud)
    snapshot_rank_width = min(int(snapshot_weak_cap), len(snapshot_rank_rows))
    snapshot_rank_catalog = {_ENGINE.term_structural_key(row[2]): row for row in snapshot_rank_rows[:snapshot_rank_width]}
    resource_snapshot_rows = [row for row in snapshot_positive if _ENGINE.term_structural_key(row[2]) in resource_global_root_keys]
    resource_snapshot_rank_rows = _ENGINE._operator_generic_function_rank_front(sorted(resource_snapshot_rows, key=lambda item: (float(_ENGINE.operator_complexity(item[2])), int(len(_ENGINE.term_scalar_leaf_values(item[2]))), float(item[0]), _ENGINE.term_structural_key(item[2]))), state_cloud)
    resource_snapshot_width = min(max(32, int(weak_profile_beam)), len(resource_snapshot_rows))
    resource_snapshot_streams = (list(resource_snapshot_rows), sorted(resource_snapshot_rows, key=lambda item: (float(_ENGINE.operator_complexity(item[2])), int(len(_ENGINE.term_scalar_leaf_values(item[2]))), float(item[0]), _ENGINE.term_structural_key(item[2]))), list(resource_snapshot_rank_rows))
    resource_snapshot_catalog = {}
    resource_snapshot_indices = [0, 0, 0]
    while len(resource_snapshot_catalog) < int(resource_snapshot_width):
        added = False
        for (stream_index, stream) in enumerate(resource_snapshot_streams):
            if resource_snapshot_indices[stream_index] >= len(stream):
                continue
            row = stream[resource_snapshot_indices[stream_index]]
            resource_snapshot_indices[stream_index] += 1
            key = _ENGINE.term_structural_key(row[2])
            if key not in resource_snapshot_catalog:
                resource_snapshot_catalog[key] = row
                added = True
            if len(resource_snapshot_catalog) >= int(resource_snapshot_width):
                break
        if not added and all((resource_snapshot_indices[index] >= len(stream) for (index, stream) in enumerate(resource_snapshot_streams))):
            break
    if len(snapshot_positive) > snapshot_weak_cap:
        approved_snapshot = [row for row in snapshot_positive if _ENGINE.term_structural_key(row[2]) in approved_root_keys]
        approved_snapshot_cap = min(int(weak_profile_beam), snapshot_weak_cap // 4)
        approved_snapshot_catalog = {_ENGINE.term_structural_key(row[2]): row for row in approved_snapshot[:approved_snapshot_cap // 2]}
        for row in sorted(approved_snapshot, key=lambda item: (float(_ENGINE.operator_complexity(item[2])), int(len(_ENGINE.term_scalar_leaf_values(item[2]))), float(item[0]), _ENGINE.term_structural_key(item[2])))[:approved_snapshot_cap - approved_snapshot_cap // 2]:
            approved_snapshot_catalog.setdefault(_ENGINE.term_structural_key(row[2]), row)
        for row in approved_snapshot:
            if _generic_is_multicoordinate_unary_of_shared_child(row[2]):
                approved_snapshot_catalog.setdefault(_ENGINE.term_structural_key(row[2]), row)
        joint_snapshot_rows = [row for row in snapshot_positive if _ENGINE.term_structural_key(row[2]) in joint_continuation_root_keys]
        joint_snapshot_width = min(512, len(joint_snapshot_rows))
        joint_snapshot_catalog = {_ENGINE.term_structural_key(row[2]): row for row in joint_snapshot_rows[:joint_snapshot_width // 2]}
        for row in sorted(joint_snapshot_rows, key=lambda item: (float(_ENGINE.operator_complexity(item[2])), int(len(_ENGINE.term_scalar_leaf_values(item[2]))), float(item[0]), _ENGINE.term_structural_key(item[2])))[:joint_snapshot_width - joint_snapshot_width // 2]:
            joint_snapshot_catalog.setdefault(_ENGINE.term_structural_key(row[2]), row)
        approved_snapshot_catalog.update(joint_snapshot_catalog)
        approved_snapshot_catalog.update(snapshot_rank_catalog)
        approved_snapshot_catalog.update(resource_snapshot_catalog)
        remaining_snapshot_cap = max(0, snapshot_weak_cap - len(approved_snapshot_catalog))
        snapshot_evidence_width = remaining_snapshot_cap // 2
        snapshot_description_width = remaining_snapshot_cap - snapshot_evidence_width
        snapshot_catalog = {_ENGINE.term_structural_key(row[2]): row for row in snapshot_positive[:snapshot_evidence_width]}
        for row in sorted(snapshot_positive, key=lambda item: (float(_ENGINE.operator_complexity(item[2])), int(len(_ENGINE.term_scalar_leaf_values(item[2]))), float(item[0]), _ENGINE.term_structural_key(item[2])))[:snapshot_description_width]:
            snapshot_catalog.setdefault(_ENGINE.term_structural_key(row[2]), row)
        snapshot_catalog.update(approved_snapshot_catalog)
        snapshot_positive = sorted(snapshot_catalog.values(), key=lambda row: (float(row[0]), float(_ENGINE.operator_complexity(row[2])), int(len(_ENGINE.term_scalar_leaf_values(row[2]))), _ENGINE.term_structural_key(row[2])))
    if not snapshot_positive:
        diagnostic['skipped_reason'] = 'no_positive_scalar_binary_topology'
        return ([], diagnostic)
    weak_rows = []
    weak_payload = {'roots': [row[2] for row in snapshot_positive], 'dimension': int(dimension), 'tuning_fit': tuning_fit, 'tuning_score': tuning_score, 'dt': float(dt), 'block_steps': int(block_steps), 'state_cloud': state_cloud, 'evidence_key': _affine_weak_evidence_key(tuning_fit, tuning_score, state_cloud, float(dt), int(dimension), int(block_steps))}
    weak_task_results = _deterministic_affine_parallel_map('initial_weak', range(len(snapshot_positive)), weak_payload)
    for (_, records) in weak_task_results:
        for (row, error) in records:
            if row is not None:
                weak_rows.append(row)
    weak_rows.sort(key=lambda row: row[:4])
    if not weak_rows:
        diagnostic['skipped_reason'] = 'no_weak_scoreable_scalar_binary_dag'
        return ([], diagnostic)
    evidence_width = max(1, int(weak_profile_beam) // 2)
    description_width = max(1, int(weak_profile_beam) - evidence_width)
    beam_catalog = {row[3]: row for row in weak_rows[:min(evidence_width, len(weak_rows))]}
    for row in sorted(weak_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:min(description_width, len(weak_rows))]:
        beam_catalog.setdefault(row[3], row)
    approved_weak_rows = [row for row in weak_rows if _ENGINE.term_structural_key(row[4]) in approved_root_keys]
    approved_profile_width = min(max(16, int(weak_profile_beam) // 2), len(approved_weak_rows))
    approved_profile_catalog = {row[3]: row for row in approved_weak_rows[:approved_profile_width // 2]}
    for row in sorted(approved_weak_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:approved_profile_width - approved_profile_width // 2]:
        approved_profile_catalog.setdefault(row[3], row)
    for row in approved_weak_rows:
        if _generic_is_multicoordinate_unary_of_shared_child(row[4]):
            approved_profile_catalog.setdefault(row[3], row)
    approved_rank_input = [(float(row[0]), float(row[1]), row[4], row) for row in sorted(approved_weak_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))]
    approved_rank_rows = [row[3] for row in _ENGINE._operator_generic_function_rank_front(approved_rank_input, state_cloud)]
    approved_rank_width = min(max(16, int(weak_profile_beam) // 2), len(approved_rank_rows))
    for row in approved_rank_rows[:approved_rank_width]:
        approved_profile_catalog.setdefault(row[3], row)
    approved_atomic_rows = [row for row in approved_weak_rows if isinstance(row[4], _ENGINE.Term) and row[4].op not in ('const', 'c', 'x', 'add', 'mul', 'div') and (len(row[4].children) == 1) and isinstance(row[4].children[0], _ENGINE.Term) and bool(_ENGINE.term_scalar_leaf_values(row[4].children[0]))]
    approved_atomic_width = min(32, len(approved_atomic_rows))
    approved_atomic_catalog = {row[3]: row for row in approved_atomic_rows[:approved_atomic_width // 2]}
    for row in sorted(approved_atomic_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:approved_atomic_width - approved_atomic_width // 2]:
        approved_atomic_catalog.setdefault(row[3], row)
    approved_profile_catalog.update(approved_atomic_catalog)
    approved_balanced_width = min(max(24, int(weak_profile_beam) // 3), len(approved_weak_rows))
    approved_balanced_catalog = {}
    approved_balanced_output_widths = []
    for output_index in range(int(dimension)):
        output_rows = [row for row in approved_weak_rows if int(output_index) in np.flatnonzero(row[7][-1])]
        output_rank_input = [(float(row[0]), float(row[1]), row[4], row) for row in sorted(output_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))]
        output_rank_rows = [row[3] for row in _ENGINE._operator_generic_function_rank_front(output_rank_input, state_cloud)]
        output_width = min(len(output_rows), int(approved_balanced_width) // max(1, int(dimension)) + int(output_index < int(approved_balanced_width) % max(1, int(dimension))))
        output_streams = (list(output_rows), sorted(output_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3])), list(output_rank_rows))
        output_indices = [0, 0, 0]
        output_catalog = {}
        while len(output_catalog) < int(output_width):
            added = False
            for (stream_index, stream) in enumerate(output_streams):
                if output_indices[stream_index] >= len(stream):
                    continue
                row = stream[output_indices[stream_index]]
                output_indices[stream_index] += 1
                if row[3] not in output_catalog:
                    output_catalog[row[3]] = row
                    added = True
                if len(output_catalog) >= int(output_width):
                    break
            if not added and all((output_indices[index] >= len(stream) for (index, stream) in enumerate(output_streams))):
                break
        approved_balanced_catalog.update(output_catalog)
        approved_balanced_output_widths.append(int(len(output_catalog)))
    approved_profile_catalog.update(approved_balanced_catalog)
    approved_balanced_profile_keys = set(approved_balanced_catalog)
    generic_rank_input = [(float(row[0]), float(row[1]), row[4], row) for row in sorted(weak_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))]
    generic_rank_rows = [row[3] for row in _ENGINE._operator_generic_function_rank_front(generic_rank_input, state_cloud)]
    generic_rank_width = min(int(weak_profile_beam), len(generic_rank_rows))
    generic_rank_catalog = {row[3]: row for row in generic_rank_rows[:generic_rank_width]}
    approved_profile_catalog.update(generic_rank_catalog)
    generic_rank_profile_keys = set(generic_rank_catalog)
    resource_weak_rows = [row for row in weak_rows if _ENGINE.term_structural_key(row[4]) in resource_global_root_keys]
    resource_profile_width = min(max(16, int(weak_profile_beam) // 3), len(resource_weak_rows))
    resource_profile_catalog = {}
    resource_rank_count = 0
    resource_output_widths = []
    for output_index in range(int(dimension)):
        output_rows = [row for row in resource_weak_rows if int(output_index) in np.flatnonzero(row[7][-1])]
        output_rank_input = [(float(row[0]), float(row[1]), row[4], row) for row in sorted(output_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))]
        output_rank_rows = [row[3] for row in _ENGINE._operator_generic_function_rank_front(output_rank_input, state_cloud)]
        resource_rank_count += int(len(output_rank_rows))
        output_width = min(len(output_rows), int(resource_profile_width) // max(1, int(dimension)) + int(output_index < int(resource_profile_width) % max(1, int(dimension))))
        output_streams = (list(output_rows), sorted(output_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3])), list(output_rank_rows))
        output_indices = [0, 0, 0]
        output_catalog = {}
        while len(output_catalog) < int(output_width):
            added = False
            for (stream_index, stream) in enumerate(output_streams):
                if output_indices[stream_index] >= len(stream):
                    continue
                row = stream[output_indices[stream_index]]
                output_indices[stream_index] += 1
                if row[3] not in output_catalog:
                    output_catalog[row[3]] = row
                    added = True
                if len(output_catalog) >= int(output_width):
                    break
            if not added and all((output_indices[index] >= len(stream) for (index, stream) in enumerate(output_streams))):
                break
        resource_profile_catalog.update(output_catalog)
        resource_output_widths.append(int(len(output_catalog)))
    approved_profile_catalog.update(resource_profile_catalog)
    resource_profile_keys = set(resource_profile_catalog)
    multicoordinate_profile_keys = {row[3] for row in approved_weak_rows if _generic_is_multicoordinate_unary_of_shared_child(row[4])}
    joint_weak_rows = [row for row in weak_rows if _ENGINE.term_structural_key(row[4]) in joint_continuation_root_keys]
    joint_profile_width = min(48, len(joint_weak_rows))
    joint_profile_catalog = {row[3]: row for row in joint_weak_rows[:joint_profile_width // 2]}
    for row in sorted(joint_weak_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:joint_profile_width - joint_profile_width // 2]:
        joint_profile_catalog.setdefault(row[3], row)
    approved_profile_catalog.update(joint_profile_catalog)
    joint_profile_keys = set(joint_profile_catalog)
    beam_catalog.update(approved_profile_catalog)
    if len(beam_catalog) > int(weak_profile_beam):
        mandatory_keys = set(approved_profile_catalog)
        ordinary_rows = [row for (key, row) in beam_catalog.items() if key not in mandatory_keys]
        ordinary_rows.sort(key=lambda row: row[:4])
        keep_ordinary = max(0, int(weak_profile_beam) - len(approved_profile_catalog))
        beam_catalog = dict(approved_profile_catalog)
        for row in ordinary_rows[:keep_ordinary]:
            beam_catalog.setdefault(row[3], row)
    beam = sorted(beam_catalog.values(), key=lambda row: row[:4])
    scalar_zero_neighbors = []
    scalar_zero_payload = {'beam': beam, 'dimension': int(dimension), 'tuning_fit': tuning_fit, 'tuning_score': tuning_score, 'dt': float(dt), 'block_steps': int(block_steps), 'state_cloud': state_cloud}
    scalar_zero_task_results = _deterministic_affine_parallel_map('scalar_zero', range(len(beam)), scalar_zero_payload)
    for (_, neighbors, _) in scalar_zero_task_results:
        scalar_zero_neighbors.extend(neighbors)
    expanded_catalog = {}
    for row in list(beam) + list(scalar_zero_neighbors):
        previous = expanded_catalog.get(row[3])
        if previous is None or row[:3] < previous[:3]:
            expanded_catalog[row[3]] = row
    expanded_rows = sorted(expanded_catalog.values(), key=lambda row: row[:4])
    deletion_front_width = min(max(8, int(weak_profile_beam) // 3), len(scalar_zero_neighbors))
    deletion_front_catalog = {row[3]: row for row in sorted(scalar_zero_neighbors, key=lambda item: item[:4])[:deletion_front_width // 2]}
    for row in sorted(scalar_zero_neighbors, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:deletion_front_width - deletion_front_width // 2]:
        deletion_front_catalog.setdefault(row[3], row)
    post_deletion_cap = max(int(weak_profile_beam), 4 * int(weak_profile_beam) // 3)
    if len(expanded_rows) <= post_deletion_cap:
        beam = list(expanded_rows)
    else:
        joint_mandatory_rows = [row for row in expanded_rows if row[3] in joint_profile_keys]
        approved_mandatory_rows = [row for row in expanded_rows if row[3] in approved_balanced_profile_keys and row[3] not in joint_profile_keys]
        multicoordinate_mandatory_rows = [row for row in expanded_rows if row[3] in multicoordinate_profile_keys and row[3] not in joint_profile_keys and (row[3] not in approved_balanced_profile_keys)]
        atomic_mandatory_pool = [row for row in expanded_rows if isinstance(row[4], _ENGINE.Term) and row[4].op not in ('const', 'c', 'x', 'add', 'mul', 'div') and (len(row[4].children) == 1) and isinstance(row[4].children[0], _ENGINE.Term) and bool(_ENGINE.term_scalar_leaf_values(row[4].children[0])) and (row[3] not in joint_profile_keys) and (row[3] not in approved_balanced_profile_keys)]
        atomic_mandatory_cap = min(len(atomic_mandatory_pool), max(16, 3 * int(post_deletion_cap) // 4))
        atomic_mandatory_catalog = {row[3]: row for row in atomic_mandatory_pool[:atomic_mandatory_cap // 2]}
        for row in sorted(atomic_mandatory_pool, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:atomic_mandatory_cap - atomic_mandatory_cap // 2]:
            atomic_mandatory_catalog.setdefault(row[3], row)
        atomic_mandatory_rows = list(atomic_mandatory_catalog.values())
        resource_mandatory_rows = [row for row in expanded_rows if row[3] in resource_profile_keys and row[3] not in joint_profile_keys and (row[3] not in approved_balanced_profile_keys) and (row[3] not in multicoordinate_profile_keys) and (row[3] not in atomic_mandatory_catalog)]
        rank_mandatory_rows = [row for row in expanded_rows if row[3] in generic_rank_profile_keys and row[3] not in joint_profile_keys and (row[3] not in approved_balanced_profile_keys) and (row[3] not in multicoordinate_profile_keys) and (row[3] not in atomic_mandatory_catalog) and (row[3] not in resource_profile_keys)]
        other_mandatory_rows = [row for row in expanded_rows if row[3] not in multicoordinate_profile_keys and row[3] not in joint_profile_keys and (row[3] not in approved_balanced_profile_keys) and (row[3] not in atomic_mandatory_catalog) and (row[3] not in resource_profile_keys) and (row[3] not in generic_rank_profile_keys) and (row[3] in approved_profile_catalog or row[3] in deletion_front_catalog)]
        mandatory_rows = list(joint_mandatory_rows)
        mandatory_rows.extend(approved_mandatory_rows[:max(0, post_deletion_cap - len(mandatory_rows))])
        mandatory_rows.extend(resource_mandatory_rows[:max(0, post_deletion_cap - len(mandatory_rows))])
        mandatory_rows.extend(multicoordinate_mandatory_rows[:max(0, post_deletion_cap - len(mandatory_rows))])
        mandatory_rows.extend(atomic_mandatory_rows[:max(0, post_deletion_cap - len(mandatory_rows))])
        mandatory_rows.extend(rank_mandatory_rows[:max(0, post_deletion_cap - len(mandatory_rows))])
        mandatory_rows.extend(other_mandatory_rows[:max(0, post_deletion_cap - len(mandatory_rows))])
        remaining_cap = max(0, post_deletion_cap - len(mandatory_rows))
        expanded_evidence_width = remaining_cap // 2
        expanded_description_width = remaining_cap - expanded_evidence_width
        beam_catalog = {row[3]: row for row in mandatory_rows}
        for row in expanded_rows[:expanded_evidence_width]:
            beam_catalog.setdefault(row[3], row)
        for row in sorted(expanded_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:expanded_description_width]:
            beam_catalog.setdefault(row[3], row)
        beam = sorted(beam_catalog.values(), key=lambda row: row[:4])
    refined = []
    profile_payload = {'beam': beam, 'tuning_fit': tuning_fit, 'tuning_score': tuning_score, 'fitting': fitting, 'scoring': scoring, 'dt': float(dt), 'dimension': int(dimension), 'block_steps': int(block_steps), 'state_cloud': state_cloud, 'observed_cloud': observed_cloud, 'joint_continuation_root_keys': joint_continuation_root_keys, 'profile_iterations': int(profile_iterations), 'evidence_key': (weak_payload['evidence_key'], _affine_weak_evidence_key(fitting, scoring, observed_cloud, float(dt), int(dimension), int(block_steps)))}
    profile_task_results = _deterministic_affine_parallel_map('scalar_profile', range(len(beam)), profile_payload)
    for (_, refined_row, _, _) in profile_task_results:
        if refined_row is not None:
            refined.append(refined_row)
    refined.sort(key=lambda row: (float(row[0]), float(_ENGINE.operator_complexity(row[2])), int(len(_ENGINE.term_scalar_leaf_values(row[2]))), _ENGINE.term_structural_key(row[2])))
    post_profile_deletion_width = min(48, len(refined))
    post_profile_deletion_catalog = {_ENGINE.term_structural_key(row[2]): row for row in refined[:post_profile_deletion_width // 2]}
    for row in sorted(refined, key=lambda item: (float(_ENGINE.operator_complexity(item[2])), int(len(_ENGINE.term_scalar_leaf_values(item[2]))), float(item[0]), _ENGINE.term_structural_key(item[2])))[:post_profile_deletion_width - post_profile_deletion_width // 2]:
        post_profile_deletion_catalog.setdefault(_ENGINE.term_structural_key(row[2]), row)
    post_profile_deletion_seeds = sorted(post_profile_deletion_catalog.values(), key=lambda row: (float(row[0]), float(_ENGINE.operator_complexity(row[2])), int(len(_ENGINE.term_scalar_leaf_values(row[2]))), _ENGINE.term_structural_key(row[2])))
    post_profile_deleted = []
    post_profile_payload = {'rows': post_profile_deletion_seeds, 'dimension': int(dimension), 'fitting': fitting, 'scoring': scoring, 'dt': float(dt), 'block_steps': int(block_steps), 'state_cloud': state_cloud, 'observed_cloud': observed_cloud}
    post_profile_task_results = _deterministic_affine_parallel_map('post_profile_zero', range(len(post_profile_deletion_seeds)), post_profile_payload)
    for (_, deleted_rows, _, _) in post_profile_task_results:
        post_profile_deleted.extend(deleted_rows)
    post_profile_catalog = {}
    for row in post_profile_deleted:
        key = _ENGINE.term_structural_key(row[2])
        previous = post_profile_catalog.get(key)
        if previous is None or row[:2] < previous[:2]:
            post_profile_catalog[key] = row
    refined.extend(post_profile_catalog.values())
    refined.sort(key=lambda row: (float(row[0]), float(_ENGINE.operator_complexity(row[2])), int(len(_ENGINE.term_scalar_leaf_values(row[2]))), _ENGINE.term_structural_key(row[2])))
    if not refined:
        diagnostic['skipped_reason'] = 'no_finite_uniform_binary_profile'
        return ([], diagnostic)
    selected_row_ids = set()
    selected_output_root_fronts = []
    for output_index in range(int(dimension)):
        output_rows = []
        for (refined_index, row) in enumerate(refined):
            candidate_coefficients = np.asarray(row[3]['C'], float)
            if candidate_coefficients.ndim == 2 and candidate_coefficients.shape[0] > 0 and (candidate_coefficients.shape[1] > int(output_index)) and (abs(float(candidate_coefficients[-1, output_index])) > 0.0):
                output_rows.append((refined_index, row))
        ranked = [(float(row[0]), float(_ENGINE.operator_complexity(row[2])), row[2]) for (_, row) in output_rows]
        aliases = _ENGINE._operator_generic_exact_observed_alias_representatives(ranked, state_cloud)
        pareto = _ENGINE._operator_generic_evidence_complexity_pareto(aliases)
        rank_front = _ENGINE._operator_generic_function_rank_front(pareto, state_cloud)
        selected_output_root_fronts.append(_ENGINE.dedupe([row[2] for row in rank_front]))
        selected_output_keys = {_ENGINE.term_structural_key(row[2]) for row in rank_front}
        for (refined_index, row) in output_rows:
            if _ENGINE.term_structural_key(row[2]) in selected_output_keys:
                selected_row_ids.add(int(refined_index))
    selected = [row[3] for (index, row) in enumerate(refined) if int(index) in selected_row_ids]
    selected_root_terms = _ENGINE.dedupe([row[2] for (index, row) in enumerate(refined) if int(index) in selected_row_ids])
    additive_projected = []
    additive_root_limit = min(8, len(selected_root_terms))
    additive_roots = list(selected_root_terms[:additive_root_limit])
    if bool(affine_unary_first_round):
        additive_subsets = []
        additive_assignment_cap = 32
        output_support_fronts = []
        for output_roots in selected_output_root_fronts:
            local_roots = list(_ENGINE.dedupe(output_roots))[:4]
            local_supports = [[root] for root in local_roots]
            local_supports.extend(([local_roots[left_index], local_roots[right_index]] for left_index in range(len(local_roots)) for right_index in range(left_index + 1, len(local_roots))))
            output_support_fronts.append(local_supports[:8])
        if len(output_support_fronts) == int(dimension) and all(output_support_fronts):
            for assignment in cartesian_product(*output_support_fronts):
                subset = _ENGINE.dedupe([root for output_support in assignment for root in output_support])
                if len(subset) >= 2:
                    additive_subsets.append(subset)
                if len(additive_subsets) >= int(additive_assignment_cap):
                    break
        additive_subset_count = int(len(additive_subsets))
    else:
        additive_subset_count = (1 << len(additive_roots)) - 1
        additive_subsets = [[root for (index, root) in enumerate(additive_roots) if subset_bits & 1 << index] for subset_bits in range(1, additive_subset_count + 1)]
    additive_projection_payload = {'subsets': additive_subsets, 'fitting_array': fitting_array, 'scoring_array': scoring_array, 'dt': float(dt), 'dimension': int(dimension), 'observed_cloud': observed_cloud}
    additive_projection_results = _deterministic_affine_parallel_map('additive_projection', range(len(additive_subsets)), additive_projection_payload)
    for (_, projected, error) in additive_projection_results:
        if projected is not None:
            additive_projected.append(projected)
    additive_catalog = {}
    for projected in additive_projected:
        try:
            public_key = cached_public_flow_structure(projected)[3]
        except Exception:
            public_key = repr(tuple((_ENGINE.term_structural_key(term) for term in projected.get('terms', ()))))
        additive_catalog.setdefault(public_key, projected)
    additive_projected = list(additive_catalog.values())
    additive_weak_rows = []
    additive_weak_payload = {'projected': additive_projected, 'reference': reference, 'dimension': int(dimension), 'tuning_fit': tuning_fit, 'tuning_score': tuning_score, 'dt': float(dt), 'block_steps': int(block_steps)}
    additive_weak_results = _deterministic_affine_parallel_map('additive_weak', range(len(additive_projected)), additive_weak_payload)
    for (_, row, error) in additive_weak_results:
        if row is not None:
            additive_weak_rows.append(row)
    additive_weak_rows.sort(key=lambda row: row[:4])
    additive_return_width = min(8, len(additive_weak_rows))
    additive_evidence_width = int(additive_return_width) // 2
    additive_description_width = int(additive_return_width) - int(additive_evidence_width)
    additive_return_catalog = {row[3]: row for row in additive_weak_rows[:additive_evidence_width]}
    for row in sorted(additive_weak_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:additive_description_width]:
        additive_return_catalog.setdefault(row[3], row)
    additive_return_rows = sorted(additive_return_catalog.values(), key=lambda row: row[:4])
    additive_refine_width = int(additive_return_width)
    additive_refine_catalog = {row[3]: row for row in additive_weak_rows[:additive_refine_width // 2]}
    for row in sorted(additive_weak_rows, key=lambda item: (float(item[1]), int(item[2]), float(item[0]), item[3]))[:additive_refine_width - additive_refine_width // 2]:
        additive_refine_catalog.setdefault(row[3], row)
    additive_refined = []
    additive_refine_rows = list(additive_refine_catalog.values())
    additive_refine_payload = {'rows': additive_refine_rows, 'tuning_fit': tuning_fit, 'tuning_score': tuning_score, 'fitting': fitting, 'scoring': scoring, 'dt': float(dt), 'dimension': int(dimension), 'block_steps': int(block_steps), 'observed_cloud': observed_cloud}
    additive_refine_results = _deterministic_affine_parallel_map('additive_refine', range(len(additive_refine_rows)), additive_refine_payload)
    for (_, refined_candidate, error) in additive_refine_results:
        if refined_candidate is not None:
            additive_refined.append(refined_candidate)
    selected.extend(reflected_pair_sources)
    selected.extend((row[4] for row in additive_return_rows))
    selected.extend(additive_refined)
    diagnostic['triggered'] = True
    return (selected, diagnostic)

def _generic_local_heat_inverse_features(values, terms, noise_variance):
    values = np.asarray(values, float)
    noise_variance = np.asarray(noise_variance, float).reshape(-1)
    base = np.asarray(_ENGINE.feature_uncached(values, terms), float)
    corrected = base.copy()
    coordinate_scale = np.std(values, axis=0)
    coordinate_scale = np.where(np.isfinite(coordinate_scale) & (coordinate_scale > 1e-12), coordinate_scale, 1.0)
    for coordinate in range(values.shape[1]):
        variance = float(noise_variance[int(coordinate)])
        if not np.isfinite(variance) or variance <= 0.0:
            continue
        sigma = math.sqrt(variance)
        step = max(float(np.finfo(float).eps ** 0.25) * float(coordinate_scale[int(coordinate)]), 0.05 * float(sigma), 1e-08)
        plus = values.copy()
        minus = values.copy()
        plus[:, int(coordinate)] += float(step)
        minus[:, int(coordinate)] -= float(step)
        plus_values = np.asarray(_ENGINE.feature_uncached(plus, terms), float)
        minus_values = np.asarray(_ENGINE.feature_uncached(minus, terms), float)
        second = (plus_values - 2.0 * base + minus_values) / float(step * step)
        corrected -= 0.5 * float(variance) * second
    if corrected.shape != base.shape or not np.all(np.isfinite(corrected)):
        raise FloatingPointError('nonfinite generic heat-inverse features')
    return corrected

def _generic_boundary_zero_rows(values, basis, dt):
    values = np.asarray(values, float)
    basis = np.asarray(basis, float)
    maximum_even_lag = 2 * ((int(values.shape[0]) - 2) // 2)
    maximum_even_lag = min(36, int(maximum_even_lag))
    lags = tuple(range(8, maximum_even_lag + 1, 4))
    design_rows = []
    target_rows = []
    groups = []
    for lag in lags:
        weights = np.ones(int(lag) + 1, float)
        weights[1:-1:2] = 4.0
        weights[2:-1:2] = 2.0
        normalized_time = np.linspace(0.0, 1.0, int(lag) + 1)
        duration = float(lag) * float(dt)
        test = normalized_time ** 2 * (1.0 - normalized_time) ** 2
        test_prime = 2.0 * normalized_time * (1.0 - normalized_time) * (1.0 - 2.0 * normalized_time)
        kernels = ((test, test_prime / duration), (test * (2.0 * normalized_time - 1.0), (test_prime * (2.0 * normalized_time - 1.0) + 2.0 * test) / duration))
        for start in range(0, values.shape[0] - int(lag), 2):
            stop = int(start) + int(lag)
            for (kernel_index, (kernel, derivative)) in enumerate(kernels):
                design = float(dt) / 3.0 * (weights * kernel @ basis[start:stop + 1])
                target = -float(dt) / 3.0 * (weights * derivative @ values[start:stop + 1])
                if np.all(np.isfinite(design)) and np.all(np.isfinite(target)):
                    design_rows.append(np.asarray(design, float))
                    target_rows.append(np.asarray(target, float))
                    groups.append((int(lag), int(kernel_index)))
    if len(design_rows) < 4:
        raise ValueError('insufficient generic boundary-zero identities')
    return (np.asarray(design_rows, float), np.asarray(target_rows, float), tuple(groups), lags)

def _generic_boundary_zero_folds(terms, trajectories, dt, dimension, fold_count=3):
    trajectories = [np.asarray(trajectory, float) for trajectory in trajectories if np.asarray(trajectory).ndim == 2 and np.asarray(trajectory).shape[1] == int(dimension) and (np.asarray(trajectory).shape[0] >= 10)]
    if not trajectories:
        raise ValueError('no usable trajectory for generic boundary folds')
    residual_squares = np.zeros(int(dimension), float)
    residual_count = 0
    for trajectory in trajectories:
        estimate = _ENGINE._candidate_flow_deterministic_ssa_estimate(trajectory)
        residual = trajectory - estimate
        residual_squares += np.sum(residual * residual, axis=0)
        residual_count += int(residual.shape[0])
    noise_variance = residual_squares / max(1, int(residual_count))
    noise_variance = np.where(np.isfinite(noise_variance) & (noise_variance >= 0.0), noise_variance, 0.0)
    trajectory_basis = [_generic_local_heat_inverse_features(trajectory, terms, noise_variance) for trajectory in trajectories]
    buckets = [[] for _ in range(int(fold_count))]
    if any((trajectory.shape[0] >= 3 * 10 for trajectory in trajectories)):
        for (trajectory, basis) in zip(trajectories, trajectory_basis):
            if trajectory.shape[0] < 3 * 10:
                continue
            boundaries = np.linspace(0, trajectory.shape[0], int(fold_count) + 1, dtype=int)
            for fold_index in range(int(fold_count)):
                start = int(boundaries[int(fold_index)])
                stop = int(boundaries[int(fold_index) + 1])
                if stop - start >= 10:
                    buckets[int(fold_index)].append((trajectory[start:stop], basis[start:stop]))
    elif len(trajectories) >= int(fold_count):
        for (index, (trajectory, basis)) in enumerate(zip(trajectories, trajectory_basis)):
            buckets[int(index) % int(fold_count)].append((trajectory, basis))
    else:
        raise ValueError('insufficient spans for generic boundary folds')
    folds = []
    used_lags = set()
    for segments in buckets:
        rows = []
        for (trajectory, basis) in segments:
            try:
                rows.append(_generic_boundary_zero_rows(trajectory, basis, float(dt)))
            except ValueError:
                continue
        if not rows:
            continue
        folds.append({'design': np.vstack([row[0] for row in rows]), 'targets': np.vstack([row[1] for row in rows]), 'groups': tuple((group for row in rows for group in row[2]))})
        for row in rows:
            used_lags.update((int(value) for value in row[3]))
    if len(folds) < int(fold_count):
        raise ValueError('insufficient usable generic boundary folds')
    return (folds, np.asarray(noise_variance, float), tuple(sorted(used_lags)))

def _generic_boundary_joint_support_candidates(incumbent, candidates, flow_source, reference, dt, dimension, marginal_cap=32):
    diagnostic = {'triggered': False}
    trajectories = _ENGINE._flow_source_trajectories(flow_source, int(dimension))
    if len(trajectories) < 1:
        diagnostic['skipped_reason'] = 'no_ordered_trajectory'
        return ([], diagnostic)
    source_rows = [incumbent] + [row for row in candidates if row is not None]
    (witnessed, _) = _ENGINE._operator_generic_witness_library(source_rows, reference, int(dimension))
    initial_terms = [_ENGINE.const_one('rhs')] + [_ENGINE.state(index, 'rhs') for index in range(int(dimension))]
    catalog = {}
    for term in _ENGINE.dedupe(initial_terms + list(witnessed)):
        if term.op == 'c':
            continue
        ordering = (float(_ENGINE.operator_complexity(term)), _ENGINE.term_structural_key(term))
        key = _ENGINE.generic_term_topology_key(term)
        old = catalog.get(key)
        if old is None or ordering < old[0]:
            catalog[key] = (ordering, term)
    terms = [row[1] for row in sorted(catalog.values(), key=lambda row: row[0])]
    observed_cloud = np.concatenate(trajectories, axis=0)
    canonical_terms = _ENGINE.dedupe([_ENGINE._operator_generic_observed_domain_minimum_description_root(term, observed_cloud) for term in terms])
    nonlinear_rows = [(float(_ENGINE.operator_complexity(term)), float(_ENGINE.operator_complexity(term)), term) for term in canonical_terms if _ENGINE.affine_form(term) is None]
    nonlinear_rows.sort(key=lambda row: (float(row[0]), _ENGINE.term_structural_key(row[2])))
    nonlinear_aliases = _ENGINE._operator_generic_exact_observed_alias_representatives(nonlinear_rows, observed_cloud)
    nonlinear_rank = _ENGINE._operator_generic_function_rank_front(nonlinear_aliases, observed_cloud)
    canonical_affine = _ENGINE.dedupe(initial_terms)
    terms = _ENGINE.dedupe(canonical_affine + [row[2] for row in nonlinear_rank])
    term_topology_indices = {}
    for (index, term) in enumerate(terms):
        key = _ENGINE.generic_term_topology_key(term)
        old = term_topology_indices.get(key)
        ordering = (float(_ENGINE.operator_complexity(term)), _ENGINE.term_structural_key(term), int(index))
        if old is None or ordering < old[0]:
            term_topology_indices[key] = (ordering, int(index))
    multiplication_resources = _generic_coordinate_product_dag_resources(int(dimension))
    resource_topologies = {_ENGINE.generic_term_topology_key(resource): resource for resource in multiplication_resources}
    witnessed_structural_root_indices = []
    for resource in multiplication_resources:
        match = term_topology_indices.get(_ENGINE.generic_term_topology_key(resource))
        if match is None:
            continue
        index = int(match[1])
        term = terms[index]
        if term.op != 'mul' or _ENGINE.affine_form(term) is not None:
            continue
        witnessed_structural_root_indices.append(index)
    witnessed_structural_root_indices = tuple(dict.fromkeys((int(index) for index in witnessed_structural_root_indices)))
    coordinate_closure_provenance = []
    coordinate_closure_indices = []
    for parent_index in witnessed_structural_root_indices:
        parent = terms[int(parent_index)]
        for coordinate in range(int(dimension)):
            product = _generic_canonical_product(parent, _ENGINE.state(int(coordinate), 'rhs'))
            topology = _ENGINE.generic_term_topology_key(product)
            if topology not in resource_topologies:
                continue
            match = term_topology_indices.get(topology)
            if match is None:
                terms.append(product)
                index = int(len(terms) - 1)
                ordering = (float(_ENGINE.operator_complexity(product)), _ENGINE.term_structural_key(product), int(index))
                term_topology_indices[topology] = (ordering, int(index))
            else:
                index = int(match[1])
            if terms[int(index)].op != 'mul' or _ENGINE.affine_form(terms[int(index)]) is not None:
                continue
            coordinate_closure_indices.append(int(index))
            coordinate_closure_provenance.append({'parent': str(parent.name), 'coordinate': int(coordinate), 'root': str(terms[int(index)].name)})
    structural_root_indices = tuple(dict.fromkeys(list(witnessed_structural_root_indices) + [int(index) for index in coordinate_closure_indices]))
    structural_root_indices = tuple(dict.fromkeys((int(index) for index in structural_root_indices)))
    if not terms:
        diagnostic['skipped_reason'] = 'empty_witnessed_dag_library'
        return ([], diagnostic)
    try:
        (folds, noise_variance, used_lags) = _generic_boundary_zero_folds(terms, trajectories, float(dt), int(dimension))
    except Exception as exc:
        diagnostic['skipped_reason'] = 'generic_boundary_fold_failure'
        return ([], diagnostic)
    observed_states = np.concatenate(trajectories, axis=0)
    observed_variance = np.var(observed_states, axis=0)
    finite_variance = np.isfinite(observed_variance)
    total_observed_variance = float(np.sum(observed_variance[finite_variance]))
    total_noise_variance = float(np.sum(np.asarray(noise_variance, float)[finite_variance]))
    noise_energy_fraction = float(total_noise_variance / max(total_observed_variance, np.finfo(float).tiny))
    sampling_resolution_fraction = float(1.0 / max(2, int(observed_states.shape[0])))
    material_errors_in_variables = bool(np.isfinite(noise_energy_fraction) and noise_energy_fraction > sampling_resolution_fraction)
    latent_trajectories = []
    latent_folds = None
    if material_errors_in_variables:
        try:
            latent_trajectories = [_ENGINE._candidate_flow_deterministic_ssa_estimate(trajectory) for trajectory in trajectories]
            (latent_folds, _, _) = _generic_boundary_zero_folds(terms, latent_trajectories, float(dt), int(dimension))
        except Exception:
            latent_folds = None
    support_rows = []
    positive_support_rows = []
    for output in range(int(dimension)):
        null_score = _ENGINE._candidate_flow_compact_weak_support_score(folds, tuple(), int(output))
        if null_score is None:
            continue
        latent_null_score = None if latent_folds is None else _ENGINE._candidate_flow_compact_weak_support_score(latent_folds, tuple(), int(output))
        singleton_rows = []
        latent_singleton_rows = []
        for (index, term) in enumerate(terms):
            score = _ENGINE._candidate_flow_compact_weak_support_score(folds, (int(index),), int(output))
            if score is not None:
                singleton_rows.append((float(score['criterion']), float(_ENGINE.operator_complexity(term)), _ENGINE.term_structural_key(term), int(index), score))
            if latent_null_score is not None:
                latent_score = _ENGINE._candidate_flow_compact_weak_support_score(latent_folds, (int(index),), int(output))
                if latent_score is not None:
                    latent_singleton_rows.append((float(latent_score['criterion']), float(_ENGINE.operator_complexity(term)), _ENGINE.term_structural_key(term), int(index), latent_score))
        singleton_rows.sort(key=lambda row: row[:4])
        latent_singleton_rows.sort(key=lambda row: row[:4])
        evidence_width = max(1, int(marginal_cap) // 2)
        description_width = max(1, int(marginal_cap) - int(evidence_width))
        marginal_catalog = {int(row[3]): row for row in singleton_rows[:min(int(evidence_width), len(singleton_rows))]}
        for row in sorted(singleton_rows, key=lambda item: (float(item[1]), float(item[0]), item[2], int(item[3])))[:min(int(description_width), len(singleton_rows))]:
            marginal_catalog.setdefault(int(row[3]), row)
        marginal = sorted(marginal_catalog.values(), key=lambda row: (float(row[0]), float(row[1]), row[2], int(row[3])))
        marginal_indices = tuple((int(row[3]) for row in marginal))
        triple_indices = marginal_indices
        hypotheses = [(int(index),) for index in marginal_indices]
        hypotheses.extend(combinations(marginal_indices, 2))
        hypotheses.extend(combinations(triple_indices, 3))
        scored = []
        for support in hypotheses:
            support = tuple(sorted((int(value) for value in support)))
            score = _ENGINE._candidate_flow_compact_weak_support_score(folds, support, int(output))
            if score is None:
                continue
            paired_gain = np.log(null_score['cell_losses']) - np.log(score['cell_losses'])
            positive_fraction = float(np.mean(paired_gain > 0.0))
            median_gain = float(np.median(paired_gain))
            raw_supported = bool(float(score['criterion']) < float(null_score['criterion']) and positive_fraction >= 0.6 and (median_gain > 0.0))
            latent_score = None if latent_null_score is None else _ENGINE._candidate_flow_compact_weak_support_score(latent_folds, support, int(output))
            latent_positive_fraction = None
            latent_median_gain = None
            latent_supported = False
            if latent_score is not None:
                latent_paired_gain = np.log(latent_null_score['cell_losses']) - np.log(latent_score['cell_losses'])
                latent_positive_fraction = float(np.mean(latent_paired_gain > 0.0))
                latent_median_gain = float(np.median(latent_paired_gain))
                latent_supported = bool(float(latent_score['criterion']) < float(latent_null_score['criterion']) and latent_positive_fraction >= 0.6 and (latent_median_gain > 0.0))
            complexity = float(sum((_ENGINE.operator_complexity(terms[int(index)]) for index in support)))
            if not raw_supported:
                continue
            scored.append((float(score['criterion']), int(len(support)), complexity, support, score, positive_fraction, median_gain, {'raw_criterion': float(score['criterion']), 'raw_supported': bool(raw_supported), 'latent_criterion': None if latent_score is None else float(latent_score['criterion']), 'latent_supported': bool(latent_supported), 'latent_positive_cell_fraction': latent_positive_fraction, 'latent_median_log_gain': latent_median_gain}))
        scored.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
        positive_support_rows.append((int(output), tuple(scored)))
        front = []
        front_metrics = []
        for row in scored:
            metric = (float(row[0]), int(row[1]), float(row[2]))
            if any((previous[0] <= metric[0] and previous[1] <= metric[1] and (previous[2] <= metric[2]) and (previous[0] < metric[0] or previous[1] < metric[1] or previous[2] < metric[2]) for previous in front_metrics)):
                continue
            front.append(row)
            front_metrics.append(metric)
        support_rows.append((int(output), front))
    complete_positive_front = bool(len(support_rows) == int(dimension) and all((front for (_, front) in support_rows)))
    structural_root_set = {int(index) for index in structural_root_indices}
    front_root_outputs = {}
    for (output, front) in support_rows:
        for row in front:
            for index in row[3]:
                index = int(index)
                if index not in structural_root_set:
                    continue
                front_root_outputs.setdefault(index, set()).add(int(output))
    front_structural_root_indices = tuple(sorted(front_root_outputs))
    index_rows = []
    if complete_positive_front:
        maximum_rank = max((len(front) for (_, front) in support_rows))
        index_rows = [tuple((min(rank, len(front) - 1) for (_, front) in support_rows)) for rank in range(maximum_rank)]
        terminal = tuple((len(front) - 1 for (_, front) in support_rows))
        index_rows.append(terminal)
        for (output_position, (_, front)) in enumerate(support_rows):
            for rank in range(len(front)):
                row = list(terminal)
                row[int(output_position)] = int(rank)
                index_rows.append(tuple(row))
        index_rows = list(dict.fromkeys(index_rows))
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    block_steps = max(2, min(8, int(32 // internal_steps)))
    (fitting, scoring, _) = _ENGINE._operator_generic_flow_split(trajectories, int(block_steps))
    candidates_out = []
    boundary_fitting_states = np.concatenate(fitting, axis=0)
    boundary_fitting_scale = np.std(boundary_fitting_states, axis=0)
    boundary_fitting_scale = np.where(np.isfinite(boundary_fitting_scale) & (boundary_fitting_scale > 1e-12), boundary_fitting_scale, 1.0)
    vector_screen_trials = []
    for ranks in index_rows:
        mask = np.zeros((len(terms), int(dimension)), bool)
        for (position, (output, front)) in enumerate(support_rows):
            support = front[int(ranks[int(position)])][3]
            mask[np.asarray(support, int), int(output)] = True
        active_indices = np.flatnonzero(np.any(mask, axis=1))
        candidate_terms = [terms[int(index)] for index in active_indices]
        candidate_mask = mask[active_indices]
        coefficients = np.zeros((len(candidate_terms), int(dimension)), float)
        all_design = np.vstack([fold['design'] for fold in folds])[:, active_indices]
        all_targets = np.vstack([fold['targets'] for fold in folds])
        try:
            for output in range(int(dimension)):
                active = np.flatnonzero(candidate_mask[:, int(output)])
                if active.size:
                    coefficients[active, int(output)] = _ENGINE._candidate_flow_compact_weak_scaled_solve(all_design, all_targets[:, int(output)], tuple((int(value) for value in active)))
            vector_screen_trials.append({'terms': list(candidate_terms), 'coefficients': np.asarray(coefficients, float).copy(), 'mask': np.asarray(candidate_mask, bool).copy()})
        except Exception:
            continue
    vector_screen_payload = {'trials': vector_screen_trials, 'scoring': scoring, 'dt': float(dt), 'dimension': int(dimension), 'scale': boundary_fitting_scale, 'block_steps': int(block_steps)}
    vector_screen_points = int(sum((np.asarray(values).shape[0] for values in scoring)))
    vector_screen_parameters = max((int(np.count_nonzero(trial['mask'])) for trial in vector_screen_trials), default=0)
    vector_screen_work = int(vector_screen_points * int(block_steps) * (int(dimension) + max(1, vector_screen_parameters)))
    vector_screen_minimum = 2 if vector_screen_work >= _PROCESS_PARALLEL_MIN_WORK_UNITS else int(len(vector_screen_trials)) + 1
    vector_screen_candidates = []
    for (trial_index, heldout, error) in _deterministic_affine_parallel_map('boundary_vector_screen', range(len(vector_screen_trials)), vector_screen_payload, minimum_parallel_tasks=vector_screen_minimum):
        trial = vector_screen_trials[int(trial_index)]
        if heldout is not None:
            vector_screen_candidates.append({'terms': list(trial['terms']), 'C': np.asarray(trial['coefficients'], float).copy(), 'C_full': np.asarray(trial['coefficients'], float).copy(), 'tag': 'operator_generic_boundary_zero_joint_state_screen', 'koopman_constructed_subexpression_library': True, 'boundary_vector_mask': np.asarray(trial['mask'], bool).copy(), 'boundary_vector_state_mse': float(heldout['mse']), 'boundary_vector_state_bic': float(heldout['bic']), 'boundary_vector_parameter_count': int(np.count_nonzero(trial['mask'])), 'mdl_observation_count': int(heldout['observation_count'])})
    vector_screen_front = _ENGINE.pareto_front(vector_screen_candidates, [lambda row: float(row['boundary_vector_state_mse']), lambda row: float(row['boundary_vector_parameter_count']), lambda row: float(_ENGINE.candidate_structural_cost(row))], eps=[0.0, 0.0, 0.0])
    retained_vector_screens = _ENGINE.knee_select_multiple(vector_screen_front)
    vector_required_knee_count = int(min(2, len({_distinct_pareto_point_key(row) for row in vector_screen_front})))
    if len(retained_vector_screens) < vector_required_knee_count:
        raise ParetoKneeRequirementError('boundary vector state screen violated mandatory multi-knee contract')
    vector_fit_payload = {'screens': retained_vector_screens, 'fitting': fitting, 'scoring': scoring, 'dt': float(dt), 'dimension': int(dimension), 'block_steps': int(block_steps)}
    vector_fit_points = int(sum((np.asarray(values).shape[0] for values in list(fitting) + list(scoring))))
    vector_fit_parameters = max((int(np.count_nonzero(np.asarray(screen['boundary_vector_mask'], bool))) for screen in retained_vector_screens), default=0)
    vector_fit_work = int(vector_fit_points * int(block_steps) * (int(dimension) + max(1, vector_fit_parameters)))
    vector_fit_minimum = 2 if vector_fit_work >= _PROCESS_PARALLEL_MIN_WORK_UNITS else int(len(retained_vector_screens)) + 1
    for (_, fitted, error) in _deterministic_affine_parallel_map('boundary_vector_fit', range(len(retained_vector_screens)), vector_fit_payload, minimum_parallel_tasks=vector_fit_minimum):
        if fitted is not None:
            candidates_out.append(fitted)
    structural_state_rows = []
    constant_indices = [int(index) for (index, term) in enumerate(terms) if term.op == 'const']
    state_indices = {}
    for (index, term) in enumerate(terms):
        if term.op != 'x' or not term.children:
            continue
        state_indices[int(term.children[0])] = int(index)
    structural_screen_candidates = []
    fitting_states = np.concatenate(fitting, axis=0)
    fitting_scale = np.std(fitting_states, axis=0)
    fitting_scale = np.where(np.isfinite(fitting_scale) & (fitting_scale > 1e-12), fitting_scale, 1.0)
    structural_screen_trials = []
    for root_index in structural_root_indices:
        root = terms[int(root_index)]
        scaffold_indices = []
        if constant_indices:
            scaffold_indices.append(int(constant_indices[0]))
        scaffold_indices.extend((int(state_indices[coordinate]) for coordinate in sorted((int(value) for value in root.support)) if int(coordinate) in state_indices))
        scaffold_indices.append(int(root_index))
        scaffold_indices = tuple(dict.fromkeys(scaffold_indices))
        candidate_terms = [terms[int(index)] for index in scaffold_indices]
        candidate_mask = np.ones((len(candidate_terms), int(dimension)), bool)
        structural_screen_trials.append({'root_index': int(root_index), 'root_name': str(root.name), 'terms': list(candidate_terms), 'mask': np.asarray(candidate_mask, bool)})
    structural_screen_payload = {'trials': structural_screen_trials, 'fitting': fitting, 'scoring': scoring, 'dt': float(dt), 'dimension': int(dimension), 'block_steps': int(block_steps), 'scale': fitting_scale}
    structural_screen_points = int(sum((np.asarray(values).shape[0] for values in scoring)))
    structural_screen_parameters = max((int(np.count_nonzero(trial['mask'])) for trial in structural_screen_trials), default=0)
    structural_screen_work = int(structural_screen_points * int(block_steps) * (int(dimension) + max(1, structural_screen_parameters)))
    structural_screen_minimum = 2 if structural_screen_work >= _PROCESS_PARALLEL_MIN_WORK_UNITS else int(len(structural_screen_trials)) + 1
    for (trial_index, weak_coefficients, state_score, error) in _deterministic_affine_parallel_map('boundary_root_screen', range(len(structural_screen_trials)), structural_screen_payload, minimum_parallel_tasks=structural_screen_minimum):
        trial = structural_screen_trials[int(trial_index)]
        if state_score is not None:
            structural_screen_candidates.append({'terms': list(trial['terms']), 'C': np.asarray(weak_coefficients, float).copy(), 'C_full': np.asarray(weak_coefficients, float).copy(), 'tag': 'operator_generic_boundary_root_state_screen', 'koopman_constructed_subexpression_library': True, 'boundary_root_index': int(trial['root_index']), 'boundary_root_state_mse': float(state_score['mse']), 'boundary_root_state_bic': float(state_score['bic']), 'boundary_root_parameter_count': int(np.count_nonzero(trial['mask'])), 'mdl_observation_count': int(state_score['observation_count'])})
    structural_screen_front = _ENGINE.pareto_front(structural_screen_candidates, [lambda row: float(row['boundary_root_state_mse']), lambda row: float(row['boundary_root_parameter_count']), lambda row: float(_ENGINE.candidate_structural_cost(row))], eps=[0.0, 0.0, 0.0])
    retained_structural_screens = _ENGINE.knee_select_multiple(structural_screen_front)
    pareto_knee_structural_root_indices = tuple(dict.fromkeys((int(row['boundary_root_index']) for row in retained_structural_screens)))
    screened_structural_root_indices = tuple(dict.fromkeys(list(pareto_knee_structural_root_indices) + [int(index) for index in structural_root_indices]))
    structural_required_knee_count = int(min(2, len({_distinct_pareto_point_key(row) for row in structural_screen_front})))
    if len(retained_structural_screens) < structural_required_knee_count:
        raise ParetoKneeRequirementError('boundary root state screen violated mandatory multi-knee contract')

    def primary_structural_fit(active_indices, candidate_mask, tag):
        candidate_terms = [terms[int(index)] for index in active_indices]
        initial_coefficients = np.zeros((len(candidate_terms), int(dimension)), float)
        (coefficients, weak_initialization) = _ENGINE._candidate_weak_integral_coefficient_initialization(candidate_terms, initial_coefficients, candidate_mask, fitting, float(dt), int(dimension), maximum_lag=int(block_steps))
        train_fit = _ENGINE._latent_block_candidate_flow_fit(candidate_terms, coefficients, candidate_mask, fitting, float(dt), int(dimension), block_steps=int(block_steps), max_substep=0.02, max_nfev=60, stability_bounded=True)
        heldout = _ENGINE._latent_block_candidate_flow_score(candidate_terms, train_fit['coefficients'], candidate_mask, scoring, float(dt), int(dimension), train_fit['scale'], block_steps=int(block_steps), max_substep=0.02, max_nfev=60, stability_bounded=True)
        heldout['coefficient_initialization'] = 'boundary_weak_integral_then_variational_state_fit'
        heldout['weak_integral_initialization'] = dict(weak_initialization)
        source = {'tag': str(tag), 'koopman_constructed_subexpression_library': True}
        support_key = tuple(((_ENGINE.term_structural_key(term), tuple((int(value) for value in candidate_mask[index]))) for (index, term) in enumerate(candidate_terms)))
        support_row = {'source': source, 'terms': list(candidate_terms), 'coefficients': np.asarray(heldout['coefficients'], float).copy(), 'mask': np.asarray(candidate_mask, bool).copy(), 'parameter_count': int(np.count_nonzero(candidate_mask)), 'complexity': float(_ENGINE.candidate_structural_cost({'terms': list(candidate_terms), 'C': np.asarray(heldout['coefficients'], float)})), 'key': support_key}
        public_row = {'source': source, 'terms': list(candidate_terms), 'C': np.asarray(heldout['coefficients'], float).copy(), 'C_full': np.asarray(heldout['coefficients'], float).copy(), 'tag': str(tag), 'koopman_constructed_subexpression_library': True}
        public_tuple = (float(heldout['bic']), float(heldout['mse']), public_row)
        support_item = (float(heldout['bic']), float(heldout['mse']), support_row, heldout)
        return (public_tuple, support_item)
    for root_index in screened_structural_root_indices:
        root = terms[int(root_index)]
        scaffold_indices = []
        if constant_indices:
            scaffold_indices.append(int(constant_indices[0]))
        scaffold_indices.extend((int(state_indices[coordinate]) for coordinate in sorted((int(value) for value in root.support)) if int(coordinate) in state_indices))
        scaffold_indices.append(int(root_index))
        scaffold_indices = tuple(dict.fromkeys(scaffold_indices))
        root_local_index = int(scaffold_indices.index(int(root_index)))
        dense_mask = np.ones((len(scaffold_indices), int(dimension)), bool)
        try:
            (dense_public, dense_item) = primary_structural_fit(scaffold_indices, dense_mask, 'operator_generic_boundary_witnessed_product_scaffold')
            rotating = _ENGINE._candidate_flow_rotating_state_space_item(dense_item, trajectories, float(dt), int(dimension), int(block_steps), fold_count=5)
            active_t = np.asarray(rotating[3].get('rotating_state_space_active_fold_t', ()), float)
            active_sign = np.asarray(rotating[3].get('rotating_state_space_active_fold_sign_agreement', ()), float)
            active_positions = np.argwhere(dense_mask)
            pruned_mask = dense_mask.copy()
            if active_t.size == active_positions.shape[0] and active_sign.size == active_positions.shape[0]:
                for (active_index, (row_index, output)) in enumerate(active_positions):
                    if float(active_t[int(active_index)]) < 2.0 or float(active_sign[int(active_index)]) < 0.8:
                        pruned_mask[int(row_index), int(output)] = False
            root_retained = bool(np.any(pruned_mask[int(root_local_index), :]))
            if root_retained and (not np.array_equal(pruned_mask, dense_mask)):
                (pruned_public, _) = primary_structural_fit(scaffold_indices, pruned_mask, 'operator_generic_boundary_witnessed_product_crossfold_stable')
                candidates_out.append(pruned_public)
                structural_state_rows.append(pruned_public)
            else:
                candidates_out.append(dense_public)
                structural_state_rows.append(dense_public)
            stability_base = pruned_mask.copy() if root_retained else dense_mask.copy()
            position_metrics = {}
            if active_t.size == active_positions.shape[0] and active_sign.size == active_positions.shape[0]:
                for (active_index, (row_index, output)) in enumerate(active_positions):
                    position_metrics[int(row_index), int(output)] = (float(active_sign[int(active_index)]), float(active_t[int(active_index)]))
            deletable = [(position_metrics.get((int(row_index), int(output)), (0.0, 0.0)), int(row_index), int(output)) for (row_index, output) in np.argwhere(stability_base) if int(row_index) != int(root_local_index)]
            deletable.sort(key=lambda item: (float(item[0][0]), float(item[0][1]), int(item[1]), int(item[2])))
            backward_width = min(len(deletable), max(1, 2 // max(1, int(dimension))))
            for (_, delete_row, delete_output) in deletable[:backward_width]:
                nested_mask = stability_base.copy()
                nested_mask[int(delete_row), int(delete_output)] = False
                if np.any(nested_mask[int(root_local_index), :]):
                    (nested_public, _) = primary_structural_fit(scaffold_indices, nested_mask, 'operator_generic_boundary_witnessed_product_nested_backward')
                    candidates_out.append(nested_public)
                    structural_state_rows.append(nested_public)
        except Exception:
            continue
    coupled_structural_state_rows = []
    common_affine_indices = []
    if constant_indices:
        common_affine_indices.append(int(constant_indices[0]))
    common_affine_indices.extend((int(state_indices[coordinate]) for coordinate in sorted(state_indices)))
    positive_support_by_output = {int(output): tuple(rows) for (output, rows) in positive_support_rows}
    for (left_root, right_root) in combinations(front_structural_root_indices, 2):
        allowed_indices = tuple(dict.fromkeys(list(common_affine_indices) + [int(left_root), int(right_root)]))
        allowed_set = set((int(value) for value in allowed_indices))
        selected_output_knees = []
        for output in range(int(dimension)):
            scored_rows = positive_support_by_output.get(int(output), tuple())
            compatible = [row for row in scored_rows if set((int(value) for value in row[3])).issubset(allowed_set)]
            if not compatible:
                selected_output_knees = []
                break
            restricted_front = []
            restricted_metrics = []
            for row in sorted(compatible, key=lambda item: (float(item[0]), int(item[1]), float(item[2]), item[3])):
                metric = (float(row[0]), int(row[1]), float(row[2]))
                if any((previous[0] <= metric[0] and previous[1] <= metric[1] and (previous[2] <= metric[2]) and (previous[0] < metric[0] or previous[1] < metric[1] or previous[2] < metric[2]) for previous in restricted_metrics)):
                    continue
                restricted_front.append(row)
                restricted_metrics.append(metric)
            proposals = []
            if restricted_front:
                proposals.append(min(restricted_front, key=lambda row: (float(row[0]), int(row[1]), float(row[2]), row[3])))
                proposals.append(min(restricted_front, key=lambda row: (int(row[1]), float(row[2]), float(row[0]), row[3])))
                proposals.append(min(restricted_front, key=lambda row: (float(row[2]), int(row[1]), float(row[0]), row[3])))
            retained = []
            retained_supports = set()
            for row in proposals:
                support = tuple((int(value) for value in row[3]))
                if support in retained_supports:
                    continue
                retained_supports.add(support)
                retained.append(row)
            target_count = min(3, len(restricted_front))
            if len(retained) < target_count and restricted_front:
                metrics = np.asarray([(float(row[0]), float(row[1]), float(row[2])) for row in restricted_front], float)
                lower = np.min(metrics, axis=0)
                upper = np.max(metrics, axis=0)
                width = np.where(upper > lower, upper - lower, 1.0)
                normalized = (metrics - lower) / width
                retained_indices = {index for (index, row) in enumerate(restricted_front) if tuple((int(value) for value in row[3])) in retained_supports}
                while len(retained) < target_count:
                    remaining = [index for index in range(len(restricted_front)) if index not in retained_indices]
                    distances = []
                    for index in remaining:
                        separation = min((float(np.linalg.norm(normalized[index] - normalized[old])) for old in retained_indices)) if retained_indices else float('inf')
                        distances.append((-separation, float(np.sum(normalized[index] ** 2)), int(restricted_front[index][1]), float(restricted_front[index][2]), restricted_front[index][3], int(index)))
                    chosen_index = int(min(distances)[-1])
                    retained_indices.add(chosen_index)
                    retained.append(restricted_front[chosen_index])
            required_count = min(2, len(restricted_front))
            if len(retained) < required_count:
                raise ParetoKneeRequirementError('co-witnessed compatible Pareto front violated the mandatory multi-knee contract')
            selected_output_knees.append(tuple(retained))
        if len(selected_output_knees) != int(dimension):
            continue
        support_variants = list(cartesian_product(*selected_output_knees))
        feasible_variant_rows = []
        seen_variant_keys = set()
        for variant in support_variants:
            key = tuple((tuple((int(value) for value in row[3])) for row in variant))
            if key in seen_variant_keys:
                continue
            seen_variant_keys.add(key)
            variant_mask = np.zeros((len(terms), int(dimension)), bool)
            for (output_position, support_row) in enumerate(variant):
                variant_mask[np.asarray(support_row[3], int), int(output_position)] = True
            if not (np.any(variant_mask[int(left_root), :]) and np.any(variant_mask[int(right_root), :])):
                continue
            feasible_variant_rows.append((float(sum((float(row[0]) for row in variant))), int(sum((int(row[1]) for row in variant))), float(sum((float(row[2]) for row in variant))), key, variant, variant_mask))
        if not feasible_variant_rows:
            continue
        joint_front = []
        for candidate in sorted(feasible_variant_rows, key=lambda row: (float(row[0]), int(row[1]), float(row[2]), row[3])):
            metric = (float(candidate[0]), int(candidate[1]), float(candidate[2]))
            if any((float(other[0]) <= metric[0] and int(other[1]) <= metric[1] and (float(other[2]) <= metric[2]) and (float(other[0]) < metric[0] or int(other[1]) < metric[1] or float(other[2]) < metric[2]) for other in feasible_variant_rows)):
                continue
            joint_front.append(candidate)
        joint_proposals = [min(joint_front, key=lambda row: (float(row[0]), int(row[1]), float(row[2]), row[3])), min(joint_front, key=lambda row: (int(row[1]), float(row[2]), float(row[0]), row[3])), min(joint_front, key=lambda row: (float(row[2]), int(row[1]), float(row[0]), row[3]))]
        retained_joint_rows = []
        retained_joint_keys = set()
        for row in joint_proposals:
            if row[3] in retained_joint_keys:
                continue
            retained_joint_keys.add(row[3])
            retained_joint_rows.append(row)
        retained_variant_target = min(3, len(joint_front))
        if len(retained_joint_rows) < retained_variant_target:
            metrics = np.asarray([(float(row[0]), float(row[1]), float(row[2])) for row in joint_front], float)
            lower = np.min(metrics, axis=0)
            upper = np.max(metrics, axis=0)
            width = np.where(upper > lower, upper - lower, 1.0)
            normalized = (metrics - lower) / width
            retained_indices = {index for (index, row) in enumerate(joint_front) if row[3] in retained_joint_keys}
            while len(retained_joint_rows) < retained_variant_target:
                remaining = [index for index in range(len(joint_front)) if index not in retained_indices]
                distances = []
                for index in remaining:
                    separation = min((float(np.linalg.norm(normalized[index] - normalized[old])) for old in retained_indices)) if retained_indices else float('inf')
                    distances.append((-separation, float(np.sum(normalized[index] ** 2)), int(joint_front[index][1]), float(joint_front[index][2]), joint_front[index][3], int(index)))
                chosen_index = int(min(distances)[-1])
                retained_indices.add(chosen_index)
                retained_joint_keys.add(joint_front[chosen_index][3])
                retained_joint_rows.append(joint_front[chosen_index])
        required_joint_count = min(2, len(joint_front))
        if len(retained_joint_rows) < required_joint_count:
            raise ParetoKneeRequirementError('co-witnessed joint Pareto front violated the mandatory multi-knee contract')
        unique_variants = [(row[4], row[5]) for row in retained_joint_rows]
        for (variant, global_mask) in unique_variants:
            active_indices = np.flatnonzero(np.any(global_mask, axis=1))
            candidate_mask = global_mask[active_indices]
            try:
                (coupled_public, _) = primary_structural_fit(tuple((int(value) for value in active_indices)), candidate_mask, 'operator_generic_boundary_co_witnessed_multi_root_union')
                candidates_out.append(coupled_public)
                coupled_structural_state_rows.append(coupled_public)
            except Exception:
                continue
    enhanced_pair_state_rows = []

    def retain_multiple_local_knees(front, metric_getter, proposal_keys, contract_name):
        front = list(front)
        if not front:
            return []
        target = min(3, len(front))
        retained = []
        retained_ids = set()
        for key in proposal_keys:
            row = min(front, key=key)
            if id(row) in retained_ids:
                continue
            retained_ids.add(id(row))
            retained.append(row)
            if len(retained) >= target:
                break
        if len(retained) < target:
            metrics = np.asarray([tuple((float(value) for value in metric_getter(row))) for row in front], float)
            lower = np.min(metrics, axis=0)
            upper = np.max(metrics, axis=0)
            width = np.where(upper > lower, upper - lower, 1.0)
            normalized = (metrics - lower) / width
            retained_indices = {index for (index, row) in enumerate(front) if id(row) in retained_ids}
            while len(retained) < target:
                remaining = [index for index in range(len(front)) if index not in retained_indices]
                distances = []
                for index in remaining:
                    separation = min((float(np.linalg.norm(normalized[index] - normalized[old])) for old in retained_indices)) if retained_indices else float('inf')
                    distances.append((-separation, float(np.sum(normalized[index] ** 2)), int(index)))
                chosen = int(min(distances)[-1])
                retained_indices.add(chosen)
                retained_ids.add(id(front[chosen]))
                retained.append(front[chosen])
        required = min(2, len(front))
        if len(retained) < required:
            raise ParetoKneeRequirementError(str(contract_name) + ' violated the mandatory multi-knee contract')
        return retained
    complete_root_catalog_indices = tuple(dict.fromkeys(list(common_affine_indices) + [int(index) for index in witnessed_structural_root_indices]))
    complete_root_support_by_output = {}
    for output in range(int(dimension)):
        null_score = _ENGINE._candidate_flow_compact_weak_support_score(folds, tuple(), int(output))
        latent_null_score = None if latent_folds is None else _ENGINE._candidate_flow_compact_weak_support_score(latent_folds, tuple(), int(output))
        complete_positive_rows = []
        if null_score is not None:
            for width in range(1, min(3, len(complete_root_catalog_indices)) + 1):
                for support in combinations(complete_root_catalog_indices, width):
                    support = tuple(sorted((int(value) for value in support)))
                    score = _ENGINE._candidate_flow_compact_weak_support_score(folds, support, int(output))
                    if score is None:
                        continue
                    paired_gain = np.log(null_score['cell_losses']) - np.log(score['cell_losses'])
                    positive_fraction = float(np.mean(paired_gain > 0.0))
                    median_gain = float(np.median(paired_gain))
                    raw_supported = bool(float(score['criterion']) < float(null_score['criterion']) and positive_fraction >= 0.6 and (median_gain > 0.0))
                    latent_score = None if latent_null_score is None else _ENGINE._candidate_flow_compact_weak_support_score(latent_folds, support, int(output))
                    latent_positive_fraction = None
                    latent_median_gain = None
                    latent_supported = False
                    if latent_score is not None:
                        latent_paired_gain = np.log(latent_null_score['cell_losses']) - np.log(latent_score['cell_losses'])
                        latent_positive_fraction = float(np.mean(latent_paired_gain > 0.0))
                        latent_median_gain = float(np.median(latent_paired_gain))
                        latent_supported = bool(float(latent_score['criterion']) < float(latent_null_score['criterion']) and latent_positive_fraction >= 0.6 and (latent_median_gain > 0.0))
                    if not (raw_supported or latent_supported):
                        continue
                    complexity = float(sum((_ENGINE.operator_complexity(terms[int(index)]) for index in support)))
                    complete_positive_rows.append((float(score['criterion']), int(len(support)), complexity, support, score, positive_fraction, median_gain, {'raw_criterion': float(score['criterion']), 'raw_supported': bool(raw_supported), 'latent_criterion': None if latent_score is None else float(latent_score['criterion']), 'latent_supported': bool(latent_supported)}))
        complete_positive_rows.sort(key=lambda row: (float(row[0]), int(row[1]), float(row[2]), row[3]))
        complete_root_support_by_output[int(output)] = tuple(complete_positive_rows)
    complete_raw_root_support_by_output = {int(output): tuple((row for row in rows if bool(row[7].get('raw_supported', False)))) for (output, rows) in complete_root_support_by_output.items()}
    single_root_owner_state_rows = []
    common_affine_set = set((int(value) for value in common_affine_indices))

    def local_complete_support_front(rows):
        rows = list(rows)
        front = []
        for row in rows:
            if any((other is not row and float(other[0]) <= float(row[0]) and (int(other[1]) <= int(row[1])) and (float(other[2]) <= float(row[2])) and (float(other[0]) < float(row[0]) or int(other[1]) < int(row[1]) or float(other[2]) < float(row[2])) for other in rows)):
                continue
            front.append(row)
        return sorted(front, key=lambda row: (float(row[0]), int(row[1]), float(row[2]), row[3]))
    for root_index in structural_root_indices:
        root_index = int(root_index)
        allowed_owner_set = set(common_affine_set)
        allowed_owner_set.add(root_index)
        for owner_output in range(int(dimension)):
            options_by_output = []
            feasible = True
            for output in range(int(dimension)):
                rows = list(complete_root_support_by_output.get(int(output), tuple()))
                if int(output) == int(owner_output):
                    compatible = [row for row in rows if root_index in set((int(value) for value in row[3])) and set((int(value) for value in row[3])).issubset(allowed_owner_set)]
                else:
                    compatible = [row for row in rows if set((int(value) for value in row[3])).issubset(common_affine_set)]
                local_front = local_complete_support_front(compatible)
                retained = retain_multiple_local_knees(local_front, lambda row: (float(row[0]), float(row[1]), float(row[2])), (lambda row: (float(row[0]), int(row[1]), float(row[2]), row[3]), lambda row: (int(row[1]), float(row[2]), float(row[0]), row[3]), lambda row: (float(row[2]), int(row[1]), float(row[0]), row[3])), 'single-root owner output support Pareto front')
                if not retained:
                    feasible = False
                    break
                options_by_output.append(tuple(retained))
            if not feasible or len(options_by_output) != int(dimension):
                continue
            joint_rows = []
            for variant in cartesian_product(*options_by_output):
                supports = tuple((tuple((int(value) for value in row[3])) for row in variant))
                joint_rows.append({'variant': variant, 'supports': supports, 'criterion': float(sum((float(row[0]) for row in variant))), 'parameters': int(sum((int(row[1]) for row in variant))), 'complexity': float(sum((float(row[2]) for row in variant)))})
            joint_front = []
            for row in joint_rows:
                if any((other is not row and float(other['criterion']) <= float(row['criterion']) and (int(other['parameters']) <= int(row['parameters'])) and (float(other['complexity']) <= float(row['complexity'])) and (float(other['criterion']) < float(row['criterion']) or int(other['parameters']) < int(row['parameters']) or float(other['complexity']) < float(row['complexity'])) for other in joint_rows)):
                    continue
                joint_front.append(row)
            retained_joint = retain_multiple_local_knees(joint_front, lambda row: (float(row['criterion']), float(row['parameters']), float(row['complexity'])), (lambda row: (float(row['criterion']), int(row['parameters']), float(row['complexity']), row['supports']), lambda row: (int(row['parameters']), float(row['complexity']), float(row['criterion']), row['supports']), lambda row: (float(row['complexity']), int(row['parameters']), float(row['criterion']), row['supports'])), 'single-root owner joint support Pareto front')
            for joint_row in retained_joint:
                global_mask = np.zeros((len(terms), int(dimension)), bool)
                for (output, support) in enumerate(joint_row['supports']):
                    global_mask[np.asarray(support, int), int(output)] = True
                active_indices = tuple((int(value) for value in np.flatnonzero(np.any(global_mask, axis=1))))
                candidate_mask = global_mask[np.asarray(active_indices, int)]
                try:
                    (public, _) = primary_structural_fit(active_indices, candidate_mask, 'operator_generic_boundary_single_witnessed_root_output_owner_union')
                    candidates_out.append(public)
                    single_root_owner_state_rows.append(public)
                except Exception:
                    continue
    direct_root_output_evidence = {}
    for root_index in structural_root_indices:
        output_values = []
        for output in range(int(dimension)):
            compatible = [row for row in complete_raw_root_support_by_output.get(int(output), tuple()) if int(root_index) in set((int(value) for value in row[3]))]
            output_values.append(min((float(row[0]) for row in compatible)) if compatible else float('inf'))
        direct_root_output_evidence[int(root_index)] = tuple(output_values)
    root_pair_rows = []
    if int(dimension) >= 2:
        for (left_root, right_root) in combinations(structural_root_indices, 2):
            assignments = []
            for left_output in range(int(dimension)):
                for right_output in range(int(dimension)):
                    if int(left_output) == int(right_output):
                        continue
                    left_value = direct_root_output_evidence[int(left_root)][int(left_output)]
                    right_value = direct_root_output_evidence[int(right_root)][int(right_output)]
                    if not (np.isfinite(left_value) and np.isfinite(right_value)):
                        continue
                    assignments.append((float(left_value + right_value), int(left_output), int(right_output)))
            if not assignments:
                continue
            best_assignment = min(assignments)
            coordinate_union = set((int(value) for value in terms[int(left_root)].support))
            coordinate_union.update((int(value) for value in terms[int(right_root)].support))
            root_pair_rows.append({'left_root': int(left_root), 'right_root': int(right_root), 'evidence': float(best_assignment[0]), 'left_output': int(best_assignment[1]), 'right_output': int(best_assignment[2]), 'complexity': float(_ENGINE.operator_complexity(terms[int(left_root)]) + _ENGINE.operator_complexity(terms[int(right_root)])), 'coordinate_union': int(len(coordinate_union))})
    root_pair_front = []
    for row in root_pair_rows:
        if any((other is not row and float(other['evidence']) <= float(row['evidence']) and (float(other['complexity']) <= float(row['complexity'])) and (int(other['coordinate_union']) >= int(row['coordinate_union'])) and (float(other['evidence']) < float(row['evidence']) or float(other['complexity']) < float(row['complexity']) or int(other['coordinate_union']) > int(row['coordinate_union'])) for other in root_pair_rows)):
            continue
        root_pair_front.append(row)
    retained_root_pairs = retain_multiple_local_knees(root_pair_front, lambda row: (float(row['evidence']), float(row['complexity']), -float(row['coordinate_union'])), (lambda row: (float(row['evidence']), float(row['complexity']), -int(row['coordinate_union']), int(row['left_root']), int(row['right_root'])), lambda row: (float(row['complexity']), float(row['evidence']), -int(row['coordinate_union']), int(row['left_root']), int(row['right_root'])), lambda row: (-int(row['coordinate_union']), float(row['evidence']), float(row['complexity']), int(row['left_root']), int(row['right_root']))), 'cross-output witnessed-root Pareto front')
    all_weak_design = np.vstack([fold['design'] for fold in folds])
    all_weak_targets = np.vstack([fold['targets'] for fold in folds])
    scout_state_scale = np.std(np.concatenate(trajectories, axis=0), axis=0)
    scout_state_scale = np.where(np.isfinite(scout_state_scale) & (scout_state_scale > 1e-12), scout_state_scale, 1.0)

    def fixed_weak_small_substep_flow(mask, horizons):
        mask = np.asarray(mask, bool)
        active_indices = np.flatnonzero(np.any(mask, axis=1))
        candidate_terms = [terms[int(index)] for index in active_indices]
        local_mask = mask[active_indices]
        coefficients = np.zeros((len(candidate_terms), int(dimension)), float)
        for output in range(int(dimension)):
            global_support = tuple((int(value) for value in np.flatnonzero(mask[:, int(output)])))
            if not global_support:
                continue
            solved = _ENGINE._candidate_flow_compact_weak_scaled_solve(all_weak_design, all_weak_targets[:, int(output)], global_support)
            local_positions = {int(global_index): int(local_index) for (local_index, global_index) in enumerate(active_indices)}
            for (value, global_index) in zip(solved, global_support):
                coefficients[local_positions[int(global_index)], int(output)] = float(value)
        horizon_mse = []
        for horizon in horizons:
            residual_rows = []
            for trajectory in trajectories:
                values = np.asarray(trajectory, float)
                starts = np.arange(0, max(0, values.shape[0] - int(horizon)), int(horizon) + 1, dtype=int)
                if starts.size == 0:
                    continue
                predicted = np.asarray(values[starts], float).copy()
                for step in range(1, int(horizon) + 1):
                    predicted = _ENGINE._candidate_flow_map(candidate_terms, coefficients, predicted, float(dt), max_substep=0.02)
                    residual_rows.append(((predicted - values[starts + int(step)]) / scout_state_scale).reshape(-1))
            if not residual_rows:
                raise ValueError('no complete fixed-flow scout blocks')
            residual = np.concatenate(residual_rows)
            mse = float(np.mean(residual * residual))
            if not np.isfinite(mse):
                raise FloatingPointError('non-finite fixed-flow scout MSE')
            horizon_mse.append(float(mse))
        return tuple(horizon_mse)
    for pair_row in retained_root_pairs:
        left_root = int(pair_row['left_root'])
        right_root = int(pair_row['right_root'])
        left_output = int(pair_row['left_output'])
        right_output = int(pair_row['right_output'])
        allowed_indices = tuple(dict.fromkeys(list(common_affine_indices) + [left_root, right_root]))
        allowed_set = set((int(value) for value in allowed_indices))

        def root_owner_knees(root_index, partner_index, output):
            compatible = [row for row in complete_raw_root_support_by_output.get(int(output), tuple()) if int(root_index) in set((int(value) for value in row[3])) and int(partner_index) not in set((int(value) for value in row[3])) and set((int(value) for value in row[3])).issubset(allowed_set)]
            enriched = []
            for row in compatible:
                coordinate_union = set()
                for index in row[3]:
                    coordinate_union.update((int(value) for value in terms[int(index)].support))
                enriched.append({'row': row, 'criterion': float(row[0]), 'parameters': int(row[1]), 'complexity': float(row[2]), 'coordinate_union': int(len(coordinate_union))})
            front = []
            for item in enriched:
                if any((other is not item and float(other['criterion']) <= float(item['criterion']) and (int(other['parameters']) <= int(item['parameters'])) and (float(other['complexity']) <= float(item['complexity'])) and (int(other['coordinate_union']) >= int(item['coordinate_union'])) and (float(other['criterion']) < float(item['criterion']) or int(other['parameters']) < int(item['parameters']) or float(other['complexity']) < float(item['complexity']) or (int(other['coordinate_union']) > int(item['coordinate_union']))) for other in enriched)):
                    continue
                front.append(item)
            retained = retain_multiple_local_knees(front, lambda item: (float(item['criterion']), float(item['parameters']), float(item['complexity']), -float(item['coordinate_union'])), (lambda item: (float(item['criterion']), int(item['parameters']), float(item['complexity']), -int(item['coordinate_union']), item['row'][3]), lambda item: (int(item['parameters']), float(item['complexity']), float(item['criterion']), -int(item['coordinate_union']), item['row'][3]), lambda item: (-int(item['coordinate_union']), float(item['criterion']), int(item['parameters']), float(item['complexity']), item['row'][3])), 'root-owner support Pareto front')
            return (front, retained)
        (left_owner_front, left_owner_rows) = root_owner_knees(left_root, right_root, left_output)
        (right_owner_front, right_owner_rows) = root_owner_knees(right_root, left_root, right_output)
        if not left_owner_rows or not right_owner_rows:
            continue
        affine_options_by_output = {}
        for output in range(int(dimension)):
            options = []
            for width in range(1, min(3, len(common_affine_indices)) + 1):
                for support in combinations(common_affine_indices, width):
                    support = tuple(sorted((int(value) for value in support)))
                    score = _ENGINE._candidate_flow_compact_weak_support_score(folds, support, int(output))
                    if score is None:
                        continue
                    options.append({'support': support, 'criterion': float(score['criterion']), 'parameters': int(len(support)), 'complexity': float(sum((_ENGINE.operator_complexity(terms[int(index)]) for index in support)))})
            options.sort(key=lambda item: (float(item['criterion']), int(item['parameters']), float(item['complexity']), item['support']))
            affine_options_by_output[int(output)] = tuple(options)
        unassigned_outputs = tuple((output for output in range(int(dimension)) if output not in (left_output, right_output)))
        if any((not affine_options_by_output[output] for output in unassigned_outputs)):
            continue
        variant_masks = []
        seen_variant_masks = set()

        def emit_support_variant(supports):
            key = tuple((tuple((int(value) for value in support)) for support in supports))
            if key in seen_variant_masks:
                return
            seen_variant_masks.add(key)
            global_mask = np.zeros((len(terms), int(dimension)), bool)
            for (output, support) in enumerate(supports):
                if support:
                    global_mask[np.asarray(support, int), int(output)] = True
            if not (np.any(global_mask[left_root, :]) and np.any(global_mask[right_root, :])):
                return
            variant_masks.append((key, global_mask))
        for (left_item, right_item) in cartesian_product(left_owner_rows, right_owner_rows):
            base_supports = [tuple() for _ in range(int(dimension))]
            base_supports[left_output] = tuple((int(value) for value in left_item['row'][3]))
            base_supports[right_output] = tuple((int(value) for value in right_item['row'][3]))
            for output in unassigned_outputs:
                base_supports[int(output)] = tuple(affine_options_by_output[int(output)][0]['support'])
            emit_support_variant(base_supports)
            for output in unassigned_outputs:
                for affine_item in affine_options_by_output[int(output)]:
                    variant = list(base_supports)
                    variant[int(output)] = tuple(affine_item['support'])
                    emit_support_variant(variant)
        scout_horizons = [int(block_steps)]
        twice_block = int(2 * block_steps)
        if any((np.asarray(trajectory).shape[0] > twice_block for trajectory in trajectories)):
            scout_horizons.append(twice_block)
        if len(scout_horizons) == 1:
            scout_horizons.append(int(block_steps))
        scout_rows = []
        for (key, global_mask) in variant_masks:
            try:
                horizon_mse = fixed_weak_small_substep_flow(global_mask, tuple(scout_horizons))
                output_parameters = tuple((int(value) for value in np.sum(global_mask, axis=0)))
                root_coverage = int(sum((bool(global_mask[left_root, output] or global_mask[right_root, output]) for output in range(int(dimension)))))
                public_complexity = float(sum((_ENGINE.operator_complexity(terms[int(index)]) * int(np.count_nonzero(global_mask[int(index), :])) for index in np.flatnonzero(np.any(global_mask, axis=1)))))
                scout_rows.append({'key': key, 'mask': global_mask, 'mse': tuple((float(value) for value in horizon_mse)), 'output_parameters': output_parameters, 'complexity': public_complexity, 'root_output_coverage': root_coverage})
            except Exception:
                continue
        scout_front = []
        for row in scout_rows:
            if any((other is not row and float(other['mse'][0]) <= float(row['mse'][0]) and (float(other['mse'][1]) <= float(row['mse'][1])) and all((int(left) <= int(right) for (left, right) in zip(other['output_parameters'], row['output_parameters']))) and (float(other['complexity']) <= float(row['complexity'])) and (int(other['root_output_coverage']) >= int(row['root_output_coverage'])) and (float(other['mse'][0]) < float(row['mse'][0]) or float(other['mse'][1]) < float(row['mse'][1]) or any((int(left) < int(right) for (left, right) in zip(other['output_parameters'], row['output_parameters']))) or (float(other['complexity']) < float(row['complexity'])) or (int(other['root_output_coverage']) > int(row['root_output_coverage']))) for other in scout_rows)):
                continue
            scout_front.append(row)
        refit_rows = []
        for scout_row in scout_front:
            global_mask = np.asarray(scout_row['mask'], bool)
            active_indices = tuple((int(value) for value in np.flatnonzero(np.any(global_mask, axis=1))))
            candidate_mask = global_mask[np.asarray(active_indices, int)]
            try:
                (public, _) = primary_structural_fit(active_indices, candidate_mask, 'operator_generic_boundary_cross_output_root_pair_affine_exchange')
                refit_rows.append({**scout_row, 'public': public, 'bic': float(public[0]), 'refit_mse': float(public[1])})
            except Exception:
                continue
        refit_front = []
        for row in refit_rows:
            if any((other is not row and float(other['bic']) <= float(row['bic']) and (float(other['refit_mse']) <= float(row['refit_mse'])) and all((int(left) <= int(right) for (left, right) in zip(other['output_parameters'], row['output_parameters']))) and (float(other['complexity']) <= float(row['complexity'])) and (int(other['root_output_coverage']) >= int(row['root_output_coverage'])) and (float(other['bic']) < float(row['bic']) or float(other['refit_mse']) < float(row['refit_mse']) or any((int(left) < int(right) for (left, right) in zip(other['output_parameters'], row['output_parameters']))) or (float(other['complexity']) < float(row['complexity'])) or (int(other['root_output_coverage']) > int(row['root_output_coverage']))) for other in refit_rows)):
                continue
            refit_front.append(row)
        relative_likelihood_delta = float(-2.0 * math.log(_ENGINE.MIN_PREDICTIVE_AIC_RELATIVE_LIKELIHOOD))
        retained_refit_rows = list(refit_front)
        retained_refit_ids = {id(row) for row in retained_refit_rows}
        for anchor in refit_front:
            for row in refit_rows:
                if id(row) in retained_refit_ids:
                    continue
                same_topology_budget = bool(tuple(row['output_parameters']) == tuple(anchor['output_parameters']) and int(row['root_output_coverage']) == int(anchor['root_output_coverage']) and np.isclose(float(row['complexity']), float(anchor['complexity']), rtol=0.0, atol=1e-12))
                if same_topology_budget and float(row['bic']) <= float(anchor['bic']) + relative_likelihood_delta:
                    retained_refit_ids.add(id(row))
                    retained_refit_rows.append(row)
        required_refit_knees = min(2, len(refit_front))
        if len(retained_refit_rows) < required_refit_knees:
            raise ParetoKneeRequirementError('nonlinear affine-exchange Pareto front violated the mandatory multi-knee contract')
        for row in retained_refit_rows:
            public = row['public']
            candidates_out.append(public)
            enhanced_pair_state_rows.append(public)
    candidates_out.sort(key=lambda row: (row[0], row[1], _ENGINE.candidate_structural_cost(row[2])))
    short_front = []
    short_metrics = []
    for row in candidates_out:
        metric = (float(row[0]), int(np.count_nonzero(np.abs(np.asarray(row[2]['C'], float)) >= float(_ENGINE.COEF_TOL))), float(_ENGINE.candidate_structural_cost(row[2])))
        if any((previous[0] <= metric[0] and previous[1] <= metric[1] and (previous[2] <= metric[2]) and (previous[0] < metric[0] or previous[1] < metric[1] or previous[2] < metric[2]) for previous in short_metrics)):
            continue
        short_front.append(row)
        short_metrics.append(metric)
    short_front.extend(structural_state_rows)
    short_front.extend(single_root_owner_state_rows)
    short_front.extend(coupled_structural_state_rows)
    short_front.extend(enhanced_pair_state_rows)
    unique_short_front = []
    seen_public_keys = set()
    for row in short_front:
        try:
            public_key = _ENGINE._public_flow_structure(row[2], reference, int(dimension))[3]
        except Exception:
            public_key = repr(row[2].get('equations', row[2]))
        if public_key in seen_public_keys:
            continue
        seen_public_keys.add(public_key)
        unique_short_front.append(row)
    short_front = unique_short_front
    multihorizon_diagnostic = {'triggered': False, 'accepted': False}
    accepted_candidate = None
    scipy_least_squares = _ENGINE.least_squares

    def dimension_safe_least_squares(*args, **kwargs):
        try:
            return scipy_least_squares(*args, **kwargs)
        except IndexError:
            if kwargs.get('method') != 'trf':
                raise
            retry = dict(kwargs)
            retry['method'] = 'dogbox'
            return scipy_least_squares(*args, **retry)
    _ENGINE.least_squares = dimension_safe_least_squares
    try:
        maximum_validation_lag = int(max(used_lags or (4 * block_steps,)))

        def available_blocks(candidate_steps):
            count = 0
            for trajectory in trajectories:
                values = np.asarray(trajectory, float)
                count += int(len(np.arange(0, max(0, values.shape[0] - int(candidate_steps)), int(candidate_steps) + 1, dtype=int)))
            return int(count)
        base_horizon_block_count = int(available_blocks(int(block_steps)))
        minimum_validation_blocks = int(min(5, max(0, base_horizon_block_count)))
        horizon_options = [int(candidate_steps) for candidate_steps in range(int(block_steps), int(maximum_validation_lag) + 1, int(block_steps)) if minimum_validation_blocks >= 3 and available_blocks(int(candidate_steps)) >= int(minimum_validation_blocks)]
        if len(horizon_options) >= 2 and short_front:
            long_horizon = int(max(horizon_options))
            medium_horizon = int(max(int(block_steps), long_horizon - int(block_steps)))
            incumbent_item = _ENGINE._public_item(_ENGINE, incumbent, reference, int(dimension))
            incumbent_mask = np.asarray(incumbent_item[2]['mask'], bool)
            if not np.any(incumbent_mask):
                incumbent_row = dict(incumbent_item[2])
                incumbent_source = dict(incumbent_row['source'])
                incumbent_source['koopman_constructed_subexpression_library'] = True
                incumbent_row['source'] = incumbent_source
                incumbent_row['terms'] = []
                incumbent_row['coefficients'] = np.zeros((0, int(dimension)), float)
                incumbent_row['mask'] = np.zeros((0, int(dimension)), bool)
                incumbent_row['parameter_count'] = 0
                incumbent_fit = dict(incumbent_item[3])
                incumbent_fit['coefficients'] = np.zeros((0, int(dimension)), float)
                incumbent_item = (incumbent_item[0], incumbent_item[1], incumbent_row, incumbent_fit)
            medium_reference = _ENGINE._candidate_flow_rotating_weak_state_space_item(incumbent_item, trajectories, float(dt), int(dimension), int(medium_horizon), fold_count=5)
            long_reference = _ENGINE._candidate_flow_rotating_weak_state_space_item(incumbent_item, trajectories, float(dt), int(dimension), int(long_horizon), fold_count=5)

            def paired_fold_predictive_evidence(candidate_item, reference_item):
                candidate_fold_mse = np.asarray(candidate_item[3].get('rotating_state_space_fold_mse', ()), float)
                reference_fold_mse = np.asarray(reference_item[3].get('rotating_state_space_fold_mse', ()), float)
                if candidate_fold_mse.size < 2 or candidate_fold_mse.shape != reference_fold_mse.shape or (not np.all(np.isfinite(candidate_fold_mse))) or (not np.all(np.isfinite(reference_fold_mse))):
                    return (False, None, None, tuple())
                gains = np.log(np.maximum(reference_fold_mse, np.finfo(float).tiny)) - np.log(np.maximum(candidate_fold_mse, np.finfo(float).tiny))
                positive_fraction = float(np.mean(gains > 0.0))
                median_gain = float(np.median(gains))
                supported = bool(positive_fraction >= 0.8 and median_gain > 0.0)
                return (supported, positive_fraction, median_gain, tuple((float(value) for value in gains)))
            comparison_rows = []
            for (_, _, candidate_row) in short_front:
                try:
                    item = _ENGINE._public_item(_ENGINE, candidate_row, reference, int(dimension))
                    medium_item = _ENGINE._candidate_flow_rotating_weak_state_space_item(item, trajectories, float(dt), int(dimension), int(medium_horizon), fold_count=5)
                    medium_predictive = bool(float(medium_item[1]) < float(medium_reference[1]))
                    medium_bic_evidence = bool(float(medium_item[0]) < float(medium_reference[0]) - 2.0)
                    (medium_paired_predictive_evidence, medium_positive_fold_fraction, medium_median_fold_log_gain, medium_fold_log_gains) = paired_fold_predictive_evidence(medium_item, medium_reference)
                    medium_minimum_t = medium_item[3].get('rotating_state_space_minimum_active_fold_t')
                    medium_minimum_sign = medium_item[3].get('rotating_state_space_minimum_active_fold_sign_agreement')
                    medium_coefficient_stable = bool(medium_minimum_t is not None and medium_minimum_sign is not None and (float(medium_minimum_t) >= 2.0) and (float(medium_minimum_sign) >= 0.8))
                    output_parameter_counts = tuple((int(value) for value in np.sum(np.asarray(medium_item[2]['mask'], bool), axis=0)))
                    medium_long_gate = bool(medium_predictive and (medium_bic_evidence or medium_paired_predictive_evidence) and medium_coefficient_stable)
                    comparison = {'candidate': candidate_row, 'parameter_count': int(medium_item[2]['parameter_count']), 'public_complexity': float(medium_item[2]['complexity']), 'medium_bic': float(medium_item[0]), 'medium_reference_bic': float(medium_reference[0]), 'medium_mse': float(medium_item[1]), 'medium_reference_mse': float(medium_reference[1]), 'medium_predictive_improvement': bool(medium_predictive), 'medium_positive_bic_evidence': bool(medium_bic_evidence), 'medium_paired_fold_predictive_evidence': bool(medium_paired_predictive_evidence), 'medium_positive_fold_fraction': medium_positive_fold_fraction, 'medium_median_fold_log_gain': medium_median_fold_log_gain, 'medium_fold_log_gains': medium_fold_log_gains, 'medium_minimum_active_fold_t': None if medium_minimum_t is None else float(medium_minimum_t), 'medium_minimum_active_fold_sign_agreement': None if medium_minimum_sign is None else float(medium_minimum_sign), 'medium_coefficient_stable': bool(medium_coefficient_stable), 'medium_long_gate': bool(medium_long_gate), 'output_parameter_counts': output_parameter_counts, 'long_evaluated': False, 'qualified': False}
                    if not medium_long_gate:
                        comparison['long_not_evaluated_reason'] = 'medium_prediction_paired_fold_or_bic_evidence_or_crossfold_coefficient_stability_failed'
                    comparison_rows.append(comparison)
                except Exception:
                    continue
            medium_long_gate_rows = [row for row in comparison_rows if bool(row.get('medium_long_gate', False))]
            medium_long_pareto = []
            for row in medium_long_gate_rows:
                row_coverage = int(sum((int(value) > 0 for value in row['output_parameter_counts'])))
                dominated = any((other is not row and float(other['medium_mse']) <= float(row['medium_mse']) and (float(other['medium_bic']) <= float(row['medium_bic'])) and all((int(left) <= int(right) for (left, right) in zip(other['output_parameter_counts'], row['output_parameter_counts']))) and (float(other['public_complexity']) <= float(row['public_complexity'])) and (int(sum((int(value) > 0 for value in other['output_parameter_counts']))) >= row_coverage) and (float(other['medium_mse']) < float(row['medium_mse']) or float(other['medium_bic']) < float(row['medium_bic']) or any((int(left) < int(right) for (left, right) in zip(other['output_parameter_counts'], row['output_parameter_counts']))) or (float(other['public_complexity']) < float(row['public_complexity'])) or (int(sum((int(value) > 0 for value in other['output_parameter_counts']))) > row_coverage)) for other in medium_long_gate_rows))
                if not dominated:
                    medium_long_pareto.append(row)
                else:
                    row['long_not_evaluated_reason'] = 'dominated_on_common_rotating_medium_mse_bic_outputwise_dimension_description_and_coverage'
            medium_long_required_knee_count = int(min(2, len(medium_long_pareto)))
            if len(medium_long_pareto) < medium_long_required_knee_count:
                raise ParetoKneeRequirementError('rotating medium-flow Pareto front violated the mandatory multi-knee contract')
            latent_weak_supported_rows = []
            if latent_folds is not None:
                for comparison in comparison_rows:
                    try:
                        candidate_item = _ENGINE._public_item(_ENGINE, comparison['candidate'], reference, int(dimension))
                        candidate_terms = list(candidate_item[2]['terms'])
                        candidate_mask = np.asarray(candidate_item[2]['mask'], bool)
                        global_indices = []
                        for candidate_term in candidate_terms:
                            topology = _ENGINE.generic_term_topology_key(candidate_term)
                            match = term_topology_indices.get(topology)
                            if match is None:
                                canonical = _ENGINE._operator_generic_observed_domain_minimum_description_root(candidate_term, observed_cloud)
                                match = term_topology_indices.get(_ENGINE.generic_term_topology_key(canonical))
                            if match is None:
                                raise KeyError('candidate term absent from witnessed latent weak catalog')
                            global_indices.append(int(match[1]))
                        output_criteria = []
                        output_positive_fractions = []
                        output_median_gains = []
                        active_output_supported = []
                        for output in range(int(dimension)):
                            active_local = np.flatnonzero(candidate_mask[:, int(output)])
                            if active_local.size == 0:
                                output_criteria.append(0.0)
                                output_positive_fractions.append(None)
                                output_median_gains.append(None)
                                continue
                            support = tuple(sorted((int(global_indices[int(index)]) for index in active_local)))
                            score = _ENGINE._candidate_flow_compact_weak_support_score(latent_folds, support, int(output))
                            null_score = _ENGINE._candidate_flow_compact_weak_support_score(latent_folds, tuple(), int(output))
                            if score is None or null_score is None:
                                raise ValueError('unscoreable latent weak vector support')
                            gains = np.log(null_score['cell_losses']) - np.log(score['cell_losses'])
                            positive_fraction = float(np.mean(gains > 0.0))
                            median_gain = float(np.median(gains))
                            criterion_delta = float(score['criterion'] - null_score['criterion'])
                            output_criteria.append(criterion_delta)
                            output_positive_fractions.append(positive_fraction)
                            output_median_gains.append(median_gain)
                            active_output_supported.append(bool(criterion_delta < 0.0 and positive_fraction >= 0.6 and (median_gain > 0.0)))
                        coverage = int(sum((int(value) > 0 for value in comparison['output_parameter_counts'])))
                        comparison.update({'latent_weak_valid': True, 'latent_weak_criterion_delta': float(sum(output_criteria)), 'latent_weak_output_criterion_delta': tuple((float(value) for value in output_criteria)), 'latent_weak_output_positive_fraction': tuple(output_positive_fractions), 'latent_weak_output_median_log_gain': tuple(output_median_gains), 'latent_weak_nonzero_output_coverage': int(coverage), 'latent_weak_supported': bool(coverage > 0 and active_output_supported and all(active_output_supported))})
                        if comparison['latent_weak_supported']:
                            latent_weak_supported_rows.append(comparison)
                    except Exception as exc:
                        comparison['latent_weak_valid'] = False
            latent_weak_pareto = []
            for row in latent_weak_supported_rows:
                row_coverage = int(row['latent_weak_nonzero_output_coverage'])
                dominated = any((other is not row and float(other['latent_weak_criterion_delta']) <= float(row['latent_weak_criterion_delta']) and all((int(left) <= int(right) for (left, right) in zip(other['output_parameter_counts'], row['output_parameter_counts']))) and (float(other['public_complexity']) <= float(row['public_complexity'])) and (int(other['latent_weak_nonzero_output_coverage']) >= row_coverage) and (float(other['latent_weak_criterion_delta']) < float(row['latent_weak_criterion_delta']) or any((int(left) < int(right) for (left, right) in zip(other['output_parameter_counts'], row['output_parameter_counts']))) or float(other['public_complexity']) < float(row['public_complexity']) or (int(other['latent_weak_nonzero_output_coverage']) > row_coverage)) for other in latent_weak_supported_rows))
                if not dominated:
                    latent_weak_pareto.append(row)
            latent_weak_required_knee_count = int(min(2, len(latent_weak_pareto)))
            if len(latent_weak_pareto) < latent_weak_required_knee_count:
                raise ParetoKneeRequirementError('latent weak support Pareto front violated the mandatory multi-knee contract')
            long_validation_rows = []
            long_validation_ids = set()
            ownership_access_rows = []
            ownership_required_knee_count = 0
            for comparison in list(medium_long_pareto) + list(latent_weak_pareto) + list(ownership_access_rows):
                if id(comparison) in long_validation_ids:
                    continue
                long_validation_ids.add(id(comparison))
                comparison['latent_weak_access'] = bool(comparison in latent_weak_pareto)
                comparison['latent_view_access_only'] = bool(comparison not in medium_long_pareto)
                comparison['generic_output_ownership_access'] = bool(comparison in ownership_access_rows)
                long_validation_rows.append(comparison)
            for comparison in long_validation_rows:
                try:
                    item = _ENGINE._public_item(_ENGINE, comparison['candidate'], reference, int(dimension))
                    long_item = _ENGINE._candidate_flow_rotating_weak_state_space_item(item, trajectories, float(dt), int(dimension), int(long_horizon), fold_count=5)
                    long_predictive = bool(float(long_item[1]) < float(long_reference[1]))
                    long_bic_evidence = bool(float(long_item[0]) < float(long_reference[0]) - 2.0)
                    (long_paired_predictive_evidence, long_positive_fold_fraction, long_median_fold_log_gain, long_fold_log_gains) = paired_fold_predictive_evidence(long_item, long_reference)
                    output_parameter_counts = tuple((int(value) for value in np.sum(np.asarray(long_item[2]['mask'], bool), axis=0)))
                    comparison.update({'long_item': long_item, 'parameter_count': int(long_item[2]['parameter_count']), 'public_complexity': float(long_item[2]['complexity']), 'output_parameter_counts': output_parameter_counts, 'long_evaluated': True, 'long_bic': float(long_item[0]), 'long_reference_bic': float(long_reference[0]), 'long_mse': float(long_item[1]), 'long_reference_mse': float(long_reference[1]), 'long_predictive_improvement': bool(long_predictive), 'long_positive_bic_evidence': bool(long_bic_evidence), 'long_paired_fold_predictive_evidence': bool(long_paired_predictive_evidence), 'long_positive_fold_fraction': long_positive_fold_fraction, 'long_median_fold_log_gain': long_median_fold_log_gain, 'long_fold_log_gains': long_fold_log_gains, 'qualified': bool(long_predictive and (long_bic_evidence or long_paired_predictive_evidence))})
                except Exception:
                    continue
            raw_qualified = [row for row in comparison_rows if row['qualified']]
            raw_qualified_ids = {id(row) for row in raw_qualified}
            qualified = list(raw_qualified)
            observed_states = np.concatenate(trajectories, axis=0)
            observed_variance = np.var(observed_states, axis=0)
            finite_variance = np.isfinite(observed_variance)
            total_observed_variance = float(np.sum(observed_variance[finite_variance]))
            total_noise_variance = float(np.sum(np.asarray(noise_variance, float)[finite_variance]))
            noise_energy_fraction = float(total_noise_variance / max(total_observed_variance, np.finfo(float).tiny))
            sampling_resolution_fraction = float(1.0 / max(2, int(observed_states.shape[0])))
            material_errors_in_variables = bool(np.isfinite(noise_energy_fraction) and noise_energy_fraction > sampling_resolution_fraction)
            raw_alias_seed_pool = list(raw_qualified)
            latent_access_requires_raw_predictive = True
            if not raw_alias_seed_pool:
                raw_alias_seed_pool = [row for row in comparison_rows if bool(row.get('medium_predictive_improvement', False)) and bool(row.get('medium_coefficient_stable', False)) and np.isfinite(float(row.get('medium_bic', np.inf))) and np.isfinite(float(row.get('medium_mse', np.inf)))]
            if material_errors_in_variables and (not raw_alias_seed_pool):
                finite_minimum_dimension_rows = [row for row in comparison_rows if int(row.get('parameter_count', 0)) > 0 and np.isfinite(float(row.get('medium_bic', np.inf))) and np.isfinite(float(row.get('medium_mse', np.inf))) and (float(row.get('medium_mse', np.inf)) < 10000000000.0)]
                if finite_minimum_dimension_rows:
                    minimum_stable_parameter_count = min((int(row['parameter_count']) for row in finite_minimum_dimension_rows))
                    raw_alias_seed_pool = [row for row in finite_minimum_dimension_rows if int(row['parameter_count']) == int(minimum_stable_parameter_count)]
                    latent_access_requires_raw_predictive = False
            latent_access_parameter_count = None
            latent_access_added_count = 0
            if material_errors_in_variables and raw_alias_seed_pool:
                raw_alias_seed = min(raw_alias_seed_pool, key=lambda row: (float(row.get('long_bic', row.get('medium_bic', np.inf))), float(row.get('medium_bic', np.inf)), int(row['parameter_count']), float(row['public_complexity'])))
                latent_access_parameter_count = int(raw_alias_seed['parameter_count'])
                latent_access_rows = [row for row in comparison_rows if int(row['parameter_count']) == int(latent_access_parameter_count) and (bool(row.get('medium_coefficient_stable', False)) or not latent_access_requires_raw_predictive) and (bool(row.get('medium_predictive_improvement', False)) or not latent_access_requires_raw_predictive)]
                latent_access_ids = {id(row) for row in latent_access_rows}
                for row in comparison_rows:
                    if (bool(row.get('latent_weak_access', False)) or bool(row.get('generic_output_ownership_access', False))) and bool(row.get('long_evaluated', False)) and (id(row) not in latent_access_ids):
                        latent_access_rows.append(row)
                        latent_access_ids.add(id(row))
                qualified_ids = {id(row) for row in qualified}
                for row in latent_access_rows:
                    if not bool(row.get('long_evaluated', False)):
                        try:
                            candidate_item = _ENGINE._public_item(_ENGINE, row['candidate'], reference, int(dimension))
                            long_item = _ENGINE._candidate_flow_rotating_weak_state_space_item(candidate_item, trajectories, float(dt), int(dimension), int(long_horizon), fold_count=5)
                            (long_paired_predictive_evidence, long_positive_fold_fraction, long_median_fold_log_gain, long_fold_log_gains) = paired_fold_predictive_evidence(long_item, long_reference)
                            output_parameter_counts = tuple((int(value) for value in np.sum(np.asarray(long_item[2]['mask'], bool), axis=0)))
                            row.update({'long_item': long_item, 'parameter_count': int(long_item[2]['parameter_count']), 'public_complexity': float(long_item[2]['complexity']), 'output_parameter_counts': output_parameter_counts, 'long_evaluated': True, 'long_bic': float(long_item[0]), 'long_reference_bic': float(long_reference[0]), 'long_mse': float(long_item[1]), 'long_reference_mse': float(long_reference[1]), 'long_predictive_improvement': bool(float(long_item[1]) < float(long_reference[1])), 'long_positive_bic_evidence': bool(float(long_item[0]) < float(long_reference[0]) - 2.0), 'long_paired_fold_predictive_evidence': bool(long_paired_predictive_evidence), 'long_positive_fold_fraction': long_positive_fold_fraction, 'long_median_fold_log_gain': long_median_fold_log_gain, 'long_fold_log_gains': long_fold_log_gains, 'equations': tuple(_ENGINE.equation_lines(int(dimension), long_item[2]['terms'], np.asarray(long_item[3]['coefficients'], float), tol=0.0)), 'latent_view_access_only': True})
                        except Exception as exc:
                            row['latent_view_access_error'] = repr(exc)
                    if bool(row.get('long_evaluated', False)) and id(row) not in qualified_ids:
                        qualified.append(row)
                        qualified_ids.add(id(row))
                        latent_access_added_count += 1
            if qualified:
                best_long_bic = min((float(row['long_bic']) for row in raw_qualified or qualified))
                relative_likelihood_delta = float(-2.0 * math.log(_ENGINE.MIN_PREDICTIVE_AIC_RELATIVE_LIKELIHOOD))
                raw_likelihood_front = []
                for row in raw_qualified:
                    dominated = any((other is not row and float(other['medium_mse']) <= float(row['medium_mse']) and (float(other['long_mse']) <= float(row['long_mse'])) and (float(other['medium_bic']) <= float(row['medium_bic'])) and (float(other['long_bic']) <= float(row['long_bic'])) and all((int(left) <= int(right) for (left, right) in zip(other['output_parameter_counts'], row['output_parameter_counts']))) and (float(other['public_complexity']) <= float(row['public_complexity'])) and (float(other['medium_mse']) < float(row['medium_mse']) or float(other['long_mse']) < float(row['long_mse']) or float(other['medium_bic']) < float(row['medium_bic']) or (float(other['long_bic']) < float(row['long_bic'])) or any((int(left) < int(right) for (left, right) in zip(other['output_parameter_counts'], row['output_parameter_counts']))) or (float(other['public_complexity']) < float(row['public_complexity']))) for other in raw_qualified))
                    if not dominated:
                        raw_likelihood_front.append(row)
                latent_view_complete = False
                raw_winner_pool = raw_qualified or qualified
                raw_winner = min(raw_winner_pool, key=lambda row: float(row['long_bic']))
                alias_parameter_count = int(raw_winner['parameter_count'])
                latent_eligible = [row for row in qualified if material_errors_in_variables or int(row['parameter_count']) == int(alias_parameter_count)]
                observed_states = np.concatenate(trajectories, axis=0)
                observed_variance = np.var(observed_states, axis=0)
                finite_variance = np.isfinite(observed_variance)
                total_observed_variance = float(np.sum(observed_variance[finite_variance]))
                total_noise_variance = float(np.sum(np.asarray(noise_variance, float)[finite_variance]))
                noise_energy_fraction = float(total_noise_variance / max(total_observed_variance, np.finfo(float).tiny))
                sampling_resolution_fraction = float(1.0 / max(2, int(observed_states.shape[0])))
                material_errors_in_variables = bool(np.isfinite(noise_energy_fraction) and noise_energy_fraction > sampling_resolution_fraction)
                if len(latent_eligible) >= 2 and material_errors_in_variables:
                    try:
                        latent_trajectories = [_ENGINE._candidate_flow_deterministic_ssa_estimate(trajectory) for trajectory in trajectories]
                        latent_horizons = tuple(dict.fromkeys((int(block_steps), 2 * int(block_steps))))
                        latent_reference_items = []
                        latent_reference_required = bool(any((bool(row.get('latent_view_access_only', False)) for row in latent_eligible)))
                        if latent_reference_required:
                            for latent_horizon in latent_horizons:
                                latent_reference_items.append(_ENGINE._candidate_flow_rotating_weak_state_space_item(incumbent_item, latent_trajectories, float(dt), int(dimension), int(latent_horizon), fold_count=5))
                            latent_reference_bic = float(sum((float(item[0]) for item in latent_reference_items)))
                            latent_reference_mse = tuple((float(item[1]) for item in latent_reference_items))
                        else:
                            latent_reference_bic = float('inf')
                            latent_reference_mse = tuple((float('inf') for _ in latent_horizons))
                        for row in latent_eligible:
                            latent_items = []
                            candidate_item = _ENGINE._public_item(_ENGINE, row['candidate'], reference, int(dimension))
                            for latent_horizon in latent_horizons:
                                latent_item = _ENGINE._candidate_flow_rotating_weak_state_space_item(candidate_item, latent_trajectories, float(dt), int(dimension), int(latent_horizon), fold_count=5)
                                fold_mse = tuple((float(value) for value in latent_item[3].get('rotating_state_space_fold_mse', ())))
                                if not np.isfinite(float(latent_item[0])) or not np.isfinite(float(latent_item[1])) or (not fold_mse) or any((not np.isfinite(value) or value >= 10000000000.0 for value in fold_mse)):
                                    raise FloatingPointError('unusable deterministic latent-state validation fold')
                                latent_items.append(latent_item)
                            row['latent_view_valid'] = True
                            row['latent_view_bic'] = float(sum((float(item[0]) for item in latent_items)))
                            row['latent_view_mean_mse'] = float(np.mean([float(item[1]) for item in latent_items]))
                            row['latent_view_improves_reference'] = bool(all((float(item[1]) < float(reference_mse) for (item, reference_mse) in zip(latent_items, latent_reference_mse))))
                            row['latent_view_positive_bic_evidence'] = bool(float(row['latent_view_bic']) < float(latent_reference_bic) - 2.0)
                            row['latent_view_access_supported'] = bool(not bool(row.get('latent_view_access_only', False)) or (row['latent_view_improves_reference'] and row['latent_view_positive_bic_evidence']))
                        latent_view_complete = bool(all((row.get('latent_view_valid', False) for row in latent_eligible)))
                    except Exception:
                        pass
                if latent_view_complete:
                    latent_supported = [row for row in latent_eligible if bool(row.get('latent_view_access_supported', False))]
                    best_latent_bic = min((float(row['latent_view_bic']) for row in latent_supported or latent_eligible))
                    two_view_likelihood_union = [row for row in latent_eligible if id(row) in raw_qualified_ids and float(row['long_bic']) <= best_long_bic + relative_likelihood_delta or (bool(row.get('latent_view_access_supported', False)) and float(row['latent_view_bic']) <= best_latent_bic + relative_likelihood_delta)]
                    latent_nondominated = []
                    for row in two_view_likelihood_union:
                        raw_score = float(row['long_bic'])
                        latent_score = float(row['latent_view_bic'])
                        dominated = any((other is not row and float(other['long_bic']) <= raw_score and (float(other['latent_view_bic']) <= latent_score) and (float(other['long_bic']) < raw_score or float(other['latent_view_bic']) < latent_score) for other in two_view_likelihood_union))
                        if not dominated:
                            latent_nondominated.append(row)
                    likelihood_front = list(latent_nondominated)
                    latent_front_ids = {id(row) for row in latent_nondominated}
                    likelihood_front.extend((row for row in raw_likelihood_front if id(row) not in latent_front_ids))
                else:
                    likelihood_front = list(raw_likelihood_front)
                medium_evidence_weight = int(available_blocks(int(medium_horizon)))
                long_evidence_weight = int(available_blocks(int(long_horizon)))
                for row in likelihood_front:
                    row['evidence_weighted_predictive_log_score'] = float(medium_evidence_weight * math.log(max(float(row['medium_mse']), np.finfo(float).tiny)) + long_evidence_weight * math.log(max(float(row['long_mse']), np.finfo(float).tiny)))
                terminal_rows = []
                seen_terminal_points = set()
                terminal_latent_axis_used = bool(material_errors_in_variables and likelihood_front and all((bool(row.get('latent_view_valid', False)) and np.isfinite(float(row.get('latent_view_bic', np.inf))) for row in likelihood_front)))
                for row in likelihood_front:
                    point = (float(row['medium_mse']), float(row['long_mse']), float(row['medium_bic']), float(row['long_bic']), tuple((int(value) for value in row['output_parameter_counts'])), float(row['public_complexity']), float(row['latent_view_bic']) if terminal_latent_axis_used else 0.0)
                    if point in seen_terminal_points:
                        continue
                    seen_terminal_points.add(point)
                    terminal_rows.append(row)
                terminal_pareto = []
                for row in terminal_rows:
                    metric = (float(row['medium_mse']), float(row['long_mse']), float(row['medium_bic']), float(row['long_bic']), tuple((int(value) for value in row['output_parameter_counts'])), float(row['public_complexity']), float(row['latent_view_bic']) if terminal_latent_axis_used else 0.0)
                    dominated = any((other is not row and float(other['medium_mse']) <= metric[0] and (float(other['long_mse']) <= metric[1]) and (float(other['medium_bic']) <= metric[2]) and (float(other['long_bic']) <= metric[3]) and all((int(left) <= int(right) for (left, right) in zip(other['output_parameter_counts'], metric[4]))) and (float(other['public_complexity']) <= metric[5]) and (not terminal_latent_axis_used or float(other['latent_view_bic']) <= metric[6]) and (float(other['medium_mse']) < metric[0] or float(other['long_mse']) < metric[1] or float(other['medium_bic']) < metric[2] or (float(other['long_bic']) < metric[3]) or any((int(left) < int(right) for (left, right) in zip(other['output_parameter_counts'], metric[4]))) or (float(other['public_complexity']) < metric[5]) or (terminal_latent_axis_used and float(other['latent_view_bic']) < metric[6])) for other in terminal_rows))
                    if not dominated:
                        terminal_pareto.append(row)
                terminal_proposals = [min(terminal_pareto, key=lambda row: (float(row['evidence_weighted_predictive_log_score']), int(row['parameter_count']), float(row['public_complexity']))), min(terminal_pareto, key=lambda row: (float(row['medium_bic']), float(row['long_bic']), int(row['parameter_count']), float(row['public_complexity']))), min(terminal_pareto, key=lambda row: (float(row['medium_mse']), float(row['long_mse']), int(row['parameter_count']), float(row['public_complexity']))), min(terminal_pareto, key=lambda row: (float(row['long_mse']), float(row['medium_mse']), int(row['parameter_count']), float(row['public_complexity']))), min(terminal_pareto, key=lambda row: (float(row['long_bic']), float(row['medium_bic']), int(row['parameter_count']), float(row['public_complexity']))), min(terminal_pareto, key=lambda row: (int(row['parameter_count']), float(row['public_complexity']), float(row['medium_bic']), float(row['long_bic']))), min(terminal_pareto, key=lambda row: (float(row['public_complexity']), int(row['parameter_count']), float(row['medium_bic']), float(row['long_bic'])))]
                if terminal_latent_axis_used:
                    terminal_proposals.insert(0, min(terminal_pareto, key=lambda row: (float(row['latent_view_bic']), float(row['medium_mse']), float(row['long_mse']), int(row['parameter_count']), float(row['public_complexity']))))
                retained_terminal_knees = []
                retained_terminal_ids = set()
                target_terminal_count = min(3, len(terminal_pareto))
                for row in terminal_proposals:
                    if id(row) in retained_terminal_ids:
                        continue
                    retained_terminal_ids.add(id(row))
                    retained_terminal_knees.append(row)
                    if len(retained_terminal_knees) >= target_terminal_count:
                        break
                if len(retained_terminal_knees) < target_terminal_count:
                    terminal_metrics = np.asarray([(float(row['medium_mse']), float(row['long_mse']), float(row['medium_bic']), float(row['long_bic']), *(float(value) for value in row['output_parameter_counts']), float(row['public_complexity']), *((float(row['latent_view_bic']),) if terminal_latent_axis_used else tuple())) for row in terminal_pareto], float)
                    lower = np.min(terminal_metrics, axis=0)
                    upper = np.max(terminal_metrics, axis=0)
                    width = np.where(upper > lower, upper - lower, 1.0)
                    normalized = (terminal_metrics - lower) / width
                    retained_indices = {index for (index, row) in enumerate(terminal_pareto) if id(row) in retained_terminal_ids}
                    while len(retained_terminal_knees) < target_terminal_count:
                        remaining = [index for index in range(len(terminal_pareto)) if index not in retained_indices]
                        distances = []
                        for index in remaining:
                            separation = min((float(np.linalg.norm(normalized[index] - normalized[old])) for old in retained_indices)) if retained_indices else float('inf')
                            distances.append((-separation, float(np.sum(normalized[index] ** 2)), int(terminal_pareto[index]['parameter_count']), float(terminal_pareto[index]['public_complexity']), int(index)))
                        chosen_index = int(min(distances)[-1])
                        retained_indices.add(chosen_index)
                        retained_terminal_ids.add(id(terminal_pareto[chosen_index]))
                        retained_terminal_knees.append(terminal_pareto[chosen_index])
                required_terminal_count = min(2, len(terminal_pareto))
                if len(retained_terminal_knees) < required_terminal_count:
                    raise ParetoKneeRequirementError('multi-horizon terminal Pareto front violated the mandatory multi-knee contract')
                best_medium_bic = min((float(row['medium_bic']) for row in qualified))
                best_long_bic = min((float(row['long_bic']) for row in qualified))
                latent_alias_groups = {}
                for row in retained_terminal_knees:
                    if row.get('latent_view_valid', False):
                        latent_alias_groups.setdefault(int(row['parameter_count']), []).append(row)
                latent_alias_representatives = {}
                for (parameter_count, alias_rows) in sorted(latent_alias_groups.items()):
                    if len(alias_rows) < 2:
                        continue
                    best_raw_alias_score = min((float(row['evidence_weighted_predictive_log_score']) for row in alias_rows))
                    best_latent_alias_bic = min((float(row['latent_view_bic']) for row in alias_rows))
                    ranked_alias_rows = []
                    for row in alias_rows:
                        raw_view_regret = max(0.0, float(row['evidence_weighted_predictive_log_score']) - best_raw_alias_score)
                        latent_view_regret = max(0.0, float(row['latent_view_bic']) - best_latent_alias_bic)
                        worst_view_regret = max(raw_view_regret, latent_view_regret)
                        sum_view_regret = raw_view_regret + latent_view_regret
                        row['two_view_raw_predictive_regret'] = float(raw_view_regret)
                        row['two_view_latent_bic_regret'] = float(latent_view_regret)
                        row['two_view_worst_regret'] = float(worst_view_regret)
                        row['two_view_sum_regret'] = float(sum_view_regret)
                        ranked_alias_rows.append((float(worst_view_regret), float(sum_view_regret), float(row['public_complexity']), float(row['evidence_weighted_predictive_log_score']), row))
                    representative_record = min(ranked_alias_rows)
                    representative = representative_record[-1]
                    latent_alias_representatives[int(parameter_count)] = representative
                terminal_adjudication_rows = []
                for row in retained_terminal_knees:
                    parameter_count = int(row['parameter_count'])
                    representative = latent_alias_representatives.get(parameter_count)
                    if representative is not None and row is not representative:
                        continue
                    terminal_adjudication_rows.append(row)
                cross_dimension_latent_rows = [row for row in terminal_adjudication_rows if bool(row.get('latent_view_valid', False))]
                cross_dimension_two_view_applied = bool(material_errors_in_variables and len(cross_dimension_latent_rows) >= 2 and (len(cross_dimension_latent_rows) == len(terminal_adjudication_rows)))
                if cross_dimension_two_view_applied:
                    best_cross_raw_score = min((float(row['evidence_weighted_predictive_log_score']) for row in cross_dimension_latent_rows))
                    best_cross_latent_bic = min((float(row['latent_view_bic']) for row in cross_dimension_latent_rows))
                    for row in cross_dimension_latent_rows:
                        raw_regret = max(0.0, float(row['evidence_weighted_predictive_log_score']) - best_cross_raw_score)
                        latent_regret = max(0.0, float(row['latent_view_bic']) - best_cross_latent_bic)
                        row['cross_dimension_raw_predictive_regret'] = float(raw_regret)
                        row['cross_dimension_latent_bic_regret'] = float(latent_regret)
                        row['cross_dimension_two_view_worst_regret'] = float(max(raw_regret, latent_regret))
                        row['cross_dimension_two_view_sum_regret'] = float(raw_regret + latent_regret)
                terminal_selection_rows = []
                for row in terminal_adjudication_rows:
                    medium_regret = max(0.0, float(row['medium_bic']) - best_medium_bic)
                    long_regret = max(0.0, float(row['long_bic']) - best_long_bic)
                    raw_predictive_score = float(row['evidence_weighted_predictive_log_score'])
                    if cross_dimension_two_view_applied:
                        selection_primary = float(row['cross_dimension_two_view_worst_regret'])
                        selection_secondary = float(row['cross_dimension_two_view_sum_regret'])
                    else:
                        selection_primary = float(raw_predictive_score)
                        selection_secondary = 0.0
                    terminal_selection_rows.append((float(selection_primary), float(selection_secondary), float(raw_predictive_score), int(row['parameter_count']), float(row['public_complexity']), float(max(medium_regret, long_regret)), float(medium_regret + long_regret), float(row['long_bic']), row))
                selected_evidence = min(terminal_selection_rows)
                selected = selected_evidence[-1]
                long_item = selected['long_item']
                accepted_candidate = dict(selected['candidate'])
                accepted_candidate['terms'] = list(long_item[2]['terms'])
                accepted_candidate['C'] = np.asarray(long_item[3]['coefficients'], float).copy()
                accepted_candidate['C_full'] = np.asarray(long_item[3]['coefficients'], float).copy()
                accepted_candidate['tag'] = 'operator_generic_boundary_zero_joint_dag_rotating_multihorizon'
                final_terms = list(accepted_candidate['terms'])
                final_mask = np.asarray(long_item[2]['mask'], bool)
                final_refit = _ENGINE._latent_block_candidate_flow_fit(final_terms, accepted_candidate['C'], final_mask, trajectories, float(dt), int(dimension), block_steps=int(block_steps), max_substep=0.02, max_nfev=60, stability_bounded=True)
                final_coefficients = np.asarray(final_refit['coefficients'], float).copy()
                final_coefficients[np.abs(final_coefficients) < float(_ENGINE.COEF_TOL)] = 0.0
                accepted_candidate['C'] = final_coefficients
                accepted_candidate['C_full'] = final_coefficients.copy()
                accepted_candidate['flow_integral_refit'] = True
                accepted_candidate['flow_integral_refit_source'] = np.asarray(flow_source, float)
                multihorizon_diagnostic['accepted'] = True
            multihorizon_diagnostic.update({'triggered': True})
        else:
            multihorizon_diagnostic['skipped_reason'] = 'insufficient_common_long_horizons_or_empty_short_front'
    except Exception as exc:
        accepted_candidate = None
        multihorizon_diagnostic['skipped_reason'] = 'generic_rotating_multihorizon_failure'
    finally:
        _ENGINE.least_squares = scipy_least_squares
    diagnostic['triggered'] = True
    diagnostic['accepted'] = bool(multihorizon_diagnostic.get('accepted', False))
    if accepted_candidate is not None:
        return ([accepted_candidate], diagnostic)
    return ([row[2] for row in candidates_out], diagnostic)

def _generic_incremental_multievidence_selection(incumbent, challengers, flow_source, reference, dt, dimension, incumbent_scores=None):
    diagnostic = {'triggered': bool(challengers), 'accepted': False}
    if not challengers:
        diagnostic['skipped_reason'] = 'no_new_continuation_challenger'
        return (dict(incumbent), diagnostic)
    try:
        baseline = dict(incumbent_scores) if incumbent_scores is not None else _ENGINE._dual_label_free_scores(_ENGINE, incumbent, flow_source, reference, float(dt), int(dimension))
    except Exception as exc:
        diagnostic['skipped_reason'] = 'incumbent_score_failure'
        return (dict(incumbent), diagnostic)
    prepared = list(enumerate(challengers))
    rows = []
    try:
        trajectories = _ENGINE._flow_source_trajectories(flow_source, int(dimension))
        internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
        base_horizon = max(2, min(8, int(32 // internal_steps)))
        (folds, heldout_axis) = _ENGINE._operator_generic_rotating_flow_folds(trajectories, int(base_horizon), maximum_folds=5)
        states = np.concatenate(trajectories, axis=0)
        scale = np.std(states, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
        multievidence_payload = {'challengers': list(challengers), 'baseline': baseline, 'trajectories': trajectories, 'folds': folds, 'heldout_axis': heldout_axis, 'scale': scale, 'base_horizon': int(base_horizon), 'reference': reference, 'dt': float(dt), 'dimension': int(dimension)}
        multievidence_results = _deterministic_affine_parallel_map('multievidence', range(len(prepared)), multievidence_payload)
    except Exception as exc:
        multievidence_results = [(int(index), None, repr(exc)) for (index, _) in prepared]
    for (_, row, _) in multievidence_results:
        if row is not None:
            rows.append(row)
            if bool(row['at_numerical_floor']) and bool(row['dominance'].get('stable_rescue_dominance', False)):
                break
    eligible = [row for row in rows if bool(row['dominance'].get('stable_rescue_dominance', False))]

    def ordering(row):
        scores = row['scores']
        if bool(row['at_numerical_floor']):
            return (0, int(scores['parameter_count']), float(scores['structural_complexity']), float(row['worst_direct_mse']), float(scores['weak_crossfit_bic']), str(scores['public_key']))
        return (1, float(row['worst_direct_mse']), float(scores['weak_crossfit_bic']), int(scores['parameter_count']), float(scores['structural_complexity']), str(scores['public_key']))
    eligible.sort(key=ordering)
    selected = eligible[0] if eligible else None
    if selected is None:
        diagnostic['skipped_reason'] = 'no_new_challenger_passes_existing_multievidence_dominance'
        return (dict(incumbent), diagnostic)
    diagnostic['accepted'] = True
    return (dict(selected['candidate']), diagnostic)

def _generic_foundational_dag_resolution(candidate_row, dimension, observed_windows=None):
    try:
        terms = list(candidate_row.get('terms', ()))
        coefficients = np.asarray(candidate_row.get('C'), float)
        active = _ENGINE.active_terms_and_support(terms, coefficients)
        if not active:
            return False
        resource_keys = {_ENGINE.term_structural_key(term) for term in _generic_coordinate_product_dag_resources(int(dimension), common_resource_tier=4)}
        unresolved = [term for (_, term, _) in active if _ENGINE.term_structural_key(term) not in resource_keys]
        if not unresolved:
            return True
        if observed_windows is None:
            return False
        try:
            (observed_states, _) = _ENGINE.flatten_pairs(observed_windows)
        except Exception:
            observed_states = np.asarray(observed_windows, float).reshape(-1, int(dimension))
        if observed_states.shape[0] < 2:
            return False
        resources = _generic_coordinate_product_dag_resources(int(dimension), common_resource_tier=4)
        tolerance = float(64.0 * np.finfo(float).eps)
        unresolved_values = []
        unresolved_scales = []
        for term in unresolved:
            values = np.asarray(term.eval(observed_states), float).reshape(-1)
            if values.size != observed_states.shape[0] or not np.all(np.isfinite(values)):
                return False
            unresolved_values.append(values)
            unresolved_scales.append(max(1.0, float(np.max(np.abs(values)))))
        matched = np.zeros(len(unresolved_values), bool)
        for resource in resources:
            resource_values = np.asarray(resource.eval(observed_states), float).reshape(-1)
            if resource_values.size != observed_states.shape[0] or not np.all(np.isfinite(resource_values)):
                continue
            for index in np.flatnonzero(~matched):
                if np.all(np.abs(unresolved_values[int(index)] - resource_values) <= tolerance * unresolved_scales[int(index)]):
                    matched[int(index)] = True
            if bool(np.all(matched)):
                return True
        return False
    except Exception:
        return False

def _generic_search_with_fixed_support_refinement(incumbent, candidates, flow_source, reference, dt, dimension):
    refined_incumbent = None
    refinement_diagnostic = {'triggered': False, 'accepted': False, 'skipped_reason': 'incumbent_evidence_checked_before_fixed_support_refinement'}
    presearch_scores = None
    presearch_absolute_resolution = False
    presearch_public_export_closure = False
    presearch_affine_unary_resolution_support = False
    presearch_structural_deferral = False
    try:
        presearch_scores = _ENGINE._dual_label_free_scores(_ENGINE, incumbent, flow_source, reference, float(dt), int(dimension))
        presearch_absolute_resolution = bool(_dual_absolute_multievidence_resolution(_ENGINE, presearch_scores))
    except Exception:
        pass
    if presearch_absolute_resolution:
        try:
            presearch_public_export_closure = bool(_BASE_CANDIDATE_CLOSURE_CERTIFIED(incumbent, reference, float(dt), int(dimension)))
        except Exception:
            presearch_public_export_closure = False
        presearch_affine_unary_resolution_support = bool(_generic_affine_unary_resolution_support(incumbent))
        presearch_structural_deferral = bool(presearch_public_export_closure or presearch_affine_unary_resolution_support)
    if not presearch_structural_deferral:
        (refined_incumbent, refinement_diagnostic) = _generic_fixed_support_internal_parameter_refinement(incumbent, flow_source, reference, float(dt), int(dimension))
    if presearch_structural_deferral:
        current = dict(incumbent)
    else:
        (current, _) = _generic_search_with_symmetry(incumbent, candidates, flow_source, reference, float(dt), int(dimension))
    predivision_scores = presearch_scores if presearch_structural_deferral else None
    predivision_at_floor = False
    predivision_absolute_resolution = False
    try:
        if predivision_scores is None:
            predivision_scores = _ENGINE._dual_label_free_scores(_ENGINE, current, flow_source, reference, float(dt), int(dimension))
        predivision_at_floor = bool(_ENGINE._dual_at_numerical_floor(_ENGINE, predivision_scores, float(dt)))
        direct_rows = tuple(predivision_scores.get('direct_multihorizon', ()))
        direct_mse = [float(row['mse']) for row in direct_rows if np.isfinite(float(row.get('mse', float('inf')))) and float(row.get('mse', float('inf'))) >= 0.0]
        weak_fold_mse = [float(value) for value in predivision_scores.get('weak_fold_mse', ()) if np.isfinite(float(value)) and float(value) >= 0.0]
        normalized_tolerance = float(max(_ENGINE._candidate_flow_numerical_evidence_mse_floor(0.02), float(_ENGINE.EPS)))
        direct_below_tolerance = bool(len(direct_mse) >= 3 and all((value <= normalized_tolerance for value in direct_mse)))
        weak_below_tolerance = bool(weak_fold_mse and all((value <= normalized_tolerance for value in weak_fold_mse)))
        predivision_absolute_resolution = bool(int(predivision_scores.get('parameter_count', 0)) > 0 and direct_below_tolerance and weak_below_tolerance)
    except Exception:
        pass
    boundary_candidates = []
    boundary_current_foundational = bool(_generic_foundational_dag_resolution(current, int(dimension)))
    boundary_diagnostic = {'triggered': False, 'skipped_reason': 'current_result_is_resolved_or_nonzero_foundational'}
    if predivision_scores is not None and (not predivision_at_floor) and (not predivision_absolute_resolution) and (int(predivision_scores.get('parameter_count', 0)) == 0 or (int(dimension) == 1 and (not boundary_current_foundational))):
        (boundary_candidates, boundary_diagnostic) = _generic_boundary_joint_support_candidates(incumbent, list(candidates) + [current], flow_source, reference, float(dt), int(dimension))
        if boundary_candidates:
            if bool(boundary_diagnostic.get('accepted', False)):
                current = dict(boundary_candidates[0])
            else:
                (current, _) = _generic_search_with_symmetry(incumbent, list(candidates) + list(boundary_candidates), flow_source, reference, float(dt), int(dimension))
            try:
                predivision_scores = _ENGINE._dual_label_free_scores(_ENGINE, current, flow_source, reference, float(dt), int(dimension))
                predivision_at_floor = bool(_ENGINE._dual_at_numerical_floor(_ENGINE, predivision_scores, float(dt)))
            except Exception as exc:
                pass
    binary_profile_candidates = []
    foundational_dag_resolution = bool(predivision_at_floor and _generic_foundational_dag_resolution(current, int(dimension)))
    upstream_resolution_certified = bool(foundational_dag_resolution or predivision_absolute_resolution)
    if not upstream_resolution_certified:
        (binary_profile_candidates, _) = _generic_uniform_binary_dag_scalar_profile_candidates(incumbent, list(candidates) + [current], flow_source, reference, float(dt), int(dimension), weak_profile_beam=32 if predivision_at_floor else 96, profile_iterations=12 if predivision_at_floor else 20, enable_co_witnessed_affine_reflection=bool(not predivision_absolute_resolution))
        if binary_profile_candidates:
            if predivision_at_floor and predivision_scores is not None:
                (current, _) = _generic_incremental_multievidence_selection(current, list(binary_profile_candidates), flow_source, reference, float(dt), int(dimension), incumbent_scores=predivision_scores)
            else:
                (current, _) = _generic_search_with_symmetry(incumbent, list(candidates) + list(binary_profile_candidates), flow_source, reference, float(dt), int(dimension))
            (current, _) = winner_anchored_evidence_challenge(current, [current] + list(binary_profile_candidates), reference, float(dt), int(dimension), retain_multiple_knees=True)
    continuation_profile_candidates = []
    continuation_scores = None
    continuation_at_floor = True
    if binary_profile_candidates:
        try:
            continuation_scores = _ENGINE._dual_label_free_scores(_ENGINE, current, flow_source, reference, float(dt), int(dimension))
            continuation_at_floor = bool(_ENGINE._dual_at_numerical_floor(_ENGINE, continuation_scores, float(dt)))
        except Exception:
            continuation_at_floor = False
    if binary_profile_candidates and (not continuation_at_floor):
        (continuation_profile_candidates, _) = _generic_uniform_binary_dag_scalar_profile_candidates(current, [], flow_source, reference, float(dt), int(dimension), weak_profile_beam=32, profile_iterations=12, enable_witnessed_multiplication_continuation=True)
        if continuation_profile_candidates:
            (current, _) = _generic_incremental_multievidence_selection(current, list(continuation_profile_candidates), flow_source, reference, float(dt), int(dimension), incumbent_scores=continuation_scores)
    refinement_selected = False
    if refined_incumbent is not None and bool(refinement_diagnostic.get('accepted', False)):
        try:
            baseline_scores = _ENGINE._dual_label_free_scores(_ENGINE, current, flow_source, reference, float(dt), int(dimension))
            refined_scores = _ENGINE._dual_label_free_scores(_ENGINE, refined_incumbent, flow_source, reference, float(dt), int(dimension))
            evidence = _ENGINE._dual_cross_evidence_dominance(baseline_scores, refined_scores)
            if bool(evidence.get('strict_structural_dominance', False)):
                current = dict(refined_incumbent)
                refinement_selected = True
        except Exception:
            pass
    terminal_pool = [current] + list(boundary_candidates) + list(binary_profile_candidates) + list(continuation_profile_candidates)
    if len(terminal_pool) > 1:
        (current, _) = winner_anchored_evidence_challenge(current, terminal_pool, reference, float(dt), int(dimension), retain_multiple_knees=True)
    return (current, {'accepted': bool(refinement_selected or boundary_diagnostic.get('accepted', False))})
koopman_candidate_flow_challenge_operator_generic = _generic_search_with_fixed_support_refinement
_GENERIC_COORDINATE_PRODUCT_NODE_LIMIT = 5
_GENERIC_COORDINATE_PRODUCT_DESCRIPTION_LIMIT = 7.2
_GENERIC_COORDINATE_PRODUCT_SHALLOW_DESCRIPTION_LIMIT = 4.1
_GENERIC_COORDINATE_PRODUCT_EXPANDED_DESCRIPTION_LIMIT = 12.0
_GENERIC_COORDINATE_PRODUCT_CACHE = {}

def _generic_flatten_commutative_product(node):
    if isinstance(node, _ENGINE.Term) and node.op == 'mul' and (len(node.children) == 2) and all((isinstance(child, _ENGINE.Term) for child in node.children)):
        return _generic_flatten_commutative_product(node.children[0]) + _generic_flatten_commutative_product(node.children[1])
    return [node]

def _generic_canonical_product(left, right):
    factors = _generic_flatten_commutative_product(left) + _generic_flatten_commutative_product(right)
    factors.sort(key=lambda term: repr(_ENGINE.term_structural_key(term)))
    result = factors[0]
    for factor in factors[1:]:
        result = _ENGINE.mul(result, factor)
    return result

def _generic_product_resource_order(term):
    topology = repr(_ENGINE.term_structural_key(term)).encode('utf-8')
    stable_tie = hashlib.sha256(topology).hexdigest()
    return (int(_ENGINE.term_dag_node_count(term)), float(_ENGINE.operator_complexity(term)), int(len(term.support)), stable_tie)

def _generic_coordinate_product_dag_resources(dimension, common_resource_tier=None):
    dimension = int(dimension)
    cap = int(_ENGINE.COMMON_PRODUCT_DAG_RESOURCE_CAP)
    if common_resource_tier is not None and int(common_resource_tier) <= 2:
        description_limit = float(_GENERIC_COORDINATE_PRODUCT_SHALLOW_DESCRIPTION_LIMIT)
    elif common_resource_tier is not None and int(common_resource_tier) >= 4:
        description_limit = float(_GENERIC_COORDINATE_PRODUCT_EXPANDED_DESCRIPTION_LIMIT)
    else:
        description_limit = float(_GENERIC_COORDINATE_PRODUCT_DESCRIPTION_LIMIT)
    cache_key = (dimension, cap, _GENERIC_COORDINATE_PRODUCT_NODE_LIMIT, description_limit)
    if cache_key in _GENERIC_COORDINATE_PRODUCT_CACHE:
        return list(_GENERIC_COORDINATE_PRODUCT_CACHE[cache_key])
    if dimension <= 0:
        return []
    catalog = _ENGINE.dedupe([_ENGINE.state(index) for index in range(dimension)])
    seen = {_ENGINE.term_structural_key(term) for term in catalog}
    while len(catalog) < cap:
        proposals = []
        snapshot = list(catalog)
        for (left_index, left) in enumerate(snapshot):
            for right in snapshot[left_index:]:
                product = _generic_canonical_product(left, right)
                key = _ENGINE.term_structural_key(product)
                if key in seen:
                    continue
                if int(_ENGINE.term_dag_node_count(product)) > _GENERIC_COORDINATE_PRODUCT_NODE_LIMIT or float(_ENGINE.operator_complexity(product)) > description_limit:
                    continue
                seen.add(key)
                proposals.append(product)
        if not proposals:
            break
        proposals = sorted(_ENGINE.dedupe(proposals), key=_generic_product_resource_order)
        catalog.extend(proposals[:max(0, cap - len(catalog))])
    catalog = _ENGINE.dedupe(catalog)[:cap]
    _GENERIC_COORDINATE_PRODUCT_CACHE[cache_key] = tuple(catalog)
    return list(catalog)

def _generic_seed_source_descriptors(training_windows, dimension, resource_atoms, shallow_resource_atoms):
    atoms = _ENGINE.dedupe(resource_atoms)
    shallow = _ENGINE.dedupe(shallow_resource_atoms)
    sources = [([], 'resource_linear_base', None)]
    if shallow:
        sources.append((shallow, 'resource_common_multiplication_shallow', None))
    if _ENGINE._terms_signature(_ENGINE.canonical_candidate_terms(atoms, int(dimension))) != _ENGINE._terms_signature(_ENGINE.canonical_candidate_terms(shallow, int(dimension))):
        sources.append((atoms, 'resource_common_multiplication_closure', None))
    full_terms = _ENGINE.canonical_candidate_terms(atoms, int(dimension))
    resource_cap = max(24, int(_ENGINE.PRODUCT_ATOM_RESOURCE_CAP) // 2)
    selected = _ENGINE.budget_snapshot_support_frontier(training_windows, int(dimension), atoms, resource_cap, top_per_output=1)
    if selected and _ENGINE._terms_signature(_ENGINE.canonical_candidate_terms(selected, int(dimension))) != _ENGINE._terms_signature(full_terms):
        sources.append((selected, 'resource_common_dag_evidence_front', None))
        selected_keys = {_ENGINE.term_structural_key(term) for term in selected}
        selected_closure = _ENGINE.dedupe([term for term in atoms if int(len(term.support)) <= 1 or _ENGINE.term_structural_key(term) in selected_keys])
        sources.append((selected_closure, 'resource_common_dag_evidence_front_closure', None))
    for support_size in sorted({len(term.support) for term in atoms if len(term.support) >= 2}):
        cell = [term for term in atoms if len(term.support) == support_size]
        if len(cell) < len(atoms):
            sources.append((cell, f'resource_common_dag_support_{support_size}', None))
    return sources
common_product_dag_resources = _generic_coordinate_product_dag_resources
build_common_dag_seed_source_descriptors = _generic_seed_source_descriptors
_canonical_display_rhs = _generic_arithmetic_canonical_display_rhs
candidate_closure_certified = _generic_multievidence_required_closure_certified
_generic_resource_base_discover = discover_symbolic_dynamics

def discover_symbolic_dynamics(trajectories, time_step, *, random_seed=11, validation_fraction=0.25, **resource_options):
    global _COMPUTE_RUN_STARTED
    previous_start = _COMPUTE_RUN_STARTED
    _COMPUTE_RUN_STARTED = _compute_time.perf_counter()
    _compute_start_budget_watchdog()
    try:
        result = _generic_resource_base_discover(trajectories, time_step, random_seed=int(random_seed), validation_fraction=float(validation_fraction), **resource_options)
        _compute_check_budget()
        return result
    finally:
        _COMPUTE_RUN_STARTED = previous_start
koopman_candidate_flow_challenge_operator_generic = _generic_search_with_fixed_support_refinement
GENERIC_ONLY_ABLATION = False
GENERIC_ONLY_REMOVED_ACTIVE_ROUTES = ('legacy_function_family_proposal_oracle', 'label_free_dual_proposal_oracle')
GENERIC_SYMMETRY_ROUTES_RETAINED = ('signed_coordinate_orbit', 'orthogonal_equivariance_projection')
FINAL_SYNTHESIS_VERSION = 'KOOPMAN-SYMBOLIC'
import contextvars as _contextvars
import itertools as _itertools
_BASE_BUILD_COMMON_DAG_SEED_SOURCE_DESCRIPTORS = build_common_dag_seed_source_descriptors
_BASE_FIT_KOOPMAN_DAG = fit_koopman_dag
_BASE_PROJECT_CANDIDATE_SOURCES = project_candidate_sources
_BASE_CHOOSE_FINAL = choose_final
_FLOW_EVIDENCE_CONTEXT = _contextvars.ContextVar('flow_evidence_context', default=None)

def _stable_product_lstsq(features, targets):
    return np.linalg.lstsq(np.asarray(features, float), np.asarray(targets, float), rcond=1e-10)[0]

def _product_support_evidence(folds, support, output):
    fold_ratios = []
    total_sse = 0.0
    total_rows = 0
    for fold in folds:
        target = np.asarray(fold['target_valid'][:, int(output)], float)
        baseline_sse = float(target @ target)
        if support:
            coefficients = _stable_product_lstsq(fold['product_train'][:, support], fold['target_train'][:, int(output)])
            prediction = fold['product_valid'][:, support] @ coefficients
        else:
            prediction = np.zeros(target.shape[0], float)
        residual = target - prediction
        child_sse = float(residual @ residual)
        total_sse += child_sse
        total_rows += int(target.size)
        fold_ratios.append(child_sse / max(baseline_sse, np.finfo(float).tiny))
    return {'mean_fold_loss_ratio': float(np.mean(fold_ratios)), 'standard_error': float(np.std(fold_ratios, ddof=1) / math.sqrt(len(fold_ratios)) if len(fold_ratios) > 1 else 0.0), 'mse': float(total_sse / max(1, total_rows)), 'fold_loss_ratios': tuple((float(value) for value in fold_ratios))}

def _product_support_description_score(evidence, support_size, candidate_count, independent_trajectories, baseline_mse):
    support_size = int(support_size)
    candidate_count = int(candidate_count)
    independent_trajectories = max(2, int(independent_trajectories))
    multiplicity = 0.0
    if 0 <= support_size <= candidate_count:
        multiplicity = 2.0 * (math.lgamma(candidate_count + 1) - math.lgamma(support_size + 1) - math.lgamma(candidate_count - support_size + 1))
    return float(independent_trajectories * math.log(max(float(evidence['mse']), np.finfo(float).tiny) / max(float(baseline_mse), np.finfo(float).tiny)) + support_size * math.log(independent_trajectories) + multiplicity)

def _anchored_weak_product_output(output, pairs, finite, folds, values_count, resolution_floor):
    output = int(output)
    candidate_indices = np.asarray([index for (index, pair) in enumerate(pairs) if output in pair and bool(finite[index])], int)
    if candidate_indices.size == 0:
        return ([], {'output': output, 'selected_count': 0, 'skipped_reason': 'no_finite_anchored_products'})
    path = []
    maximum_steps = min(int(MAX_ACTIVE_PER_DIM), int(candidate_indices.size))
    for _ in range(maximum_steps):
        local_sse = np.zeros(candidate_indices.size, float)
        total_rows = 0
        for fold in folds:
            product_train = fold['product_train']
            product_valid = fold['product_valid']
            train_target = fold['target_train'][:, output]
            valid_target = fold['target_valid'][:, output]
            if path:
                active_coefficients = _stable_product_lstsq(product_train[:, path], train_target)
                fitting_residual = train_target - product_train[:, path] @ active_coefficients
                active_prediction = product_valid[:, path] @ active_coefficients
            else:
                fitting_residual = train_target.copy()
                active_prediction = np.zeros(valid_target.shape[0])
            candidate_train = product_train[:, candidate_indices]
            candidate_valid = product_valid[:, candidate_indices]
            denominator = np.sum(candidate_train * candidate_train, axis=0)
            valid_denominator = np.isfinite(denominator) & (denominator > 1e-12)
            additions = np.zeros(candidate_indices.size, float)
            additions[valid_denominator] = candidate_train[:, valid_denominator].T @ fitting_residual / denominator[valid_denominator]
            residual = valid_target[:, None] - active_prediction[:, None] - candidate_valid * additions[None, :]
            local_sse += np.sum(residual * residual, axis=0)
            total_rows += int(valid_target.size)
        scores = -local_sse / max(1, total_rows)
        if path:
            occupied = {int(np.flatnonzero(candidate_indices == index)[0]) for index in path if np.any(candidate_indices == index)}
            for local_index in occupied:
                scores[int(local_index)] = -np.inf
        if not np.any(np.isfinite(scores)):
            break
        chosen = int(candidate_indices[int(np.argmax(scores))])
        path.append(chosen)
        current = _product_support_evidence(folds, path, output)
        if float(current['mean_fold_loss_ratio']) <= float(resolution_floor):
            break
    baseline = _product_support_evidence(folds, [], output)
    subset_rows = []
    for subset_size in range(len(path) + 1):
        for subset in _itertools.combinations(path, subset_size):
            support = list(subset)
            evidence = _product_support_evidence(folds, support, output)
            subset_rows.append({'support': support, 'evidence': evidence, 'description_score': _product_support_description_score(evidence, len(support), int(candidate_indices.size), int(values_count), float(baseline['mse']))})
    best_crossfit = min(subset_rows, key=lambda row: (float(row['evidence']['mean_fold_loss_ratio']), float(row['description_score']), len(row['support']), tuple(row['support'])))
    one_se_limit = float(best_crossfit['evidence']['mean_fold_loss_ratio'] + best_crossfit['evidence']['standard_error'])
    resolved = [row for row in subset_rows if float(row['evidence']['mean_fold_loss_ratio']) <= float(resolution_floor)]
    plausible = [row for row in subset_rows if float(row['evidence']['mean_fold_loss_ratio']) <= one_se_limit]
    choice = min(resolved if resolved else plausible, key=lambda row: (len(row['support']), float(row['description_score']), float(row['evidence']['mean_fold_loss_ratio']), tuple(row['support'])))
    selected = list(choice['support'])
    row = {'output': output, 'anchored_candidate_count': int(candidate_indices.size), 'forward_path_count': int(len(path)), 'selected_count': int(len(selected)), 'selected_at_numerical_resolution': bool(resolved), 'mean_fold_loss_ratio': float(choice['evidence']['mean_fold_loss_ratio']), 'one_standard_error_limit': float(one_se_limit)}
    return (selected, row)

def _anchored_parallel_initializer(pairs, finite, folds, values_count, resolution_floor, max_active_per_dim):
    global _ANCHORED_PARALLEL_STATE, _ANCHORED_PARALLEL_NUMERICAL_CONTEXT
    global MAX_ACTIVE_PER_DIM
    _ANCHORED_PARALLEL_STATE = (pairs, finite, folds, int(values_count), float(resolution_floor))
    MAX_ACTIVE_PER_DIM = int(max_active_per_dim)
    try:
        from threadpoolctl import threadpool_limits
        _ANCHORED_PARALLEL_NUMERICAL_CONTEXT = threadpool_limits(limits=1, user_api='blas')
        _ANCHORED_PARALLEL_NUMERICAL_CONTEXT.__enter__()
    except ImportError:
        _ANCHORED_PARALLEL_NUMERICAL_CONTEXT = None

def _anchored_parallel_worker(output):
    if _ANCHORED_PARALLEL_STATE is None:
        raise RuntimeError('anchored parallel worker was not initialized')
    pairs, finite, folds, values_count, resolution_floor = _ANCHORED_PARALLEL_STATE
    return _anchored_weak_product_output(output, pairs, finite, folds, values_count, resolution_floor)

def _deterministic_anchored_output_map(pairs, finite, folds, values_count, resolution_floor, dimension):
    tasks = list(range(int(dimension)))
    workers = _compute_worker_limit(len(tasks))
    payload = {'pairs': pairs, 'finite': finite, 'folds': folds,
               'values_count': int(values_count), 'resolution_floor': float(resolution_floor)}
    results = _compute_ordered_map('anchored', 'anchored_product_output', tasks, payload, workers)
    backend = 'serial' if workers == 1 else 'deterministic_processes'
    if tasks and _COMPUTE_DISPATCH_STATS[-1].get('fallback'):
        backend, workers = 'serial_fallback', 1
    return (results, workers, backend)

def _anchored_rotating_weak_product_front(trajectories, dt, dimension, resource_atoms):
    dimension = int(dimension)
    values = np.asarray(trajectories, float)
    if values.ndim == 2:
        values = values[None, :, :]
    diagnostics = {'triggered': False}
    if dimension <= 0 or values.ndim != 3 or values.shape[0] < 4 or (values.shape[1] < 3) or (values.shape[2] != dimension):
        diagnostics['skipped_reason'] = 'insufficient_trajectory_evidence'
        return ([], diagnostics)
    pairs = []
    products = []
    for left in range(dimension):
        for right in range(left, dimension):
            pairs.append((int(left), int(right)))
            products.append(mul(state(left), state(right)))
    resource_keys = term_key_set(resource_atoms)
    missing_count = sum((term_structural_key(term) not in resource_keys for term in products))
    if missing_count <= 0:
        diagnostics['skipped_reason'] = 'ordinary_product_closure_already_covered'
        return ([], diagnostics)
    diagnostics['triggered'] = True
    base_terms = [const_one('base')] + [state(index, 'base') for index in range(dimension)]
    all_terms = base_terms + products
    base_count = len(base_terms)
    fold_count = min(4, int(values.shape[0]))
    ordering = np.arange(values.shape[0])
    flow_context = _FLOW_EVIDENCE_CONTEXT.get()
    ordering_seed = INTERNAL_VALIDATION_SPLIT_SEED if flow_context is None else int(flow_context.get('seed', INTERNAL_VALIDATION_SPLIT_SEED))
    ordering_rng = np.random.default_rng(ordering_seed + 1)
    ordering_rng.shuffle(ordering)
    heldout_blocks = np.array_split(ordering, fold_count)
    internal_steps = max(1, int(math.ceil(abs(float(dt)) / 0.02)))
    maximum_lag = max(2, min(8, int(32 // internal_steps)))
    folds = []
    used_lags = set()
    for (fold_index, scoring_indices) in enumerate(heldout_blocks):
        fitting_indices = np.concatenate([block for (index, block) in enumerate(heldout_blocks) if index != fold_index])
        (fitting_design, fitting_targets, _, fitting_lags) = _operator_generic_weak_design(all_terms, values[fitting_indices], float(dt), dimension, int(maximum_lag))
        (scoring_design, scoring_targets, _, scoring_lags) = _operator_generic_weak_design(all_terms, values[scoring_indices], float(dt), dimension, int(maximum_lag))
        used_lags.update(fitting_lags)
        used_lags.update(scoring_lags)
        base_train = fitting_design[:, :base_count]
        base_valid = scoring_design[:, :base_count]
        raw_train = fitting_design[:, base_count:]
        raw_valid = scoring_design[:, base_count:]
        base_projection = _stable_product_lstsq(base_train, raw_train)
        product_train = raw_train - base_train @ base_projection
        product_valid = raw_valid - base_valid @ base_projection
        product_scale = np.sqrt(np.mean(product_train * product_train, axis=0))
        finite = np.isfinite(product_scale) & (product_scale > 1e-12)
        product_scale = np.where(finite, product_scale, 1.0)
        product_train = product_train / product_scale[None, :]
        product_valid = product_valid / product_scale[None, :]
        base_coefficients = _stable_product_lstsq(base_train, fitting_targets)
        folds.append({'product_train': product_train, 'product_valid': product_valid, 'target_train': fitting_targets - base_train @ base_coefficients, 'target_valid': scoring_targets - base_valid @ base_coefficients, 'finite': finite})
    finite = np.logical_and.reduce([fold['finite'] for fold in folds])
    resolution_floor = float(_candidate_flow_numerical_evidence_mse_floor(min(0.02, abs(float(dt)))))
    output_results, _, _ = _deterministic_anchored_output_map(pairs, finite, folds, int(values.shape[0]), float(resolution_floor), int(dimension))
    selected_union = set()
    output_rows = []
    for selected, row in output_results:
        selected_union.update(selected)
        output_rows.append(row)
    selected_terms = [products[index] for index in sorted(selected_union)]
    diagnostics.update({'outputs_resolved_at_numerical_floor': int(sum((bool(row.get('selected_at_numerical_resolution', False)) for row in output_rows)))})
    return (selected_terms, diagnostics)

def build_common_dag_seed_source_descriptors(training_windows, dimension, resource_atoms, shallow_resource_atoms):
    context = _FLOW_EVIDENCE_CONTEXT.get()
    if context is None:
        return list(_BASE_BUILD_COMMON_DAG_SEED_SOURCE_DESCRIPTORS(training_windows, dimension, resource_atoms, shallow_resource_atoms))
    ordinary_product_catalog_requirement = int(int(dimension) + int(dimension) * (int(dimension) + 1) // 2)
    if ordinary_product_catalog_requirement <= int(COMMON_PRODUCT_DAG_RESOURCE_CAP):
        return list(_BASE_BUILD_COMMON_DAG_SEED_SOURCE_DESCRIPTORS(training_windows, dimension, resource_atoms, shallow_resource_atoms))
    try:
        (selected, diagnostics) = _anchored_rotating_weak_product_front(context['flow_source'], context['dt'], int(dimension), resource_atoms)
    except Exception as exc:
        selected = []
        diagnostics = {'triggered': True}
    if selected:
        context['repair_term_signature'] = _terms_signature(canonical_candidate_terms(selected, int(dimension)))
        context['repair_all_outputs_resolved'] = bool(int(diagnostics.get('outputs_resolved_at_numerical_floor', 0)) == int(dimension))
        repair_source = (selected, 'resource_generic_anchored_rotating_weak_product_front', None)
        if context['repair_all_outputs_resolved']:
            return [repair_source]
    sources = list(_BASE_BUILD_COMMON_DAG_SEED_SOURCE_DESCRIPTORS(training_windows, dimension, resource_atoms, shallow_resource_atoms))
    if selected:
        sources.append(repair_source)
    return sources

def project_candidate_sources(sources, Xtr, Xva, dt, d):
    context = _FLOW_EVIDENCE_CONTEXT.get()
    signature = context.get('repair_term_signature') if context is not None else None
    resolved = bool(context is not None and context.get('repair_all_outputs_resolved', False) and (signature is not None))
    if resolved:
        matching_sources = [source for source in sources if _terms_signature(canonical_candidate_terms(source[0], int(d))) == signature]
        projected = list(_BASE_PROJECT_CANDIDATE_SOURCES(matching_sources, Xtr, Xva, float(dt), int(d)))
        if projected:
            best = min(projected, key=lambda candidate_row: (float(np.mean(candidate_rhs_window_losses(candidate_row, Xva, float(dt), int(d)))), float(candidate_structural_cost(candidate_row, Xva))))
            losses = candidate_rhs_window_losses(best, Xva, float(dt), int(d))
            loss = float(np.mean(losses)) if losses.size else float('inf')
            resolution = float(_candidate_flow_numerical_evidence_mse_floor(min(0.02, abs(float(dt)))))
            context['repair_candidate'] = best
            context['repair_candidate_snapshot_quadrature_mse'] = loss
            context['repair_candidate_snapshot_resolution_floor'] = resolution
            context['repair_candidate_snapshot_resolved'] = bool(np.isfinite(loss) and loss <= resolution)
            if context['repair_candidate_snapshot_resolved']:
                yield from projected
                return
    yield from _BASE_PROJECT_CANDIDATE_SOURCES(sources, Xtr, Xva, float(dt), int(d))

def choose_final(cands, Xva, dt, d):
    chosen = _BASE_CHOOSE_FINAL(cands, Xva, float(dt), int(d))
    context = _FLOW_EVIDENCE_CONTEXT.get()
    if context is None or not context.get('repair_candidate_snapshot_resolved', False):
        return chosen
    signature = context.get('repair_term_signature')
    repair_rows = [row for row in cands if row is not None and _terms_signature(row.get('terms', ())) == signature]
    if not repair_rows:
        return chosen
    repair = min(repair_rows, key=lambda candidate_row: (float(np.mean(candidate_rhs_window_losses(candidate_row, Xva, float(dt), int(d)))), float(candidate_structural_cost(candidate_row, Xva))))
    return dict(repair)

def fit_koopman_dag(X, dt, seed=11, val_split=0.25, common_dag_resource_tier=None, flow_source=None):
    context = {'flow_source': np.asarray(X if flow_source is None else flow_source, float), 'dt': float(dt), 'seed': int(seed)}
    token = _FLOW_EVIDENCE_CONTEXT.set(context)
    try:
        fit = _BASE_FIT_KOOPMAN_DAG(X, dt, seed=int(seed), val_split=float(val_split), common_dag_resource_tier=common_dag_resource_tier, flow_source=flow_source)
        return fit
    finally:
        _FLOW_EVIDENCE_CONTEXT.reset(token)
FINAL_SYNTHESIS_VERSION = 'KOOPMAN-SYMBOLIC'

def _process_rss_bytes():
    try:
        import psutil
        process = psutil.Process()
        total = int(process.memory_info().rss)
        for child in process.children(recursive=True):
            try:
                total += int(child.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total
    except (ImportError, OSError):
        pass
    try:
        with open('/proc/self/status', 'r', encoding='utf-8') as handle:
            for line in handle:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None

class _TrainingRamMonitor:
    def __init__(self, interval_seconds=0.05):
        self.interval_seconds = float(interval_seconds)
        self.rss_before_bytes = None
        self.rss_after_bytes = None
        self.peak_rss_bytes = None
        self.sample_count = 0
        self._stop = None
        self._thread = None

    def _sample(self):
        value = _process_rss_bytes()
        if value is not None:
            self.sample_count += 1
            if self.peak_rss_bytes is None or value > self.peak_rss_bytes:
                self.peak_rss_bytes = int(value)
        return value

    def _run(self):
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def __enter__(self):
        import threading
        self.rss_before_bytes = self._sample()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.rss_after_bytes = self._sample()
        self._stop.set()
        self._thread.join()
        final_value = self._sample()
        if final_value is not None:
            self.rss_after_bytes = int(final_value)

    def report(self):
        before = self.rss_before_bytes
        after = self.rss_after_bytes
        peak = self.peak_rss_bytes
        increase = None if before is None or peak is None else max(0, int(peak) - int(before))
        to_mib = lambda value: None if value is None else float(value) / (1024.0 * 1024.0)
        return {'measurement': 'process_rss_sampled_during_training', 'sample_interval_seconds': self.interval_seconds, 'sample_count': int(self.sample_count), 'rss_before_bytes': before, 'rss_after_bytes': after, 'peak_rss_bytes': peak, 'peak_increase_bytes': increase, 'rss_before_mib': to_mib(before), 'rss_after_mib': to_mib(after), 'peak_rss_mib': to_mib(peak), 'peak_increase_mib': to_mib(increase)}
import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path




def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


_PROGRESS_STARTED = time.perf_counter()
_PROGRESS_LOCK = threading.RLock()
_PROGRESS_STOP = threading.Event()
_PROGRESS_ACTIVE = {}
_PROGRESS_STATS = defaultdict(lambda: {"calls": 0, "seconds": 0.0, "maximum_seconds": 0.0})
_PROGRESS_SEQUENCE = 0


def _progress_output_path():
    import os as _os
    output = Path(_os.environ.get("KOOPMAN_PROGRESS_DIR") or str(Path.cwd()))
    if "--output" in sys.argv:
        option_index = sys.argv.index("--output")
        if option_index + 1 < len(sys.argv):
            output = Path(sys.argv[option_index + 1]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output / "stage_profile.jsonl"


def _progress_emit(event, **fields):
    row = {"event": str(event), "wall_seconds": float(time.perf_counter() - _PROGRESS_STARTED), **fields}
    text = json.dumps(row, ensure_ascii=False, sort_keys=True)
    with _PROGRESS_LOCK:
        with _progress_output_path().open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")
        print(text, flush=True)


def _progress_enter(label, announce):
    global _PROGRESS_SEQUENCE
    started = time.perf_counter()
    with _PROGRESS_LOCK:
        _PROGRESS_SEQUENCE += 1
        token = int(_PROGRESS_SEQUENCE)
        _PROGRESS_ACTIVE[token] = {
            "label": str(label),
            "started": started,
            "thread": int(threading.get_ident()),
        }
    if announce:
        _progress_emit("stage_start", stage=str(label))
    return token, started


def _progress_leave(token, label, started, announce, status):
    elapsed = float(time.perf_counter() - started)
    with _PROGRESS_LOCK:
        _PROGRESS_ACTIVE.pop(token, None)
        row = _PROGRESS_STATS[str(label)]
        row["calls"] += 1
        row["seconds"] += elapsed
        row["maximum_seconds"] = max(float(row["maximum_seconds"]), elapsed)
    if announce:
        _progress_emit("stage_end", stage=str(label), stage_seconds=elapsed, status=str(status))


def _progress_resource_snapshot():
    try:
        import psutil

        root = psutil.Process()
        processes = [root] + root.children(recursive=True)
        rss = 0
        private = 0
        cpu = 0.0
        live = 0
        for process in processes:
            try:
                memory = process.memory_info()
                cpu_times = process.cpu_times()
                rss += int(memory.rss)
                private += int(getattr(memory, "private", 0))
                cpu += float(cpu_times.user + cpu_times.system)
                live += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        system = psutil.virtual_memory()
        return {
            "process_count": int(live),
            "cpu_seconds": float(cpu),
            "rss_gib": float(rss / 2**30),
            "private_gib": float(private / 2**30),
            "available_system_gib": float(system.available / 2**30),
        }
    except Exception:
        return {}


def _progress_snapshot():
    now = time.perf_counter()
    with _PROGRESS_LOCK:
        active = [
            {
                "stage": str(row["label"]),
                "stage_seconds": float(now - row["started"]),
                "thread": int(row["thread"]),
            }
            for row in _PROGRESS_ACTIVE.values()
        ]
        active.sort(key=lambda row: (-row["stage_seconds"], row["stage"]))
        completed = [
            {
                "stage": str(label),
                "calls": int(row["calls"]),
                "total_seconds": float(row["seconds"]),
                "maximum_seconds": float(row["maximum_seconds"]),
            }
            for label, row in _PROGRESS_STATS.items()
        ]
        completed.sort(key=lambda row: (-row["total_seconds"], row["stage"]))
    return active[:16], completed[:16]


def _progress_heartbeat():
    while not _PROGRESS_STOP.wait(20.0):
        active, completed = _progress_snapshot()
        _progress_emit(
            "heartbeat",
            active=active,
            top_completed=completed,
            resources=_progress_resource_snapshot(),
        )


def _progress_wrap(name, label, announce):
    original = globals().get(name)
    if original is None:
        return
    if inspect.isgeneratorfunction(original):
        @wraps(original)
        def generator_wrapper(*args, **kwargs):
            token, started = _progress_enter(label, announce)
            status = "ok"
            try:
                yield from original(*args, **kwargs)
            except BaseException:
                status = "error"
                raise
            finally:
                _progress_leave(token, label, started, announce, status)
        globals()[name] = generator_wrapper
        return

    @wraps(original)
    def wrapper(*args, **kwargs):
        token, started = _progress_enter(label, announce)
        status = "ok"
        try:
            return original(*args, **kwargs)
        except BaseException:
            status = "error"
            raise
        finally:
            _progress_leave(token, label, started, announce, status)
    globals()[name] = wrapper


def _install_runtime_progress_monitor():
    global _COMPUTE_MONITOR_ENABLED
    _COMPUTE_MONITOR_ENABLED = True
    major = [
        ("fit_koopman_dag", "koopman:fit_total"),
        ("_BASE_FIT_KOOPMAN_DAG", "koopman:base_fit"),
        ("_koopman_fit_core", "koopman:core_search"),
        ("build_resource_bank_pools", "koopman:resource_bank_construction"),
        ("ordered_ranked_sources", "koopman:ranked_source_construction"),
        ("build_common_dag_seed_source_descriptors", "dag:seed_source_construction"),
        ("project_candidate_sources", "dag:candidate_projection"),
        ("_generic_uniform_binary_dag_scalar_profile_candidates", "dag:uniform_binary_affine_profile"),
        ("_operator_generic_parameterized_binary_stage", "dag:parameterized_binary_stage"),
        ("generic_compositional_data_frontier", "dag:compositional_frontier"),
        ("generic_depth_two_joint_sources", "dag:depth_two_joint_sources"),
        ("collect_candidate_variants", "dag:candidate_variant_collection"),
        ("_generic_search_with_fixed_support_refinement", "selection:flow_refinement_pipeline"),
        ("koopman_candidate_flow_challenge_operator_generic", "selection:flow_challenge"),
        ("_generic_incremental_multievidence_selection", "selection:incremental_multievidence"),
        ("_generic_boundary_joint_support_candidates", "selection:boundary_joint_support"),
        ("_joint_challenge", "selection:joint_witness_challenge"),
        ("_guard_structural_switch", "selection:structural_switch_guard"),
        ("_signed_orbit_challenge", "symmetry:signed_orbit_challenge"),
        ("_backward_delete", "selection:dense_backward_delete"),
        ("_numerically_closed_same_support_refit", "flow:same_support_refit"),
        ("winner_anchored_evidence_challenge", "selection:pareto_multiknee_challenge"),
        ("choose_public_stage_final", "selection:public_stage_final"),
        ("choose_final", "selection:choose_final"),
        ("build_fit_result", "export:build_fit_result"),
    ]
    detailed = [
        ("_candidate_weak_integral_validation_bic", "flow:weak_integral_validation"),
        ("_candidate_flow_refit_score_item", "flow:fit_then_heldout_score"),
        ("_latent_block_candidate_flow_fit", "flow:continuous_parameter_fit"),
        ("_latent_block_candidate_flow_score", "flow:heldout_latent_state_score"),
        ("_generic_fixed_support_internal_parameter_refinement", "dag:fixed_support_parameter_refinement"),
        ("optimize_generic_crossfit_topology", "dag:continuous_topology_parameters"),
        ("_anchored_rotating_weak_product_front", "dag:anchored_product_front"),
        ("_operator_generic_parameterized_binary_roots", "dag:parameterized_binary_roots"),
        ("_operator_generic_evidence_complexity_pareto", "selection:evidence_complexity_pareto"),
        ("_operator_generic_scalar_leaf_parameterization", "dag:scalar_leaf_parameterization"),
    ]
    for name, label in major:
        _progress_wrap(name, label, True)
    for name, label in detailed:
        _progress_wrap(name, label, False)

    map_original = globals().get("_deterministic_affine_parallel_map")
    if map_original is not None:
        @wraps(map_original)
        def map_wrapper(mode, tasks, payload, minimum_parallel_tasks=4):
            tasks = list(tasks)
            label = "parallel_dispatch:" + str(mode)
            token, started = _progress_enter(label, False)
            status = "ok"
            _progress_emit("stage_start", stage=label, task_count=len(tasks), minimum_parallel_tasks=int(minimum_parallel_tasks))
            try:
                return map_original(mode, tasks, payload, minimum_parallel_tasks=minimum_parallel_tasks)
            except BaseException:
                status = "error"
                raise
            finally:
                _progress_leave(token, label, started, False, status)
                _progress_emit("stage_end", stage=label, stage_seconds=float(time.perf_counter() - started), status=status, task_count=len(tasks))
        globals()["_deterministic_affine_parallel_map"] = map_wrapper

    batches_original = globals().get("_deterministic_affine_parallel_batches")
    if batches_original is not None:
        @wraps(batches_original)
        def batches_wrapper(mode, task_batches, payload, minimum_parallel_tasks=2, batch_result_transform=None):
            batches = [tuple(batch) for batch in task_batches]
            label = "parallel_batches:" + str(mode)
            token, started = _progress_enter(label, False)
            status = "ok"
            task_count = int(sum(len(batch) for batch in batches))
            completed_tasks = 0
            _progress_emit(
                "stage_start",
                stage=label,
                batch_count=len(batches),
                task_count=task_count,
                maximum_batch_size=max((len(batch) for batch in batches), default=0),
                minimum_parallel_tasks=int(minimum_parallel_tasks),
            )
            try:
                iterator = batches_original(
                    mode,
                    batches,
                    payload,
                    minimum_parallel_tasks=minimum_parallel_tasks,
                    batch_result_transform=batch_result_transform,
                )
                for batch_index, result in enumerate(iterator, start=1):
                    completed_tasks += len(batches[batch_index - 1])
                    _progress_emit(
                        "batch_progress",
                        stage=label,
                        completed_batches=batch_index,
                        total_batches=len(batches),
                        completed_tasks=completed_tasks,
                        total_tasks=task_count,
                        stage_seconds=float(time.perf_counter() - started),
                    )
                    yield result
            except BaseException:
                status = "error"
                raise
            finally:
                _progress_leave(token, label, started, False, status)
                _progress_emit(
                    "stage_end",
                    stage=label,
                    stage_seconds=float(time.perf_counter() - started),
                    status=status,
                    completed_tasks=completed_tasks,
                    total_tasks=task_count,
                )
        globals()["_deterministic_affine_parallel_batches"] = batches_wrapper
import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import anndata as ad
import matplotlib
from scipy.interpolate import RegularGridInterpolator
from sklearn.neighbors import NearestNeighbors

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def finite_float(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def process_rss_bytes():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except (ImportError, OSError):
        return None


class TrainingRamMonitor:
    def __init__(self, interval_seconds: float = 0.05):
        self.interval_seconds = float(interval_seconds)
        self.rss_before_bytes = None
        self.rss_after_bytes = None
        self.peak_rss_bytes = None
        self.sample_count = 0
        self._stop = None
        self._thread = None

    def _sample(self):
        value = process_rss_bytes()
        if value is not None:
            self.sample_count += 1
            if self.peak_rss_bytes is None or value > self.peak_rss_bytes:
                self.peak_rss_bytes = int(value)
        return value

    def _run(self):
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def __enter__(self):
        import threading
        self.rss_before_bytes = self._sample()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.rss_after_bytes = self._sample()
        self._stop.set()
        self._thread.join()
        final_value = self._sample()
        if final_value is not None:
            self.rss_after_bytes = int(final_value)

    def report(self):
        before = self.rss_before_bytes
        after = self.rss_after_bytes
        peak = self.peak_rss_bytes
        increase = None if before is None or peak is None else max(0, int(peak) - int(before))
        to_mib = lambda value: None if value is None else float(value) / (1024.0 * 1024.0)
        return {
            "measurement": "process_rss_sampled_during_training",
            "sample_interval_seconds": self.interval_seconds,
            "sample_count": int(self.sample_count),
            "rss_before_bytes": before,
            "rss_after_bytes": after,
            "peak_rss_bytes": peak,
            "peak_increase_bytes": increase,
            "rss_before_mib": to_mib(before),
            "rss_after_mib": to_mib(after),
            "peak_rss_mib": to_mib(peak),
            "peak_increase_mib": to_mib(increase),
        }


def model_validation_error(result) -> float:
    value = getattr(result, "validation_error", None)
    diagnostics = getattr(result, "diagnostics", {}) or {}
    if value is None:
        for key in ("snapshot_quadrature_mse", "validation_semigroup_mse", "one_step_mse"):
            if diagnostics.get(key) is not None:
                value = diagnostics[key]
                break
    return float(value) if value is not None else float("nan")


def model_test_error(engine, result, test: np.ndarray, dt: float) -> float:
    value = getattr(result, "test_error", None)
    if value is not None:
        return float(value)
    scorer = getattr(engine, "candidate_rhs_window_losses", None)
    if not callable(scorer):
        return float("nan")
    coefficients = np.asarray(result.coefficient_matrix, float)
    losses = np.asarray(scorer({"terms": list(result.terms), "C": coefficients}, np.asarray(test, float), float(dt), int(coefficients.shape[1])), float)
    return float(np.mean(losses)) if losses.size else float("inf")


def load_engine(path: Path):
    return sys.modules[__name__]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sampling_indices(t: np.ndarray, rate: int) -> np.ndarray:
    intervals = int(t.size - 1)
    if intervals % int(rate) != 0:
        raise ValueError(f"rate={rate} must divide the original {intervals} intervals")
    stride = intervals // int(rate)
    indices = np.arange(0, t.size, stride, dtype=int)
    if indices[-1] != t.size - 1:
        indices = np.r_[indices, t.size - 1]
    return indices


def term_names(result) -> list[str]:
    return [str(getattr(term, "name", term)) for term in result.terms]


def save_model_export(path: Path, result, metadata: dict, validation_error: float, test_error: float) -> None:
    coefficients = np.asarray(result.coefficient_matrix, float)
    payload = {
        **metadata,
        "dt": finite_float(result.time_step),
        "equations": list(result.equations),
        "terms": term_names(result),
        "coefficients": coefficients.tolist(),
        "active_terms": list(result.active_terms),
        "validation_error": finite_float(validation_error),
        "test_error": finite_float(test_error),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def rk4_advance(engine, result, states: np.ndarray, dt: float, max_step: float = 0.02) -> np.ndarray:
    steps = max(1, int(math.ceil(abs(float(dt)) / float(max_step))))
    h = float(dt) / float(steps)
    values = np.asarray(states, float).copy()
    for _ in range(steps):
        k1 = engine.predict_derivatives(result, values)
        k2 = engine.predict_derivatives(result, values + 0.5 * h * k1)
        k3 = engine.predict_derivatives(result, values + 0.5 * h * k2)
        k4 = engine.predict_derivatives(result, values + h * k3)
        values = values + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("non-finite state during RK4 validation")
    return values


def normalized_state_error(predicted: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    error = np.asarray(predicted, float) - np.asarray(truth, float)
    center = np.asarray(truth, float) - np.mean(truth, axis=tuple(range(truth.ndim - 1)), keepdims=True)
    sse = float(np.sum(error * error))
    sst = float(np.sum(center * center))
    nmse = sse / max(sst, np.finfo(float).tiny)
    return nmse, math.sqrt(nmse)


def evaluate_model(engine, result, test: np.ndarray, dt: float, max_step: float = 0.02) -> dict:
    current = test[:, :-1, :].reshape(-1, test.shape[-1])
    truth_next = test[:, 1:, :].reshape(-1, test.shape[-1])
    predicted_next = rk4_advance(engine, result, current, dt, max_step=max_step)
    one_nmse, one_nrmse = normalized_state_error(predicted_next, truth_next)
    update_true = truth_next - current
    update_pred = predicted_next - current
    update_sse = float(np.sum((update_pred - update_true) ** 2))
    persistence_sse = float(np.sum(update_true ** 2))
    denom = np.linalg.norm(update_true, axis=1) * np.linalg.norm(update_pred, axis=1)
    valid = denom > np.finfo(float).tiny
    cosines = np.sum(update_true[valid] * update_pred[valid], axis=1) / denom[valid]

    rollout = [np.asarray(test[:, 0, :], float)]
    state = rollout[0]
    for _ in range(1, test.shape[1]):
        state = rk4_advance(engine, result, state, dt, max_step=max_step)
        rollout.append(state)
    rollout = np.stack(rollout, axis=1)
    rollout_nmse, rollout_nrmse = normalized_state_error(rollout, test)
    final_error = rollout[:, -1, :] - test[:, -1, :]
    final_change = test[:, -1, :] - test[:, 0, :]
    final_relative_rmse = math.sqrt(float(np.sum(final_error ** 2)) / max(float(np.sum(final_change ** 2)), np.finfo(float).tiny))
    return {
        "rk4_max_internal_step": float(max_step),
        "rk4_substeps_per_interval": max(1, int(math.ceil(abs(float(dt)) / float(max_step)))),
        "one_step_state_nmse": one_nmse,
        "one_step_state_nrmse": one_nrmse,
        "one_step_update_gain_over_persistence": 1.0 - update_sse / max(persistence_sse, np.finfo(float).tiny),
        "one_step_update_cosine_mean": float(np.mean(cosines)) if cosines.size else None,
        "rollout_state_nmse": rollout_nmse,
        "rollout_state_nrmse": rollout_nrmse,
        "final_state_relative_rmse": final_relative_rmse,
    }


def project_velocity_to_umap(states: np.ndarray, embedding: np.ndarray, velocity: np.ndarray, state_scale: np.ndarray, neighbors: int = 30) -> np.ndarray:
    states_scaled = states / state_scale
    velocity_scaled = velocity / state_scale
    count = states.shape[0]
    k = min(max(5, int(neighbors)) + 1, count)
    model = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1).fit(states_scaled)
    distances, indices = model.kneighbors(states_scaled)
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    delta_state = states_scaled[indices] - states_scaled[:, None, :]
    delta_embedding = embedding[indices] - embedding[:, None, :]
    delta_norm = np.linalg.norm(delta_state, axis=2)
    speed = np.linalg.norm(velocity_scaled, axis=1)
    denominator = delta_norm * speed[:, None]
    cosine = np.divide(
        np.einsum("nkd,nd->nk", delta_state, velocity_scaled),
        denominator,
        out=np.zeros_like(delta_norm),
        where=denominator > np.finfo(float).tiny,
    )
    sigma = np.maximum(np.median(distances, axis=1, keepdims=True), np.finfo(float).tiny)
    spatial = np.exp(-np.square(distances / sigma))
    directed = spatial * np.exp(4.0 * np.clip(cosine, -1.0, 1.0))
    baseline_mean = np.sum(spatial[:, :, None] * delta_embedding, axis=1) / np.maximum(np.sum(spatial, axis=1, keepdims=True), np.finfo(float).tiny)
    directed_mean = np.sum(directed[:, :, None] * delta_embedding, axis=1) / np.maximum(np.sum(directed, axis=1, keepdims=True), np.finfo(float).tiny)
    positive = speed[speed > np.finfo(float).tiny]
    reference = float(np.median(positive)) if positive.size else 1.0
    magnitude = np.clip(speed / max(reference, np.finfo(float).tiny), 0.0, 4.0)
    projected = (directed_mean - baseline_mean) * magnitude[:, None]
    projected[speed <= np.finfo(float).tiny] = 0.0
    projected[~np.isfinite(projected)] = 0.0
    return projected


def common_grid(embedding: np.ndarray, resolution: int = 72):
    lower = np.quantile(embedding, 0.005, axis=0)
    upper = np.quantile(embedding, 0.995, axis=0)
    margin = 0.06 * np.maximum(upper - lower, 1.0)
    lower = lower - margin
    upper = upper + margin
    gx = np.linspace(lower[0], upper[0], int(resolution))
    gy = np.linspace(lower[1], upper[1], int(resolution))
    return gx, gy


def farthest_seeds(embedding: np.ndarray, count: int = 72) -> np.ndarray:
    points = np.asarray(embedding, float)
    center = np.mean(points, axis=0)
    first = int(np.argmin(np.sum((points - center) ** 2, axis=1)))
    chosen = [first]
    minimum = np.sum((points - points[first]) ** 2, axis=1)
    for _ in range(1, min(int(count), points.shape[0])):
        index = int(np.argmax(minimum))
        chosen.append(index)
        minimum = np.minimum(minimum, np.sum((points - points[index]) ** 2, axis=1))
    return points[np.asarray(chosen, dtype=int)]


def interpolate_grid(embedding: np.ndarray, velocity: np.ndarray, gx: np.ndarray, gy: np.ndarray, neighbors: int = 40):
    xx, yy = np.meshgrid(gx, gy)
    targets = np.column_stack([xx.ravel(), yy.ravel()])
    k = min(max(5, int(neighbors)), embedding.shape[0])
    model = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1).fit(embedding)
    distances, indices = model.kneighbors(targets)
    sigma = np.maximum(np.median(distances, axis=1, keepdims=True), np.finfo(float).tiny)
    weights = np.exp(-np.square(distances / sigma))
    values = np.sum(weights[:, :, None] * velocity[indices], axis=1) / np.maximum(np.sum(weights, axis=1, keepdims=True), np.finfo(float).tiny)
    values[~np.isfinite(values)] = 0.0
    return values[:, 0].reshape(yy.shape), values[:, 1].reshape(yy.shape)


def integrate_streamline(seed: np.ndarray, gx: np.ndarray, gy: np.ndarray, u: np.ndarray, v: np.ndarray, direction: float, steps: int, step_length: float) -> np.ndarray:
    interp_u = RegularGridInterpolator((gy, gx), u, bounds_error=False, fill_value=np.nan)
    interp_v = RegularGridInterpolator((gy, gx), v, bounds_error=False, fill_value=np.nan)
    point = np.asarray(seed, float).copy()
    path = [point.copy()]
    for _ in range(int(steps)):
        query = np.array([[point[1], point[0]]])
        vector = np.array([float(interp_u(query)[0]), float(interp_v(query)[0])])
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 1e-12:
            break
        midpoint = point + 0.5 * float(direction) * float(step_length) * vector / norm
        mid_query = np.array([[midpoint[1], midpoint[0]]])
        mid_vector = np.array([float(interp_u(mid_query)[0]), float(interp_v(mid_query)[0])])
        mid_norm = float(np.linalg.norm(mid_vector))
        if not np.isfinite(mid_norm) or mid_norm <= 1e-12:
            break
        candidate = point + float(direction) * float(step_length) * mid_vector / mid_norm
        if candidate[0] < gx[0] or candidate[0] > gx[-1] or candidate[1] < gy[0] or candidate[1] > gy[-1]:
            break
        if len(path) > 20 and np.linalg.norm(candidate - path[-20]) < 0.5 * step_length:
            path.append(candidate)
            break
        point = candidate
        path.append(point.copy())
    return np.asarray(path)


def draw_fixed_streamlines(ax, gx: np.ndarray, gy: np.ndarray, u: np.ndarray, v: np.ndarray, seeds: np.ndarray, color: str = "black") -> int:
    diagonal = math.hypot(float(gx[-1] - gx[0]), float(gy[-1] - gy[0]))
    step_length = 0.006 * diagonal
    drawn = 0
    for seed in seeds:
        backward = integrate_streamline(seed, gx, gy, u, v, -1.0, 120, step_length)
        forward = integrate_streamline(seed, gx, gy, u, v, 1.0, 120, step_length)
        path = np.vstack([backward[:0:-1], forward])
        if path.shape[0] < 2:
            ax.plot(seed[0], seed[1], marker=".", ms=1.5, color=color, alpha=0.8, zorder=3)
            drawn += 1
            continue
        ax.plot(path[:, 0], path[:, 1], color=color, lw=0.65, alpha=0.78, zorder=3)
        arrow_index = min(path.shape[0] - 1, max(1, int(0.62 * path.shape[0])))
        ax.annotate(
            "",
            xy=path[arrow_index],
            xytext=path[arrow_index - 1],
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.55, "mutation_scale": 6.5},
            zorder=4,
        )
        drawn += 1
    return drawn


def plot_rate(path: Path, embedding: np.ndarray, ptime: np.ndarray, gx: np.ndarray, gy: np.ndarray, u: np.ndarray, v: np.ndarray, seeds: np.ndarray, title: str) -> int:
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=ptime, cmap="viridis", vmin=0.0, vmax=1.0, s=9.0, alpha=0.8, linewidths=0, rasterized=True, zorder=1)
    count = draw_fixed_streamlines(ax, gx, gy, u, v, seeds)
    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("Pseudotime")
    ax.set_title(title)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xlim(gx[0], gx[-1])
    ax.set_ylim(gy[0], gy[-1])
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return count


def plot_comparison(path: Path, rate_rows: list[dict], grid_fields: dict, gx: np.ndarray, gy: np.ndarray, seeds: np.ndarray) -> None:
    fig, axes = plt.subplots(1, len(rate_rows), figsize=(5.0 * len(rate_rows), 4.7), sharex=True, sharey=True)
    if len(rate_rows) == 1:
        axes = [axes]
    scatter = None
    for ax, row in zip(axes, rate_rows):
        rate = int(row["sampling_rate"])
        field = grid_fields[rate]
        scatter = ax.scatter(field["embedding"][:, 0], field["embedding"][:, 1], c=field["ptime"], cmap="viridis", vmin=0.0, vmax=1.0, s=6.0, alpha=0.78, linewidths=0, rasterized=True, zorder=1)
        draw_fixed_streamlines(ax, gx, gy, field["u"], field["v"], seeds)
        ax.set_title(f"rate={rate}, dt={row['dt']:.4g}\n{row['background_cells']} cells, {len(seeds)} streams")
        ax.set_xlabel("UMAP 1")
        ax.set_xlim(gx[0], gx[-1])
        ax.set_ylim(gy[0], gy[-1])
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("UMAP 2")
    colorbar = fig.colorbar(scatter, ax=list(axes), fraction=0.018, pad=0.015)
    colorbar.set_label("Pseudotime")
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.11, top=0.89, wspace=0.06)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(path: Path, rows: list[dict]) -> None:
    ordered = sorted(rows, key=lambda row: int(row["sampling_rate"]), reverse=True)
    rates = np.array([row["sampling_rate"] for row in ordered], int)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    axes[0, 0].plot(rates, [row["one_step_state_nrmse"] for row in ordered], "o-", label="one-step")
    axes[0, 0].plot(rates, [row["rollout_state_nrmse"] for row in ordered], "s-", label="full rollout")
    axes[0, 0].set_ylabel("state NRMSE")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].plot(rates, [row["one_step_update_gain_over_persistence"] for row in ordered], "o-")
    axes[0, 1].axhline(0.0, color="0.5", lw=0.8)
    axes[0, 1].set_ylabel("gain over persistence")
    axes[1, 0].plot(rates, [row["test_error"] for row in ordered], "o-")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylabel("independent test error")
    axes[1, 1].plot(rates, [row["nonzero_coefficients"] for row in ordered], "o-", label="nonzero coefficients")
    axes[1, 1].set_ylabel("nonzero coefficients")
    for ax in axes.ravel():
        ax.set_xlabel("samples per unit time")
        ax.set_xticks(rates)
        ax.invert_xaxis()
        ax.grid(alpha=0.25)
    fig.suptitle("Sampling-rate robustness of the identified symbolic field")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: list[dict], engine_hash: str, train_indices: np.ndarray, test_indices: np.ndarray, input_checks: dict, fit_config: dict, split_seed: int) -> None:
    lines = [
        "# Symbolic identification of developmental rollouts at multiple sampling rates",
        "",
        "## Data and methods",
        "",
        "- rollout: 51 trajectories x 31 time points x 50 PCA state dimensions.",
        "- h5ad: 3025 original cells; use the original `X_pca`, `X_UMAP`, `ptime` and `time`.",
        f"- Integrity: maximum absolute discrepancy between rollout initial states and indexed h5ad states is {input_checks['initial_state_max_abs_error']:.3g}.",
        f"- Fixed split: 41 training trajectories and 10 independent test trajectories; outer split seed={split_seed}; training indices `{train_indices.tolist()}`; test indices `{test_indices.tolist()}`.",
        f"- All sampling rates use the same trajectory split and algorithm hyperparameters: `{json.dumps(fit_config, ensure_ascii=False, sort_keys=True)}`.",
        "- Endpoint validation starts from true states and uses RK4 with an internal step no larger than 0.02; full rollouts use the same integration limit.",
        "- Visualizations use the original UMAP coordinates. Background cells are restricted to the time slices visible at each sampling rate. All figures share coordinates, a 72x72 vector grid and the same 72 streamline seeds.",
        f"- Algorithm file SHA256: `{engine_hash}`.",
        "",
        "## Quantitative results",
        "",
        "| rate | dt | Time points | Background cells | Nonzero coefficients | Zero equations | Validation error | Independent test error | One-step NRMSE | rollout NRMSE | Gain over persistence | Training time (s) | Peak RAM (MiB) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        peak_ram = "NA" if row["ram_peak_rss_mib"] is None else f"{row['ram_peak_rss_mib']:.1f}"
        lines.append(
            f"| {row['sampling_rate']} | {row['dt']:.6g} | {row['time_points']} | {row['background_cells']} | {row['nonzero_coefficients']} | {row['zero_equations']} | {row['validation_error']:.4g} | {row['test_error']:.4g} | {row['one_step_state_nrmse']:.4g} | {row['rollout_state_nrmse']:.4g} | {row['one_step_update_gain_over_persistence']:.4g} | {row['fit_seconds']:.1f} | {peak_ram} |"
        )
    lines += [
        "",
        "`gain over persistence > 0` means that the symbolic field predicts the next state better than holding the current state fixed; a negative value means it does not exceed this baseline.",
        "",
        "## Files",
        "",
        "- `figures/sampling_rate_streamlines_comparison.png`: comparable streamlines for all sampling rates.",
        "- `figures/sampling_rate_metrics.png`: error and sparsity versus sampling rate.",
        "- `figures/streamlines_rate_*.png`: individual 300 dpi figures for each sampling rate.",
        "- `exports/koopman_out_rate_*.json`: equations, complete term tables and coefficient matrices.",
        "- `equations/equations_rate_*.txt`: readable equations for all 50 state dimensions.",
        "- `summary.csv`: complete numerical results for each sampling rate.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Identify and visualize the biological rollout at multiple sampling rates.")
    parser.add_argument("--rollout", type=Path, default=Path(__file__).resolve().with_name("rollout30.npz"), help="Neural-ODE rollout NPZ file.")
    parser.add_argument("--h5ad", type=Path, default=Path(__file__).resolve().with_name("hspc_30.h5ad"), help="H5AD file containing X_pca, X_UMAP, ptime and time.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "biodev_koopman_results30", help="Output directory.")
    parser.add_argument("--rates", type=str, default="30", help="Comma-separated sampling rates (default: 30,15,10,6,5).")
    parser.add_argument("--seed", type=int, default=11, help="Algorithm seed for the internal validation split (default: 11).")
    parser.add_argument("--split-seed", type=int, default=1234567, help="Seed for the fixed 41/10 train-test trajectory split.")
    parser.add_argument("--validation-fraction", type=float, default=0.25, help="Training-trajectory fraction reserved for model selection (default: 0.25).")
    parser.add_argument("--resource-tier", type=int, default=1, help="Expression-search budget; 1 is fastest and larger values search more candidates (biological default: 1).")
    parser.add_argument("--max-active-per-dim", "--max-active", dest="max_active_per_dim", type=int, default=9, help="Maximum retained terms in each output equation (default: 9).")
    parser.add_argument("--mdl-complexity-weight", type=float, default=0.01, help="Structural-complexity multiplier in MDL selection (biological starting value: 0.01).")
    parser.add_argument("--min-heldout-improvement-fraction", type=float, default=0.8, help="Minimum fraction of validation trajectories on which a challenger is no worse; at least one must strictly improve (default: 0.8).")
    parser.add_argument("--export-coef-rel-floor", type=float, default=0.005, help="Relative threshold for removing negligible exported coefficients (default: 0.005).")
    parser.add_argument("--structure-switch-delta-bic", type=float, default=1.0, help="Minimum BIC improvement required to change symbolic structure (biological starting value: 1.0).")
    parser.add_argument("--parallel-workers", "--workers", dest="parallel_workers", type=int, default=48, help="Maximum workers shared by thread and process pools; 1 disables parallel execution (default: 48).")
    parser.add_argument("--force", action="store_true", help="Ignore compatible cached fits and refit every rate.")
    args = parser.parse_args()

    globals()["_COMPUTE_WORKFLOW_WORKERS"] = int(args.parallel_workers)

    fit_config = {
        "random_seed": int(args.seed),
        "validation_fraction": float(args.validation_fraction),
        "max_active_per_dim": int(args.max_active_per_dim),
        "common_dag_resource_tier": int(args.resource_tier),
        "mdl_complexity_weight": float(args.mdl_complexity_weight),
        "min_heldout_improvement_fraction": float(args.min_heldout_improvement_fraction),
        "export_coef_rel_floor": float(args.export_coef_rel_floor),
        "structure_switch_delta_bic": float(args.structure_switch_delta_bic),
        "parallel_workers": int(args.parallel_workers),
    }

    output = args.output.resolve()
    models_dir = output / "models"
    exports_dir = output / "exports"
    equations_dir = output / "equations"
    fields_dir = output / "fields"
    figures_dir = output / "figures"
    for directory in (output, models_dir, exports_dir, equations_dir, fields_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    engine_path = Path(__file__).resolve()
    engine = load_engine(engine_path)
    engine_hash = sha256(engine_path)
    if args.force:
        engine.configure_parallel_batch_checkpoint(None, None)
    else:
        engine.configure_parallel_batch_checkpoint(output / ".batch_checkpoints", engine_hash)
    with np.load(args.rollout, allow_pickle=False) as archive:
        trajectories = np.asarray(archive["X_rollout"], float)
        t = np.asarray(archive["t"], float)
        initial = np.asarray(archive["X0"], float)
        initial_indices = np.asarray(archive["init_indices"], int)

    adata = ad.read_h5ad(args.h5ad, backed="r")
    state_all = np.asarray(adata.obsm["X_pca"], float)
    umap_all = np.asarray(adata.obsm["X_UMAP"], float)[:, :2]
    ptime_all = np.asarray(adata.obs["ptime"], float)
    cell_time = np.asarray(adata.obs["time"], float)
    cell_count = int(adata.n_obs)
    adata.file.close()

    initial_error = float(np.max(np.abs(initial - state_all[initial_indices])))
    if initial_error > 1e-6:
        raise ValueError(f"rollout X0 does not match h5ad X_pca: max error={initial_error}")
    if trajectories.shape != (51, 31, 50):
        raise ValueError(f"unexpected rollout shape: {trajectories.shape}")

    split_rng = np.random.default_rng(args.split_seed)
    order = split_rng.permutation(trajectories.shape[0])
    train_indices = order[:41]
    test_indices = order[41:]
    rates = [int(value.strip()) for value in args.rates.split(",") if value.strip()]
    gx, gy = common_grid(umap_all, resolution=72)
    seeds = farthest_seeds(umap_all, count=72)
    state_scale = np.std(state_all, axis=0)
    state_scale[state_scale < 1e-8] = 1.0
    rows = []
    grid_fields = {}

    for rate in rates:
        selected = sampling_indices(t, rate)
        selected_times = t[selected]
        dt = float(np.median(np.diff(selected_times)))
        train = trajectories[train_indices][:, selected, :]
        test = trajectories[test_indices][:, selected, :]
        print(json.dumps({"event": "rate_start", "sampling_rate": rate, "dt": dt, "time_points": int(selected.size)}, ensure_ascii=False), flush=True)
        model_path = models_dir / f"rate_{rate:02d}_tier_{args.resource_tier}.pkl"
        cached = None
        if model_path.exists() and not args.force:
            with model_path.open("rb") as handle:
                cached = pickle.load(handle)
            if cached.get("engine_sha256") != engine_hash or cached.get("selected_indices") != selected.tolist() or cached.get("fit_config") != fit_config or "training_ram" not in cached:
                cached = None
        if cached is None:
            with TrainingRamMonitor() as ram_monitor:
                start = time.perf_counter()
                result = engine.discover_symbolic_dynamics(
                    train,
                    dt,
                    independent_test_trajectories=test,
                    **fit_config,
                )
                fit_seconds = float(time.perf_counter() - start)
            training_ram = ram_monitor.report()
            with model_path.open("wb") as handle:
                pickle.dump({"engine_sha256": engine_hash, "selected_indices": selected.tolist(), "fit_config": fit_config, "fit_seconds": fit_seconds, "training_ram": training_ram, "result": result}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            result = cached["result"]
            fit_seconds = float(cached["fit_seconds"])
            training_ram = dict(cached["training_ram"])

        metrics = evaluate_model(engine, result, test, dt, max_step=0.02)
        coefficients = np.asarray(result.coefficient_matrix, float)
        validation_error = model_validation_error(result)
        test_error = model_test_error(engine, result, test, dt)
        nonzero_by_output = np.sum(np.abs(coefficients) > 0.0, axis=0)
        zero_equations = int(np.sum(nonzero_by_output == 0))
        cell_mask = np.any(np.isclose(cell_time[:, None], selected_times[None, :], atol=2e-7, rtol=0.0), axis=1)
        background_indices = np.flatnonzero(cell_mask)
        background_state = state_all[background_indices]
        background_umap = umap_all[background_indices]
        background_ptime = ptime_all[background_indices]
        high_velocity = engine.predict_derivatives(result, background_state)
        projected_velocity = project_velocity_to_umap(background_state, background_umap, high_velocity, state_scale, neighbors=30)
        u, v = interpolate_grid(background_umap, projected_velocity, gx, gy, neighbors=40)
        field_path = fields_dir / f"field_rate_{rate:02d}.npz"
        np.savez_compressed(
            field_path,
            background_indices=background_indices,
            selected_indices=selected,
            selected_times=selected_times,
            gx=gx,
            gy=gy,
            u=u,
            v=v,
            streamline_seeds=seeds,
        )
        rendered = plot_rate(
            figures_dir / f"streamlines_rate_{rate:02d}.png",
            background_umap,
            background_ptime,
            gx,
            gy,
            u,
            v,
            seeds,
            f"Symbolic field: rate={rate}, dt={dt:.4g}\n{background_indices.size} background cells; {seeds.shape[0]} fixed streamlines",
        )
        metadata = {
            "sampling_rate": rate,
            "selected_time_indices": selected.tolist(),
            "selected_times": selected_times.tolist(),
            "train_trajectory_indices": train_indices.tolist(),
            "test_trajectory_indices": test_indices.tolist(),
            "engine_sha256": engine_hash,
            "hyperparameters": fit_config,
            "outer_split_seed": int(args.split_seed),
            "training_seconds": fit_seconds,
            "ram_memory": training_ram,
        }
        save_model_export(exports_dir / f"koopman_out_rate_{rate:02d}.json", result, metadata, validation_error, test_error)
        (equations_dir / f"equations_rate_{rate:02d}.txt").write_text("\n".join(result.equations) + "\n", encoding="utf-8")
        row = {
            "sampling_rate": rate,
            "resource_tier": int(args.resource_tier),
            "mdl_complexity_weight": float(args.mdl_complexity_weight),
            "min_heldout_improvement_fraction": float(args.min_heldout_improvement_fraction),
            "max_active_per_dim": int(args.max_active_per_dim),
            "dt": dt,
            "time_points": int(selected.size),
            "background_cells": int(background_indices.size),
            "train_trajectories": int(train.shape[0]),
            "test_trajectories": int(test.shape[0]),
            "candidate_terms": int(coefficients.shape[0]),
            "active_global_terms": int(len(result.active_terms)),
            "nonzero_coefficients": int(np.count_nonzero(coefficients)),
            "active_per_output_min": int(np.min(nonzero_by_output)),
            "active_per_output_median": float(np.median(nonzero_by_output)),
            "active_per_output_max": int(np.max(nonzero_by_output)),
            "zero_equations": zero_equations,
            "validation_error": validation_error,
            "test_error": test_error,
            **metrics,
            "fixed_streamline_seeds": int(seeds.shape[0]),
            "rendered_streamlines": int(rendered),
            "fit_seconds": fit_seconds,
            "training_seconds": fit_seconds,
            "ram_rss_before_mib": training_ram.get("rss_before_mib"),
            "ram_rss_after_mib": training_ram.get("rss_after_mib"),
            "ram_peak_rss_mib": training_ram.get("peak_rss_mib"),
            "ram_peak_increase_mib": training_ram.get("peak_increase_mib"),
        }
        rows.append(row)
        grid_fields[rate] = {"embedding": background_umap, "ptime": background_ptime, "u": u, "v": v}
        write_summary_csv(output / "summary.partial.csv", rows)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    write_summary_csv(output / "summary.csv", rows)
    plot_comparison(figures_dir / "sampling_rate_streamlines_comparison.png", rows, grid_fields, gx, gy, seeds)
    plot_metrics(figures_dir / "sampling_rate_metrics.png", rows)
    input_checks = {
        "rollout_shape": list(trajectories.shape),
        "h5ad_cells": cell_count,
        "h5ad_state_dimensions": int(state_all.shape[1]),
        "initial_state_max_abs_error": initial_error,
    }
    manifest = {
        "rollout": str(args.rollout.resolve()),
        "h5ad": str(args.h5ad.resolve()),
        "engine": str(engine_path),
        "engine_sha256": engine_hash,
        "rates": rates,
        "hyperparameters": fit_config,
        "outer_split_seed": int(args.split_seed),
        "train_indices": train_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "input_checks": input_checks,
        "fixed_grid_resolution": [int(gy.size), int(gx.size)],
        "fixed_streamline_seed_count": int(seeds.shape[0]),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output / "REPORT.md", rows, engine_hash, train_indices, test_indices, input_checks, fit_config, args.split_seed)


def run_biological_pipeline():
    _install_runtime_progress_monitor()
    script_path = Path(__file__).resolve()
    configured_workers = None
    for option in ("--parallel-workers", "--workers"):
        if option in sys.argv:
            option_index = sys.argv.index(option)
            if option_index + 1 < len(sys.argv):
                configured_workers = int(sys.argv[option_index + 1])
                break
    if configured_workers is None:
        configured_workers = 48
    _progress_emit(
        "profile_start",
        argv=sys.argv[1:],
        script_path=str(script_path),
        script_sha256=sha256(script_path),
        configured_workers=int(configured_workers),
        logical_cpu_count=os.cpu_count(),
        python_version=sys.version.split()[0],
        pid=os.getpid(),
    )
    monitor = threading.Thread(target=_progress_heartbeat, name="koopman-stage-heartbeat", daemon=True)
    monitor.start()
    status = "ok"
    try:
        main()
    except SystemExit as error:
        if error.code not in (None, 0):
            status = "error"
        raise
    except BaseException:
        status = "error"
        raise
    finally:
        _PROGRESS_STOP.set()
        monitor.join(timeout=2.0)
        active, completed = _progress_snapshot()
        _progress_emit(
            "profile_end",
            status=status,
            active=active,
            top_completed=completed,
            resources=_progress_resource_snapshot(),
        )


if __name__ == "__main__":
    run_biological_pipeline()
