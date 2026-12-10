"""Versioned, non-pickle SEEK model serialization. Display equations are not executable models.

Float64 values use Python hexadecimal literals for exact binary round trips.
The evaluator implements Term.eval and the public predictor's finite-value policy,
without algebraic simplification or reconstruction from rounded term names.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

SCHEMA = 'seek-native-dag-v1'
SEMANTICS = dict(eps_hex=float(1e-8).hex(), unary_clip=60.0, exp_clip=25.0,
                 denominator_floor=0.0001, root_nonfinite='zero', rhs_nonfinite='zero')
ARITY = {'const': 0, 'c': 1, 'x': 1, 'add': 2, 'mul': 2, 'div': 2,
         **{op: 1 for op in ('sin', 'cos', 'tanh', 'abs', 'exp', 'logabs', 'sqrtabs')}}


def _hex(value):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError('Non-finite model constant/coefficient')
    return value.hex()


def _float(text):
    if not isinstance(text, str):
        raise ValueError('Expected a hexadecimal float64 string')
    value = float.fromhex(text)
    if not np.isfinite(value) or value.hex() != text:
        raise ValueError('Expected a finite canonical hexadecimal float64 string')
    return value


def serialize_result(result, source_path=None):
    """Serialize actual Term objects, preserving order and all nested constants."""
    coefficients = np.asarray(result.coefficient_matrix, dtype=np.float64)
    if coefficients.ndim != 2 or coefficients.shape[0] != len(result.terms) or coefficients.shape[1] < 1:
        raise ValueError('Term/coefficient dimensions differ')
    nodes, seen, visiting = [], {}, set()

    def visit(term):
        key = id(term)
        if key in visiting:
            raise ValueError('Cyclic expression graph')
        if key in seen:
            return seen[key]
        if not all(hasattr(term, name) for name in ('op', 'children', 'name', 'support', 'complexity', 'role')):
            raise TypeError('Unsupported term; refusing rounded-name reconstruction')
        op = term.op
        if op not in ARITY or len(term.children) != ARITY[op]:
            raise ValueError('Unsupported native operation or arity: ' + str(op))
        visiting.add(key)
        if op == 'x':
            child = term.children[0]
            if not isinstance(child, (int, np.integer)) or isinstance(child, (bool, np.bool_)):
                raise ValueError('State index must be an integer')
            args = [int(child)]
        elif op == 'c':
            args = [_hex(term.children[0])]
        else:
            args = [visit(child) for child in term.children]
        index = len(nodes)
        nodes.append(dict(op=op, args=args, name=str(term.name), support=[int(i) for i in term.support],
                          complexity=int(term.complexity), role=str(term.role)))
        seen[key] = index
        visiting.remove(key)
        return index

    roots = [visit(term) for term in result.terms]
    model = dict(schema=SCHEMA, state_dimension=int(coefficients.shape[1]),
                 time_step_hex=_hex(result.time_step), semantics=SEMANTICS.copy(), nodes=nodes,
                 roots=roots, coefficient_hex=[[_hex(c) for c in row] for row in coefficients])
    if source_path is not None:
        model['producer_source_sha256'] = hashlib.sha256(Path(source_path).read_bytes()).hexdigest()
    NativeModel(model)  # Fail closed before publishing an unsupported model.
    return model


class NativeModel:
    def __init__(self, payload):
        if not isinstance(payload, dict) or payload.get('schema') != SCHEMA:
            raise ValueError('Unsupported SEEK executable-model schema')
        if payload.get('semantics') != SEMANTICS:
            raise ValueError('Unsupported SEEK primitive semantics')
        self.dimension = payload.get('state_dimension')
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError('Invalid state dimension')
        self.time_step = _float(payload['time_step_hex'])
        if self.time_step <= 0:
            raise ValueError('Invalid time step')
        self.nodes, self.roots = payload['nodes'], payload['roots']
        if not isinstance(self.nodes, list) or not isinstance(self.roots, list):
            raise ValueError('Invalid graph lists')
        for index, node in enumerate(self.nodes):
            op, args = node['op'], node['args']
            if op not in ARITY or not isinstance(args, list) or len(args) != ARITY[op]:
                raise ValueError('Invalid node operation or arity')
            if op == 'x':
                if type(args[0]) is not int or not 0 <= args[0] < self.dimension:
                    raise ValueError('State index outside autonomous model dimension')
            elif op == 'c':
                _float(args[0])
            elif any(type(i) is not int or not 0 <= i < index for i in args):
                raise ValueError('Graph must be acyclic and ordered child-first')
        if any(type(i) is not int or not 0 <= i < len(self.nodes) for i in self.roots):
            raise ValueError('Invalid root index')
        rows = payload['coefficient_hex']
        if not isinstance(rows, list) or len(rows) != len(self.roots) or any(
                not isinstance(row, list) or len(row) != self.dimension for row in rows):
            raise ValueError('Coefficient dimensions differ from graph')
        self.coefficients = np.asarray([[_float(c) for c in row] for row in rows], float).reshape(-1, self.dimension)
        self.payload = payload

    def predict_derivatives(self, states):
        x = np.asarray(states, dtype=float)
        if x.ndim < 1 or x.shape[-1] != self.dimension or not np.isfinite(x).all():
            raise ValueError('Expected finite states with the model dimension')
        flat = x.reshape(-1, self.dimension)
        values = []
        eps = _float(SEMANTICS['eps_hex'])
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            for node in self.nodes:
                op, args = node['op'], node['args']
                if op == 'const': value = np.ones(len(flat))
                elif op == 'c': value = np.ones(len(flat)) * _float(args[0])
                elif op == 'x': value = flat[:, args[0]]
                elif op == 'add': value = values[args[0]] + values[args[1]]
                elif op == 'mul': value = values[args[0]] * values[args[1]]
                elif op == 'div':
                    den = values[args[1]]
                    den = np.where(np.abs(den) < 0.0001, np.sign(den + 1e-30) * 0.0001, den)
                    value = values[args[0]] / den
                else:
                    z = values[args[0]]
                    zc = np.clip(z, -60.0, 60.0)
                    if op == 'sin': value = np.sin(zc)
                    elif op == 'cos': value = np.cos(zc)
                    elif op == 'tanh': value = np.tanh(zc)
                    elif op == 'abs': value = np.sqrt(z * z + eps)
                    elif op == 'exp': value = np.exp(np.clip(z, -25.0, 25.0))
                    elif op == 'logabs': value = np.log(np.sqrt(z * z + eps) + 0.0001)
                    elif op == 'sqrtabs': value = np.sqrt(np.sqrt(z * z + eps) + eps)
                values.append(value)
            features = np.column_stack([values[i] for i in self.roots]) if self.roots else np.empty((len(flat), 0))
            features[~np.isfinite(features)] = 0.0  # Same policy as _public_eval_term.
            rhs = features @ self.coefficients
            rhs[~np.isfinite(rhs)] = 0.0  # Same policy as _public_rhs_from_result.
        return rhs.reshape(x.shape)

    def __call__(self, t, x):
        x = np.asarray(x, float)
        if x.shape != (self.dimension,):
            raise ValueError('State dimension differs from model')
        # RK4 may encounter nonfinite intermediate states before its final-step
        # failure check. Propagate failure as NaN, as the legacy equation model
        # does, so one failed trajectory is recorded as infinity, not a job error.
        if not np.isfinite(x).all():
            return np.full(self.dimension, np.nan)
        return self.predict_derivatives(x)


def load_native_model(payload_or_path, dimension=None):
    if isinstance(payload_or_path, (str, Path)):
        payload = json.loads(Path(payload_or_path).read_text(encoding='utf-8'))
    else:
        payload = payload_or_path
    model = NativeModel(payload.get('executable_model', payload))
    if dimension is not None and model.dimension != dimension:
        raise ValueError('Requested dimension differs from native model')
    return model


def formal_equations(payload):
    """Full-precision formal RHS for reading/SymPy complexity, not protected execution.

    Include every nonzero coefficient. Primitive numerical guards remain defined
    by the native schema, as in Term.eval; the JSON graph is authoritative.
    """
    model = load_native_model(payload)
    expressions = []
    for node in model.nodes:
        op, args = node['op'], node['args']
        if op == 'const': value = '1'
        elif op == 'c': value = format(_float(args[0]), '.17g')
        elif op == 'x': value = f'x{args[0]+1}'
        elif op in ('add','mul','div'):
            symbol = {'add': '+', 'mul': '*', 'div': '/'}[op]
            value = f'({expressions[args[0]]}){symbol}({expressions[args[1]]})'
        else: value = f'{op}({expressions[args[0]]})'
        expressions.append(value)
    equations = []
    for j in range(model.dimension):
        parts = [f'({format(float(model.coefficients[i,j]), ".17g")})*({expressions[root]})'
                 for i, root in enumerate(model.roots) if model.coefficients[i,j] != 0]
        equations.append(f'dx{j+1}/dt = ' + (' + '.join(parts) if parts else '0'))
    return equations


def roundtrip_check(result, states, native_predict, source_path=None):
    """Use fitting inputs only; validation never consults held-out errors."""
    graph = serialize_result(result, source_path)
    decoded = json.loads(json.dumps(graph, allow_nan=False))
    expected = native_predict(result, states)
    actual = load_native_model(decoded).predict_derivatives(states)
    equal = bool(np.array_equal(expected, actual))
    if not equal:
        raise RuntimeError('Native serialization changed model predictions')
    return graph, dict(passed=True, derivative_array_equal=equal,
                       max_absolute_derivative_error=float(np.max(np.abs(actual - expected))),
                       checked_state_count=int(np.asarray(states).reshape(-1, graph['state_dimension']).shape[0]),
                       input_source='fitting_inputs_only', historical_model_reconstructed=False)
