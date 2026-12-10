#!/usr/bin/env python3
"""EQL-L0 baseline with trajectory-level validation, as in SINDy and WSINDy.

The MDBench EQL architecture, optimizer, and operator libraries are retained.
Each candidate is fitted on training trajectories and selected using validation
RK4 rollout MSE plus expression-tree complexity. The selected configuration is
refitted on all input trajectories. The saved final MSE is a post-refit
diagnostic, not an independent test-set result.

Supply the model-development trajectories through --data. Held-out testing and
cross-method comparison are performed separately.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
try:
    import resource
except ImportError:  # Windows; Linux servers provide resource.
    resource = None
import sys
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

# This is the same process-level setting used in MDBench's regressor.py.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import findiff
import jax
from flax import linen as nn
from jax import lax, random, tree_util
from jax import numpy as jnp
import numpy as np
import optax
import scipy
import sympy as sp
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score


# The MDBench derivative helper is embedded so this EQL baseline can run as a
# self-contained file rather than importing project-local modules.


def estimate_time_derivative(time_grid: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Apply MDBench's second-order finite-difference derivative convention."""
    time_grid = np.asarray(time_grid)
    state = np.asarray(state)
    if time_grid.ndim != 1:
        raise ValueError(f"time_grid must be one-dimensional, got {time_grid.shape}.")
    if state.ndim < 1 or state.shape[0] != len(time_grid):
        raise ValueError(
            "state must have time as its first axis and match time_grid; "
            f"received {state.shape} and {time_grid.shape}."
        )
    if len(time_grid) < 3:
        raise ValueError("At least three time points are required for MDBench differences.")
    time_steps = np.diff(time_grid)
    if not np.allclose(time_steps, time_steps[0]) or time_steps[0] == 0:
        raise ValueError("MDBench finite differences require a uniform, nonzero time step.")
    return np.asarray(findiff.FinDiff(0, time_steps[0].item())(state))


# ---------------------------------------------------------------------------
# MDBench EQL-L0 core: custom_functions.py, l0_dense.py, utils.py,
# symbolic.py, sy_utils.py, np_utils.py, eqlearner.py, est.py, regressor.py.
# ---------------------------------------------------------------------------


def identity(x):
    return x


def div(x, y):
    return x / (jnp.abs(y) + 1e-5)


def sqrt_jax(x):
    return jnp.sqrt(jnp.abs(x) + 1e-8)


def sqrt_sy(x):
    return sp.sqrt(sp.Abs(x))


def log_jax(x):
    return jnp.log(jnp.abs(x) + 1e-8)


def log_sy(x):
    return sp.log(abs(x))


def square(x):
    return x * x


def cube(x):
    return x * x * x


f_dict_jax = {
    "sin": (jnp.sin, 1),
    "cos": (jnp.cos, 1),
    "id": (identity, 1),
    "mul": (jnp.multiply, 2),
    "div": (div, 2),
    "sqrt": (sqrt_jax, 1),
    "exp": (jnp.exp, 1),
    "log": (log_jax, 1),
    "square": (square, 1),
    "cube": (cube, 1),
}


def dress_funs(functions):
    return [f_dict_jax[function] for function in functions]


def get_indices(
    functions: List[Tuple[Callable, int]]
) -> Tuple[List[int], List[List[int]]]:
    unary_indices = []
    binary_indices = []
    index = 0
    for _, arity in functions:
        if arity == 1:
            unary_indices.append(index)
            index += 1
        elif arity == 2:
            binary_indices.append([index, index + 1])
            index += 2
        else:
            raise KeyError
    return unary_indices, binary_indices


def get_una_bin_funs(functions):
    functions = dress_funs(functions)
    unary_indices, binary_indices = get_indices(functions)
    unary_functions = [
        (function, index)
        for function, index in zip(
            (function for function, arity in functions if arity == 1), unary_indices
        )
    ]
    binary_functions = [
        (function, index)
        for function, index in zip(
            (function for function, arity in functions if arity == 2), binary_indices
        )
    ]
    return unary_functions, binary_functions


limit_a, limit_b, epsilon = -0.1, 1.1, 1e-6


def init_qz_loga(drop_rate, stddev=1e-2, dtype: Any = jnp.float_) -> Callable:
    mean = jnp.log(1 - drop_rate) - jnp.log(drop_rate)

    def init(key, shape, dtype=jnp.float_):
        return random.normal(key, shape, dtype) * stddev + mean

    return init


def hard_tanh(x):
    return jnp.where(x > 1, 1, jnp.where(x < 0, 0, x))


class L0Dense(nn.Module):
    features: int
    drop_rate: float = 0.5
    temperature: float = 2.0 / 3.0
    kernel_init: Callable = nn.initializers.lecun_normal()
    bias_init: Callable = nn.initializers.zeros

    def quantile_concrete(self, x, qz_loga):
        y = nn.sigmoid((jnp.log(x) - jnp.log(1 - x) + qz_loga) / self.temperature)
        return y * (limit_b - limit_a) + limit_a

    def cdf_qz(self, x):
        qz_loga = self.variables["params"]["qz_loga"]
        xn = (x - limit_a) / (limit_b - limit_a)
        logits = jnp.log(xn) - jnp.log(1 - xn)
        return lax.clamp(
            epsilon, nn.sigmoid(logits * self.temperature - qz_loga), 1.0 - epsilon
        )

    def l0_reg(self):
        return jnp.sum(1 - self.cdf_qz(0))

    @staticmethod
    def deterministic_mask(qz_loga):
        pi = nn.sigmoid(qz_loga)
        return hard_tanh(pi * (limit_b - limit_a) + limit_a)

    def sample_mask(self, qz_loga, rng):
        shape = qz_loga.shape
        values = random.uniform(rng, shape, minval=epsilon, maxval=1.0 - epsilon)
        return hard_tanh(self.quantile_concrete(values, qz_loga))

    @nn.compact
    def __call__(self, inputs, deterministic: Optional[bool] = False):
        kernel = self.param(
            "kernel", self.kernel_init, (inputs.shape[-1], self.features)
        )
        qz_loga = self.param(
            "qz_loga", init_qz_loga(self.drop_rate), kernel.shape
        )

        if deterministic:
            kernel = kernel * self.deterministic_mask(qz_loga)
        else:
            kernel = kernel * self.sample_mask(qz_loga, self.make_rng("l0"))

        output = lax.dot_general(
            inputs,
            kernel,
            (((inputs.ndim - 1,), (0,)), ((), ())),
        )
        bias = self.param("bias", self.bias_init, (self.features,))
        return output + bias


class EQLLayer(nn.Module):
    functions: List[str]
    use_l0: bool = False
    drop_rate: Optional[float] = 0.5
    temperature: float = 2.0 / 3.0

    def setup(self, **kwargs):
        self.jax_functions = [f_dict_jax[function] for function in self.functions]
        self.number_of_vars = sum(arity for _, arity in self.jax_functions)
        self.number_of_functions = len(self.functions)
        self.unary_indices, self.binary_indices = get_indices(self.jax_functions)
        self.unary_funcs = [
            (function, index)
            for function, index in zip(
                (function for function, arity in self.jax_functions if arity == 1),
                self.unary_indices,
            )
        ]
        self.binary_funcs = [
            (function, index)
            for function, index in zip(
                (function for function, arity in self.jax_functions if arity == 2),
                self.binary_indices,
            )
        ]
        self.num_unary_funcs = len(self.unary_funcs)
        self.num_binary_funcs = len(self.binary_funcs)
        self.features = self.num_unary_funcs + 2 * self.num_binary_funcs
        if self.use_l0:
            self.linear_layer = L0Dense(
                self.features, self.drop_rate, self.temperature
            )
        else:
            self.linear_layer = nn.Dense(self.features)

    def l0_reg(self):
        if self.use_l0:
            return self.linear_layer.l0_reg()
        raise Exception("Not using L0 reg")

    def __call__(self, inputs, deterministic=False):
        if self.use_l0:
            z = self.linear_layer(inputs, deterministic)
        else:
            z = self.linear_layer(inputs)

        unary_stack = jnp.stack(
            [function(z[..., index]) for function, index in self.unary_funcs], -1
        )
        if self.binary_funcs:
            binary_stack = jnp.stack(
                [
                    function(z[..., index[0]], z[..., index[1]])
                    for function, index in self.binary_funcs
                ],
                -1,
            )
            return jnp.concatenate((unary_stack, binary_stack), -1)
        return unary_stack


class EQLNetwork(nn.Module):
    n_layers: int
    functions: List
    features: int
    use_l0: Optional[bool] = None
    drop_rate: Optional[float] = 0.5
    temperature: float = 2.0 / 3.0

    def setup(self):
        if not isinstance(self.functions[0], List):
            function_lists = [self.functions] * self.n_layers
        else:
            function_lists = self.functions
        self.layers = [
            EQLLayer(
                function_lists[index], self.use_l0, self.drop_rate, self.temperature
            )
            for index in range(self.n_layers)
        ]
        if self.use_l0:
            self.last = L0Dense(self.features, self.drop_rate, self.temperature)
        else:
            self.last = nn.Dense(self.features)

    def l0_reg(self):
        total = 0.0
        for layer in self.layers:
            total += layer.l0_reg()
        return total + self.last.l0_reg()

    def __call__(self, inputs, deterministic: Optional[bool] = None):
        values = inputs
        if self.use_l0:
            for layer in self.layers:
                values = layer(values, deterministic)
            return self.last(values, deterministic)
        for layer in self.layers:
            values = layer(values)
        return self.last(values)


f_dict_sy = {
    jnp.sin: sp.sin,
    jnp.cos: sp.cos,
    identity: sp.Id,
    jnp.multiply: sp.Symbol.__mul__,
    div: sp.Symbol.__truediv__,
    jnp.exp: sp.exp,
    sqrt_jax: sqrt_sy,
    log_jax: log_sy,
    square: square,
    cube: cube,
}


def get_symbolic_expr_layer(weights, bias, functions, var_name="x"):
    in_features = weights.shape[0]
    out_features = weights.shape[1]
    unary_functions, binary_functions = get_una_bin_funs(functions)
    input_symbols = sp.symbols(f"{var_name}:{in_features}")
    affine_terms = []
    for index in range(out_features):
        output = 0
        for input_index in range(in_features):
            output += input_symbols[input_index] * weights[input_index, index].item()
        if bias is not None:
            output += bias[index].item()
            affine_terms.append(output)

    outputs = [
        f_dict_sy[function](affine_terms[index])
        for function, index in unary_functions
    ]
    outputs.extend(
        f_dict_sy[function](affine_terms[index[0]], affine_terms[index[1]])
        for function, index in binary_functions
    )
    return outputs


def get_weight_bias(layer, use_l0=False):
    kernel = layer["kernel"]
    bias = layer["bias"]
    if use_l0:
        mask = L0Dense.deterministic_mask(layer["qz_loga"])
        return mask * kernel, bias
    return kernel, bias


def get_symbolic_expr(params, functions, use_l0=False):
    # This preserves MDBench's parameter traversal and symbolic reconstruction.
    last, *hidden = params["params"].values()
    if not isinstance(functions[0], List):
        functions = [functions] * len(hidden)

    expressions = get_symbolic_expr_layer(
        *get_weight_bias(hidden[0]["linear_layer"], use_l0), functions[0]
    )
    for index in range(1, len(hidden)):
        layer_expressions = get_symbolic_expr_layer(
            *get_weight_bias(hidden[index]["linear_layer"], use_l0),
            functions[index],
            var_name="b",
        )
        expressions = [
            expression.subs(
                {f"b{symbol_index}": expressions[symbol_index] for symbol_index in range(len(expressions))}
            )
            for expression in layer_expressions
        ]

    # ``last`` is also an L0Dense layer when use_l0=True, so symbolic export
    # must apply its deterministic mask just like the hidden layers.
    weights, bias = get_weight_bias(last, use_l0)
    outputs = []
    for output_index in range(weights.shape[1]):
        output = 0
        for input_index in range(weights.shape[0]):
            output += expressions[input_index] * weights[input_index, output_index].item()
        if bias is not None:
            output += bias[output_index].item()
        outputs.append(output)
    return outputs


def complexity(expression):
    return sum(1 for _ in sp.preorder_traversal(expression))


def simplicity(expression):
    if expression.is_number:
        return -10.0
    return round(-0.3 * np.log(max(complexity(expression), 5) / 120), 1)


def round_floats(expression):
    replacements = {}
    for value in sp.preorder_traversal(expression):
        if isinstance(value, sp.Float):
            if abs(value) < 1e-10:
                replacements[value] = sp.Integer(0)
            else:
                replacements[value] = sp.Float(round(value, 3), 3)
    # Replacing each coefficient with ``subs`` repeatedly rebuilds deep EQL
    # expressions and becomes prohibitively slow for polynomial layers >= 3.
    return expression.xreplace(replacements) if replacements else expression


def flatten(params, dtype=np.float64):
    leaves, tree = tree_util.tree_flatten(params)
    shapes = [leaf.shape for leaf in leaves]
    vector = np.concatenate([leaf.ravel() for leaf in leaves]).astype(dtype)
    return (tree, shapes), vector


def unflatten(specification, vector):
    tree, shapes = specification
    sizes = [int(np.prod(shape)) for shape in shapes]
    leaves_flat = np.split(vector, np.cumsum(sizes)[:-1])
    leaves = [leaf.reshape(shape) for leaf, shape in zip(leaves_flat, shapes)]
    return tree_util.tree_unflatten(tree, leaves)


class EQL(BaseEstimator, RegressorMixin):
    """Unchanged MDBench sklearn-style EQL estimator, using hard-concrete L0."""

    def __init__(
        self,
        n_layers=1,
        functions="id;mul",
        n_iter=100,
        drop_rate=0.5,
        reg=1e-3,
        random_state=None,
        do_bfgs=True,
    ):
        self.n_layers = n_layers
        self.functions = functions
        self.n_iter = n_iter
        self.drop_rate = drop_rate
        self.reg = reg
        self.random_state = random_state
        self.do_bfgs = do_bfgs

    def fit(self, X, y):
        self._equation_cache: tuple[sp.Expr, ...] | None = None
        if np.iscomplex(X).any():
            raise ValueError("Complex data not supported")
        self.n_features_in_ = X.shape[-1]
        X = X.astype(float)
        y = y.astype(float)
        out_features = 1 if y.ndim == 1 else y.shape[-1]

        self._fn_list = self.functions.split(";")
        self._eql = EQLNetwork(
            n_layers=self.n_layers,
            functions=self._fn_list,
            features=out_features,
            use_l0=True,
            drop_rate=self.drop_rate,
        )

        def l0_fn(params, key):
            return self._eql.apply(params, rngs={"l0": key}, method=self._eql.l0_reg)

        def mse_fn(params, key):
            def err(x, target):
                prediction = self._eql.apply(params, x, rngs={"l0": key})
                return (prediction - target) ** 2

            return jnp.mean(jax.vmap(err)(X, y))

        l0_fn = jax.jit(l0_fn)
        mse_fn = jax.jit(mse_fn)

        def loss(params, key):
            return mse_fn(params, key) + self.reg * l0_fn(params, key)

        loss_grad_fn = jax.jit(jax.value_and_grad(loss))
        if self.random_state is None:
            self.random_state = np.random.randint(0, 9999)

        key = random.PRNGKey(self.random_state)
        key, parameter_key, l0_key = random.split(key, 3)
        params = self._eql.init({"params": parameter_key, "l0": l0_key}, X)
        optimizer = optax.adam(learning_rate=1e-2)
        optimizer_state = optimizer.init(params)

        for _ in range(self.n_iter):
            key, _ = random.split(key)
            _, gradients = loss_grad_fn(params, key)
            updates, optimizer_state = optimizer.update(gradients, optimizer_state)
            params = optax.apply_updates(params, updates)

        if self.do_bfgs:
            specification, flat_params = flatten(params)

            def numpy_loss(flattened_params, bfgs_key):
                rebuilt_params = unflatten(specification, flattened_params)
                value, gradient = loss_grad_fn(rebuilt_params, bfgs_key)
                _, flat_gradient = flatten(gradient)
                return value, np.array(flat_gradient)

            optimum, _, _ = scipy.optimize.fmin_l_bfgs_b(
                numpy_loss,
                args=[key],
                x0=np.array(flat_params),
                maxfun=50,
                factr=1,
                m=20,
                pgtol=1e-14,
            )
            self._params = unflatten(specification, optimum)
        else:
            self._params = params
        return self

    def get_score(self, X, y, params):
        prediction = jnp.nan_to_num(self._eql.apply(params, X, deterministic=True))
        try:
            scores = np.array([simplicity(expression) for expression in self.get_eqn()])
        except TypeError:
            scores = -999.0
        return r2_score(prediction, y) + np.clip(np.mean(scores), a_min=0.0, a_max=10.0)

    def predict(self, X):
        return self._eql.apply(self._params, X, deterministic=True)

    def score(self, X, y):
        return self.get_score(X, y, self._params)

    def get_eqn(self):
        if self._equation_cache is None:
            symbolic = get_symbolic_expr(self._params, self._fn_list, use_l0=True)
            self._equation_cache = tuple(
                round_floats(expression) for expression in symbolic
            )
        # Callers receive an independent list and cannot mutate the cache.
        return list(self._equation_cache)


# Exact MDBench EQL function libraries from
# mdbench/algorithms/sr/eql/regressor.py. Repetition deliberately allocates
# multiple EQL units of one type and is part of the original configuration.
MDBENCH_FUNCTION_LIBRARY_1 = (
    "id;mul;cos;sin;exp;square;sqrt;id;mul;cos;sin;exp;square;sqrt;log"
)
MDBENCH_FUNCTION_LIBRARY_2 = (
    "id;mul;cos;div;sqrt;cos;sin;div;mul;mul;cos;id;log"
)
MDBENCH_OPERATOR_SET = frozenset(
    {"id", "mul", "cos", "sin", "exp", "square", "sqrt", "log", "div"}
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Dataset-specific parameter grid and defaults around the MDBench EQL core."""

    name: str
    default_data: Path
    default_dt: float
    default_outdir: Path
    default_state_names: tuple[str, ...]
    hyperparameter_grid: dict[str, tuple[Any, ...]]
    allowed_operators: frozenset[str]
    single_run_n_iter: int
    single_run_reg: float
    single_run_n_layers: int
    single_run_functions: str


hyper_params = {
    "n_iter": (10_000,),
    "reg": (1e-4, 1e-3, 1e-2, 5e-2),
    "n_layers": (1, 2),
    "functions": (
        MDBENCH_FUNCTION_LIBRARY_1,
        MDBENCH_FUNCTION_LIBRARY_2,
    ),
}


# Direct execution of this shared module uses the Pendulum defaults below.
# The other real-system entry points pass their own ExperimentConfig to main().
DEFAULT_EXPERIMENT_CONFIG = ExperimentConfig(
    name="Pendulum",
    default_data=Path("data/pendulum_dt0.1.npy"),
    default_dt=0.1,
    default_outdir=Path("results/EQL-MDBench"),
    default_state_names=("theta", "omega"),
    hyperparameter_grid=hyper_params,
    allowed_operators=MDBENCH_OPERATOR_SET,
    single_run_n_iter=10_000,
    single_run_reg=1e-3,
    single_run_n_layers=1,
    single_run_functions=MDBENCH_FUNCTION_LIBRARY_1,
)


class Estimator:
    def __init__(
        self, symbol_names=None, target_names=None, random_state=42, **kwargs
    ):
        self.symbol_names = symbol_names
        self.target_names = target_names
        self.kwargs = kwargs
        self.model = EQL(random_state=random_state, **self.kwargs)

    def fit(self, t_train, X_train, Y_train):
        # MDBench's original EQL adapter accepts t_train but regresses X -> Y.
        self.model.fit(X_train, Y_train)

    def predict(self, t_test, X_test):
        return np.array(self.model.predict(X_test))

    def to_str(self):
        equations = self.model.get_eqn()
        rendered = []
        for index in range(len(equations)):
            target_name = self.target_names[index]
            equation = f"{target_name}_t = {equations[index]}"
            equation = equation.replace(f"x_{{{index}}}", self.symbol_names[index])
            rendered.append(equation)
        return "\n".join(rendered)

    def complexity(self):
        return sum(
            1
            for equation in self.model.get_eqn()
            for _ in sp.preorder_traversal(equation)
        )


# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FitResources:
    """Wall time and process RSS snapshots observed while fitting one EQL model."""

    duration_seconds: float
    start_rss_bytes: int | None
    end_rss_bytes: int | None
    process_peak_rss_bytes: int | None

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "duration_seconds": self.duration_seconds,
            "start_rss_bytes": self.start_rss_bytes,
            "end_rss_bytes": self.end_rss_bytes,
            "rss_delta_bytes": (
                None
                if self.start_rss_bytes is None or self.end_rss_bytes is None
                else self.end_rss_bytes - self.start_rss_bytes
            ),
            "process_peak_rss_bytes": self.process_peak_rss_bytes,
            "start_rss_mib": mib(self.start_rss_bytes),
            "end_rss_mib": mib(self.end_rss_bytes),
            "rss_delta_mib": (
                None
                if self.start_rss_bytes is None or self.end_rss_bytes is None
                else mib(self.end_rss_bytes - self.start_rss_bytes)
            ),
            "process_peak_rss_mib": mib(self.process_peak_rss_bytes),
        }




def load_trajectories(path: Path) -> np.ndarray:
    """Load canonical (N, T, d) state trajectories, accepting one (T, d) path."""
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    trajectories = np.asarray(np.load(path), dtype=np.float64)
    if trajectories.ndim == 2:
        trajectories = trajectories[None, ...]
    if trajectories.ndim != 3 or trajectories.shape[1] < 5:
        raise ValueError(
            "Expected at least five samples in canonical shape (N, T, d), or "
            f"one trajectory with shape (T, d); got {trajectories.shape}."
        )
    if not np.all(np.isfinite(trajectories)):
        raise ValueError("Input trajectories contain non-finite values.")
    return trajectories




def trajectory_derivatives(
    trajectories: Sequence[np.ndarray], dt: float
) -> list[np.ndarray]:
    return [
        estimate_time_derivative(
            np.arange(len(trajectory), dtype=np.float64) * dt,
            trajectory,
        )
        for trajectory in trajectories
    ]




def model_kwargs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "n_iter": args.n_iter,
        "reg": args.reg,
        "n_layers": args.n_layers,
        "functions": args.functions,
    }


def build_estimator(
    args: argparse.Namespace, model_kwargs: dict[str, Any]
) -> Estimator:
    return Estimator(
        symbol_names=args.state_names,
        target_names=args.state_names,
        random_state=args.seed,
        drop_rate=args.drop_rate,
        do_bfgs=not args.no_bfgs,
        **model_kwargs,
    )


def synchronize_jax(value: Any) -> None:
    """Synchronize asynchronous JAX device work before recording wall time."""
    tree_util.tree_map(
        lambda leaf: (
            leaf.block_until_ready()
            if hasattr(leaf, "block_until_ready")
            else leaf
        ),
        value,
    )


def fit_estimator(
    args: argparse.Namespace,
    model_kwargs: dict[str, Any],
    x: np.ndarray,
    derivative: np.ndarray,
) -> tuple[Estimator, FitResources]:
    """Fit one EQL model and measure the saved model's training resources."""
    start_rss_bytes = current_rss_bytes()
    start = time.perf_counter()
    estimator = build_estimator(args, model_kwargs)
    estimator.fit(np.arange(len(x)) * args.dt, x, derivative)
    synchronize_jax(estimator.model._params)
    return estimator, FitResources(
        duration_seconds=time.perf_counter() - start,
        start_rss_bytes=start_rss_bytes,
        end_rss_bytes=current_rss_bytes(),
        process_peak_rss_bytes=peak_rss_bytes(),
    )




def named_equations(model: EQL, state_names: Sequence[str]) -> list[sp.Expr]:
    equations = [sp.sympify(expression) for expression in model.get_eqn()]
    substitutions = {
        sp.Symbol(f"x{index}"): sp.Symbol(name)
        for index, name in enumerate(state_names)
    }
    # xreplace is simultaneous: with state names x1, x2, ... a sequential
    # subs call would incorrectly remap internal x0 -> x1 -> x2.
    return [equation.xreplace(substitutions) for equation in equations]


def comparison_expression(expression: sp.Expr, state_names: Sequence[str]) -> str:
    result = str(expression)
    for index, name in enumerate(state_names, start=1):
        result = re.sub(rf"\b{re.escape(name)}\b", f"x({index})", result)
    for function_name in ("sin", "cos", "exp", "sqrt", "log"):
        result = re.sub(
            rf"\b{function_name}\(", f"np.{function_name}(", result
        )
    return result.replace("Abs(", "np.abs(")


def current_rss_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def peak_rss_bytes() -> int | None:
    if resource is None:
        return None
    try:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError):
        return None
    return int(peak) * 1024 if sys.platform.startswith("linux") else int(peak)


def mib(value: int | None) -> float | None:
    return None if value is None else value / (1024 * 1024)




@dataclass(frozen=True)
class EQLTrajectoryValidationSplit:
    """The same seeded trajectory-level split used by SINDy and WSINDy."""
    train_trajectories: list[np.ndarray]
    train_derivatives: list[np.ndarray]
    validation_trajectories: list[np.ndarray]
    validation_derivatives: list[np.ndarray]
    full_derivatives: list[np.ndarray]
    train_indices: list[int]
    validation_indices: list[int]

    def summary(self) -> dict[str, Any]:
        return {
            "protocol": "random_trajectory_level",
            "n_trajectories": len(self.full_derivatives),
            "n_train_trajectories": len(self.train_trajectories),
            "n_validation_trajectories": len(self.validation_trajectories),
            "train_indices": self.train_indices,
            "validation_indices": self.validation_indices,
        }


@dataclass
class EQLRolloutTuningResult:
    kwargs: dict[str, Any]
    validation_state_mse: float | None = None
    complexity: int | None = None
    fitness: float | None = None
    on_complexity_front: bool = False
    fit_resources: FitResources | None = None
    trial_duration_seconds: float | None = None
    equation: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "hyperparameters": self.kwargs,
            "validation_state_mse": self.validation_state_mse,
            "complexity": self.complexity,
            "fitness": self.fitness,
            "selection_metric_value": self.fitness,
            "on_complexity_front": self.on_complexity_front,
            "fit_resources": (
                None if self.fit_resources is None else self.fit_resources.to_dict()
            ),
            "trial_duration_seconds": self.trial_duration_seconds,
            "equation": self.equation,
            "error": self.error,
        }


def split_eql_train_validation(
    trajectories: np.ndarray, dt: float, validation_ratio: float, seed: int
) -> EQLTrajectoryValidationSplit:
    """Reserve complete trajectories for candidate selection."""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("--validation-ratio must lie strictly between zero and one.")
    full_derivatives = trajectory_derivatives(list(trajectories), dt)
    rng = np.random.RandomState(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    n_validation = max(1, int(len(indices) * validation_ratio))
    validation_indices = indices[:n_validation].tolist()
    train_indices = indices[n_validation:].tolist()
    if not train_indices:
        # A single trajectory cannot provide an independent validation path.
        # Match the SINDy/WSINDy convention and reuse it for tuning.
        train_indices = validation_indices.copy()
    return EQLTrajectoryValidationSplit(
        train_trajectories=[np.asarray(trajectories[i]).copy() for i in train_indices],
        train_derivatives=[full_derivatives[i] for i in train_indices],
        validation_trajectories=[
            np.asarray(trajectories[i]).copy() for i in validation_indices
        ],
        validation_derivatives=[full_derivatives[i] for i in validation_indices],
        full_derivatives=full_derivatives,
        train_indices=train_indices,
        validation_indices=validation_indices,
    )


def eql_rollout_step_schedule(
    observation_dt: float, rollout_dt: float
) -> tuple[int, float]:
    """Use the same fixed RK4 step between observations as SINDy/WSINDy."""
    if observation_dt <= 0.0 or rollout_dt <= 0.0:
        raise ValueError("observation_dt and rollout_dt must be positive.")
    substeps = int(round(observation_dt / rollout_dt))
    if substeps < 1 or not np.isclose(
        substeps * rollout_dt, observation_dt, rtol=1e-9, atol=1e-12
    ):
        raise ValueError(
            "observation_dt must be an integer multiple of rollout_dt; "
            f"got observation_dt={observation_dt}, rollout_dt={rollout_dt}."
        )
    return substeps, float(rollout_dt)


def eql_estimator_rhs(estimator: Estimator, state: np.ndarray) -> np.ndarray:
    prediction = estimator.predict(np.zeros(1, dtype=float), state[None, :])
    return np.asarray(prediction, dtype=float).reshape(-1)


def eql_rollout_state_mse(
    estimator: Estimator,
    trajectories: Sequence[np.ndarray],
    observation_dt: float,
    rollout_dt: float,
    clip_state: float | None = 1e6,
) -> float:
    """Pooled state MSE from autonomous RK4 rollouts."""
    if not trajectories:
        return float("inf")
    substeps, step_size = eql_rollout_step_schedule(observation_dt, rollout_dt)
    squared_error = 0.0
    n_values = 0
    for trajectory in trajectories:
        reference = np.asarray(trajectory, dtype=float)
        if reference.ndim != 2 or len(reference) < 2:
            continue
        prediction = np.empty_like(reference, dtype=float)
        state = reference[0].copy()
        prediction[0] = state
        for observation_index in range(1, len(reference)):
            for _ in range(substeps):
                with np.errstate(over="ignore", invalid="ignore"):
                    k1 = eql_estimator_rhs(estimator, state)
                    k2 = eql_estimator_rhs(estimator, state + 0.5 * step_size * k1)
                    k3 = eql_estimator_rhs(estimator, state + 0.5 * step_size * k2)
                    k4 = eql_estimator_rhs(estimator, state + step_size * k3)
                    state = state + (step_size / 6.0) * (
                        k1 + 2.0 * k2 + 2.0 * k3 + k4
                    )
                if not np.all(np.isfinite(state)):
                    return float("inf")
                if clip_state is not None:
                    state = np.clip(state, -clip_state, clip_state)
            prediction[observation_index] = state
        residual = prediction - reference
        squared_error += float(np.sum(residual * residual))
        n_values += residual.size
    return float(squared_error / n_values) if n_values else float("inf")


def eql_rollout_fitness(
    mse: float, complexity: int, lam: float, scale: float
) -> float:
    return float(1.0 / (1.0 + mse) + lam * np.exp(-complexity / scale))


def tune_eql_rollout_hyperparameters(
    args: argparse.Namespace,
    split: EQLTrajectoryValidationSplit,
    config: ExperimentConfig,
) -> tuple[
    EQLRolloutTuningResult,
    list[EQLRolloutTuningResult],
    list[EQLRolloutTuningResult],
]:
    keys = list(config.hyperparameter_grid)
    candidates = [
        dict(zip(keys, values))
        for values in product(*(config.hyperparameter_grid[key] for key in keys))
    ]
    train_x = np.concatenate(split.train_trajectories, axis=0)
    train_dx = np.concatenate(split.train_derivatives, axis=0)
    results: list[EQLRolloutTuningResult] = []
    print(
        f"[tune] evaluating {len(candidates)} EQL combinations using "
        "validation rollout MSE plus symbolic complexity"
    )
    for index, kwargs in enumerate(candidates, start=1):
        print(f"[tune] {index}/{len(candidates)} {kwargs}", flush=True)
        record = EQLRolloutTuningResult(kwargs=kwargs)
        started = time.perf_counter()
        try:
            estimator, record.fit_resources = fit_estimator(
                args, kwargs, train_x, train_dx
            )
            record.validation_state_mse = eql_rollout_state_mse(
                estimator,
                split.validation_trajectories,
                observation_dt=args.dt,
                rollout_dt=args.rollout_dt,
            )
            record.complexity = int(estimator.complexity())
            record.equation = estimator.to_str()
            record.fitness = eql_rollout_fitness(
                record.validation_state_mse,
                record.complexity,
                args.complexity_lam,
                args.complexity_scale,
            )
            print(
                f"[tune] validation state MSE={record.validation_state_mse:.6g}, "
                f"complexity={record.complexity}, fitness={record.fitness:.6g}",
                flush=True,
            )
        except Exception as error:
            record.error = repr(error)
            print(f"[tune] failed: {record.error}", flush=True)
        finally:
            record.trial_duration_seconds = time.perf_counter() - started
        results.append(record)

    # Match SINDy/WSINDy: only a non-finite fitness disqualifies a candidate.
    # A divergent rollout can still have finite fitness from the complexity term.
    valid = [
        record
        for record in results
        if record.validation_state_mse is not None
        and record.complexity is not None
        and record.fitness is not None
        and np.isfinite(record.fitness)
    ]
    if not valid:
        raise RuntimeError("All EQL candidates failed to produce finite rollout fitness.")
    selected = max(valid, key=lambda record: record.fitness)
    # The Pareto front is saved for inspection only; it does not filter selection.
    complexity_front: list[EQLRolloutTuningResult] = []
    best_mse = float("inf")
    for record in sorted(valid, key=lambda item: (item.complexity, item.validation_state_mse)):
        if record.validation_state_mse < best_mse:
            record.on_complexity_front = True
            complexity_front.append(record)
            best_mse = record.validation_state_mse
    print(
        f"[tune] selected {selected.kwargs}: validation state MSE="
        f"{selected.validation_state_mse:.6g}, complexity={selected.complexity}, "
        f"fitness={selected.fitness:.6g}"
    )
    return selected, results, complexity_front


def parse_eql_rollout_args(config: ExperimentConfig) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "EQL-L0 with trajectory-level validation rollout model selection "
            f"for {config.name}."
        )
    )
    parser.add_argument("--data", type=Path, default=config.default_data)
    parser.add_argument("--dt", type=float, default=config.default_dt)
    parser.add_argument("--outdir", type=Path, default=config.default_outdir)
    parser.add_argument("--validation-ratio", type=float, default=0.3)
    parser.add_argument(
        "--rollout-dt",
        type=float,
        default=0.01,
        help="Fixed RK4 step; --dt must be an integer multiple of this value.",
    )
    parser.add_argument("--complexity-lam", type=float, default=0.1)
    parser.add_argument("--complexity-scale", type=float, default=200.0)
    parser.add_argument("--state-names", nargs="+", default=list(config.default_state_names))
    tune_group = parser.add_mutually_exclusive_group()
    tune_group.add_argument("--tune", dest="tune", action="store_true")
    tune_group.add_argument("--no-tune", dest="tune", action="store_false")
    parser.set_defaults(tune=True)
    parser.add_argument("--n-iter", type=int, default=config.single_run_n_iter)
    parser.add_argument("--reg", type=float, default=config.single_run_reg)
    parser.add_argument("--n-layers", type=int, default=config.single_run_n_layers)
    parser.add_argument("--functions", default=config.single_run_functions)
    parser.add_argument("--drop-rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bfgs", action="store_true")
    return parser.parse_args()


def validate_eql_rollout_args(
    args: argparse.Namespace, config: ExperimentConfig
) -> None:
    eql_rollout_step_schedule(args.dt, args.rollout_dt)
    if not 0.0 < args.validation_ratio < 1.0:
        raise ValueError("--validation-ratio must lie strictly between zero and one.")
    if args.complexity_lam < 0.0 or args.complexity_scale <= 0.0:
        raise ValueError("Complexity weight must be nonnegative and scale positive.")
    if args.n_iter < 1 or args.n_layers < 1 or args.reg < 0.0:
        raise ValueError("Invalid EQL iteration, layer, or regularization value.")
    if not 0.0 < args.drop_rate < 1.0:
        raise ValueError("--drop-rate must lie strictly between zero and one.")
    functions = [value for value in args.functions.split(";") if value]
    unknown = sorted(set(functions) - set(config.allowed_operators))
    if unknown:
        raise ValueError(f"Unsupported EQL operators for {config.name}: {unknown}")


def main(config: ExperimentConfig = DEFAULT_EXPERIMENT_CONFIG) -> None:
    """Revised trajectory-validation entry point used by the shimei copy."""
    args = parse_eql_rollout_args(config)
    validate_eql_rollout_args(args, config)
    trajectories = load_trajectories(args.data)
    if len(args.state_names) != trajectories.shape[-1]:
        raise ValueError("--state-names must match the state dimension.")
    started = time.perf_counter()
    split = split_eql_train_validation(
        trajectories, args.dt, args.validation_ratio, args.seed
    )
    print(
        f"[data] experiment={config.name}, shape={trajectories.shape}, "
        f"split={split.summary()}, backend={jax.default_backend()}"
    )
    if args.tune:
        selected, records, complexity_front = tune_eql_rollout_hyperparameters(
            args, split, config
        )
        selected_kwargs = selected.kwargs
    else:
        selected = None
        records = []
        complexity_front = []
        selected_kwargs = model_kwargs_from_args(args)
    # Refit only after selection, using all model-development trajectories.
    full_x = np.concatenate(list(trajectories), axis=0)
    full_dx = np.concatenate(split.full_derivatives, axis=0)
    estimator, refit_resources = fit_estimator(
        args, selected_kwargs, full_x, full_dx
    )
    # These trajectories participated in the refit; this is not a held-out test MSE.
    final_mse = eql_rollout_state_mse(
        estimator,
        split.validation_trajectories,
        observation_dt=args.dt,
        rollout_dt=args.rollout_dt,
    )
    final_complexity = int(estimator.complexity())
    final_fitness = eql_rollout_fitness(
        final_mse, final_complexity, args.complexity_lam, args.complexity_scale
    )
    training_seconds = time.perf_counter() - started
    args.outdir.mkdir(parents=True, exist_ok=True)
    equations = named_equations(estimator.model, args.state_names)
    readable = "\n".join(
        f"d{name}/dt = {equation}"
        for name, equation in zip(args.state_names, equations)
    ) + "\n"
    for filename in ("model_equations.txt", "eql_equations.txt"):
        (args.outdir / filename).write_text(readable, encoding="utf-8")
    (args.outdir / "equations.txt").write_text(
        "\n".join(
            f"dx({index})/dt = {comparison_expression(equation, args.state_names)}"
            for index, equation in enumerate(equations, start=1)
        )
        + "\n",
        encoding="utf-8",
    )
    np.save(args.outdir / "development_trajectories.npy", trajectories)
    np.save(
        args.outdir / "training_trajectories.npy",
        np.stack(split.train_trajectories),
    )
    np.save(
        args.outdir / "validation_trajectories.npy",
        np.stack(split.validation_trajectories),
    )
    (args.outdir / "mse.txt").write_text(f"{final_mse:.17g}\n", encoding="utf-8")
    selection_formula = (
        "1/(1+validation_state_mse)"
        f"+{args.complexity_lam:g}*exp(-complexity/{args.complexity_scale:g})"
    )
    payload = {
        "experiment": config.name,
        "method": "EQL-L0-rollout-MSE-complexity",
        "data": str(args.data),
        "dt": args.dt,
        "seed": args.seed,
        "data_split": split.summary(),
        "selection_metric": selection_formula,
        "selected_hyperparameters": selected_kwargs,
        "selection_validation_state_mse": (
            None if selected is None else selected.validation_state_mse
        ),
        "selection_fitness": None if selected is None else selected.fitness,
        "best_mse": final_mse,
        "final_mse_is_independent_test": False,
        "best_complexity": final_complexity,
        "best_fitness": final_fitness,
        "rollout_integrator": "RK4",
        "rollout_dt": args.rollout_dt,
        "rollout_substeps_per_observation": eql_rollout_step_schedule(
            args.dt, args.rollout_dt
        )[0],
        "refit_time_seconds": refit_resources.duration_seconds,
        "total_elapsed_seconds": training_seconds,
        "hyperparameter_grid": config.hyperparameter_grid if args.tune else None,
    }
    for filename in ("params.json", "tune_best_params.json"):
        (args.outdir / filename).write_text(
            json.dumps(payload, default=str, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
    (args.outdir / "tuning.json").write_text(
        json.dumps(
            {
                "enabled": args.tune,
                "selection_metric": selection_formula,
                "rollout_integrator": "RK4",
                "observation_dt": args.dt,
                "rollout_dt": args.rollout_dt,
                "rollout_substeps_per_observation": eql_rollout_step_schedule(
                    args.dt, args.rollout_dt
                )[0],
                "data_split": split.summary(),
                "selected_hyperparameters": selected_kwargs,
                "candidates": [record.to_dict() for record in records],
            },
            default=str,
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.outdir / "pareto_front.json").write_text(
        json.dumps(
            {
                "objective_1": "minimize validation_state_mse",
                "objective_2": "minimize complexity",
                "candidates": [record.to_dict() for record in complexity_front],
            },
            default=str,
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    try:
        with (args.outdir / "eql_params.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "params": estimator.model._params,
                    "selected_hyperparameters": selected_kwargs,
                    "data_split": split.summary(),
                },
                handle,
            )
    except Exception as error:
        (args.outdir / "parameter_export_error.txt").write_text(
            f"Could not pickle EQL parameters: {error}\n", encoding="utf-8"
        )
    print(f"[done] results written to {args.outdir}")


if __name__ == "__main__":
    main()
