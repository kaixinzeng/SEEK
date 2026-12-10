import re

import numpy as np
import sympy as sp

from seek_engine import discover_symbolic_dynamics, predict_derivatives


class Estimator:
    """MDBench adapter for the SEEK symbolic dynamics discoverer."""

    def __init__(self, **kwargs):
        self.symbol_names = kwargs.get("symbol_names")
        self.target_names = kwargs.get("target_names")
        self.random_seed = int(kwargs.get("random_seed", 11))
        self.validation_fraction = float(kwargs.get("validation_fraction", 0.25))
        self.max_windows = int(kwargs.get("max_windows", 16))
        self.window_length = int(kwargs.get("window_length", 48))
        self.max_active_per_dim = int(kwargs.get("max_active_per_dim", 9))
        self.model = None
        self.system_dim = None
        self._rhs_cache = None

    def fit(self, t_train, X_train, Y_train):
        del Y_train  # SEEK learns directly from the observed trajectory.
        times = np.asarray(t_train, dtype=float).reshape(-1)
        states = np.asarray(X_train, dtype=float)
        if states.ndim != 2 or states.shape[0] != times.size:
            raise ValueError("SEEK expects X_train with shape (n_time, n_state)")
        if times.size < 2:
            raise ValueError("SEEK requires at least two time samples")

        time_steps = np.diff(times)
        if not np.all(np.isfinite(time_steps)) or np.any(time_steps <= 0):
            raise ValueError("SEEK requires finite, strictly increasing time stamps")
        dt = float(np.median(time_steps))
        if not np.allclose(time_steps, dt, rtol=1e-6, atol=1e-12):
            raise ValueError("SEEK currently requires uniformly sampled trajectories")

        self.system_dim = states.shape[1]
        if self.symbol_names is None:
            self.symbol_names = [f"u{i}" for i in range(self.system_dim)]
        if self.target_names is None:
            self.target_names = list(self.symbol_names)

        self.model = discover_symbolic_dynamics(
            states,
            dt,
            random_seed=self.random_seed,
            validation_fraction=self.validation_fraction,
            max_windows=self.max_windows,
            window_length=self.window_length,
            max_active_per_dim=self.max_active_per_dim,
        )
        self._rhs_cache = None

    def predict(self, t_test, X_test):
        del t_test
        if self.model is None:
            raise RuntimeError("SEEK has not been fitted")
        return np.asarray(predict_derivatives(self.model, X_test), dtype=float)

    def _rhs_expressions(self):
        if self.model is None:
            raise RuntimeError("SEEK has not been fitted")
        if self._rhs_cache is not None:
            return self._rhs_cache

        local_dict = {
            f"x{i + 1}": sp.Symbol(self.symbol_names[i])
            for i in range(self.system_dim)
        }
        rhs_by_index = {}
        for equation in self.model.equations:
            lhs, rhs = (part.strip() for part in equation.split("=", 1))
            expression = sp.sympify(rhs.replace("^", "**"), locals=local_dict)
            match = re.fullmatch(r"dx(\d+)/dt", lhs)
            if match:
                rhs_by_index[int(match.group(1)) - 1] = expression
            else:
                # Expand exported shared subexpressions so complexity remains
                # comparable with MDBench methods that export plain equations.
                local_dict[lhs] = expression

        missing = [i for i in range(self.system_dim) if i not in rhs_by_index]
        if missing:
            raise ValueError(f"SEEK did not export equations for outputs {missing}")
        self._rhs_cache = [rhs_by_index[i] for i in range(self.system_dim)]
        return self._rhs_cache

    def complexity(self):
        return sum(
            sum(1 for _ in sp.preorder_traversal(expression))
            for expression in self._rhs_expressions()
        )

    def to_str(self):
        return "\n".join(
            f"{self.target_names[i]}_t = {sp.sstr(expression)}"
            for i, expression in enumerate(self._rhs_expressions())
        )

