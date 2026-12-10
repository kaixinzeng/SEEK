#!/usr/bin/env python3
"""Regression checks for the two reported multi-digit-variable failures."""
import inspect
from pathlib import Path
import sympy
from psrn.model.regressor import to_C_expr

ROOT = Path(__file__).resolve().parent
actual = Path(inspect.getfile(to_C_expr)).resolve()
expected = ROOT/'pse_overlay/psrn/model/regressor.py'
if actual != expected.resolve():
    raise RuntimeError(f'Expected private repaired PSRN, imported: {actual}')

for expression in ['(x11**2+x7)*exp(x7)', '(-x1-x19+sin(x1))*cos(x1/x19)']:
    original = sympy.sympify(expression)
    converted = sympy.sympify(to_C_expr(original,[f'x{i}' for i in range(20)]))
    symbols = {str(s) for s in converted.free_symbols if not str(s).startswith('C')}
    if symbols != {str(s) for s in original.free_symbols}:
        raise RuntimeError(f'Variables changed: {expression} -> {converted}')
    restored = converted.subs({s:1 for s in converted.free_symbols if str(s).startswith('C')})
    if sympy.simplify(restored-original) != 0:
        raise RuntimeError(f'Expression semantics changed: {expression}')
    print(f'[PASS PSE] {expression} -> {converted}',flush=True)
print('[PASS PSE] private repaired regressor:',actual,flush=True)
