#!/usr/bin/env python3
"""Fast API fitting smoke check; these synthetic data are not benchmark data."""
import runpy
from pathlib import Path
import numpy as np
import pysindy

ROOT = Path(__file__).resolve().parent
module = runpy.run_path(str(ROOT/'wsindy_for_handi.py'),run_name='wsindy_compatibility_test')
print('[WSINDy API] PySINDy',pysindy.__version__,flush=True)
t = np.arange(21)*0.01
for dimension in [6,10,14,20]:
    xs = [np.column_stack([np.exp(-(.2+j*.01)*t)*(1+i*.01) for j in range(dimension)]) for i in range(7)]
    for library in [['polynomial'],['polynomial','sin','cos']]:
        module['set_seed'](42)
        c,names = module['fit_and_eval_wsindy'](xs,0.01,1,library,20,1e-5,0.001,50,False)
        if c.shape[1] != dimension or not np.isfinite(c).all():
            raise RuntimeError(f'WSINDy smoke fit failed: dimension={dimension}, library={library}')
    print(f'[PASS WSINDy] dimension={dimension}, 21 time points; polynomial and trigonometric libraries',flush=True)
