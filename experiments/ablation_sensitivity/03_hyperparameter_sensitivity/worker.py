# -*- coding: utf-8 -*-
# Single sensitivity run in its own subprocess. Args: --system --param --value --noise.
# Prints one JSON line to stdout.
#
# Systems:
#   duffing / limit_cyc / vanderpol: multi-trajectory synthetic systems;
#       metric is the relative RMSE against full-resolution derivatives.
#   real_pendulum: real pendulum (single trajectory; the only setting where
#       window_length takes effect), native 70/30 split; metric is the
#       fixed-step RK4 rollout MSE/RMSE on the test segment (the final 20% of
#       the reference, 261 points at 120 Hz; sim_dt=0.01, max_abs=1000).
import sys, os, json, math, time, argparse, importlib, importlib.util, hashlib
import numpy as np
import warnings; warnings.filterwarnings("ignore")

# In-package relative path (fixed in 2026-11: it used to point to the external
# koopman_symbolic(6).py, verified byte-identical to 01_main_method/SEEK.py).
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HERE = os.path.dirname(os.path.abspath(__file__))
K = os.path.join(_PKG, '01_main_method', 'SEEK.py')
spec = importlib.util.spec_from_file_location("koopman_symbolic", K)
ks = importlib.util.module_from_spec(spec); sys.modules["koopman_symbolic"] = ks
spec.loader.exec_module(ks)
BASE = os.environ.get('SEEK_DATASET', os.path.join(_PKG, 'dataset', 'clean-data'))
SYSTEMS = {
    "duffing":   ("duffing/duff_traj300_N10_dt40.npy",       "duffing/Duff_traj300_N10.npy",       "duffing/Duff_traj300_N10_derivative.npy",       0.4, 120),
    "limit_cyc": ("limit_cyc/limit_cyc_traj30_N30_dt110.npy","limit_cyc/limit_cyc_traj30_N30.npy", "limit_cyc/limit_cyc_traj30_N30_derivative.npy", 1.1, 30),
    "vanderpol": ("vanderpol/vdp_traj60_N30_dt50.npy",       "vanderpol/vdp_traj60_N30.npy",       "vanderpol/vdp_traj60_N30_derivative.npy",       0.5, 60),
}
DEFAULTS = dict(validation_fraction=0.25, common_dag_resource_tier=3, max_active_per_dim=9,
                mdl_complexity_weight=1.0, min_heldout_improvement_fraction=1.0,
                export_coef_rel_floor=0.005, structure_switch_delta_bic=2.0, window_length=48)

# real_pendulum configuration (matches the results/window_length/real_pendulum archive).
# Data now follows the shared dataset layout: clean-data holds the low-resolution
# development trajectory, test-data holds the high-resolution reference.
PEND_TRAIN = os.path.join(_PKG, 'dataset', 'clean-data', 'pendulum', 'train_dt0.1.npy')
PEND_REF = os.path.join(_PKG, 'dataset', 'test-data', 'pendulum', 'reference_trajectory.npy')
PEND_DT = 0.1
PEND_VAL_FRAC = 0.3
PEND_TEST_DT = 1.0 / 120.0
PEND_SIM_DT = 0.01
PEND_MAX_ABS = 1000.0
PEND_WORKERS = int(os.environ.get('SCAN_WORKERS', '6'))


# Synthetic systems: relative derivative fitting error.
def eval_terms(terms, states):
    out=[]
    for t in terms:
        v=t.eval(states) if hasattr(t,'eval') else t.evaluate(states)
        v=np.asarray(v,float).reshape(-1); v[~np.isfinite(v)]=0.0; out.append(v)
    return np.stack(out,axis=1)

def rel_rmse(res, Xf, Df):
    C=res.coefficient_matrix
    if C.size==0 or not res.terms: return [np.nan]*Xf.shape[-1]
    pred=np.stack([ (eval_terms(res.terms,Xf[i])@C) for i in range(Xf.shape[0])])
    err=pred-Df
    r=np.sqrt(np.mean(err**2,axis=(0,1))); s=np.sqrt(np.mean(Df**2,axis=(0,1)))+1e-12
    return (r/s).tolist()


# real_pendulum: fixed-step RK4 rollout (inlined from real_system/utils/_runner.py,
# line-for-line equivalent).
def interval_steps(dt, maximum_step):
    full_steps = int(math.floor(dt / maximum_step))
    remainder = dt - full_steps * maximum_step
    if np.isclose(remainder, 0.0, rtol=0.0, atol=1e-12):
        remainder = 0.0
    steps = [maximum_step] * full_steps
    if remainder > 0.0 or not steps:
        steps.append(remainder if remainder > 0.0 else dt)
    return steps

def rollout_trajectory(rhs, trajectory, dt, maximum_step, max_abs):
    predicted = np.empty_like(trajectory, dtype=np.float64)
    state = np.asarray(trajectory[0], dtype=np.float64).copy()
    predicted[0] = state
    substeps = interval_steps(dt, maximum_step)
    for sample_index in range(1, len(trajectory)):
        for step in substeps:
            k1 = rhs(state)
            k2 = rhs(state + step * k1 / 2.0)
            k3 = rhs(state + step * k2 / 2.0)
            k4 = rhs(state + step * k3)
            state = state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            if not np.all(np.isfinite(state)) or np.max(np.abs(state)) > max_abs:
                return None
        predicted[sample_index] = state
    return predicted

def pendulum_data():
    # Returns (development(1,n,2), test(1,m,2)); split indices match _runner.
    traj = np.load(PEND_TRAIN).astype(float)
    dev_idx = int(np.floor(0.8 * traj.shape[1]))
    development = traj[:, :dev_idx].copy()
    ref = np.load(PEND_REF).astype(float)
    test_idx = int(np.floor(0.8 * (ref.shape[1] - 1))) + 1
    test = ref[:, test_idx:].copy()
    return development, test

def pendulum_evaluate(result, test):
    def rhs(state):
        return np.asarray(ks.predict_derivatives(result, state[None, :])[0], float)
    mse_list, invalid = [], 0
    for trajectory in test:
        pred = rollout_trajectory(rhs, trajectory, PEND_TEST_DT, PEND_SIM_DT, PEND_MAX_ABS)
        if pred is None:
            invalid += 1; mse_list.append(float("inf"))
        else:
            mse_list.append(float(np.mean((trajectory - pred) ** 2)))
    if invalid:
        return float("inf"), float("inf"), 1.0 - invalid / len(test)
    mse = float(np.mean(mse_list))
    return mse, float(np.sqrt(mse)), 1.0 - invalid / len(test)


def exported_equation_complexity(equations):
    # MDBench SymPy node count (same definition as _runner.exported_equation_complexity).
    fn = getattr(ks, "expression_complexity", None)
    if callable(fn):
        return int(fn(equations))
    import sympy as sp
    local_dict = {"sin": sp.sin, "cos": sp.cos, "tanh": sp.tanh, "exp": sp.exp,
                  "abs": sp.Abs, "Abs": sp.Abs,
                  "logabs": sp.Function("logabs"), "sqrtabs": sp.Function("sqrtabs")}
    total = 0
    for line in equations:
        rhs = line.split("=", maxsplit=1)[-1].strip().replace("^", "**")
        total += sum(1 for _ in sp.preorder_traversal(sp.sympify(rhs, locals=local_dict)))
    return int(total)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--system"); ap.add_argument("--param"); ap.add_argument("--value",type=float); ap.add_argument("--noise",type=float,default=0.0); ap.add_argument("--seed",type=int,default=11)
    ap.add_argument('--protocol', choices=['default','archive','si1107'], default='default')
    a=ap.parse_args()
    if a.protocol in ('default', 'si1107'):
        DEFAULTS['validation_fraction'] = 0.3
        SYSTEMS['limit_cyc'] = ('limit_cyc/limit_cyc_traj30_N30_dt10.npy', *SYSTEMS['limit_cyc'][1:3], 0.1, 30)
    provenance = dict(protocol=a.protocol, engine_sha256=hashlib.sha256(open(K,'rb').read()).hexdigest(), defaults=dict(DEFAULTS))

    if a.system == "real_pendulum":
        # window_length only takes effect here: single trajectory, native 70/30
        # split, test-segment rollout.
        development, test = pendulum_data()
        kw = dict(DEFAULTS); kw[a.param] = a.value
        if a.param != 'validation_fraction':
            kw['validation_fraction'] = PEND_VAL_FRAC   # fixed at 0.3 by the archive protocol
        t0 = time.perf_counter()
        try:
            res = ks.discover_symbolic_dynamics(
                development, PEND_DT, random_seed=a.seed,
                max_windows=16, parallel_workers=PEND_WORKERS, **kw)
            train_s = time.perf_counter() - t0
            mse, rmse, valid = pendulum_evaluate(res, test)
            eqs = list(res.equations)
            cplx = exported_equation_complexity(eqs)
            out = dict(system=a.system, param=a.param, value=a.value, noise=a.noise,
                       seed=a.seed, equations=eqs, n_active=cplx,
                       rel_rmse=None, max_rel_rmse=np.nan,
                       rollout_mse=mse, rollout_rmse=rmse, rollout_valid_rate=valid,
                       seconds=train_s, error=None)
        except Exception as e:
            out = dict(system=a.system, param=a.param, value=a.value, noise=a.noise,
                       seed=a.seed, equations=None, n_active=None,
                       rel_rmse=None, max_rel_rmse=np.nan,
                       rollout_mse=None, rollout_rmse=np.nan, rollout_valid_rate=0.0,
                       seconds=np.nan, error=str(e)[:300])
        provenance.update(input_sha256={p:hashlib.sha256(open(p,'rb').read()).hexdigest() for p in [PEND_TRAIN,PEND_REF]}, dt=PEND_DT,
                          requested_window=int(kw['window_length']), effective_window=min(max(3,int(kw['window_length'])), development.shape[1]//2),
                          n_development_points=development.shape[1], hyperparameters=kw)
        out['provenance'] = provenance
        print(json.dumps(out, ensure_ascii=False))
        return

    dpath,xfull,dfull,dt,n=SYSTEMS[a.system]
    X=np.load(os.path.join(BASE,dpath))[:n]; Xf=np.load(os.path.join(BASE,xfull))[:n]; Df=np.load(os.path.join(BASE,dfull))[:n]
    if a.noise>0:
        # per-seed independent noise realization (PSE-style): seed and noise level both enter the RNG
        std=np.std(X,axis=(0,1)); rng=np.random.default_rng(a.seed*1000+int(a.noise*1000))
        X=X+rng.normal(0,1,X.shape)*std*a.noise
    kw=dict(DEFAULTS); kw[a.param]=a.value
    t0=time.perf_counter()
    try:
        res=ks.discover_dynamics(X,dt,random_seed=a.seed,parallel_workers=1,**kw)
        el=time.perf_counter()-t0
        rel=rel_rmse(res,Xf,Df)
        out=dict(system=a.system,param=a.param,value=a.value,noise=a.noise,seed=a.seed,equations=res.equations,
                 n_active=len(res.active_terms),rel_rmse=rel,max_rel_rmse=(max(rel) if rel else np.nan),
                 seconds=el,error=None)
    except Exception as e:
        out=dict(system=a.system,param=a.param,value=a.value,noise=a.noise,seed=a.seed,equations=None,n_active=None,
                 rel_rmse=None,max_rel_rmse=np.nan,seconds=np.nan,error=str(e)[:300])
    provenance.update(input_sha256={p:hashlib.sha256(open(os.path.join(BASE,p),'rb').read()).hexdigest() for p in [dpath,xfull,dfull]}, dt=dt,
                      n_training_trajectories=n, hyperparameters=kw, noise_seed=a.seed*1000+int(a.noise*1000))
    out['provenance'] = provenance
    print(json.dumps(out,ensure_ascii=False))


# Under Windows spawn, the engine's worker processes re-import this module;
# without the guard each subprocess would rerun the whole pipeline (duplicate
# work and extra stdout lines).
if __name__ == "__main__":
    main()
