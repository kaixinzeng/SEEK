# -*- coding: utf-8 -*-
"""Mechanism-conditioned parameter-sensitivity, per user spec:
   - dt = largest dt file's value (filename/100) for each system
   - data = the largest-dt file (subsampled trajectories)
   - each param runs only on the system(s) that trigger its mechanism
   - noise levels per param as designed
Error evaluated by applying the discovered model to FULL states vs FULL derivative."""
import sys, os, time, json, importlib, importlib.util
import numpy as np

# In-package relative path (fixed in 2026-11: it used to point to the external
# koopman_symbolic(6).py and an old session directory).
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HERE = os.path.dirname(os.path.abspath(__file__))
K = os.path.join(_PKG, '01_main_method', 'SEEK.py')
spec = importlib.util.spec_from_file_location("koopman_symbolic", K)
ks = importlib.util.module_from_spec(spec); sys.modules["koopman_symbolic"] = ks
spec.loader.exec_module(ks)

BASE = os.environ.get('SEEK_DATASET', os.path.join(_PKG, 'dataset', 'clean-data'))
OUT  = os.path.join(_HERE, 'results_mechanism')
SEED, WORKERS = 11, 1

# system: (data=largest-dt file, full-states file, full-derivative file, dt, n_traj)
SYSTEMS = {
    "duffing":   ("duffing/duff_traj300_N10_dt40.npy",       "duffing/Duff_traj300_N10.npy",       "duffing/Duff_traj300_N10_derivative.npy",       0.4, 120),
    "limit_cyc": ("limit_cyc/limit_cyc_traj30_N30_dt110.npy","limit_cyc/limit_cyc_traj30_N30.npy", "limit_cyc/limit_cyc_traj30_N30_derivative.npy", 1.1, 30),
    "vanderpol": ("vanderpol/vdp_traj60_N30_dt50.npy",       "vanderpol/vdp_traj60_N30.npy",       "vanderpol/vdp_traj60_N30_derivative.npy",       0.5, 60),
}

# param -> (grid incl. default, systems to run, noise levels)
PARAMS = {
    "validation_fraction":                dict(default=0.25, grid=[0.15,0.20,0.25,0.30,0.40], systems=["vanderpol"], noise=[0.01]),
    "common_dag_resource_tier":           dict(default=3,    grid=[1,2,3,4,5],                systems=["duffing"],   noise=[]),
    "max_active_per_dim":                 dict(default=9,    grid=[3,5,7,9,12,15],             systems=["duffing"],   noise=[]),
    "mdl_complexity_weight":               dict(default=1.0,  grid=[0.25,0.5,1.0,2.0,4.0],     systems=["vanderpol"], noise=[0.01,0.05]),
    "min_heldout_improvement_fraction":   dict(default=1.0,  grid=[0.5,0.75,0.9,1.0],         systems=["vanderpol"], noise=[0.01]),
    "export_coef_rel_floor":              dict(default=0.005,grid=[0.001,0.005,0.01,0.05],     systems=["duffing"],   noise=[]),
    "structure_switch_delta_bic":         dict(default=2.0,  grid=[0.5,1.0,2.0,4.0,8.0],      systems=["limit_cyc"], noise=[0.01]),
    # window_length only triggers windowing on single-trajectory input and has
    # no effect on multi-trajectory systems; it runs on the real pendulum
    # (real_pendulum, dt=0.1 s, native 70/30 split, test-segment rollout).
    "window_length":                      dict(default=48,   grid=[16,24,32,40,48,96],        systems=["real_pendulum"], noise=[]),
}

# real_pendulum configuration and evaluation: same protocol as the
# results/window_length/real_pendulum archive and worker.py; rollout inlined
# from real_system/utils/_runner.py. Data follows the shared dataset layout
# (clean-data for development, test-data for the high-resolution reference).
PEND_TRAIN = os.path.join(_PKG, 'dataset', 'clean-data', 'pendulum', 'train_dt0.1.npy')
PEND_REF = os.path.join(_PKG, 'dataset', 'test-data', 'pendulum', 'reference_trajectory.npy')
PEND_DT, PEND_VAL_FRAC = 0.1, 0.3
PEND_TEST_DT, PEND_SIM_DT, PEND_MAX_ABS = 1.0/120.0, 0.01, 1000.0
PEND_WORKERS = int(os.environ.get('SCAN_WORKERS', '6'))

def pendulum_data():
    import math as _m
    traj = np.load(PEND_TRAIN).astype(float)
    dev = traj[:, :int(np.floor(0.8 * traj.shape[1]))].copy()
    ref = np.load(PEND_REF).astype(float)
    test = ref[:, int(np.floor(0.8 * (ref.shape[1] - 1))) + 1:].copy()
    return dev, test

def pendulum_evaluate(result, test):
    import math as _m
    full = int(_m.floor(PEND_TEST_DT / PEND_SIM_DT))
    rem = PEND_TEST_DT - full * PEND_SIM_DT
    if np.isclose(rem, 0.0, rtol=0.0, atol=1e-12):
        rem = 0.0
    substeps = [PEND_SIM_DT] * full + ([rem] if rem > 0.0 or full == 0 else [])
    def rhs(state):
        return np.asarray(ks.predict_derivatives(result, state[None, :])[0], float)
    mse_list, invalid = [], 0
    for trajectory in test:
        state = np.asarray(trajectory[0], dtype=np.float64).copy()
        pred = np.empty_like(trajectory, dtype=np.float64); pred[0] = state
        ok = True
        for i in range(1, len(trajectory)):
            for h in substeps:
                k1 = rhs(state); k2 = rhs(state + h*k1/2.0); k3 = rhs(state + h*k2/2.0); k4 = rhs(state + h*k3)
                state = state + h * (k1 + 2.0*k2 + 2.0*k3 + k4) / 6.0
                if not np.all(np.isfinite(state)) or np.max(np.abs(state)) > PEND_MAX_ABS:
                    ok = False; break
            if not ok: break
            pred[i] = state
        if not ok:
            invalid += 1; mse_list.append(float("inf"))
        else:
            mse_list.append(float(np.mean((trajectory - pred) ** 2)))
    if invalid:
        return float("inf"), float("inf"), 1.0 - invalid / len(test)
    mse = float(np.mean(mse_list))
    return mse, float(np.sqrt(mse)), 1.0 - invalid / len(test)

def pend_complexity(equations):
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

def run_pend_one(dev, pname, pvalue, defaults):
    kw = dict(defaults); kw[pname] = pvalue
    if pname != 'validation_fraction':
        kw['validation_fraction'] = PEND_VAL_FRAC   # fixed at 0.3 by the archive protocol
    t0 = time.time()
    for attempt in range(3):
        try:
            res = ks.discover_symbolic_dynamics(
                dev, PEND_DT, random_seed=SEED, max_windows=16,
                parallel_workers=PEND_WORKERS, **kw)
            return res, time.time() - t0
        except OSError as e:
            if attempt < 2 and getattr(e, "winerror", None) == 32:
                time.sleep(2); continue
            raise
    raise RuntimeError("unreachable")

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

def run_one(Xn, dt, pname, pvalue, defaults):
    kw=dict(defaults); kw[pname]=pvalue
    t0=time.time()
    for attempt in range(3):
        try:
            res=ks.discover_dynamics(Xn, dt, random_seed=SEED, parallel_workers=WORKERS, **kw)
            return res, time.time()-t0
        except OSError as e:
            # Windows temp-file-lock race (WinError 32) during parallel cleanup
            if attempt < 2 and getattr(e, "winerror", None) == 32:
                time.sleep(2); continue
            raise
    raise RuntimeError("unreachable")

def main():
    os.makedirs(OUT, exist_ok=True)
    defaults={p:PARAMS[p]["default"] for p in PARAMS}
    # preload data
    DATA={}
    for s,(d,xf,df,dt,n) in SYSTEMS.items():
        DATA[s]=dict(X=np.load(os.path.join(BASE,d))[:n], Xf=np.load(os.path.join(BASE,xf))[:n],
                     Df=np.load(os.path.join(BASE,df))[:n], dt=dt,
                     std=np.std(np.load(os.path.join(BASE,d))[:n],axis=(0,1)))
    records=[]
    for pname,spec in PARAMS.items():
        for sysname in spec["systems"]:
            if sysname == "real_pendulum":
                print(f"\n### real_pendulum | {pname} | dt={PEND_DT}", flush=True)
                dev, test = pendulum_data()
                for val in spec["grid"]:
                    try:
                        res,el = run_pend_one(dev,pname,val,defaults)
                        mse,rmse,valid = pendulum_evaluate(res,test)
                        eqs = list(res.equations)
                        cplx = pend_complexity(eqs)
                        rec=dict(system=sysname,param=pname,value=val,noise=0.0,equations=eqs,
                                 n_active=cplx,rel_rmse=None,max_rel_rmse=np.nan,
                                 rollout_mse=mse,rollout_rmse=rmse,seconds=el,error=None)
                    except Exception as e:
                        rec=dict(system=sysname,param=pname,value=val,noise=0.0,equations=None,n_active=None,
                                 rel_rmse=None,max_rel_rmse=np.nan,rollout_mse=None,rollout_rmse=np.nan,
                                 seconds=np.nan,error=str(e))
                    records.append(rec)
                    print(f"  {pname}={val:<6g} clean rmse={rec['rollout_rmse']:<9.2e} sec={rec['seconds']:<6.1f} eq={rec['equations']} ERR={str(rec.get('error'))[:100]}",flush=True)
                with open(os.path.join(OUT,"results.json"),"w",encoding="utf-8") as f: json.dump(records,f,ensure_ascii=False,indent=1)
                print(f"[checkpoint] {len(records)} records",flush=True)
                continue
            D=DATA[sysname]; X=D["X"]; Xf=D["Xf"]; Df=D["Df"]; dt=D["dt"]; std=D["std"]
            print(f"\n### {sysname} | {pname} | dt={dt}", flush=True)
            for val in spec["grid"]:
                try:
                    res,el=run_one(X.copy(),dt,pname,val,defaults)
                    rel=rel_rmse(res,Xf,Df)
                    rec=dict(system=sysname,param=pname,value=val,noise=0.0,equations=res.equations,
                             n_active=len(res.active_terms),rel_rmse=rel,max_rel_rmse=(max(rel) if rel else np.nan),seconds=el,error=None)
                except Exception as e:
                    rec=dict(system=sysname,param=pname,value=val,noise=0.0,equations=None,n_active=None,
                             rel_rmse=None,max_rel_rmse=np.nan,seconds=np.nan,error=str(e))
                records.append(rec)
                print(f"  {pname}={val:<6g} clean maxRel={rec['max_rel_rmse']:<9.2e} sec={rec['seconds']:<6.1f} eq={rec['equations']} ERR={str(rec.get('error'))[:100]}",flush=True)
            for noise in spec["noise"]:
                rng=np.random.default_rng(1000+int(noise*1000)); Xn=X+rng.normal(0,1,X.shape)*std*noise
                for val in spec["grid"]:
                    try:
                        res,el=run_one(Xn,dt,pname,val,defaults)
                        rel=rel_rmse(res,Xf,Df)
                        rec=dict(system=sysname,param=pname,value=val,noise=noise,equations=res.equations,
                                 n_active=len(res.active_terms),rel_rmse=rel,max_rel_rmse=(max(rel) if rel else np.nan),seconds=el,error=None)
                    except Exception as e:
                        rec=dict(system=sysname,param=pname,value=val,noise=noise,equations=None,n_active=None,
                                 rel_rmse=None,max_rel_rmse=np.nan,seconds=np.nan,error=str(e))
                    records.append(rec)
                    print(f"  {pname}={val:<6g} noise={noise:.0%} maxRel={rec['max_rel_rmse']:<9.2e} sec={rec['seconds']:<6.1f} eq={rec['equations']}",flush=True)
            with open(os.path.join(OUT,"results.json"),"w",encoding="utf-8") as f: json.dump(records,f,ensure_ascii=False,indent=1)
            print(f"[checkpoint] {len(records)} records",flush=True)
    import csv
    with open(os.path.join(OUT,"results.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["system","param","value","noise","n_active","max_rel_rmse","rollout_mse","rollout_rmse","seconds","error","equations"])
        for r in records:
            w.writerow([r["system"],r["param"],r["value"],r["noise"],r["n_active"],r["max_rel_rmse"],r.get("rollout_mse"),r.get("rollout_rmse"),r["seconds"],r["error"],("; ".join(r["equations"]) if r["equations"] else "")])
    print(f"\n[SAVED] {len(records)} records -> {OUT}")

if __name__ == '__main__':
    import runpy
    sys.path.insert(0, os.path.dirname(_HERE))
    if '--output-dir' not in sys.argv:
        sys.argv += ['--output-dir', os.path.join(os.path.dirname(_HERE), 'outputs', 'sensitivity_runs')]
    runpy.run_path(os.path.join(os.path.dirname(_HERE), 'run_sensitivity.py'), run_name='__main__')
