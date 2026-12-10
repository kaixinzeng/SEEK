# -*- coding: utf-8 -*-
# Multi-seed driver: launch each (system,param,value,noise,seed) as an isolated
# subprocess (robust to state pollution / temp-file locks), collect JSON, save
# results incrementally. Seeds: 7, 11, 13, 23, 42.
#
# window_length is scanned on real_pendulum (a real single-trajectory pendulum);
# the parameter only triggers windowing on single-trajectory input and has no
# effect on multi-trajectory systems. Results are written to
# results/window_length/real_pendulum/<value>/noisefree.txt (5 seed blocks), and
# seed_<s>.json acts as a resume marker (the 30 archived runs are detected and
# skipped automatically).
import sys, os, time, json, subprocess, csv

# In-package relative path (fixed in 2026-11: it used to point to another session directory).
_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, 'results_subprocess')
WORKER = os.path.join(_HERE, "worker.py")
PY = sys.executable
SEEDS = [7, 11, 13, 23, 42]

PARAMS = {
    "validation_fraction":                dict(grid=[0.15,0.20,0.25,0.30,0.40], systems=["vanderpol"], noise=[0.01]),
    "common_dag_resource_tier":           dict(grid=[1,2,3,4,5],                systems=["duffing"],   noise=[]),
    "max_active_per_dim":                 dict(grid=[3,5,7,9,12,15],             systems=["duffing"],   noise=[]),
    "mdl_complexity_weight":               dict(grid=[0.25,0.5,1.0,2.0,4.0],     systems=["vanderpol"], noise=[0.01,0.05]),
    "min_heldout_improvement_fraction":   dict(grid=[0.5,0.75,0.9,1.0],         systems=["vanderpol"], noise=[0.01]),
    "export_coef_rel_floor":              dict(grid=[0.001,0.005,0.01,0.05],     systems=["duffing"],   noise=[]),
    "structure_switch_delta_bic":         dict(grid=[0.5,1.0,2.0,4.0,8.0],      systems=["limit_cyc"], noise=[0.01]),
    "window_length":                      dict(grid=[16,24,32,40,48,96],         systems=["real_pendulum"], noise=[]),
}

# real_pendulum result layout (matches the archive: one noisefree.txt per value).
PEND_RESULTS = os.path.join(_HERE, 'results', 'window_length', 'real_pendulum')

def pend_value_dir(value):
    return os.path.join(PEND_RESULTS, f"{float(value)}")

def pend_txt(value):
    return os.path.join(pend_value_dir(value), 'noisefree.txt')

def pend_done_seeds(value):
    # Parse the archived noisefree.txt and return the set of completed seeds.
    tf = pend_txt(value)
    if not os.path.exists(tf):
        return set()
    seeds = set()
    for line in open(tf, encoding="utf-8"):
        if line.startswith("Seed:"):
            try:
                seeds.add(int(line.split(":")[1].strip()))
            except ValueError:
                pass
    return seeds

def pend_block(rec):
    return (
        f"Seed:      {rec['seed']}\n"
        f"Param:     window_length\n"
        f"Value:     {float(rec['value'])}\n"
        f"Noise:     0.0\n"
        f"Seconds:   {rec['seconds']}\n"
        f"Complexity: {rec['n_active']}\n"
        f"Rollout MSE: {rec['rollout_mse']:.6e}\n"
        f"Rollout RMSE: {rec['rollout_rmse']:.6e}\n"
        f"Equations:\n" + "\n".join(f"  {e}" for e in (rec['equations'] or [])) + "\n")

def save_pendulum_record(rec):
    # Append a new record to that value's noisefree.txt (preserving existing blocks).
    os.makedirs(pend_value_dir(rec["value"]), exist_ok=True)
    tf = pend_txt(rec["value"])
    sep = "\n----------------------------------------\n" if os.path.exists(tf) else ""
    with open(tf, "a", encoding="utf-8") as f:
        f.write(sep + pend_block(rec))


def run_case(system, param, value, noise, seed):
    t0=time.time()
    cmd=[PY, WORKER, "--system", system, "--param", param, "--value", repr(value),
         "--noise", repr(noise), "--seed", str(seed)]
    for attempt in range(3):
        p=subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode==0 and p.stdout.strip():
            try:
                rec=json.loads(p.stdout.strip().splitlines()[-1])
                if not rec.get("seconds") or rec["seconds"] != rec["seconds"]:
                    rec["seconds"]=time.time()-t0
                return rec
            except Exception:
                pass
        time.sleep(2)
    return dict(system=system,param=param,value=value,noise=noise,seed=seed,equations=None,n_active=None,
                rel_rmse=None,max_rel_rmse=float("nan"),rollout_mse=None,rollout_rmse=float("nan"),
                seconds=float("nan"),error=("worker fail: "+p.stderr[-200:]))

def main():
    os.makedirs(OUT, exist_ok=True)
    json_path=os.path.join(OUT,"results.json")
    records=[]
    if os.path.exists(json_path):
        try: records=json.load(open(json_path,encoding="utf-8"))
        except Exception: records=[]
    for r in records:
        if "seed" not in r: r["seed"]=11
    done={(r.get("system"),r.get("param"),r.get("value"),r.get("noise"),r.get("seed")) for r in records}
    for seed in SEEDS:
        for pname,spec in PARAMS.items():
            for sysname in spec["systems"]:
                for noise in [0.0]+spec["noise"]:
                    for val in spec["grid"]:
                        key=(sysname,pname,val,noise,seed)
                        if key in done: continue
                        # real_pendulum: seeds already present in the archived txt are skipped.
                        if sysname == "real_pendulum" and seed in pend_done_seeds(val):
                            done.add(key); continue
                        rec=run_case(sysname,pname,val,noise,seed)
                        records.append(rec); done.add(key)
                        if sysname == "real_pendulum" and rec.get("error") is None:
                            save_pendulum_record(rec)
                        metric = rec.get('rollout_rmse') if sysname == "real_pendulum" else rec['max_rel_rmse']
                        line=f"seed={seed:<3} {sysname:13s} {pname:30s} v={val:<7g} n={noise:<4g} err={metric:<9.2e} sec={rec['seconds']:<7.1f} eq={str(rec['equations'])[:60]} ERR={str(rec.get('error'))[:50]}"
                        print(line,flush=True)
                        with open(json_path,"w",encoding="utf-8") as f: json.dump(records,f,ensure_ascii=False,indent=1)
    with open(os.path.join(OUT,"results.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["system","param","value","noise","seed","n_active","max_rel_rmse","rollout_mse","rollout_rmse","seconds","error","equations"])
        for r in records:
            w.writerow([r["system"],r["param"],r["value"],r["noise"],r.get("seed"),r["n_active"],r["max_rel_rmse"],
                        r.get("rollout_mse"),r.get("rollout_rmse"),r["seconds"],r["error"],
                        ("; ".join(r["equations"]) if r["equations"] else "")])
    print(f"\n[SAVED] {len(records)} records -> {json_path}  (unique seeds: {sorted({r.get('seed') for r in records})})")

if __name__ == '__main__':
    import runpy
    sys.path.insert(0, os.path.dirname(_HERE))
    if '--output-dir' not in sys.argv:
        sys.argv += ['--output-dir', os.path.join(os.path.dirname(_HERE), 'outputs', 'sensitivity_runs')]
    runpy.run_path(os.path.join(os.path.dirname(_HERE), 'run_sensitivity.py'), run_name='__main__')
