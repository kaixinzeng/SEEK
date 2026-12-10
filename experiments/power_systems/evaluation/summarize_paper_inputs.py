"""Summarize the current power-system manuscript results, preserving infinite all-ten medians."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve()
    if out.exists():p.error('Choose a fresh output directory.')
    out.mkdir(parents=True)
    source=ROOT/'paper_inputs/main/tables/all_480runs_resource_aligned_memory_audited.csv'
    df=pd.read_csv(source);rows=[]
    for (system,dt,method),group in df.groupby(['machines','dt','display_method'],sort=True):
        if len(group)!=10 or group.seed.nunique()!=10:raise ValueError('Expected exactly 10 unique seeds per condition.')
        mse=group.MSE.to_numpy(float)
        if np.isnan(mse).any():raise ValueError('Missing MSE is different from a completed infinite rollout.')
        rows.append(dict(machines=system,dt=dt,method=method,n_total=10,n_finite=int(np.isfinite(mse).sum()),
                         mse_median=float(np.median(mse)),mse_finite_median=float(np.median(mse[np.isfinite(mse)])) if np.isfinite(mse).any() else np.nan,
                         complexity_median=float(np.median(group.complexity)),training_seconds_median=float(np.median(group.train_seconds))))
    pd.DataFrame(rows).to_csv(out/'paper_summary_48groups.csv',index=False,float_format='%.17g')
    df.to_csv(out/'paper_per_seed_480.csv',index=False,float_format='%.17g')
    (out/'provenance.json').write_text(json.dumps(dict(source=str(source.relative_to(ROOT)),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        batch='80 complete-native SEEK fits plus 400 retained baseline fits',training=False,
        aggregation='Unconditional ten-run median; finite subset is a separate display field. Current inputs use the new 80 native SEEK fits; old SEEK models are excluded.'),indent=2))
    print(out)


if __name__=='__main__':main()
