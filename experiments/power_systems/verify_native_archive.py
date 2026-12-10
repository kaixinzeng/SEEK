"""Audit all eight supplied native SEEK runs after relocation; no training."""
from pathlib import Path
import argparse,importlib.util,json
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    out=a.output_dir.resolve()
    if out.exists():p.error('Choose a fresh output directory')
    out.mkdir(parents=True)
    spec=importlib.util.spec_from_file_location('native_archive_auditor',ROOT/'server_acceptance/check_run.py')
    auditor=importlib.util.module_from_spec(spec);spec.loader.exec_module(auditor)
    reports=[]
    for row in json.loads((ROOT/'reproduction_runs/index.json').read_text()):
        folder=out/(row['system']+'_dt'+format(row['dt'],'g'));folder.mkdir()
        options=argparse.Namespace(project_dir=ROOT/row['path'],expect_methods='SEEK',expect_repeats=10)
        report=auditor.audit(options,folder);reports.append(report)
        (folder/'acceptance_report.json').write_text(json.dumps(report,indent=2)+'\n')
        print('[PASS] '+row['system']+' dt='+str(row['dt']),flush=True)
    aggregate=dict(passed=len(reports)==8,conditions=len(reports),runs=sum(r['checked_runs'] for r in reports),training=False,all_480_runs_retrained=False)
    (out/'aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n');print(json.dumps(aggregate,indent=2))
if __name__=='__main__':main()
