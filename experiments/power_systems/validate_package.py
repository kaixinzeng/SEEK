"""Validate runnable package paths, exact historical data, sources and model exports."""
from pathlib import Path
import argparse,ast,csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path);a=p.parse_args()
    report={};errors=[]
    def check(name,fn):
        try:report[name]=fn();print('[PASS] '+name,flush=True)
        except Exception as e:errors.append(dict(check=name,error=str(e)));print('[FAIL] '+name+': '+str(e),flush=True)
    def syntax():
        files=[q for q in ROOT.rglob('*.py') if not any(x in q.parts for x in ('.envs','.runtime','new_runs','__pycache__'))]
        for q in files:ast.parse(q.read_text(encoding='utf-8-sig'),filename=str(q))
        return len(files)
    check('syntax',syntax)
    sys.path.insert(0,str(ROOT/'utils/core'))
    import beginner_support as B,benchmark_support as S
    check('scientific_source_hashes',lambda:S.verify_sources(ROOT/'utils/core'))
    def data():
        result=[]
        for r in table(ROOT/'docs/historical_input_map.csv'):
            case=r['case'].removeprefix('case');cfg=B.configuration(B.project('dt001' if float(r['dt'])==.01 else 'mixed_dt',case))
            folder,meta=B.verify_dataset(cfg)
            if sha(ROOT/r['path'])!=r['historical_sha256']:raise ValueError('Original input identity differs')
            if not B.read(folder/'numerical_control.json')['passed']:raise ValueError('Ground-truth numerical control failed')
            result.append(dict(system=r['system'],dt=r['dt'],sha256=r['historical_sha256']))
        if len(result)!=8:raise ValueError('Expected eight conditions')
        return result
    check('eight_original_datasets',data)
    def models():
        from equation_tools import parse_and_prepare_equations
        coverage=table(ROOT/'provenance/archive_coverage.csv')
        if len(coverage)!=400:raise ValueError('Expected 400 baseline models')
        names={'SEEK':'koopman.json','PSE':'pse_result.yaml','WSINDy':'params.json','SINDy':'params.json','PySR':'params.json','EQL':'params.json'}
        for r in coverage:
            folder=ROOT/r['directory'];dimension=2*int(r['system'].split('_')[0])
            parse_and_prepare_equations(folder/'equations_eval.txt',dimension)
            if not (folder/names[r['method']]).is_file():raise ValueError('Native record missing')
            if B.read(folder/'metrics.json')['evaluation_variant']!='original_export':raise ValueError('Expected original export branch')
        current=table(ROOT/'provenance/reference_models.csv')
        if len(current)!=480:raise ValueError('Expected 480 current manuscript models')
        native=[x for x in current if x['method']=='SEEK']
        if len(native)!=80:raise ValueError('Expected 80 complete-native SEEK models')
        for row in current:
            if sha(ROOT/row['model'])!=row['sha256']:raise ValueError('Current model checksum mismatch')
        for row in native:
            parse_and_prepare_equations(ROOT/row['model'],2*int(row['system'].split('_')[0]))
            if not B.read((ROOT/row['model']).with_name('koopman.json'))['serialization_check']['passed']:raise ValueError('Native serialization check failed')
        if list((ROOT/'power_systems').glob('*/results/SEEK')):raise ValueError('Removed historical SEEK results unexpectedly present')
        return dict(baseline_exports=400,native_SEEK_exports=80,total=480,old_SEEK_models=0)
    check('native_models_and_strict_numbering',models)
    check('private_psrn_repair',lambda:sha(ROOT/'utils/core/pse_overlay/psrn/model/regressor.py')==sha(ROOT/'utils/core/regressor.py') or (_ for _ in ()).throw(ValueError('Private repair differs')))
    def manifest():
        p=ROOT/'manifest_sha256.json'
        if not p.exists():return 'not finalized'
        expected=B.read(p)
        for name,digest in expected.items():
            if sha(ROOT/name)!=digest:raise ValueError('Package checksum differs: '+name)
        return len(expected)
    check('manifest',manifest)
    report.update(passed=not errors,errors=errors,new_training_executed=False)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=not errors,errors=len(errors)),indent=2))
    if errors:raise SystemExit(1)
if __name__=='__main__':main()
