"""Read installed versions/VCS metadata from configured interpreters; never install."""
from pathlib import Path
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parent
CHECKS={
 'SEEK':('PY_HANDI','power_env',['numpy','scipy','sympy']),
 'PSE':('PY_PSE','power_env',['numpy','torch','pandas','sympy','psrn']),
 'WSINDy':('PY_WSINDY','wsindy_env',['numpy','scipy','pysindy','findiff']),
 'SINDy':('PY_SINDY','wsindy_env',['numpy','scipy','pysindy','findiff']),
 'PySR':('PY_PySR','my_pysr_env',['pysr','juliacall','juliapkg','numpy']),
 'EQL':('PY_EQL','eql_mdbench',['jax','flax','optax','scikit-learn','findiff'])}
PROBE='''import importlib.metadata as D,json,platform,sys
from urllib.parse import urlsplit,urlunsplit
packages=json.loads(sys.argv[1]);result={}
for name in packages:
 try:
  dist=D.distribution(name);url=dist.read_text('direct_url.json');vcs=json.loads(url) if url else None
  if vcs and 'url' in vcs:
   s=urlsplit(vcs['url']);vcs['url']=urlunsplit((s.scheme,s.hostname or '',s.path,'',''))
  result[name]={'version':dist.version,'direct_url':vcs,'distribution_path':str(dist.locate_file(''))}
 except D.PackageNotFoundError:result[name]={'status':'distribution_metadata_not_found'}
print(json.dumps({'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':result}))
'''
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--current-python',action='store_true',help='Audit current interpreter only; not a proof that all training environments work')
    p.add_argument('--allow-incomplete',action='store_true');a=p.parse_args();out=a.output_dir.resolve()
    if out.exists():p.error('Choose a fresh output directory')
    out.mkdir(parents=True);rows=[]
    for method,(variable,environment,packages) in CHECKS.items():
        python=sys.executable if a.current_python else os.environ.get(variable,str(Path.home()/'.conda/envs'/environment/'bin/python'))
        record=dict(method=method,interpreter=python,scope='metadata only; no import/API/fit verification')
        try:
            r=subprocess.run([python,'-c',PROBE,json.dumps(packages)],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60,check=True)
            record['observed']=json.loads(r.stdout.strip().splitlines()[-1]);record['status']='collected'
            record['missing_distributions']=[k for k,v in record['observed']['packages'].items() if 'status' in v]
            if record['missing_distributions']:record['status']='incomplete'
        except (OSError,subprocess.SubprocessError,ValueError) as e:record.update(status='unavailable',error=type(e).__name__+': '+str(e))
        rows.append(record)
    complete=all(r['status']=='collected' for r in rows)
    (out/'environment_versions.json').write_text(json.dumps(dict(records=rows,complete=complete,
        current_python_only=a.current_python,note='Missing VCS metadata requires owner-supplied repository/commit. Distribution versions alone do not identify custom PSRN patches or Julia Project/Manifest.'),indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(out),complete=complete,training_performed=False),indent=2))
    if not complete and not a.allow_incomplete:raise SystemExit(1)
if __name__=='__main__':main()
