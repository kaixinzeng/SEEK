"""Verify all release checksums before installing dependencies (standard library only)."""
from pathlib import Path
import argparse,json,hashlib
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path);a=p.parse_args()
 expected=json.loads((ROOT/'manifest_sha256.json').read_text(encoding='utf-8'));failures=[]
 for name,digest in expected.items():
  f=ROOT/name
  if not f.is_file():failures.append({'path':name,'issue':'missing'})
  elif hashlib.sha256(f.read_bytes()).hexdigest()!=digest:failures.append({'path':name,'issue':'checksum mismatch'})
 report={'passed':not failures,'checked_files':len(expected),'failures':failures}
 if a.report:
  if a.report.exists():p.error('Choose a new report name')
  a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(report,indent=2))
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
