"""Check packaged data, or regenerate identical-protocol data in a fresh folder."""
from pathlib import Path
import argparse,json,os,sys
from utils.run_experiment import ROOT,CORE,SYSTEMS,system_key

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--system',default='all')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--dt',type=float)
    group.add_argument('--all-dts',action='store_true')
    p.add_argument('--check',action='store_true',help='Read-only shape/hash/numerical-control validation')
    p.add_argument('--output-dir',type=Path,help='Fresh destination for regenerated data; required without --check')
    args=p.parse_args()
    sys.path.insert(0,str(CORE))
    import beginner_support as B
    import generate_datasets as G
    names=list(SYSTEMS) if args.system=='all' else [system_key(args.system)]
    selected=[]
    for name in names:
        case,n,large=SYSTEMS[name]
        dts=[.01,large] if args.all_dts or args.dt is None else [args.dt]
        for dt in dts:
            if dt not in [.01,large]:p.error(f'{name}: dt must be .01 or {large}')
            cfg=B.configuration(B.project('dt001' if dt==.01 else 'mixed_dt',case))
            selected.append((name,cfg))
    if args.check:
        for name,cfg in selected:
            path,meta=B.verify_dataset(cfg)
            control=B.read(path/'numerical_control.json')
            if control['passed'] is not True:raise ValueError('Failed numerical control: '+str(path))
            print('[PASS] '+name+f" dt={cfg['dt']:g}; 12x21x{2*cfg['machines']}; eval_dt={cfg['eval_dt']:g}; "+str(path))
        return
    if not args.output_dir:p.error('Use --check, or provide a new --output-dir to regenerate')
    destination=args.output_dir.resolve()
    if destination.exists():p.error('Destination already exists; choose a fresh directory')
    destination.mkdir(parents=True)
    def data_folder(cfg):return destination/f"{cfg['machines']}_machine"/('dt'+format(cfg['dt'],'g'))
    B.data_folder=data_folder;G.data_folder=data_folder
    for name,cfg in selected:G.generate(cfg)
    print('[generated] '+str(destination))

if __name__=='__main__':main()
