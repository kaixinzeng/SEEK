"""Reproduce Figure 5 and SI Figures 2--4 from the bundled audited inputs."""
from pathlib import Path
import argparse,csv,json,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--figures',choices=['all','main','tradeoff','phase'],default='all')
    p.add_argument('--include-times',action='store_true',help='Also draw optional time-series plots; excluded from current SI')
    p.add_argument('--input-root',type=Path,default=ROOT/'paper_inputs',help='Release reference inputs by default; use --input-root for an explicit alternative')
    args=p.parse_args();out=args.output_dir.resolve();inputs=args.input_root.resolve()
    if out.exists():p.error('Choose a fresh output directory')
    out.mkdir(parents=True)
    commands=[]
    if inputs == (ROOT/'paper_inputs').resolve():
        commands.append([sys.executable,'-B',str(ROOT/'evaluation/summarize_paper_inputs.py'),'--output-dir',str(out/'statistics')])
    render=ROOT/'plot/renderers'
    if args.figures in ['all','main']:
        commands.append([sys.executable,'-B',str(render/'main_figure.py'),'--input-dir',str(inputs/'main'),'--output-dir',str(out/'main')])
    if args.figures in ['all','tradeoff']:
        commands.append([sys.executable,'-B',str(render/'tradeoff.py'),'--input-dir',str(inputs/'tradeoff'),'--out',str(out/'tradeoff')])
    if args.figures in ['all','phase']:
        commands.append([sys.executable,'-B',str(render/'phase_portraits.py'),'--input-dir',str(inputs/'phase'),'--output-dir',str(out/'phase'),*(['--include-times'] if args.include_times else [])])
    for cmd in commands:subprocess.run(cmd,cwd=ROOT,check=True)
    mapping=[('main/Main/Figure5_axis_titles_refined_20261030','Figure5'),
        ('tradeoff/MSE_runtime_2x4_shared_VAR_paperstyle','Supplementary_Figure2'),
        ('phase/power_coarse_phase_test0_largefont','Supplementary_Figure3'),
        ('phase/power_coarse_phase_test1_largefont','Supplementary_Figure4')]
    files=[]
    for src,dst in mapping:
        for ext in ['pdf','svg','png']:
            source=out/(src+'.'+ext)
            if source.exists():
                shutil.copy2(source,out/(dst+'.'+ext));files.append(dst+'.'+ext)
    (out/'figure_manifest.json').write_text(json.dumps(dict(inputs=str(inputs),files=files,training=False,new_timing=False,commands=commands),indent=2),encoding='utf-8')
    html='<!doctype html><meta charset="utf-8"><title>Power-system figures</title><style>body{max-width:1000px;margin:30px auto;font:17px/1.6 sans-serif}img{width:100%}</style>'
    for stem in ['Figure5','Supplementary_Figure2','Supplementary_Figure3','Supplementary_Figure4']:
        if (out/(stem+'.png')).exists():html+=f'<h2>{stem}</h2><a href="{stem}.pdf">PDF</a> · <a href="{stem}.svg">SVG</a><img src="{stem}.png">'
    (out/'index.html').write_text(html,encoding='utf-8')
    print('[figures] '+str(out))

if __name__=='__main__':main()
