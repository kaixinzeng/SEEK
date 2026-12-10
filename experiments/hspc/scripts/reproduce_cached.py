"""Recompute direction metrics and redraw archived UMAP fields without neural training."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_bio_streamlines import PAPER_CELLTYPE_PALETTE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = a.output_dir.resolve()
    if out.exists():
        p.error('Choose a fresh output directory.')
    out.mkdir(parents=True)
    subprocess.run([sys.executable, '-B', str(root/'scripts/compute_bio_metrics.py'),
                    '--output', str(out/'metrics.csv')], check=True)
    data = root/'data/bio/hspc_30.h5ad'
    with h5py.File(data) as f:
        xy = f['obsm/X_UMAP'][:]
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in f['obs/cluster/categories'][:]]
        codes = f['obs/cluster/codes'][:]
    sources = [data]
    for rate in ['05', '06', '10', '15', '30']:
        cache = root/f'results/bio_fields/rate_{rate}.npz'
        sources.append(cache)
        with np.load(cache) as z:
            grid, field = z['grid'], z['field']
        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
        for i, name in enumerate(names):
            points = xy[codes == i]
            ax.scatter(points[:, 0], points[:, 1], s=5, color=PAPER_CELLTYPE_PALETTE[name], label=name, alpha=.7)
        ax.streamplot(grid[0], grid[1], field[0], field[1], color='#303030', linewidth=.55, density=1.2, arrowsize=.6)
        ax.set(xlabel='UMAP 1', ylabel='UMAP 2', title=f'SEEK — {int(rate)} sampling intervals')
        ax.legend(loc='center left', bbox_to_anchor=(1, .5), markerscale=2, frameon=False)
        for ext in ['png', 'pdf']:
            fig.savefig(out/f'rate_{rate}.{ext}', dpi=180)
        plt.close(fig)
    (out/'provenance.json').write_text(json.dumps({
        'mode': 'archived field replay', 'training': False,
        'projection_recomputed': False,
        'note': 'Coordinates and labels read from h5ad; fixed fields exported by node.py/scDiffEq. '
                'To recompute the projection use plot_bio_streamlines.py with requirements-plotting.txt.',
        'inputs': {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}}, indent=2))


if __name__ == '__main__':
    main()
