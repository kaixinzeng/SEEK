# HSPC reproduction protocol

Commands in this document run from the HSPC experiment directory. The paper uses five streamline panels and a cell-type legend; the SI describes pseudotime, neural-ODE proxy trajectories, temporal sampling, PC-to-UMAP projection and positive-pseudotime direction fractions. Fixed figures and fields are in figures/ and results/; new output belongs in outputs/.

## Actual identification input

`data/bio/rollout30.npz` contains X_rollout with shape 51x31x50 (trajectory, pseudotime, PCA state), t with 31 equally spaced points from 0 to 1, and X0/init_indices linking initial states to hspc_30.h5ad X_pca.

| Suffix | Intervals | Visible points | Time indices | T |
| --- | ---: | ---: | --- | ---: |
| 05 | 5 | 6 | 0,6,12,18,24,30 | .200 |
| 06 | 6 | 7 | 0,5,10,15,20,25,30 | .167 |
| 10 | 10 | 11 | 0,3,6,9,12,15,18,21,24,27,30 | .100 |
| 15 | 15 | 16 | 0,2,4,...,28,30 | .067 |
| 30 | 30 | 31 | 0,1,2,...,29,30 | .033 |

All conditions share 41 training and 10 independent test trajectories using outer seed 1234567. Complete indices are in the five model JSONs and INPUT_MANIFEST.json.

## Fixed settings and training

Internal validation seed=11, validation fraction=.25, max active terms/dimension=9, resource tier=1, MDL weight=.01, minimum held-out improvement fraction=.8, relative export threshold=.005, BIC-switch threshold=1.0, maximum workers=48. Historical records retain actual times, errors, equations, terms and full coefficient matrices.

```bash
python scripts/run_seek_identification.py --rates 5 --workers 1 --output outputs/rate05_new
python scripts/run_seek_identification.py --rates 5,6,10,15,30 --workers 1 --output outputs/all_rates_new
```

The active rate-30 engine is supplied in this module. Its current SHA-256 is recorded in the root docs/provenance/ENGINE_VERSIONS.csv.

Use one worker on Windows. Other platforms may increase workers according to available resources. Full neural-ODE training and UMAP projection require the separate environments documented here.

## Metrics and figures

Root archive replay uses h5py, cell UMAP coordinates, pseudotime and cached projected fields to recompute direction fractions and plots. It does not use the neural-ODE checkpoint or recompute projection. The fractions are approximately .811351, .802390, .807018, .802390 and .805091.

For full projection, install requirements-plotting.txt and run scripts/plot_bio_streamlines.py. It invokes the supplied node.py, loads the five symbolic fields, evaluates velocities in 50-dimensional PC space and projects with the fixed scDiffEq 1.1.0 snapshot. It does not refit SEEK. Use a fresh output directory.

## Data source and proxy boundary

The processed HSPC object derives from Qin et al. HRA000084 and the paper's SpaTrack pipeline, with pseudotime, 31 discrete slices, PCA and UMAP. The supplied rollout is the fixed neural-ODE proxy output used for identification. Only regenerating that proxy from the processed object requires node.ckpt and the original proxy training/export environment. Input hashes are in INPUT_MANIFEST.csv and structured field details in INPUT_MANIFEST.json.

## Input files

`data/bio/` is the fixed input root.

| File | Content |
| --- | --- |
| hspc_30.h5ad | Processed object with 3,025 cells, 12,880 genes, 50 PCs, UMAP, pseudotime, discrete times and cell types |
| rollout30.npz | Actual SEEK input: X_rollout has shape 51x31x50; t has 31 points; X0/init_indices identify the initial cells |
| koopman_out_rate_*.json | Five archived symbolic fields with complete run metadata |
| node.py | Model loading, PC-space velocities, scDiffEq projection and streamline rendering |

Source: Qin et al., human HSPC dataset HRA000084, DOI 10.1038/s41421-020-00223-4, processed by the paper's SpaTrack workflow. The supplied processed object is the exact reproduction input; an accession alone does not replace it.

Hashes and field/sampling/split details are in `docs/INPUT_MANIFEST.csv` and `docs/HSPC_REPRODUCTION.md`. The fixed scDiffEq 1.1.0 snapshot is in `third_party/scDiffEq/`.

## Commands

From this experiment directory, archive replay and full projection use different
environments and fresh output paths:

```bash
python scripts/reproduce_cached.py --output-dir outputs/cached_replay
python -m pip install -r requirements-plotting.txt
python scripts/plot_bio_streamlines.py --output-dir outputs/projection/figures --field-dir outputs/projection/fields --legend-output outputs/projection/celltype_legend.pdf
```

From the repository root, run one or all SEEK sampling conditions:

```bash
python scripts/train.py --module hspc -- --rates 5 --workers 1 --output outputs/hspc_one
python scripts/train.py --module hspc -- --rates 5,6,10,15,30 --workers 1 --output outputs/hspc_all
```

Add `--dry-run` to inspect the fitting plan. Paper Figure 6g is assembled with
the power-system panels by the root all-module replay. Source references are
listed in [external code and data](../../../docs/THIRD_PARTY.md).
