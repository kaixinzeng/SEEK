# External code and data

Fixed source snapshots, patches and exact inputs take precedence over project homepages. Paths below are relative to the corresponding experiment directory under `experiments/`.

| Module | Fixed material and source evidence | Usage |
| --- | --- | --- |
| Core / canonical | Root requirements; canonical requirements.txt and environment.yml preserve the recorded Windows environment | Demo/model evaluation does not require baseline training. |
| Real | environments/requirements-*.txt; utils/pse_configs/regressor.py; docs/PROTOCOL.md | PSRN 0.1.2 plus the supplied regressor patch. Raw acquisition/preprocessing and the provided processed-input starting point are documented separately. |
| Power | THIRD_PARTY_NOTICES.txt; docs/protocol.md; utils/vendor/psrn_original/; utils/core/pse_overlay/psrn/ | Original snapshots and private patches are retained without inventing a git commit. Shared site-packages are not patched. |
| MDBench | docs/MDBENCH_REPRODUCTION.md; reproduction/source/; configs/mdbench_tasks.csv | All 315 actual NPZ inputs are supplied. Figure 4a and SI baseline recovery columns use Tables A5/A6; Figure 4b-g use run archives. |
| HSPC | third_party/scDiffEq/ (1.1.0); data/bio/node.py; docs/INPUT_MANIFEST.csv; docs/HSPC_REPRODUCTION.md | The h5ad, proxy trajectories, five models and field caches are supplied. The active rate-30 engine and its checksum are supplied. |
| Ablation / sensitivity | Base/patched engines and patch generator; complete dataset/ | Self-contained engines and actual pendulum inputs. Default protocol uses validation .30 and limit-cycle dt .1; the archive protocol remains .25 and 1.1. |

Six English README files owned by the bundled MDBench/scDiffEq dependencies retain their original names and content. Dependency LICENSE/NOTICE files are unchanged. The project's own code is distributed under the root MIT license. Bundled
third-party material retains its applicable upstream terms and attribution.

## Related data and methods

- MDBench: Bideh, Georgievska and Gryak, *MDBench: Benchmarking Data-Driven
  Methods for Model Discovery*, [arXiv:2509.20529](https://doi.org/10.48550/arXiv.2509.20529).
  Fixed benchmark data: [Zenodo record](https://doi.org/10.5281/zenodo.17611099).
- HSPC source: Qin et al., *Integrated decoding hematopoiesis and leukemogenesis
  using single-cell sequencing and its medical implication*, Cell Discovery 7,
  2 (2021), [DOI](https://doi.org/10.1038/s41421-020-00223-4), accession HRA000084.
- SpaTrack: Shen et al., *Inferring cell trajectories of spatial transcriptomics
  via optimal transport analysis*, Cell Systems 16, 101194 (2025),
  [DOI](https://doi.org/10.1016/j.cels.2025.101194).
- scDiffEq: Vinyard et al., *Learning cell dynamics with neural differential
  equations*, Nature Machine Intelligence 7, 1969-1984 (2025),
  [DOI](https://doi.org/10.1038/s42256-025-01150-3).
- Transport metric: Feydy et al., *Interpolating between Optimal Transport and
  MMD using Sinkhorn Divergences*, AISTATS, PMLR 89, 2681-2690 (2019).
