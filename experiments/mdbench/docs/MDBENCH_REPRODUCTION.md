# MDBench reproduction protocol

Commands run from the MDBench experiment directory. Main Figure 4a shows complete clean recovery by system and method; b-c compare vector-field NMSE and complexity across 63 systems and five noise conditions; d-g show eight parameter estimates for four representative systems. Clean SEEK recovery is 34/63 and PySR is 14/63; runtime by dimension is in the SI.

Use the first 80% of each NPZ's time points for fitting and the final 20% for testing against clean derivatives du. Noise is already present in u and must not be added again. SEEK uses seed11, validation fraction .25, at most 9 active terms/dimension, max_windows=16 and window_length=48. The scheduler uses four jobs and a 1800 s condition timeout. Exact configurations and task/input hashes are in configs/seek_mdbench.json and configs/mdbench_tasks.csv.

```bash
python scripts/run_seek_representative.py --dataset population-growth-naive --snr Clean --output outputs/representative_new
```

For all 315 SEEK conditions:

```bash
cd reproduction/source
conda env create -f mdbench/algorithms/ode/seek/environment.yml
./run.sh --algorithm seek --data_type ode --dataset_path data --with_noise --result_dir outputs/seek_new --n_jobs 4 --timeout 1800 --env_name mdbench-seek
```

Run `cd ../..` to return to the experiment directory. Without --with_noise, run the 63 clean conditions; --dataset selects one system. SEEK records are written to seek-ode.jsonl. Nine-method environments and scheduling are described below.

The automatic polynomial comparator passes 26 systems. Eight non-polynomial cases are checked after alias normalization and exact algebraic expansion by scripts/build_manual_recovery_evidence.py. All 25 nonzero coefficient errors are within 5% and functional supports match, giving 34/63 total recoveries. Per-term evidence is in docs/evidence/.

`python scripts/reproduce.py --output-dir outputs/replayed_new` rebuilds statistics and figures from the fixed archive without fitting. New results do not overwrite results/ or figures/.

The replay passes its freshly rebuilt `mdbench_full_table.csv` to the combined
plotter using `--recovery-table`. This produces all seven main-figure panels,
the 63-system recovery matrix, method counts and a `figure4_audit.json` with input
hashes. Baseline recovery decisions come from Tables A5/A6; NMSE, complexity and
parameter panels use actual run records. This source distinction is retained in
the figure caption and audit. The clean recovery matrix is not recomputed by
thresholding NMSE.

## Input data

The 315 NPZ files used in the experiments are in `reproduction/source/data/ode/`. Each dataset has a clean `<dataset>.npz` and noisy `_snr_40`, `_30`, `_20`, `_10` files.

Each file contains monotone time `t`, observed states `u` with shape `(n_time,n_state)`, and clean true derivatives `du` with the same shape for test NMSE. Use the first floor(.8*N) points for fitting and the final floor(.2*N) for testing; states are u0,u1,... . Exact hashes, shapes, time ranges and splits are in `configs/mdbench_tasks.csv`.

The original supplied source archive SHA-256 is cc5be360c6460d0735c6839169e0df81dd5e9cb78b3e7c6426ccf3b8447fc325; the official dataset DOI is 10.5281/zenodo.17611099. Exact NPZ inputs are bundled, so no download or noise regeneration is necessary. The Rössler directory names were corrected from corrupted encoding while preserving every data byte.

## Baseline sources and versions

Main-text NMSE, complexity and runtime figures read results/mdbench_combined.csv, derived from actual reproduction/source/result-fresh/*.jsonl records. There are 2,830 records: 310 for End2end and 315 for each of the other eight methods. All 315 method records for this project use SEEK.

Figure 4a and SI baseline recovery columns read results/mdbench_original_tables.csv, a transcription of the original MDBench Tables A5–A6. The SEEK column uses this package's clean records and recovery audit. The combined plotting entry consumes the rebuilt results/mdbench_full_table.csv and exports its binary matrix and totals. These sources are not described as one new experiment.

The referenced paper is arXiv:2509.20529 (DOI 10.48550/arXiv.2509.20529); official data DOI: 10.5281/zenodo.17611099. The exact supplied source/data snapshot is bundled under reproduction/source/. The original mdbench.zip SHA-256 is cc5be360c6460d0735c6839169e0df81dd5e9cb78b3e7c6426ccf3b8447fc325.

SEEK engine SHA-256: 5295f048b8dec0863eb56d9097ad0cc9b1681b708bd12d89877df5e06a9d68ee. Adapter hashes are in configs/INPUT_MANIFEST.json. Baseline environments are in reproduction/source/server_envs/ and SEEK's environment is mdbench/algorithms/ode/seek/environment.yml within that source tree.

Archived baseline tables can be checked without retraining. Full new baseline runs use the supplied adapters/environments; timings depend on hardware and library versions. The representative SEEK fit uses its own fixed inputs and configuration.

## Figure calculations

Performance panels read the archived dataset-condition results and retain records with both finite derivative NMSE and finite expression complexity. Box quartiles and 1.5-IQR whiskers are computed on raw values; axes are logarithmic and all outliers are displayed. Each system-condition contributes one archived result, not repeated fits. SEEK has 63 valid records per metric and noise condition.

The clean physical-parameter comparison uses SEEK, SINDy, ESINDy, PySR, Operon, EQL, uDSR, ODEFormer and End2end. Reference equations come from MDBench's registry:

| System | Reference | Parameters |
| --- | --- | --- |
| Autocatalysis | dx/dt=k_e*x-k_minus1*x^2 | k_e=2.1, k_minus1=.5 |
| Language death | dx/dt=c_0-(c_0+c_1)*x | c_0=.32, c_1=.28 |
| SIR | dS/dt=-k*S*I; dI/dt=k*S*I-gamma*I | k=.4, gamma=.314 |
| Glycolytic oscillator | dx/dt=-x+a*y+x^2*y; dy/dt=b-a*x-x^2*y | a=2.4, b=.07 |

The glycolytic second equation uses the archived -a*x exactly. Parameter meanings follow the equations and constant ordering rather than the reversed prose descriptions in some registry entries.

Parse decimal coefficients as exact rationals and expand algebraic products. Extract explicit target monomials; retain non-polynomial additive residuals without Taylor expansion, local linearization, polynomial division, projection or refitting. For an explicit affine language equation A+B*x, use c_0=A and c_1=-B-A; both terms must be present.

For k and a, both state-equation occurrences must be extractable. Average the two signed estimates first, then compute 100*abs(estimate-truth)/abs(truth). A missing or zero target coefficient is NR (target structure not recovered), with no numerical error assigned. An extractable parameter remains comparable when other terms are missing or spurious; small coefficient error does not establish full equation recovery. Support flags remain in the audit.

There are 72 parameter comparisons: 52 extractable and 20 NR, with 90 equation-specific occurrences retained separately. No uncertainty bars are inferred from these single outcomes.

Panel a shows the clean recovery matrix; b-c show vertical performance
distributions; d-g each contain two quantities from one system. Numerical annotations are vertical; NR sits above an empty bar's x-axis. Lower panels have no horizontal grid, and method names are not bold. Axis titles use 6.2 pt and method labels 4.8 pt; upper panels retain light horizontal grids. Colors are fixed in the plotting script. PSE is not a method in this MDBench comparison. Display-label translation changes no values or extraction decisions.

## Eight additional recovery decisions

These eight systems contain absolute-value, exponential, trigonometric or rational terms and were not directly classified by the polynomial comparator. Normalize variable aliases, expand algebraic products explicitly, and compare every nonzero coefficient. Each relative error must be at most 5%.

| ID | Dataset | Canonical reference | Canonical fitted equation | Maximum relative coefficient error | Decision |
|---:|---|---|---|---:|---|
| 3 | population-growth-carrying-capacity | `0.79*x0 - (0.79/74.3)*x0^2` | `0.79000881*x0 - 0.010632697*x0^2` | 0.0012% | Pass |

Note: Abs(x0^2)=x0^2 because x0^2 is nonnegative.

| 21 | dimensionally-reduced-sir | `1.2 - 0.2*x0 - exp(-x0)` | `1.2000111 - 0.20001296*x0 - 1.0000045*exp(-x0)` | 0.0065% | Pass |

Note: Variable aliases u0 and x0 are identified.

| 23 | overdamped-pendulum | `0.21 - sin(x0)` | `0.2099867 - 1.0002251*sin(x0)` | 0.0225% | Pass |

Note: The constant and sine support are identical.

| 28 | pendulum-without-friction | `[x1, -0.9*sin(x0)]` | `[0.99999908*x1, -0.90000838*sin(x0)]` | 0.0009% | Pass |

Note: Both state equations have identical support.

| 34 | frictionless-bead | `[x1, sin(x0)*cos(x0) - 0.93*sin(x0)]` | `[1.0000011*x1, 1.0007743*sin(x0)*cos(x0) - 0.93064003*sin(x0)]` | 0.0774% | Pass |

Note: The fitted product is expanded before coefficient comparison.

| 42 | cdima-reaction | `[8.9-x0-4*x0*x1/(1+x0^2), 1.4*x0-1.4*x0*x1/(1+x0^2)]` | `[8.9131146-1.0003674*x0-4.0088339*x0*x1/(1+x0^2), 1.4006636*x0-1.4018796*x0*x1/(1+x0^2)]` | 0.2208% | Pass |

Note: The second true equation is expanded from 1.4*x0*(1-x1/(1+x0^2)).

| 43 | driven-pendulum-linear-damping | `[x1, 1.67-sin(x0)-0.64*x1]` | `[0.99999849*x1, 1.6700118-1.0000466*sin(x0)-0.63996582*x1]` | 0.0053% | Pass |

Note: Both equations have identical support after alias normalization.

| 51 | oscillator-death-model | `[1.432+sin(x1)*cos(x0), 0.972+sin(x1)*cos(x0)]` | `[1.4319402+0.99990074*sin(x1)*cos(x0), 0.97194241+0.99990559*sin(x1)*cos(x0)]` | 0.0099% | Pass |

Note: The shared nonlinear term is checked separately in both outputs.

Per-term reference values, estimates and relative errors are in `docs/evidence/manual_recovery_coefficients.csv`. The script fails if any error exceeds 5%; all supplied terms pass.

## Full nine-method reruns

Run the commands in this section from `experiments/mdbench/reproduction/source/`.
From the experiment directory, first run `cd reproduction/source`. The original framework supports nine methods over 63 systems and five noise conditions (315 tasks per method): SINDy, ESINDy, PySR, Operon, EQL, uDSR/DSO, ODEFormer, End2end and SEEK.

### Environments

```bash
bash create_all_ode_envs.sh
```

| Environment | Methods |
| --- | --- |
| dongming | SINDy, ESINDy, PySR, final plotting |
| dongming-numpy2 | Operon, EQL |
| dongming-dso | uDSR/DSO |
| dongming-odeformer | ODEFormer |
| dongming-e2e | End2end |
| mdbench-seek | SEEK |

These YAML files capture the supplied recorded environments. The setup script preserves an existing same-named environment, clears proxy variables and disables user pip configuration; accessible package sources or matching offline dependencies are required. For pretrained methods, verify model.pt/odeformer.pt and follow the original framework's acquisition instructions if absent. SEEK does not require these weights.

### Fresh runs and resume

This package includes historical result-fresh/ records. Always choose a new output directory for new experiments:

```bash
bash run_all_ode_experiments.sh outputs/new_all_methods
```

Defaults are four jobs and 1800 s per dataset. Methods run sequentially to limit CPU/GPU/memory contention. Use a persistent tmux/screen session for long runs. Override resources explicitly if needed:

```bash
N_JOBS=8 TIMEOUT_SECONDS=3600 bash run_all_ode_experiments.sh outputs/new_all_methods
```

To resume, repeat the same command and retain its JSONL records. Inspect both record counts and error fields; 315 lines alone do not demonstrate success.

```bash
wc -l outputs/new_all_methods/*-ode.jsonl
```

### One method or one dataset

```bash
./run.sh --algorithm seek --data_type ode --dataset_path data --result_dir outputs/new_seek --with_noise --n_jobs 4 --timeout 1800 --env_name mdbench-seek
```

Use --dataset DATASET to select a system. Method/environment pairs are sindy/esindy/pysr -> dongming; operon/eql -> dongming-numpy2; dso -> dongming-dso; odeformer -> dongming-odeformer; e2e -> dongming-e2e; seek -> mdbench-seek.

### Combine and plot

```bash
conda run -n dongming python scripts/combine_results.py --result_dir outputs/new_all_methods --output_dir outputs/new_all_methods
conda run -n dongming python scripts/visualize_results.py --results_dir outputs/new_all_methods --output_dir outputs/new_all_methods/figs
```

Outputs include combined.csv, figs/ode.pdf and figs/ode_train_time.png. The SEEK entry uses seek_engine.py, mdbench/algorithms/ode/seek/regressor.py and its environment.yml, writing seek-ode.jsonl. The package-level replay uses fixed historical archives and is separate from this training route.

After these commands, `cd ../..` returns to the experiment directory. From the
repository root, the single-condition SEEK entry is:

```bash
python scripts/train.py --module mdbench -- --dataset population-growth-naive --snr Clean --output outputs/mdbench_one
```
