> Commands in this detailed protocol run from the experiment directory. Start at the package root README for the common workflows.

# Real-system experiments

Data, selected results, and plotting code for SEEK and five comparison methods.
The six method entry points are at this experiment directory root. Named-system entry
points resolve bundled paths relative to the package. Native data-file commands
use the paths supplied by the caller. The evaluation entry resolves the selected
bundled results and writes only to the requested output directory.

## Layout

```text
real_systems/
  SEEK.py
  EQL.py
  PySR.py
  PSE.py
  SINDy.py
  WSINDy.py
  real systems/
    Pendulum/
      data/
        prepare_data.py
        raw/              # Traced input recording or tracking data
        *.npy             # Existing prepared arrays, retained unchanged
        data_metadata.json
      results/
        KODIS/dt*/  # Historical SEEK results
        EQL/dt*/
        PySR/dt*/
        PSE/dt*/
        SINDy/dt*/
        WSINDy/dt*/
    Wheel_shimmy/          # Same data/results layout
    Neural_integration/   # Same data/results layout
    Inverted_Flag/        # Same data/results layout
  utils/                  # Experiment adapters and method configurations
  evaluation/             # Active paper-metric calculations and numerical helpers
  plot/                   # Subplot-generation source only
  run_benchmarks.py        # Optional five-method batch launcher
  results_summary.csv
  physical_quantity_summary.csv
  docs/PROTOCOL.md
```

System folders contain only `data` and `results`. The archived
`results/<method>/dt*/` directories contain the selected runs. New runs use
`results/<method>/runs/<run-tag>/dt*/` and do not replace those archives.

SEEK stands for Symbolic Equation Extraction via Koopman operators.

The archive key `KODIS` is mapped to the display label SEEK by the result loader.
New runs use the SEEK directory name.

## Run a method

Use the appropriate method environment. From this directory:

```bash
python -B SEEK.py --help
python -B SEEK.py --system Pendulum --dt 0.1 --dry-run
python -B SEEK.py --system Pendulum --dt 0.1 --run-tag reproduction
python -B EQL.py --system Neural_integration --all-dts --dry-run
python -B PSE.py --system Wheel_shimmy --all-dts --gpu 0 --dry-run
```

The same interface is available in `PySR.py`, `SINDy.py`, and `WSINDy.py`.
Choose a system or `--system all`, then `--dt` or `--all-dts`. Without arguments,
the scripts show help rather than start training. `--dry-run` checks inputs and
prints commands without fitting or writing results. Existing output directories
are rejected by this entry point; use a new run tag.

`utils/run_experiment.py` selects the existing real-system settings. SEEK keeps
its 80/0/20 adapter in `utils/run_seek.py` and supporting routines in
`utils/_runner.py`. EQL's system-specific search grids are in
`utils/eql_configs/`. EQL, PySR, SINDy, and WSINDy share the data protocol in
`utils/real_system_protocol.py`; PSE has its own loader/split implementation.
These are dependencies, not duplicate method versions.

Native CLIs remain available with explicit data arguments: `--input` for SEEK,
`--data` for EQL/PySR/SINDy/WSINDy, and `--datapath` for PSE. Use `--system` for
the bundled experiments; native defaults are not automatically their settings.

## Data and evaluation

| System | Trajectories | Training intervals (s) | Test interval (s) |
| --- | ---: | --- | --- |
| Pendulum | 1 | 0.1, 0.2, 0.3 | 1/120 |
| Wheel shimmy | 2 | 0.08, 0.095, 0.11 | 0.005 |
| Neuronal integration | 2 | 0.01, 0.015, 0.020 | 0.01 |
| Inverted flag | 1 | 0.1, 0.1666, 0.2 | 1/30 |

The neuronal specimen is 485287282. The first 80% of each trajectory is used for
fitting and selection; the final 20% is held out for testing. There is no separate
validation set. `data/train_dt*.npy` contains complete downsampled trajectories
before splitting. The test grid is fixed per system across training intervals.

The publication summaries use independent test MSE, not full-trajectory MSE.
Saved original-precision evaluations take priority; missing archived PSE values
are recomputed from exported equations and retained test arrays by the plotting
evaluation code. Reported complexity counts exported SymPy expression-tree
nodes and may differ from internal search scores. Physical errors are separate
diagnostics. Runtime values retain the original recording boundaries, which
differ between implementations.

Archived metadata can contain server provenance paths; active loaders use the
bundled paths. The generic launcher does not automatically apply the special PySR retry.
Use the explicit `--preset paper-flag-pysr-dt0p2` below to reuse its recorded
search protocol.

## Data sources and preparation (4 files)

Each system has a standalone `data/prepare_data.py` and its traced input
in `data/raw/`. These scripts create data, not fitted models or figures.
No source download occurs when running them. Paths are resolved relative to
the script, so they also work when launched from another working directory.
The expected source SHA-256 is checked before processing. For a rebuilt Flag
MAT with a new header, the single record's seven numeric fields are instead
compared against the checksum-validated reference before use. The Pendulum DAT
is a trusted historical pickle; its checksum is verified before loading it.
Do not replace it with an untrusted pickle or bypass this check.

| Script under `real systems/` | Bundled input under that system's `data/raw/` | Processing and output |
| --- | --- | --- |
| `Pendulum/data/prepare_data.py` | `all_boxes.dat`, tracked bounding boxes from the pendulum video, 120 Hz | Box centers to angle; second-order angular velocity; crop and subsample. Produces `reference_trajectory.npy` and three `train_dt*.npy` files. |
| `Wheel_shimmy/data/prepare_data.py` | `measure1_encoder.mat`, encoder variable `datadeg`, 200 Hz | Two recorded segments; Savitzky--Golay smoothing/differentiation; pooled standardization. Produces `reference_trajectories.npy` and three `train_dt*.npy` files. |
| `Inverted_Flag/data/prepare_data.py` | `preprocessed_data.mat`, one normalized tracking record from `tracking.csv`, 30 Hz | Position differences give velocity; crop and subsample the single trajectory. Produces `reference_trajectory.npy` and three `train_dt*.npy` files, each containing one trajectory. |
| `Neural_integration/data/prepare_data.py` | `specimen_485287282.nwb`, original Allen Cell Types recording, 200 kHz | Process sweeps 20 and 21; construct the recovery variable; pooled standardization and subsampling. Produces `specimen_485287282_raw.npy`, `_mean.npy`, `_std.npy`, and three `train_dt*.npy` files. |

The neuronal NWB was recovered from the
[Allen public download](https://api.brain-map.org/api/v2/well_known_file_download/491316323)
and is bundled locally (62,783,676 bytes). Its internal specimen ID is
485287282; its SHA-256 is
`1cf8e22e76acc8453add680c8f6e3ef32d4883bb1406d67dcc93a6a2618ffe7c`.
Pendulum and Flag preparation starts from existing tracking outputs, not
from video pixels. Video tracking itself is not reproduced by these scripts.
The Flag package includes only `raw/flag_tracking/tracking.csv` and its
single-record MAT. In MATLAB, call `preprocess_tracking` from the Flag data
directory to rebuild and check that record in memory, or
`preprocess_tracking('new/path/preprocessed_data.mat')` to save a new MAT.
Then use `prepare_data.py --source new/path/preprocessed_data.mat --check`
to verify the resulting trajectory arrays. Neither command needs other
tracking records.

### Commands and outputs

Preparation requires NumPy and SciPy; NI additionally requires h5py. The
verified environment is Python 3.12, NumPy 1.26.4, SciPy 1.13.1, h5py 3.11.0.
It does not need PySINDy, AllenSDK, MATLAB, Julia, or any model-search package.

From `experiments/real_systems/`, read-only checks against all current data files:

```bash
python -B "real systems/Pendulum/data/prepare_data.py" --check
python -B "real systems/Wheel_shimmy/data/prepare_data.py" --check
python -B "real systems/Inverted_Flag/data/prepare_data.py" --check
python -B "real systems/Neural_integration/data/prepare_data.py" --check
```

To regenerate, use a **new** output directory. For example:

```bash
python -B "real systems/Neural_integration/data/prepare_data.py" --check --output-dir "../real_system_outputs/rebuilt_NI"
```

The same options work for all four scripts. With no options, they display
help. `--check` prints shapes, dtypes, exact-equality flags, maximum absolute
differences, and tolerances; it exits unsuccessfully if any comparison fails.
`--output-dir` writes the system's NPY files and `preparation_report.json`,
including source hash, processing parameters, package versions, and any
requested comparison results. Existing output directories are rejected.
Combining both options writes only after the check passes. The scripts do
not replace archived NPY files, update results, or perform the 80/20 split.
All three `train_dt*.npy` files remain complete pre-split trajectories.

### Preserved preprocessing details

- **Pendulum:** use suspension pixel `(227,20)`, remove the first 140 and
  last 130 frames, differentiate, then remove two points at each end.
  The reference has shape `(1,1305,2)`. Historical coarse data went through
  an 8-decimal CSV whose first data row was skipped by its reader. Therefore
  the regenerated coarse arrays use `round(reference[:,1::stride,:],8)`,
  with strides 12, 24, and 36, giving 109, 55, and 37 points. This one-frame
  offset is retained to reproduce the archive; it is not silently corrected.
- **Wheel shimmy:** take 616 points from zero-based encoder indices 8890 and
  19880. Use an 11-point, order-3 Savitzky--Golay filter for angle, then its
  first-derivative filter on the smoothed angle. Standardize both complete
  segments jointly using population standard deviations. Strides 16, 19,
  and 22 give `(2,39,2)`, `(2,33,2)`, and `(2,28,2)` arrays. The script uses
  encoder degrees internally; the outputs are dimensionless. Its reported
  degree-based mean/std are not the radian constants used for physical plots.
- **Inverted flag:** construct `[x,dx/dt,y,dy/dt]` by forward differences.
  The MAT contains one trajectory. Remove its first 3 s and retain a fixed
  454-point window for subsampling. The high-resolution reference retains
  451 points, whereas the coarse files use the 454-point source. Strides
  3, 5, and 6 give 152, 91, and 76 points. Consequently the 0.1-s file ends
  at 15.1 s and the reference at 15.0 s. The archived `0.1666` label is
  retained, although five frames at 30 Hz correspond to exactly 1/6 s.
- **Neuronal integration:** retain `[1.02,1.62)` s from sweeps 20/21
  (approximately -70/-50 pA), yielding `(2,120000,3)` processed states.
  The voltage and its derivative use an order-3, 999-point Savitzky--Golay
  filter; this is the legacy truncation of a nominal 5-ms window, not 1001
  points. Construct `W = V_smooth - V_smooth**3/3 - dV/dt + I` and smooth
  it with a 51-point, order-3 filter. W is constructed, not measured.
  Compute pooled mean/std on both complete float64 windows, add `1e-12`
  to std, and standardize before exporting float32 arrays. Strides 2000,
  3000, and 4000 give `(2,60,3)`, `(2,40,3)`, and `(2,30,3)` arrays.
  The file named `raw.npy` contains processed unstandardized states, not
  untouched acquisition samples. Testing uses the 0.01-s benchmark grid.

These reproduce historical preprocessing, including full-window smoothing
and pooled normalization before model-level splitting. They do not implement
new training-prefix-only preprocessing or change the archived experiments.

## Training environments and batch execution

Training needs method-specific dependencies. EQL requires JAX, Flax, Optax,
findiff, and scikit-learn; PySR requires PySR, Julia, and findiff; SINDy requires
PySINDy and findiff, and WSINDy requires PySINDy. PSE requires the external PSRN
project, PyTorch, pandas, and supporting dependencies. SEEK uses NumPy,
SciPy, and SymPy for this workflow.
Pinned direct dependencies are in `environments/requirements-*.txt`; installed
versions and bounded execution evidence are in `environments/verified_server.json`.
Use separate method environments, especially for CUDA-enabled JAX and PyTorch.
These are recorded working server versions, not a claim of full-budget reruns
or that every platform-specific transitive dependency is locked.

For PSE, use `utils/pse_configs/regressor.py` as the project replacement for the installed
package's **`psrn/model/regressor.py`**. The verified base distribution is
`psrn==0.1.2`; the supplied modified file is required in addition to this version.
Archived `result.yaml` files retain libraries,
expressions, timings, and hyperparameters. `utils/pse_configs/run_all.sh` is an optional
Linux/Conda launcher; configure its environment/GPU variables first. It retains
existing outputs.

The optional five-method launcher covers EQL, SINDy, SEEK, PySR, and WSINDy:

```bash
python -B run_benchmarks.py --gpus 0 --dry-run
python -B run_benchmarks.py --gpus 0 --run-tag reproduction
python -B utils/test_run_seek.py
```

The default interpreter is the current Python. Set `BASELINE_PYTHON`,
`SEEK_PYTHON`, or `PSE_PYTHON` for separate method interpreters if needed. Only
EQL uses GPU computation in the five-method launcher; PSE is launched separately
through `PSE.py`.

### Install the recorded method environments

The baseline server uses Python 3.10.20; SEEK uses Python 3.13.15. Create a
separate virtual/Conda environment with the matching Python, then install its
requirements from this directory. For example:

```bash
python -m pip install -r environments/requirements-seek.txt
python -m pip install -r environments/requirements-sparse.txt
python -m pip install -r environments/requirements-eql.txt
python -m pip install -r environments/requirements-pysr.txt
```

Each line targets its own environment. The EQL file installs CPU JAX; the
verified server additionally has `jax-cuda12-plugin==0.6.2` and
`jax-cuda12-pjrt==0.6.2`. GPU driver/runtime setup is platform-specific.

For PSE, first install the recorded CUDA build of PyTorch, then the PSE
requirements and the supplied patch:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r environments/requirements-pse.txt
python -c "import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec('psrn').origin).parent/'model'/'regressor.py')"
```

Copy `utils/pse_configs/regressor.py` to the printed target, retaining a backup
of its original file. No Git commit is inferred from a personal experiment
repository: the dependency is PSRN 0.1.2 plus this explicit patch. The package
source is `https://github.com/x66ccff/PSRN`.

PySR also requires Julia. The recorded backend is Julia 1.13.1 and
SymbolicRegression.jl 1.11.3; the corresponding Project/Manifest are retained in
`environments/pysr_julia/`. Instantiate this project with the matching Julia
before an offline run. To use that prepared project, set
`PYTHON_JULIACALL_PROJECT` and `PYTHON_JULIAPKG_PROJECT` to its absolute path, and
`PYTHON_JULIACALL_EXE` to the Julia executable. Initial dependency acquisition
requires network access; the server's existing project was used for the bounded
checks. Plotting remains a separate environment (`plot/requirements.txt`).

### Explicit Flag/PySR paper retry

```bash
python -B PySR.py --system Inverted_Flag --dt 0.2 --preset paper-flag-pysr-dt0p2 --run-tag flag_retry --dry-run
python -B PySR.py --system Inverted_Flag --dt 0.2 --preset paper-flag-pysr-dt0p2 --run-tag flag_retry
```

`utils/pysr_configs/flag_dt0p2_paper.json` records seed 42 and the archived search
grid (30/60/100 iterations, 10/20 populations, size 30/50, two operator sets).
The preset checks the live grid, runs tuning followed by refitting, and saves
`launcher_config.json`. It does not force the archived winning equation or
guarantee bit-identical stochastic outputs. Its archive-selected parameters are
retained separately for audit.

### Evaluate or plot fresh results

Defaults continue to read all 72 selected archives. Both evaluation and plotting
accept the same optional source arguments. For a complete tagged batch:

```bash
python -B evaluation/run_evaluation.py --run-tag reproduction --output-dir ../new_metrics
python -B plot/build_subplots.py --run-tag reproduction --output-dir ../new_panels
```

For one new PSE result, explicitly replace only that comparison case:

```bash
python -B evaluation/run_evaluation.py --result-dir /path/to/new/PSE/dt0.3 --source-system Pendulum --source-method PSE --source-dt 0.3 --test-only --output-dir ../new_test_metrics
python -B plot/build_subplots.py --result-dir /path/to/new/PSE/dt0.3 --source-system Pendulum --source-method PSE --source-dt 0.3 --output-dir ../new_comparison_panels
```

The other comparison cases use their archives. Instead of `--result-dir`, use
`--run-tag TAG` with the same `--source-*` selectors to read that case from its
method's `runs/TAG/dt*`. Missing selected results cause an error, not silent
fallback to an old run. CSV source paths identify the actual inputs, including
external result directories. These options do not change the data protocol.

Complete PSE runs write `metrics.json`, `test_rollout_mse.txt`, and
`rollout_predictions.npy`, using the same state-trajectory RK4 evaluator as the
publication pipeline (maximum step 0.01 s, magnitude threshold 1000). Derivative
NMSE remains separately named. Any divergent record makes the aggregate MSE
infinite (`null` plus explicit divergent status in JSON; `inf` in text/CSV).
Partial derivative-only PSE runs are not treated as complete ODE models.
The PSRN search `success` field in YAML is a search criterion, not the numerical
trajectory-validity flag; use `rollout_valid_rate` for the latter.

## Generate independent subplots

```bash
python -m pip install -r plot/requirements.txt
python -B plot/build_subplots.py --output-dir /path/to/new_panels
```

The plot directory contains source code and its requirements only, without
pre-generated images, preview programs, Mathcha files, or intermediate CSVs.
The builder creates 12 trajectory, four MSE/complexity, and four physical-error
panels, each as SVG and PNG, plus their numeric tables. Without `--output-dir`,
outputs go to `figures/` beside `plot/`. Existing files there can be replaced;
choose a new output directory when retaining an earlier export. Model fitting
is not repeated. Plot requirements are not a complete training environment.

| Content | Location under `plot/` |
| --- | --- |
| Main builder | `build_subplots.py` |
| Trajectory rendering | `plot_trajectories.py` |
| MSE/complexity and physical-error rendering | `plot_comparisons.py` |
| Colors, order, and indexing | `plot_style.py` |

Trajectory integration and numerical metric calculations are in `evaluation/`.
Equation parsing and result lookup are in `utils/`. Both entries share them.

Run `build_subplots.py`; the other files are its supporting modules. Bubble
plots use independent test MSE; full trajectories are used for visualization
and physical-quantity extraction.

## Helper directories

`utils` means utilities. It contains active dependencies for input-path
selection, chronological splitting, the SEEK call adapter, EQL grids, PSE
setup, equation parsing, and result lookup. It cannot be removed as a whole
without breaking the current entries.

`evaluation` contains the active paper postprocessing: equation complexity,
physical quantities, RK4 integration, and archived test-MSE collection. It does
not fit models or replace the six methods' own search-time scoring routines.
`plot` renders the resulting records and trajectories.

## Repository-root entry points

```bash
python scripts/train.py --module real -- --system Pendulum --dt 0.1 --run-tag new_one --dry-run
python scripts/train.py --module real -- --system Pendulum --dt 0.1 --run-tag new_one
python scripts/train.py --module real -- --system all --all-dts --run-tag new_all
python experiments/real_systems/evaluation/run_evaluation.py --run-tag new_all --output-dir outputs/real_metrics
python experiments/real_systems/plot/build_subplots.py --run-tag new_all --output-dir outputs/real_plots
```

The four systems give 12 SEEK settings and 72 six-method comparison cases.
The metadata in `environments/verified_server.json` records bounded execution
checks and versions; it does not certify full-budget retraining of all cases.
Package checks are described in [reproduction](../../../docs/REPRODUCING.md).
