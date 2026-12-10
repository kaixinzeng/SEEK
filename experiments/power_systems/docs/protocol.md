# Power-system experiments

Commands run from `experiments/power_systems/` unless marked otherwise.
The four systems have 3, 5, 7 and 10 machines (6, 10, 14 and 20 states)
and eight sampling configurations. Paper inputs contain 80 complete-native
SEEK fits and 400 baseline fits from PSE, WSINDy, SINDy, PySR and EQL.
These runs have their own native fitting times, configurations and resource
records; they do not establish a homogeneous-hardware timing comparison.

`power_systems/` contains fixed data and baseline models;
`reproduction_runs/SEEK_native/` contains the 80 SEEK fits;
`paper_inputs/` contains figure inputs and per-fit provenance;
`reference/` contains baseline predictions and numerical portability evidence.
The exact 480-model list is `provenance/reference_models.csv`.
`utils/` supplies active dispatch, scientific engines, model parsing and adapters.
The internal HANDI key maps to SEEK; it is retained by executable configurations.

## Install and run

Use Conda and Julia1.10.3. Set actual interpreter and Julia paths, from this project directory:

```bash
export BOOTSTRAP_PY=/path/to/python3.12
export JULIA_BIN=/path/to/julia-1.10.3/bin/julia
"$BOOTSTRAP_PY" environments/setup.py --role all --julia "$JULIA_BIN"
source benchmark_env.sh
bash check_environment.sh --with-julia
```

Roles use package-local prefixes `.envs/power`, `.envs/sparse`, `.envs/pysr` and `.envs/eql`. Do not overwrite another working environment. Installation needs available package sources or matching offline wheels; see `environments/` and the environment details below. Package caches and binary environments are excluded.

## Recreate the supplied reference figures (no training)

```bash
"$PY_TOOLS" -B plot/build_figures.py --output-dir reproduced_figures
```

Use a fresh output directory. Default inputs are `paper_inputs/`. Outputs are `Figure5.pdf/png/svg` (power component a-f for main Figure 6), `Supplementary_Figure2.pdf/png/svg`, and `Supplementary_Figure3/4.pdf/png/svg`, plus an HTML index and numerical plotting tables. The root all-module replay combines these power panels with HSPC as main Figure 6.

To rebuild the reference input files themselves:

```bash
"$PY_TOOLS" -B plot/build_reference_inputs.py --output-dir rebuilt_inputs
"$PY_TOOLS" -B plot/build_figures.py --input-root rebuilt_inputs --output-dir rebuilt_figures
```

These commands use saved, provenance-labelled results, not fitting. They preserve the historical baseline branch and the documented EQL exception rather than substituting local failed integration values.

## Verify saved data and models (no training)

```bash
"$PY_TOOLS" -B validate_package.py --report validation/local_package_check.json
"$PY_DATA" -B generate_data.py --check --all-dts
"$PY_TOOLS" -B tests/test_seek_precision.py
"$PY_TOOLS" -B verify_native_archive.py --output-dir validation/local_native_check
"$PY_TOOLS" -B evaluation/verify_baseline_models.py --output-dir validation/local_baseline_check
"$PY_TOOLS" -B verify_reference_results.py --output validation/local_reference_check.json
```

Use fresh report names/directories. The baseline replay writes `passed`, per-fit values and failures in its report; the process finishing does not imply 400/400 numerical agreement. Read Numerical portability below. RSS and runtime are not deterministic reference targets.

For one model:

```bash
"$PY_TOOLS" -B evaluation/evaluate_model.py --system 10_machine --dt 0.1 --equations reproduction_runs/SEEK_native/10_machine/dt0.1/runs/handi/rep_07/equations_eval.native.json --output validation/one_model_check.json
```

## Train from scratch (new outputs, does not overwrite reference figures)

```bash
"$PY_TOOLS" -B run_benchmarks.py --system 3_machine --dt 0.1 --repeats 1 --run-tag pilot_new --dry-run
"$PY_TOOLS" -B run_benchmarks.py --system 3_machine --dt 0.1 --repeats 1 --run-tag pilot_new --submit --partition cpu
"$PY_TOOLS" -B SEEK.py --system all --all-dts --repeats 10 --run-tag seek_new --submit --partition cpu
"$PY_TOOLS" -B run_benchmarks.py --system all --all-dts --methods PSE,WSINDy,SINDy,PySR,EQL --repeats 10 --run-tag baseline_new --submit --partition cpu
```

Replace cpu with a valid local partition. Training commands can submit costly jobs; start with the pilot. Fresh tags are mandatory. On an allocated standalone Linux machine, use `--allow-local` instead of `--submit`. Seeds 42--51 and fixed paired splits are recorded by the launcher. All state variables are jointly integrated on the complete held-out grids. Dense test references and clean derivatives are evaluation-only inputs.

Plot captured new-run predictions with `plot/plot_run.py --result-dir <native-result-dir>`. To replace all reference figures with 480 fresh fits, export a complete result map using `plot/export_new_runs.py` and then pass its output explicitly to `plot/build_figures.py --input-root ...`. A partial SEEK-only run must not be labelled a six-method new training campaign.

## Statistics and resources

Reported numerical medians over ten fits average sorted values 5 and 6; nonfinite MSE remains infinity. Finite-only boxplots are labelled separately. The fifth actual fit ranked by pooled test MSE is used for trajectory display and is distinct from a numerical median. Complete model selection is not performed on the test data; this ranking is post hoc display only.

Runtime, MSE and complexity medians are computed independently. Runtime fields differ across native algorithms (not uniform end-to-end elapsed time); exact boundaries are defined below. RSS is sampled process-tree RSS over the entire SEEK CLI, summed at matching times, in decimal GB, not PSS/USS. It may double-count shared pages and miss between-sample peaks. Formal-expression node count is not executable-DAG node count.

## Environment details

Run setup.py on Linux. The four roles use package-local Conda prefixes. requirements/ retains captured effective versions of the dependencies used by each role. reference/ retains the unedited metadata, pip freezes and Conda histories for provenance.

The original server could import PySR and JuliaPkg from ~/.local despite its Conda environment export. The new default disables user site packages; install the required packages into the selected role prefix. POWER_ALLOW_USER_SITE=1 is an explicit legacy diagnostic override, not the recommended reproduction setup.

PSRN is vendored at utils/core/pse_overlay/psrn; its repaired regressor is verified against utils/core/regressor.py. No shared site-packages file is overwritten. The source snapshot at utils/vendor/psrn_original preserves the matching original. Stage/token configurations are supplied as dictionaries by the native PSE runner; masks are generated by the bundled PSRN code when absent.

setup_julia.py accepts Julia 1.10.3 and copies the captured Project/Manifest into .runtime/julia. It instantiates that project and rejects unexplained file changes. The captured Python PySR juliapkg.json is applied to the fresh PySR role. PYTHON_JULIAPKG_EXE and PYTHON_JULIAPKG_PROJECT follow the JuliaPkg configuration documented at https://github.com/JuliaPy/pyjuliapkg#configuration .

If the recorded CPU Torch wheel is unavailable at the public CPU index, provide its original local wheel with --torch-wheel. Setup never silently substitutes another numerical dependency version. It is an executable installation recipe; installation on the target machine must still be checked.

## Data preparation

`power_systems/<N>_machine/data/dt*/` contains:

| File | Meaning |
| --- | --- |
| `case*_u.npy` | 12×21×2N clean observations supplied to training/splitting |
| `case*_dx_clean.npy` | Exact ODE derivatives at the coarse positions |
| `case*_evaluation_u.npy` | Full fixed-resolution reference trajectories |
| `case*_evaluation_dx_clean.npy` | Exact ODE derivatives on that reference grid |
| `case*.npz` | Coarse arrays and time (`t`, `u`, `dx_clean`) |
| `case*_ground_truth.txt/json/npz` | Generated physical equations, coefficients and names |
| `metadata.json` | Physical parameters, units, seed, solver and both grids |
| `dataset_manifest.json` | Array/file hashes and paired experiment configuration |
| `generation_command.json`, `generation.log` | Invocation and output for newly generated data; original provenance is retained under reference/ |
| `numerical_control.json` | RK4 evaluator control using generated true equations |

The eight default observation files are recovered historical inputs. Their SHA256 values match the original run plans; docs/historical_input_map.csv records each identity. Derivative helpers and reference files have their own hashes. The manuscript figures default to separately frozen numerical records/caches. The original metadata and test splits are retained under reference/.

New generation creates a separate same-protocol dataset; it does not overwrite the historical input files and does not claim bytewise identity across numerical environments.

The public entry `generate_data.py` calls the unchanged generator through
`utils/core/generate_datasets.py`. This adapter first creates a fresh
staging directory, generates the dense grid, subsamples exactly to 21
positions, and checks all 12 trajectories without filtering. Generated true
equations are integrated with the original evaluator as a numerical control
against the two held-out trajectories. The control threshold of 0.001 is
centered relative RMSE for **the true-equation numerical control**; it is
not a threshold for admitting or discarding learned models.

```bash
python -B generate_data.py --check --all-dts
python -B generate_data.py --all-dts --output-dir regenerated_data_01
```

Generation needs the data interpreter/dependencies; when using separate
environments invoke `"$PY_DATA" -B generate_data.py ...`. Existing destination
directories are rejected. Failed staging directories and their logs remain
available. On Windows a short destination such as `C:/work/power_data_01`
avoids long-path failures; the generator's physics need not be changed.

To train on newly generated data, first create a separate package copy.
In that copy only, move the old relevant `data/dt*/` directory to a backup
name and copy the corresponding regenerated directory into its place.
For example, copy `regenerated_data_01/5_machine/dt0.05/` into the new
copy's `power_systems/5_machine/data/dt0.05/`. Preserve the directory's
`dataset_manifest.json`, not only the `.npy` files. Then run:

```bash
python -B generate_data.py --check --all-dts
python -B run_benchmarks.py --system 5_machine --dt 0.05 --dry-run
```

The configuration stored in the data manifest must match the package's
corresponding `utils/core/experiments/<protocol>/case*/project_config.json`.
Only package copies with matching documented configurations should be used.
Record any intentional protocol changes in a new configuration and data
manifest instead of bypassing the consistency checks. The paper figure
inputs do not change automatically when training data are replaced.

## Physical states and equations

The generator uses blocked state order `x=[delta_1,...,delta_N,v_1,...,v_N]`:

```text
d(delta_i)/dt = v_i
dv_i/dt = [omega_s*(P_mi-P_ei) - D_i*v_i]/(2*H_i)
omega_s = 2*pi*60
P_ei = E_i^2*G_ii + sum(j!=i) E_i*E_j*
       [G_ij*cos(delta_i-delta_j)+B_ij*sin(delta_i-delta_j)]
```

`G+jB` is the reduced internal-generator admittance, not the original bus
Ybus. Angles are in rad, speed deviations in rad/s, and time in s. Classical
constant-internal-voltage machines, fixed topology and constant-impedance
loads are used. The generator's per-case `H`, `D`, internal voltages,
mechanical powers and equilibrium angles are recorded in each data directory.
3-, 5- and 7-machine equilibria use AC power flow; the 10-machine model uses
the embedded solved case39 data and Athay79 parameters. Per-case sources and
arrays are in `power_system_parameters.json`. No fault switching is added.

The identification data use angle perturbation parameter 0.01 rad and speed
perturbation parameter 0.01 Hz, seed 42, with no observation noise. These
are the identification data settings; they must not be confused with the
separate long probe trajectories used in Supplementary Note 3's spectral
sampling-period estimates. This package's `evaluation_dt=0.005` is the
coarse-experiment test-resolution setting, not a symbolic fitting interval.

## Two sampling protocols

`dt001`: dt=0.01 s, 21 positions, 0–0.2 s; evaluate every 0.01 s.
`mixed_dt`: dt=0.1 s for 3/10 machines, 0.05 s for 5/7 machines; 21 positions;
evaluate every 0.005 s over 2 s or 1 s respectively. Therefore the dt
comparisons vary observation spacing and physical duration while holding
the number of observed positions fixed. They are not equal-duration
downsampling comparisons. Dense references are excluded from fitting.

The data generator uses LSODA with `max_step` equal to half its output step.
The fine protocol uses rtol=1e-8, atol=1e-10; the larger-dt protocol generates
at the dense reference grid with rtol=1e-10, atol=1e-12, then subsamples
exactly. Noise/SNR generation is disabled. The metadata retains the original
generator step and the training/evaluation steps separately.

## Pairing and selection

Outer seed 42 partitions complete trajectories: test original indices
`[10,9]`, ten remaining pool trajectories. Inner seeds 42–51 choose the
paired 7/3 train/validation split. SEEK input rows are reordered to align
its `default_rng` split with the baselines' `RandomState` split. This does
not alter the trajectory contents. Native internal cross-validation and
refitting remain unchanged. PSE searches the complete ten-trajectory pool
without an added validation-selection interface. No external test data
are passed into the scientific fitting commands.

All conditions use SEEK resource tier 2; its internal budget is ten hours
for dt001 and 24 hours for mixed_dt, matching the packaged settings. PSE
receives its native `time_limit=20`, which is not a 20-second hard cap on
its complete multi-dimensional process. SINDy and WSINDy use `polyorders=1`;
the original candidate library options and hyperparameter search remain
native, and WSINDy uses `K_step=2`. This is an explicit search-space setting.
PySR jobs are 4 for the fine protocol and 4/8/8/16 for the larger periods.
See `experiment_settings.csv` and the saved native configurations for all
parallel resources. Search budgets are not asserted equal across methods.

## Metrics

MSE is the mean squared state-trajectory error pooled over the two external
tests, all evaluation times and all state coordinates. Each predicted
20-state ten-machine trajectory is jointly integrated; a machine's portrait
is a projection of this integration. The frozen evaluator uses fixed-step
RK4 and max_abs=1000; an invalid/nonfinite rollout remains infinite error.
Only initial conditions come from the test trajectory; subsequent test
states do not reset the integration.

`compute_nmse.py` computes derivative NMSE against the generated clean ODE
derivative. It is not the trajectory MSE and is not a normalized version of
the main figure's state-trajectory MSE. `compute_equation_complexity.py`
counts SymPy expression-tree nodes in the normalized exported equations.
`benchmark_support.normalize_equations` adapts notation, expands shared
definitions and retains the actual smooth primitive semantics; the original
exports are preserved where available.

Temporal residual variance is computed by subtracting each state's mean
residual over time, taking ddof=0 variance within that state/test, averaging
over states and tests, then summarizing the relevant fits. Its role is the
bubble-radius encoding. It must not be replaced by MSE. A finite-subset
bubble is conditional on finite MSE and is explicitly shown hollow when
the all-ten MSE median is infinite.

## Native runtime fields

| Method | File | Field | Main boundaries |
| --- | --- | --- | --- |
| SEEK | `koopman.json` | `training_seconds` | Discovery/search/selection/refit; excludes loading/export/external test |
| PSE | `pse_result.yaml` | `all_dimensions_train_time_cost_seconds` | Fit times summed over all operator groups and all state dimensions |
| WSINDy | `params.json` | `total_elapsed_seconds` | Native tuning/refit/development evaluation |
| SINDy | `params.json` | `total_elapsed_seconds` | Native split/derivatives/tuning/refit/development evaluation |
| PySR | `params.json` | `total_elapsed_seconds` | Native split/derivatives/tuning/refit/development evaluation |
| EQL | `params.json` | `total_elapsed_seconds` | Native split/derivatives/tuning/refit/development evaluation |

These boundaries and resources differ. Native timings are read from model
outputs, never inferred from Slurm elapsed time or replaced by plot runtime.

## Memory observation

Panel f uses the 80 current native SEEK runs indexed in
`paper_inputs/main/tables/verified_per_run_records.csv`. Each value is the sampled
peak of summed parent and descendant RSS over complete CLI execution, using
decimal GB=1e9 bytes. Native runtime and memory records belong to these same fits.

The bundled Linux observer uses a nominal one-second RSS sampling interval,
metadata, completion flag and `.jsonl` trace. It calls the SEEK discovery
functions with complete native serialization. Observer overhead is included in
native timings and is not silently subtracted. Sampled RSS can count shared
pages in more than one process and is not PSS/USS or allocated job memory.

## Representative models and axes

Rank all ten actual fits by external pooled MSE and use the fifth actual
fit for display, fixed across machines and tests. The archived seed order
is SEEK49/PSE46/WSINDy50/SINDy45/PySR48/EQL47. The average of fifth and sixth
errors is a numerical median, not an actual representative model. PySR has
five finite outcomes, so its fifth-ranked actual fit is the highest-error
finite model. Selection is display-only and does not feed training.

Original rotor-angle/speed coordinates, full 0–2 s windows, all 401 dense
evaluation times, and 21 observed reference positions are retained. Each
panel has shared limits across methods, but independent limits between
machines. All six colored phase curves use dashed lines and hollow markers;
reference curves/observations are black. Time plots are optional extras.

At 166 mm insertion width the main/SI accuracy-runtime markers share their
stored residual-variance calibration. Native figure width is 9 inches for
the main plate and 2×4 tradeoff plate; cropping then rescaling changes the
physical typography and marker sizes. Numerical clipping or altering
coordinates to improve agreement is not used.

## Native model precision

utils/core/seek_model_io.py records expression operations, children, all internal constants and complete coefficients. float.hex preserves float64 values exactly; internal parameters are not guessed from names or active_terms. All new SEEK runs use this rule.

The engine adds executable_model and serialization_check after fitting. It checks up to 256 fitting-input states for exact equality between in-memory and reloaded derivatives. No external test states enter this check; search, splits, selection and refitting are unchanged.

New evaluation executes equations_eval.native.json. Missing native models are errors, not silent fallbacks to rounded text. equations_eval.txt contains a 17-significant-digit formal RHS for reading and the existing SymPy complexity statistic; equations_display.txt retains rounded display text. Complexity is still a formal-expression SymPy-node count, not an executable-DAG count.

The loader retains protected division, trigonometric/exponential clipping, smooth abs/logabs/sqrtabs and nonfinite root/output handling from native prediction. External RK4 grids, divergence thresholds and failure statistics are unchanged.

Execute saved native models with `evaluation/evaluate_model.py --system SYSTEM
--dt DT --equations PATH_TO_NATIVE_MODEL --output FRESH_JSON`. Exact serialization
preserves fitted float64 values but does not eliminate cancellation sensitivity.
Rounded display equations must not replace native models in external integration.
No test-based coefficient adjustment or favorable-seed exception is used.

## Numerical portability

An independent Windows replay checked 400 baseline models: 399 matched the
recorded finite/nonfinite classification and MSE at relative tolerance 1e-3
plus absolute tolerance 1e-12. EQL, ten machines, Ts=0.1 s, seed49 exceeded
the evaluator bound for one local trajectory. The cause of the platform
difference remains undetermined.

A separate Linux evaluation of this model returned valid test MSEs
2.9307569979365633 and 3.5150736479404623, pooled MSE 3.222915322938513,
matching the archived 3.22291532. Evidence in `validation/server_20261109/`
was transcribed from supplied terminal output and contains no independently
measured server equation checksum. This is one additional Linux model check,
not a complete 400-model Linux replay. The model remains included in the
recorded medians and finite-fit counts; its constants, data and evaluator
tolerances are unchanged.

Evidence is retained in `reference/known_exceptions/`,
`reference/baseline_verification/report.json` and `validation/server_20261109/`.
To repeat the Linux check, run `sbatch server_acceptance/02_check_eql49.sbatch`
from this experiment directory. Inspect both trajectory flags and the pooled
MSE in the output JSON. `server_acceptance/check_run.py` also audits fresh fits.
For server preflight, set `POWER_PROJECT_ROOT` to this module's absolute path,
source `benchmark_env.sh`, create `validation/` if absent and submit
`server_acceptance/01_preflight.sbatch`.

## Repository-root entry points

```bash
python scripts/train.py --module power -- --system all --all-dts --repeats 10 --dry-run
python scripts/train.py --module power -- --system 3_machine --dt 0.1 --repeats 1 --run-tag new_one --allow-local
python scripts/train.py --module power -- --system all --all-dts --repeats 10 --run-tag new_all --submit
python scripts/reproduce.py --module all --output-dir outputs/paper_replay
```

Actual fitting uses allocated Linux CPU/Slurm resources and the role environments
above. Full main Figure 6 requires both power and HSPC. The module's
`Figure5` filename identifies its power component, not the main-paper numbering.
All method source files and execution helpers are supplied. Fixed external code
and licenses are described in `THIRD_PARTY_NOTICES.txt` and the root
[source guide](../../../docs/THIRD_PARTY.md).
