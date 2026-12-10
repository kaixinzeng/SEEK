# Canonical systems

Commands below run from `experiments/canonical_systems/` unless explicitly
marked as repository-root commands. Use fresh output paths.

## Archive replay

From this directory, `python reproduce.py --output-dir outputs/replay` rebuilds all plots and finite-seed summaries; `--recompute-models` evaluates all saved models at full precision. `python run_seek.py --dry-run --output-dir outputs/new_all` prints the complete 870-task SEEK plan. New CSVs retain full float precision and total/finite/nonfinite/error seed counts. The current archived metric CSVs retain nine significant figures; their regenerated summaries match all 1,566 displayed numeric/count cells in reference SI Tables 7-10. Reevaluating saved models is optional and distinct from replaying the published summary.

SEEK identifies continuous dynamical systems from sampled trajectories. This repository contains four canonical systems, saved models and comparison results for SEEK, PSE, WSINDy, SINDy, PySR and EQL.

## Installation

From the experiment directory:

```bash
conda env create -f environment.yml
conda activate seek
```

The tested environment is Python 3.10.21 on Windows, using a CPU. Exact dependencies are pinned in [requirements.txt](../requirements.txt); [environment.yml](../environment.yml) creates the `seek` environment. No GPU or baseline training framework is required for the commands below.

## Inputs and saved settings

Arrays have shape `(trajectory, time, state)`, with two state variables. Files in this table are relative to each system's `data/` directory. Replace `NN` by `100 * dt`: for example, `dt40` means 0.4 and `dt100` means 1.0.

| System / CLI name | Directory | Training file | Test state file | Available training dt |
| --- | --- | --- | --- | --- |
| Duffing / `duffing` | `Duffing/` | `duff_traj300_N10_dtNN.npy` | `duffing_test_traj60.npy` | 0.1, 0.2, 0.3, 0.4 |
| Fixed point / `fixed_point` | `Fixed point/` | `fixed_point_traj30_N15_dtNN.npy` | `fixed_point_test_traj6.npy` | 0.1 to 1.0, step 0.1 |
| Limit cycle / `limit_cyc` | `Limit Cycle/` | `limit_cyc_traj30_N30_dtNN.npy` | `limit_cyc_test_traj6.npy` | 0.1 to 1.0, step 0.1 |
| Van der Pol / `vanderpol` | `Vanderpol/` | `vdp_traj60_N30_dtNN.npy` | `vdp_test_traj12.npy` | 0.1, 0.2, 0.3, 0.4, 0.5 |

Each test state file has a matching derivative file obtained by replacing `.npy` with `_derivative.npy`. `limit_cycle` is also accepted as a CLI alias for `limit_cyc`. The 30 archived seeds are **0–29** for every system, method and dt. New SEEK training accepts any nonnegative integer seed; archive selection requires an existing seed.

| System | Training shape | Test shape | Test step / horizon | Phase initial state / horizon | Default phase dt |
| --- | --- | --- | --- | --- | --- |
| Duffing | `(300,10,2)` | `(60,401,2)` | 0.01 / 4 | `[4,-3]` / 7 | 0.4 |
| Fixed point | `(30,15,2)` | `(6,1501,2)` | 0.01 / 15 | `[0.4,-0.3]` / 10 | 1.0 |
| Limit cycle | `(30,30,2)` | `(6,3001,2)` | 0.01 / 30 | `[1.3,-1.1]` / 30 | 1.0 |
| Van der Pol | `(60,30,2)` | `(12,1501,2)` | 0.01 / 15 | `[0.005,0.005]` / 24 | 0.5 |

Saved SEEK results are `<system directory>/results/SEEK/dt<dt>/seed<seed>.json`, such as `Duffing/results/SEEK/dt0.4/seed0.json`. These existing JSON files contain equations, coefficients, `time_step`, `hyperparameters` and resource measurements. Pass a saved model to evaluation/plotting with `--model`. Training settings are supplied through the `SEEK.py` command-line options.

## Run the Duffing example

Run these four commands from the experiment directory. They train SEEK at dt=0.4, seed=0, compute both metrics and draw the newly fitted model:

```bash
python SEEK.py --input Duffing/data/duff_traj300_N10_dt40.npy --seed 0 --output results/example_duffing_dt0.4_seed0/seed0.json --validation-fraction 0.3
python Compute_metrics_codes/compute_mse.py --true-data Duffing/data/duffing_test_traj60.npy --model results/example_duffing_dt0.4_seed0/seed0.json --system duffing --output results/example_duffing_dt0.4_seed0/duffing_mse.csv
python Compute_metrics_codes/compute_nmse.py --state-data Duffing/data/duffing_test_traj60.npy --true-derivative-data Duffing/data/duffing_test_traj60_derivative.npy --model results/example_duffing_dt0.4_seed0/seed0.json --system duffing --output results/example_duffing_dt0.4_seed0/duffing_nmse.csv
python Plot_codes/plot_phase.py --system duffing --model results/example_duffing_dt0.4_seed0/seed0.json --output results/example_duffing_dt0.4_seed0/phase_duffing_dt0.4_seed0.svg
```

The four outputs are one model JSON, one MSE CSV, one NMSE CSV and one SVG. Each command writes only its requested file and creates parent directories as needed. Existing files are not overwritten: choose new output paths when repeating an example. Figure format follows `.svg`, `.png` or `.pdf` in `--output`.

To evaluate the existing model without fitting, skip the first command and replace `--model` in the other three commands with `Duffing/results/SEEK/dt0.4/seed0.json`. An explicit `--model` plots that model directly and does not select a median seed.

Expected Duffing equations are approximately:

```text
dx1/dt = 1.0000003*x2
dx2/dt = -1.0000004*x1^3 + 5.0000011*x1 - 0.50000027*x2
```

## Run the other systems

These examples train each system at its largest archived dt with seed 0:

```bash
python SEEK.py --input "Fixed point/data/fixed_point_traj30_N15_dt100.npy" --seed 0 --output results/fixed_point_dt1_seed0/seed0.json
python SEEK.py --input "Limit Cycle/data/limit_cyc_traj30_N30_dt100.npy" --seed 0 --output results/limit_cyc_dt1_seed0/seed0.json
python SEEK.py --input Vanderpol/data/vdp_traj60_N30_dt50.npy --seed 0 --output results/vanderpol_dt0.5_seed0/seed0.json
```

Use the same metric/phase commands as above with the matching `--system`, test state/derivative files from the input table, model JSON and new output paths. To change dt or seed, select the matching training data and set `--dt`/`--seed` as needed. Without `--dt`, SEEK infers dt from `_dtNN.npy`; other filenames require `--dt`. Available training options are listed by `python SEEK.py --help`.

## Metric definitions and batch evaluation

MSE integrates each learned vector field from the true initial state using fixed-step classical RK4 at step 0.01. It averages squared state errors across time and state dimensions within each trajectory, then across trajectories. NMSE evaluates the learned vector field on true states and uses the supplied true derivatives: each trajectory's summed squared derivative error is divided by its summed squared true derivatives plus `1e-10`, then averaged across trajectories. It is not normalized rollout error. Invalid trajectories contribute `Inf`, with `valid_rate` reporting the valid fraction.

With no arguments, these scripts process all existing systems, methods, dt values and seeds. They evaluate saved models or read recorded training times; they do not retrain baselines.

```bash
python Compute_metrics_codes/batch_compute_mse.py
python Compute_metrics_codes/batch_compute_nmse.py
python Compute_metrics_codes/batch_compute_training_time.py
```

Outputs are written under `results/metrics/`, in `mse_results/`, `nmse_results/` and `training_time_results/`. All three scripts accept repeated `--system`, `--method`, `--dt` and `--seed` filters, for example:

```bash
python Compute_metrics_codes/batch_compute_mse.py --system duffing --method SEEK --dt 0.4 --seed 0 --output-dir results/metrics/duffing_dt0.4_seed0_mse
```

Use a new `--output-dir` if a target CSV already exists. CSVs identify models by system, dt, seed and method; model files are resolved from the existing directory layout, without stored absolute path columns. Baseline results can also be read directly from each system's `metric_results/*.csv`.

## Reproduce Figure 3

| Manuscript panel | System | Scripts for the four plot types |
| --- | --- | --- |
| Fig. 3a | Fixed point | All four scripts below with `--system fixed_point` |
| Fig. 3b | Limit cycle | All four scripts below with `--system limit_cyc` |
| Fig. 3c | Van der Pol | All four scripts below with `--system vanderpol` |
| Fig. 3d | Duffing | All four scripts below with `--system duffing` |

```bash
python Plot_codes/plot_mse.py
python Plot_codes/plot_nmse.py
python Plot_codes/plot_training_time.py
python Plot_codes/plot_phase.py
```

Metric plots use the original per-system `metric_results/*.csv` by default, and phase selection uses the matching MSE CSV. Outputs are written under `results/figures/`, in `mse/`, `nmse/`, `training_time/` and `phase/`. Existing figures are not overwritten; use `--output-dir` to select a new directory. The phase defaults produce one comparison figure per system.

All plotting scripts accept `--system`, `--method`, `--dt` and `--seed`. For a single Duffing/SEEK setting:

```bash
python Plot_codes/plot_nmse.py --system duffing --method SEEK --dt 0.4 --seed 0
python Plot_codes/plot_phase.py --system duffing --method SEEK --dt 0.4 --seed 0
```

To use newly computed metrics, add `--input-root results/metrics`, or use `--input path/to/metric.csv` for one CSV; these options are mutually exclusive. For phase plots, the input must be an MSE CSV. Default input/output locations resolve from the scripts' project root; explicit relative paths resolve from the current working directory.

## Complete SEEK matrix

From the repository root:

```bash
python scripts/train.py --module canonical -- --system duffing --dt 0.4 --seed 0 --output-dir outputs/canonical_one
python scripts/train.py --module canonical -- --dry-run --output-dir outputs/canonical_plan
python scripts/train.py --module canonical -- --output-dir outputs/canonical_all
python experiments/canonical_systems/Compute_metrics_codes/batch_compute_mse.py --results-root outputs/canonical_all --method SEEK --output-dir outputs/canonical_mse
python experiments/canonical_systems/Compute_metrics_codes/batch_compute_nmse.py --results-root outputs/canonical_all --method SEEK --output-dir outputs/canonical_nmse
```

The matrix contains 870 SEEK tasks: 29 system/interval conditions and 30 seeds.
Each task reads its recorded hyperparameters from the corresponding model JSON.
The archive also contains 4,350 baseline models. Recorded fitting times come from
the native model/configuration files, independently of plotting time.
