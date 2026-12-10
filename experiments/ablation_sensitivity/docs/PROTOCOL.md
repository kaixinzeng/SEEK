# Ablation and hyperparameter-sensitivity protocol

Commands below run from this experiment directory, except dependency installation at the package root. Four ablations correspond to SI Figures 5–8 and eight scans to Figure 9. The DAG ablation is inactive in the SI. The a3off/a5off identifiers are executable switch names; use the documented mechanism definitions when interpreting them.

There are 540 grouped ablation records (120/120/240/60), with 420 byte-distinct JSON models because base records are reused. The first three groups use seeds 0–9; challenge uses 0–4. Sensitivity uses seeds 7, 11, 13, 23, 42. VDP dt=.5 a1 seed4 has validation fraction .30 and a divergent test rollout, which remains a failure.

## Environment

From the package root:

```bash
python -m pip install -r requirements.txt
```

The integrated environment was exercised on macOS CPU with Python 3.13.5. The contributor's earlier environment used Python 3.8.15, NumPy 1.24.3, SciPy 1.10.1, Matplotlib 3.7.5, SymPy 1.13.3 and pandas 2.0.3; that older environment was not recreated. No external symbolic-regression or biology-training project is required.

## Archive evaluation and figures

```bash
python reproduce.py --output-dir outputs/paper_replay
python verify_delivery.py --output outputs/delivery_check.json
```

The default uses all seeds and writes five PDF/PNG figure pairs, per-seed and summary CSVs, and replay_report.json. `--quick` takes two seeds per group for debugging, not paper reporting. Missing conditions/seeds, duplicate seeds or failed plots cause nonzero exit status.

Ablation evaluates the exported equations with RK4 on independent tests. MSE is the arithmetic mean over finite seeds, with total/finite/nonfinite counts and finite fractions shown. Runtime is the median. Complexity uses archived `equation_complexity`: shared exported-DAG node/connection cost, not a replacement SymPy traversal count. CSVs provide both means and medians; challenge plots use mean complexity and the other ablations use medians.

Sensitivity panels a–g use the maximum componentwise relative derivative RMSE; panel h uses independent pendulum rollout MSE. Missing historical BIC errors are recomputed from the exported equations and full reference states/derivatives. Points show arithmetic means. Log panels use t intervals computed for the mean in log10 space and back-transformed; linear panels use linear-space intervals. Structure comparisons normalize expanded symbolic terms and pair the actual seed IDs.

The code default is `default`: replay without a plan selects a .30 validation reference. The `archive` protocol uses .25. Select `--reference-validation .25` explicitly to use the archive configuration as the reference. This changes the marker and same-seed structure reference, not historical training. A supplied plan determines the automatic reference for its own results.

## New ablation runs

```bash
python run_ablation.py --dry-run --output-dir outputs/ablation_plan
python run_ablation.py --experiment weakflow --only duffing,0.1,a3off,0 --output-dir outputs/ablation_one
python run_ablation.py --output-dir outputs/ablation_all
python run_ablation.py --output-dir outputs/ablation_all --resume
python reproduce.py --figures ablation --ablation-root outputs/ablation_all --output-dir outputs/new_ablation_plots
```

Output uses `<output-dir>/ablation-<group>/results/<system>_dt<dt>/*.json`, plus plans, logs, attempt metadata and run_report. The full matrix has 540 positions: 480 new fits and 60 Pareto-base reuses from newly completed Koopman base runs. Running Pareto alone trains a missing base under the Koopman protocol; it never presents an archived model as a new fit. Weakflow base models are refit under their native driver protocol.

Use `--experiment`, `--only` or `--max-runs` to select work. The original group scripts dispatch to the same safe entry. A fresh directory is required; `--resume` requires identical input/source/configuration hashes and retries failures while retaining previous attempts. Budget-limited results remain explicitly labeled.

Current soft budgets are Koopman 0 (disabled), weakflow 600 s, Pareto disabled variants 600 s and challenge 1800 s; shared Pareto base uses Koopman settings. These executable rerun settings are not proof of every historical budget. Twelve archived records are budget-limited. Seven Koopman fits exceed the old 2400 s watchdog, so the rerun watchdog is 39600 s while the engine's hard limit remains 36000 s. This does not increase a soft search budget.

Optional Koopman `--noise` is an extra 1% scan outside the paper matrix. The extra inputs are not supplied and missing inputs cause an explicit failure.

## New sensitivity runs

```bash
python run_sensitivity.py --dry-run --output-dir outputs/sensitivity_plan
python run_sensitivity.py --param common_dag_resource_tier --value 1 --noise 0 --seed 7 --output-dir outputs/sensitivity_one
python run_sensitivity.py --protocol default --output-dir outputs/sensitivity_all
python run_sensitivity.py --protocol archive --output-dir outputs/sensitivity_archive_protocol
python reproduce.py --figures sensitivity --sensitivity-root outputs/sensitivity_all/results --output-dir outputs/new_sensitivity_plots
```

`default` is the current default and uses validation fraction .30 and limit-cycle dt=.1. `archive` is an explicit alternative using .25 and 1.1. Each full matrix has 295 tasks. Inputs, engine hashes, actual defaults, noise seed, requested/effective windows, per-task JSONs, logs and plotting TXT files are recorded. Default timeout is 3600 s; `--resume` retries incomplete/failed tasks. Original run_sub.py/run_mechanism.py entry points route through this interface rather than appending to historical TXT files.

The pendulum development segment has 87 points. Requested windows 16/24/32/40/48/96 produce effective lengths 16/24/32/40/43/43, for 6x5=30 runs. A full batch is needed for a complete paper figure; one task is an execution check.

## Validation

```bash
python -m unittest discover -s tests -v
python verify_delivery.py --output outputs/delivery_check.json
```

The module validator checks archive/input hashes, task metadata, sensitivity grids and Python syntax. See the root `docs/REPRODUCING.md` for package checks and recorded execution results.

## Weak-flow interpretation

The archived weak-flow switch jointly skips the initial fixed-support trajectory
refit, affine-argument candidate refinement and the later flow challenge that
combines weak-integral/trajectory fitting and candidate comparison. Koopman
reconstruction and integral-loss-based candidate scoring remain enabled.
It does not disable every use of integral information. No separate
weak-integral-only intermediate snapshot is claimed. Pareto ablations change
ranking objectives; they do not remove all subsequent equation feedback.
Training engines, ablation switches and accepted sensitivity defaults are
defined by the supplied fixed engine files.

## Inputs and engine definitions

`dataset/` contains the 92 fixed NPY inputs. `docs/ARCHIVE_INVENTORY.json`
records the input and result hashes. `01_main_method/SEEK.py` and
`02_ablation/SEEK_engine_base.py` are the base source; the supplied patched
engine and `apply_ablation_switches.py` implement the 23 switch patches.
The root `docs/provenance/ENGINE_VERSIONS.csv` identifies these versions.

Ablation inputs:VDP 60x30x2 at dt=.1/.3/.5; Duffing 300x10x2 at dt=.1/.3/.4. Native validation fraction is .30, tier=1, workers=6. Independent tests contain 12 VDP and 60 Duffing trajectories with dt=.01. Evaluation uses exported-equation precision. A nonfinite trajectory or absolute state exceeding 1000 makes the model rollout invalid.

Challenge inputs already contain fixed 10% Gaussian noise from dataset/noise-data/gen_noise_data.py, using seed 20261001+condition_index. Arms within a condition share inputs. Use the supplied arrays directly; choose a new SEEK_NOISE_DATA directory for regeneration.

Sensitivity uses the first 120 Duffing trajectories at dt=.4, 60 VDP trajectories at dt=.5 and 30 limit-cycle trajectories. The `archive` protocol uses limit-cycle dt=1.1; the default `default` runner sets dt=.1. Synthetic-system error is the maximum across components of derivative RMSE divided by true-derivative RMS. Noise scales with each state's standard deviation and uses seed*1000+int(noise*1000). Pendulum uses the first 80% (87 points) of processed train_dt0.1.npy with internal validation .30. Independent testing uses the final 20% of the high-resolution reference (261 points, 120 Hz); video reacquisition is unnecessary.

Base defaults come from worker.DEFAULTS; run_sensitivity.py applies the selected protocol. Grids are in configs/sensitivity_tasks.json. Archived TXT records contain scanned values, seeds, equations and metrics. New runs record the complete selected configuration.

Original per-run ABL_TIME_BUDGET values were not completely recorded. Eleven Koopman and one Pareto record are marked time_budget_limited; exact soft budgets cannot be inferred from elapsed time. New runs preserve budgets, switches, source/input hashes and failure logs. Historical Pareto base equals Koopman base, while current disabled variants use a 600 s budget. Budget equivalence across these archived arms is not fully established;
interpret mechanism comparisons within the recorded settings. New controlled
runs record their complete budgets explicitly.

Complexity retains the engine's cached candidate_structural_cost exported as equation_complexity. Without a reference, it counts shared exported-DAG nodes, nonzero-coefficient connections and summation connections. It is not a SymPy preorder traversal of printed equations. Missing historical complexity must be reported, not silently replaced.

The compatibility name `si1107` selects `default`. Use the explicit protocol
name and recorded parameter values when reporting new runs. The controlled
representation experiment has its own
[guide](../../controlled_representation/docs/PROTOCOL.md).

## Repository-root entry points

```bash
python scripts/train.py --module ablation -- --experiment weakflow --only duffing,0.1,a3off,0 --output-dir outputs/ablation_one
python scripts/train.py --module ablation -- --output-dir outputs/ablation_all
python scripts/train.py --module sensitivity -- --protocol default --dry-run --output-dir outputs/sensitivity_plan
python scripts/train.py --module sensitivity -- --protocol default --output-dir outputs/sensitivity_all
```
