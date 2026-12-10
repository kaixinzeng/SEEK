# SEEK

Symbolic Equation Extraction via Koopman operators discovers continuous-time
governing equations from sparsely sampled trajectories. This repository accompanies
**Learning symbolic Koopman representations to discover governing equations from sparse observations**.

This repository includes the code, demo inputs, experiment inputs and archived
results used by the workflows below. After downloading or cloning the repository,
install the relevant dependencies and run the commands from its root directory.

## Install and run

Use Python 3.13 in an isolated environment. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The CPU demo fits a new Duffing model and evaluates it on 60 independent test
trajectories. `outputs/demo/` contains `equations.txt`, `model.json`, `metrics.json`,
`prediction.png`, numerical predictions and a reproducibility record. It does not
load a fitted model. On Windows, activate with `.venv\Scripts\activate`.
Use a new `--output-dir` for each run.

## Reproduce the paper results

```bash
python -m pip install -r requirements-replay.txt
python scripts/reproduce.py --module all --output-dir outputs/paper_replay
```

This computes statistics and comparison plots from the supplied archives, including
baseline results. It generates all six main figures, supplementary plots/tables,
an HTML preview and `paper_check.json`. Baselines are not retrained by this command.
See [reproduction instructions](docs/REPRODUCING.md) and the
[figure/table index](docs/PAPER_INDEX.csv) for inputs, commands and outputs.

## Run new experiments

```bash
python scripts/train.py --module canonical -- --system duffing --dt 0.4 --seed 0 --output-dir outputs/duffing_new
```

The experiment guides below cover single runs, complete matrices and plotting
new results. `scripts/train.py` forwards arguments after `--` to the selected
module; append `-- --help` to inspect its options.
Root requirements cover the demo and archive replay. Full baseline training and
HSPC projection use the module-specific environments below.

| Experiment | Detailed protocol |
| --- | --- |
| Canonical systems | [Guide](experiments/canonical_systems/docs/PROTOCOL.md) |
| Controlled representations | [Guide](experiments/controlled_representation/docs/PROTOCOL.md) |
| Real systems | [Guide](experiments/real_systems/docs/PROTOCOL.md) |
| Power systems | [Guide](experiments/power_systems/docs/protocol.md) |
| MDBench | [Guide](experiments/mdbench/docs/MDBENCH_REPRODUCTION.md) |
| HSPC | [Guide](experiments/hspc/docs/HSPC_REPRODUCTION.md) |
| Ablation and sensitivity | [Guide](experiments/ablation_sensitivity/docs/PROTOCOL.md) |

## Package contents

`core/` contains the general engine; `experiments/` contains fixed experiment
engines, inputs, configurations and result archives. `scripts/` provides shared
entry points and checks. `docs/` contains the paper guide, source information, figure/table index and
machine-readable integrity records.

```bash
python scripts/validate_delivery.py --output outputs/package_check.json
```

See [checks and validation scope](docs/REPRODUCING.md#checks-and-validation)
and [external code/data](docs/THIRD_PARTY.md). Demo inputs and the full
paper-replay archives are included in this repository; no separate data archive
or restoration step is needed. Some full reruns use additional software or
external resources documented in their experiment guides.

SEEK is distributed under the [MIT License](LICENSE). Third-party projects retain
their own licenses, notices and original README files. Citation metadata are in
[CITATION.cff](CITATION.cff).

## Use your own trajectories

The general engine accepts NumPy arrays in `(trajectory, time, state)` order:

```bash
python core/seek.py --input your_trajectories.npy --dt 0.1 --output outputs/your_model.json
```

Use `--help` for options. Paper modules use their documented engines and
configurations; [engine hashes](docs/provenance/ENGINE_VERSIONS.csv) identify them.
