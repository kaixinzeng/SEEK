from pathlib import Path
import importlib.util
import json
import argparse

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_context("paper", font_scale=1.5)
sns.set_style("whitegrid")

ode_fig_size = (8, 12)
pde_fig_size = (6, 5)
# This aspect ratio matches the supplementary aggregate panels (Figure A10).
overall_fig_size = (11.0, 3.15)
hue_order = ['Clean', '40', '30', '20', '10']
snr_palette = {
    'Clean': '#2C6DA1',
    '40': '#4FA8D5',
    '30': '#7EBEDD',
    '20': '#AED5E8',
    '10': '#D4E8F2',
}
marker_size = 10

dataset_name_mapping = {
    'burgers': 'Burgers',
    'kdv': 'KdV',
    'kuramoto_sivishinky': 'Kuramoto-Sivishinky',
    'advection1d': 'Advection',
    'nls': 'Nonlinear Schrödinger',
    'advection_diffusion_2d': 'Advection-Diffusion (2D)',
    'reaction_diffusion_2d': 'Reaction-Diffusion (2D)',
    'heat_soil_uniform_1d_p1': 'Heat (1D)',
    'heat_soil_uniform_2d_p1': 'Heat (2D)',
    'heat_soil_uniform_3d_p1': 'Heat (3D)',
    'navier_stokes_channel': 'Navier-Stokes (Channel)',
    'heat_laser': 'Heat (Laser)',
    'navier_stokes_cylinder': 'Navier-Stokes (Cylinder)',
    'reaction_diffusion_cylinder': 'Reaction-Diffusion (Cylinder)',
}

pde_dataset_order = [
    'Advection',
    'Burgers',
    'KdV',
    'Kuramoto-Sivishinky',
    'Advection-Diffusion (2D)',
    'Heat (1D)',
    'Heat (2D)',
    'Heat (3D)',
    'Heat (Laser)',
    'Reaction-Diffusion (2D)',
    'Nonlinear Schrödinger',
    'Navier-Stokes (Channel)',
    'Navier-Stokes (Cylinder)',
    'Reaction-Diffusion (Cylinder)',
]

common_pde_datasets = [
    'Advection',
    'Burgers',
    'KdV',
    'Kuramoto-Sivishinky',
    'Advection-Diffusion (2D)',
    'Heat (1D)',
]

method_name_mapping = {
    'esindy': 'ESINDy',
    'eql': 'EQL',
    'sindy': 'SINDy',
    'operon': 'Operon',
    'pysr': 'PySR',
    'wsindy': 'WSINDy',
    'ewsindy': 'E-WSINDy',
    'bayesian': 'Bayesian',
    'dso': 'uDSR',
    'odeformer': 'ODEFormer',
    'pdefind': 'PDEFind',
    'deepmod': 'DeepMoD',
    'e2e': 'End2end',
    'SEEK': 'SEEK',
}

pde_method_order = [
    'PDEFind',
    'Bayesian',
    'WSINDy',
    'E-WSINDy',
    'DeepMoD',
    'PySR',
    'Operon',
]

ode_method_order = [
    'SINDy',
    'ESINDy',
    'PySR',
    'Operon',
    'EQL',
    'uDSR',
    'ODEFormer',
    'End2end',
    'SEEK',
]

# This ordering also fixes the colour mapping in Figure A11 to the published
# ordering (the default Seaborn ``tab10`` palette is used).
ode_training_time_method_order = [
    'EQL',
    'uDSR',
    'PySR',
    'ODEFormer',
    'ESINDy',
    'End2end',
    'Operon',
    'SINDy',
    'SEEK',
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default="result")
    parser.add_argument("--output_dir", type=Path, default="figs")
    return parser.parse_args()

def plot_by_dataset(results: pd.DataFrame, figures_path: Path, data_type: str):
    df = results[results.data_type == data_type]
    for method_name in df.method.unique():
        df_method = df[df.method == method_name]
        plt.figure(figsize=pde_fig_size if data_type == 'pde' else ode_fig_size)
        sns.stripplot(
            data=df_method,
            x='nmse',
            y='dataset',
            hue='snr',
            hue_order=hue_order,
            palette='magma',
            size=marker_size,
            jitter=False,
            marker='X',
            order=pde_dataset_order if data_type == 'pde' else None,
        )

        handles, labels = plt.gca().get_legend_handles_labels()
        ordered = [handles[labels.index(label)] for label in hue_order]
        plt.legend(title="Noise", handles=ordered)

        plt.title(method_name_mapping[method_name])
        plt.xscale('log')
        plt.xlabel('NMSE')
        plt.ylabel('')
        plt.tight_layout()
        plt.savefig(figures_path / f'nmse-{method_name}-{data_type}.pdf')
        plt.close()

        plt.figure(figsize=pde_fig_size if data_type == 'pde' else ode_fig_size)
        # How to control the order of y labels? answer: use order parameter
        sns.stripplot(
            data=df_method,
            x='complexity',
            y='dataset',
            hue='snr',
            hue_order=hue_order,

            palette='magma',
            size=10,
            jitter=False,
            marker='X',
            order=pde_dataset_order if data_type == 'pde' else None,
        )

        handles, labels = plt.gca().get_legend_handles_labels()
        ordered = [handles[labels.index(label)] for label in hue_order]
        plt.legend(title="SNR", handles=ordered)

        plt.title(method_name_mapping[method_name])
        plt.xscale('log')
        plt.ylabel('')
        plt.xlabel('Complexity')
        plt.tight_layout()
        plt.savefig(figures_path / f'complexity-{method_name}-{data_type}.pdf')
        plt.close()

def plot_by_method(results: pd.DataFrame, figures_path: Path, data_type: str):
    df = results[results.data_type == data_type].copy()
    if data_type == 'pde':
        df = df[df.dataset.isin(common_pde_datasets)]
    df.loc[:, 'method'] = df['method'].map(method_name_mapping, na_action='ignore').fillna(df['method'])

    method_order = pde_method_order if data_type == 'pde' else ode_method_order
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=overall_fig_size)
    common = dict(
        data=df,
        x='method',
        hue='snr',
        hue_order=hue_order,
        palette=snr_palette,
        fill=True,
        gap=0.16,
        linewidth=0.6,
        fliersize=1.4,
        order=method_order,
    )
    sns.boxplot(y='nmse', ax=ax1, **common)
    sns.boxplot(y='complexity', ax=ax2, **common)

    for panel, axis, ylabel in (
        ('a', ax1, 'Derivative NMSE'),
        ('b', ax2, 'Expression complexity'),
    ):
        axis.set_yscale('log')
        axis.set_xlabel('Method', color='#30343A')
        axis.set_ylabel(ylabel, color='#30343A')
        axis.tick_params(axis='both', colors='#30343A', labelsize=7.5)
        axis.tick_params(axis='x', rotation=28)
        for label in axis.get_xticklabels():
            label.set_horizontalalignment('right')
        axis.grid(axis='y', color='#DDE1E6', linewidth=0.55)
        axis.grid(axis='x', visible=False)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_color('#AAB0B6')
            spine.set_linewidth(0.6)
        axis.text(-0.10, 1.02, panel, transform=axis.transAxes,
                  fontsize=10, fontweight='bold', color='#30343A')

    handles, labels = ax1.get_legend_handles_labels()
    ordered = [handles[labels.index(label)] for label in hue_order]
    ax1.legend().remove()
    ax2.legend().remove()
    fig.legend(
        handles=ordered,
        labels=hue_order,
        title='SNR (dB)',
        loc='upper center',
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(hue_order),
        frameon=False,
        fontsize=8,
        title_fontsize=8,
    )
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.29, top=0.80, wspace=0.24)
    plt.savefig(figures_path / f'{data_type}.pdf', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)


def ode_state_dimensions() -> dict[str, int]:
    """Return the state dimension for each built-in ODE dataset.

    Results produced before ``n_state_variables`` was added to the JSONL
    records can still be used to reproduce Figure A11.  New runs store the
    dimension directly, which also supports custom ODE datasets.
    """
    module_path = Path(__file__).with_name('strogatz_ode.py')
    spec = importlib.util.spec_from_file_location('mdbench_strogatz_ode', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        equation['name'].lower().replace(' ', '-'): equation['dim']
        for equation in module.equations
    }


def plot_ode_training_time(results: pd.DataFrame, figures_path: Path):
    """Reproduce Figure A11 from successful ODE benchmark runs.

    The reported time is the wall-clock interval recorded by
    ``train_and_evaluate``: hyperparameter tuning plus the final fit, but not
    prediction or data loading.  Each point aggregates all successful ODEs of
    a given state dimension and all five noise settings.
    """
    if 'train_time' not in results:
        print('Skipping ODE training-time plot: combined results have no train_time column.')
        return

    df = results[(results.data_type == 'ode') & results.train_time.notna()].copy()
    if df.empty:
        print('Skipping ODE training-time plot: no successful ODE runs with recorded training time.')
        return

    df['train_time'] = pd.to_numeric(df['train_time'], errors='coerce')
    df = df[df.train_time > 0]
    if 'n_state_variables' in df:
        df['n_state_variables'] = pd.to_numeric(df['n_state_variables'], errors='coerce')
    else:
        df['n_state_variables'] = pd.NA

    missing_dim = df.n_state_variables.isna()
    if missing_dim.any():
        dimensions = ode_state_dimensions()
        df.loc[missing_dim, 'n_state_variables'] = df.loc[missing_dim, 'dataset'].map(dimensions)

    df = df.dropna(subset=['n_state_variables'])
    df['n_state_variables'] = df['n_state_variables'].astype(int)
    df['method'] = df['method'].map(method_name_mapping).fillna(df['method'])
    df = df[df.method.isin(ode_training_time_method_order)]
    if df.empty:
        print('Skipping ODE training-time plot: no supported ODE methods were found.')
        return

    # Figure A11 is intentionally larger than the aggregate box plot and uses
    # enlarged text so it remains readable when inserted in the supplement.
    with sns.plotting_context('paper', font_scale=3.5):
        fig, ax = plt.subplots(figsize=(16, 12), dpi=120)
        sns.lineplot(
            data=df,
            x='n_state_variables',
            y='train_time',
            hue='method',
            hue_order=ode_training_time_method_order,
            estimator='mean',
            errorbar=('ci', 95),
            n_boot=1000,
            seed=42,
            marker='o',
            markersize=12,
            linewidth=3,
            ax=ax,
        )
        ax.set_yscale('log')
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel('# State Variables')
        ax.set_ylabel('Training Time (s)')
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=True)
        fig.tight_layout()
        fig.savefig(figures_path / 'ode_train_time.pdf', dpi=120)
    plt.close(fig)

if __name__ == "__main__":
    args = parse_args()
    results_dir = args.results_dir
    figures_path = args.output_dir
    results_path = results_dir / 'combined.csv'
    if not results_path.exists():
        results_path = list(results_dir.glob('*.csv'))[0]
    results = pd.read_csv(results_path)

    # Remove deepmod results because it is not implemented fully yet
    # results = results[~(results.method == 'deepmod')]

    # Remove eql results for PDEs because most of them are failed
    results = results[~((results.data_type == 'pde') & (results.method == 'eql'))]

    results = results.dropna(subset=['nmse', 'complexity'])
    # Make a warning if there are duplicate rows
    if results.duplicated(subset=['method', 'dataset', 'snr']).any():
        print("""Warning: There are duplicate rows in the combined results.
        Removing the dupliacets for the plots.""")
        results = results.drop_duplicates(subset=['method', 'dataset', 'snr'])

    results['dataset'] = results['dataset'].map(dataset_name_mapping, na_action='ignore').fillna(results['dataset'])
    figures_path.mkdir(parents=True, exist_ok=True)
    for data_type in ['pde', 'ode']:
        if not (results.data_type == data_type).any():
            continue
        plot_by_method(results, figures_path, data_type)
        plot_by_dataset(results, figures_path, data_type)
    plot_ode_training_time(results, figures_path)
