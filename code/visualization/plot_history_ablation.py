"""Replot Fig. 6 from saved results; no training or result-file mutation."""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RESULT = Path(__file__).resolve().parents[2] / 'result'
SOURCE = RESULT / 'Ablation_Experiment/metrics/ablation_metrics_summary.csv'
SCALER = RESULT / 'datasets/scaler_0101_train.json'
OUTPUT = RESULT / 'PlotAll/State_History_Ablation'
STATES = ['RotorSpeed', 'GeneratorSpeed', 'GeneratorTorque', 'PitchAngle']
LABELS = ['Rotor speed', 'Generator speed', 'Generator torque', 'Pitch angle']
METHODS = [('rolling_hankel', 'RHDK', '#56A0C8'), ('no_hankel', 'Current state only', '#E3AC55')]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(SOURCE.open(encoding='utf-8-sig')))
    std = json.loads(SCALER.read_text(encoding='utf-8'))['std']
    selected = []
    for state in STATES:
        assert std[state] > 0
        for method, label, _ in METHODS:
            matches = [r for r in rows if r['method'] == method and int(r['horizon']) == 100 and r['state'] == state]
            assert len(matches) == 1
            row = matches[0]
            selected.append(dict(state=state, method=method, label=label, horizon=100,
                                 NRMSE_mean=100*float(row['RMSE_mean'])/std[state],
                                 NRMSE_seed_SD=100*float(row['RMSE_std'])/std[state], seeds=3, starts_per_seed=3))
    assert len(selected) == 8 and all(np.isfinite(float(x['NRMSE_mean'])) and float(x['NRMSE_seed_SD']) >= 0 for x in selected)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65})
    fig, axes = plt.subplots(2, 2, figsize=(5.15, 3.65), layout='constrained')
    for index, (ax, state, title) in enumerate(zip(axes.flat, STATES, LABELS)):
        values = [next(x for x in selected if x['state'] == state and x['method'] == method) for method, _, _ in METHODS]
        means = np.array([x['NRMSE_mean'] for x in values])
        spread = np.array([x['NRMSE_seed_SD'] for x in values])
        ax.bar([0, 1], means, width=.52, color=[x[2] for x in METHODS], edgecolor='#4F5963', linewidth=.55, zorder=2)
        ax.errorbar([0, 1], means, yerr=spread, fmt='none', ecolor='#222222', capsize=3, lw=.8, zorder=3)
        ax.set(xticks=[0, 1], xticklabels=[x[1] for x in METHODS], ylabel='NRMSE (%)', xlim=(-.55, 1.55), ylim=(0, max(means+spread)*1.20))
        ax.set_title(f'({chr(97+index)}) {title}', loc='left', fontweight='bold')
        ax.yaxis.grid(True, color='#DFE3E7', linewidth=.45, zorder=0)
        ax.set_axisbelow(True)
    fig.savefig(OUTPUT / 'fig06_history_ablation_100steps.pdf', facecolor='white')
    fig.savefig(OUTPUT / 'fig06_history_ablation_100steps.svg', facecolor='white')
    fig.savefig(OUTPUT / 'fig06_history_ablation_100steps.png', dpi=600, facecolor='white')
    plt.close(fig)
    with (OUTPUT/'fig06_history_ablation_100steps_source.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print('FIG6: 2 history configurations × 4 states; mean ± seed SD; 100 steps; all three starts and seeds retained.')
    print('SOURCE_SHA256', hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    print('OUTPUT', OUTPUT)


if __name__ == '__main__':
    main()
