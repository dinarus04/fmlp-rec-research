"""Plot the output of analyze_padding_spectrum.py (requires matplotlib)."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('results_dir', type=Path)
args = parser.parse_args()
root = args.results_dir
with (root / 'summary.csv').open() as f:
    summary = list(csv.DictReader(f))
with (root / 'spectra.csv').open() as f:
    spectra = list(csv.DictReader(f))
models = [('fmlp_metrics_full', 'Обучаемый фильтр'),
          ('chebyshev1_order4_cutoff03_ripple1', 'Чебышёв I: порядок 4, срез 0,3')]
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
for j, (model, title) in enumerate(models):
    for comp, label, color in [('full', 'Полный вход', '#345e9b'), ('real', 'Только реальные позиции', '#db8532'), ('padding', 'Только padding-позиции', '#9c4a71')]:
        vals = [r for r in spectra if r['model']==model and r['cohort']=='natural' and r['group']=='4-5' and r['component']==comp]
        vals.sort(key=lambda r: int(r['bin']))
        ax[0,j].plot([float(r['frequency_normalized']) for r in vals],
                     [float(r['mean_energy_fraction']) for r in vals], marker='o', ms=3, lw=1.6,
                     color=color, label=label)
    ax[0,j].set_title(title + '\nИстории длиной 4–5: 11 383 пользователя', fontsize=11, weight='bold')
    ax[0,j].set_xlabel('Нормированная частота (1 = Найквист)')
    ax[0,j].set_ylabel('Средняя доля энергии в компоненте')
    ax[0,j].set_ylim(bottom=0)
    ax[0,j].grid(alpha=.2)
    ax[0,j].legend(frameon=False, fontsize=8)
    matched = [r for r in summary if r['model']==model and r['cohort']=='matched_suffix']
    matched.sort(key=lambda r: int(r['group']))
    labels = [r['group'] for r in matched]
    xpos = list(range(len(labels)))
    ax[1,j].plot(xpos, [100*float(r['mean_padding_input_energy_share']) for r in matched],
                 marker='o', color='#9c4a71', label='Доля энергии padding во входе, среднее')
    ax[1,j].plot(xpos, [100*float(r['leakage_ratio_median']) for r in matched],
                 marker='s', color='#287b70', label='Норма вклада padding / выхода, медиана')
    ax[1,j].set_title('Одинаковые 153 пользователя с историей ≥50', fontsize=10)
    ax[1,j].set_xticks(xpos, labels)
    ax[1,j].set_xlabel('Количество последних товаров в истории')
    ax[1,j].set_ylabel('Процент')
    ax[1,j].set_ylim(bottom=0)
    ax[1,j].grid(alpha=.2)
    ax[1,j].legend(frameon=False, fontsize=8)
fig.suptitle('Padding и спектр в первом фильтрующем блоке', fontsize=15, weight='bold')
fig.savefig(root / 'padding_spectrum.png', dpi=180, bbox_inches='tight', facecolor='white')
fig.savefig(root / 'padding_spectrum.svg', bbox_inches='tight', facecolor='white')
print(root / 'padding_spectrum.png')
