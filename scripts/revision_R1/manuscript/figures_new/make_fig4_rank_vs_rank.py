"""Rank-vs-rank figure (fig:rank-vs-rank) -- in-distribution (PANDA) versus cross-cohort (TCGA-PRAD) QWK of the twelve
configurations: the CONFIRMATORY H4 cells (Amendment 1 of 14_R1_08_prespecification_2026-11-03.md).
Redrawn 2026-11-03 (session 8; author decision "option A" for fill F12): the previous version plotted the interim cells
(seed-42 checkpoints); it is kept in ../figures/_superseded/ together with its script.

x = three-seed nested PANDA cell mean (analysis/multiseed_tables_final_2026-11-02.json, cells[*].mean) with its
    Nadeau-Bengio fold 95% CI (cells[*].ci_nb_folds) as a horizontal bar;
y = three-seed mean of the cancer-only five-fold-ensemble TCGA-PRAD QWK (rule R2) of the nested models
    (analysis/r1_08_results.json cells.cell_means.R2_primary[*].mean; UNI v1 from R1_08, UNI2-h from the R1_05 nested arm,
    primary feature source), with the range over seeds 42, 43 and 44 (per_seed) as a vertical bar.
Kendall tau-b, two-sided p and the Holm-adjusted p (H1-H4) are read from r1_08_results.json and re-checked here: the y values
must equal analysis/tcga_cells_nested.csv (the confirmatory input) and h4_confirmatory.y, the x values h4_confirmatory.x,
and scipy's kendalltau on (x, y) must reproduce tau and p. This script only draws; it computes no reported number.
Output: fig4_rank_vs_rank.pdf (vector) + .png preview.   Usage: python -P make_fig4_rank_vs_rank.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ANA = HERE.parents[1] / 'analysis'
R108 = ANA / 'r1_08_results.json'
CSV = ANA / 'tcga_cells_nested.csv'
MS = ANA / 'multiseed_tables_final_2026-11-02.json'
OUT_PDF = HERE / 'fig4_rank_vs_rank.pdf'
OUT_PNG = HERE / 'fig4_rank_vs_rank.png'

INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d2'
ENC_COL = {'UNI': '#2a78d6', 'UNI2-h': '#e34948'}
AGGS = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
MARK = {'ABMIL': 'o', 'DualBranch': 's', 'SpatialMult': '^', 'SpatialAdd': 'v', 'RetNet': 'D', 'SpatialMultRetNet': 'P'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5})


def main():
    r8 = json.loads(R108.read_text(encoding='utf-8'))
    ms = json.loads(MS.read_text(encoding='utf-8'))
    h4 = r8['h4_confirmatory']
    cells = [(enc, agg) for enc in ('UNI', 'UNI2-h') for agg in AGGS]
    keys = [f'{e}|{a}' for e, a in cells]
    assert r8['cells']['cells_order'] == keys, r8['cells']['cells_order']
    cm = r8['cells']['cell_means']['R2_primary']
    tcga = np.array([cm[k]['mean'] for k in keys], dtype=float)
    seeds = np.array([[cm[k]['per_seed'][s] for s in ('42', '43', '44')] for k in keys], dtype=float)
    assert np.allclose(seeds.mean(axis=1), tcga, rtol=0, atol=1e-12)
    panda = np.array([ms['cells'][k]['mean'] for k in keys], dtype=float)
    xci = np.array([ms['cells'][k]['ci_nb_folds'] for k in keys], dtype=float)
    # the confirmatory input file and the JSON's test vectors
    with CSV.open(encoding='utf-8') as fh:
        rows = {f"{r['encoder']}|{r['aggregator']}": float(r['qwk']) for r in csv.DictReader(fh)}
    assert sorted(rows) == sorted(keys) and all(abs(rows[k] - tcga[i]) < 1e-12 for i, k in enumerate(keys))
    assert np.allclose(np.asarray(h4['y'], float), tcga, rtol=0, atol=1e-12)
    assert np.allclose(np.asarray(h4['x'], float), panda, rtol=0, atol=1e-12)
    tau, p = h4['tau_b'], h4['p_two_sided']
    p_holm = r8['holm_H1_H4']['adjusted']['H4']
    t_chk, p_chk = stats.kendalltau(panda, tcga)
    assert abs(t_chk - tau) < 1e-12 and abs(p_chk - p) < 1e-9, (t_chk, p_chk, tau, p)
    assert h4['S'] == -34 and f'{tau:.2f}' == '-0.52' and f'{p:.3f}' == '0.021' and f'{p_holm:.3f}' == '0.063'

    fig, ax = plt.subplots(figsize=(3.6, 3.3), dpi=200)
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for i, (enc, agg) in enumerate(cells):
        col = ENC_COL[enc]
        ax.plot([xci[i, 0], xci[i, 1]], [tcga[i], tcga[i]], color=col, lw=0.6, alpha=0.6, zorder=2)
        ax.plot([panda[i], panda[i]], [seeds[i].min(), seeds[i].max()], color=col, lw=0.6, alpha=0.6, zorder=2)
        ax.scatter([panda[i]], [tcga[i]], marker=MARK[agg], s=28, facecolor='white', edgecolor=col, lw=1.1, zorder=3)
    # direct labels: per-point offsets (points), chosen after viewing the rendered figure so that no two labels overlap
    NUDGE = {('UNI', 'ABMIL'): (6, 4, 'left'), ('UNI', 'SpatialMult'): (4, 7, 'left'),
             ('UNI', 'SpatialAdd'): (-5, -6, 'right'), ('UNI', 'DualBranch'): (-6, -4, 'right'),
             ('UNI', 'RetNet'): (6, -3, 'left'), ('UNI', 'SpatialMultRetNet'): (6, 4, 'left'),
             ('UNI2-h', 'ABMIL'): (-6, -3, 'right'), ('UNI2-h', 'DualBranch'): (6, 0, 'left'),
             ('UNI2-h', 'SpatialMult'): (6, -4, 'left'), ('UNI2-h', 'SpatialAdd'): (6, -1, 'left'),
             ('UNI2-h', 'RetNet'): (-6, -2, 'right'), ('UNI2-h', 'SpatialMultRetNet'): (-6, 2, 'right')}
    for i, (enc, agg) in enumerate(cells):
        dx, dy, ha = NUDGE[(enc, agg)]
        ax.annotate(agg, (panda[i], tcga[i]), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                    fontsize=5.8, color=ENC_COL[enc], zorder=4,
                    bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none', alpha=0.85))
    ax.set_xlabel('PANDA QWK (three-seed nested mean)')
    ax.set_ylabel('TCGA-PRAD cancer-only QWK (three-seed nested mean, R2)')
    ax.set_title(f"Kendall τ = {tau:.2f}, two-sided p = {p:.3f} (Holm-adjusted {p_holm:.3f})".replace('-', '−', 1),
                 fontsize=7, color=INK)
    for enc in ENC_COL:
        ax.scatter([], [], marker='o', s=22, facecolor='white', edgecolor=ENC_COL[enc], lw=1.1, label=enc)
    ax.legend(frameon=False, loc='lower left', fontsize=6.5, title='Encoder bundle', title_fontsize=6.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG)
    print(f'wrote {OUT_PDF.name} and {OUT_PNG.name}; tau={tau:.4f} p={p:.4f} Holm={p_holm:.4f}; '
          f'12 points verified against r1_08_results.json, tcga_cells_nested.csv and the multiseed table')


if __name__ == '__main__':
    sys.exit(main())
