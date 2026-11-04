"""Supplementary factorial bar chart (Supplementary S16; replaces figures/fig5_factorial_bars_pvalues.pdf of the submission).

Twelve best-HP configurations on PANDA (seed 42; 6 aggregators x 2 encoder bundles), fold-aligned:
  bar      = mean of the five fold-level QWKs (Table S1a);
  whisker  = Nadeau-Bengio corrected 95% interval over folds, mean +/- t(0.975, 4) SD sqrt(1/5 + 1/4) (Methods 2.5; Table S1a);
  dots     = the five fold values, drawn at a fixed horizontal offset per fold index (fold 0 left ... fold 4 right), so the same
             fold can be followed across configurations.
No significance stars: the paired comparisons are those of Table S1b, and with five folds no exact test can give a two-sided
p below 0.0625. The y axis starts at 0.90, so bar heights are not proportional to QWK (stated in the supplement text).

Reads only analysis/supp_s1_s3_tables.json (written by analysis/supp_s1_s3_tables.py) and re-checks it against
analysis/tables_seed42_results.json (fold QWKs, means and NB intervals of main-text Table 4) and against a recomputation of
the mean and the interval from the five fold values. This script only draws; it computes no reported number.
Output: figS_factorial_bars.pdf (vector, Type 42 fonts) + figS_factorial_bars.png (preview).
Usage: python -P make_figS_factorial_bars.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
ANA = HERE.parents[1] / 'analysis'
SRC = ANA / 'supp_s1_s3_tables.json'
T42 = ANA / 'tables_seed42_results.json'
OUT_PDF = HERE / 'figS_factorial_bars.pdf'
OUT_PNG = HERE / 'figS_factorial_bars.png'

INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#d9d8d2', '#ffffff'
ENC_COL = {'UNI': '#2a78d6', 'UNI2-h': '#e34948'}
ENC_LAB = {'UNI': 'UNI v1', 'UNI2-h': 'UNI2-h'}
AGGS = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
K = 5
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'axes.labelcolor': INK})


def tint(hex_col, w):
    """Mix a colour with white (w = share of the colour)."""
    c = np.array([int(hex_col[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
    return tuple(w * c + (1 - w) * 1.0)


def main():
    src = json.loads(SRC.read_text(encoding='utf-8'))
    t42 = json.loads(T42.read_text(encoding='utf-8'))['table4']
    assert all(c['status'] == 'PASS' for c in src['checks']), 'supp_s1_s3_tables.json carries a failed check'
    rows = {(r['encoder'], r['aggregator']): r for r in src['S1a']['rows'] if r['hp'] == 'bestHP'}
    assert len(rows) == 12
    tc = stats.t.ppf(0.975, K - 1)
    nb = np.sqrt(1 / K + 1 / 4)
    for (e, a), r in rows.items():
        v = np.asarray(r['fold_qwk'], float)
        assert v.shape == (K,)
        m, s = v.mean(), v.std(ddof=1)
        assert abs(m - r['mean']) < 1e-12 and np.allclose([m - tc * s * nb, m + tc * s * nb], r['nb_ci'], rtol=0, atol=1e-12)
        ref = t42[f'{e}/{a}']
        assert np.allclose(v, ref['fold_qwk'], rtol=0, atol=1e-12) and abs(m - ref['mean']) < 1e-12
        assert np.allclose(r['nb_ci'], ref['nb_ci'], rtol=0, atol=1e-12)
    y_lo, y_hi = 0.90, 0.985
    allv = [x for r in rows.values() for x in r['fold_qwk'] + r['nb_ci']]
    assert y_lo < min(allv) and max(allv) < y_hi, (min(allv), max(allv))

    fig, ax = plt.subplots(figsize=(7.0, 3.0), dpi=200)
    ax.grid(True, axis='y', color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    width, gap = 0.36, 0.03                                  # 2 bars per aggregator, small surface gap between them
    off = {'UNI': -(width + gap) / 2, 'UNI2-h': (width + gap) / 2}
    fold_dx = np.linspace(-0.40, 0.40, K) * width            # fixed position of fold 0..4 inside each bar
    ci_dx = (fold_dx[2] + fold_dx[3]) / 2                    # whisker between the fold-2 and fold-3 columns (no dot on it)
    for j, a in enumerate(AGGS):
        for e in ('UNI', 'UNI2-h'):
            r = rows[(e, a)]
            x = j + off[e]
            col = ENC_COL[e]
            ax.bar(x, r['mean'] - y_lo, width, bottom=y_lo, color=tint(col, 0.22), edgecolor='none', zorder=1)
            ax.plot([x - width / 2, x + width / 2], [r['mean'], r['mean']], color=col, lw=1.4, solid_capstyle='butt', zorder=3)
            ax.plot([x + ci_dx, x + ci_dx], r['nb_ci'], color=INK, lw=0.7, zorder=4)
            for yy in r['nb_ci']:
                ax.plot([x + ci_dx - 0.03, x + ci_dx + 0.03], [yy, yy], color=INK, lw=0.7, zorder=4)
            ax.scatter(x + fold_dx, r['fold_qwk'], s=11, facecolor=SURF, edgecolor=col, lw=0.8, zorder=5)
    # one selective label: the fold discussed in the text (UNI2-h RetNet, fold 1), kept inside its own bar
    r = rows[('UNI2-h', 'RetNet')]
    xr = AGGS.index('RetNet') + off['UNI2-h'] + fold_dx[1]
    assert int(np.argmin(r['fold_qwk'])) == 1
    ax.annotate('fold 1', (xr, r['fold_qwk'][1]), xytext=(-1, -8), textcoords='offset points', ha='center', va='top',
                fontsize=6.0, color=INK2)
    ax.set_xticks(range(len(AGGS)))
    ax.set_xticklabels(AGGS)
    ax.tick_params(axis='x', length=0, pad=4)
    ax.set_xlim(-0.6, len(AGGS) - 0.4)
    ax.set_ylim(y_lo, y_hi)
    ax.set_yticks(np.arange(0.90, 0.981, 0.01))
    ax.set_ylabel('QWK on PANDA (five-fold CV, best-HP, seed 42)')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    handles = [Patch(facecolor=tint(ENC_COL[e], 0.22), edgecolor=ENC_COL[e], lw=0.8, label=f'{ENC_LAB[e]}: mean of five folds')
               for e in ('UNI', 'UNI2-h')]
    handles += [Line2D([0], [0], color=INK, lw=0.7, label='Nadeau–Bengio corrected 95% CI'),
                Line2D([0], [0], marker='o', ls='none', ms=3.6, mfc=SURF, mec=INK2, mew=0.8, label='fold values, folds 0–4 left to right')]
    ax.legend(handles=handles, frameon=False, loc='upper left', ncol=2, fontsize=6.6, handlelength=1.6, columnspacing=1.4,
              bbox_to_anchor=(0.0, 1.02))
    fig.tight_layout()
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG)
    print(f'wrote {OUT_PDF.name} and {OUT_PNG.name}: 12 bars, NB 95% CIs and 60 fold values verified against '
          f'supp_s1_s3_tables.json and tables_seed42_results.json')


if __name__ == '__main__':
    sys.exit(main())
