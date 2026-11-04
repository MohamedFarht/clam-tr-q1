"""TCGA-PRAD forest plot (fig:forestplot-dspa) of the NCA R1 revision, redrawn 2026-11-03 to follow the red \\pending in its
caption (sections/3_results.tex): the reported rows of Hao et al. with n = 469, drawn as mean +/- SD over five fold models
(not as 95% CIs); no shaded band, no legend entry for it, no plot title; all configurations and reproduced baselines of
Table tab:external-all. The submitted figure (figures/fig2_forestplot_vs_dspa.pdf, generator scripts/
q1_fig2_forest_vs_dspa.py) recomputed QWK from predictions and turned the reported SDs into "95% CIs" (mean +/- 1.96 SD);
this script recomputes nothing.

Panels = the three test compositions of the table: a cancer slides only (n = 426), b cancer + 20 randomly drawn benign
slides (n = 446), c cancer + all 118 benign slides (n = 544). Rows in the order of the table, in four groups:
  UNI v1, 9,128 PANDA slides     : analysis/r1_01_results.json configs[<agg>].R2 (seed-42 checkpoints of the submitted
                                   protocol) and analysis/r1_03b_results.json tcga_models[UNI|42|CLAM_<x>|uni_v1].R2.ensemble
                                   (reproduced CLAM, nested model selection, seed 42)
  UNI2-h, 9,128 PANDA slides     : analysis/r1_05_results.json configs[v20_submitted|42|<agg>|reproduced_clam_pipeline].R2
                                   (ABMIL: configs[nested|42|ABMIL|reproduced_clam_pipeline]) and r1_03b
                                   tcga_models[UNI2-h|42|CLAM_<x>|reproduced].R2.ensemble (primary UNI2-h feature source)
      filled circle = five-fold ensemble QWK (panel b: mean over the 20 benign draws); bar = percentile slide-bootstrap
      95% CI (B = 2000; in panel b every bootstrap replicate also redraws the 20 benign slides)
  UNI v1, Karolinska slides only : analysis/r1_03_results.json models_detail[<agg>].eisup (nested, seed 42, 5,121 slides)
      hollow diamond = mean of the five fold models, bar = +/- SD (ddof 1); small dot = five-fold ensemble (no interval)
  Reported by Hao et al. (R095)  : the only hand-typed numbers; panel b only (449 cancer + 20 benign slides, the
                                   composition closest to theirs); grey filled diamond, bar = +/- SD over five fold models
Not drawn (as stated in the caption): the sensitivity rows with the provider's pre-computed UNI2-h features (cancer slides
only) and the three-seed values in the footnotes of the table (Fig. rank-vs-rank draws the three-seed cancer-only values).

Assertions, all before anything is drawn: (1) the analysis gates of the four JSON files passed; (2) every plotted value,
formatted to the printed precision, equals the cell printed in tab:external-all (table parsed from sections/3_results.tex:
point, SD and both CI bounds of every ensemble cell; mean, SD and ensemble value of every Karolinska-only cell); (3) every
hand-typed reported value occurs verbatim in its row of the table's reported block, whose header says n = 469, and the four
reported values that analysis/r1_03_results.json also stores (hao_reported) agree; (4) the column headers say n = 426 / 446 /
544 and every JSON composition has these n.
Output: fig_forestplot_dspa.pdf (vector, pdf.fonttype 42) + fig_forestplot_dspa.png (preview).
Usage: python -P make_fig_forestplot_dspa.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

HERE = Path(__file__).resolve().parent
MAN = HERE.parent
ANA = HERE.parents[1] / 'analysis'
TEX = MAN / 'sections' / '3_results.tex'
OUT_PDF = HERE / 'fig_forestplot_dspa.pdf'
OUT_PNG = HERE / 'fig_forestplot_dspa.png'

INK, INK2, GRID, GUIDE = '#0b0b0b', '#52514e', '#d9d8d2', '#efeee9'
ENC_COL = {'UNI': '#2a78d6', 'UNI2-h': '#e34948'}
REP_COL = '#6f6e69'
AGGS = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
COMPS = ['cancer_only', 'matched20', 'full']
N_COMP = {'cancer_only': 426, 'matched20': 446, 'full': 544}
# Table 2 of Hao et al. (R095), TCGA-PRAD column: the ONLY hand-typed numbers in this script. Each must occur verbatim in
# its row of tab:external-all (asserted below).
HAO = [('AB-MIL', '0.677', '0.021'), ('CLAM-SB', '0.689', '0.022'), ('CLAM-MB', '0.727', '0.020'),
       ('FR-MIL', '0.639', '0.042'), ('RRT-MIL', '0.390', '0.034'), ('WIKG-MIL', '0.715', '0.024'),
       ('AMD-MIL', '0.714', '0.030'), ('DGR-MIL', '0.693', '0.012'), ('DSPA-U-MIL', '0.794', '0.042')]
HAO_KEY_R103 = {'AB-MIL': 'ABMIL_bestHP', 'CLAM-SB': 'CLAM_SB', 'CLAM-MB': 'CLAM_MB', 'DSPA-U-MIL': 'DSPA-U-MIL'}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'xtick.major.width': 0.5, 'xtick.major.size': 2.5,
                     'axes.labelcolor': INK, 'text.color': INK})


# ------------------------------------------------------------------ the printed table
def parse_table():
    """Return {(block, features, aggregator): {'main': [...], 'sub': [...]}} for tab:external-all, plus the header rows."""
    if not TEX.exists():                       # public code repository: the manuscript source is not included
        return None, None
    src = TEX.read_bytes().decode('utf-8').replace('\r\n', '\n')
    # Since session 8 (2026-11-03) the table is printed as two floats with the same number (part 2 "(continued)");
    # join them again in memory so that the rows parse as one table (the rows themselves are unchanged).
    cont = re.compile(r'\\bottomrule\n\\end\{tabular\}\n\\end\{table\}\n\n\\begin\{table\}\[!tbp\]\n\\centering\n'
                      r'\\addtocounter\{table\}\{-1\}\n\\caption\{\(continued\)[^\n]*\}\n'
                      r'\\begin\{tabular\}\{@\{\}llccc@\{\}\}\n\\toprule\n[^\n]*\n[^\n]*\n\\midrule\n')
    src, n_join = cont.subn(r'\\midrule\n', src, count=1)
    assert n_join in (0, 1)
    assert src.count(r'\label{tab:external-all}') == 1
    i_lab = src.index(r'\label{tab:external-all}')
    table = src[src.rindex(r'\begin{table}', 0, i_lab):src.index(r'\end{table}', i_lab)]
    assert r'\input' not in table, 'rows of tab:external-all are expected inline'
    head, rest = table.split(r'\begin{tabular}{@{}llccc@{}}', 1)
    body = rest.split(r'\end{tabular}', 1)[0]
    body = '\n'.join(ln for ln in body.split('\n') if not ln.lstrip().startswith('%'))
    parsed, headers = {}, []
    block = feat = key = None
    for raw in body.split(r'\\'):
        r = re.sub(r'^\s*(\\(toprule|midrule|bottomrule)\s*)+', '', raw).strip()
        if not r:
            continue
        if r.startswith(r'\multicolumn{5}'):
            if 'This study, trained on 9,128 PANDA slides' in r:
                block = 'all'
            elif 'This study, protocol of Hao et al.: trained on PANDA Karolinska slides only' in r:
                block = 'karolinska'
            elif r'Reported in \citet{R095}, not reproduced ($n = 469$)' in r:
                block = 'reported'
            else:
                raise AssertionError(f'unknown block header: {r}')
            feat = key = None
            continue
        cells = [c.strip() for c in r.split('&')]
        if block is None:
            headers.append(cells)
            continue
        if cells[0]:
            feat = {'UNI~v1': 'UNI', 'UNI2-h$^{c}$': 'UNI2-h|primary', 'UNI2-h$^{d}$': 'UNI2-h|archive',
                    'UNI': 'UNI'}[cells[0]]
        if cells[1]:
            key = (block, feat, re.sub(r'\$\^\{[a-e]\}\$', '', cells[1]).strip())
            assert key not in parsed, key
            parsed[key] = {'main': cells[2:], 'sub': None}
        else:
            assert parsed[key]['sub'] is None, key
            parsed[key]['sub'] = cells[2:]
    assert headers == [['Features', 'Aggregator', 'Cancer only', '$+20$ benign', '$+118$ benign'],
                       ['', '', '($n = 426$)', '($n = 446$)', '($n = 544$)']], headers
    return parsed, table


def f4(v):
    return f'{v:.4f}'


def ci_cell(ci):
    return '{\\scriptsize $[' + f'{ci[0]:.3f}' + ',\\,' + f'{ci[1]:.3f}' + ']$}'


# ------------------------------------------------------------------ data (read, then asserted against the table)
def load():
    r101 = json.loads((ANA / 'r1_01_results.json').read_text(encoding='utf-8'))
    r105 = json.loads((ANA / 'r1_05_results.json').read_text(encoding='utf-8'))
    r103 = json.loads((ANA / 'r1_03_results.json').read_text(encoding='utf-8'))
    r103b = json.loads((ANA / 'r1_03b_results.json').read_text(encoding='utf-8'))
    # (1) analysis gates
    assert r101['gates'] and all(g['status'] == 'PASS' for g in r101['gates'])
    assert r105['gates_failed'] == [] and all(r105['stage_done'].values())
    assert r103['gates']['all_passed'] is True
    assert r103b['gates_failed'] == 0 and all(r103b['stage_done'].values())
    assert r101['n_cancer'] == 426 and r101['n_benign'] == 118 and r103['run']['n_train_cohort'] == 5121

    groups = []          # (title, colour, kind, [(label, table_key, values)])
    rows = []
    for agg in AGGS:
        rows.append((agg, ('all', 'UNI', agg), r101['configs'][agg]['R2']))
    for x in ('SB', 'MB'):
        rows.append((f'CLAM-{x} (nested)', ('all', 'UNI', f'CLAM-{x}'),
                     r103b['tcga_models'][f'UNI|42|CLAM_{x}|uni_v1']['R2']['ensemble']))
    groups.append(('UNI v1, trained on 9,128 PANDA slides', ENC_COL['UNI'], 'ens', rows))
    rows = []
    for agg in AGGS:
        k = f'nested|42|{agg}|reproduced_clam_pipeline' if agg == 'ABMIL' else f'v20_submitted|42|{agg}|reproduced_clam_pipeline'
        c = r105['configs'][k]
        assert (c['aggregator'], c['seed'], c['feature_source']) == (agg, 42, 'reproduced_clam_pipeline'), k
        rows.append((agg + (' (nested)' if agg == 'ABMIL' else ''), ('all', 'UNI2-h|primary', agg), c['R2']))
    for x in ('SB', 'MB'):
        rows.append((f'CLAM-{x} (nested)', ('all', 'UNI2-h|primary', f'CLAM-{x}'),
                     r103b['tcga_models'][f'UNI2-h|42|CLAM_{x}|reproduced']['R2']['ensemble']))
    groups.append(('UNI2-h, trained on 9,128 PANDA slides', ENC_COL['UNI2-h'], 'ens', rows))
    rows = []
    for agg in ('ABMIL', 'RetNet', 'CLAM-SB', 'CLAM-MB'):
        rows.append((agg, ('karolinska', 'UNI', agg), r103['models_detail'][agg]['eisup']))
    groups.append(('UNI v1, Karolinska slides only: our replication of the protocol of Hao et al.', ENC_COL['UNI'], 'fold',
                   rows))
    groups.append(('Reported by Hao et al., not reproduced (n = 469; panel b only)', REP_COL, 'rep',
                   [(name, ('reported', 'UNI', name), (float(m), float(s))) for name, m, s in HAO]))
    return groups, r103['hao_reported']


def check(groups, hao_r103, parsed, table):
    """(2)-(4): every plotted value against the printed table; returns the number of cell strings compared."""
    n = 0
    for _, _, kind, rows in groups:
        for label, key, v in rows:
            assert key in parsed, key
            cell = parsed[key]
            if kind == 'ens':
                for comp in COMPS:
                    assert v[comp]['n'] == N_COMP[comp], (key, comp)
                want_main = [f4(v['cancer_only']['qwk']),
                             f"${f4(v['matched20']['mean'])} \\pm {f4(v['matched20']['sd1'])}$",
                             f4(v['full']['qwk'])]
                want_sub = [ci_cell(v[c]['slide_ci']) for c in COMPS]
                assert cell['main'] == want_main, (key, cell['main'], want_main)
                assert cell['sub'] == want_sub, (key, cell['sub'], want_sub)
                n += 6
            elif kind == 'fold':
                fm, en = v['fold_models'], v['ensemble']
                assert all(len(fm[c]['values']) == 5 for c in ('tcga_cancer', 'tcga_matched20', 'tcga_full'))
                want_main = [f"${f4(fm[c]['mean'])} \\pm {f4(fm[c]['sd1'])}$"
                             for c in ('tcga_cancer', 'tcga_matched20', 'tcga_full')]
                want_sub = ['{\\scriptsize ens.\\ ' + f4(e) + '}'
                            for e in (en['cancer_only']['qwk'], en['matched20']['mean'], en['full']['qwk'])]
                assert cell['main'] == want_main, (key, cell['main'], want_main)
                assert cell['sub'] == want_sub, (key, cell['sub'], want_sub)
                n += 6
            else:   # reported: hand-typed strings must occur verbatim in their table row
                name = key[2]
                m, s = next((m, s) for nm, m, s in HAO if nm == name)
                verb = f'${m} \\pm {s}$'
                assert cell['main'] == ['\\multicolumn{3}{c}{' + verb + '}'] and cell['sub'] is None, (key, cell)
                assert table.count(verb) >= 1
                if name in HAO_KEY_R103:
                    t = hao_r103[HAO_KEY_R103[name]]['tcga']
                    assert (f'{t[0]:.3f}', f'{t[1]:.3f}') == (m, s), (name, t)
                n += 1
    plotted = {k for _, _, _, rows in groups for _, k, _ in rows}
    not_drawn = sorted(set(parsed) - plotted)
    assert all(k[1] == 'UNI2-h|archive' for k in not_drawn) and len(not_drawn) == 8, not_drawn
    assert len(plotted) == 29 and len(parsed) == 37
    return n


# ------------------------------------------------------------------ figure
def main():
    parsed, table = parse_table()
    groups, hao_r103 = load()
    if parsed is None:
        n_cells = 0
        print('note: manuscript source not found; the cross-check against the printed tab:external-all is skipped')
    else:
        n_cells = check(groups, hao_r103, parsed, table)

    # vertical layout (row units, top = 0); a header line above each group
    lines, y = [], 0.0
    for gi, (title, col, kind, rows) in enumerate(groups):
        if gi:
            y += 0.35
        lines.append(('head', y, title, col, kind, None))
        y += 1.0
        for label, key, v in rows:
            lines.append(('row', y, label, col, kind, v))
            y += 1.0
    y_last = y - 1.0
    W, LAB, PAD_R, GAP, PITCH, TOP, BOT = 4.80, 1.02, 0.05, 0.12, 0.120, 0.30, 0.72
    PW = (W - LAB - PAD_R - 2 * GAP) / 3
    span = y_last + 1.2
    H = TOP + span * PITCH + BOT
    fig = plt.figure(figsize=(W, H))
    axes = [fig.add_axes(((LAB + i * (PW + GAP)) / W, BOT / H, PW / W, span * PITCH / H)) for i in range(3)]
    titles = [('a', 'Cancer only', 'n = 426'), ('b', '+ 20 benign', 'n = 446'), ('c', '+ 118 benign', 'n = 544')]
    for i, ax in enumerate(axes):
        ax.set_ylim(y_last + 0.6, -0.6)
        ax.set_xlim(0.1, 0.86)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xticklabels(['0.2', '0.4', '0.6', '0.8'])
        ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis='y', length=0, pad=3)
        if i:
            ax.set_yticks([])
        letter, comp, nn = titles[i]
        ax.text(0.0, 1.0, letter, transform=ax.transAxes, ha='left', va='bottom', fontsize=7.5, fontweight='bold')
        ax.text(0.55, 1.0, f'{comp}\n({nn})', transform=ax.transAxes, ha='center', va='bottom', fontsize=7,
                linespacing=1.15)
    rows_y = [ln[1] for ln in lines if ln[0] == 'row']
    axes[0].set_yticks(rows_y)
    axes[0].set_yticklabels([ln[2] for ln in lines if ln[0] == 'row'])
    for ln in lines:
        kind, yy, label, col, gkind, v = ln
        if kind == 'head':
            fig.text(0.03 / W, yy, label, transform=blended_transform_factory(fig.transFigure, axes[0].transData),
                     ha='left', va='center', fontsize=7, fontweight='bold', color=col, zorder=5,
                     bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
            continue
        for i, ax in enumerate(axes):
            if gkind == 'rep' and i != 1:
                continue
            ax.axhline(yy, color=GUIDE, lw=0.45, zorder=0.5)
            if gkind == 'ens':
                comp = COMPS[i]
                pt = v[comp]['mean'] if comp == 'matched20' else v[comp]['qwk']
                lo, hi = v[comp]['slide_ci']
                ax.plot([lo, hi], [yy, yy], color=col, lw=1.0, solid_capstyle='butt', zorder=2)
                ax.plot([pt], [yy], marker='o', ms=3.6, mfc=col, mec='white', mew=0.4, ls='none', zorder=3)
            elif gkind == 'fold':
                fm = v['fold_models'][('tcga_cancer', 'tcga_matched20', 'tcga_full')[i]]
                en = v['ensemble']
                ens = (en['cancer_only']['qwk'], en['matched20']['mean'], en['full']['qwk'])[i]
                m, s = fm['mean'], fm['sd1']
                ax.plot([m - s, m + s], [yy, yy], color=col, lw=1.0, solid_capstyle='butt', zorder=2)
                ax.plot([m], [yy], marker='D', ms=3.4, mfc='white', mec=col, mew=0.9, ls='none', zorder=3)
                ax.plot([ens], [yy], marker='o', ms=2.2, mfc=col, mec=col, mew=0, ls='none', zorder=4)
            else:
                m, s = v
                ax.plot([m - s, m + s], [yy, yy], color=col, lw=1.1, solid_capstyle='butt', zorder=2)
                ax.plot([m], [yy], marker='D', ms=2.9, mfc=col, mec=col, mew=0, ls='none', zorder=3)
    x_mid = (LAB + 1.5 * PW + GAP) / W
    fig.text(x_mid, (BOT - 0.25) / H, 'Zero-shot QWK on TCGA-PRAD', ha='center', va='center', fontsize=7)
    handles = [tuple(Line2D([], [], color=ENC_COL[e], lw=1.0, marker='o', ms=3.6, mfc=ENC_COL[e], mec='white', mew=0.4)
                     for e in ('UNI', 'UNI2-h')),
               Line2D([], [], color=ENC_COL['UNI'], lw=1.0, marker='D', ms=3.4, mfc='white', mec=ENC_COL['UNI'], mew=0.9),
               Line2D([], [], color=ENC_COL['UNI'], lw=0, marker='o', ms=2.2, mfc=ENC_COL['UNI'], mec=ENC_COL['UNI']),
               Line2D([], [], color=REP_COL, lw=1.1, marker='D', ms=2.9, mfc=REP_COL, mec=REP_COL, mew=0)]
    handles = [handles[0], handles[2], handles[1], handles[3]]
    labels = ['ensemble, slide-bootstrap 95% CI', 'ensemble (Karolinska-only rows)',
              'mean ± SD over five fold models (ours)', 'reported mean ± SD (Hao et al.)']
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=7,
               handlelength=2.6, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.15,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)})
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f'wrote {OUT_PDF.name} ({W:.2f} x {H:.2f} in) and {OUT_PNG.name}; {len(rows_y)} rows; '
          f'{n_cells} table cells matched to the printed precision; 8 provider-archive rows not drawn')


if __name__ == '__main__':
    sys.exit(main())
