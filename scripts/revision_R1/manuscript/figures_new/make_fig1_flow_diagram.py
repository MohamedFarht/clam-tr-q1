"""Fig. 1 -- cohort flow diagram (STARD / TRIPOD style), two columns: PANDA development cohort and TCGA-PRAD
external cohort. Every number is read from analysis/r3_5_flow_counts.json (written by analysis/r3_5_flow_counts.py);
the figure code contains no count literals. Output: fig1_cohort_flow.pdf (vector) + fig1_cohort_flow.png (preview).
The script refuses to save if any text extends beyond its box or the figure.

Usage: python -I make_fig1_flow_diagram.py
"""
import json
import site
import sys
from pathlib import Path

if site.getusersitepackages() not in sys.path:  # 'six' (dateutil -> pyplot) is in the user site, disabled by -I
    sys.path.append(site.getusersitepackages())
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / 'analysis' / 'r3_5_flow_counts.json'
OUT_PDF = HERE / 'fig1_cohort_flow.pdf'
OUT_PNG = HERE / 'fig1_cohort_flow.png'

INK = '#0b0b0b'
MUTED = '#52514e'
RULE = '#c3c2b7'
FILL_PANDA = '#eaf2fb'
FILL_TCGA = '#fbeee7'
FILL_SIDE = '#ffffff'
EDGE = '#52514e'
FS = 6.8

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'pdf.fonttype': 42, 'ps.fonttype': 42})


def n(x):
    return f'{int(x):,}'


def seq(xs):
    return ' / '.join(n(v) for v in xs)


class Diagram:
    def __init__(self, ax):
        self.ax = ax
        self.boxes = []

    def box(self, x, y, w, h, title, body, fill, dashed=False):
        ax = self.ax
        patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=1.0',
                               linewidth=0.8, edgecolor=EDGE, facecolor=fill,
                               linestyle=(0, (3, 2)) if dashed else 'solid', zorder=2)
        ax.add_patch(patch)
        texts = [ax.text(x, y + h / 2 - 1.2, title, ha='center', va='top', fontsize=FS, fontweight='bold',
                         color=INK, zorder=3)]
        if body:
            texts.append(ax.text(x, y + h / 2 - 1.2 - 2.9, body, ha='center', va='top', fontsize=FS - 0.4,
                                 color=INK, linespacing=1.3, zorder=3))
        self.boxes.append((patch, texts))
        return dict(x=x, y=y, w=w, h=h, top=y + h / 2, bottom=y - h / 2, left=x - w / 2, right=x + w / 2)

    def arrow(self, x0, y0, x1, y1, color=INK, head=True, dashed=False):
        self.ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>' if head else '-', mutation_scale=7,
                                          linewidth=0.8, color=color, linestyle=(0, (3, 2)) if dashed else 'solid',
                                          zorder=1, shrinkA=0, shrinkB=0))

    def check_overflow(self, fig):
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        bad = []
        for patch, texts in self.boxes:
            pb = patch.get_window_extent(rend)
            for t in texts:
                tb = t.get_window_extent(rend)
                if tb.x0 < pb.x0 + 2 or tb.x1 > pb.x1 - 2 or tb.y0 < pb.y0 + 2 or tb.y1 > pb.y1 - 1:
                    bad.append(('box', t.get_text()[:50]))
        fb = fig.bbox
        for t in self.ax.texts:
            tb = t.get_window_extent(rend)
            if tb.x0 < fb.x0 + 1 or tb.x1 > fb.x1 - 1 or tb.y0 < fb.y0 + 1 or tb.y1 > fb.y1 - 1:
                bad.append(('figure', t.get_text()[:50]))
        return bad


def main():
    J = json.loads(SRC.read_text(encoding='utf-8'))
    f = J['flow']
    p = J['panda']
    t = J['tcga']
    isup_c = [f['cohort_isup'][str(k)] for k in range(6)]
    isup_t = [f['tcga_dx_isup'][str(k)] for k in range(1, 6)]
    rate = p['denoising']['removal_rate_per_provider']
    thr_r = '/'.join(f'{v:.1f}' for v in f['denoise_thr_rad'])
    thr_k = '/'.join(f'{v:.1f}' for v in f['denoise_thr_ka'])

    fig = plt.figure(figsize=(7.2, 5.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    D = Diagram(ax)

    ax.text(25.5, 97.3, 'PANDA: development (training and five-fold cross-validation)', ha='center', va='center',
            fontsize=FS + 0.6, fontweight='bold', color=INK)
    ax.text(76.0, 97.3, 'TCGA-PRAD: zero-shot external evaluation', ha='center', va='center', fontsize=FS + 0.6,
            fontweight='bold', color=INK)
    ax.plot([51.6, 51.6], [24, 99], color=RULE, linewidth=0.6, zorder=0)

    # ---------------- PANDA ----------------
    XP, WP, XS, WS = 15.5, 29.0, 40.5, 20.0
    b1 = D.box(XP, 87.5, WP, 11.0, 'PANDA public training set',
               f"{n(f['panda_release'])} WSIs\nKarolinska {n(f['panda_release_karolinska'])}, Radboud {n(f['panda_release_radboud'])}\n"
               'FFPE core-needle biopsies', FILL_PANDA)
    s1 = D.box(XS, 74.5, WS, 11.0, 'Image-hash duplicates',
               f"{n(f['dup_ids'])} WSIs in {n(f['dup_groups'])} groups\nkept, each group in one fold\n"
               f"({n(f['dup_groups_coassigned'])} of {n(f['dup_groups'])} groups)", FILL_SIDE, dashed=True)
    s2 = D.box(XS, 57.5, WS, 18.0, 'Removed: label denoising',
               f"{n(f['denoise_removed'])} WSIs\nRadboud {n(f['denoise_removed_radboud'])} ({100 * rate['radboud']:.1f}%)\n"
               f"Karolinska {n(f['denoise_removed_karolinska'])} ({100 * rate['karolinska']:.1f}%)\n"
               '|label − out-of-fold pred.|\n> threshold by ISUP 0–5\n'
               f"R {thr_r}\nK {thr_k}", FILL_SIDE)
    b2 = D.box(XP, 40.5, WP, 14.0, 'Development cohort',
               f"{n(f['cohort'])} WSIs\nKarolinska {n(f['cohort_karolinska'])}, Radboud {n(f['cohort_radboud'])}\n"
               f"ISUP 0–5:\n{seq(isup_c)}", FILL_PANDA)
    b3 = D.box(XP, 25.5, WP, 11.5, 'Five slide-level folds',
               'stratified on Gleason score × provider\n'
               f"{seq(f['fold_sizes'])} WSIs\n"
               f"Radboud {min(f['fold_pct_radboud']):.0f}–{max(f['fold_pct_radboud']):.0f}% per fold", FILL_PANDA)
    b4 = D.box(XP, 10.5, WP, 10.0, f"{f['n_configurations']} encoder-aggregator configurations",
               f"{f['n_encoders']} encoders × {f['n_aggregators']} aggregators\none model per fold (five-fold ensemble)",
               FILL_PANDA)
    D.arrow(XP, b1['bottom'], XP, b2['top'])
    D.arrow(XP, s1['y'], s1['left'], s1['y'], color=MUTED, head=False, dashed=True)
    D.arrow(XP, s2['y'] + 4.0, s2['left'], s2['y'] + 4.0)
    D.arrow(XP, b2['bottom'], XP, b3['top'])
    D.arrow(XP, b3['bottom'], XP, b4['top'])

    # ---------------- TCGA-PRAD ----------------
    XD, WD, XB, WB = 64.5, 24.0, 88.0, 21.0
    c1 = D.box(XD, 87.5, WD, 11.0, 'GDC Diagnostic Slides',
               f"{n(f['tcga_manifest'])} WSIs, {n(f['tcga_manifest_patients'])} patients\n"
               'FFPE radical prostatectomy', FILL_TCGA)
    cx = D.box(XB, 72.5, WB, 13.5, 'Excluded (label-based)',
               f"{n(f['tcga_excluded'])} WSIs ({n(t['dx_exclusions']['n_excluded_patients'])} patients)\n"
               f"no Gleason pattern in\nGDC clinical export: {n(f['tcga_excluded_no_gleason'])}\n"
               f"Gleason 2+4: {n(f['tcga_excluded_nonstandard'])}", FILL_SIDE)
    c2 = D.box(XD, 54.0, WD, 14.0, 'Cancer cohort (DX)',
               f"{n(f['tcga_dx'])} WSIs, {n(f['tcga_dx_patients'])} patients\n{n(f['tcga_dx_sites'])} sites "
               f"({n(f['tcga_dx_sites_ge8'])} with ≥ 8 WSIs)\nISUP 1–5:\n{seq(isup_t)}", FILL_TCGA)
    c3 = D.box(XB, 50.5, WB, 17.0, 'Benign cohort (TS)',
               'GDC Tissue Slides,\nSolid Tissue Normal\n'
               f"{n(f['tcga_ts'])} WSIs, {n(f['tcga_ts_patients'])} patients\n{n(f['tcga_ts_sites'])} sites; frozen sections\n"
               f"labelled ISUP 0; {n(f['tcga_ts_patients_in_dx'])} patients\nalso in the DX cohort", FILL_TCGA)
    c4 = D.box(76.0, 10.5, 45.0, 10.0, 'External evaluation (no TCGA data used for training)',
               'five-fold ensembles applied unchanged;\ncancer-only and benign-containing compositions', FILL_TCGA)
    D.arrow(XD, c1['bottom'], XD, c2['top'])
    D.arrow(XD, cx['y'] + 1.5, cx['left'], cx['y'] + 1.5)
    D.arrow(XD, c2['bottom'], XD, c4['top'])
    D.arrow(XB, c3['bottom'], XB, c4['top'])
    D.arrow(b4['right'], b4['y'], c4['left'], c4['y'])
    ax.text((b4['right'] + c4['left']) / 2, b4['y'] + 0.8, 'trained\nmodels', ha='center', va='bottom',
            fontsize=FS - 0.6, color=MUTED, style='italic', linespacing=1.1)

    bad = D.check_overflow(fig)
    if bad:
        for b in bad:
            print('OVERFLOW', b)
        raise SystemExit(f'{len(bad)} text items overflow; layout not saved')
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=220)
    print(f'saved {OUT_PDF.name} and {OUT_PNG.name}; {len(D.boxes)} boxes checked, no overflow')


if __name__ == '__main__':
    main()
