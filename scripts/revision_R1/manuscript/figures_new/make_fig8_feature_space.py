"""Fig. 8 -- feature-space separation of the four material groups (UNI v1 slide-mean embeddings).
(a) PCA (fitted on all slides of the four groups), (b) t-SNE on PCA-50. Coordinates, group labels and explained
variance are read from analysis/r2_6b_embedding_2d.npz and group sizes from analysis/r2_6b_results.json, both written
by analysis/r2_6b_feature_space_shift.py (analyze stage); this script only draws.
Palette (#1baf7a, #2a78d6, #e34948, #eda100) validated with the dataviz validator (--pairs all, light: all checks
pass, CVD in the warn band), so every group also has its own marker shape and a direct label.
Output: fig8_feature_space_shift.pdf (vector) + .png preview.   Usage: python -I make_fig8_feature_space.py
"""
import json
import site
import sys
from pathlib import Path

if site.getusersitepackages() not in sys.path:  # 'six' (dateutil -> pyplot) is in the user site, disabled by -I
    sys.path.append(site.getusersitepackages())
import matplotlib

matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ANA = HERE.parents[1] / 'analysis'
EMB = ANA / 'r2_6b_embedding_2d.npz'
RES = ANA / 'r2_6b_results.json'
OUT_PDF = HERE / 'fig8_feature_space_shift.pdf'
OUT_PNG = HERE / 'fig8_feature_space_shift.png'

INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d2'
STYLE = {  # group: (label, colour, marker)
    'A': ('PANDA benign (ISUP 0), FFPE biopsy', '#1baf7a', 'o'),
    'B': ('PANDA cancer (ISUP 1–5), FFPE biopsy', '#2a78d6', 's'),
    'C': ('TCGA-PRAD cancer (DX), FFPE resection', '#e34948', '^'),
    'D': ('TCGA-PRAD benign (TS), frozen section', '#eda100', 'D'),
}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5})


def main():
    z = np.load(EMB, allow_pickle=False)
    res = json.loads(RES.read_text(encoding='utf-8'))
    grp = z['group'].astype(str)
    n_have = res['meta']['n_in_cache']
    ev = z['pca_explained']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.165, top=0.83, wspace=0.16)
    panels = [(axes[0], z['xy_pca'], '(a) PCA of slide-mean embeddings',
               f'PC1 ({100 * ev[0]:.1f}% of variance)', f'PC2 ({100 * ev[1]:.1f}% of variance)'),
              (axes[1], z['xy_tsne'], '(b) t-SNE (on PCA-50)', 't-SNE 1', 't-SNE 2')]
    handles = {}
    rng = np.random.default_rng(0)
    chunks = {g: np.array_split(rng.permutation(np.nonzero(grp == g)[0]), 12) for g in 'AB'}
    for ax, xy, title, xl, yl in panels:
        # A and B overlap heavily: draw them in interleaved random chunks so neither group hides the other
        for k in range(12):
            for g in 'BA':
                lab, col, mk = STYLE[g]
                idx = chunks[g][k]
                handles[g] = ax.scatter(xy[idx, 0], xy[idx, 1], s=7, marker=mk, c=col, alpha=0.8, linewidths=0.25,
                                        edgecolors='white', zorder=2)
        for g in 'CD':
            m = grp == g
            lab, col, mk = STYLE[g]
            handles[g] = ax.scatter(xy[m, 0], xy[m, 1], s=7 if mk != 'D' else 6, marker=mk, c=col, alpha=0.85,
                                    linewidths=0.25, edgecolors='white', zorder=3)
        span = np.ptp(xy, axis=0)
        diag = np.hypot(*span)
        placed = []
        for g in 'DCBA':  # small groups first so the large ones move if needed
            # label at the group's densest point (groups A and B are bimodal, so a median can fall in empty space),
            # skipping points closer than 12% of the panel diagonal to a label already placed
            pts = xy[grp == g]
            oth = xy[grp != g]
            r = 0.06 * diag
            own = (((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1) < r * r).sum(1)
            other = (((pts[:, None, :] - oth[None, :, :]) ** 2).sum(-1) < r * r).sum(1)
            # density x local purity: favours dense regions where the group dominates, never an isolated outlier
            order = np.argsort(-(own.astype(float) ** 2 / (own + other)), kind='stable')
            pick = next((k for k in order if all(np.hypot(*(pts[k] - q)) > 0.12 * diag for q in placed)), order[0])
            cx, cy = pts[pick]
            placed.append(pts[pick])
            ax.text(cx, cy, g, ha='center', va='center', fontsize=9, fontweight='bold', color=INK, zorder=5,
                    path_effects=[pe.withStroke(linewidth=2.4, foreground='white')])
        ax.set_title(title, fontsize=8, color=INK, loc='left', pad=4)
        ax.set_xlabel(xl, color=INK2)
        ax.set_ylabel(yl, color=INK2, labelpad=2)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(True, color=GRID, linewidth=0.4, zorder=0)
        ax.set_axisbelow(True)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    labels = [f"{g}  {STYLE[g][0]} (n = {n_have.get(g, 0):,})" for g in 'ABCD']
    leg = fig.legend([handles[g] for g in 'ABCD'], labels, loc='upper center', ncol=2, frameon=False,
                     bbox_to_anchor=(0.5, 0.995), markerscale=1.8, handletextpad=0.4, columnspacing=1.6,
                     fontsize=7.3, labelcolor=INK)
    note = fig.text(0.5, 0.018, 'Each point is one slide (mean of all its UNI v1 patch embeddings); letters mark the '
                    'densest, least mixed region of each group.', ha='center', va='bottom', fontsize=6.6, color=INK2)
    # layout checks: every text artist inside the figure, and no overlap between legend, titles, note, axis labels
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    texts = [t for ax in axes for t in ax.texts] + fig.texts + [leg] + [ax.title for ax in axes] + \
            [ax.xaxis.label for ax in axes] + [ax.yaxis.label for ax in axes]
    bad = [t for t in texts if (lambda b: b.x0 < fb.x0 or b.x1 > fb.x1 or b.y0 < fb.y0 or b.y1 > fb.y1)(t.get_window_extent(rend))]
    if bad:
        raise SystemExit(f'{len(bad)} text artists outside the figure; layout not saved')
    key = [leg, note] + [ax.title for ax in axes] + [ax.xaxis.label for ax in axes]
    for i in range(len(key)):
        for j in range(i + 1, len(key)):
            if key[i].get_window_extent(rend).overlaps(key[j].get_window_extent(rend)):
                raise SystemExit(f'text overlap between layout elements {i} and {j}; layout not saved')
    for ax in axes:
        tl = ax.get_xticklabels()
        for lab in tl:
            if lab.get_text() and lab.get_window_extent(rend).overlaps(note.get_window_extent(rend)):
                raise SystemExit('tick labels overlap the note; layout not saved')
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=220)
    print(f'saved {OUT_PDF.name} and {OUT_PNG.name} ({len(grp)} slides: {dict(n_have)})')


if __name__ == '__main__':
    main()
