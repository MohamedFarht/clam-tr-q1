"""Compact re-layout of the top-attention patch figure (fig:top-patches), session 8, 2026-11-03.

The submitted figure stacks three 3 x 3 grids (figures/fig5_top_patches_g{1,3,5}.pdf, 686 x 709 pt each) at 0.9 column
width; that float is about 473 pt taller than the text block and ran off the page. This script re-lays out the SAME 27
patches (the raster images embedded in those three PDFs) and the SAME labels (rank, attention weight, true/predicted grade)
as one 3 x 9 panel at text width with legible labels. Nothing is recomputed: every patch is copied pixel for pixel from the
submitted PDFs, the ranks and weights are parsed from their text, and the rank-1 weights must equal the caption values
(0.9987, 0.9998, 0.9969). Internal names in the old titles (SpatialMultRetNet_bestHP, slide ids) are not printed.
Output: fig_top_patches_compact.pdf (vector labels, embedded patches) + .png preview.
Usage: python -P make_fig_top_patches_compact.py
"""
import re
import sys
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "figures"
OUT_PDF, OUT_PNG = HERE / "fig_top_patches_compact.pdf", HERE / "fig_top_patches_compact.png"
GRADES = [("g1", 1, "0.9987"), ("g3", 3, "0.9998"), ("g5", 5, "0.9969")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6, "pdf.fonttype": 42, "ps.fonttype": 42})


def load_grid(tag):
    doc = fitz.open(SRC / f"fig5_top_patches_{tag}.pdf")
    pg = doc[0]
    spans = [(s["bbox"], s["text"]) for b in pg.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"]]
    title = [t for _, t in spans if t.startswith("Top-9")]
    assert len(title) == 1, title
    m = re.search(r"True G(\d), Pred G(\d)", title[0])
    assert m, title[0]
    labels = []
    for bb, t in spans:
        mm = re.fullmatch(r"Rank (\d): attn=([0-9.]+)", t.strip())
        if mm:
            labels.append((int(mm.group(1)), mm.group(2), fitz.Rect(bb)))
    assert sorted(r for r, _, _ in labels) == list(range(1, 10)), labels
    infos = pg.get_image_info(xrefs=True)
    assert len(infos) == 9, len(infos)
    patches = {}
    for rank, attn, lb in labels:
        # the image directly below its label: nearest image whose top edge is below the label and horizontally overlaps
        cands = [i for i in infos if fitz.Rect(i["bbox"]).y0 >= lb.y0 - 1
                 and min(fitz.Rect(i["bbox"]).x1, lb.x1) - max(fitz.Rect(i["bbox"]).x0, lb.x0) > 0]
        img = min(cands, key=lambda i: fitz.Rect(i["bbox"]).y0 - lb.y1)
        pix = fitz.Pixmap(doc, img["xref"])
        if pix.n - pix.alpha >= 4:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        patches[rank] = (arr[..., :3].copy(), attn)
    assert len({id(v[0]) for v in patches.values()}) == 9
    return int(m.group(1)), int(m.group(2)), patches


def main():
    rows = []
    for tag, grade, rank1 in GRADES:
        true_g, pred_g, patches = load_grid(tag)
        assert (true_g, pred_g) == (grade, grade), (tag, true_g, pred_g)
        assert patches[1][1] == rank1, (tag, patches[1][1], rank1)
        rows.append((grade, patches))
    W = 345.7 / 72.0                                     # text width of the manuscript (svjour3 smallcondensed), inches
    fig, axes = plt.subplots(3, 10, figsize=(W, W * 0.405), gridspec_kw={"width_ratios": [1.45] + [1] * 9})
    for r, (grade, patches) in enumerate(rows):
        lab = axes[r, 0]
        lab.axis("off")
        lab.text(0.5, 0.5, f"ISUP {grade}\n(predicted {grade})", ha="center", va="center", fontsize=6.0)
        for k in range(1, 10):
            ax = axes[r, k]
            img, attn = patches[k]
            ax.imshow(img, interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(1.2 if k == 1 else 0.3)
                s.set_color("#0b0b0b" if k == 1 else "#9a9893")
            ax.set_title(f"{k}: {attn}", fontsize=5.6, pad=1.5, color="#0b0b0b" if k == 1 else "#52514e")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.01, wspace=0.06, hspace=0.32)
    fig.savefig(OUT_PDF, dpi=300)
    fig.savefig(OUT_PNG, dpi=200)
    print(f"wrote {OUT_PDF.name} + {OUT_PNG.name}; 27 patches copied from the submitted PDFs; rank-1 weights "
          + ", ".join(f"ISUP {g}: {p[1][1]}" for g, p in rows))


if __name__ == "__main__":
    sys.exit(main())
