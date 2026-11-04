"""make_fig6_site_bias_forest.py -- Fig 6 for the NCA revision (reviewer #2 comment 11, reviewer #3 point 3; 2026-10-30).

Draws ONLY from ../../analysis/site_bias_results.json (written by analysis/make_site_bias_table.py); no number is computed
or typed here.  Forest plot of the per-site mean signed error (predicted minus reference ISUP, rule R2, cancer slides) with
percentile bootstrap 95% CIs (B = 2000 slide resamples within site), sites sorted by number of slides (largest on top),
slides / patients annotated on the right. Inference sites (>= 8 slides and >= 8 patients): filled blue squares; sites with
>= 8 slides but < 8 patients: hollow blue squares with dotted intervals; exploratory sites (< 8 slides) and the pooled
small sites: grey hollow circles, dashed intervals, on a hatched band. Vertical lines at 0 (no bias) and at the
all-slides mean signed error; the all-slides estimate is the black diamond at the bottom.
Output: fig6_site_bias_forest.pdf
"""
import json
from pathlib import Path

import site  # noqa: E402
import sys  # noqa: E402

_USER_SITE = site.getusersitepackages()
if _USER_SITE not in sys.path:
    sys.path.append(_USER_SITE)  # python -I drops the user site; matplotlib needs dateutil -> six, installed there on this machine

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = json.loads((HERE.parent.parent / "analysis" / "site_bias_results.json").read_text(encoding="utf-8"))
BLUE, GREY, INK, MUTED, GUIDE = "#2a78d6", "#8d8b86", "#0b0b0b", "#52514e", "#9a9893"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
                     "pdf.fonttype": 42, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def main():
    rows = list(RES["sites"]) + [dict(RES["pooled_small_sites"], site="8 sites, n ≤ 3 (pooled)")]
    ov = RES["overall"]
    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    y = {i: n_rows - i for i in range(n_rows)}           # largest site on top; overall at y = -0.6
    expl_y = [y[i] for i, r in enumerate(rows) if r["exploratory"]]
    if expl_y:
        ax.axhspan(min(expl_y) - 0.5, max(expl_y) + 0.5, facecolor="none", edgecolor="#d9d8d3", hatch="////", lw=0, zorder=0)
    ax.axvline(0, color=GUIDE, lw=0.9, zorder=1)
    ax.axvline(ov["bias"], color=INK, lw=0.9, ls="--", zorder=1)
    ax.annotate(f"all slides {ov['bias']:+.2f}", (ov["bias"], n_rows + 0.9), xytext=(3, 0), textcoords="offset points",
                ha="left", va="center", fontsize=7, color=INK)
    ax.annotate("no bias", (0, n_rows + 0.9), xytext=(-3, 0), textcoords="offset points", ha="right", va="center", fontsize=7, color=MUTED)
    for i, r in enumerate(rows):
        yy = y[i]
        if r["exploratory"]:
            col, mk, mfc, ls = GREY, "o", "white", "--"
        elif r.get("few_patients"):
            col, mk, mfc, ls = BLUE, "s", "white", ":"
        else:
            col, mk, mfc, ls = BLUE, "s", BLUE, "-"
        ax.plot(r["bias_ci"], [yy, yy], color=col, lw=1.4, ls=ls, solid_capstyle="round", zorder=2)
        ax.plot(r["bias"], yy, marker=mk, ms=4 + 4 * (r["n"] / 61) ** 0.5, mfc=mfc, mec=col, mew=1.2, ls="none", zorder=3)
        ax.text(1.02, yy, f"{r['n']} / {r['n_patients']}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7, color=MUTED)
    ax.plot(ov["bias_ci"], [-0.6, -0.6], color=INK, lw=1.6, zorder=2)
    ax.plot(ov["bias"], -0.6, marker="D", ms=6.5, mfc=INK, mec="white", mew=1.0, ls="none", zorder=3)
    ax.text(1.02, -0.6, f"{ov['n']} / {ov['n_patients']}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7, color=INK)
    ax.text(1.02, n_rows + 0.9, "slides / patients", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7, color=MUTED)
    ax.set_yticks([y[i] for i in range(n_rows)] + [-0.6])
    ax.set_yticklabels([r["site"] for r in rows] + ["All cancer slides"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-1.4, n_rows + 1.4)
    ax.set_xlabel("Mean signed error, predicted $-$ reference ISUP (95% bootstrap CI)")
    ax.grid(axis="x", color="#ecebe7", lw=0.6, zorder=0)
    handles = [Line2D([], [], color=BLUE, marker="s", mfc=BLUE, mec=BLUE, ls="-", label="≥ 8 slides and ≥ 8 patients"),
               Line2D([], [], color=BLUE, marker="s", mfc="white", mec=BLUE, ls=":", label="≥ 8 slides, < 8 patients"),
               Line2D([], [], color=GREY, marker="o", mfc="white", mec=GREY, ls="--", label="exploratory (< 8 slides)"),
               Line2D([], [], color=INK, marker="D", mfc=INK, mec="white", ls="-", label="all cancer slides")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(HERE / "fig6_site_bias_forest.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig6_site_bias_forest.pdf")


if __name__ == "__main__":
    main()
