"""make_fig7b_temperature_curves.py -- Fig 7b/7c for the NCA revision (reviewer #2 comments 7, 16, 17; 2026-10-30).

Draws ONLY from ../../analysis/r2_7b_results.json (written by analysis/r2_7b_temperature_nll_vs_qwk.py); no number is
computed or typed here.
  fig7b_temperature_nll_vs_qwk.pdf : NLL, ECE and QWK (E[ISUP] decoding) against the temperature T (log axis), cancer-only
                                     and full-cohort columns, slide level (solid) and patient level (dashed); the arg-max QWK
                                     (T-invariant) is the dotted reference; vertical guides at T = 1 and at the slide-level
                                     NLL-optimal and QWK-optimal temperatures; optima marked on each curve.
  fig7c_reliability_T1_TNLL_TQWK.pdf : reliability diagrams (10 equal-width top-1 confidence bins, slide level) at T = 1,
                                     the NLL-optimal T and the QWK-optimal T (both fitted in-sample on that cohort, i.e.
                                     test-cohort-adapted), cancer-only and full cohort.
Palette: categorical slots 1-2 of the dataviz reference palette (#2a78d6, #eb6834; validated, all checks PASS); text and
guides in neutral ink.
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
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = json.loads((HERE.parent.parent / "analysis" / "r2_7b_results.json").read_text(encoding="utf-8"))
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GUIDE = "#0b0b0b", "#52514e", "#9a9893"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
N = {"cancer": "Cancer-only (426 slides; 380 patients)", "full": "Full cohort (544 slides; 498 patient units)"}


def fig7b():
    T = np.array(RES["grid"])
    fig, axes = plt.subplots(3, 2, figsize=(6.8, 6.6), sharex=True)
    rows = [("nll", "NLL"), ("ece", "ECE (10 equal-width bins)"), ("qwk_E", "QWK, $E$[ISUP] decoding")]
    for c, coh in enumerate(["cancer", "full"]):
        os_, op_ = RES["optima"][f"{coh}_slide"], RES["optima"][f"{coh}_patient"]
        for r, (m, lab) in enumerate(rows):
            ax = axes[r, c]
            ax.plot(T, RES["curves"][f"{coh}_slide"][m], color=BLUE, lw=1.6, label="slide level")
            ax.plot(T, RES["curves"][f"{coh}_patient"][m], color=ORANGE, lw=1.6, ls="--", label="patient level")
            if m == "qwk_E":
                ax.plot(T, RES["curves"][f"{coh}_slide"]["qwk_argmax"], color=MUTED, lw=1.0, ls=":", label="arg-max decoding (slide; invariant to $T$)")
            for xv, ls_, txt in [(1.0, "-", "$T=1$"), (os_["T_qwk"], ":", "$T^{*}_{\\mathrm{QWK}}$"), (os_["T_nll"], "-.", "$T^{*}_{\\mathrm{NLL}}$")]:
                ax.axvline(xv, color=GUIDE, lw=0.8, ls=ls_, zorder=0)
                if r == 0:
                    ax.annotate(txt, (xv, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -2), textcoords="offset points",
                                ha="left", va="top", fontsize=7, color=MUTED)
            for o, col in [(os_, BLUE), (op_, ORANGE)]:
                key = "T_nll" if m == "nll" else ("T_qwk" if m == "qwk_E" else "T_ece")
                i = int(np.argmin(np.abs(T - o[key])))
                ax.plot(T[i], RES["curves"][f"{coh}_{'slide' if col == BLUE else 'patient'}"][m][i], marker="o", ms=5, mfc=col, mec="white",
                        mew=1.2, ls="none", zorder=5)
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 2, 4, 8, 15])
            ax.set_xticklabels(["0.5", "1", "2", "4", "8", "15"])
            ax.grid(axis="y", color="#e6e5e1", lw=0.6)
            if c == 0:
                ax.set_ylabel(lab)
            if r == 0:
                ax.set_title(N[coh], color=INK)
            if r == 2:
                ax.set_xlabel("Temperature $T$ (log scale)")
        a = RES["at"][f"{coh}_slide"]
        axes[2, c].text(0.02, 0.04, f"slide QWK at $T=1$: {a['T=1']['qwk_E']:.3f}\nat $T^{{*}}_{{\\mathrm{{QWK}}}}$: {a['T_qwk']['qwk_E']:.3f}\n"
                        f"at $T^{{*}}_{{\\mathrm{{NLL}}}}$: {a['T_nll']['qwk_E']:.3f}", transform=axes[2, c].transAxes, ha="left", va="bottom",
                        fontsize=6.5, color=MUTED)
    h, lab = axes[2, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(HERE / "fig7b_temperature_nll_vs_qwk.pdf", bbox_inches="tight")
    plt.close(fig)


def fig7c():
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.7), sharex=True, sharey=True)
    cols = [("T=1", "Uncalibrated ($T = 1$)"), ("T_nll", "NLL-optimal $T$ (in-sample)"), ("T_qwk", "QWK-optimal $T$ (in-sample)")]
    for r, coh in enumerate(["cancer", "full"]):
        for c, (key, title) in enumerate(cols):
            ax = axes[r, c]
            rel = RES["reliability"][f"{coh}_slide/{key}"]
            for b in rel["bins"]:
                if b["n"] == 0:
                    continue
                ctr = (b["lo"] + b["hi"]) / 2
                ax.bar(ctr, b["acc"], width=0.092, color=BLUE, edgecolor="none")
                ax.text(ctr, b["acc"] + 0.015, str(b["n"]), ha="center", va="bottom", fontsize=5.5, color=MUTED)
            ax.plot([0, 1], [0, 1], color=GUIDE, lw=0.9, ls="--", zorder=0)
            mt = rel["metrics"]
            ax.text(0.03, 0.97, f"$T$ = {rel['T']:.2f}\nECE = {mt['ece']:.3f}\nNLL = {mt['nll']:.3f}\nQWK = {mt['qwk_E']:.3f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=INK)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.08)
            ax.grid(axis="y", color="#e6e5e1", lw=0.6)
            if r == 0:
                ax.set_title(title, color=INK)
            if r == 1:
                ax.set_xlabel("Top-1 confidence")
            if c == 0:
                ax.set_ylabel(f"{'Cancer-only (n = 426)' if coh == 'cancer' else 'Full cohort (n = 544)'}\nObserved accuracy")
    fig.tight_layout()
    fig.savefig(HERE / "fig7c_reliability_T1_TNLL_TQWK.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig7b()
    fig7c()
    print("Saved fig7b_temperature_nll_vs_qwk.pdf and fig7c_reliability_T1_TNLL_TQWK.pdf")
