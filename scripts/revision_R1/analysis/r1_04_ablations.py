"""r1_04_ablations.py -- fold-aligned analysis of the R1_04 ablation runs (UNI v1, nested selection, seed 42).

Inputs (Drive, written by R1_04_ablations_nested.ipynb and R1_02n_seed42_UNI.ipynb):
    {ABL}/predictions/{run}_fold{k}_predictions.json          14 runs x 5 folds (nested protocol)
    {ABL}/ablation_summary.csv, param_counts.json              notebook summary (used as a cross-check only)
    {BASE}/predictions/{RetNet|SpatialMultRetNet}_bestHP_fold{k}_predictions.json   seed-42 nested bases

Every QWK is recomputed from the stored labels and argmax predictions and asserted against the recorded
'outer_qwk_at_selected' (tolerance 1e-9); slide sets are asserted identical per fold between each run and its base
before any paired statistic is formed (lesson of 30 Oct 2026: never pair by list position).

Statistics per run (vs its base, n = 5 folds): mean delta, SD (ddof 1), naive paired t, Nadeau-Bengio corrected t
(factor sqrt(1/5 + 1/4), as in multiseed_analysis.py), exact sign-flip (min two-sided p = 0.0625), folds better,
pooled out-of-fold QWK (one kappa on the concatenated predictions) and its delta, legacy max-over-epochs mean and
the nested-minus-legacy optimism. Holm adjustment of the corrected p over the 14 comparisons (one exploratory family).

Outputs (next to this script): r1_04_results.json, r1_04_report.md, and manuscript/tables/tab7_ablations.tex.
Usage: python -P r1_04_ablations.py
"""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path("G:/My Drive/CLAM_TR_Results/revision_R1")
ABL = ROOT / "ablations/seed42_nested/UNI"
BASE = ROOT / "seed42_nested/UNI"
OUT = Path(__file__).resolve().parent
TEX = OUT.parent / "manuscript" / "tables" / "tab7_ablations.tex"
K = 5
NB = float(np.sqrt(1 / K + 1 / 4))
LAB = list(range(6))

ORDER = ["RetNetOnly", "RetNetOnly_attnPool", "RetNet_noNorm", "RetNet_noResidual", "RetNet_noGate", "RetNet_noFFN",
         "RetNet_fusionConcat", "RetNet_fusionGated", "RetNet_K32", "RetNet_K64", "RetNet_K256", "RetNet_K512",
         "SMRN_gammaA", "SMRN_gammaB"]
BASE_OF = {r: ("SpatialMultRetNet_bestHP" if r.startswith("SMRN") else "RetNet_bestHP") for r in ORDER}
GROUP = {"RetNetOnly": "single branch", "RetNetOnly_attnPool": "single branch",
         "RetNet_noNorm": "block component", "RetNet_noResidual": "block component",
         "RetNet_noGate": "block component", "RetNet_noFFN": "block component",
         "RetNet_fusionConcat": "fusion", "RetNet_fusionGated": "fusion",
         "RetNet_K32": "top-K", "RetNet_K64": "top-K", "RetNet_K256": "top-K", "RetNet_K512": "top-K",
         "SMRN_gammaA": "gamma bank", "SMRN_gammaB": "gamma bank"}
LABEL = {"RetNetOnly": "Block only, mean pooling (ranker untrained)",
         "RetNetOnly_attnPool": "Block only, attention pooling (ranker trained)",
         "RetNet_noNorm": "RetNet without group normalisation",
         "RetNet_noResidual": "RetNet without residual connection",
         "RetNet_noGate": "RetNet without Swish gate",
         "RetNet_noFFN": "RetNet without feed-forward network",
         "RetNet_fusionConcat": "RetNet, concatenation + linear fusion",
         "RetNet_fusionGated": "RetNet, gated fusion",
         "RetNet_K32": "RetNet, $K = 32$", "RetNet_K64": "RetNet, $K = 64$",
         "RetNet_K256": "RetNet, $K = 256$", "RetNet_K512": "RetNet, $K = 512$",
         "SMRN_gammaA": "SpatialMultRetNet, $\\gamma$ bank A", "SMRN_gammaB": "SpatialMultRetNet, $\\gamma$ bank B"}
rep = []


def say(s=""):
    print(s)
    rep.append(s)


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic", labels=LAB)


def load_fold(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = np.array(d["slide_ids"])
    o = np.argsort(ids)
    y = np.array(d["labels"], int)[o]
    p = np.array(d["predictions"], int)[o]
    q = qwk(y, p)
    rec = d.get("outer_qwk_at_selected")
    assert rec is None or abs(q - rec) < 1e-9, f"{path}: recomputed {q} != recorded {rec}"
    probs = np.array(d["probs"], float)
    assert np.isfinite(probs).all(), f"{path}: non-finite probabilities"
    return dict(ids=ids[o], y=y, p=p, qwk=q, legacy=d.get("outer_qwk_max_over_epochs"),
                epoch=d.get("selected_epoch"), n_epochs=d.get("n_epochs_run"),
                fp32=d.get("n_fp32_fallback_outer_selected"), hp=d.get("hp", {}), config=d.get("config", {}))


def paired(d):
    d = np.asarray(d, float)
    n = d.size
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    out = dict(n=n, mean=m, sd=sd, folds_better=int((d > 0).sum()), by_fold=[float(x) for x in d])
    if sd > 0:
        tc = stats.t.ppf(0.975, n - 1)
        se = sd / np.sqrt(n)
        out["p_naive"] = float(2 * stats.t.sf(abs(m / se), n - 1))
        out["ci_naive"] = [m - tc * se, m + tc * se]
        out["p_nb"] = float(2 * stats.t.sf(abs(m / (sd * NB)), n - 1))
        out["ci_nb"] = [m - tc * sd * NB, m + tc * sd * NB]
        out["dz"] = m / sd
    # exact sign-flip (two-sided) on the mean
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    null = (signs * np.abs(d)).mean(axis=1)
    out["p_signflip"] = float((np.abs(null) >= abs(m) - 1e-12).mean())
    return out


def holm(ps):
    idx = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, ps[i] * (len(ps) - rank))
        adj[i] = min(1.0, running)
    return adj


def main():
    bases = {}
    for b in ("RetNet_bestHP", "SpatialMultRetNet_bestHP"):
        folds = [load_fold(BASE / "predictions" / f"{b}_fold{k}_predictions.json") for k in range(K)]
        pooled = qwk(np.concatenate([f["y"] for f in folds]), np.concatenate([f["p"] for f in folds]))
        bases[b] = dict(folds=folds, qwks=[f["qwk"] for f in folds], mean=float(np.mean([f["qwk"] for f in folds])),
                        sd=float(np.std([f["qwk"] for f in folds], ddof=1)), pooled=float(pooled),
                        legacy_mean=float(np.mean([f["legacy"] for f in folds])),
                        epochs=[f["epoch"] for f in folds], gamma=folds[0]["hp"].get("gamma_values"))
    nb_csv = {r["run"]: r for r in csv.DictReader((ABL / "ablation_summary.csv").open(encoding="utf-8"))}
    params = json.loads((ABL / "param_counts.json").read_text(encoding="utf-8"))["ablation_runs"]

    res = {}
    for run in ORDER:
        folds = [load_fold(ABL / "predictions" / f"{run}_fold{k}_predictions.json") for k in range(K)]
        base = bases[BASE_OF[run]]
        for k in range(K):
            assert np.array_equal(folds[k]["ids"], base["folds"][k]["ids"]), f"{run} fold {k}: slide set differs from base"
            assert np.array_equal(folds[k]["y"], base["folds"][k]["y"]), f"{run} fold {k}: labels differ from base"
        qs = [f["qwk"] for f in folds]
        pooled = qwk(np.concatenate([f["y"] for f in folds]), np.concatenate([f["p"] for f in folds]))
        delta = np.array(qs) - np.array(base["qwks"])
        st = paired(delta)
        # cross-check against the notebook summary (fold order 0..4 there as well)
        row = nb_csv[run]
        assert abs(float(row["nested_mean"]) - np.mean(qs)) < 1e-9, f"{run}: nested_mean differs from notebook csv"
        assert abs(float(row["delta_mean"]) - st["mean"]) < 1e-9, f"{run}: delta_mean differs from notebook csv"
        assert int(row["params"]) == params[run]
        res[run] = dict(label=LABEL[run], group=GROUP[run], base=BASE_OF[run], params=params[run],
                        fold_qwks=qs, mean=float(np.mean(qs)), sd=float(np.std(qs, ddof=1)), pooled_oof=float(pooled),
                        pooled_delta=float(pooled - base["pooled"]),
                        legacy_mean=float(np.mean([f["legacy"] for f in folds])),
                        optimism=float(np.mean([f["legacy"] - f["qwk"] for f in folds])),
                        selected_epochs=[f["epoch"] for f in folds], n_epochs_run=[f["n_epochs"] for f in folds],
                        n_fp32_fallback=[f["fp32"] for f in folds],
                        gamma=folds[0]["hp"].get("gamma_values"), K=folds[0]["config"].get("K"),
                        delta=st)
    p_nb = np.array([res[r]["delta"]["p_nb"] for r in ORDER])
    adj = holm(p_nb)
    for r, a in zip(ORDER, adj):
        res[r]["delta"]["p_nb_holm14"] = float(a)

    # ---- report
    say("# R1_04 ablations (UNI v1, nested selection, seed 42) -- fold-aligned analysis")
    say(f"Bases (seed-42 nested): RetNet {bases['RetNet_bestHP']['mean']:.4f} +/- {bases['RetNet_bestHP']['sd']:.4f} "
        f"(folds {[round(x, 4) for x in bases['RetNet_bestHP']['qwks']]}; pooled OOF {bases['RetNet_bestHP']['pooled']:.4f}); "
        f"SpatialMultRetNet {bases['SpatialMultRetNet_bestHP']['mean']:.4f} +/- {bases['SpatialMultRetNet_bestHP']['sd']:.4f} "
        f"(folds {[round(x, 4) for x in bases['SpatialMultRetNet_bestHP']['qwks']]}; pooled OOF {bases['SpatialMultRetNet_bestHP']['pooled']:.4f}); "
        f"published gamma bank {bases['SpatialMultRetNet_bestHP']['gamma']}")
    say(f"All 70 + 10 fold files: recomputed QWK == recorded (1e-9); finite probabilities; identical slide sets per fold.")
    say(f"NB factor sqrt(1/5 + 1/4) = {NB:.4f}; Holm over the 14 corrected p-values (exploratory family).")
    say()
    say("| run | group | params | fold QWKs | mean +/- SD | pooled OOF | delta vs base (mean, SD) | folds > base | naive p | NB p | Holm(14) | sign-flip p | legacy mean | optimism | epochs selected | fp32 fallbacks |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in ORDER:
        x = res[r]
        d = x["delta"]
        say(f"| {r} | {x['group']} | {x['params']:,} | {[round(q, 4) for q in x['fold_qwks']]} | {x['mean']:.4f} +/- {x['sd']:.4f} | "
            f"{x['pooled_oof']:.4f} ({x['pooled_delta']:+.4f}) | {d['mean']:+.4f} ({d['sd']:.4f}) | {d['folds_better']}/5 | "
            f"{d.get('p_naive', float('nan')):.4f} | {d.get('p_nb', float('nan')):.4f} | {d['p_nb_holm14']:.4f} | {d['p_signflip']:.4f} | "
            f"{x['legacy_mean']:.4f} | {x['optimism']:+.4f} | {x['selected_epochs']} | {x['n_fp32_fallback']} |")
    say()
    say("gamma banks: A = %s; B = %s; published = %s" % (res["SMRN_gammaA"]["gamma"], res["SMRN_gammaB"]["gamma"],
                                                         bases["SpatialMultRetNet_bestHP"]["gamma"]))
    say("K recorded in config: " + ", ".join(f"{r}: {res[r]['K']}" for r in ("RetNet_K32", "RetNet_K64", "RetNet_K256", "RetNet_K512")))
    opt_all = [res[r]["optimism"] for r in ORDER]
    say(f"mean legacy optimism over the 14 runs: {np.mean(opt_all):+.4f} (range {min(opt_all):+.4f} to {max(opt_all):+.4f})")
    sig = [r for r in ORDER if res[r]["delta"].get("p_nb", 1) < 0.05]
    say(f"runs with corrected p < 0.05 before Holm: {sig}; after Holm: {[r for r in ORDER if res[r]['delta']['p_nb_holm14'] < 0.05]}")

    (OUT / "r1_04_results.json").write_text(json.dumps(dict(bases={b: {k: v for k, v in bases[b].items() if k != 'folds'} for b in bases},
                                                            runs=res, nb_factor=NB), indent=1), encoding="utf-8")
    (OUT / "r1_04_report.md").write_text("\n".join(rep), encoding="utf-8")

    # ---- LaTeX table (Table 7)
    def fmt_ci(ci):
        return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"

    SHORT = {"RetNetOnly": "Block only, mean pooling (ranker untrained)",
             "RetNetOnly_attnPool": "Block only, attention pooling (ranker trained)",
             "RetNet_noNorm": "No group normalisation", "RetNet_noResidual": "No residual connection",
             "RetNet_noGate": "No Swish gate", "RetNet_noFFN": "No feed-forward network",
             "RetNet_fusionConcat": "Concatenation $+$ linear", "RetNet_fusionGated": "Gated fusion",
             "RetNet_K32": "$K = 32$", "RetNet_K64": "$K = 64$", "RetNet_K256": "$K = 256$", "RetNet_K512": "$K = 512$",
             "SMRN_gammaA": "$\\gamma$ bank A", "SMRN_gammaB": "$\\gamma$ bank B"}
    GROUP_HEAD = {"single branch": r"\emph{Single branch (attention-weighted branch removed; base RetNet)}",
                  "block component": r"\emph{RetNet with one block component removed (base RetNet)}",
                  "fusion": r"\emph{RetNet with another fusion rule (base RetNet, additive fusion)}",
                  "top-K": r"\emph{RetNet trained with another top-$K$ (base RetNet, $K = 128$)}",
                  "gamma bank": r"\emph{SpatialMultRetNet with another $\gamma$ bank (base SpatialMultRetNet)}"}
    lines = [r"\begin{table}[!tbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Ablations on UNI~v1 (nested selection, seed~42, five folds). Each run is compared fold by fold with its base "
             r"trained under the same protocol and seed (RetNet, $0.9487 \pm 0.0036$; SpatialMultRetNet for the $\gamma$-bank runs, $0.9461 \pm 0.0072$; mean $\pm$ SD over folds). "
             r"$\Delta$: mean paired difference over the five folds, with the Nadeau--Bengio corrected 95\% CI in brackets; folds$+$: folds in which the run exceeds its base; "
             r"$p$: corrected paired $t$-test, with the Holm adjustment over the 14 comparisons in parentheses. "
             r"With five folds no exact test can give a two-sided $p$ below 0.0625. Parameter counts are those of the trained models; per-fold values in Supplementary S14.}",
             r"\label{tab:ablations}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{lrcccc}", r"\toprule",
             r"Run & Params & QWK (mean $\pm$ SD) & $\Delta$ vs base [NB 95\% CI] & folds$+$ & $p$ (Holm) \\", r"\midrule"]
    last_group = None
    for r in ORDER:
        x = res[r]
        d = x["delta"]
        if x["group"] != last_group:
            if last_group is not None:
                lines.append(r"\addlinespace")
            lines.append(r"\multicolumn{6}{l}{" + GROUP_HEAD[x["group"]] + r"} \\")
            last_group = x["group"]
        lines.append(f"\\quad {SHORT[r]} & {x['params']:,} & ${x['mean']:.4f} \\pm {x['sd']:.4f}$ & "
                     f"${d['mean']:+.4f}$ {fmt_ci(d['ci_nb'])} & {d['folds_better']}/5 & {d['p_nb']:.3f} ({d['p_nb_holm14']:.2f}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    TEX.parent.mkdir(parents=True, exist_ok=True)
    TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nsaved r1_04_results.json, r1_04_report.md, {TEX}")


if __name__ == "__main__":
    main()
