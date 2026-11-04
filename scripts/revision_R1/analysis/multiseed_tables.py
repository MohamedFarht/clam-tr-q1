"""multiseed_tables.py -- companion to multiseed_analysis.py: per-seed / per-fold tables and the numerical-health fields
of the 180 nested fold runs (3 seeds x 2 encoders x 6 aggregators x 5 folds), written for the manuscript.

Reads the same prediction files as multiseed_analysis.py ({root}/{encoder}/predictions/{agg}_bestHP_fold{k}_predictions.json),
recomputes every fold QWK from labels + argmax predictions (asserted against 'outer_qwk_at_selected'), checks the slide
sets per fold across all 36 seed-cells, and cross-checks the 12 cell means and the H1 statistics against the markdown
report of multiseed_analysis.py (multiseed_{tag}.md) before writing anything.

Outputs (analysis/): multiseed_tables_{tag}.json, multiseed_tables_{tag}.md
         (manuscript/tables/): tab_multiseed.tex  (label tab:multiseed; 12 cells, three seeds)
Usage: python -P multiseed_tables.py --seed 42 ROOT42 --seed 43 ROOT43 --seed 44 ROOT44 --tag final_2026-11-02
"""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.stdout.reconfigure(encoding="utf-8")
ENC = ["UNI", "UNI2-h"]
AGG = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
K = 5
NB = float(np.sqrt(1 / K + 1 / 4))
LAB = list(range(6))
OUT = Path(__file__).resolve().parent
TEX = OUT.parent / "manuscript" / "tables" / "tab_multiseed.tex"
ENC_TEX = {"UNI": "UNI~v1", "UNI2-h": "UNI2-h"}


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic", labels=LAB)


def load_fold(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = np.array(d["slide_ids"])
    o = np.argsort(ids)
    y = np.array(d["labels"], int)[o]
    p = np.array(d["predictions"], int)[o]
    q = qwk(y, p)
    assert abs(q - d["outer_qwk_at_selected"]) < 1e-9, f"{path}: recomputed {q} != recorded {d['outer_qwk_at_selected']}"
    probs = np.array(d["probs"], float)
    assert np.isfinite(probs).all(), f"{path}: non-finite probabilities"
    curves = d.get("curves") or []
    has_health = any("n_nonfinite_loss" in c for c in curves)
    # A "diverged" epoch: non-finite AMP losses AND an inner-validation QWK of exactly 0 (the model output became
    # non-finite for every slide; 'train_loss_finite' is the mean loss over the finite steps, 0.0 when there were none).
    diverged = [int(c["epoch"]) for c in curves if has_health and c.get("n_nonfinite_loss", 0) > 0 and float(c.get("inner_val_qwk", 1.0)) == 0.0]
    n_nf_total = sum(int(c.get("n_nonfinite_loss", 0)) for c in curves) if has_health else None
    n_nf_outside = sum(int(c.get("n_nonfinite_loss", 0)) for c in curves if int(c["epoch"]) not in diverged) if has_health else None
    return dict(ids=ids[o], y=y, p=p, qwk=q, legacy=d["outer_qwk_max_over_epochs"], epoch=d["selected_epoch"],
                n_epochs=d["n_epochs_run"], fp32_sel=d.get("n_fp32_fallback_outer_selected"),
                has_health=has_health, n_nonfinite_loss=n_nf_total, n_nonfinite_outside_divergence=n_nf_outside,
                diverged_epochs=diverged, max_nonfinite_epoch=(max((int(c.get("n_nonfinite_loss", 0)) for c in curves), default=0) if has_health else None),
                fp32_inner=sum(int(c.get("n_fp32_fallback_inner", 0)) for c in curves) if has_health else None,
                fp32_outer=sum(int(c.get("n_fp32_fallback_outer", 0)) for c in curves) if has_health else None)


def paired(d):
    d = np.asarray(d, float)
    n = d.size
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    tc = stats.t.ppf(0.975, n - 1)
    out = dict(n=n, mean=m, sd=sd, folds_better=int((d > 0).sum()), by_fold=[float(x) for x in d])
    if sd > 0:
        out["p_naive"] = float(2 * stats.t.sf(abs(m / (sd / np.sqrt(n))), n - 1))
        out["ci_naive"] = [m - tc * sd / np.sqrt(n), m + tc * sd / np.sqrt(n)]
        if n == K:
            out["p_nb"] = float(2 * stats.t.sf(abs(m / (sd * NB)), n - 1))
            out["ci_nb"] = [m - tc * sd * NB, m + tc * sd * NB]
        out["dz"] = m / sd
    return out


def signflip_exact(d):
    d = np.asarray(d, float)
    n = d.size
    m = abs(d.mean())
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    null = np.abs((signs * np.abs(d)).mean(axis=1))
    return float((null >= m - 1e-12).mean())


def holm(ps):
    ps = np.asarray(ps, float)
    idx = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, ps[i] * (len(ps) - rank))
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", nargs=2, action="append", metavar=("SEED", "ROOT"), required=True)
    ap.add_argument("--tag", default="final")
    a = ap.parse_args()
    roots = [(int(s), Path(r)) for s, r in a.seed]
    seeds = [s for s, _ in roots]

    # ---- load everything
    F = {}   # (seed, enc, agg) -> list of 5 fold dicts
    ref = {}
    for s, root in roots:
        for e in ENC:
            for g in AGG:
                folds = [load_fold(root / e / "predictions" / f"{g}_bestHP_fold{k}_predictions.json") for k in range(K)]
                for k in range(K):
                    key = (e, k)
                    if key not in ref:
                        ref[key] = (folds[k]["ids"], folds[k]["y"])
                    assert np.array_equal(ref[key][0], folds[k]["ids"]) and np.array_equal(ref[key][1], folds[k]["y"]), \
                        f"slide set / labels differ: seed {s} {e} {g} fold {k}"
                F[(s, e, g)] = folds
    # same slide ids across encoders? (UNI2-h has the same 9,128 slides)
    for k in range(K):
        assert np.array_equal(ref[("UNI", k)][0], ref[("UNI2-h", k)][0]), f"fold {k}: UNI vs UNI2-h slide sets differ"
    print(f"loaded {len(F) * K} fold files; every QWK recomputed == recorded; slide sets identical per fold across "
          f"{len(F)} seed-cells and both encoders")

    # ---- per seed-cell and per cell
    cells = {}
    seedcells = {}
    for e in ENC:
        for g in AGG:
            per_seed = {}
            for s in seeds:
                folds = F[(s, e, g)]
                qs = np.array([f["qwk"] for f in folds])
                pooled = qwk(np.concatenate([f["y"] for f in folds]), np.concatenate([f["p"] for f in folds]))
                per_seed[s] = dict(fold_qwks=[float(x) for x in qs], mean=float(qs.mean()), sd=float(qs.std(ddof=1)),
                                   pooled_oof=float(pooled), legacy=[f["legacy"] for f in folds],
                                   legacy_mean=float(np.mean([f["legacy"] for f in folds])),
                                   optimism=float(np.mean([f["legacy"] - f["qwk"] for f in folds])),
                                   selected_epochs=[f["epoch"] for f in folds], n_epochs=[f["n_epochs"] for f in folds],
                                   fp32_sel=[f["fp32_sel"] for f in folds],
                                   health_recorded=all(f["has_health"] for f in folds),
                                   n_nonfinite_loss=[f["n_nonfinite_loss"] for f in folds],
                                   n_nonfinite_outside_divergence=[f["n_nonfinite_outside_divergence"] for f in folds],
                                   diverged_epochs=[f["diverged_epochs"] for f in folds],
                                   fp32_inner=[f["fp32_inner"] for f in folds], fp32_outer=[f["fp32_outer"] for f in folds])
                seedcells[(s, e, g)] = per_seed[s]
            M = np.array([[F[(s, e, g)][k]["qwk"] for k in range(K)] for s in seeds])      # seeds x folds
            L = np.array([[F[(s, e, g)][k]["legacy"] for k in range(K)] for s in seeds])
            seed_means = M.mean(axis=1)
            fold_avg = M.mean(axis=0)                                                    # seed-averaged folds
            n = len(seeds)
            tc = stats.t.ppf(0.975, n - 1)
            tcf = stats.t.ppf(0.975, K - 1)
            cells[(e, g)] = dict(
                seed_means={s: float(v) for s, v in zip(seeds, seed_means)},
                mean=float(seed_means.mean()), sd_seeds=float(seed_means.std(ddof=1)),
                ci_t_seeds=[float(seed_means.mean() - tc * seed_means.std(ddof=1) / np.sqrt(n)),
                            float(seed_means.mean() + tc * seed_means.std(ddof=1) / np.sqrt(n))],
                fold_avg=[float(x) for x in fold_avg],
                ci_nb_folds=[float(fold_avg.mean() - tcf * fold_avg.std(ddof=1) * NB),
                             float(fold_avg.mean() + tcf * fold_avg.std(ddof=1) * NB)],
                legacy_mean=float(L.mean()), optimism=float((L - M).mean()),
                pooled_oof={s: per_seed[s]["pooled_oof"] for s in seeds},
                grand_min=float(M.min()), grand_max=float(M.max()))

    # ---- pairs within encoder (seed-averaged folds; exact sign-flip over the 15 replicates)
    pairs = {}
    for e in ENC:
        fam = []
        for g1, g2 in itertools.combinations(AGG, 2):
            A = np.array([[F[(s, e, g1)][k]["qwk"] for k in range(K)] for s in seeds])
            B = np.array([[F[(s, e, g2)][k]["qwk"] for k in range(K)] for s in seeds])
            D = B - A                                                                    # g2 - g1
            st = paired(D.mean(axis=0))
            st["signflip_replicates"] = signflip_exact(D.ravel())
            st["replicates_positive"] = int((D > 0).sum())
            st["per_seed_mean"] = {s: float(D[i].mean()) for i, s in enumerate(seeds)}
            st["per_seed_folds_positive"] = {s: int((D[i] > 0).sum()) for i, s in enumerate(seeds)}
            st["seed_level"] = paired(D.mean(axis=1))
            pairs[(e, g1, g2)] = st
            fam.append((e, g1, g2))
        adj = holm([pairs[k]["p_nb"] for k in fam])
        for k, v in zip(fam, adj):
            pairs[k]["p_nb_holm15"] = float(v)

    # ---- cross-check against multiseed_analysis.py's report
    md = (OUT / f"multiseed_{a.tag}.md").read_text(encoding="utf-8")
    n_checked = 0
    for e in ENC:
        for g in AGG:
            m = re.search(rf"\| {re.escape(e)} \| {re.escape(g)} \| ([0-9.]+) \| ([0-9.]+) \|", md)
            assert m, f"cell {e}/{g} not found in {OUT / f'multiseed_{a.tag}.md'}"
            assert abs(float(m.group(1)) - cells[(e, g)]["mean"]) < 5e-5 and abs(float(m.group(2)) - cells[(e, g)]["sd_seeds"]) < 5e-5, \
                f"cell {e}/{g}: {m.group(1)}/{m.group(2)} vs {cells[(e, g)]['mean']:.4f}/{cells[(e, g)]['sd_seeds']:.4f}"
            n_checked += 1
    h1 = pairs[("UNI", "ABMIL", "RetNet")]
    m = re.search(r"H1 RetNet - ABMIL \(UNI v1\): replicate-level n=(\d+) mean \+?([-0-9.]+) sign-flip p=([0-9.e-]+); seed-averaged folds NB p=([0-9.e-]+)", md)
    assert m and int(m.group(1)) == K * len(seeds)
    assert abs(float(m.group(2)) - h1["mean"]) < 5e-5 and abs(float(m.group(3)) - h1["signflip_replicates"]) < 1e-6 \
        and abs(float(m.group(4)) - h1["p_nb"]) < 1e-5, (m.groups(), h1["mean"], h1["signflip_replicates"], h1["p_nb"])
    print(f"cross-check against multiseed_{a.tag}.md: {n_checked}/12 cell means + SDs and the H1 statistics agree")

    # ---- numerical-health summary
    health = {}
    for (s, e, g), sc in seedcells.items():
        div = {k: dict(first_diverged_epoch=min(ep), selected_epoch=sc["selected_epochs"][k], n_epochs=sc["n_epochs"][k])
               for k, ep in enumerate(sc["diverged_epochs"]) if ep}
        health[f"{s}|{e}|{g}"] = dict(recorded=sc["health_recorded"],
                                     fp32_sel=sum(x or 0 for x in sc["fp32_sel"]),
                                     n_nonfinite_loss=(sum(x or 0 for x in sc["n_nonfinite_loss"]) if sc["health_recorded"] else None),
                                     n_nonfinite_outside_divergence=(sum(x or 0 for x in sc["n_nonfinite_outside_divergence"]) if sc["health_recorded"] else None),
                                     per_fold_nonfinite=(list(sc["n_nonfinite_loss"]) if sc["health_recorded"] else None),
                                     diverged_folds=div,
                                     fp32_inner=(sum(x or 0 for x in sc["fp32_inner"]) if sc["health_recorded"] else None),
                                     fp32_outer=(sum(x or 0 for x in sc["fp32_outer"]) if sc["health_recorded"] else None))
    n_rec = sum(1 for h in health.values() if h["recorded"])
    tot_sel = sum(h["fp32_sel"] for h in health.values())
    tot_nonfinite = sum(h["n_nonfinite_loss"] or 0 for h in health.values())
    tot_outside = sum(h["n_nonfinite_outside_divergence"] or 0 for h in health.values())
    n_div_folds = sum(len(h["diverged_folds"]) for h in health.values())
    cells_with_nf = {k: h["n_nonfinite_loss"] for k, h in health.items() if h["n_nonfinite_loss"]}
    by_cfg = {k: h["fp32_sel"] for k, h in health.items() if h["fp32_sel"]}
    all_finite = n_div_folds == 0
    print(f"health fields recorded in {n_rec}/36 seed-cells; fp32 fallbacks at the selected epoch (outer folds): {tot_sel} "
          f"slide evaluations in {len(by_cfg)} seed-cells {by_cfg}; non-finite AMP training steps: {tot_nonfinite} in {len(cells_with_nf)} seed-cells "
          f"({tot_outside} outside diverged epochs); diverged fold runs: {n_div_folds} "
          f"{ {k: h['diverged_folds'] for k, h in health.items() if h['diverged_folds']} }")

    # ---- write JSON
    res = dict(seeds=seeds, nb_factor=NB,
               cells={f"{e}|{g}": v for (e, g), v in cells.items()},
               seedcells={f"{s}|{e}|{g}": v for (s, e, g), v in seedcells.items()},
               pairs={f"{e}|{g1}|{g2}": v for (e, g1, g2), v in pairs.items()},
               health=health, health_summary=dict(recorded_seedcells=n_rec, fp32_fallbacks_selected=tot_sel,
                                                  nonfinite_losses=tot_nonfinite, nonfinite_outside_divergence=tot_outside,
                                                  diverged_fold_runs=n_div_folds, no_divergence=all_finite,
                                                  fp32_by_seedcell=by_cfg, nonfinite_by_seedcell=cells_with_nf))
    (OUT / f"multiseed_tables_{a.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    # ---- markdown (supplement source): per seed-cell per-fold table
    L = [f"# multiseed_tables ({a.tag}) -- per-seed, per-fold values of the nested three-seed replication", "",
         "| Seed | Encoder | Aggregator | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | SD | Pooled OOF | Legacy max mean | Legacy $-$ nested | Selected epochs | fp32 fallbacks | Non-finite losses |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        for e in ENC:
            for g in AGG:
                sc = seedcells[(s, e, g)]
                h = health[f"{s}|{e}|{g}"]
                L.append(f"| {s} | {e} | {g} | " + " | ".join(f"{q:.4f}" for q in sc["fold_qwks"]) +
                         f" | {sc['mean']:.4f} | {sc['sd']:.4f} | {sc['pooled_oof']:.4f} | {sc['legacy_mean']:.4f} | {sc['optimism']:+.4f} | "
                         + ", ".join(str(x) for x in sc["selected_epochs"]) +
                         f" | {h['fp32_sel']} | {h['n_nonfinite_loss'] if h['recorded'] else 'n/r'} |")
    L += ["", "## Cells (three seeds)", "",
          "| Encoder | Aggregator | Seed 42 | Seed 43 | Seed 44 | Mean over seeds | SD over seeds | t-CI over seeds | NB-CI over seed-averaged folds | Legacy max mean | Legacy $-$ nested |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in ENC:
        for g in AGG:
            c = cells[(e, g)]
            L.append(f"| {e} | {g} | " + " | ".join(f"{c['seed_means'][s]:.4f}" for s in seeds) +
                     f" | {c['mean']:.4f} | {c['sd_seeds']:.4f} | [{c['ci_t_seeds'][0]:.4f}, {c['ci_t_seeds'][1]:.4f}] | "
                     f"[{c['ci_nb_folds'][0]:.4f}, {c['ci_nb_folds'][1]:.4f}] | {c['legacy_mean']:.4f} | {c['optimism']:+.4f} |")
    L += ["", "## Within-encoder pairs (g2 - g1; seed-averaged folds; exact sign-flip over the 15 seed x fold replicates)", "",
          "| Encoder | Pair | Mean | SD (folds) | Folds > 0 | Replicates > 0 | Per-seed mean (42/43/44) | Naive p | NB p | Holm (15) | Sign-flip p (15) | Seed-level p (n=3) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in ENC:
        for g1, g2 in itertools.combinations(AGG, 2):
            st = pairs[(e, g1, g2)]
            L.append(f"| {e} | {g2} $-$ {g1} | {st['mean']:+.4f} | {st['sd']:.4f} | {st['folds_better']}/5 | {st['replicates_positive']}/15 | "
                     + " / ".join(f"{st['per_seed_mean'][s]:+.4f}" for s in seeds) +
                     f" | {st['p_naive']:.4f} | {st['p_nb']:.4f} | {st['p_nb_holm15']:.4f} | {st['signflip_replicates']:.5f} | {st['seed_level'].get('p_naive', float('nan')):.4f} |")
    L += ["", f"Numerical health: fields recorded in {n_rec}/36 seed-cells (the ABMIL and RetNet runs of seed 42 that finished before the 31 Oct amendment carry no curve fields); "
          f"fp32 fallbacks at the selected epoch: {tot_sel} slide evaluations ({by_cfg}); non-finite AMP training steps (skipped by the gradient scaler): {tot_nonfinite} in {len(cells_with_nf)} seed-cells, "
          f"{tot_outside} of them outside diverged epochs; diverged fold runs (all outputs non-finite from the stated epoch, after the selected epoch): "
          f"{ {k: h['diverged_folds'] for k, h in health.items() if h['diverged_folds']} }."]
    (OUT / f"multiseed_tables_{a.tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- LaTeX table for the main text
    T = [r"%% SOURCE: revision_R1/analysis/multiseed_tables.py (reads the 180 nested prediction files; cross-checked against multiseed_analysis.py).",
         r"\begin{table}[!tbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\caption{Three-seed nested replication of the twelve configurations on PANDA (seeds 42, 43 and 44; nested model selection on an inner validation split, Section~\ref{sec:training}; the same five outer folds and 9,128 slides as Table~\ref{tab:factorial}). "
         r"\emph{Seed 42/43/44}: mean of the five fold-level QWKs of that seed. \emph{Mean}: mean over the three seed means, with the SD over seeds and the $t$-based 95\% CI over seeds ($n = 3$). "
         r"\emph{NB-CI}: Nadeau--Bengio corrected 95\% CI over the five seed-averaged fold values. \emph{Legacy}: mean over seeds and folds of the maximum outer-fold QWK over epochs, i.e. the value the published selection rule would have reported; \emph{Opt.}: legacy minus nested, the optimism of that rule. The best mean per encoder is in bold.}",
         r"\label{tab:multiseed}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lccccccccc}", r"\toprule",
         r"Aggregator & Seed 42 & Seed 43 & Seed 44 & Mean & SD & $t$-CI (seeds) & NB-CI (folds) & Legacy & Opt. \\", r"\midrule"]
    for e in ENC:
        T.append(r"\multicolumn{10}{l}{\emph{" + ENC_TEX[e] + r"}} \\")
        best = max(AGG, key=lambda g: cells[(e, g)]["mean"])
        for g in AGG:
            c = cells[(e, g)]
            mean = f"$\\mathbf{{{c['mean']:.4f}}}$" if g == best else f"{c['mean']:.4f}"
            T.append(f"{g} & " + " & ".join(f"{c['seed_means'][s]:.4f}" for s in seeds) +
                     f" & {mean} & {c['sd_seeds']:.4f} & $[{c['ci_t_seeds'][0]:.3f},\\,{c['ci_t_seeds'][1]:.3f}]$ & "
                     f"$[{c['ci_nb_folds'][0]:.3f},\\,{c['ci_nb_folds'][1]:.3f}]$ & {c['legacy_mean']:.4f} & ${c['optimism']:+.4f}$ \\\\")
        if e == ENC[0]:
            T.append(r"\addlinespace[3pt]")
    T += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    TEX.write_text("\n".join(T) + "\n", encoding="utf-8")
    print(f"saved multiseed_tables_{a.tag}.json / .md and {TEX}")


if __name__ == "__main__":
    main()
