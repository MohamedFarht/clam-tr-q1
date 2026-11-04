"""r1_01_tcga_uni_all_configs.py -- TCGA-PRAD zero-shot evaluation of the six UNI v1 configurations from the R1_01 outputs
(NCA R1, 2026-10-30).

Inputs (Drive, written by R1_01_tcga_inference_all_uni_configs.ipynb; seed-42 checkpoints, fp32 forward, attention T 0.7):
  CLAM_TR_Results/revision_R1/tcga_uni_all6/per_fold_probs.csv              544 slides x 6 aggregators x 5 fold models, p0..p5
  CLAM_TR_Results/revision_R1/tcga_uni_all6/summary_table.csv               R1_01's own ensemble / per-fold-model summary (cross-check)
  CLAM_TR_Results/revision_R1/tcga_uni_all6/inference_K/summary.csv         inference-time top-K sweep (ensemble)
  CLAM_TR_Results/revision_R1/tcga_uni_all6/bag_subsampling/summary_mean_over_draws.csv   bag-size subsampling (5 draws)
  CLAM_TR_Results/revision_R1/tcga_uni_all6/attention_stats_summary.csv + attention_stats_tcga_dx.csv
  CLAM_TR_Results/revision_R1/panda_oof_seed42/summary.json                 best-epoch vs last-epoch PANDA out-of-fold QWK
  analysis/tables_seed42_results.json (table4: PANDA fold QWKs of the same checkpoints; table9: RetNet TCGA row)
Method: make_tables_seed42.py::tcga_part verbatim (ia02 conventions). Five-fold ENSEMBLE = mean of the five fold-model
  probability vectors. R1 = argmax; R2 (primary) = round(E[ISUP]) at T = 1. Compositions: cancer-only (426 DX slides),
  matched-20 (426 + 20 benign slides drawn without replacement, seeds 1..20, mean and SD over the 20 draws), full (544).
  Percentile bootstrap, B = 2000, numpy default_rng(42): slide resamples and patient-cluster resamples (patient = first
  three barcode segments) drawn ONCE, in the order of make_tables_seed42.py, and shared by every configuration (paired
  resamples). Slide order = b1_common.load_tcga() (predictions_20x.csv / predictions_20x_benign.csv), so the RetNet row
  must reproduce Table 9 exactly. Site = second barcode segment; inference set = sites with >= 8 cancer slides.
Gates: RetNet ensemble R2 0.5172 / 0.5642 / 0.6381 and R1 0.4712 / 0.5231 / 0.6029 (5e-5); RetNet CIs within 0.005 of
  table9; every ensemble number equals R1_01's summary_table.csv within 1e-6; 426 + 118 slides, 5 folds per configuration.
Outputs: r1_01_results.json, r1_01_report.md (this folder).   Usage: python -P r1_01_tcga_uni_all_configs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_common import AGG, ANALYSIS, cluster_index_lists, e_isup, load_tcga, patient_of, pct_ci, qwk, site_of, write_json  # noqa: E402

B = 2000
R1_DIR = Path("G:/My Drive/CLAM_TR_Results/revision_R1")
T_DIR = R1_DIR / "tcga_uni_all6"
OUT_JSON = ANALYSIS / "r1_01_results.json"
OUT_MD = ANALYSIS / "r1_01_report.md"
report = []


def say(s=""):
    print(s)
    report.append(s)


class Gates:
    def __init__(self):
        self.rows, self.failed = [], False

    def check(self, name, got, want, tol):
        ok = abs(float(got) - float(want)) <= tol
        self.failed |= not ok
        self.rows.append((("PASS" if ok else "FAIL"), name, float(got), float(want), tol))


def stem(s):
    return str(s).split(".")[0]


def main():
    G = Gates()
    D = load_tcga()
    ids_c, ids_b, y_c, y_b, y_f = D["ids_c"], D["ids_b"], D["y_c"], D["y_b"], D["y_f"]
    pat_c, pat_f, site_c = D["pat_c"], D["pat_f"], D["site_c"]
    pf = pd.read_csv(T_DIR / "per_fold_probs.csv")
    pcols = [f"p{i}" for i in range(6)]
    assert set(pf["aggregator"]) == set(AGG), sorted(set(pf["aggregator"]))
    assert sorted(pf["fold"].unique().tolist()) == [0, 1, 2, 3, 4]
    # align the R1_01 rows to the load_tcga() slide order (exact id first, barcode stem second)
    pf["stem"] = pf["slide_id"].map(stem)
    exact = set(pf["slide_id"]) >= set(ids_c) | set(ids_b)
    key_c = ids_c if exact else np.array([stem(s) for s in ids_c])
    key_b = ids_b if exact else np.array([stem(s) for s in ids_b])
    pf_key = pf["slide_id"] if exact else pf["stem"]
    say(f"slide-id alignment: {'exact ids' if exact else 'barcode stems'}; R1_01 rows {len(pf)}; "
        f"cancer {pf.loc[pf.cohort == 'cancer', 'slide_id'].nunique()} / benign {pf.loc[pf.cohort == 'benign', 'slide_id'].nunique()} slides")
    assert len(set(key_c)) == 426 and len(set(key_b)) == 118
    summ = pd.read_csv(T_DIR / "summary_table.csv").set_index("aggregator")
    t42 = json.loads((ANALYSIS / "tables_seed42_results.json").read_text(encoding="utf-8"))
    # shared resamples, same order as make_tables_seed42.py::tcga_part
    r20_idx = [np.random.default_rng(s).choice(len(y_b), 20, replace=False) for s in range(1, 21)]
    rng = np.random.default_rng(42)
    sl_c = [rng.integers(0, len(y_c), len(y_c)) for _ in range(B)]
    sl_f = [rng.integers(0, len(y_f), len(y_f)) for _ in range(B)]
    cl_c = cluster_index_lists(pat_c, B, rng)
    cl_f = cluster_index_lists(pat_f, B, rng)
    draws = [rng.choice(len(y_b), 20, replace=False) for _ in range(B)]
    big = site_c[np.isin(site_c, [s for s in np.unique(site_c) if (site_c == s).sum() >= 8])]
    sites8 = sorted(set(big))
    res = dict(method=__doc__.split("Method:")[1].split("Gates:")[0].strip(), B=B, n_cancer=426, n_benign=118, sites_ge8=sites8, configs={})
    att = pd.read_csv(T_DIR / "attention_stats_tcga_dx.csv")
    att["stem"] = att["slide_id"].map(stem)
    att_key = "slide_id" if exact else "stem"

    def composition(pc, pb):
        pfull = np.concatenate([pc, pb])
        m20 = np.array([qwk(np.concatenate([y_c, y_b[i]]), np.concatenate([pc, pb[i]])) for i in r20_idx])

        def m20_boot(idx_c):
            return pct_ci([qwk(np.concatenate([y_c[ic], np.zeros(20, int)]), np.concatenate([pc[ic], pb[dr]])) for ic, dr in zip(idx_c, draws)])
        return dict(
            cancer_only=dict(n=426, qwk=qwk(y_c, pc), slide_ci=pct_ci([qwk(y_c[i], pc[i]) for i in sl_c]), patient_ci=pct_ci([qwk(y_c[i], pc[i]) for i in cl_c])),
            matched20=dict(n=446, mean=float(m20.mean()), sd1=float(m20.std(ddof=1)), slide_ci=m20_boot(sl_c), patient_ci=m20_boot(cl_c)),
            full=dict(n=544, qwk=qwk(y_f, pfull), slide_ci=pct_ci([qwk(y_f[i], pfull[i]) for i in sl_f]), patient_ci=pct_ci([qwk(y_f[i], pfull[i]) for i in cl_f])),
            benign_isup0=int((pb == 0).sum()))

    site_err = {}
    for agg in AGG:
        d = pf[pf.aggregator == agg]
        Pc = np.zeros((5, 426, 6)); Pb = np.zeros((5, 118, 6))
        for k in range(5):
            dk = d[d.fold == k].copy()
            dk.index = dk[pf_key.name].astype(str).to_numpy(dtype=object)
            assert len(dk) == 544, (agg, k, len(dk))
            Pc[k] = dk.loc[key_c, pcols].to_numpy(float); Pb[k] = dk.loc[key_b, pcols].to_numpy(float)
            assert np.array_equal(dk.loc[key_c, "true_isup"].to_numpy(int), y_c) and (dk.loc[key_b, "true_isup"].to_numpy(int) == 0).all()
        Ec, Eb = Pc.mean(0), Pb.mean(0)
        out = {"R1": composition(Ec.argmax(1), Eb.argmax(1)), "R2": composition(e_isup(Ec), e_isup(Eb))}
        # per fold model
        fm = dict(cancer_R1=[qwk(y_c, Pc[k].argmax(1)) for k in range(5)], cancer_R2=[qwk(y_c, e_isup(Pc[k])) for k in range(5)],
                  full_R2=[qwk(y_f, np.concatenate([e_isup(Pc[k]), e_isup(Pb[k])])) for k in range(5)])
        out["fold_models"] = {k: dict(values=v, mean=float(np.mean(v)), sd1=float(np.std(v, ddof=1))) for k, v in fm.items()}
        # cross-check against R1_01's own summary
        s = summ.loc[agg]
        for name, got, want in [("ens_cancer_R1", out["R1"]["cancer_only"]["qwk"], s.ens_cancer_R1), ("ens_cancer_R2", out["R2"]["cancer_only"]["qwk"], s.ens_cancer_R2),
                                ("ens_full_R1", out["R1"]["full"]["qwk"], s.ens_full_R1), ("ens_full_R2", out["R2"]["full"]["qwk"], s.ens_full_R2),
                                ("folds_full_R2_mean", out["fold_models"]["full_R2"]["mean"], s.folds_full_R2_mean), ("folds_cancer_R1_sd", out["fold_models"]["cancer_R1"]["sd1"], s.folds_cancer_R1_sd),
                                ("benign_isup0_R2", out["R2"]["benign_isup0"], s.benign_isup0_R2)]:
            G.check(f"{agg} {name} = R1_01 summary_table", got, want, 1e-6)
        # signed error (R2 ensemble, cancer slides) and site structure
        err = e_isup(Ec) - y_c
        per_site = {st: dict(n=int((site_c == st).sum()), mean_signed_error=float(err[site_c == st].mean())) for st in sites8}
        site_err[agg] = np.array([per_site[st]["mean_signed_error"] for st in sites8])
        out["signed_error"] = dict(mean=float(err.mean()), frac_over=float((err > 0).mean()), frac_under=float((err < 0).mean()),
                                   frac_abs_ge2=float((np.abs(err) >= 2).mean()), pred_isup5_frac=float((e_isup(Ec) == 5).mean()),
                                   sites_ge8=per_site, n_sites_positive=int(sum(v["mean_signed_error"] > 0 for v in per_site.values())),
                                   site_min=float(site_err[agg].min()), site_max=float(site_err[agg].max()))
        # attention concentration vs error: fold-model rows (R1 per fold model) and slide level (ensemble R2)
        a = att[att.aggregator == agg].copy()
        a["err_R1"] = a["pred_R1_fold_model"] - a["true_isup"]
        rho_fm = stats.spearmanr(a["max_attn"], a["err_R1"]); rho_ent = stats.spearmanr(a["entropy_norm"], a["err_R1"])
        slide_att = a.groupby(att_key)["max_attn"].mean().reindex(key_c).to_numpy()
        rho_sl = stats.spearmanr(slide_att, err)
        out["attention_vs_error"] = dict(n_rows=int(len(a)), spearman_maxattn_err_foldmodels=[float(rho_fm.statistic), float(rho_fm.pvalue)],
                                         spearman_entropy_err_foldmodels=[float(rho_ent.statistic), float(rho_ent.pvalue)],
                                         spearman_slide_mean_maxattn_vs_ensemble_err=[float(rho_sl.statistic), float(rho_sl.pvalue)],
                                         median_max_attn_dx=float(a["max_attn"].median()), frac_max_attn_ge_099_dx=float((a["max_attn"] >= 0.99).mean()))
        out["panda_fold_mean_qwk"] = float(np.mean(t42["table4"][f"UNI/{agg}"]["fold_qwk"]))
        res["configs"][agg] = out
    # RetNet gates against Table 9
    r = res["configs"]["RetNet"]
    for name, got, want in [("RetNet R2 cancer-only", r["R2"]["cancer_only"]["qwk"], 0.5172), ("RetNet R2 matched-20 mean", r["R2"]["matched20"]["mean"], 0.5642),
                            ("RetNet R2 full", r["R2"]["full"]["qwk"], 0.6381), ("RetNet R1 cancer-only", r["R1"]["cancer_only"]["qwk"], 0.4712),
                            ("RetNet R1 matched-20 mean", r["R1"]["matched20"]["mean"], 0.5231), ("RetNet R1 full", r["R1"]["full"]["qwk"], 0.6029)]:
        G.check(name, got, want, 5e-5)
    t9 = t42["table9"]["R2 observed"]
    for comp in ["cancer_only", "matched20", "full"]:
        for ci in ["slide_ci", "patient_ci"]:
            for j, side in enumerate(["lo", "hi"]):
                G.check(f"RetNet R2 {comp} {ci} {side} = table9", r["R2"][comp][ci][j], t9[comp][ci][j], 5e-3)
    G.check("RetNet R2 matched-20 SD = table9", r["R2"]["matched20"]["sd1"], t9["matched20"]["sd1"], 5e-4)
    # rank comparison PANDA vs TCGA (six UNI v1 configurations; exploratory, H4 needs all twelve cells)
    panda = np.array([res["configs"][a]["panda_fold_mean_qwk"] for a in AGG]); tcga = np.array([res["configs"][a]["R2"]["cancer_only"]["qwk"] for a in AGG])
    tcga_full = np.array([res["configs"][a]["R2"]["full"]["qwk"] for a in AGG])
    kt = stats.kendalltau(panda, tcga); sp = stats.spearmanr(panda, tcga); kt_f = stats.kendalltau(panda, tcga_full)
    res["rank_comparison_uni"] = dict(aggregators=AGG, panda_fold_mean=panda.tolist(), tcga_cancer_R2=tcga.tolist(), tcga_full_R2=tcga_full.tolist(),
                                      panda_rank=(np.argsort(-panda).argsort() + 1).tolist(), tcga_rank=(np.argsort(-tcga).argsort() + 1).tolist(),
                                      kendall_tau_cancer=[float(kt.statistic), float(kt.pvalue)], spearman_cancer=[float(sp.statistic), float(sp.pvalue)],
                                      kendall_tau_full=[float(kt_f.statistic), float(kt_f.pvalue)])
    # site pattern across configurations
    ref = site_err["RetNet"]
    res["site_pattern"] = {a: dict(n_sites_positive=res["configs"][a]["signed_error"]["n_sites_positive"], n_sites=len(sites8),
                                   spearman_vs_retnet_sites=float(stats.spearmanr(site_err[a], ref).statistic) if a != "RetNet" else 1.0) for a in AGG}
    # bag subsampling, K sweep, best vs last
    bag = pd.read_csv(T_DIR / "bag_subsampling" / "summary_mean_over_draws.csv")
    ksw = pd.read_csv(T_DIR / "inference_K" / "summary.csv")
    oof = json.loads((R1_DIR / "panda_oof_seed42" / "summary.json").read_text(encoding="utf-8"))
    bl = []
    for k, cfgs in oof["folds"].items():
        for agg, v in cfgs.items():
            bl.append(dict(fold=int(k), aggregator=agg, best=v["qwk_best"], last=v["qwk_last"], diff=v["best_minus_last"], best_epoch=v["best_epoch"], last_epoch=v["last_epoch"],
                           agree_best_vs_published=v["agree_best_vs_published"]))
    bl = pd.DataFrame(bl)
    anomalies = bl[bl["last"] < 0.5]
    ok = bl[bl["last"] >= 0.5]
    res["bag_subsampling"] = bag.to_dict(orient="records")
    res["k_sweep"] = ksw.to_dict(orient="records")
    res["best_vs_last"] = dict(rows=bl.to_dict(orient="records"), n_fold_models=int(len(bl)), anomalies=anomalies.to_dict(orient="records"),
                               diff_mean_excl_anomalies=float(ok["diff"].mean()), diff_min=float(ok["diff"].min()), diff_max=float(ok["diff"].max()),
                               diff_median=float(ok["diff"].median()), per_config_mean=ok.groupby("aggregator")["diff"].mean().round(4).to_dict(),
                               min_agree_best_vs_published=float(bl["agree_best_vs_published"].min()))
    res["gates"] = [dict(status=s, name=n, got=g, want=w, tol=t) for s, n, g, w, t in G.rows]
    write_json(OUT_JSON, res)

    # ----------------------------------------------------------------- report
    say("# R1_01: TCGA-PRAD zero-shot evaluation of the six UNI v1 configurations (seed-42 checkpoints)\n")
    say("## Gates")
    for s, n, g, w, t in G.rows:
        if s == "FAIL" or "RetNet" in n:
            say(f"- {s}: {n}: {g:.6f} (expected {w}, tol {t})")
    say(f"- summary_table.csv cross-checks: {sum(1 for x in G.rows if 'summary_table' in x[1] and x[0] == 'PASS')} / {sum(1 for x in G.rows if 'summary_table' in x[1])} PASS\n")
    say("## Table 9 rows (R2 = round E[ISUP] at T = 1, five-fold ensemble); CIs: slide bootstrap [patient-cluster bootstrap]")
    say("| aggregator | cancer-only (426) | matched-20 (446), mean +/- SD | full (544) | benign -> ISUP 0 | PANDA fold-mean |")
    say("|---|---|---|---|---|---|")
    for a in AGG:
        c = res["configs"][a]["R2"]
        say(f"| {a} | {c['cancer_only']['qwk']:.4f} [{c['cancer_only']['slide_ci'][0]:.3f}, {c['cancer_only']['slide_ci'][1]:.3f}] [{c['cancer_only']['patient_ci'][0]:.3f}, {c['cancer_only']['patient_ci'][1]:.3f}] "
            f"| {c['matched20']['mean']:.4f} +/- {c['matched20']['sd1']:.4f} [{c['matched20']['slide_ci'][0]:.3f}, {c['matched20']['slide_ci'][1]:.3f}] "
            f"| {c['full']['qwk']:.4f} [{c['full']['slide_ci'][0]:.3f}, {c['full']['slide_ci'][1]:.3f}] [{c['full']['patient_ci'][0]:.3f}, {c['full']['patient_ci'][1]:.3f}] "
            f"| {c['benign_isup0']} / 118 | {res['configs'][a]['panda_fold_mean_qwk']:.4f} |")
    say("\n## LaTeX rows for Table 9 (format of the existing RetNet row)")
    for a in AGG:
        c = res["configs"][a]["R2"]
        lab = {"ABMIL": "ABMIL", "DualBranch": "DualBranch", "SpatialMult": "SpatialMult", "SpatialAdd": "SpatialAdd", "RetNet": "RetNet", "SpatialMultRetNet": "SpatialMultRetNet"}[a]
        say(f"             & {lab:<17s} & {c['cancer_only']['qwk']:.4f} & ${c['matched20']['mean']:.4f} \\pm {c['matched20']['sd1']:.4f}$ & {c['full']['qwk']:.4f} \\\\")
        say(f"             & {'':<17s} & {{\\scriptsize $[{c['cancer_only']['slide_ci'][0]:.3f},\\,{c['cancer_only']['slide_ci'][1]:.3f}]$}} & "
            f"{{\\scriptsize $[{c['matched20']['slide_ci'][0]:.3f},\\,{c['matched20']['slide_ci'][1]:.3f}]$}} & {{\\scriptsize $[{c['full']['slide_ci'][0]:.3f},\\,{c['full']['slide_ci'][1]:.3f}]$}} \\\\")
    say("\n## R1 (argmax) ensemble, per-fold-model statistics, signed error")
    say("| aggregator | R1 cancer | R1 full | fold-model cancer R2 mean +/- SD | fold-model full R2 mean +/- SD | mean signed error (R2) | over / under / >=2 | pred ISUP 5 |")
    say("|---|---|---|---|---|---|---|---|")
    for a in AGG:
        o = res["configs"][a]; f = o["fold_models"]; e = o["signed_error"]
        say(f"| {a} | {o['R1']['cancer_only']['qwk']:.4f} | {o['R1']['full']['qwk']:.4f} | {f['cancer_R2']['mean']:.4f} +/- {f['cancer_R2']['sd1']:.4f} | {f['full_R2']['mean']:.4f} +/- {f['full_R2']['sd1']:.4f} "
            f"| {e['mean']:+.3f} | {e['frac_over']:.1%} / {e['frac_under']:.1%} / {e['frac_abs_ge2']:.1%} | {e['pred_isup5_frac']:.1%} |")
    rc = res["rank_comparison_uni"]
    say(f"\n## PANDA rank vs TCGA rank (six UNI v1 configurations): Kendall tau = {rc['kendall_tau_cancer'][0]:+.3f} (p = {rc['kendall_tau_cancer'][1]:.3f}); "
        f"Spearman = {rc['spearman_cancer'][0]:+.3f}; tau on the full cohort = {rc['kendall_tau_full'][0]:+.3f}")
    say("| aggregator | PANDA fold-mean | PANDA rank | TCGA cancer R2 | TCGA rank |")
    say("|---|---|---|---|---|")
    for i, a in enumerate(AGG):
        say(f"| {a} | {rc['panda_fold_mean'][i]:.4f} | {rc['panda_rank'][i]} | {rc['tcga_cancer_R2'][i]:.4f} | {rc['tcga_rank'][i]} |")
    say(f"\n## Site pattern (sites with >= 8 cancer slides: {len(sites8)})")
    for a in AGG:
        sp_ = res["site_pattern"][a]; e = res["configs"][a]["signed_error"]
        say(f"- {a}: mean signed error positive at {sp_['n_sites_positive']} of {sp_['n_sites']} sites (range {e['site_min']:+.2f} to {e['site_max']:+.2f}); Spearman of site means vs RetNet {sp_['spearman_vs_retnet_sites']:+.2f}")
    say("\n## Attention concentration vs error (TCGA DX)")
    for a in AGG:
        v = res["configs"][a]["attention_vs_error"]
        say(f"- {a}: median rank-1 weight {v['median_max_attn_dx']:.4f}; >= 0.99 in {v['frac_max_attn_ge_099_dx']:.2%} of fold-model x slide rows; Spearman(rank-1 weight, signed error) "
            f"fold models {v['spearman_maxattn_err_foldmodels'][0]:+.3f} (p {v['spearman_maxattn_err_foldmodels'][1]:.2g}), slide level vs ensemble error {v['spearman_slide_mean_maxattn_vs_ensemble_err'][0]:+.3f} "
            f"(p {v['spearman_slide_mean_maxattn_vs_ensemble_err'][1]:.2g}); Spearman(normalised entropy, error) {v['spearman_entropy_err_foldmodels'][0]:+.3f}")
    say("\n## Bag subsampling (cancer slides, R2, mean over 5 draws): QWK and mean signed error per bag size")
    say("| aggregator | " + " | ".join(str(b) for b in bag["bag_size"].unique()) + " |")
    say("|---|" + "---|" * bag["bag_size"].nunique())
    for a in AGG:
        d = bag[bag.aggregator == a]
        say(f"| {a} QWK | " + " | ".join(f"{x:.3f}" for x in d["cancer_qwk_R2_mean"]) + " |")
        say(f"| {a} signed error | " + " | ".join(f"{x:+.2f}" for x in d["cancer_signed_error_R2_mean"]) + " |")
    say("\n## Inference-time top-K sweep (ensemble, R2): cancer QWK / mean signed error / full QWK")
    say("| aggregator | " + " | ".join(f"K = {k}" for k in sorted(ksw["K"].unique())) + " |")
    say("|---|" + "---|" * ksw["K"].nunique())
    for a in ksw["aggregator"].unique():
        d = ksw[ksw.aggregator == a].sort_values("K")
        say(f"| {a} | " + " | ".join(f"{r.cancer_qwk_R2:.3f} / {r.cancer_signed_error_R2:+.2f} / {r.full_qwk_R2:.3f}" for r in d.itertuples()) + " |")
    bv = res["best_vs_last"]
    say(f"\n## Best-epoch vs last-epoch weights on PANDA (out of fold, seed 42): {len(ok)} of {bv['n_fold_models']} fold models (anomalies excluded: "
        f"{[(x['aggregator'], x['fold'], round(x['last'], 4)) for x in bv['anomalies']]}); best - last QWK mean {bv['diff_mean_excl_anomalies']:.4f}, median {bv['diff_median']:.4f}, "
        f"range {bv['diff_min']:.4f} to {bv['diff_max']:.4f}; per configuration {bv['per_config_mean']}; min agreement of best-epoch predictions with the published files {bv['min_agree_best_vs_published']:.4f}")
    OUT_MD.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT_JSON.name}, {OUT_MD.name}; gates failed: {G.failed}")
    sys.exit(1 if G.failed else 0)


if __name__ == "__main__":
    main()
