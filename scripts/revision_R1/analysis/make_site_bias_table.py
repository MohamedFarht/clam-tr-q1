"""make_site_bias_table.py -- per-site error structure on TCGA-PRAD (reviewer #2 comment 11, reviewer #3 point 3)
(NCA R1, 2026-10-30).

Recomputes (does not copy) the ia02 Section C analysis for the 426 cancer Diagnostic Slides under the primary rule R2
(slide-level E[ISUP] at T = 1). Site = second segment of the TCGA barcode (tissue source site).
Per site with n >= 4 slides (plus one pooled row for the sites with n <= 3, and an all-slides row):
  n slides, n patients, mean signed error (pred - ref; positive = over-grading) with a percentile bootstrap 95% CI,
  QWK with a percentile bootstrap 95% CI (resamples where QWK is undefined -- reference and prediction both constant and
  equal -- are dropped and counted), predicted-ISUP-5 share, reference-ISUP-5 share, reference-label SD (ddof = 0, as
  ia02), exploratory flag n < 8.  Bootstrap: B = 2000 slide resamples within the site, numpy default_rng(42).
  NOTE: ia02 used a normal-approximation CI for the signed error and 1000 resamples for QWK; the percentile bootstrap
  here is the revision's stated method, so the CIs differ slightly from ia02 while the point estimates are identical.
Heterogeneity (sites with n >= 8, the inference set): permutation test of the slide-weighted between-site variance of
  the signed error (10,000 label permutations, default_rng(42)); Kruskal-Wallis on the signed errors; the same tests on
  all n >= 4 sites as a sensitivity. Spearman(site QWK, site label SD) on the n >= 4 and n >= 8 sets.
Gates : cancer-only R2 QWK 0.5172, overall mean signed error +0.836 (ia02), 19 sites with n >= 4 and 15 with n >= 8,
        per-site point QWKs identical to ia02_results.json (deterministic cross-check).
Outputs: site_bias_results.json, site_bias_report.md (this folder); ../manuscript/tables/tab10_site_bias.tex.
         The forest plot is drawn from the JSON by ../manuscript/figures_new/make_fig6_site_bias_forest.py.
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from b1_common import ANALYSIS, IA, TABLES, Gates, e_isup, load_tcga, pct_ci, qwk, write_json  # noqa: E402

OUT_JSON = ANALYSIS / "site_bias_results.json"
OUT_MD = ANALYSIS / "site_bias_report.md"
OUT_TEX = TABLES / "tab10_site_bias.tex"
B = 2000
N_PERM = 10000
report = []


def say(s=""):
    print(s)
    report.append(s)


def safe_qwk(y, p):
    if len(set(y.tolist())) == 1 and len(set(p.tolist())) == 1:
        return float("nan")                 # 0/0: undefined
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return qwk(y, p)


def site_stats(y, p, pats, rng, label):
    n = len(y)
    err = p - y
    idx = [rng.integers(0, n, n) for _ in range(B)]
    bq = np.array([safe_qwk(y[i], p[i]) for i in idx])
    be = np.array([err[i].mean() for i in idx])
    return dict(site=label, n=int(n), n_patients=int(len(set(pats.tolist()))), bias=float(err.mean()), bias_ci=pct_ci(be),
                qwk=safe_qwk(y, p), qwk_ci=pct_ci(bq) if np.isfinite(bq).any() else [float("nan")] * 2,
                qwk_boot_undefined=int(np.sum(~np.isfinite(bq))), pred5=float(np.mean(p == 5)), true5=float(np.mean(y == 5)),
                label_sd=float(y.std()), exploratory=bool(n < 8), few_patients=bool(n >= 8 and len(set(pats.tolist())) < 8),
                over_graded=float(np.mean(err > 0)), exact=float(np.mean(err == 0)), under_graded=float(np.mean(err < 0)))


def between_var(sv, ev, sites):
    ms = np.array([ev[sv == s].mean() for s in sites])
    ns = np.array([(sv == s).sum() for s in sites])
    return float((ns * (ms - ev.mean()) ** 2).sum() / ns.sum())


def heterogeneity(site, err, sites, rng):
    m = np.isin(site, sites)
    sv, ev = site[m], err[m]
    obs = between_var(sv, ev, sites)
    perm = np.array([between_var(sv, rng.permutation(ev), sites) for _ in range(N_PERM)])
    kw = stats.kruskal(*[ev[sv == s] for s in sites])
    return dict(n_sites=len(sites), n_slides=int(m.sum()), between_var=obs, perm_p=float((np.sum(perm >= obs - 1e-15) + 1) / (N_PERM + 1)),
                n_perm=N_PERM, kw_H=float(kw.statistic), kw_p=float(kw.pvalue))


def tex_signed(x, d=2):
    return f"${'+' if x >= 0 else '-'}{abs(x):.{d}f}$"


def tex_ci(ci, d=2, signed=False):
    if not all(np.isfinite(ci)):
        return "--"
    f = (lambda v: f"{'+' if v >= 0 else '-'}{abs(v):.{d}f}") if signed else (lambda v: f"{v:.{d}f}")
    return f"$[{f(ci[0])},\\,{f(ci[1])}]$"


def tex_p(p):
    """p-value with its relation symbol, for use inside math mode: '< 0.0001' or '= 0.0123'."""
    return "< 0.0001" if p < 0.0001 else f"= {p:.4f}"


def tex_q(x, d=2):
    return f"${x:.{d}f}$"


def main():
    D = load_tcga()
    G = Gates()
    y, p, site, pats = D["y_c"], e_isup(D["P_c"]), D["site_c"], D["pat_c"]
    err = p - y
    say("# Per-site error structure on TCGA-PRAD (R2, cancer slides)\n")
    G.check("R2 cancer-only QWK", qwk(y, p), 0.5172, 5e-5)
    G.check("overall mean signed error (ia02 +0.836)", err.mean(), 0.836, 5e-4)
    counts = {s: int((site == s).sum()) for s in sorted(set(site.tolist()))}
    big4 = sorted([s for s, c in counts.items() if c >= 4], key=lambda s: (-counts[s], s))
    big8 = [s for s in big4 if counts[s] >= 8]
    small = sorted([s for s, c in counts.items() if c < 4], key=lambda s: (-counts[s], s))
    G.check("number of sites with n >= 4", len(big4), 19, 0)
    G.check("number of sites with n >= 8", len(big8), 15, 0)
    ia = {r["site"]: r for r in json.loads((IA / "ia02_results.json").read_text(encoding="utf-8"))["per_site"]}
    G.check("max |site QWK - ia02 site QWK| over the 19 sites", max(abs(safe_qwk(y[site == s], p[site == s]) - ia[s]["qwk"]) for s in big4), 0.0, 1e-9)
    say("## Gates")
    for r in G.rows:
        say(f"- {r['status']}: {r['name']}: {r['got']:.6f} (expected {r['want']})")
    if not G.all_pass():
        write_json(OUT_JSON, dict(gates=G.rows))
        raise SystemExit("gate failure")

    rng = np.random.default_rng(42)
    rows = [site_stats(y[site == s], p[site == s], pats[site == s], rng, s) for s in big4]
    ms = np.isin(site, small)
    pooled = site_stats(y[ms], p[ms], pats[ms], rng, f"{len(small)} sites with n <= 3 (pooled)")
    pooled["exploratory"] = True
    pooled["sites"] = small
    overall = site_stats(y, p, pats, rng, "All cancer slides")
    overall["exploratory"] = False
    rng_h = np.random.default_rng(42)
    het8 = heterogeneity(site, err, big8, rng_h)
    het4 = heterogeneity(site, err, big4, rng_h)
    # patient-level sensitivity: unit = patient (mean of its slide errors); sites with >= 8 patients
    upat = sorted(set(pats.tolist()))
    pat_site = np.array([site[pats == u][0] for u in upat])
    assert all(len(set(site[pats == u].tolist())) == 1 for u in upat), "patients must be nested in sites"
    pat_err = np.array([err[pats == u].mean() for u in upat])
    pat_counts = {s: int((pat_site == s).sum()) for s in set(pat_site.tolist())}
    big8p = sorted([s for s, c in pat_counts.items() if c >= 8], key=lambda s: (-pat_counts[s], s))
    het8p = heterogeneity(pat_site, pat_err, big8p, rng_h)
    het8p["sites"] = big8p
    q4 = np.array([r["qwk"] for r in rows])
    sd4 = np.array([r["label_sd"] for r in rows])
    keep8 = np.array([r["n"] >= 8 for r in rows])
    rho4 = stats.spearmanr(q4, sd4)
    rho8 = stats.spearmanr(q4[keep8], sd4[keep8])
    n_pos8 = sum(1 for r in rows if r["n"] >= 8 and r["bias_ci"][0] > 0)
    n_pos4 = sum(1 for r in rows if r["bias_ci"][0] > 0)
    res = dict(gates=G.rows, rule="R2 slide-level E[ISUP], T = 1", B=B, sites=rows, pooled_small_sites=pooled, overall=overall,
               heterogeneity_n_ge_8=het8, heterogeneity_n_ge_4=het4, heterogeneity_patient_level_ge_8_patients=het8p,
               spearman_qwk_vs_label_sd_n_ge_4=dict(rho=float(rho4.statistic), p=float(rho4.pvalue), n_sites=int(len(q4))),
               spearman_qwk_vs_label_sd_n_ge_8=dict(rho=float(rho8.statistic), p=float(rho8.pvalue), n_sites=int(keep8.sum())),
               n_sites_ge8_bias_ci_above_0=n_pos8, n_sites_ge4_bias_ci_above_0=n_pos4,
               site_counts_all=counts)

    say("\n## Per-site table (sorted by n; dagger = exploratory, n < 8)")
    say("| site | n | patients | mean signed error | 95% CI | QWK | 95% CI | undefined boot | pred ISUP5 | ref ISUP5 | label SD |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows + [pooled, overall]:
        say(f"| {r['site']}{' (expl.)' if r['exploratory'] else ''} | {r['n']} | {r['n_patients']} | {r['bias']:+.3f} | [{r['bias_ci'][0]:+.3f}, {r['bias_ci'][1]:+.3f}] | "
            f"{r['qwk']:.3f} | [{r['qwk_ci'][0]:.3f}, {r['qwk_ci'][1]:.3f}] | {r['qwk_boot_undefined']} | {r['pred5']:.1%} | {r['true5']:.1%} | {r['label_sd']:.3f} |")
    say(f"\nPooled small sites: {', '.join(f'{s} ({counts[s]})' for s in small)}.")
    say(f"\nHeterogeneity of the signed error, sites with n >= 8 ({het8['n_sites']} sites, {het8['n_slides']} slides): weighted between-site variance "
        f"{het8['between_var']:.4f}, permutation p = {het8['perm_p']:.4f} ({N_PERM} permutations); Kruskal-Wallis H = {het8['kw_H']:.2f}, p = {het8['kw_p']:.2e}.")
    say(f"Sensitivity, all sites with n >= 4 ({het4['n_sites']} sites, {het4['n_slides']} slides): permutation p = {het4['perm_p']:.4f}; Kruskal-Wallis H = {het4['kw_H']:.2f}, p = {het4['kw_p']:.2e}.")
    say(f"Sensitivity, patient-level units (patient signed error = mean over its slides), sites with >= 8 patients ({het8p['n_sites']} sites, "
        f"{het8p['n_slides']} patients: {', '.join(big8p)}): permutation p = {het8p['perm_p']:.4f}; Kruskal-Wallis H = {het8p['kw_H']:.2f}, p = {het8p['kw_p']:.2e}.")
    fp_sites = [f"{r['site']} ({r['n']} slides / {r['n_patients']} patient{'s' if r['n_patients'] > 1 else ''})" for r in rows if r["few_patients"]]
    say(f"Sites with >= 8 slides but < 8 patients (slide-level CIs understate uncertainty): {', '.join(fp_sites)}.")
    say(f"Spearman(site QWK, site label SD): n >= 4 sites rho = {rho4.statistic:.3f} (p = {rho4.pvalue:.2e}, {len(q4)} sites); n >= 8 sites rho = {rho8.statistic:.3f} (p = {rho8.pvalue:.2e}, {int(keep8.sum())} sites).")
    say(f"Sites whose signed-error CI lies entirely above 0: {n_pos8} of {len(big8)} inference sites (n >= 8); {n_pos4} of {len(big4)} sites with n >= 4.")
    least = min((r for r in rows if r["n"] >= 8), key=lambda r: r["bias"])
    most = max((r for r in rows if r["n"] >= 8), key=lambda r: r["bias"])
    say(f"Least biased inference site: {least['site']} (n = {least['n']}, {least['bias']:+.3f}); most biased: {most['site']} (n = {most['n']}, {most['bias']:+.3f}).")
    hi = next(r for r in rows if r["site"] == "HI")
    say(f"Site HI (n = {hi['n']}): QWK {hi['qwk']:.3f}, 95% CI [{hi['qwk_ci'][0]:.3f}, {hi['qwk_ci'][1]:.3f}] -- not interpretable at this n.")

    # -------------------------------- LaTeX --------------------------------
    lines = [
        "%% SOURCE: revision_R1/analysis/make_site_bias_table.py -> revision_R1/analysis/site_bias_results.json (2026-10-30).",
        "%% Requires booktabs; all numbers are generated, do not edit by hand.",
        "\\begin{table}[!t]",
        "\\centering",
        ("\\caption{Per-site error structure on the TCGA-PRAD cancer Diagnostic Slides under the primary rule R2 "
         "(slide-level $E[\\mathrm{ISUP}]$ at $T = 1$), sorted by the number of slides per tissue source site. "
         "Mean signed error is predicted minus reference ISUP (positive values indicate over-grading). "
         f"All intervals are percentile bootstrap $95\\%$ confidence intervals over slides within the site ($B = 2{{,}}000$, seed 42); "
         "QWK resamples in which reference and prediction are both constant are undefined and were dropped. "
         "Label SD is the standard deviation of the reference grades within the site. "
         "Sites with fewer than eight slides (\\textsuperscript{\\dag}) are exploratory and excluded from inference; "
         "sites marked \\textsuperscript{\\ddag} have at least eight slides but fewer than eight patients, so their slide-level "
         "intervals understate the uncertainty. "
         f"Across the {het8['n_sites']} sites with $n \\geq 8$ ({het8['n_slides']} slides) the signed error is heterogeneous "
         f"(permutation test of the slide-weighted between-site variance, $p {tex_p(het8['perm_p'])}$, {N_PERM:,} permutations; "
         f"Kruskal--Wallis $H = {het8['kw_H']:.2f}$, $p {tex_p(het8['kw_p'])}$; with patients as units, {het8p['n_sites']} sites with "
         f"$\\geq 8$ patients, permutation $p {tex_p(het8p['perm_p'])}$), yet the interval lies entirely above zero at "
         f"{n_pos8} of these {len(big8)} sites. Per-site QWK tracks the label spread rather than accuracy: across the {len(q4)} sites with "
         f"$n \\geq 4$, Spearman $\\rho$(QWK, label SD) $= {rho4.statistic:.2f}$ ($p {tex_p(rho4.pvalue)}$).}}"),
        "\\label{tab:site-bias}",
        "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lrrcccccc}",
        "\\toprule",
        "Site & Slides & Patients & \\makecell{Mean signed\\\\error} & $95\\%$ CI & QWK & $95\\%$ CI & \\makecell{Pred./ref.\\\\ISUP 5 (\\%)} & \\makecell{Label\\\\SD} \\\\",
        "\\midrule",
    ]
    for r in rows:
        name = r["site"] + ("\\textsuperscript{\\dag}" if r["exploratory"] else "") + ("\\textsuperscript{\\ddag}" if r["few_patients"] else "")
        lines.append(f"{name} & {r['n']} & {r['n_patients']} & {tex_signed(r['bias'])} & {tex_ci(r['bias_ci'], signed=True)} & {tex_q(r['qwk'])} & {tex_ci(r['qwk_ci'])} & "
                     f"{100 * r['pred5']:.0f} / {100 * r['true5']:.0f} & {r['label_sd']:.2f} \\\\")
    lines.append("\\midrule")
    lines.append(f"{len(small)} sites, $n \\leq 3$ each\\textsuperscript{{\\dag}} & {pooled['n']} & {pooled['n_patients']} & {tex_signed(pooled['bias'])} & {tex_ci(pooled['bias_ci'], signed=True)} & "
                 f"{tex_q(pooled['qwk'])} & {tex_ci(pooled['qwk_ci'])} & {100 * pooled['pred5']:.0f} / {100 * pooled['true5']:.0f} & {pooled['label_sd']:.2f} \\\\")
    lines.append(f"All cancer slides & {overall['n']} & {overall['n_patients']} & {tex_signed(overall['bias'])} & {tex_ci(overall['bias_ci'], signed=True)} & "
                 f"{tex_q(overall['qwk'])} & {tex_ci(overall['qwk_ci'])} & {100 * overall['pred5']:.0f} / {100 * overall['true5']:.0f} & {overall['label_sd']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    TABLES.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(lines), encoding="utf-8")
    write_json(OUT_JSON, res)
    OUT_MD.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON.name}, {OUT_MD.name}, {OUT_TEX.name}")


if __name__ == "__main__":
    main()
