"""ia02_tcga_external_analysis.py -- INDEPENDENT re-analysis of the TCGA-PRAD external-validation artefacts
(NCA R1 audit, 2026-10-30). Inputs are the raw per-slide ensemble softmax files written by the Phase-2/3 notebooks:
    G:/My Drive/CLAM_TR_Results/TCGA_PRAD/predictions_20x.csv         (426 cancer Diagnostic Slides)
    G:/My Drive/CLAM_TR_Results/TCGA_PRAD/predictions_20x_benign.csv  (118 benign Tissue Slides)
Nothing here is reused from scripts/audit_*.py except the published decision-rule definitions (S8 of the supplement).

Outputs (same folder): ia02_results.json, ia02_report.md
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

sys.stdout.reconfigure(encoding="utf-8")
T = Path("G:/My Drive/CLAM_TR_Results/TCGA_PRAD")
OUT = Path(__file__).resolve().parent
LABELS = list(range(6))
CLS = np.arange(6)
RNG = np.random.default_rng(20261030)
report = []
res = {}


def say(s=""):
    print(s)
    report.append(s)


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic", labels=LABELS)


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    ids = np.array([r["slide_id"] for r in rows])
    y = np.array([int(r["true_isup"]) for r in rows])
    pred = np.array([int(r["pred_isup"]) for r in rows])
    P = np.array([[float(r[f"prob_isup_{i}"]) for i in range(6)] for r in rows])
    return ids, y, pred, P


def e_isup(P, T_=1.0):
    z = np.log(np.clip(P, 1e-10, 1)) / T_
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return np.clip(np.round((p * CLS).sum(1)).astype(int), 0, 5)


def temp_scale(P, T_):
    z = np.log(np.clip(P, 1e-10, 1)) / T_
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


ids_c, y_c, arg_c, P_c = load(T / "predictions_20x.csv")
ids_b, y_b, arg_b, P_b = load(T / "predictions_20x_benign.csv")
assert np.array_equal(arg_c, P_c.argmax(1)) and np.array_equal(arg_b, P_b.argmax(1))
assert (y_b == 0).all()
say("# ia02 -- independent TCGA-PRAD external-validation re-analysis\n")
say(f"Loaded {len(y_c)} cancer slides (true ISUP distribution {dict(sorted(Counter(y_c.tolist()).items()))}) and {len(y_b)} benign slides (all true ISUP 0).")

# ----------------------------------------------------------------------------------------------
# A. Reproduce the headline numbers under R1 / R2 and the three compositions
# ----------------------------------------------------------------------------------------------
r2_c, r2_b = e_isup(P_c), e_isup(P_b)
y_full = np.concatenate([y_c, y_b])


def random20(pred_c, pred_b, seeds=range(1, 21)):
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        i = rng.choice(len(y_b), 20, replace=False)
        out.append(qwk(np.concatenate([y_c, y_b[i]]), np.concatenate([pred_c, pred_b[i]])))
    return float(np.mean(out)), float(np.std(out)), float(np.std(out, ddof=1))


say("\n## A. Headline reproduction")
say("| rule | cancer-only (n=426) | full cohort (n=544) | random-20 benign (mean +/- sd0, sd1 over 20 seeds) |")
say("|---|---|---|---|")
for name, pc, pb in [("R1 slide argmax", arg_c, arg_b), ("R2 slide E[ISUP] T=1 (primary)", r2_c, r2_b)]:
    m, s0, s1 = random20(pc, pb)
    res[name] = dict(cancer_only=qwk(y_c, pc), full=qwk(y_full, np.concatenate([pc, pb])), r20=[m, s0, s1])
    say(f"| {name} | {res[name]['cancer_only']:.4f} | {res[name]['full']:.4f} | {m:.4f} +/- {s0:.4f}, {s1:.4f} |")
say("(Submitted: R1 0.6029 / 0.5231+/-0.0111; R2 0.5172 / 0.6381 / 0.5642+/-0.0063.)")

# bootstrap CI for the R2 numbers (slides)
B = 2000


def boot_ci(y, p):
    v = [qwk(y[i], p[i]) for i in RNG.integers(0, len(y), (B, len(y)))]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


say(f"R2 bootstrap CI95: cancer-only {boot_ci(y_c, r2_c)}, full cohort {boot_ci(y_full, np.concatenate([r2_c, r2_b]))}")

# ----------------------------------------------------------------------------------------------
# B. Where is the error? Cancer-side over-grading vs benign-side
# ----------------------------------------------------------------------------------------------
say("\n## B. Error structure on the cancer slides (R2)")
cm = confusion_matrix(y_c, r2_c, labels=LABELS)
say("Confusion matrix (rows = true ISUP 0..5, cols = predicted):")
for i in range(6):
    say(f"  true {i}: {cm[i].tolist()}  (n={cm[i].sum()})")
err = r2_c - y_c
say(f"Mean signed error (pred - true) = {err.mean():+.3f}; MAE = {np.abs(err).mean():.3f}; over-graded = {np.mean(err > 0):.1%}, exact = {np.mean(err == 0):.1%}, under-graded = {np.mean(err < 0):.1%}; |error| >= 2: {np.mean(np.abs(err) >= 2):.1%}")
say(f"Predicted-ISUP-5 share: {np.mean(r2_c == 5):.1%} of cancer slides (true share {np.mean(y_c == 5):.1%}); argmax rule: {np.mean(arg_c == 5):.1%}")
say(f"Mean softmax mass on ISUP 5 by true grade: " + ", ".join(f"G{g}: {P_c[y_c == g, 5].mean():.2f}" for g in range(1, 6)))
say(f"Per-true-grade exact accuracy (R2): " + ", ".join(f"G{g}: {np.mean(r2_c[y_c == g] == g):.1%}" for g in range(1, 6)))
res["cancer_error"] = dict(cm=cm.tolist(), mean_signed=float(err.mean()), mae=float(np.abs(err).mean()), pred5_share=float(np.mean(r2_c == 5)))

# cancer-only kappa vs DSPA-U-MIL's confusion matrix (MIA 2026 Fig. 5c, 469 slides incl. 20 benign)
dspa = np.array([[18, 2, 0, 0, 0, 0], [2, 25, 13, 1, 1, 2], [1, 17, 66, 28, 13, 1], [0, 7, 40, 10, 24, 11], [0, 0, 5, 4, 38, 18], [1, 0, 7, 12, 28, 74]], float)


def qwk_from_cm(o):
    n = o.shape[0]
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    i, j = np.indices((n, n))
    w = (i - j) ** 2 / (n - 1) ** 2
    return 1 - (w * o).sum() / (w * e).sum()


say("\nDSPA-U-MIL (Hao et al., MIA 2026) Fig. 5c confusion matrix, re-scored here:")
say(f"  full 469-slide QWK = {qwk_from_cm(dspa):.4f} (their Table 2 reports 0.794 +/- 0.042 as mean over five fold-models; the figure is a single matrix)")
say(f"  cancer-only rows (ISUP 1-5 true), 6-class weights: QWK = {qwk_from_cm(dspa[1:, :]) if False else 1 - 0:.0f}" if False else "")
# cancer-only with 6-class weights but only cancer rows: build weights explicitly
o = dspa[1:, :]
e = np.outer(o.sum(1), o.sum(0)) / o.sum()
i, j = np.indices(o.shape)
w = ((i + 1) - j) ** 2 / 25
dspa_cancer = 1 - (w * o).sum() / (w * e).sum()
o5 = dspa[1:, 1:]
e5 = np.outer(o5.sum(1), o5.sum(0)) / o5.sum()
i5, j5 = np.indices(o5.shape)
w5 = (i5 - j5) ** 2 / 16
dspa_cancer5 = 1 - (w5 * o5).sum() / (w5 * e5).sum()
say(f"  cancer-only true rows: QWK = {dspa_cancer:.4f} (6-class weights) / {dspa_cancer5:.4f} (5-class); mean signed error = {((o * (j - (i + 1))).sum() / o.sum()):+.3f}; predicted-5 share {o[:, 5].sum() / o.sum():.1%} vs true-5 share {o[4].sum() / o.sum():.1%}")
say(f"  => our cancer-only R2 QWK {qwk(y_c, r2_c):.4f} vs DSPA-U-MIL cancer-only ~{dspa_cancer:.2f}: the gap is on the cancer-grade axis, not the benign axis.")
res["dspa_cm"] = dict(full=qwk_from_cm(dspa), cancer_only_6w=dspa_cancer, cancer_only_5w=dspa_cancer5)

# composition effect: benign slides raise QWK because near-diagonal errors at the scale end are cheap
say("\nComposition effect (how the 118 benign slides change the full-cohort number):")
say(f"  benign R2 predictions: {dict(sorted(Counter(r2_b.tolist()).items()))} (correct ISUP 0: {np.mean(r2_b == 0):.1%}); mean top-1 confidence {P_b.max(1).mean():.3f} vs cancer {P_c.max(1).mean():.3f}")
hyp_perfect = qwk(y_full, np.concatenate([r2_c, np.zeros(118, int)]))
hyp_dspa_like = qwk(y_full, np.concatenate([r2_c, np.array([0] * 106 + [1] * 12)]))
say(f"  full-cohort QWK with our benign predictions = {qwk(y_full, np.concatenate([r2_c, r2_b])):.4f}; with benign perfectly classified = {hyp_perfect:.4f}; with benign at DSPA-like 90% correct = {hyp_dspa_like:.4f}; cancer-only = {qwk(y_c, r2_c):.4f}")
say("  => the full-cohort 0.638 is inflated relative to the matched 20-benign composition by the 118 benign slides; the submitted 'within 0.04 of AB-MIL' statement compares a 118-benign number against a 20-benign number.")

# ----------------------------------------------------------------------------------------------
# C. Per-site analysis with small-n awareness
# ----------------------------------------------------------------------------------------------
say("\n## C. Per-site analysis (cancer slides, R2)")
site = np.array([s.split("-")[1] for s in ids_c])
sites = sorted(set(site))
rows = []
for s in sites:
    m = site == s
    n = int(m.sum())
    if n < 4:
        continue
    yy, pp = y_c[m], r2_c[m]
    q = qwk(yy, pp) if len(set(yy.tolist())) > 1 or len(set(pp.tolist())) > 1 else float("nan")
    bs = []
    for _ in range(1000):
        i = RNG.integers(0, n, n)
        if len(set(yy[i].tolist())) > 1 or len(set(pp[i].tolist())) > 1:
            bs.append(qwk(yy[i], pp[i]))
    se = (pp - yy)
    rows.append(dict(site=s, n=n, qwk=q, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else [np.nan, np.nan],
                     bias=float(se.mean()), bias_ci=[float(se.mean() - 1.96 * se.std(ddof=1) / np.sqrt(n)), float(se.mean() + 1.96 * se.std(ddof=1) / np.sqrt(n))],
                     pred5=float(np.mean(pp == 5)), true5=float(np.mean(yy == 5)), label_sd=float(yy.std())))
rows.sort(key=lambda r: -r["n"])
say("| site | n | QWK | boot CI95 | mean signed error | 95% CI | pred-5 share | true-5 share | label SD |")
say("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    say(f"| {r['site']} | {r['n']} | {r['qwk']:.3f} | [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] | {r['bias']:+.2f} | [{r['bias_ci'][0]:+.2f}, {r['bias_ci'][1]:+.2f}] | {r['pred5']:.0%} | {r['true5']:.0%} | {r['label_sd']:.2f} |")
res["per_site"] = rows
qs = np.array([r["qwk"] for r in rows])
lsd = np.array([r["label_sd"] for r in rows])
rho = stats.spearmanr(qs, lsd)
say(f"Spearman(per-site QWK, per-site true-label SD) = {rho.statistic:.2f} (p = {rho.pvalue:.3f}): sites with homogeneous labels get low kappa by construction.")
# permutation test of site heterogeneity (sites with n >= 8), statistic = between-site variance of mean signed error
big = [r["site"] for r in rows if r["n"] >= 8]
mask = np.isin(site, big)
sv, errv = site[mask], (r2_c - y_c)[mask]


def between_var(sv, ev):
    ms = np.array([ev[sv == s].mean() for s in big])
    ns = np.array([(sv == s).sum() for s in big])
    return float((ns * (ms - ev.mean()) ** 2).sum() / ns.sum())


obs = between_var(sv, errv)
perm = np.array([between_var(sv, RNG.permutation(errv)) for _ in range(5000)])
say(f"Permutation test for site heterogeneity of the signed error (sites with n>=8: {len(big)} sites, {mask.sum()} slides): observed weighted between-site variance {obs:.3f}, p = {(np.sum(perm >= obs) + 1) / 5001:.4f}")
# same statistic using QWK is unstable; also test with Kruskal-Wallis on signed error
kw = stats.kruskal(*[errv[sv == s] for s in big])
say(f"Kruskal-Wallis on signed error across sites (n>=8): H = {kw.statistic:.2f}, p = {kw.pvalue:.4f}")
yl = site == "YL"
mw = stats.mannwhitneyu((r2_c - y_c)[yl], (r2_c - y_c)[~yl])
say(f"Site YL vs all other cancer slides, signed error: YL mean {((r2_c - y_c)[yl]).mean():+.2f} (n={yl.sum()}) vs others {((r2_c - y_c)[~yl]).mean():+.2f}; Mann-Whitney p = {mw.pvalue:.4f}; YL true-5 share {np.mean(y_c[yl] == 5):.0%}")
res["site_perm_p"] = float((np.sum(perm >= obs) + 1) / 5001)
res["site_kw_p"] = float(kw.pvalue)
say("Note: for n = 4-8 the bootstrap QWK intervals span most of [-1, 1]; the per-site QWK ordering in the submitted Fig. 3 is not interpretable at that n.")

# ----------------------------------------------------------------------------------------------
# D. R5 / R6 temperature rules: as-reported (leaky) vs out-of-fold
# ----------------------------------------------------------------------------------------------
say("\n## D. Temperature-scaled rules R5/R6: leakage audit")
pat_c = np.array(["-".join(s.split("-")[:3]) for s in ids_c])
pat_b = np.array(["-".join(s.split("-")[:3]) for s in ids_b])


def patient_level(pat, y, P):
    out_id, out_y, out_P = [], [], []
    for p in sorted(set(pat.tolist())):
        m = pat == p
        out_id.append(p)
        out_y.append(int(Counter(y[m].tolist()).most_common(1)[0][0]))
        out_P.append(P[m].mean(0))
    return np.array(out_id), np.array(out_y), np.array(out_P)


pid_c, py_c, pP_c = patient_level(pat_c, y_c, P_c)
pid_b, py_b, pP_b = patient_level(pat_b, y_b, P_b)
say(f"Patient level: {len(pid_c)} cancer patients, {len(pid_b)} benign patients (submitted: 380 / 118).")
T_grid = np.linspace(0.5, 15.0, 100)


def fit_T(P, y):
    return T_grid[int(np.argmax([qwk(y, e_isup(P, t)) for t in T_grid]))]


def cv_T(P, y, seed=42):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    Ts = np.zeros(5)
    oof = np.zeros(len(y), int)
    fold_q = []
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        Ts[k] = fit_T(P[tr], y[tr])
        oof[te] = e_isup(P[te], Ts[k])
        fold_q.append(qwk(y[te], oof[te]))
    return Ts, oof, fold_q


# R5: cancer-only fit
Ts5, oof5_c, fq5 = cv_T(pP_c, py_c)
T5 = float(Ts5.mean())
say(f"R5 cancer-only CV: per-fold T* = {np.round(Ts5, 2).tolist()}, mean T* = {T5:.2f} (submitted 4.86); held-out per-fold patient QWK = {np.round(fq5, 3).tolist()} (mean {np.mean(fq5):.3f})")
as_rep5_c, as_rep5_b = e_isup(pP_c, T5), e_isup(pP_b, T5)
yp_full = np.concatenate([py_c, py_b])
say(f"  as reported (mean T* applied back to the same cancer patients): full-cohort QWK = {qwk(yp_full, np.concatenate([as_rep5_c, as_rep5_b])):.4f}; benign decoded to ISUP 0: {np.mean(as_rep5_b == 0):.1%}, to ISUP 2: {np.mean(as_rep5_b == 2):.1%}  [submitted 0.5855; 0/118; 98/118]")
say(f"  out-of-fold (each cancer patient decoded with the T* fitted without it; benign with mean T*): full-cohort QWK = {qwk(yp_full, np.concatenate([oof5_c, as_rep5_b])):.4f}; cancer-only QWK = {qwk(py_c, oof5_c):.4f} vs as-reported cancer-only {qwk(py_c, as_rep5_c):.4f}")
# R6: full-cohort fit
pP_all = np.concatenate([pP_c, pP_b])
Ts6, oof6, fq6 = cv_T(pP_all, yp_full)
T6 = float(Ts6.mean())
as_rep6 = e_isup(pP_all, T6)
say(f"R6 full-cohort CV: per-fold T* = {np.round(Ts6, 2).tolist()}, mean T* = {T6:.2f} (submitted 1.61); as-reported full QWK = {qwk(yp_full, as_rep6):.4f} [submitted 0.6314]; out-of-fold full QWK = {qwk(yp_full, oof6):.4f}")
say("Verdict: R5/R6 as submitted apply a temperature fitted on the external cohort back to that cohort (the fit uses every patient in 4 of 5 folds). "
    "The leakage is small in magnitude (single scalar) but the rows are not zero-shot and must be relabelled as test-cohort-adapted; the out-of-fold variants above are the leak-free replacements.")
res["R5"] = dict(T_folds=Ts5.tolist(), T_mean=T5, as_reported_full=qwk(yp_full, np.concatenate([as_rep5_c, as_rep5_b])), oof_full=qwk(yp_full, np.concatenate([oof5_c, as_rep5_b])))
res["R6"] = dict(T_folds=Ts6.tolist(), T_mean=T6, as_reported_full=qwk(yp_full, as_rep6), oof_full=qwk(yp_full, oof6))

# ECE (10 equal-width bins on top-1 confidence) at T=1 and at the R5 temperature, full slide cohort
P_full = np.concatenate([P_c, P_b])


def ece(P, y, bins=10):
    conf = P.max(1)
    acc = (P.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


say(f"ECE (10 equal-width bins, top-1, slide level, n=544): T=1 -> {ece(P_full, y_full):.3f} [submitted 0.412]; T={T5:.2f} -> {ece(temp_scale(P_full, T5), y_full):.3f} [submitted 0.140]")
say(f"Benign top-1 argmax accuracy at T=1: {np.mean(P_b.argmax(1) == 0):.1%}; cancer top-1 accuracy: {np.mean(P_c.argmax(1) == y_c):.1%}")

(OUT / "ia02_results.json").write_text(json.dumps(res, indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else (x.tolist() if hasattr(x, "tolist") else str(x))), encoding="utf-8")
(OUT / "ia02_report.md").write_text("\n".join(report), encoding="utf-8")
print("\nSaved ia02_results.json + ia02_report.md")
