"""ia01_panda_fold_stats.py -- INDEPENDENT re-analysis of the PANDA 5-fold factorial (NCA R1 audit, 2026-10-30).

Written without reusing r2c1_c2_fold_level_stats.py. Everything is recomputed from the raw per-fold
prediction files written by the v20 notebooks:
    G:/My Drive/CLAM_TR_Results/v20_fullscale/{UNI,UNI2-h}/predictions/{agg}_{hp}_fold{k}_predictions.json
QWK is taken from sklearn (cohen_kappa_score, weights='quadratic') -- no hand-rolled kappa.

Outputs (same folder): ia01_results.json, ia01_report.md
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
DRIVE = Path("G:/My Drive/CLAM_TR_Results/v20_fullscale")
OUT = Path(__file__).resolve().parent
ENC = ["UNI", "UNI2-h"]
AGG = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
HPS = ["bestHP", "defaultHP"]
K = 5
LABELS = list(range(6))
NB = np.sqrt(1 / K + 1 / 4)          # Nadeau-Bengio variance inflation for 5-fold CV (n_test/n_train = 1/4)
RNG = np.random.default_rng(20261030)
report = []


def say(s=""):
    print(s)
    report.append(s)


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic", labels=LABELS)


# ----------------------------------------------------------------------------------------------
# 1. Load every prediction file (2 enc x 6 agg x 2 hp x 5 folds = 120) and verify fold identity
# ----------------------------------------------------------------------------------------------
data = {}
for e, a, h, f in itertools.product(ENC, AGG, HPS, range(K)):
    d = json.loads((DRIVE / e / "predictions" / f"{a}_{h}_fold{f}_predictions.json").read_text(encoding="utf-8"))
    ids = np.array(d["slide_ids"])
    o = np.argsort(ids)
    data[(e, a, h, f)] = (ids[o], np.array(d["labels"], int)[o], np.array(d["predictions"], int)[o])
ref = {f: data[("UNI", "ABMIL", "bestHP", f)] for f in range(K)}
for key, (ids, lab, _) in data.items():
    assert np.array_equal(ids, ref[key[3]][0]) and np.array_equal(lab, ref[key[3]][1]), key
all_ids = np.concatenate([ref[f][0] for f in range(K)])
assert len(set(all_ids)) == len(all_ids) == 9128
sizes = [len(ref[f][0]) for f in range(K)]
say("# ia01 -- independent PANDA fold-level re-analysis\n")
say(f"Loaded 120 prediction files. All 24 configurations use identical held-out slides + labels per fold; "
    f"folds are disjoint and cover 9128 slides. Fold sizes (fold 0..4): {sizes}.")

Q = {h: np.zeros((2, 6, K)) for h in HPS}
for (e, a, h, f), (_, lab, pred) in data.items():
    Q[h][ENC.index(e), AGG.index(a), f] = qwk(lab, pred)

# ---- cross-check 1: retention_ablation_per_fold.csv (fold-indexed, full precision) ----
abl = {}
with (DRIVE / "retention_ablation" / "retention_ablation_per_fold.csv").open(encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        abl[(r["encoder"], r["variant"], "bestHP" if r["hp"] == "best" else "defaultHP", int(r["fold"]))] = float(r["full_qwk"])
diffs = {k: abs(Q[k[2]][ENC.index(k[0]), AGG.index(k[1]), k[3]] - v) for k, v in abl.items()}
say(f"Cross-check vs retention_ablation_per_fold.csv ({len(abl)} fold entries): max |diff| = {max(diffs.values()):.1e}.")

# ---- cross-check 2: v20_final_summary.json fold_qwks (completion order) ----
mism = []
n_in_fold_order = 0
for e in ENC:
    s = json.loads((DRIVE / e / "v20_final_summary.json").read_text(encoding="utf-8"))["experiments"]
    for a, h in itertools.product(AGG, HPS):
        ours = sorted(np.round(Q[h][ENC.index(e), AGG.index(a)], 6))
        theirs = sorted(np.round(s[f"{a}_{h}"]["fold_qwks"], 6))
        if not np.allclose(ours, theirs, atol=5e-5):
            mism.append((e, a, h, [float(x) for x in ours], [float(x) for x in theirs]))
        if np.allclose(np.round(Q[h][ENC.index(e), AGG.index(a)], 6), np.round(s[f"{a}_{h}"]["fold_qwks"], 6), atol=5e-5):
            n_in_fold_order += 1
say(f"Cross-check vs v20_final_summary.json multisets: {len(mism)} mismatching configuration(s): "
    + "; ".join(f"{m[0]} {m[1]} {m[2]} ours={m[3]} summary={m[4]}" for m in mism))
say(f"Summary fold_qwks lists that happen to be in true fold order: {n_in_fold_order}/24 (the rest are in thread-completion order).")
summary_uni2h_abmil = json.loads((DRIVE / "UNI2-h" / "v20_final_summary.json").read_text(encoding="utf-8"))["experiments"]["ABMIL_bestHP"]["fold_qwks"]
say(f"  UNI2-h ABMIL_bestHP summary list (completion order) = {np.round(summary_uni2h_abmil, 4).tolist()}; "
    f"prediction-file values in fold order = {np.round(Q['bestHP'][1, 0], 4).tolist()}")

# Demonstrate the completion-order problem for the paper's headline pair
s_uni = json.loads((DRIVE / "UNI" / "v20_final_summary.json").read_text(encoding="utf-8"))["experiments"]
ret_list = np.array(s_uni["RetNet_bestHP"]["fold_qwks"])
ab_list = np.array(s_uni["ABMIL_bestHP"]["fold_qwks"])


def fold_of(val, e, a, h):
    return int(np.argmin(np.abs(Q[h][ENC.index(e), AGG.index(a)] - val)))


say(f"\nPaper headline pair, summary order -> true fold index: RetNet list maps to folds "
    f"{[fold_of(v, 'UNI', 'RetNet', 'bestHP') for v in ret_list]}, ABMIL list maps to folds "
    f"{[fold_of(v, 'UNI', 'ABMIL', 'bestHP') for v in ab_list]}.")
d_pos = ret_list - ab_list
t_pos = stats.ttest_rel(ret_list, ab_list)
say(f"  Position-paired (as submitted): diffs {np.round(d_pos, 4).tolist()}, mean {d_pos.mean():+.4f}, sd(ddof=1) {d_pos.std(ddof=1):.4f}, "
    f"t = {t_pos.statistic:.3f}, p = {t_pos.pvalue:.4f}, Cohen dz = {d_pos.mean() / d_pos.std(ddof=1):.3f}  [submitted: p=0.044, d=1.295]")

# ----------------------------------------------------------------------------------------------
# 2. Paired fold-aligned comparisons (bestHP)
# ----------------------------------------------------------------------------------------------


def paired(d):
    d = np.asarray(d, float)
    n = d.size
    m = d.mean()
    sd = d.std(ddof=1)
    se_n = sd / np.sqrt(n)
    se_nb = sd * NB
    tc = stats.t.ppf(0.975, n - 1)
    t_n = m / se_n if se_n > 0 else np.inf
    t_nb = m / se_nb if se_nb > 0 else np.inf
    signs = np.array(list(itertools.product([1, -1], repeat=n)))
    null = (signs * np.abs(d)).mean(1)
    return dict(diffs=np.round(d, 5).tolist(), n_pos=int((d > 0).sum()), mean=m, sd=sd, dz=m / sd if sd > 0 else np.nan,
                t_naive=t_n, p_naive=2 * stats.t.sf(abs(t_n), n - 1), ci_naive=[m - tc * se_n, m + tc * se_n],
                t_nb=t_nb, p_nb=2 * stats.t.sf(abs(t_nb), n - 1), ci_nb=[m - tc * se_nb, m + tc * se_nb],
                p_signflip=float(np.mean(np.abs(null) >= abs(m) - 1e-12)),
                p_wilcoxon=float(stats.wilcoxon(d, method="exact").pvalue) if np.any(d != 0) else 1.0)


def holm(pvals):
    p = np.asarray(pvals)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


Qb = Q["bestHP"]
results = {"fold_sizes": sizes, "per_config": {}, "pairs": {}, "contrasts": {}}
say("\n## Per-configuration QWK (bestHP), fold order 0..4")
say("| encoder | aggregator | fold QWKs | mean | SD ddof0 (paper) | SD ddof1 | t-CI95 (folds) | NB-corrected CI95 |")
say("|---|---|---|---|---|---|---|---|")
tc = stats.t.ppf(0.975, K - 1)
for i, e in enumerate(ENC):
    for j, a in enumerate(AGG):
        v = Qb[i, j]
        m = v.mean()
        sd1 = v.std(ddof=1)
        sd0 = v.std(ddof=0)
        ci = [m - tc * sd1 / np.sqrt(K), m + tc * sd1 / np.sqrt(K)]
        cin = [m - tc * sd1 * NB, m + tc * sd1 * NB]
        results["per_config"][f"{e}/{a}"] = dict(fold_qwk=v.round(6).tolist(), mean=m, sd0=sd0, sd1=sd1, t_ci=ci, nb_ci=cin)
        say(f"| {e} | {a} | {np.round(v, 4).tolist()} | {m:.4f} | {sd0:.4f} | {sd1:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | [{cin[0]:.4f}, {cin[1]:.4f}] |")

say("\n## Within-encoder paired comparisons, all 15 aggregator pairs per encoder (bestHP, fold-aligned)")
say("Holm adjustment is applied within each encoder's 15-pair family. 'NB' = Nadeau-Bengio corrected paired t.")
say("| encoder | pair (A - B) | per-fold diffs | #pos | mean | dz | p naive | p naive Holm | p NB | p NB Holm | sign-flip p |")
say("|---|---|---|---|---|---|---|---|---|---|---|")
for i, e in enumerate(ENC):
    fam = []
    for (ja, a), (jb, b) in itertools.combinations(enumerate(AGG), 2):
        r = paired(Qb[i, ja] - Qb[i, jb])
        r["label"] = f"{a} - {b}"
        fam.append(r)
    hn = holm([r["p_naive"] for r in fam])
    hb = holm([r["p_nb"] for r in fam])
    for r, a1, a2 in zip(fam, hn, hb):
        r["p_naive_holm"] = float(a1)
        r["p_nb_holm"] = float(a2)
        results["pairs"][f"{e}/{r['label']}"] = r
        say(f"| {e} | {r['label']} | {r['diffs']} | {r['n_pos']} | {r['mean']:+.4f} | {r['dz']:.2f} | {r['p_naive']:.4f} | {a1:.4f} | {r['p_nb']:.4f} | {a2:.4f} | {r['p_signflip']:.4f} |")

say("\n## Key contrasts")
ix = {a: j for j, a in enumerate(AGG)}
key = {
    "RetNet(UNI) - ABMIL(UNI)  [paper headline]": Qb[0, ix["RetNet"]] - Qb[0, ix["ABMIL"]],
    "RetNet(UNI) - ABMIL(UNI2-h)  [paper C2]": Qb[0, ix["RetNet"]] - Qb[1, ix["ABMIL"]],
    "SMRN(UNI2-h) - ABMIL(UNI2-h)": Qb[1, ix["SpatialMultRetNet"]] - Qb[1, ix["ABMIL"]],
    "RetNet(UNI) - SMRN(UNI)": Qb[0, ix["RetNet"]] - Qb[0, ix["SpatialMultRetNet"]],
    "SMRN(UNI2-h) - RetNet(UNI2-h)  [the rank-reversal cell]": Qb[1, ix["SpatialMultRetNet"]] - Qb[1, ix["RetNet"]],
    "RetNet(UNI) - RetNet(UNI2-h)": Qb[0, ix["RetNet"]] - Qb[1, ix["RetNet"]],
    "SMRN(UNI) - SMRN(UNI2-h)": Qb[0, ix["SpatialMultRetNet"]] - Qb[1, ix["SpatialMultRetNet"]],
    "Encoder mean effect: UNI - UNI2-h (averaged over 6 aggregators)": Qb[0].mean(0) - Qb[1].mean(0),
    "DiD rank reversal: (RetNet-SMRN)(UNI) - (RetNet-SMRN)(UNI2-h)": (Qb[0, ix["RetNet"]] - Qb[0, ix["SpatialMultRetNet"]]) - (Qb[1, ix["RetNet"]] - Qb[1, ix["SpatialMultRetNet"]]),
    "DiD aggregator gain: (RetNet-ABMIL)(UNI) - (RetNet-ABMIL)(UNI2-h)": (Qb[0, ix["RetNet"]] - Qb[0, ix["ABMIL"]]) - (Qb[1, ix["RetNet"]] - Qb[1, ix["ABMIL"]]),
    "HP regime: bestHP - defaultHP (averaged over 12 enc x agg cells)": Q["bestHP"].mean((0, 1)) - Q["defaultHP"].mean((0, 1)),
}
say("| contrast | per-fold diffs | #pos | mean | dz | p naive | NB CI95 | p NB | sign-flip p | Wilcoxon p |")
say("|---|---|---|---|---|---|---|---|---|---|")
for lab, d in key.items():
    r = paired(d)
    results["contrasts"][lab] = r
    say(f"| {lab} | {r['diffs']} | {r['n_pos']} | {r['mean']:+.4f} | {r['dz']:.2f} | {r['p_naive']:.4f} | [{r['ci_nb'][0]:+.4f}, {r['ci_nb'][1]:+.4f}] | {r['p_nb']:.4f} | {r['p_signflip']:.4f} | {r['p_wilcoxon']:.4f} |")

# ----------------------------------------------------------------------------------------------
# 3. Two-way repeated-measures ANOVA (fold = subject), implemented via OLS projections
# ----------------------------------------------------------------------------------------------


def onehot(levels, n_levels):
    X = np.zeros((len(levels), n_levels))
    X[np.arange(len(levels)), levels] = 1
    return X


def rss(Xcols, y):
    X = np.column_stack(Xcols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(((y - X @ beta) ** 2).sum())


def rm_two_way(Y):
    """Y[a, b, s] -> F tests for A, B, AB with subject-interaction error terms (balanced design)."""
    A, B, S = Y.shape
    ia, ib, is_ = np.meshgrid(np.arange(A), np.arange(B), np.arange(S), indexing="ij")
    y = Y.ravel()
    ia, ib, is_ = ia.ravel(), ib.ravel(), is_.ravel()
    XA, XB, XS = onehot(ia, A), onehot(ib, B), onehot(is_, S)
    XAB = onehot(ia * B + ib, A * B)
    XAS = onehot(ia * S + is_, A * S)
    XBS = onehot(ib * S + is_, B * S)
    one = np.ones((y.size, 1))
    rss_full = rss([one, XA, XB, XS, XAB, XAS, XBS], y)        # residual = A x B x S term
    df_abs = (A - 1) * (B - 1) * (S - 1)
    out = {}
    ss_a = rss([one, XB, XS, XBS], y) - rss([one, XA, XB, XS, XBS], y)
    ss_as = rss([one, XA, XB, XS, XBS], y) - rss([one, XA, XB, XS, XAS, XBS], y)
    out["Encoder"] = ((ss_a / (A - 1)) / (ss_as / ((A - 1) * (S - 1))), (A - 1, (A - 1) * (S - 1)), ss_a / (ss_a + ss_as))
    ss_b = rss([one, XA, XS, XAS], y) - rss([one, XA, XB, XS, XAS], y)
    ss_bs = rss([one, XA, XB, XS, XAS], y) - rss([one, XA, XB, XS, XAS, XBS], y)
    out["Aggregator"] = ((ss_b / (B - 1)) / (ss_bs / ((B - 1) * (S - 1))), (B - 1, (B - 1) * (S - 1)), ss_b / (ss_b + ss_bs))
    ss_ab = rss([one, XA, XB, XS, XAS, XBS], y) - rss([one, XA, XB, XS, XAB, XAS, XBS], y)
    out["Encoder x Aggregator"] = ((ss_ab / ((A - 1) * (B - 1))) / (rss_full / df_abs), ((A - 1) * (B - 1), df_abs), ss_ab / (ss_ab + rss_full))
    return {k: dict(F=v[0], df=v[1], p=float(stats.f.sf(v[0], *v[1])), partial_eta2=v[2]) for k, v in out.items()}


def interaction_F(Y):
    return rm_two_way(Y)["Encoder x Aggregator"]["F"]


say("\n## Two-way repeated-measures ANOVA (encoder x aggregator; fold as the blocking/subject factor), bestHP")
anova = rm_two_way(Qb)
results["rm_anova_bestHP"] = anova
for k, v in anova.items():
    say(f"- {k}: F({v['df'][0]},{v['df'][1]}) = {v['F']:.3f}, p = {v['p']:.4f}, partial eta^2 = {v['partial_eta2']:.3f}")
A, B, S = Qb.shape
ia, ib, is_ = np.meshgrid(np.arange(A), np.arange(B), np.arange(S), indexing="ij")
y = Qb.ravel()
ia, ib, is_ = ia.ravel(), ib.ravel(), is_.ravel()
one = np.ones((y.size, 1))
Xred = np.column_stack([one, onehot(ia, A), onehot(ib, B), onehot(is_, S), onehot(ia * S + is_, A * S), onehot(ib * S + is_, B * S)])
beta, *_ = np.linalg.lstsq(Xred, y, rcond=None)
fitted = Xred @ beta
resid3 = (y - fitted).reshape(A, B, S)
F_obs = interaction_F(Qb)
n_perm = 5000
cnt = 0
for _ in range(n_perm):
    r = resid3.copy()
    for s in range(S):                                   # permute residuals within each fold across the 12 cells
        flat = r[:, :, s].ravel()
        RNG.shuffle(flat)
        r[:, :, s] = flat.reshape(A, B)
    cnt += interaction_F(fitted.reshape(A, B, S) + r) >= F_obs - 1e-12
p_perm = (cnt + 1) / (n_perm + 1)
say(f"- Interaction permutation test (ter Braak residual permutation within fold, {n_perm} perms): p = {p_perm:.4f}")
results["interaction_perm_p"] = p_perm
D = (Qb[0] - Qb[1]).T
fr = stats.friedmanchisquare(*[D[:, j] for j in range(6)])
say(f"- Friedman test on per-fold encoder differences (UNI - UNI2-h) across the 6 aggregators: chi2 = {fr.statistic:.3f}, p = {fr.pvalue:.4f}")
results["friedman_p"] = fr.pvalue
hp_diff = Q["bestHP"] - Q["defaultHP"]
say(f"- HP regime effect (bestHP - defaultHP) per fold, averaged over the 12 cells: {np.round(hp_diff.mean((0, 1)), 4).tolist()} "
    f"({int((hp_diff > 0).sum())}/60 cell-fold differences positive)")

# ----------------------------------------------------------------------------------------------
# 4. Fragility of the 'rank reversal': leave-one-fold-out and the UNI2-h RetNet fold-1 run
# ----------------------------------------------------------------------------------------------
say("\n## Rank-reversal fragility (bestHP)")
say("Best aggregator per encoder, and the RetNet-vs-SMRN margin, when each fold is left out:")
say("| left-out fold | best agg UNI (mean) | best agg UNI2-h (mean) | RetNet-SMRN on UNI2-h (4-fold mean) | RetNet-SMRN on UNI |")
say("|---|---|---|---|---|")
loo = {}
for f in range(K):
    keep = [g for g in range(K) if g != f]
    m = Qb[:, :, keep].mean(2)
    bu, bh = AGG[int(m[0].argmax())], AGG[int(m[1].argmax())]
    loo[f] = dict(best_UNI=bu, best_UNI2h=bh, margin_uni2h=float(m[1, ix["RetNet"]] - m[1, ix["SpatialMultRetNet"]]),
                  margin_uni=float(m[0, ix["RetNet"]] - m[0, ix["SpatialMultRetNet"]]))
    say(f"| {f} | {bu} ({m[0].max():.4f}) | {bh} ({m[1].max():.4f}) | {loo[f]['margin_uni2h']:+.4f} | {loo[f]['margin_uni']:+.4f} |")
results["leave_one_fold_out"] = loo
m_all = Qb.mean(2)
say(f"All folds: best UNI = {AGG[int(m_all[0].argmax())]} ({m_all[0].max():.4f}); best UNI2-h = {AGG[int(m_all[1].argmax())]} ({m_all[1].max():.4f}); "
    f"RetNet-SMRN on UNI2-h = {m_all[1, ix['RetNet']] - m_all[1, ix['SpatialMultRetNet']]:+.4f}")
v = Qb[1, ix["RetNet"]]
say(f"UNI2-h RetNet per-fold QWK = {np.round(v, 4).tolist()}: fold 1 ({v[1]:.4f}) is {(v[1] - np.delete(v, 1).mean()):+.4f} below the other four "
    f"(checkpoint meta: best_epoch = 4, early-stopped at epoch 13). Without fold 1 the UNI2-h RetNet mean is {np.delete(v, 1).mean():.4f} "
    f"vs SMRN {np.delete(Qb[1, ix['SpatialMultRetNet']], 1).mean():.4f}.")
gaps = np.abs(m_all[0] - m_all[1])
ranges = Qb.max(2) - Qb.min(2)
say(f"Per-aggregator |UNI - UNI2-h| mean gap: {np.round(gaps, 4).tolist()}; within-config fold ranges UNI: {np.round(ranges[0], 4).tolist()}, UNI2-h: {np.round(ranges[1], 4).tolist()}")
say("Per-fold sign of (UNI - UNI2-h) per aggregator (paper counts encoder 'wins' from 5-fold means):")
for j, a in enumerate(AGG):
    d = Qb[0, j] - Qb[1, j]
    say(f"  {a}: mean {d.mean():+.4f}, folds favouring UNI = {int((d > 0).sum())}/5, diffs {np.round(d, 4).tolist()}")

# ----------------------------------------------------------------------------------------------
# 5. Slide-level pooled out-of-fold analysis (treats trained models as fixed)
# ----------------------------------------------------------------------------------------------
say("\n## Slide-level pooled out-of-fold QWK (bestHP) with paired slide bootstrap (B = 2000)")
y_all = np.concatenate([ref[f][1] for f in range(K)])
P = {(e, a): np.concatenate([data[(e, a, "bestHP", f)][2] for f in range(K)]) for e in ENC for a in AGG}
Bn = 2000
idx = RNG.integers(0, y_all.size, (Bn, y_all.size))


def boot_qwk(p):
    return np.array([qwk(y_all[i], p[i]) for i in idx])


boots = {k: boot_qwk(v) for k, v in P.items()}
pooled = {k: qwk(y_all, v) for k, v in P.items()}
say("| encoder | aggregator | pooled OOF QWK | slide-bootstrap CI95 | mean-of-folds |")
say("|---|---|---|---|---|")
for e in ENC:
    for a in AGG:
        lo, hi = np.percentile(boots[(e, a)], [2.5, 97.5])
        results["per_config"][f"{e}/{a}"]["pooled_oof"] = pooled[(e, a)]
        results["per_config"][f"{e}/{a}"]["slide_ci"] = [lo, hi]
        say(f"| {e} | {a} | {pooled[(e, a)]:.4f} | [{lo:.4f}, {hi:.4f}] | {Qb[ENC.index(e), AGG.index(a)].mean():.4f} |")
say("Paired slide-bootstrap differences (same resamples for both arms):")
for lab, (k1, k2) in {"RetNet(UNI) - ABMIL(UNI)": (("UNI", "RetNet"), ("UNI", "ABMIL")),
                      "RetNet(UNI) - ABMIL(UNI2-h)": (("UNI", "RetNet"), ("UNI2-h", "ABMIL")),
                      "SMRN(UNI2-h) - RetNet(UNI2-h)": (("UNI2-h", "SpatialMultRetNet"), ("UNI2-h", "RetNet")),
                      "SMRN(UNI2-h) - ABMIL(UNI2-h)": (("UNI2-h", "SpatialMultRetNet"), ("UNI2-h", "ABMIL")),
                      "RetNet(UNI) - RetNet(UNI2-h)": (("UNI", "RetNet"), ("UNI2-h", "RetNet"))}.items():
    bd = boots[k1] - boots[k2]
    lo, hi = np.percentile(bd, [2.5, 97.5])
    say(f"  {lab}: observed {pooled[k1] - pooled[k2]:+.4f}, CI95 [{lo:+.4f}, {hi:+.4f}]")
    results["contrasts"].setdefault(lab, {})["slide_boot_ci"] = [lo, hi]
say("Caveat: slide-level resampling conditions on the trained models; it captures test-sampling noise only, not training-run variance, "
    "which is the variance that matters for architecture claims (reviewer #2 comments 2 and 12).")

# ----------------------------------------------------------------------------------------------
# 6. Sensitivity to the UNI2-h ABMIL fold-0 provenance issue
# ----------------------------------------------------------------------------------------------
Qalt = Qb.copy()
Qalt[1, 0, 0] = summary_uni2h_abmil[0]
an_alt = rm_two_way(Qalt)
r_alt = paired(Qalt[0, ix["RetNet"]] - Qalt[1, ix["ABMIL"]])
say(f"\n## Sensitivity: substituting the v20-summary value for UNI2-h ABMIL fold 0 ({summary_uni2h_abmil[0]:.4f} instead of file value {Qb[1, 0, 0]:.4f})")
say(f"- UNI2-h ABMIL mean {Qalt[1, 0].mean():.4f} (paper Table 1 reports 0.9433); interaction F = {an_alt['Encoder x Aggregator']['F']:.3f}, p = {an_alt['Encoder x Aggregator']['p']:.4f}; "
    f"C2 contrast p naive = {r_alt['p_naive']:.4f}, p NB = {r_alt['p_nb']:.4f}")
results["sensitivity_uni2h_abmil_f0"] = dict(anova=an_alt, c2=r_alt)
say(f"\n## Same-seed re-run noise: UNI2-h ABMIL_bestHP fold 0 trained twice (seed 42): {summary_uni2h_abmil[0]:.4f} (original) vs {Qb[1, 0, 0]:.4f} (re-run, 2026-05-02) -> |delta| = {abs(summary_uni2h_abmil[0] - Qb[1, 0, 0]):.4f} QWK")

(OUT / "ia01_results.json").write_text(json.dumps(results, indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else (x.tolist() if hasattr(x, "tolist") else str(x))), encoding="utf-8")
(OUT / "ia01_report.md").write_text("\n".join(report), encoding="utf-8")
print("\nSaved ia01_results.json + ia01_report.md")
