"""a2_stats.py -- independent statistical audit (NCA R1, NCAA-D-26-03151): primary family H1-H4, Holm,
Nadeau-Bengio variants, exploratory pairs, per-cell summaries, and the seed-42 submitted-protocol numbers used
in the study. Own implementations (t-based p from scipy.stats.t only; RM-ANOVA by closed-form sums of squares;
exact sign-flip by enumeration; exact Kendall null by the Mahonian recursion; own Holm).
Inputs : stat_audit/a1_fold_qwk.json (own recomputation), ../h4_tcga_cells_primary.csv,
         ../h4_tcga_cells_sensitivity.csv, ../h4_tcga_cells.csv (TCGA cell values as provided; not recomputed here)
Compared against (read only): ../multiseed_tables_final_2026-11-02.json, ../r1_05_holm.json
Output : stat_audit/a2_results.json        Run:  python -P a2_stats.py
"""
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
AN = HERE.parent
OUT = HERE / "a2_results.json"
ENC = ["UNI", "UNI2-h"]
AGG = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
SEEDS = ["42", "43", "44"]
K = 5
R = {}


def save():
    OUT.write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")


A1 = json.loads((HERE / "a1_fold_qwk.json").read_text(encoding="utf-8"))
Q = np.array([[[A1["nested"][s][e][a] for a in AGG] for e in ENC] for s in SEEDS], float)   # [seed, enc, agg, fold]
V = np.array([[A1["v20"][e][a] for a in AGG] for e in ENC], float)                          # [enc, agg, fold] seed-42 submitted
LEG = np.array([[[A1["nested_legacy_max_over_epochs"][s][e][a] for a in AGG] for e in ENC] for s in SEEDS], float)
n_test = np.array([A1["fold_n_test"][str(f)] for f in range(K)], float)
N_TOTAL = 9128
n_outer_train = N_TOTAL - n_test
n_inner_train = np.array([A1["inner_split"]["42"]["UNI"][str(f)]["n_inner_train"] for f in range(K)], float)
for s in SEEDS:
    for e in ENC:
        assert [A1["inner_split"][s][e][str(f)]["n_inner_train"] for f in range(K)] == n_inner_train.tolist()
R["design"] = dict(n_test=n_test.tolist(), n_outer_train=n_outer_train.tolist(), n_inner_train=n_inner_train.tolist(),
                   ratio_test_outer_train_mean=float((n_test / n_outer_train).mean()),
                   ratio_test_inner_train_mean=float((n_test / n_inner_train).mean()),
                   ratio_meanTest_over_meanOuterTrain=float(n_test.mean() / n_outer_train.mean()),
                   ratio_meanTest_over_meanInnerTrain=float(n_test.mean() / n_inner_train.mean()))


# ------------------------------------------------------------------ helpers
def tstat_p(m, se, df):
    t = m / se
    return dict(t=t, df=df, p_two=float(2 * stats.t.sf(abs(t), df)), p_one_greater=float(stats.t.sf(t, df)))


def nb_test(d, ratio, J=None):
    d = np.asarray(d, float)
    n = d.size
    J = n if J is None else J
    m, sd = d.mean(), d.std(ddof=1)
    fac = math.sqrt(1.0 / J + ratio)
    out = dict(n=n, mean=m, sd=sd, factor=fac, ratio=ratio, J=J)
    out.update(tstat_p(m, sd * fac, n - 1))
    tc = stats.t.ppf(0.975, n - 1)
    out["ci95"] = [m - tc * sd * fac, m + tc * sd * fac]
    return out


def naive_t(d):
    d = np.asarray(d, float)
    n = d.size
    m, sd = d.mean(), d.std(ddof=1)
    out = dict(n=n, mean=m, sd=sd, dz=m / sd)
    out.update(tstat_p(m, sd / math.sqrt(n), n - 1))
    return out


def signflip_exact(d):
    d = np.asarray(d, float)
    n = d.size
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    means = (signs * np.abs(d)).mean(1)
    m = d.mean()
    tol = 1e-12 * max(1.0, abs(m))
    two = int(np.sum(np.abs(means) >= abs(m) - tol))
    one = int(np.sum(means >= m - tol))
    return dict(n=n, n_patterns=2 ** n, count_two=two, p_two=two / 2 ** n, count_one=one, p_one_greater=one / 2 ** n,
                n_positive=int((d > 0).sum()), n_negative=int((d < 0).sum()))


def holm(pdict):
    keys = list(pdict)
    p = np.array([pdict[k] for k in keys], float)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    steps = []
    for r, i in enumerate(order):
        raw_mult = (m - r) * p[i]
        running = max(running, raw_mult)
        adj[i] = min(1.0, running)
        steps.append(dict(rank=r + 1, hyp=keys[i], raw=float(p[i]), multiplier=m - r, product=float(raw_mult),
                          adjusted=float(adj[i]), alpha_level=0.05 / (m - r)))
    rejected, stop = [], False
    for st in steps:
        if not stop and st["raw"] <= st["alpha_level"]:
            rejected.append(st["hyp"])
        else:
            stop = True
    return dict(adjusted={k: float(adj[i]) for i, k in enumerate(keys)}, steps=steps, rejected_at_005=rejected)


def rm_anova(Y):
    """Y[a, b, s], one observation per cell; subjects s; within factors a, b. Closed-form balanced SS."""
    A, B, S = Y.shape
    m = Y.mean()
    ma, mb, ms = Y.mean((1, 2)), Y.mean((0, 2)), Y.mean((0, 1))
    mab, mas, mbs = Y.mean(2), Y.mean(1), Y.mean(0)
    ss = {}
    ss["A"] = B * S * ((ma - m) ** 2).sum()
    ss["B"] = A * S * ((mb - m) ** 2).sum()
    ss["AB"] = S * ((mab - ma[:, None] - mb[None, :] + m) ** 2).sum()
    ss["AS"] = B * ((mas - ma[:, None] - ms[None, :] + m) ** 2).sum()
    ss["BS"] = A * ((mbs - mb[:, None] - ms[None, :] + m) ** 2).sum()
    res = Y - mab[:, :, None] - mas[:, None, :] - mbs[None, :, :] + ma[:, None, None] + mb[None, :, None] + ms[None, None, :] - m
    ss["ABS"] = (res ** 2).sum()
    out = {}
    for name, eff, err, dfe, dfr in [("Encoder", "A", "AS", A - 1, (A - 1) * (S - 1)),
                                     ("Aggregator", "B", "BS", B - 1, (B - 1) * (S - 1)),
                                     ("Encoder x Aggregator", "AB", "ABS", (A - 1) * (B - 1), (A - 1) * (B - 1) * (S - 1))]:
        F = (ss[eff] / dfe) / (ss[err] / dfr)
        out[name] = dict(F=float(F), df=[dfe, dfr], p=float(stats.f.sf(F, dfe, dfr)), partial_eta2=float(ss[eff] / (ss[eff] + ss[err])),
                         p_lower_bound_eps=float(stats.f.sf(F, 1, dfr / dfe)) if dfe > 1 else None)
    return out


def interaction_F_batch(Yb):
    """Yb[n, A, B, S] -> interaction F per batch element (balanced closed form)."""
    m = Yb.mean((1, 2, 3), keepdims=True)
    ma = Yb.mean((2, 3), keepdims=True)
    mb = Yb.mean((1, 3), keepdims=True)
    ms = Yb.mean((1, 2), keepdims=True)
    mab = Yb.mean(3, keepdims=True)
    mas = Yb.mean(2, keepdims=True)
    mbs = Yb.mean(1, keepdims=True)
    _, A, B, S = Yb.shape
    ss_ab = S * ((mab - ma - mb + m) ** 2).sum((1, 2, 3))
    res = Yb - mab - mas - mbs + ma + mb + ms - m
    ss_abs = (res ** 2).sum((1, 2, 3))
    return (ss_ab / ((A - 1) * (B - 1))) / (ss_abs / ((A - 1) * (B - 1) * (S - 1)))


def kendall_counts(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size
    nc = nd = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            sx, sy = np.sign(x[j] - x[i]), np.sign(y[j] - y[i])
            if sx == 0:
                tx += 1
            if sy == 0:
                ty += 1
            if sx * sy > 0:
                nc += 1
            elif sx * sy < 0:
                nd += 1
    n0 = n * (n - 1) // 2
    tau_b = (nc - nd) / math.sqrt((n0 - tx) * (n0 - ty))
    return dict(n=n, n_conc=nc, n_disc=nd, ties_x=tx, ties_y=ty, S=nc - nd, tau_b=tau_b)


def mahonian(n):
    c = [1]
    for i in range(1, n + 1):
        new = [0] * (len(c) + i - 1)
        for k, v in enumerate(c):
            for j in range(i):
                new[k + j] += v
        c = new
    return c   # c[k] = number of permutations of n with k inversions


def kendall_exact(x, y):
    kc = kendall_counts(x, y)
    assert kc["ties_x"] == 0 and kc["ties_y"] == 0, "exact null below assumes no ties"
    n = kc["n"]
    n0 = n * (n - 1) // 2
    c = np.array(mahonian(n), dtype=float)
    tot = c.sum()
    assert int(round(tot)) == math.factorial(n)
    Svals = n0 - 2 * np.arange(c.size)
    So = kc["S"]
    kc["p_two_exact"] = float(c[np.abs(Svals) >= abs(So)].sum() / tot)
    kc["p_one_greater_exact"] = float(c[Svals >= So].sum() / tot)
    kc["p_one_less_exact"] = float(c[Svals <= So].sum() / tot)
    sc = stats.kendalltau(x, y)
    kc["scipy_tau"] = float(sc.statistic)
    kc["scipy_p_two"] = float(sc.pvalue)
    return kc


def kendall_thresholds(n, alpha_list=(0.05, 0.0125, 0.012545291939793958)):
    n0 = n * (n - 1) // 2
    c = np.array(mahonian(n), dtype=float)
    tot = c.sum()
    Svals = n0 - 2 * np.arange(c.size)
    out = {}
    for a in alpha_list:
        cand = sorted(set(np.abs(Svals).tolist()))
        crit_two = min(s for s in cand if c[np.abs(Svals) >= s].sum() / tot <= a)
        cand1 = sorted(set(Svals.tolist()))
        crit_one = min(s for s in cand1 if c[Svals >= s].sum() / tot <= a)
        out[str(a)] = dict(two_sided_min_abs_S=int(crit_two), two_sided_min_abs_tau=crit_two / n0,
                           p_at_crit_two=float(c[np.abs(Svals) >= crit_two].sum() / tot),
                           one_sided_min_S=int(crit_one), one_sided_min_tau=crit_one / n0,
                           p_at_crit_one=float(c[Svals >= crit_one].sum() / tot))
    return out


def read_cells(path):
    T = np.full((2, 6), np.nan)
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    seen = {}
    for r in rows:
        key = (r["encoder"], r["aggregator"])
        seen[key] = seen.get(key, 0) + 1
        T[ENC.index(r["encoder"]), AGG.index(r["aggregator"])] = float(r["qwk"])
    assert not np.isnan(T).any() and all(v == 1 for v in seen.values()), f"{path}: one row per cell expected"
    return T


# ------------------------------------------------------------------ H1
iu, iret, iab = 0, AGG.index("RetNet"), AGG.index("ABMIL")
d = Q[:, iu, iret, :] - Q[:, iu, iab, :]          # [seed, fold]
dbar = d.mean(0)
R["H1"] = dict(
    replicate_diffs_seed_by_fold={s: d[i].tolist() for i, s in enumerate(SEEDS)},
    seed_averaged_fold_diffs=dbar.tolist(),
    NB_seed_averaged_prespecified=nb_test(dbar, 0.25),
    naive_seed_averaged=naive_t(dbar),
    signflip_15_replicates=signflip_exact(d.ravel()),
    signflip_5_seed_averaged=signflip_exact(dbar),
    seed_level_naive=naive_t(d.mean(1)),
    per_seed_NB={s: nb_test(d[i], 0.25) for i, s in enumerate(SEEDS)},
    per_seed_naive={s: naive_t(d[i]) for i, s in enumerate(SEEDS)},
)
R["H1"]["NB_variants_seed_averaged"] = {
    "ratio_0.25_prespecified": nb_test(dbar, 0.25),
    "ratio_mean_test_over_outer_train": nb_test(dbar, R["design"]["ratio_test_outer_train_mean"]),
    "ratio_mean_test_over_inner_train": nb_test(dbar, R["design"]["ratio_test_inner_train_mean"]),
    "BouckaertFrank_15_replicates_1/15+0.25_df14_(shared partition: not applicable)": nb_test(d.ravel(), 0.25),
    "naive_15_replicates_df14_(pseudo-replication)": naive_t(d.ravel()),
}
save()
print("H1 NB prespecified:", json.dumps(R["H1"]["NB_seed_averaged_prespecified"]))

# ------------------------------------------------------------------ H2 / H3
Qs = Q.mean(0)                                     # [enc, agg, fold] seed-averaged
R["H2_H3_seed_averaged_RM_ANOVA"] = rm_anova(Qs)
R["RM_ANOVA_per_seed"] = {s: rm_anova(Q[i]) for i, s in enumerate(SEEDS)}
R["RM_ANOVA_v20_submitted_seed42"] = rm_anova(V)
# replicate-level permutation of the interaction F (residuals of the no-interaction model permuted within replicate)
Y3 = Q.transpose(1, 2, 0, 3).reshape(2, 6, 15)     # [enc, agg, replicate = seed x fold]
F_obs = rm_anova(Y3)["Encoder x Aggregator"]["F"]
m3 = Y3.mean()
fit = Y3.mean(1, keepdims=True) + Y3.mean(0, keepdims=True) - Y3.mean((0, 1), keepdims=True)
resid = Y3 - fit
rng = np.random.default_rng(987654321)
NPERM = 20000
cnt = 0
done = 0
while done < NPERM:
    nb = min(2000, NPERM - done)
    rb = np.repeat(resid.reshape(1, 12, 15), nb, axis=0)
    keys = rng.random((nb, 12, 15))
    idx = np.argsort(keys, axis=1)
    rb = np.take_along_axis(rb, idx, axis=1).reshape(nb, 2, 6, 15)
    Fb = interaction_F_batch(fit[None] + rb)
    cnt += int(np.sum(Fb >= F_obs - 1e-12))
    done += nb
p_perm = (cnt + 1) / (NPERM + 1)
R["H3_replicate_level_permutation"] = dict(F_obs_df=[5, 70], F_obs=F_obs, n_perm=NPERM, count_ge=cnt, p=p_perm,
                                           mc_se=math.sqrt(p_perm * (1 - p_perm) / NPERM),
                                           note="Freedman-Lane construction (residuals of the reduced model permuted within replicate); own RNG")
save()
print("H2/H3:", json.dumps(R["H2_H3_seed_averaged_RM_ANOVA"]))
print("H3 perm:", json.dumps(R["H3_replicate_level_permutation"]))

# ------------------------------------------------------------------ H4
P = Q.mean(axis=(0, 3))                            # [enc, agg] PANDA cell means (three nested seeds x five folds)
R["H4"] = {"PANDA_cell_means": {f"{e}|{a}": float(P[i, j]) for i, e in enumerate(ENC) for j, a in enumerate(AGG)}}
for tag, fn in [("primary", "h4_tcga_cells_primary.csv"), ("sensitivity", "h4_tcga_cells_sensitivity.csv")]:
    T = read_cells(AN / fn)
    R["H4"][tag] = kendall_exact(P.ravel(), T.ravel())
    R["H4"][tag]["TCGA_cells"] = {f"{e}|{a}": float(T[i, j]) for i, e in enumerate(ENC) for j, a in enumerate(AGG)}
# informational: same-protocol pairing for the submitted-protocol TCGA cells (v20 PANDA means vs primary TCGA cells)
Tp = read_cells(AN / "h4_tcga_cells_primary.csv")
R["H4"]["info_v20_PANDA_vs_primary_TCGA"] = kendall_exact(V.mean(2).ravel(), Tp.ravel())
# informational: stability of the UNI2-h TCGA ranking across the three nested seeds (6 cells each)
rows = list(csv.DictReader(open(AN / "h4_tcga_cells.csv", encoding="utf-8")))
uni2h = {s: np.array([next(float(r["qwk"]) for r in rows if r["pairing"] == "sensitivity" and r["encoder"] == "UNI2-h"
                           and r["aggregator"] == a and r["seed"] == s) for a in AGG]) for s in SEEDS}
v20u2 = np.array([next(float(r["qwk"]) for r in rows if r["pairing"] == "primary" and r["encoder"] == "UNI2-h" and r["aggregator"] == a)
                  for a in AGG])
stab = {}
for s1, s2 in itertools.combinations(SEEDS, 2):
    stab[f"TCGA UNI2-h nested seed {s1} vs {s2}"] = kendall_counts(uni2h[s1], uni2h[s2])["tau_b"]
for s in SEEDS:
    stab[f"TCGA UNI2-h nested seed {s} vs v20/primary"] = kendall_counts(uni2h[s], v20u2)["tau_b"]
    stab[f"PANDA UNI2-h nested seed {s} vs TCGA nested seed {s} (6 cells)"] = kendall_counts(Q[SEEDS.index(s), 1].mean(1), uni2h[s])["tau_b"]
    stab[f"PANDA UNI nested seed {s} cell means vs TCGA UNI v20 seed-42 (6 cells)"] = kendall_counts(Q[SEEDS.index(s), 0].mean(1), Tp[0])["tau_b"]
stab["TCGA UNI2-h per-cell SD over nested seeds"] = {a: float(np.std([uni2h[s][j] for s in SEEDS], ddof=1)) for j, a in enumerate(AGG)}
R["H4"]["info_ranking_stability"] = stab
R["H4"]["critical_values_n12"] = kendall_thresholds(12)
save()
print("H4 primary:", {k: R["H4"]["primary"][k] for k in ("tau_b", "S", "p_two_exact", "p_one_greater_exact", "scipy_p_two")})
print("H4 sensitivity:", {k: R["H4"]["sensitivity"][k] for k in ("tau_b", "S", "p_two_exact", "p_one_greater_exact", "scipy_p_two")})

# ------------------------------------------------------------------ Holm
pH1 = R["H1"]["NB_seed_averaged_prespecified"]["p_two"]
pH2 = R["H2_H3_seed_averaged_RM_ANOVA"]["Encoder"]["p"]
pH3 = R["H2_H3_seed_averaged_RM_ANOVA"]["Encoder x Aggregator"]["p"]
fam = {}
fam["H1-H3 (as in multiseed_final_2026-11-02)"] = holm({"H1": pH1, "H2": pH2, "H3": pH3})
for tag in ("primary", "sensitivity"):
    fam[f"H1-H4 {tag}, H4 two-sided (pre-specified code)"] = holm({"H1": pH1, "H2": pH2, "H3": pH3, "H4": R["H4"][tag]["p_two_exact"]})
    fam[f"H1-H4 {tag}, H4 one-sided tau>0 (docstring wording)"] = holm({"H1": pH1, "H2": pH2, "H3": pH3, "H4": R["H4"][tag]["p_one_greater_exact"]})
# what-if rows (documentation only; NOT admissible post hoc): alternative H1 statistics
pH1_one = R["H1"]["NB_seed_averaged_prespecified"]["p_one_greater"]
fam["WHAT-IF (not admissible post hoc) H1 one-sided NB, H4 primary two-sided"] = holm({"H1": pH1_one, "H2": pH2, "H3": pH3, "H4": R["H4"]["primary"]["p_two_exact"]})
fam["WHAT-IF (not admissible) H1 = 15-replicate sign-flip two-sided"] = holm({"H1": R["H1"]["signflip_15_replicates"]["p_two"], "H2": pH2, "H3": pH3, "H4": R["H4"]["primary"]["p_two_exact"]})
fam["WHAT-IF (not admissible) H1 = 5 seed-averaged sign-flip two-sided"] = holm({"H1": R["H1"]["signflip_5_seed_averaged"]["p_two"], "H2": pH2, "H3": pH3, "H4": R["H4"]["primary"]["p_two_exact"]})
fam["WHAT-IF NB ratio = mean test/inner-train"] = holm({"H1": R["H1"]["NB_variants_seed_averaged"]["ratio_mean_test_over_inner_train"]["p_two"], "H2": pH2, "H3": pH3, "H4": R["H4"]["primary"]["p_two_exact"]})
R["Holm"] = fam
R["Holm_H1_threshold_analysis"] = dict(
    H1_raw=pH1, four_times_H1=4 * pH1, three_times_H1=3 * pH1,
    rule="H1 adj = 4*pH1 if pH4 > pH1; else max(4*pH4, 3*pH1). H1 adj <= 0.05 iff pH4 <= 0.0125 (then H4 is also rejected first).",
)
save()
for k, v in fam.items():
    print(k, "->", {h: round(x, 6) for h, x in v["adjusted"].items()}, "rejected:", v["rejected_at_005"])

# ------------------------------------------------------------------ cells and 30 within-encoder pairs (compare with project JSON)
TAB = json.loads((AN / "multiseed_tables_final_2026-11-02.json").read_text(encoding="utf-8"))
NBF = math.sqrt(1 / 5 + 1 / 4)
cmp_cells, maxdiff_cells = {}, 0.0
for i, e in enumerate(ENC):
    for j, a in enumerate(AGG):
        fm = Q[:, i, j, :].mean(1)
        m, sd = fm.mean(), fm.std(ddof=1)
        tc2 = stats.t.ppf(0.975, 2)
        v = Qs[i, j]
        tc4 = stats.t.ppf(0.975, 4)
        mine = dict(mean=m, sd_seeds=sd, ci_t_seeds=[m - tc2 * sd / math.sqrt(3), m + tc2 * sd / math.sqrt(3)],
                    ci_nb_folds=[v.mean() - tc4 * v.std(ddof=1) * NBF, v.mean() + tc4 * v.std(ddof=1) * NBF],
                    legacy_mean=LEG[:, i, j, :].mean(), optimism=LEG[:, i, j, :].mean() - m)
        rep = TAB["cells"][f"{e}|{a}"]
        diffs = {k: float(np.max(np.abs(np.array(mine[k], float) - np.array(rep[k], float)))) for k in mine}
        maxdiff_cells = max(maxdiff_cells, max(diffs.values()))
        cmp_cells[f"{e}|{a}"] = dict(mine=mine, max_abs_diff=diffs)
R["cells_compare"] = dict(max_abs_diff_all=maxdiff_cells, cells=cmp_cells)
cmp_pairs, maxdiff_pairs = {}, {}
for i, e in enumerate(ENC):
    fam_p, rows_p = {}, []
    for (ja, g1), (jb, g2) in itertools.combinations(enumerate(AGG), 2):
        dd = Qs[i, jb] - Qs[i, ja]                       # project convention: by_fold = second - first (mean > 0 means g2 better)
        rr = (Q[:, i, jb, :] - Q[:, i, ja, :]).ravel()
        nb = nb_test(dd, 0.25)
        sf = signflip_exact(rr)
        nv = naive_t(dd)
        key = f"{e}|{g1}|{g2}"
        fam_p[key] = nb["p_two"]
        rows_p.append((key, dict(mean=nb["mean"], sd=nb["sd"], p_naive=nv["p_two"], p_nb=nb["p_two"], dz=nv["dz"],
                                 signflip_replicates=sf["p_two"], replicates_positive=sf["n_positive"])))
    h = holm(fam_p)["adjusted"]
    for key, mine in rows_p:
        mine["p_nb_holm15"] = h[key]
        rep = TAB["pairs"][key]
        diffs = {}
        for k2, val in mine.items():
            rv = float(rep[k2])
            diffs[k2] = abs(float(val) - rv)
        cmp_pairs[key] = dict(mine=mine, reported={k2: float(TAB["pairs"][key][k2]) for k2 in mine}, abs_diff=diffs)
        for k2, dv in diffs.items():
            maxdiff_pairs[k2] = max(maxdiff_pairs.get(k2, 0.0), dv)
R["pairs_compare"] = dict(max_abs_diff_by_field=maxdiff_pairs, pairs=cmp_pairs)
save()
print("cells max abs diff:", maxdiff_cells)
print("pairs max abs diff by field:", maxdiff_pairs)

# ------------------------------------------------------------------ E17 (legacy optimism)
delta = LEG - Q
R["E17"] = dict(mean=float(delta.mean()), sd=float(delta.std(ddof=1)), n=int(delta.size), min=float(delta.min()))

# ------------------------------------------------------------------ seed-42 submitted protocol (study quantities)
d42 = V[0, iret] - V[0, iab]
R["seed42_submitted"] = dict(
    RetNet_folds=V[0, iret].tolist(), ABMIL_folds=V[0, iab].tolist(), diffs_fold_aligned=d42.tolist(),
    naive_aligned=naive_t(d42), NB_aligned=nb_test(d42, 0.25), signflip_aligned=signflip_exact(d42),
    wilcoxon_aligned_p=float(stats.wilcoxon(d42, alternative="two-sided", method="exact").pvalue),
)
summ_ret = np.array(A1["v20_summary_fold_qwks"]["UNI"]["RetNet"])
summ_ab = np.array(A1["v20_summary_fold_qwks"]["UNI"]["ABMIL"])
dm = summ_ret - summ_ab
R["seed42_submitted"]["mispaired_by_list_position"] = dict(diffs=dm.tolist(), naive=naive_t(dm), NB=nb_test(dm, 0.25),
                                                           cohen_d_av_from_two_sds=float((summ_ret.mean() - summ_ab.mean()) /
                                                                                         math.sqrt((summ_ret.var(ddof=1) + summ_ab.var(ddof=1)) / 2)))
R["seed42_submitted"]["RM_ANOVA"] = R["RM_ANOVA_v20_submitted_seed42"]
save()
print("seed42 aligned naive:", R["seed42_submitted"]["naive_aligned"])
print("seed42 aligned NB:", R["seed42_submitted"]["NB_aligned"])
print("seed42 mispaired:", R["seed42_submitted"]["mispaired_by_list_position"]["naive"],
      "d_av", R["seed42_submitted"]["mispaired_by_list_position"]["cohen_d_av_from_two_sds"])

# ------------------------------------------------------------------ compare with r1_05_holm.json
HJ = json.loads((AN / "r1_05_holm.json").read_text(encoding="utf-8"))
R["compare_r1_05_holm"] = dict(
    h1_raw_reported=HJ["h1_raw_nb_p_full_precision"], h1_raw_mine=pH1, absdiff_raw=abs(HJ["h1_raw_nb_p_full_precision"] - pH1),
    h1_adj_reported=HJ["h1_holm_adj_full_precision"], h1_adj_mine=fam["H1-H4 primary, H4 two-sided (pre-specified code)"]["adjusted"]["H1"],
    h4_primary_two_reported=HJ["primary"]["h4_p_two_sided"], h4_primary_two_mine=R["H4"]["primary"]["p_two_exact"],
    h4_primary_one_reported_perm=HJ["primary"]["h4_p_one_sided_perm"], h4_primary_one_mine_exact=R["H4"]["primary"]["p_one_greater_exact"],
    h4_sens_two_reported=HJ["sensitivity"]["h4_p_two_sided"], h4_sens_two_mine=R["H4"]["sensitivity"]["p_two_exact"],
    h4_sens_one_reported_perm=HJ["sensitivity"]["h4_p_one_sided_perm"], h4_sens_one_mine_exact=R["H4"]["sensitivity"]["p_one_greater_exact"],
    holm_H4_primary_two_reported=HJ["primary"]["holm_H4_two_sided"],
    holm_H4_primary_two_mine=fam["H1-H4 primary, H4 two-sided (pre-specified code)"]["adjusted"]["H4"],
)
save()
print(json.dumps(R["compare_r1_05_holm"], indent=1))
print("saved", OUT)
