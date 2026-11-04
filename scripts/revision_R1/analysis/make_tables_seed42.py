"""make_tables_seed42.py -- LaTeX Tables 4, 5, 6, 6b, 9 and Supplementary Table S1 for the NCA revision
(reviewer #2 comments 1, 2, 3, 10; reviewer #3 point 1) (NCA R1, 2026-10-30).

PANDA part (seed 42, the only seed that exists today): every fold QWK is recomputed with sklearn from the raw per-fold
prediction files  G:/My Drive/CLAM_TR_Results/v20_fullscale/{UNI,UNI2-h}/predictions/{agg}_{hp}_fold{k}_predictions.json
(loader and fold-identity checks as ia01). Fold-aligned paired statistics, Holm adjustment, exact sign-flip test,
Nadeau-Bengio correction (sqrt(1/5 + 1/4)), two-way repeated-measures ANOVA with fold as the blocking factor (the ia01 OLS
projection AND an independent textbook sums-of-squares decomposition, asserted equal), ter Braak residual permutation
(10,000 permutations, default_rng(42)), Friedman, leave-one-fold-out. The slide-bootstrap CI of the pooled out-of-fold QWK
is read from ia01_results.json (B = 2000 slide resamples) after asserting that the pooled OOF QWK recomputed here equals
the ia01 value; nothing else is copied.
TCGA part (Table 9): compositions cancer-only / matched-20 / full under R1 (argmax) and R2 (E[ISUP], T = 1), the
counterfactual benign rows, and the DSPA-U-MIL confusion matrix re-scored (Hao et al., MIA 2026, Fig. 5c; matrix as
transcribed in ia02). Bootstrap B = 2000, default_rng(42): slide resamples and patient-cluster resamples (unique TCGA
patients; 103 benign patients also contribute cancer slides). Matched-20: each replicate also redraws the 20 benign slides.
Gates: RetNet - ABMIL on UNI v1 mean +0.0087 with NB p 0.0064; RetNet/UNI mean 0.9543 and pooled OOF 0.9545 (R2-10a);
       R2 0.5172 / 0.5642 / 0.6381; R1 0.4712 / 0.5231 / 0.6029; counterfactual 0.7961 / 0.7908 (ia02).
Outputs: tables_seed42_results.json, tables_seed42_report.md (this folder); ../manuscript/tables/{tab4_factorial_cis,
         tab5_fold_differences, suppS1_all_pairs, tab6_interaction, tab6b_lofo, tab9_composition}.tex
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from b1_common import (AGG, ANALYSIS, ENC, IA, K, NB, PANDA_DIR, TABLES, Gates, cluster_index_lists, e_isup,  # noqa: E402
                       load_panda, load_tcga, pct_ci, qwk, random20_qwk, write_json)

OUT_JSON = ANALYSIS / "tables_seed42_results.json"
OUT_MD = ANALYSIS / "tables_seed42_report.md"
N_PERM = 10000
B = 2000
SRC = "%% SOURCE: revision_R1/analysis/make_tables_seed42.py -> revision_R1/analysis/tables_seed42_results.json{extra} (2026-10-30)."
ENC_TEX = {"UNI": "UNI~v1", "UNI2-h": "UNI2-h"}
report = []


def say(s=""):
    print(s)
    report.append(s)


# ---------------------------------------------------------------------------------------------------------------
# statistics (ia01 definitions)
# ---------------------------------------------------------------------------------------------------------------
def paired(d):
    d = np.asarray(d, float)
    n = d.size
    m = d.mean()
    sd = d.std(ddof=1)
    tc = stats.t.ppf(0.975, n - 1)
    se_n, se_nb = sd / np.sqrt(n), sd * NB
    t_n = m / se_n if se_n > 0 else np.inf
    t_nb = m / se_nb if se_nb > 0 else np.inf
    signs = np.array(list(itertools.product([1, -1], repeat=n)))
    null = (signs * np.abs(d)).mean(1)
    return dict(diffs=d.tolist(), n_pos=int((d > 0).sum()), mean=float(m), sd=float(sd), dz=float(m / sd) if sd > 0 else float("nan"),
                p_naive=float(2 * stats.t.sf(abs(t_n), n - 1)), ci_naive=[float(m - tc * se_n), float(m + tc * se_n)],
                p_nb=float(2 * stats.t.sf(abs(t_nb), n - 1)), ci_nb=[float(m - tc * se_nb), float(m + tc * se_nb)],
                p_signflip=float(np.mean(np.abs(null) >= abs(m) - 1e-12)),
                p_wilcoxon=float(stats.wilcoxon(d, method="exact").pvalue) if np.any(d != 0) else 1.0)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def onehot(levels, n_levels):
    X = np.zeros((len(levels), n_levels))
    X[np.arange(len(levels)), levels] = 1
    return X


def rss(Xcols, y):
    X = np.column_stack(Xcols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(((y - X @ beta) ** 2).sum())


def rm_two_way_ols(Y):
    """ia01 verbatim: OLS projections, subject-interaction error terms."""
    A, Bn, S = Y.shape
    ia, ib, is_ = (g.ravel() for g in np.meshgrid(np.arange(A), np.arange(Bn), np.arange(S), indexing="ij"))
    y = Y.ravel()
    XA, XB, XS = onehot(ia, A), onehot(ib, Bn), onehot(is_, S)
    XAB, XAS, XBS = onehot(ia * Bn + ib, A * Bn), onehot(ia * S + is_, A * S), onehot(ib * S + is_, Bn * S)
    one = np.ones((y.size, 1))
    rss_full = rss([one, XA, XB, XS, XAB, XAS, XBS], y)
    df_abs = (A - 1) * (Bn - 1) * (S - 1)
    ss_a = rss([one, XB, XS, XBS], y) - rss([one, XA, XB, XS, XBS], y)
    ss_as = rss([one, XA, XB, XS, XBS], y) - rss([one, XA, XB, XS, XAS, XBS], y)
    ss_b = rss([one, XA, XS, XAS], y) - rss([one, XA, XB, XS, XAS], y)
    ss_bs = rss([one, XA, XB, XS, XAS], y) - rss([one, XA, XB, XS, XAS, XBS], y)
    ss_ab = rss([one, XA, XB, XS, XAS, XBS], y) - rss([one, XA, XB, XS, XAB, XAS, XBS], y)
    out = {"Encoder": (ss_a, A - 1, ss_as, (A - 1) * (S - 1)), "Aggregator": (ss_b, Bn - 1, ss_bs, (Bn - 1) * (S - 1)),
           "Encoder x Aggregator": (ss_ab, (A - 1) * (Bn - 1), rss_full, df_abs)}
    return {k: dict(F=(v[0] / v[1]) / (v[2] / v[3]), df=[v[1], v[3]], p=float(stats.f.sf((v[0] / v[1]) / (v[2] / v[3]), v[1], v[3])),
                    partial_eta2=v[0] / (v[0] + v[2]), SS=v[0], SS_error=v[2]) for k, v in out.items()}


def rm_two_way_ss(Y):
    """Independent check: textbook sums of squares for a two-way within-subjects design (subject = fold)."""
    A, Bn, S = Y.shape
    M = Y.mean()
    ma, mb, ms = Y.mean((1, 2)), Y.mean((0, 2)), Y.mean((0, 1))
    mab, mas, mbs = Y.mean(2), Y.mean(1), Y.mean(0)
    ss_a = Bn * S * ((ma - M) ** 2).sum()
    ss_b = A * S * ((mb - M) ** 2).sum()
    ss_s = A * Bn * ((ms - M) ** 2).sum()
    ss_ab = S * ((mab - ma[:, None] - mb[None, :] + M) ** 2).sum()
    ss_as = Bn * ((mas - ma[:, None] - ms[None, :] + M) ** 2).sum()
    ss_bs = A * ((mbs - mb[:, None] - ms[None, :] + M) ** 2).sum()
    ss_abs = ((Y - M) ** 2).sum() - ss_a - ss_b - ss_s - ss_ab - ss_as - ss_bs
    df = dict(a=A - 1, b=Bn - 1, ab=(A - 1) * (Bn - 1), as_=(A - 1) * (S - 1), bs=(Bn - 1) * (S - 1), abs_=(A - 1) * (Bn - 1) * (S - 1))
    return {"Encoder": (ss_a / df["a"]) / (ss_as / df["as_"]), "Aggregator": (ss_b / df["b"]) / (ss_bs / df["bs"]),
            "Encoder x Aggregator": (ss_ab / df["ab"]) / (ss_abs / df["abs_"])}


def interaction_F(Y):
    return rm_two_way_ss(Y)["Encoder x Aggregator"]


# ---------------------------------------------------------------------------------------------------------------
# LaTeX helpers
# ---------------------------------------------------------------------------------------------------------------
def sg(x, d=4):
    return f"${'+' if x >= 0 else '-'}{abs(x):.{d}f}$"


def ci_s(ci, d=4):
    f = lambda v: f"{'+' if v >= 0 else '-'}{abs(v):.{d}f}"  # noqa: E731
    return f"$[{f(ci[0])},\\,{f(ci[1])}]$"


def ci_u(ci, d=4):
    return f"$[{ci[0]:.{d}f},\\,{ci[1]:.{d}f}]$"


def pv(p):
    return "$<0.0001$" if p < 0.0001 else f"{min(p, 1.0):.4f}"


def diffs_tex(d):
    return ", ".join(f"{'+' if v >= 0 else '-'}{abs(v):.4f}" for v in d).join(["$", "$"]).replace(", ", ",\\,")


def m3(v):
    """difference in units of 1e-3 QWK, one decimal (same precision as 4 dp in QWK units), no negative zero."""
    r = round(v * 1000, 1)
    if r == 0:
        r = 0.0
    return f"{'+' if r >= 0 else '-'}{abs(r):.1f}"


def diffs_m(d):
    return "$" + ",\\,".join(m3(v) for v in d) + "$"


def sg_m(x):
    return f"${m3(x)}$"


def ci_m(ci):
    return f"$[{m3(ci[0])},\\,{m3(ci[1])}]$"


UNITS = "All differences are in units of $10^{-3}$ QWK (for example, $+8.7$ means $+0.0087$). "


def write_tex(name, lines):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------
def panda_part(G, res):
    data, ref = load_panda(("bestHP", "defaultHP"))
    Q = {h: np.zeros((2, 6, K)) for h in ["bestHP", "defaultHP"]}
    for (e, a, h, f), (_, lab, pred) in data.items():
        Q[h][ENC.index(e), AGG.index(a), f] = qwk(lab, pred)
    ia01 = json.loads((IA / "ia01_results.json").read_text(encoding="utf-8"))
    dmax = max(abs(Q["bestHP"][ENC.index(e), AGG.index(a), f] - ia01["per_config"][f"{e}/{a}"]["fold_qwk"][f])
               for e in ENC for a in AGG for f in range(K))
    G.check("fold QWKs recomputed vs ia01 (max |diff|, ia01 rounded to 6 dp)", dmax, 0.0, 5.01e-7)
    Qb = Q["bestHP"]
    ix = {a: j for j, a in enumerate(AGG)}
    y_all = np.concatenate([ref[f][1] for f in range(K)])

    # ---- Table 4 ----
    tc = stats.t.ppf(0.975, K - 1)
    cells = {}
    for i, e in enumerate(ENC):
        for j, a in enumerate(AGG):
            v = Qb[i, j]
            m, sd1 = float(v.mean()), float(v.std(ddof=1))
            pooled_pred = np.concatenate([data[(e, a, "bestHP", f)][2] for f in range(K)])
            pooled = qwk(y_all, pooled_pred)
            assert abs(pooled - ia01["per_config"][f"{e}/{a}"]["pooled_oof"]) < 1e-12, (e, a)
            cells[f"{e}/{a}"] = dict(fold_qwk=v.tolist(), mean=m, sd1=sd1, sd0=float(v.std(ddof=0)),
                                     t_ci=[m - tc * sd1 / np.sqrt(K), m + tc * sd1 / np.sqrt(K)],
                                     nb_ci=[m - tc * sd1 * NB, m + tc * sd1 * NB], pooled_oof=pooled,
                                     slide_ci=ia01["per_config"][f"{e}/{a}"]["slide_ci"], slide_ci_source="ia01_results.json (B = 2000)")
    res["table4"] = cells
    G.check("RetNet / UNI v1 mean fold QWK (Table 2 0.9543)", cells["UNI/RetNet"]["mean"], 0.9543, 5e-5)
    G.check("RetNet / UNI v1 pooled out-of-fold QWK (Table 4 0.9545)", cells["UNI/RetNet"]["pooled_oof"], 0.9545, 5e-5)
    # UNI2-h ABMIL provenance (same-seed re-run of fold 0)
    summ = json.loads((PANDA_DIR / "UNI2-h" / "v20_final_summary.json").read_text(encoding="utf-8"))["experiments"]["ABMIL_bestHP"]["fold_qwks"]
    ours = Qb[1, 0]
    only_summary = [float(s) for s in summ if np.min(np.abs(ours - s)) > 5e-5]
    only_files = [float(o) for o in ours if np.min(np.abs(np.array(summ) - o)) > 5e-5]
    res["uni2h_abmil_provenance"] = dict(summary_fold_qwks=summ, file_fold_qwks=ours.tolist(), only_in_summary=only_summary, only_in_files=only_files,
                                         mean_files=float(ours.mean()), mean_summary=float(np.mean(summ)))

    # ---- pairs + key contrasts ----
    res["pairs"] = {}
    for i, e in enumerate(ENC):
        fam = []
        for (ja, a), (jb, b) in itertools.combinations(enumerate(AGG), 2):
            r = paired(Qb[i, ja] - Qb[i, jb])
            r.update(encoder=e, A=a, B=b)
            fam.append(r)
        for r, h1, h2 in zip(fam, holm([r["p_naive"] for r in fam]), holm([r["p_nb"] for r in fam])):
            r["p_naive_holm15"], r["p_nb_holm15"] = float(h1), float(h2)
            res["pairs"][f"{e}/{r['A']} - {r['B']}"] = r
    key = [
        ("RetNet (UNI~v1) $-$ ABMIL (UNI~v1)", "RetNet(UNI) - ABMIL(UNI)  [paper headline]", Qb[0, ix["RetNet"]] - Qb[0, ix["ABMIL"]]),
        ("RetNet (UNI~v1) $-$ ABMIL (UNI2-h)", "RetNet(UNI) - ABMIL(UNI2-h)  [paper C2]", Qb[0, ix["RetNet"]] - Qb[1, ix["ABMIL"]]),
        ("SMRN (UNI2-h) $-$ ABMIL (UNI2-h)", "SMRN(UNI2-h) - ABMIL(UNI2-h)", Qb[1, ix["SpatialMultRetNet"]] - Qb[1, ix["ABMIL"]]),
        ("RetNet (UNI~v1) $-$ SMRN (UNI~v1)", "RetNet(UNI) - SMRN(UNI)", Qb[0, ix["RetNet"]] - Qb[0, ix["SpatialMultRetNet"]]),
        ("SMRN (UNI2-h) $-$ RetNet (UNI2-h)", "SMRN(UNI2-h) - RetNet(UNI2-h)  [the rank-reversal cell]", Qb[1, ix["SpatialMultRetNet"]] - Qb[1, ix["RetNet"]]),
        ("RetNet (UNI~v1) $-$ RetNet (UNI2-h)", "RetNet(UNI) - RetNet(UNI2-h)", Qb[0, ix["RetNet"]] - Qb[1, ix["RetNet"]]),
        ("SMRN (UNI~v1) $-$ SMRN (UNI2-h)", "SMRN(UNI) - SMRN(UNI2-h)", Qb[0, ix["SpatialMultRetNet"]] - Qb[1, ix["SpatialMultRetNet"]]),
        ("Encoder main effect: UNI~v1 $-$ UNI2-h (mean of 6 aggregators)", "Encoder mean effect: UNI - UNI2-h (averaged over 6 aggregators)", Qb[0].mean(0) - Qb[1].mean(0)),
        ("DiD rank reversal: (RetNet $-$ SMRN)$_{\\mathrm{UNI\\,v1}}$ $-$ (RetNet $-$ SMRN)$_{\\mathrm{UNI2\\text{-}h}}$",
         "DiD rank reversal: (RetNet-SMRN)(UNI) - (RetNet-SMRN)(UNI2-h)",
         (Qb[0, ix["RetNet"]] - Qb[0, ix["SpatialMultRetNet"]]) - (Qb[1, ix["RetNet"]] - Qb[1, ix["SpatialMultRetNet"]])),
        ("DiD aggregator gain: (RetNet $-$ ABMIL)$_{\\mathrm{UNI\\,v1}}$ $-$ (RetNet $-$ ABMIL)$_{\\mathrm{UNI2\\text{-}h}}$",
         "DiD aggregator gain: (RetNet-ABMIL)(UNI) - (RetNet-ABMIL)(UNI2-h)",
         (Qb[0, ix["RetNet"]] - Qb[0, ix["ABMIL"]]) - (Qb[1, ix["RetNet"]] - Qb[1, ix["ABMIL"]])),
        ("HP regime: best-HP $-$ default-HP (mean of 12 cells)", "HP regime: bestHP - defaultHP (averaged over 12 enc x agg cells)",
         Q["bestHP"].mean((0, 1)) - Q["defaultHP"].mean((0, 1))),
    ]
    kc = []
    for tex, lab, d in key:
        r = paired(d)
        r.update(tex=tex, label=lab)
        r["matches_ia01"] = bool(np.allclose(np.round(d, 5), ia01["contrasts"][lab]["diffs"], atol=1e-9))
        kc.append(r)
    for r, h1, h2 in zip(kc, holm([r["p_naive"] for r in kc]), holm([r["p_nb"] for r in kc])):
        r["p_naive_holm11"], r["p_nb_holm11"] = float(h1), float(h2)
    main6 = kc[:6]
    for r, h1, h2 in zip(main6, holm([r["p_naive"] for r in main6]), holm([r["p_nb"] for r in main6])):
        r["p_naive_holm6"], r["p_nb_holm6"] = float(h1), float(h2)
    res["key_contrasts"] = kc
    G.check("RetNet - ABMIL (UNI v1) fold-aligned mean difference", kc[0]["mean"], 0.0087, 5e-5)
    G.check("RetNet - ABMIL (UNI v1) Nadeau-Bengio p", kc[0]["p_nb"], 0.0064, 5e-5)
    G.check("key contrasts: per-fold differences identical to ia01 (count of 11)", sum(r["matches_ia01"] for r in kc), 11, 0)

    # ---- RM-ANOVA, permutation, Friedman ----
    an = rm_two_way_ols(Qb)
    an_ss = rm_two_way_ss(Qb)
    dF = max(abs(an[k]["F"] - an_ss[k]) for k in an)
    G.check("RM-ANOVA: OLS projection vs textbook SS (max |F diff|)", dF, 0.0, 1e-8)
    G.check("RM-ANOVA interaction F (ia01 1.321)", an["Encoder x Aggregator"]["F"], 1.3213, 5e-4)
    A_, B_, S_ = Qb.shape
    ia_, ib_, is_ = (g.ravel() for g in np.meshgrid(np.arange(A_), np.arange(B_), np.arange(S_), indexing="ij"))
    yv = Qb.ravel()
    Xred = np.column_stack([np.ones((yv.size, 1)), onehot(ia_, A_), onehot(ib_, B_), onehot(is_, S_), onehot(ia_ * S_ + is_, A_ * S_), onehot(ib_ * S_ + is_, B_ * S_)])
    beta, *_ = np.linalg.lstsq(Xred, yv, rcond=None)
    fitted = (Xred @ beta).reshape(A_, B_, S_)
    resid = Qb - fitted
    F_obs = interaction_F(Qb)
    rng = np.random.default_rng(42)
    cnt = 0
    for _ in range(N_PERM):
        r = resid.copy()
        for s in range(S_):
            flat = r[:, :, s].ravel()
            rng.shuffle(flat)
            r[:, :, s] = flat.reshape(A_, B_)
        cnt += interaction_F(fitted + r) >= F_obs - 1e-12
    p_perm = (cnt + 1) / (N_PERM + 1)
    D = (Qb[0] - Qb[1]).T
    fr = stats.friedmanchisquare(*[D[:, j] for j in range(6)])
    res["rm_anova"] = an
    res["interaction_permutation"] = dict(p=float(p_perm), n_perm=N_PERM, method="ter Braak residual permutation within fold (reduced model without the interaction)")
    res["friedman"] = dict(chi2=float(fr.statistic), df=5, p=float(fr.pvalue), data="per-fold encoder differences (UNI - UNI2-h) across the 6 aggregators")

    # ---- leave-one-fold-out ----
    lofo = []
    for f in range(K):
        keep = [g for g in range(K) if g != f]
        m = Qb[:, :, keep].mean(2)
        an4 = rm_two_way_ols(Qb[:, :, keep])["Encoder x Aggregator"]
        lofo.append(dict(left_out=f, best_UNI=AGG[int(m[0].argmax())], best_UNI_mean=float(m[0].max()),
                         best_UNI2h=AGG[int(m[1].argmax())], best_UNI2h_mean=float(m[1].max()),
                         margin_UNI=float(m[0, ix["RetNet"]] - m[0, ix["SpatialMultRetNet"]]),
                         margin_UNI2h=float(m[1, ix["RetNet"]] - m[1, ix["SpatialMultRetNet"]]),
                         interaction_F=float(an4["F"]), interaction_df=an4["df"], interaction_p=float(an4["p"])))
    mall = Qb.mean(2)
    lofo_all = dict(best_UNI=AGG[int(mall[0].argmax())], best_UNI_mean=float(mall[0].max()), best_UNI2h=AGG[int(mall[1].argmax())],
                    best_UNI2h_mean=float(mall[1].max()), margin_UNI=float(mall[0, ix["RetNet"]] - mall[0, ix["SpatialMultRetNet"]]),
                    margin_UNI2h=float(mall[1, ix["RetNet"]] - mall[1, ix["SpatialMultRetNet"]]),
                    interaction_F=an["Encoder x Aggregator"]["F"], interaction_df=an["Encoder x Aggregator"]["df"], interaction_p=an["Encoder x Aggregator"]["p"])
    res["lofo"] = lofo
    res["lofo_all_folds"] = lofo_all
    for f in range(K):
        assert lofo[f]["best_UNI"] == ia01["leave_one_fold_out"][str(f)]["best_UNI"] and lofo[f]["best_UNI2h"] == ia01["leave_one_fold_out"][str(f)]["best_UNI2h"]
    return Qb, cells, kc


# ---------------------------------------------------------------------------------------------------------------
def tcga_part(G, res):
    D = load_tcga()
    yc, yb, yf = D["y_c"], D["y_b"], D["y_f"]
    preds = {"R1": (D["arg_c"], D["arg_b"]), "R2": (e_isup(D["P_c"]), e_isup(D["P_b"]))}
    rng_cf = np.random.default_rng(42)
    ninety_full = np.zeros(len(yb), int)
    ninety_full[rng_cf.choice(len(yb), 12, replace=False)] = 1          # 106 / 118 = 89.8 % correct, rest ISUP 1 (ia02)
    ninety20 = np.array([0] * 18 + [1] * 2)                                 # DSPA-U-MIL benign row: 18 / 20 correct, 2 -> ISUP 1
    scen = {}
    for rule, (pc, pb) in preds.items():
        scen[f"{rule} observed"] = dict(pc=pc, pb_full=pb, pb20=None)
        scen[f"{rule} cancer + benign all ISUP 0"] = dict(pc=pc, pb_full=np.zeros(len(yb), int), pb20=np.zeros(20, int))
        scen[f"{rule} cancer + benign 90% ISUP 0"] = dict(pc=pc, pb_full=ninety_full, pb20=ninety20)
    r20_idx = [np.random.default_rng(s).choice(len(yb), 20, replace=False) for s in range(1, 21)]
    rng = np.random.default_rng(42)
    sl_c = [rng.integers(0, len(yc), len(yc)) for _ in range(B)]
    sl_f = [rng.integers(0, len(yf), len(yf)) for _ in range(B)]
    cl_c = cluster_index_lists(D["pat_c"], B, rng)
    cl_f = cluster_index_lists(D["pat_f"], B, rng)
    draws = [rng.choice(len(yb), 20, replace=False) for _ in range(B)]
    out = {}
    for name, s in scen.items():
        pc, pbf = s["pc"], s["pb_full"]
        pf = np.concatenate([pc, pbf])
        if s["pb20"] is None:
            m20 = np.array([qwk(np.concatenate([yc, yb[i]]), np.concatenate([pc, pbf[i]])) for i in r20_idx])
        else:
            m20 = np.array([qwk(np.concatenate([yc, np.zeros(20, int)]), np.concatenate([pc, s["pb20"]]))] * 20)

        def m20_boot(idx_c):
            vals = []
            for ic, dr in zip(idx_c, draws):
                pb_ = pbf[dr] if s["pb20"] is None else s["pb20"]
                vals.append(qwk(np.concatenate([yc[ic], np.zeros(20, int)]), np.concatenate([pc[ic], pb_])))
            return pct_ci(vals)
        out[name] = dict(
            cancer_only=dict(n=len(yc), qwk=qwk(yc, pc), slide_ci=pct_ci([qwk(yc[i], pc[i]) for i in sl_c]), patient_ci=pct_ci([qwk(yc[i], pc[i]) for i in cl_c])),
            matched20=dict(n=len(yc) + 20, mean=float(m20.mean()), sd1=float(m20.std(ddof=1)), sd0=float(m20.std(ddof=0)),
                           slide_ci=m20_boot(sl_c), patient_ci=m20_boot(cl_c)),
            full=dict(n=len(yf), qwk=qwk(yf, pf), slide_ci=pct_ci([qwk(yf[i], pf[i]) for i in sl_f]), patient_ci=pct_ci([qwk(yf[i], pf[i]) for i in cl_f])))
    G.check("R2 cancer-only", out["R2 observed"]["cancer_only"]["qwk"], 0.5172, 5e-5)
    G.check("R2 matched-20 mean", out["R2 observed"]["matched20"]["mean"], 0.5642, 5e-5)
    G.check("R2 full cohort", out["R2 observed"]["full"]["qwk"], 0.6381, 5e-5)
    G.check("R1 cancer-only", out["R1 observed"]["cancer_only"]["qwk"], 0.4712, 5e-5)
    G.check("R1 matched-20 mean", out["R1 observed"]["matched20"]["mean"], 0.5231, 5e-5)
    G.check("R1 full cohort", out["R1 observed"]["full"]["qwk"], 0.6029, 5e-5)
    G.check("R2 full, benign perfect (ia02 0.7961)", out["R2 cancer + benign all ISUP 0"]["full"]["qwk"], 0.7961, 5e-5)
    G.check("R2 full, benign 90% (ia02 0.7908)", out["R2 cancer + benign 90% ISUP 0"]["full"]["qwk"], 0.7908, 5e-5)
    m20chk = random20_qwk(yc, preds["R2"][0], yb, preds["R2"][1])
    assert abs(m20chk.mean() - out["R2 observed"]["matched20"]["mean"]) < 1e-12
    # DSPA-U-MIL confusion matrix (rows = true ISUP 0..5, cols = predicted), Hao et al. MIA 2026 Fig. 5c, as transcribed in ia02
    dspa = np.array([[18, 2, 0, 0, 0, 0], [2, 25, 13, 1, 1, 2], [1, 17, 66, 28, 13, 1], [0, 7, 40, 10, 24, 11], [0, 0, 5, 4, 38, 18], [1, 0, 7, 12, 28, 74]], int)
    yt = np.concatenate([[i] * int(dspa[i].sum()) for i in range(6)]).astype(int)
    yp = np.concatenate([np.repeat(np.arange(6), dspa[i]) for i in range(6)]).astype(int)
    res["dspa_rescored"] = dict(full_n=int(len(yt)), full=qwk(yt, yp), cancer_n=int((yt > 0).sum()), cancer_only=qwk(yt[yt > 0], yp[yt > 0]),
                                source="Hao et al. 2026 (MIA) Fig. 5c single confusion matrix; reported Table 2 mean over five fold-models 0.794 +/- 0.042")
    G.check("DSPA-U-MIL matrix re-scored, full (ia02 0.7545)", res["dspa_rescored"]["full"], 0.7545, 5e-5)
    G.check("DSPA-U-MIL matrix re-scored, cancer rows 6-class weights (ia02 0.7013)", res["dspa_rescored"]["cancer_only"], 0.7013, 5e-5)
    res["table9"] = out
    return out


# ---------------------------------------------------------------------------------------------------------------
def latex(res, cells, kc):
    an, lofo = res["rm_anova"], res["lofo"]
    prov = res["uni2h_abmil_provenance"]
    # ---------------- Table 4 ----------------
    L = [SRC.format(extra=" + independent_audit/ia01_results.json (slide-bootstrap CIs)"), "\\begin{table}[!t]", "\\centering",
         ("\\caption{Within-distribution QWK on PANDA for the twelve best-HP encoder--aggregator configurations (seed 42; "
          "five-fold cross-validation, $n = 9{,}128$ slides). Every interval names its resampling unit. "
          "\\emph{Mean} is the mean of the five fold-level QWKs, each computed on that fold's held-out slides; "
          "\\emph{SD} is the across-fold sample standard deviation (ddof $= 1$). "
          "\\emph{Fold $t$-CI} is mean $\\pm t_{0.975,4}\\,\\mathrm{SD}/\\sqrt{5}$, which treats the folds as independent and is therefore optimistic; "
          "\\emph{NB-CI} is the Nadeau--Bengio corrected interval, mean $\\pm t_{0.975,4}\\,\\mathrm{SD}\\sqrt{1/5 + 1/4}$, which accounts for the overlap of the training sets. "
          "\\emph{Pooled OOF} is the QWK of the 9{,}128 concatenated out-of-fold predictions; it differs from the mean of the fold QWKs "
          "(for RetNet on UNI~v1: " + f"{cells['UNI/RetNet']['pooled_oof']:.4f} versus {cells['UNI/RetNet']['mean']:.4f}" + "). "
          "\\emph{Slide-bootstrap CI} resamples the pooled out-of-fold predictions ($B = 2{,}000$ slide resamples); it conditions on the trained models and captures "
          "test-sampling noise only, not training variance. The best mean per encoder is in bold. "
          "The UNI2-h ABMIL row uses the archived per-slide prediction files, whose fold-0 file comes from a same-seed re-run "
          f"(fold QWK {prov['only_in_files'][0]:.4f} versus {prov['only_in_summary'][0]:.4f} in the run summary used for the submitted table); "
          f"this lowers its mean from {prov['mean_summary']:.4f} to {prov['mean_files']:.4f}. Results for seeds 43 and 44 are pending.}}"),
         "\\label{tab:factorial}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lccccccc}", "\\toprule",
         "Aggregator & Mean & SD & Fold $t$-CI & NB-CI & Pooled OOF & \\makecell{Slide-bootstrap\\\\CI} & \\makecell{Seeds\\\\43/44} \\\\", "\\midrule"]
    for i, e in enumerate(ENC):
        best = max(AGG, key=lambda a: cells[f"{e}/{a}"]["mean"])
        if i > 0:
            L.append("\\addlinespace[3pt]")
        L.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{ENC_TEX[e]}}}}} \\\\")
        for j, a in enumerate(AGG):
            c = cells[f"{e}/{a}"]
            mean = f"$\\mathbf{{{c['mean']:.4f}}}$" if a == best else f"{c['mean']:.4f}"
            L.append(f"{a} & {mean} & {c['sd1']:.4f} & {ci_u(c['t_ci'], 3)} & {ci_u(c['nb_ci'], 3)} & {c['pooled_oof']:.4f} & {ci_u(c['slide_ci'], 3)} & [pending] \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write_tex("tab4_factorial_cis.tex", L)

    # ---------------- Table 5 (main-text subset) ----------------
    L = [SRC.format(extra=""), "\\begin{table}[!t]", "\\centering",
         ("\\caption{Fold-level paired differences in QWK for the six contrasts discussed in the text (PANDA, best-HP, seed 42). "
          "Folds are aligned by index (fold $k$ of one configuration is paired with fold $k$ of the other; all configurations share identical held-out slides). "
          "SMRN denotes SpatialMultRetNet. $d_z$ is the mean difference divided by its across-fold SD. $p_t$ is the naive paired $t$-test, which treats the "
          "five folds as independent; $p_{\\mathrm{NB}}$ and the NB 95\\% CI use the Nadeau--Bengio variance inflation $\\sqrt{1/5 + 1/4}$; "
          "$p_{\\mathrm{NB}}^{\\mathrm{Holm}}$ is Holm-adjusted across these six contrasts. The exact sign-flip test enumerates all $2^5 = 32$ sign patterns, "
          "so its smallest attainable two-sided $p$ is $0.0625$. " + UNITS + "All 30 within-encoder pairs and five further contrasts are in Supplementary Table~S1.}"),
         "\\label{tab:fold-differences}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lcccccccc}", "\\toprule",
         "Contrast & Per-fold $\\Delta$ (folds 0--4) & Mean $\\Delta$ & NB 95\\% CI & $d_z$ & $p_t$ & $p_{\\mathrm{NB}}$ & $p_{\\mathrm{NB}}^{\\mathrm{Holm}}$ & Sign-flip $p$ \\\\", "\\midrule"]
    for r in kc[:6]:
        L.append(f"{r['tex']} & {diffs_m(r['diffs'])} & {sg_m(r['mean'])} & {ci_m(r['ci_nb'])} & ${r['dz']:.2f}$ & {pv(r['p_naive'])} & {pv(r['p_nb'])} & {pv(r['p_nb_holm6'])} & {pv(r['p_signflip'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write_tex("tab5_fold_differences.tex", L)

    # ---------------- Supplementary Table S1 ----------------
    L = [SRC.format(extra=""), "\\begin{table}[p]", "\\centering",
         ("\\caption{Supplementary Table S1a. All 30 fold-aligned within-encoder aggregator pairs on PANDA (best-HP, seed 42); "
          "difference = first minus second aggregator. Holm adjustment is applied within each encoder's 15-pair family. "
          + UNITS + "Definitions of $d_z$, $p_t$, $p_{\\mathrm{NB}}$ and the exact sign-flip test as in Table~\\ref{tab:fold-differences}; "
          "the smallest attainable sign-flip $p$ is $0.0625$. SMRN denotes SpatialMultRetNet.}"),
         "\\label{tab:S1-all-pairs}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lcccccccc}", "\\toprule",
         "Pair & Per-fold $\\Delta$ (folds 0--4) & Mean $\\Delta$ & $d_z$ & $p_t$ & $p_t^{\\mathrm{Holm}}$ & $p_{\\mathrm{NB}}$ & $p_{\\mathrm{NB}}^{\\mathrm{Holm}}$ & Sign-flip $p$ \\\\", "\\midrule"]
    for i, e in enumerate(ENC):
        if i > 0:
            L.append("\\addlinespace[3pt]")
        L.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{ENC_TEX[e]}}}}} \\\\")
        for k_, r in res["pairs"].items():
            if r["encoder"] != e:
                continue
            pair = f"{r['A']} $-$ {r['B']}".replace("SpatialMultRetNet", "SMRN")
            L.append(f"{pair} & {diffs_m(r['diffs'])} & {sg_m(r['mean'])} & ${r['dz']:.2f}$ & {pv(r['p_naive'])} & {pv(r['p_naive_holm15'])} & "
                     f"{pv(r['p_nb'])} & {pv(r['p_nb_holm15'])} & {pv(r['p_signflip'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", "",
          "\\begin{table}[p]", "\\centering",
          ("\\caption{Supplementary Table S1b. The eleven key contrasts on PANDA (best-HP, seed 42), fold-aligned, with Nadeau--Bengio (NB) "
           "corrected 95\\% CIs; Holm adjustment across the eleven contrasts. " + UNITS + "The first six are the contrasts of Table~\\ref{tab:fold-differences}, "
           "where Holm is applied across those six only. SMRN denotes SpatialMultRetNet; DiD, difference in differences; HP, hyperparameter regime.}"),
          "\\label{tab:S1-key-contrasts}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lccccccccc}", "\\toprule",
          "Contrast & Per-fold $\\Delta$ (folds 0--4) & Mean $\\Delta$ & NB 95\\% CI & $d_z$ & $p_t$ & $p_t^{\\mathrm{Holm}}$ & $p_{\\mathrm{NB}}$ & $p_{\\mathrm{NB}}^{\\mathrm{Holm}}$ & Sign-flip $p$ \\\\", "\\midrule"]
    for r in kc:
        lab = f"\\makecell[l]{{{r['tex'].replace(': ', ':\\\\ ', 1)}}}" if ": " in r["tex"] else r["tex"]
        L.append(f"{lab} & {diffs_m(r['diffs'])} & {sg_m(r['mean'])} & {ci_m(r['ci_nb'])} & ${r['dz']:.2f}$ & {pv(r['p_naive'])} & {pv(r['p_naive_holm11'])} & "
                 f"{pv(r['p_nb'])} & {pv(r['p_nb_holm11'])} & {pv(r['p_signflip'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write_tex("suppS1_all_pairs.tex", L)

    # ---------------- Table 6 (interaction) ----------------
    perm, fr = res["interaction_permutation"], res["friedman"]
    did = [r for r in kc if r["label"].startswith(("DiD", "Encoder mean"))]
    L = [SRC.format(extra=""), "\\begin{table}[!t]", "\\centering",
         ("\\caption{Test of the encoder $\\times$ aggregator interaction on PANDA (best-HP, seed 42; twelve configurations $\\times$ five folds). "
          "(a) Two-way repeated-measures ANOVA with fold as the blocking factor; each effect is tested against its interaction with fold, and "
          "partial $\\eta^2 = \\mathrm{SS}_{\\mathrm{effect}}/(\\mathrm{SS}_{\\mathrm{effect}} + \\mathrm{SS}_{\\mathrm{error}})$. "
          f"The permutation test permutes the residuals of the model without the interaction within each fold ({N_PERM:,} permutations, seed 42); "
          "the Friedman test ranks the per-fold encoder differences across the six aggregators. "
          "(b) Interaction contrasts as fold-aligned differences in differences (DiD) with Nadeau--Bengio (NB) corrected 95\\% CIs. "
          "SMRN denotes SpatialMultRetNet. Leave-one-fold-out results are in Table~\\ref{tab:interaction-lofo}.}").replace("10,000", "10{,}000"),
         "\\label{tab:interaction}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lcccc}", "\\toprule",
         "\\multicolumn{5}{l}{\\emph{(a) Repeated-measures ANOVA}} \\\\", "Source & df & $F$ & $p$ & Partial $\\eta^2$ \\\\", "\\midrule"]
    for k_ in ["Encoder", "Aggregator", "Encoder x Aggregator"]:
        v = an[k_]
        L.append(f"{k_.replace(' x ', ' $\\times$ ')} & ({v['df'][0]}, {v['df'][1]}) & {v['F']:.3f} & {pv(v['p'])} & {v['partial_eta2']:.3f} \\\\")
    L.append(f"Interaction, permutation test & -- & -- & {pv(perm['p'])} & -- \\\\")
    L.append(f"Friedman, encoder difference $\\times$ aggregator & 5 & $\\chi^2 = {fr['chi2']:.3f}$ & {pv(fr['p'])} & -- \\\\")
    L += ["\\midrule", "\\multicolumn{5}{l}{\\emph{(b) Interaction contrasts}} \\\\", "Contrast & Mean ($\\times 10^{-3}$) & NB 95\\% CI ($\\times 10^{-3}$) & $p_{\\mathrm{NB}}$ & Sign-flip $p$ \\\\", "\\midrule"]
    for r in did:
        name = r["tex"].split(": ")[0]
        L.append(f"\\makecell[l]{{{r['tex'].replace(': ', ':\\\\ ', 1)}}} & {sg_m(r['mean'])} & {ci_m(r['ci_nb'])} & {pv(r['p_nb'])} & {pv(r['p_signflip'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write_tex("tab6_interaction.tex", L)

    # ---------------- Table 6b (leave-one-fold-out) ----------------
    la = res["lofo_all_folds"]
    L = [SRC.format(extra=""), "\\begin{table}[!t]", "\\centering",
         ("\\caption{Leave-one-fold-out stability of the best aggregator per encoder and of the interaction test (PANDA, best-HP, seed 42). "
          "Each row drops one fold and recomputes the four-fold means; the margin is the RetNet minus SpatialMultRetNet (SMRN) mean QWK on each encoder; "
          "the interaction is the repeated-measures ANOVA encoder $\\times$ aggregator test on the remaining four folds.}"),
         "\\label{tab:interaction-lofo}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{ccccccc}", "\\toprule",
         "\\makecell{Left-out\\\\fold} & \\makecell{Best on UNI~v1\\\\(mean)} & \\makecell{Best on UNI2-h\\\\(mean)} & \\makecell{RetNet $-$ SMRN\\\\UNI~v1} & \\makecell{RetNet $-$ SMRN\\\\UNI2-h} & \\makecell{Interaction\\\\$F$ (df)} & $p$ \\\\", "\\midrule"]
    for r in lofo:
        L.append(f"{r['left_out']} & {r['best_UNI'].replace('SpatialMultRetNet', 'SMRN')} ({r['best_UNI_mean']:.4f}) & {r['best_UNI2h'].replace('SpatialMultRetNet', 'SMRN')} ({r['best_UNI2h_mean']:.4f}) & "
                 f"{sg(r['margin_UNI'])} & {sg(r['margin_UNI2h'])} & {r['interaction_F']:.3f} ({r['interaction_df'][0]}, {r['interaction_df'][1]}) & {pv(r['interaction_p'])} \\\\")
    L.append("\\midrule")
    L.append(f"None (all five) & {la['best_UNI'].replace('SpatialMultRetNet', 'SMRN')} ({la['best_UNI_mean']:.4f}) & {la['best_UNI2h'].replace('SpatialMultRetNet', 'SMRN')} ({la['best_UNI2h_mean']:.4f}) & "
             f"{sg(la['margin_UNI'])} & {sg(la['margin_UNI2h'])} & {la['interaction_F']:.3f} ({la['interaction_df'][0]}, {la['interaction_df'][1]}) & {pv(la['interaction_p'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write_tex("tab6b_lofo.tex", L)

    # ---------------- Table 9 (composition) ----------------
    t9, ds = res["table9"], res["dspa_rescored"]

    def cell(v, kind):
        if kind == "m20":
            head = f"{v['mean']:.4f} $\\pm$ {v['sd1']:.4f}" if v["sd1"] > 1e-9 else f"{v['mean']:.4f}"
        else:
            head = f"{v['qwk']:.4f}"
        return head, ci_u(v["slide_ci"], 3), ci_u(v["patient_ci"], 3)

    L = [SRC.format(extra=""), "\\begin{table}[!t]", "\\centering",
         ("\\caption{How the TCGA-PRAD test composition changes the zero-shot QWK of RetNet-bestHP / UNI~v1 (five-fold ensemble). "
          "R1 decodes the arg-max class; R2 (primary) rounds the expected grade $E[\\mathrm{ISUP}]$ at $T = 1$. "
          "Cancer-only: the 426 cancer Diagnostic Slides; matched-20: the 426 cancer slides plus 20 benign slides drawn at random, "
          "mean $\\pm$ sample SD (ddof $= 1$) over 20 draws (seeds 1--20), matching the composition of the published comparator \\cite{R095}; "
          "full: all 544 slides (118 benign Tissue Slides). Under each value, first interval: percentile bootstrap over slides; second: over "
          "patients (cluster bootstrap of the unique TCGA patients; 103 of the 118 benign patients also contribute cancer slides); $B = 2{,}000$, seed 42; "
          "for matched-20 each replicate also redraws the benign slides. The counterfactual rows keep the model's cancer predictions and replace the benign "
          "predictions by ISUP~0 for all benign slides, or for 90\\% of them with the rest at ISUP~1 (the benign row of the comparator's confusion matrix, 18/20); their cancer-only value is unchanged by construction. "
          f"Last row: the comparator's published single confusion matrix (Hao et al., Fig.~5c) re-scored here ({ds['cancer_n']} cancer and "
          f"{ds['full_n'] - ds['cancer_n']} benign slides); its reported mean over five fold-models is $0.794 \\pm 0.042$.}}"),
         "\\label{tab:composition}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lccc}", "\\toprule",
         "Rule / scenario & Cancer-only ($n = 426$) & Matched-20 ($n = 446$) & Full ($n = 544$) \\\\", "\\midrule"]
    rows = [("R1 (arg-max), observed", "R1 observed", True), ("R2 ($E[\\mathrm{ISUP}]$, primary), observed", "R2 observed", True),
            ("R2 cancer + benign all ISUP~0 (counterfactual)", "R2 cancer + benign all ISUP 0", False),
            ("R2 cancer + benign 90\\% ISUP~0 (counterfactual)", "R2 cancer + benign 90% ISUP 0", False),
            ("R1 cancer + benign all ISUP~0 (counterfactual)", "R1 cancer + benign all ISUP 0", False),
            ("R1 cancer + benign 90\\% ISUP~0 (counterfactual)", "R1 cancer + benign 90% ISUP 0", False)]
    for lab, key_, show_c in rows:
        v = t9[key_]
        c = cell(v["cancer_only"], "c") if show_c else ("--", "", "")
        m = cell(v["matched20"], "m20")
        f = cell(v["full"], "c")
        L.append(f"{lab} & {c[0]} & {m[0]} & {f[0]} \\\\")
        L.append(f" & {{\\scriptsize {c[1]}}} & {{\\scriptsize {m[1]}}} & {{\\scriptsize {f[1]}}} \\\\")
        L.append(f" & {{\\scriptsize {c[2]}}} & {{\\scriptsize {m[2]}}} & {{\\scriptsize {f[2]}}} \\\\")
        L.append("\\addlinespace[2pt]")
    L[-1] = "\\midrule"
    L.append(f"Comparator DSPA-U-MIL, published matrix re-scored & {ds['cancer_only']:.4f} ($n = {ds['cancer_n']}$) & {ds['full']:.4f} ($n = {ds['full_n']}$) & -- \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write_tex("tab9_composition.tex", L)


# ---------------------------------------------------------------------------------------------------------------
def main():
    G = Gates()
    res = {}
    say("# Tables 4, 5, 6, 6b, 9 and Supp S1 (seed 42) -- B1\n")
    Qb, cells, kc = panda_part(G, res)
    tcga_part(G, res)
    res["gates"] = G.rows
    say("## Gates")
    for r in G.rows:
        say(f"- {r['status']}: {r['name']}: {r['got']:.6f} (expected {r['want']})")
    if not G.all_pass():
        write_json(OUT_JSON, res)
        OUT_MD.write_text("\n".join(report), encoding="utf-8")
        raise SystemExit("gate failure -- tables not written")
    latex(res, cells, kc)

    say("\n## Table 4 (best-HP, seed 42)")
    say("| encoder | aggregator | mean | SD ddof1 | fold t-CI | NB-CI | pooled OOF | slide-bootstrap CI |")
    say("|---|---|---|---|---|---|---|---|")
    for k_, c in cells.items():
        e, a = k_.split("/")
        say(f"| {e} | {a} | {c['mean']:.4f} | {c['sd1']:.4f} | [{c['t_ci'][0]:.4f}, {c['t_ci'][1]:.4f}] | [{c['nb_ci'][0]:.4f}, {c['nb_ci'][1]:.4f}] | "
            f"{c['pooled_oof']:.4f} | [{c['slide_ci'][0]:.4f}, {c['slide_ci'][1]:.4f}] |")
    pv_ = res["uni2h_abmil_provenance"]
    say(f"UNI2-h ABMIL provenance: fold value only in files {pv_['only_in_files']}, only in summary {pv_['only_in_summary']}; mean files {pv_['mean_files']:.4f} vs summary {pv_['mean_summary']:.4f}.")
    say("\n## Key contrasts (fold-aligned)")
    say("| contrast | mean | NB CI | dz | p naive | p NB | p NB Holm (6 main) | p NB Holm (11) | sign-flip p |")
    say("|---|---|---|---|---|---|---|---|---|")
    for r in kc:
        say(f"| {r['label']} | {r['mean']:+.4f} | [{r['ci_nb'][0]:+.4f}, {r['ci_nb'][1]:+.4f}] | {r['dz']:.2f} | {r['p_naive']:.4f} | {r['p_nb']:.4f} | "
            f"{r.get('p_nb_holm6', float('nan')):.4f} | {r['p_nb_holm11']:.4f} | {r['p_signflip']:.4f} |")
    say("\n## Interaction")
    for k_, v in res["rm_anova"].items():
        say(f"- {k_}: F({v['df'][0]},{v['df'][1]}) = {v['F']:.4f}, p = {v['p']:.4f}, partial eta^2 = {v['partial_eta2']:.4f}")
    say(f"- permutation p = {res['interaction_permutation']['p']:.4f} ({N_PERM} perms, seed 42; ia01 reported 0.3091 with 5000 perms, seed 20261030)")
    say(f"- Friedman chi2(5) = {res['friedman']['chi2']:.3f}, p = {res['friedman']['p']:.4f}")
    say("- Leave-one-fold-out: " + "; ".join(f"fold {r['left_out']} out -> best UNI {r['best_UNI']}, best UNI2-h {r['best_UNI2h']}, interaction p {r['interaction_p']:.3f}" for r in res["lofo"]))
    say("\n## Table 9 (TCGA compositions)")
    say("| scenario | cancer-only [slide CI] [patient CI] | matched-20 mean +/- SD1 [slide CI] [patient CI] | full [slide CI] [patient CI] |")
    say("|---|---|---|---|")
    for k_, v in res["table9"].items():
        c, m, f = v["cancer_only"], v["matched20"], v["full"]
        say(f"| {k_} | {c['qwk']:.4f} [{c['slide_ci'][0]:.3f}, {c['slide_ci'][1]:.3f}] [{c['patient_ci'][0]:.3f}, {c['patient_ci'][1]:.3f}] | "
            f"{m['mean']:.4f} +/- {m['sd1']:.4f} [{m['slide_ci'][0]:.3f}, {m['slide_ci'][1]:.3f}] [{m['patient_ci'][0]:.3f}, {m['patient_ci'][1]:.3f}] | "
            f"{f['qwk']:.4f} [{f['slide_ci'][0]:.3f}, {f['slide_ci'][1]:.3f}] [{f['patient_ci'][0]:.3f}, {f['patient_ci'][1]:.3f}] |")
    ds = res["dspa_rescored"]
    say(f"DSPA-U-MIL published matrix re-scored: cancer-only {ds['cancer_only']:.4f} (n = {ds['cancer_n']}), full {ds['full']:.4f} (n = {ds['full_n']}).")
    write_json(OUT_JSON, res)
    OUT_MD.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON.name}, {OUT_MD.name} and 6 .tex tables")


if __name__ == "__main__":
    main()
