"""NCA revision R1 -- Reviewer #2 comments 1, 2 and 10 (PANDA statistics, $0 local).

Source of truth: the per-slide out-of-fold prediction files written by the v20 notebooks,
    G:/My Drive/CLAM_TR_Results/v20_fullscale/{UNI,UNI2-h}/predictions/{agg}_bestHP_fold{k}_predictions.json
Each file holds slide_ids, argmax predictions and labels for one held-out fold, so every
per-fold QWK below is tied to an explicit fold index.

Why not docs/_v20_results_extracted.txt: its `fold_qwks` lists hold the right values but NOT
in fold order (e.g. ABMIL lists folds 3,2,1,0,4 and RetNet lists 2,1,4,3,0), so pairing them
by list position compares different folds. The first version of this script did exactly that;
this version replaces it.

Checks run before any statistics:
  1. our QWK reproduces the fold QWKs in retention_ablation_per_fold.csv (full precision) and
     the multiset of the extracted fold_qwks lists (4 dp) for every config;
  2. every config (both encoders) uses the same slides in fold k, with the same labels.

Comment 1: encoder x aggregator interaction (RM-ANOVA, within-fold permutation, Friedman,
           difference-in-difference contrasts with naive and overlap-corrected CIs, plus a
           slide-level paired bootstrap on pooled out-of-fold predictions).
Comment 2: fold-aligned paired differences, naive vs Nadeau-Bengio corrected t, exact Wilcoxon,
           exact sign-flip permutation, plus slide-level paired bootstrap / permutation.
Comment 10: mean-of-fold QWK vs pooled out-of-fold QWK, and the different CI types.

Caveat: folds share 75% of training data and the initialisation seed (42); fold-level tests treat
them as replicates. Slide-level resampling only captures test-set sampling variability, not
training variability. Multi-seed / repeated CV is the proper fix (comment 12).
"""
import csv
import json
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[4]
DRIVE = Path("G:/My Drive/CLAM_TR_Results/v20_fullscale")
EXTRACTED = ROOT / "docs" / "_v20_results_extracted.txt"
ABLATION = DRIVE / "retention_ablation" / "retention_ablation_per_fold.csv"
OUT_JSON = Path(__file__).with_name("r2c1_c2_results.json")

ENCODERS = ["UNI", "UNI2-h"]
AGGS = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
K = 5
NB_FACTOR = 1 / K + 1 / 4          # Nadeau-Bengio: 1/k + n_test/n_train
N_CLASSES = 6
B_BOOT = 2000
RNG = np.random.default_rng(42)


def qwk(y, p, n=N_CLASSES):
    """Quadratic-weighted kappa, paper Eq. (8)."""
    o = np.bincount(y * n + p, minlength=n * n).reshape(n, n).astype(float)
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    i, j = np.indices((n, n))
    w = (i - j) ** 2 / (n - 1) ** 2
    return 1 - (w * o).sum() / (w * e).sum()


def qwk_boot(y, p_list, idx, n=N_CLASSES):
    """QWK for several prediction vectors on bootstrap index matrix idx (B, N)."""
    i, j = np.indices((n, n))
    w = ((i - j) ** 2 / (n - 1) ** 2).ravel()
    out = []
    for p in p_list:
        codes = y[idx] * n + p[idx]                                   # (B, N)
        o = np.apply_along_axis(np.bincount, 1, codes, minlength=n * n).astype(float)
        rows = o.reshape(-1, n, n).sum(2)
        cols = o.reshape(-1, n, n).sum(1)
        e = (rows[:, :, None] * cols[:, None, :]).reshape(-1, n * n) / o.sum(1, keepdims=True)
        out.append(1 - (o * w).sum(1) / (e * w).sum(1))
    return out


def load():
    data = {}
    for e, a, f in product(ENCODERS, AGGS, range(K)):
        d = json.loads((DRIVE / e / "predictions" / f"{a}_bestHP_fold{f}_predictions.json")
                       .read_text(encoding="utf-8"))
        data[(e, a, f)] = (np.array(d["slide_ids"]), np.array(d["labels"], int),
                           np.array(d["predictions"], int))
    return data


def extracted_fold_lists():
    lists, enc, arch = {}, None, None
    for line in EXTRACTED.read_text(encoding="utf-8").splitlines():
        if line.startswith("## UNI2-h ENCODER"):
            enc = "UNI2-h"
        elif line.startswith("## UNI ENCODER"):
            enc = "UNI"
        m = re.match(r"^\s+(\w+)_bestHP: binary_acc", line)
        if m:
            arch = m.group(1)
        m = re.match(r"^\s+fold_qwks:\s+\[(.*)\]", line)
        if m and enc and arch:
            lists[(enc, arch)] = sorted(float(x) for x in m.group(1).split(","))
    return lists


def paired_block(d, label):
    d = np.asarray(d, float)
    n = d.size
    mean, sd = d.mean(), d.std(ddof=1)
    tcrit = stats.t.ppf(0.975, n - 1)
    se_naive, se_nb = sd / np.sqrt(n), sd * np.sqrt(NB_FACTOR)
    signs = np.array(list(product([1, -1], repeat=n)))
    null = (signs * np.abs(d)).mean(axis=1)
    return {
        "label": label,
        "per_fold_diff": [round(x, 4) for x in d.tolist()],
        "folds_positive": int((d > 0).sum()),
        "mean_diff": mean, "sd_diff_ddof1": sd, "cohens_dz": mean / sd,
        "naive_t": {"t": mean / se_naive, "p": 2 * stats.t.sf(abs(mean / se_naive), n - 1),
                    "ci95": [mean - tcrit * se_naive, mean + tcrit * se_naive]},
        "nadeau_bengio_t": {"t": mean / se_nb, "p": 2 * stats.t.sf(abs(mean / se_nb), n - 1),
                            "ci95": [mean - tcrit * se_nb, mean + tcrit * se_nb]},
        "wilcoxon_exact_p": float(stats.wilcoxon(d, method="exact").pvalue),
        "signflip_exact_p": float(np.mean(np.abs(null) >= abs(mean) - 1e-12)),
    }


def rm_oneway_F(y):
    n, k = y.shape[-2], y.shape[-1]
    g = y.mean(axis=(-2, -1), keepdims=True)
    ss_t = n * ((y.mean(axis=-2, keepdims=True) - g) ** 2).sum(axis=(-2, -1))
    ss_s = k * ((y.mean(axis=-1, keepdims=True) - g) ** 2).sum(axis=(-2, -1))
    ss_e = ((y - g) ** 2).sum(axis=(-2, -1)) - ss_t - ss_s
    return (ss_t / (k - 1)) / (ss_e / ((k - 1) * (n - 1)))


def rm_twoway(Y):
    a, b, n = Y.shape
    g = Y.mean()
    mA, mB, mS = Y.mean((1, 2)), Y.mean((0, 2)), Y.mean((0, 1))
    mAB, mAS, mBS = Y.mean(2), Y.mean(1), Y.mean(0)
    ss = {"A": b * n * ((mA - g) ** 2).sum(), "B": a * n * ((mB - g) ** 2).sum(),
          "AB": n * ((mAB - mA[:, None] - mB[None] + g) ** 2).sum(),
          "AS": b * ((mAS - mA[:, None] - mS[None] + g) ** 2).sum(),
          "BS": a * ((mBS - mB[:, None] - mS[None] + g) ** 2).sum()}
    r = (Y - mAB[:, :, None] - mAS[:, None] - mBS[None] + mA[:, None, None]
         + mB[None, :, None] + mS[None, None] - g)
    ss["ABS"] = (r ** 2).sum()
    df = {"A": a - 1, "B": b - 1, "AB": (a - 1) * (b - 1), "AS": (a - 1) * (n - 1),
          "BS": (b - 1) * (n - 1), "ABS": (a - 1) * (b - 1) * (n - 1)}
    out = {}
    for eff, err in [("A", "AS"), ("B", "BS"), ("AB", "ABS")]:
        F = (ss[eff] / df[eff]) / (ss[err] / df[err])
        out[eff] = {"F": F, "df": [df[eff], df[err]], "p": stats.f.sf(F, df[eff], df[err]),
                    "partial_eta2": ss[eff] / (ss[eff] + ss[err])}
    return out


def main():
    data = load()

    # ---- check 2: identical folds across all 12 configs ----
    ref = {f: data[("UNI", "ABMIL", f)] for f in range(K)}
    for (e, a, f), (ids, lab, _) in data.items():
        o = np.argsort(ids)
        r_ids, r_lab, _ = ref[f]
        ro = np.argsort(r_ids)
        assert np.array_equal(ids[o], r_ids[ro]), f"fold {f} slides differ for {e} {a}"
        assert np.array_equal(lab[o], r_lab[ro]), f"fold {f} labels differ for {e} {a}"
    sizes = [len(ref[f][0]) for f in range(K)]
    print(f"Fold check: all 12 configs (both encoders) use identical slides + labels per fold; "
          f"fold sizes {sizes} (total {sum(sizes)})")

    # ---- per-fold QWK + check 1 ----
    Q = np.zeros((2, 6, K))
    for (e, a, f), (_, lab, pred) in data.items():
        Q[ENCODERS.index(e), AGGS.index(a), f] = qwk(lab, pred)
    abl = {}
    with ABLATION.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["hp"] == "best":
                abl[(row["encoder"], row["variant"], int(row["fold"]))] = float(row["full_qwk"])
    worst = max(abs(Q[ENCODERS.index(e), AGGS.index(a), f] - v) for (e, a, f), v in abl.items())
    ext = extracted_fold_lists()
    multiset_ok = all(sorted(np.round(Q[i, j], 4).tolist()) == [round(x, 4) for x in ext[(e, a)]]
                      for i, e in enumerate(ENCODERS) for j, a in enumerate(AGGS))
    print(f"QWK check: max |ours - retention_ablation full_qwk| over {len(abl)} folds = {worst:.2e}; "
          f"multiset of extracted fold_qwks reproduced for all 12 configs: {multiset_ok}")
    assert worst < 1e-9
    # Known provenance gap: UNI2-h ABMIL_bestHP fold 0 was re-trained after the v20 summary was
    # written, overwriting its prediction file (summary 0.94998 vs file 0.94758; folds 1-4 match,
    # and only one ABMIL_bestHP UNI2-h checkpoint survives). The paper's Table 2 uses the summary,
    # so fold-level statistics use the original fold-0 value; slide-level (pooled) analyses can
    # only use the surviving re-run predictions for that fold.
    summary_fold0 = 0.9499844930949123      # v20_final_summary.json UNI2-h ABMIL_bestHP fold_qwks[0]
    print(f"NOTE: UNI2-h ABMIL fold 0 -> using the original summary QWK {summary_fold0:.4f} "
          f"for fold-level tests (prediction file holds a later re-run: "
          f"{Q[ENCODERS.index('UNI2-h'), AGGS.index('ABMIL'), 0]:.4f})")
    Q[ENCODERS.index("UNI2-h"), AGGS.index("ABMIL"), 0] = summary_fold0

    print("\n=== Per-config QWK (comment 10) ===")
    pooled = {}
    order = {f: np.argsort(ref[f][0]) for f in range(K)}
    y_all = np.concatenate([ref[f][1][order[f]] for f in range(K)])
    preds = {}
    for (e, a) in product(ENCODERS, AGGS):
        p = []
        for f in range(K):
            ids, _, pr = data[(e, a, f)]
            p.append(pr[np.argsort(ids)])
        preds[(e, a)] = np.concatenate(p)
    boot_idx = RNG.integers(0, len(y_all), size=(B_BOOT, len(y_all)))
    boots = dict(zip(preds.keys(), qwk_boot(y_all, list(preds.values()), boot_idx)))
    tcrit = stats.t.ppf(0.975, K - 1)
    rows = []
    print(f"{'encoder':7s} {'aggregator':18s} {'mean fold':>9s} {'SD(ddof1)':>9s} "
          f"{'t-CI95 over folds':>19s} {'corrected CI95':>19s} {'pooled OOF':>10s} {'slide-boot CI95':>17s}")
    for i, e in enumerate(ENCODERS):
        for j, a in enumerate(AGGS):
            v = Q[i, j]
            m, sd = v.mean(), v.std(ddof=1)
            pq = qwk(y_all, preds[(e, a)])
            bl, bh = np.percentile(boots[(e, a)], [2.5, 97.5])
            ci_n = (m - tcrit * sd / np.sqrt(K), m + tcrit * sd / np.sqrt(K))
            ci_c = (m - tcrit * sd * np.sqrt(NB_FACTOR), m + tcrit * sd * np.sqrt(NB_FACTOR))
            pooled[(e, a)] = pq
            rows.append({"encoder": e, "aggregator": a, "fold_qwk_in_fold_order": v.round(6).tolist(),
                         "mean_fold": m, "sd_ddof1": sd, "t_ci95_folds": ci_n,
                         "corrected_ci95_folds": ci_c, "pooled_oof_qwk": pq,
                         "slide_bootstrap_ci95_pooled": [bl, bh]})
            print(f"{e:7s} {a:18s} {m:9.4f} {sd:9.4f} [{ci_n[0]:.4f}, {ci_n[1]:.4f}] "
                  f"[{ci_c[0]:.4f}, {ci_c[1]:.4f}] {pq:10.4f} [{bl:.4f}, {bh:.4f}]")

    print("\n=== Comment 1: encoder x aggregator interaction (fold-aligned) ===")
    two = rm_twoway(Q)
    for eff, name in [("A", "Encoder"), ("B", "Aggregator"), ("AB", "Encoder x Aggregator")]:
        r = two[eff]
        print(f"{name:22s} F({r['df'][0]},{r['df'][1]}) = {r['F']:.3f}  p = {r['p']:.4f}  "
              f"partial eta^2 = {r['partial_eta2']:.3f}")
    D = (Q[0] - Q[1]).T                                                   # (folds, aggs)
    print(f"cross-check one-way RM F on encoder differences = {rm_oneway_F(D):.3f}")
    fr = stats.friedmanchisquare(*[D[:, j] for j in range(6)])
    perm = stats.permutation_test([D[:, j] for j in range(6)],
                                  lambda *s, axis=-1: rm_oneway_F(np.stack(s, -1)),
                                  permutation_type="samples", n_resamples=100_000,
                                  alternative="greater", vectorized=True,
                                  rng=np.random.default_rng(42))
    print(f"Friedman p = {fr.pvalue:.4f}; within-fold permutation p = {perm.pvalue:.4f}")
    for j, a in enumerate(AGGS):
        print(f"   UNI v1 - UNI2-h, {a:18s} mean {D[:, j].mean():+.4f}  per fold {np.round(D[:, j], 4).tolist()}")

    ix = {a: j for j, a in enumerate(AGGS)}
    contrasts = {
        "rank_reversal: (RetNet - SMRN) x (UNI v1 - UNI2-h)": ("RetNet", "SpatialMultRetNet"),
        "aggregator_gain: (RetNet - ABMIL) x (UNI v1 - UNI2-h)": ("RetNet", "ABMIL"),
    }
    con_out = []
    print("\nInteraction contrasts (difference-in-differences, QWK units):")
    for name, (a1, a2) in contrasts.items():
        c = (Q[0, ix[a1]] - Q[0, ix[a2]]) - (Q[1, ix[a1]] - Q[1, ix[a2]])
        r = paired_block(c, name)
        bd = (boots[("UNI", a1)] - boots[("UNI", a2)]) - (boots[("UNI2-h", a1)] - boots[("UNI2-h", a2)])
        pdid = ((pooled[("UNI", a1)] - pooled[("UNI", a2)]) - (pooled[("UNI2-h", a1)] - pooled[("UNI2-h", a2)]))
        r["pooled_oof_did"] = pdid
        r["slide_bootstrap_ci95_did"] = np.percentile(bd, [2.5, 97.5]).tolist()
        con_out.append(r)
        print(f" {name}\n   per fold {r['per_fold_diff']}  mean {r['mean_diff']:+.4f}  "
              f"naive p={r['naive_t']['p']:.4f}  corrected p={r['nadeau_bengio_t']['p']:.4f} "
              f"CI95 [{r['nadeau_bengio_t']['ci95'][0]:+.4f}, {r['nadeau_bengio_t']['ci95'][1]:+.4f}]  "
              f"sign-flip p={r['signflip_exact_p']:.4f}\n   pooled-OOF DiD {pdid:+.4f}, slide-bootstrap CI95 "
              f"[{r['slide_bootstrap_ci95_did'][0]:+.4f}, {r['slide_bootstrap_ci95_did'][1]:+.4f}]")

    print("\n=== Comment 2: paired comparisons (fold-aligned) ===")
    pairs_out = []
    for label, (e1, a1), (e2, a2) in [
        ("RetNet(UNI v1) - ABMIL(UNI v1)", ("UNI", "RetNet"), ("UNI", "ABMIL")),
        ("RetNet(UNI v1) - ABMIL(UNI2-h)  [C2]", ("UNI", "RetNet"), ("UNI2-h", "ABMIL")),
        ("SMRN(UNI2-h) - ABMIL(UNI2-h)", ("UNI2-h", "SpatialMultRetNet"), ("UNI2-h", "ABMIL")),
    ]:
        d = Q[ENCODERS.index(e1), ix[a1]] - Q[ENCODERS.index(e2), ix[a2]]
        r = paired_block(d, label)
        p1, p2 = preds[(e1, a1)], preds[(e2, a2)]
        bd = boots[(e1, a1)] - boots[(e2, a2)]
        obs = qwk(y_all, p1) - qwk(y_all, p2)
        swap = RNG.random((5000, len(y_all))) < 0.5                       # paired permutation
        null = np.array([qwk(y_all, np.where(s, p2, p1)) - qwk(y_all, np.where(s, p1, p2)) for s in swap])
        r["pooled_oof_diff"] = obs
        r["slide_bootstrap_ci95"] = np.percentile(bd, [2.5, 97.5]).tolist()
        r["slide_paired_permutation_p"] = float((1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null)))
        pairs_out.append(r)
        print(f" {label}\n   per-fold differences {r['per_fold_diff']} ({r['folds_positive']}/5 positive), "
              f"mean {r['mean_diff']:+.4f}, sd {r['sd_diff_ddof1']:.4f}\n"
              f"   naive paired t p={r['naive_t']['p']:.4f} | Nadeau-Bengio corrected p={r['nadeau_bengio_t']['p']:.4f} "
              f"CI95 [{r['nadeau_bengio_t']['ci95'][0]:+.4f}, {r['nadeau_bengio_t']['ci95'][1]:+.4f}] | "
              f"exact Wilcoxon p={r['wilcoxon_exact_p']:.4f} | sign-flip p={r['signflip_exact_p']:.4f}\n"
              f"   pooled OOF diff {obs:+.4f}; slide bootstrap CI95 [{r['slide_bootstrap_ci95'][0]:+.4f}, "
              f"{r['slide_bootstrap_ci95'][1]:+.4f}]; slide-level paired permutation p={r['slide_paired_permutation_p']:.4f}")

    OUT_JSON.write_text(json.dumps({
        "source": str(DRIVE / "{UNI,UNI2-h}/predictions/*_bestHP_fold*_predictions.json"),
        "fold_sizes": sizes, "per_config": rows,
        "interaction_rm_anova": two, "interaction_friedman_p": fr.pvalue,
        "interaction_permutation_p": perm.pvalue, "interaction_contrasts": con_out,
        "paired_comparisons": pairs_out,
    }, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)), encoding="utf-8")
    print(f"\nSaved {OUT_JSON.name}")


if __name__ == "__main__":
    main()
