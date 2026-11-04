"""multiseed_analysis.py -- pre-specified analysis for the multi-seed PANDA factorial (R2-1d, R2-2c, R2-12).

Written BEFORE any new run (2026-10-30). Inputs are per-fold prediction JSONs in the v20 layout
    {root}/{encoder}/predictions/{agg}_bestHP_fold{k}_predictions.json
one root per seed. Nested-protocol files additionally carry 'outer_qwk_max_over_epochs' (legacy statistic) and
'probs'; legacy seed-42 files (v20_fullscale) carry only argmax predictions and are accepted as-is.

Primary hypotheses (confirmatory, Holm-adjusted as a family of four):
  H1  RetNet(UNI v1) - ABMIL(UNI v1) > 0
  H2  encoder main effect (UNI v1 vs UNI2-h) = 0
  H3  encoder x aggregator interaction = 0
  H4  Kendall tau between the 12 PANDA cell means and the 12 TCGA cell means > 0  (needs --tcga CSV)
Everything else (all 30 within-encoder pairs, cross-encoder pairs) is exploratory and reported with Holm within family.

Usage:
  python -I multiseed_analysis.py --seed 42 "G:/My Drive/CLAM_TR_Results/v20_fullscale" \
                                   --seed 43 "G:/My Drive/CLAM_TR_Results/revision_R1/seed43_nested" ... [--tcga tcga_summary.csv]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.stdout.reconfigure(encoding="utf-8")
ENC = ["UNI", "UNI2-h"]
AGG = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
K = 5
NB = np.sqrt(1 / K + 1 / 4)
LAB = list(range(6))
RNG = np.random.default_rng(20261030)
OUT = Path(__file__).resolve().parent
rep = []


def say(s=""):
    print(s)
    rep.append(s)


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic", labels=LAB)


def load(seed_roots):
    Q = np.full((len(seed_roots), 2, 6, K), np.nan)
    LEG = np.full_like(Q, np.nan)
    ref = {}
    for s, (seed, root) in enumerate(seed_roots):
        for i, e in enumerate(ENC):
            for j, a in enumerate(AGG):
                for f in range(K):
                    p = Path(root) / e / "predictions" / f"{a}_bestHP_fold{f}_predictions.json"
                    if not p.exists():
                        continue
                    d = json.loads(p.read_text(encoding="utf-8"))
                    ids = np.array(d["slide_ids"]); o = np.argsort(ids)
                    y = np.array(d["labels"], int)[o]; pr = np.array(d["predictions"], int)[o]
                    key = (f, tuple(ids[o][:5]))
                    ref.setdefault(f, (ids[o], y))
                    assert np.array_equal(ref[f][0], ids[o]) and np.array_equal(ref[f][1], y), f"fold {f} differs for seed {seed} {e} {a}"
                    Q[s, i, j, f] = qwk(y, pr)
                    if "outer_qwk_max_over_epochs" in d:
                        LEG[s, i, j, f] = d["outer_qwk_max_over_epochs"]
    return Q, LEG


def paired(d):
    d = np.asarray(d, float); n = d.size; m = d.mean(); sd = d.std(ddof=1) if n > 1 else np.nan
    out = dict(n=n, mean=m, sd=sd)
    if n > 1 and sd > 0:
        tc = stats.t.ppf(0.975, n - 1)
        out.update(p_naive=2 * stats.t.sf(abs(m / (sd / np.sqrt(n))), n - 1),
                   ci_naive=[m - tc * sd / np.sqrt(n), m + tc * sd / np.sqrt(n)])
        if n == K:
            out.update(p_nb=2 * stats.t.sf(abs(m / (sd * NB)), n - 1), ci_nb=[m - tc * sd * NB, m + tc * sd * NB])
        if n <= 20:
            signs = np.array(list(itertools.product([1, -1], repeat=n)))
            out["p_signflip"] = float(np.mean(np.abs((signs * np.abs(d)).mean(1)) >= abs(m) - 1e-12))
        else:
            flips = RNG.choice([1, -1], size=(20000, n))
            out["p_signflip"] = float((1 + np.sum(np.abs((flips * np.abs(d)).mean(1)) >= abs(m) - 1e-12)) / 20001)
    return out


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def onehot(v, n):
    X = np.zeros((len(v), n)); X[np.arange(len(v)), v] = 1; return X


def rss(cols, y):
    X = np.column_stack(cols); b, *_ = np.linalg.lstsq(X, y, rcond=None); return float(((y - X @ b) ** 2).sum())


def rm_two_way(Y):
    """Y[a, b, s]; subject-interaction error terms (balanced)."""
    A, B, S = Y.shape
    ia, ib, is_ = [x.ravel() for x in np.meshgrid(np.arange(A), np.arange(B), np.arange(S), indexing="ij")]
    y = Y.ravel(); one = np.ones((y.size, 1))
    XA, XB, XS = onehot(ia, A), onehot(ib, B), onehot(is_, S)
    XAB, XAS, XBS = onehot(ia * B + ib, A * B), onehot(ia * S + is_, A * S), onehot(ib * S + is_, B * S)
    full = rss([one, XA, XB, XS, XAB, XAS, XBS], y); df_abs = (A - 1) * (B - 1) * (S - 1)
    ss_a = rss([one, XB, XS, XBS], y) - rss([one, XA, XB, XS, XBS], y); ss_as = rss([one, XA, XB, XS, XBS], y) - rss([one, XA, XB, XS, XAS, XBS], y)
    ss_b = rss([one, XA, XS, XAS], y) - rss([one, XA, XB, XS, XAS], y); ss_bs = rss([one, XA, XB, XS, XAS], y) - rss([one, XA, XB, XS, XAS, XBS], y)
    ss_ab = rss([one, XA, XB, XS, XAS, XBS], y) - rss([one, XA, XB, XS, XAB, XAS, XBS], y)
    res = {}
    for name, ss, dfe, sse, dfr in [("Encoder", ss_a, A - 1, ss_as, (A - 1) * (S - 1)), ("Aggregator", ss_b, B - 1, ss_bs, (B - 1) * (S - 1)),
                                    ("Encoder x Aggregator", ss_ab, (A - 1) * (B - 1), full, df_abs)]:
        Fv = (ss / dfe) / (sse / dfr); res[name] = dict(F=Fv, df=[dfe, dfr], p=float(stats.f.sf(Fv, dfe, dfr)), partial_eta2=ss / (ss + sse))
    return res


def replicate_interaction_perm(Q, n_perm=5000):
    """Replicate-level test: subjects = (seed, fold) replicates, within-subject factors enc x agg.
    ter Braak residual permutation within subject with the interaction F recomputed on every permuted data set
    (same construction as ia01; with one seed it reduces to the fold-level test)."""
    S_, A, B, Kf = Q.shape
    Y3 = Q.transpose(1, 2, 0, 3).reshape(A, B, S_ * Kf)      # [enc, agg, replicate]
    R_ = Y3.shape[2]
    ia, ib, ir = [x.ravel() for x in np.meshgrid(np.arange(A), np.arange(B), np.arange(R_), indexing="ij")]
    yy = Y3.ravel(); one = np.ones((yy.size, 1))
    Xred = np.column_stack([one, onehot(ia, A), onehot(ib, B), onehot(ir, R_), onehot(ia * R_ + ir, A * R_), onehot(ib * R_ + ir, B * R_)])
    b, *_ = np.linalg.lstsq(Xred, yy, rcond=None); fit = (Xred @ b).reshape(A, B, R_); res = yy.reshape(A, B, R_) - fit
    F_obs = rm_two_way(Y3)["Encoder x Aggregator"]["F"]; cnt = 0
    for _ in range(n_perm):
        r = res.copy()
        for k in range(R_):
            flat = r[:, :, k].ravel(); RNG.shuffle(flat); r[:, :, k] = flat.reshape(A, B)
        cnt += rm_two_way(fit + r)["Encoder x Aggregator"]["F"] >= F_obs - 1e-12
    return (cnt + 1) / (n_perm + 1), R_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", nargs=2, action="append", metavar=("SEED", "ROOT"), required=True)
    ap.add_argument("--tcga", help="CSV with columns encoder,aggregator,seed,qwk (TCGA cancer-only R2, ensemble) for H4")
    ap.add_argument("--tag", default="dryrun")
    a = ap.parse_args()
    roots = [(int(s), r) for s, r in a.seed]
    Q, LEG = load(roots)
    nS = Q.shape[0]
    ok = ~np.isnan(Q).any(axis=(1, 2, 3))
    say(f"# multi-seed analysis ({a.tag}) -- seeds {[s for s, _ in roots]}, complete seeds: {int(ok.sum())}/{nS}")
    Q = Q[ok]; LEG = LEG[ok]; nS = Q.shape[0]
    Qs = Q.mean(0)                                            # seed-averaged fold values [enc, agg, fold]
    ix = {g: j for j, g in enumerate(AGG)}

    say("\n## Per-cell results")
    say("| encoder | aggregator | mean over seeds of fold-mean QWK | SD over seeds | t-CI95 over seeds | NB CI95 over folds (seed-averaged) | legacy max-over-epochs mean | nested - legacy |")
    say("|---|---|---|---|---|---|---|---|")
    for i, e in enumerate(ENC):
        for j, g in enumerate(AGG):
            fm = Q[:, i, j, :].mean(1)                        # per-seed fold means
            m, sd = fm.mean(), (fm.std(ddof=1) if nS > 1 else np.nan)
            ci = [m - stats.t.ppf(0.975, nS - 1) * sd / np.sqrt(nS), m + stats.t.ppf(0.975, nS - 1) * sd / np.sqrt(nS)] if nS > 1 else [np.nan, np.nan]
            v = Qs[i, j]; tc = stats.t.ppf(0.975, K - 1); cin = [v.mean() - tc * v.std(ddof=1) * NB, v.mean() + tc * v.std(ddof=1) * NB]
            leg = LEG[:, i, j, :]; legm = np.nanmean(leg) if not np.isnan(leg).all() else np.nan
            say(f"| {e} | {g} | {m:.4f} | {sd:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | [{cin[0]:.4f}, {cin[1]:.4f}] | {legm:.4f} | {(m - legm) if not np.isnan(legm) else float('nan'):+.4f} |")

    say("\n## Primary hypotheses")
    d1 = (Q[:, 0, ix["RetNet"], :] - Q[:, 0, ix["ABMIL"], :])
    h1_rep = paired(d1.ravel()); h1_fold = paired(d1.mean(0)); h1_seed = paired(d1.mean(1))
    say(f"H1 RetNet - ABMIL (UNI v1): replicate-level n={h1_rep['n']} mean {h1_rep['mean']:+.4f} sign-flip p={h1_rep.get('p_signflip', np.nan):.4g}; "
        f"seed-averaged folds NB p={h1_fold.get('p_nb', np.nan):.4g} CI {[round(float(x), 4) for x in h1_fold.get('ci_nb', [np.nan, np.nan])]}; seed-level (n={nS}) p={h1_seed.get('p_naive', np.nan):.4g}")
    an = rm_two_way(Qs)
    say(f"H2 encoder main effect (seed-averaged RM-ANOVA): F({an['Encoder']['df'][0]},{an['Encoder']['df'][1]}) = {an['Encoder']['F']:.3f}, p = {an['Encoder']['p']:.4f}")
    say(f"H3 interaction (seed-averaged RM-ANOVA): F({an['Encoder x Aggregator']['df'][0]},{an['Encoder x Aggregator']['df'][1]}) = {an['Encoder x Aggregator']['F']:.3f}, p = {an['Encoder x Aggregator']['p']:.4f}, partial eta^2 = {an['Encoder x Aggregator']['partial_eta2']:.3f}")
    pp, R_ = replicate_interaction_perm(Q)
    say(f"H3 replicate-level permutation (cells = enc x agg, {R_} replicates = seed x fold, residuals permuted within replicate): p = {pp:.4f}")
    h4 = np.nan
    if a.tcga:
        import csv
        rows = list(csv.DictReader(open(a.tcga, encoding="utf-8")))
        T = np.full((2, 6), np.nan)
        for r in rows:
            T[ENC.index(r["encoder"]), AGG.index(r["aggregator"])] = float(r["qwk"])
        P = Qs.mean(2)
        tau = stats.kendalltau(P.ravel(), T.ravel())
        h4 = tau.pvalue
        say(f"H4 Kendall tau(PANDA cell means, TCGA cell means) = {tau.statistic:.3f}, p = {tau.pvalue:.4f}")
    prim = {"H1": h1_fold.get("p_nb", np.nan), "H2": an["Encoder"]["p"], "H3": an["Encoder x Aggregator"]["p"], "H4": h4}
    valid = {k: v for k, v in prim.items() if not np.isnan(v)}
    adj = dict(zip(valid.keys(), holm(list(valid.values()))))
    say("Holm over the primary family: " + ", ".join(f"{k}: raw {v:.4f} -> adj {adj[k]:.4f}" for k, v in valid.items()))

    say("\n## Exploratory: all within-encoder pairs (seed-averaged folds; Holm within encoder)")
    say("| encoder | pair | mean | NB p | Holm | sign-flip p (replicates) |")
    say("|---|---|---|---|---|---|")
    for i, e in enumerate(ENC):
        fam = []
        for (ja, g1), (jb, g2) in itertools.combinations(enumerate(AGG), 2):
            r = paired(Qs[i, ja] - Qs[i, jb]); rr = paired((Q[:, i, ja, :] - Q[:, i, jb, :]).ravel())
            fam.append((f"{g1} - {g2}", r, rr))
        h = holm([r.get("p_nb", 1.0) for _, r, _ in fam])
        for (lab, r, rr), hv in zip(fam, h):
            say(f"| {e} | {lab} | {r['mean']:+.4f} | {r.get('p_nb', np.nan):.4f} | {hv:.4f} | {rr.get('p_signflip', np.nan):.4g} |")

    say("\n## E17: nested-selected vs legacy max-over-epochs outer QWK (positive = legacy optimism)")
    if not np.isnan(LEG).all():
        delta = (LEG - Q)
        say(f"mean optimism over all cells/folds/seeds: {np.nanmean(delta):+.4f} (SD {np.nanstd(delta, ddof=1):.4f}, n = {int((~np.isnan(delta)).sum())})")
    else:
        say("no legacy statistic in these files (legacy seed-42 files only) -- available once nested runs finish")
    (OUT / f"multiseed_{a.tag}.md").write_text("\n".join(rep), encoding="utf-8")
    print(f"\nsaved multiseed_{a.tag}.md")


if __name__ == "__main__":
    main()
