"""r1_03b_clam_baselines.py -- analysis of R1_03b (CLAM-SB and CLAM-MB reproduced with the official CLAM code under our
nested five-fold protocol on the 9,128-slide PANDA cohort, then zero-shot on TCGA-PRAD) for the NCA R1 revision
(2026-11-03).

Inputs (Drive, written by R1_03b_clam_baselines_nested.ipynb; UNI v1 seeds 42/43/44, UNI2-h seed 42):
  clam_baselines/summary_panda_nested.csv                                       notebook PANDA summary (GATE target)
  clam_baselines/seed{S}_nested/{UNI,UNI2-h}/{run_info,experiment_progress,fold_progress}.json
  clam_baselines/seed{S}_nested/{UNI,UNI2-h}/predictions/CLAM_{SB,MB}_fold{k}_predictions.json
  clam_baselines/tcga/per_fold_probs.csv (26,020) = per_fold_probs_UNI.csv (16,320) + per_fold_probs_UNI2-h.csv (9,700)
  clam_baselines/tcga/summary_{by_model,fold_models_and_ensemble,seed_average,uni2h_pipeline_delta}.csv  (GATE targets)
  revision_R1/seed{S}_nested/{UNI,UNI2-h}/predictions/ABMIL_bestHP_fold{k}_predictions.json (main nested runs: fold sets)
  revision_R1/tcga_uni_all6/per_fold_probs.csv (R1_01), tcga_uni2h_all6/per_fold_probs.csv (R1_05),
  revision_R1/karolinska_only/external/per_fold_probs_tcga_seed42.csv (R1_03), TCGA_PRAD/labels.csv,
  analysis/{r1_01_results,r1_03_results,r1_05_results,multiseed_tables_final_2026-11-02}.json, h4_tcga_cells_*.csv
Method: r1_01 conventions verbatim (b1_common): QWK = sklearn quadratic kappa, labels 0..5; R1 = argmax; R2 (primary) =
  round(E[ISUP]) at T = 1 (b1_common.e_isup = the notebook's decode('eisup')). Five-fold ENSEMBLE = mean of the five
  fold-model softmax vectors. Compositions: cancer-only (426 DX), matched-20 (426 + 20 benign drawn without replacement,
  np.random.default_rng(s).choice(118, 20, replace=False), s = 1..20, over the benign order of predictions_20x_benign.csv;
  ensemble: mean and SD ddof=1 over the 20 draws; fold model: mean over the draws), full (544). Fold models: mean +/- SD
  (ddof=1) over the five fold models of one seed. Percentile bootstrap B = 2000: the resample lists of r1_01 (default_rng(42),
  slide then patient-cluster then matched-20 benign draws; load_tcga slide order), asserted identical by reproducing the
  R1_01 RetNet CIs, so every CI and every difference is paired with the R1_01 / R1_03 / R1_05 values. PANDA: fold QWK
  recomputed from labels + argmax predictions of every prediction file; per seed mean / SD ddof=1 / pooled OOF / legacy;
  per cell (multiseed_tables.py conventions) mean over seeds, SD over seeds, t-CI over seeds, Nadeau-Bengio CI over the
  seed-averaged folds; exploratory fold-aligned CLAM - main-configuration differences (main per-fold QWKs from
  multiseed_tables_final_2026-11-02.json, fold-indexed; ABMIL re-derived from its prediction files as a check).
Gates: (1) row counts and complete (seed, exp, encoder, fold, cohort, feature_source) blocks; (2) probabilities finite,
  >= 0, rows sum to 1 (1e-4); (3) slide ids = R1_01 (UNI) / R1_05 per feature source (UNI2-h) = load_tcga(); DX labels =
  labels.csv, TS labels = 0; (4) PANDA fold QWK = file = experiment_progress = summary csv (1e-9), fold slide sets = the
  main nested runs' folds; (5) every value of the four notebook TCGA summaries recomputed (mismatches > 1e-4 listed).
Outputs: r1_03b_results.json (written after every stage; a re-run skips finished stages).
Usage: python -P r1_03b_clam_baselines.py [--force STAGE ...]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_common import ANALYSIS, cluster_index_lists, e_isup, load_tcga, pct_ci, qwk  # noqa: E402

B = 2000
K = 5
NB = float(np.sqrt(1 / K + 1 / 4))
R1D = Path("G:/My Drive/CLAM_TR_Results/revision_R1")
CB = R1D / "clam_baselines"
TC = CB / "tcga"
LABELS_CSV = Path("G:/My Drive/TCGA_PRAD/labels.csv")
OUT_JSON = ANALYSIS / "r1_03b_results.json"
EXPS = ["CLAM_SB", "CLAM_MB"]
SHORT = {"CLAM_SB": "CLAM-SB", "CLAM_MB": "CLAM-MB"}
RUNS = [("UNI", 42), ("UNI", 43), ("UNI", 44), ("UNI2-h", 42)]
ENC_SEEDS = {"UNI": [42, 43, 44], "UNI2-h": [42]}
AGG = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
TOPK = ["DualBranch", "SpatialMult", "RetNet", "SpatialMultRetNet"]
PC = [f"prob_{i}" for i in range(6)]
# TCGA model sets: source -> (DX feature_source, TS feature_source or None, notebook arm)
SRC = {"uni_v1": ("uni_v1_20x", "uni_v1_20x", "uni_v1"),
       "reproduced": ("reproduced_clam", "ts_reproduced", "reproduced_clam"),
       "trident": ("trident_archive", None, "trident_archive")}
ENC_SRC = {"UNI": ["uni_v1"], "UNI2-h": ["reproduced", "trident"]}
HAO = {"CLAM_SB": (0.689, 0.022), "CLAM_MB": (0.727, 0.020), "ABMIL": (0.677, 0.021), "DSPA-U-MIL": (0.794, 0.042)}
STAGES = ["panda", "tcga_gates", "tcga_models", "notebook_recompute", "comparisons", "rank", "facts", "fills"]
FILLS_MD = ANALYSIS / "fills_R1_03b.md"
MAN = ANALYSIS.parent / "manuscript"
RULE_NB = {"R1": "argmax", "R2": "eisup"}


# ----------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------
def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def save(res):
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(jsonable(res), indent=1), encoding="utf-8")
    tmp.replace(OUT_JSON)


class Gates:
    def __init__(self, rows=None):
        self.rows = rows if rows is not None else []

    def check(self, name, got, want, tol):
        ok = bool(abs(float(got) - float(want)) <= tol)
        self.rows.append(dict(status="PASS" if ok else "FAIL", name=name, got=float(got), want=float(want), tol=tol))
        if not ok:
            print(f"GATE FAIL: {name}: got {got!r}, expected {want!r} (tol {tol})")
        return ok

    def flag(self, name, ok, detail=""):
        ok = bool(ok)
        self.rows.append(dict(status="PASS" if ok else "FAIL", name=name, detail=str(detail)[:300]))
        if not ok:
            print(f"GATE FAIL: {name}: {detail}")
        return ok

    def n_fail(self):
        return sum(r["status"] == "FAIL" for r in self.rows)


def r1(P):
    return np.asarray(P).argmax(1)


def r2(P):
    return e_isup(P)


DEC = {"R1": r1, "R2": r2}


def msd(v):
    v = np.asarray(v, float)
    return dict(values=[float(x) for x in v], mean=float(v.mean()), sd1=float(v.std(ddof=1)) if v.size > 1 else None)


def paired(d):
    """multiseed_tables.py::paired verbatim (fold differences; NB correction for n = 5)."""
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
    """multiseed_tables.py::signflip_exact verbatim (two-sided)."""
    d = np.asarray(d, float)
    n = d.size
    m = abs(d.mean())
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    null = np.abs((signs * np.abs(d)).mean(axis=1))
    return float((null >= m - 1e-12).mean())


def perm_p_tau(x, y, n_perm=200_000, seed=20261030):
    """r1_05_tcga_uni2h_all_configs.py::perm_p_tau verbatim."""
    rng = np.random.default_rng(seed)
    t0 = stats.kendalltau(x, y).statistic
    ge = ab = 0
    for _ in range(n_perm // 1000):
        Y = np.array([rng.permutation(y) for _ in range(1000)])
        t = np.array([stats.kendalltau(x, yy).statistic for yy in Y])
        ge += int((t >= t0 - 1e-12).sum()); ab += int((np.abs(t) >= abs(t0) - 1e-12).sum())
    return dict(one_sided_greater=(ge + 1) / (n_perm + 1), two_sided=(ab + 1) / (n_perm + 1), n_perm=n_perm)


def rj(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_resamples(D):
    """r1_01 order verbatim (r1_01_tcga_uni_all_configs.py main())."""
    y_c, y_b, y_f = D["y_c"], D["y_b"], D["y_f"]
    r20_idx = [np.random.default_rng(s).choice(len(y_b), 20, replace=False) for s in range(1, 21)]
    rng = np.random.default_rng(42)
    sl_c = [rng.integers(0, len(y_c), len(y_c)) for _ in range(B)]
    sl_f = [rng.integers(0, len(y_f), len(y_f)) for _ in range(B)]
    cl_c = cluster_index_lists(D["pat_c"], B, rng)
    cl_f = cluster_index_lists(D["pat_f"], B, rng)
    draws = [rng.choice(len(y_b), 20, replace=False) for _ in range(B)]
    return dict(r20_idx=r20_idx, sl_c=sl_c, sl_f=sl_f, cl_c=cl_c, cl_f=cl_f, draws=draws)


def m20_values(pc, pb, D, R):
    y_c, y_b = D["y_c"], D["y_b"]
    return np.array([qwk(np.concatenate([y_c, y_b[i]]), np.concatenate([pc, pb[i]])) for i in R["r20_idx"]])


def composition(pc, pb, D, R, patient=True):
    """r1_01 / r1_05 composition() verbatim, plus the matched-20 SD with ddof 0 (notebook gate) and the draw values."""
    y_c, y_f = D["y_c"], D["y_f"]
    out = dict(cancer_only=dict(n=426, qwk=qwk(y_c, pc), slide_ci=pct_ci([qwk(y_c[i], pc[i]) for i in R["sl_c"]])))
    if patient:
        out["cancer_only"]["patient_ci"] = pct_ci([qwk(y_c[i], pc[i]) for i in R["cl_c"]])
    if pb is None:
        out.update(matched20=None, full=None, benign_isup0=None)
        return out
    pfull = np.concatenate([pc, pb])
    m20 = m20_values(pc, pb, D, R)

    def m20_boot(idx_c):
        return pct_ci([qwk(np.concatenate([y_c[ic], np.zeros(20, int)]), np.concatenate([pc[ic], pb[dr]]))
                       for ic, dr in zip(idx_c, R["draws"])])
    out["matched20"] = dict(n=446, mean=float(m20.mean()), sd1=float(m20.std(ddof=1)), sd0=float(m20.std()),
                            values=m20.tolist(), slide_ci=m20_boot(R["sl_c"]))
    out["full"] = dict(n=544, qwk=qwk(y_f, pfull), slide_ci=pct_ci([qwk(y_f[i], pfull[i]) for i in R["sl_f"]]))
    if patient:
        out["matched20"]["patient_ci"] = m20_boot(R["cl_c"])
        out["full"]["patient_ci"] = pct_ci([qwk(y_f[i], pfull[i]) for i in R["cl_f"]])
    out["benign_isup0"] = int((pb == 0).sum())
    return out


def signed_error(pc, y_c):
    err = pc - y_c
    return dict(mean=float(err.mean()), mae=float(np.abs(err).mean()), frac_over=float((err > 0).mean()),
                frac_exact=float((err == 0).mean()), frac_under=float((err < 0).mean()),
                frac_abs_ge2=float((np.abs(err) >= 2).mean()), pred_isup5_frac=float((pc == 5).mean()),
                true_isup5_frac=float((y_c == 5).mean()),
                exact_acc_by_isup={int(g): float((pc[y_c == g] == g).mean()) for g in range(1, 6)})


# ----------------------------------------------------------------------------------------------------------------------
# stage 1: PANDA (gate 4 + summaries)
# ----------------------------------------------------------------------------------------------------------------------
def stage_panda(res, G):
    MS = rj(ANALYSIS / "multiseed_tables_final_2026-11-02.json")
    summ = pd.read_csv(CB / "summary_panda_nested.csv")
    G.flag("summary_panda_nested.csv has 8 complete rows", len(summ) == 8 and bool(summ["complete"].all()), len(summ))
    # main nested ABMIL fold files: slide sets + labels (reference) and a check of the multiseed per-fold QWKs
    main_ref = {}
    for enc in ["UNI", "UNI2-h"]:
        for seed in (42, 43, 44):
            for k in range(K):
                d = rj(R1D / f"seed{seed}_nested" / enc / "predictions" / f"ABMIL_bestHP_fold{k}_predictions.json")
                ids = np.array(d["slide_ids"]); o = np.argsort(ids)
                y = np.array(d["labels"], int)[o]; p = np.array(d["predictions"], int)[o]
                q = qwk(y, p)
                G.check(f"main nested ABMIL {enc} s{seed} f{k}: recomputed QWK = file", q, d["outer_qwk_at_selected"], 1e-9)
                G.check(f"main nested ABMIL {enc} s{seed} f{k}: = multiseed JSON fold_qwks[{k}]", q,
                        MS["seedcells"][f"{seed}|{enc}|ABMIL"]["fold_qwks"][k], 1e-9)
                main_ref[(enc, seed, k)] = (ids[o], y)
                del d
    for (enc, seed, k), (ids, y) in main_ref.items():
        G.flag(f"main nested ABMIL {enc} s{seed} f{k}: slide set = UNI s42", np.array_equal(ids, main_ref[("UNI", 42, k)][0])
               and np.array_equal(y, main_ref[("UNI", 42, k)][1]))
    allids = np.concatenate([main_ref[("UNI", 42, k)][0] for k in range(K)])
    G.flag("main nested folds: 9,128 distinct slides", len(allids) == len(set(allids)) == 9128, len(allids))

    runs = {}
    for enc, seed in RUNS:
        rdir = CB / f"seed{seed}_nested" / enc
        prog = rj(rdir / "experiment_progress.json")
        fprog = rj(rdir / "fold_progress.json")
        rinfo = rj(rdir / "run_info.json")
        starts = [s for s in rinfo["sessions"] if s["event"] == "start"]
        for exp in EXPS:
            pg = prog[exp]
            G.flag(f"{enc} s{seed} {exp}: experiment_progress complete, folds 0-4 complete",
                   pg["status"] == "complete" and sorted(fprog[exp]["completed_folds"]) == list(range(K)),
                   (pg["status"], fprog[exp]))
            row = summ[(summ.encoder == enc) & (summ.seed == seed) & (summ.exp == exp)]
            G.flag(f"{enc} s{seed} {exp}: one summary row", len(row) == 1, len(row))
            row = row.iloc[0]
            folds = []
            for k in range(K):
                d = rj(rdir / "predictions" / f"{exp}_fold{k}_predictions.json")
                meta_ok = (int(d["seed"]) == seed and int(d["fold"]) == k and d["exp"] == exp and d["encoder"] == enc
                           and d["protocol"] == "nested_full9128" and d["selection_metric"] == "inner_val_qwk")
                G.flag(f"{enc} s{seed} {exp} f{k}: record metadata", meta_ok,
                       (d["seed"], d["fold"], d["exp"], d["encoder"], d["protocol"], d["selection_metric"]))
                ids = np.array(d["slide_ids"]); y = np.array(d["labels"], int); pred = np.array(d["predictions"], int)
                P = np.array(d["probs"], float)
                G.flag(f"{enc} s{seed} {exp} f{k}: probabilities finite and >= 0", bool(np.isfinite(P).all() and (P >= 0).all()))
                G.check(f"{enc} s{seed} {exp} f{k}: max |row sum - 1|", float(np.abs(P.sum(1) - 1).max()), 0.0, 1e-4)
                n_mis = int((pred != P.argmax(1)).sum())
                G.flag(f"{enc} s{seed} {exp} f{k}: predictions = argmax(probs)", n_mis == 0, n_mis)
                q = qwk(y, pred)
                G.check(f"{enc} s{seed} {exp} f{k}: QWK = file outer_qwk_at_selected", q, d["outer_qwk_at_selected"], 1e-9)
                G.check(f"{enc} s{seed} {exp} f{k}: QWK = experiment_progress", q, pg["fold_qwks_nested"][k], 1e-9)
                G.check(f"{enc} s{seed} {exp} f{k}: QWK = summary_panda_nested.csv", q, row[f"qwk_fold{k}"], 1e-9)
                G.check(f"{enc} s{seed} {exp} f{k}: legacy = experiment_progress", d["outer_qwk_max_over_epochs"],
                        pg["fold_qwks_legacy_max_over_epochs"][k], 1e-9)
                G.flag(f"{enc} s{seed} {exp} f{k}: legacy >= selected", d["outer_qwk_max_over_epochs"] >= q - 1e-12)
                o = np.argsort(ids)
                same_main = np.array_equal(ids[o], main_ref[(enc, seed, k)][0]) and np.array_equal(y[o], main_ref[(enc, seed, k)][1])
                G.flag(f"{enc} s{seed} {exp} f{k}: slide set + labels = main nested {enc} s{seed} fold {k}", same_main)
                G.flag(f"{enc} s{seed} {exp} f{k}: slide set + labels = main nested UNI s42 fold {k}",
                       np.array_equal(ids[o], main_ref[("UNI", 42, k)][0]) and np.array_equal(y[o], main_ref[("UNI", 42, k)][1]))
                G.flag(f"{enc} s{seed} {exp} f{k}: selected epoch = experiment_progress", int(d["selected_epoch"]) == int(pg["selected_epochs"][k]))
                curves = d.get("curves") or []
                sel = [c for c in curves if int(c["epoch"]) == int(d["selected_epoch"])]
                inner_dev = abs(float(sel[0]["inner_val_qwk"]) - float(d["inner_val_best_qwk"])) if sel else None
                diverged = [int(c["epoch"]) for c in curves if c.get("n_nonfinite_loss", 0) > 0 and float(c.get("inner_val_qwk", 1.0)) == 0.0]
                folds.append(dict(fold=k, n=int(len(ids)), qwk=q, legacy=float(d["outer_qwk_max_over_epochs"]),
                                  selected_epoch=int(d["selected_epoch"]), n_epochs=int(d["n_epochs_run"]),
                                  inner_val_best=float(d["inner_val_best_qwk"]), inner_curve_minus_record=inner_dev,
                                  outer_curve_at_selected=float(sel[0]["outer_test_qwk"]) if sel else None,
                                  outer_last=float(d["outer_qwk_last_epoch"]),
                                  fp32_sel=int(d.get("n_fp32_fallback_outer_selected", 0) or 0),
                                  nonfinite_loss=int(sum(int(c.get("n_nonfinite_loss", 0)) for c in curves)),
                                  fp32_inner=int(sum(int(c.get("n_fp32_fallback_inner", 0)) for c in curves)),
                                  fp32_outer=int(sum(int(c.get("n_fp32_fallback_outer", 0)) for c in curves)),
                                  diverged_epochs=diverged, params=int(d["params"]), inner_split=d.get("inner_split"),
                                  hp_attention_temperature=d["hp"].get("attention_temperature"), clam=d["hp"].get("clam"),
                                  y=y[o], p=pred[o], ids=ids[o]))
                del d, P
            allc = np.concatenate([f["ids"] for f in folds])
            G.flag(f"{enc} s{seed} {exp}: five folds = 9,128 distinct slides", len(allc) == len(set(allc)) == 9128)
            qs = np.array([f["qwk"] for f in folds]); leg = np.array([f["legacy"] for f in folds])
            pooled = qwk(np.concatenate([f["y"] for f in folds]), np.concatenate([f["p"] for f in folds]))
            for name, got, want in [("qwk_mean", qs.mean(), row["qwk_mean"]), ("qwk_sd_ddof1", qs.std(ddof=1), row["qwk_sd_ddof1"]),
                                    ("qwk_pooled_oof", pooled, row["qwk_pooled_oof"]), ("legacy_max_mean", leg.mean(), row["legacy_max_mean"]),
                                    ("e17_optimism", leg.mean() - qs.mean(), row["e17_optimism"]),
                                    ("selected_epoch_mean", np.mean([f["selected_epoch"] for f in folds]), row["selected_epoch_mean"]),
                                    ("n_epochs_mean", np.mean([f["n_epochs"] for f in folds]), row["n_epochs_mean"]),
                                    ("params", folds[0]["params"], row["params"]), ("n_slides", len(allc), row["n_slides"]),
                                    ("prog mean", qs.mean(), pg["mean_qwk_nested"]), ("prog sd", qs.std(ddof=1), pg["sd_qwk_nested_ddof1"]),
                                    ("prog legacy mean", leg.mean(), pg["mean_qwk_legacy"]), ("prog optimism", leg.mean() - qs.mean(), pg["e17_optimism"])]:
                G.check(f"{enc} s{seed} {exp}: {name} = notebook", got, want, 1e-9)
            G.flag(f"{enc} s{seed} {exp}: parameter count constant over folds", len({f["params"] for f in folds}) == 1)
            runs[f"{enc}|{seed}|{exp}"] = dict(
                encoder=enc, seed=seed, exp=exp, fold_qwks=qs.tolist(), mean=float(qs.mean()), sd1=float(qs.std(ddof=1)),
                pooled_oof=float(pooled), legacy=leg.tolist(), legacy_mean=float(leg.mean()), optimism=float((leg - qs).mean()),
                selected_epochs=[f["selected_epoch"] for f in folds], n_epochs=[f["n_epochs"] for f in folds],
                inner_val_best=[f["inner_val_best"] for f in folds],
                inner_curve_minus_record_max=max((f["inner_curve_minus_record"] or 0.0) for f in folds),
                outer_curve_at_selected_minus_record_max=max(abs((f["outer_curve_at_selected"] if f["outer_curve_at_selected"] is not None else f["qwk"]) - f["qwk"]) for f in folds),
                fp32_sel=[f["fp32_sel"] for f in folds], fp32_sel_total=int(sum(f["fp32_sel"] for f in folds)),
                nonfinite_loss=[f["nonfinite_loss"] for f in folds], nonfinite_loss_total=int(sum(f["nonfinite_loss"] for f in folds)),
                fp32_inner_total=int(sum(f["fp32_inner"] for f in folds)), fp32_outer_total=int(sum(f["fp32_outer"] for f in folds)),
                diverged_epochs=[f["diverged_epochs"] for f in folds], params=folds[0]["params"],
                hp_attention_temperature=folds[0]["hp_attention_temperature"], clam_settings=folds[0]["clam"],
                inner_split_fold0=folds[0]["inner_split"], n_slides=int(len(allc)),
                sessions=[dict(time=s["time"], gpu=s.get("gpu")) for s in starts])
            print(f"PANDA {enc} s{seed} {exp}: mean {qs.mean():.4f} +/- {qs.std(ddof=1):.4f}")
    # cells (multiseed_tables.py conventions)
    cells = {}
    for enc, seeds in ENC_SEEDS.items():
        for exp in EXPS:
            M = np.array([runs[f"{enc}|{s}|{exp}"]["fold_qwks"] for s in seeds])
            L = np.array([runs[f"{enc}|{s}|{exp}"]["legacy"] for s in seeds])
            seed_means = M.mean(1); fold_avg = M.mean(0); n = len(seeds)
            tcf = stats.t.ppf(0.975, K - 1)
            c = dict(seeds=seeds, seed_means={str(s): float(v) for s, v in zip(seeds, seed_means)}, mean=float(seed_means.mean()),
                     fold_avg=fold_avg.tolist(),
                     ci_nb_folds=[float(fold_avg.mean() - tcf * fold_avg.std(ddof=1) * NB), float(fold_avg.mean() + tcf * fold_avg.std(ddof=1) * NB)],
                     sd_folds_of_fold_avg=float(fold_avg.std(ddof=1)),
                     legacy_mean=float(L.mean()), optimism=float((L - M).mean()), grand_min=float(M.min()), grand_max=float(M.max()),
                     pooled_oof={str(s): runs[f"{enc}|{s}|{exp}"]["pooled_oof"] for s in seeds})
            if n > 1:
                tc = stats.t.ppf(0.975, n - 1)
                c["sd_seeds"] = float(seed_means.std(ddof=1))
                c["ci_t_seeds"] = [float(seed_means.mean() - tc * seed_means.std(ddof=1) / np.sqrt(n)),
                                   float(seed_means.mean() + tc * seed_means.std(ddof=1) / np.sqrt(n))]
            cells[f"{enc}|{exp}"] = c
    # ranks among the eight cells of each encoder (six main configurations: three-seed nested means)
    ranks = {}
    for enc in ["UNI", "UNI2-h"]:
        vals = {g: MS["cells"][f"{enc}|{g}"]["mean"] for g in AGG}
        vals.update({SHORT[e]: cells[f"{enc}|{e}"]["mean"] for e in EXPS})
        order = sorted(vals, key=lambda g: -vals[g])
        ranks[enc] = dict(values=vals, order=order, rank={g: order.index(g) + 1 for g in order},
                          note=("CLAM cells: three-seed means" if enc == "UNI" else "CLAM cells: seed 42 only; main cells: three-seed means"))
        if enc == "UNI2-h":
            vals42 = {g: MS["seedcells"][f"42|{enc}|{g}"]["mean"] for g in AGG}
            vals42.update({SHORT[e]: runs[f"{enc}|42|{e}"]["mean"] for e in EXPS})
            order42 = sorted(vals42, key=lambda g: -vals42[g])
            ranks["UNI2-h_seed42_only"] = dict(values=vals42, order=order42, rank={g: order42.index(g) + 1 for g in order42})
    # exploratory fold-aligned differences CLAM - main configuration (and CLAM-MB - CLAM-SB)
    pairs = {}
    for enc, seeds in ENC_SEEDS.items():
        for exp in EXPS:
            Mc = np.array([runs[f"{enc}|{s}|{exp}"]["fold_qwks"] for s in seeds])
            for g in AGG:
                A = np.array([MS["seedcells"][f"{s}|{enc}|{g}"]["fold_qwks"] for s in seeds])
                Dd = Mc - A
                st = paired(Dd.mean(axis=0))
                st.update(replicates_positive=int((Dd > 0).sum()), n_replicates=int(Dd.size),
                          signflip_replicates=signflip_exact(Dd.ravel()),
                          per_seed_mean={str(s): float(Dd[i].mean()) for i, s in enumerate(seeds)},
                          main_mean=float(A.mean()), clam_mean=float(Mc.mean()))
                pairs[f"{enc}|{exp}-{g}"] = st
        Dd = np.array([runs[f"{enc}|{s}|CLAM_MB"]["fold_qwks"] for s in seeds]) - np.array([runs[f"{enc}|{s}|CLAM_SB"]["fold_qwks"] for s in seeds])
        st = paired(Dd.mean(axis=0))
        st.update(replicates_positive=int((Dd > 0).sum()), n_replicates=int(Dd.size), signflip_replicates=signflip_exact(Dd.ravel()),
                  per_seed_mean={str(s): float(Dd[i].mean()) for i, s in enumerate(seeds)})
        pairs[f"{enc}|CLAM_MB-CLAM_SB"] = st
    res["panda"] = dict(runs=runs, cells=cells, ranks=ranks, pairs_exploratory=pairs,
                        main_cells_source="multiseed_tables_final_2026-11-02.json (cells[*].mean, seedcells[*].fold_qwks)")
    res["stage_done"]["panda"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# stage 2: TCGA gates 1-3
# ----------------------------------------------------------------------------------------------------------------------
def load_tcga_frames():
    pu = pd.read_csv(TC / "per_fold_probs_UNI.csv")
    ph = pd.read_csv(TC / "per_fold_probs_UNI2-h.csv")
    return pu, ph


def stage_tcga_gates(res, G, D):
    pu, ph = load_tcga_frames()
    pm = pd.read_csv(TC / "per_fold_probs.csv")
    key = ["seed", "exp", "encoder", "fold", "cohort", "feature_source", "slide_id"]
    chk = {}
    G.flag("gate1 per_fold_probs_UNI.csv rows = 30 x 544 = 16,320", len(pu) == 16320, len(pu))
    G.flag("gate1 per_fold_probs_UNI2-h.csv rows = 10 x 970 = 9,700", len(ph) == 9700, len(ph))
    G.flag("gate1 per_fold_probs.csv rows = 26,020", len(pm) == 26020, len(pm))
    for name, df in (("UNI", pu), ("UNI2-h", ph), ("merged", pm)):
        G.flag(f"gate1 {name}: no duplicate (seed, exp, encoder, fold, cohort, source, slide)", not df.duplicated(key).any(),
               int(df.duplicated(key).sum()))
    G.flag("gate1 encoder column", set(pu.encoder) == {"UNI"} and set(ph.encoder) == {"UNI2-h"}, (set(pu.encoder), set(ph.encoder)))
    cat = pd.concat([pu, ph], ignore_index=True)
    mm = pm.merge(cat, on=key, suffixes=("", "_p"), validate="one_to_one")
    dmax = float(np.abs(mm[PC].to_numpy(float) - mm[[c + "_p" for c in PC]].to_numpy(float)).max())
    G.flag("gate1 merged file = UNI file + UNI2-h file (same keys, labels; probabilities to 1e-12, as r1_03)",
           len(mm) == len(pm) == len(cat) and dmax < 1e-12 and bool((mm["label"] == mm["label_p"]).all()), (len(mm), dmax))
    chk["merged_max_abs_prob_diff"] = dmax
    exp_blocks = {}
    for s in (42, 43, 44):
        for e in EXPS:
            for k in range(K):
                exp_blocks[(s, e, "UNI", k, "tcga_cancer", "uni_v1_20x")] = 426
                exp_blocks[(s, e, "UNI", k, "tcga_benign", "uni_v1_20x")] = 118
    for e in EXPS:
        for k in range(K):
            exp_blocks[(42, e, "UNI2-h", k, "tcga_cancer", "reproduced_clam")] = 426
            exp_blocks[(42, e, "UNI2-h", k, "tcga_cancer", "trident_archive")] = 426
            exp_blocks[(42, e, "UNI2-h", k, "tcga_benign", "ts_reproduced")] = 118
    sizes = cat.groupby(key[:-1]).size()
    got_blocks = {tuple(int(x) if isinstance(x, (np.integer,)) else x for x in i): int(v) for i, v in sizes.items()}
    G.flag("gate1 block set = 60 UNI + 30 UNI2-h expected (seed, exp, encoder, fold, cohort, source) blocks",
           set(got_blocks) == set(exp_blocks), sorted(set(got_blocks) ^ set(exp_blocks))[:5])
    bad = {str(b): (got_blocks.get(b), n) for b, n in exp_blocks.items() if got_blocks.get(b) != n}
    G.flag("gate1 every block complete (426 DX / 118 TS slides)", not bad, list(bad.items())[:5])
    chk["n_blocks"] = len(got_blocks)
    # gate 2
    for name, df in (("UNI", pu), ("UNI2-h", ph)):
        P = df[PC].to_numpy(float)
        G.flag(f"gate2 {name}: all probabilities finite", bool(np.isfinite(P).all()), int((~np.isfinite(P)).sum()))
        G.flag(f"gate2 {name}: all probabilities >= 0", bool((P >= 0).all()), float(P.min()))
        G.check(f"gate2 {name}: max |row sum - 1|", float(np.abs(P.sum(1) - 1).max()), 0.0, 1e-4)
        chk[f"{name}_max_abs_rowsum_minus_1"] = float(np.abs(P.sum(1) - 1).max())
        chk[f"{name}_min_prob"] = float(P.min())
    # gate 3: ids and labels
    ids_c, ids_b, y_c = D["ids_c"], D["ids_b"], D["y_c"]
    r101 = pd.read_csv(R1D / "tcga_uni_all6" / "per_fold_probs.csv", usecols=["slide_id", "cohort"])
    r105 = pd.read_csv(R1D / "tcga_uni2h_all6" / "per_fold_probs.csv", usecols=["slide_id", "cohort", "feature_source"])
    s_c, s_b = set(ids_c), set(ids_b)
    G.flag("gate3 UNI DX ids = R1_01 cancer ids = load_tcga (426)",
           set(pu[pu.cohort == "tcga_cancer"].slide_id) == set(r101[r101.cohort == "cancer"].slide_id) == s_c and len(s_c) == 426)
    G.flag("gate3 UNI TS ids = R1_01 benign ids = load_tcga (118)",
           set(pu[pu.cohort == "tcga_benign"].slide_id) == set(r101[r101.cohort == "benign"].slide_id) == s_b and len(s_b) == 118)
    for fs, coh, rfs, rcoh, ref in [("reproduced_clam", "tcga_cancer", "reproduced_clam_pipeline", "DX", s_c),
                                    ("trident_archive", "tcga_cancer", "provider_trident_archive", "DX", s_c),
                                    ("ts_reproduced", "tcga_benign", "reproduced_clam_pipeline", "TS", s_b)]:
        mine = set(ph[(ph.feature_source == fs) & (ph.cohort == coh)].slide_id)
        theirs = set(r105[(r105.feature_source == rfs) & (r105.cohort == rcoh)].slide_id)
        G.flag(f"gate3 UNI2-h {fs} ({coh}) ids = R1_05 {rfs} {rcoh} ids = load_tcga", mine == theirs == ref, (len(mine), len(theirs), len(mine ^ theirs)))
    G.flag("gate3 UNI2-h TS rows only from the reproduced pipeline", set(ph[ph.cohort == "tcga_benign"].feature_source) == {"ts_reproduced"})
    lab = pd.read_csv(LABELS_CSV)
    labmap = dict(zip(lab.slide_id, lab.isup_grade.astype(int)))
    G.flag("gate3 labels.csv: 426 slides = load_tcga cancer ids", len(lab) == 426 and set(lab.slide_id) == s_c, len(lab))
    G.flag("gate3 labels.csv ISUP = load_tcga y_c", np.array_equal(np.array([labmap[s] for s in ids_c]), y_c))
    for name, df in (("UNI", pu), ("UNI2-h", ph)):
        dx = df[df.cohort == "tcga_cancer"]; ts = df[df.cohort == "tcga_benign"]
        G.flag(f"gate3 {name}: every DX row label = labels.csv isup_grade", bool((dx.label.to_numpy(int) == dx.slide_id.map(labmap).to_numpy(int)).all()))
        G.flag(f"gate3 {name}: every TS row label = 0", bool((ts.label == 0).all()))
    res["tcga_gates"] = chk
    res["stage_done"]["tcga_gates"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# stage 3: TCGA model statistics
# ----------------------------------------------------------------------------------------------------------------------
def build_arrays(pu, ph, D):
    ids_c, ids_b, y_c = D["ids_c"], D["ids_b"], D["y_c"]
    arr = {}
    for enc, df in (("UNI", pu), ("UNI2-h", ph)):
        for seed in ENC_SEEDS[enc]:
            for exp in EXPS:
                for src in ENC_SRC[enc]:
                    fs_dx, fs_ts, _ = SRC[src]
                    Pc = np.zeros((K, 426, 6)); Pb = np.zeros((K, 118, 6)) if fs_ts else None
                    d = df[(df.seed == seed) & (df.exp == exp)]
                    for k in range(K):
                        dk = d[d.fold == k]
                        c = dk[(dk.cohort == "tcga_cancer") & (dk.feature_source == fs_dx)].set_index("slide_id")
                        assert len(c) == 426 and c.index.is_unique
                        Pc[k] = c.loc[ids_c, PC].to_numpy(float)
                        assert np.array_equal(c.loc[ids_c, "label"].to_numpy(int), y_c)
                        if fs_ts:
                            b = dk[(dk.cohort == "tcga_benign") & (dk.feature_source == fs_ts)].set_index("slide_id")
                            assert len(b) == 118 and b.index.is_unique and (b["label"] == 0).all()
                            Pb[k] = b.loc[ids_b, PC].to_numpy(float)
                    arr[(enc, seed, exp, src)] = (Pc, Pb)
    return arr


def r101_arrays(D):
    pf = pd.read_csv(R1D / "tcga_uni_all6" / "per_fold_probs.csv")
    pc_ = [f"p{i}" for i in range(6)]
    out = {}
    for agg in AGG:
        d = pf[pf.aggregator == agg]
        Pc = np.zeros((K, 426, 6)); Pb = np.zeros((K, 118, 6))
        for k in range(K):
            dk = d[d.fold == k]
            c = dk[dk.cohort == "cancer"].set_index("slide_id"); b = dk[dk.cohort == "benign"].set_index("slide_id")
            Pc[k] = c.loc[D["ids_c"], pc_].to_numpy(float); Pb[k] = b.loc[D["ids_b"], pc_].to_numpy(float)
            assert np.array_equal(c.loc[D["ids_c"], "true_isup"].to_numpy(int), D["y_c"])
        out[agg] = (Pc, Pb)
    return out


def r105_arrays(D, seed=42, protocol="nested"):
    pf = pd.read_csv(R1D / "tcga_uni2h_all6" / "per_fold_probs.csv",
                     usecols=["protocol", "seed", "exp", "fold", "slide_id", "label", "cohort", "feature_source"] + PC)
    pf = pf[(pf.protocol == protocol) & (pf.seed == seed)]
    out = {}
    for agg in AGG:
        d = pf[pf.exp == f"{agg}_bestHP"]
        if d.empty:              # v20_submitted has no UNI2-h ABMIL checkpoints (partly lost)
            continue
        for fs in ("reproduced_clam_pipeline", "provider_trident_archive"):
            Pc = np.zeros((K, 426, 6)); Pb = np.zeros((K, 118, 6)) if fs == "reproduced_clam_pipeline" else None
            for k in range(K):
                dk = d[(d.fold == k) & (d.feature_source == fs)]
                c = dk[dk.cohort == "DX"].set_index("slide_id")
                assert len(c) == 426
                Pc[k] = c.loc[D["ids_c"], PC].to_numpy(float)
                if Pb is not None:
                    b = dk[dk.cohort == "TS"].set_index("slide_id")
                    assert len(b) == 118
                    Pb[k] = b.loc[D["ids_b"], PC].to_numpy(float)
            out[(agg, fs)] = (Pc, Pb)
    del pf
    return out


def model_stats(Pc, Pb, D, R):
    y_c, y_f = D["y_c"], D["y_f"]
    out = {}
    for rule, dec in DEC.items():
        fm = dict(cancer=[], cancer_signed_error=[])
        if Pb is not None:
            fm.update(matched20=[], matched20_sd0=[], full=[], benign_isup0=[])
        for k in range(K):
            pc = dec(Pc[k])
            fm["cancer"].append(qwk(y_c, pc)); fm["cancer_signed_error"].append(float((pc - y_c).mean()))
            if Pb is not None:
                pb = dec(Pb[k])
                v = m20_values(pc, pb, D, R)
                fm["matched20"].append(float(v.mean())); fm["matched20_sd0"].append(float(v.std()))
                fm["full"].append(qwk(y_f, np.concatenate([pc, pb]))); fm["benign_isup0"].append(int((pb == 0).sum()))
        Ec = Pc.mean(0); Eb = Pb.mean(0) if Pb is not None else None
        pc = dec(Ec); pb = dec(Eb) if Eb is not None else None
        ens = composition(pc, pb, D, R, patient=(rule == "R2"))     # patient-cluster CIs for the primary rule only
        ens["signed_error"] = signed_error(pc, y_c)
        if pb is not None:
            ens["benign_pred_counts"] = {int(g): int((pb == g).sum()) for g in range(6)}
            ens["benign_le2"] = int((pb <= 2).sum())
        out[rule] = dict(fold_models={m: msd(v) for m, v in fm.items()}, ensemble=ens)
    return out


def stage_tcga_models(res, G, D, R, arr, A101):
    # resample identity with r1_01: the RetNet R2 ensemble numbers and CIs of r1_01_results.json are reproduced exactly
    r101 = rj(ANALYSIS / "r1_01_results.json")["configs"]
    for agg in ("RetNet", "ABMIL"):
        Pc, Pb = A101[agg]
        comp = composition(r2(Pc.mean(0)), r2(Pb.mean(0)), D, R)
        ref = r101[agg]["R2"]
        for c in ("cancer_only", "matched20", "full"):
            G.check(f"resamples = r1_01: {agg} R2 {c} point", comp[c]["qwk" if c != "matched20" else "mean"],
                    ref[c]["qwk" if c != "matched20" else "mean"], 1e-12)
            for ci in ("slide_ci", "patient_ci"):
                for j in (0, 1):
                    G.check(f"resamples = r1_01: {agg} R2 {c} {ci}[{j}]", comp[c][ci][j], ref[c][ci][j], 1e-12)
        G.check(f"resamples = r1_01: {agg} R2 matched20 sd1", comp["matched20"]["sd1"], ref["matched20"]["sd1"], 1e-12)
    models = res.setdefault("tcga_models", {})
    for (enc, seed, exp, src), (Pc, Pb) in sorted(arr.items()):
        key = f"{enc}|{seed}|{exp}|{src}"
        if key in models:
            continue
        models[key] = model_stats(Pc, Pb, D, R)
        m = models[key]["R2"]
        print(f"TCGA {key}: R2 ens cancer {m['ensemble']['cancer_only']['qwk']:.4f}"
              + (f", full {m['ensemble']['full']['qwk']:.4f}, benign ISUP0 {m['ensemble']['benign_isup0']}" if Pb is not None else ""))
        save(res)
    # seed averages (UNI v1, three seeds)
    sa = {}
    for exp in EXPS:
        o = {}
        for rule in DEC:
            mo = {}
            for metric in ("cancer", "matched20", "full", "benign_isup0", "cancer_signed_error"):
                fmm = [models[f"UNI|{s}|{exp}|uni_v1"][rule]["fold_models"][metric]["mean"] for s in ENC_SEEDS["UNI"]]
                pool = sum((models[f"UNI|{s}|{exp}|uni_v1"][rule]["fold_models"][metric]["values"] for s in ENC_SEEDS["UNI"]), [])
                ens_key = {"cancer": ("cancer_only", "qwk"), "matched20": ("matched20", "mean"), "full": ("full", "qwk")}.get(metric)
                if metric == "benign_isup0":
                    ensv = [models[f"UNI|{s}|{exp}|uni_v1"][rule]["ensemble"]["benign_isup0"] for s in ENC_SEEDS["UNI"]]
                elif metric == "cancer_signed_error":
                    ensv = [models[f"UNI|{s}|{exp}|uni_v1"][rule]["ensemble"]["signed_error"]["mean"] for s in ENC_SEEDS["UNI"]]
                else:
                    ensv = [models[f"UNI|{s}|{exp}|uni_v1"][rule]["ensemble"][ens_key[0]][ens_key[1]] for s in ENC_SEEDS["UNI"]]
                mo[metric] = dict(fold_model_mean_per_seed=fmm, fold_model_mean_over_seeds=float(np.mean(fmm)),
                                  fold_model_mean_sd_over_seeds=float(np.std(fmm, ddof=1)),
                                  pooled15=msd(pool), ensemble_per_seed=[float(x) for x in ensv],
                                  ensemble_mean_over_seeds=float(np.mean(ensv)), ensemble_sd_over_seeds=float(np.std(ensv, ddof=1)),
                                  ensemble_min=float(np.min(ensv)), ensemble_max=float(np.max(ensv)))
            o[rule] = mo
        sa[exp] = o
    res["tcga_seed_average_uni"] = sa
    res["stage_done"]["tcga_models"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# stage 4: gate 5, the four notebook summaries recomputed
# ----------------------------------------------------------------------------------------------------------------------
def stage_notebook_recompute(res, G):
    models = res["tcga_models"]
    src_of_arm = {"uni_v1": "uni_v1", "reproduced_clam": "reproduced", "trident_archive": "trident"}
    rule_of = {"argmax": "R1", "eisup": "R2"}
    out = {}

    def cmp(table, name, got, want, mism, diffs):
        if want is None or (isinstance(want, float) and np.isnan(want)):
            if got is None:
                return
            mism.append(dict(table=table, item=name, got=got, want=None, note="notebook value missing"))
            return
        if got is None:
            mism.append(dict(table=table, item=name, got=None, want=float(want), note="no recomputed value"))
            return
        d = abs(float(got) - float(want))
        diffs.append(d)
        if d > 1e-4:
            mism.append(dict(table=table, item=name, got=float(got), want=float(want), diff=d))

    # summary_by_model.csv
    sbm = pd.read_csv(TC / "summary_by_model.csv")
    mism, diffs = [], []
    for r in sbm.itertuples(index=False):
        mk = f"{r.encoder}|{int(r.seed)}|{r.exp}|{src_of_arm[r.arm]}"
        m = models[mk][rule_of[r.rule]]
        nm = f"{mk}|{r.model}|{r.rule}"
        if r.model.startswith("fold"):
            k = int(r.model[4:])
            fm = m["fold_models"]
            got = dict(cancer=fm["cancer"]["values"][k],
                       full=fm["full"]["values"][k] if "full" in fm else None,
                       isup0=fm["benign_isup0"]["values"][k] if "benign_isup0" in fm else None,
                       m20=fm["matched20"]["values"][k] if "matched20" in fm else None,
                       m20sd0=fm["matched20_sd0"]["values"][k] if "matched20_sd0" in fm else None)
        else:
            e = m["ensemble"]
            got = dict(cancer=e["cancer_only"]["qwk"], full=e["full"]["qwk"] if e["full"] else None,
                       isup0=e["benign_isup0"], m20=e["matched20"]["mean"] if e["matched20"] else None,
                       m20sd0=e["matched20"]["sd0"] if e["matched20"] else None)
        cmp("summary_by_model", nm + "|tcga_cancer_qwk", got["cancer"], r.tcga_cancer_qwk, mism, diffs)
        cmp("summary_by_model", nm + "|tcga_full_qwk", got["full"], r.tcga_full_qwk, mism, diffs)
        cmp("summary_by_model", nm + "|tcga_benign_isup0", got["isup0"], r.tcga_benign_isup0, mism, diffs)
        cmp("summary_by_model", nm + "|tcga_matched20_qwk", got["m20"], r.tcga_matched20_qwk, mism, diffs)
        cmp("summary_by_model", nm + "|tcga_matched20_sd0_over_draws", got["m20sd0"], r.tcga_matched20_sd0_over_draws, mism, diffs)
        G.flag(f"summary_by_model {nm}: n = 426 (+118)", int(r.tcga_cancer_n) == 426 and (np.isnan(r.tcga_benign_n) or int(r.tcga_benign_n) == 118))
        if not (isinstance(r.tcga_benign_order_complete, float) and np.isnan(r.tcga_benign_order_complete)):
            G.flag(f"summary_by_model {nm}: benign order complete", bool(r.tcga_benign_order_complete))
    out["summary_by_model"] = dict(rows=len(sbm), n_values_compared=len(diffs), max_abs_diff=float(max(diffs)), mismatches_gt_1em4=mism)
    G.flag("gate5 summary_by_model.csv: 120 rows, no mismatch > 1e-4", len(sbm) == 120 and not mism, (len(sbm), mism[:3]))
    # summary_fold_models_and_ensemble.csv
    sfe = pd.read_csv(TC / "summary_fold_models_and_ensemble.csv")
    met = {"tcga_cancer_qwk": ("cancer", ("cancer_only", "qwk")), "tcga_full_qwk": ("full", ("full", "qwk")),
           "tcga_matched20_qwk": ("matched20", ("matched20", "mean")), "tcga_benign_isup0": ("benign_isup0", None)}
    mism, diffs = [], []
    for r in sfe.itertuples(index=False):
        mk = f"{r.encoder}|{int(r.seed)}|{r.exp}|{src_of_arm[r.arm]}"
        m = models[mk][rule_of[r.rule]]
        fmk, ek = met[r.metric]
        nm = f"{mk}|{r.rule}|{r.metric}"
        cmp("summary_fold_models_and_ensemble", nm + "|fold_models_mean", m["fold_models"][fmk]["mean"], r.fold_models_mean, mism, diffs)
        cmp("summary_fold_models_and_ensemble", nm + "|fold_models_sd_ddof1", m["fold_models"][fmk]["sd1"], r.fold_models_sd_ddof1, mism, diffs)
        cmp("summary_fold_models_and_ensemble", nm + "|n_fold_models", 5, r.n_fold_models, mism, diffs)
        ensv = m["ensemble"]["benign_isup0"] if ek is None else m["ensemble"][ek[0]][ek[1]]
        cmp("summary_fold_models_and_ensemble", nm + "|ensemble", ensv, r.ensemble, mism, diffs)
    out["summary_fold_models_and_ensemble"] = dict(rows=len(sfe), n_values_compared=len(diffs), max_abs_diff=float(max(diffs)), mismatches_gt_1em4=mism)
    G.flag("gate5 summary_fold_models_and_ensemble.csv: 68 rows, no mismatch > 1e-4", len(sfe) == 68 and not mism, (len(sfe), mism[:3]))
    # summary_seed_average.csv
    ssa = pd.read_csv(TC / "summary_seed_average.csv")
    mism, diffs = [], []
    for r in ssa.itertuples(index=False):
        seeds = ENC_SEEDS[r.encoder]
        fmk, ek = met[r.metric]
        ms = [models[f"{r.encoder}|{s}|{r.exp}|{src_of_arm[r.arm]}"][rule_of[r.rule]] for s in seeds]
        fmm = [m["fold_models"][fmk]["mean"] for m in ms]
        ens = [(m["ensemble"]["benign_isup0"] if ek is None else m["ensemble"][ek[0]][ek[1]]) for m in ms]
        nm = f"{r.encoder}|{r.arm}|{r.exp}|{r.rule}|{r.metric}"
        cmp("summary_seed_average", nm + "|n_seeds", len(seeds), r.n_seeds, mism, diffs)
        cmp("summary_seed_average", nm + "|fold_models_mean_over_seeds", float(np.mean(fmm)), r.fold_models_mean_over_seeds, mism, diffs)
        cmp("summary_seed_average", nm + "|sd_over_seeds", float(np.std(fmm, ddof=1)) if len(fmm) > 1 else None, r.sd_over_seeds, mism, diffs)
        cmp("summary_seed_average", nm + "|ensemble_mean_over_seeds", float(np.mean(ens)), r.ensemble_mean_over_seeds, mism, diffs)
    out["summary_seed_average"] = dict(rows=len(ssa), n_values_compared=len(diffs), max_abs_diff=float(max(diffs)), mismatches_gt_1em4=mism)
    G.flag("gate5 summary_seed_average.csv: 36 rows, no mismatch > 1e-4", len(ssa) == 36 and not mism, (len(ssa), mism[:3]))
    # summary_uni2h_pipeline_delta.csv (notebook sign: trident_archive - reproduced_clam)
    spd = pd.read_csv(TC / "summary_uni2h_pipeline_delta.csv")
    mism, diffs = [], []
    for r in spd.itertuples(index=False):
        rule = rule_of[r.rule]
        mr = models[f"UNI2-h|{int(r.seed)}|{r.exp}|reproduced"][rule]; mt = models[f"UNI2-h|{int(r.seed)}|{r.exp}|trident"][rule]
        if r.model.startswith("fold"):
            k = int(r.model[4:]); a = mr["fold_models"]["cancer"]["values"][k]; b = mt["fold_models"]["cancer"]["values"][k]
        else:
            a = mr["ensemble"]["cancer_only"]["qwk"]; b = mt["ensemble"]["cancer_only"]["qwk"]
        nm = f"{r.exp}|{r.model}|{r.rule}"
        cmp("summary_uni2h_pipeline_delta", nm + "|reproduced_clam", a, r.reproduced_clam, mism, diffs)
        cmp("summary_uni2h_pipeline_delta", nm + "|trident_archive", b, r.trident_archive, mism, diffs)
        cmp("summary_uni2h_pipeline_delta", nm + "|delta", b - a, r.delta_trident_archive_minus_reproduced_clam, mism, diffs)
    out["summary_uni2h_pipeline_delta"] = dict(rows=len(spd), n_values_compared=len(diffs), max_abs_diff=float(max(diffs)), mismatches_gt_1em4=mism)
    G.flag("gate5 summary_uni2h_pipeline_delta.csv: 24 rows, no mismatch > 1e-4", len(spd) == 24 and not mism, (len(spd), mism[:3]))
    res["notebook_recompute"] = out
    res["stage_done"]["notebook_recompute"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# stage 5: comparisons (paired slide bootstrap, same resamples as r1_01)
# ----------------------------------------------------------------------------------------------------------------------
def paired_delta(Pa, Pb_, Qa, Qb, D, R, rule="R2"):
    """QWK(a) - QWK(b) of two five-fold ensembles on the same slides; paired slide bootstrap (sl_c / sl_f)."""
    y_c, y_f = D["y_c"], D["y_f"]
    dec = DEC[rule]
    a_c, b_c = dec(Pa.mean(0)), dec(Qa.mean(0))
    o = dict(cancer_only=dict(a=qwk(y_c, a_c), b=qwk(y_c, b_c)))
    o["cancer_only"]["delta"] = o["cancer_only"]["a"] - o["cancer_only"]["b"]
    boot = np.array([qwk(y_c[i], a_c[i]) - qwk(y_c[i], b_c[i]) for i in R["sl_c"]])
    o["cancer_only"].update(slide_ci=pct_ci(boot), frac_boot_le0=float((boot <= 0).mean()), agreement=float((a_c == b_c).mean()))
    if Pb_ is not None and Qb is not None:
        a_f = np.concatenate([a_c, dec(Pb_.mean(0))]); b_f = np.concatenate([b_c, dec(Qb.mean(0))])
        o["full"] = dict(a=qwk(y_f, a_f), b=qwk(y_f, b_f))
        o["full"]["delta"] = o["full"]["a"] - o["full"]["b"]
        bootf = np.array([qwk(y_f[i], a_f[i]) - qwk(y_f[i], b_f[i]) for i in R["sl_f"]])
        o["full"].update(slide_ci=pct_ci(bootf), frac_boot_le0=float((bootf <= 0).mean()))
    return o


def stage_comparisons(res, G, D, R, arr, A101):
    r101 = rj(ANALYSIS / "r1_01_results.json")["configs"]
    r103 = rj(ANALYSIS / "r1_03_results.json")
    r105 = rj(ANALYSIS / "r1_05_results.json")
    models = res["tcga_models"]
    cmpres = res.setdefault("comparisons", {})
    y_c, y_f = D["y_c"], D["y_f"]
    # array-identity gates (cheap, re-run every time): the comparison arrays reproduce the stored reference values
    for agg in AGG:
        Qc, Qb = A101[agg]
        qc = r2(Qc.mean(0)); qb = r2(Qb.mean(0))
        G.check(f"R1_01 arrays reproduce r1_01 {agg} R2 cancer", qwk(y_c, qc), r101[agg]["R2"]["cancer_only"]["qwk"], 1e-12)
        G.check(f"R1_01 arrays reproduce r1_01 {agg} R2 full", qwk(y_f, np.concatenate([qc, qb])), r101[agg]["R2"]["full"]["qwk"], 1e-12)
    A105 = r105_arrays(D)
    for agg in AGG:
        Qc, Qb = A105[(agg, "reproduced_clam_pipeline")]
        qc = r2(Qc.mean(0)); qb = r2(Qb.mean(0))
        ref = r105["configs"][f"nested|42|{agg}|reproduced_clam_pipeline"]["R2"]
        G.check(f"R1_05 arrays reproduce r1_05 nested|42|{agg} R2 cancer", qwk(y_c, qc), ref["cancer_only"]["qwk"], 1e-12)
        G.check(f"R1_05 arrays reproduce r1_05 nested|42|{agg} R2 full", qwk(y_f, np.concatenate([qc, qb])), ref["full"]["qwk"], 1e-12)
    # (a) UNI v1: CLAM (nested, seed s) - the six configurations of R1_01 (seed-42 checkpoints of the submitted protocol)
    #     seed 42: all six, cancer-only and full; seeds 43/44: ABMIL, SpatialAdd, RetNet, cancer-only. Saved per pair.
    o = cmpres.setdefault("vs_main_uni_r1_01", {})
    for seed in ENC_SEEDS["UNI"]:
        for exp in EXPS:
            Pc, Pb = arr[("UNI", seed, exp, "uni_v1")]
            for agg in (AGG if seed == 42 else ["ABMIL", "SpatialAdd", "RetNet"]):
                key = f"{seed}|{exp}-{agg}"
                if key in o:
                    continue
                Qc, Qb = A101[agg]
                o[key] = paired_delta(Pc, Pb if seed == 42 else None, Qc, Qb if seed == 42 else None, D, R)
                save(res)
                print(f"vs R1_01: {key} cancer delta {o[key]['cancer_only']['delta']:+.4f} {o[key]['cancer_only']['slide_ci']}")
    # (b) UNI2-h: CLAM (nested seed 42) - the six nested seed-42 configurations of R1_05, primary feature source;
    #     full composition for ABMIL and RetNet only. Saved per pair.
    o = cmpres.setdefault("vs_main_uni2h_nested42", {})
    for exp in EXPS:
        Pc, Pb = arr[("UNI2-h", 42, exp, "reproduced")]
        for agg in AGG:
            key = f"{exp}-{agg}|reproduced"
            if key in o:
                continue
            Qc, Qb = A105[(agg, "reproduced_clam_pipeline")]
            withfull = agg in ("ABMIL", "RetNet")
            o[key] = paired_delta(Pc, Pb if withfull else None, Qc, Qb if withfull else None, D, R)
            save(res)
            print(f"vs R1_05 nested 42: {key} cancer delta {o[key]['cancer_only']['delta']:+.4f} {o[key]['cancer_only']['slide_ci']}")
    del A105
    # (c) UNI2-h pipeline sensitivity: reproduced - provider archive (r1_05 sign), same checkpoints, same 426 slides
    if "pipeline_delta_uni2h" not in cmpres:
        o = {}
        for exp in EXPS:
            Pr, _ = arr[("UNI2-h", 42, exp, "reproduced")]; Pp, _ = arr[("UNI2-h", 42, exp, "trident")]
            m = {}
            for rule, dec in DEC.items():
                pr, pp = dec(Pr.mean(0)), dec(Pp.mean(0))
                d = qwk(D["y_c"], pr) - qwk(D["y_c"], pp)
                boot = [qwk(D["y_c"][i], pr[i]) - qwk(D["y_c"][i], pp[i]) for i in R["sl_c"]]
                fmd = [qwk(D["y_c"], dec(Pr[k])) - qwk(D["y_c"], dec(Pp[k])) for k in range(K)]
                m[rule] = dict(qwk_reproduced=qwk(D["y_c"], pr), qwk_provider=qwk(D["y_c"], pp), delta=d, paired_slide_ci=pct_ci(boot),
                               frac_boot_le0=float(np.mean(np.array(boot) <= 0)), agreement=float((pr == pp).mean()),
                               within1=float((np.abs(pr - pp) <= 1).mean()), mean_grade_diff=float((pr - pp).mean()),
                               fold_model_delta=msd(fmd), fold_models_positive=int(sum(x > 0 for x in fmd)))
            o[exp] = m
        main6 = r105["pipeline_delta"]["summary"]["primary_six_R2"]
        nested6 = {k: r105["pipeline_delta"]["models"][k]["R2"]["delta"] for k in r105["pipeline_delta"]["models"] if k.startswith("nested|42|")}
        o["context_r1_05"] = dict(primary_six_R2=dict(mean=main6["mean"], min=main6["min"], max=main6["max"], n_positive=main6["n_positive"]),
                                  nested_seed42_R2=nested6)
        cmpres["pipeline_delta_uni2h"] = o
        save(res)
    # (d) Karolinska-only (R1_03) - full cohort (this notebook, seed 42), CLAM-SB / CLAM-MB, UNI v1
    if "karolinska_only_minus_full" not in cmpres:
        ko = pd.read_csv(R1D / "karolinska_only" / "external" / "per_fold_probs_tcga_seed42.csv")
        o = {}
        for exp in EXPS:
            d = ko[ko.exp == exp]
            Kc = np.zeros((K, 426, 6)); Kb = np.zeros((K, 118, 6))
            for k in range(K):
                dk = d[d.fold == k]
                c = dk[dk.cohort == "tcga_cancer"].set_index("slide_id"); b = dk[dk.cohort == "tcga_benign"].set_index("slide_id")
                assert len(c) == 426 and len(b) == 118
                Kc[k] = c.loc[D["ids_c"], PC].to_numpy(float); Kb[k] = b.loc[D["ids_b"], PC].to_numpy(float)
            ref = r103["models_detail"][SHORT[exp]]["eisup"]
            # R2 only, slide CIs only (light version of model_stats)
            fmv = dict(cancer=[], matched20=[], full=[])
            for k in range(K):
                pc_k, pb_k = r2(Kc[k]), r2(Kb[k])
                fmv["cancer"].append(qwk(y_c, pc_k)); fmv["matched20"].append(float(m20_values(pc_k, pb_k, D, R).mean()))
                fmv["full"].append(qwk(y_f, np.concatenate([pc_k, pb_k])))
            kc_ens = r2(Kc.mean(0))
            kst = dict(fold_models={m: msd(v) for m, v in fmv.items()},
                       ensemble=composition(kc_ens, r2(Kb.mean(0)), D, R, patient=False))
            kst["ensemble"]["signed_error"] = signed_error(kc_ens, y_c)
            for comp, fld in (("cancer_only", "qwk"), ("matched20", "mean"), ("full", "qwk")):
                G.check(f"R1_03 arrays reproduce r1_03 {exp} R2 ensemble {comp}", kst["ensemble"][comp][fld], ref["ensemble"][comp][fld], 1e-12)
            G.check(f"R1_03 arrays reproduce r1_03 {exp} R2 ensemble cancer slide CI lo", kst["ensemble"]["cancer_only"]["slide_ci"][0], ref["ensemble"]["cancer_only"]["slide_ci"][0], 1e-12)
            for fmk, rk in (("cancer", "tcga_cancer"), ("matched20", "tcga_matched20"), ("full", "tcga_full")):
                G.check(f"R1_03 arrays reproduce r1_03 {exp} R2 fold-model {fmk} mean", kst["fold_models"][fmk]["mean"], ref["fold_models"][rk]["mean"], 1e-12)
            Pc, Pb = arr[("UNI", 42, exp, "uni_v1")]
            dd = paired_delta(Kc, Kb, Pc, Pb, D, R)       # a = Karolinska-only, b = full cohort
            full = models[f"UNI|42|{exp}|uni_v1"]["R2"]
            o[exp] = dict(delta_R2_ensemble=dd,
                          fold_model_cancer=dict(ko=kst["fold_models"]["cancer"], full=full["fold_models"]["cancer"],
                                                 ko_minus_full=kst["fold_models"]["cancer"]["mean"] - full["fold_models"]["cancer"]["mean"]),
                          fold_model_matched20=dict(ko=kst["fold_models"]["matched20"], full=full["fold_models"]["matched20"],
                                                    ko_minus_full=kst["fold_models"]["matched20"]["mean"] - full["fold_models"]["matched20"]["mean"]),
                          signed_error_ens=dict(ko=kst["ensemble"]["signed_error"]["mean"], full=full["ensemble"]["signed_error"]["mean"]))
        o["context_r1_03"] = {s: r103["full_cohort_reference"][s]["delta_karolinska_minus_full_R2_ensemble"] for s in r103["full_cohort_reference"]}
        cmpres["karolinska_only_minus_full"] = o
        del ko
        save(res)
    # (e) context: Hao et al. values (different protocol) next to ours (fold-model matched-20, R2)
    if "vs_hao_context" not in cmpres:
        o = {}
        for exp in EXPS:
            h = HAO[exp][0]
            per_seed = {str(s): models[f"UNI|{s}|{exp}|uni_v1"]["R2"]["fold_models"]["matched20"]["mean"] for s in ENC_SEEDS["UNI"]}
            o[exp] = dict(hao=HAO[exp], ours_fold_matched20_R2_seed42=models[f"UNI|42|{exp}|uni_v1"]["R2"]["fold_models"]["matched20"],
                          ours_fold_matched20_R2_per_seed=per_seed,
                          ours_minus_hao_seed42=per_seed["42"] - h,
                          ours_minus_hao_seed_mean=float(np.mean(list(per_seed.values()))) - h,
                          ours_minus_hao_per_seed={s: v - h for s, v in per_seed.items()},
                          ko_minus_hao=r103["comparisons"][SHORT[exp]]["matched20_R2_minus_hao"])
        cmpres["vs_hao_context"] = o
        save(res)
    res["stage_done"]["comparisons"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# stage 6: exploratory rank comparison with the CLAM cells added to the twelve H4 cells
# ----------------------------------------------------------------------------------------------------------------------
def stage_rank(res, G):
    MS = rj(ANALYSIS / "multiseed_tables_final_2026-11-02.json")["cells"]
    prim = pd.read_csv(ANALYSIS / "h4_tcga_cells_primary.csv")
    sens = pd.read_csv(ANALYSIS / "h4_tcga_cells_sensitivity.csv")
    models = res["tcga_models"]; cells = res["panda"]["cells"]
    names = [f"UNI|{a}" for a in AGG] + [f"UNI2-h|{a}" for a in AGG]
    P12 = np.array([MS[n]["mean"] for n in names])
    T12p = np.array([float(prim[(prim.encoder == n.split("|")[0]) & (prim.aggregator == n.split("|")[1])].qwk.iloc[0]) for n in names])
    T12s = np.array([float(sens[(sens.encoder == n.split("|")[0]) & (sens.aggregator == n.split("|")[1])].qwk.iloc[0]) for n in names])
    k12 = stats.kendalltau(P12, T12p).statistic
    k12s = stats.kendalltau(P12, T12s).statistic
    h4 = rj(ANALYSIS / "r1_05_results.json")["h4"]
    G.check("H4 primary tau (12 cells) = r1_05", k12, h4["primary"]["tau"], 1e-12)
    G.check("H4 sensitivity tau (12 cells) = r1_05", k12s, h4["sensitivity_seed_mean"]["tau"], 1e-12)
    clam_names = [f"UNI|{SHORT[e]}" for e in EXPS] + [f"UNI2-h|{SHORT[e]}" for e in EXPS]
    Pc = np.array([cells[f"UNI|{e}"]["mean"] for e in EXPS] + [cells[f"UNI2-h|{e}"]["mean"] for e in EXPS])
    Tc_s42 = np.array([models[f"UNI|42|{e}|uni_v1"]["R2"]["ensemble"]["cancer_only"]["qwk"] for e in EXPS]
                      + [models[f"UNI2-h|42|{e}|reproduced"]["R2"]["ensemble"]["cancer_only"]["qwk"] for e in EXPS])
    Tc_sm = np.array([res["tcga_seed_average_uni"][e]["R2"]["cancer"]["ensemble_mean_over_seeds"] for e in EXPS]
                     + [models[f"UNI2-h|42|{e}|reproduced"]["R2"]["ensemble"]["cancer_only"]["qwk"] for e in EXPS])

    def tau(Pv, Tv, nm, perm=True):
        k = stats.kendalltau(Pv, Tv)
        o = dict(cells=nm, tau=float(k.statistic), p_scipy_two_sided=float(k.pvalue), panda=Pv.tolist(), tcga=Tv.tolist(),
                 panda_rank=(np.argsort(-Pv).argsort() + 1).tolist(), tcga_rank=(np.argsort(-Tv).argsort() + 1).tolist())
        if perm:
            o["permutation"] = perm_p_tau(Pv, Tv)
        return o
    out = dict(note="EXPLORATORY (post hoc): H4 was pre-specified on the twelve configurations; CLAM cells use nested runs "
                    "(PANDA: UNI v1 three-seed mean, UNI2-h seed 42; TCGA: five-fold ensemble, R2, cancer-only)",
               h4_primary_12_reproduced=float(k12),
               tau16_primary=tau(np.concatenate([P12, Pc]), np.concatenate([T12p, Tc_s42]), names + clam_names),
               tau16_sensitivity=tau(np.concatenate([P12, Pc]), np.concatenate([T12s, Tc_sm]), names + clam_names),
               tau8_uni_primary=tau(np.concatenate([P12[:6], Pc[:2]]), np.concatenate([T12p[:6], Tc_s42[:2]]), names[:6] + clam_names[:2], perm=False),
               tau8_uni2h_primary=tau(np.concatenate([P12[6:], Pc[2:]]), np.concatenate([T12p[6:], Tc_s42[2:]]), names[6:] + clam_names[2:], perm=False),
               tau6_uni_main_only=float(stats.kendalltau(P12[:6], T12p[:6]).statistic))
    res["rank_exploratory"] = out
    res["stage_done"]["rank"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# stage 7: facts used by the proposed text (every count / qualifier derived and asserted here)
# ----------------------------------------------------------------------------------------------------------------------
def stage_facts(res, G, D, A101):
    """Every count or qualifier used in the proposed manuscript text, derived from the stored results."""
    r101 = rj(ANALYSIS / "r1_01_results.json")["configs"]
    r105 = rj(ANALYSIS / "r1_05_results.json")
    M = res["tcga_models"]; P = res["panda"]; C = res["comparisons"]
    f = {}
    # --- training recipe of the CLAM runs = recipe of the main nested runs (fold-0 records of every run)
    rec = {}
    for enc, seed in RUNS:
        main = rj(R1D / f"seed{seed}_nested" / enc / "predictions" / "ABMIL_bestHP_fold0_predictions.json")
        for exp in EXPS:
            d = rj(CB / f"seed{seed}_nested" / enc / "predictions" / f"{exp}_fold0_predictions.json")
            same = {k: (d["hp"].get(k), main["hp"].get(k)) for k in ("optimizer", "lr", "weight_decay", "loss", "label_smoothing", "focal_gamma")}
            same.update({f"config.{k}": (d["config"].get(k), main["config"].get(k)) for k in
                         ("epochs", "patience", "early_stop_threshold", "max_grad_norm", "use_class_weights", "n_folds", "hidden_dim", "input_dim")})
            same["inner_split.frac"] = (d["inner_split"]["frac"], main["inner_split"]["frac"])
            same["inner_split.strata"] = (d["inner_split"]["strata"], main["inner_split"]["strata"])
            for k, (a, b) in same.items():
                G.flag(f"recipe {enc} s{seed} {exp}: {k} = main nested ABMIL", a == b, (a, b))
            rec[f"{enc}|{seed}|{exp}"] = dict(hp=d["hp"], config=d["config"], inner_split=d["inner_split"], main_hp=main["hp"],
                                              differs_from_main={k: v for k, v in d["hp"].items() if main["hp"].get(k) != v})
        del main
    f["recipe"] = rec
    # --- benign predictions (R2 ensemble) of the main configurations, for context
    ctx = {}
    for agg in AGG:
        Qc, Qb = A101[agg]
        pb = r2(Qb.mean(0))
        ctx[f"UNI|{agg}|r1_01_seed42"] = {int(g): int((pb == g).sum()) for g in range(6)}
    for prot in ("nested", "v20_submitted"):
        A105 = r105_arrays(D, seed=42, protocol=prot)
        for agg in AGG:
            if (agg, "reproduced_clam_pipeline") not in A105:
                continue
            Qc, Qb = A105[(agg, "reproduced_clam_pipeline")]
            if not np.isfinite(Qb).all() or Qb.sum() == 0:
                continue
            pb = r2(Qb.mean(0))
            ctx[f"UNI2-h|{agg}|{prot}_seed42"] = {int(g): int((pb == g).sum()) for g in range(6)}
        del A105
    for k in ("UNI|42|CLAM_SB|uni_v1", "UNI|42|CLAM_MB|uni_v1", "UNI2-h|42|CLAM_SB|reproduced", "UNI2-h|42|CLAM_MB|reproduced"):
        ctx[k] = {int(g): int(v) for g, v in M[k]["R2"]["ensemble"]["benign_pred_counts"].items()}
    f["benign_R2_ensemble_pred_counts"] = ctx
    f["benign_R2_ge4"] = {k: int(v.get(4, 0) + v.get(5, 0)) for k, v in ctx.items()}
    f["benign_R2_isup0"] = {k: int(v.get(0, 0)) for k, v in ctx.items()}
    # --- fold model below the ensemble (cancer-only, R2) for every CLAM model set
    fm_below = {k: M[k]["R2"]["fold_models"]["cancer"]["mean"] < M[k]["R2"]["ensemble"]["cancer_only"]["qwk"] for k in M}
    f["fold_mean_below_ensemble_cancer_R2"] = fm_below
    f["fold_cancer_R2_range_all_clam_uni"] = [min(min(M[f"UNI|{s}|{e}|uni_v1"]["R2"]["fold_models"]["cancer"]["values"]) for s in ENC_SEEDS["UNI"] for e in EXPS),
                                              max(max(M[f"UNI|{s}|{e}|uni_v1"]["R2"]["fold_models"]["cancer"]["values"]) for s in ENC_SEEDS["UNI"] for e in EXPS)]
    # --- UNI2-h: highest cancer-only R2 value among every UNI2-h model evaluated on TCGA-PRAD (R1_05: both protocols,
    #     all seeds, both feature sources)
    all105 = {k: v["R2"]["cancer_only"]["qwk"] for k, v in r105["configs"].items()}
    f["uni2h_max_r1_05_cancer_R2"] = dict(key=max(all105, key=all105.get), value=max(all105.values()), n=len(all105))
    # --- PANDA health of the 40 CLAM fold runs
    f["panda_health"] = dict(nonfinite_loss_total=int(sum(v["nonfinite_loss_total"] for v in P["runs"].values())),
                             fp32_sel_total=int(sum(v["fp32_sel_total"] for v in P["runs"].values())),
                             fp32_inner_total=int(sum(v["fp32_inner_total"] for v in P["runs"].values())),
                             fp32_outer_total=int(sum(v["fp32_outer_total"] for v in P["runs"].values())),
                             diverged=int(sum(len(x) for v in P["runs"].values() for x in v["diverged_epochs"])),
                             n_fold_runs=int(sum(len(v["fold_qwks"]) for v in P["runs"].values())))
    # --- pipeline sign of the six main configurations (r1_05 sign: reproduced - archive)
    pdm = r105["pipeline_delta"]["models"]
    f["pipeline_delta_main_positive"] = dict(
        primary=[k for k in r105["pipeline_delta"]["summary"]["primary_six_R2"]["keys"] if pdm[k]["R2"]["delta"] > 0],
        nested42=[k for k in pdm if k.startswith("nested|42|") and pdm[k]["R2"]["delta"] > 0])
    # --- Karolinska-only minus full cohort for the five aggregators trained on both cohorts (ensemble, R2, cancer-only)
    r103 = rj(ANALYSIS / "r1_03_results.json")
    ko5 = {s: r103["full_cohort_reference"][s]["delta_karolinska_minus_full_R2_ensemble"]["cancer_only"] for s in r103["full_cohort_reference"]}
    for e in EXPS:
        ko5[SHORT[e]] = C["karolinska_only_minus_full"][e]["delta_R2_ensemble"]["cancer_only"]
    f["ko_minus_full_five"] = {k: dict(delta=v["delta"], slide_ci=v["slide_ci"]) for k, v in ko5.items()}
    # --- PANDA
    f["panda_rank_uni"] = {SHORT[e]: P["ranks"]["UNI"]["rank"][SHORT[e]] for e in EXPS}
    f["panda_order_uni"] = P["ranks"]["UNI"]["order"]
    f["panda_rank_uni2h_vs_threeseed_main"] = {SHORT[e]: P["ranks"]["UNI2-h"]["rank"][SHORT[e]] for e in EXPS}
    f["panda_rank_uni2h_seed42_only"] = {SHORT[e]: P["ranks"]["UNI2-h_seed42_only"]["rank"][SHORT[e]] for e in EXPS}
    pr = P["pairs_exploratory"]
    f["panda_pairs"] = {k: dict(mean=v["mean"], folds_better=v["folds_better"], replicates_positive=v["replicates_positive"],
                                n_replicates=v["n_replicates"], p_nb=v.get("p_nb"), ci_nb=v.get("ci_nb"), signflip=v["signflip_replicates"])
                        for k, v in pr.items()}
    # --- TCGA UNI v1 (nested CLAM seeds vs the R1_01 seed-42 configurations)
    ens = {(s, e): M[f"UNI|{s}|{e}|uni_v1"]["R2"]["ensemble"] for s in ENC_SEEDS["UNI"] for e in EXPS}
    topk_max = max(r101[a]["R2"]["cancer_only"]["qwk"] for a in TOPK)
    f["uni_topk_max_cancer_R2"] = topk_max
    f["uni_n_clam_models_above_all_topk"] = int(sum(v["cancer_only"]["qwk"] > topk_max for v in ens.values()))
    f["uni_n_clam_models_below_abmil"] = int(sum(v["cancer_only"]["qwk"] < r101["ABMIL"]["R2"]["cancer_only"]["qwk"] for v in ens.values()))
    f["uni_n_clam_models_below_spatialadd"] = int(sum(v["cancer_only"]["qwk"] < r101["SpatialAdd"]["R2"]["cancer_only"]["qwk"] for v in ens.values()))
    f["uni_n_clam_models"] = len(ens)
    f["uni_cancer_R2_range"] = [min(v["cancer_only"]["qwk"] for v in ens.values()), max(v["cancer_only"]["qwk"] for v in ens.values())]
    f["uni_full_R2_range"] = [min(v["full"]["qwk"] for v in ens.values()), max(v["full"]["qwk"] for v in ens.values())]
    f["uni_n_full_above_cancer"] = int(sum(v["full"]["qwk"] > v["cancer_only"]["qwk"] for v in ens.values()))
    f["uni_full_above_cancer_by_model"] = {f"{s}|{e}": v["full"]["qwk"] > v["cancer_only"]["qwk"] for (s, e), v in ens.items()}
    f["uni_benign_isup0_R2_range"] = [min(v["benign_isup0"] for v in ens.values()), max(v["benign_isup0"] for v in ens.values())]
    f["uni_signed_error_R2_range"] = [min(v["signed_error"]["mean"] for v in ens.values()), max(v["signed_error"]["mean"] for v in ens.values())]
    f["uni_pred_isup5_R2_range"] = [min(v["signed_error"]["pred_isup5_frac"] for v in ens.values()), max(v["signed_error"]["pred_isup5_frac"] for v in ens.values())]
    f["uni_reference_signed_error"] = dict(RetNet=r101["RetNet"]["signed_error"]["mean"], ABMIL=r101["ABMIL"]["signed_error"]["mean"],
                                           RetNet_pred_isup5=r101["RetNet"]["signed_error"]["pred_isup5_frac"])
    vm = C["vs_main_uni_r1_01"]
    for agg in ("ABMIL", "SpatialAdd", "RetNet"):
        ks = [k for k in vm if k.endswith(f"-{agg}")]
        f[f"uni_vs_{agg}_cancer_ci_excludes0_positive"] = int(sum(vm[k]["cancer_only"]["slide_ci"][0] > 0 for k in ks))
        f[f"uni_vs_{agg}_cancer_ci_excludes0_negative"] = int(sum(vm[k]["cancer_only"]["slide_ci"][1] < 0 for k in ks))
        f[f"uni_vs_{agg}_n"] = len(ks)
        f[f"uni_vs_{agg}_cancer_delta_range"] = [min(vm[k]["cancer_only"]["delta"] for k in ks), max(vm[k]["cancer_only"]["delta"] for k in ks)]
    # --- TCGA UNI2-h (nested seed 42)
    for e in EXPS:
        v = M[f"UNI2-h|42|{e}|reproduced"]["R2"]["ensemble"]
        nested42 = {a: r105["configs"][f"nested|42|{a}|reproduced_clam_pipeline"]["R2"]["cancer_only"]["qwk"] for a in AGG}
        prim = {a: (r105["configs"][f"nested|42|{a}|reproduced_clam_pipeline"] if a == "ABMIL" else r105["configs"][f"v20_submitted|42|{a}|reproduced_clam_pipeline"])["R2"]["cancer_only"]["qwk"] for a in AGG}
        three = {a: r105["h4"]["uni2h_cells_seed_mean"][a] for a in AGG}
        f[f"uni2h_{e}"] = dict(cancer=v["cancer_only"]["qwk"], full=v["full"]["qwk"], matched20=v["matched20"]["mean"],
                               benign_isup0=v["benign_isup0"], full_below_cancer=v["full"]["qwk"] < v["cancer_only"]["qwk"],
                               n_nested42_configs_below=int(sum(v["cancer_only"]["qwk"] > x for x in nested42.values())),
                               n_primary_configs_below=int(sum(v["cancer_only"]["qwk"] > x for x in prim.values())),
                               n_threeseed_configs_below=int(sum(v["cancer_only"]["qwk"] > x for x in three.values())),
                               max_nested42=max(nested42.values()), max_primary=max(prim.values()), max_threeseed=max(three.values()),
                               signed_error=v["signed_error"]["mean"], pred_isup5=v["signed_error"]["pred_isup5_frac"])
    vu = C["vs_main_uni2h_nested42"]
    for agg in ("ABMIL", "RetNet"):
        f[f"uni2h_vs_{agg}"] = {e: vu[f"{e}-{agg}|reproduced"]["cancer_only"] for e in EXPS}
    # --- pipeline sensitivity
    pdl = C["pipeline_delta_uni2h"]
    f["pipeline_delta_R2"] = {e: dict(delta=pdl[e]["R2"]["delta"], ci=pdl[e]["R2"]["paired_slide_ci"],
                                      ci_excludes0=bool(pdl[e]["R2"]["paired_slide_ci"][0] > 0 or pdl[e]["R2"]["paired_slide_ci"][1] < 0),
                                      fold_models_positive=pdl[e]["R2"]["fold_models_positive"], agreement=pdl[e]["R2"]["agreement"]) for e in EXPS}
    f["pipeline_delta_n_positive"] = int(sum(pdl[e]["R2"]["delta"] > 0 for e in EXPS))
    # --- Karolinska-only vs full cohort
    ko = C["karolinska_only_minus_full"]
    f["ko_minus_full_R2_cancer"] = {e: dict(delta=ko[e]["delta_R2_ensemble"]["cancer_only"]["delta"],
                                            ci=ko[e]["delta_R2_ensemble"]["cancer_only"]["slide_ci"],
                                            ci_excludes0=bool(ko[e]["delta_R2_ensemble"]["cancer_only"]["slide_ci"][1] < 0
                                                              or ko[e]["delta_R2_ensemble"]["cancer_only"]["slide_ci"][0] > 0),
                                            fold_mean_ko_minus_full=ko[e]["fold_model_cancer"]["ko_minus_full"]) for e in EXPS}
    f["ko_minus_full_n_negative"] = int(sum(ko[e]["delta_R2_ensemble"]["cancer_only"]["delta"] < 0 for e in EXPS))
    # --- Hao context
    f["vs_hao"] = {e: dict(ours_seed42=C["vs_hao_context"][e]["ours_fold_matched20_R2_seed42"]["mean"],
                           ours_seed42_sd=C["vs_hao_context"][e]["ours_fold_matched20_R2_seed42"]["sd1"],
                           minus_hao_seed42=C["vs_hao_context"][e]["ours_minus_hao_seed42"],
                           minus_hao_per_seed=C["vs_hao_context"][e]["ours_minus_hao_per_seed"],
                           hao=HAO[e][0]) for e in EXPS}
    # --- exploratory ranking
    rk = res["rank_exploratory"]
    f["tau16_primary"] = dict(tau=rk["tau16_primary"]["tau"], p_perm_two_sided=rk["tau16_primary"]["permutation"]["two_sided"])
    f["tau16_sensitivity"] = dict(tau=rk["tau16_sensitivity"]["tau"], p_perm_two_sided=rk["tau16_sensitivity"]["permutation"]["two_sided"])
    res["facts"] = f
    res["stage_done"]["facts"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# stage 8: the fills file (every number formatted from this JSON; every qualifier asserted; every quoted span unique)
# ----------------------------------------------------------------------------------------------------------------------
def q4(x):
    return f"{x:.4f}"


def q3(x):
    return f"{x:.3f}"


def q2(x):
    return f"{x:.2f}"


def sg(x, d):
    """signed number, ASCII minus (for LaTeX math mode)."""
    return ("+" if x >= 0 else "-") + f"{abs(x):.{d}f}"


def sgu(x, d):
    """signed number, Unicode minus (for the markdown response letter)."""
    return ("+" if x >= 0 else "\u2212") + f"{abs(x):.{d}f}"


def pc1(x):
    return f"{100 * x:.1f}"


def cnt(d, g):
    """count for grade g from a dict whose keys are ints (in-process) or strings (loaded from JSON)."""
    return d[g] if g in d else d[str(g)]


def tex_ci(c):
    return f"{{\\scriptsize $[{c[0]:.3f},\\,{c[1]:.3f}]$}}"


def tex_row(name, e, with_benign=True):
    if with_benign:
        r1 = (f"             & {name:<17s} & {q4(e['cancer_only']['qwk'])} & ${q4(e['matched20']['mean'])} \\pm {q4(e['matched20']['sd1'])}$ & "
              f"{q4(e['full']['qwk'])} \\\\")
        r2_ = (f"             & {'':<17s} & {tex_ci(e['cancer_only']['slide_ci'])} & {tex_ci(e['matched20']['slide_ci'])} & "
               f"{tex_ci(e['full']['slide_ci'])} \\\\")
    else:
        r1 = f"             & {name:<17s} & {q4(e['cancer_only']['qwk'])} & n/a & n/a \\\\"
        r2_ = f"             & {'':<17s} & {tex_ci(e['cancer_only']['slide_ci'])} & & \\\\"
    return r1 + "\n" + r2_


def stage_fills(res, G):
    P, M, C, F, RK = res["panda"], res["tcga_models"], res["comparisons"], res["facts"], res["rank_exploratory"]
    SA = res["tcga_seed_average_uni"]
    r101 = rj(ANALYSIS / "r1_01_results.json")["configs"]
    r105 = rj(ANALYSIS / "r1_05_results.json")
    files = {"intro": MAN / "sections" / "1_introduction.tex", "methods": MAN / "sections" / "2_methods.tex",
             "results": MAN / "sections" / "3_results.tex", "disc": MAN / "sections" / "4_discussion.tex",
             "abstract": MAN / "sections" / "0_abstract.tex", "letter": MAN / "response_letter.md",
             "supp": MAN / "supplementary_revised.md", "multiseed": MAN / "tables" / "tab_multiseed.tex"}
    txt = {k: p.read_text(encoding="utf-8") for k, p in files.items()}

    def uniq(fk, s):
        n = txt[fk].count(s)
        G.flag(f"fills: quoted span unique in {files[fk].name}: {s[:70]}", n == 1, n)
        assert n == 1, (fk, n, s)
        i = txt[fk].index(s)
        return s, txt[fk].count("\n", 0, i) + 1

    def line_with(fk, *parts):
        hits = [ln for ln in txt[fk].splitlines() if all(p in ln for p in parts)]
        assert len(hits) == 1, (fk, parts, len(hits))
        return hits[0]

    # ------------------------------------------------------------------ numbers + asserted qualifiers
    run0 = P["runs"]["UNI|42|CLAM_SB"]
    cs = run0["clam_settings"]
    assert cs == {"gate": True, "size_arg": "small", "dropout": 0.25, "k_sample": 8, "inst_loss": "ce", "subtyping": True,
                  "bag_weight": 0.7, "attention_temperature": 1.0}, cs
    assert all(v["clam_settings"] == cs and v["n_slides"] == 9128 for v in P["runs"].values())
    recipe_ok = all(r["status"] == "PASS" for r in res["gates_by_stage"].get("facts", []) if r["name"].startswith("recipe"))
    n_recipe = sum(r["name"].startswith("recipe") for r in res["gates_by_stage"].get("facts", []))
    assert recipe_ok and n_recipe == 8 * 16, n_recipe
    slide_gates = [r for r in res["gates_by_stage"]["panda"] if "slide set + labels = main nested" in r["name"]]
    assert len(slide_gates) == 80 and all(r["status"] == "PASS" for r in slide_gates)
    params = {k: v["params"] for k, v in P["runs"].items()}
    cMB, cSB = P["cells"]["UNI|CLAM_MB"], P["cells"]["UNI|CLAM_SB"]
    rk = P["ranks"]["UNI"]
    assert rk["order"][:2] == ["RetNet", "CLAM-MB"] and len(rk["order"]) == 8, rk["order"]
    assert rk["rank"]["CLAM-SB"] == 5
    pab = P["pairs_exploratory"]["UNI|CLAM_MB-ABMIL"]; prn = P["pairs_exploratory"]["UNI|CLAM_MB-RetNet"]
    assert pab["replicates_positive"] == pab["n_replicates"] == 15 and pab["folds_better"] == 5 and pab["p_nb"] < 0.05
    assert prn["p_nb"] > 0.05
    hMB, hSB = P["runs"]["UNI2-h|42|CLAM_MB"], P["runs"]["UNI2-h|42|CLAM_SB"]
    rk2 = P["ranks"]["UNI2-h_seed42_only"]
    e42 = {e: M[f"UNI|42|{e}|uni_v1"]["R2"]["ensemble"] for e in EXPS}
    rng_c = F["uni_cancer_R2_range"]
    topk_vals = sorted(r101[a]["R2"]["cancer_only"]["qwk"] for a in TOPK)
    ab = r101["ABMIL"]["R2"]["cancer_only"]["qwk"]; rn = r101["RetNet"]["R2"]["cancer_only"]["qwk"]
    assert F["uni_n_clam_models"] == 6 and F["uni_n_clam_models_above_all_topk"] == 6
    assert F["uni_vs_RetNet_n"] == 6 and F["uni_vs_RetNet_cancer_ci_excludes0_positive"] == 6
    assert F["uni_n_clam_models_below_abmil"] == 6
    assert F["uni_vs_ABMIL_cancer_ci_excludes0_negative"] == 2 and F["uni_vs_ABMIL_cancer_ci_excludes0_positive"] == 0
    se_rng = F["uni_signed_error_R2_range"]; i5 = F["uni_pred_isup5_R2_range"]
    se_ref = F["uni_reference_signed_error"]
    assert se_rng[1] < se_ref["RetNet"] and se_rng[0] > 0
    true5 = M["UNI|42|CLAM_SB|uni_v1"]["R2"]["ensemble"]["signed_error"]["true_isup5_frac"]
    assert i5[0] > true5
    mb_ab = {s: C["vs_main_uni_r1_01"][f"{s}|CLAM_MB-ABMIL"]["cancer_only"]["delta"] for s in ENC_SEEDS["UNI"]}
    mb_ens = [M[f"UNI|{s}|CLAM_MB|uni_v1"]["R2"]["ensemble"]["cancer_only"]["qwk"] for s in ENC_SEEDS["UNI"]]
    sb_ens = [M[f"UNI|{s}|CLAM_SB|uni_v1"]["R2"]["ensemble"]["cancer_only"]["qwk"] for s in ENC_SEEDS["UNI"]]
    assert all(v < 0 for v in mb_ab.values())
    # UNI2-h
    uMB = M["UNI2-h|42|CLAM_MB|reproduced"]["R2"]["ensemble"]; uSB = M["UNI2-h|42|CLAM_SB|reproduced"]["R2"]["ensemble"]
    tMB = M["UNI2-h|42|CLAM_MB|trident"]["R2"]["ensemble"]; tSB = M["UNI2-h|42|CLAM_SB|trident"]["R2"]["ensemble"]
    assert uMB["cancer_only"]["qwk"] > F["uni2h_max_r1_05_cancer_R2"]["value"] and uMB["cancer_only"]["qwk"] > uSB["cancer_only"]["qwk"]
    assert F["uni2h_CLAM_MB"]["n_nested42_configs_below"] == F["uni2h_CLAM_MB"]["n_primary_configs_below"] == F["uni2h_CLAM_MB"]["n_threeseed_configs_below"] == 6
    vab = C["vs_main_uni2h_nested42"]["CLAM_MB-ABMIL|reproduced"]["cancer_only"]
    assert vab["slide_ci"][0] > 0
    assert uMB["benign_isup0"] == 0 and uSB["benign_isup0"] == 1
    ge4_MB = F["benign_R2_ge4"]["UNI2-h|42|CLAM_MB|reproduced"]
    assert ge4_MB == 77, ge4_MB
    ge4_main = {k: v for k, v in F["benign_R2_ge4"].items() if k.startswith("UNI2-h|") and "CLAM" not in k}
    full6 = {a: (r105["configs"][f"nested|42|{a}|reproduced_clam_pipeline"] if a == "ABMIL"
                 else r105["configs"][f"v20_submitted|42|{a}|reproduced_clam_pipeline"])["R2"]["full"]["qwk"] for a in AGG}
    assert min(full6.values()) < uMB["full"]["qwk"] < max(full6.values()) and min(full6.values()) < uSB["full"]["qwk"] < max(full6.values())
    low = [k for k, v in ge4_main.items() if v < 10]
    assert low == ["UNI2-h|ABMIL|nested_seed42"], low          # only ABMIL keeps the benign slides below ISUP 4
    assert len(ge4_main) == 11
    pdl = F["pipeline_delta_R2"]
    assert F["pipeline_delta_n_positive"] == 2 and pdl["CLAM_MB"]["ci_excludes0"] and not pdl["CLAM_SB"]["ci_excludes0"]
    assert [k.split("|")[2] for k in F["pipeline_delta_main_positive"]["primary"]] == ["ABMIL"]
    assert [k.split("|")[2] for k in F["pipeline_delta_main_positive"]["nested42"]] == ["ABMIL"]
    hao = F["vs_hao"]
    # anomaly item 6: our seed-42 CLAM-MB is below CLAM-SB (fold-model matched-20 and ensemble cancer-only), unlike Hao et al.
    assert hao["CLAM_MB"]["ours_seed42"] < hao["CLAM_SB"]["ours_seed42"] and HAO["CLAM_MB"][0] > HAO["CLAM_SB"][0]
    assert M["UNI|42|CLAM_MB|uni_v1"]["R2"]["ensemble"]["cancer_only"]["qwk"] < M["UNI|42|CLAM_SB|uni_v1"]["R2"]["ensemble"]["cancer_only"]["qwk"]
    ko = F["ko_minus_full_R2_cancer"]
    assert F["ko_minus_full_n_negative"] == 2 and ko["CLAM_MB"]["ci_excludes0"] and not ko["CLAM_SB"]["ci_excludes0"]
    ko5 = F["ko_minus_full_five"]
    assert all(v["delta"] < 0 for v in ko5.values()) and len(ko5) == 5
    n_ko5_ci = sum(v["slide_ci"][1] < 0 for v in ko5.values())
    assert n_ko5_ci == 4
    ko5_mag = [min(-v["delta"] for v in ko5.values()), max(-v["delta"] for v in ko5.values())]
    fm42 = {e: M[f"UNI|42|{e}|uni_v1"]["R2"]["fold_models"] for e in EXPS}
    abmil_fm = r101["ABMIL"]["fold_models"]["cancer_R2"]["mean"]; retnet_fm = r101["RetNet"]["fold_models"]["cancer_R2"]["mean"]
    assert all(F["fold_mean_below_ensemble_cancer_R2"].values()) and len(F["fold_mean_below_ensemble_cancer_R2"]) == 10
    health = F["panda_health"]
    assert health["nonfinite_loss_total"] == 0 and health["fp32_sel_total"] == 0 and health["diverged"] == 0 and health["n_fold_runs"] == 40
    tau16, tau16s = F["tau16_primary"], F["tau16_sensitivity"]
    assert tau16["tau"] < 0 and tau16["p_perm_two_sided"] > 0.05 and tau16s["p_perm_two_sided"] > 0.05
    full_up = F["uni_full_above_cancer_by_model"]
    assert F["uni_n_full_above_cancer"] == 4 and not full_up["44|CLAM_SB"] and not full_up["44|CLAM_MB"]
    assert P["ranks"]["UNI2-h"]["rank"]["CLAM-MB"] == 1 and rk2["rank"]["CLAM-MB"] == 2 and rk2["order"][0] == "RetNet"
    n_gates = {s: (len(v), sum(r["status"] == "FAIL" for r in v)) for s, v in res["gates_by_stage"].items() if s != "fills"}
    assert all(nf == 0 for _, nf in n_gates.values())
    ngt = sum(n for n, _ in n_gates.values())
    # table / section numbers of the last compiled PDF (paper_revised.aux)
    import re
    aux = (MAN / "paper_revised.aux").read_text(encoding="utf-8")

    def lab(name):
        m = re.search(r"\\newlabel\{" + re.escape(name) + r"\}\{\{([^}]*)\}", aux)
        assert m, name
        return m.group(1)
    T_EXT, T_KR, T_MS, S_EXT = lab("tab:external-all"), lab("tab:karolinska-radboud"), lab("tab:multiseed"), lab("sec:external")
    T_COMP, S_ERR, S_DT = lab("tab:components"), lab("sec:error-structure"), lab("sec:disc-transfer")
    main_dropout = {v["main_hp"]["dropout"] for v in F["recipe"].values()}
    clam_dropout = {v["hp"]["dropout"] for v in F["recipe"].values()}
    assert len(main_dropout) == 1 and clam_dropout == {0.25}, (main_dropout, clam_dropout)
    main_dropout = main_dropout.pop()
    MS = rj(ANALYSIS / "multiseed_tables_final_2026-11-02.json")
    h1_mean = MS["pairs"]["UNI|ABMIL|RetNet"]["mean"]
    sd_sb = {s: M[f"UNI|{s}|CLAM_SB|uni_v1"]["R2"]["fold_models"]["cancer"]["sd1"] for s in ENC_SEEDS["UNI"]}
    r1_isup0 = [M[f"UNI|{s}|{e}|uni_v1"]["R1"]["ensemble"]["benign_isup0"] for s in ENC_SEEDS["UNI"] for e in EXPS]
    ge4_uni_ctx = {a: F["benign_R2_ge4"][f"UNI|{a}|r1_01_seed42"] for a in ("ABMIL", "RetNet")}

    # ------------------------------------------------------------------ spans
    s_meth, l_meth = uniq("methods", r"CLAM-SB and CLAM-MB \cite{Lu2021CLAM} are trained with the official CLAM implementation, including its instance-level clustering loss, on the same UNI~v1 features, folds and nested protocol, and evaluated on TCGA-PRAD as above \pending{R1\_03b}.")
    s_res1, l_res1 = uniq("results", r"is the question addressed by the reproduced CLAM baselines \pending{R1\_03b} and the Karolinska-only replication below.")
    s_kopar, l_kopar = uniq("results", r"\paragraph{Karolinska-only replication.} \label{sec:karolinska-only}")
    t_sb = line_with("results", r"CLAM-SB$^{b}$", r"\pending{R1\_03b}"); t_mb = line_with("results", r"CLAM-MB$^{b}$", r"\pending{R1\_03b}")
    s_tab, l_tab = uniq("results", t_sb + "\n" + t_mb)
    s_anc_c, l_anc_c = uniq("results", r"             &                   & {\scriptsize $[0.438,\,0.555]$} & {\scriptsize $[0.353,\,0.460]$} & {\scriptsize $[0.163,\,0.259]$} \\")
    s_anc_d, l_anc_d = uniq("results", r"             &                   & {\scriptsize $[0.517,\,0.627]$} & & \\")
    s_fnb, l_fnb = uniq("results", r"$^{b}$~Reproduced with the official CLAM code under our protocol.")
    s_ko_anchor, l_ko_anchor = uniq("results", r"the mean signed error of the RetNet ensemble on cancer slides rises from $+0.84$ to $+1.16$ grades.")
    s_best, l_best = uniq("results", r"On both encoders ABMIL transfers best and RetNet worst.")
    s_int, l_int = uniq("intro", r"over the twelve configurations; CLAM rows \pending{R1\_03b}).")
    s_int_ko, l_int_ko = uniq("intro", r"and Karolinska-only training lowers the TCGA-PRAD QWK of every aggregator we trained on both cohorts)")
    s_d1, l_d1 = uniq("disc", r"the two block configurations, best on PANDA, transfer worst on both encoders, and ABMIL transfers best. CLAM-SB and CLAM-MB reproduced in our pipeline are reported alongside (\pending{R1\_03b}). One plausible expectation, which these results test, is that attention pooling over all patches (ABMIL and CLAM) over-grades less than top-$K$ selection when bags are much larger than in training.")
    s_d2, l_d2 = uniq("disc", r"CLAM-SB and CLAM-MB reproduced within our pipeline (\pending{R1\_03b}),")
    s_d2b, l_d2b = uniq("disc", r"so this part of the gap is attributable to the aggregator rather than to the training cohort.")
    s_l1, l_l1 = uniq("letter", "CLAM-SB and CLAM-MB are reproduced in our pipeline [PENDING: R1_03b];")
    s_l2, l_l2 = uniq("letter", "Reproduced CLAM-SB and CLAM-MB baselines are included in the same comparison [PENDING: R1_03b].")
    s_l3, l_l3 = uniq("letter", "with nested model selection [PENDING: R1_03b].")
    s_sp, l_sp = uniq("supp", r"(ABMIL; CLAM-SB and CLAM-MB [PENDING: R1\_03b])")
    s_ms1, _ = uniq("multiseed", line_with("multiseed", "SpatialMultRetNet & 0.9461"))
    s_ms2, _ = uniq("multiseed", line_with("multiseed", "SpatialMultRetNet & 0.9438"))
    s_mscap, _ = uniq("multiseed", "The best mean per encoder is in bold.}")
    s_abs, l_abs = uniq("abstract", r"ABMIL on UNI~v1 transferred best (QWK 0.719)")
    s_s1c_anchor, l_s1c = uniq("supp", "| 44 | UNI2-h | SpatialMultRetNet | 0.9239 |")

    # ------------------------------------------------------------------ text pieces
    sb42, mb42 = e42["CLAM_SB"], e42["CLAM_MB"]
    meth_new = (r"CLAM-SB and CLAM-MB \cite{Lu2021CLAM} are trained with the official CLAM implementation, including its instance-level "
                r"clustering loss, with its default settings (gated attention, the small model size, dropout 0.25, the eight highest- and "
                r"eight lowest-attended patches as instance samples, cross-entropy instance loss, the multi-class subtyping setting, "
                r"bag-loss weight 0.7 and no attention temperature). They use the same 9,128 slides, outer folds, nested model selection and optimisation recipe as the "
                r"other aggregators (Section~\ref{sec:training}), with UNI~v1 features for seeds 42, 43 and 44 and UNI2-h features for "
                r"seed~42; in every fold their held-out slides are those of the main runs. They are evaluated on TCGA-PRAD as above, with "
                r"UNI2-h on both feature sources.")
    para = (
        r"\paragraph{Reproduced CLAM baselines.} \label{sec:clam-baselines}" "\n"
        f"On PANDA, CLAM-MB trained under our protocol reaches QWK {q4(cMB['mean'])} on UNI~v1 (mean over seeds 42, 43 and 44; SD over "
        f"seeds {q4(cMB['sd_seeds'])}), the second-highest value of the eight UNI~v1 models (the six configurations and the two CLAM "
        f"baselines) after RetNet ({q4(rk['values']['RetNet'])}), and {q4(pab['mean'])} above ABMIL (positive in all 15 seed--fold "
        f"replicates; exploratory Nadeau--Bengio corrected $p = {q4(pab['p_nb'])}$); CLAM-SB reaches {q4(cSB['mean'])} (SD "
        f"{q4(cSB['sd_seeds'])}). With UNI2-h (seed~42 only), CLAM-MB reaches {q4(hMB['mean'])} and CLAM-SB {q4(hSB['mean'])}. On TCGA-PRAD, the "
        f"cancer-only QWK of the seed-42 five-fold ensembles is {q4(sb42['cancer_only']['qwk'])} for CLAM-SB and "
        f"{q4(mb42['cancer_only']['qwk'])} for CLAM-MB on UNI~v1 (Table~\\ref{{tab:external-all}}); over the six seed-specific ensembles it "
        f"ranges from {q4(rng_c[0])} to {q4(rng_c[1])} (means over the three seeds {q4(SA['CLAM_SB']['R2']['cancer']['ensemble_mean_over_seeds'])} "
        f"and {q4(SA['CLAM_MB']['R2']['cancer']['ensemble_mean_over_seeds'])}). Each of the six is above every top-$K$ configuration "
        f"({q4(topk_vals[0])} to {q4(topk_vals[-1])}; differences to RetNet ${sg(F['uni_vs_RetNet_cancer_delta_range'][0], 3)}$ to "
        f"${sg(F['uni_vs_RetNet_cancer_delta_range'][1], 3)}$, each with a paired slide-bootstrap 95\\% CI that excludes zero) "
        f"and below ABMIL ({q4(ab)}; differences ${sg(F['uni_vs_ABMIL_cancer_delta_range'][1], 4)}$ to ${sg(F['uni_vs_ABMIL_cancer_delta_range'][0], 4)}$, "
        f"with CIs that exclude zero for two of the six). These CLAM checkpoints come from nested model selection, whereas the other "
        f"UNI~v1 rows of this block of Table~\\ref{{tab:external-all}} come from the seed-42 checkpoints of the submitted protocol. On UNI~v1, "
        f"the six CLAM ensembles over-grade the cancer slides by ${sg(se_rng[0], 2)}$ to ${sg(se_rng[1], 2)}$ grades on average, against ${sg(se_ref['RetNet'], 2)}$ for "
        f"RetNet and ${sg(se_ref['ABMIL'], 2)}$ for ABMIL, and predict ISUP~5 for {pc1(i5[0])}\\% to {pc1(i5[1])}\\% of them (true share "
        f"{pc1(true5)}\\%). With UNI2-h and the primary feature source, CLAM-MB reaches the highest cancer-only QWK of all UNI2-h models, "
        f"{q4(uMB['cancer_only']['qwk'])} (95\\% CI {q3(uMB['cancer_only']['slide_ci'][0])} to {q3(uMB['cancer_only']['slide_ci'][1])}; ABMIL "
        f"with the same seed and nested protocol {q4(vab['b'])}, paired difference ${sg(vab['delta'], 4)}$, CI ${sg(vab['slide_ci'][0], 3)}$ to "
        f"${sg(vab['slide_ci'][1], 3)}$), and CLAM-SB reaches {q4(uSB['cancer_only']['qwk'])}. Like the other UNI2-h configurations, however, "
        f"the two CLAM models decode almost none of the 118 benign slides as ISUP~0 ({uMB['benign_isup0']} for CLAM-MB and "
        f"{uSB['benign_isup0']} for CLAM-SB), and CLAM-MB decodes {ge4_MB} of them as ISUP~4 or~5, so its full-cohort QWK falls to "
        f"{q4(uMB['full']['qwk'])} (CLAM-SB {q4(uSB['full']['qwk'])}). For both CLAM models the reproduced feature pipeline gives a higher "
        f"cancer-only QWK than the provider archive (${sg(pdl['CLAM_SB']['delta'], 4)}$ for CLAM-SB, 95\\% CI ${sg(pdl['CLAM_SB']['ci'][0], 3)}$ "
        f"to ${sg(pdl['CLAM_SB']['ci'][1], 3)}$; ${sg(pdl['CLAM_MB']['delta'], 4)}$ for CLAM-MB, ${sg(pdl['CLAM_MB']['ci'][0], 3)}$ to "
        f"${sg(pdl['CLAM_MB']['ci'][1], 3)}$), as for ABMIL and unlike the five other configurations. In the reporting unit of Hao et al.\\ "
        f"(mean $\\pm$ SD over five fold models, 20-benign composition, rule R2), our seed-42 CLAM-SB and CLAM-MB reach "
        f"${q4(hao['CLAM_SB']['ours_seed42'])} \\pm {q4(hao['CLAM_SB']['ours_seed42_sd'])}$ and ${q4(hao['CLAM_MB']['ours_seed42'])} \\pm "
        f"{q4(hao['CLAM_MB']['ours_seed42_sd'])}$; they report $0.689 \\pm 0.022$ and $0.727 \\pm 0.020$ for models trained on Karolinska "
        f"slides only and tested on a different TCGA-PRAD slide set (Table~\\ref{{tab:protocol-diff}}).")
    para_interp = (r"CLAM-MB thus ranks near the top both on PANDA and on TCGA-PRAD: a high in-distribution rank does not by itself "
                   r"predict poor transfer, and the configurations that transfer worst are the top-$K$ designs.")
    para_tau = (f"Adding the four CLAM cells to the twelve configurations of hypothesis H4 (an exploratory extension, not pre-specified) "
                f"gives Kendall $\\tau = {sg(tau16['tau'], 2)}$ (two-sided permutation $p = {q2(tau16['p_perm_two_sided'])}$; "
                f"${sg(tau16s['tau'], 2)}$, $p = {q2(tau16s['p_perm_two_sided'])}$, with the three-seed UNI2-h values).")
    ko_add = (f" With nested seed-42 checkpoints for both training cohorts, the cancer-only ensemble QWK of CLAM-SB falls from "
              f"{q4(C['karolinska_only_minus_full']['CLAM_SB']['delta_R2_ensemble']['cancer_only']['b'])} to "
              f"{q4(C['karolinska_only_minus_full']['CLAM_SB']['delta_R2_ensemble']['cancer_only']['a'])} "
              f"(${sg(ko['CLAM_SB']['delta'], 3)}$, 95\\% CI ${sg(ko['CLAM_SB']['ci'][0], 3)}$ to ${sg(ko['CLAM_SB']['ci'][1], 3)}$) and that of "
              f"CLAM-MB from {q4(C['karolinska_only_minus_full']['CLAM_MB']['delta_R2_ensemble']['cancer_only']['b'])} to "
              f"{q4(C['karolinska_only_minus_full']['CLAM_MB']['delta_R2_ensemble']['cancer_only']['a'])} "
              f"(${sg(ko['CLAM_MB']['delta'], 3)}$, ${sg(ko['CLAM_MB']['ci'][0], 3)}$ to ${sg(ko['CLAM_MB']['ci'][1], 3)}$).")
    rows_uni = tex_row("CLAM-SB$^{b}$", sb42) + "\n" + tex_row("CLAM-MB$^{b}$", mb42)
    rows_c = tex_row("CLAM-SB$^{b}$", uSB) + "\n" + tex_row("CLAM-MB$^{b}$", uMB)
    rows_d = tex_row("CLAM-SB$^{b}$", tSB, False) + "\n" + tex_row("CLAM-MB$^{b}$", tMB, False)
    src_comment = (r"% SOURCE (CLAM rows): revision_R1/analysis/r1_03b_clam_baselines.py -> r1_03b_results.json "
                   r"tcga_models[<enc>|42|CLAM_<x>|<source>].R2.ensemble (R1_03b, nested seed 42; slide-bootstrap B = 2000, rng(42) as R1_01).")
    fnb_new = (r"$^{b}$~Reproduced with the official CLAM code under our protocol, with nested model selection (seed~42); the other "
               r"UNI~v1 rows of this block and its UNI2-h rows other than ABMIL use checkpoints whose epoch was selected on the evaluation fold. Over "
               f"seeds 42, 43 and 44, the cancer-only values of the UNI~v1 ensembles are {', '.join(q4(x) for x in sb_ens[:2])} and "
               f"{q4(sb_ens[2])} for CLAM-SB and {', '.join(q4(x) for x in mb_ens[:2])} and {q4(mb_ens[2])} for CLAM-MB.")
    int_new = (f"over the twelve configurations). CLAM-SB and CLAM-MB reproduced in our pipeline reach cancer-only QWK {q2(rng_c[0])} to "
               f"{q2(rng_c[1])} on UNI~v1 over three seeds, against {q2(ab)} for ABMIL and {q2(topk_vals[0])} to {q2(topk_vals[-1])} for the "
               f"four top-$K$ configurations, although on PANDA CLAM-MB ranks second among the six UNI~v1 configurations and the two "
               f"CLAM baselines.")
    int_ko_new = (f"and Karolinska-only training lowers the TCGA-PRAD QWK of every aggregator we trained on both cohorts, by {q2(ko5_mag[0])} "
                  f"to {q2(ko5_mag[1])}, with a paired CI that includes zero only for CLAM-SB)")
    mbab_mag = sorted(-v for v in mb_ab.values())
    d1_new = (r"the two block configurations, best on PANDA, transfer worst on both encoders, and ABMIL transfers best of the twelve "
              r"configurations. CLAM-SB and CLAM-MB reproduced in our pipeline are reported alongside (Section~\ref{sec:clam-baselines}). "
              f"On UNI~v1, CLAM-MB ranks second on PANDA among the six configurations and the two CLAM baselines, yet its cancer-only "
              f"TCGA-PRAD QWK ({q4(min(mb_ens))} to {q4(max(mb_ens))} over three seeds) is {q3(mbab_mag[0])} to {q3(mbab_mag[-1])} below that of "
              f"ABMIL ({q4(ab)}) and above those of all four top-$K$ configurations ({q4(topk_vals[0])} to {q4(topk_vals[-1])}); with UNI2-h its "
              f"cancer-only QWK is the highest of all models evaluated ({q4(uMB['cancer_only']['qwk'])}). One plausible expectation, which these results test, is that attention pooling over all "
              f"patches (ABMIL and CLAM) over-grades less than top-$K$ selection when bags are much larger than in training: on UNI~v1 the "
              f"mean signed error of the cancer slides is ${sg(se_rng[0], 2)}$ to ${sg(se_rng[1], 2)}$ grades for the six CLAM ensembles and "
              f"${sg(se_ref['ABMIL'], 2)}$ for ABMIL, against ${sg(se_ref['RetNet'], 2)}$ for RetNet.")
    d1_interp = (r"These results are consistent with that expectation and indicate that the inverted ranking reflects the top-$K$ "
                 r"designs rather than a general trade-off between in-distribution accuracy and transfer.")
    d2_new = r"CLAM-SB and CLAM-MB reproduced within our pipeline (Section~\ref{sec:clam-baselines}),"
    d2b_new = (r"so this part of the gap is attributable to the aggregator rather than to the training cohort. The reproduced CLAM "
               f"baselines point the same way: trained on all 9,128 slides, their seed-42 fold models reach cancer-only QWK "
               f"${q4(fm42['CLAM_SB']['cancer']['mean'])} \\pm {q4(fm42['CLAM_SB']['cancer']['sd1'])}$ (CLAM-SB) and "
               f"${q4(fm42['CLAM_MB']['cancer']['mean'])} \\pm {q4(fm42['CLAM_MB']['cancer']['sd1'])}$ (CLAM-MB), against {q4(abmil_fm)} for "
               f"ABMIL and {q4(retnet_fm)} for RetNet.")
    best_new = r"On both encoders ABMIL transfers best of the six configurations and RetNet worst."
    lt = "\u2013"
    l1_new = (f"CLAM-SB and CLAM-MB are reproduced in our pipeline with the official CLAM code and the same features, folds and nested "
              f"model selection (three seeds on UNI v1, one on UNI2-h; Section {S_EXT} and Table {T_EXT}: on UNI v1 their cancer-only QWK on "
              f"TCGA-PRAD is {q2(rng_c[0])}{lt}{q2(rng_c[1])}, against {q2(ab)} for ABMIL and {q2(topk_vals[0])}{lt}{q2(topk_vals[-1])} for the "
              f"four top-K configurations);")
    l2_new = (f"Reproduced CLAM-SB and CLAM-MB baselines are included in the same comparison (Section {S_EXT} and Table {T_EXT}). On PANDA, "
              f"CLAM-MB ranks second among the six UNI v1 configurations and the two CLAM baselines (QWK {q3(cMB['mean'])} over three seeds, against {q3(rk['values']['RetNet'])} "
              f"for RetNet and {q3(rk['values']['ABMIL'])} for ABMIL), yet on TCGA-PRAD its cancer-only QWK is {q3(min(mb_ens))}{lt}"
              f"{q3(max(mb_ens))} over the three seeds, against {q3(ab)} for ABMIL and {q3(rn)} for RetNet; with UNI2-h, CLAM-MB has the "
              f"highest cancer-only QWK of all models ({q3(uMB['cancer_only']['qwk'])}). The six UNI v1 CLAM ensembles over-grade the cancer slides "
              f"by {sgu(se_rng[0], 2)} to {sgu(se_rng[1], 2)} grades on average, against {sgu(se_ref['RetNet'], 2)} for RetNet.")
    l2_tau = (f"Adding the four CLAM cells to the twelve configurations (an exploratory extension of H4, not pre-specified) gives "
              f"\u03c4 = {sgu(tau16['tau'], 2)} (permutation *p* = {q2(tau16['p_perm_two_sided'])}).")
    l3_new = (f"with nested model selection (UNI v1 seeds 42, 43 and 44; UNI2-h seed 42; Section {S_EXT} and Table {T_EXT}). In our protocol, the "
              f"fold-model mean ± SD on the 20-benign composition (expected-grade decoding, seed 42) is "
              f"{q3(hao['CLAM_SB']['ours_seed42'])} ± {q3(hao['CLAM_SB']['ours_seed42_sd'])} for CLAM-SB and "
              f"{q3(hao['CLAM_MB']['ours_seed42'])} ± {q3(hao['CLAM_MB']['ours_seed42_sd'])} for CLAM-MB, against 0.689 ± 0.022 and "
              f"0.727 ± 0.020 reported by Hao et al. for Karolinska-only training on their TCGA-PRAD slide set; these values are shown "
              f"side by side as context, not as a head-to-head comparison.")
    sp_new = (r"(ABMIL; CLAM-SB and CLAM-MB, trained with the official CLAM code under the same protocol and nested model selection, "
              f"UNI v1 seeds 42, 43 and 44 and UNI2-h seed 42; Results {S_EXT} and Table {T_EXT})")
    letter_l23 = [ln for ln in txt["letter"].splitlines() if s_l1 in ln][0]
    stale = [t for t in ("Table 12;", "Table 8:") if t in letter_l23]
    assert stale == ["Table 12;", "Table 8:"], stale

    def ms_row(name, c, seeds_all):
        if len(c["seeds"]) == 3:
            return (f"{name} & " + " & ".join(q4(c['seed_means'][str(s)]) for s in seeds_all) + f" & {q4(c['mean'])} & {q4(c['sd_seeds'])} & "
                    f"$[{c['ci_t_seeds'][0]:.3f},\\,{c['ci_t_seeds'][1]:.3f}]$ & $[{c['ci_nb_folds'][0]:.3f},\\,{c['ci_nb_folds'][1]:.3f}]$ & "
                    f"{q4(c['legacy_mean'])} & ${c['optimism']:+.4f}$ \\\\")
        return (f"{name} & {q4(c['seed_means']['42'])} & n/a & n/a & {q4(c['mean'])} & n/a & n/a & "
                f"$[{c['ci_nb_folds'][0]:.3f},\\,{c['ci_nb_folds'][1]:.3f}]$ & {q4(c['legacy_mean'])} & ${c['optimism']:+.4f}$ \\\\")
    ms_uni = "\\addlinespace[1pt]\n" + ms_row(r"CLAM-SB$^{\dagger}$", cSB, (42, 43, 44)) + "\n" + ms_row(r"CLAM-MB$^{\dagger}$", cMB, (42, 43, 44))
    ms_h = ("\\addlinespace[1pt]\n" + ms_row(r"CLAM-SB$^{\dagger}$", P["cells"]["UNI2-h|CLAM_SB"], (42,)) + "\n"
            + ms_row(r"CLAM-MB$^{\dagger}$", P["cells"]["UNI2-h|CLAM_MB"], (42,)))
    ms_cap = (r"The best mean per encoder is in bold. $^{\dagger}$CLAM-SB and CLAM-MB, reproduced with the official CLAM code under the "
              r"same protocol; with UNI2-h one seed only, so its NB-CI is over the five folds of seed~42; these rows are not part of the "
              r"bold comparison.}")

    def s1c_row(k):
        v = P["runs"][k]
        return (f"| {v['seed']} | {v['encoder']} | {SHORT[v['exp']]} | " + " | ".join(q4(x) for x in v["fold_qwks"]) +
                f" | {q4(v['mean'])} | {q4(v['sd1'])} | {q4(v['pooled_oof'])} | {q4(v['legacy_mean'])} | {v['optimism']:+.4f} | "
                f"{', '.join(str(x) for x in v['selected_epochs'])} | {v['fp32_sel_total']} | {v['nonfinite_loss_total']} |")
    s1c_rows = "\n".join(s1c_row(f"{e}|{s}|{x}") for e, s in RUNS for x in EXPS)

    # ------------------------------------------------------------------ markdown
    L = []
    A = L.append
    A("# Fills for R1_03b (CLAM-SB and CLAM-MB reproduced under our protocol)\n")
    A(f"Source of every number: `analysis/r1_03b_results.json`, written by `analysis/r1_03b_clam_baselines.py` (this file is generated by "
      f"the same script, stage `fills`, so every number below is formatted from the JSON and every count or qualifier is asserted there). "
      f"{ngt} gates in stages {', '.join(n_gates)}, all passed; every quoted current span below was checked to occur exactly once in its file "
      f"(stage `fills` gates). No manuscript, letter, supplement or table file was edited.\n")
    A("Key notation: `PR` = `panda.runs`, `PC` = `panda.cells`, `PP` = `panda.pairs_exploratory`, `TM` = `tcga_models`, `SA` = "
      "`tcga_seed_average_uni`, `CMP` = `comparisons`, `F` = `facts`, `RK` = `rank_exploratory`. Model keys: `TM[UNI|<seed>|CLAM_SB|uni_v1]`, "
      "`TM[UNI2-h|42|CLAM_MB|reproduced]` (primary UNI2-h source), `TM[UNI2-h|42|CLAM_MB|trident]` (provider archive). `.R2` = expected ISUP "
      "at T = 1 (primary), `.R1` = argmax; `.ensemble` = five-fold softmax mean; `.fold_models` = mean / SD (ddof 1) over the five fold models. "
      "Main-configuration comparators: `r1_01_results.json configs.<agg>` (UNI v1, seed-42 checkpoints of the submitted protocol) and "
      "`r1_05_results.json configs[nested|42|<agg>|reproduced_clam_pipeline]` (UNI2-h, nested seed 42).\n")
    A("## Facts the fills rely on\n")
    A(f"- Runs: UNI v1 seeds 42/43/44 and UNI2-h seed 42, CLAM-SB and CLAM-MB, 40 fold models, all complete; official CLAM defaults "
      f"(`PR[*].clam_settings` = {json.dumps(cs)}); the optimiser, LR, weight decay, loss, label smoothing, focal gamma, epochs, patience, "
      f"early-stop threshold, gradient clip, class weights, folds, hidden size and the 10% inner split (stratified on ISUP x provider) equal "
      f"those of the main nested ABMIL runs (`F.recipe`, {n_recipe} recipe gates); CLAM's own dropout is 0.25 (main aggregators "
      f"{main_dropout}, `F.recipe[*].main_hp.dropout`). "
      f"Parameters: {', '.join(f'{k} {v:,}' for k, v in params.items())}.")
    A(f"- PANDA gates: every fold QWK recomputed from labels + argmax predictions equals the prediction file, `experiment_progress.json` "
      f"and `summary_panda_nested.csv` (1e-9); predictions = argmax(probs) everywhere; every fold's held-out slide set and labels equal "
      f"the main nested ABMIL fold of the same seed and encoder and the seed-42 UNI v1 fold (80 gates). Health: "
      f"{health['nonfinite_loss_total']} non-finite training steps, {health['fp32_sel_total']} float32 fallbacks at the selected epochs, "
      f"{health['diverged']} diverged epochs in the {health['n_fold_runs']} fold runs.")
    tg = res["tcga_gates"]
    A(f"- TCGA gates: 16,320 UNI + 9,700 UNI2-h rows, {tg['n_blocks']} complete (seed, exp, encoder, fold, cohort, feature_source) blocks, no duplicates; "
      f"merged file = the two per-encoder files (max |prob difference| {tg['merged_max_abs_prob_diff']:.1e}); probabilities finite and "
      f">= 0, max |row sum - 1| {max(tg['UNI_max_abs_rowsum_minus_1'], tg['UNI2-h_max_abs_rowsum_minus_1']):.1e}; slide ids = R1_01 (UNI) and "
      f"= R1_05 per feature source (UNI2-h) = load_tcga(); DX labels = `TCGA_PRAD/labels.csv`, TS labels 0. The bootstrap resample lists "
      f"reproduce the R1_01 ABMIL and RetNet R2 values and CIs exactly (1e-12), so all CIs and differences here are paired with R1_01, "
      f"R1_03 and R1_05.")
    nr = res["notebook_recompute"]
    A("- Notebook summaries recomputed (gate 5): " + "; ".join(f"`{k}.csv` {v['n_values_compared']} values, max |diff| {v['max_abs_diff']:.1e}, "
                                                              f"{len(v['mismatches_gt_1em4'])} > 1e-4" for k, v in nr.items()) +
      ". Sign note: the notebook's pipeline file is archive minus reproduced; the manuscript and below use reproduced minus archive.")
    A(f"- Model selection differs between blocks: the CLAM rows are nested (inner-validation) checkpoints; the UNI v1 rows of Table {T_EXT} and "
      "the UNI2-h rows other than ABMIL come from the seed-42 checkpoints of the submitted protocol (epoch chosen on the evaluation fold). "
      "On UNI2-h the like-for-like comparator is the nested seed-42 set of R1_05 (used below); on UNI v1 a nested TCGA evaluation of the six "
      "configurations does not exist yet (R1_08), so the UNI v1 CLAM-versus-configuration differences mix the two selection rules.\n")

    A(f"## 1. `sections/2_methods.tex` L{l_meth} (Reproduced baselines)\n")
    A("Current (unique):\n```\n" + s_meth + "\n```\nReplacement:\n```\n" + meth_new + "\n```")
    A(f"Keys: `PR[*].clam_settings`; `PR[*].n_slides` = 9128; the {len(slide_gates)} PANDA slide-set gates; `F.recipe` (identical recipe, {n_recipe} gates). "
      f"Seeds = `PR` keys. If space is tight, the parenthesis with the CLAM defaults can move to Table {T_COMP} or the supplement.\n")

    A(f"## 2. `sections/3_results.tex` L{l_res1} and a new paragraph before L{l_kopar}\n")
    A("(a) Current (unique):\n```\n" + s_res1 + "\n```\nReplacement:\n```\nis the question addressed by the reproduced CLAM baselines and the Karolinska-only replication below.\n```")
    A("(b) Insert this paragraph immediately before `" + s_kopar + "`:\n```\n" + para + "\n```")
    A("Optional interpretive sentence at the end of the paragraph, **AUTHOR DECISION**:\n```\n" + para_interp + "\n```")
    A("Optional exploratory sentence, **AUTHOR DECISION** (H4 was pre-specified on twelve cells; this extension is post hoc):\n```\n" + para_tau + "\n```")
    A("Keys, in order: `PC[UNI|CLAM_MB].mean`, `.sd_seeds`; rank = `panda.ranks.UNI.order` (RetNet first, CLAM-MB second; RetNet "
      "value = `panda.ranks.UNI.values.RetNet`, from `multiseed_tables_final_2026-11-02.json`); `PP[UNI|CLAM_MB-ABMIL].mean`, "
      "`.replicates_positive` (15/15), `.p_nb`; `PC[UNI|CLAM_SB].mean`, `.sd_seeds`; `PR[UNI2-h|42|CLAM_MB].mean`, `PR[UNI2-h|42|CLAM_SB].mean`; "
      "`TM[UNI|42|CLAM_x|uni_v1].R2.ensemble.cancer_only.qwk`; `F.uni_cancer_R2_range`; `SA.CLAM_x.R2.cancer.ensemble_mean_over_seeds`; top-K "
      "range = `r1_01 configs.{DualBranch,SpatialMult,RetNet,SpatialMultRetNet}.R2.cancer_only.qwk`; `F.uni_vs_RetNet_cancer_delta_range` "
      "and `F.uni_vs_RetNet_cancer_ci_excludes0_positive` (6); ABMIL = `r1_01 configs.ABMIL.R2.cancer_only.qwk`; "
      "`F.uni_vs_ABMIL_cancer_delta_range`, `F.uni_vs_ABMIL_cancer_ci_excludes0_negative` (2); `F.uni_signed_error_R2_range`, "
      "`F.uni_reference_signed_error`; `F.uni_pred_isup5_R2_range`; true share = `TM[...].R2.ensemble.signed_error.true_isup5_frac`; "
      "`TM[UNI2-h|42|CLAM_MB|reproduced].R2.ensemble.cancer_only` (qwk, slide_ci); `CMP.vs_main_uni2h_nested42[CLAM_MB-ABMIL|reproduced].cancer_only` "
      "(b, delta, slide_ci); highest of all UNI2-h models = asserted against every R2 cancer-only value in `r1_05_results.json` "
      f"(`F.uni2h_max_r1_05_cancer_R2` = {q4(F['uni2h_max_r1_05_cancer_R2']['value'])}, `{F['uni2h_max_r1_05_cancer_R2']['key']}`); "
      "`.benign_isup0`; `F.benign_R2_ge4[UNI2-h|42|CLAM_MB|reproduced]` (77); `.full.qwk`; `F.pipeline_delta_R2`; ABMIL as the only "
      "positive main configuration = `F.pipeline_delta_main_positive` (primary set and nested seed 42); `F.vs_hao`.\n")

    A(f"## 3. `sections/3_results.tex` Table `tab:external-all` (L{l_tab}-{l_tab + 1}, the two `\\pending{{R1\\_03b}}` rows)\n")
    A("Current (unique, two lines):\n```\n" + s_tab + "\n```\nReplacement (UNI v1, seed-42 nested ensembles, rule R2; the format of the rows above):\n```\n"
      + src_comment + "\n" + rows_uni + "\n```")
    A("Keys: `TM[UNI|42|CLAM_SB|uni_v1].R2.ensemble` and `TM[UNI|42|CLAM_MB|uni_v1].R2.ensemble`: `cancer_only.qwk` / `.slide_ci`, "
      "`matched20.mean` / `.sd1` (SD over the 20 draws, ddof 1, as the other rows) / `.slide_ci`, `full.qwk` / `.slide_ci`.\n")
    A(f"Optional, **AUTHOR DECISION**: UNI2-h CLAM rows. Primary source, insert after L{l_anc_c} (`{s_anc_c.strip()}`):\n```\n" + rows_c + "\n```")
    A(f"Provider archive (sensitivity), insert after L{l_anc_d} (`{s_anc_d.strip()}`):\n```\n" + rows_d + "\n```")
    A("Keys: `TM[UNI2-h|42|CLAM_x|reproduced].R2.ensemble`, `TM[UNI2-h|42|CLAM_x|trident].R2.ensemble`.\n")
    A(f"Footnote $^{{b}}$ (L{l_fnb}). Current:\n```\n" + s_fnb + "\n```\nReplacement:\n```\n" + fnb_new + "\n```")
    A("Keys: `TM[UNI|<seed>|CLAM_x|uni_v1].R2.ensemble.cancer_only.qwk` for seeds 42, 43, 44. If the UNI2-h rows are not added, delete "
      "\"and the UNI2-h rows other than ABMIL\".\n")

    A(f"## 4. Table `tab:multiseed` (Table {T_MS}, PANDA), optional rows, **AUTHOR DECISION**\n")
    A("`manuscript/tables/tab_multiseed.tex` is generated by `analysis/multiseed_tables.py`; either add the rows there or paste them. UNI v1, "
      "after the line\n```\n" + s_ms1 + "\n```\ninsert\n```\n" + ms_uni + "\n```\nUNI2-h, after the line\n```\n" + s_ms2 + "\n```\ninsert\n```\n"
      + ms_h + "\n```\nCaption: replace `The best mean per encoder is in bold.}` with\n```\n" + ms_cap + "\n```")
    A("Keys: `PC[UNI|CLAM_x]` (`seed_means`, `mean`, `sd_seeds`, `ci_t_seeds`, `ci_nb_folds`, `legacy_mean`, `optimism`), "
      "`PC[UNI2-h|CLAM_x]` (one seed: `ci_nb_folds` over the five folds of seed 42). Reason for keeping CLAM out of the bold comparison: "
      f"the single-seed UNI2-h CLAM-MB mean ({q4(hMB['mean'])}) exceeds the three-seed UNI2-h RetNet mean "
      f"({q4(P['ranks']['UNI2-h']['values']['RetNet'])}) but not RetNet's seed-42 mean ({q4(rk2['values']['RetNet'])}).\n")

    A(f"## 5. `sections/1_introduction.tex` L{l_int} (C2)\n")
    A("Current (unique):\n```\n" + s_int + "\n```\nReplacement:\n```\n" + int_new + "\n```")
    A("Keys: `F.uni_cancer_R2_range`; ABMIL and top-K from `r1_01 configs.*.R2.cancer_only.qwk`; `panda.ranks.UNI`. The sentence before "
      "it says the ranking \"is inverted\"; that remains true for the twelve pre-specified cells; see section 11, item 2.\n")
    A(f"Same line, existing clause that the CLAM results now qualify (optional, **AUTHOR DECISION**). Current:\n```\n" + s_int_ko + "\n```\nReplacement:\n```\n" + int_ko_new + "\n```")
    kmin = min(ko5, key=lambda k: -ko5[k]["delta"]); kmax = max(ko5, key=lambda k: -ko5[k]["delta"])
    A("Keys: `F.ko_minus_full_five` (ABMIL, RetNet, SpatialMultRetNet from `r1_03_results.json full_cohort_reference`; CLAM-SB, "
      f"CLAM-MB from `CMP.karolinska_only_minus_full`); magnitudes {q4(-ko5[kmin]['delta'])} ({kmin}) to {q4(-ko5[kmax]['delta'])} ({kmax}); "
      f"CI includes zero only for CLAM-SB (asserted: {n_ko5_ci} of 5 exclude zero). For CLAM both cohorts are nested; for ABMIL, RetNet and "
      "SpatialMultRetNet the full-cohort side is the submitted-protocol checkpoint set.\n")

    A(f"## 6. `sections/4_discussion.tex` L{l_d1}\n")
    A("Current (unique; it starts mid-sentence after \"preserved:\"):\n```\n" + s_d1 + "\n```\nReplacement:\n```\n" + d1_new + "\n```")
    A("Optional closing sentence, **AUTHOR DECISION**:\n```\n" + d1_interp + "\n```")
    A("Keys: ranks `panda.ranks.UNI`; `TM[UNI|<seed>|CLAM_MB|uni_v1].R2.ensemble.cancer_only.qwk` (min/max over seeds); differences to "
      "ABMIL `CMP.vs_main_uni_r1_01[<seed>|CLAM_MB-ABMIL].cancer_only.delta`; top-K range from r1_01; `TM[UNI2-h|42|CLAM_MB|reproduced]`; "
      "`F.uni_signed_error_R2_range`, `F.uni_reference_signed_error`. \"of the twelve configurations\" is added because CLAM-MB on "
      "UNI2-h now transfers better than ABMIL.\n")

    A(f"## 7. `sections/4_discussion.tex` L{l_d2}\n")
    A("Current (unique):\n```\n" + s_d2 + "\n```\nReplacement:\n```\n" + d2_new + "\n```")
    A("Optional addition at the end of the same paragraph, **AUTHOR DECISION** for \"point the same way\". Current:\n```\n"
      + s_d2b + "\n```\nReplacement:\n```\n" + d2b_new + "\n```")
    A("Keys: `TM[UNI|42|CLAM_x|uni_v1].R2.fold_models.cancer` (mean, sd1); ABMIL and RetNet fold-model means = "
      "`r1_01 configs.{ABMIL,RetNet}.fold_models.cancer_R2.mean` (submitted-protocol checkpoints).\n")

    A(f"## 8. Results {S_EXT}, Karolinska-only paragraph (no marker; optional, recommended)\n")
    A(f"After the sentence ending (L{l_ko_anchor})\n```\n" + s_ko_anchor + "\n```\nadd\n```\n" + ko_add + "\n```")
    A("Keys: `CMP.karolinska_only_minus_full.CLAM_x.delta_R2_ensemble.cancer_only` (a = Karolinska-only, b = full cohort, delta, "
      "slide_ci; paired with the R1_01 resamples). The Karolinska-only CLAM values ("
      f"{q4(C['karolinska_only_minus_full']['CLAM_SB']['delta_R2_ensemble']['cancer_only']['a'])}, "
      f"{q4(C['karolinska_only_minus_full']['CLAM_MB']['delta_R2_ensemble']['cancer_only']['a'])}) are recomputed from the R1_03 per-fold "
      "file and gated against `r1_03_results.json` (1e-12).\n")
    A(f"Also L{l_best} (no marker): `{s_best}` becomes\n```\n{best_new}\n```\nbecause CLAM-MB on UNI2-h ({q4(uMB['cancer_only']['qwk'])}) "
      f"is above ABMIL ({q4(vab['b'])}) if the optional UNI2-h rows of fill 3 are added (and in the new paragraph of fill 2 in any case).\n")

    A("## 9. `response_letter.md`\n")
    A(f"**L{l_l1}.** Current:\n```\n{s_l1}\n```\nReplacement:\n```\n{l1_new}\n```")
    A(f"Keys: as fill 5. Table and section numbers are those of the last compiled PDF (`paper_revised.aux`: `tab:external-all` = "
      f"{T_EXT}, `tab:karolinska-radboud` = {T_KR}, `tab:multiseed` = {T_MS}, `sec:external` = {S_EXT}). The same letter line still says "
      f"\"(Table 12; ...\" for the external table and \"(Section 3.5, Table 8: ...\" for the Karolinska-only replication; both table "
      f"numbers are stale against that compile ({T_EXT} and {T_KR}); check after the next compile.\n")
    A(f"**L{l_l2}.** Current:\n```\n{s_l2}\n```\nReplacement:\n```\n{l2_new}\n```\nOptional, **AUTHOR DECISION**:\n```\n{l2_tau}\n```")
    A("Keys: `PC[UNI|CLAM_MB].mean`, `panda.ranks.UNI.values.{RetNet,ABMIL}`, `TM[UNI|<seed>|CLAM_MB|uni_v1]` (min/max), r1_01 ABMIL and "
      "RetNet, `TM[UNI2-h|42|CLAM_MB|reproduced]`, `F.uni_signed_error_R2_range`, `F.tau16_primary`.\n")
    A(f"**L{l_l3}.** Current\n```\n{s_l3}\n```\nReplacement\n```\n{l3_new}\n```")
    A("Keys: `F.vs_hao.CLAM_x.ours_seed42`, `.ours_seed42_sd` (= `TM[UNI|42|CLAM_x|uni_v1].R2.fold_models.matched20`). Per-seed values: "
      "`CMP.vs_hao_context.CLAM_x.ours_fold_matched20_R2_per_seed`.\n")

    A(f"## 10. `supplementary_revised.md` L{l_sp}\n")
    A("Current:\n```\n" + s_sp + "\n```\nReplacement:\n```\n" + sp_new + "\n```")
    A(f"Optional S1c rows (append after L{l_s1c}, the last row of the S1c table; same columns):\n```\n" + s1c_rows + "\n```")
    A("Keys: `PR[<enc>|<seed>|CLAM_x]` (`fold_qwks` in fold order, `mean`, `sd1`, `pooled_oof`, `legacy_mean`, `optimism`, "
      "`selected_epochs`, `fp32_sel_total`, `nonfinite_loss_total`). Optional sentence for the S1c health paragraph: \"The 40 CLAM-SB "
      "and CLAM-MB fold runs had no non-finite training step and no float32 fallback at the selected epochs.\" (`F.panda_health`).\n")

    A("## 11. Statements these numbers contradict or qualify, and anomalies\n")
    A(f"1. **UNI2-h full cohort.** CLAM-MB with UNI2-h has the best cancer-only QWK of every model evaluated ({q4(uMB['cancer_only']['qwk'])}) "
      f"but a full-cohort QWK of {q4(uMB['full']['qwk'])} (argmax {q4(M['UNI2-h|42|CLAM_MB|reproduced']['R1']['ensemble']['full']['qwk'])}; "
      f"fold models {', '.join(q4(x) for x in M['UNI2-h|42|CLAM_MB|reproduced']['R2']['fold_models']['full']['values'])}): it decodes "
      f"{ge4_MB} of the 118 frozen benign slides as ISUP 4 or 5 under R2 (`F.benign_R2_ensemble_pred_counts`: "
      f"{json.dumps({str(k): v for k, v in F['benign_R2_ensemble_pred_counts']['UNI2-h|42|CLAM_MB|reproduced'].items()})}; argmax puts "
      f"{cnt(M['UNI2-h|42|CLAM_MB|reproduced']['R1']['ensemble']['benign_pred_counts'], 5)} at ISUP 5). This is not specific to CLAM: "
      f"with UNI2-h the R2 counts at ISUP 4-5 of the main configurations (seed 42) are "
      f"{', '.join(f'{k.split(chr(124))[1]} {v}' for k, v in ge4_main.items() if k.endswith('nested_seed42'))} (nested protocol) and "
      f"{', '.join(f'{k.split(chr(124))[1]} {v}' for k, v in ge4_main.items() if k.endswith('v20_submitted_seed42'))} (submitted protocol), "
      f"so only ABMIL keeps them low (asserted: the only main UNI2-h model set below 10); CLAM-SB has "
      f"{F['benign_R2_ge4']['UNI2-h|42|CLAM_SB|reproduced']}. With UNI v1 the seed-42 CLAM ensembles put "
      f"{F['benign_R2_ge4']['UNI|42|CLAM_SB|uni_v1']} (SB) and {F['benign_R2_ge4']['UNI|42|CLAM_MB|uni_v1']} (MB) benign slides at ISUP 4-5 "
      f"(ABMIL {ge4_uni_ctx['ABMIL']}, RetNet {ge4_uni_ctx['RetNet']}). The low UNI2-h full-cohort values of CLAM (optional rows of "
      f"fill 3) therefore lie within the range of the six UNI2-h rows already in the table (full cohort {q4(min(full6.values()))} for "
      f"{min(full6, key=full6.get)} to {q4(max(full6.values()))} for {max(full6, key=full6.get)}). The existing "
      f"sentences (Results {S_EXT}: \"only 0 to 2 of the benign slides are decoded as ISUP 0\"; Results {S_ERR} likewise) stay true with CLAM "
      f"({uMB['benign_isup0']} and {uSB['benign_isup0']}). Whether to describe the high grading of frozen benign slides with UNI2-h in the "
      "text is an **AUTHOR DECISION**.")
    A(f"2. **Ranking claim (C2, Discussion L{l_d1}, abstract).** H4 (twelve cells) is unchanged. With the four CLAM cells added "
      f"(exploratory, post hoc), Kendall tau is {sg(tau16['tau'], 3)} (two-sided permutation p = {q3(tau16['p_perm_two_sided'])}; "
      f"{sg(tau16s['tau'], 3)}, p = {q3(tau16s['p_perm_two_sided'])} with the three-seed UNI2-h cells); within UNI v1 (eight models) "
      f"{sg(RK['tau8_uni_primary']['tau'], 3)} and within UNI2-h {sg(RK['tau8_uni2h_primary']['tau'], 3)} (`RK`). CLAM-MB is high on "
      "PANDA and high on TCGA-PRAD, so \"the configurations that are best on PANDA transfer worst\" (caption of `fig:rank-vs-rank`) is a statement about "
      "the twelve configurations, not about every high-ranking model. The abstract sentence \"" + s_abs + "\" remains true on UNI v1 "
      "(CLAM maximum " + q4(max(mb_ens + sb_ens)) + "), but among all evaluated models CLAM-MB on UNI2-h (" + q4(uMB['cancer_only']['qwk']) +
      ") is higher. **AUTHOR DECISION** on wording.")
    A(f"3. **In-distribution gain is not specific to the proposed design.** On UNI v1, CLAM-MB exceeds ABMIL by {sg(pab['mean'], 4)} "
      f"(positive in 15/15 replicates, NB p = {q4(pab['p_nb'])}) and lies within {q4(abs(prn['mean']))} of RetNet ({sg(prn['mean'], 4)}; "
      f"{prn['replicates_positive']}/15 replicates positive; NB p = {q4(prn['p_nb'])}); RetNet - ABMIL (H1) is {sg(h1_mean, 4)} "
      f"(`multiseed_tables_final_2026-11-02.json pairs[UNI|ABMIL|RetNet].mean`). With UNI2-h (seed "
      f"42) CLAM-MB - ABMIL is {sg(P['pairs_exploratory']['UNI2-h|CLAM_MB-ABMIL']['mean'], 4)} "
      f"({P['pairs_exploratory']['UNI2-h|CLAM_MB-ABMIL']['folds_better']}/5 folds). These pairs are exploratory (`PP`). Statements such as "
      "\"aggregator design gave a small, consistent in-distribution gain\" remain true but the gain is matched by CLAM-MB; "
      "**AUTHOR DECISION**.")
    A(f"4. **Karolinska-only claim (Intro L{l_int_ko}).** \"lowers the TCGA-PRAD QWK of every aggregator we trained on both cohorts\" now "
      f"covers five aggregators: all five point estimates are lower, the paired CI excludes zero for {n_ko5_ci} of 5 (not for CLAM-SB: "
      f"{sg(ko['CLAM_SB']['delta'], 4)}, CI {sg(ko['CLAM_SB']['ci'][0], 4)} to {sg(ko['CLAM_SB']['ci'][1], 4)}). See fill 5 (second part).")
    A(f"5. **Feature-pipeline sign.** For CLAM the reproduced pipeline is better than the provider archive (+{q4(pdl['CLAM_SB']['delta'])}, "
      f"+{q4(pdl['CLAM_MB']['delta'])}; all {pdl['CLAM_SB']['fold_models_positive']} + {pdl['CLAM_MB']['fold_models_positive']} fold models "
      "positive), the same sign as ABMIL and the opposite of the four top-K configurations and SpatialAdd. The manuscript statements "
      "\"the archive gives the higher cancer-only QWK for five of the six configurations\" stay true for the six. Whether this supports "
      f"the bag-size explanation in Discussion {S_DT} is an **AUTHOR DECISION**.")
    A(f"6. **Hao et al. context.** Under our protocol (all 9,128 slides) the CLAM-SB fold models are "
      f"{', '.join(sg(v, 3) for v in hao['CLAM_SB']['minus_hao_per_seed'].values())} from their CLAM-SB value (seeds 42/43/44) and CLAM-MB "
      f"{', '.join(sg(v, 3) for v in hao['CLAM_MB']['minus_hao_per_seed'].values())}; under their Karolinska-only design (R1_03) the "
      f"differences were {sg(C['vs_hao_context']['CLAM_SB']['ko_minus_hao'], 3)} and {sg(C['vs_hao_context']['CLAM_MB']['ko_minus_hao'], 3)}. "
      "Our CLAM-MB < CLAM-SB ordering on TCGA-PRAD (seed 42) differs from their CLAM-MB > CLAM-SB; over three seeds the ensembles are "
      "close (" + q4(SA['CLAM_SB']['R2']['cancer']['ensemble_mean_over_seeds']) + " vs " + q4(SA['CLAM_MB']['R2']['cancer']['ensemble_mean_over_seeds']) +
      "). Training cohort, slide sets and preprocessing differ; context only.")
    A(f"7. **Benign slides with UNI v1.** Adding the 118 benign slides raises the CLAM ensemble QWK for {F['uni_n_full_above_cancer']} of the 6 "
      "UNI v1 ensembles (seeds 42 and 43) and lowers it for seed 44 (`F.uni_full_above_cancer_by_model`); R2 decodes "
      f"{F['uni_benign_isup0_R2_range'][0]}-{F['uni_benign_isup0_R2_range'][1]} of 118 benign slides as ISUP 0 (argmax "
      f"{min(r1_isup0)}-{max(r1_isup0)}, `TM[...].R1.ensemble.benign_isup0`). The Results {S_ERR} sentence about benign slides raising QWK "
      "refers to the RetNet ensemble only and is not contradicted.")
    A(f"8. **Fold-model spread.** Single CLAM fold models vary widely on TCGA-PRAD (UNI v1 cancer-only R2 "
      f"{q4(F['fold_cancer_R2_range_all_clam_uni'][0])} to {q4(F['fold_cancer_R2_range_all_clam_uni'][1])}; CLAM-SB fold-model SD "
      f"{q4(sd_sb[42])}, {q4(sd_sb[43])} and {q4(sd_sb[44])} for seeds 42, 43 and 44); for every CLAM model set the fold-model mean is "
      f"below the ensemble (`F.fold_mean_below_ensemble_cancer_R2`, 10 of 10), consistent with the existing statement in Results {S_EXT}.")
    A(f"9. **Comparability on UNI v1.** The CLAM rows are nested; the six UNI v1 configurations in Table {T_EXT} are not. A like-for-like "
      "UNI v1 comparison needs the nested UNI v1 TCGA run (R1_08, not yet run); the UNI2-h comparison above (nested seed 42 on both "
      "sides) is like for like.")
    FILLS_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    res["fills_written"] = dict(path=str(FILLS_MD), n_lines=len(L))
    res["stage_done"]["fills"] = True
    save(res)
    print(f"wrote {FILLS_MD.name}")


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", nargs="*", default=[])
    a = ap.parse_args()
    res = rj(OUT_JSON) if OUT_JSON.exists() else {}
    res.setdefault("stage_done", {})
    res.setdefault("gates_by_stage", {})
    for s in a.force:
        assert s in STAGES, s
        res["stage_done"][s] = False
        res["gates_by_stage"].pop(s, None)
        if s in ("tcga_models", "comparisons"):
            res.pop(s, None)
    res["method"] = __doc__.split("Method:")[1].split("Gates:")[0].strip()
    res["B"] = B

    def run(stage, fn, *args):
        if res["stage_done"].get(stage):
            return
        G = Gates()
        fn(res, G, *args)
        res["gates_by_stage"][stage] = G.rows
        save(res)
        print(f"stage {stage}: {len(G.rows)} gates, {G.n_fail()} failed")

    def n_fail():
        return sum(r["status"] == "FAIL" for rows in res["gates_by_stage"].values() for r in rows)

    run("panda", stage_panda)
    D = load_tcga()
    run("tcga_gates", stage_tcga_gates, D)
    if n_fail():
        res["gates_failed"] = n_fail(); save(res)
        print(f"STOP: {n_fail()} gate(s) failed in gates 1-4; analysis stages not run")
        for rows in res["gates_by_stage"].values():
            for r in rows:
                if r["status"] == "FAIL":
                    print("FAIL:", r)
        sys.exit(1)
    R = make_resamples(D)
    pu, ph = load_tcga_frames()
    arr = build_arrays(pu, ph, D)
    del pu, ph
    A101 = r101_arrays(D)
    run("tcga_models", stage_tcga_models, D, R, arr, A101)
    run("notebook_recompute", stage_notebook_recompute)
    run("comparisons", stage_comparisons, D, R, arr, A101)
    run("rank", stage_rank)
    run("facts", stage_facts, D, A101)
    run("fills", stage_fills)
    nrows = sum(len(v) for v in res["gates_by_stage"].values())
    res["gates_failed"] = n_fail()
    res["gates_summary"] = {s: dict(n=len(v), n_fail=sum(r["status"] == "FAIL" for r in v)) for s, v in res["gates_by_stage"].items()}
    save(res)
    print(f"\nwrote {OUT_JSON.name}; {nrows} gates, {n_fail()} failed")
    for rows in res["gates_by_stage"].values():
        for r in rows:
            if r["status"] == "FAIL":
                print("FAIL:", r)
    sys.exit(1 if n_fail() else 0)


if __name__ == "__main__":
    main()
