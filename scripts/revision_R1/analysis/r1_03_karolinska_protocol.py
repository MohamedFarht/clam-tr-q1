"""r1_03_karolinska_protocol.py -- analysis of R1_03 (replication of the Karolinska-only training protocol of Hao et al.,
R095) for the NCA R1 revision (2026-11-03).

Inputs (Drive, written by R1_03_karolinska_only_protocol.ipynb, seed 42, UNI v1, nested selection):
  {KO}/summary_karolinska_nested.csv                               notebook PANDA (Karolinska held-out) summary
  {KO}/seed42_nested/UNI/{run_info,experiment_progress,fold_progress}.json and predictions/*_fold{k}_predictions.json
  {KO}/external/per_fold_probs.csv                                 merged per-fold probabilities (what the summary used)
  {KO}/external/per_fold_probs_{karolinska_test,radboud,tcga}_seed42.csv   per-cohort files (cross-check)
  {KO}/external/summary_by_model.csv, summary_fold_models_and_ensemble.csv  notebook summaries (GATE targets)
  {R1}/tcga_uni_all6/per_fold_probs.csv                            full-cohort (9,128-slide) seed-42 fold models (R1_01)
  analysis/r1_01_results.json                                       full-cohort reference numbers (gate)
Method: notebook conventions verbatim (cell 24): QWK = sklearn cohen_kappa_score quadratic, labels 0..5; R1 = argmax;
  R2 = round(E[ISUP]) at T = 1 after clipping probabilities at 1e-10 (identical to b1_common.e_isup); ensemble = mean of
  the five fold-model softmax vectors (external cohorts only); matched-20 = 426 cancer + 20 benign drawn with
  np.random.default_rng(s).choice(118, 20, replace=False), s = 1..20, over the benign order of predictions_20x_benign.csv.
  Every QWK is recomputed from labels + probabilities and asserted against the notebook summaries (tolerance 1e-9).
  Slide-bootstrap CIs for the ensembles: percentile, B = 2000, the SAME resample lists as r1_01_tcga_uni_all_configs.py
  (default_rng(42), same draw order, b1_common.load_tcga slide order), so Karolinska-only and full-cohort CIs are paired.
  SD = ddof 1 over fold models; matched-20 per model = mean over the 20 draws.
Outputs: r1_03_results.json, r1_03_report.md (this folder); manuscript/tables/tab_external_karolinska_rows.tex and
  manuscript/tables/tab_karolinska_radboud.tex.   Usage: python -P r1_03_karolinska_protocol.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_common import cluster_index_lists, e_isup as b1_e_isup, load_tcga, pct_ci  # noqa: E402

R1 = Path("G:/My Drive/CLAM_TR_Results/revision_R1")
KO = R1 / "karolinska_only"
EXT = KO / "external"
RUN = KO / "seed42_nested" / "UNI"
OUT = Path(__file__).resolve().parent
TAB = OUT.parent / "manuscript" / "tables"
B = 2000
TOL = 1e-9
P_COLS = [f"prob_{i}" for i in range(6)]
EXPS = ["ABMIL_bestHP", "RetNet_bestHP", "SpatialMultRetNet_bestHP", "CLAM_SB", "CLAM_MB"]
SHORT = {"ABMIL_bestHP": "ABMIL", "RetNet_bestHP": "RetNet", "SpatialMultRetNet_bestHP": "SpatialMultRetNet",
         "CLAM_SB": "CLAM-SB", "CLAM_MB": "CLAM-MB"}
HAO = {  # Hao et al. (R095) Table 2 p. 10, QWK (%) mean +/- SD over five fold models (read from the PDF 2026-11-03)
    "ABMIL_bestHP": {"tcga": (0.677, 0.021), "radboud": (0.784, 0.005), "name": "AB-MIL"},
    "CLAM_SB": {"tcga": (0.689, 0.022), "radboud": (0.796, 0.012), "name": "CLAM-SB"},
    "CLAM_MB": {"tcga": (0.727, 0.020), "radboud": (0.781, 0.022), "name": "CLAM-MB"},
    "DSPA-U-MIL": {"tcga": (0.794, 0.042), "radboud": (0.828, 0.006), "name": "DSPA-U-MIL"},
}
FULL_AGG = {"ABMIL_bestHP": "ABMIL", "RetNet_bestHP": "RetNet", "SpatialMultRetNet_bestHP": "SpatialMultRetNet"}
report = []
gates = []


def say(s=""):
    print(s)
    report.append(s)


def gate(name, got, want, tol=TOL):
    ok = abs(float(got) - float(want)) <= tol
    gates.append(dict(name=name, got=float(got), want=float(want), tol=tol, ok=bool(ok)))
    assert ok, f"GATE FAILED {name}: {got} vs {want}"


def qwk(y, p):
    return float(cohen_kappa_score(np.asarray(y, int), np.asarray(p, int), weights="quadratic", labels=list(range(6))))


def decode(P, rule):
    """Notebook cell 24 decode() verbatim."""
    P = np.asarray(P, dtype=float)
    if rule == "argmax":
        return P.argmax(1)
    z = np.log(np.clip(P, 1e-10, 1.0))
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return np.clip(np.round((p * np.arange(6)).sum(1)).astype(int), 0, 5)


def msd(v):
    v = np.asarray(v, float)
    return dict(values=[float(x) for x in v], mean=float(v.mean()), sd1=float(v.std(ddof=1)))


def main():
    # ---------------- load ----------------
    merged = pd.read_csv(EXT / "per_fold_probs.csv")
    parts = {c: pd.read_csv(EXT / f"per_fold_probs_{c}_seed42.csv") for c in ["karolinska_test", "radboud", "tcga"]}
    sbm = pd.read_csv(EXT / "summary_by_model.csv")
    sfe = pd.read_csv(EXT / "summary_fold_models_and_ensemble.csv")
    pan = pd.read_csv(KO / "summary_karolinska_nested.csv").set_index("exp")
    prog = json.loads((RUN / "experiment_progress.json").read_text(encoding="utf-8"))
    runinfo = json.loads((RUN / "run_info.json").read_text(encoding="utf-8"))
    r101 = json.loads((OUT / "r1_01_results.json").read_text(encoding="utf-8"))
    assert set(merged["exp"]) == set(EXPS) and set(merged["seed"]) == {42} and set(merged["encoder"]) == {"UNI"}
    assert len(merged) == 139380, len(merged)
    # merged file = concatenation of the per-cohort files (probabilities re-serialised; check value identity)
    cat = pd.concat(parts.values(), ignore_index=True)
    key = ["exp", "fold", "cohort", "slide_id"]
    mm = merged.merge(cat, on=key, suffixes=("", "_p"), validate="one_to_one")
    assert len(mm) == len(merged)
    dmax = float(np.abs(mm[P_COLS].to_numpy() - mm[[c + "_p" for c in P_COLS]].to_numpy()).max())
    assert dmax < 1e-12 and (mm["label"] == mm["label_p"]).all(), dmax
    say(f"merged per_fold_probs.csv = per-cohort files (139,380 rows; max |prob difference| {dmax:.1e})")

    D = load_tcga()
    ids_c, ids_b, y_c, y_b, y_f = D["ids_c"], D["ids_b"], D["y_c"], D["y_b"], D["y_f"]
    pat_c, pat_f = D["pat_c"], D["pat_f"]
    assert len(ids_c) == 426 and len(ids_b) == 118
    res = dict(method=__doc__.split("Method:")[1].split("Outputs:")[0].strip(), B=B, models=[SHORT[e] for e in EXPS],
               run=dict(gpu=[s.get("gpu") for s in runinfo["sessions"] if s["event"] == "start"],
                        n_train_cohort=runinfo["sessions"][0]["n_train_cohort"], n_radboud=runinfo["sessions"][0]["n_radboud"],
                        hp=runinfo["sessions"][0]["hp"], clam_settings=runinfo["sessions"][0]["clam_settings"],
                        epochs=runinfo["sessions"][0]["config"]["epochs"], patience=runinfo["sessions"][0]["config"]["patience"]),
               hao_reported=HAO, models_detail={})

    # ---------------- slide-count / identity gates ----------------
    kt = merged[merged.cohort == "karolinska_test"]
    fold_sizes = {}
    for e in EXPS:
        sets = [set(kt[(kt.exp == e) & (kt.fold == k)].slide_id) for k in range(5)]
        assert all(not (sets[i] & sets[j]) for i in range(5) for j in range(i + 1, 5)), f"{e}: overlapping test folds"
        fold_sizes[e] = [len(s) for s in sets]
        assert sum(fold_sizes[e]) == 5121, (e, fold_sizes[e])
    assert len({tuple(v) for v in fold_sizes.values()}) == 1
    base_sets = [set(kt[(kt.exp == EXPS[0]) & (kt.fold == k)].slide_id) for k in range(5)]
    for e in EXPS[1:]:
        for k in range(5):
            assert set(kt[(kt.exp == e) & (kt.fold == k)].slide_id) == base_sets[k], f"{e} fold {k}: different slides"
    res["karolinska_fold_sizes"] = fold_sizes[EXPS[0]]
    rad = merged[merged.cohort == "radboud"]
    assert rad.slide_id.nunique() == 4007 and (rad.groupby(["exp", "fold"]).slide_id.nunique() == 4007).all()
    assert not (set(rad.slide_id) & set(kt.slide_id)), "Radboud slide in the Karolinska set"
    tc = merged[merged.cohort.isin(["tcga_cancer", "tcga_benign"])]
    assert set(tc[tc.cohort == "tcga_cancer"].slide_id) == set(ids_c), "TCGA cancer ids differ from load_tcga()"
    assert set(tc[tc.cohort == "tcga_benign"].slide_id) == set(ids_b), "TCGA benign ids differ from load_tcga()"
    assert (tc.groupby(["exp", "fold"]).slide_id.nunique() == 544).all()
    full_pf = pd.read_csv(R1 / "tcga_uni_all6" / "per_fold_probs.csv")
    same_as_r101 = (set(full_pf[full_pf.cohort == "cancer"].slide_id) == set(ids_c)
                    and set(full_pf[full_pf.cohort == "benign"].slide_id) == set(ids_b))
    assert same_as_r101, "TCGA slide ids differ from the R1_01 per-fold file"
    res["slide_checks"] = dict(karolinska_total=5121, radboud=4007, tcga_cancer=426, tcga_benign=118,
                               tcga_ids_equal_r1_01_and_load_tcga=True, karolinska_folds_identical_across_models=True)
    say(f"slide counts: Karolinska folds {fold_sizes[EXPS[0]]} (sum 5,121, disjoint, identical for all five models); "
        f"Radboud 4,007; TCGA 426 + 118 (ids = load_tcga() = R1_01 per-fold file)")

    # ---------------- resamples, identical to r1_01 ----------------
    r20_idx = [np.random.default_rng(s).choice(len(y_b), 20, replace=False) for s in range(1, 21)]
    rng = np.random.default_rng(42)
    sl_c = [rng.integers(0, len(y_c), len(y_c)) for _ in range(B)]
    sl_f = [rng.integers(0, len(y_f), len(y_f)) for _ in range(B)]
    cl_c = cluster_index_lists(pat_c, B, rng)
    cl_f = cluster_index_lists(pat_f, B, rng)
    draws = [rng.choice(len(y_b), 20, replace=False) for _ in range(B)]

    def m20(pc, pb):
        return np.array([qwk(np.concatenate([y_c, y_b[i]]), np.concatenate([pc, pb[i]])) for i in r20_idx])

    def comp_ci(pc, pb):
        pfull = np.concatenate([pc, pb])
        mm20 = m20(pc, pb)
        return dict(
            cancer_only=dict(qwk=qwk(y_c, pc), slide_ci=pct_ci([qwk(y_c[i], pc[i]) for i in sl_c]),
                             patient_ci=pct_ci([qwk(y_c[i], pc[i]) for i in cl_c])),
            matched20=dict(mean=float(mm20.mean()), sd1=float(mm20.std(ddof=1)), sd0=float(mm20.std()),
                           slide_ci=pct_ci([qwk(np.concatenate([y_c[ic], np.zeros(20, int)]), np.concatenate([pc[ic], pb[dr]]))
                                            for ic, dr in zip(sl_c, draws)])),
            full=dict(qwk=qwk(y_f, pfull), slide_ci=pct_ci([qwk(y_f[i], pfull[i]) for i in sl_f]),
                      patient_ci=pct_ci([qwk(y_f[i], pfull[i]) for i in cl_f])),
            benign_isup0=int((pb == 0).sum()),
            signed_error=dict(mean=float((pc - y_c).mean()), frac_over=float((pc > y_c).mean()),
                              frac_under=float((pc < y_c).mean()), pred_isup5_frac=float((pc == 5).mean())))

    def tcga_arrays(df, exp_col, exp, fold_col="fold", id_col="slide_id", pcols=P_COLS, ccol="cohort", cn="tcga_cancer", bn="tcga_benign"):
        Pc = np.zeros((5, 426, 6)); Pb = np.zeros((5, 118, 6))
        d = df[df[exp_col] == exp]
        for k in range(5):
            dk = d[d[fold_col] == k]
            c = dk[dk[ccol] == cn].set_index(id_col); b = dk[dk[ccol] == bn].set_index(id_col)
            Pc[k] = c.loc[ids_c, pcols].to_numpy(float); Pb[k] = b.loc[ids_b, pcols].to_numpy(float)
        return Pc, Pb

    # ---------------- per model ----------------
    for e in EXPS:
        out = {}
        # (a) Karolinska held-out, nested
        pg = prog[e]
        qn = []
        pooled_y, pooled_p = [], []
        for k in range(5):
            rec = json.loads((RUN / "predictions" / f"{e}_fold{k}_predictions.json").read_text(encoding="utf-8"))
            dk = kt[(kt.exp == e) & (kt.fold == k)].set_index("slide_id").loc[rec["slide_ids"]]
            assert np.array_equal(dk["label"].to_numpy(int), np.asarray(rec["labels"], int))
            pa = decode(dk[P_COLS].to_numpy(), "argmax")
            assert np.array_equal(pa, np.asarray(rec["predictions"], int)), f"{e} fold {k}: argmax != stored predictions"
            q = qwk(dk["label"], pa)
            gate(f"{e} fold{k} Karolinska nested QWK = predictions.json outer_qwk_at_selected", q, rec["outer_qwk_at_selected"])
            gate(f"{e} fold{k} Karolinska nested QWK = experiment_progress", q, pg["fold_qwks_nested"][k])
            gate(f"{e} fold{k} Karolinska legacy = predictions.json", pg["fold_qwks_legacy_max_over_epochs"][k], rec["outer_qwk_max_over_epochs"])
            qn.append(q); pooled_y.append(dk["label"].to_numpy(int)); pooled_p.append(pa)
        kn = msd(qn)
        gate(f"{e} Karolinska nested mean = summary csv", kn["mean"], pan.loc[e, "qwk_mean"])
        gate(f"{e} Karolinska nested SD = summary csv", kn["sd1"], pan.loc[e, "qwk_sd_ddof1"])
        pooled = qwk(np.concatenate(pooled_y), np.concatenate(pooled_p))
        gate(f"{e} Karolinska pooled OOF = summary csv", pooled, pan.loc[e, "qwk_pooled_oof"])
        legacy = msd(pg["fold_qwks_legacy_max_over_epochs"])
        gate(f"{e} legacy mean", legacy["mean"], pan.loc[e, "legacy_max_mean"])
        gate(f"{e} E17 optimism", legacy["mean"] - kn["mean"], pan.loc[e, "e17_optimism"])
        out["karolinska_heldout"] = dict(nested_argmax=kn, pooled_oof_argmax=pooled, legacy_max_over_epochs=legacy,
                                         e17_optimism=float(legacy["mean"] - kn["mean"]), selected_epochs=pg["selected_epochs"],
                                         n_epochs_run=pg["n_epochs_run"], params=pg["params"])

        # recompute every summary_by_model row
        for k in list(range(5)) + ["ens"]:
            for rule in ["argmax", "eisup"]:
                if k == "ens":
                    g = merged[(merged.exp == e) & (merged.cohort != "karolinska_test")]
                    sub = g.groupby(["cohort", "slide_id", "label"], as_index=False)[P_COLS].mean()
                    mname = "ensemble5"
                else:
                    sub = merged[(merged.exp == e) & (merged.fold == k)]
                    mname = f"fold{k}"
                row = sbm[(sbm.exp == e) & (sbm.model == mname) & (sbm.rule == rule)]
                assert len(row) == 1, (e, mname, rule)
                row = row.iloc[0]
                pred = decode(sub[P_COLS].to_numpy(), rule)
                y = sub["label"].to_numpy(int); coh = sub["cohort"].to_numpy()
                checks = {}
                if k != "ens":
                    m = coh == "karolinska_test"; checks["karolinska_test_qwk"] = qwk(y[m], pred[m])
                m = coh == "radboud"; checks["radboud_qwk"] = qwk(y[m], pred[m])
                assert m.sum() == row["radboud_n"] == 4007
                mc, mb = coh == "tcga_cancer", coh == "tcga_benign"
                assert mc.sum() == row["tcga_cancer_n"] == 426 and mb.sum() == row["tcga_benign_n"] == 118
                checks["tcga_cancer_qwk"] = qwk(y[mc], pred[mc])
                checks["tcga_full_qwk"] = qwk(y[mc | mb], pred[mc | mb])
                checks["tcga_benign_isup0"] = int((pred[mb] == 0).sum())
                for c_, v in checks.items():
                    gate(f"{e} {mname} {rule} {c_} = summary_by_model", v, row[c_])
        # summary_fold_models_and_ensemble rows are re-derived below from the recomputed per-model values

        # (b) Radboud + (c) TCGA, per fold model and ensemble, recomputed from arrays
        Pc, Pb = tcga_arrays(merged, "exp", e)
        rad_e = rad[rad.exp == e]
        rad_ids = sorted(rad_e.slide_id.unique())
        Pr = np.zeros((5, 4007, 6))
        for k in range(5):
            dk = rad_e[rad_e.fold == k].set_index("slide_id").loc[rad_ids]
            Pr[k] = dk[P_COLS].to_numpy(float)
            if k == 0:
                y_r = dk["label"].to_numpy(int)
            else:
                assert np.array_equal(y_r, dk["label"].to_numpy(int))
        for rule in ["argmax", "eisup"]:
            dec = (lambda P: P.argmax(1)) if rule == "argmax" else b1_e_isup
            # decode() of the notebook and b1_common.e_isup agree on every array used here
            if rule == "eisup":
                for P in [Pc.reshape(-1, 6), Pb.reshape(-1, 6), Pr.reshape(-1, 6)]:
                    assert np.array_equal(decode(P, "eisup"), b1_e_isup(P))
            fm = dict(radboud=[], tcga_cancer=[], tcga_matched20=[], tcga_full=[], benign_isup0=[], cancer_signed_error=[],
                      karolinska_test=[])
            for k in range(5):
                pc, pb, pr = dec(Pc[k]), dec(Pb[k]), dec(Pr[k])
                fm["radboud"].append(qwk(y_r, pr))
                fm["tcga_cancer"].append(qwk(y_c, pc))
                mm20 = m20(pc, pb)
                fm["tcga_matched20"].append(float(mm20.mean()))
                fm["tcga_full"].append(qwk(y_f, np.concatenate([pc, pb])))
                fm["benign_isup0"].append(int((pb == 0).sum()))
                fm["cancer_signed_error"].append(float((pc - y_c).mean()))
                row = sbm[(sbm.exp == e) & (sbm.model == f"fold{k}") & (sbm.rule == rule)].iloc[0]
                gate(f"{e} fold{k} {rule} matched20 = summary_by_model", fm["tcga_matched20"][-1], row["tcga_matched20_qwk"])
                gate(f"{e} fold{k} {rule} matched20 sd0 = summary_by_model", mm20.std(), row["tcga_matched20_sd0_over_draws"])
                fm["karolinska_test"].append(float(row["karolinska_test_qwk"]))
            fmd = {m: msd(v) for m, v in fm.items()}
            Ec, Eb, Er = Pc.mean(0), Pb.mean(0), Pr.mean(0)
            pc, pb, pr = dec(Ec), dec(Eb), dec(Er)
            ens = comp_ci(pc, pb)
            ens["radboud"] = qwk(y_r, pr)
            erow = sbm[(sbm.exp == e) & (sbm.model == "ensemble5") & (sbm.rule == rule)].iloc[0]
            gate(f"{e} ens {rule} matched20 = summary_by_model", ens["matched20"]["mean"], erow["tcga_matched20_qwk"])
            gate(f"{e} ens {rule} matched20 sd0 = summary_by_model", ens["matched20"]["sd0"], erow["tcga_matched20_sd0_over_draws"])
            gate(f"{e} ens {rule} cancer (arrays) = summary_by_model", ens["cancer_only"]["qwk"], erow["tcga_cancer_qwk"])
            gate(f"{e} ens {rule} full (arrays) = summary_by_model", ens["full"]["qwk"], erow["tcga_full_qwk"])
            gate(f"{e} ens {rule} radboud (arrays) = summary_by_model", ens["radboud"], erow["radboud_qwk"])
            # gate against summary_fold_models_and_ensemble.csv
            for metric, src, ensv in [("karolinska_test_qwk", "karolinska_test", None), ("radboud_qwk", "radboud", ens["radboud"]),
                                      ("tcga_cancer_qwk", "tcga_cancer", ens["cancer_only"]["qwk"]),
                                      ("tcga_matched20_qwk", "tcga_matched20", ens["matched20"]["mean"]),
                                      ("tcga_full_qwk", "tcga_full", ens["full"]["qwk"]),
                                      ("tcga_benign_isup0", "benign_isup0", ens["benign_isup0"])]:
                r = sfe[(sfe.exp == e) & (sfe.rule == rule) & (sfe.metric == metric)]
                assert len(r) == 1 and int(r.iloc[0]["n_fold_models"]) == 5
                r = r.iloc[0]
                gate(f"{e} {rule} {metric} fold mean = sfe", fmd[src]["mean"], r["fold_models_mean"])
                gate(f"{e} {rule} {metric} fold SD = sfe", fmd[src]["sd1"], r["fold_models_sd_ddof1"])
                if ensv is not None:
                    gate(f"{e} {rule} {metric} ensemble = sfe", ensv, r["ensemble"])
            out[rule] = dict(fold_models=fmd, ensemble=ens)
        res["models_detail"][SHORT[e]] = out
        say(f"{SHORT[e]}: all gates passed")

    # ---------------- full-cohort (9,128-slide) reference from R1_01 ----------------
    full = {}
    pf = full_pf.rename(columns={f"p{i}": f"prob_{i}" for i in range(6)})
    for e, agg in FULL_AGG.items():
        Pc, Pb = tcga_arrays(pf, "aggregator", agg, ccol="cohort", cn="cancer", bn="benign")
        o = {}
        for rule in ["argmax", "eisup"]:
            dec = (lambda P: P.argmax(1)) if rule == "argmax" else b1_e_isup
            fm = dict(tcga_cancer=[], tcga_matched20=[], tcga_full=[])
            for k in range(5):
                pc, pb = dec(Pc[k]), dec(Pb[k])
                fm["tcga_cancer"].append(qwk(y_c, pc)); fm["tcga_matched20"].append(float(m20(pc, pb).mean()))
                fm["tcga_full"].append(qwk(y_f, np.concatenate([pc, pb])))
            ens = comp_ci(dec(Pc.mean(0)), dec(Pb.mean(0)))
            o[rule] = dict(fold_models={m: msd(v) for m, v in fm.items()}, ensemble=ens)
            rr = r101["configs"][agg]["R2" if rule == "eisup" else "R1"]
            gate(f"full-cohort {agg} {rule} ens cancer = r1_01", ens["cancer_only"]["qwk"], rr["cancer_only"]["qwk"])
            gate(f"full-cohort {agg} {rule} ens matched20 = r1_01", ens["matched20"]["mean"], rr["matched20"]["mean"])
            gate(f"full-cohort {agg} {rule} ens full = r1_01", ens["full"]["qwk"], rr["full"]["qwk"])
            gate(f"full-cohort {agg} {rule} ens cancer slide CI lo = r1_01", ens["cancer_only"]["slide_ci"][0], rr["cancer_only"]["slide_ci"][0])
            gate(f"full-cohort {agg} {rule} ens cancer slide CI hi = r1_01", ens["cancer_only"]["slide_ci"][1], rr["cancer_only"]["slide_ci"][1])
            key_fm = "cancer_R2" if rule == "eisup" else "cancer_R1"
            gate(f"full-cohort {agg} {rule} fold-model cancer mean = r1_01", o[rule]["fold_models"]["tcga_cancer"]["mean"],
                 r101["configs"][agg]["fold_models"][key_fm]["mean"])
        full[SHORT[e]] = o
        # paired slide-bootstrap difference, Karolinska-only minus full-cohort ensemble (R2, cancer-only and full)
        Kc, Kb = tcga_arrays(merged, "exp", e)
        kc, kb = b1_e_isup(Kc.mean(0)), b1_e_isup(Kb.mean(0))
        fc, fb = b1_e_isup(Pc.mean(0)), b1_e_isup(Pb.mean(0))
        kf, ff = np.concatenate([kc, kb]), np.concatenate([fc, fb])
        dc = qwk(y_c, kc) - qwk(y_c, fc); dfull = qwk(y_f, kf) - qwk(y_f, ff)
        full[SHORT[e]]["delta_karolinska_minus_full_R2_ensemble"] = dict(
            cancer_only=dict(delta=dc, slide_ci=pct_ci([qwk(y_c[i], kc[i]) - qwk(y_c[i], fc[i]) for i in sl_c])),
            full=dict(delta=dfull, slide_ci=pct_ci([qwk(y_f[i], kf[i]) - qwk(y_f[i], ff[i]) for i in sl_f])))
    res["full_cohort_reference"] = full
    say("full-cohort reference (R1_01 per-fold file) reproduces r1_01_results.json (ensembles, CIs, fold-model means)")

    # ---------------- comparisons ----------------
    cmp = {}
    for e in EXPS:
        s = SHORT[e]; d = res["models_detail"][s]["eisup"]
        c = dict(ko_R2_fold_matched20_mean=d["fold_models"]["tcga_matched20"]["mean"],
                 ko_R2_fold_cancer_mean=d["fold_models"]["tcga_cancer"]["mean"],
                 ko_R2_fold_radboud_mean=d["fold_models"]["radboud"]["mean"],
                 ko_R1_fold_radboud_mean=res["models_detail"][s]["argmax"]["fold_models"]["radboud"]["mean"],
                 ko_R1_fold_matched20_mean=res["models_detail"][s]["argmax"]["fold_models"]["tcga_matched20"]["mean"])
        if e in HAO:
            c["hao_tcga"] = HAO[e]["tcga"][0]; c["hao_radboud"] = HAO[e]["radboud"][0]
            c["matched20_R2_minus_hao"] = c["ko_R2_fold_matched20_mean"] - HAO[e]["tcga"][0]
            c["matched20_R1_minus_hao"] = c["ko_R1_fold_matched20_mean"] - HAO[e]["tcga"][0]
            c["radboud_R2_minus_hao"] = c["ko_R2_fold_radboud_mean"] - HAO[e]["radboud"][0]
            c["radboud_R1_minus_hao"] = c["ko_R1_fold_radboud_mean"] - HAO[e]["radboud"][0]
        c["matched20_R2_minus_hao_dspa"] = c["ko_R2_fold_matched20_mean"] - HAO["DSPA-U-MIL"]["tcga"][0]
        if s in full:
            f = full[s]["eisup"]
            c["full_cohort_R2_fold_cancer_mean"] = f["fold_models"]["tcga_cancer"]["mean"]
            c["full_cohort_R2_fold_matched20_mean"] = f["fold_models"]["tcga_matched20"]["mean"]
            c["full_cohort_R2_ens_cancer"] = f["ensemble"]["cancer_only"]["qwk"]
            c["cancer_R2_fold_mean_ko_minus_full"] = c["ko_R2_fold_cancer_mean"] - c["full_cohort_R2_fold_cancer_mean"]
            c["matched20_R2_fold_mean_ko_minus_full"] = c["ko_R2_fold_matched20_mean"] - c["full_cohort_R2_fold_matched20_mean"]
        cmp[s] = c
    res["comparisons"] = cmp
    res["gates"] = dict(n=len(gates), all_passed=all(g["ok"] for g in gates), tolerance=TOL)
    (OUT / "r1_03_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"\nGATES: {len(gates)} checks, all passed (tolerance {TOL:g})")

    # ---------------- report ----------------
    say("\n## Karolinska held-out folds (nested selection, argmax; mean +/- SD over folds, ddof 1)")
    say("| model | fold QWKs | mean +/- SD | pooled OOF | legacy max-over-epochs mean | E17 optimism | selected epochs |")
    say("|---|---|---|---|---|---|---|")
    for e in EXPS:
        k = res["models_detail"][SHORT[e]]["karolinska_heldout"]
        say(f"| {SHORT[e]} | {', '.join(f'{x:.4f}' for x in k['nested_argmax']['values'])} | {k['nested_argmax']['mean']:.4f} +/- "
            f"{k['nested_argmax']['sd1']:.4f} | {k['pooled_oof_argmax']:.4f} | {k['legacy_max_over_epochs']['mean']:.4f} | "
            f"{k['e17_optimism']:.4f} | {k['selected_epochs']} |")
    for rule, rn in [("eisup", "R2"), ("argmax", "R1")]:
        say(f"\n## External cohorts, rule {rn}: fold models mean +/- SD (ddof 1) | five-fold ensemble [slide-bootstrap 95% CI]")
        say("| model | Karolinska test (fold mean) | Radboud | TCGA cancer-only (426) | +20 benign (446) | +118 benign (544) | benign ISUP 0 / 118 | mean signed error (cancer) |")
        say("|---|---|---|---|---|---|---|---|")
        for e in EXPS:
            d = res["models_detail"][SHORT[e]][rule]; f = d["fold_models"]; en = d["ensemble"]
            say(f"| {SHORT[e]} | {f['karolinska_test']['mean']:.4f} +/- {f['karolinska_test']['sd1']:.4f} "
                f"| {f['radboud']['mean']:.4f} +/- {f['radboud']['sd1']:.4f} ; ens {en['radboud']:.4f} "
                f"| {f['tcga_cancer']['mean']:.4f} +/- {f['tcga_cancer']['sd1']:.4f} ; ens {en['cancer_only']['qwk']:.4f} "
                f"[{en['cancer_only']['slide_ci'][0]:.3f}, {en['cancer_only']['slide_ci'][1]:.3f}] "
                f"| {f['tcga_matched20']['mean']:.4f} +/- {f['tcga_matched20']['sd1']:.4f} ; ens {en['matched20']['mean']:.4f} "
                f"+/- {en['matched20']['sd1']:.4f} (draws) [{en['matched20']['slide_ci'][0]:.3f}, {en['matched20']['slide_ci'][1]:.3f}] "
                f"| {f['tcga_full']['mean']:.4f} +/- {f['tcga_full']['sd1']:.4f} ; ens {en['full']['qwk']:.4f} "
                f"[{en['full']['slide_ci'][0]:.3f}, {en['full']['slide_ci'][1]:.3f}] "
                f"| {f['benign_isup0']['mean']:.1f} +/- {f['benign_isup0']['sd1']:.1f} ; ens {en['benign_isup0']} "
                f"| {f['cancer_signed_error']['mean']:+.3f} ; ens {en['signed_error']['mean']:+.3f} |")
    say("\n## Full-cohort training (9,128 slides, seed-42 checkpoints, R1_01) vs Karolinska-only, rule R2")
    say("| model | cancer-only fold mean: full / Karolinska-only | ensemble cancer-only: full / Karolinska-only | paired diff (KO - full) [slide CI] | +20 benign fold mean: full / KO | full 544 ens diff [slide CI] |")
    say("|---|---|---|---|---|---|")
    for s, f in full.items():
        k = res["models_detail"][s]["eisup"]; dd = f["delta_karolinska_minus_full_R2_ensemble"]
        say(f"| {s} | {f['eisup']['fold_models']['tcga_cancer']['mean']:.4f} +/- {f['eisup']['fold_models']['tcga_cancer']['sd1']:.4f} / "
            f"{k['fold_models']['tcga_cancer']['mean']:.4f} +/- {k['fold_models']['tcga_cancer']['sd1']:.4f} "
            f"| {f['eisup']['ensemble']['cancer_only']['qwk']:.4f} / {k['ensemble']['cancer_only']['qwk']:.4f} "
            f"| {dd['cancer_only']['delta']:+.4f} [{dd['cancer_only']['slide_ci'][0]:+.3f}, {dd['cancer_only']['slide_ci'][1]:+.3f}] "
            f"| {f['eisup']['fold_models']['tcga_matched20']['mean']:.4f} / {k['fold_models']['tcga_matched20']['mean']:.4f} "
            f"| {dd['full']['delta']:+.4f} [{dd['full']['slide_ci'][0]:+.3f}, {dd['full']['slide_ci'][1]:+.3f}] |")
    say("\n## Position relative to Hao et al. (R095 Table 2 p. 10; mean +/- SD over five fold models; TCGA 449 + 20, Radboud 4,506)")
    say("| model | ours +20 benign R2 / R1 (fold mean) | Hao TCGA | diff R2 / R1 | ours Radboud R2 / R1 (fold mean) | Hao Radboud | diff R2 / R1 |")
    say("|---|---|---|---|---|---|---|")
    for e in EXPS:
        c = cmp[SHORT[e]]
        if "hao_tcga" in c:
            say(f"| {SHORT[e]} | {c['ko_R2_fold_matched20_mean']:.4f} / {c['ko_R1_fold_matched20_mean']:.4f} | {c['hao_tcga']:.3f} | "
                f"{c['matched20_R2_minus_hao']:+.3f} / {c['matched20_R1_minus_hao']:+.3f} | {c['ko_R2_fold_radboud_mean']:.4f} / "
                f"{c['ko_R1_fold_radboud_mean']:.4f} | {c['hao_radboud']:.3f} | {c['radboud_R2_minus_hao']:+.3f} / {c['radboud_R1_minus_hao']:+.3f} |")
        else:
            say(f"| {SHORT[e]} | {c['ko_R2_fold_matched20_mean']:.4f} / {c['ko_R1_fold_matched20_mean']:.4f} | not reported | | "
                f"{c['ko_R2_fold_radboud_mean']:.4f} / {c['ko_R1_fold_radboud_mean']:.4f} | not reported | |")
    say("DSPA-U-MIL (Hao et al.): TCGA 0.794 +/- 0.042, Radboud 0.828 +/- 0.006.")
    (OUT / "r1_03_report.md").write_text("# R1_03 Karolinska-only protocol replication: analysis report\n\n"
                                         "Generated by r1_03_karolinska_protocol.py; every number in r1_03_results.json.\n\n"
                                         + "\n".join(report) + "\n", encoding="utf-8")

    # ---------------- LaTeX fragments ----------------
    def ci(v):
        return f"{{\\scriptsize $[{v[0]:.3f},\\,{v[1]:.3f}]$}}"
    rows = []
    rows.append("% SOURCE: revision_R1/analysis/r1_03_karolinska_protocol.py -> r1_03_results.json, models_detail.<model>.eisup "
                "(fold_models.tcga_cancer / tcga_matched20 / tcga_full: mean +/- SD ddof 1 over five fold models; "
                "ensemble.<composition>: five-fold softmax-average ensemble with slide-bootstrap 95% CI, B = 2000). "
                "R1_03 notebook, seed 42, UNI v1, nested selection, 5,121 Karolinska training slides; gates: all summary values reproduced to 1e-9.")
    first = True
    for e in ["ABMIL_bestHP", "RetNet_bestHP", "CLAM_SB", "CLAM_MB"]:
        d = res["models_detail"][SHORT[e]]["eisup"]; f = d["fold_models"]; en = d["ensemble"]
        feat = "UNI~v1      " if first else "            "
        first = False
        rows.append(f"{feat} & {SHORT[e]:<17} & ${f['tcga_cancer']['mean']:.4f} \\pm {f['tcga_cancer']['sd1']:.4f}$ & "
                    f"${f['tcga_matched20']['mean']:.4f} \\pm {f['tcga_matched20']['sd1']:.4f}$ & "
                    f"${f['tcga_full']['mean']:.4f} \\pm {f['tcga_full']['sd1']:.4f}$ \\\\")
        rows.append(f"             &                   & {{\\scriptsize ens.\\ {en['cancer_only']['qwk']:.4f}}} & "
                    f"{{\\scriptsize ens.\\ {en['matched20']['mean']:.4f}}} & {{\\scriptsize ens.\\ {en['full']['qwk']:.4f}}} \\\\")
    (TAB / "tab_external_karolinska_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    t = []
    t.append("% SOURCE: revision_R1/analysis/r1_03_karolinska_protocol.py -> r1_03_results.json, models_detail.<model>.<rule> "
             "(fold_models.karolinska_test / radboud: mean +/- SD ddof 1 over five fold models; ensemble.radboud). R1_03, seed 42, UNI v1.")
    t.append("\\begin{table}[!tbp]")
    t.append("\\centering")
    t.append("\\caption{Replication of the Karolinska-only training protocol of \\citet{R095}: QWK on the held-out Karolinska folds "
             "(in distribution; five folds of the 5,121 Karolinska slides, nested model selection) and zero-shot QWK on the 4,007 "
             "Radboud slides of our cohort, for rules R1 (argmax) and R2 (expected grade at $T = 1$). Values are mean $\\pm$ SD over "
             "the five fold models; for Radboud the five-fold softmax-average ensemble is given below. UNI~v1 features, seed~42. "
             "For comparison, \\citet{R095} report Radboud QWK $0.784 \\pm 0.005$ (AB-MIL), $0.796 \\pm 0.012$ (CLAM-SB) and "
             "$0.781 \\pm 0.022$ (CLAM-MB) on 4,506 Radboud slides with models trained on 5,448 Karolinska slides; these values "
             "were not reproduced here.}")
    t.append("\\label{tab:karolinska-radboud}")
    t.append("\\begin{tabular}{@{}lcccc@{}}")
    t.append("\\toprule")
    t.append("Aggregator & \\multicolumn{2}{c}{Karolinska held-out folds} & \\multicolumn{2}{c}{Radboud ($n = 4{,}007$)} \\\\")
    t.append("           & R1 & R2 & R1 & R2 \\\\")
    t.append("\\midrule")
    for e in EXPS:
        a = res["models_detail"][SHORT[e]]["argmax"]; r2 = res["models_detail"][SHORT[e]]["eisup"]
        t.append(f"{SHORT[e]:<17} & ${a['fold_models']['karolinska_test']['mean']:.4f} \\pm {a['fold_models']['karolinska_test']['sd1']:.4f}$ & "
                 f"${r2['fold_models']['karolinska_test']['mean']:.4f} \\pm {r2['fold_models']['karolinska_test']['sd1']:.4f}$ & "
                 f"${a['fold_models']['radboud']['mean']:.4f} \\pm {a['fold_models']['radboud']['sd1']:.4f}$ & "
                 f"${r2['fold_models']['radboud']['mean']:.4f} \\pm {r2['fold_models']['radboud']['sd1']:.4f}$ \\\\")
        t.append(f"{'':<17} & & & {{\\scriptsize ens.\\ {a['ensemble']['radboud']:.4f}}} & {{\\scriptsize ens.\\ {r2['ensemble']['radboud']:.4f}}} \\\\")
    t.append("\\bottomrule")
    t.append("\\end{tabular}")
    t.append("\\end{table}")
    (TAB / "tab_karolinska_radboud.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    say("wrote tables/tab_external_karolinska_rows.tex and tables/tab_karolinska_radboud.tex")


if __name__ == "__main__":
    main()
