"""r2_7b_temperature_nll_vs_qwk.py -- reviewer #2 comment 7 (gap R2-7b) and comments 16/17 (NCA R1, 2026-10-30).

Question: does the temperature that optimises calibration (NLL / ECE) coincide with the temperature that optimises
ordinal agreement (QWK of the rounded expected grade, E[ISUP])?  If not, "calibration" and "ordinal discrimination"
behave differently under the PANDA -> TCGA-PRAD shift, which is the reframing the reviewer asks for.

Inputs : G:/My Drive/CLAM_TR_Results/TCGA_PRAD/predictions_20x.csv (426 cancer DX slides) and
         predictions_20x_benign.csv (118 benign TS slides); RetNet-bestHP / UNI v1 five-fold ENSEMBLE softmax.
Method : temperature T is applied to the log of the ensemble probabilities (ia02 / paper convention:
         softmax(log(clip(p, 1e-10)) / T)); T on a 300-point grid in [0.5, 15]; four evaluation sets
         {cancer-only, full cohort} x {slide level, patient level}; patient = first three slide-id segments,
         patient probability = mean of the slide probabilities at T = 1, then temperature-scaled (exactly the R5 rule).
         Metrics: NLL, ECE (10 equal-width top-1 bins, (lo, hi], count-weighted), Brier (paper formula), QWK under
         E[ISUP] rounding and under argmax (argmax is invariant to T by construction; computed anyway as a check).
         Optima are found in-sample (fit and evaluate on the same units, i.e. test-cohort-adapted) and out-of-fold with
         the 5-fold stratified patient CV of ia02::cv_T (StratifiedKFold(5, shuffle=True, random_state=42) on the
         patient-level units; slide-level folds inherit the fold of their patient unit).
         Transfer ("R5 situation"): T fitted on the cancer-only cohort and applied to the full cohort, for both
         objectives, in-sample and out-of-fold (benign units decoded with the mean of the five fold temperatures).
Gates  : R2 full 0.6381, cancer-only 0.5172, R5 out-of-fold 0.5865 (T = 4.86), R6 out-of-fold 0.6216,
         ECE 0.412 (T = 1) and 0.140 (T = 4.86), Brier 0.9901 / 0.8103 (paper calibration_metrics.csv).
Outputs: r2_7b_results.json, r2_7b_report.md (this folder). Figures are drawn from the JSON by
         ../manuscript/figures_new/make_fig7b_temperature_curves.py.

Not run now: fit_T_on_panda_oof(path) fits a SOURCE-cohort temperature on the PANDA out-of-fold probabilities that
the nested seed-42 Colab run will write (revision_R1/panda_oof_seed42/RetNet_bestHP_fold{k}_best_probs.csv);
run `python -I r2_7b_temperature_nll_vs_qwk.py --panda-oof <dir>` once they exist to add the leak-free rows.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from b1_common import (ANALYSIS, GRID100, GRID300, Gates, brier, e_isup, ece, ece_general, ece_paper_binning,  # noqa: E402
                       fit_T_nll, fit_T_qwk, load_tcga, log_probs, nll, patient_folds, qwk, reliability_bins,
                       temp_scale, write_json)

OUT_JSON = ANALYSIS / "r2_7b_results.json"
OUT_MD = ANALYSIS / "r2_7b_report.md"
report = []


def say(s=""):
    print(s)
    report.append(s)


# ---------------------------------------------------------------------------------------------------------------
# core helpers
# ---------------------------------------------------------------------------------------------------------------
def metrics_at(P, y, T_):
    Q = temp_scale(P, T_)
    pe = e_isup(P, T_)
    out = dict(T=float(T_), n=int(len(y)), nll=nll(P, y, T_), ece=ece(Q, y), brier=brier(Q, y), qwk_E=qwk(y, pe),
               qwk_argmax=qwk(y, Q.argmax(1)))
    if (y == 0).any():
        out["benign_to_0"] = float(np.mean(pe[y == 0] == 0))
        out["benign_to_2"] = float(np.mean(pe[y == 0] == 2))
    if (y > 0).any():
        out["cancer_mean_signed_error"] = float(np.mean(pe[y > 0] - y[y > 0]))
    return out


def fit(P, y, objective, grid):
    if objective == "qwk":
        return fit_T_qwk(P, y, grid)[0]
    return fit_T_nll(P, y, grid)[0]


def pooled_metrics(LP, pred, y):
    """Metrics of out-of-fold probabilities: LP = log-probabilities of every unit at its own fold's temperature."""
    Q = np.exp(LP)
    return dict(n=int(len(y)), nll=float(-LP[np.arange(len(y)), y].mean()), ece=ece(Q, y), brier=brier(Q, y),
                qwk_E=qwk(y, pred), qwk_argmax=qwk(y, Q.argmax(1)),
                **({"benign_to_0": float(np.mean(pred[y == 0] == 0)), "benign_to_2": float(np.mean(pred[y == 0] == 2))} if (y == 0).any() else {}),
                **({"cancer_mean_signed_error": float(np.mean(pred[y > 0] - y[y > 0]))} if (y > 0).any() else {}))


def run_oof(P, y, masks, objective, grid):
    """Fit T on each training split, apply to its held-out split, pool the held-out units."""
    LP = np.zeros_like(P)
    pred = np.zeros(len(y), int)
    Ts, per_fold = [], []
    for trm, tem in masks:
        t = fit(P[trm], y[trm], objective, grid)
        Ts.append(t)
        LP[tem] = log_probs(P[tem], t)
        pred[tem] = e_isup(P[tem], t)
        per_fold.append(metrics_at(P[tem], y[tem], t))
    covered = np.zeros(len(y), bool)
    for _, tem in masks:
        covered |= tem
    assert covered.all()
    return dict(T_folds=Ts, T_mean=float(np.mean(Ts)), T_sd=float(np.std(Ts, ddof=1)), per_fold_heldout=per_fold,
                n_folds_at_grid_bound=int(sum(t >= grid[-1] - 1e-9 or t <= grid[0] + 1e-9 for t in Ts)),
                per_fold_mean={k: float(np.mean([m[k] for m in per_fold])) for k in ["nll", "ece", "brier", "qwk_E"]},
                pooled=pooled_metrics(LP, pred, y))


def run_transfer_oof(Pc, yc, masks_c, Pb, yb, objective, grid):
    """R5 logic (ia02): cancer units decoded with the T fitted without them; benign units with the mean fold T."""
    LPc = np.zeros_like(Pc)
    predc = np.zeros(len(yc), int)
    Ts = []
    for trm, tem in masks_c:
        t = fit(Pc[trm], yc[trm], objective, grid)
        Ts.append(t)
        LPc[tem] = log_probs(Pc[tem], t)
        predc[tem] = e_isup(Pc[tem], t)
    Tm = float(np.mean(Ts))
    LP = np.concatenate([LPc, log_probs(Pb, Tm)])
    pred = np.concatenate([predc, e_isup(Pb, Tm)])
    y = np.concatenate([yc, yb])
    return dict(T_folds=Ts, T_mean=Tm, pooled_full=pooled_metrics(LP, pred, y), pooled_cancer=pooled_metrics(LPc, predc, yc),
                benign_only=metrics_at(Pb, yb, Tm))


def masks_from_units(unit_of_item, unit_folds):
    out = []
    for tr, te in unit_folds:
        out.append((np.isin(unit_of_item, tr), np.isin(unit_of_item, te)))
    return out


# ---------------------------------------------------------------------------------------------------------------
# PANDA source-cohort temperature (NOT RUN NOW -- needs the nested seed-42 out-of-fold probabilities)
# ---------------------------------------------------------------------------------------------------------------
_ID_COLS = ["slide_id", "image_id", "slide"]
_Y_COLS = ["true_isup", "label", "isup_grade", "y"]
_P_PATTERNS = ["prob_isup_{}", "prob_{}", "p{}"]


def load_panda_oof(path, prefix="RetNet_bestHP"):
    """Load PANDA out-of-fold softmax probabilities for one configuration.

    Expected layout (nested seed-42 run): <path>/<prefix>_fold{k}_best_probs.csv for k = 0..4, one row per
    held-out PANDA slide of fold k, with a slide-id column (slide_id | image_id | slide), a label column
    (true_isup | label | isup_grade | y) and six probability columns (prob_isup_0..5 | prob_0..5 | p0..p5).
    A nested_training.py JSON record <path>/<prefix>_fold{k}_best_probs.json with keys slide_ids / labels / probs is
    accepted as a fallback. Returns ids, labels, probabilities (rows sum to 1 within 1e-4) and the fold index.
    """
    path = Path(path)
    ids, ys, Ps, folds = [], [], [], []
    for k in range(5):
        fc, fj = path / f"{prefix}_fold{k}_best_probs.csv", path / f"{prefix}_fold{k}_best_probs.json"
        if fc.exists():
            with fc.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            cols = rows[0].keys()
            idc = next(c for c in _ID_COLS if c in cols)
            yc = next(c for c in _Y_COLS if c in cols)
            pat = next(p for p in _P_PATTERNS if all(p.format(i) in cols for i in range(6)))
            ids += [r[idc] for r in rows]
            ys += [int(float(r[yc])) for r in rows]
            Ps += [[float(r[pat.format(i)]) for i in range(6)] for r in rows]
            folds += [k] * len(rows)
        elif fj.exists():
            d = json.loads(fj.read_text(encoding="utf-8"))
            ids += list(d["slide_ids"])
            ys += [int(v) for v in d["labels"]]
            Ps += [list(map(float, p)) for p in d["probs"]]
            folds += [k] * len(d["labels"])
        else:
            raise FileNotFoundError(f"missing {fc.name} (or .json) in {path}")
    P = np.array(Ps, float)
    y = np.array(ys, int)
    assert P.shape[1] == 6 and np.allclose(P.sum(1), 1, atol=1e-4), "probability rows must sum to 1"
    assert len(set(ids)) == len(ids), "duplicate slide ids across folds"
    return np.array(ids), y, P, np.array(folds)


def fit_T_on_panda_oof(path, prefix="RetNet_bestHP", grid=GRID300):
    """Fit a source-cohort (PANDA, out-of-fold) temperature by NLL (grid + bounded Brent refinement) and by QWK.

    The returned temperatures use no TCGA information, so applying them to TCGA-PRAD gives a leak-free,
    zero-shot calibrated variant of R2 (replacing the test-cohort-adapted R5/R6 rows). Use together with
    evaluate_T_on_tcga(T, D) below.
    """
    ids, y, P, folds = load_panda_oof(path, prefix)
    T_nll, _ = fit_T_nll(P, y, grid)
    r = minimize_scalar(lambda t: nll(P, y, t), bounds=(float(grid[0]), float(grid[-1])), method="bounded", options={"xatol": 1e-6})
    T_q, _ = fit_T_qwk(P, y, grid)
    return dict(n=int(len(y)), prefix=prefix, T_nll_grid=T_nll, T_nll_continuous=float(r.x), T_qwk_grid=T_q,
                panda_at_T1=metrics_at(P, y, 1.0), panda_at_T_nll=metrics_at(P, y, float(r.x)), panda_at_T_qwk=metrics_at(P, y, T_q))


def evaluate_T_on_tcga(T_, D):
    return {name: metrics_at(P, y, T_) for name, (P, y) in
            {"cancer_slide": (D["P_c"], D["y_c"]), "full_slide": (D["P_f"], D["y_f"]),
             "cancer_patient": (D["pP_c"], D["py_c"]), "full_patient": (D["pP_f"], D["py_f"])}.items()}


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panda-oof", default=None, help="folder with RetNet_bestHP_fold{k}_best_probs.csv; optional")
    args = ap.parse_args()

    D = load_tcga()
    G = Gates()
    res = {}
    say("# R2-7b -- calibration-optimal vs ordinal-optimal temperature on TCGA-PRAD\n")
    say(f"Units: {len(D['y_c'])} cancer slides / {len(D['pid_c'])} cancer patients; {len(D['y_b'])} benign slides / "
        f"{len(D['pid_b'])} benign patients; full cohort {len(D['y_f'])} slides / {len(D['pid_f'])} patient-level units. "
        f"{len(set(D['pid_c']) & set(D['pid_b']))} benign patients also contribute cancer slides "
        f"({len(set(D['pid_c']) | set(D['pid_b']))} unique TCGA patients).")

    # -------------------------------- gates --------------------------------
    say("\n## Gates (reproduce known numbers through the same code paths used below)")
    r2c, r2b = e_isup(D["P_c"]), e_isup(D["P_b"])
    G.check("R2 full-cohort slide QWK", qwk(D["y_f"], np.concatenate([r2c, r2b])), 0.6381, 5e-5)
    G.check("R2 cancer-only slide QWK", qwk(D["y_c"], r2c), 0.5172, 5e-5)
    folds_c = patient_folds(D["py_c"])
    folds_f = patient_folds(D["py_f"])
    pm_c = [(np.isin(np.arange(len(D["py_c"])), tr), np.isin(np.arange(len(D["py_c"])), te)) for tr, te in folds_c]
    pm_f = [(np.isin(np.arange(len(D["py_f"])), tr), np.isin(np.arange(len(D["py_f"])), te)) for tr, te in folds_f]
    g5 = run_transfer_oof(D["pP_c"], D["py_c"], pm_c, D["pP_b"], D["py_b"], "qwk", GRID100)
    T5 = g5["T_mean"]
    G.check("R5 mean T* (100-point grid, cancer patients)", T5, 4.86, 5e-3)
    G.check("R5 out-of-fold full-cohort patient QWK", g5["pooled_full"]["qwk_E"], 0.5865, 5e-5)
    g6 = run_oof(D["pP_f"], D["py_f"], pm_f, "qwk", GRID100)
    G.check("R6 out-of-fold full-cohort patient QWK", g6["pooled"]["qwk_E"], 0.6216, 5e-5)
    G.check("ECE full slide cohort, T = 1", ece(D["P_f"], D["y_f"]), 0.412, 5e-4)
    G.check("ECE full slide cohort, T = 4.86", ece(temp_scale(D["P_f"], T5), D["y_f"]), 0.140, 5e-4)
    G.check("Brier full slide cohort, T = 1 (paper csv)", brier(D["P_f"], D["y_f"]), 0.9901, 5e-5)
    G.check("Brier full slide cohort, T = 4.86 (paper csv)", brier(temp_scale(D["P_f"], T5), D["y_f"]), 0.8103, 5e-5)
    for r in G.rows:
        say(f"- {r['status']}: {r['name']}: {r['got']:.6f} (expected {r['want']})")
    res["gates"] = G.rows
    bin_diff = [ece(D["P_f"], D["y_f"]) - ece_paper_binning(D["P_f"], D["y_f"]),
                ece(temp_scale(D["P_f"], T5), D["y_f"]) - ece_paper_binning(temp_scale(D["P_f"], T5), D["y_f"])]
    res["ece_binning_convention_difference"] = bin_diff
    say(f"- Check (non-blocking): ECE with ia02 bins (lo, hi] minus ECE with the submission script's bins [lo, hi): "
        f"T = 1 {bin_diff[0]:.2e}, T = 4.86 {bin_diff[1]:.2e}")
    if not G.all_pass():
        write_json(OUT_JSON, res)
        OUT_MD.write_text("\n".join(report), encoding="utf-8")
        raise SystemExit("gate failure -- analysis not run")
    res["T5_submitted_rule"] = T5

    # -------------------------------- curves --------------------------------
    sets = {"cancer_slide": (D["P_c"], D["y_c"]), "full_slide": (D["P_f"], D["y_f"]),
            "cancer_patient": (D["pP_c"], D["py_c"]), "full_patient": (D["pP_f"], D["py_f"])}
    res["grid"] = GRID300
    res["curves"], res["optima"], res["at"] = {}, {}, {}
    for name, (P, y) in sets.items():
        cur = {m: [] for m in ["nll", "ece", "brier", "qwk_E", "qwk_argmax"]}
        for t in GRID300:
            m = metrics_at(P, y, t)
            for k in cur:
                cur[k].append(m[k])
        cur = {k: np.array(v) for k, v in cur.items()}
        assert np.ptp(cur["qwk_argmax"]) < 1e-12, "argmax QWK must be invariant to temperature"
        i_nll, i_q, i_e, i_b = int(np.argmin(cur["nll"])), int(np.argmax(cur["qwk_E"])), int(np.argmin(cur["ece"])), int(np.argmin(cur["brier"]))
        cont = minimize_scalar(lambda t: nll(P, y, t), bounds=(0.5, 15.0), method="bounded", options={"xatol": 1e-6})
        wide = minimize_scalar(lambda t: nll(P, y, t), bounds=(0.5, 100.0), method="bounded", options={"xatol": 1e-6})
        plateau = GRID300[np.flatnonzero(cur["qwk_E"] == cur["qwk_E"].max())]
        opt = dict(T_nll=float(GRID300[i_nll]), T_nll_continuous=float(cont.x), T_nll_unbounded=float(wide.x),
                   nll_at_unbounded=float(wide.fun), T_qwk=float(GRID300[i_q]),
                   T_qwk_plateau=[float(plateau.min()), float(plateau.max())], T_qwk_plateau_npoints=int(len(plateau)),
                   T_ece=float(GRID300[i_e]), T_brier=float(GRID300[i_b]))
        res["curves"][name] = cur
        res["optima"][name] = opt
        res["at"][name] = {"T=1": metrics_at(P, y, 1.0), "T_nll": metrics_at(P, y, opt["T_nll"]),
                           "T_qwk": metrics_at(P, y, opt["T_qwk"]), "T_ece": metrics_at(P, y, opt["T_ece"]),
                           "T=4.86 (submitted R5)": metrics_at(P, y, T5)}

    say("\n## 1. In-sample optima (test-cohort-adapted: fitted and evaluated on the same TCGA units)")
    say("| set | T_NLL* (grid / continuous in [0.5, 15]) | T_NLL* unconstrained ([0.5, 100]) | T_ECE* | T_Brier* | T_QWK* (first max) | T_QWK* plateau |")
    say("|---|---|---|---|---|---|---|")
    for name, o in res["optima"].items():
        say(f"| {name} | {o['T_nll']:.3f} / {o['T_nll_continuous']:.3f} | {o['T_nll_unbounded']:.3f} (NLL {o['nll_at_unbounded']:.4f}) | {o['T_ece']:.3f} | {o['T_brier']:.3f} | {o['T_qwk']:.3f} | "
            f"[{o['T_qwk_plateau'][0]:.3f}, {o['T_qwk_plateau'][1]:.3f}] ({o['T_qwk_plateau_npoints']} grid pts) |")
    say("\nMetrics at the three temperatures (in-sample):")
    say("| set | T | NLL | ECE | Brier | QWK E[ISUP] | QWK argmax | benign->0 | benign->2 | cancer signed error |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for name in sets:
        for lab in ["T=1", "T_nll", "T_qwk", "T=4.86 (submitted R5)"]:
            m = res["at"][name][lab]
            say(f"| {name} | {lab} = {m['T']:.3f} | {m['nll']:.4f} | {m['ece']:.4f} | {m['brier']:.4f} | {m['qwk_E']:.4f} | {m['qwk_argmax']:.4f} | "
                f"{m.get('benign_to_0', float('nan')):.3f} | {m.get('benign_to_2', float('nan')):.3f} | {m.get('cancer_mean_signed_error', float('nan')):+.3f} |")

    # -------------------------------- out-of-fold --------------------------------
    u_c = np.searchsorted(D["pid_c"], D["pat_c"])
    u_b = np.searchsorted(D["pid_b"], D["pat_b"])
    assert (D["pid_c"][u_c] == D["pat_c"]).all() and (D["pid_b"][u_b] == D["pat_b"]).all()
    unit_full = np.concatenate([u_c, len(D["pid_c"]) + u_b])
    masks = {"cancer_slide": masks_from_units(u_c, folds_c), "full_slide": masks_from_units(unit_full, folds_f),
             "cancer_patient": pm_c, "full_patient": pm_f}
    res["oof"] = {}
    for name, (P, y) in sets.items():
        res["oof"][name] = {obj: run_oof(P, y, masks[name], obj, GRID300) for obj in ["nll", "qwk"]}
    say("\n## 2. In-sample vs out-of-fold (5-fold stratified patient CV, StratifiedKFold(5, shuffle, random_state=42) as ia02)")
    say("| set | objective | T* in-sample | per-fold T* (OOF) | in-sample NLL / ECE / Brier / QWK | OOF pooled NLL / ECE / Brier / QWK | mean held-out-fold QWK |")
    say("|---|---|---|---|---|---|---|")
    for name in sets:
        for obj in ["nll", "qwk"]:
            ins = res["at"][name]["T_nll" if obj == "nll" else "T_qwk"]
            o = res["oof"][name][obj]
            pl = o["pooled"]
            say(f"| {name} | {obj.upper()} | {ins['T']:.3f} | {np.round(o['T_folds'], 3).tolist()} (mean {o['T_mean']:.3f} +/- {o['T_sd']:.3f}; {o['n_folds_at_grid_bound']} at grid bound) | "
                f"{ins['nll']:.4f} / {ins['ece']:.4f} / {ins['brier']:.4f} / {ins['qwk_E']:.4f} | "
                f"{pl['nll']:.4f} / {pl['ece']:.4f} / {pl['brier']:.4f} / {pl['qwk_E']:.4f} | {o['per_fold_mean']['qwk_E']:.4f} |")

    # -------------------------------- transfer (R5 situation) --------------------------------
    res["transfer"] = {}
    for level, (Pc, yc, Pb, yb, Pf, yf, mc) in {
            "slide": (D["P_c"], D["y_c"], D["P_b"], D["y_b"], D["P_f"], D["y_f"], masks["cancer_slide"]),
            "patient": (D["pP_c"], D["py_c"], D["pP_b"], D["py_b"], D["pP_f"], D["py_f"], pm_c)}.items():
        for obj in ["nll", "qwk"]:
            T_in = res["optima"][f"cancer_{level}"]["T_nll" if obj == "nll" else "T_qwk"]
            res["transfer"][f"{level}/{obj}"] = dict(in_sample_T=T_in, in_sample_full=metrics_at(Pf, yf, T_in),
                                                     in_sample_benign=metrics_at(Pb, yb, T_in),
                                                     oof=run_transfer_oof(Pc, yc, mc, Pb, yb, obj, GRID300))
    say("\n## 3. Transfer: T fitted on the cancer-only cohort, evaluated on the full cohort (the submitted R5 situation)")
    say("| level | objective | T (in-sample fit) | full-cohort NLL / ECE / Brier / QWK | benign->0 / ->2 | OOF fold T* | OOF full-cohort NLL / ECE / Brier / QWK | OOF benign->0 / ->2 |")
    say("|---|---|---|---|---|---|---|---|")
    for key, t in res["transfer"].items():
        a, o = t["in_sample_full"], t["oof"]["pooled_full"]
        say(f"| {key.split('/')[0]} | {key.split('/')[1].upper()} | {t['in_sample_T']:.3f} | {a['nll']:.4f} / {a['ece']:.4f} / {a['brier']:.4f} / {a['qwk_E']:.4f} | "
            f"{a['benign_to_0']:.3f} / {a['benign_to_2']:.3f} | {np.round(t['oof']['T_folds'], 3).tolist()} | "
            f"{o['nll']:.4f} / {o['ece']:.4f} / {o['brier']:.4f} / {o['qwk_E']:.4f} | {o['benign_to_0']:.3f} / {o['benign_to_2']:.3f} |")
    full1 = res["at"]["full_slide"]["T=1"]
    say(f"Reference, full slide cohort at T = 1: NLL {full1['nll']:.4f}, ECE {full1['ece']:.4f}, Brier {full1['brier']:.4f}, QWK {full1['qwk_E']:.4f}, "
        f"benign->0 {full1['benign_to_0']:.3f}.")

    # -------------------------------- ECE sensitivity (R2-17) --------------------------------
    res["ece_sensitivity"] = {}
    say("\n## 4. ECE sensitivity to the binning (reviewer #2 comment 17), slide level")
    say("| set | T | 5 width | 10 width | 15 width | 20 width | 5 mass | 10 mass | 15 mass | 20 mass |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for name in ["cancer_slide", "full_slide"]:
        P, y = sets[name]
        for lab, t in [("T=1", 1.0), ("T_nll", res["optima"][name]["T_nll"]), ("T_qwk", res["optima"][name]["T_qwk"]), ("T=4.86", T5)]:
            Q = temp_scale(P, t)
            row = {f"{b}_{s}": ece_general(Q, y, b, s) for s in ["width", "mass"] for b in [5, 10, 15, 20]}
            res["ece_sensitivity"][f"{name}/{lab}"] = dict(T=t, **row)
            say(f"| {name} | {lab} = {t:.3f} | " + " | ".join(f"{row[f'{b}_{s}']:.4f}" for s in ["width", "mass"] for b in [5, 10, 15, 20]) + " |")

    # -------------------------------- group-aware CV sensitivity --------------------------------
    sgk = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    gfolds = list(sgk.split(np.zeros(len(D["py_f"])), D["py_f"], groups=D["pid_f"]))
    gm = [(np.isin(np.arange(len(D["py_f"])), tr), np.isin(np.arange(len(D["py_f"])), te)) for tr, te in gfolds]
    for tr, te in gfolds:
        assert not (set(D["pid_f"][tr]) & set(D["pid_f"][te]))
    res["group_cv_sensitivity"] = {obj: run_oof(D["pP_f"], D["py_f"], gm, obj, GRID300) for obj in ["nll", "qwk"]}
    say("\n## 5. Sensitivity: group-aware folds for the full cohort (StratifiedGroupKFold by TCGA patient id, so a patient's "
        "benign and cancer units never fall in different folds)")
    for obj in ["nll", "qwk"]:
        a, b = res["oof"]["full_patient"][obj], res["group_cv_sensitivity"][obj]
        say(f"- {obj.upper()} objective, patient level: ia02 folds -> fold T* {np.round(a['T_folds'], 3).tolist()}, pooled OOF QWK {a['pooled']['qwk_E']:.4f}, "
            f"NLL {a['pooled']['nll']:.4f}; group folds -> fold T* {np.round(b['T_folds'], 3).tolist()}, pooled OOF QWK {b['pooled']['qwk_E']:.4f}, NLL {b['pooled']['nll']:.4f}")

    # -------------------------------- reliability data for Fig 7c --------------------------------
    res["reliability"] = {}
    for name in ["cancer_slide", "full_slide"]:
        P, y = sets[name]
        for lab, t in [("T=1", 1.0), ("T_nll", res["optima"][name]["T_nll"]), ("T_qwk", res["optima"][name]["T_qwk"])]:
            Q = temp_scale(P, t)
            res["reliability"][f"{name}/{lab}"] = dict(T=t, bins=reliability_bins(Q, y), metrics=metrics_at(P, y, t))

    # -------------------------------- headline --------------------------------
    say("\n## 6. Headline")
    for name in sets:
        o, a = res["optima"][name], res["at"][name]
        say(f"- {name}: T_NLL* = {o['T_nll']:.3f} (continuous {o['T_nll_continuous']:.3f}) vs T_QWK* = {o['T_qwk']:.3f} "
            f"(plateau {o['T_qwk_plateau'][0]:.3f}-{o['T_qwk_plateau'][1]:.3f}); QWK at T_NLL* = {a['T_nll']['qwk_E']:.4f} vs at T_QWK* = {a['T_qwk']['qwk_E']:.4f} "
            f"vs T = 1 {a['T=1']['qwk_E']:.4f}; NLL at T_QWK* = {a['T_qwk']['nll']:.4f} vs at T_NLL* = {a['T_nll']['nll']:.4f}; "
            f"ECE at T_NLL* = {a['T_nll']['ece']:.4f}, at T_QWK* = {a['T_qwk']['ece']:.4f}")
    say("- Argmax-decoded QWK is identical at every temperature (temperature scaling preserves the arg-max), so all of the "
        "QWK movement comes from the expected-value rounding rule; calibration (NLL/ECE) and ordinal agreement are separate axes.")

    # -------------------------------- PANDA source temperature --------------------------------
    if args.panda_oof:
        src = fit_T_on_panda_oof(args.panda_oof)
        res["panda_source_T"] = dict(fit=src, tcga_at_T_nll=evaluate_T_on_tcga(src["T_nll_continuous"], D),
                                     tcga_at_T_qwk=evaluate_T_on_tcga(src["T_qwk_grid"], D))
        say(f"\n## 7. Source-cohort (PANDA out-of-fold) temperature: T_NLL = {src['T_nll_continuous']:.3f}, T_QWK = {src['T_qwk_grid']:.3f} (n = {src['n']})")
        for lab in ["tcga_at_T_nll", "tcga_at_T_qwk"]:
            for k, m in res["panda_source_T"][lab].items():
                say(f"- {lab} {k}: NLL {m['nll']:.4f} ECE {m['ece']:.4f} Brier {m['brier']:.4f} QWK {m['qwk_E']:.4f}")
    else:
        res["panda_source_T"] = "pending: run with --panda-oof <dir> once the Colab run writes RetNet_bestHP_fold{k}_best_probs.csv"
        say("\n## 7. Source-cohort (PANDA out-of-fold) temperature: PENDING (fit_T_on_panda_oof defined, not run; no PANDA probabilities exist yet)")

    write_json(OUT_JSON, res)
    OUT_MD.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON.name} + {OUT_MD.name}")


if __name__ == "__main__":
    main()
