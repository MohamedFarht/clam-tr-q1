"""r2_13b_detection_then_grading.py -- reviewer #2 minor comment 13 (gap R2-13b) (NCA R1, 2026-10-30).

Question 1 (detection): how well does the PANDA-trained RetNet-bestHP / UNI v1 ensemble separate benign from cancer on
TCGA-PRAD when benign-vs-cancer is treated as a separate detection problem?
Question 2 (detection-then-grading): if a stage-1 benign gate "benign if P(ISUP 0) >= t" is followed by stage-2 grading
of the remaining slides, how does QWK move with t?  t is swept on the TEST cohort, so every number in Q2 is a
test-adapted SENSITIVITY analysis, not a zero-shot result. The leak-free version needs a threshold fixed on PANDA
out-of-fold probabilities (threshold_from_panda_oof, defined below, not run now).

Units: 544 slides (426 cancer DX + 118 benign TS) and 498 patient-level units (380 cancer patients + 118 benign
patients; patient probability = mean of slide probabilities). 103 of the 118 benign patients also contribute cancer
slides (395 unique TCGA patients), so patient-cluster bootstrap intervals (resampling the 395 unique patients with all
their units) are reported next to the plain slide / unit bootstrap (B = 2000, numpy default_rng(42)).
Scores: P(ISUP 0) [higher = benign], 1 - P(ISUP 0), E[ISUP] = sum_k k p_k, top-1 minus top-2 probability margin and the
top-1 probability [higher = cancer]. AUROC: sklearn roc_auc_score; PR-AUC: sklearn average_precision_score (step-wise
average precision), reported with cancer as the positive class and with benign as the positive class.
Two-stage rule: stage 1 benign if P(ISUP 0) >= t; stage 2 on the rest either (A) the primary R2 decoding E[ISUP] over all
six classes (can still return ISUP 0) or (B) cancer-conditional grading round(sum_{k>=1} k p_k / sum_{k>=1} p_k) in 1..5.
Gates: R2 full 0.6381, cancer-only 0.5172, matched-20 0.5642 (mean of 20 random benign draws, seeds 1..20 as ia02), and
the two-stage rule A with no stage-1 gate reproduces R2 exactly.
Outputs: r2_13b_results.json, r2_13b_report.md (this folder).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve  # noqa: E402

from b1_common import (ANALYSIS, CLS, Gates, cluster_index_lists, e_isup, load_tcga, pct_ci, qwk,  # noqa: E402
                       random20_indices, random20_qwk, write_json)

OUT_JSON = ANALYSIS / "r2_13b_results.json"
OUT_MD = ANALYSIS / "r2_13b_report.md"
B = 2000
report = []


def say(s=""):
    print(s)
    report.append(s)


def scores(P):
    srt = np.sort(P, 1)
    return {"P(ISUP 0)": P[:, 0], "1 - P(ISUP 0)": 1 - P[:, 0], "E[ISUP]": (P * CLS).sum(1),
            "top-1 margin": srt[:, -1] - srt[:, -2], "top-1 probability": srt[:, -1]}


BENIGN_ORIENTED = {"P(ISUP 0)"}


def det_metrics(cancer, s, name):
    """AUROC of the score in its stated orientation; AP with cancer positive and with benign positive."""
    s_c = -s if name in BENIGN_ORIENTED else s          # cancer-oriented version of the score
    return dict(auroc=float(roc_auc_score(cancer, s_c)),
                ap_cancer=float(average_precision_score(cancer, s_c)),
                ap_benign=float(average_precision_score(1 - cancer, -s_c)))


def cond_grade(P):
    """Cancer-conditional expected grade over ISUP 1..5, rounded (numpy half-even) and clipped to 1..5."""
    q = P[:, 1:] / np.clip(P[:, 1:].sum(1, keepdims=True), 1e-12, None)
    return np.clip(np.round((q * np.arange(1, 6)).sum(1)).astype(int), 1, 5)


def two_stage(P, t, variant):
    stage2 = e_isup(P) if variant == "A" else cond_grade(P)
    return np.where(P[:, 0] >= t, 0, stage2)


def eval_two_stage(D, t, variant, r20):
    pc, pb = two_stage(D["P_c"], t, variant), two_stage(D["P_b"], t, variant)
    m20 = np.array([qwk(np.concatenate([D["y_c"], D["y_b"][i]]), np.concatenate([pc, pb[i]])) for i in r20])
    return dict(t=float(t), full=qwk(D["y_f"], np.concatenate([pc, pb])), cancer_only=qwk(D["y_c"], pc),
                matched20_mean=float(m20.mean()), matched20_sd1=float(m20.std(ddof=1)),
                benign_to_0=float(np.mean(pb == 0)), cancer_to_0=float(np.mean(pc == 0)),
                n_stage1_benign=int((D["P_c"][:, 0] >= t).sum() + (D["P_b"][:, 0] >= t).sum()))


# ---------------------------------------------------------------------------------------------------------------
# leak-free threshold from PANDA (NOT RUN NOW)
# ---------------------------------------------------------------------------------------------------------------
def threshold_from_panda_oof(path, prefix="RetNet_bestHP"):
    """Fix the stage-1 benign threshold on PANDA out-of-fold probabilities (no TCGA information).

    Reads <path>/<prefix>_fold{k}_best_probs.csv (k = 0..4; format documented in
    r2_7b_temperature_nll_vs_qwk.load_panda_oof) and returns
      t_youden  : Youden-optimal threshold on P(ISUP 0) for benign-vs-cancer on PANDA OOF (benign positive),
      t_qwk_A/B : the threshold that maximises PANDA OOF QWK of two-stage rule A / B on a 0.00..1.00 grid,
    plus the PANDA OOF detection AUROC. Apply with eval_two_stage(D, t, variant, random20_indices(118)).
    """
    from r2_7b_temperature_nll_vs_qwk import load_panda_oof
    ids, y, P, folds = load_panda_oof(path, prefix)
    benign = (y == 0).astype(int)
    fpr, tpr, thr = roc_curve(benign, P[:, 0])
    j = int(np.argmax(tpr - fpr))
    grid = np.round(np.linspace(0, 1, 101), 2)
    qa = [qwk(y, two_stage(P, t, "A")) for t in grid]
    qb = [qwk(y, two_stage(P, t, "B")) for t in grid]
    return dict(n=int(len(y)), auroc_benign=float(roc_auc_score(benign, P[:, 0])), t_youden=float(thr[j]),
                sens_benign=float(tpr[j]), spec_benign=float(1 - fpr[j]),
                t_qwk_A=float(grid[int(np.argmax(qa))]), t_qwk_B=float(grid[int(np.argmax(qb))]),
                panda_qwk_A_max=float(max(qa)), panda_qwk_B_max=float(max(qb)))


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panda-oof", default=None, help="folder with RetNet_bestHP_fold{k}_best_probs.csv; optional")
    args = ap.parse_args()
    D = load_tcga()
    G = Gates()
    res = {}
    say("# R2-13b -- benign-vs-cancer detection and a detection-then-grading rule on TCGA-PRAD\n")

    # -------------------------------- gates --------------------------------
    r2c, r2b = e_isup(D["P_c"]), e_isup(D["P_b"])
    G.check("R2 full-cohort slide QWK", qwk(D["y_f"], np.concatenate([r2c, r2b])), 0.6381, 5e-5)
    G.check("R2 cancer-only slide QWK", qwk(D["y_c"], r2c), 0.5172, 5e-5)
    m20 = random20_qwk(D["y_c"], r2c, D["y_b"], r2b)
    G.check("R2 matched-20 mean QWK (20 seeds)", m20.mean(), 0.5642, 5e-5)
    r20 = random20_indices(len(D["y_b"]))
    nogate = eval_two_stage(D, np.inf, "A", r20)
    G.check("two-stage rule A without a stage-1 gate == R2 (full cohort)", nogate["full"], 0.6381, 5e-5)
    G.check("two-stage rule A without a stage-1 gate == R2 (matched-20)", nogate["matched20_mean"], 0.5642, 5e-5)
    res["gates"] = G.rows
    say("## Gates")
    for r in G.rows:
        say(f"- {r['status']}: {r['name']}: {r['got']:.6f} (expected {r['want']})")
    if not G.all_pass():
        write_json(OUT_JSON, res)
        OUT_MD.write_text("\n".join(report), encoding="utf-8")
        raise SystemExit("gate failure -- analysis not run")

    # -------------------------------- detection --------------------------------
    cancer_s = (D["y_f"] > 0).astype(int)
    cancer_p = (D["py_f"] > 0).astype(int)
    S_s, S_p = scores(D["P_f"]), scores(D["pP_f"])
    rng = np.random.default_rng(42)
    boot = {"slide/slide-bootstrap": [rng.integers(0, len(cancer_s), len(cancer_s)) for _ in range(B)],
            "slide/patient-cluster-bootstrap": cluster_index_lists(D["pat_f"], B, rng),
            "patient/unit-bootstrap": [rng.integers(0, len(cancer_p), len(cancer_p)) for _ in range(B)],
            "patient/patient-cluster-bootstrap": cluster_index_lists(D["pid_f"], B, rng)}
    res["detection"] = {}
    for level, (cancer, S) in {"slide": (cancer_s, S_s), "patient": (cancer_p, S_p)}.items():
        for name, s in S.items():
            point = det_metrics(cancer, s, name)
            ent = dict(point=point, n=int(len(cancer)), n_cancer=int(cancer.sum()), n_benign=int((1 - cancer).sum()),
                       orientation="higher = benign" if name in BENIGN_ORIENTED else "higher = cancer")
            for scheme, idx in boot.items():
                if not scheme.startswith(level):
                    continue
                reps = [det_metrics(cancer[i], s[i], name) for i in idx]
                ent[scheme.split("/")[1]] = {k: pct_ci([r[k] for r in reps]) for k in ["auroc", "ap_cancer", "ap_benign"]}
            # Youden (test-adapted); for the benign-oriented score the operating point is "benign if score >= thr"
            s_c = -s if name in BENIGN_ORIENTED else s
            fpr, tpr, thr = roc_curve(cancer, s_c)
            j = int(np.argmax(tpr - fpr))
            ent["youden_test_adapted"] = dict(threshold=float(-thr[j]) if name in BENIGN_ORIENTED else float(thr[j]),
                                              rule=("benign if P(ISUP 0) >= threshold" if name in BENIGN_ORIENTED else "cancer if score >= threshold"),
                                              sensitivity_cancer=float(tpr[j]), specificity_benign=float(1 - fpr[j]), J=float(tpr[j] - fpr[j]))
            ent["roc_curve"] = dict(fpr=fpr, tpr=tpr, threshold_cancer_oriented=np.where(np.isfinite(thr), thr, np.nan))
            res["detection"][f"{level}/{name}"] = ent
    say("\n## 1. Detection: benign (ISUP 0) vs cancer (ISUP 1-5)")
    say("AUROC is orientation-free once the score is oriented; 'AP cancer' / 'AP benign' = average precision with that class positive "
        "(prevalence: cancer 426/544 = 0.783 slides, 380/498 = 0.763 units; benign 0.217 / 0.237).")
    say("| level | score | AUROC | 95% CI (plain bootstrap) | 95% CI (patient-cluster) | AP cancer [cluster CI] | AP benign [cluster CI] |")
    say("|---|---|---|---|---|---|---|")
    for key, e in res["detection"].items():
        lvl = key.split("/")[0]
        plain = e["slide-bootstrap" if lvl == "slide" else "unit-bootstrap"]
        cl = e["patient-cluster-bootstrap"]
        say(f"| {lvl} | {key.split('/', 1)[1]} | {e['point']['auroc']:.4f} | [{plain['auroc'][0]:.4f}, {plain['auroc'][1]:.4f}] | "
            f"[{cl['auroc'][0]:.4f}, {cl['auroc'][1]:.4f}] | {e['point']['ap_cancer']:.4f} [{cl['ap_cancer'][0]:.4f}, {cl['ap_cancer'][1]:.4f}] | "
            f"{e['point']['ap_benign']:.4f} [{cl['ap_benign'][0]:.4f}, {cl['ap_benign'][1]:.4f}] |")

    say("\n## 2. Operating points")
    say("Youden-optimal thresholds are chosen ON TCGA (test-adapted; optimistic by construction):")
    say("| level | score | rule | threshold | sensitivity (cancer) | specificity (benign) | J |")
    say("|---|---|---|---|---|---|---|")
    for key, e in res["detection"].items():
        y_ = e["youden_test_adapted"]
        say(f"| {key.split('/')[0]} | {key.split('/', 1)[1]} | {y_['rule']} | {y_['threshold']:.4f} | {y_['sensitivity_cancer']:.4f} | {y_['specificity_benign']:.4f} | {y_['J']:.4f} |")
    res["fixed_operating_points"] = {}
    for lvl, (P, y) in {"slide": (D["P_f"], D["y_f"]), "patient": (D["pP_f"], D["py_f"])}.items():
        for rule, pred in {"argmax (R1): benign iff argmax = 0": P.argmax(1), "E[ISUP] (R2): benign iff round(E[ISUP]) = 0": e_isup(P)}.items():
            sens = float(np.mean(pred[y > 0] != 0))
            spec = float(np.mean(pred[y == 0] == 0))
            res["fixed_operating_points"][f"{lvl}/{rule}"] = dict(sensitivity_cancer=sens, specificity_benign=spec,
                                                                   n_benign_correct=int((pred[y == 0] == 0).sum()), n_benign=int((y == 0).sum()),
                                                                   n_cancer_called_benign=int((pred[y > 0] == 0).sum()))
    say("\nImplicit operating points of the paper's decoding rules (no threshold tuning):")
    say("| level | rule | sensitivity (cancer) | specificity (benign) | benign correct | cancer called benign |")
    say("|---|---|---|---|---|---|")
    for key, v in res["fixed_operating_points"].items():
        say(f"| {key.split('/')[0]} | {key.split('/', 1)[1]} | {v['sensitivity_cancer']:.4f} | {v['specificity_benign']:.4f} | "
            f"{v['n_benign_correct']}/{v['n_benign']} | {v['n_cancer_called_benign']} |")

    # -------------------------------- paired-patient subset --------------------------------
    both = sorted(set(D["pid_c"]) & set(D["pid_b"]))
    ic = np.searchsorted(D["pid_c"], both)
    ib = np.searchsorted(D["pid_b"], both)
    p0c, p0b = D["pP_c"][ic, 0], D["pP_b"][ib, 0]
    sub_y = np.concatenate([np.ones(len(both), int), np.zeros(len(both), int)])
    sub_s = np.concatenate([-p0c, -p0b])
    res["paired_patients"] = dict(n_patients=len(both), within_patient_concordance=float(np.mean(p0b > p0c)),
                                  ties=int(np.sum(p0b == p0c)), auroc_subset=float(roc_auc_score(sub_y, sub_s)),
                                  median_P0_benign_slide=float(np.median(p0b)), median_P0_cancer_unit=float(np.median(p0c)))
    pp = res["paired_patients"]
    say(f"\n## 3. Paired-patient subset ({pp['n_patients']} patients with both a benign Tissue Slide and cancer Diagnostic Slide(s))")
    say(f"- Within-patient concordance P(P(ISUP 0) of the benign TS slide > P(ISUP 0) of the same patient's cancer unit) = {pp['within_patient_concordance']:.4f}; "
        f"AUROC on the {2 * pp['n_patients']} subset units = {pp['auroc_subset']:.4f}; median P(ISUP 0): benign {pp['median_P0_benign_slide']:.4f} vs cancer {pp['median_P0_cancer_unit']:.4f}.")
    say("- Patient identity is held fixed here, but specimen type (frozen TS vs FFPE DX) still differs between the two units, so this does not isolate biology from preparation.")

    # -------------------------------- two-stage rule --------------------------------
    grid = np.round(np.linspace(0, 1, 101), 2)
    t_y = res["detection"]["slide/P(ISUP 0)"]["youden_test_adapted"]["threshold"]
    res["two_stage"] = {}
    for variant in ["A", "B"]:
        curve = [eval_two_stage(D, t, variant, r20) for t in grid]
        special = {"no stage-1 gate": eval_two_stage(D, np.inf, variant, r20), "t = 0.5": eval_two_stage(D, 0.5, variant, r20),
                   "t = Youden (test-adapted)": eval_two_stage(D, t_y, variant, r20)}
        best_full = max(curve, key=lambda r: r["full"])
        best_m20 = max(curve, key=lambda r: r["matched20_mean"])
        special["t = argmax full-cohort QWK (test-adapted)"] = best_full
        special["t = argmax matched-20 QWK (test-adapted)"] = best_m20
        res["two_stage"][variant] = dict(curve=curve, special=special)
    say("\n## 4. Detection-then-grading rule (SENSITIVITY ANALYSIS: every threshold below is chosen on the TCGA test cohort)")
    say("Variant A: stage 2 = R2 E[ISUP] over six classes; Variant B: stage 2 = cancer-conditional expected grade (ISUP 1-5).")
    say("| variant | threshold | t | full QWK | matched-20 QWK (mean +/- SD ddof=1) | cancer-only QWK | benign->0 | cancer->0 |")
    say("|---|---|---|---|---|---|---|---|")
    for variant in ["A", "B"]:
        for lab, r in res["two_stage"][variant]["special"].items():
            say(f"| {variant} | {lab} | {r['t']:.4f} | {r['full']:.4f} | {r['matched20_mean']:.4f} +/- {r['matched20_sd1']:.4f} | {r['cancer_only']:.4f} | "
                f"{r['benign_to_0']:.3f} | {r['cancer_to_0']:.3f} |")
    say("Full curves (t = 0.00 ... 1.00, step 0.01) are in r2_13b_results.json -> two_stage -> {A,B} -> curve.")

    if args.panda_oof:
        th = threshold_from_panda_oof(args.panda_oof)
        res["panda_threshold"] = dict(fit=th, tcga_A=eval_two_stage(D, th["t_youden"], "A", r20), tcga_B=eval_two_stage(D, th["t_youden"], "B", r20),
                                      tcga_A_qwkt=eval_two_stage(D, th["t_qwk_A"], "A", r20), tcga_B_qwkt=eval_two_stage(D, th["t_qwk_B"], "B", r20))
        say(f"\n## 5. Leak-free threshold from PANDA OOF: t_Youden = {th['t_youden']:.4f}; TCGA results in JSON")
    else:
        res["panda_threshold"] = "pending: run with --panda-oof <dir> once the Colab run writes RetNet_bestHP_fold{k}_best_probs.csv"
        say("\n## 5. Leak-free threshold from PANDA out-of-fold probabilities: PENDING (threshold_from_panda_oof defined, not run)")

    write_json(OUT_JSON, res)
    OUT_MD.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON.name} + {OUT_MD.name}")


if __name__ == "__main__":
    main()
