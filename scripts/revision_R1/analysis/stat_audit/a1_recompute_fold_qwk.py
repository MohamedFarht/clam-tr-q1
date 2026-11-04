"""a1_recompute_fold_qwk.py -- independent statistical audit (NCA R1, NCAA-D-26-03151).

Recomputes the fold-level QWK of every nested fold run (3 seeds x 2 encoders x 6 aggregators x 5 folds = 180)
and of the 60 submitted-protocol (v20, seed 42) bestHP fold runs directly from the per-fold prediction JSONs.
Independent of the project's analysis modules (no import from ../*.py); QWK is computed with an own
confusion-matrix implementation and cross-checked against sklearn.

Gates / checks recorded (not silently skipped):
  * identical sorted slide-ID sets AND identical labels per fold across all 36 nested (seed, encoder, aggregator)
    runs and the 12 v20 runs (cross-protocol);
  * stored 'predictions' == argmax(probs) (nested files); probabilities finite and rows summing to 1 within 1e-4;
  * recomputed QWK vs the stored 'outer_qwk_at_selected' field;
  * v20_final_summary.json 'fold_qwks' lists: which fold each list position corresponds to (matched by value).

Output: stat_audit/a1_fold_qwk.json  (written after every seed so a cut-off loses at most one seed).
Read-only on Drive; opens named files only.  Run:  python -P a1_recompute_fold_qwk.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

sys.stdout.reconfigure(encoding="utf-8")
DRIVE = Path("G:/My Drive/CLAM_TR_Results")
NESTED = DRIVE / "revision_R1"
V20 = DRIVE / "v20_fullscale"
OUT = Path(__file__).resolve().parent / "a1_fold_qwk.json"
SEEDS = [42, 43, 44]
ENC = ["UNI", "UNI2-h"]
AGG = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
K = 5
NC = 6


def qwk_own(y, p):
    """Quadratic weighted kappa from the confusion matrix (labels 0..5 fixed)."""
    y = np.asarray(y, int)
    p = np.asarray(p, int)
    O = np.zeros((NC, NC), float)
    np.add.at(O, (y, p), 1.0)
    n = O.sum()
    i, j = np.meshgrid(np.arange(NC), np.arange(NC), indexing="ij")
    W = (i - j) ** 2 / (NC - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / n
    return float(1.0 - (W * O).sum() / (W * E).sum())


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


state = {
    "description": "independent recomputation of fold-level QWK from per-fold prediction JSONs",
    "nested": {},          # nested[seed][enc][agg] = [qwk fold0..4]
    "nested_stored_outer_qwk_at_selected": {},
    "nested_legacy_max_over_epochs": {},
    "nested_selected_epoch": {},
    "nested_n_epochs_run": {},
    "nested_fp32_fallback_outer_selected": {},
    "inner_split": {},     # inner_split[seed][enc][fold] (from ABMIL file)
    "fold_n_test": {},
    "fold_label_counts": {},
    "checks": {"max_abs_own_vs_sklearn": 0.0, "max_abs_recomputed_vs_stored": 0.0,
               "pred_argmax_mismatch_total": 0, "nonfinite_prob_rows_total": 0,
               "max_abs_rowsum_minus_1": 0.0, "files_read": 0, "slide_set_label_identity": None},
    "v20": {},
    "v20_summary_fold_qwks": {},
    "v20_summary_position_to_fold": {},
}
ref = {}   # fold -> (sorted ids, labels in that order)


def check_and_ref(f, ids, labels, tag):
    o = np.argsort(ids)
    ids_s, y_s = ids[o], labels[o]
    if f not in ref:
        ref[f] = (ids_s, y_s)
        state["fold_n_test"][str(f)] = int(ids_s.size)
        state["fold_label_counts"][str(f)] = np.bincount(y_s, minlength=NC).tolist()
    assert ids_s.size == np.unique(ids_s).size, f"duplicate slide ids in {tag}"
    assert np.array_equal(ref[f][0], ids_s), f"slide set differs: {tag}"
    assert np.array_equal(ref[f][1], y_s), f"labels differ: {tag}"
    return o


def save():
    OUT.write_text(json.dumps(state, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- nested runs
for seed in SEEDS:
    for enc in ENC:
        for agg in AGG:
            for f in range(K):
                p = NESTED / f"seed{seed}_nested" / enc / "predictions" / f"{agg}_bestHP_fold{f}_predictions.json"
                d = load_json(p)
                state["checks"]["files_read"] += 1
                ids = np.array(d["slide_ids"])
                y = np.array(d["labels"], int)
                pr = np.array(d["predictions"], int)
                P = np.array(d["probs"], float)
                tag = f"seed{seed}/{enc}/{agg}/fold{f}"
                assert int(d["fold"]) == f and int(d["seed"]) == seed, f"fold/seed field mismatch {tag}"
                assert ids.size == y.size == pr.size == P.shape[0] and P.shape[1] == NC, f"shape {tag}"
                check_and_ref(f, ids, y, tag)
                fin = np.isfinite(P).all(1)
                state["checks"]["nonfinite_prob_rows_total"] += int((~fin).sum())
                state["checks"]["max_abs_rowsum_minus_1"] = max(state["checks"]["max_abs_rowsum_minus_1"],
                                                                float(np.abs(P[fin].sum(1) - 1).max()))
                state["checks"]["pred_argmax_mismatch_total"] += int((P.argmax(1) != pr).sum())
                q = qwk_own(y, pr)
                qs = float(cohen_kappa_score(y, pr, weights="quadratic", labels=list(range(NC))))
                state["checks"]["max_abs_own_vs_sklearn"] = max(state["checks"]["max_abs_own_vs_sklearn"], abs(q - qs))
                stored = float(d["outer_qwk_at_selected"])
                state["checks"]["max_abs_recomputed_vs_stored"] = max(state["checks"]["max_abs_recomputed_vs_stored"], abs(q - stored))
                for key, val in [("nested", q), ("nested_stored_outer_qwk_at_selected", stored),
                                 ("nested_legacy_max_over_epochs", float(d["outer_qwk_max_over_epochs"])),
                                 ("nested_selected_epoch", int(d["selected_epoch"])),
                                 ("nested_n_epochs_run", int(d["n_epochs_run"])),
                                 ("nested_fp32_fallback_outer_selected", d.get("n_fp32_fallback_outer_selected"))]:
                    state[key].setdefault(str(seed), {}).setdefault(enc, {}).setdefault(agg, [None] * K)[f] = val
                if agg == "ABMIL":
                    state["inner_split"].setdefault(str(seed), {}).setdefault(enc, {})[str(f)] = d.get("inner_split")
                del d, ids, y, pr, P
            print(f"seed {seed} {enc} {agg}: " + ", ".join(f"{x:.6f}" for x in state["nested"][str(seed)][enc][agg]), flush=True)
        save()

# ---------------------------------------------------------------- submitted protocol (v20, seed 42)
for enc in ENC:
    for agg in AGG:
        for f in range(K):
            p = V20 / enc / "predictions" / f"{agg}_bestHP_fold{f}_predictions.json"
            d = load_json(p)
            state["checks"]["files_read"] += 1
            ids = np.array(d["slide_ids"])
            y = np.array(d["labels"], int)
            pr = np.array(d["predictions"], int)
            check_and_ref(f, ids, y, f"v20/{enc}/{agg}/fold{f}")
            state["v20"].setdefault(enc, {}).setdefault(agg, [None] * K)[f] = qwk_own(y, pr)
            del d, ids, y, pr
        print(f"v20 {enc} {agg}: " + ", ".join(f"{x:.6f}" for x in state["v20"][enc][agg]), flush=True)
    summ = load_json(V20 / enc / "v20_final_summary.json")
    for agg in AGG:
        fq = [float(x) for x in summ["experiments"][f"{agg}_bestHP"]["fold_qwks"]]
        state["v20_summary_fold_qwks"].setdefault(enc, {})[agg] = fq
        mapping = []
        for x in fq:
            hits = [f for f in range(K) if abs(state["v20"][enc][agg][f] - x) < 1e-9]
            mapping.append(hits[0] if len(hits) == 1 else hits)
        state["v20_summary_position_to_fold"].setdefault(enc, {})[agg] = mapping
    save()

state["checks"]["slide_set_label_identity"] = "PASS: identical sorted slide sets and labels per fold across 36 nested runs and 12 v20 runs"
save()
print(json.dumps(state["checks"], indent=1))
print("fold n_test:", state["fold_n_test"])
print("position->fold maps:", json.dumps(state["v20_summary_position_to_fold"]))
print("saved", OUT)
