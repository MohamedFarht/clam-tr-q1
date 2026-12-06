"""r2_01_analysis.py -- local analysis of notebook R2_01 (coordinate permutation and decay switched off at inference).

Reads the per-slide outputs that R2_01_coordinate_permutation_and_no_decay.ipynb writes on Drive, first reproduces the
values it builds on (and stops if it cannot), then computes the pre-specified summaries and writes
r2_01_results.json and r2_01_report.md. The report states values only; it does not interpret them.

Inputs (read-only; every file is opened by its exact name, no folder is listed or globbed):
  OUT_ROOT/records/panda__{enc}__{exp}__seed{S}__fold{k}.json         notebook record per fold model (gate, variant, checks)
  OUT_ROOT/panda/{enc}/{exp}_seed{S}_fold{k}.csv.gz                   7 rows per slide: arm T, arm P (perm 0..4), arm N
  OUT_ROOT/tcga/records/tcga__UNI__{exp}__seed{S}__fold{k}.json        TCGA gate record per UNI v1 fold model
  OUT_ROOT/tcga_arms_all.csv.gz                                        TCGA rows of the fold models that passed the TCGA gate
  NESTED_ROOT/seed{S}_nested/{enc}/predictions/{exp}_fold{k}_predictions.json   stored out-of-fold predictions (arm T re-check)
  --multiseed      multiseed_tables_final_2026-11-02.json (published nested per-seed values; arm T must reproduce them)
  --r1-08-results  r1_08_results.json (published TCGA ensemble values of the nested UNI v1 runs)
  --r1-08-csv      R1_08 per_fold_probs.csv (stored TCGA probabilities of the same checkpoints)

Definitions (pre-specified):
  * QWK: scikit-learn cohen_kappa_score, quadratic weights, labels 0..5 (six ISUP classes).
  * PANDA: argmax grade (the paper's PANDA metric) and, as a secondary decoding, the rounded expected grade (rule R2).
    Per (encoder, configuration, seed): QWK per held-out fold for arm T, arm N and each permutation p of arm P
    ("P" = mean over the five permutations); pooled out-of-fold QWK (all held-out slides of the five folds) for T, N and
    each P_p; paired fold-level differences P - T and N - T matched by FOLD IDENTIFIER (never by list position), with the
    naive t interval, the Nadeau-Bengio corrected interval (n_test / n_train = 1/4, as in the paper) and the exact
    sign-flip p; share of slides whose decoded grade differs from arm T (arm P: share of slide x permutation pairs, and
    the share of slides changed by at least one permutation); change of the expected grade (mean absolute, mean signed,
    largest absolute; arm P over slide x permutation pairs).
    Averaged over seeds: mean, SD and t interval over the three seeds of each per-seed value; for the paired differences
    also the 15 seed x fold replicates (matched by (seed, fold)) with the naive t interval and the exact sign-flip p.
  * TCGA-PRAD (secondary, UNI v1, 426 DX cancer slides): five-fold ensemble = mean of the five fold models' probabilities
    (for arm P per permutation index), decoded by R2 (the paper's primary rule) and R1 (argmax); cancer-only QWK, changed
    grades and change of the ensemble expected grade; per fold model the same QWKs with fold-aligned paired differences
    (no Nadeau-Bengio correction: every fold model is evaluated on the same external slides).

Usage:
  python -P r2_01_analysis.py                    # Drive inputs (G:/My Drive), outputs next to this script
  python -P r2_01_analysis.py --selftest         # synthetic outputs with known answers (no Drive access)
Options: --out-root, --nested-root, --multiseed FILE|none, --r1-08-results FILE|none, --r1-08-csv FILE|none,
         --dest DIR, --no-verify-stored, --allow-incomplete
"""
import argparse
import hashlib
import itertools
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
PROJECT = Path(r"<PROJECT_ROOT>")
DRIVE = "G:/My Drive"
DEFAULTS = {
    "out_root": f"{DRIVE}/CLAM_TR_Results/revision_R2/r2_01_coord_perm_nodecay",
    "nested_root": f"{DRIVE}/CLAM_TR_Results/revision_R1",
    "multiseed": str(PROJECT / "papers/NCA 2026/revision_R1/analysis/multiseed_tables_final_2026-11-02.json"),
    "r1_08_results": str(PROJECT / "papers/NCA 2026/revision_R1/analysis/r1_08_results.json"),
    "r1_08_csv": f"{DRIVE}/CLAM_TR_Results/revision_R1/tcga_uni_nested/per_fold_probs.csv",
}
ENCODERS = ("UNI", "UNI2-h")
EXPS = ["SpatialMult_bestHP", "SpatialAdd_bestHP", "SpatialMultRetNet_bestHP"]
SEEDS = (42, 43, 44)
FOLDS = (0, 1, 2, 3, 4)
N_PERM, N_CLASSES = 5, 6
LAB = list(range(N_CLASSES))
PROB = [f"prob_{i}" for i in range(N_CLASSES)]
OUT_COLS = ["cohort", "encoder", "exp", "seed", "fold", "slide_id", "label", "n_patches", "arm", "perm", "variant",
            "fp32_fallback"] + PROB + ["pred_argmax", "expected_grade", "pred_eisup"]
ARMS = [("T", -1)] + [("P", p) for p in range(N_PERM)] + [("N", -1)]
GATE = {"max_abs_dqwk": 1e-3, "min_agreement": 0.99}      # the notebook's thresholds (= R1_05 / R1_08); compared with every record
K = 5
NB = np.sqrt(1 / K + 1 / 4)                                  # Nadeau-Bengio factor of multiseed_analysis.py
REPRO_TOL = 1e-3                                             # same tolerance as the gate
RNG = np.random.default_rng(20261030)


# ---------------------------------------------------------------------------------------------------------------------
# basic functions
# ---------------------------------------------------------------------------------------------------------------------
def qwk(y, p):
    return float(cohen_kappa_score(np.asarray(y).astype(int), np.asarray(p).astype(int), weights="quadratic", labels=LAB))


def qwk_v20(y, p):
    # the call used by the gate of the notebook (as R1_05 / R1_08)
    return float(cohen_kappa_score(list(np.asarray(y).astype(int)), list(np.asarray(p).astype(int)), weights="quadratic"))


def expg(P):
    return (np.asarray(P, dtype=np.float64) * np.arange(N_CLASSES)).sum(-1)


def dec(P, rule):
    """argmax (R1) or rounded expected grade at T = 1, numpy round half to even, clipped to 0..5 (R2)."""
    if rule in ("argmax", "R1"):
        return np.asarray(P).argmax(-1)
    return np.clip(np.round(expg(P)), 0, N_CLASSES - 1).astype(int)


def paired(d, nb=True):
    """multiseed_analysis.py::paired (same statistics), plus the values; the Nadeau-Bengio terms only for n = 5 and nb."""
    d = np.asarray(d, float)
    n = d.size
    m = float(d.mean()) if n else float("nan")
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    out = dict(n=int(n), mean=m, sd=sd, values=d.tolist())
    if n > 1 and sd > 0:
        tc = stats.t.ppf(0.975, n - 1)
        out.update(p_naive=float(2 * stats.t.sf(abs(m / (sd / np.sqrt(n))), n - 1)),
                   ci_naive=[float(m - tc * sd / np.sqrt(n)), float(m + tc * sd / np.sqrt(n))])
        if nb and n == K:
            out.update(p_nb=float(2 * stats.t.sf(abs(m / (sd * NB)), n - 1)),
                       ci_nb=[float(m - tc * sd * NB), float(m + tc * sd * NB)])
        if n <= 20:
            signs = np.array(list(itertools.product([1, -1], repeat=n)))
            out["p_signflip"] = float(np.mean(np.abs((signs * np.abs(d)).mean(1)) >= abs(m) - 1e-12))
        else:
            flips = RNG.choice([1, -1], size=(20000, n))
            out["p_signflip"] = float((1 + np.sum(np.abs((flips * np.abs(d)).mean(1)) >= abs(m) - 1e-12)) / 20001)
    return out


def mstat(values):
    """Mean, SD (n - 1) and t interval over seeds."""
    v = np.asarray([x for x in values], float)
    n = v.size
    out = dict(n=int(n), values=v.tolist(), mean=float(v.mean()) if n else float("nan"),
               sd=float(v.std(ddof=1)) if n > 1 else float("nan"))
    if n > 1 and np.isfinite(out["sd"]):
        tc = stats.t.ppf(0.975, n - 1)
        out["ci_t"] = [out["mean"] - tc * out["sd"] / np.sqrt(n), out["mean"] + tc * out["sd"] / np.sqrt(n)]
    return out


def file_meta(p):
    p = Path(p)
    if not p.exists():
        return {"path": str(p), "exists": False}
    st = p.stat()
    return {"path": str(p), "exists": True, "size": st.st_size, "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))}


class Checks:
    """Reproduction checks: every value the analysis builds on must be reproduced before anything new is computed."""

    def __init__(self):
        self.items = []

    def check(self, name, got, want, tol):
        ok = bool(np.isfinite(got) and np.isfinite(want) and abs(got - want) <= tol)
        self.items.append(dict(name=name, status="PASS" if ok else "FAIL", got=got, want=want, tol=tol))
        return ok

    def flag(self, name, ok, detail=""):
        self.items.append(dict(name=name, status="PASS" if ok else "FAIL", detail=str(detail)[:500]))
        return bool(ok)

    def summary(self):
        f = [i for i in self.items if i["status"] != "PASS"]
        return {"n_passed": len(self.items) - len(f), "n_failed": len(f), "failed": f, "items": self.items}


# ---------------------------------------------------------------------------------------------------------------------
# loading and validation
# ---------------------------------------------------------------------------------------------------------------------
def arms_from_frame(df, where):
    """Validate the rows of ONE fold model and return aligned arrays (slides sorted by id)."""
    assert list(df.columns) == OUT_COLS, f"{where}: columns {list(df.columns)}"
    ids = np.array(sorted(df["slide_id"].astype(str).unique()))
    n = len(ids)
    assert len(df) == n * len(ARMS), f"{where}: {len(df)} rows for {n} slides"
    piv = {}
    for (arm, p), g in df.groupby(["arm", "perm"]):
        g = g.drop_duplicates("slide_id").set_index("slide_id").reindex(ids)
        assert g[PROB].notna().all().all(), f"{where}: arm {arm} perm {p} lacks slides"
        piv[(str(arm), int(p))] = g
    assert set(piv) == set(ARMS), f"{where}: arms {sorted(piv)}"
    t = piv[("T", -1)]
    y = t["label"].to_numpy(int)
    P = {}
    for key, g in piv.items():
        M = g[PROB].to_numpy(float)
        assert np.isfinite(M).all() and np.abs(M.sum(1) - 1.0).max() < 1e-4, f"{where} {key}: probabilities"
        assert (g["label"].to_numpy(int) == y).all() and (g["n_patches"].to_numpy(int) == t["n_patches"].to_numpy(int)).all()
        assert (g["pred_argmax"].to_numpy(int) == M.argmax(1)).all(), f"{where} {key}: pred_argmax"
        E = expg(M)
        assert np.abs(g["expected_grade"].to_numpy(float) - E).max() < 1e-9, f"{where} {key}: expected_grade"
        assert (g["pred_eisup"].to_numpy(int) == dec(M, "R2")).all(), f"{where} {key}: pred_eisup"
        P[key] = M
    return {"ids": ids, "y": y, "n_patches": t["n_patches"].to_numpy(int), "T": P[("T", -1)], "N": P[("N", -1)],
            "P": np.stack([P[("P", p)] for p in range(N_PERM)]), "variants": sorted(set(df["variant"].astype(str))),
            "n_fp32_fallback": {a: int(df.loc[df["arm"] == a, "fp32_fallback"].sum()) for a in ("T", "P", "N")}}


def load_panda(a, C, inputs):
    data, missing, failed = {}, [], []
    gate_rows = []
    for enc in ENCODERS:
        for exp in EXPS:
            for seed in SEEDS:
                for k in FOLDS:
                    key = f"{enc}|{exp}|seed{seed}|fold{k}"
                    rp = f"{a.out_root}/records/panda__{enc}__{exp}__seed{seed}__fold{k}.json"
                    if not os.path.exists(rp):
                        missing.append(key)
                        continue
                    rec = json.load(open(rp))
                    if rec.get("status") != "done":
                        failed.append(key)
                        continue
                    op = f"{a.out_root}/panda/{enc}/{exp}_seed{seed}_fold{k}.csv.gz"
                    inputs[op] = file_meta(op)
                    df = pd.read_csv(op, dtype={"slide_id": str})
                    assert (df["encoder"] == enc).all() and (df["exp"] == exp).all() and (df["seed"] == seed).all() \
                        and (df["fold"] == k).all() and (df["cohort"] == "PANDA").all(), f"{key}: identity columns"
                    d = arms_from_frame(df, key)
                    v = rec.get("variant")
                    t = (rec.get("tried") or {}).get(v) or {}
                    C.flag(f"PANDA record {key}: thresholds = notebook gate", rec.get("thresholds") == GATE, rec.get("thresholds"))
                    C.flag(f"PANDA record {key}: gate passed with variant {v}", bool(rec.get("gate_pass")) and t.get("pass") is True, t)
                    C.flag(f"PANDA record {key}: arm-N check", bool((rec.get("arm_n_check") or {}).get("pass")), rec.get("arm_n_check"))
                    C.flag(f"PANDA record {key}: n_slides = file", rec.get("n_slides") == len(d["ids"]), (rec.get("n_slides"), len(d["ids"])))
                    C.flag(f"PANDA {key}: variant in the file = record", d["variants"] == [v], d["variants"])
                    gate_rows.append(dict(key=key, encoder=enc, variant=v, abs_dqwk=t.get("abs_dqwk"), agreement=t.get("agreement"),
                                          max_abs_prob_diff=t.get("max_abs_prob_diff"), n_fp32_fallback=d["n_fp32_fallback"]))
                    if a.verify_stored:
                        sp = f"{a.nested_root}/seed{seed}_nested/{enc}/predictions/{exp}_fold{k}_predictions.json"
                        inputs[sp] = file_meta(sp)
                        s = json.load(open(sp))
                        pos = {sid: i for i, sid in enumerate(s["slide_ids"])}
                        C.flag(f"PANDA {key}: slide set = stored prediction file", set(pos) == set(d["ids"]), len(set(pos) ^ set(d["ids"])))
                        ys = np.array([s["labels"][pos[x]] for x in d["ids"]], int)
                        ps = np.array([s["predictions"][pos[x]] for x in d["ids"]], int)
                        C.flag(f"PANDA {key}: labels = stored prediction file", bool((ys == d["y"]).all()))
                        pt = d["T"].argmax(1)
                        C.check(f"PANDA {key}: arm T QWK = stored predictions QWK", qwk_v20(d["y"], pt), qwk_v20(ys, ps), GATE["max_abs_dqwk"])
                        C.flag(f"PANDA {key}: arm T argmax agreement with stored predictions >= {GATE['min_agreement']}",
                               float((pt == ps).mean()) >= GATE["min_agreement"], float((pt == ps).mean()))
                    data[(enc, exp, seed, k)] = d
    # fold identity: the same held-out slides for every configuration and seed of a fold (fold-aligned pairing)
    for enc in ENCODERS:
        for k in FOLDS:
            sets = {tuple(d["ids"]) for (e, _, _, kk), d in data.items() if e == enc and kk == k}
            if sets:
                C.flag(f"PANDA {enc} fold {k}: identical slide set in every configuration and seed", len(sets) == 1, len(sets))
    for k in FOLDS:
        sets = {tuple(d["ids"]) for (e, _, _, kk), d in data.items() if kk == k}
        if len(sets) > 1:
            print(f"note: fold {k} has different slide sets for the two encoders ({len(sets)} sets)")
    return data, missing, failed, gate_rows


def load_tcga(a, C, inputs):
    data, missing, failed, gate_rows = {}, [], [], []
    path = f"{a.out_root}/tcga_arms_all.csv.gz"
    allt = None
    if os.path.exists(path):
        inputs[path] = file_meta(path)
        allt = pd.read_csv(path, dtype={"slide_id": str})
    for exp in EXPS:
        for seed in SEEDS:
            for k in FOLDS:
                key = f"UNI|{exp}|seed{seed}|fold{k}"
                rp = f"{a.out_root}/tcga/records/tcga__UNI__{exp}__seed{seed}__fold{k}.json"
                if not os.path.exists(rp):
                    missing.append(key)
                    continue
                rec = json.load(open(rp))
                if rec.get("status") != "done":
                    failed.append(key)
                    continue
                assert allt is not None, "tcga_arms_all.csv.gz missing while TCGA records say done"
                df = allt[(allt["exp"] == exp) & (allt["seed"] == seed) & (allt["fold"] == k)].reset_index(drop=True)
                assert (df["cohort"] == "TCGA_DX").all() and (df["encoder"] == "UNI").all(), key
                d = arms_from_frame(df, f"TCGA {key}")
                C.flag(f"TCGA record {key}: thresholds = notebook gate", rec.get("thresholds") == GATE, rec.get("thresholds"))
                C.flag(f"TCGA record {key}: gate passed", bool(rec.get("gate_pass")) and rec.get("abs_dqwk", 1) <= GATE["max_abs_dqwk"]
                       and rec.get("agreement", 0) >= GATE["min_agreement"], {k_: rec.get(k_) for k_ in ("abs_dqwk", "agreement")})
                gate_rows.append(dict(key=key, abs_dqwk=rec.get("abs_dqwk"), agreement=rec.get("agreement"),
                                      max_abs_prob_diff=rec.get("max_abs_prob_diff")))
                data[(exp, seed, k)] = d
    sets = {tuple(d["ids"]) for d in data.values()}
    if sets:
        C.flag("TCGA: identical slide set for every fold model", len(sets) == 1, len(sets))
    return data, missing, failed, gate_rows


# ---------------------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------------------
def changes(T, N, Pp, rule):
    dT = dec(T, rule)
    chP = np.stack([dec(Pp[p], rule) != dT for p in range(len(Pp))])
    return {"share_changed_N": float((dec(N, rule) != dT).mean()), "share_changed_P": float(chP.mean()),
            "share_changed_P_any": float(chP.any(0).mean()),
            "share_changed_P_by_perm": [float(x) for x in chP.mean(1)]}


def dE_stats(T, N, Pp):
    eT = expg(T)
    dN = expg(N) - eT
    dP = np.stack([expg(Pp[p]) - eT for p in range(len(Pp))])
    return {"mean_abs_dE_N": float(np.abs(dN).mean()), "mean_abs_dE_P": float(np.abs(dP).mean()),
            "mean_dE_N": float(dN.mean()), "mean_dE_P": float(dP.mean()),
            "max_abs_dE_N": float(np.abs(dN).max()), "max_abs_dE_P": float(np.abs(dP).max())}


def panda_cell(folds):
    """One (encoder, configuration, seed): folds = {fold id: arrays}."""
    ks = sorted(folds)
    out = {"folds": ks, "complete": ks == list(FOLDS), "n_slides": int(sum(len(folds[k]["ids"]) for k in ks))}
    yA = np.concatenate([folds[k]["y"] for k in ks])
    TA = np.concatenate([folds[k]["T"] for k in ks])
    NA = np.concatenate([folds[k]["N"] for k in ks])
    PA = np.concatenate([folds[k]["P"] for k in ks], axis=1)
    for rule in ("argmax", "R2"):
        per = {}
        for k in ks:
            d = folds[k]
            qp = [qwk(d["y"], dec(d["P"][p], rule)) for p in range(N_PERM)]
            per[k] = {"T": qwk(d["y"], dec(d["T"], rule)), "N": qwk(d["y"], dec(d["N"], rule)), "P_perm": qp,
                      "P": float(np.mean(qp)), "P_sd_perm": float(np.std(qp, ddof=1)),
                      **changes(d["T"], d["N"], d["P"], rule)}
        # matched by fold identifier; P - T = mean over permutations of (QWK_P,p - QWK_T), exactly 0 when every
        # permutation leaves the QWK unchanged (mean(QWK_P) - QWK_T would leave floating-point noise)
        dPT = {k: float(np.mean([q - per[k]["T"] for q in per[k]["P_perm"]])) for k in ks}
        dNT = {k: per[k]["N"] - per[k]["T"] for k in ks}
        qpp = [qwk(yA, dec(PA[p], rule)) for p in range(N_PERM)]
        qT = qwk(yA, dec(TA, rule))
        out[rule] = {"per_fold": {str(k): per[k] for k in ks},
                     "mean_fold": {s: float(np.mean([per[k][s] for k in ks])) for s in ("T", "N", "P")},
                     "pooled": {"T": qT, "N": qwk(yA, dec(NA, rule)), "P_perm": qpp, "P": float(np.mean(qpp))},
                     "diff_P_minus_T": {"by_fold": {str(k): dPT[k] for k in ks}, **paired([dPT[k] for k in ks])},
                     "diff_N_minus_T": {"by_fold": {str(k): dNT[k] for k in ks}, **paired([dNT[k] for k in ks])},
                     "changes": changes(TA, NA, PA, rule)}
        out[rule]["pooled"]["P_minus_T"] = float(np.mean([q - qT for q in qpp]))
        out[rule]["pooled"]["N_minus_T"] = out[rule]["pooled"]["N"] - qT
    out["expected_grade"] = {**dE_stats(TA, NA, PA), "per_fold": {str(k): dE_stats(folds[k]["T"], folds[k]["N"], folds[k]["P"]) for k in ks}}
    return out


def seed_average(cells, rules):
    """cells = {seed: cell}; mean / SD / t interval over seeds and the seed x fold replicates of the paired differences."""
    seeds = sorted(cells)
    out = {"seeds": seeds, "complete": len(seeds) == len(SEEDS) and all(cells[s]["complete"] for s in seeds)}
    for rule in rules:
        r = {}
        for s_ in ("T", "N", "P"):
            r[f"mean_fold_{s_}"] = mstat([cells[s][rule]["mean_fold"][s_] for s in seeds])
            r[f"pooled_{s_}"] = mstat([cells[s][rule]["pooled"][s_] for s in seeds])
        for dn in ("diff_P_minus_T", "diff_N_minus_T"):
            r[f"{dn}_seed_means"] = mstat([cells[s][rule][dn]["mean"] for s in seeds])
            reps = {(s, int(k)): v for s in seeds for k, v in cells[s][rule][dn]["by_fold"].items()}
            r[f"{dn}_replicates"] = {"keys": [f"seed{s}|fold{k}" for s, k in sorted(reps)], **paired([reps[x] for x in sorted(reps)])}
        for c in ("share_changed_N", "share_changed_P", "share_changed_P_any"):
            r[c] = mstat([cells[s][rule]["changes"][c] for s in seeds])
        out[rule] = r
    out["expected_grade"] = {c: mstat([cells[s]["expected_grade"][c] for s in seeds])
                             for c in ("mean_abs_dE_N", "mean_abs_dE_P", "mean_dE_N", "mean_dE_P", "max_abs_dE_N", "max_abs_dE_P")}
    return out


def tcga_cell(folds):
    """One (configuration, seed) on TCGA-PRAD: fold models (fold-aligned) and the five-fold ensemble."""
    ks = sorted(folds)
    ids = folds[ks[0]]["ids"]
    for k in ks:
        assert (folds[k]["ids"] == ids).all() and (folds[k]["y"] == folds[ks[0]]["y"]).all()
    y = folds[ks[0]]["y"]
    out = {"folds": ks, "complete": ks == list(FOLDS), "n_slides": int(len(ids))}
    for rule in ("R2", "R1"):
        per = {}
        for k in ks:
            d = folds[k]
            qp = [qwk(y, dec(d["P"][p], rule)) for p in range(N_PERM)]
            per[k] = {"T": qwk(y, dec(d["T"], rule)), "N": qwk(y, dec(d["N"], rule)), "P_perm": qp, "P": float(np.mean(qp))}
        dPT = {k: float(np.mean([q - per[k]["T"] for q in per[k]["P_perm"]])) for k in ks}
        dNT = {k: per[k]["N"] - per[k]["T"] for k in ks}
        r = {"fold_models": {str(k): per[k] for k in ks},
             "fold_model_mean": {s: float(np.mean([per[k][s] for k in ks])) for s in ("T", "N", "P")},
             "fold_model_diff_P_minus_T": {"by_fold": {str(k): dPT[k] for k in ks}, **paired([dPT[k] for k in ks], nb=False)},
             "fold_model_diff_N_minus_T": {"by_fold": {str(k): dNT[k] for k in ks}, **paired([dNT[k] for k in ks], nb=False)}}
        if out["complete"]:
            ET = np.mean([folds[k]["T"] for k in ks], axis=0)
            EN = np.mean([folds[k]["N"] for k in ks], axis=0)
            EP = np.stack([np.mean([folds[k]["P"][p] for k in ks], axis=0) for p in range(N_PERM)])
            qpp = [qwk(y, dec(EP[p], rule)) for p in range(N_PERM)]
            r["ensemble"] = {"T": qwk(y, dec(ET, rule)), "N": qwk(y, dec(EN, rule)), "P_perm": qpp, "P": float(np.mean(qpp)),
                             "changes": changes(ET, EN, EP, rule)}
            r["ensemble"]["P_minus_T"] = float(np.mean([q - r["ensemble"]["T"] for q in qpp]))
            r["ensemble"]["N_minus_T"] = r["ensemble"]["N"] - r["ensemble"]["T"]
        out[rule] = r
    if out["complete"]:
        ET = np.mean([folds[k]["T"] for k in ks], axis=0)
        EN = np.mean([folds[k]["N"] for k in ks], axis=0)
        EP = np.stack([np.mean([folds[k]["P"][p] for k in ks], axis=0) for p in range(N_PERM)])
        out["ensemble_expected_grade"] = dE_stats(ET, EN, EP)
    return out


def tcga_seed_average(cells):
    seeds = sorted(cells)
    out = {"seeds": seeds, "complete": len(seeds) == len(SEEDS) and all(cells[s]["complete"] for s in seeds)}
    comp = [s for s in seeds if cells[s]["complete"]]
    for rule in ("R2", "R1"):
        r = {}
        if comp:
            for s_ in ("T", "N", "P", "P_minus_T", "N_minus_T"):
                r[f"ensemble_{s_}"] = mstat([cells[s][rule]["ensemble"][s_] for s in comp])
            for c in ("share_changed_N", "share_changed_P", "share_changed_P_any"):
                r[f"ensemble_{c}"] = mstat([cells[s][rule]["ensemble"]["changes"][c] for s in comp])
        for dn in ("fold_model_diff_P_minus_T", "fold_model_diff_N_minus_T"):
            reps = {(s, int(k)): v for s in seeds for k, v in cells[s][rule][dn]["by_fold"].items()}
            r[f"{dn}_replicates"] = {"keys": [f"seed{s}|fold{k}" for s, k in sorted(reps)], **paired([reps[x] for x in sorted(reps)], nb=False)}
        out[rule] = r
    if comp:
        out["ensemble_expected_grade"] = {c: mstat([cells[s]["ensemble_expected_grade"][c] for s in comp])
                                          for c in ("mean_abs_dE_N", "mean_abs_dE_P", "mean_dE_N", "mean_dE_P")}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# reproduction of published values
# ---------------------------------------------------------------------------------------------------------------------
def check_published_panda(cells, a, C, inputs):
    if not a.multiseed or a.multiseed == "none":
        return
    inputs[a.multiseed] = file_meta(a.multiseed)
    ms = json.load(open(a.multiseed))["seedcells"]
    for (enc, exp, seed), cell in cells.items():
        if not cell["complete"]:
            continue
        ref = ms.get(f"{seed}|{enc}|{exp.replace('_bestHP', '')}")
        if not C.flag(f"multiseed seedcell {seed}|{enc}|{exp} present", ref is not None):
            continue
        C.check(f"PANDA {enc}|{exp}|seed{seed}: arm T mean fold QWK = published nested value", cell["argmax"]["mean_fold"]["T"], ref["mean"], REPRO_TOL)
        C.check(f"PANDA {enc}|{exp}|seed{seed}: arm T pooled QWK = published pooled out-of-fold value", cell["argmax"]["pooled"]["T"], ref["pooled_oof"], REPRO_TOL)


def check_published_tcga(cells, tdata, a, C, inputs):
    if a.r1_08_results and a.r1_08_results != "none":
        inputs[a.r1_08_results] = file_meta(a.r1_08_results)
        u = json.load(open(a.r1_08_results))["cells"]["uni_v1_nested"]
        for (exp, seed), cell in cells.items():
            if not cell["complete"]:
                continue
            ref = u.get(f"{seed}|{exp.replace('_bestHP', '')}")
            if not C.flag(f"r1_08 cell {seed}|{exp} present", ref is not None):
                continue
            for rule in ("R2", "R1"):
                C.check(f"TCGA {exp}|seed{seed}: arm T ensemble {rule} cancer-only QWK = published R1_08 value",
                        cell[rule]["ensemble"]["T"], ref[rule]["cancer_only"], REPRO_TOL)
    if a.r1_08_csv and a.r1_08_csv != "none":
        inputs[a.r1_08_csv] = file_meta(a.r1_08_csv)
        st = pd.read_csv(a.r1_08_csv, dtype={"slide_id": str})
        st = st[(st["protocol"] == "nested") & (st["encoder"] == "UNI") & (st["cohort"] == "DX") & st["exp"].isin(EXPS)]
        for (exp, seed, k), d in tdata.items():
            g = st[(st["exp"] == exp) & (st["seed"] == seed) & (st["fold"] == k)].set_index("slide_id")
            if not C.flag(f"TCGA {exp}|seed{seed}|fold{k}: stored R1_08 rows for every slide", set(g.index) == set(d["ids"]), len(set(g.index) ^ set(d["ids"]))):
                continue
            Pr = g.loc[d["ids"], PROB].to_numpy(float)
            C.check(f"TCGA {exp}|seed{seed}|fold{k}: arm T probabilities = stored R1_08 (max |dp|)", float(np.abs(d["T"] - Pr).max()), 0.0, 1e-4)
            C.flag(f"TCGA {exp}|seed{seed}|fold{k}: stored labels = arm T labels", bool((g.loc[d["ids"], "label"].to_numpy(int) == d["y"]).all()))
        for (exp, seed), cell in cells.items():
            if not cell["complete"]:
                continue
            ids = tdata[(exp, seed, 0)]["ids"]
            y = tdata[(exp, seed, 0)]["y"]
            E = np.mean([st[(st["exp"] == exp) & (st["seed"] == seed) & (st["fold"] == k)].set_index("slide_id").loc[ids, PROB].to_numpy(float)
                         for k in FOLDS], axis=0)
            for rule in ("R2", "R1"):
                C.check(f"TCGA {exp}|seed{seed}: arm T ensemble {rule} QWK = ensemble of the stored R1_08 probabilities",
                        cell[rule]["ensemble"]["T"], qwk(y, dec(E, rule)), REPRO_TOL)


# ---------------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------------
def fmt_ci(d, key):
    ci = d.get(key)
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "n/a"


def fmt_p(d, key="p_signflip"):
    v = d.get(key)
    return f"{v:.4g}" if v is not None else "n/a"


def write_report(R, dest):
    L = ["# R2_01: coordinate permutation and decay switched off at inference (trained models)", "",
         f"Computed {R['utc']} by `r2_01_analysis.py` from the per-slide outputs of the notebook "
         f"`R2_01_coordinate_permutation_and_no_decay.ipynb`. Values only; no interpretation.", "",
         "## Reproduction checks (run before any new value is computed)", "",
         f"{R['checks']['n_passed']} passed, {R['checks']['n_failed']} failed.", ""]
    P = R["panda"]
    L += ["## Gates", "",
          f"PANDA: {P['n_models_done']} fold models with arms T, P and N; stopped by the gate: {P['failed_gate'] or 'none'}; "
          f"missing: {P['missing'] or 'none'}.", ""]
    if P["gate"]:
        g = pd.DataFrame(P["gate"])
        for enc, gg in g.groupby("encoder"):
            L.append(f"- {enc}: variants {sorted(gg['variant'].unique())}; largest abs dQWK {gg['abs_dqwk'].max():.2e}; "
                     f"smallest argmax agreement {gg['agreement'].min():.4f}; largest max |dp| {gg['max_abs_prob_diff'].max():.2e}")
        L.append("")
    T = R["tcga"]
    L += [f"TCGA-PRAD (UNI v1): {T['n_models_done']} fold models; stopped by the gate: {T['failed_gate'] or 'none'}; "
          f"missing: {T['missing'] or 'none'}.", ""]
    L += ["## PANDA held-out folds, argmax grade (the paper's PANDA QWK), mean over the three seeds", "",
          "QWK = mean fold-level QWK (P: mean over the five permutations). Differences: mean over the 15 seed x fold "
          "replicates, matched by fold, with the 95% t interval and the exact sign-flip p. Changed = share of slides "
          "(arm P: slide x permutation pairs) whose argmax grade differs from arm T. |dE| = mean absolute change of the "
          "expected grade.", "",
          "| Encoder | Configuration | QWK T | QWK P | QWK N | P - T [95% CI] (p) | N - T [95% CI] (p) | changed P | changed N | abs dE P | abs dE N |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in P["seed_avg"].items():
        enc, exp = key.split("|")
        r = s["argmax"]
        dp, dn = r["diff_P_minus_T_replicates"], r["diff_N_minus_T_replicates"]
        name = exp.replace('_bestHP', '') + ("" if s["complete"] else " (incomplete)")
        L.append(f"| {enc} | {name} | {r['mean_fold_T']['mean']:.4f} | {r['mean_fold_P']['mean']:.4f} | "
                 f"{r['mean_fold_N']['mean']:.4f} | {dp['mean']:+.4f} {fmt_ci(dp, 'ci_naive')} ({fmt_p(dp)}) | "
                 f"{dn['mean']:+.4f} {fmt_ci(dn, 'ci_naive')} ({fmt_p(dn)}) | {r['share_changed_P']['mean']:.4f} | "
                 f"{r['share_changed_N']['mean']:.4f} | {s['expected_grade']['mean_abs_dE_P']['mean']:.4f} | "
                 f"{s['expected_grade']['mean_abs_dE_N']['mean']:.4f} |")
    L += ["", "## PANDA per seed (argmax grade)", "",
          "Fold-level paired differences with the Nadeau-Bengio corrected 95% interval (n_test / n_train = 1/4).", "",
          "| Encoder | Configuration | Seed | QWK T (mean fold) | pooled T | P - T [NB 95% CI] | N - T [NB 95% CI] | changed P | changed N |",
          "|---|---|---|---|---|---|---|---|---|"]
    for key, c in P["cells"].items():
        enc, exp, seed = key.split("|")
        r = c["argmax"]
        L.append(f"| {enc} | {exp.replace('_bestHP', '')} | {seed} | {r['mean_fold']['T']:.4f} | {r['pooled']['T']:.4f} | "
                 f"{r['diff_P_minus_T']['mean']:+.4f} {fmt_ci(r['diff_P_minus_T'], 'ci_nb')} | "
                 f"{r['diff_N_minus_T']['mean']:+.4f} {fmt_ci(r['diff_N_minus_T'], 'ci_nb')} | "
                 f"{r['changes']['share_changed_P']:.4f} | {r['changes']['share_changed_N']:.4f} |")
    L += ["", "## PANDA, rounded expected grade (rule R2), mean over the three seeds", "",
          "| Encoder | Configuration | QWK T | P - T (p) | N - T (p) | changed P | changed N |", "|---|---|---|---|---|---|---|"]
    for key, s in P["seed_avg"].items():
        enc, exp = key.split("|")
        r = s["R2"]
        dp, dn = r["diff_P_minus_T_replicates"], r["diff_N_minus_T_replicates"]
        L.append(f"| {enc} | {exp.replace('_bestHP', '')} | {r['mean_fold_T']['mean']:.4f} | {dp['mean']:+.4f} ({fmt_p(dp)}) | "
                 f"{dn['mean']:+.4f} ({fmt_p(dn)}) | {r['share_changed_P']['mean']:.4f} | {r['share_changed_N']['mean']:.4f} |")
    if T["seed_avg"]:
        L += ["", "## TCGA-PRAD DX (426 cancer slides), UNI v1, five-fold ensemble, mean over the three seeds", "",
              "R2 = rounded expected grade (primary rule of the paper), R1 = argmax. P - T and N - T: mean and SD over seeds "
              "of the ensemble differences.", "",
              "| Configuration | Rule | QWK T | QWK P | QWK N | P - T (SD) | N - T (SD) | changed P | changed N |",
              "|---|---|---|---|---|---|---|---|---|"]
        for exp, s in T["seed_avg"].items():
            for rule in ("R2", "R1"):
                r = s[rule]
                if "ensemble_T" not in r:
                    continue
                L.append(f"| {exp.replace('_bestHP', '')} | {rule} | {r['ensemble_T']['mean']:.4f} | {r['ensemble_P']['mean']:.4f} | "
                         f"{r['ensemble_N']['mean']:.4f} | {r['ensemble_P_minus_T']['mean']:+.4f} ({r['ensemble_P_minus_T']['sd']:.4f}) | "
                         f"{r['ensemble_N_minus_T']['mean']:+.4f} ({r['ensemble_N_minus_T']['sd']:.4f}) | "
                         f"{r['ensemble_share_changed_P']['mean']:.4f} | {r['ensemble_share_changed_N']['mean']:.4f} |")
    L += ["", "## Definitions", "",
          "- Arm T: unchanged forward pass (selected-epoch weights, the checkpoint's attention temperature); gated against the "
          "stored predictions (abs dQWK <= 1e-3 and argmax agreement >= 0.99).",
          "- Arm P: coordinate rows permuted among the patches of the slide, features unchanged; five permutations "
          "`default_rng([20261205, crc32(slide_id), p])`; values are averaged over the five permutations unless stated.",
          "- Arm N: decay matrix of ones (multiplicative heads) or additive term zero (additive head).",
          "- QWK over the six ISUP classes; paired differences matched by fold identifier; sign-flip p exact.",
          "- Distances in the spatial heads are normalised by the largest distance between the selected (top-K) patches "
          "of the slide.", ""]
    Path(dest).write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------
def parse(argv):
    ap = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), dest=k, default=v)
    ap.add_argument("--dest", default=str(HERE))
    ap.add_argument("--no-verify-stored", dest="verify_stored", action="store_false")
    ap.add_argument("--allow-incomplete", action="store_true", help="summarise even if fold models are missing or stopped")
    ap.add_argument("--selftest", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    if a.selftest:
        return selftest()
    t0 = time.time()
    C, inputs = Checks(), {}
    pdata, p_missing, p_failed, p_gate = load_panda(a, C, inputs)
    tdata, t_missing, t_failed, t_gate = load_tcga(a, C, inputs)
    incomplete = p_missing or p_failed or t_missing or t_failed
    if incomplete and not a.allow_incomplete:
        raise SystemExit(f"incomplete: PANDA missing {p_missing}, stopped {p_failed}; TCGA missing {t_missing}, stopped "
                         f"{t_failed}. Re-run the notebook, or pass --allow-incomplete to summarise what exists.")
    pcells = {}
    for (enc, exp, seed, k), d in pdata.items():
        pcells.setdefault((enc, exp, seed), {})[k] = d
    pcells = {key: panda_cell(f) for key, f in sorted(pcells.items())}
    tcells = {}
    for (exp, seed, k), d in tdata.items():
        tcells.setdefault((exp, seed), {})[k] = d
    tcells = {key: tcga_cell(f) for key, f in sorted(tcells.items())}
    check_published_panda(pcells, a, C, inputs)
    check_published_tcga(tcells, tdata, a, C, inputs)
    chk = C.summary()
    R = {"script": "r2_01_analysis.py", "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "versions": dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                          scipy=__import__("scipy").__version__, sklearn=__import__("sklearn").__version__),
         "args": {k: v for k, v in vars(a).items()}, "gate": GATE, "checks": chk, "inputs": inputs}
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    if chk["n_failed"]:
        R["stopped"] = "reproduction checks failed; no new value computed"
        (dest / "r2_01_results.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
        for f in chk["failed"][:20]:
            print("FAIL:", f)
        raise SystemExit(f"STOPPED: {chk['n_failed']} reproduction checks failed (see {dest / 'r2_01_results.json'})")
    pseed = {}
    for (enc, exp, seed), c in pcells.items():
        pseed.setdefault((enc, exp), {})[seed] = c
    tseed = {}
    for (exp, seed), c in tcells.items():
        tseed.setdefault(exp, {})[seed] = c
    R["panda"] = {"n_models_done": len(pdata), "failed_gate": p_failed, "missing": p_missing, "gate": p_gate,
                  "cells": {f"{e}|{x}|{s}": c for (e, x, s), c in pcells.items()},
                  "seed_avg": {f"{e}|{x}": seed_average(c, ("argmax", "R2")) for (e, x), c in sorted(pseed.items())}}
    R["tcga"] = {"n_models_done": len(tdata), "failed_gate": t_failed, "missing": t_missing, "gate": t_gate,
                 "cells": {f"{x}|{s}": c for (x, s), c in tcells.items()},
                 "seed_avg": {x: tcga_seed_average(c) for x, c in sorted(tseed.items())}}
    R["minutes"] = (time.time() - t0) / 60
    (dest / "r2_01_results.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    write_report(R, dest / "r2_01_report.md")
    print(f"r2_01 analysis: {chk['n_passed']} reproduction checks passed; PANDA {len(pdata)} fold models, TCGA {len(tdata)}; "
          f"wrote {dest / 'r2_01_results.json'} and {dest / 'r2_01_report.md'} ({R['minutes']:.1f} min)")
    return R


# ---------------------------------------------------------------------------------------------------------------------
# self-test on synthetic outputs with known answers
# ---------------------------------------------------------------------------------------------------------------------
def _onehotish(g, rng, sharp=4.0):
    z = rng.normal(0, 0.3, (len(g), N_CLASSES))
    z[np.arange(len(g)), g] += sharp
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def _rows(base, P, arm, perm):
    E = expg(P)
    df = pd.DataFrame(P, columns=PROB)
    for c, v in base.items():
        df[c] = v
    df["arm"], df["perm"], df["variant"], df["fp32_fallback"] = arm, perm, "r1_02n_eval", 0
    df["pred_argmax"], df["expected_grade"], df["pred_eisup"] = P.argmax(1), E, dec(P, "R2")
    return df


def selftest():
    """Synthetic outputs in the notebook format with known structure; every summary is recomputed here independently."""
    t0 = time.time()
    rng = np.random.default_rng(5)
    tmp = Path(tempfile.mkdtemp(prefix="r2_01_ana_selftest_"))
    out, nested = tmp / "out", tmp / "nested"
    n_fold = 40
    ids = [hashlib.md5(f"s{i}".encode()).hexdigest() for i in range(5 * n_fold)]
    folds = {k: ids[k * n_fold:(k + 1) * n_fold] for k in FOLDS}
    label = {s: int(rng.integers(0, 6)) for s in ids}
    truth = {}                                  # (enc, exp, seed, k) -> (y, T, N, P)
    ms_cells = {}
    for enc in ENCODERS:
        for exp in EXPS:
            for seed in SEEDS:
                for k in FOLDS:
                    y = np.array([label[s] for s in folds[k]])
                    noise = rng.random(n_fold) < (0.10 + 0.03 * k)                 # fold-dependent quality
                    g = np.where(noise, np.clip(y + rng.choice([-1, 1], n_fold), 0, 5), y)
                    T = _onehotish(g, rng)
                    if exp == "SpatialMult_bestHP":
                        N = T.copy()                                              # arm N identical to arm T
                    else:
                        shift = (np.arange(n_fold) % 5 == k)                      # known slides change
                        N = T.copy()
                        N[shift] = _onehotish(np.clip(g[shift] + 1, 0, 5), rng)
                    P = np.stack([T.copy() for _ in range(N_PERM)])
                    for p in range(N_PERM):
                        sel = (np.arange(n_fold) + p) % 7 == 0
                        P[p][sel] = _onehotish(np.clip(g[sel] - 1, 0, 5), rng)
                    truth[(enc, exp, seed, k)] = (y, T, N, P)
                    base = {"cohort": "PANDA", "encoder": enc, "exp": exp, "seed": seed, "fold": k,
                            "slide_id": folds[k], "label": y, "n_patches": 100}
                    df = pd.concat([_rows(base, T, "T", -1)] + [_rows(base, P[p], "P", p) for p in range(N_PERM)]
                                   + [_rows(base, N, "N", -1)], ignore_index=True)
                    df = df.sample(frac=1.0, random_state=k)[OUT_COLS]            # rows deliberately shuffled
                    (out / "panda" / enc).mkdir(parents=True, exist_ok=True)
                    df.to_csv(out / "panda" / enc / f"{exp}_seed{seed}_fold{k}.csv.gz", index=False, compression="gzip")
                    (out / "records").mkdir(parents=True, exist_ok=True)
                    preds = T.argmax(1)
                    rec = {"status": "done", "thresholds": GATE, "variant": "r1_02n_eval", "gate_pass": True,
                           "tried": {"r1_02n_eval": {"pass": True, "abs_dqwk": 0.0, "agreement": 1.0, "max_abs_prob_diff": 0.0}},
                           "arm_n_check": {"pass": True}, "n_slides": n_fold}
                    json.dump(rec, open(out / "records" / f"panda__{enc}__{exp}__seed{seed}__fold{k}.json", "w"))
                    sp = nested / f"seed{seed}_nested" / enc / "predictions"
                    sp.mkdir(parents=True, exist_ok=True)
                    json.dump({"slide_ids": folds[k], "labels": y.tolist(), "predictions": preds.tolist(), "probs": T.tolist()},
                              open(sp / f"{exp}_fold{k}_predictions.json", "w"))
                ys = np.concatenate([truth[(enc, exp, seed, k)][0] for k in FOLDS])
                ts = np.concatenate([truth[(enc, exp, seed, k)][1] for k in FOLDS])
                ms_cells[f"{seed}|{enc}|{exp.replace('_bestHP', '')}"] = {
                    "mean": float(np.mean([qwk(truth[(enc, exp, seed, k)][0], truth[(enc, exp, seed, k)][1].argmax(1)) for k in FOLDS])),
                    "pooled_oof": qwk(ys, ts.argmax(1))}
    msf = tmp / "multiseed.json"
    json.dump({"seedcells": ms_cells}, open(msf, "w"))
    # TCGA: 30 slides, labels 1..5, 45 UNI fold models, stored R1_08 probabilities = arm T
    t_ids = [f"TCGA-{i:02d}-DX1" for i in range(30)]
    ty = rng.integers(1, 6, 30)
    trows, srows, tt = [], [], {}
    for exp in EXPS:
        for seed in SEEDS:
            for k in FOLDS:
                T = _onehotish(np.clip(ty + rng.choice([-1, 0, 0, 1], 30), 0, 5), rng, sharp=1.5)
                N = T.copy() if exp == "SpatialMult_bestHP" else _onehotish(np.clip(T.argmax(1) + 1, 0, 5), rng, sharp=1.5)
                P = np.stack([T if p % 2 == 0 else _onehotish(T.argmax(1), rng, sharp=1.5) for p in range(N_PERM)])
                tt[(exp, seed, k)] = (T, N, P)
                base = {"cohort": "TCGA_DX", "encoder": "UNI", "exp": exp, "seed": seed, "fold": k, "slide_id": t_ids,
                        "label": ty, "n_patches": 500}
                trows.append(pd.concat([_rows(base, T, "T", -1)] + [_rows(base, P[p], "P", p) for p in range(N_PERM)]
                                       + [_rows(base, N, "N", -1)], ignore_index=True)[OUT_COLS])
                (out / "tcga" / "records").mkdir(parents=True, exist_ok=True)
                json.dump({"status": "done", "thresholds": GATE, "gate_pass": True, "abs_dqwk": 0.0, "agreement": 1.0,
                           "max_abs_prob_diff": 0.0}, open(out / "tcga" / "records" / f"tcga__UNI__{exp}__seed{seed}__fold{k}.json", "w"))
                for i, s in enumerate(t_ids):
                    srows.append({"protocol": "nested", "seed": seed, "exp": exp, "fold": k, "slide_id": s, "label": int(ty[i]),
                                  "cohort": "DX", "feature_source": "uni_v1_ours", "encoder": "UNI", "n_patches": 500, "ms": 1.0,
                                  **{PROB[j]: float(T[i, j]) for j in range(N_CLASSES)}})
    pd.concat(trows, ignore_index=True).sample(frac=1.0, random_state=1).to_csv(out / "tcga_arms_all.csv.gz", index=False, compression="gzip")
    s_csv = tmp / "r1_08.csv"
    pd.DataFrame(srows).to_csv(s_csv, index=False)
    r108 = {"cells": {"uni_v1_nested": {}}}
    for exp in EXPS:
        for seed in SEEDS:
            E = np.mean([tt[(exp, seed, k)][0] for k in FOLDS], axis=0)
            r108["cells"]["uni_v1_nested"][f"{seed}|{exp.replace('_bestHP', '')}"] = {
                "R2": {"cancer_only": qwk(ty, dec(E, "R2"))}, "R1": {"cancer_only": qwk(ty, dec(E, "R1"))}}
    r108f = tmp / "r1_08_results.json"
    json.dump(r108, open(r108f, "w"))
    args = ["--out-root", str(out), "--nested-root", str(nested), "--multiseed", str(msf), "--r1-08-results", str(r108f),
            "--r1-08-csv", str(s_csv), "--dest", str(tmp / "res")]
    R = main(args)
    assert R["checks"]["n_failed"] == 0 and R["checks"]["n_passed"] > 0, R["checks"]["failed"][:3]
    # 1 independent recomputation of every PANDA cell value
    for enc in ENCODERS:
        for exp in EXPS:
            for seed in SEEDS:
                c = R["panda"]["cells"][f"{enc}|{exp}|{seed}"]
                for rule in ("argmax", "R2"):
                    for k in FOLDS:
                        y, T, N, P = truth[(enc, exp, seed, k)]
                        o = np.argsort(np.array(folds[k]))                         # the analysis sorts slides by id
                        y, T, N, P = y[o], T[o], N[o], P[:, o]
                        f = c[rule]["per_fold"][str(k)]
                        qT = cohen_kappa_score(y, dec(T, rule), weights="quadratic", labels=LAB)
                        qN = cohen_kappa_score(y, dec(N, rule), weights="quadratic", labels=LAB)
                        qP = np.mean([cohen_kappa_score(y, dec(P[p], rule), weights="quadratic", labels=LAB) for p in range(N_PERM)])
                        assert abs(f["T"] - qT) < 1e-12 and abs(f["N"] - qN) < 1e-12 and abs(f["P"] - qP) < 1e-12
                        assert abs(c[rule]["diff_P_minus_T"]["by_fold"][str(k)] - (qP - qT)) < 1e-12      # matched by fold id
                        assert abs(c[rule]["diff_N_minus_T"]["by_fold"][str(k)] - (qN - qT)) < 1e-12
                    if exp == "SpatialMult_bestHP":                                # arm N identical to arm T
                        assert c[rule]["diff_N_minus_T"]["mean"] == 0.0 and c[rule]["changes"]["share_changed_N"] == 0.0
                assert c["expected_grade"]["mean_abs_dE_N"] == (0.0 if exp == "SpatialMult_bestHP" else c["expected_grade"]["mean_abs_dE_N"])
                ys = np.concatenate([truth[(enc, exp, seed, k)][0] for k in FOLDS])
                Ps = np.concatenate([truth[(enc, exp, seed, k)][3] for k in FOLDS], axis=1)
                Ts = np.concatenate([truth[(enc, exp, seed, k)][1] for k in FOLDS])
                share = float(np.mean([(Ps[p].argmax(1) != Ts.argmax(1)).mean() for p in range(N_PERM)]))
                assert abs(c["argmax"]["changes"]["share_changed_P"] - share) < 1e-12
                dE = float(np.mean([np.abs(expg(Ps[p]) - expg(Ts)).mean() for p in range(N_PERM)]))
                assert abs(c["expected_grade"]["mean_abs_dE_P"] - dE) < 1e-12
                pooledP = float(np.mean([qwk(ys, Ps[p].argmax(1)) for p in range(N_PERM)]))
                assert abs(c["argmax"]["pooled"]["P"] - pooledP) < 1e-12
    print("selftest 1 PASS: per-fold QWKs, fold-matched differences, pooled QWKs, changed shares and expected-grade "
          "changes equal an independent computation (rows shuffled in the files)")
    # 2 fold alignment: replicate keys and seed means
    s = R["panda"]["seed_avg"]["UNI|SpatialAdd_bestHP"]["argmax"]
    reps = s["diff_P_minus_T_replicates"]
    assert reps["n"] == 15 and reps["keys"][0] == "seed42|fold0" and reps["keys"][-1] == "seed44|fold4"
    want = [R["panda"]["cells"][f"UNI|SpatialAdd_bestHP|{sd}"]["argmax"]["diff_P_minus_T"]["by_fold"][str(k)] for sd in SEEDS for k in FOLDS]
    assert np.allclose(reps["values"], want, atol=0, rtol=0)
    assert abs(s["diff_P_minus_T_seed_means"]["mean"] - np.mean([R["panda"]["cells"][f"UNI|SpatialAdd_bestHP|{sd}"]["argmax"]["diff_P_minus_T"]["mean"] for sd in SEEDS])) < 1e-15
    print("selftest 2 PASS: the 15 replicates are keyed (seed, fold) and seed means average the per-seed fold means")
    # 3 paired() equals multiseed_analysis.paired of the project on random vectors
    ms_path = PROJECT / "papers/NCA 2026/revision_R1/analysis"
    if (ms_path / "multiseed_analysis.py").exists():
        sys.path.insert(0, str(ms_path))
        _stdout = sys.stdout
        import multiseed_analysis as MSA                                   # noqa: E402
        sys.stdout = _stdout
        for n in (5, 15):
            for _ in range(5):
                d = rng.normal(0.002, 0.004, n)
                a_, b_ = paired(d), MSA.paired(d)
                for key in ("n", "mean", "sd", "p_naive", "p_nb", "p_signflip"):
                    if key in b_:
                        assert np.isclose(a_[key], b_[key], rtol=0, atol=1e-15), (key, a_[key], b_[key])
                for key in ("ci_naive", "ci_nb"):
                    if key in b_:
                        assert np.allclose(a_[key], b_[key], rtol=0, atol=1e-15)
        print("selftest 3 PASS: paired() = multiseed_analysis.paired (n = 5 and n = 15)")
    else:
        print("selftest 3 skipped: multiseed_analysis.py not found")
    # 4 TCGA ensemble values against an independent computation
    for exp in EXPS:
        for seed in SEEDS:
            c = R["tcga"]["cells"][f"{exp}|{seed}"]
            o = np.argsort(np.array(t_ids))
            ET = np.mean([tt[(exp, seed, k)][0] for k in FOLDS], axis=0)[o]
            EN = np.mean([tt[(exp, seed, k)][1] for k in FOLDS], axis=0)[o]
            EP = np.stack([np.mean([tt[(exp, seed, k)][2][p] for k in FOLDS], axis=0)[o] for p in range(N_PERM)])
            yo = ty[o]
            for rule in ("R2", "R1"):
                e = c[rule]["ensemble"]
                assert abs(e["T"] - qwk(yo, dec(ET, rule))) < 1e-12 and abs(e["N"] - qwk(yo, dec(EN, rule))) < 1e-12
                assert abs(e["P"] - np.mean([qwk(yo, dec(EP[p], rule)) for p in range(N_PERM)])) < 1e-12
            if exp == "SpatialMult_bestHP":
                assert c["R2"]["ensemble"]["N_minus_T"] == 0.0 and c["ensemble_expected_grade"]["mean_abs_dE_N"] == 0.0
    print("selftest 4 PASS: TCGA five-fold ensembles (R2 and R1) equal an independent computation; arm N = T gives 0")
    # 5 a published value that is not reproduced stops the analysis before anything new is computed
    bad = json.load(open(msf))
    first = next(iter(bad["seedcells"]))
    bad["seedcells"][first]["mean"] += 0.01
    json.dump(bad, open(msf, "w"))
    print("selftest 5: one published value is now corrupted on purpose; the FAIL line below is expected")
    try:
        main(args)
        raise AssertionError("a failed reproduction check did not stop the analysis")
    except SystemExit as e:
        assert "STOPPED" in str(e)
    res = json.load(open(tmp / "res" / "r2_01_results.json"))
    assert res.get("stopped") and "panda" not in res
    print("selftest 5 PASS: a published value that is not reproduced stops the analysis (results contain the checks only)")
    # 6 a missing fold model stops the analysis unless --allow-incomplete
    bad["seedcells"][first]["mean"] = ms_cells[first]["mean"]
    json.dump(bad, open(msf, "w"))
    os.remove(out / "records" / "panda__UNI2-h__SpatialAdd_bestHP__seed43__fold2.json")
    try:
        main(args)
        raise AssertionError("a missing fold model did not stop the analysis")
    except SystemExit as e:
        assert "incomplete" in str(e)
    R2_ = main(args + ["--allow-incomplete"])
    c = R2_["panda"]["cells"]["UNI2-h|SpatialAdd_bestHP|43"]
    assert c["folds"] == [0, 1, 3, 4] and not c["complete"] and c["argmax"]["diff_P_minus_T"]["n"] == 4
    assert "p_nb" not in c["argmax"]["diff_P_minus_T"]
    assert not R2_["panda"]["seed_avg"]["UNI2-h|SpatialAdd_bestHP"]["complete"]
    print("selftest 6 PASS: a missing fold model stops the analysis; with --allow-incomplete the cell is flagged incomplete "
          "(4 folds, no Nadeau-Bengio term)")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"SELFTEST PASSED ({time.time() - t0:.0f} s)")
    return {"selftest": "PASSED"}


if __name__ == "__main__":
    main()
