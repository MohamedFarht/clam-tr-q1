"""r1_08_tcga_uni_nested.py -- analysis of the R1_08 outputs: TCGA-PRAD zero-shot evaluation of the 90 nested UNI v1 fold
models (seeds 42/43/44 x six configurations x five folds), the confirmatory H4 fixed by Amendment 1 and the pre-specified
sensitivity analyses (NCA R1 major revision NCAA-D-26-03151, 2026-11-03).

Governing documents (read before any R1_08 number was computed):
  ../14_R1_08_prespecification_2026-11-03.md  AMENDMENT 1 governs (author-confirmed 2026-11-03 13:46, commit 872790d)
  r1_08_analysis_plan.md                        items not superseded (gates, decoding, site-bias procedure, outputs)
  stat_audit/STAT_AUDIT_REPORT.md               D4: multiseed_analysis.py keeps ONE TCGA value per cell -> one row per cell

Inputs (Google Drive G:, named files only; nothing is listed or walked):
  CLAM_TR_Results/revision_R1/tcga_uni_nested/per_fold_probs.csv, summary_by_seed_exp.csv,
      run_info_2026-11-03T112049Z.json, gates/checkpoint_reproduction.json          R1_08 (48,960 rows = 90 models x 544 slides)
  Colab Notebooks/NCA_revision_R1/R1_08_tcga_uni_nested.ipynb                         executed notebook (provenance hash only)
  CLAM_TR_Results/revision_R1/tcga_uni_all6/per_fold_probs.csv                        R1_01 (submitted seed-42 UNI v1): slide ids
  CLAM_TR_Results/revision_R1/tcga_uni2h_all6/per_fold_probs.csv                      R1_05: nested UNI2-h arm, both DX sources
  CLAM_TR_Results/revision_R1/frozen_tumour_control/per_fold_probs_ts_tumour.csv      R1_07: frozen tumour TS, UNI v1 nested blocks
  TCGA_PRAD/labels.csv                                                                426 labelled DX slides (ISUP)
  CLAM_TR_Results/TCGA_PRAD/predictions_20x*.csv (via b1_common.load_tcga)            slide order of every earlier analysis
  local: multiseed_tables_final_2026-11-02.json, stat_audit/{a1_fold_qwk,a2_results}.json, r1_01_results.json,
      r1_05_results.json, r1_05_holm.json, r1_07_results.json, r1_03b_results.json, site_bias_results.json,
      h4_tcga_cells_primary.csv, h4_tcga_cells_sensitivity.csv
Method:
  Five-fold ENSEMBLE = mean of the five fold-model softmax vectors per (seed, configuration, slide). R1 = argmax; R2 (primary)
  = round(E[ISUP]) at T = 1 = b1_common.e_isup, the decoder of r1_01_tcga_uni_all_configs.py (numpy round-half-even, clipped).
  TCGA cell value per seed = cancer-only (426 DX) ensemble QWK; UNI v1 from R1_08, UNI2-h from the R1_05 nested arm with
  feature_source == reproduced_clam_pipeline; cell mean = mean over seeds 42/43/44; PANDA cell mean = three-seed mean of the
  nested outer-fold QWK (multiseed_tables_final_2026-11-02.json cells[*].mean).
  Confirmatory H4 (Amendment 1): Kendall tau-b between the 12 PANDA and the 12 TCGA cell means, two-sided p computed by scipy
  (exact null when there are no ties, i.e. the complete-enumeration permutation p), cross-checked by the Mahonian exact null
  and by 200,000 Monte Carlo permutations (r1_05 perm_p_tau convention, seed 20261030). Holm over H1-H4 with
  multiseed_analysis.py::holm, H1 raw p = 0.012545291939793958 (pre-specified), H2/H3 raw p from the independent audit at
  full precision (printed 0.8823 / 0.1421). Sensitivity only (never in Holm): per-seed taus, rule R1, UNI2-h provider archive,
  the interim pairings, within-encoder taus, the exploratory 16-cell extension with CLAM-SB/MB.
  External-table footnote a: nested UNI v1 three-seed mean +/- SD (ddof 1) of the cancer-only ensemble QWK under R2 and R1 and
  the difference to the submitted seed-42 value (r1_01_results.json).
  Per-seed site bias (RetNet, ABMIL; UNI v1 nested ensembles, R2): make_site_bias_table.py procedure verbatim (site = second
  barcode segment; n >= 4 sites + pooled small-site row + all slides; mean signed error with B = 2000 percentile bootstrap,
  default_rng(42); heterogeneity permutation 10,000, default_rng(42), on n >= 8 sites, n >= 4 sites and patient units).
  Frozen-tumour pairing (nested UNI v1): r1_07_frozen_tumour.py functions verbatim (ensemble -> patient level -> paired
  TS minus DX; duplicate-image patient TCGA-XK-AAJU excluded, n = 354; bootstrap default_rng(0) re-seeded per row, 10,000;
  Wilcoxon two-sided, zero_method 'wilcox', |shift| < 1e-12 snapped to 0).
Gates (before any number; the script stops if one fails): checkpoint gate PASS with the 90 expected current entries (recorded
  PANDA fold QWK within 1e-3, argmax agreement >= 0.99); 90 models x 544 slides, no duplicate rows; slide ids == R1_01;
  probabilities finite, >= 0, rows sum to 1 (1e-4); DX labels == labels.csv, TS labels == 0; run_info consistent;
  summary_by_seed_exp.csv recomputed (1e-9; counts exact). Section gates: R1_05 nested values == r1_05_results.json (1e-12);
  site-bias procedure reproduces site_bias_results.json on the published RetNet predictions; frozen TS-only values ==
  r1_07_results.json; CLAM 16-cell taus == r1_03b_results.json; interim taus == r1_05_results.json.
Outputs: r1_08_results.json (rewritten after every section; a re-run skips finished sections), tcga_cells_nested.csv (one row
  per cell = the three-seed mean; the input of multiseed_analysis.py --tcga).
Cross-check: run the UNMODIFIED multiseed_analysis.py with --tcga tcga_cells_nested.csv (a byte-identical copy run from a scratch
  folder writes its report there) and pass that report with --ms-report; its printed H4 tau / p and Holm values must equal ours.
Usage: python -P r1_08_tcga_uni_nested.py [--force SECTION ...] [--ms-report multiseed_r1_08_nested_h4.md]
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_common import AGG, ANALYSIS, e_isup, load_tcga, pct_ci, qwk  # noqa: E402

DRIVE = Path("G:/My Drive")
R1_DIR = DRIVE / "CLAM_TR_Results/revision_R1"
N_DIR = R1_DIR / "tcga_uni_nested"
U1_DIR = R1_DIR / "tcga_uni_all6"
U2_DIR = R1_DIR / "tcga_uni2h_all6"
FZ_DIR = R1_DIR / "frozen_tumour_control"
LABELS = DRIVE / "TCGA_PRAD/labels.csv"
NB_PATH = DRIVE / "Colab Notebooks/NCA_revision_R1/R1_08_tcga_uni_nested.ipynb"
RUN_INFO = N_DIR / "run_info_2026-11-03T112049Z.json"
OUT_JSON = ANALYSIS / "r1_08_results.json"
OUT_CELLS = ANALYSIS / "tcga_cells_nested.csv"

ENC = ["UNI", "UNI2-h"]
SEEDS = (42, 43, 44)
EXPS = [f"{a}_bestHP" for a in AGG]
PCOLS = [f"prob_{i}" for i in range(6)]
REPRO, PROV = "reproduced_clam_pipeline", "provider_trident_archive"
TS_SRC_UNI = "our_uni_v1_pipeline"
DX_SRC = "R1_08_uni_v1_nested"
DUP_PATIENT = "TCGA-XK-AAJU"
H1_RAW = 0.012545291939793958            # Amendment 1 item 3 (unchanged)
H1_ADJ_INTERIM = 0.05018116775917583     # r1_05_holm.json (interim H4)
SCHEDULE = {"abs_S_ge_38": 0.037636, "abs_S_le_36": 0.050181}   # Amendment 1 item 3, fixed before any R1_08 output
B_SITE, N_PERM_SITE = 2000, 10000
N_PERM_TAU, TAU_SEED = 200_000, 20261030
N_BOOT_FZ = 10000
SNAP = 1e-12
TOPK = {"DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"}   # Table 2 (components): all but ABMIL
FULL_ATTENTION = {"ABMIL", "CLAM_SB", "CLAM_MB"}
BLOCK = {"RetNet", "SpatialMultRetNet"}
SECTIONS = ["inputs", "gates", "cells", "h4", "sensitivity", "footnote", "site_bias", "frozen", "rankings"]
R = {}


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
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def save():
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(jsonable(R), indent=1), encoding="utf-8")
    tmp.replace(OUT_JSON)


def rj(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def file_meta(p):
    st = os.stat(p)
    return dict(path=str(p).replace("\\", "/"), bytes=int(st.st_size),
                mtime_local=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)), sha256=sha256(p))


class Gates:
    def __init__(self, section):
        self.rows = []
        R.setdefault("gates", {})[section] = self.rows

    def check(self, name, got, want, tol):
        ok = bool(abs(float(got) - float(want)) <= tol)
        self.rows.append(dict(status="PASS" if ok else "FAIL", name=name, got=float(got), want=float(want), tol=float(tol)))
        if not ok:
            print(f"GATE FAIL: {name}: got {got!r}, expected {want!r} (tol {tol})")
        return ok

    def flag(self, name, ok, detail=""):
        ok = bool(ok)
        self.rows.append(dict(status="PASS" if ok else "FAIL", name=name, detail=str(detail)[:400]))
        if not ok:
            print(f"GATE FAIL: {name}: {detail}")
        return ok

    def failed(self):
        return [r["name"] for r in self.rows if r["status"] == "FAIL"]


def mstat(v):
    v = np.asarray(v, float)
    return dict(values=v.tolist(), mean=float(v.mean()), sd1=float(v.std(ddof=1)) if v.size > 1 else None,
                min=float(v.min()), max=float(v.max()))


def ranks_desc(v):
    v = np.asarray(v, float)
    return (np.argsort(-v, kind="stable").argsort() + 1).tolist()


def mahonian(n):
    """Number of permutations of n items with k inversions, k = 0..n(n-1)/2 (exact Kendall null; as stat_audit/a5)."""
    c = [1]
    for i in range(1, n + 1):
        new = [0] * (len(c) + i - 1)
        for k, v in enumerate(c):
            for j in range(i):
                new[k + j] += v
        c = new
    return np.array(c, dtype=object)


def kendall(x, y, perm=False):
    """tau-b by scipy (two-sided p as the pre-specified code computes it) + S, the exact null and optional MC permutation."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size
    iu = np.triu_indices(n, 1)
    sx, sy = np.sign(x[iu[1]] - x[iu[0]]), np.sign(y[iu[1]] - y[iu[0]])
    S = int((sx * sy).sum())
    n0 = n * (n - 1) // 2
    kt = stats.kendalltau(x, y)
    out = dict(n=n, S=S, n_pairs=n0, tau_b=float(kt.statistic), p_two_sided=float(kt.pvalue),
               tied_pairs_x=int((sx == 0).sum()), tied_pairs_y=int((sy == 0).sum()), x=x.tolist(), y=y.tolist(),
               rank_x=ranks_desc(x), rank_y=ranks_desc(y))
    if out["tied_pairs_x"] == 0 and out["tied_pairs_y"] == 0:
        c = mahonian(n)
        tot = sum(c)
        Sv = np.array([n0 - 2 * k for k in range(len(c))])
        out.update(p_exact_two_sided=float(sum(c[k] for k in range(len(c)) if abs(Sv[k]) >= abs(S)) / tot),
                   p_exact_one_sided_greater=float(sum(c[k] for k in range(len(c)) if Sv[k] >= S) / tot),
                   p_exact_one_sided_less=float(sum(c[k] for k in range(len(c)) if Sv[k] <= S) / tot),
                   tau_equals_S_over_n_pairs=bool(abs(kt.statistic - S / n0) < 1e-12))
    if perm:
        out["permutation"] = perm_p_tau(x, y)
    return out


def perm_p_tau(x, y, n_perm=N_PERM_TAU, seed=TAU_SEED):
    """r1_05 / r1_03b perm_p_tau: the same RNG stream (rng.permutation(y) per draw, 1,000 per block) and the same counting
    rule; tau of each permuted vector computed as S / n_pairs, which equals scipy's tau-b when there are no ties."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    t0 = stats.kendalltau(x, y).statistic
    n = x.size
    iu = np.triu_indices(n, 1)
    sx = np.sign(x[iu[1]] - x[iu[0]])
    assert (sx != 0).all() and len(set(y.tolist())) == n, "ties: vectorised tau would differ from tau-b"
    n0 = len(iu[0])
    ge = ab = 0
    for _ in range(n_perm // 1000):
        Y = np.array([rng.permutation(y) for _ in range(1000)])
        t = (np.sign(Y[:, iu[1]] - Y[:, iu[0]]) * sx).sum(1) / n0
        ge += int((t >= t0 - 1e-12).sum())
        ab += int((np.abs(t) >= abs(t0) - 1e-12).sum())
    return dict(one_sided_greater=(ge + 1) / (n_perm + 1), two_sided=(ab + 1) / (n_perm + 1), n_perm=n_perm, seed=seed)


def holm(p):
    """multiseed_analysis.py::holm verbatim."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def r1dec(P):
    return np.asarray(P).argmax(1)


def cell_names():
    return [f"{e}|{a}" for e in ENC for a in AGG]


# ----------------------------------------------------------------------------------------------------------------------
# section: inputs (metadata + sha256)
# ----------------------------------------------------------------------------------------------------------------------
def section_inputs():
    t0 = time.time()
    files = [N_DIR / "per_fold_probs.csv", N_DIR / "summary_by_seed_exp.csv", RUN_INFO, N_DIR / "gates" / "checkpoint_reproduction.json",
             NB_PATH, U1_DIR / "per_fold_probs.csv", U2_DIR / "per_fold_probs.csv", FZ_DIR / "per_fold_probs_ts_tumour.csv", LABELS]
    local = ["multiseed_tables_final_2026-11-02.json", "stat_audit/a1_fold_qwk.json", "stat_audit/a2_results.json", "r1_01_results.json",
             "r1_05_results.json", "r1_05_holm.json", "r1_07_results.json", "r1_03b_results.json", "site_bias_results.json",
             "h4_tcga_cells_primary.csv", "h4_tcga_cells_sensitivity.csv", "b1_common.py", "multiseed_analysis.py"]
    R["inputs"] = {str(p.relative_to(DRIVE)).replace("\\", "/"): file_meta(p) for p in files}
    R["inputs"].update({f"analysis/{f}": file_meta(ANALYSIS / f) for f in local})
    R["versions"] = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                         scipy=__import__("scipy").__version__, sklearn=__import__("sklearn").__version__)
    R["stage_done"]["inputs"] = True
    save()
    print(f"[inputs] metadata + sha256 of {len(R['inputs'])} files in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------------------------------
# section: gates (always re-run; stop on failure)
# ----------------------------------------------------------------------------------------------------------------------
def section_gates(D):
    G = Gates("gates")
    info = {}
    # ---- checkpoint reproduction gate written by the notebook
    g = rj(N_DIR / "gates" / "checkpoint_reproduction.json")
    E90 = {f"nested|{s}|{e}|{k}" for s in SEEDS for e in EXPS for k in range(5)}
    cur = g.get("current_entries", [])
    G.flag("checkpoint gate: PASS flag is True", g.get("PASS") is True, g.get("PASS"))
    G.flag("checkpoint gate: failed list empty", g.get("failed") == [], g.get("failed"))
    G.flag("checkpoint gate: not a dry run", g.get("dry_run") is False, g.get("dry_run"))
    G.flag("checkpoint gate: thresholds = |dQWK| <= 1e-3 and agreement >= 0.99",
           g.get("thresholds") == {"max_abs_dqwk": 0.001, "min_agreement": 0.99}, g.get("thresholds"))
    G.flag("checkpoint gate: 90 current entries = the expected (seed, configuration, fold) set",
           len(cur) == 90 and len(set(cur)) == 90 and set(cur) == E90, len(cur))
    G.flag("checkpoint gate: results hold exactly the 90 current entries", set(g["results"]) == E90, sorted(set(g["results"]) ^ E90)[:4])
    a1 = rj(ANALYSIS / "stat_audit" / "a1_fold_qwk.json")
    per, dq, agr, a1d, nfb = {}, [], [], [], 0
    for key in sorted(E90):
        r = g["results"].get(key, {})
        v = r.get("tried", {}).get(r.get("variant"), {})
        d = abs(float(v.get("qwk_recomputed", np.nan)) - float(r.get("qwk_recorded_predictions", np.nan)))
        ok = (r.get("pass") is True and v.get("pass") is True and v.get("finite") is True and r.get("dry_run") is False
              and d <= 1e-3 and float(v.get("agreement", 0)) >= 0.99)
        dq.append(d); agr.append(float(v.get("agreement", np.nan))); nfb += int(v.get("n_fp32_fallback") or 0)
        _, s, e, k = key.split("|")
        a1d.append(abs(float(r.get("qwk_recorded_predictions", np.nan)) - a1["nested"][s]["UNI"][e.replace("_bestHP", "")][int(k)]))
        per[key] = dict(qwk_recorded=r.get("qwk_recorded_predictions"), qwk_recomputed=v.get("qwk_recomputed"), abs_dqwk=d,
                        agreement=v.get("agreement"), variant=r.get("variant"), selected_epoch=r.get("selected_epoch"), ok=ok)
    G.flag("checkpoint gate: every one of the 90 entries passes (recomputed here from the entry fields)", all(p["ok"] for p in per.values()),
           [k for k, p in per.items() if not p["ok"]][:4])
    G.check("checkpoint gate: max |recomputed - recorded PANDA fold QWK| <= 1e-3", max(dq), 0.0, 1e-3)
    G.check("checkpoint gate: min argmax agreement >= 0.99", min(agr), 1.0, 0.01)
    G.check("recorded PANDA fold QWK = stat-audit nested fold QWK (a1_fold_qwk.json), 90 entries", max(a1d), 0.0, 1e-12)
    info["checkpoint_gate"] = dict(n_entries=len(per), max_abs_dqwk=max(dq), min_agreement=min(agr), n_fp32_fallback_total=nfb,
                                   variants=sorted({p["variant"] for p in per.values()}), utc=g.get("utc"),
                                   max_abs_diff_recorded_vs_stat_audit=max(a1d))
    # ---- R1_08 per-fold probabilities
    pf = pd.read_csv(N_DIR / "per_fold_probs.csv")
    cols = ["protocol", "seed", "exp", "fold", "slide_id", "label", "cohort", "feature_source", "encoder", "n_patches", "ms"] + PCOLS
    G.flag("R1_08 per_fold_probs.csv columns", list(pf.columns) == cols, list(pf.columns))
    G.flag("R1_08 rows = 48,960", len(pf) == 48960, len(pf))
    G.flag("protocol 'nested' only", set(pf["protocol"]) == {"nested"}, set(pf["protocol"]))
    G.flag("encoder 'UNI' only", set(pf["encoder"]) == {"UNI"}, set(pf["encoder"]))
    G.flag("feature_source 'uni_v1_ours' only", set(pf["feature_source"]) == {"uni_v1_ours"}, set(pf["feature_source"]))
    G.flag("seeds 42, 43, 44", set(pf["seed"]) == set(SEEDS), set(pf["seed"]))
    G.flag("the six configurations", set(pf["exp"]) == set(EXPS), set(pf["exp"]))
    G.flag("folds 0-4", set(pf["fold"]) == set(range(5)), set(pf["fold"]))
    m = pf.groupby(["seed", "exp", "fold"]).agg(n=("slide_id", "size"), u=("slide_id", "nunique"))
    G.flag("90 fold models", len(m) == 90, len(m))
    G.flag("544 rows = 544 distinct slides per fold model", bool(((m["n"] == 544) & (m["u"] == 544)).all()))
    ndup = int(pf.duplicated(["seed", "exp", "fold", "slide_id"]).sum())
    G.flag("no duplicate (seed, configuration, fold, slide) rows", ndup == 0, ndup)
    coh = pf.groupby(["seed", "exp", "fold", "cohort"]).size().unstack()
    G.flag("426 DX + 118 TS rows per fold model", set(pf["cohort"]) == {"DX", "TS"} and bool((coh["DX"] == 426).all() and (coh["TS"] == 118).all()))
    P = pf[PCOLS].to_numpy(float)
    G.flag("probabilities finite", bool(np.isfinite(P).all()), int((~np.isfinite(P)).sum()))
    G.flag("probabilities >= 0", bool((P >= 0).all()), float(np.nanmin(P)))
    G.check("max |row sum - 1| <= 1e-4", float(np.abs(P.sum(1) - 1).max()), 0.0, 1e-4)
    info["max_abs_row_sum_minus_1"] = float(np.abs(P.sum(1) - 1).max())
    # ---- slide ids vs R1_01 and the slide order of every earlier analysis
    r101 = pd.read_csv(U1_DIR / "per_fold_probs.csv")
    dx_ids, ts_ids = set(pf.loc[pf.cohort == "DX", "slide_id"]), set(pf.loc[pf.cohort == "TS", "slide_id"])
    c1, b1 = set(r101.loc[r101.cohort == "cancer", "slide_id"]), set(r101.loc[r101.cohort == "benign", "slide_id"])
    G.flag("DX slide ids == R1_01 cancer slide ids (426)", dx_ids == c1 and len(dx_ids) == 426, len(dx_ids ^ c1))
    G.flag("TS slide ids == R1_01 benign slide ids (118)", ts_ids == b1 and len(ts_ids) == 118, len(ts_ids ^ b1))
    G.flag("slide ids == load_tcga() (predictions_20x*.csv)", dx_ids == set(D["ids_c"]) and ts_ids == set(D["ids_b"]))
    # ---- labels
    lab = pd.read_csv(LABELS)
    sl = lab.set_index("slide_id")["isup_grade"]
    G.flag("labels.csv: 426 unique slide ids = the DX slide set", lab["slide_id"].is_unique and set(lab["slide_id"]) == dx_ids and len(lab) == 426, len(lab))
    dxr = pf[pf.cohort == "DX"]
    nmis = int((dxr["label"].to_numpy() != sl.reindex(dxr["slide_id"]).to_numpy()).sum())
    G.flag("DX labels == labels.csv isup_grade (all 38,340 DX rows)", nmis == 0 and len(dxr) == 38340, nmis)
    G.flag("TS labels == 0 (all 10,620 TS rows)", bool((pf.loc[pf.cohort == "TS", "label"] == 0).all()) and int((pf.cohort == "TS").sum()) == 10620)
    G.flag("labels.csv == load_tcga() cancer labels", bool(np.array_equal(sl.reindex(D["ids_c"]).to_numpy(int), D["y_c"])))
    # ---- bag sizes (information: same feature cache as R1_01)
    npu = pf.groupby("slide_id")["n_patches"].nunique()
    G.flag("n_patches constant per slide", bool((npu == 1).all()))
    np08 = pf.drop_duplicates("slide_id").set_index("slide_id")["n_patches"]
    np01 = r101.drop_duplicates("slide_id").set_index("slide_id")["n_patches"]
    info["n_patches_mismatch_vs_R1_01"] = int((np08.reindex(np01.index).to_numpy() != np01.to_numpy()).sum())
    # ---- run info
    ri = rj(RUN_INFO)
    G.flag("run_info: 90 models, 544 slides, 48,960 rows, not a dry run, fp32 inference, UNI v1 features of our pipeline",
           ri.get("n_models") == 90 and ri.get("n_slides") == 544 and ri.get("n_rows") == 48960 and ri.get("dry_run") is False
           and ri.get("infer_precision") == "fp32" and ri.get("feature_source") == "uni_v1_ours", {k: ri.get(k) for k in ("n_models", "n_slides", "n_rows", "dry_run", "infer_precision")})
    info["run_info"] = {k: ri.get(k) for k in ("notebook", "gpu", "n_models", "n_slides", "n_rows", "infer_precision", "feature_source", "wall_min", "utc", "gate_variants_used")}
    # ---- arrays in load_tcga() slide order
    y_c = D["y_c"]
    pf["agg"] = pf["exp"].str.replace("_bestHP", "", regex=False)
    arr = {}
    for (s, a), g_ in pf.groupby(["seed", "agg"]):
        Pc, Pb = np.zeros((5, 426, 6)), np.zeros((5, 118, 6))
        for k in range(5):
            gk = g_[g_["fold"] == k]
            dc = gk[gk.cohort == "DX"].set_index("slide_id")
            db = gk[gk.cohort == "TS"].set_index("slide_id")
            Pc[k] = dc.loc[D["ids_c"], PCOLS].to_numpy(float)
            Pb[k] = db.loc[D["ids_b"], PCOLS].to_numpy(float)
            assert np.array_equal(dc.loc[D["ids_c"], "label"].to_numpy(int), y_c)
        arr[(int(s), a)] = (Pc, Pb)
    G.flag("18 (seed, configuration) model sets", len(arr) == 18, len(arr))
    # ---- recompute the notebook's summary_by_seed_exp.csv
    sm = pd.read_csv(N_DIR / "summary_by_seed_exp.csv")
    G.flag("summary_by_seed_exp.csv: 18 rows", len(sm) == 18, len(sm))
    worst = 0.0
    for r in sm.itertuples(index=False):
        a = r.exp.replace("_bestHP", "")
        Pc, Pb = arr[(int(r.seed), a)]
        Ec, Eb = Pc.mean(0), Pb.mean(0)
        fa = [qwk(y_c, r1dec(Pc[k])) for k in range(5)]
        fe = [qwk(y_c, e_isup(Pc[k])) for k in range(5)]
        got = dict(fold_argmax_mean=np.mean(fa), fold_argmax_sd=np.std(fa, ddof=1), fold_eisup_mean=np.mean(fe), fold_eisup_sd=np.std(fe, ddof=1),
                   ens_argmax=qwk(y_c, r1dec(Ec)), ens_eisup=qwk(y_c, e_isup(Ec)))
        for c, v in got.items():
            worst = max(worst, abs(v - getattr(r, c)))
            G.check(f"summary_by_seed_exp {r.seed}|{a}|{c}", v, getattr(r, c), 1e-9)
        for c, v in dict(n_slides=426, n_fold_models=5, benign_isup0_argmax=int((r1dec(Eb) == 0).sum()),
                         benign_isup0_eisup=int((e_isup(Eb) == 0).sum())).items():
            G.check(f"summary_by_seed_exp {r.seed}|{a}|{c}", v, getattr(r, c), 0)
        G.flag(f"summary_by_seed_exp {r.seed}|{a}: feature_source / protocol", r.feature_source == "uni_v1_ours" and r.protocol == "nested")
    info["summary_csv_max_abs_diff"] = worst
    # ---- decoder identity: b1_common.e_isup (clip 1e-10 + renormalise) vs plain round(E[ISUP]) on the raw probabilities
    nd = 0
    for (Pc, Pb) in arr.values():
        for P_ in [Pc.mean(0), Pb.mean(0)] + [Pc[k] for k in range(5)] + [Pb[k] for k in range(5)]:
            raw = np.clip(np.round((P_ * np.arange(6)).sum(1)).astype(int), 0, 5)
            nd += int((raw != e_isup(P_)).sum())
    info["decoder_b1_vs_raw_round_differences"] = nd
    R["gates_info"] = info
    fails = G.failed()
    R["gates_failed"] = fails
    save()
    print(f"[gates] {len(G.rows)} checks, {len(fails)} failed; summary CSV max |diff| {worst:.2e}; decoder differences {nd}")
    if fails:
        print("STOP: a gate failed; no number is reported.")
        sys.exit(1)
    return dict(pf=pf, r101=r101, arr=arr, lab=lab)


# ----------------------------------------------------------------------------------------------------------------------
# section: cells (per-seed values and three-seed means)
# ----------------------------------------------------------------------------------------------------------------------
def section_cells(D, data):
    G = Gates("cells")
    y_c, y_b, y_f = D["y_c"], D["y_b"], D["y_f"]
    r20 = [np.random.default_rng(s).choice(len(y_b), 20, replace=False) for s in range(1, 21)]
    uni = {}
    for (s, a), (Pc, Pb) in sorted(data["arr"].items()):
        Ec, Eb = Pc.mean(0), Pb.mean(0)
        o = {}
        for rule, dec in (("R2", e_isup), ("R1", r1dec)):
            pc, pb = dec(Ec), dec(Eb)
            m20 = np.array([qwk(np.concatenate([y_c, y_b[i]]), np.concatenate([pc, pb[i]])) for i in r20])
            err = pc - y_c
            o[rule] = dict(cancer_only=qwk(y_c, pc), matched20_mean=float(m20.mean()), matched20_sd1=float(m20.std(ddof=1)),
                           full=qwk(y_f, np.concatenate([pc, pb])), benign_isup0=int((pb == 0).sum()),
                           mean_signed_error_cancer=float(err.mean()), frac_over=float((err > 0).mean()), frac_under=float((err < 0).mean()),
                           frac_abs_ge2=float((np.abs(err) >= 2).mean()), pred_isup5_frac=float((pc == 5).mean()))
        o["fold_models"] = {f"cancer_{rule}": mstat([qwk(y_c, dec(Pc[k])) for k in range(5)]) for rule, dec in (("R2", e_isup), ("R1", r1dec))}
        o["fold_models"]["full_R2"] = mstat([qwk(y_f, np.concatenate([e_isup(Pc[k]), e_isup(Pb[k])])) for k in range(5)])
        o["mean_expected_isup_cancer"] = float((Ec * np.arange(6)).sum(1).mean())
        uni[f"{s}|{a}"] = o
    # ---- UNI2-h nested arm of R1_05 (cancer-only DX, both feature sources)
    u2 = pd.read_csv(U2_DIR / "per_fold_probs.csv")
    u2 = u2[(u2["protocol"] == "nested") & (u2["cohort"] == "DX")].copy()
    u2["agg"] = u2["exp"].str.replace("_bestHP", "", regex=False)
    P = u2[PCOLS].to_numpy(float)
    G.flag("R1_05 nested DX rows = 3 seeds x 6 configurations x 2 sources x 5 folds x 426", len(u2) == 76680, len(u2))
    G.flag("R1_05 nested DX probabilities finite", bool(np.isfinite(P).all()))
    G.check("R1_05 nested DX max |row sum - 1|", float(np.abs(P.sum(1) - 1).max()), 0.0, 1e-4)
    r105 = rj(ANALYSIS / "r1_05_results.json")["configs"]
    u2h = {}
    for (s, a, fs), g_ in u2.groupby(["seed", "agg", "feature_source"]):
        Pc = np.zeros((5, 426, 6))
        for k in range(5):
            dc = g_[g_["fold"] == k].set_index("slide_id")
            assert len(dc) == 426 and dc.index.is_unique
            Pc[k] = dc.loc[D["ids_c"], PCOLS].to_numpy(float)
            assert np.array_equal(dc.loc[D["ids_c"], "label"].to_numpy(int), y_c), "R1_05 DX labels differ"
        Ec = Pc.mean(0)
        o = dict(R2=dict(cancer_only=qwk(y_c, e_isup(Ec)), mean_signed_error_cancer=float((e_isup(Ec) - y_c).mean())),
                 R1=dict(cancer_only=qwk(y_c, r1dec(Ec))),
                 fold_models=dict(cancer_R2=mstat([qwk(y_c, e_isup(Pc[k])) for k in range(5)])))
        ref = r105[f"nested|{int(s)}|{a}|{fs}"]
        G.check(f"R1_05 nested {s}|{a}|{fs} R2 cancer-only = r1_05_results.json", o["R2"]["cancer_only"], ref["R2"]["cancer_only"]["qwk"], 1e-12)
        G.check(f"R1_05 nested {s}|{a}|{fs} R1 cancer-only = r1_05_results.json", o["R1"]["cancer_only"], ref["R1"]["cancer_only"]["qwk"], 1e-12)
        u2h[f"{int(s)}|{a}|{fs}"] = o
    G.flag("36 UNI2-h nested model sets (3 seeds x 6 configurations x 2 sources)", len(u2h) == 36, len(u2h))
    del u2, P
    # ---- cell means
    def cellset(uni_rule, u2_rule, u2_src):
        out = {}
        for a in AGG:
            v = [uni[f"{s}|{a}"][uni_rule]["cancer_only"] for s in SEEDS]
            out[f"UNI|{a}"] = dict(per_seed=dict(zip(map(str, SEEDS), v)), mean=float(np.mean(v)), sd1=float(np.std(v, ddof=1)))
        for a in AGG:
            v = [u2h[f"{s}|{a}|{u2_src}"][u2_rule]["cancer_only"] for s in SEEDS]
            out[f"UNI2-h|{a}"] = dict(per_seed=dict(zip(map(str, SEEDS), v)), mean=float(np.mean(v)), sd1=float(np.std(v, ddof=1)))
        return out
    means = dict(R2_primary=cellset("R2", "R2", REPRO), R1=cellset("R1", "R1", REPRO), R2_uni2h_provider_archive=cellset("R2", "R2", PROV))
    # cross-check: the UNI2-h nested three-seed means equal the interim sensitivity CSV (built by r1_05 from the same arm)
    sens = pd.read_csv(ANALYSIS / "h4_tcga_cells_sensitivity.csv")
    for a in AGG:
        v = float(sens[(sens.encoder == "UNI2-h") & (sens.aggregator == a)]["qwk"].iloc[0])
        G.check(f"UNI2-h nested R2 three-seed mean {a} = h4_tcga_cells_sensitivity.csv", means["R2_primary"][f"UNI2-h|{a}"]["mean"], v, 1e-12)
    # ---- the confirmatory input: one row per cell (three-seed mean), the format of h4_tcga_cells_primary.csv
    rows = [dict(encoder=n.split("|")[0], aggregator=n.split("|")[1], seed="mean_42_43_44", qwk=means["R2_primary"][n]["mean"]) for n in cell_names()]
    df = pd.DataFrame(rows)
    assert len(df) == 12 and not df.duplicated(["encoder", "aggregator"]).any()
    df.to_csv(OUT_CELLS, index=False, float_format="%.17g")
    # read back exactly as multiseed_analysis.py does (csv.DictReader + float(); pandas' default parser is not round-trip exact)
    import csv
    with open(OUT_CELLS, encoding="utf-8") as fh:
        back = {(r["encoder"], r["aggregator"]): float(r["qwk"]) for r in csv.DictReader(fh)}
    G.check("tcga_cells_nested.csv round trip via csv + float() (max |diff|)",
            max(abs(back[(r["encoder"], r["aggregator"])] - r["qwk"]) for r in rows), 0.0, 0.0)
    R["cells"] = dict(uni_v1_nested=uni, uni2h_nested=u2h, cell_means=means, cells_order=cell_names(),
                      confirmatory_input_csv=dict(path="analysis/tcga_cells_nested.csv", sha256=sha256(OUT_CELLS), n_rows=len(df),
                                                  note="one row per cell = mean over seeds 42/43/44 of the cancer-only R2 ensemble QWK; "
                                                       "UNI v1 = R1_08 (our features), UNI2-h = R1_05 nested, reproduced_clam_pipeline"))
    R["cells_gates_failed"] = G.failed()
    save()
    print("[cells] UNI v1 nested R2 cancer-only three-seed means:",
          {a: round(means["R2_primary"][f"UNI|{a}"]["mean"], 4) for a in AGG}, "| gates failed:", len(G.failed()))


# ----------------------------------------------------------------------------------------------------------------------
# section: confirmatory H4 + Holm over H1-H4
# ----------------------------------------------------------------------------------------------------------------------
def panda_means():
    ms = rj(ANALYSIS / "multiseed_tables_final_2026-11-02.json")
    a1 = rj(ANALYSIS / "stat_audit" / "a1_fold_qwk.json")
    P = {n: ms["cells"][n]["mean"] for n in cell_names()}
    Ps = {s: {n: ms["cells"][n]["seed_means"][str(s)] for n in cell_names()} for s in SEEDS}
    chk = max(abs(P[n] - float(np.mean([np.mean(a1["nested"][str(s)][n.split("|")[0]][n.split("|")[1]]) for s in SEEDS]))) for n in cell_names())
    return P, Ps, chk, ms


def section_h4():
    G = Gates("h4")
    P, Ps, chk, ms = panda_means()
    G.check("PANDA cell means: multiseed_tables_final = mean of the stat-audit nested fold QWK (max |diff|)", chk, 0.0, 1e-12)
    T = R["cells"]["cell_means"]["R2_primary"]
    names = cell_names()
    x = np.array([P[n] for n in names]); y = np.array([T[n]["mean"] for n in names])
    k = kendall(x, y, perm=True)
    G.flag("no ties among the 12 PANDA cell means or the 12 TCGA cell means", k["tied_pairs_x"] == 0 and k["tied_pairs_y"] == 0,
           (k["tied_pairs_x"], k["tied_pairs_y"]))
    if "p_exact_two_sided" in k:
        G.check("scipy two-sided p = Mahonian exact two-sided p", k["p_two_sided"], k["p_exact_two_sided"], 1e-12)
        G.flag("tau-b = S / 66", k["tau_equals_S_over_n_pairs"])
    k.update(cells_order=names, panda_source="multiseed_tables_final_2026-11-02.json cells[*].mean (nested; mean over seeds of the fold-mean QWK)",
             tcga_source="cells.cell_means.R2_primary (UNI v1 = R1_08; UNI2-h = R1_05 nested, reproduced_clam_pipeline; three-seed means)",
             p_used="p_two_sided (scipy kendalltau, two-sided; exact null because there are no ties; Amendment 1 item 2)")
    R["h4_confirmatory"] = k
    # ---- Holm over H1-H4
    ms_h1 = ms["pairs"]["UNI|ABMIL|RetNet"]["p_nb"]
    G.check("H1 raw p = pre-specified value (Amendment 1 item 3)", ms_h1, H1_RAW, 0.0)
    a2 = rj(ANALYSIS / "stat_audit" / "a2_results.json")["H2_H3_seed_averaged_RM_ANOVA"]
    h2, h3 = a2["Encoder"]["p"], a2["Encoder x Aggregator"]["p"]
    G.flag("H2 raw p rounds to 0.8823 and H3 raw p to 0.1421 (the printed values)", round(h2, 4) == 0.8823 and round(h3, 4) == 0.1421, (h2, h3))
    raw = dict(H1=H1_RAW, H2=h2, H3=h3, H4=k["p_two_sided"])
    adj = dict(zip(raw, holm(list(raw.values()))))
    absS = abs(k["S"])
    branch = "abs_S_ge_38" if absS >= 38 else ("abs_S_le_36" if absS <= 36 else "impossible_odd")
    G.flag("|S| is even (n = 12 without ties), so the pre-fixed schedule covers it", absS % 2 == 0, absS)
    G.check(f"H1 Holm-adjusted p = the value fixed in advance for {branch}", adj["H1"], SCHEDULE[branch], 5e-7)
    met = bool(adj["H1"] < 0.05)
    adj3 = dict(zip(["H1", "H2", "H3"], holm([raw["H1"], raw["H2"], raw["H3"]])))
    R["holm_H1_H3_reference"] = dict(adjusted=adj3, note="Holm over H1-H3 only (as already reported, 0.0376 for H1); the pre-specified family is H1-H4")
    R["holm_H1_H4"] = dict(raw=raw, adjusted=adj, order_smallest_first=[list(raw)[i] for i in np.argsort(list(raw.values()))],
                           h1_misses_alpha_by=float(adj["H1"] - 0.05),
                           h1_adjusted=adj["H1"], h1_adjusted_interim=H1_ADJ_INTERIM, h4_adjusted=adj["H4"],
                           branch=branch, schedule=SCHEDULE, criterion_alpha=0.05, h1_criterion_met=met,
                           decision_rule_methods=("Methods 2.7: if the H1 test is not significant after adjustment, the aggregator gain is "
                                                  "reported as not reproducible across seeds"),
                           decision=("pre-specified family-wise criterion met" if met else
                                     "pre-specified family-wise criterion missed: the aggregator gain is reported as not reproducible across seeds"),
                           h2_h3_source="stat_audit/a2_results.json H2_H3_seed_averaged_RM_ANOVA (full precision of the printed 0.8823 / 0.1421)")
    R["h4_gates_failed"] = G.failed()
    save()
    print(f"[h4] tau_b = {k['tau_b']:+.4f}, S = {k['S']}, two-sided p = {k['p_two_sided']:.6f} (perm {k['permutation']['two_sided']:.6f}); "
          f"Holm H1 = {adj['H1']:.6f} ({'met' if met else 'missed'}), H4 adj = {adj['H4']:.6f}; gates failed: {len(G.failed())}")


# ----------------------------------------------------------------------------------------------------------------------
# section: sensitivity analyses (none enters Holm)
# ----------------------------------------------------------------------------------------------------------------------
def section_sensitivity():
    G = Gates("sensitivity")
    P, Ps, _, _ = panda_means()
    names = cell_names()
    CM = R["cells"]["cell_means"]
    x = np.array([P[n] for n in names])
    out = {}
    T = CM["R2_primary"]
    out["per_seed_matched_panda"] = {str(s): kendall(np.array([Ps[s][n] for n in names]), np.array([T[n]["per_seed"][str(s)] for n in names])) for s in SEEDS}
    out["per_seed_three_seed_panda"] = {str(s): kendall(x, np.array([T[n]["per_seed"][str(s)] for n in names])) for s in SEEDS}
    out["rule_R1"] = kendall(x, np.array([CM["R1"][n]["mean"] for n in names]))
    out["uni2h_provider_archive"] = kendall(x, np.array([CM["R2_uni2h_provider_archive"][n]["mean"] for n in names]))
    out["within_encoder_nested"] = {e: kendall(x[i * 6:(i + 1) * 6], np.array([T[n]["mean"] for n in names[i * 6:(i + 1) * 6]])) for i, e in enumerate(ENC)}
    # interim pairings (already reported) recomputed from the CSVs r1_05 wrote
    def csv_cells(fn):
        d = pd.read_csv(ANALYSIS / fn)
        return np.array([float(d[(d.encoder == n.split("|")[0]) & (d.aggregator == n.split("|")[1])]["qwk"].iloc[-1]) for n in names])
    Tp, Tsn = csv_cells("h4_tcga_cells_primary.csv"), csv_cells("h4_tcga_cells_sensitivity.csv")
    out["interim_primary_pairing"] = kendall(x, Tp)
    out["interim_sensitivity_pairing"] = kendall(x, Tsn)
    h4old = rj(ANALYSIS / "r1_05_results.json")["h4"]
    G.check("interim primary tau = r1_05_results.json", out["interim_primary_pairing"]["tau_b"], h4old["primary"]["tau"], 1e-12)
    G.check("interim sensitivity tau = r1_05_results.json", out["interim_sensitivity_pairing"]["tau_b"], h4old["sensitivity_seed_mean"]["tau"], 1e-12)
    # mixed: nested UNI v1 (R1_08) with the interim UNI2-h cells (seed-42 submitted protocol, ABMIL nested seed 42)
    out["nested_uni_v1_with_interim_uni2h"] = kendall(x, np.concatenate([[T[n]["mean"] for n in names[:6]], Tp[6:]]))
    # exploratory 16-cell extension with CLAM-SB / CLAM-MB (post hoc; r1_03b construction)
    b = rj(ANALYSIS / "r1_03b_results.json")
    clam = ["CLAM_SB", "CLAM_MB"]
    Pc = np.array([b["panda"]["cells"][f"UNI|{c}"]["mean"] for c in clam] + [b["panda"]["cells"][f"UNI2-h|{c}"]["mean"] for c in clam])
    Tc_s42 = np.array([b["tcga_models"][f"UNI|42|{c}|uni_v1"]["R2"]["ensemble"]["cancer_only"]["qwk"] for c in clam]
                      + [b["tcga_models"][f"UNI2-h|42|{c}|reproduced"]["R2"]["ensemble"]["cancer_only"]["qwk"] for c in clam])
    Tc_sm = np.array([b["tcga_seed_average_uni"][c]["R2"]["cancer"]["ensemble_mean_over_seeds"] for c in clam]
                     + [b["tcga_models"][f"UNI2-h|42|{c}|reproduced"]["R2"]["ensemble"]["cancer_only"]["qwk"] for c in clam])
    chk_p = kendall(np.concatenate([x, Pc]), np.concatenate([Tp, Tc_s42]))
    chk_s = kendall(np.concatenate([x, Pc]), np.concatenate([Tsn, Tc_sm]))
    G.check("16-cell interim primary tau = r1_03b_results.json", chk_p["tau_b"], b["rank_exploratory"]["tau16_primary"]["tau"], 1e-12)
    G.check("16-cell interim sensitivity tau = r1_03b_results.json", chk_s["tau_b"], b["rank_exploratory"]["tau16_sensitivity"]["tau"], 1e-12)
    out["clam16_interim_reproduced"] = dict(
        primary=dict(tau_b=chk_p["tau_b"], p_two_sided=chk_p["p_two_sided"],
                     p_perm_two_sided_r1_03b=b["rank_exploratory"]["tau16_primary"]["permutation"]["two_sided"]),
        sensitivity=dict(tau_b=chk_s["tau_b"], p_two_sided=chk_s["p_two_sided"],
                         p_perm_two_sided_r1_03b=b["rank_exploratory"]["tau16_sensitivity"]["permutation"]["two_sided"]),
        note="interim 16-cell values as reported (r1_03b), recomputed here; tau reproduced to 1e-12")
    out["clam16_nested_exploratory"] = kendall(np.concatenate([x, Pc]), np.concatenate([[T[n]["mean"] for n in names], Tc_sm]), perm=True)
    out["clam16_nested_exploratory"]["cells_order"] = names + [f"UNI|{c}" for c in clam] + [f"UNI2-h|{c}" for c in clam]
    out["clam16_nested_exploratory"]["note"] = ("EXPLORATORY, post hoc: twelve nested cells (three-seed means) + CLAM cells (PANDA: UNI v1 three-seed "
                                                "mean, UNI2-h seed 42; TCGA: UNI v1 three-seed mean of the ensembles, UNI2-h seed 42)")
    per_seed_clam = {c: [b["tcga_models"][f"UNI|{s}|{c}|uni_v1"]["R2"]["ensemble"]["cancer_only"]["qwk"] for s in SEEDS] for c in clam}
    for c in clam:
        G.check(f"{c} UNI v1 per-seed ensemble list is in seed order 42/43/44 (max |diff|)",
                max(abs(u - v) for u, v in zip(per_seed_clam[c], b["tcga_seed_average_uni"][c]["R2"]["cancer"]["ensemble_per_seed"])), 0.0, 0.0)
        G.check(f"{c} UNI v1 three-seed mean = mean of the per-seed ensembles", float(np.mean(per_seed_clam[c])),
                b["tcga_seed_average_uni"][c]["R2"]["cancer"]["ensemble_mean_over_seeds"], 1e-12)
    out["clam_cells"] = dict(panda=dict(zip(["UNI|CLAM_SB", "UNI|CLAM_MB", "UNI2-h|CLAM_SB", "UNI2-h|CLAM_MB"], Pc.tolist())),
                             tcga_three_seed_uni_v1_seed42_uni2h=dict(zip(["UNI|CLAM_SB", "UNI|CLAM_MB", "UNI2-h|CLAM_SB", "UNI2-h|CLAM_MB"], Tc_sm.tolist())),
                             tcga_seed42=dict(zip(["UNI|CLAM_SB", "UNI|CLAM_MB", "UNI2-h|CLAM_SB", "UNI2-h|CLAM_MB"], Tc_s42.tolist())),
                             tcga_uni_v1_per_seed=per_seed_clam)
    out["note"] = "Sensitivity / exploratory only; none of these enters Holm (Amendment 1 item 5)."
    sens_12 = {f"per_seed_matched_panda_{s}": out["per_seed_matched_panda"][str(s)]["tau_b"] for s in SEEDS}
    sens_12.update({f"per_seed_three_seed_panda_{s}": out["per_seed_three_seed_panda"][str(s)]["tau_b"] for s in SEEDS})
    sens_12.update({k: out[k]["tau_b"] for k in ("rule_R1", "uni2h_provider_archive", "interim_primary_pairing", "interim_sensitivity_pairing",
                                                 "nested_uni_v1_with_interim_uni2h")})
    out["summary_twelve_cell_sensitivity_taus"] = dict(taus=sens_12, n=len(sens_12), n_negative=int(sum(v < 0 for v in sens_12.values())),
                                                       min=float(min(sens_12.values())), max=float(max(sens_12.values())),
                                                       min_p_two_sided=float(min(out[k]["p_two_sided"] for k in ("rule_R1", "uni2h_provider_archive", "interim_primary_pairing",
                                                                                                             "interim_sensitivity_pairing", "nested_uni_v1_with_interim_uni2h"))))
    R["h4_sensitivity"] = out
    R["sensitivity_gates_failed"] = G.failed()
    save()
    print("[sensitivity] per-seed matched taus:", {s: round(v["tau_b"], 4) for s, v in out["per_seed_matched_panda"].items()},
          "| R1:", round(out["rule_R1"]["tau_b"], 4), "| provider:", round(out["uni2h_provider_archive"]["tau_b"], 4),
          "| CLAM16:", round(out["clam16_nested_exploratory"]["tau_b"], 4), "| gates failed:", len(G.failed()))


# ----------------------------------------------------------------------------------------------------------------------
# section: external-table footnote a
# ----------------------------------------------------------------------------------------------------------------------
def section_footnote():
    r101 = rj(ANALYSIS / "r1_01_results.json")["configs"]
    U = R["cells"]["uni_v1_nested"]
    out = {}
    for a in AGG:
        o = {}
        for rule in ("R2", "R1"):
            v = np.array([U[f"{s}|{a}"][rule]["cancer_only"] for s in SEEDS])
            sub = r101[a][rule]["cancer_only"]["qwk"]
            o[rule] = dict(per_seed=dict(zip(map(str, SEEDS), v.tolist())), mean=float(v.mean()), sd1=float(v.std(ddof=1)),
                           min=float(v.min()), max=float(v.max()), submitted_seed42=sub, mean_minus_submitted=float(v.mean() - sub),
                           per_seed_minus_submitted=dict(zip(map(str, SEEDS), (v - sub).tolist())),
                           n_seeds_below_submitted=int((v < sub).sum()))
            for comp, key, subkey in (("matched20", "matched20_mean", ("matched20", "mean")), ("full", "full", ("full", "qwk"))):
                w = np.array([U[f"{s}|{a}"][rule][key] for s in SEEDS])
                o[f"{rule}_{comp}"] = dict(per_seed=dict(zip(map(str, SEEDS), w.tolist())), mean=float(w.mean()), sd1=float(w.std(ddof=1)),
                                           submitted_seed42=r101[a][rule][subkey[0]][subkey[1]], mean_minus_submitted=float(w.mean() - r101[a][rule][subkey[0]][subkey[1]]))
            o[f"{rule}_benign_isup0"] = dict(per_seed=dict(zip(map(str, SEEDS), [U[f"{s}|{a}"][rule]["benign_isup0"] for s in SEEDS])),
                                             submitted_seed42=r101[a][rule]["benign_isup0"])
        o["R2_mean_signed_error_cancer"] = dict(per_seed=dict(zip(map(str, SEEDS), [U[f"{s}|{a}"]["R2"]["mean_signed_error_cancer"] for s in SEEDS])),
                                                mean=float(np.mean([U[f"{s}|{a}"]["R2"]["mean_signed_error_cancer"] for s in SEEDS])),
                                                submitted_seed42=r101[a]["signed_error"]["mean"])
        o["fold_model_cancer_R2_mean_per_seed"] = dict(zip(map(str, SEEDS), [U[f"{s}|{a}"]["fold_models"]["cancer_R2"]["mean"] for s in SEEDS]))
        out[a] = o
    d2 = np.array([out[a]["R2"]["mean_minus_submitted"] for a in AGG])
    out["summary"] = dict(R2_mean_minus_submitted_range=[float(d2.min()), float(d2.max())],
                          n_configs_nested_mean_below_submitted_R2=int((d2 < 0).sum()),
                          R2_three_seed_mean_range=[float(min(out[a]["R2"]["mean"] for a in AGG)), float(max(out[a]["R2"]["mean"] for a in AGG))])
    R["footnote_a"] = out
    save()
    print("[footnote] nested UNI v1 R2 mean +/- SD:", {a: f"{out[a]['R2']['mean']:.4f}+/-{out[a]['R2']['sd1']:.4f}" for a in AGG})


# ----------------------------------------------------------------------------------------------------------------------
# section: per-seed site bias (make_site_bias_table.py procedure verbatim)
# ----------------------------------------------------------------------------------------------------------------------
def safe_qwk(y, p):
    if len(set(y.tolist())) == 1 and len(set(p.tolist())) == 1:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return qwk(y, p)


def site_stats(y, p, pats, rng, label):
    n = len(y)
    err = p - y
    idx = [rng.integers(0, n, n) for _ in range(B_SITE)]
    bq = np.array([safe_qwk(y[i], p[i]) for i in idx])
    be = np.array([err[i].mean() for i in idx])
    return dict(site=label, n=int(n), n_patients=int(len(set(pats.tolist()))), bias=float(err.mean()), bias_ci=pct_ci(be),
                qwk=safe_qwk(y, p), qwk_ci=pct_ci(bq) if np.isfinite(bq).any() else [float("nan")] * 2,
                qwk_boot_undefined=int(np.sum(~np.isfinite(bq))), pred5=float(np.mean(p == 5)), true5=float(np.mean(y == 5)),
                label_sd=float(y.std()), exploratory=bool(n < 8), few_patients=bool(n >= 8 and len(set(pats.tolist())) < 8),
                over_graded=float(np.mean(err > 0)), exact=float(np.mean(err == 0)), under_graded=float(np.mean(err < 0)))


def between_var(sv, ev, sites):
    ms = np.array([ev[sv == s].mean() for s in sites])
    ns = np.array([(sv == s).sum() for s in sites])
    return float((ns * (ms - ev.mean()) ** 2).sum() / ns.sum())


def heterogeneity(site, err, sites, rng):
    m = np.isin(site, sites)
    sv, ev = site[m], err[m]
    obs = between_var(sv, ev, sites)
    perm = np.array([between_var(sv, rng.permutation(ev), sites) for _ in range(N_PERM_SITE)])
    kw = stats.kruskal(*[ev[sv == s] for s in sites])
    return dict(n_sites=len(sites), n_slides=int(m.sum()), between_var=obs, perm_p=float((np.sum(perm >= obs - 1e-15) + 1) / (N_PERM_SITE + 1)),
                n_perm=N_PERM_SITE, kw_H=float(kw.statistic), kw_p=float(kw.pvalue))


def site_bias_run(y, p, site, pats):
    err = p - y
    counts = {s: int((site == s).sum()) for s in sorted(set(site.tolist()))}
    big4 = sorted([s for s, c in counts.items() if c >= 4], key=lambda s: (-counts[s], s))
    big8 = [s for s in big4 if counts[s] >= 8]
    small = sorted([s for s, c in counts.items() if c < 4], key=lambda s: (-counts[s], s))
    rng = np.random.default_rng(42)
    rows = [site_stats(y[site == s], p[site == s], pats[site == s], rng, s) for s in big4]
    ms = np.isin(site, small)
    pooled = site_stats(y[ms], p[ms], pats[ms], rng, f"{len(small)} sites with n <= 3 (pooled)")
    pooled["exploratory"] = True
    pooled["sites"] = small
    overall = site_stats(y, p, pats, rng, "All cancer slides")
    overall["exploratory"] = False
    rng_h = np.random.default_rng(42)
    het8 = heterogeneity(site, err, big8, rng_h)
    het4 = heterogeneity(site, err, big4, rng_h)
    upat = sorted(set(pats.tolist()))
    pat_site = np.array([site[pats == u][0] for u in upat])
    pat_err = np.array([err[pats == u].mean() for u in upat])
    pat_counts = {s: int((pat_site == s).sum()) for s in set(pat_site.tolist())}
    big8p = sorted([s for s, c in pat_counts.items() if c >= 8], key=lambda s: (-pat_counts[s], s))
    het8p = heterogeneity(pat_site, pat_err, big8p, rng_h)
    het8p["sites"] = big8p
    q4 = np.array([r["qwk"] for r in rows]); sd4 = np.array([r["label_sd"] for r in rows]); keep8 = np.array([r["n"] >= 8 for r in rows])
    rho4, rho8 = stats.spearmanr(q4, sd4), stats.spearmanr(q4[keep8], sd4[keep8])
    return dict(sites=rows, pooled_small_sites=pooled, overall=overall, heterogeneity_n_ge_8=het8, heterogeneity_n_ge_4=het4,
                heterogeneity_patient_level_ge_8_patients=het8p,
                spearman_qwk_vs_label_sd_n_ge_4=dict(rho=float(rho4.statistic), p=float(rho4.pvalue), n_sites=int(len(q4))),
                spearman_qwk_vs_label_sd_n_ge_8=dict(rho=float(rho8.statistic), p=float(rho8.pvalue), n_sites=int(keep8.sum())),
                n_sites_ge8_bias_ci_above_0=sum(1 for r in rows if r["n"] >= 8 and r["bias_ci"][0] > 0),
                n_sites_ge4_bias_ci_above_0=sum(1 for r in rows if r["bias_ci"][0] > 0),
                n_sites_ge8_bias_positive=sum(1 for r in rows if r["n"] >= 8 and r["bias"] > 0),
                n_sites_ge8=len(big8), n_sites_ge4=len(big4), site_counts_all=counts)


def section_site_bias(D, data):
    G = Gates("site_bias")
    t0 = time.time()
    y, site, pats = D["y_c"], D["site_c"], D["pat_c"]
    # procedure gate: the published RetNet predictions must reproduce site_bias_results.json exactly
    ref = rj(ANALYSIS / "site_bias_results.json")
    g = site_bias_run(y, e_isup(D["P_c"]), site, pats)
    G.flag("site list and order = site_bias_results.json", [r["site"] for r in g["sites"]] == [r["site"] for r in ref["sites"]])

    def _d(u, v):          # NaN-safe difference (the reference JSON stores NaN as null)
        fu = u is not None and bool(np.isfinite(u))
        fv = v is not None and bool(np.isfinite(v))
        if not fu and not fv:
            return 0.0
        return abs(float(u) - float(v)) if (fu and fv) else float("inf")
    dmax = 0.0
    for a, b in zip(g["sites"] + [g["pooled_small_sites"], g["overall"]], ref["sites"] + [ref["pooled_small_sites"], ref["overall"]]):
        for f in ("bias", "qwk", "pred5", "true5", "label_sd"):
            dmax = max(dmax, _d(a[f], b[f]))
        for f in ("bias_ci", "qwk_ci"):
            dmax = max(dmax, max(_d(u, v) for u, v in zip(a[f], b[f])))
        dmax = max(dmax, abs(a["qwk_boot_undefined"] - b["qwk_boot_undefined"]), abs(a["n"] - b["n"]), abs(a["n_patients"] - b["n_patients"]))
    for h in ("heterogeneity_n_ge_8", "heterogeneity_n_ge_4", "heterogeneity_patient_level_ge_8_patients"):
        for f in ("between_var", "perm_p", "kw_H", "kw_p"):
            dmax = max(dmax, _d(g[h][f], ref[h][f]))
    G.check("procedure reproduces site_bias_results.json on the published RetNet predictions (max |diff| over all fields)", dmax, 0.0, 1e-12)
    G.check("n sites with n >= 8 whose CI lies above 0 (published: 12)", g["n_sites_ge8_bias_ci_above_0"], ref["n_sites_ge8_bias_ci_above_0"], 0)
    if G.failed():
        R["site_bias_per_seed"] = dict(status="procedure gate failed; per-seed results not computed", gates_failed=G.failed())
        R["site_bias_gates_failed"] = G.failed()
        save()
        print("[site bias] procedure gate FAILED; skipped")
        return
    runs = {}
    U = data["arr"]
    for agg in ("RetNet", "ABMIL"):
        for s in SEEDS:
            Pc, _ = U[(s, agg)]
            runs[f"{s}|{agg}"] = site_bias_run(y, e_isup(Pc.mean(0)), site, pats)
            r = runs[f"{s}|{agg}"]
            print(f"  site bias {s}|{agg}: overall {r['overall']['bias']:+.3f}; positive at {r['n_sites_ge8_bias_positive']} / {r['n_sites_ge8']}; "
                  f"CI > 0 at {r['n_sites_ge8_bias_ci_above_0']}; het p {r['heterogeneity_n_ge_8']['perm_p']:.4f} ({time.time() - t0:.0f}s)")
    # summary across seeds
    summ = {}
    big4 = [r["site"] for r in ref["sites"]]
    big8 = [r["site"] for r in ref["sites"] if r["n"] >= 8]
    pub = {r["site"]: r["bias"] for r in ref["sites"]}
    for agg in ("RetNet", "ABMIL"):
        per_site = {}
        for st in big4 + ["pooled", "overall"]:
            def pick(r):
                if st == "pooled":
                    return r["pooled_small_sites"]
                if st == "overall":
                    return r["overall"]
                return next(x for x in r["sites"] if x["site"] == st)
            v = np.array([pick(runs[f"{s}|{agg}"])["bias"] for s in SEEDS])
            ci = [pick(runs[f"{s}|{agg}"])["bias_ci"] for s in SEEDS]
            per_site[st] = dict(n=pick(runs[f"42|{agg}"])["n"], bias_per_seed=dict(zip(map(str, SEEDS), v.tolist())), mean=float(v.mean()),
                                sd1=float(v.std(ddof=1)), n_seeds_positive=int((v > 0).sum()), n_seeds_negative=int((v < 0).sum()),
                                n_seeds_ci_above_0=int(sum(c[0] > 0 for c in ci)), n_seeds_ci_below_0=int(sum(c[1] < 0 for c in ci)),
                                inference_site=st in big8)
        B8 = np.array([[per_site[st]["bias_per_seed"][str(s)] for st in big8] for s in SEEDS])   # seeds x 15 sites
        pubv = np.array([pub[st] for st in big8])
        summ[agg] = dict(
            per_site=per_site,
            per_seed=dict((str(s), dict(overall_bias=runs[f"{s}|{agg}"]["overall"]["bias"], overall_bias_ci=runs[f"{s}|{agg}"]["overall"]["bias_ci"],
                                        n_sites_ge8_positive=runs[f"{s}|{agg}"]["n_sites_ge8_bias_positive"],
                                        n_sites_ge8_ci_above_0=runs[f"{s}|{agg}"]["n_sites_ge8_bias_ci_above_0"],
                                        site_bias_range_ge8=[float(B8[i].min()), float(B8[i].max())],
                                        het8_perm_p=runs[f"{s}|{agg}"]["heterogeneity_n_ge_8"]["perm_p"], het8_kw_p=runs[f"{s}|{agg}"]["heterogeneity_n_ge_8"]["kw_p"],
                                        het4_perm_p=runs[f"{s}|{agg}"]["heterogeneity_n_ge_4"]["perm_p"],
                                        het8p_perm_p=runs[f"{s}|{agg}"]["heterogeneity_patient_level_ge_8_patients"]["perm_p"],
                                        spearman_vs_published_retnet_seed42=float(stats.spearmanr(B8[i], pubv).statistic)))
                          for i, s in enumerate(SEEDS)),
            n_inference_sites=len(big8),
            n_inference_sites_positive_all_three_seeds=int(sum(per_site[st]["n_seeds_positive"] == 3 for st in big8)),
            n_inference_sites_negative_all_three_seeds=int(sum(per_site[st]["n_seeds_negative"] == 3 for st in big8)),
            n_inference_sites_sign_agree_all_three=int(sum(per_site[st]["n_seeds_positive"] in (0, 3) and per_site[st]["n_seeds_negative"] in (0, 3) for st in big8)),
            n_inference_sites_ci_above_0_all_three=int(sum(per_site[st]["n_seeds_ci_above_0"] == 3 for st in big8)),
            spearman_between_seeds={f"{a}-{b}": float(stats.spearmanr(B8[i], B8[j]).statistic) for (i, a), (j, b) in
                                    [((0, 42), (1, 43)), ((0, 42), (2, 44)), ((1, 43), (2, 44))]},
            het8_perm_p_max_over_seeds=float(max(runs[f"{s}|{agg}"]["heterogeneity_n_ge_8"]["perm_p"] for s in SEEDS)))
    # descriptive: all six configurations, sign of the per-site mean signed error (no bootstrap)
    desc = {}
    for a in AGG:
        for s in SEEDS:
            Pc, _ = U[(s, a)]
            err = e_isup(Pc.mean(0)) - y
            v = np.array([err[site == st].mean() for st in big8])
            desc[f"{s}|{a}"] = dict(overall_bias=float(err.mean()), n_inference_sites_positive=int((v > 0).sum()), n_inference_sites=len(big8))
    R["site_bias_per_seed"] = dict(procedure="make_site_bias_table.py verbatim (B = 2000 percentile bootstrap, default_rng(42); "
                                             "10,000 heterogeneity permutations, default_rng(42)); rule R2 on the nested five-fold ensembles",
                                   published_reference=dict(retnet_seed42_submitted_overall_bias=ref["overall"]["bias"],
                                                            n_sites_ge8_ci_above_0=ref["n_sites_ge8_bias_ci_above_0"],
                                                            het8_perm_p=ref["heterogeneity_n_ge_8"]["perm_p"]),
                                   runs=runs, summary=summ, descriptive_all_configs=desc, gates_failed=G.failed())
    R["site_bias_gates_failed"] = G.failed()
    save()
    print(f"[site bias] done in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------------------------------
# section: frozen-tumour pairing for the nested UNI v1 models (r1_07_frozen_tumour.py functions verbatim)
# ----------------------------------------------------------------------------------------------------------------------
N7 = 6
PROB7 = [f"prob_{i}" for i in range(N7)]
GROUP7 = ["encoder", "dx_source", "ts_source", "protocol", "seed", "exp"]


def expected_isup(P):
    return (np.asarray(P, dtype=np.float64) * np.arange(N7)).sum(1)


def decode_eisup7(P):
    return np.clip(np.round(expected_isup(P)).astype(int), 0, N7 - 1)


def decode_argmax7(P):
    return np.asarray(P, dtype=np.float64).argmax(1)


def qwk7(y, yhat):
    return float(cohen_kappa_score(np.asarray(y).astype(int), np.asarray(yhat).astype(int), weights="quadratic", labels=list(range(N7))))


def bootstrap_mean_ci(x, n_boot=N_BOOT_FZ, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(int(n_boot), x.size))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def wilcox_p(s, snap=False):
    s = np.asarray(s, dtype=float)
    if snap:
        s = np.where(np.abs(s) < SNAP, 0.0, s)
    try:
        return float(wilcoxon(s, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(s != 0) else 1.0
    except ValueError:
        return float("nan")


def patient_of7(slide_ids):
    return pd.Series(slide_ids).astype(str).str[:12].values


def ensemble7(df, group_cols):
    return df.groupby(list(group_cols) + ["slide_id"], as_index=False)[PROB7].mean()


def patient_level7(ens, group_cols):
    e = ens.copy()
    e["patient"] = patient_of7(e["slide_id"])
    agg = {**{c: "mean" for c in PROB7}, "slide_id": "count"}
    return e.groupby(list(group_cols) + ["patient"], as_index=False).agg(agg).rename(columns={"slide_id": "n_slides"})


def paired_table7(dx_pat, ts_pat, on_cols, patient_labels):
    m = dx_pat.merge(ts_pat, on=list(on_cols) + ["patient"], suffixes=("_dx", "_ts"))
    Pdx = m[[f"{c}_dx" for c in PROB7]].values
    Pts = m[[f"{c}_ts" for c in PROB7]].values
    m["label"] = m["patient"].map(patient_labels)
    m["dx_expected"], m["ts_expected"] = expected_isup(Pdx), expected_isup(Pts)
    m["dx_eisup"], m["ts_eisup"] = decode_eisup7(Pdx), decode_eisup7(Pts)
    m["dx_argmax"], m["ts_argmax"] = decode_argmax7(Pdx), decode_argmax7(Pts)
    m["shift_expected"] = m["ts_expected"] - m["dx_expected"]
    m["shift_eisup"] = m["ts_eisup"] - m["dx_eisup"]
    m["shift_argmax"] = m["ts_argmax"] - m["dx_argmax"]
    m["same_label_eisup"] = m["dx_eisup"] == m["ts_eisup"]
    m["same_label_argmax"] = m["dx_argmax"] == m["ts_argmax"]
    return m


def summary_row7(g, snap=False):
    s = g["shift_expected"].values.astype(float)
    lo, hi = bootstrap_mean_ci(s)
    y = g["label"].values.astype(int)
    return {"n_patients": int(len(g)), "mean_shift_expected": float(s.mean()), "ci95_lo": lo, "ci95_hi": hi,
            "median_shift_expected": float(np.median(s)), "wilcoxon_p": wilcox_p(s, snap),
            "mean_abs_shift_expected": float(np.abs(s).mean()), "mean_shift_eisup": float(g["shift_eisup"].mean()),
            "mean_shift_argmax": float(g["shift_argmax"].mean()),
            "frac_same_label_eisup": float(g["same_label_eisup"].mean()),
            "frac_same_label_argmax": float(g["same_label_argmax"].mean()),
            "qwk_dx_eisup": qwk7(y, g["dx_eisup"].values), "qwk_ts_eisup": qwk7(y, g["ts_eisup"].values),
            "qwk_dx_argmax": qwk7(y, g["dx_argmax"].values), "qwk_ts_argmax": qwk7(y, g["ts_argmax"].values)}


def extra_row_stats7(g):
    s = g["shift_expected"].values.astype(float)
    y = g["label"].values.astype(int)
    up = (g["ts_eisup"] > g["dx_eisup"]).values
    down = (g["ts_eisup"] < g["dx_eisup"]).values
    out = {"sd_shift_expected": float(np.std(s, ddof=1)),
           "n_shift_expected_pos": int((s > 0).sum()), "n_shift_expected_neg": int((s < 0).sum()),
           "n_ts_higher_eisup": int(up.sum()), "n_ts_lower_eisup": int(down.sum()),
           "n_same_eisup": int((~up & ~down).sum()),
           "frac_within1_eisup": float((np.abs(g["shift_eisup"].values) <= 1).mean()),
           "qwk_dx_vs_ts_eisup": qwk7(g["dx_eisup"].values, g["ts_eisup"].values),
           "mean_dx_expected": float(g["dx_expected"].mean()), "mean_ts_expected": float(g["ts_expected"].mean()),
           "signed_error_dx_eisup": float((g["dx_eisup"].values - y).mean()),
           "signed_error_ts_eisup": float((g["ts_eisup"].values - y).mean()),
           "signed_error_dx_argmax": float((g["dx_argmax"].values - y).mean()),
           "signed_error_ts_argmax": float((g["ts_argmax"].values - y).mean()),
           "n_dx_eisup_isup0": int((g["dx_eisup"] == 0).sum()), "n_ts_eisup_isup0": int((g["ts_eisup"] == 0).sum()),
           "n_dx_argmax_isup0": int((g["dx_argmax"] == 0).sum()), "n_ts_argmax_isup0": int((g["ts_argmax"] == 0).sum()),
           "mean_p0_dx": float(g["prob_0_dx"].mean()), "mean_p0_ts": float(g["prob_0_ts"].mean()),
           "n_dx_eisup_isup5": int((g["dx_eisup"] == 5).sum()), "n_ts_eisup_isup5": int((g["ts_eisup"] == 5).sum())}
    pl = {}
    for k in range(1, N7):
        gk = g[g["label"] == k]
        pl[str(k)] = {"n": int(len(gk)), "mean_shift_expected": float(gk["shift_expected"].mean()) if len(gk) else None,
                      "mean_dx_expected": float(gk["dx_expected"].mean()) if len(gk) else None,
                      "mean_ts_expected": float(gk["ts_expected"].mean()) if len(gk) else None}
    out["per_label"] = pl
    return out


def section_frozen(D, data):
    G = Gates("frozen")
    t0 = time.time()
    lab = data["lab"].copy()
    lab["patient"] = patient_of7(lab["slide_id"])
    assert (lab["patient"] == lab["submitter_id"]).all()
    plabel = lab.groupby("submitter_id")["isup_grade"].agg(lambda s: int(s.mode().iloc[0])).to_dict()
    ts = pd.read_csv(FZ_DIR / "per_fold_probs_ts_tumour.csv")
    G.flag("per_fold_probs_ts_tumour.csv rows = 83,425 (as R1_07)", len(ts) == 83425, len(ts))
    ts = ts[(ts["encoder"] == "UNI") & (ts["protocol"] == "nested")].copy()
    G.flag("nested UNI v1 TS rows = 90 models x 355 slides", len(ts) == 31950, len(ts))
    G.flag("nested UNI v1 TS feature source = our UNI v1 pipeline", set(ts["feature_source"]) == {TS_SRC_UNI}, set(ts["feature_source"]))
    G.flag("nested UNI v1 TS blocks = 3 seeds x 6 configurations, 5 folds each",
           ts.groupby(["seed", "exp"])["fold"].nunique().eq(5).all() and ts.groupby(["seed", "exp"]).ngroups == 18)
    P = ts[PROB7].to_numpy(float)
    G.flag("TS probabilities finite and rows sum to 1 (1e-4)", bool(np.isfinite(P).all() and np.abs(P.sum(1) - 1).max() < 1e-4))
    # DX side = R1_08 DX rows
    dx = data["pf"]
    dx = dx[dx["cohort"] == "DX"][["seed", "exp", "fold", "slide_id"] + PCOLS].copy()
    dx = dx.assign(encoder="UNI", dx_source=DX_SRC, protocol="nested")
    G5 = ["encoder", "dx_source", "protocol", "seed", "exp"]
    dx_ens = ensemble7(dx, G5)
    t = ts.rename(columns={"feature_source": "ts_source"})
    ts_ens = ensemble7(t, ["encoder", "ts_source", "protocol", "seed", "exp"])
    on = ["encoder", "protocol", "seed", "exp"]
    dx_pat = patient_level7(dx_ens, on + ["dx_source"])
    ts_pat = patient_level7(ts_ens, on + ["ts_source"])
    paired = paired_table7(dx_pat, ts_pat, on, plabel)
    paired = paired.sort_values(GROUP7 + ["patient"], kind="mergesort").reset_index(drop=True)
    G.flag("paired rows = 18 blocks x 355 patients", len(paired) == 6390 and paired.groupby(GROUP7).ngroups == 18 and paired["patient"].nunique() == 355,
           (len(paired), paired.groupby(GROUP7).ngroups, paired["patient"].nunique()))
    G.flag("every TS patient has one TS slide", set(paired["n_slides_ts"].unique()) == {1})
    G.flag("patient labels = mode rule (labels.csv)", bool((paired["label"] == paired["patient"].map(plabel)).all()))
    # TS-only values must equal those R1_07 stored for these blocks (n = 354, duplicate patient excluded)
    r7 = rj(ANALYSIS / "r1_07_results.json")
    tso_ref = r7["ts_only_uni_nested_no_dx_pairing_yet"]
    tsu = ts_ens[~pd.Series(patient_of7(ts_ens["slide_id"])).isin({DUP_PATIENT}).values]
    dmax = 0.0
    for (seed, exp), g in tsu.groupby(["seed", "exp"]):
        Pt = g[PROB7].values
        yy = pd.Series(patient_of7(g["slide_id"])).map(plabel).values
        ref = tso_ref[f"{seed}/{exp}"]
        dmax = max(dmax, abs(qwk7(yy, decode_eisup7(Pt)) - ref["qwk_ts_eisup"]), abs(expected_isup(Pt).mean() - ref["mean_ts_expected"]),
                   abs(int((decode_eisup7(Pt) == 0).sum()) - ref["n_ts_eisup_isup0"]), abs(len(g) - ref["n"]))
    G.check("TS-only nested UNI v1 values = r1_07_results.json ts_only_uni_nested_no_dx_pairing_yet (max |diff|)", dmax, 0.0, 1e-12)
    # duplicate-image patient: equal bag sizes and near-identical probabilities in the nested blocks too
    dup = paired[paired["patient"] == DUP_PATIENT]
    dd = float(np.abs(dup[[f"{c}_dx" for c in PROB7]].values - dup[[f"{c}_ts" for c in PROB7]].values).max())
    tsn = ts[ts["slide_id"].str[:12] == DUP_PATIENT]["n_patches"].unique().tolist()
    dxn = data["pf"][(data["pf"]["cohort"] == "DX") & (data["pf"]["slide_id"].str[:12] == DUP_PATIENT)]["n_patches"].unique().tolist()
    dup_info = dict(patient=DUP_PATIENT, n_dx_slides=int(dup["n_slides_dx"].iloc[0]), max_abs_prob_diff_over_18_nested_blocks=dd,
                    ts_n_patches=tsn, dx_n_patches=dxn, same_bag_size=tsn == dxn)
    # primary: duplicate patient removed
    prim = paired[paired["patient"] != DUP_PATIENT].reset_index(drop=True)
    rows = {}
    for key, g in prim.groupby(GROUP7, sort=True):
        enc, dxs, tss, prot, seed, exp = key
        assert len(g) == 354
        rec = {"key": f"{enc}/{dxs}/{prot}/{int(seed)}/{exp}"}
        rec.update(dict(zip(GROUP7, key)))
        rec.update(summary_row7(g, snap=True))
        rec.update(extra_row_stats7(g))
        rec["ci_excludes_zero"] = bool(rec["ci95_hi"] < 0 or rec["ci95_lo"] > 0)
        rec["direction"] = "frozen lower" if rec["mean_shift_expected"] < 0 else "frozen higher"
        rows[f"{int(seed)}|{exp.replace('_bestHP', '')}"] = rec
    G.flag("18 paired rows with n = 354", len(rows) == 18 and all(r["n_patients"] == 354 for r in rows.values()))
    v = np.array([r["mean_shift_expected"] for r in rows.values()])
    fam = dict(n_rows=len(rows), n_negative=int((v < 0).sum()), n_ci_below_zero=int(sum(r["ci95_hi"] < 0 for r in rows.values())),
               n_ci_above_zero=int(sum(r["ci95_lo"] > 0 for r in rows.values())), n_ci_covers_zero=int(sum(r["ci95_lo"] <= 0 <= r["ci95_hi"] for r in rows.values())),
               min_mean_shift=float(v.min()), max_mean_shift=float(v.max()), mean_of_mean_shifts=float(v.mean()),
               n_wilcoxon_p_below_005=int(sum(r["wilcoxon_p"] < 0.05 for r in rows.values())),
               qwk_dx_eisup_range=[float(min(r["qwk_dx_eisup"] for r in rows.values())), float(max(r["qwk_dx_eisup"] for r in rows.values()))],
               qwk_ts_eisup_range=[float(min(r["qwk_ts_eisup"] for r in rows.values())), float(max(r["qwk_ts_eisup"] for r in rows.values()))],
               n_rows_qwk_ts_below_dx_eisup=int(sum(r["qwk_ts_eisup"] < r["qwk_dx_eisup"] for r in rows.values())),
               n_rows_ts_more_isup0_than_dx_eisup=int(sum(r["n_ts_eisup_isup0"] > r["n_dx_eisup_isup0"] for r in rows.values())),
               n_rows_mean_p0_ts_above_dx=int(sum(r["mean_p0_ts"] > r["mean_p0_dx"] for r in rows.values())))
    sa = {}
    for a in AGG:
        ms_ = [rows[f"{s}|{a}"]["mean_shift_expected"] for s in SEEDS]
        sa[a] = dict(mean_shifts=dict(zip(map(str, SEEDS), ms_)), signs_agree=bool(all(x < 0 for x in ms_) or all(x > 0 for x in ms_)),
                     n_ci_below_zero=int(sum(rows[f"{s}|{a}"]["ci95_hi"] < 0 for s in SEEDS)), n_ci_above_zero=int(sum(rows[f"{s}|{a}"]["ci95_lo"] > 0 for s in SEEDS)),
                     mean_over_seeds=float(np.mean(ms_)), sd_over_seeds=float(np.std(ms_, ddof=1)))
    # comparison with the submitted seed-42 UNI v1 rows of R1_07 (same 354 patients, same procedure)
    sub = {}
    for a in AGG:
        ref = r7["rows"][f"UNI/R1_01_uni_v1/v20_submitted/42/{a}_bestHP"]
        sub[a] = dict(submitted_seed42_mean_shift=ref["mean_shift_expected"], submitted_seed42_ci=[ref["ci95_lo"], ref["ci95_hi"]],
                      nested_seed42_mean_shift=rows[f"42|{a}"]["mean_shift_expected"],
                      nested_seed42_minus_submitted=rows[f"42|{a}"]["mean_shift_expected"] - ref["mean_shift_expected"],
                      nested_three_seed_mean_minus_submitted=sa[a]["mean_over_seeds"] - ref["mean_shift_expected"])
    G.flag("submitted UNI v1 R1_07 rows have n = 354", all(r7["rows"][f"UNI/R1_01_uni_v1/v20_submitted/42/{a}_bestHP"]["n_patients"] == 354 for a in AGG))
    R["frozen_nested_uni"] = dict(procedure="r1_07_frozen_tumour.py verbatim (section_gate2 pairing with the R1_08 DX file; primary = duplicate-image "
                                            "patient TCGA-XK-AAJU removed, n = 354; snapped Wilcoxon)",
                                  sign_convention=r7["meta"]["sign_convention"], duplicate_patient=dup_info, rows=rows, family=fam,
                                  seed_sign_agreement=sa, n_configs_signs_agree=int(sum(x["signs_agree"] for x in sa.values())),
                                  vs_submitted_seed42=sub, submitted_family_r1_07=r7["consistency"]["families"]["UNI_submitted_seed42"],
                                  gates_failed=G.failed())
    R["frozen_gates_failed"] = G.failed()
    save()
    print(f"[frozen] 18 rows: negative {fam['n_negative']}, CI<0 {fam['n_ci_below_zero']}, CI>0 {fam['n_ci_above_zero']}, range "
          f"[{fam['min_mean_shift']:+.3f}, {fam['max_mean_shift']:+.3f}]; gates failed {len(G.failed())} ({time.time() - t0:.0f}s)")


# ----------------------------------------------------------------------------------------------------------------------
# section: ranking statements of the manuscript
# ----------------------------------------------------------------------------------------------------------------------
def order_desc(d):
    return [k for k, _ in sorted(d.items(), key=lambda kv: -kv[1])]


def rank_statements(tc, pc, clam=None):
    """tc / pc: {enc: {agg: value}} TCGA / PANDA; clam: {enc: {CLAM_x: TCGA value}} or None."""
    out = {}
    for enc in ENC:
        ot, op = order_desc(tc[enc]), order_desc(pc[enc])
        o = dict(tcga_order=ot, tcga_values=[tc[enc][a] for a in ot], panda_order=op,
                 a_block_configs_are_the_two_worst=set(ot[-2:]) == BLOCK, a_block_configs_are_the_two_best_on_panda=set(op[:2]) == BLOCK,
                 retnet_worst=ot[-1] == "RetNet", smrn_rank=ot.index("SpatialMultRetNet") + 1, retnet_rank=ot.index("RetNet") + 1,
                 b_abmil_best_of_six=ot[0] == "ABMIL", worst_of_six_is_topk=ot[-1] in TOPK, two_worst=ot[-2:])
        o["a_statement_true"] = o["a_block_configs_are_the_two_worst"] and o["a_block_configs_are_the_two_best_on_panda"]
        if clam is not None:
            d8 = {**tc[enc], **clam[enc]}
            o8 = order_desc(d8)
            full_vals = [d8[k] for k in o8 if k in FULL_ATTENTION]
            topk_vals = [d8[k] for k in o8 if k in TOPK]
            worst_full = min(full_vals)
            o.update(order_with_clam=o8, values_with_clam=[d8[k] for k in o8],
                     c_worst_of_eight_is_topk=o8[-1] in TOPK,
                     c_every_topk_below_every_full_attention_model=bool(max(topk_vals) < worst_full),
                     c_topk_above_lowest_full_attention_model=[k for k in o8 if k in TOPK and d8[k] > worst_full],
                     c_models_below_lowest_full_attention_model=[k for k in o8 if d8[k] < worst_full])
        out[enc] = o
    allv = {f"{e}|{a}": tc[e][a] for e in ENC for a in AGG}
    best12 = max(allv, key=allv.get)
    out["b_best_of_twelve"] = best12
    out["b_abmil_best_of_twelve"] = best12.endswith("|ABMIL")
    out["b_abmil_best_on_both_encoders"] = all(out[e]["b_abmil_best_of_six"] for e in ENC)
    out["a_true_on_both_encoders"] = all(out[e]["a_statement_true"] for e in ENC)
    return out


def section_rankings():
    P, _, _, _ = panda_means()
    CM = R["cells"]["cell_means"]["R2_primary"]
    S = R["h4_sensitivity"]["clam_cells"]
    pc = {e: {a: P[f"{e}|{a}"] for a in AGG} for e in ENC}
    nested = {e: {a: CM[f"{e}|{a}"]["mean"] for a in AGG} for e in ENC}
    prim = pd.read_csv(ANALYSIS / "h4_tcga_cells_primary.csv")
    interim = {e: {a: float(prim[(prim.encoder == e) & (prim.aggregator == a)]["qwk"].iloc[-1]) for a in AGG} for e in ENC}
    clam_nested = {e: {c: S["tcga_three_seed_uni_v1_seed42_uni2h"][f"{e}|{c}"] for c in ("CLAM_SB", "CLAM_MB")} for e in ENC}
    clam_s42 = {e: {c: S["tcga_seed42"][f"{e}|{c}"] for c in ("CLAM_SB", "CLAM_MB")} for e in ENC}
    out = dict(definitions=dict(top_k_designs=sorted(TOPK), full_attention_models=sorted(FULL_ATTENTION), block_configurations=sorted(BLOCK),
                                a="the two block configurations (RetNet, SpatialMultRetNet), best on PANDA, transfer worst: TRUE on an encoder if they are the "
                                  "two lowest TCGA cells of the six AND the two highest PANDA cells of the six",
                                b="ABMIL transfers best: of the six on each encoder (b_abmil_best_of_six) and of all twelve (b_abmil_best_of_twelve)",
                                c="the configurations that transfer worst are the top-K designs: weak = the lowest of the eight models (six + CLAM-SB/MB) "
                                  "is a top-K design; strict = every top-K design is below every full-attention model (ABMIL, CLAM-SB, CLAM-MB)"),
               nested=rank_statements(nested, pc, clam_nested), interim=rank_statements(interim, pc, clam_s42))
    # per-seed nested orders (descriptive)
    out["nested_per_seed"] = {str(s): rank_statements({e: {a: CM[f"{e}|{a}"]["per_seed"][str(s)] for a in AGG} for e in ENC}, pc) for s in SEEDS}
    # numbers used by the C2 / letter sentence (UNI v1, three-seed nested)
    four = ["DualBranch", "SpatialMult", "RetNet", "SpatialMultRetNet"]
    out["uni_v1_nested_ranges"] = dict(
        abmil_mean=CM["UNI|ABMIL"]["mean"], abmil_per_seed=CM["UNI|ABMIL"]["per_seed"],
        four_topk_without_spatialadd_means=[float(min(CM[f"UNI|{a}"]["mean"] for a in four)), float(max(CM[f"UNI|{a}"]["mean"] for a in four))],
        five_topk_means=[float(min(CM[f"UNI|{a}"]["mean"] for a in TOPK)), float(max(CM[f"UNI|{a}"]["mean"] for a in TOPK))],
        five_topk_per_seed_values=[float(min(v for a in TOPK for v in CM[f"UNI|{a}"]["per_seed"].values())),
                                   float(max(v for a in TOPK for v in CM[f"UNI|{a}"]["per_seed"].values()))],
        spatialadd_mean=CM["UNI|SpatialAdd"]["mean"], clam_uni_v1_three_seed_means=clam_nested["UNI"],
        clam_uni_v1_per_seed=S["tcga_uni_v1_per_seed"])
    # same-seed comparison of the CLAM baselines (nested, R1_03b) with the nested UNI v1 configurations (R1_08)
    ss = {}
    for i, s in enumerate(SEEDS):
        cl = {c: S["tcga_uni_v1_per_seed"][c][i] for c in ("CLAM_SB", "CLAM_MB")}
        cfg = {a: CM[f"UNI|{a}"]["per_seed"][str(s)] for a in AGG}
        best_topk = max(TOPK, key=lambda a: cfg[a])
        ss[str(s)] = dict(clam=cl, abmil=cfg["ABMIL"], best_topk=best_topk, best_topk_value=cfg[best_topk],
                          abmil_minus_clam={c: cfg["ABMIL"] - v for c, v in cl.items()},
                          clam_minus_best_topk={c: v - cfg[best_topk] for c, v in cl.items()},
                          clam_minus_retnet={c: v - cfg["RetNet"] for c, v in cl.items()},
                          both_clam_below_abmil=all(v < cfg["ABMIL"] for v in cl.values()),
                          both_clam_above_every_topk=all(v > cfg[best_topk] for v in cl.values()),
                          order_with_clam=order_desc({**cfg, **cl}))
    d_ab = [v for x in ss.values() for v in x["abmil_minus_clam"].values()]
    d_tk = [v for x in ss.values() for v in x["clam_minus_best_topk"].values()]
    d_rn = [v for x in ss.values() for v in x["clam_minus_retnet"].values()]
    per_clam = {c: dict(abmil_minus_clam_range=[min(x["abmil_minus_clam"][c] for x in ss.values()), max(x["abmil_minus_clam"][c] for x in ss.values())],
                        clam_minus_best_topk_range=[min(x["clam_minus_best_topk"][c] for x in ss.values()), max(x["clam_minus_best_topk"][c] for x in ss.values())],
                        clam_range=[min(x["clam"][c] for x in ss.values()), max(x["clam"][c] for x in ss.values())])
                for c in ("CLAM_SB", "CLAM_MB")}
    rn = [CM["UNI|RetNet"]["per_seed"][str(s)] for s in SEEDS]
    ab = [CM["UNI|ABMIL"]["per_seed"][str(s)] for s in SEEDS]
    out["uni_v1_nested_ranges"].update(abmil_per_seed_range=[min(ab), max(ab)], retnet_per_seed_range=[min(rn), max(rn)],
                                       clam_per_seed_range_both=[min(v for c in ("CLAM_SB", "CLAM_MB") for v in S["tcga_uni_v1_per_seed"][c]),
                                                                 max(v for c in ("CLAM_SB", "CLAM_MB") for v in S["tcga_uni_v1_per_seed"][c])])
    out["uni_v1_clam_same_seed"] = dict(per_seed=ss, per_clam=per_clam, abmil_minus_clam_range=[min(d_ab), max(d_ab)],
                                        clam_minus_best_topk_range=[min(d_tk), max(d_tk)], clam_minus_retnet_range=[min(d_rn), max(d_rn)],
                                        n_seed_clam_pairs=len(d_ab), all_clam_below_abmil=all(x["both_clam_below_abmil"] for x in ss.values()),
                                        all_clam_above_every_topk=all(x["both_clam_above_every_topk"] for x in ss.values()),
                                        note="descriptive point estimates, no paired bootstrap (CLAM per-slide predictions are not read here)")
    R["rankings"] = out
    save()
    n, i = out["nested"], out["interim"]
    print("[rankings] (a) nested UNI/UNI2-h:", n["UNI"]["a_statement_true"], n["UNI2-h"]["a_statement_true"], "| interim:",
          i["UNI"]["a_statement_true"], i["UNI2-h"]["a_statement_true"])
    print("           (b) nested best of 12:", n["b_best_of_twelve"], "both encoders:", n["b_abmil_best_on_both_encoders"], "| interim:",
          i["b_best_of_twelve"], i["b_abmil_best_on_both_encoders"])
    print("           (c) strict nested:", n["UNI"]["c_every_topk_below_every_full_attention_model"], n["UNI2-h"]["c_every_topk_below_every_full_attention_model"],
          "| interim:", i["UNI"]["c_every_topk_below_every_full_attention_model"], i["UNI2-h"]["c_every_topk_below_every_full_attention_model"])


# ----------------------------------------------------------------------------------------------------------------------
# section: derived site-bias counts (from the stored runs; no new resampling)
# ----------------------------------------------------------------------------------------------------------------------
def section_site_bias_derived():
    sb = R["site_bias_per_seed"]
    out = {}
    for agg in ("RetNet", "ABMIL"):
        ps = sb["summary"][agg]["per_site"]
        inf = [st for st, v in ps.items() if v["inference_site"]]
        o = {}
        for s in SEEDS:
            v = {st: ps[st]["bias_per_seed"][str(s)] for st in inf}
            o[str(s)] = dict(n_positive=int(sum(x > 0 for x in v.values())), n_zero=int(sum(x == 0 for x in v.values())),
                             n_negative=int(sum(x < 0 for x in v.values())), zero_sites=sorted(st for st, x in v.items() if x == 0),
                             negative_sites=sorted(st for st, x in v.items() if x < 0))
        o["n_inference_site_seed_cells_negative"] = int(sum(o[str(s)]["n_negative"] for s in SEEDS))
        o["spearman_vs_published_range"] = [float(min(sb["summary"][agg]["per_seed"][str(s)]["spearman_vs_published_retnet_seed42"] for s in SEEDS)),
                                            float(max(sb["summary"][agg]["per_seed"][str(s)]["spearman_vs_published_retnet_seed42"] for s in SEEDS))]
        o["ci_above_0_counts"] = [sb["summary"][agg]["per_seed"][str(s)]["n_sites_ge8_ci_above_0"] for s in SEEDS]
        out[agg] = o
    d = sb["descriptive_all_configs"]
    other = ["DualBranch", "SpatialMult", "SpatialMultRetNet"]
    vals = [d[f"{s}|{a}"]["n_inference_sites_positive"] for a in other for s in SEEDS]
    out["other_topk_DualBranch_SpatialMult_SpatialMultRetNet_positive_range"] = [int(min(vals)), int(max(vals))]
    out["SpatialAdd_positive_per_seed"] = [d[f"{s}|SpatialAdd"]["n_inference_sites_positive"] for s in SEEDS]
    out["SpatialAdd_overall_bias_per_seed"] = [d[f"{s}|SpatialAdd"]["overall_bias"] for s in SEEDS]
    R["site_bias_derived"] = out
    save()
    print("[site bias derived]", {k: (v if not isinstance(v, dict) else {s: v[s] for s in ("42", "43", "44")}) for k, v in out.items()})


# ----------------------------------------------------------------------------------------------------------------------
# section: cross-check against the unmodified pre-specified script (its report is passed with --ms-report)
# ----------------------------------------------------------------------------------------------------------------------
def section_crosscheck(path):
    import re
    G = Gates("crosscheck")
    txt = Path(path).read_text(encoding="utf-8")
    lines = [ln for ln in txt.splitlines() if ln.startswith("H4 Kendall") or ln.startswith("Holm over the primary family")]
    G.flag("multiseed_analysis.py report has the H4 and Holm lines", len(lines) == 2, lines)
    k, h = R["h4_confirmatory"], R["holm_H1_H4"]
    m = re.search(r"= (-?[\d.]+), p = ([\d.]+)", lines[0])
    G.check("multiseed_analysis.py H4 tau (printed 3 dp) = tau_b", float(m.group(1)), round(k["tau_b"], 3), 0.0)
    G.check("multiseed_analysis.py H4 p (printed 4 dp) = two-sided p", float(m.group(2)), round(k["p_two_sided"], 4), 0.0)
    for hk in ("H1", "H2", "H3", "H4"):
        mm = re.search(hk + r": raw ([\d.]+) -> adj ([\d.]+)", lines[1])
        G.check(f"multiseed_analysis.py Holm {hk} adjusted (printed 4 dp)", float(mm.group(2)), round(h["adjusted"][hk], 4), 0.0)
        G.check(f"multiseed_analysis.py Holm {hk} raw (printed 4 dp)", float(mm.group(1)), round(h["raw"][hk], 4), 0.0)
    R["crosscheck_multiseed_analysis"] = dict(
        command=("python -P multiseed_analysis.py --seed 42 G:/My Drive/CLAM_TR_Results/revision_R1/seed42_nested --seed 43 .../seed43_nested "
                 "--seed 44 .../seed44_nested --tcga analysis/tcga_cells_nested.csv --tag r1_08_nested_h4 (byte-identical copy run from a scratch "
                 "folder so that its report file does not enter the analysis folder; sha256 of the script recorded under inputs)"),
        printed_lines=lines, gates_failed=G.failed())
    R["crosscheck_gates_failed"] = G.failed()
    save()
    print("[crosscheck]", lines, "| gates failed:", len(G.failed()))


# ----------------------------------------------------------------------------------------------------------------------
def main():
    global R
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", nargs="*", default=[])
    ap.add_argument("--ms-report", default=None, help="report written by multiseed_analysis.py --tcga tcga_cells_nested.csv (cross-check)")
    a = ap.parse_args()
    R = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    R.setdefault("stage_done", {})
    for s in a.force:
        R["stage_done"][s] = False
    R["script"] = "analysis/r1_08_tcga_uni_nested.py"
    R["method"] = __doc__.split("Method:")[1].split("Gates (")[0].strip()
    R["governing"] = ["../14_R1_08_prespecification_2026-11-03.md (AMENDMENT 1)", "r1_08_analysis_plan.md", "stat_audit/STAT_AUDIT_REPORT.md"]
    R["last_run_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.time()
    if not R["stage_done"].get("inputs"):
        section_inputs()
    D = load_tcga()
    data = section_gates(D)
    R["stage_done"]["gates"] = True
    for name, fn, args in [("cells", section_cells, (D, data)), ("h4", section_h4, ()), ("sensitivity", section_sensitivity, ()),
                           ("footnote", section_footnote, ()), ("site_bias", section_site_bias, (D, data)),
                           ("frozen", section_frozen, (D, data)), ("rankings", section_rankings, ()),
                           ("site_bias_derived", section_site_bias_derived, ())]:
        if R["stage_done"].get(name):
            print(f"[{name}] done earlier; skipped")
            continue
        fn(*args)
        R["stage_done"][name] = True
        save()
    if a.ms_report:
        section_crosscheck(a.ms_report)
        R["stage_done"]["crosscheck"] = True
        save()
    allf = {k: v for k, v in R.items() if k.endswith("gates_failed") and k != "all_section_gates_failed" and v}
    R["all_section_gates_failed"] = allf
    save()
    print(f"\nwrote {OUT_JSON.name}, {OUT_CELLS.name}; section gate failures: {allf if allf else 'none'}; {time.time() - t0:.0f}s")
    sys.exit(1 if allf or R.get("gates_failed") else 0)


if __name__ == "__main__":
    main()
