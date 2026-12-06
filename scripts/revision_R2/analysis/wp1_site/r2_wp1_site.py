"""r2_wp1_site.py -- NCA R2 revision, WP1 analyses P1-P3 (post hoc, CPU only, no training), 2026-12-05.

Pre-specification: papers/NCA 2026/revision_R2/01_decision_and_plan.md, section 4, WP1, items P1-P3 (written before any
R2 analysis was computed).  All analyses are post hoc, done in response to the second review.

Data (TCGA-PRAD cancer Diagnostic Slides, n = 426; seed-42 checkpoint sets, UNI v1, five-fold softmax-average ensemble):
  RetNet : G:/My Drive/CLAM_TR_Results/TCGA_PRAD/predictions_20x.csv (the source of R1 Table 17 / Fig. 6)
  ABMIL  : G:/My Drive/CLAM_TR_Results/revision_R1/tcga_uni_all6/per_fold_probs.csv (mean of the five fold-model
           softmax vectors, as in R1 Table 12)
  Each Drive file is read once and cached in ./cache; the cached copies are used from then on.
Rule R2 = round(E[ISUP]) at T = 1 of the ensemble probabilities (probabilities floored at 1e-10 and renormalised, as in
  the R1 code; the decoded grades are checked to be identical without the floor).
QWK = sklearn.metrics.cohen_kappa_score(weights="quadratic", labels=0..5).  A resample in which reference and prediction
  are both constant is undefined (NaN), dropped from the percentile interval and counted (R1 convention, safe_qwk in
  make_site_bias_table.py).  Percentile intervals: numpy percentile 2.5 / 97.5 (linear interpolation), as R1 pct_ci.
Patient = first three barcode segments; site = second barcode segment.
Seeds: 20261205 for every new quantity (each analysis block starts its own numpy default_rng(20261205)).  Where R1 fixed
  a seed convention for the same quantity (slide and patient-cluster CIs of the cancer-only QWK: default_rng(42) in the
  stream order of r1_01_tcga_uni_all_configs.py / make_tables_seed42.py; Table 17 slide CIs and the unstratified
  permutation p values: default_rng(42) in the stream order of make_site_bias_table.py), that stream is replayed to
  reproduce the printed R1 value.

Step 0 (gate): reproduces the values R1 prints; stops (exit 1, JSON with gates only) if a required gate fails.
P1 leave-one-site-out; P2 cluster bootstrap (slide / patient-cluster / two-stage site-then-patient), per-site
  patient-cluster intervals, patient-level YL test; P3 case-mix adjustment (a)-(e), RetNet primary, ABMIL secondary.

Outputs (this folder): results_site.json.  Usage: python -P r2_wp1_site.py
"""
import csv
import hashlib
import json
import re
import shutil
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT = Path(__file__).resolve().parent
CACHE = OUT / "cache"
SRC = {
    "predictions_20x.csv": Path("G:/My Drive/CLAM_TR_Results/TCGA_PRAD/predictions_20x.csv"),
    "per_fold_probs.csv": Path("G:/My Drive/CLAM_TR_Results/revision_R1/tcga_uni_all6/per_fold_probs.csv"),
}
ROOT = Path(r"<PROJECT_ROOT>")
R1DIR = ROOT / "papers" / "NCA 2026" / "revision_R1"
TEX = R1DIR / "upload_EM" / "manuscript_R1.tex"
R1A = R1DIR / "analysis"
OUT_JSON = OUT / "results_site.json"

SEED = 20261205
R1_SEED = 42
B = 2000
NPERM = 10000
LABELS = list(range(6))
GRADES = [1, 2, 3, 4, 5]
MODELS = ["RetNet", "ABMIL"]
JUNE_FOUR = ["YL", "WW", "XK", "M7"]   # June Section 3.6: "Four sites contribute most of the gap" (YL, WW, XK, M7)


# ------------------------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cached(name):
    dst = CACHE / name
    if not dst.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SRC[name], dst)          # the only read of the Drive file
    return dst


def qwk(y, p):
    return float(cohen_kappa_score(y, p, weights="quadratic", labels=LABELS))


def safe_qwk(y, p):
    """R1 convention (make_site_bias_table.safe_qwk): NaN when reference and prediction are both constant."""
    if np.unique(y).size == 1 and np.unique(p).size == 1:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return qwk(y, p)


def pct_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def r2_decode(P):
    """R2: round(E[ISUP]) at T = 1; probabilities floored at 1e-10 and renormalised (R1 code); clipped to 0..5."""
    Q = np.clip(P, 1e-10, 1.0)
    Q = Q / Q.sum(1, keepdims=True)
    e = Q @ np.arange(6, dtype=float)
    return np.clip(np.round(e).astype(int), 0, 5), e


def signed2(x):
    """R1 LaTeX formatting of a signed value with two decimals (make_site_bias_table.tex_signed)."""
    return f"{'+' if x >= 0 else '-'}{abs(x):.2f}"


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def write_json(obj):
    OUT_JSON.write_text(json.dumps(to_jsonable(obj), indent=1), encoding="utf-8")


class Gates:
    def __init__(self):
        self.rows = []

    def add(self, name, got, want, ok, kind, source):
        self.rows.append(dict(name=name, got=got, want=want, status="PASS" if ok else "FAIL", kind=kind, source=source))
        print(f"GATE {'PASS' if ok else 'FAIL'} [{kind}] {name}: got {got} | printed {want} ({source})")

    def eq(self, name, got, want, kind, source):
        self.add(name, got, want, got == want, kind, source)

    def close(self, name, got, want, tol, kind, source):
        self.add(name, got, want, abs(float(got) - float(want)) <= tol, kind, source)

    def ok(self, kind):
        return all(r["status"] == "PASS" for r in self.rows if r["kind"] == kind)


# ------------------------------------------------------------------------------------------------------------------
# printed R1 values, parsed from the R1 LaTeX source (so the gate targets are not typed by hand)
# ------------------------------------------------------------------------------------------------------------------
def tex_lines():
    return TEX.read_text(encoding="utf-8").split("\n")


def find_one(lines, pattern):
    hits = [(i + 1, m) for i, L in enumerate(lines) for m in [re.search(pattern, L)] if m]
    if len(hits) != 1:
        raise SystemExit(f"pattern matched {len(hits)} lines (need exactly 1): {pattern}")
    return hits[0]


def parse_printed(lines):
    pr = {}
    ln, m = find_one(lines, r"remaining (\d+) FFPE Diagnostic Slides come from (\d+) patients at (\d+) contributing sites; (\d+) patients contribute more than one slide")
    pr["slides"], pr["patients"], pr["sites"], pr["multi_slide_patients"] = [int(g) for g in m.groups()]
    pr["L_cohort"] = ln
    ln, m = find_one(lines, r"The (\d+) cancer slides come from (\d+) contributing sites with (\d+) to (\d+) slides each")
    pr["site_min_n"], pr["site_max_n"] = int(m.group(3)), int(m.group(4))
    pr["L_sites"] = ln
    ln, m = find_one(lines, r"limited to the (\d+) sites with at least eight cancer slides \((\d+) slides\); the (\d+) smaller sites \((\d+) slides\)")
    pr["n_sites_ge8"], pr["slides_ge8"], pr["n_sites_lt8"], pr["slides_lt8"] = [int(g) for g in m.groups()]
    ln, m = find_one(lines, r"ranges from \$([+-]\d\.\d\d)\$ \(site YL, \$n = (\d+)\$\) to \$([+-]\d\.\d\d)\$ \(M7, \$n = (\d+)\$\), and its 95\\% CI excludes zero at (\d+) of them")
    pr["YL_bias"], pr["YL_n"], pr["M7_bias"], pr["M7_n"], pr["n_ci_excl0"] = m.group(1), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))
    pr["L_range"] = ln
    ln, m = find_one(lines, r"permutation test of the between-site variance, \$p = (0\.\d{4})\$")
    pr["perm_p_slide"], pr["L_perm"] = m.group(1), ln
    ln, m = find_one(lines, r"over the (\d+) sites with at least eight patients, the permutation \$p\$ is (0\.\d{4})")
    pr["perm_sites_patient"], pr["perm_p_patient"] = int(m.group(1)), m.group(2)
    ln, m = find_one(lines, r"\(\$([+-]\d\.\d\d)\$ against \$([+-]\d\.\d\d)\$ for the other cancer slides; Mann--Whitney \$p = (0\.\d{4})\$\)")
    pr["YL_mw_yl"], pr["YL_mw_others"], pr["YL_mw_p"], pr["L_mw"] = m.group(1), m.group(2), m.group(3), ln
    ln, m = find_one(lines, r"The mean signed error is \$([+-]\d\.\d\d)\$ grades \(mean absolute error (\d\.\d\d)\); (\d+\.\d)\\% of the slides are over-graded, (\d+\.\d)\\% are graded exactly and (\d+\.\d)\\% are under-graded, and (\d+\.\d)\\% are off by two or more grades\. ISUP~5 is predicted for (\d+\.\d)\\% of the cancer slides against a true share of (\d+\.\d)\\%")
    (pr["mse_retnet"], pr["mae_retnet"], pr["over_pct"], pr["exact_pct"], pr["under_pct"], pr["ge2_pct"],
     pr["pred5_pct"], pr["true5_pct"]) = m.groups()
    pr["L_errors"] = ln
    ln, m = find_one(lines, r"Exact accuracy is (\d+\.\d)\\% for ISUP~5 but only (\d+\.\d)\\%, (\d+\.\d)\\%, (\d+\.\d)\\% and (\d+\.\d)\\% for ISUP~4, 3, 2 and~1")
    pr["exact_by_grade_pct"] = {5: m.group(1), 4: m.group(2), 3: m.group(3), 2: m.group(4), 1: m.group(5)}
    ln, m = find_one(lines, r"the cancer-only QWK of the five-fold ensembles ranges from (0\.\d{3}) \(RetNet\) to (0\.\d{3}) \(ABMIL\)")
    pr["text_retnet_qwk3"], pr["text_abmil_qwk3"], pr["L_text_qwk3"] = m.group(1), m.group(2), ln
    ln, m = find_one(lines, r"For ABMIL and SpatialAdd, whose overall bias is small \(\$([+-]\d\.\d\d)\$ and \$([+-]\d\.\d\d)\$\), the site means are positive at (\d+) of (\d+) sites")
    pr["mse_abmil"], pr["abmil_pos_sites"], pr["abmil_of_sites"], pr["L_abmil"] = m.group(1), int(m.group(3)), int(m.group(4)), ln
    # Table 12 (UNI v1 block): ABMIL and RetNet cancer-only QWK and slide-bootstrap CI (next line)
    ci_pat = r"\{\\scriptsize \$\[(0\.\d{3}),\\,(0\.\d{3})\]\$\}"
    ln, m = find_one(lines, r"^UNI~v1\s+&\s+ABMIL\s+&\s+(0\.\d{4})\s+&")
    pr["t12_abmil_qwk"], pr["L_t12_abmil"] = m.group(1), ln
    pr["t12_abmil_slide_ci"] = list(re.search(ci_pat, lines[ln]).groups())
    ln, m = find_one(lines, r"^\s+&\s+RetNet\$\^\{a\}\$\s+&\s+(0\.\d{4})\s+&")
    pr["t12_retnet_qwk"], pr["L_t12_retnet"] = m.group(1), ln
    pr["t12_retnet_slide_ci"] = list(re.search(ci_pat, lines[ln]).groups())
    # Table 15 (composition): R2 observed, cancer-only value, slide CI (next line) and patient-cluster CI (line after)
    ln, m = find_one(lines, r"^R2 \(\$E\[\\mathrm\{ISUP\}\]\$, primary\), observed & (0\.\d{4})")
    pr["t15_retnet_qwk"], pr["L_t15"] = m.group(1), ln
    pr["t15_retnet_slide_ci"] = list(re.search(ci_pat, lines[ln]).groups())
    pr["t15_retnet_patient_ci"] = list(re.search(ci_pat, lines[ln + 1]).groups())
    # Table 17 rows
    i0 = next(i for i, L in enumerate(lines) if r"\label{tab:site-bias}" in L)
    i0 = next(i for i in range(i0, len(lines)) if lines[i].strip().startswith(r"\midrule"))
    i1 = next(i for i in range(i0, len(lines)) if lines[i].strip().startswith(r"\bottomrule"))
    t17 = {}
    for j in range(i0 + 1, i1):
        L = lines[j].strip()
        if "&" not in L:
            continue
        cols = [c.strip() for c in L.rstrip("\\").split("&")]
        if len(cols) != 9:
            raise SystemExit(f"unexpected Table 17 row at line {j + 1}: {L}")
        name = cols[0]
        if name.startswith("All cancer slides"):
            key = "ALL"
        elif re.match(r"^\d+ sites,", name):
            key = "POOLED"
        else:
            key = re.sub(r"\\textsuperscript\{\\d?dag\}", "", name)
        bias = re.fullmatch(r"\$([+-]\d+\.\d\d)\$", cols[3]).group(1)
        ci = list(re.fullmatch(r"\$\[([+-]\d+\.\d\d),\\,([+-]\d+\.\d\d)\]\$", cols[4]).groups())
        t17[key] = dict(n=int(cols[1]), n_patients=int(cols[2]), bias=bias, bias_ci=ci, line=j + 1,
                        exploratory="dag}" in name and "ddag" not in name, few_patients="ddag" in name)
    pr["t17"] = t17
    return pr


# ------------------------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------------------------
def load_data():
    with open(cached("predictions_20x.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ids = np.array([r["slide_id"] for r in rows])
    y = np.array([int(r["true_isup"]) for r in rows])
    arg = np.array([int(r["pred_isup"]) for r in rows])
    P_ret = np.array([[float(r[f"prob_isup_{i}"]) for i in range(6)] for r in rows])
    assert len(set(ids.tolist())) == len(ids)
    assert np.array_equal(arg, P_ret.argmax(1)), "pred_isup column is not the argmax of the probabilities"
    store, benign_ids, pf_cancer_ids = {}, set(), set()
    with open(cached("per_fold_probs.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["cohort"] == "benign":
                benign_ids.add(r["slide_id"])
                continue
            pf_cancer_ids.add(r["slide_id"])
            if r["aggregator"] not in MODELS:
                continue
            key = (r["aggregator"], int(r["fold"]), r["slide_id"])
            assert key not in store, key
            store[key] = (int(r["true_isup"]), [float(r[f"p{i}"]) for i in range(6)])
    exact = set(ids.tolist()) <= pf_cancer_ids
    if not exact:
        raise SystemExit("slide ids of predictions_20x.csv are not all present verbatim in per_fold_probs.csv")
    ens = {}
    for agg in MODELS:
        M = np.zeros((5, len(ids), 6))
        for k in range(5):
            for j, s in enumerate(ids):
                lab, p = store[(agg, k, s)]
                assert lab == y[j], (agg, k, s)
                M[k, j] = p
        ens[agg] = M.mean(0)
    pat = np.array(["-".join(s.split("-")[:3]) for s in ids])
    site = np.array([s.split("-")[1] for s in ids])
    return dict(ids=ids, y=y, P_ret_csv=P_ret, ens_pf=ens, pat=pat, site=site, n_benign=len(benign_ids),
                n_pf_cancer=len(pf_cancer_ids))


# ------------------------------------------------------------------------------------------------------------------
# resampling engines
# ------------------------------------------------------------------------------------------------------------------
def members_by(groups):
    uniq, inv = np.unique(groups, return_inverse=True)
    return uniq, [np.flatnonzero(inv == g) for g in range(len(uniq))]


def iter_slide(n, rng):
    for _ in range(B):
        yield rng.integers(0, n, n)


def iter_patient(pat, rng):
    """b1_common.cluster_index_lists: draw len(unique patients) patients with replacement, keep all their slides."""
    uniq, mem = members_by(pat)
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([mem[g] for g in pick])


def site_patient_members(site, pat):
    """For every site (sorted codes): list of member-index arrays, one per patient (sorted ids)."""
    usite = np.unique(site)
    out = []
    for s in usite:
        ps = np.unique(pat[site == s])
        out.append([np.flatnonzero(pat == p) for p in ps])
    return usite, out


def iter_two_stage(site, pat, rng):
    """Draw the 27 sites with replacement; within every drawn site draw its patients with replacement; keep all
    slides of every drawn patient.  RNG order per replicate: the site draw, then one patient draw per drawn site."""
    usite, sp = site_patient_members(site, pat)
    for _ in range(B):
        parts = []
        for j in rng.integers(0, len(usite), len(usite)):
            plist = sp[j]
            for g in rng.integers(0, len(plist), len(plist)):
                parts.append(plist[g])
        yield np.concatenate(parts)


def iter_stratified_patient(site, pat, rng):
    """Patients drawn with replacement within every site (all 27 sites, sorted codes); site sizes in patients fixed."""
    usite, sp = site_patient_members(site, pat)
    for _ in range(B):
        parts = []
        for plist in sp:
            for g in rng.integers(0, len(plist), len(plist)):
                parts.append(plist[g])
        yield np.concatenate(parts)


# ------------------------------------------------------------------------------------------------------------------
# permutation statistics
# ------------------------------------------------------------------------------------------------------------------
def between_var_r1(sv, ev, sites):
    """R1 statistic verbatim (make_site_bias_table.between_var): slide-weighted between-site variance."""
    ms = np.array([ev[sv == s].mean() for s in sites])
    ns = np.array([(sv == s).sum() for s in sites])
    return float((ns * (ms - ev.mean()) ** 2).sum() / ns.sum())


def r1_heterogeneity(site, err, sites, rng):
    """R1 permutation test verbatim (make_site_bias_table.heterogeneity), for the replay of the printed p values."""
    m = np.isin(site, sites)
    sv, ev = site[m], err[m]
    obs = between_var_r1(sv, ev, sites)
    perm = np.array([between_var_r1(sv, rng.permutation(ev), sites) for _ in range(NPERM)])
    return dict(n_sites=len(sites), n_units=int(m.sum()), stat=obs, p=float((np.sum(perm >= obs - 1e-15) + 1) / (NPERM + 1)))


def bv_stat(codes, ev):
    """Vectorised form of the R1 statistic (unit-weighted between-site variance of the signed error)."""
    S = int(codes.max()) + 1
    cnt = np.bincount(codes, minlength=S).astype(float)
    ms = np.bincount(codes, weights=ev, minlength=S) / cnt
    return float((cnt * (ms - ev.mean()) ** 2).sum() / cnt.sum())


def perm_test(codes, e, strata, rng):
    """Same statistic as R1 (slide- or patient-weighted between-site variance of the signed error); the errors are
    permuted among units of the same stratum (strata = None: one stratum, i.e. the unstratified test)."""
    S = int(codes.max()) + 1
    cnt = np.bincount(codes, minlength=S).astype(float)
    tot = cnt.sum()
    mu = e.mean()

    def stat(ev):
        ms = np.bincount(codes, weights=ev, minlength=S) / cnt
        return float((cnt * (ms - mu) ** 2).sum() / tot)

    obs = stat(e)
    groups = [np.arange(len(e))] if strata is None else [np.flatnonzero(strata == g) for g in np.unique(strata)]
    ep = e.astype(float).copy()
    perm = np.empty(NPERM)
    for b in range(NPERM):
        for gi in groups:
            ep[gi] = e[gi[rng.permutation(len(gi))]]
        perm[b] = stat(ep)
    return dict(stat=obs, p=float((np.sum(perm >= obs - 1e-15) + 1) / (NPERM + 1)), n_perm=NPERM,
                null_mean=float(perm.mean()), null_p95=float(np.percentile(perm, 95)),
                share_of_obs_expected_under_null=float(perm.mean() / obs) if obs > 0 else None,
                n_units=int(len(e)), n_sites=int(len(np.unique(codes))),
                strata=None if strata is None else {int(g): int((strata == g).sum()) for g in np.unique(strata)})


def perm_test_labels(site_lab, e, strata, sites, rng):
    """Independent second implementation of the stratified test (verification only): the site LABELS are permuted
    within strata (instead of the errors), the statistic is the R1 loop version, and every permutation is checked to
    keep each site's stratum composition."""
    obs = between_var_r1(site_lab, e, sites)
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    comp0 = Counter(zip(site_lab.tolist(), strata.tolist()))
    lab = site_lab.copy()
    perm = np.empty(NPERM)
    for b in range(NPERM):
        for gi in groups:
            lab[gi] = site_lab[gi[rng.permutation(len(gi))]]
        assert Counter(zip(lab.tolist(), strata.tolist())) == comp0
        perm[b] = between_var_r1(lab, e, sites)
    return dict(stat=obs, p=float((np.sum(perm >= obs - 1e-15) + 1) / (NPERM + 1)), null_mean=float(perm.mean()),
                composition_preserved_in_all_permutations=True)


# ------------------------------------------------------------------------------------------------------------------
# case-mix adjustment (indirect standardisation against all other sites)
# ------------------------------------------------------------------------------------------------------------------
def site_grade_tables(key, e, idx, n_sites):
    s = np.bincount(key[idx], weights=e[idx], minlength=n_sites * 6).reshape(n_sites, 6)
    c = np.bincount(key[idx], minlength=n_sites * 6).reshape(n_sites, 6).astype(float)
    return s, c


def adjust(s, c, ref=None):
    """obs, expected and obs - expected for every site.  expected = sum_g share_g(site) * mean error at grade g over all
    OTHER sites (ref given: fixed reference means per site and grade)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        n_site = c.sum(1)
        obs = s.sum(1) / n_site
        if ref is None:
            oth_s = s.sum(0)[None, :] - s
            oth_c = c.sum(0)[None, :] - c
            ref = oth_s / oth_c
        share = c / n_site[:, None]
        present = share > 0
        bad = (present & ~np.isfinite(ref)).any(1)
        exp_ = np.where(present, share * np.where(np.isfinite(ref), ref, 0.0), 0.0).sum(1)
        exp_[bad] = np.nan
    return obs, exp_, obs - exp_, ref


# ------------------------------------------------------------------------------------------------------------------
def main():
    t0 = time.time()
    lines = tex_lines()
    PR = parse_printed(lines)
    D = load_data()
    ids, y, pat, site = D["ids"], D["y"], D["pat"], D["site"]
    n = len(y)

    # ---------------- decoding
    pred, evals = {}, {}
    pred["RetNet"], evals["RetNet"] = r2_decode(D["P_ret_csv"])
    pred["ABMIL"], evals["ABMIL"] = r2_decode(D["ens_pf"]["ABMIL"])
    ret_pf, ret_pf_e = r2_decode(D["ens_pf"]["RetNet"])
    decode_checks = {}
    for m, P in [("RetNet", D["P_ret_csv"]), ("ABMIL", D["ens_pf"]["ABMIL"])]:
        e_plain = P @ np.arange(6, dtype=float)
        d_plain = np.clip(np.round(e_plain).astype(int), 0, 5)
        decode_checks[m] = dict(decode_disagreements_without_floor=int((d_plain != pred[m]).sum()),
                                min_distance_to_half_integer=float(np.min(np.abs(evals[m] % 1 - 0.5))),
                                row_sum_min=float(P.sum(1).min()), row_sum_max=float(P.sum(1).max()))
    decode_checks["RetNet_csv_vs_per_fold_ensemble"] = dict(
        max_abs_prob_diff=float(np.abs(D["P_ret_csv"] - D["ens_pf"]["RetNet"]).max()),
        decode_disagreements=int((ret_pf != pred["RetNet"]).sum()))
    err = {m: pred[m] - y for m in MODELS}

    # ---------------- structure
    counts = Counter(site.tolist())
    order_all = sorted(counts, key=lambda s: (-counts[s], s))           # R1 ordering (by n, then code)
    analysed = [s for s in order_all if counts[s] >= 8]
    small = [s for s in order_all if counts[s] < 8]
    upat = np.unique(pat)
    for u in upat:
        assert np.unique(site[pat == u]).size == 1, f"patient {u} spans sites"
    pat_label_consistent = all(np.unique(y[pat == u]).size == 1 for u in upat)
    pat_site = np.array([site[pat == u][0] for u in upat])
    pat_y = np.array([Counter(y[pat == u].tolist()).most_common(1)[0][0] for u in upat])
    pat_err = {m: np.array([err[m][pat == u].mean() for u in upat]) for m in MODELS}
    pat_counts = Counter(pat_site.tolist())
    slides_per_pat = Counter(pat.tolist())
    structure = dict(n_slides=n, n_patients=int(len(upat)), n_sites=len(counts), site_counts={s: counts[s] for s in order_all},
                     site_patient_counts={s: pat_counts[s] for s in order_all}, analysed_sites=analysed,
                     n_analysed_slides=int(sum(counts[s] for s in analysed)), smaller_sites=small,
                     n_smaller_slides=int(sum(counts[s] for s in small)),
                     patients_with_more_than_one_slide=int(sum(1 for v in slides_per_pat.values() if v > 1)),
                     patient_labels_consistent_across_slides=pat_label_consistent,
                     grade_counts={g: int((y == g).sum()) for g in GRADES}, n_benign_slides_in_per_fold_file=D["n_benign"],
                     n_cancer_slides_in_per_fold_file=D["n_pf_cancer"])

    # ================================================================ STEP 0: gate
    G = Gates()
    REQ, EXT = "required", "extended"
    q_full = {m: qwk(y, pred[m]) for m in MODELS}
    mse_full = {m: float(err[m].mean()) for m in MODELS}
    G.eq("RetNet cancer-only QWK, 3 dp (text)", f"{q_full['RetNet']:.3f}", PR["text_retnet_qwk3"], REQ, f"L{PR['L_text_qwk3']}")
    G.eq("RetNet cancer-only QWK, 4 dp (Table 12)", f"{q_full['RetNet']:.4f}", PR["t12_retnet_qwk"], REQ, f"L{PR['L_t12_retnet']}")
    G.eq("RetNet cancer-only QWK, 4 dp (Table 15)", f"{q_full['RetNet']:.4f}", PR["t15_retnet_qwk"], REQ, f"L{PR['L_t15']}")
    G.eq("ABMIL cancer-only QWK, 3 dp (text)", f"{q_full['ABMIL']:.3f}", PR["text_abmil_qwk3"], REQ, f"L{PR['L_text_qwk3']}")
    G.eq("ABMIL cancer-only QWK, 4 dp (Table 12)", f"{q_full['ABMIL']:.4f}", PR["t12_abmil_qwk"], REQ, f"L{PR['L_t12_abmil']}")
    G.eq("RetNet overall mean signed error", signed2(mse_full["RetNet"]), PR["mse_retnet"], REQ, f"L{PR['L_errors']}")
    G.eq("number of cancer slides", n, PR["slides"], REQ, f"L{PR['L_cohort']}")
    G.eq("number of patients", int(len(upat)), PR["patients"], REQ, f"L{PR['L_cohort']}")
    G.eq("number of sites", len(counts), PR["sites"], REQ, f"L{PR['L_cohort']}")
    G.eq("sites with >= 8 slides", len(analysed), PR["n_sites_ge8"], REQ, f"L{PR['L_sites']}")
    G.eq("slides at sites with >= 8 slides", structure["n_analysed_slides"], PR["slides_ge8"], REQ, f"L{PR['L_sites']}")
    G.eq("sites with < 8 slides", len(small), PR["n_sites_lt8"], REQ, f"L{PR['L_sites']}")
    G.eq("slides at sites with < 8 slides", structure["n_smaller_slides"], PR["slides_lt8"], REQ, f"L{PR['L_sites']}")
    G.eq("YL n (text)", counts["YL"], PR["YL_n"], REQ, f"L{PR['L_range']}")
    G.eq("YL mean signed error (text)", signed2(err["RetNet"][site == "YL"].mean()), PR["YL_bias"], REQ, f"L{PR['L_range']}")
    G.eq("M7 n (text)", counts["M7"], PR["M7_n"], REQ, f"L{PR['L_range']}")
    G.eq("M7 mean signed error (text)", signed2(err["RetNet"][site == "M7"].mean()), PR["M7_bias"], REQ, f"L{PR['L_range']}")
    t17 = PR["t17"]
    big4 = [s for s in order_all if counts[s] >= 4]
    small3 = [s for s in order_all if counts[s] < 4]
    G.eq("Table 17 site rows (n >= 4) = sites with n >= 4, same order", list(k for k in t17 if k not in ("ALL", "POOLED")), big4, REQ, "Table 17")
    for s in big4:
        r = t17[s]
        kind = REQ if counts[s] >= 8 else EXT
        mm = site == s
        G.eq(f"Table 17 {s}: slides", int(mm.sum()), r["n"], kind, f"L{r['line']}")
        G.eq(f"Table 17 {s}: patients", int(np.unique(pat[mm]).size), r["n_patients"], kind, f"L{r['line']}")
        G.eq(f"Table 17 {s}: mean signed error", signed2(err["RetNet"][mm].mean()), r["bias"], kind, f"L{r['line']}")
    mm = np.isin(site, small3)
    G.eq("Table 17 pooled n <= 3 sites: slides / patients / mean signed error",
         [int(mm.sum()), int(np.unique(pat[mm]).size), signed2(err["RetNet"][mm].mean())],
         [t17["POOLED"]["n"], t17["POOLED"]["n_patients"], t17["POOLED"]["bias"]], EXT, f"L{t17['POOLED']['line']}")
    G.eq("Table 17 all cancer slides: slides / patients / mean signed error", [n, int(len(upat)), signed2(mse_full["RetNet"])],
         [t17["ALL"]["n"], t17["ALL"]["n_patients"], t17["ALL"]["bias"]], REQ, f"L{t17['ALL']['line']}")
    # extended anchors (printed R1 values beyond the Step 0 list)
    G.eq("patients with more than one slide", structure["patients_with_more_than_one_slide"], PR["multi_slide_patients"], EXT, f"L{PR['L_cohort']}")
    G.eq("site size range", [min(counts.values()), max(counts.values())], [PR["site_min_n"], PR["site_max_n"]], EXT, f"L{PR['L_sites']}")
    e_r = err["RetNet"]
    G.eq("RetNet MAE", f"{np.abs(e_r).mean():.2f}", PR["mae_retnet"], EXT, f"L{PR['L_errors']}")
    G.eq("RetNet over / exact / under / >=2 off (%)",
         [f"{100 * np.mean(e_r > 0):.1f}", f"{100 * np.mean(e_r == 0):.1f}", f"{100 * np.mean(e_r < 0):.1f}", f"{100 * np.mean(np.abs(e_r) >= 2):.1f}"],
         [PR["over_pct"], PR["exact_pct"], PR["under_pct"], PR["ge2_pct"]], EXT, f"L{PR['L_errors']}")
    G.eq("RetNet predicted / true ISUP 5 share (%)", [f"{100 * np.mean(pred['RetNet'] == 5):.1f}", f"{100 * np.mean(y == 5):.1f}"],
         [PR["pred5_pct"], PR["true5_pct"]], EXT, f"L{PR['L_errors']}")
    G.eq("RetNet exact accuracy by true grade 1..5 (%)", [f"{100 * np.mean(pred['RetNet'][y == g] == g):.1f}" for g in GRADES],
         [PR["exact_by_grade_pct"][g] for g in GRADES], EXT, f"L{PR['L_errors'] + 0}")
    ab_site = {s: float(err["ABMIL"][site == s].mean()) for s in analysed}
    G.eq("ABMIL overall mean signed error", signed2(mse_full["ABMIL"]), PR["mse_abmil"], EXT, f"L{PR['L_abmil']}")
    G.eq("ABMIL sites (of 15) with positive mean signed error", [sum(v > 0 for v in ab_site.values()), len(analysed)],
         [PR["abmil_pos_sites"], PR["abmil_of_sites"]], EXT, f"L{PR['L_abmil']}")
    yl = site == "YL"
    mw = stats.mannwhitneyu(e_r[yl], e_r[~yl])
    G.eq("YL vs other cancer slides: YL / others mean signed error", [signed2(e_r[yl].mean()), signed2(e_r[~yl].mean())],
         [PR["YL_mw_yl"], PR["YL_mw_others"]], EXT, f"L{PR['L_mw']}")
    G.eq("YL vs other cancer slides: Mann-Whitney p (scipy default, two-sided)", f"{mw.pvalue:.4f}", PR["YL_mw_p"], EXT, f"L{PR['L_mw']}")
    G.eq("RetNet decode: per_fold_probs ensemble vs predictions_20x.csv disagreements",
         decode_checks["RetNet_csv_vs_per_fold_ensemble"]["decode_disagreements"], 0, EXT, "cross-source check")
    G.eq("decode disagreements with vs without the 1e-10 floor (RetNet, ABMIL)",
         [decode_checks["RetNet"]["decode_disagreements_without_floor"], decode_checks["ABMIL"]["decode_disagreements_without_floor"]], [0, 0], EXT, "R2 definition check")
    # deterministic cross-checks against the stored R1 outputs (exact)
    sb = json.loads((R1A / "site_bias_results.json").read_text(encoding="utf-8"))
    sbs = {r["site"]: r for r in sb["sites"]}
    dev = max(abs(float(err["RetNet"][site == s].mean()) - sbs[s]["bias"]) for s in big4)
    G.close("max |site mean signed error - site_bias_results.json| (19 sites)", dev, 0.0, 1e-12, EXT, "site_bias_results.json")
    r101 = json.loads((R1A / "r1_01_results.json").read_text(encoding="utf-8"))
    G.close("ABMIL cancer-only QWK vs r1_01_results.json", q_full["ABMIL"], r101["configs"]["ABMIL"]["R2"]["cancer_only"]["qwk"], 1e-12, EXT, "r1_01_results.json")
    dev_ab = max(abs(ab_site[s] - r101["configs"]["ABMIL"]["signed_error"]["sites_ge8"][s]["mean_signed_error"]) for s in analysed)
    G.close("max |ABMIL site mean signed error - r1_01_results.json| (15 sites)", dev_ab, 0.0, 1e-12, EXT, "r1_01_results.json")
    r26 = json.loads((R1A / "r2_6b_results.json").read_text(encoding="utf-8"))["iv_distance_vs_error"]["per_true_grade"]
    dev_g = max(abs(float(err["RetNet"][y == g].mean()) - r26[str(g)]["mean_signed_error"]) for g in GRADES)
    G.close("max |RetNet mean signed error by grade - r2_6b_results.json|", dev_g, 0.0, 1e-12, EXT, "r2_6b_results.json")
    G.eq("RetNet grade counts vs r2_6b_results.json", [int((y == g).sum()) for g in GRADES], [r26[str(g)]["n"] for g in GRADES], EXT, "r2_6b_results.json")

    # R1 seed-42 stream replays (CIs and permutation p values printed in R1)
    rng = np.random.default_rng(R1_SEED)                       # r1_01 / make_tables_seed42 order: sl_c, sl_f, cl_c
    sl_c = [rng.integers(0, n, n) for _ in range(B)]
    n_full = n + D["n_benign"]
    for _ in range(B):
        rng.integers(0, n_full, n_full)
    cl_c = list(iter_patient(pat, rng))
    rep12 = {}
    for m in MODELS:
        rep12[m] = dict(slide_ci=pct_ci([qwk(y[i], pred[m][i]) for i in sl_c]), patient_ci=pct_ci([qwk(y[i], pred[m][i]) for i in cl_c]))
    del sl_c, cl_c
    f3 = lambda ci: [f"{v:.3f}" for v in ci]                    # noqa: E731
    G.eq("R1 replay: RetNet slide CI (Table 12)", f3(rep12["RetNet"]["slide_ci"]), PR["t12_retnet_slide_ci"], EXT, f"L{PR['L_t12_retnet'] + 1}")
    G.eq("R1 replay: RetNet slide CI (Table 15)", f3(rep12["RetNet"]["slide_ci"]), PR["t15_retnet_slide_ci"], EXT, f"L{PR['L_t15'] + 1}")
    G.eq("R1 replay: RetNet patient-cluster CI (Table 15)", f3(rep12["RetNet"]["patient_ci"]), PR["t15_retnet_patient_ci"], EXT, f"L{PR['L_t15'] + 2}")
    G.eq("R1 replay: ABMIL slide CI (Table 12)", f3(rep12["ABMIL"]["slide_ci"]), PR["t12_abmil_slide_ci"], EXT, f"L{PR['L_t12_abmil'] + 1}")
    G.close("R1 replay: ABMIL patient-cluster CI lower vs r1_01_results.json", rep12["ABMIL"]["patient_ci"][0],
            r101["configs"]["ABMIL"]["R2"]["cancer_only"]["patient_ci"][0], 1e-12, EXT, "r1_01_results.json")
    G.close("R1 replay: ABMIL patient-cluster CI upper vs r1_01_results.json", rep12["ABMIL"]["patient_ci"][1],
            r101["configs"]["ABMIL"]["R2"]["cancer_only"]["patient_ci"][1], 1e-12, EXT, "r1_01_results.json")
    rng = np.random.default_rng(R1_SEED)                       # make_site_bias_table order: 19 sites, pooled, overall
    rep17 = {}
    for s in big4:
        es = e_r[site == s]
        idx = [rng.integers(0, len(es), len(es)) for _ in range(B)]
        rep17[s] = pct_ci([es[i].mean() for i in idx])
    es = e_r[np.isin(site, small3)]
    idx = [rng.integers(0, len(es), len(es)) for _ in range(B)]
    rep17["POOLED"] = pct_ci([es[i].mean() for i in idx])
    idx = [rng.integers(0, n, n) for _ in range(B)]
    rep17["ALL"] = pct_ci([e_r[i].mean() for i in idx])
    del idx
    bad17 = [k for k in rep17 if [signed2(v) for v in rep17[k]] != t17[k]["bias_ci"]]
    G.eq("R1 replay: Table 17 slide-level CIs of the mean signed error (21 rows) that differ from print", bad17, [], EXT, "Table 17")
    rng_h = np.random.default_rng(R1_SEED)                     # heterogeneity order: het8, het4, het8p
    het8 = r1_heterogeneity(site, e_r, analysed, rng_h)
    het4 = r1_heterogeneity(site, e_r, big4, rng_h)
    big8p = sorted([s for s, c in pat_counts.items() if c >= 8], key=lambda s: (-pat_counts[s], s))
    het8p = r1_heterogeneity(pat_site, pat_err["RetNet"], big8p, rng_h)
    G.eq("R1 replay: unstratified permutation p, slide level, 15 sites", f"{het8['p']:.4f}", PR["perm_p_slide"], EXT, f"L{PR['L_perm']}")
    G.eq("R1 replay: unstratified permutation p, patient level", [len(big8p), f"{het8p['p']:.4f}"], [PR["perm_sites_patient"], PR["perm_p_patient"]], EXT, f"L{PR['L_perm']}")
    G.close("R1 replay: between-site variance (slide level) vs site_bias_results.json", het8["stat"], sb["heterogeneity_n_ge_8"]["between_var"], 1e-12, EXT, "site_bias_results.json")

    gate = dict(rows=G.rows, required_pass=G.ok(REQ), extended_pass=G.ok(EXT),
                n_required=sum(r["kind"] == REQ for r in G.rows), n_extended=sum(r["kind"] == EXT for r in G.rows))
    meta = dict(script="r2_wp1_site.py", run=time.strftime("%Y-%m-%dT%H:%M:%S"), status="post hoc (second review), CPU only",
                prespecification="papers/NCA 2026/revision_R2/01_decision_and_plan.md, section 4, WP1, P1-P3",
                inputs={k: dict(drive_path=str(v), cache=str(CACHE / k), sha256=sha256(CACHE / k)) for k, v in SRC.items()},
                manuscript=str(TEX), rule="R2 = round(E[ISUP]) at T = 1, five-fold softmax-average ensemble, seed-42 checkpoints",
                qwk="sklearn cohen_kappa_score(weights='quadratic', labels=0..5); NaN if reference and prediction both constant",
                B=B, n_perm=NPERM, seed=SEED, r1_seed_replays=R1_SEED,
                versions=dict(numpy=np.__version__, scipy=__import__("scipy").__version__, sklearn=__import__("sklearn").__version__,
                              python=sys.version.split()[0]))
    res = dict(meta=meta, gate=gate, structure=structure, decode_checks=decode_checks,
               r1_replays=dict(table12_15_cis=rep12, table17_slide_cis=rep17, het_slide_15=het8, het_slide_19=het4,
                               het_patient=dict(**het8p, sites=big8p)))
    if not gate["required_pass"]:
        write_json(res)
        raise SystemExit("required gate failure: see results_site.json (gate.rows)")
    print(f"\nGate: required {'PASS' if gate['required_pass'] else 'FAIL'}, extended {'PASS' if gate['extended_pass'] else 'FAIL'} ({time.time() - t0:.1f}s)")

    # ================================================================ P1: leave-one-site-out
    def summary(mask):
        out = {}
        for m in MODELS:
            out[m] = dict(qwk=safe_qwk(y[mask], pred[m][mask]), mse=float(err[m][mask].mean()))
        out["qwk_diff_RetNet_minus_ABMIL"] = out["RetNet"]["qwk"] - out["ABMIL"]["qwk"]
        out["mse_diff_RetNet_minus_ABMIL"] = out["RetNet"]["mse"] - out["ABMIL"]["mse"]
        out["n_slides"] = int(mask.sum())
        out["n_patients"] = int(np.unique(pat[mask]).size)
        return out

    full = summary(np.ones(n, bool))
    loso = []
    for s in order_all:
        r = summary(site != s)
        r.update(site=s, removed_slides=counts[s], removed_patients=pat_counts[s], analysed=bool(counts[s] >= 8),
                 site_true5_share=float(np.mean(y[site == s] == 5)))
        for m in MODELS:
            r[m]["delta_qwk"] = r[m]["qwk"] - full[m]["qwk"]
            r[m]["delta_mse"] = r[m]["mse"] - full[m]["mse"]
        loso.append(r)
    june = summary(~np.isin(site, JUNE_FOUR))
    for m in MODELS:
        june[m]["delta_qwk"] = june[m]["qwk"] - full[m]["qwk"]
        june[m]["delta_mse"] = june[m]["mse"] - full[m]["mse"]
    june.update(sites=JUNE_FOUR, removed_slides=int(np.isin(site, JUNE_FOUR).sum()),
                removed_patients=int(np.unique(pat[np.isin(site, JUNE_FOUR)]).size),
                identification="June Section 3.6 (paper_draft_blind.tex L369-374) lists YL, WW, XK and M7 under 'Four sites contribute "
                               "most of the gap to the strongest published baseline'; the June text does not use the word 'catastrophic' for "
                               "these sites (its only 'catastrophic' is in gap G3, L69, about benign classification).")

    def rng_summary(rows, key, m):
        v = [(r[m][key], r["site"]) for r in rows]
        lo, hi = min(v), max(v)
        return dict(min=lo[0], min_site=lo[1], max=hi[0], max_site=hi[1])

    p1 = dict(full=full, rows=loso, june_four_removed=june,
              ranges_all27={m: dict(qwk=rng_summary(loso, "qwk", m), mse=rng_summary(loso, "mse", m)) for m in MODELS},
              ranges_analysed15={m: dict(qwk=rng_summary([r for r in loso if r["analysed"]], "qwk", m),
                                         mse=rng_summary([r for r in loso if r["analysed"]], "mse", m)) for m in MODELS},
              qwk_diff_range_all27=dict(min=min(r["qwk_diff_RetNet_minus_ABMIL"] for r in loso), max=max(r["qwk_diff_RetNet_minus_ABMIL"] for r in loso)),
              max_abs_delta_qwk={m: max((abs(r[m]["delta_qwk"]), r["site"]) for r in loso) for m in MODELS},
              max_abs_delta_mse={m: max((abs(r[m]["delta_mse"]), r["site"]) for r in loso) for m in MODELS})
    print(f"P1 done ({time.time() - t0:.1f}s)")

    # ================================================================ P2: cluster bootstrap, overall
    def run_scheme(iterator):
        vals, sizes = [], []
        for idx in iterator:
            yy = y[idx]
            qR, qA = safe_qwk(yy, pred["RetNet"][idx]), safe_qwk(yy, pred["ABMIL"][idx])
            mR, mA = float((pred["RetNet"][idx] - yy).mean()), float((pred["ABMIL"][idx] - yy).mean())
            vals.append((qR, qA, qR - qA, mR, mA, mR - mA))
            sizes.append(len(idx))
        V = np.array(vals)
        names = ["qwk_RetNet", "qwk_ABMIL", "qwk_diff", "mse_RetNet", "mse_ABMIL", "mse_diff"]
        out = {}
        for j, nm in enumerate(names):
            col = V[:, j]
            fin = col[np.isfinite(col)]
            out[nm] = dict(ci=pct_ci(col), sd=float(fin.std(ddof=1)), n_undefined=int((~np.isfinite(col)).sum()),
                           share_above_0=float(np.mean(fin > 0)), share_below_0=float(np.mean(fin < 0)))
        out["resample_size"] = dict(mean=float(np.mean(sizes)), min=int(np.min(sizes)), max=int(np.max(sizes)))
        return out

    rng = np.random.default_rng(SEED)                          # order: slide, patient-cluster, two-stage
    p2 = dict(point=dict(qwk_RetNet=q_full["RetNet"], qwk_ABMIL=q_full["ABMIL"], qwk_diff=q_full["RetNet"] - q_full["ABMIL"],
                         mse_RetNet=mse_full["RetNet"], mse_ABMIL=mse_full["ABMIL"], mse_diff=mse_full["RetNet"] - mse_full["ABMIL"]),
              seed=SEED, rng_order="slide, patient-cluster, two-stage (one default_rng(20261205))")
    p2["slide"] = run_scheme(iter_slide(n, rng))
    p2["patient_cluster"] = run_scheme(iter_patient(pat, rng))
    p2["two_stage_site_patient"] = run_scheme(iter_two_stage(site, pat, rng))
    p2["width_ratio_vs_slide"] = {k: {sch: (p2[sch][k]["ci"][1] - p2[sch][k]["ci"][0]) / (p2["slide"][k]["ci"][1] - p2["slide"][k]["ci"][0])
                                      for sch in ("patient_cluster", "two_stage_site_patient")}
                                  for k in ["qwk_RetNet", "qwk_ABMIL", "qwk_diff", "mse_RetNet", "mse_ABMIL", "mse_diff"]}
    p2["r1_printed_cis_replayed_seed42"] = rep12
    p2["n_undefined_total"] = int(sum(p2[s][k]["n_undefined"] for s in ("slide", "patient_cluster", "two_stage_site_patient")
                                      for k in ["qwk_RetNet", "qwk_ABMIL", "qwk_diff", "mse_RetNet", "mse_ABMIL", "mse_diff"]))
    print(f"P2 overall done ({time.time() - t0:.1f}s)")

    # ================================================================ P2 per-site + P3(b): stratified patient bootstrap
    usite = np.unique(site)
    code = {s: i for i, s in enumerate(usite)}
    scode = np.array([code[s] for s in site])
    key = scode * 6 + y
    S = len(usite)
    full_idx = np.arange(n)
    tables = {m: site_grade_tables(key, err[m], full_idx, S) for m in MODELS}
    adj_point = {m: adjust(*tables[m]) for m in MODELS}           # obs, exp, diff, ref (S x 6)
    rng = np.random.default_rng(SEED)
    boot = {m: dict(obs=[], diff=[], diff_fixedref=[], exp=[]) for m in MODELS}
    for idx in iter_stratified_patient(site, pat, rng):
        for m in MODELS:
            s_, c_ = site_grade_tables(key, err[m], idx, S)
            obs_b, exp_b, diff_b, _ = adjust(s_, c_)
            _, _, diff_fx, _ = adjust(s_, c_, ref=adj_point[m][3])
            boot[m]["obs"].append(obs_b)
            boot[m]["exp"].append(exp_b)
            boot[m]["diff"].append(diff_b)
            boot[m]["diff_fixedref"].append(diff_fx)
    for m in MODELS:
        for k in boot[m]:
            boot[m][k] = np.array(boot[m][k])                   # B x S
    per_site = {m: [] for m in MODELS}
    for m in MODELS:
        obs, exp_, diff, ref = adj_point[m]
        for s in analysed:
            j = code[s]
            mm = site == s
            gc = {g: int((y[mm] == g).sum()) for g in GRADES}
            row = dict(site=s, n=int(mm.sum()), n_patients=pat_counts[s], few_patients=bool(pat_counts[s] < 8),
                       grade_counts=gc, true5_share=float(np.mean(y[mm] == 5)),
                       obs=float(obs[j]), obs_ci_patient=pct_ci(boot[m]["obs"][:, j]),
                       obs_n_undefined=int((~np.isfinite(boot[m]["obs"][:, j])).sum()),
                       expected=float(exp_[j]), expected_ci_patient=pct_ci(boot[m]["exp"][:, j]),
                       diff=float(diff[j]), diff_ci_patient=pct_ci(boot[m]["diff"][:, j]),
                       diff_n_undefined=int((~np.isfinite(boot[m]["diff"][:, j])).sum()),
                       diff_ci_patient_fixed_reference=pct_ci(boot[m]["diff_fixedref"][:, j]),
                       reference_grade_means_other_sites={g: float(ref[j, g]) for g in GRADES})
            if m == "RetNet":
                row["obs_ci_slide_r1_printed"] = t17[s]["bias_ci"]
                row["obs_ci_slide_r1_replayed"] = rep17[s]
            per_site[m].append(row)
    rank = {}
    for m in MODELS:
        d_sorted = sorted(per_site[m], key=lambda r: r["diff"])
        o_sorted = sorted(per_site[m], key=lambda r: r["obs"])
        rank[m] = dict(order_by_diff=[r["site"] for r in d_sorted], order_by_obs=[r["site"] for r in o_sorted],
                       YL_rank_by_obs_1_is_least=[r["site"] for r in o_sorted].index("YL") + 1,
                       YL_rank_by_diff_1_is_most_negative=[r["site"] for r in d_sorted].index("YL") + 1,
                       n_obs_ci_above_0=sum(r["obs_ci_patient"][0] > 0 for r in per_site[m]),
                       n_obs_ci_below_0=sum(r["obs_ci_patient"][1] < 0 for r in per_site[m]),
                       n_obs_positive=sum(r["obs"] > 0 for r in per_site[m]),
                       n_diff_positive=sum(r["diff"] > 0 for r in per_site[m]),
                       n_diff_ci_above_0=sum(r["diff_ci_patient"][0] > 0 for r in per_site[m]),
                       n_diff_ci_below_0=sum(r["diff_ci_patient"][1] < 0 for r in per_site[m]),
                       sites_diff_ci_above_0=[r["site"] for r in per_site[m] if r["diff_ci_patient"][0] > 0],
                       sites_diff_ci_below_0=[r["site"] for r in per_site[m] if r["diff_ci_patient"][1] < 0],
                       n_diff_ci_fixedref_above_0=sum(r["diff_ci_patient_fixed_reference"][0] > 0 for r in per_site[m]),
                       n_diff_ci_fixedref_below_0=sum(r["diff_ci_patient_fixed_reference"][1] < 0 for r in per_site[m]),
                       sites_obs_ci_not_above_0=[r["site"] for r in per_site[m] if not r["obs_ci_patient"][0] > 0],
                       sites_obs_ci_degenerate=[r["site"] for r in per_site[m] if r["obs_ci_patient"][0] == r["obs_ci_patient"][1]],
                       diff_range=[d_sorted[0]["diff"], d_sorted[-1]["diff"]])
        a_sorted = sorted(per_site[m], key=lambda r: abs(r["diff"]))
        rank[m].update(order_by_abs_diff=[r["site"] for r in a_sorted],
                       YL_rank_by_abs_diff_1_is_closest_to_0=[r["site"] for r in a_sorted].index("YL") + 1,
                       least_by_obs=o_sorted[0]["site"], least_by_diff=d_sorted[0]["site"], closest_to_0_by_diff=a_sorted[0]["site"])
        # same counts restricted to the 12 sites with >= 8 patients (patient-cluster intervals are coarse below that)
        rows12 = [r for r in per_site[m] if not r["few_patients"]]
        rank[m]["n_obs_ci_above_0_sites_ge8_patients"] = [sum(r["obs_ci_patient"][0] > 0 for r in rows12), len(rows12)]
        if m == "RetNet":
            rank[m]["n_obs_ci_slide_r1_replayed_above_0"] = sum(r["obs_ci_slide_r1_replayed"][0] > 0 for r in per_site[m])
            rank[m]["sites_obs_ci_slide_r1_replayed_not_above_0"] = [r["site"] for r in per_site[m] if not r["obs_ci_slide_r1_replayed"][0] > 0]
    del boot
    print(f"P2 per-site / P3(b) done ({time.time() - t0:.1f}s)")

    # ---------------- P2: patient-level YL comparison
    pyl = pat_site == "YL"
    yl_tests = {}
    for m in MODELS:
        mw_s = stats.mannwhitneyu(err[m][yl], err[m][~yl])
        mw_p = stats.mannwhitneyu(pat_err[m][pyl], pat_err[m][~pyl])
        yl_tests[m] = dict(slide=dict(n_yl=int(yl.sum()), n_other=int((~yl).sum()), mean_yl=float(err[m][yl].mean()),
                                      mean_other=float(err[m][~yl].mean()), U=float(mw_s.statistic), p=float(mw_s.pvalue)),
                           patient=dict(n_yl=int(pyl.sum()), n_other=int((~pyl).sum()), mean_yl=float(pat_err[m][pyl].mean()),
                                        mean_other=float(pat_err[m][~pyl].mean()), U=float(mw_p.statistic), p=float(mw_p.pvalue)))
    yl_tests["test"] = "scipy.stats.mannwhitneyu(YL, all other cancer units), defaults (two-sided, continuity correction, method 'auto'), as ia02/R1"

    # ================================================================ P3(a): error by true grade
    p3a = {}
    for m in MODELS:
        p3a[m] = {g: dict(n=int((y == g).sum()), n_patients=int(np.unique(pat[y == g]).size), mse=float(err[m][y == g].mean()),
                          over=int((err[m][y == g] > 0).sum()), exact=int((err[m][y == g] == 0).sum()), under=int((err[m][y == g] < 0).sum()))
                  for g in GRADES}

    # ================================================================ P3(c): stratified permutation tests
    p3c = {}
    m_sl = np.isin(site, analysed)
    sl_codes = np.unique(site[m_sl], return_inverse=True)[1]
    m_pt = np.isin(pat_site, big8p)
    pt_codes = np.unique(pat_site[m_pt], return_inverse=True)[1]
    for m in MODELS:
        ev = err[m][m_sl].astype(float)
        pv = pat_err[m][m_pt]
        chk = abs(bv_stat(sl_codes, ev) - between_var_r1(site[m_sl], ev, analysed))
        p3c[m] = dict(
            slide_stratified=perm_test(sl_codes, ev, y[m_sl], np.random.default_rng(SEED)),
            slide_unstratified_seed20261205=perm_test(sl_codes, ev, None, np.random.default_rng(SEED)),
            patient_stratified=perm_test(pt_codes, pv, pat_y[m_pt], np.random.default_rng(SEED)),
            patient_unstratified_seed20261205=perm_test(pt_codes, pv, None, np.random.default_rng(SEED)))
        p3c[m]["check_abs_diff_vectorised_stat_vs_r1_loop"] = chk
        assert chk < 1e-12, chk
        p3c[m]["verification_label_permutation"] = dict(
            slide=perm_test_labels(site[m_sl], ev, y[m_sl], analysed, np.random.default_rng(SEED)),
            patient=perm_test_labels(pat_site[m_pt], pv, pat_y[m_pt], big8p, np.random.default_rng(SEED)))
    p3c["RetNet"]["r1_unstratified_replay_seed42"] = dict(slide=het8, patient=dict(**het8p, sites=big8p))
    p3c["analysed_sets"] = dict(slide=dict(sites=analysed, n_units=int(m_sl.sum())), patient=dict(sites=big8p, n_units=int(m_pt.sum())),
                                stratum_slide="true ISUP grade of the slide", stratum_patient="reference grade of the patient")
    print(f"P3(c) done ({time.time() - t0:.1f}s)")

    # ================================================================ P3(d): YL low-grade slides
    oth = ~yl
    p3d = dict(per_grade={})
    for g in GRADES:
        a, o = yl & (y == g), oth & (y == g)
        p3d["per_grade"][g] = dict(
            yl_n=int(a.sum()), yl_over=int((e_r[a] > 0).sum()), yl_exact=int((e_r[a] == 0).sum()), yl_under=int((e_r[a] < 0).sum()),
            yl_mse=float(e_r[a].mean()) if a.any() else None, yl_patients=int(np.unique(pat[a]).size),
            other_n=int(o.sum()), other_over=int((e_r[o] > 0).sum()), other_exact=int((e_r[o] == 0).sum()), other_under=int((e_r[o] < 0).sum()),
            other_mse=float(e_r[o].mean()) if o.any() else None)
    lo = [g for g in GRADES if g < 5 and p3d["per_grade"][g]["yl_n"] > 0]      # the grades YL has below ISUP 5
    yl_b5 = sum(p3d["per_grade"][g]["yl_n"] for g in lo)
    yl_b5_over = sum(p3d["per_grade"][g]["yl_over"] for g in lo)
    oth_b5 = sum(p3d["per_grade"][g]["other_n"] for g in lo)
    oth_b5_over = sum(p3d["per_grade"][g]["other_over"] for g in lo)
    std_exp = sum(p3d["per_grade"][g]["yl_n"] * p3d["per_grade"][g]["other_over"] / p3d["per_grade"][g]["other_n"] for g in lo)
    a = yl & (y < 5)
    assert int(a.sum()) == yl_b5
    p3d.update(yl_grades_below5=lo, yl_below5_n=yl_b5, yl_below5_over=yl_b5_over, yl_below5_over_share=yl_b5_over / yl_b5,
               yl_below5_patients=int(np.unique(pat[a]).size), yl_below5_over_patients=int(np.unique(pat[a & (e_r > 0)]).size),
               other_same_grades_n=oth_b5, other_same_grades_over=oth_b5_over, other_same_grades_over_share=oth_b5_over / oth_b5,
               other_same_grades_patients=int(np.unique(pat[oth & np.isin(y, lo)]).size),
               yl_expected_over_at_other_sites_grade_rates=std_exp, yl_expected_over_share_at_other_sites_grade_rates=std_exp / yl_b5,
               yl_n=int(yl.sum()), yl_patients=int(np.unique(pat[yl]).size), other_n=int(oth.sum()),
               note="other = the 26 other sites (384 slides); 'same grades' = the grades YL has below ISUP 5; RetNet, rule R2")

    # ================================================================ P3(e): Spearman across the 15 sites
    p3e = {}
    for m in MODELS:
        sh5 = np.array([r["true5_share"] for r in per_site[m]])
        ob = np.array([r["obs"] for r in per_site[m]])
        df = np.array([r["diff"] for r in per_site[m]])
        r1_, r2_ = stats.spearmanr(ob, sh5), stats.spearmanr(df, sh5)
        p3e[m] = dict(raw_vs_share5=dict(rho=float(r1_.statistic), p=float(r1_.pvalue)),
                      adjusted_vs_share5=dict(rho=float(r2_.statistic), p=float(r2_.pvalue)), n_sites=len(sh5))
    ob_r = np.array([r["obs"] for r in per_site["RetNet"]]); ob_a = np.array([r["obs"] for r in per_site["ABMIL"]])
    df_r = np.array([r["diff"] for r in per_site["RetNet"]]); df_a = np.array([r["diff"] for r in per_site["ABMIL"]])
    extras = dict(spearman_site_values_RetNet_vs_ABMIL=dict(raw=float(stats.spearmanr(ob_r, ob_a).statistic),
                                                            adjusted=float(stats.spearmanr(df_r, df_a).statistic),
                                                            r1_01_stored_raw=r101["site_pattern"]["ABMIL"]["spearman_vs_retnet_sites"]))

    res.update(P1=p1, P2=p2, P2_per_site_and_P3b=dict(per_site=per_site, summary=rank,
                                                     method="stratified patient-cluster bootstrap: patients drawn with replacement within every one "
                                                            "of the 27 sites (site sizes in patients fixed), B = 2,000, default_rng(20261205); per "
                                                            "replicate the site's observed mean, its grade mix and the grade-specific means of all "
                                                            "other sites are recomputed (primary); 'fixed_reference' keeps the other-site grade "
                                                            "means at their observed values (sensitivity)."),
               P2_yl_test=yl_tests, P3a=p3a, P3c=p3c, P3d=p3d, P3e=p3e, extras=extras, runtime_s=time.time() - t0)
    write_json(res)
    print(f"\nwrote {OUT_JSON} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
