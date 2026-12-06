"""r2_wp1_rank.py -- NCA R2 (NCAA-D-26-03151R1, second revision), WP1 items P4, P5 and P6.

Post hoc analyses requested by the second review; specified in revision_R2/01_decision_and_plan.md (section 4, WP1,
P4-P6) before computation. CPU only, read-only on the project (writes only next to this script).

P4  Kendall tau-b (exact two-sided p, n = 12) between the PANDA quantity of R1's interim (seed-42) form of H4 and the
    cancer-only TCGA-PRAD QWK (rule R2, five-fold ensemble, mean over five bag-subsampling draws) of the seed-42
    checkpoint sets at 128 ... 4,096 patches and whole bags; ranks within encoder and overall; tau within encoder (n = 6).
P5  Three-seed nested form of RetNet/UNI v1 minus ABMIL/UNI2-h, best-by-mean vs best-by-mean (descriptive) and
    ABMIL/UNI v1 minus ABMIL/UNI2-h, with the H1 functions of multiseed_analysis.py (imported, not copied).
P6  Values copied (not computed) from r2_7b_results.json, with their key paths.

Step 0 gates reproduce the published R1 values first; any gate failure stops the script before P4-P6 are written.
Run: python -P r2_wp1_rank.py
"""
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True          # importing multiseed_analysis.py must not write a .pyc into the project
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np                      # noqa: E402
from scipy import stats                 # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

ROOT = Path(r"<PROJECT_ROOT>")
NCA = ROOT / "papers" / "NCA 2026"
AN = NCA / "revision_R1" / "analysis"
MS_TEX = NCA / "revision_R1" / "upload_EM" / "manuscript_R1.tex"
SUPP_MD = NCA / "revision_R1" / "manuscript" / "supplementary_revised.md"
V20_LOCAL = ROOT / "CLAM-master" / "CLAM_TR_Results" / "v20_fullscale"
OUT = Path(__file__).resolve().parent
OUT_JSON = OUT / "results_rank.json"

ENC = ["UNI", "UNI2-h"]
AGG = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
CELLS = [f"{e}|{a}" for e in ENC for a in AGG]
SEEDS = ["42", "43", "44"]
K = 5
SIZES = ["128", "256", "512", "1024", "2048", "4096", "full"]
FEAT2 = "reproduced_clam_pipeline"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------------- gates
class Gates:
    def __init__(self):
        self.rows = []

    def num(self, name, got, want, tol, source):
        ok = (got is not None) and (want is not None) and abs(float(got) - float(want)) <= tol
        self.rows.append(dict(name=name, got=got, want=want, tol=tol, source=source, status="PASS" if ok else "FAIL"))
        return ok

    def true(self, name, cond, detail, source):
        self.rows.append(dict(name=name, got=detail, want=True, tol=None, source=source, status="PASS" if cond else "FAIL"))
        return bool(cond)

    def failed(self):
        return [r for r in self.rows if r["status"] != "PASS"]


G = Gates()


# ---------------------------------------------------------------------------------------------- import H1 functions
MSA_PATH = AN / "multiseed_analysis.py"
_spec = importlib.util.spec_from_file_location("multiseed_analysis_r1", MSA_PATH)
msa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(msa)          # module body only defines constants and functions; main() is not called
assert msa.ENC == ENC and msa.AGG == AGG and msa.K == K


# ------------------------------------------------------------------------------------------------- Kendall utilities
def kendall_S(x, y):
    """S = concordant - discordant pairs; also tie counts."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    S = 0
    tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        sx, sy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
        tx += int(sx == 0)
        ty += int(sy == 0)
        S += int(sx * sy)
    return S, tx, ty


def own_exact_two_sided_p(n, S):
    """Exact permutation null of S for n untied items via the inversion-count (Mahonian) distribution."""
    npairs = n * (n - 1) // 2
    dist = [1]                                      # dist[k] = number of permutations with k inversions
    for m in range(2, n + 1):
        new = [0] * (len(dist) + m - 1)
        for k, c in enumerate(dist):
            for j in range(m):
                new[k + j] += c
        dist = new
    total = math.factorial(n)
    hit = sum(c for k, c in enumerate(dist) if abs(npairs - 2 * k) >= abs(S))
    return hit / total


def kendall(x, y):
    """Same call as multiseed_analysis.py (scipy default: tau-b, method 'auto'); exact two-sided p when untied."""
    S, tx, ty = kendall_S(x, y)
    n = len(x)
    r_default = stats.kendalltau(x, y)                         # as in multiseed_analysis.py, H4 line
    out = dict(n=n, S=S, n_pairs=n * (n - 1) // 2, tied_pairs_x=tx, tied_pairs_y=ty,
               tau_b=float(r_default.statistic), p_two_sided=float(r_default.pvalue))
    if tx == 0 and ty == 0:
        r_exact = stats.kendalltau(x, y, method="exact")
        p_own = own_exact_two_sided_p(n, S)
        assert abs(r_exact.pvalue - r_default.pvalue) < 1e-15, "scipy default did not use the exact method"
        assert abs(p_own - r_exact.pvalue) < 1e-12, f"own exact p {p_own} != scipy exact {r_exact.pvalue}"
        assert abs(r_default.statistic - S / out["n_pairs"]) < 1e-12
        out.update(method="exact (no ties)", p_exact_own_enumeration=p_own)
    else:
        out.update(method="scipy default with ties (asymptotic, tie-corrected tau-b)")
    return out


def ranks_desc(v):
    """1 = highest value; ties get the same (minimum) rank."""
    v = np.asarray(v, float)
    return [int(1 + np.sum(v > x)) for x in v]


# ------------------------------------------------------------------------------------------------------------ inputs
INPUTS = {p.name if p.parent == AN else str(p.relative_to(ROOT)): sha256(p) for p in [
    AN / "stat_audit" / "a1_fold_qwk.json", AN / "multiseed_tables_final_2026-11-02.json", AN / "multiseed_analysis.py",
    AN / "r1_01_results.json", AN / "r1_05_results.json", AN / "r1_08_results.json", AN / "r1_05_holm.json",
    AN / "tcga_cells_nested.csv", AN / "h4_tcga_cells_primary.csv", AN / "h4_tcga_cells_sensitivity.csv",
    AN / "r2_7b_results.json", AN / "r2_7b_report.md", MS_TEX, SUPP_MD]}

a1 = jload(AN / "stat_audit" / "a1_fold_qwk.json")
ms = jload(AN / "multiseed_tables_final_2026-11-02.json")
r101 = jload(AN / "r1_01_results.json")
r105 = jload(AN / "r1_05_results.json")
r108 = jload(AN / "r1_08_results.json")
r105h = jload(AN / "r1_05_holm.json")
r27 = jload(AN / "r2_7b_results.json")
TEX = MS_TEX.read_text(encoding="utf-8").splitlines()
SUPP = SUPP_MD.read_text(encoding="utf-8").splitlines()


def tex_line(n):
    return TEX[n - 1]


def read_cells_csv(p):
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    d = {}
    for r in rows:
        d[f"{r['encoder']}|{r['aggregator']}"] = float(r["qwk"])     # last row wins, as in multiseed_analysis.py
    return [d[c] for c in CELLS], rows


res = dict(script="r2_wp1_rank.py", scope="post hoc (second review); CPU only; read-only on the project",
           inputs_sha256=INPUTS, multiseed_analysis_sha256=sha256(MSA_PATH))

# =================================================================================================================
# STEP 0 -- gates
# =================================================================================================================
# ---- A. PANDA quantity of H4 (three-seed nested cell means), from three sources
Q = np.full((len(SEEDS), 2, 6, K), np.nan)                     # fold-indexed: a1 stores nested[seed][enc][agg][fold]
for s_i, s in enumerate(SEEDS):
    for e_i, e in enumerate(ENC):
        for a_i, a in enumerate(AGG):
            v = a1["nested"][s][e][a]
            assert len(v) == K and all(x is not None for x in v)
            Q[s_i, e_i, a_i] = v
x_a1 = Q.mean(0).mean(2).reshape(-1)                            # = multiseed_analysis.py: Qs = Q.mean(0); P = Qs.mean(2)
x_ms = np.array([ms["cells"][c]["mean"] for c in CELLS])
x_r105 = np.array(r105["h4"]["primary"]["panda"])
x_r108 = np.array(r108["h4_confirmatory"]["x"])
x_r108_interim = np.array(r108["h4_sensitivity"]["interim_primary_pairing"]["x"])
assert r105["h4"]["cells_order"] == CELLS and r108["h4_confirmatory"]["cells_order"] == CELLS
G.num("A1 PANDA cell means: a1 recomputation (mean over seeds and folds) vs multiseed_tables cells[*].mean, max |diff|",
      float(np.abs(x_a1 - x_ms).max()), 0.0, 1e-12, "stat_audit/a1_fold_qwk.json nested; multiseed_tables_final_2026-11-02.json cells")
G.num("A2 PANDA vector of the interim H4 (r1_05 h4.primary.panda) == multiseed cells means, max |diff|",
      float(np.abs(x_r105 - x_ms).max()), 0.0, 0.0, "r1_05_results.json h4.primary.panda")
G.num("A3 PANDA vector of the pre-registered H4 (r1_08 h4_confirmatory.x) == interim PANDA vector, max |diff|",
      float(np.abs(x_r108 - x_r105).max()), 0.0, 0.0, "r1_08_results.json h4_confirmatory.x")
G.num("A4 PANDA vector of r1_08 interim_primary_pairing.x == pre-registered x, max |diff|",
      float(np.abs(x_r108_interim - x_r108).max()), 0.0, 0.0, "r1_08_results.json h4_sensitivity.interim_primary_pairing.x")
G.true("A5 panda_source strings name the three-seed nested means",
       "nested" in r105["h4"]["panda_source"] and "nested" in r108["h4_confirmatory"]["panda_source"],
       [r105["h4"]["panda_source"], r108["h4_confirmatory"]["panda_source"]], "r1_05 h4.panda_source; r1_08 h4_confirmatory.panda_source")

# Table 6 of R1 (tab:multiseed): per-seed means and the three-seed mean, printed to 4 dp
i0 = next(i for i, L in enumerate(TEX) if r"\label{tab:multiseed}" in L)
i1 = next(i for i in range(i0, len(TEX)) if r"\end{tabular}" in TEX[i])
enc_now, n_tab = None, 0
tab6_mismatch = []
for i in range(i0, i1):
    L = TEX[i]
    if r"\emph{UNI~v1}" in L:
        enc_now = "UNI"
    elif r"\emph{UNI2-h}" in L:
        enc_now = "UNI2-h"
    parts = [p.strip() for p in L.split("&")]
    if enc_now and parts and parts[0] in AGG:
        nums = [re.sub(r"[^0-9.]", "", p) for p in parts[1:5]]
        c = f"{enc_now}|{parts[0]}"
        want = [f"{ms['cells'][c]['seed_means'][s]:.4f}" for s in SEEDS] + [f"{ms['cells'][c]['mean']:.4f}"]
        n_tab += 1
        if nums != want:
            tab6_mismatch.append((c, nums, want, i + 1))
G.true("A6 R1 Table 6 (tab:multiseed) per-seed and three-seed means == stored values at 4 dp (12 rows)",
       n_tab == 12 and not tab6_mismatch, dict(rows=n_tab, mismatches=tab6_mismatch), f"manuscript_R1.tex L{i0 + 1}-L{i1 + 1}")

# ---- B. TCGA cells and the published H4 values
y_nested, _ = read_cells_csv(AN / "tcga_cells_nested.csv")
y_interim, _ = read_cells_csv(AN / "h4_tcga_cells_primary.csv")
y_interim_sens, _ = read_cells_csv(AN / "h4_tcga_cells_sensitivity.csv")
y_nested, y_interim, y_interim_sens = map(np.array, (y_nested, y_interim, y_interim_sens))
G.num("B1 tcga_cells_nested.csv == r1_08 h4_confirmatory.y, max |diff|",
      float(np.abs(y_nested - np.array(r108["h4_confirmatory"]["y"])).max()), 0.0, 1e-15, "r1_08_results.json h4_confirmatory.y")
G.num("B2 h4_tcga_cells_primary.csv == r1_05 h4.primary.tcga, max |diff|",
      float(np.abs(y_interim - np.array(r105["h4"]["primary"]["tcga"])).max()), 0.0, 0.0, "r1_05_results.json h4.primary.tcga")
G.num("B3 h4_tcga_cells_primary.csv == r1_08 interim_primary_pairing.y, max |diff|",
      float(np.abs(y_interim - np.array(r108["h4_sensitivity"]["interim_primary_pairing"]["y"])).max()), 0.0, 0.0,
      "r1_08_results.json h4_sensitivity.interim_primary_pairing.y")

h4_pre = kendall(x_ms, y_nested)
h4_int = kendall(x_ms, y_interim)
h4_int_s = kendall(x_ms, y_interim_sens)
G.num("B4 pre-registered H4 tau_b (reproduced vs r1_08 h4_confirmatory.tau_b)", h4_pre["tau_b"], r108["h4_confirmatory"]["tau_b"], 1e-12, "r1_08_results.json")
G.num("B5 pre-registered H4 exact two-sided p (vs r1_08 h4_confirmatory.p_two_sided)", h4_pre["p_two_sided"], r108["h4_confirmatory"]["p_two_sided"], 1e-12, "r1_08_results.json")
G.num("B6 pre-registered H4 S (vs r1_08 h4_confirmatory.S)", h4_pre["S"], r108["h4_confirmatory"]["S"], 0, "r1_08_results.json")
pub808 = tex_line(808)
G.true("B7 R1 L808 prints the pre-registered H4 as tau = -0.52 (S = -34; exact two-sided p = 0.021)",
       r"$\tau = -0.52$ ($S = -34$; exact two-sided $p = 0.021$" in pub808
       and f"{h4_pre['tau_b']:.2f}" == "-0.52" and f"{h4_pre['p_two_sided']:.3f}" == "0.021" and h4_pre["S"] == -34,
       dict(tau=h4_pre["tau_b"], p=h4_pre["p_two_sided"], S=h4_pre["S"]), "manuscript_R1.tex L808")
G.num("B8 interim H4 tau_b (vs r1_05 h4.primary.tau)", h4_int["tau_b"], r105["h4"]["primary"]["tau"], 1e-12, "r1_05_results.json")
G.num("B9 interim H4 two-sided p (vs r1_05 h4.primary.p_scipy_two_sided)", h4_int["p_two_sided"], r105["h4"]["primary"]["p_scipy_two_sided"], 1e-12, "r1_05_results.json")
G.num("B10 interim H4 S (vs r1_08 interim_primary_pairing.S)", h4_int["S"], r108["h4_sensitivity"]["interim_primary_pairing"]["S"], 0, "r1_08_results.json")
G.num("B11 interim H4 with three-seed UNI2-h cells, tau_b (vs r1_05 h4.sensitivity_seed_mean.tau)", h4_int_s["tau_b"], r105["h4"]["sensitivity_seed_mean"]["tau"], 1e-12, "r1_05_results.json")
G.num("B12 interim H4 with three-seed UNI2-h cells, p (vs r1_05 h4.sensitivity_seed_mean.p_scipy_two_sided)", h4_int_s["p_two_sided"], r105["h4"]["sensitivity_seed_mean"]["p_scipy_two_sided"], 1e-12, "r1_05_results.json")
G.true("B13 R1 L808 prints the interim pairing as tau = -0.52 (p = 0.021), or -0.48 (p = 0.031) with the three-seed UNI2-h values",
       r"(the interim pairing used before the nested UNI~v1 evaluation was available), $\tau = -0.52$ ($p = 0.021$), or $-0.48$ ($p = 0.031$) with the three-seed UNI2-h values" in pub808
       and f"{h4_int['tau_b']:.2f}" == "-0.52" and f"{h4_int['p_two_sided']:.3f}" == "0.021"
       and f"{h4_int_s['tau_b']:.2f}" == "-0.48" and f"{h4_int_s['p_two_sided']:.3f}" == "0.031",
       dict(interim=[h4_int["tau_b"], h4_int["p_two_sided"]], interim_3seed_uni2h=[h4_int_s["tau_b"], h4_int_s["p_two_sided"]]),
       "manuscript_R1.tex L808")
w_pre = {e: kendall(x_ms[i * 6:(i + 1) * 6], y_nested[i * 6:(i + 1) * 6]) for i, e in enumerate(ENC)}
for e in ENC:
    G.num(f"B14 pre-registered within-encoder tau ({e}) vs r1_08 within_encoder_nested", w_pre[e]["tau_b"],
          r108["h4_sensitivity"]["within_encoder_nested"][e]["tau_b"], 1e-12, "r1_08_results.json")
    G.num(f"B15 pre-registered within-encoder p ({e}) vs r1_08 within_encoder_nested", w_pre[e]["p_two_sided"],
          r108["h4_sensitivity"]["within_encoder_nested"][e]["p_two_sided"], 1e-12, "r1_08_results.json")
G.true("B16 R1 L808 prints the within-encoder taus as -0.47 (p = 0.27) and -0.60 (p = 0.14)",
       r"$\tau = -0.47$ on UNI~v1 ($p = 0.27$) and $-0.60$ on UNI2-h ($p = 0.14$)" in pub808
       and f"{w_pre['UNI']['tau_b']:.2f}" == "-0.47" and f"{w_pre['UNI']['p_two_sided']:.2f}" == "0.27"
       and f"{w_pre['UNI2-h']['tau_b']:.2f}" == "-0.60" and f"{w_pre['UNI2-h']['p_two_sided']:.2f}" == "0.14",
       {e: [w_pre[e]["tau_b"], w_pre[e]["p_two_sided"]] for e in ENC}, "manuscript_R1.tex L808")
raw = r108["holm_H1_H4"]["raw"]
adj = msa.holm([raw["H1"], raw["H2"], raw["H3"], raw["H4"]])
G.num("B17 Holm over H1-H4 (multiseed_analysis.holm): H1 adjusted", float(adj[0]), r108["holm_H1_H4"]["adjusted"]["H1"], 1e-12, "r1_08_results.json holm_H1_H4")
G.num("B18 Holm over H1-H4: H4 adjusted", float(adj[3]), r108["holm_H1_H4"]["adjusted"]["H4"], 1e-12, "r1_08_results.json holm_H1_H4")
G.num("B19 raw H4 p in the Holm family == reproduced pre-registered H4 p", raw["H4"], h4_pre["p_two_sided"], 1e-12, "r1_08_results.json holm_H1_H4.raw.H4")

# ---- C. P4 inputs: bag-subsampling records of the seed-42 checkpoint sets
bag1 = {(r["aggregator"], str(r["bag_size"])): r for r in r101["bag_subsampling"]}
G.true("C1 r1_01 bag_subsampling holds exactly 6 aggregators x 7 sizes (42 records, no duplicates)",
       len(r101["bag_subsampling"]) == 42 and set(bag1) == {(a, s) for a in AGG for s in SIZES}, len(bag1), "r1_01_results.json bag_subsampling")
uni_full = np.array([bag1[(a, "full")]["cancer_qwk_R2_mean"] for a in AGG])
G.num("C2 r1_01 'full' bag values == r1_01 configs[*].R2.cancer_only.qwk, max |diff|",
      float(np.abs(uni_full - np.array([r101["configs"][a]["R2"]["cancer_only"]["qwk"] for a in AGG])).max()), 0.0, 0.0, "r1_01_results.json")
G.num("C3 r1_01 'full' bag values == UNI v1 cells of the interim H4, max |diff|",
      float(np.abs(uni_full - y_interim[:6]).max()), 0.0, 0.0, "h4_tcga_cells_primary.csv")
G.num("C4 r1_01 'full' SD over draws == 0 (whole bag is deterministic), max", float(max(bag1[(a, "full")]["cancer_qwk_R2_std"] for a in AGG)), 0.0, 0.0, "r1_01_results.json")

SET2 = {a: ("nested|42" if a == "ABMIL" else "v20_submitted|42") for a in AGG}       # UNI2-h primary checkpoint sets
summ2, draw2 = r105["bag_subsampling"]["summary"], r105["bag_subsampling"]["per_draw"]
dev, n_draws_ok = 0.0, True
for a in AGG:
    for s in SIZES:
        key = f"{SET2[a]}|{a}|{FEAT2}|{s}"
        assert key in summ2 and key in draw2, key
        dr = draw2[key]
        n_draws_ok &= (sorted(d["draw"] for d in dr) == list(range(5)))
        dev = max(dev, abs(float(np.mean([d["cancer_qwk_R2"] for d in dr])) - summ2[key]["cancer_qwk_R2_mean"]))
G.true("C5 r1_05 per_draw holds draws 0-4 for every P4 UNI2-h set and size", n_draws_ok, n_draws_ok, "r1_05_results.json bag_subsampling.per_draw")
G.num("C6 r1_05 summary cancer_qwk_R2_mean == mean over the 5 per_draw values, max |diff|", dev, 0.0, 1e-12, "r1_05_results.json bag_subsampling")
uni2_full = np.array([summ2[f"{SET2[a]}|{a}|{FEAT2}|full"]["cancer_qwk_R2_mean"] for a in AGG])
G.num("C7 r1_05 'full' bag values == UNI2-h cells of the interim H4, max |diff|", float(np.abs(uni2_full - y_interim[6:]).max()), 0.0, 1e-12, "h4_tcga_cells_primary.csv")
G.num("C8 r1_05 'full' bag values == r1_05 configs[*].R2.cancer_only.qwk, max |diff|",
      float(np.abs(uni2_full - np.array([r105["configs"][f"{SET2[a]}|{a}|{FEAT2}"]["R2"]["cancer_only"]["qwk"] for a in AGG])).max()), 0.0, 1e-12, "r1_05_results.json configs")
G.true("C9 v20_submitted UNI2-h ABMIL set absent from r1_05 (only 1/5 fold checkpoints; ABMIL uses nested seed 42)",
       not any(k.startswith("v20_submitted|42|ABMIL") for k in r105["configs"]) and any("ABMIL" in n for n in r105["provenance"]["run_info"]["notes"]),
       r105["provenance"]["run_info"]["notes"], "r1_05_results.json provenance.run_info.notes")

# Supplement S13 tables (a) and (a2): every printed QWK (3 dp) == stored mean over draws
def s13_table(header_start):
    """Parse only the first contiguous markdown table after the header line (stops at the first non-table line)."""
    i = next(k for k, L in enumerate(SUPP) if L.startswith(header_start))
    j = next(k for k in range(i + 1, len(SUPP)) if SUPP[k].startswith("|"))
    rows = {}
    while j < len(SUPP) and SUPP[j].startswith("|"):
        cells = [c.strip() for c in SUPP[j].strip().strip("|").split("|")]
        if len(cells) == 9 and cells[1] == "QWK":
            name = cells[0].split(" (")[0]
            assert name not in rows, f"duplicate row {name} in table after line {i + 1}"
            rows[name] = (cells[2:], j + 1)
        j += 1
    assert len(rows) == 6, (header_start, list(rows))
    return rows


s13 = {"UNI": s13_table("**(a) Bag subsampling.**"), "UNI2-h": s13_table("**(a2) Bag subsampling, UNI2-h.**")}
mism, n_cmp = [], 0
for e in ENC:
    for a in AGG:
        printed, _ = s13[e][a]
        for s, pr in zip(SIZES, printed):
            v = bag1[(a, s)]["cancer_qwk_R2_mean"] if e == "UNI" else summ2[f"{SET2[a]}|{a}|{FEAT2}|{s}"]["cancer_qwk_R2_mean"]
            n_cmp += 1
            if f"{v:.3f}" != pr:
                mism.append((e, a, s, pr, v))
G.true("C10 Supplement S13 tables (a)/(a2): all 84 printed cancer-only QWKs == stored means at 3 dp", n_cmp == 84 and not mism,
       dict(compared=n_cmp, mismatches=mism), "supplementary_revised.md S13 (a), (a2)")

# ---- D. H1 reproduction (P5 gate) and fold alignment
seedcells_dev = max(abs(Q[si, ei, ai, f] - ms["seedcells"][f"{s}|{e}|{a}"]["fold_qwks"][f])
                    for si, s in enumerate(SEEDS) for ei, e in enumerate(ENC) for ai, a in enumerate(AGG) for f in range(K))
G.num("D1 a1 nested fold QWK (fold-indexed) == multiseed_tables seedcells[*].fold_qwks (fold-indexed), max |diff| over 180 runs",
      float(seedcells_dev), 0.0, 1e-12, "a1_fold_qwk.json nested; multiseed_tables_final seedcells")
G.true("D2 a1 audit recorded identical sorted slide sets and labels per fold across all 36 nested runs (both encoders) and 12 v20 runs",
       a1["checks"]["slide_set_label_identity"].startswith("PASS"), a1["checks"]["slide_set_label_identity"], "a1_fold_qwk.json checks")
for c in ["max_abs_recomputed_vs_stored", "max_abs_own_vs_sklearn"]:
    G.num(f"D3 a1 check {c}", a1["checks"][c], 0.0, 1e-12, "a1_fold_qwk.json checks")
G.num("D4 a1 files read (180 nested + 60 v20)", a1["checks"]["files_read"], 240, 0, "a1_fold_qwk.json checks")

# local copy of the v20 (seed-42, original protocol) per-fold prediction files: partition identity across encoders
part = dict(per_fold={}, mismatch=[], v20_qwk_vs_a1={})
for f in range(K):
    ref = None
    for e in ENC:
        for a in AGG:
            d = jload(V20_LOCAL / e / "predictions" / f"{a}_bestHP_fold{f}_predictions.json")
            ids = np.array(d["slide_ids"])
            o = np.argsort(ids)
            ids_s, y_s, p_s = ids[o], np.array(d["labels"], int)[o], np.array(d["predictions"], int)[o]
            if ref is None:
                ref = (ids_s, y_s)
                part["per_fold"][f] = dict(n=int(ids_s.size), label_counts=np.bincount(y_s, minlength=6).tolist())
            if not (np.array_equal(ref[0], ids_s) and np.array_equal(ref[1], y_s)):
                part["mismatch"].append((f, e, a))
            q = float(cohen_kappa_score(y_s, p_s, weights="quadratic", labels=list(range(6))))
            part["v20_qwk_vs_a1"][f"{e}|{a}|{f}"] = q - a1["v20"][e][a][f]
G.true("D5 local v20 bestHP files: identical sorted slide ids and labels per fold across 2 encoders x 6 aggregators",
       not part["mismatch"], part["mismatch"], "CLAM-master/CLAM_TR_Results/v20_fullscale/{UNI,UNI2-h}/predictions")
G.true("D6 local v20 fold sizes and label counts == a1 fold_n_test / fold_label_counts (recorded from the nested runs)",
       all(part["per_fold"][f]["n"] == a1["fold_n_test"][str(f)] and part["per_fold"][f]["label_counts"] == a1["fold_label_counts"][str(f)] for f in range(K)),
       part["per_fold"], "a1_fold_qwk.json fold_n_test, fold_label_counts")
v20_dev = {k: v for k, v in part["v20_qwk_vs_a1"].items() if abs(v) > 1e-12}
res["v20_local_qwk_minus_a1_nonzero"] = v20_dev             # informational (the UNI2-h ABMIL fold-0 file was re-run once)
inner_same = all(a1["inner_split"][s]["UNI"][str(f)] == a1["inner_split"][s]["UNI2-h"][str(f)] for s in SEEDS for f in range(K))
res["inner_split_descriptor_identical_across_encoders_within_seed"] = inner_same

ia, ir = AGG.index("ABMIL"), AGG.index("RetNet")
d1 = Q[:, 0, ir, :] - Q[:, 0, ia, :]
h1_rep, h1_fold, h1_seed = msa.paired(d1.ravel()), msa.paired(d1.mean(0)), msa.paired(d1.mean(1))
pr_h1 = ms["pairs"]["UNI|ABMIL|RetNet"]
G.num("D7 H1 mean difference (vs multiseed_tables pairs UNI|ABMIL|RetNet.mean)", h1_rep["mean"], pr_h1["mean"], 1e-12, "multiseed_tables_final pairs")
G.num("D8 H1 replicates positive", int((d1 > 0).sum()), pr_h1["replicates_positive"], 0, "multiseed_tables_final pairs")
G.num("D9 H1 Nadeau-Bengio p on seed-averaged folds (vs r1_05_holm h1_raw_nb_p_full_precision)", h1_fold["p_nb"], r105h["h1_raw_nb_p_full_precision"], 1e-12, "r1_05_holm.json")
G.num("D10 H1 NB CI lower (vs pairs ci_nb[0])", h1_fold["ci_nb"][0], pr_h1["ci_nb"][0], 1e-12, "multiseed_tables_final pairs")
G.num("D11 H1 NB CI upper (vs pairs ci_nb[1])", h1_fold["ci_nb"][1], pr_h1["ci_nb"][1], 1e-12, "multiseed_tables_final pairs")
G.num("D12 H1 sign-flip p over 15 replicates (vs pairs signflip_replicates)", h1_rep["p_signflip"], pr_h1["signflip_replicates"], 1e-12, "multiseed_tables_final pairs")
G.num("D13 H1 seed-level paired t p (vs pairs seed_level.p_naive)", h1_seed["p_naive"], pr_h1["seed_level"]["p_naive"], 1e-12, "multiseed_tables_final pairs")
G.num("D14 H1 seed-averaged fold differences (vs pairs by_fold), max |diff|", float(np.abs(d1.mean(0) - np.array(pr_h1["by_fold"])).max()), 0.0, 1e-12, "multiseed_tables_final pairs")
L41, L534 = tex_line(41), tex_line(534)
G.true("D15 R1 Abstract L41 prints H1 as 0.0124, 14 of 15 replicates positive, overlap-corrected p = 0.013",
       "by 0.0124 quadratic weighted kappa (QWK) over three seeds (14 of 15 replicates positive; overlap-corrected $p = 0.013$)" in L41
       and f"{h1_rep['mean']:.4f}" == "0.0124" and int((d1 > 0).sum()) == 14 and f"{h1_fold['p_nb']:.3f}" == "0.013",
       dict(mean=h1_rep["mean"], positive=int((d1 > 0).sum()), p_nb=h1_fold["p_nb"]), "manuscript_R1.tex L41")
G.true("D16 R1 L534 prints the per-seed gains +0.0126, +0.0155, +0.0092, CI +0.0044 to +0.0204, sign-flip p = 0.00012, seed-level p = 0.021",
       "it is $+0.0126$, $+0.0155$ and $+0.0092$ in seeds 42, 43 and 44" in L534 and "(95\\% CI $+0.0044$ to $+0.0204$)" in L534
       and "$p = 0.00012$" in L534 and "$p = 0.021$" in L534
       and [f"{v:+.4f}" for v in d1.mean(1)] == ["+0.0126", "+0.0155", "+0.0092"]
       and [f"{v:+.4f}" for v in h1_fold["ci_nb"]] == ["+0.0044", "+0.0204"]
       and f"{h1_rep['p_signflip']:.5f}" == "0.00012" and f"{h1_seed['p_naive']:.3f}" == "0.021",
       dict(per_seed=d1.mean(1).tolist(), ci=h1_fold["ci_nb"], sf=h1_rep["p_signflip"], seed_p=h1_seed["p_naive"]), "manuscript_R1.tex L534")

# ---- E. P6 source integrity
G.true("E1 r2_7b gates all PASS", all(g["status"] == "PASS" for g in r27["gates"]), [g["status"] for g in r27["gates"]], "r2_7b_results.json gates")

res["gates"] = G.rows
failed = G.failed()
print(f"STEP 0: {len(G.rows) - len(failed)} / {len(G.rows)} gates PASS")
for g in G.rows:
    print(f"  {g['status']}: {g['name']}: got {g['got'] if not isinstance(g['got'], (dict, list)) else '...'}")
if failed:
    res["status"] = "STOPPED at step 0: gate failure(s); P4-P6 not computed"
    OUT_JSON.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    raise SystemExit("gate failure -- see results_rank.json")

res["step0"] = dict(
    pre_registered_H4=dict(h4_pre, within_encoder=w_pre, panda="three-seed nested means (multiseed_tables cells[*].mean)",
                           tcga="tcga_cells_nested.csv (three-seed means of the nested five-fold ensembles, R2, cancer-only)"),
    interim_H4=dict(h4_int, panda="the same three-seed nested means", tcga="h4_tcga_cells_primary.csv (seed-42 checkpoint sets)"),
    interim_H4_three_seed_uni2h=h4_int_s,
    holm_H1_H4_reproduced=dict(zip(["H1", "H2", "H3", "H4"], [float(v) for v in adj])),
    H1=dict(replicate_level=h1_rep, seed_averaged_folds=h1_fold, seed_level=h1_seed, replicates_positive=int((d1 > 0).sum()),
            per_seed_mean=dict(zip(SEEDS, d1.mean(1).tolist())), seed_averaged_fold_differences=d1.mean(0).tolist()),
    panda_columns_identical=True,
    panda_columns_note="The PANDA vector of the interim (seed-42) form of H4 and that of the pre-registered H4 are bit-identical "
                       "(gates A2-A4): both are the 12 three-seed nested cell means. The two requested columns therefore coincide.")

# =================================================================================================================
# P4 -- rank association at reduced bag sizes (seed-42 checkpoint sets)
# =================================================================================================================
panda_rank_all = ranks_desc(x_ms)
panda_rank_enc = {e: ranks_desc(x_ms[i * 6:(i + 1) * 6]) for i, e in enumerate(ENC)}
P4 = dict(
    definition="Kendall tau-b (scipy default as in multiseed_analysis.py; exact two-sided p, no ties) between the 12 three-seed "
               "nested PANDA cell means (the PANDA quantity of both the interim and the pre-registered H4) and the 12 cancer-only "
               "TCGA-PRAD QWKs (426 DX slides, rule R2 = round(E[ISUP]) at T = 1, five-fold softmax-average ensemble), mean over "
               "five subsampling draws per bag size; whole bags = the stored 'full' value (one evaluation).",
    provenance={
        "UNI|*": "r1_01_results.json bag_subsampling[aggregator, bag_size].cancer_qwk_R2_mean; R1_01 notebook; v20 seed-42 checkpoints "
                 "of the original protocol (epoch selected on the evaluation fold); UNI v1 features of our pipeline; fp32, attention T 0.7",
        "UNI2-h|DualBranch,SpatialMult,SpatialAdd,RetNet,SpatialMultRetNet": "r1_05_results.json bag_subsampling.summary"
                 "['v20_submitted|42|<agg>|reproduced_clam_pipeline|<size>'].cancer_qwk_R2_mean; v20 seed-42 checkpoints of the original "
                 "protocol; UNI2-h features of the reproduced provider pipeline (primary source)",
        "UNI2-h|ABMIL": "r1_05_results.json bag_subsampling.summary['nested|42|ABMIL|reproduced_clam_pipeline|<size>'].cancer_qwk_R2_mean; "
                        "NESTED-protocol seed-42 checkpoints (the v20 seed-42 UNI2-h ABMIL checkpoints were partly lost: 1 of 5 folds); "
                        "reproduced-pipeline features",
        "PANDA": "multiseed_tables_final_2026-11-02.json cells[<enc>|<agg>].mean (three-seed nested means; = r1_05 h4.primary.panda "
                 "= r1_08 h4_confirmatory.x)"},
    panda=dict(zip(CELLS, x_ms.tolist())), panda_rank_overall=dict(zip(CELLS, panda_rank_all)),
    panda_rank_within_encoder={c: panda_rank_enc[c.split("|")[0]][AGG.index(c.split("|")[1])] for c in CELLS},
    by_size={})
for s in SIZES:
    y = np.array([bag1[(a, s)]["cancer_qwk_R2_mean"] for a in AGG] + [summ2[f"{SET2[a]}|{a}|{FEAT2}|{s}"]["cancer_qwk_R2_mean"] for a in AGG])
    sd = [bag1[(a, s)]["cancer_qwk_R2_std"] for a in AGG] + [summ2[f"{SET2[a]}|{a}|{FEAT2}|{s}"]["cancer_qwk_R2_std"] for a in AGG]
    kt = kendall(x_ms, y)
    kw = {e: kendall(x_ms[i * 6:(i + 1) * 6], y[i * 6:(i + 1) * 6]) for i, e in enumerate(ENC)}
    r_all = ranks_desc(y)
    r_enc = {e: ranks_desc(y[i * 6:(i + 1) * 6]) for i, e in enumerate(ENC)}
    per_enc = {}
    for i, e in enumerate(ENC):
        v = y[i * 6:(i + 1) * 6]
        order = [AGG[j] for j in np.argsort(-v, kind="stable")]
        per_enc[e] = dict(order_best_to_worst=order, best=order[0], worst=order[-1],
                          ABMIL_rank_of_6=r_enc[e][ia], RetNet_rank_of_6=r_enc[e][ir],
                          ABMIL_best=bool(order[0] == "ABMIL"), RetNet_worst=bool(order[-1] == "RetNet"),
                          ties_within_encoder=int(len(set(v.tolist())) < 6))
    P4["by_size"][s] = dict(
        values=dict(zip(CELLS, y.tolist())), sd_over_draws=dict(zip(CELLS, [float(v) for v in sd])),
        rank_overall=dict(zip(CELLS, r_all)), rank_within_encoder={c: r_enc[c.split("|")[0]][AGG.index(c.split("|")[1])] for c in CELLS},
        kendall_vs_three_seed_nested_panda=kt, kendall_within_encoder=kw, per_encoder=per_enc,
        ABMIL_rank_of_12={e: r_all[i * 6 + ia] for i, e in enumerate(ENC)}, RetNet_rank_of_12={e: r_all[i * 6 + ir] for i, e in enumerate(ENC)},
        abstract_sentence_holds=bool(all(per_enc[e]["ABMIL_best"] and per_enc[e]["RetNet_worst"] for e in ENC)),
        range_of_12=[float(y.min()), float(y.max())], spread_of_12=float(y.max() - y.min()),
        max_sd_over_draws=float(max(sd)), any_tie_among_12=bool(len(set(y.tolist())) < 12))
P4["whole_bag_equals_interim_H4"] = dict(tau=P4["by_size"]["full"]["kendall_vs_three_seed_nested_panda"]["tau_b"], interim_tau=h4_int["tau_b"],
                                         identical=bool(abs(P4["by_size"]["full"]["kendall_vs_three_seed_nested_panda"]["tau_b"] - h4_int["tau_b"]) < 1e-12))
P4["second_column_note"] = res["step0"]["panda_columns_note"]
P4["not_computed"] = ("UNI v1 nested checkpoints have no bag-subsampling outputs (r1_08_results.json has no such key), so no three-seed "
                      "12-cell version is possible. UNI2-h nested seeds 42-44 do have bag-subsampling outputs in r1_05_results.json "
                      "(keys 'nested|43|*', 'nested|44|*'); they are not used here because P4 is defined on the seed-42 checkpoint sets.")
res["P4"] = P4

# =================================================================================================================
# P5 -- three-seed cross-encoder contrasts with the H1 functions
# =================================================================================================================
three_seed_mean = {e: {a: float(Q[:, ei, ai, :].mean()) for ai, a in enumerate(AGG)} for ei, e in enumerate(ENC)}
best = {e: max(AGG, key=lambda a: three_seed_mean[e][a]) for e in ENC}
runner = {e: sorted(AGG, key=lambda a: -three_seed_mean[e][a])[1] for e in ENC}


def contrast(e1, a1_, e2, a2_):
    d = Q[:, ENC.index(e1), AGG.index(a1_), :] - Q[:, ENC.index(e2), AGG.index(a2_), :]     # [seed, fold], seed-matched, fold-aligned
    rep, fold, seed = msa.paired(d.ravel()), msa.paired(d.mean(0)), msa.paired(d.mean(1))
    sa = d.mean(0)
    return dict(
        definition=f"{a1_} ({e1}) minus {a2_} ({e2}); per seed s and fold k: QWK[s, {e1}, {a1_}, k] - QWK[s, {e2}, {a2_}, k]",
        mean=float(d.mean()), replicates_positive=int((d > 0).sum()), n_replicates=int(d.size),
        per_seed_mean=dict(zip(SEEDS, d.mean(1).tolist())), per_seed_folds_positive=dict(zip(SEEDS, [int(v) for v in (d > 0).sum(1)])),
        seed_averaged_fold_differences=sa.tolist(), seed_averaged_folds_positive=int((sa > 0).sum()),
        d_z_seed_averaged=float(sa.mean() / sa.std(ddof=1)),
        replicate_level=rep, seed_averaged_folds=fold, seed_level=seed,
        replicate_matrix=d.tolist())


P5 = dict(
    method="multiseed_analysis.py paired() (imported from the R1 file, sha256 recorded): Nadeau-Bengio corrected t on the five "
           "seed-averaged fold differences (variance factor 1/5 + 1/4), exact sign-flip over the 15 seed-fold replicates and over "
           "the five seed-averaged differences, paired t on the three seed means. Unadjusted (post hoc, no pre-specified family).",
    fold_alignment="a1_fold_qwk.json stores nested[seed][encoder][aggregator][fold] by the fold index of the file name "
                   "({agg}_bestHP_fold{k}_predictions.json) with an assert on the stored 'fold' field (a1_recompute_fold_qwk.py L97-L124); "
                   "it agrees with the independently written, fold-indexed multiseed_tables seedcells (gate D1).",
    partition_check=dict(a1_record=a1["checks"]["slide_set_label_identity"], local_v20_identical_across_encoders=not part["mismatch"],
                         fold_n=a1["fold_n_test"],
                         note="The nested prediction files (with slide ids) are on Google Drive only; the identity of the nested "
                              "partition across encoders rests on the asserts of a1_recompute_fold_qwk.py (L76-L86, L108) and "
                              "multiseed_tables.py (L120-L125), whose recorded outcomes are PASS. The local v20 seed-42 files confirm "
                              "the same five slide sets and labels for both encoders, with fold sizes and label counts equal to those "
                              "a1 recorded from the nested runs."),
    seed_pairing=("Across encoders, seed s of one configuration is paired with seed s of the other (as H1 pairs within an encoder). "
                  "The inner-split descriptors (size, random_state, strata) are identical across encoders within each seed: "
                  f"{inner_same}. The seed-averaged fold test does not depend on this pairing; the replicate-level and seed-level "
                  "statistics do."),
    three_seed_means=three_seed_mean, best_by_three_seed_mean=best, runner_up=runner,
    best_margin_over_runner_up={e: three_seed_mean[e][best[e]] - three_seed_mean[e][runner[e]] for e in ENC},
    contrasts={
        "i_RetNet_UNI_minus_ABMIL_UNI2h": contrast("UNI", "RetNet", "UNI2-h", "ABMIL"),
        "ii_best_UNI_minus_best_UNI2h_DESCRIPTIVE": dict(contrast("UNI", best["UNI"], "UNI2-h", best["UNI2-h"]),
                                                         label="descriptive: both arms selected as the highest three-seed mean on the same data"),
        "iii_ABMIL_UNI_minus_ABMIL_UNI2h": contrast("UNI", "ABMIL", "UNI2-h", "ABMIL")},
    H1_reference=res["step0"]["H1"])
res["P5"] = P5

# =================================================================================================================
# P6 -- values copied from r2_7b_results.json (no computation)
# =================================================================================================================
def get(path):
    o = r27
    for k in path:
        o = o[k]
    return o


def cp(path):
    return dict(value=get(path), key_path="r2_7b_results.json:" + "".join(f"[{json.dumps(k)}]" for k in path))


P6 = dict(
    a_benign_isup0_share=dict(
        note="share of the 118 benign (frozen Tissue) slides decoded as ISUP 0 under E[ISUP] rounding; in-sample temperatures "
             "fitted on the full TCGA-PRAD cohort (test-cohort-adapted); each benign patient has one benign slide, so slide "
             "and patient level use the same 118 units but different temperatures",
        slide_T1=cp(["at", "full_slide", "T=1", "benign_to_0"]),
        slide_T_qwk=cp(["at", "full_slide", "T_qwk", "benign_to_0"]), slide_T_qwk_value=cp(["optima", "full_slide", "T_qwk"]),
        slide_T_qwk_value_in_at_block=cp(["at", "full_slide", "T_qwk", "T"]),
        patient_T1=cp(["at", "full_patient", "T=1", "benign_to_0"]),
        patient_T_qwk=cp(["at", "full_patient", "T_qwk", "benign_to_0"]), patient_T_qwk_value=cp(["optima", "full_patient", "T_qwk"]),
        patient_T_qwk_value_in_at_block=cp(["at", "full_patient", "T_qwk", "T"]),
        oof_slide_pooled=cp(["oof", "full_slide", "qwk", "pooled", "benign_to_0"]), oof_slide_T_folds=cp(["oof", "full_slide", "qwk", "T_folds"]),
        oof_slide_T_mean=cp(["oof", "full_slide", "qwk", "T_mean"]),
        oof_patient_pooled=cp(["oof", "full_patient", "qwk", "pooled", "benign_to_0"]), oof_patient_T_folds=cp(["oof", "full_patient", "qwk", "T_folds"]),
        oof_patient_T_mean=cp(["oof", "full_patient", "qwk", "T_mean"]),
        slide_T_nll=cp(["at", "full_slide", "T_nll", "benign_to_0"]), slide_T_486=cp(["at", "full_slide", "T=4.86 (submitted R5)", "benign_to_0"])),
    b_cancer_only_ece=dict(
        note="ECE: top-1 confidence, 10 equal-width bins, count-weighted; in-sample temperatures on the cancer-only TCGA-PRAD set",
        slide_T1=cp(["at", "cancer_slide", "T=1", "ece"]),
        slide_T_nll=cp(["at", "cancer_slide", "T_nll", "ece"]), slide_T_nll_value=cp(["at", "cancer_slide", "T_nll", "T"]),
        slide_T_qwk=cp(["at", "cancer_slide", "T_qwk", "ece"]), slide_T_qwk_value=cp(["at", "cancer_slide", "T_qwk", "T"]),
        slide_T_486=cp(["at", "cancer_slide", "T=4.86 (submitted R5)", "ece"]),
        patient_T1=cp(["at", "cancer_patient", "T=1", "ece"]),
        patient_T_nll=cp(["at", "cancer_patient", "T_nll", "ece"]), patient_T_nll_value=cp(["at", "cancer_patient", "T_nll", "T"]),
        patient_T_qwk=cp(["at", "cancer_patient", "T_qwk", "ece"]), patient_T_qwk_value=cp(["at", "cancer_patient", "T_qwk", "T"]),
        slide_T1_all_binnings=cp(["ece_sensitivity", "cancer_slide/T=1"]),
        slide_T1_binning_min_max=[min(v for k, v in get(["ece_sensitivity", "cancer_slide/T=1"]).items() if k != "T"),
                                  max(v for k, v in get(["ece_sensitivity", "cancer_slide/T=1"]).items() if k != "T")]),
    c_two_temperatures=dict(
        T_171=dict(copied=cp(["optima", "full_slide", "T_qwk"]),
                   what="in-sample QWK-optimal temperature for E[ISUP] decoding, slide level, full cohort (544 slides), first maximum "
                        "on the 300-point grid np.linspace(0.5, 15, 300) (plateau of one grid point); quoted in R1 at L85, L1002, L1023, L1195"),
        T_161=dict(copied=dict(value=1.61, key_path="supplementary_revised.md L283, L291 (fold-wise T* = 1.38, 1.67, 1.53, 1.67, 1.82; mean 1.61), "
                                                    "L531; manuscript_R1.tex L996 ('fold temperatures 1.38 to 1.82, mean 1.61') and L1194"),
                   what="rule R6: mean of the five fold-wise QWK-optimal temperatures, each fitted on four of five patient folds of the "
                        "full cohort (498 patient-level units; StratifiedKFold(5, shuffle, random_state=42)), on the 100-point grid "
                        "np.linspace(0.5, 15, 100) of the submitted pipeline (b1_common.GRID100; r2_7b script L227). Not stored in "
                        "r2_7b_results.json; only its out-of-fold QWK is, as gate 'R6 out-of-fold full-cohort patient QWK'.",
                   gate_copied=next(g for g in r27["gates"] if g["name"].startswith("R6 out-of-fold"))),
        same_units_on_300_grid=dict(in_sample_patient=cp(["optima", "full_patient", "T_qwk"]), oof_patient_T_folds=cp(["oof", "full_patient", "qwk", "T_folds"]),
                                    oof_patient_T_mean=cp(["oof", "full_patient", "qwk", "T_mean"]),
                                    oof_slide_T_folds=cp(["oof", "full_slide", "qwk", "T_folds"]), oof_slide_T_mean=cp(["oof", "full_slide", "qwk", "T_mean"]))))
res["P6"] = P6

# P6 cross-check against the printed r2_7b report (4 dp tables, L28-L42)
rep_md = (AN / "r2_7b_report.md").read_text(encoding="utf-8").splitlines()


def report_row(set_name, label_prefix):
    for i, L in enumerate(rep_md):
        if L.startswith(f"| {set_name} | {label_prefix}"):
            return [c.strip() for c in L.strip().strip("|").split("|")], i + 1
    return None, None


chk = []
for set_name, lab, field_idx, val in [("cancer_slide", "T=1", 3, get(["at", "cancer_slide", "T=1", "ece"])),
                                      ("cancer_slide", "T_nll", 3, get(["at", "cancer_slide", "T_nll", "ece"])),
                                      ("cancer_slide", "T_qwk", 3, get(["at", "cancer_slide", "T_qwk", "ece"])),
                                      ("full_slide", "T=1", 7, get(["at", "full_slide", "T=1", "benign_to_0"])),
                                      ("full_slide", "T_qwk", 7, get(["at", "full_slide", "T_qwk", "benign_to_0"])),
                                      ("full_patient", "T=1", 7, get(["at", "full_patient", "T=1", "benign_to_0"])),
                                      ("full_patient", "T_qwk", 7, get(["at", "full_patient", "T_qwk", "benign_to_0"]))]:
    row, ln = report_row(set_name, lab)
    dp = 4 if field_idx == 3 else 3
    chk.append(dict(set=set_name, label=lab, printed=row[field_idx] if row else None, json=val, line=ln,
                    match=bool(row and row[field_idx] == f"{val:.{dp}f}")))
res["P6_report_crosscheck"] = chk
assert all(c["match"] for c in chk), chk

res["status"] = "complete"
OUT_JSON.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print(f"saved {OUT_JSON}")
