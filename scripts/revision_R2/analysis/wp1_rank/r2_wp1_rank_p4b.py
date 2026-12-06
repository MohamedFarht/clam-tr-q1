"""r2_wp1_rank_p4b.py -- NCA R2 (NCAA-D-26-03151R1), WP1 item P4b. Post hoc; pre-specified in
revision_R2/01_decision_and_plan.md, section 11, bullet "P4b" (2026-12-05 17:58, before computation).

For the nested UNI2-h checkpoint sets of seeds 42, 43 and 44 (r1_05_results.json, key bag_subsampling; reproduced-pipeline
features, the primary UNI2-h source of R1 and of P4) and each bag size (128, 256, 512, 1,024, 2,048, 4,096 patches; full
bags): the six cancer-only QWKs (rule R2, five-fold ensemble, mean over the five draws), the ranks of ABMIL and RetNet among
the six, the spread of the six values, and the within-encoder Kendall tau-b (exact two-sided p, n = 6) against (i) that
seed's own nested PANDA means and (ii) the three-seed nested PANDA means. Per bag size also the mean over the seeds of each
configuration and its rank, and whether the pattern of the seed-42 checkpoint sets (P4) repeats in each seed.
Gates first; any failure stops the script before any P4b number is written. Read-only on the project.
Outputs (next to this script): results_rank_p4b.json, report_rank_p4b.md.   Run: python -P r2_wp1_rank_p4b.py
"""
import csv
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np                      # noqa: E402
from scipy import stats                 # noqa: E402

ROOT = Path(r"<PROJECT_ROOT>")
NCA = ROOT / "papers" / "NCA 2026"
AN = NCA / "revision_R1" / "analysis"
R2MS = NCA / "revision_R2" / "manuscript"
TAB13 = R2MS / "tables" / "tab_external_uni2h_nested.tex"
TAB6 = R2MS / "tables" / "tab_multiseed.tex"
SUPP_R2 = R2MS / "supplementary_revised.md"
SUPP_R1 = NCA / "revision_R1" / "manuscript" / "supplementary_revised.md"
MS_R1 = NCA / "revision_R1" / "upload_EM" / "manuscript_R1.tex"
PLAN = NCA / "revision_R2" / "01_decision_and_plan.md"
HERE = Path(__file__).resolve().parent
P4_JSON = HERE / "results_rank.json"
OUT_JSON = HERE / "results_rank_p4b.json"
OUT_MD = HERE / "report_rank_p4b.md"

AGG = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
SEEDS = ["42", "43", "44"]
SIZES = ["128", "256", "512", "1024", "2048", "4096", "full"]
SL = {"128": "128", "256": "256", "512": "512", "1024": "1,024", "2048": "2,048", "4096": "4,096", "full": "full bags"}
SRC = "reproduced_clam_pipeline"
SRC_ALL = ["reproduced_clam_pipeline", "provider_trident_archive"]
IA, IR = AGG.index("ABMIL"), AGG.index("RetNet")
MINUS = "\u2212"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------- gates
class Gates:
    def __init__(self):
        self.rows = []

    def num(self, name, got, want, tol, source):
        ok = (got is not None) and (want is not None) and abs(float(got) - float(want)) <= tol
        self.rows.append(dict(name=name, got=got, want=want, tol=tol, source=source, status="PASS" if ok else "FAIL"))

    def true(self, name, cond, detail, source):
        self.rows.append(dict(name=name, got=detail, want=True, tol=None, source=source, status="PASS" if cond else "FAIL"))

    def failed(self):
        return [r for r in self.rows if r["status"] != "PASS"]


G = Gates()


# ------------------------------------------------------------------------------------------------- Kendall
def kendall_S(x, y):
    S = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        sx, sy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
        tx += int(sx == 0)
        ty += int(sy == 0)
        S += int(sx * sy)
    return S, tx, ty


def own_exact_two_sided_p(n, S):
    npairs = n * (n - 1) // 2
    dist = [1]
    for m in range(2, n + 1):
        new = [0] * (len(dist) + m - 1)
        for k, c in enumerate(dist):
            for j in range(m):
                new[k + j] += c
        dist = new
    return sum(c for k, c in enumerate(dist) if abs(npairs - 2 * k) >= abs(S)) / math.factorial(n)


def kendall(x, y):
    """scipy default call (tau-b, method 'auto', as in multiseed_analysis.py); exact two-sided p when untied."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    S, tx, ty = kendall_S(x, y)
    n = len(x)
    r = stats.kendalltau(x, y)
    out = dict(n=n, S=S, n_pairs=n * (n - 1) // 2, tied_pairs_x=tx, tied_pairs_y=ty, tau_b=float(r.statistic), p_two_sided=float(r.pvalue))
    if tx == 0 and ty == 0:
        re_ = stats.kendalltau(x, y, method="exact")
        po = own_exact_two_sided_p(n, S)
        assert abs(re_.pvalue - r.pvalue) < 1e-15 and abs(po - re_.pvalue) < 1e-12 and abs(r.statistic - S / out["n_pairs"]) < 1e-12
        out.update(method="exact (no ties)", p_exact_own_enumeration=po)
    else:
        out.update(method="scipy default with ties (asymptotic, tie-corrected tau-b)")
    return out


def ranks_desc(v):
    v = np.asarray(v, float)
    return [int(1 + np.sum(v > x)) for x in v]


# ------------------------------------------------------------------------------------------------- inputs
inputs = [AN / "r1_05_results.json", AN / "r1_08_results.json", AN / "multiseed_tables_final_2026-11-02.json",
          AN / "stat_audit" / "a1_fold_qwk.json", AN / "tcga_cells_nested.csv", TAB13, TAB6, SUPP_R2, SUPP_R1, MS_R1, PLAN, P4_JSON]
res = dict(script="r2_wp1_rank_p4b.py", scope="post hoc (second review); CPU only; read-only on the project",
           pre_specification="revision_R2/01_decision_and_plan.md, section 11, bullet 'P4b' (2026-12-05 17:58)",
           inputs_sha256={str(p): sha256(p) for p in inputs})
r105 = jload(AN / "r1_05_results.json")
r108 = jload(AN / "r1_08_results.json")
ms = jload(AN / "multiseed_tables_final_2026-11-02.json")
a1 = jload(AN / "stat_audit" / "a1_fold_qwk.json")
p4 = jload(P4_JSON)
summ, draws = r105["bag_subsampling"]["summary"], r105["bag_subsampling"]["per_draw"]
plan_txt = PLAN.read_text(encoding="utf-8")
assert "**P4b, specified 2026-12-05 17:58 before computing**" in plan_txt

# ---- A. what exists, and internal consistency of the stored bag values
inventory = {}
for k in summ:
    proto, seed, agg, src, size = k.split("|")
    inventory.setdefault(f"{proto}|{seed}|{src}", {}).setdefault(agg, []).append(size)
inv_out = {k: {a: sorted(v, key=SIZES.index) for a, v in sorted(d.items())} for k, d in sorted(inventory.items())}
res["inventory_bag_subsampling"] = inv_out
complete = all(sorted(inventory.get(f"nested|{s}|{src}", {}).keys()) == sorted(AGG)
               and all(sorted(inventory[f"nested|{s}|{src}"][a], key=SIZES.index) == SIZES for a in AGG)
               for s in SEEDS for src in SRC_ALL)
G.true("A1 nested seeds 42, 43, 44: all six aggregators x 7 sizes present for both feature sources", complete,
       {k: sorted(v) for k, v in inv_out.items()}, "r1_05_results.json bag_subsampling.summary")
draws_ok = all(sorted(d["draw"] for d in draws[f"nested|{s}|{a}|{src}|{z}"]) == list(range(5))
               for s in SEEDS for a in AGG for src in SRC_ALL for z in SIZES)
G.true("A2 every nested entry has per-draw records for draws 0-4", draws_ok, draws_ok, "r1_05_results.json bag_subsampling.per_draw")
dev = max(abs(float(np.mean([d["cancer_qwk_R2"] for d in draws[f"nested|{s}|{a}|{SRC}|{z}"]])) - summ[f"nested|{s}|{a}|{SRC}|{z}"]["cancer_qwk_R2_mean"])
          for s in SEEDS for a in AGG for z in SIZES)
G.num("A3 summary cancer_qwk_R2_mean == mean of the five per-draw values (primary source), max |diff|", dev, 0.0, 1e-12, "r1_05 bag_subsampling")
full_spread = max(np.ptp([d["cancer_qwk_R2"] for d in draws[f"nested|{s}|{a}|{SRC}|full"]]) for s in SEEDS for a in AGG)
G.num("A4 full bags are deterministic: max range of the five full-bag draw values (primary source)", float(full_spread), 0.0, 0.0, "r1_05 bag_subsampling.per_draw")
nused = max(abs(summ[f"nested|{s}|{a}|{SRC}|{z}"]["cancer_median_n_used_mean"] - int(z)) for s in SEEDS for a in AGG for z in SIZES[:-1])
G.num("A5 median number of patches used per cancer slide == nominal bag size (128 ... 4,096), max |diff|", nused, 0.0, 0.0, "r1_05 bag_subsampling")
full_cfg = max(abs(summ[f"nested|{s}|{a}|{SRC}|full"]["cancer_qwk_R2_mean"] - r105["configs"][f"nested|{s}|{a}|{SRC}"]["R2"]["cancer_only"]["qwk"])
               for s in SEEDS for a in AGG)
G.num("A6 full-bag bag value == ensemble value configs[nested|s|agg|reproduced].R2.cancer_only.qwk, max |diff|", full_cfg, 0.0, 1e-12, "r1_05 configs")

# ---- B. published values
Y = {s: {z: np.array([summ[f"nested|{s}|{a}|{SRC}|{z}"]["cancer_qwk_R2_mean"] for a in AGG]) for z in SIZES} for s in SEEDS}
SD = {s: {z: [float(summ[f"nested|{s}|{a}|{SRC}|{z}"]["cancer_qwk_R2_std"]) for a in AGG] for z in SIZES} for s in SEEDS}
prov = {s: np.array([r105["configs"][f"nested|{s}|{a}|provider_trident_archive"]["R2"]["cancer_only"]["qwk"] for a in AGG]) for s in SEEDS}


def tex_rows(lines, start_marker, names):
    i0 = next(i for i, L in enumerate(lines) if start_marker in L)
    i1 = next(i for i in range(i0, len(lines)) if r"\end{tabular}" in lines[i])
    rows = {}
    for i in range(i0, i1):
        parts = [p.strip() for p in lines[i].split("&")]
        if parts and parts[0] in names:
            rows[parts[0]] = (lines[i].strip(), parts, i + 1)
    return rows


t13 = tex_rows(TAB13.read_text(encoding="utf-8").splitlines(), r"\label{tab:external-uni2h-nested}", AGG)
mism13 = []
for ai, a in enumerate(AGG):
    _, parts, ln = t13[a]
    want = [f"{Y[s]['full'][ai]:.4f}" for s in SEEDS]
    v = np.array([Y[s]["full"][ai] for s in SEEDS])
    want.append(f"${v.mean():.4f} \\pm {v.std(ddof=1):.4f}$")
    pv = np.array([prov[s][ai] for s in SEEDS])
    want.append(f"${pv.mean():.4f} \\pm {pv.std(ddof=1):.4f}$ \\\\")
    got = parts[1:6]
    if got != want:
        mism13.append((a, ln, got, want))
G.true("B1 tab_external_uni2h_nested.tex (R2 working copy): per-seed values, mean +/- SD (ddof 1) and provider-archive mean +/- SD reproduce at 4 dp (6 rows)",
       len(t13) == 6 and not mism13, dict(rows=len(t13), mismatches=mism13), str(TAB13))
ms1 = MS_R1.read_text(encoding="utf-8").splitlines()
t13_r1 = tex_rows(ms1, r"\label{tab:external-uni2h-nested}", AGG)
G.true("B2 the six rows of the R1 uploaded table (label tab:external-uni2h-nested) are identical to the R2 table file",
       all(t13_r1[a][0] == t13[a][0] for a in AGG), {a: t13_r1[a][2] for a in AGG}, "revision_R1/upload_EM/manuscript_R1.tex")


def s13a2_abmil_row(lines):
    i = next(k for k, L in enumerate(lines) if L.startswith("**(a2) Bag subsampling, UNI2-h.**"))
    j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("|"))
    while lines[j].startswith("|"):
        cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
        if cells[0] == "ABMIL (nested seed 42)" and cells[1] == "QWK":
            return cells[2:], j + 1
        j += 1
    return None, None


row_r2, ln_r2 = s13a2_abmil_row(SUPP_R2.read_text(encoding="utf-8").splitlines())
row_r1, ln_r1 = s13a2_abmil_row(SUPP_R1.read_text(encoding="utf-8").splitlines())
want_a2 = [f"{summ[f'nested|42|ABMIL|{SRC}|{z}']['cancer_qwk_R2_mean']:.3f}" for z in SIZES]
G.true("B3 Supplement S13(a2), row 'ABMIL (nested seed 42)' (the only nested entry it prints): 7 values at 3 dp, R2 working copy and R1",
       row_r2 == want_a2 and row_r1 == want_a2, dict(r2=[row_r2, ln_r2], r1=[row_r1, ln_r1], want=want_a2), "supplementary_revised.md S13(a2)")
cells_csv = {f"{r['encoder']}|{r['aggregator']}": float(r["qwk"]) for r in csv.DictReader(open(AN / "tcga_cells_nested.csv", encoding="utf-8"))}
ymean_full = np.mean([Y[s]["full"] for s in SEEDS], axis=0)
G.num("B4 full-bag mean over seeds of the six UNI2-h values == tcga_cells_nested.csv UNI2-h cells (H4 input), max |diff|",
      float(np.abs(ymean_full - np.array([cells_csv[f'UNI2-h|{a}'] for a in AGG])).max()), 0.0, 1e-12, "analysis/tcga_cells_nested.csv")
for s in SEEDS:
    G.num(f"B5 seed {s}: full-bag six values == r1_05 h4.uni2h_cells_per_seed[{s}], max |diff|",
          float(np.abs(Y[s]["full"] - np.array([r105["h4"]["uni2h_cells_per_seed"][s][a] for a in AGG])).max()), 0.0, 1e-12, "r1_05 h4")

# ---- C. PANDA means of the six UNI2-h configurations (three-seed and per seed)
Q = np.array([[a1["nested"][s]["UNI2-h"][a] for a in AGG] for s in SEEDS], float)      # [seed, agg, fold], fold-indexed
panda_seed = {s: Q[si].mean(axis=1) for si, s in enumerate(SEEDS)}
panda3 = Q.mean(axis=0).mean(axis=1)
G.num("C1 per-seed PANDA means (a1 recomputation, mean over the 5 folds) == multiseed_tables cells[UNI2-h|*].seed_means, max |diff|",
      float(max(abs(panda_seed[s][ai] - ms["cells"][f"UNI2-h|{a}"]["seed_means"][s]) for s in SEEDS for ai, a in enumerate(AGG))), 0.0, 1e-12, "a1_fold_qwk.json; multiseed_tables")
G.num("C2 three-seed PANDA means == multiseed_tables cells[UNI2-h|*].mean, max |diff|",
      float(max(abs(panda3[ai] - ms["cells"][f"UNI2-h|{a}"]["mean"]) for ai, a in enumerate(AGG))), 0.0, 1e-12, "multiseed_tables")
G.num("C3 three-seed PANDA means == r1_08 h4_confirmatory.x (UNI2-h part), max |diff|",
      float(np.abs(panda3 - np.array(r108["h4_confirmatory"]["x"][6:12])).max()), 0.0, 1e-12, "r1_08 h4_confirmatory.x")
for s in SEEDS:
    G.num(f"C4 seed {s}: own-seed PANDA means == r1_08 h4_sensitivity.per_seed_matched_panda[{s}].x (UNI2-h part), max |diff|",
          float(np.abs(panda_seed[s] - np.array(r108["h4_sensitivity"]["per_seed_matched_panda"][s]["x"][6:12])).max()), 0.0, 1e-12, "r1_08")
t6 = TAB6.read_text(encoding="utf-8").splitlines()
i_u2 = next(i for i, L in enumerate(t6) if r"\emph{UNI2-h}" in L)
mism6 = []
for ai, a in enumerate(AGG):
    ln = next(i for i in range(i_u2, len(t6)) if t6[i].split("&")[0].strip() == a)
    parts = [p.strip() for p in t6[ln].split("&")]
    got = [parts[1], parts[2], parts[3], parts[4].replace("$\\mathbf{", "").replace("}$", "")]
    want = [f"{panda_seed[s][ai]:.4f}" for s in SEEDS] + [f"{panda3[ai]:.4f}"]
    if got != want:
        mism6.append((a, ln + 1, got, want))
G.true("C5 tab_multiseed.tex (R2 working copy), UNI2-h rows: per-seed and three-seed PANDA means reproduce at 4 dp",
       not mism6, mism6, str(TAB6))

# ---- D. published within-UNI2-h tau (full bags, three-seed cells) and the seed-42 reference pattern of P4
k_pub = kendall(panda3, ymean_full)
G.num("D1 within-UNI2-h tau_b, full-bag three-seed cells vs three-seed PANDA == r1_08 within_encoder_nested[UNI2-h]",
      k_pub["tau_b"], r108["h4_sensitivity"]["within_encoder_nested"]["UNI2-h"]["tau_b"], 1e-12, "r1_08")
G.num("D2 its exact two-sided p == r1_08 within_encoder_nested[UNI2-h].p_two_sided",
      k_pub["p_two_sided"], r108["h4_sensitivity"]["within_encoder_nested"]["UNI2-h"]["p_two_sided"], 1e-12, "r1_08")
G.true("D3 R1 L808 prints it as -0.60 on UNI2-h (p = 0.14)",
       r"and $-0.60$ on UNI2-h ($p = 0.14$)" in ms1[807] and f"{k_pub['tau_b']:.2f}" == "-0.60" and f"{k_pub['p_two_sided']:.2f}" == "0.14",
       [k_pub["tau_b"], k_pub["p_two_sided"]], "manuscript_R1.tex L808")
SET42 = {a: ("nested|42" if a == "ABMIL" else "v20_submitted|42") for a in AGG}
ref = {}
dev_ref, rank_mismatch = 0.0, []
for z in SIZES:
    y = np.array([summ[f"{SET42[a]}|{a}|{SRC}|{z}"]["cancer_qwk_R2_mean"] for a in AGG])
    dev_ref = max(dev_ref, float(np.abs(y - np.array([p4["P4"]["by_size"][z]["values"][f"UNI2-h|{a}"] for a in AGG])).max()))
    r = ranks_desc(y)
    pe = p4["P4"]["by_size"][z]["per_encoder"]["UNI2-h"]
    if (r[IA], r[IR]) != (pe["ABMIL_rank_of_6"], pe["RetNet_rank_of_6"]):
        rank_mismatch.append(z)
    ref[z] = dict(values=dict(zip(AGG, y.tolist())), ranks=dict(zip(AGG, r)), ABMIL_rank=r[IA], RetNet_rank=r[IR])
G.num("D4 seed-42 checkpoint sets (P4, UNI2-h): recomputed values == results_rank.json P4 values, max |diff|", dev_ref, 0.0, 1e-15, "results_rank.json")
G.true("D5 seed-42 checkpoint sets: recomputed ABMIL and RetNet ranks == P4", not rank_mismatch, rank_mismatch, "results_rank.json")

res["gates"] = G.rows
failed = G.failed()
print(f"GATES: {len(G.rows) - len(failed)} / {len(G.rows)} PASS")
for g in G.rows:
    print(f"  {g['status']}: {g['name']}")
if failed:
    res["status"] = "STOPPED: gate failure(s); P4b not computed"
    OUT_JSON.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    raise SystemExit("gate failure -- see results_rank_p4b.json")

# =================================================================================================================
# P4b
# =================================================================================================================
def summarise(y):
    r = ranks_desc(y)
    order = [AGG[j] for j in np.argsort(-np.asarray(y), kind="stable")]
    return dict(values=dict(zip(AGG, [float(v) for v in y])), ranks=dict(zip(AGG, r)), ABMIL_rank=r[IA], RetNet_rank=r[IR],
                order_best_to_worst=order, best=order[0], worst=order[-1], ABMIL_best=r[IA] == 1, RetNet_worst=r[IR] == 6,
                ABMIL_last=r[IA] == 6, spread=float(np.max(y) - np.min(y)), any_tie=len(set(np.asarray(y).tolist())) < 6)


per_seed = {}
for s in SEEDS:
    per_seed[s] = {}
    for z in SIZES:
        d = summarise(Y[s][z])
        d["sd_over_draws"] = dict(zip(AGG, SD[s][z]))
        d["tau_vs_own_seed_panda"] = kendall(panda_seed[s], Y[s][z])
        d["tau_vs_three_seed_panda"] = kendall(panda3, Y[s][z])
        per_seed[s][z] = d
seed_mean = {z: summarise(np.mean([Y[s][z] for s in SEEDS], axis=0)) for z in SIZES}


def pattern(get):
    both = [z for z in SIZES if get(z)["ABMIL_rank"] == 1 and get(z)["RetNet_rank"] == 6]
    return dict(sizes_ABMIL_best_and_RetNet_worst=both,
                sizes_ABMIL_best=[z for z in SIZES if get(z)["ABMIL_rank"] == 1],
                sizes_RetNet_worst=[z for z in SIZES if get(z)["RetNet_rank"] == 6],
                ABMIL_rank_at_512=get("512")["ABMIL_rank"], RetNet_rank_at_512=get("512")["RetNet_rank"],
                repeats_A_full_bags_only=both == ["full"], repeats_B_ABMIL_last_at_512=get("512")["ABMIL_rank"] == 6)


patterns = {"seed42_checkpoint_sets_P4_reference": pattern(lambda z: ref[z])}
for s in SEEDS:
    patterns[f"nested_seed_{s}"] = pattern(lambda z, s=s: per_seed[s][z])
patterns["mean_over_nested_seeds"] = pattern(lambda z: seed_mean[z])
assert patterns["seed42_checkpoint_sets_P4_reference"]["repeats_A_full_bags_only"] and patterns["seed42_checkpoint_sets_P4_reference"]["repeats_B_ABMIL_last_at_512"]

res["definitions"] = dict(
    tcga="cancer-only QWK (426 Diagnostic Slides), rule R2 = round(E[ISUP]) at T = 1, five-fold softmax-average ensemble of the nested "
         "seed-s checkpoints, reproduced-pipeline UNI2-h features; mean over the five subsampling draws (full bags: one evaluation); "
         "key r1_05_results.json bag_subsampling.summary['nested|<seed>|<agg>|reproduced_clam_pipeline|<size>'].cancer_qwk_R2_mean",
    panda_own_seed="mean of the five nested outer-fold QWKs of that seed (multiseed_tables cells[UNI2-h|agg].seed_means; = main-text Table 6 per-seed columns)",
    panda_three_seed="mean over seeds 42-44 (multiseed_tables cells[UNI2-h|agg].mean; = Table 6 Mean; the UNI2-h part of the PANDA side of H4)",
    ranks="1 = highest cancer-only QWK among the six UNI2-h configurations; ties would share the lowest rank (none occurred)",
    spread="highest minus lowest of the six values, from unrounded values",
    kendall="scipy.stats.kendalltau default (tau-b), exact two-sided p (no ties), checked against an own enumeration of the null; n = 6",
    not_used="provider-archive entries (nested|<seed>|<agg>|provider_trident_archive|<size>) exist for the same seeds and sizes; the "
             "pre-specification names no feature source, and P4b uses the primary source of R1 and of P4")
res["per_seed"] = per_seed
res["mean_over_seeds"] = seed_mean
res["seed42_checkpoint_sets_reference"] = ref
res["patterns"] = patterns
res["panda"] = dict(own_seed={s: dict(zip(AGG, panda_seed[s].tolist())) for s in SEEDS}, three_seed=dict(zip(AGG, panda3.tolist())),
                    own_seed_rank={s: dict(zip(AGG, ranks_desc(panda_seed[s]))) for s in SEEDS}, three_seed_rank=dict(zip(AGG, ranks_desc(panda3))))
res["max_sd_over_draws"] = max(max(per_seed[s][z]["sd_over_draws"].values()) for s in SEEDS for z in SIZES)
res["any_tie"] = any(per_seed[s][z]["any_tie"] for s in SEEDS for z in SIZES) or any(seed_mean[z]["any_tie"] for z in SIZES)
res["status"] = "complete"
OUT_JSON.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print(f"saved {OUT_JSON}")

# =================================================================================================================
# report (every number formatted once from the raw values above)
# =================================================================================================================
def m(x, d):
    """signed number with the typographic minus of the supplement; zero printed without a sign"""
    s = f"{x:+.{d}f}"
    if float(s) == 0:
        return f"{0:.{d}f}"
    return s.replace("-", MINUS)


def tau_cell(k):
    return f"{m(k['tau_b'], 2)} ({k['p_two_sided']:.3f})"


L = []
w = L.append
gp = len(G.rows) - len(failed)
w("# P4b: bag-size rank results for the nested UNI2-h checkpoint sets (seeds 42, 43, 44)")
w("")
w("Written 2026-12-05. Post hoc analysis pre-specified in `revision_R2/01_decision_and_plan.md`, section 11, bullet \"P4b\" (17:58, before "
  "computation). Script `r2_wp1_rank_p4b.py`; results `results_rank_p4b.json` (every number below is formatted once from its raw values). "
  "CPU only; no project file was changed. Input hashes: `results_rank_p4b.json`, key `inputs_sha256`.")
w("")
w(f"## Gates: {gp} of {len(G.rows)} PASS")
w("")
w("| Gate | Result |")
w("|---|---|")
for g in G.rows:
    w(f"| {g['name'].replace('|', chr(92) + '|')} | {g['status']} |")      # escape pipes inside pipe-table cells
w("")
w("The full-bag values of main-text Table 13 (`tab_external_uni2h_nested.tex`; per seed, mean and SD over seeds, provider-archive column) and "
  "the one nested entry that Supplement S13(a2) prints (ABMIL, nested seed 42, all seven sizes) are reproduced exactly at the printed precision.")
w("")
w("## What exists in `r1_05_results.json`, key `bag_subsampling`")
w("")
w("| Model set | Feature source | Aggregators | Sizes | Draws per entry |")
w("|---|---|---|---|---|")
for k, d in inv_out.items():
    proto, seed, src = k.split("|")
    w(f"| {proto} seed {seed} | {src} | {', '.join(d.keys())} | " + ", ".join(SL[z] for z in SIZES if all(z in v for v in d.values())) + " | 5 |")
w("")
w("P4b uses the nested sets with reproduced-pipeline features (the primary UNI2-h source of R1 and of P4). The provider-archive entries exist for "
  "the same seeds, aggregators and sizes and are not analysed here (the pre-specification names no feature source). No UNI v1 nested "
  "bag-subsampling output exists, so no twelve-configuration tau can be computed for these seeds.")
w("")
w("## Supplement-ready block (style of S19; tables are pandoc pipe tables)")
w("")
w("The text and tables between the two rules are written to be pasted after Table S19c as S19 (c); table labels S19d to S19f assume that position.")
w("")
w("---")
w("")
# --- paste block
mx = res["max_sd_over_draws"]
pmin6 = own_exact_two_sided_p(6, 15)
assert not res["any_tie"]
w("**(c) Rank results by bag size for the nested UNI2-h checkpoint sets.** Bag-subsampling results also exist for the six UNI2-h configurations "
  "trained with the nested protocol, for each of the seeds 42, 43 and 44 (the subsampling rule of S13 (a), five random draws per slide and size; "
  "reproduced-pipeline features). For each seed and bag size, Table S19d gives the within-encoder Kendall $\\tau_b$ between the six cancer-only "
  "TCGA-PRAD QWKs and (i) the PANDA means of the same seed and (ii) the three-seed PANDA means (main-text Table 6), the ranks of ABMIL and RetNet among "
  "the six, and the spread of the six values. Table S19e lists the values, and Table S19f their mean over the three seeds. With $n = 6$ the smallest "
  f"attainable two-sided $p$ is {pmin6:.3f}; no ties occurred, so every $p$ is exact. The SD over the five draws is at most {mx:.3f} QWK. These analyses "
  "are post hoc and descriptive, and no UNI v1 counterpart exists, so no twelve-configuration $\\tau_b$ can be computed for these seeds.")
w("")
# results paragraph: every number and every quantified statement is derived from the data and asserted
own128 = [per_seed[s]["128"]["tau_vs_own_seed_panda"]["tau_b"] for s in SEEDS]
ownfull = [per_seed[s]["full"]["tau_vs_own_seed_panda"]["tau_b"] for s in SEEDS]
thr128 = [per_seed[s]["128"]["tau_vs_three_seed_panda"]["tau_b"] for s in SEEDS]
thrfull = [per_seed[s]["full"]["tau_vs_three_seed_panda"]["tau_b"] for s in SEEDS]
assert all(t > 0 for t in own128 + thr128) and all(t < 0 for t in ownfull + thrfull)
sig = [(s, z, which, per_seed[s][z][key]["tau_b"], per_seed[s][z][key]["p_two_sided"])
       for s in SEEDS for z in SIZES for which, key in [("its own PANDA means", "tau_vs_own_seed_panda"), ("the three-seed PANDA means", "tau_vs_three_seed_panda")]
       if per_seed[s][z][key]["p_two_sided"] < 0.05]
n_tau = 2 * len(SEEDS) * len(SIZES)
assert all(t < 0 for _, _, _, t, _ in sig)
both_full_every_seed = all(per_seed[s]["full"]["ABMIL_rank"] == 1 and per_seed[s]["full"]["RetNet_rank"] == 6 for s in SEEDS)
assert both_full_every_seed
extra_both = {s: [z for z in patterns[f"nested_seed_{s}"]["sizes_ABMIL_best_and_RetNet_worst"] if z != "full"] for s in SEEDS}
ab512 = [per_seed[s]["512"]["ABMIL_rank"] for s in SEEDS]
rn512 = [per_seed[s]["512"]["RetNet_rank"] for s in SEEDS]
best512 = [per_seed[s]["512"]["best"] for s in SEEDS]
last512 = [s for s in SEEDS if per_seed[s]["512"]["ABMIL_last"]]
assert all(per_seed["42"][z]["values"]["ABMIL"] == ref[z]["values"]["ABMIL"] for z in SIZES)   # same ABMIL models as in (a)
ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}


def lst(v):
    return ", ".join(v[:-1]) + " and " + v[-1] if len(v) > 1 else v[0]


def ranklist(v):
    return lst([ORD[r] for r in v])


best_desc = []
for b in dict.fromkeys(best512):
    ss = [s for s, bb in zip(SEEDS, best512) if bb == b]
    best_desc.append(f"{b} (seed{'s' if len(ss) > 1 else ''} {lst(ss)})")
extra_txt = "; ".join(f"in seed {s} this also holds at {lst([SL[z] + ' patches' for z in v])}" for s, v in extra_both.items() if v)
sm = seed_mean
WORD = {0: "None", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten"}
# inside $...$ the supplement writes the minus as ASCII '-', outside math as U+2212
sig_txt = (f"{WORD.get(len(sig), str(len(sig)))} of the {n_tau} values {'has' if len(sig) == 1 else 'have'} $p < 0.05$: " + "; ".join(
    f"seed {s} at {SL[z]} patches against {which}, $\\tau_b = {t:+.2f}$ ($p = {p:.3f}$)" for s, z, which, t, p in sig)) if sig else f"None of the {n_tau} values has $p < 0.05$"
both_mean = patterns["mean_over_nested_seeds"]["sizes_ABMIL_best_and_RetNet_worst"]
both_mean_txt = lst([("with full bags" if z == "full" else f"at {SL[z]} patches") for z in both_mean])
w(f"In each seed, $\\tau_b$ against the seed's own PANDA means is positive at 128 patches ({lst([m(t, 2) for t in own128])} for seeds 42, 43 and 44) "
  f"and negative with full bags ({lst([m(t, 2) for t in ownfull])}); against the three-seed PANDA means it is {lst([m(t, 2) for t in thr128])} at 128 "
  f"patches and {lst([m(t, 2) for t in thrfull])} with full bags (Table S19d). {sig_txt}. With full bags ABMIL has the highest and RetNet the lowest "
  f"cancer-only QWK of the six in every seed{'; ' + extra_txt if extra_txt else ''}. At 512 patches ABMIL ranks {ranklist(ab512)} and RetNet "
  f"{ranklist(rn512)} in seeds 42, 43 and 44, and the highest value belongs to {lst(best_desc)}; ABMIL is last at 512 patches only in seed"
  f"{'s' if len(last512) > 1 else ''} {lst(last512) if last512 else 'none'}, whose ABMIL models are also those of the seed-42 checkpoint sets in (a). "
  f"Averaged over the three seeds (Table S19f), ABMIL ranks {ORD[sm['512']['ABMIL_rank']]} and RetNet {ORD[sm['512']['RetNet_rank']]} at 512 patches, "
  f"and ABMIL is first and RetNet last {both_mean_txt}; "
  f"the six means spread over {sm['512']['spread']:.3f} at 512 patches and {sm['full']['spread']:.3f} with full bags.")
w("")
w("**Table S19d.** Within-UNI2-h rank association and the positions of ABMIL and RetNet by seed and bag size (nested checkpoint sets; "
  "reproduced-pipeline features; post hoc). $\\tau_b$ (exact two-sided $p$) between the six cancer-only TCGA-PRAD QWKs and the PANDA means of the "
  "same seed or of all three seeds. Ranks: 1 = highest QWK of the six. Spread: highest minus lowest of the six QWKs, computed before rounding.")
w("")
w("| Seed | Bag size (patches) | $\\tau_b$ vs PANDA, same seed (p) | $\\tau_b$ vs PANDA, three-seed mean (p) | ABMIL rank of 6 | RetNet rank of 6 | Highest / lowest | Spread |")
w("|------|----------|------------|------------|------|------|----------------------|-------|")
for s in SEEDS:
    for z in SIZES:
        d = per_seed[s][z]
        w(f"| {s} | {SL[z]} | {tau_cell(d['tau_vs_own_seed_panda'])} | {tau_cell(d['tau_vs_three_seed_panda'])} | {d['ABMIL_rank']} | "
          f"{d['RetNet_rank']} | {d['best']} / {d['worst']} | {d['spread']:.3f} |")
w("")
w("**Table S19e.** Cancer-only TCGA-PRAD QWK of the six UNI2-h configurations by seed and bag size (nested checkpoint sets; rule R2; five-fold "
  "ensembles; mean over five subsampling draws, one evaluation for full bags), with the rank among the six in brackets. PANDA: the mean of the five "
  "nested fold-level QWKs of the same seed (main-text Table 6) with its rank among the six.")
w("")
w("\\blandscape")
w("")
w("| Seed | Aggregator | PANDA, same seed (rank) | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 | full bags |")
w("|------|-------------------|------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|")
for s in SEEDS:
    pr = res["panda"]["own_seed_rank"][s]
    for ai, a in enumerate(AGG):
        w(f"| {s} | {a} | {panda_seed[s][ai]:.4f} ({pr[a]}) | " + " | ".join(
            f"{per_seed[s][z]['values'][a]:.3f} ({per_seed[s][z]['ranks'][a]})" for z in SIZES) + " |")
w("")


def print_ties(block, label):
    """pairs whose 3-dp values print equal although their ranks differ (ranks follow the unrounded values)"""
    out = []
    for a, b in itertools.combinations(AGG, 2):
        va, vb = block["values"][a], block["values"][b]
        if f"{va:.3f}" == f"{vb:.3f}":
            hi, lo = (a, b) if va > vb else (b, a)
            out.append(f"{label}: {hi} {max(va, vb):.5f} above {lo} {min(va, vb):.5f}")
    return out


ties_e = [t for s in SEEDS for z in SIZES for t in print_ties(per_seed[s][z], f"seed {s}, {SL[z]}")]
if ties_e:
    w("Values that print equal are ranked by their unrounded values (" + "; ".join(ties_e) + ").")
    w("")
w("\\elandscape")
w("")
w("**Table S19f.** Mean over seeds 42, 43 and 44 of the cancer-only TCGA-PRAD QWK of each UNI2-h configuration by bag size (nested checkpoint sets), "
  "with the rank among the six in brackets. PANDA: three-seed mean (main-text Table 6) with its rank among the six. The full-bag column equals the "
  "mean column of main-text Table 13.")
w("")
w("| Aggregator | PANDA, three-seed mean (rank) | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 | full bags |")
w("|-------------------|------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|")
pr3 = res["panda"]["three_seed_rank"]
for ai, a in enumerate(AGG):
    w(f"| {a} | {panda3[ai]:.4f} ({pr3[a]}) | " + " | ".join(f"{seed_mean[z]['values'][a]:.3f} ({seed_mean[z]['ranks'][a]})" for z in SIZES) + " |")
w("| Spread of the six | | " + " | ".join(f"{seed_mean[z]['spread']:.3f}" for z in SIZES) + " |")
w("")
ties_f = [t for z in SIZES for t in print_ties(seed_mean[z], SL[z])]
if ties_f:
    w("Values that print equal are ranked by their unrounded values (" + "; ".join(ties_f) + ").")
    w("")
w("---")
w("")
res["print_ties"] = dict(table_S19e=ties_e, table_S19f=ties_f)
# --- pattern check
w("## Does the seed-42 pattern repeat?")
w("")
w("Reference (P4, seed-42 checkpoint sets, UNI2-h): ABMIL highest and RetNet lowest of the six with full bags only; ABMIL lowest at 512 patches.")
w("")
w("| Checkpoint set | Sizes where ABMIL is highest and RetNet lowest | Sizes where ABMIL is highest | Sizes where RetNet is lowest | ABMIL / RetNet rank at 512 | Full bags only? | ABMIL lowest at 512? |")
w("|---|---|---|---|---|---|---|")
lab = {"seed42_checkpoint_sets_P4_reference": "seed-42 checkpoint sets (P4 reference)", "nested_seed_42": "nested seed 42",
       "nested_seed_43": "nested seed 43", "nested_seed_44": "nested seed 44", "mean_over_nested_seeds": "mean over nested seeds"}
for key, p in patterns.items():
    def zl(v):
        return ", ".join(SL[z] for z in v) if v else "none"
    w(f"| {lab[key]} | {zl(p['sizes_ABMIL_best_and_RetNet_worst'])} | {zl(p['sizes_ABMIL_best'])} | {zl(p['sizes_RetNet_worst'])} | "
      f"{p['ABMIL_rank_at_512']} / {p['RetNet_rank_at_512']} | {'yes' if p['repeats_A_full_bags_only'] else 'no'} | {'yes' if p['repeats_B_ABMIL_last_at_512'] else 'no'} |")
w("")
w("A: ABMIL highest and RetNet lowest of the six with full bags only. B: ABMIL lowest of the six at 512 patches. The ABMIL models of nested seed 42 "
  "are those of the seed-42 checkpoint sets, so the two rows share the ABMIL values.")
w("")
# ---- R2 working-copy sentences that P4b bears on (verbatim, asserted)
SEC = R2MS / "sections"
quotes = [
    (SEC / "1_introduction.tex", 32, "at 512 patches ABMIL ranks fifth of six on UNI~v1 and last on UNI2-h (Supplementary S19)"),
    (SEC / "3_results.tex", 207, "With these checkpoint sets, ABMIL transfers best and RetNet worst on both encoders only with full bags: at 512 patches"),
    (SEC / "3_results.tex", 207, "ABMIL is fifth of six on UNI~v1 and last on UNI2-h"),
    (SEC / "3_results.tex", 207, "so the ranking at PANDA-like bag sizes may not be stable across seeds"),
    (SEC / "4_discussion.tex", 32, "At 512 patches, close to the median PANDA bag, ABMIL is fifth of six on UNI~v1 and last on UNI2-h"),
    (SEC / "5_conclusions.tex", 7, "and at 512 patches ABMIL ranked fifth of six on UNI~v1 and last on UNI2-h"),
    (SUPP_R2, 706, "The three-seed nested model sets show the same ordering"),
    (SUPP_R2, 965, "at 512 patches ABMIL is fifth of six on UNI v1 and last on UNI2-h, and RetNet is fourth and third"),
]
w("## Sentences of the R2 working copy that these results bear on")
w("")
w("Quotations are verbatim from `revision_R2/manuscript/` (checked by the script). Verdicts are factual comparisons for the authors; the wording is theirs.")
w("")
qv = {
    "last": f"True for the seed-42 checkpoint sets named in the sentence. Seed-specific: at 512 patches ABMIL is {ranklist(ab512)} of six in nested seeds "
            f"42, 43 and 44 and {ORD[sm['512']['ABMIL_rank']]} on the three-seed mean (Tables S19d, S19f).",
    "full": f"For UNI2-h the full-bag reversal recurs in every nested seed (ABMIL highest, RetNet lowest); \"only with full bags\" also holds in "
            f"{len([s for s in SEEDS if patterns[f'nested_seed_{s}']['repeats_A_full_bags_only']])} of 3 nested seeds; "
            f"{extra_txt if extra_txt else 'no other size'}.",
    "stable": "Confirmed descriptively: at 512 patches the highest configuration is " + lst(best_desc) + f", and ABMIL ranks {ranklist(ab512)}.",
    "same": "Not supported if \"ordering\" means the rank order of the six: it differs between the three seeds at every bag size, full bags included "
            "(Table S19e); the direction of the bias with bag size was not examined in P4b.",
}
orders_differ = {z: len({tuple(per_seed[s][z]["order_best_to_worst"]) for s in SEEDS}) > 1 for z in SIZES}
assert all(orders_differ.values()), orders_differ
res["rank_order_differs_between_seeds"] = orders_differ
kinds = ["last", "full", "last", "stable", "last", "last", "same", "last"]
for (path, ln, qt), kind in zip(quotes, kinds):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    assert qt in lines[ln - 1], (path, ln, qt)
    w(f"- `{Path(path).relative_to(R2MS)}` L{ln}: \"{qt}\" {qv[kind]}")
w("")
w("## Files")
w("")
for fn in ["r2_wp1_rank_p4b.py", "results_rank_p4b.json", "report_rank_p4b.md", "run_p4b_stdout.txt"]:
    w(f"- `{HERE / fn}`")
w("")
text = "\n".join(L) + "\n"
assert "\u2014" not in text and "\u2013" not in text
OUT_MD.write_text(text, encoding="utf-8")
res["report_derived"] = dict(smallest_attainable_p_n6=pmin6, taus_with_p_below_005=sig, n_taus=n_tau,
                             abmil_rank_512_by_seed=dict(zip(SEEDS, ab512)), retnet_rank_512_by_seed=dict(zip(SEEDS, rn512)),
                             best_512_by_seed=dict(zip(SEEDS, best512)))
OUT_JSON.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print(f"wrote {OUT_MD} and re-saved {OUT_JSON}")
