"""gen_supp_tables_R2b.py -- pandoc pipe tables for Supplementary S21, S22 and the FLOP counts of S15 (g)
(second revision of NCAA-D-26-03151).

Reads only the three result files of the inference-only checks and prints every table as pandoc markdown, ready to
paste:
    python -P gen_supp_tables_R2b.py [r2_01_results.json] [r2_02_results.json] [flop_counts.json] > supp_tables_R2b.md

Each table block is preceded by one line '@@@ <table id> <portrait|landscape>'; that line is NOT pasted. Landscape
tables are wrapped in the supplement's own macros \\blandscape / \\elandscape. Relative column widths are set by the
dash counts of the separator line (the same width rule as gen_supp_tables_R2.py, which generated S19 and S20).

No number is typed: every value is read from the JSON files and rounded once from the stored raw value (values that
are not stored as such, e.g. a three-seed mean per permutation, are computed from the stored raw values first and
rounded once at the end).
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", newline="\n")   # the tables contain U+2212 and U+2013

ROOT = Path(r"<PROJECT_ROOT>/papers/NCA 2026/revision_R2/analysis")
F1 = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "r2_01" / "r2_01_results.json"
F2 = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "r2_02" / "r2_02_results.json"
F3 = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "r2_03" / "flop_counts.json"

r1 = json.loads(F1.read_text(encoding="utf-8"))
r2 = json.loads(F2.read_text(encoding="utf-8"))
r3 = json.loads(F3.read_text(encoding="utf-8"))

MINUS = "\u2212"
EN = "\u2013"
ENC = [("UNI", "UNI v1"), ("UNI2-h", "UNI2-h")]
SPATIAL = ["SpatialMult", "SpatialAdd", "SpatialMultRetNet"]          # order of main-text Table 3
AGGS = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
SEEDS = [42, 43, 44]
CHECKS = [("P", "coordinates permuted"), ("N", "decay switched off")]

# ---------------------------------------------------------------- gates: refuse to print anything from a failed run
assert r1["checks"]["n_failed"] == 0 and r1["checks"]["n_passed"] == 1145
for part, n in (("panda", 90), ("tcga", 45)):
    assert r1[part]["n_models_done"] == n and not r1[part]["failed_gate"] and not r1[part]["missing"]
    assert len(r1[part]["gate"]) == n
    assert max(g["abs_dqwk"] for g in r1[part]["gate"]) == 0.0 and min(g["agreement"] for g in r1[part]["gate"]) == 1.0
for k, s in r1["panda"]["seed_avg"].items():
    assert s["complete"] and s["seeds"] == SEEDS, k
for k, s in r1["tcga"]["seed_avg"].items():
    assert s["complete"] and s["seeds"] == SEEDS, k
assert r2["n_failed"] == 0 and r2["n_checks"] == 69
U2 = r2["encoders"]["UNI2-h"]
assert list(r2["encoders"]) == ["UNI2-h"]
assert U2["counts"]["n_cohort"] == 9128 and U2["counts"]["n_removed_scored"] == 1487 and U2["counts"]["model_sets"] == 18
for enc in ("UNI", "UNI2-h"):
    e = r3["encoders"][enc]
    assert e["params"] == e["params_expected"]
    assert "aten::scaled_dot_product_attention" not in e["unfused"]["unsupported"]
for key, a in r3["aggregators"].items():
    enc, agg = key.split("|")
    assert a["params"] == r3["expected_params"]["aggregators"][enc][agg], key


def sg(x, d):
    """Signed number rounded once to d decimals; exact zero after rounding is printed without a sign."""
    r = round(x, d)
    if r == 0:
        return f"{0:.{d}f}"
    return f"{x:+.{d}f}".replace("-", MINUS)


def us(x, d):
    """Unsigned format (QWK, shares); a negative value still gets a typographic minus."""
    return f"{x:.{d}f}".replace("-", MINUS)


def pct(x, d=2):
    return us(100.0 * x, d)


def p2(p):
    return f"{p:.2f}"


def thousands(n):
    return f"{int(n):,}"


def tw(s):
    """Approximate typeset width of s in digit widths (Latin Modern Roman; a digit is 0.5 em)."""
    w = 0.0
    for ch in s:
        if ch in "WM":
            w += 2.1
        elif ch.isupper():
            w += 1.5
        elif ch in "mw":
            w += 1.6
        elif ch.islower() or ch.isdigit():
            w += 1.0
        elif ch in ".,;:'":
            w += 0.6
        elif ch in "[]()/":
            w += 0.8
        elif ch == " ":
            w += 0.7
        else:                                          # minus, plus, dashes, symbols
            w += 1.6
    return w


def emit(tid, header, rows, landscape=False):
    """Print one pipe table (width rule of gen_supp_tables_R2.py: text width 482 pt portrait, 729 pt landscape, 6 pt
    padding per side, a digit 4 pt wide; every column gets at least its widest unbreakable token)."""
    n = len(header)
    for r in rows:
        assert len(r) == n, (tid, r)
        for c in r:
            assert "|" not in c and "*" not in c, (tid, c)
    want, need = [], []
    for j in range(n):
        tokens = [t for r in rows for t in r[j].split()] + header[j].replace("$", "").split()
        need.append(max(3.0, max(tw(t) for t in tokens)) + 1.0)
        want.append(max(need[-1], max(tw(r[j]) for r in rows) + 1.0))
    line_pt = 729.0 if landscape else 482.0
    avail = (line_pt - 2 * 6.0 * n) / 4.0 - n
    assert sum(need) <= avail, (tid, "does not fit even with wrapping", sum(need), round(avail, 1))
    if sum(want) <= avail:
        width = list(want)
    else:
        width = list(need)
        remaining = avail - sum(need)
        for j in sorted(range(n), key=lambda k: want[k] - need[k]):
            add = min(want[j] - need[j], remaining)
            width[j] += add
            remaining -= add
    dashes = [max(3, int(w + 0.999)) for w in width]
    total = sum(dashes)
    for j in range(n):
        assert dashes[j] / total * (avail + n) >= need[j], (tid, header[j], dashes[j], total, need[j])
    print(f"@@@ {tid} {'landscape' if landscape else 'portrait'}")
    if landscape:
        print("\\blandscape")
        print()
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("-" * d for d in dashes) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    if landscape:
        print()
        print("\\elandscape")
    print()


# ====================================================================================== S21 (R2_01)
def perm_range_panda(enc, exp):
    """Three-seed mean, per permutation, of the mean fold-level QWK change (argmax); lowest and highest over the five."""
    per_p = []
    for p in range(5):
        vals = []
        for s in SEEDS:
            pf = r1["panda"]["cells"][f"{enc}|{exp}_bestHP|{s}"]["argmax"]["per_fold"]
            assert sorted(pf) == ["0", "1", "2", "3", "4"]
            vals.append(sum(pf[k]["P_perm"][p] - pf[k]["T"] for k in sorted(pf)) / len(pf))
        per_p.append(sum(vals) / len(vals))
    return min(per_p), max(per_p)


def pooled_change(enc, exp, arm):
    return sum(r1["panda"]["cells"][f"{enc}|{exp}_bestHP|{s}"]["argmax"]["pooled"][f"{arm}_minus_T"] for s in SEEDS) / 3


hdr = ["Encoder", "Configuration", "Check", "Fold-level QWK, unmodified", "Change in fold-level QWK [95% CI]",
       "Sign-flip p", "Change, range over the five permutations", "Pooled QWK, unmodified", "Change in pooled QWK",
       "Slides with a changed grade (%)", "Mean absolute change of the expected grade"]
rows = []
for enc, enc_lab in ENC:
    for exp in SPATIAL:
        s = r1["panda"]["seed_avg"][f"{enc}|{exp}_bestHP"]
        a = s["argmax"]
        for arm, lab in CHECKS:
            d = a[f"diff_{arm}_minus_T_replicates"]
            assert d["n"] == 15
            lo, hi = d["ci_naive"]
            rng = (f"{sg(perm_range_panda(enc, exp)[0], 5)} to {sg(perm_range_panda(enc, exp)[1], 5)}"
                   if arm == "P" else EN)
            rows.append([enc_lab, exp, lab, us(a["mean_fold_T"]["mean"], 4),
                         f"{sg(d['mean'], 5)} [{sg(lo, 5)}, {sg(hi, 5)}]", p2(d["p_signflip"]), rng,
                         us(a["pooled_T"]["mean"], 4), sg(pooled_change(enc, exp, arm), 5),
                         pct(a[f"share_changed_{arm}"]["mean"]),
                         us(s["expected_grade"][f"mean_abs_dE_{arm}"]["mean"], 4)])
emit("S21a", hdr, rows, landscape=True)


def perm_range_tcga(exp, rule):
    per_p = []
    for p in range(5):
        per_p.append(sum(r1["tcga"]["cells"][f"{exp}_bestHP|{s}"][rule]["ensemble"]["P_perm"][p] -
                         r1["tcga"]["cells"][f"{exp}_bestHP|{s}"][rule]["ensemble"]["T"] for s in SEEDS) / 3)
    return min(per_p), max(per_p)


hdr = ["Configuration", "Check", "Cancer-only QWK, unmodified, R2", "Change, R2 (SD)",
       "Change, range over the five permutations, R2", "Slides with a changed grade, R2 (%)",
       "Cancer-only QWK, unmodified, argmax", "Change, argmax (SD)", "Slides with a changed grade, argmax (%)",
       "Mean absolute change of the expected grade"]
rows = []
for exp in SPATIAL:
    s = r1["tcga"]["seed_avg"][f"{exp}_bestHP"]
    for arm, lab in CHECKS:
        R2, R1 = s["R2"], s["R1"]
        rng = (f"{sg(perm_range_tcga(exp, 'R2')[0], 5)} to {sg(perm_range_tcga(exp, 'R2')[1], 5)}"
               if arm == "P" else EN)
        c2, c1 = R2[f"ensemble_{arm}_minus_T"], R1[f"ensemble_{arm}_minus_T"]
        rows.append([exp, lab, us(R2["ensemble_T"]["mean"], 4), f"{sg(c2['mean'], 5)} ({us(c2['sd'], 5)})", rng,
                     pct(R2[f"ensemble_share_changed_{arm}"]["mean"]), us(R1["ensemble_T"]["mean"], 4),
                     f"{sg(c1['mean'], 5)} ({us(c1['sd'], 5)})", pct(R1[f"ensemble_share_changed_{arm}"]["mean"]),
                     us(s["ensemble_expected_grade"][f"mean_abs_dE_{arm}"]["mean"], 4)])
emit("S21b", hdr, rows, landscape=True)

# ====================================================================================== S22 (R2_02)
cnt = U2["counts"]
n_c, n_r = cnt["n_cohort"], cnt["n_removed_scored"]
SM = U2["seed_mean"]
RK = U2["ranking"]
assert RK["primary"]["configurations"] == AGGS and RK["secondary"]["configurations"] == AGGS
for arm in ("primary", "secondary"):
    for agg in AGGS:
        m = SM[arm][agg]
        assert m["n_cohort"]["mean"] == n_c and m["n_removed"]["mean"] == n_r and m["n_all"]["mean"] == n_c + n_r
        assert m["qwk_cohort"]["n_seeds"] == 3
        # the cohort values are the same stored out-of-fold predictions in both arms
        assert m["qwk_cohort"]["mean"] == SM["primary"][agg]["qwk_cohort"]["mean"]
    assert RK[arm]["rank_cohort"] == RK["primary"]["rank_cohort"]


def ms(stat, d=4, signed=False):
    f = sg if signed else us
    return f"{f(stat['mean'], d)} ({us(stat['sd'], d)})"


hdr = [f"Configuration", f"Cohort (n = {thousands(n_c)})", f"Removed, fold models (n = {thousands(n_r)})",
       f"All, fold models (n = {thousands(n_c + n_r)})", f"All {MINUS} cohort, fold models", "Removed, ensemble",
       "All, ensemble", f"All {MINUS} cohort, ensemble", "Rank: cohort / all, fold models / all, ensemble"]
rows = []
for agg in AGGS:
    p, q = SM["primary"][agg], SM["secondary"][agg]
    rows.append([agg, ms(p["qwk_cohort"]), ms(p["qwk_removed"]), ms(p["qwk_all"]),
                 ms(p["qwk_all_minus_cohort"], signed=True), ms(q["qwk_removed"]), ms(q["qwk_all"]),
                 ms(q["qwk_all_minus_cohort"], signed=True),
                 f"{RK['primary']['rank_cohort'][agg]:g} / {RK['primary']['rank_all'][agg]:g} / "
                 f"{RK['secondary']['rank_all'][agg]:g}"])
emit("S22a", hdr, rows, landscape=True)

hdr = ["Configuration"]
for pv, lab in (("karolinska", "Karolinska"), ("radboud", "Radboud")):
    hdr += [f"{lab}: cohort", f"{lab}: removed", f"{lab}: all", f"{lab}: all {MINUS} cohort"]
rows = []
for agg in AGGS:
    r = [agg]
    for pv in ("karolinska", "radboud"):
        b = SM["primary"][agg]["by_provider"][pv]
        r += [us(b["qwk_cohort"]["mean"], 4), us(b["qwk_removed"]["mean"], 4), us(b["qwk_all"]["mean"], 4),
              sg(b["qwk_all_minus_cohort"]["mean"], 4)]
    rows.append(r)
emit("S22b", hdr, rows, landscape=True)

# ====================================================================================== S15 (g) (R2_03)
E = r3["encoders"]
D = r3["derived_per_panda_slide"]
MB = r3["median_bag"]
TB = r3["bags_from_manuscript"]["tcga_benchmark_median"]
assert MB == {"UNI": 457, "UNI2-h": 538} and TB == 30054


def gfl(x, d):
    return us(x / 1e9, d)


def tfl_range(vals, d=2):
    lo, hi = us(min(vals) / 1e12, d), us(max(vals) / 1e12, d)
    return lo if lo == hi else f"{lo}{EN}{hi}"


hdr = ["Encoder", "Parameters", "GFLOPs per 224 $\\times$ 224 patch",
       "GFLOPs per patch, fused attention (attention products not counted)", "Median PANDA bag (patches)",
       "Encoding and aggregation per median PANDA slide (TFLOPs)", "Largest aggregator share (%)"]
rows = []
for enc, lab in (("UNI", "UNI v1 (ViT-L/16)"), ("UNI2-h", "UNI2-h (ViT-H/14)")):
    e = E[enc]
    assert e["input_shape"] == [1, 3, 224, 224]
    assert D[enc]["median_bag"] == MB[enc]
    assert D[enc]["encoder_flops_all_patches"] == MB[enc] * e["flops_per_patch"]
    rows.append([lab, thousands(e["params"]), gfl(e["flops_per_patch"], 1),
                 gfl(e["flops_per_patch_timm_default_fused_attention"], 1), thousands(MB[enc]),
                 tfl_range(list(D[enc]["total_per_slide"].values())), us(100 * D[enc]["aggregator_share_max"], 3)])
emit("S15g-encoders", hdr, rows)

A = r3["aggregators"]
hdr = ["Configuration", "Parameters, 1024-d", "Parameters, 1536-d",
       f"GFLOPs per slide, 1024-d, {thousands(MB['UNI'])} patches",
       f"GFLOPs per slide, 1536-d, {thousands(MB['UNI2-h'])} patches",
       f"GFLOPs per slide, 1024-d, {thousands(TB)} patches", f"GFLOPs per slide, 1536-d, {thousands(TB)} patches"]
rows = []
for agg in AGGS:
    a1, a2 = A[f"UNI|{agg}"], A[f"UNI2-h|{agg}"]
    assert a1["input_dim"] == 1024 and a2["input_dim"] == 1536
    rows.append([agg, thousands(a1["params"]), thousands(a2["params"]), gfl(a1["flops"][str(MB["UNI"])], 2),
                 gfl(a2["flops"][str(MB["UNI2-h"])], 2), gfl(a1["flops"][str(TB)], 2), gfl(a2["flops"][str(TB)], 2)])
emit("S15g-aggregators", hdr, rows)
