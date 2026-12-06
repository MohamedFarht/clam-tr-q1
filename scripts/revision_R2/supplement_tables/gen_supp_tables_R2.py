"""gen_supp_tables_R2.py -- pandoc pipe tables for the new Supplementary sections S19 and S20 (R2 of NCAA-D-26-03151).

Reads only the two result files of the post hoc R2 analyses and prints every table as pandoc markdown, ready to paste:
    python -P gen_supp_tables_R2.py [results_rank.json] [results_site.json] > supp_tables_R2.md

Each table block is preceded by one line '@@@ <table id> <portrait|landscape>'; that line is NOT pasted. Landscape tables
are wrapped in the supplement's own macros \\blandscape / \\elandscape. Relative column widths are set by the dash
counts of the separator line (pandoc pipe tables whose lines exceed the column limit wrap to the text width).

No number is typed: every value is read from the JSON and rounded once from the stored raw value.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", newline="\n")   # the tables contain U+2212, U+2013 and U+2021

ROOT =Path(r"<PROJECT_ROOT>/papers/NCA 2026/revision_R2/analysis")
RANK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "wp1_rank" / "results_rank.json"
SITE = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "wp1_site" / "results_site.json"

rk = json.loads(RANK.read_text(encoding="utf-8"))
st = json.loads(SITE.read_text(encoding="utf-8"))

# ---------------------------------------------------------------- gates: refuse to print anything from a failed run
assert rk["status"] == "complete", "rank analysis not complete"
assert rk["gates"] and all(g.get("status") == "PASS" for g in rk["gates"]), "a rank gate did not pass"
assert st["gate"]["required_pass"] and st["gate"]["extended_pass"], "a site gate did not pass"
assert st["P2"]["n_undefined_total"] == 0

MINUS = "\u2212"
ENC = [("UNI", "UNI v1"), ("UNI2-h", "UNI2-h")]
AGGS = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
SIZES = [("128", "128"), ("256", "256"), ("512", "512"), ("1024", "1,024"), ("2048", "2,048"), ("4096", "4,096"),
         ("full", "full bags")]


def sg(x, d):
    """Signed number rounded once to d decimals; exact zero after rounding is printed without a sign."""
    r = round(x, d)
    if r == 0:
        return f"{0:.{d}f}"
    return f"{x:+.{d}f}".replace("-", MINUS)


def us(x, d):
    """Unsigned format (QWK, shares); a negative value still gets a typographic minus."""
    return f"{x:.{d}f}".replace("-", MINUS)


def ci(pair, d, signed):
    f = sg if signed else us
    return f"[{f(pair[0], d)}, {f(pair[1], d)}]"


def pv(p, d=4):
    """p value with d decimals; below 10**-d it keeps two significant digits."""
    if p < 10 ** (-d):
        return f"{p:.2g}"
    return f"{p:.{d}f}"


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
        else:                                          # minus, plus, dashes, daggers, symbols
            w += 1.6
    return w


def emit(tid, header, rows, landscape=False):
    """Print one pipe table.

    Column widths (dash counts) give every column at least its widest unbreakable token (a cell token or a header
    word) and share the rest of the line in proportion to how much wider the widest cell is; if all cells fit
    on one line, the widths are simply the widest cells. Text width: 482 pt portrait, 729 pt landscape (A4,
    2 cm margins), 6 pt column padding on both sides; a digit is 4 pt wide at the footnotesize table font.
    Widths are estimated with tw(); one digit width of margin is added per column.
    """
    n = len(header)
    for r in rows:
        assert len(r) == n, (tid, r)
        for c in r:
            assert "|" not in c and "*" not in c, (tid, c)
    want, need = [], []
    for j in range(n):
        tokens = [t for r in rows for t in r[j].split()] + header[j].replace("$", "").replace("\\tau_b", "tb").split()
        need.append(max(3.0, max(tw(t) for t in tokens)) + 1.0)
        want.append(max(need[-1], max(tw(r[j]) for r in rows) + 1.0))
    line_pt = 729.0 if landscape else 482.0
    avail = (line_pt - 2 * 6.0 * n) / 4.0 - n          # digit widths; minus n absorbs the rounding below
    assert sum(need) <= avail, (tid, "does not fit even with wrapping", sum(need), round(avail, 1))
    if sum(want) <= avail:
        width = list(want)
    else:
        # every column starts at its widest token; the columns that need the least extra width to fit on one line
        # (numbers, intervals) get it first, so that only the long text columns wrap
        width = list(need)
        remaining = avail - sum(need)
        for j in sorted(range(n), key=lambda k: want[k] - need[k]):
            add = min(want[j] - need[j], remaining)
            width[j] += add
            remaining -= add
    dashes = [max(3, int(w + 0.999)) for w in width]
    total = sum(dashes)
    for j in range(n):                                  # pandoc gives column j the share dashes[j] / total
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


# ====================================================================================== S19 (rank results)
P4 = rk["P4"]
by = P4["by_size"]

# --- Table S19a: rank association and positions by bag size
hdr = ["Bag size (patches)", "$\\tau_b$ (n = 12)", "S", "Exact two-sided p", "$\\tau_b$ within UNI v1 (p)",
       "$\\tau_b$ within UNI2-h (p)", "ABMIL rank of 6, UNI v1 / UNI2-h", "RetNet rank of 6, UNI v1 / UNI2-h",
       "Range of the 12 QWKs (spread)"]
rows = []
for key, lab in SIZES:
    b = by[key]
    k12 = b["kendall_vs_three_seed_nested_panda"]
    assert k12["tied_pairs_x"] == 0 and k12["tied_pairs_y"] == 0 and k12["n"] == 12
    w = b["kendall_within_encoder"]
    pe = b["per_encoder"]
    rows.append([
        lab,
        sg(k12["tau_b"], 2),
        str(k12["S"]).replace("-", MINUS),
        pv(k12["p_two_sided"], 3),
        f"{sg(w['UNI']['tau_b'], 2)} ({pv(w['UNI']['p_two_sided'], 3)})",
        f"{sg(w['UNI2-h']['tau_b'], 2)} ({pv(w['UNI2-h']['p_two_sided'], 3)})",
        f"{pe['UNI']['ABMIL_rank_of_6']} / {pe['UNI2-h']['ABMIL_rank_of_6']}",
        f"{pe['UNI']['RetNet_rank_of_6']} / {pe['UNI2-h']['RetNet_rank_of_6']}",
        f"{us(b['range_of_12'][0], 3)}–{us(b['range_of_12'][1], 3)} ({us(b['spread_of_12'], 3)})",
    ])
# whole-bag row must be the interim H4 of S9 (tau -0.52, S = -34, p = 0.021)
assert rk["P4"]["whole_bag_equals_interim_H4"]["identical"] is True
emit("S19a", hdr, rows)

# --- Table S19b: the twelve cancer-only QWKs with ranks, by bag size
hdr = ["Encoder", "Aggregator", "PANDA three-seed mean (rank of 12)"] + [lab for _, lab in SIZES]
rows = []
for enc, enc_lab in ENC:
    for agg in AGGS:
        cell = f"{enc}|{agg}"
        name = "ABMIL (nested seed 42)" if (enc == "UNI2-h" and agg == "ABMIL") else agg
        r = [enc_lab, name, f"{us(P4['panda'][cell], 4)} ({P4['panda_rank_overall'][cell]})"]
        for key, _ in SIZES:
            b = by[key]
            r.append(f"{us(b['values'][cell], 3)} ({b['rank_within_encoder'][cell]}; {b['rank_overall'][cell]})")
        rows.append(r)
emit("S19b", hdr, rows, landscape=True)

# --- Table S19c: three-seed cross-encoder contrasts with the statistics of H1
P5 = rk["P5"]
assert P5["best_by_three_seed_mean"] == {"UNI": "RetNet", "UNI2-h": "RetNet"}


def contrast_row(label, c, folds_pos=None):
    sa = c["seed_averaged_folds"]
    if folds_pos is None:
        folds_pos = c["seed_averaged_folds_positive"]
    ps = c["per_seed_mean"]
    return [
        label,
        sg(sa["mean"], 4),
        " / ".join(sg(ps[s], 4) for s in ("42", "43", "44")),
        f"{c['replicates_positive']}/15",
        f"{folds_pos}/5",
        pv(sa["p_nb"], 4),
        ci(sa["ci_nb"], 4, True),
        pv(c["replicate_level"]["p_signflip"], 5),
        pv(sa["p_signflip"], 4),
        pv(c["seed_level"]["p_naive"], 4),
    ]


H1 = P5["H1_reference"]
h1_folds_pos = sum(1 for v in H1["seed_averaged_fold_differences"] if v > 0)
C = P5["contrasts"]
hdr = ["Contrast", "Mean difference", "Per-seed mean (42 / 43 / 44)", "Replicates $>$ 0", "Seed-averaged folds $>$ 0",
       "NB p", "NB 95% CI", "Sign-flip p (15 replicates)", "Sign-flip p (5 folds)", "Seed-level p (n = 3)"]
rows = [
    contrast_row("H1: RetNet (UNI v1) " + MINUS + " ABMIL (UNI v1)", H1, h1_folds_pos),
    contrast_row("(i) RetNet (UNI v1) " + MINUS + " ABMIL (UNI2-h)", C["i_RetNet_UNI_minus_ABMIL_UNI2h"]),
    contrast_row("(ii) RetNet (UNI v1) " + MINUS + " RetNet (UNI2-h)", C["ii_best_UNI_minus_best_UNI2h_DESCRIPTIVE"]),
    contrast_row("(iii) ABMIL (UNI v1) " + MINUS + " ABMIL (UNI2-h)", C["iii_ABMIL_UNI_minus_ABMIL_UNI2h"]),
]
for c in C.values():
    assert c["n_replicates"] == 15
emit("S19c", hdr, rows, landscape=True)

# ====================================================================================== S20 (site results)
S = st["structure"]
analysed = set(S["analysed_sites"])
P1 = st["P1"]

# --- Table S20a: leave-one-site-out
hdr = ["Site removed", "Slides removed", "Patients removed", "Among the 15 analysed sites", "RetNet QWK",
       "RetNet mean signed error", "ABMIL QWK", "ABMIL mean signed error", "RetNet " + MINUS + " ABMIL, QWK"]
f = P1["full"]
rows = [["None (all 426 slides)", "0", "0", "–", us(f["RetNet"]["qwk"], 3), sg(f["RetNet"]["mse"], 3),
         us(f["ABMIL"]["qwk"], 3), sg(f["ABMIL"]["mse"], 3), sg(f["qwk_diff_RetNet_minus_ABMIL"], 3)]]
assert f["n_slides"] == 426
for r in P1["rows"]:
    assert (r["site"] in analysed) == r["analysed"]
    rows.append([r["site"], str(r["removed_slides"]), str(r["removed_patients"]), "yes" if r["analysed"] else "no",
                 us(r["RetNet"]["qwk"], 3), sg(r["RetNet"]["mse"], 3), us(r["ABMIL"]["qwk"], 3),
                 sg(r["ABMIL"]["mse"], 3), sg(r["qwk_diff_RetNet_minus_ABMIL"], 3)])
assert len(P1["rows"]) == 27
j4 = P1["june_four_removed"]
rows.append([", ".join(j4["sites"][:-1]) + " and " + j4["sites"][-1] + " together", str(j4["removed_slides"]),
             str(j4["removed_patients"]), "yes", us(j4["RetNet"]["qwk"], 3), sg(j4["RetNet"]["mse"], 3),
             us(j4["ABMIL"]["qwk"], 3), sg(j4["ABMIL"]["mse"], 3), sg(j4["qwk_diff_RetNet_minus_ABMIL"], 3)])
emit("S20a", hdr, rows)

# --- Table S20b: cluster bootstrap of the whole-cohort values
P2 = st["P2"]
pt = P2["point"]
items = [("QWK, RetNet", "qwk_RetNet", False), ("QWK, ABMIL", "qwk_ABMIL", False),
         ("QWK, RetNet " + MINUS + " ABMIL", "qwk_diff", True), ("Mean signed error, RetNet", "mse_RetNet", True),
         ("Mean signed error, ABMIL", "mse_ABMIL", True),
         ("Mean signed error, RetNet " + MINUS + " ABMIL", "mse_diff", True)]
hdr = ["Quantity", "Point estimate", "Slides", "Patients (clusters)", "Sites, then patients within site",
       "Width ratio, sites then patients / slides"]
rows = []
for lab, key, signed in items:
    fmt = sg if signed else us
    rows.append([lab, fmt(pt[key], 3), ci(P2["slide"][key]["ci"], 3, signed),
                 ci(P2["patient_cluster"][key]["ci"], 3, signed),
                 ci(P2["two_stage_site_patient"][key]["ci"], 3, signed),
                 us(P2["width_ratio_vs_slide"][key]["two_stage_site_patient"], 2)])
emit("S20b", hdr, rows)

# --- Table S20c: signed error by reference grade, whole cohort
P3a = st["P3a"]
hdr = ["Reference ISUP", "Slides", "Patients", "RetNet mean signed error", "RetNet over / exact / under",
       "ABMIL mean signed error", "ABMIL over / exact / under"]
rows = []
for g in ("1", "2", "3", "4", "5"):
    a, b = P3a["RetNet"][g], P3a["ABMIL"][g]
    assert a["n"] == b["n"] and a["n_patients"] == b["n_patients"]
    assert a["over"] + a["exact"] + a["under"] == a["n"] == b["over"] + b["exact"] + b["under"]
    rows.append([g, str(a["n"]), str(a["n_patients"]), sg(a["mse"], 3), f"{a['over']} / {a['exact']} / {a['under']}",
                 sg(b["mse"], 3), f"{b['over']} / {b['exact']} / {b['under']}"])
emit("S20c", hdr, rows)

# --- Table S20d: RetNet per analysed site: observed (slide and patient-cluster CI), expected, observed - expected
PS = st["P2_per_site_and_P3b"]["per_site"]


def site_label(e):
    return e["site"] + ("\u2021" if e["few_patients"] else "")


hdr = ["Site", "Slides", "Patients", "Slides at ISUP 1/2/3/4/5", "Observed", "Slide 95% CI (as Table 17)",
       "Patient-cluster 95% CI", "Expected from grade mix", "Observed " + MINUS + " expected", "95% CI",
       "Fixed-reference 95% CI"]
rows = []
for e in PS["RetNet"]:
    gc = e["grade_counts"]
    assert sum(gc.values()) == e["n"]
    rows.append([site_label(e), str(e["n"]), str(e["n_patients"]), "/".join(str(gc[g]) for g in "12345"),
                 sg(e["obs"], 3), ci(e["obs_ci_slide_r1_replayed"], 3, True), ci(e["obs_ci_patient"], 3, True),
                 sg(e["expected"], 3), sg(e["diff"], 3), ci(e["diff_ci_patient"], 3, True),
                 ci(e["diff_ci_patient_fixed_reference"], 3, True)])
assert [e["site"] for e in PS["RetNet"]] == S["analysed_sites"]
emit("S20d", hdr, rows, landscape=True)

# --- Table S20e: ABMIL per analysed site
hdr = ["Site", "Observed", "Patient-cluster 95% CI", "Expected from grade mix", "Observed " + MINUS + " expected",
       "95% CI", "Fixed-reference 95% CI"]
rows = []
for e, e_ret in zip(PS["ABMIL"], PS["RetNet"]):
    assert e["site"] == e_ret["site"] and e["grade_counts"] == e_ret["grade_counts"]
    rows.append([site_label(e), sg(e["obs"], 3), ci(e["obs_ci_patient"], 3, True), sg(e["expected"], 3),
                 sg(e["diff"], 3), ci(e["diff_ci_patient"], 3, True), ci(e["diff_ci_patient_fixed_reference"], 3, True)])
emit("S20e", hdr, rows)

# --- Table S20f: between-site permutation tests, unstratified and within reference-grade strata
P3c = st["P3c"]
r1rep = P3c["RetNet"]["r1_unstratified_replay_seed42"]
cols = [("RetNet", "slide"), ("RetNet", "patient"), ("ABMIL", "slide"), ("ABMIL", "patient")]
lines = {k: [] for k in ("units", "stat", "r1", "unstrat", "strat", "null", "check")}
for model, unit in cols:
    s_ = P3c[model][f"{unit}_stratified"]
    u_ = P3c[model][f"{unit}_unstratified_seed20261205"]
    v_ = P3c[model]["verification_label_permutation"][unit]
    assert abs(s_["stat"] - u_["stat"]) < 1e-12 and abs(s_["stat"] - v_["stat"]) < 1e-12
    assert v_["composition_preserved_in_all_permutations"] is True and s_["n_perm"] == 10000
    if model == "RetNet":
        rr = r1rep[unit]
        assert abs(rr["stat"] - s_["stat"]) < 1e-12 and rr["n_units"] == s_["n_units"]
        lines["r1"].append(pv(rr["p"], 4))
    else:
        lines["r1"].append("\u2013")
    lines["units"].append(f"{s_['n_sites']} / {s_['n_units']}")
    lines["stat"].append(us(s_["stat"], 4))
    lines["unstrat"].append(pv(u_["p"], 4))
    lines["strat"].append(pv(s_["p"], 4))
    lines["null"].append(us(s_["null_mean"], 4))
    lines["check"].append(pv(v_["p"], 4))
hdr = ["Quantity", "RetNet, slides", "RetNet, patients", "ABMIL, slides", "ABMIL, patients"]
rows = [["Sites / units", *lines["units"]],
        ["Observed between-site variance", *lines["stat"]],
        ["p, unstratified (random stream of the first revision)", *lines["r1"]],
        ["p, unstratified (new random stream)", *lines["unstrat"]],
        ["p, within reference-grade strata", *lines["strat"]],
        ["Mean of the within-grade null distribution", *lines["null"]],
        ["p, within reference-grade strata (second implementation)", *lines["check"]]]
emit("S20f", hdr, rows)

# --- Table S20g: site YL by reference grade
P3d = st["P3d"]
hdr = ["Reference ISUP", "YL slides", "YL patients", "YL over / exact / under", "YL mean signed error",
       "Other sites: slides", "Other sites: over / exact / under", "Other sites: mean signed error"]
rows = []
for g in ("1", "2", "3", "4", "5"):
    q = P3d["per_grade"][g]
    rows.append([g, str(q["yl_n"]), str(q["yl_patients"]), f"{q['yl_over']} / {q['yl_exact']} / {q['yl_under']}",
                 "\u2013" if q["yl_mse"] is None else sg(q["yl_mse"], 3), str(q["other_n"]),
                 f"{q['other_over']} / {q['other_exact']} / {q['other_under']}", sg(q["other_mse"], 3)])
assert P3d["yl_n"] == 42 and P3d["other_n"] == 384
emit("S20g", hdr, rows)

# --- Table S20h: YL against the other cancer slides (Mann-Whitney U, two-sided)
YT = st["P2_yl_test"]
hdr = ["Model", "Unit", "YL units", "Other units", "YL mean signed error", "Other mean signed error", "U", "p"]
rows = []
for model in ("RetNet", "ABMIL"):
    for unit in ("slide", "patient"):
        t = YT[model][unit]
        rows.append([model, unit, str(t["n_yl"]), str(t["n_other"]), sg(t["mean_yl"], 3), sg(t["mean_other"], 3),
                     f"{t['U']:.1f}", pv(t["p"], 4)])
emit("S20h", hdr, rows)

# --- Table S20i: Spearman correlations across the 15 analysed sites
P3e = st["P3e"]
ex = st["extras"]["spearman_site_values_RetNet_vs_ABMIL"]
hdr = ["Site values correlated (15 analysed sites)", "Spearman $\\rho$", "p"]
rows = []
for model in ("RetNet", "ABMIL"):
    assert P3e[model]["n_sites"] == 15
    rows.append([f"{model}: raw mean signed error and share of ISUP 5 slides",
                 sg(P3e[model]["raw_vs_share5"]["rho"], 3), pv(P3e[model]["raw_vs_share5"]["p"], 4)])
    rows.append([f"{model}: observed {MINUS} expected and share of ISUP 5 slides",
                 sg(P3e[model]["adjusted_vs_share5"]["rho"], 3), pv(P3e[model]["adjusted_vs_share5"]["p"], 4)])
rows.append(["RetNet and ABMIL: raw mean signed errors", sg(ex["raw"], 3), "\u2013"])
rows.append(["RetNet and ABMIL: observed " + MINUS + " expected", sg(ex["adjusted"], 3), "\u2013"])
emit("S20i", hdr, rows)
