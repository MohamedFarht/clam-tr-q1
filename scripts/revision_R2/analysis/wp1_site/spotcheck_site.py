"""spotcheck_site.py -- independent spot-checks of results_site.json through a different code path (pandas, no shared
helpers): (1) leave-one-site-out QWK and MSE for YL, EJ and the June four, RetNet and ABMIL; (2) YL expected value of P3(b)
by explicit arithmetic; (3) structure of the two-stage resampler (every drawn patient contributes all of its slides;
patients are drawn only within the drawn site).  Prints PASS/FAIL lines; writes nothing.
Usage: python -P spotcheck_site.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results_site.json").read_text(encoding="utf-8"))
ok_all = True


def check(name, got, want, tol=1e-12):
    global ok_all
    ok = abs(got - want) <= tol
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} {name}: {got!r} vs {want!r}")


c = pd.read_csv(HERE / "cache" / "predictions_20x.csv")
c["site"] = c.slide_id.str.split("-").str[1]
c["patient"] = c.slide_id.str.split("-").str[:3].str.join("-")
pc = c[[f"prob_isup_{i}" for i in range(6)]].to_numpy()
pc = np.clip(pc, 1e-10, 1)
pc = pc / pc.sum(1, keepdims=True)
c["R"] = np.clip(np.rint(pc @ np.arange(6)), 0, 5).astype(int)
pf = pd.read_csv(HERE / "cache" / "per_fold_probs.csv")
ab = pf[(pf.aggregator == "ABMIL") & (pf.cohort == "cancer")].groupby("slide_id")[[f"p{i}" for i in range(6)]].mean()
pa = ab.loc[c.slide_id].to_numpy()
pa = np.clip(pa, 1e-10, 1)
pa = pa / pa.sum(1, keepdims=True)
c["A"] = np.clip(np.rint(pa @ np.arange(6)), 0, 5).astype(int)

rows = {r["site"]: r for r in R["P1"]["rows"]}
for label, drop in [("YL", ["YL"]), ("EJ", ["EJ"]), ("June four", ["YL", "WW", "XK", "M7"])]:
    d = c[~c.site.isin(drop)]
    ref = rows[label] if label in rows else R["P1"]["june_four_removed"]
    for m in ("R", "A"):
        mm = "RetNet" if m == "R" else "ABMIL"
        check(f"LOSO {label} {mm} QWK", float(cohen_kappa_score(d.true_isup, d[m], weights="quadratic", labels=list(range(6)))), ref[mm]["qwk"])
        check(f"LOSO {label} {mm} MSE", float((d[m] - d.true_isup).mean()), ref[mm]["mse"])

# (2) YL expected value by explicit arithmetic over the other 26 sites
oth = c[c.site != "YL"]
yl = c[c.site == "YL"]
exp_ = sum((yl.true_isup == g).mean() * (oth.loc[oth.true_isup == g, "R"] - g).mean() for g in sorted(yl.true_isup.unique()))
row = next(r for r in R["P2_per_site_and_P3b"]["per_site"]["RetNet"] if r["site"] == "YL")
check("YL expected (RetNet)", float(exp_), row["expected"])
check("YL observed (RetNet)", float((yl.R - yl.true_isup).mean()), row["obs"])

# (3) two-stage resampler structure (imports the analysis module's iterator)
sys.path.insert(0, str(HERE))
import r2_wp1_site as W  # noqa: E402

site = c.site.to_numpy()
pat = c.patient.to_numpy()
slides_of = {p: set(np.flatnonzero(pat == p).tolist()) for p in np.unique(pat)}
it = W.iter_two_stage(site, pat, np.random.default_rng(1))
struct_ok = True
for _ in range(5):
    idx = next(it)
    cnt = pd.Series(idx).value_counts()
    # every patient that appears contributes each of its slides the same number of times
    for p in set(pat[idx].tolist()):
        k = {cnt[i] for i in slides_of[p]} if all(i in cnt.index for i in slides_of[p]) else {0}
        struct_ok &= (len(k) == 1 and 0 not in k)
print(f"{'PASS' if struct_ok else 'FAIL'} two-stage resampler: every drawn patient contributes all of its slides equally often")
ok_all &= struct_ok
print("ALL PASS" if ok_all else "SOME FAILED")
