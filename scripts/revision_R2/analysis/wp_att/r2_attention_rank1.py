"""Rank-1 attention weight on PANDA (out of fold, selected-epoch weights) for the six UNI v1 configurations.

Input : attention_stats_panda_oof.csv written by the R1 inference run on the seed-42 UNI v1 checkpoints
        (column max_attn = largest attention weight of the slide; rows with state == "best").
Output: results_attention.json next to this script.
Gate  : the pooled RetNet median must round to 0.096 (printed in R1 Supplement S13c) and the five fold medians
        must round to 0.286, 0.126, 0.051, 0.077, 0.040 (values found by the 5 Dec cross-check); 9,128 slides.
Post hoc, descriptive. No selection of slides.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

src = Path(sys.argv[1])
out = Path(__file__).resolve().parent / "results_attention.json"

vals = defaultdict(lambda: defaultdict(list))      # aggregator -> fold -> [max_attn]
states = defaultdict(int)
with src.open(newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        states[(row["cohort"], row["state"])] += 1
        if row["cohort"] == "panda_oof" and row["state"] == "best":
            vals[row["aggregator"]][int(row["fold"])].append(float(row["max_attn"]))


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {
        "n": int(x.size),
        "median": float(q[2]), "p05": float(q[0]), "p25": float(q[1]), "p75": float(q[3]), "p95": float(q[4]),
        "mean": float(x.mean()), "max": float(x.max()),
        "n_ge_0.5": int((x >= 0.5).sum()), "share_ge_0.5": float((x >= 0.5).mean()),
        "n_ge_0.9": int((x >= 0.9).sum()), "share_ge_0.9": float((x >= 0.9).mean()),
        "n_ge_0.99": int((x >= 0.99).sum()), "share_ge_0.99": float((x >= 0.99).mean()),
        "n_ge_0.9969": int((x >= 0.9969).sum()),
    }


res = {"source": str(src), "rows_by_cohort_state": {f"{k[0]}|{k[1]}": v for k, v in sorted(states.items())}, "configs": {}}
for agg in sorted(vals):
    folds = vals[agg]
    pooled = [v for f in sorted(folds) for v in folds[f]]
    res["configs"][agg] = {"pooled": summary(pooled), "folds": {str(f): summary(folds[f]) for f in sorted(folds)}}

# gates
r = res["configs"]["RetNet"]
gates = {
    "n_slides_9128": r["pooled"]["n"] == 9128,
    "pooled_median_0.096": round(r["pooled"]["median"], 3) == 0.096,
    "fold_medians": [round(r["folds"][str(f)]["median"], 3) for f in range(5)] == [0.286, 0.126, 0.051, 0.077, 0.040],
    "every_config_9128": all(c["pooled"]["n"] == 9128 for c in res["configs"].values()),
}
res["gates"] = gates
out.write_text(json.dumps(res, indent=2), encoding="utf-8")

print("gates:", gates)
for agg, c in res["configs"].items():
    p = c["pooled"]
    fm = " ".join(f"{c['folds'][str(f)]['median']:.3f}" for f in range(5))
    print(f"{agg:18s} n={p['n']} median={p['median']:.4f} p05={p['p05']:.4f} p95={p['p95']:.4f} "
          f">=0.5: {p['n_ge_0.5']} ({100 * p['share_ge_0.5']:.1f}%) >=0.9: {p['n_ge_0.9']} >=0.99: {p['n_ge_0.99']} | fold medians {fm}")
assert all(gates.values()), "gate failed"
print("all gates PASS ->", out.name)
