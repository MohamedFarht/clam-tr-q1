"""Local CPU dry run of R1_08_tcga_uni_nested.ipynb against the Drive-mounted paths (G:/My Drive).

Executes every code cell of the GENERATED notebook in one namespace with DRY_RUN = True, DRY_RUN_SEEDS = (42,)
(1 seed x 1 fold model, 2 TCGA slides per cohort, gate subset of 3 PANDA slides), R1_DRIVE = G:/My Drive and the
outputs redirected to a scratch folder (R1_OUT). Nothing is written to Drive. Then checks the output files.

Usage:  python -P test_nb08_local.py [--scratch DIR] [--seeds 42]
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = HERE.parent / "R1_08_tcga_uni_nested.ipynb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--seeds", default="42")
    a = ap.parse_args()
    out = Path(a.scratch or tempfile.mkdtemp(prefix="r1_08_")) / "tcga_uni_nested_dry"
    os.environ["R1_DRIVE"] = "G:/My Drive"
    os.environ["R1_OUT"] = str(out).replace("\\", "/")
    seeds = tuple(int(s) for s in a.seeds.split(","))
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    n_sub = 0
    for i, s in enumerate(cells):
        if s.startswith("# ---- Configuration ----") and "\nDRY_RUN = False " in s:
            s = s.replace("\nDRY_RUN = False ", "\nDRY_RUN = True  ", 1)
            s = s.replace("DRY_RUN_SEEDS = (42, 43, 44)", f"DRY_RUN_SEEDS = {seeds!r}", 1)
            cells[i], n_sub = s, n_sub + 1
    assert n_sub == 1, "the DRY_RUN switch must appear in exactly one cell"
    ns = {"__name__": "r1_08_local"}
    for i, s in enumerate(cells):
        t0 = time.time()
        print(f"\n===== code cell {i} =====")
        exec(compile(s, f"<R1_08 code cell {i}>", "exec"), ns)
        print(f"----- cell {i} ok ({time.time() - t0:.1f} s)")
    import pandas as pd
    df = pd.read_csv(out / "per_fold_probs.csv")
    exp_cols = ["protocol", "seed", "exp", "fold", "slide_id", "label", "cohort", "feature_source", "encoder", "n_patches", "ms"] + [
        f"prob_{i}" for i in range(6)]
    assert list(df.columns) == exp_cols, list(df.columns)
    assert len(df) == len(seeds) * 2 * 2, len(df)
    assert set(df["cohort"]) == {"DX", "TS"} and set(df["feature_source"]) == {"uni_v1_ours"} and set(df["protocol"]) == {"nested"}
    g = json.load(open(out / "gates" / "checkpoint_reproduction.json"))
    assert g["PASS"] and g["dry_run"], g.get("failed")
    print("\nLOCAL DRY RUN PASSED:", out, len(df), "rows")
    for k, r in g["results"].items():
        print(k, {v: (t["agreement"], round(t["max_abs_prob_diff"], 5)) for v, t in r["tried"].items()}, "coords_check", r["coords_check"])


if __name__ == "__main__":
    sys.exit(main())
