"""r1_05_tcga_uni2h_all_configs.py -- TCGA-PRAD zero-shot evaluation of the UNI2-h configurations from the R1_05 outputs
(NCA R1, 2026-11-03). UNI2-h twin of r1_01_tcga_uni_all_configs.py.

Inputs (Drive, written by R1_05_tcga_uni2h_archive_route.ipynb, run_info_2026-11-02T234024Z.json; fp32 forward):
  CLAM_TR_Results/revision_R1/tcga_uni2h_all6/per_fold_probs.csv   111,550 rows = 115 fold models x 970 slide-rows
      protocol {v20_submitted (seed 42; five configs, no ABMIL), nested (seeds 42/43/44; six configs)},
      feature_source {reproduced_clam_pipeline = PRIMARY (426 DX + 118 TS), provider_trident_archive = sensitivity (DX)}
  .../tcga_uni2h_all6/bag_subsampling/bag_probs__{fs}__{DX|TS}.csv (+ the notebook's summary__*.csv for the gate)
  the executed notebook (printed summary tables, used as gates), analysis/r1_01_results.json (UNI v1 cells, H4),
  analysis/multiseed_tables_final_2026-11-02.json (PANDA nested cell means, H4)
Method: r1_01 conventions verbatim (b1_common): five-fold ENSEMBLE = mean of the five fold-model softmax vectors;
  R1 = argmax; R2 (primary) = round(E[ISUP]) at T = 1 (numpy round-half-even, clipped 0..5; identical to the notebook's
  decode_eisup). Compositions: cancer-only (426 DX), matched-20 (426 + 20 benign drawn without replacement, seeds 1..20,
  mean and SD ddof=1 over the 20 draws), full (544); provider archive = cancer-only only (no TS in the archive).
  Percentile bootstrap B = 2000, numpy default_rng(42), resamples drawn ONCE in the order of r1_01 (slide, then patient
  cluster, then the matched-20 benign draws), so they are identical to (paired with) the UNI v1 resamples. Fold-model
  mean +/- SD (ddof=1). Pipeline sensitivity: QWK(reproduced) - QWK(provider archive) of the same checkpoints on the same
  426 cancer slides with the same slide resamples (paired bootstrap). Bag subsampling: the notebook's rule (sizes 128 ...
  4096 and the full bag, 5 draws; slides whose bag is not larger than the target size enter every draw with their
  single capped draw-0 bag), summarised per draw exactly as r1_01's summary_per_draw.csv and then mean / SD (ddof=1)
  over the 5 draws. H4: Kendall tau between the 12 PANDA nested cell means (mean over seeds of the fold-mean QWK) and the
  12 TCGA-PRAD cancer-only R2 ensemble values, under the PRIMARY pairing (UNI v1 = R1_01 seed-42 checkpoints; UNI2-h =
  v20_submitted seed 42, ABMIL from nested seed 42) and the SENSITIVITY pairing (UNI2-h = nested seeds 42/43/44).
Gates: finite probabilities, rows sum to 1 (1e-4), 5 folds x 426 (+118) slides per model set, slide ids identical to
  R1_01 / load_tcga(), labels identical; every number the notebook printed (summarize_tcga, benign_summary; printed with
  4 decimals, so the tolerance is the rounding half-unit 5e-5) and every value of the notebook's bag summary CSVs
  (full precision, 1e-6) reproduced.
Outputs: r1_05_results.json (written after each stage; a re-run skips finished stages), r1_05_report.md,
  h4_tcga_cells.csv / h4_tcga_cells_primary.csv / h4_tcga_cells_sensitivity.csv, ../manuscript/tables/tab_external_uni2h_*.tex
Usage: python -P r1_05_tcga_uni2h_all_configs.py [--force STAGE ...] [--report-only]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_common import AGG, ANALYSIS, TABLES, cluster_index_lists, e_isup, load_tcga, pct_ci, qwk  # noqa: E402

B = 2000
R1_DIR = Path("G:/My Drive/CLAM_TR_Results/revision_R1")
T_DIR = R1_DIR / "tcga_uni2h_all6"
NB_PATH = Path("G:/My Drive/Colab Notebooks/NCA_revision_R1/R1_05_tcga_uni2h_archive_route.ipynb")
OUT_JSON = ANALYSIS / "r1_05_results.json"
OUT_MD = ANALYSIS / "r1_05_report.md"
REPRO, PROV = "reproduced_clam_pipeline", "provider_trident_archive"
PCOLS = [f"prob_{i}" for i in range(6)]
BAG_SIZES = ["128", "256", "512", "1024", "2048", "4096", "full"]
BAG_DRAWS = 5
STAGES = ["ensembles", "pipeline_delta", "bag_subsampling", "h4"]


def r2(P):
    return e_isup(P)          # b1_common: temp_scale(P, 1) then round(E[ISUP]); identical to notebook decode_eisup at T = 1


def r1(P):
    return np.asarray(P).argmax(1)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def save(res):
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(jsonable(res), indent=1), encoding="utf-8")
    tmp.replace(OUT_JSON)


class Gates:
    def __init__(self, rows=None):
        self.rows = rows or []

    def check(self, name, got, want, tol):
        ok = bool(abs(float(got) - float(want)) <= tol)
        self.rows.append(dict(status="PASS" if ok else "FAIL", name=name, got=float(got), want=float(want), tol=tol))
        if not ok:
            print(f"GATE FAIL: {name}: got {got}, expected {want} (tol {tol})")
        return ok

    def flag(self, name, ok, detail=""):
        self.rows.append(dict(status="PASS" if ok else "FAIL", name=name, detail=str(detail)))
        if not ok:
            print(f"GATE FAIL: {name}: {detail}")
        return ok


def set_key(prot, seed, exp, fs=None):
    k = f"{prot}|{int(seed)}|{exp.replace('_bestHP', '')}"
    return k if fs is None else f"{k}|{fs}"


# ----------------------------------------------------------------------------------------------------------------------
# notebook printed numbers (gates)
# ----------------------------------------------------------------------------------------------------------------------
def notebook_printed():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    summ, benign = [], []
    rx_s = re.compile(r"^\s*(" + REPRO + "|" + PROV + r")\s+(nested|v20_submitted)\s+(\d+)\s+(\S+_bestHP)\s+(\d+)\s+(\d+)"
                      r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")
    rx_b = re.compile(r"^\s*(" + REPRO + r")\s+(nested|v20_submitted)\s+(\d+)\s+(\S+_bestHP)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        for o in c.get("outputs", []):
            t = o.get("text") or o.get("data", {}).get("text/plain", "")
            t = "".join(t) if isinstance(t, list) else t
            for line in t.splitlines():
                m = rx_s.match(line)
                if m:
                    g = m.groups()
                    summ.append(dict(fs=g[0], prot=g[1], seed=int(g[2]), exp=g[3], n_slides=int(g[4]), n_fold_models=int(g[5]),
                                     fold_argmax_mean=float(g[6]), fold_argmax_sd=float(g[7]), fold_eisup_mean=float(g[8]),
                                     fold_eisup_sd=float(g[9]), ens_argmax=float(g[10]), ens_eisup=float(g[11])))
                    continue
                m = rx_b.match(line)
                if m:
                    g = m.groups()
                    benign.append(dict(fs=g[0], prot=g[1], seed=int(g[2]), exp=g[3], n_benign=int(g[4]),
                                       isup0_argmax=int(g[5]), isup0_eisup=int(g[6])))
    return summ, benign


# ----------------------------------------------------------------------------------------------------------------------
# stage 1: ensembles, compositions, fold models
# ----------------------------------------------------------------------------------------------------------------------
def load_arrays(G, D):
    ids_c, ids_b, y_c = D["ids_c"], D["ids_b"], D["y_c"]
    pf = pd.read_csv(T_DIR / "per_fold_probs.csv")
    G.flag("per_fold_probs rows = 111,550", len(pf) == 111550, len(pf))
    P = pf[PCOLS].to_numpy(float)
    G.flag("all probabilities finite", bool(np.isfinite(P).all()), int((~np.isfinite(P)).sum()))
    G.check("max |row sum - 1|", float(np.abs(P.sum(1) - 1).max()), 0.0, 1e-4)
    G.flag("encoder column is UNI2-h only", set(pf["encoder"]) == {"UNI2-h"}, set(pf["encoder"]))
    dx_ids = set(pf.loc[pf.cohort == "DX", "slide_id"]); ts_ids = set(pf.loc[pf.cohort == "TS", "slide_id"])
    G.flag("DX slide ids identical to R1_01 / load_tcga() (426)", dx_ids == set(ids_c) and len(dx_ids) == 426, len(dx_ids ^ set(ids_c)))
    G.flag("TS slide ids identical to R1_01 / load_tcga() (118)", ts_ids == set(ids_b) and len(ts_ids) == 118, len(ts_ids ^ set(ids_b)))
    G.flag("TS rows only from the reproduced pipeline", set(pf.loc[pf.cohort == "TS", "feature_source"]) == {REPRO})
    pf["agg"] = pf["exp"].str.replace("_bestHP", "", regex=False)
    arr = {}
    for (prot, seed, agg, fs), g in pf.groupby(["protocol", "seed", "agg", "feature_source"]):
        Pc = np.zeros((5, 426, 6)); Pb = np.zeros((5, 118, 6)) if fs == REPRO else None
        G.flag(f"{prot}|{seed}|{agg}|{fs}: folds 0-4", sorted(g.fold.unique()) == [0, 1, 2, 3, 4])
        for k in range(5):
            gk = g[g.fold == k]
            dc = gk[gk.cohort == "DX"].set_index("slide_id")
            assert len(dc) == 426 and dc.index.is_unique, (prot, seed, agg, fs, k, len(dc))
            Pc[k] = dc.loc[ids_c, PCOLS].to_numpy(float)
            assert np.array_equal(dc.loc[ids_c, "label"].to_numpy(int), y_c), "DX labels differ from load_tcga()"
            if fs == REPRO:
                db = gk[gk.cohort == "TS"].set_index("slide_id")
                assert len(db) == 118 and db.index.is_unique
                Pb[k] = db.loc[ids_b, PCOLS].to_numpy(float)
                assert (db["label"] == 0).all()
        arr[(prot, int(seed), agg, fs)] = (Pc, Pb)
    # bag sizes (n_patches) per slide and source
    npat = {}
    for (fs, coh), g in pf.groupby(["feature_source", "cohort"]):
        s = g.groupby("slide_id")["n_patches"].agg(["min", "max"])
        G.flag(f"n_patches constant per slide ({fs}, {coh})", bool((s["min"] == s["max"]).all()))
        v = s["min"].to_numpy(float)
        npat[f"{fs}|{coh}"] = dict(n=len(v), median=float(np.median(v)), mean=float(v.mean()), q25=float(np.percentile(v, 25)),
                                   q75=float(np.percentile(v, 75)), min=float(v.min()), max=float(v.max()))
    G.flag("TCGA patient count (cancer) sanity", len(set(D["pat_c"])) > 0)
    return arr, npat


def stage_ensembles(res, G, D, arr):
    y_c, y_b, y_f = D["y_c"], D["y_b"], D["y_f"]
    r20_idx = [np.random.default_rng(s).choice(len(y_b), 20, replace=False) for s in range(1, 21)]
    rng = np.random.default_rng(42)
    sl_c = [rng.integers(0, len(y_c), len(y_c)) for _ in range(B)]
    sl_f = [rng.integers(0, len(y_f), len(y_f)) for _ in range(B)]
    cl_c = cluster_index_lists(D["pat_c"], B, rng)
    cl_f = cluster_index_lists(D["pat_f"], B, rng)
    draws = [rng.choice(len(y_b), 20, replace=False) for _ in range(B)]

    def composition(pc, pb):
        out = dict(cancer_only=dict(n=426, qwk=qwk(y_c, pc), slide_ci=pct_ci([qwk(y_c[i], pc[i]) for i in sl_c]),
                                    patient_ci=pct_ci([qwk(y_c[i], pc[i]) for i in cl_c])))
        if pb is None:
            out.update(matched20=None, full=None, benign_isup0=None)
            return out
        pfull = np.concatenate([pc, pb])
        m20 = np.array([qwk(np.concatenate([y_c, y_b[i]]), np.concatenate([pc, pb[i]])) for i in r20_idx])

        def m20_boot(idx_c):
            return pct_ci([qwk(np.concatenate([y_c[ic], np.zeros(20, int)]), np.concatenate([pc[ic], pb[dr]])) for ic, dr in zip(idx_c, draws)])
        out.update(matched20=dict(n=446, mean=float(m20.mean()), sd1=float(m20.std(ddof=1)), values=m20.tolist(),
                                  slide_ci=m20_boot(sl_c), patient_ci=m20_boot(cl_c)),
                   full=dict(n=544, qwk=qwk(y_f, pfull), slide_ci=pct_ci([qwk(y_f[i], pfull[i]) for i in sl_f]),
                             patient_ci=pct_ci([qwk(y_f[i], pfull[i]) for i in cl_f])),
                   benign_isup0=int((pb == 0).sum()))
        return out

    done = res.setdefault("configs", {})
    for (prot, seed, agg, fs), (Pc, Pb) in sorted(arr.items()):
        key = set_key(prot, seed, agg, fs)
        if key in done:
            continue
        Ec = Pc.mean(0); Eb = Pb.mean(0) if Pb is not None else None
        out = dict(protocol=prot, seed=seed, aggregator=agg, feature_source=fs,
                   R1=composition(r1(Ec), r1(Eb) if Eb is not None else None),
                   R2=composition(r2(Ec), r2(Eb) if Eb is not None else None))
        fm = dict(cancer_R1=[qwk(y_c, r1(Pc[k])) for k in range(5)], cancer_R2=[qwk(y_c, r2(Pc[k])) for k in range(5)])
        if Pb is not None:
            fm["full_R2"] = [qwk(y_f, np.concatenate([r2(Pc[k]), r2(Pb[k])])) for k in range(5)]
            fm["full_R1"] = [qwk(y_f, np.concatenate([r1(Pc[k]), r1(Pb[k])])) for k in range(5)]
            fm["matched20_R2_mean_over_draws"] = [float(np.mean([qwk(np.concatenate([y_c, y_b[i]]), np.concatenate([r2(Pc[k]), r2(Pb[k])[i]]))
                                                                for i in r20_idx])) for k in range(5)]
        out["fold_models"] = {k: dict(values=v, mean=float(np.mean(v)), sd1=float(np.std(v, ddof=1))) for k, v in fm.items()}
        err = r2(Ec) - y_c; err1 = r1(Ec) - y_c
        out["signed_error"] = dict(mean_R2=float(err.mean()), mean_R1=float(err1.mean()), frac_over=float((err > 0).mean()),
                                   frac_under=float((err < 0).mean()), frac_abs_ge2=float((np.abs(err) >= 2).mean()),
                                   pred_isup5_frac=float((r2(Ec) == 5).mean()))
        if Eb is not None:
            out["benign_isup0_R1"] = int((r1(Eb) == 0).sum())
        done[key] = out
        save(res)
        print(f"ensembles: {key} R2 cancer {out['R2']['cancer_only']['qwk']:.4f}")

    # gates against the notebook's printed tables
    summ, benign = notebook_printed()
    G.flag("notebook printed summary rows parsed (23 x 2 sources = 46)", len(summ) == 46, len(summ))
    G.flag("notebook printed benign rows parsed (23)", len(benign) == 23, len(benign))
    tol = 5e-5 + 1e-12
    for s in summ:
        c = done[set_key(s["prot"], s["seed"], s["exp"], s["fs"])]
        nm = f"{s['fs']}|{s['prot']}|{s['seed']}|{s['exp']}"
        for col, got in [("ens_eisup", c["R2"]["cancer_only"]["qwk"]), ("ens_argmax", c["R1"]["cancer_only"]["qwk"]),
                         ("fold_eisup_mean", c["fold_models"]["cancer_R2"]["mean"]), ("fold_eisup_sd", c["fold_models"]["cancer_R2"]["sd1"]),
                         ("fold_argmax_mean", c["fold_models"]["cancer_R1"]["mean"]), ("fold_argmax_sd", c["fold_models"]["cancer_R1"]["sd1"])]:
            G.check(f"notebook printed {col} {nm}", got, s[col], tol)
    for b in benign:
        c = done[set_key(b["prot"], b["seed"], b["exp"], b["fs"])]
        nm = f"{b['prot']}|{b['seed']}|{b['exp']}"
        G.check(f"notebook printed benign isup0_eisup {nm}", c["R2"]["benign_isup0"], b["isup0_eisup"], 0)
        G.check(f"notebook printed benign isup0_argmax {nm}", c["benign_isup0_R1"], b["isup0_argmax"], 0)
    res["stage_done"]["ensembles"] = True
    res["_resamples"] = dict(note="slide resamples rng(42) in r1_01 order; regenerated on demand, not stored")
    save(res)
    return sl_c


# ----------------------------------------------------------------------------------------------------------------------
# stage 2: pipeline sensitivity (reproduced minus provider archive, same checkpoints, same 426 slides)
# ----------------------------------------------------------------------------------------------------------------------
def slide_resamples(D):
    y_c = D["y_c"]
    rng = np.random.default_rng(42)
    return [rng.integers(0, len(y_c), len(y_c)) for _ in range(B)]        # first block of r1_01's resamples = sl_c


def stage_pipeline_delta(res, D, arr):
    y_c = D["y_c"]
    sl_c = slide_resamples(D)
    out = res.setdefault("pipeline_delta", {"models": {}})
    for (prot, seed, agg, fs), (Pc, _) in sorted(arr.items()):
        if fs != REPRO:
            continue
        key = set_key(prot, seed, agg)
        if key in out["models"]:
            continue
        Er, Ep = Pc.mean(0), arr[(prot, seed, agg, PROV)][0].mean(0)
        m = {}
        for rule, dec in (("R2", r2), ("R1", r1)):
            pr, pp = dec(Er), dec(Ep)
            d = qwk(y_c, pr) - qwk(y_c, pp)
            boot = [qwk(y_c[i], pr[i]) - qwk(y_c[i], pp[i]) for i in sl_c]
            fmd = [qwk(y_c, dec(Pc[k])) - qwk(y_c, dec(arr[(prot, seed, agg, PROV)][0][k])) for k in range(5)]
            m[rule] = dict(qwk_reproduced=qwk(y_c, pr), qwk_provider=qwk(y_c, pp), delta=d, paired_slide_ci=pct_ci(boot),
                           frac_boot_le0=float(np.mean(np.array(boot) <= 0)), agreement=float((pr == pp).mean()),
                           within1=float((np.abs(pr - pp) <= 1).mean()), mean_grade_diff=float((pr - pp).mean()),
                           kappa_between_sources=qwk(pr, pp), fold_model_delta=dict(values=fmd, mean=float(np.mean(fmd)), sd1=float(np.std(fmd, ddof=1))))
        out["models"][key] = m
        save(res)
        print(f"pipeline delta {key}: R2 {m['R2']['delta']:+.4f} {m['R2']['paired_slide_ci']}")
    # summaries
    def summ(keys, rule):
        v = np.array([out["models"][k][rule]["delta"] for k in keys])
        ex0 = [k for k in keys if (out["models"][k][rule]["paired_slide_ci"][0] > 0 or out["models"][k][rule]["paired_slide_ci"][1] < 0)]
        return dict(keys=keys, n=len(keys), mean=float(v.mean()), sd1=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()),
                    n_positive=int((v > 0).sum()), ci_excludes_0=ex0,
                    agreement_mean=float(np.mean([out["models"][k][rule]["agreement"] for k in keys])),
                    agreement_min=float(np.min([out["models"][k][rule]["agreement"] for k in keys])),
                    agreement_max=float(np.max([out["models"][k][rule]["agreement"] for k in keys])))
    prim = [set_key("v20_submitted", 42, a) for a in AGG if a != "ABMIL"] + [set_key("nested", 42, "ABMIL")]
    allk = sorted(out["models"])
    out["summary"] = {f"{name}_{rule}": summ(keys, rule) for name, keys in (("primary_six", prim), ("all_23", allk),
                                                                           ("nested_18", [k for k in allk if k.startswith("nested")]))
                      for rule in ("R2", "R1")}
    res["stage_done"]["pipeline_delta"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# stage 3: bag subsampling
# ----------------------------------------------------------------------------------------------------------------------
def load_bag_ensembles(path):
    """Chunked: sum fold probabilities per (protocol, seed, exp, target_n, draw, slide); returns the ensemble frame."""
    use = ["protocol", "seed", "exp", "fold", "slide_id", "label", "target_n", "n_used", "draw", "capped"] + PCOLS
    parts = []
    for ch in pd.read_csv(path, usecols=use, chunksize=300_000, dtype={"target_n": str, "capped": str}):
        ch["capped"] = ch["capped"].isin(["True", "true", "1"])
        ch["dup"] = 1
        g = ch.groupby(["protocol", "seed", "exp", "target_n", "draw", "slide_id"], sort=False).agg(
            **{c: (c, "sum") for c in PCOLS}, n_folds=("fold", "count"), n_unique_folds=("fold", "nunique"),
            label=("label", "first"), n_used=("n_used", "first"), capped=("capped", "first"))
        parts.append(g)
        print(f"  {path.name}: chunk of {len(ch):,} rows -> {len(g):,} groups")
        del ch
    g = pd.concat(parts)
    del parts
    g = g.groupby(level=[0, 1, 2, 3, 4, 5], sort=False).agg(
        **{c: (c, "sum") for c in PCOLS}, n_folds=("n_folds", "sum"), n_unique_folds=("n_unique_folds", "sum"),
        label=("label", "first"), n_used=("n_used", "first"), capped=("capped", "first"))
    g = g.reset_index()
    g[PCOLS] = g[PCOLS].to_numpy(float) / g[["n_folds"]].to_numpy(float)
    return g


def draw_frames(g):
    """yield (protocol, seed, exp, target_n, draw, frame) with the notebook's capped-bag rule"""
    for (prot, seed, exp, tn), h in g.groupby(["protocol", "seed", "exp", "target_n"]):
        for dr in range(BAG_DRAWS):
            hd = h[h["draw"] == dr]
            if dr > 0:
                hd = pd.concat([hd, h[(h["draw"] == 0) & h["capped"]]])
            hd = hd.drop_duplicates("slide_id", keep="first").set_index("slide_id")
            yield prot, int(seed), exp, tn, dr, hd


def stage_bag(res, G, D):
    out = res.setdefault("bag_subsampling", {"per_draw": {}, "summary": {}})
    store = {}
    for fs, coh in ((PROV, "DX"), (REPRO, "DX"), (REPRO, "TS")):
        path = T_DIR / "bag_subsampling" / f"bag_probs__{fs}__{coh}.csv"
        print(f"bag: reading {path.name}")
        g = load_bag_ensembles(path)
        G.flag(f"bag {fs} {coh}: every (slide, size, draw) has 5 distinct fold models", bool((g["n_folds"] == 5).all() and (g["n_unique_folds"] == 5).all()),
               int((g["n_folds"] != 5).sum()))
        ids = D["ids_c"] if coh == "DX" else D["ids_b"]
        for prot, seed, exp, tn, dr, hd in draw_frames(g):
            assert len(hd) == len(ids) and set(hd.index) == set(ids), (fs, coh, prot, seed, exp, tn, dr, len(hd))
            hd = hd.loc[ids]
            store[(fs, coh, prot, seed, exp.replace("_bestHP", ""), tn, dr)] = (hd[PCOLS].to_numpy(float), hd["label"].to_numpy(int),
                                                                              float(hd["n_used"].median()))
        del g
    y_c = D["y_c"]
    keys = sorted({(fs, prot, seed, agg) for (fs, coh, prot, seed, agg, tn, dr) in store if coh == "DX"})
    for fs, prot, seed, agg in keys:
        for tn in BAG_SIZES:
            rows = []
            for dr in range(BAG_DRAWS):
                Pc, yc, med = store[(fs, "DX", prot, seed, agg, tn, dr)]
                assert np.array_equal(yc, y_c)
                pc2, pc1 = r2(Pc), r1(Pc)
                row = dict(draw=dr, cancer_qwk_R1=qwk(y_c, pc1), cancer_qwk_R2=qwk(y_c, pc2), cancer_signed_error_R1=float((pc1 - y_c).mean()),
                           cancer_signed_error_R2=float((pc2 - y_c).mean()), cancer_median_n_used=med)
                if fs == REPRO:
                    Pb, yb, medb = store[(REPRO, "TS", prot, seed, agg, tn, dr)]
                    pb2, pb1 = r2(Pb), r1(Pb)
                    row.update(full_qwk_R2=qwk(np.concatenate([y_c, yb]), np.concatenate([pc2, pb2])), benign_isup0_R2=int((pb2 == 0).sum()),
                               benign_isup0_R1=int((pb1 == 0).sum()), benign_median_n_used=medb)
                rows.append(row)
            df = pd.DataFrame(rows)
            k = f"{prot}|{seed}|{agg}|{fs}|{tn}"
            out["per_draw"][k] = rows
            out["summary"][k] = {f"{c}_{s}": float(getattr(df[c], s)(ddof=1) if s == "std" else df[c].mean())
                                 for c in df.columns if c != "draw" for s in ("mean", "std")}
    # gates against the notebook summary CSVs (full precision)
    n_ok = n = 0
    for fs, coh in ((PROV, "DX"), (REPRO, "DX"), (REPRO, "TS")):
        s = pd.read_csv(T_DIR / "bag_subsampling" / f"summary__{fs}__{coh}.csv", dtype={"target_n": str})
        for r in s.itertuples():
            k = f"{r.protocol}|{int(r.seed)}|{r.exp.replace('_bestHP', '')}|{REPRO if coh == 'TS' else fs}|{r.target_n}"
            sm = out["summary"][k]
            if coh == "DX":
                pairs = [("eisup_mean", sm["cancer_qwk_R2_mean"], r.eisup_mean), ("eisup_sd", sm["cancer_qwk_R2_std"], r.eisup_sd),
                         ("argmax_mean", sm["cancer_qwk_R1_mean"], r.argmax_mean), ("argmax_sd", sm["cancer_qwk_R1_std"], r.argmax_sd)]
            else:
                pairs = [("frac_isup0 eisup_mean", sm["benign_isup0_R2_mean"] / 118, r.eisup_mean), ("frac_isup0 eisup_sd", sm["benign_isup0_R2_std"] / 118, r.eisup_sd),
                         ("frac_isup0 argmax_mean", sm["benign_isup0_R1_mean"] / 118, r.argmax_mean), ("frac_isup0 argmax_sd", sm["benign_isup0_R1_std"] / 118, r.argmax_sd)]
            for nm, got, want in pairs:
                n += 1
                n_ok += G.check(f"bag summary CSV {fs} {coh} {k} {nm}", got, want, 1e-6)
    out["gate_summary_csv"] = dict(n_checked=n, n_pass=n_ok)
    res["stage_done"]["bag_subsampling"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# stage 4: H4 cells
# ----------------------------------------------------------------------------------------------------------------------
def perm_p_tau(x, y, n_perm=200_000, seed=20261030):
    rng = np.random.default_rng(seed)
    t0 = stats.kendalltau(x, y).statistic
    ge = ab = 0
    for _ in range(n_perm // 1000):
        Y = np.array([rng.permutation(y) for _ in range(1000)])
        t = np.array([stats.kendalltau(x, yy).statistic for yy in Y])
        ge += int((t >= t0 - 1e-12).sum()); ab += int((np.abs(t) >= abs(t0) - 1e-12).sum())
    return dict(one_sided_greater=(ge + 1) / (n_perm + 1), two_sided=(ab + 1) / (n_perm + 1), n_perm=n_perm)


def stage_h4(res):
    r101 = json.loads((ANALYSIS / "r1_01_results.json").read_text(encoding="utf-8"))["rank_comparison_uni"]
    assert r101["aggregators"] == AGG
    ms = json.loads((ANALYSIS / "multiseed_tables_final_2026-11-02.json").read_text(encoding="utf-8"))["cells"]
    panda = {(e, a): ms[f"{e}|{a}"]["mean"] for e in ("UNI", "UNI2-h") for a in AGG}
    panda_seed = {(e, a, s): ms[f"{e}|{a}"]["seed_means"][str(s)] for e in ("UNI", "UNI2-h") for a in AGG for s in (42, 43, 44)}
    C = res["configs"]
    uni = {a: r101["tcga_cancer_R2"][i] for i, a in enumerate(AGG)}

    def cell(prot, seed, a, fs=REPRO):
        return C[set_key(prot, seed, a, fs)]["R2"]["cancer_only"]["qwk"]
    prim = {a: (cell("nested", 42, a) if a == "ABMIL" else cell("v20_submitted", 42, a)) for a in AGG}
    prim_prov = {a: (cell("nested", 42, a, PROV) if a == "ABMIL" else cell("v20_submitted", 42, a, PROV)) for a in AGG}
    sens = {s: {a: cell("nested", s, a) for a in AGG} for s in (42, 43, 44)}
    sens_mean = {a: float(np.mean([sens[s][a] for s in (42, 43, 44)])) for a in AGG}
    rows = []
    for a in AGG:
        rows.append(dict(pairing="primary", encoder="UNI", aggregator=a, seed=42, qwk=uni[a], source="r1_01 rank_comparison_uni.tcga_cancer_R2 (seed-42 v20 checkpoints)"))
    for a in AGG:
        rows.append(dict(pairing="primary", encoder="UNI2-h", aggregator=a, seed=42, qwk=prim[a],
                         source=("nested seed 42 (v20 UNI2-h ABMIL checkpoints partly lost, E15)" if a == "ABMIL" else "v20_submitted seed 42") + ", reproduced pipeline"))
    for a in AGG:
        rows.append(dict(pairing="sensitivity", encoder="UNI", aggregator=a, seed=42, qwk=uni[a], source="r1_01 (no nested UNI v1 TCGA evaluation yet: R1_08)"))
    for s in (42, 43, 44):
        for a in AGG:
            rows.append(dict(pairing="sensitivity", encoder="UNI2-h", aggregator=a, seed=s, qwk=sens[s][a], source=f"nested seed {s}, reproduced pipeline"))
    pd.DataFrame(rows).to_csv(ANALYSIS / "h4_tcga_cells.csv", index=False)
    # the multiseed script keeps the LAST row per (encoder, aggregator): one row per cell per file
    pd.DataFrame([dict(encoder="UNI", aggregator=a, seed=42, qwk=uni[a]) for a in AGG] +
                 [dict(encoder="UNI2-h", aggregator=a, seed=42, qwk=prim[a]) for a in AGG]).to_csv(ANALYSIS / "h4_tcga_cells_primary.csv", index=False)
    pd.DataFrame([dict(encoder="UNI", aggregator=a, seed=42, qwk=uni[a]) for a in AGG] +
                 [dict(encoder="UNI2-h", aggregator=a, seed="mean_42_43_44", qwk=sens_mean[a]) for a in AGG]).to_csv(ANALYSIS / "h4_tcga_cells_sensitivity.csv", index=False)
    P = np.array([panda[("UNI", a)] for a in AGG] + [panda[("UNI2-h", a)] for a in AGG])

    def tau(T, Pv=P, perm=True):
        k = stats.kendalltau(Pv, T)
        o = dict(tau=float(k.statistic), p_scipy_two_sided=float(k.pvalue), tcga=list(map(float, T)), panda=list(map(float, Pv)),
                 panda_rank=(np.argsort(-Pv).argsort() + 1).tolist(), tcga_rank=(np.argsort(-np.asarray(T)).argsort() + 1).tolist())
        if perm:
            o["permutation"] = perm_p_tau(Pv, np.asarray(T))
        return o
    T_prim = np.array([uni[a] for a in AGG] + [prim[a] for a in AGG])
    T_sens = np.array([uni[a] for a in AGG] + [sens_mean[a] for a in AGG])
    h4 = dict(cells_order=[f"UNI|{a}" for a in AGG] + [f"UNI2-h|{a}" for a in AGG],
              panda_source="multiseed_tables_final_2026-11-02.json cells[*].mean (nested, mean over seeds 42-44 of the fold-mean QWK)",
              primary=tau(T_prim), sensitivity_seed_mean=tau(T_sens),
              sensitivity_per_seed={str(s): tau(np.array([uni[a] for a in AGG] + [sens[s][a] for a in AGG]), perm=False) for s in (42, 43, 44)},
              sensitivity_per_seed_matched_panda={str(s): tau(np.array([uni[a] for a in AGG] + [sens[s][a] for a in AGG]),
                                                              np.array([panda_seed[("UNI", a, s)] for a in AGG] + [panda_seed[("UNI2-h", a, s)] for a in AGG]), perm=False)
                                                  for s in (42, 43, 44)},
              exploratory_primary_checkpoints_provider_archive=tau(np.array([uni[a] for a in AGG] + [prim_prov[a] for a in AGG]), perm=False),
              within_uni2h_primary=dict(zip(["tau", "p"], map(float, stats.kendalltau([panda[("UNI2-h", a)] for a in AGG], [prim[a] for a in AGG])))),
              within_uni2h_seed_mean=dict(zip(["tau", "p"], map(float, stats.kendalltau([panda[("UNI2-h", a)] for a in AGG], [sens_mean[a] for a in AGG])))),
              uni2h_cells_primary=prim, uni2h_cells_seed_mean=sens_mean, uni2h_cells_per_seed=sens, uni_cells=uni)
    res["h4"] = h4
    res["stage_done"]["h4"] = True
    save(res)


# ----------------------------------------------------------------------------------------------------------------------
# report, LaTeX fragments
# ----------------------------------------------------------------------------------------------------------------------
def f4(x):
    return f"{x:.4f}"


def ci3(c):
    return f"{{\\scriptsize $[{c[0]:.3f},\\,{c[1]:.3f}]$}}"


def write_tables(res):
    C = res["configs"]
    lines = ["% SOURCE (UNI2-h rows): revision_R1/analysis/r1_05_tcga_uni2h_all_configs.py -> r1_05_results.json configs[<protocol>|<seed>|<agg>|<source>].R2"
             " (R1_05 outputs, run_info_2026-11-02T234024Z, fp32 forward; rule R2, five-fold ensemble; slide-bootstrap B = 2000, rng(42) as R1_01).",
             "% Rows: v20_submitted seed-42 checkpoints for five configurations; ABMIL = nested seed 42 (footnote e). Replaces the two UNI2-h placeholder rows."]
    first = True
    for a in AGG:
        k = set_key("nested", 42, a, REPRO) if a == "ABMIL" else set_key("v20_submitted", 42, a, REPRO)
        c = C[k]["R2"]
        lab = a + ("$^{e}$" if a == "ABMIL" else "")
        lead = "UNI2-h$^{c}$" if first else ""
        first = False
        lines.append(f"{lead:<13s}& {lab:<17s} & {f4(c['cancer_only']['qwk'])} & ${f4(c['matched20']['mean'])} \\pm {f4(c['matched20']['sd1'])}$ & {f4(c['full']['qwk'])} \\\\")
        lines.append(f"{'':<13s}& {'':<17s} & {ci3(c['cancer_only']['slide_ci'])} & {ci3(c['matched20']['slide_ci'])} & {ci3(c['full']['slide_ci'])} \\\\")
    first = True
    for a in AGG:
        k = set_key("nested", 42, a, PROV) if a == "ABMIL" else set_key("v20_submitted", 42, a, PROV)
        c = C[k]["R2"]
        lab = a + ("$^{e}$" if a == "ABMIL" else "")
        lead = "UNI2-h$^{d}$" if first else ""
        first = False
        lines.append(f"{lead:<13s}& {lab:<17s} & {f4(c['cancer_only']['qwk'])} & n/a & n/a \\\\")
        lines.append(f"{'':<13s}& {'':<17s} & {ci3(c['cancer_only']['slide_ci'])} & & \\\\")
    lines.append("% Footnote e (add to the table notes): $^{e}$~The seed-42 UNI2-h ABMIL checkpoints of the submitted protocol were partly lost (one of five fold models on Drive); this row uses the five nested-protocol fold models of seed~42.")
    (TABLES / "tab_external_uni2h_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # three-seed nested table
    L = ["% SOURCE: revision_R1/analysis/r1_05_tcga_uni2h_all_configs.py -> r1_05_results.json configs[nested|<seed>|<agg>|reproduced_clam_pipeline].R2.cancer_only.qwk",
         "% and configs[...|provider_trident_archive] for the last column block; mean and SD (ddof = 1) over the three seeds.",
         "\\begin{table}[!tbp]", "\\centering",
         "\\caption{Zero-shot QWK of the UNI2-h configurations trained with the nested protocol on TCGA-PRAD cancer slides ($n = 426$; rule R2, five-fold softmax-average ensemble) for seeds 42, 43 and 44, with the mean and SD over the three seeds. Primary feature source: features extracted with the reproduced training-side pipeline; last column: the same checkpoints on the provider's pre-computed TCGA-PRAD features (mean $\\pm$ SD over seeds).}",
         "\\label{tab:external-uni2h-nested}", "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
         "Aggregator & Seed 42 & Seed 43 & Seed 44 & Mean $\\pm$ SD & Provider archive \\\\", "\\midrule"]
    for a in AGG:
        v = [C[set_key("nested", s, a, REPRO)]["R2"]["cancer_only"]["qwk"] for s in (42, 43, 44)]
        w = [C[set_key("nested", s, a, PROV)]["R2"]["cancer_only"]["qwk"] for s in (42, 43, 44)]
        L.append(f"{a} & {f4(v[0])} & {f4(v[1])} & {f4(v[2])} & ${f4(np.mean(v))} \\pm {f4(np.std(v, ddof=1))}$ & ${f4(np.mean(w))} \\pm {f4(np.std(w, ddof=1))}$ \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TABLES / "tab_external_uni2h_nested.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_report(res, G):
    C, rep = res["configs"], []
    say = rep.append
    say("# R1_05: TCGA-PRAD zero-shot evaluation of the UNI2-h configurations (two feature sources)\n")
    fails = [g for g in G.rows if g["status"] == "FAIL"]
    say(f"## Gates: {len(G.rows) - len(fails)} / {len(G.rows)} PASS" + ("" if not fails else f"; FAILED: {[g['name'] for g in fails]}"))
    nbp = [g for g in G.rows if g["name"].startswith("notebook printed") and "got" in g]
    bg = [g for g in G.rows if g["name"].startswith("bag summary CSV") and "got" in g]
    say(f"- notebook printed numbers reproduced: {sum(g['status'] == 'PASS' for g in nbp)} / {len(nbp)} (printed with 4 decimals: tolerance 5e-5; max |diff| "
        f"{max(abs(g['got'] - g['want']) for g in nbp):.2e})")
    say(f"- notebook bag summary CSVs reproduced at 1e-6: {sum(g['status'] == 'PASS' for g in bg)} / {len(bg)} (max |diff| {max(abs(g['got'] - g['want']) for g in bg):.2e})")
    for g in G.rows:
        if not (g["name"].startswith(("notebook printed", "bag summary CSV")) and "got" in g) and not g["name"].endswith("folds 0-4"):
            say(f"- {g['status']}: {g['name']}" + (f": {g['got']:.3g}" if "got" in g else (f" ({g['detail']})" if g.get('detail') else "")))
    say("\n## Bag size (n_patches per slide; median [IQR])")
    for k, v in res["n_patches"].items():
        say(f"- {k}: n = {v['n']}, median {v['median']:.0f} [{v['q25']:.0f}, {v['q75']:.0f}], mean {v['mean']:.0f}, range {v['min']:.0f} to {v['max']:.0f}")
    for title, prot, seeds in (("v20_submitted seed 42 (published protocol) and nested seeds 42/43/44", None, None),):
        say(f"\n## Ensemble QWK, rule R2 (CIs: slide bootstrap [patient-cluster bootstrap]); {title}")
    say("| model set | source | cancer-only (426) | matched-20 (446) mean +/- SD | full (544) | benign -> ISUP 0 (R2 / R1) | fold-model cancer R2 mean +/- SD | R1 cancer | mean signed error R2 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for k in sorted(C, key=lambda k: (k.split("|")[3], k.split("|")[0] != "v20_submitted", k.split("|")[1], AGG.index(k.split("|")[2]))):
        c = C[k]; R = c["R2"]; fm = c["fold_models"]["cancer_R2"]
        co = f"{R['cancer_only']['qwk']:.4f} [{R['cancer_only']['slide_ci'][0]:.3f}, {R['cancer_only']['slide_ci'][1]:.3f}] [{R['cancer_only']['patient_ci'][0]:.3f}, {R['cancer_only']['patient_ci'][1]:.3f}]"
        if R["matched20"]:
            m20 = f"{R['matched20']['mean']:.4f} +/- {R['matched20']['sd1']:.4f} [{R['matched20']['slide_ci'][0]:.3f}, {R['matched20']['slide_ci'][1]:.3f}]"
            fu = f"{R['full']['qwk']:.4f} [{R['full']['slide_ci'][0]:.3f}, {R['full']['slide_ci'][1]:.3f}] [{R['full']['patient_ci'][0]:.3f}, {R['full']['patient_ci'][1]:.3f}]"
            bn = f"{R['benign_isup0']} / {c['benign_isup0_R1']}"
        else:
            m20 = fu = bn = "n/a"
        say(f"| {c['protocol']} s{c['seed']} {c['aggregator']} | {'reproduced' if c['feature_source'] == REPRO else 'provider'} | {co} | {m20} | {fu} | {bn} | "
            f"{fm['mean']:.4f} +/- {fm['sd1']:.4f} | {c['R1']['cancer_only']['qwk']:.4f} | {c['signed_error']['mean_R2']:+.3f} |")
    say("\n## Three-seed nested summary (cancer-only R2 ensemble; mean +/- SD over seeds)")
    say("| aggregator | reproduced s42 / s43 / s44 | mean +/- SD | provider mean +/- SD |")
    say("|---|---|---|---|")
    for a in AGG:
        v = [C[set_key("nested", s, a, REPRO)]["R2"]["cancer_only"]["qwk"] for s in (42, 43, 44)]
        w = [C[set_key("nested", s, a, PROV)]["R2"]["cancer_only"]["qwk"] for s in (42, 43, 44)]
        say(f"| {a} | {v[0]:.4f} / {v[1]:.4f} / {v[2]:.4f} | {np.mean(v):.4f} +/- {np.std(v, ddof=1):.4f} | {np.mean(w):.4f} +/- {np.std(w, ddof=1):.4f} |")
    pdlt = res["pipeline_delta"]
    say("\n## Pipeline sensitivity: QWK(reproduced) - QWK(provider archive), same checkpoints, same 426 cancer slides (paired slide bootstrap)")
    say("| model set | R2 reproduced | R2 provider | delta R2 [95% CI] | grade agreement R2 | within 1 | delta R1 [95% CI] | fold-model delta R2 mean +/- SD |")
    say("|---|---|---|---|---|---|---|---|")
    for k in sorted(pdlt["models"], key=lambda k: (k.split("|")[0] != "v20_submitted", k.split("|")[1], AGG.index(k.split("|")[2]))):
        m = pdlt["models"][k]; a2, a1 = m["R2"], m["R1"]
        say(f"| {k} | {a2['qwk_reproduced']:.4f} | {a2['qwk_provider']:.4f} | {a2['delta']:+.4f} [{a2['paired_slide_ci'][0]:+.3f}, {a2['paired_slide_ci'][1]:+.3f}] | "
            f"{a2['agreement']:.3f} | {a2['within1']:.3f} | {a1['delta']:+.4f} [{a1['paired_slide_ci'][0]:+.3f}, {a1['paired_slide_ci'][1]:+.3f}] | {a2['fold_model_delta']['mean']:+.4f} +/- {a2['fold_model_delta']['sd1']:.4f} |")
    for name, s in pdlt["summary"].items():
        say(f"- {name}: mean {s['mean']:+.4f} (SD {s['sd1']:.4f}), range {s['min']:+.4f} to {s['max']:+.4f}, positive {s['n_positive']} / {s['n']}, "
            f"CI excludes 0: {s['ci_excludes_0']}; grade agreement {s['agreement_min']:.3f} to {s['agreement_max']:.3f}")
    bag = res["bag_subsampling"]["summary"]
    for fs in (REPRO, PROV):
        say(f"\n## Bag subsampling, {fs} (cancer slides, R2, mean over 5 draws): QWK and mean signed error per bag size; primary model sets")
        say("| model set | " + " | ".join(BAG_SIZES) + " |")
        say("|---|" + "---|" * len(BAG_SIZES))
        for a in AGG:
            prot = "nested" if a == "ABMIL" else "v20_submitted"
            d = [bag[f"{prot}|42|{a}|{fs}|{tn}"] for tn in BAG_SIZES]
            say(f"| {prot} s42 {a} QWK | " + " | ".join(f"{x['cancer_qwk_R2_mean']:.3f}" for x in d) + " |")
            say(f"| {prot} s42 {a} signed error | " + " | ".join(f"{x['cancer_signed_error_R2_mean']:+.2f}" for x in d) + " |")
            if fs == REPRO:
                say(f"| {prot} s42 {a} full-cohort QWK | " + " | ".join(f"{x['full_qwk_R2_mean']:.3f}" for x in d) + " |")
                say(f"| {prot} s42 {a} benign ISUP 0 (R2) | " + " | ".join(f"{x['benign_isup0_R2_mean']:.1f}" for x in d) + " |")
        d = [bag[f"v20_submitted|42|RetNet|{fs}|{tn}"]["cancer_median_n_used_mean"] for tn in BAG_SIZES]
        say("| median bag used (cancer) | " + " | ".join(f"{x:.0f}" for x in d) + " |")
    h = res["h4"]
    say("\n## H4: Kendall tau between the 12 PANDA nested cell means and the 12 TCGA-PRAD cancer-only R2 ensemble values")
    for nm in ("primary", "sensitivity_seed_mean"):
        x = h[nm]
        say(f"- {nm}: tau = {x['tau']:+.4f}, scipy two-sided p = {x['p_scipy_two_sided']:.4f}, permutation p one-sided (tau > 0) = {x['permutation']['one_sided_greater']:.4f}, "
            f"two-sided = {x['permutation']['two_sided']:.4f}")
    for s, x in h["sensitivity_per_seed"].items():
        say(f"- sensitivity seed {s} (PANDA 3-seed means): tau = {x['tau']:+.4f} (p {x['p_scipy_two_sided']:.4f}); with seed-{s} PANDA means: tau = "
            f"{h['sensitivity_per_seed_matched_panda'][s]['tau']:+.4f} (p {h['sensitivity_per_seed_matched_panda'][s]['p_scipy_two_sided']:.4f})")
    x = h["exploratory_primary_checkpoints_provider_archive"]
    say(f"- exploratory (primary checkpoints, provider archive features): tau = {x['tau']:+.4f} (p {x['p_scipy_two_sided']:.4f})")
    say(f"- within UNI2-h only (6 cells): primary tau {h['within_uni2h_primary']['tau']:+.3f} (p {h['within_uni2h_primary']['p']:.3f}); seed-mean tau {h['within_uni2h_seed_mean']['tau']:+.3f} (p {h['within_uni2h_seed_mean']['p']:.3f})")
    say("| cell | PANDA mean | PANDA rank | TCGA primary | rank | TCGA seed-mean | rank |")
    say("|---|---|---|---|---|---|---|")
    for i, cname in enumerate(h["cells_order"]):
        say(f"| {cname} | {h['primary']['panda'][i]:.4f} | {h['primary']['panda_rank'][i]} | {h['primary']['tcga'][i]:.4f} | {h['primary']['tcga_rank'][i]} | "
            f"{h['sensitivity_seed_mean']['tcga'][i]:.4f} | {h['sensitivity_seed_mean']['tcga_rank'][i]} |")
    if "holm" in res:
        say("\n## Holm over H1-H4 (multiseed_analysis.py output)")
        for nm, v in res["holm"].items():
            say(f"- {nm}: {v}")
    OUT_MD.write_text("\n".join(rep) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", nargs="*", default=[])
    a = ap.parse_args()
    res = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    res.setdefault("stage_done", {})
    for s in a.force:
        res["stage_done"][s] = False
        if s == "ensembles":
            res.pop("configs", None)
        if s == "pipeline_delta":
            res.pop("pipeline_delta", None)
        if s == "bag_subsampling":
            res.pop("bag_subsampling", None)
    res["method"] = __doc__.split("Method:")[1].split("Gates:")[0].strip()
    res["B"] = B
    G = Gates()
    D = load_tcga()
    arr, npat = load_arrays(G, D)
    res["n_patches"] = npat
    run_info = json.loads((T_DIR / "run_info_2026-11-02T234024Z.json").read_text(encoding="utf-8"))
    b20 = json.loads((T_DIR / "gates" / "B20_feature_level.json").read_text(encoding="utf-8"))
    ck = json.loads((T_DIR / "gates" / "checkpoint_reproduction.json").read_text(encoding="utf-8"))
    res["provenance"] = dict(run_info=run_info, uni2h_hf_revision=b20.get("uni2h_revision"), extraction_variant=b20.get("selected"),
                             gate_B20_PASS=b20.get("PASS"), checkpoint_gate_PASS=ck.get("PASS"),
                             archive_url="https://huggingface.co/datasets/MahmoodLab/UNI2-h-features/resolve/main/TCGA/TCGA-PRAD.tar.gz")
    G.flag("gate B20 PASS (notebook JSON)", bool(b20.get("PASS")))
    G.flag("checkpoint reproduction gate PASS (notebook JSON)", bool(ck.get("PASS")))
    save(res)
    # stage 1 always re-runs its gates (cheap once configs exist)
    stage_ensembles(res, G, D, arr)
    if not res["stage_done"].get("pipeline_delta"):
        stage_pipeline_delta(res, D, arr)
    if not res["stage_done"].get("bag_subsampling"):
        stage_bag(res, G, D)
    else:
        G.rows += [g for g in res.get("gates", []) if g["name"].startswith(("bag summary CSV", "bag "))]
    if not res["stage_done"].get("h4"):
        stage_h4(res)
    holm_path = ANALYSIS / "r1_05_holm.json"
    if holm_path.exists():
        res["holm"] = json.loads(holm_path.read_text(encoding="utf-8"))
    res["gates"] = G.rows
    res["gates_failed"] = [g["name"] for g in G.rows if g["status"] == "FAIL"]
    save(res)
    write_tables(res)
    write_report(res, G)
    print(f"wrote {OUT_JSON.name}, {OUT_MD.name}; gates failed: {len(res['gates_failed'])}")
    sys.exit(1 if res["gates_failed"] else 0)


if __name__ == "__main__":
    main()
