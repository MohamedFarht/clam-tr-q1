"""b1_common.py -- shared loaders, metric definitions and LaTeX helpers for the B1 revision analyses
(NCA major revision NCAA-D-26-03151, 2026-10-30).

Every definition that produces a reported number is taken from an existing, already-gated source so that the B1
numbers are directly comparable with the independent audit and with the submitted paper:

* loaders, patient-id parsing (first three '-' segments), site parsing (second segment), patient aggregation
  (patient softmax = mean of the slide softmax vectors at T = 1; patient label = modal slide label), E[ISUP] decoding,
  the temperature transform on log-probabilities, the ECE definition (10 equal-width bins on the top-1 confidence,
  intervals (lo, hi], count-weighted, accuracy = argmax correct) and the 5-fold stratified patient CV used to fit the
  R5/R6 temperatures: analysis/independent_audit/ia02_tcga_external_analysis.py;
* the Brier score: papers/NCA 2026/q1_code_snapshot/scripts/q1_fig7_reliability_diagram.py::brier_multiclass, i.e.
  sum over the six classes of the one-vs-rest squared error, averaged over slides (the standard multi-class Brier
  score, range 0-2; the paper's caption calls it "macro one-vs-rest", which is 6x the class-averaged value);
* QWK: sklearn.metrics.cohen_kappa_score(weights='quadratic', labels=0..5) everywhere (no hand-rolled kappa).

Scripts import this module with an explicit sys.path insert because they are run with `python -I` (isolated mode
does not put the script directory on sys.path).
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

TCGA_DIR = Path("G:/My Drive/CLAM_TR_Results/TCGA_PRAD")
PANDA_DIR = Path("G:/My Drive/CLAM_TR_Results/v20_fullscale")
ANALYSIS = Path(__file__).resolve().parent
REV = ANALYSIS.parent
TABLES = REV / "manuscript" / "tables"
FIGS = REV / "manuscript" / "figures_new"
IA = ANALYSIS / "independent_audit"
LABELS = list(range(6))
CLS = np.arange(6)
EPS = 1e-10                      # probability floor applied before taking logs (ia02 and the paper)
ENC = ["UNI", "UNI2-h"]
AGG = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
K = 5
NB = float(np.sqrt(1 / K + 1 / 4))  # Nadeau-Bengio inflation for 5-fold CV (n_test / n_train = 1/4)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------------
def qwk(y, p):
    return float(cohen_kappa_score(y, p, weights="quadratic", labels=LABELS))


def temp_scale(P, T_=1.0):
    """ia02 verbatim: softmax(log(clip(P)) / T)."""
    z = np.log(np.clip(P, EPS, 1)) / T_
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def e_isup(P, T_=1.0):
    """ia02 verbatim: round(E[ISUP]) of the temperature-scaled distribution, clipped to 0..5 (numpy round-half-even)."""
    p = temp_scale(P, T_)
    return np.clip(np.round((p * CLS).sum(1)).astype(int), 0, 5)


def log_probs(P, T_=1.0):
    z = np.log(np.clip(P, EPS, 1)) / T_
    return z - logsumexp(z, axis=1, keepdims=True)


def nll(P, y, T_=1.0):
    lp = log_probs(P, T_)
    return float(-lp[np.arange(len(y)), y].mean())


def brier(P, y):
    """Paper verbatim (q1_fig7_reliability_diagram.py::brier_multiclass): sum over classes, mean over samples."""
    oh = np.zeros((len(y), 6))
    oh[np.arange(len(y)), y] = 1
    return float(((P - oh) ** 2).sum(1).mean())


def ece(P, y, bins=10):
    """ia02 verbatim: 10 equal-width bins on top-1 confidence, intervals (lo, hi], count-weighted."""
    conf = P.max(1)
    acc = (P.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def ece_paper_binning(P, y, bins=10):
    """The submission script's binning ([lo, hi) except the last bin [lo, hi]); used only as a cross-check."""
    conf = P.max(1)
    acc = (P.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < bins - 1 else (conf <= edges[i + 1]))
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def ece_general(P, y, bins=10, scheme="width"):
    """Sensitivity variant: equal-width (as ece) or equal-mass (sorted confidences split into `bins` near-equal groups)."""
    if scheme == "width":
        return ece(P, y, bins)
    conf = P.max(1)
    acc = (P.argmax(1) == y).astype(float)
    groups = np.array_split(np.argsort(conf, kind="stable"), bins)
    n = len(y)
    return float(sum(len(g) / n * abs(acc[g].mean() - conf[g].mean()) for g in groups if len(g)))


def reliability_bins(P, y, bins=10):
    conf = P.max(1)
    acc = (P.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        out.append(dict(lo=float(lo), hi=float(hi), n=int(m.sum()),
                        acc=float(acc[m].mean()) if m.any() else None,
                        conf=float(conf[m].mean()) if m.any() else None))
    return out


# ---------------------------------------------------------------------------------------------------------------
# TCGA-PRAD loaders (ia02 verbatim)
# ---------------------------------------------------------------------------------------------------------------
def load_csv(path):
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ids = np.array([r["slide_id"] for r in rows])
    y = np.array([int(r["true_isup"]) for r in rows])
    pred = np.array([int(r["pred_isup"]) for r in rows])
    P = np.array([[float(r[f"prob_isup_{i}"]) for i in range(6)] for r in rows])
    return ids, y, pred, P


def patient_of(slide_id):
    return "-".join(slide_id.split("-")[:3])


def site_of(slide_id):
    return slide_id.split("-")[1]


def sample_type_of(slide_id):
    return slide_id.split("-")[3][:2]


def patient_level(pat, y, P):
    """ia02 verbatim: patients sorted by id; label = modal slide label; probability = mean of slide probabilities."""
    out_id, out_y, out_P = [], [], []
    for p in sorted(set(pat.tolist())):
        m = pat == p
        out_id.append(p)
        out_y.append(int(Counter(y[m].tolist()).most_common(1)[0][0]))
        out_P.append(P[m].mean(0))
    return np.array(out_id), np.array(out_y), np.array(out_P)


def load_tcga():
    ids_c, y_c, arg_c, P_c = load_csv(TCGA_DIR / "predictions_20x.csv")
    ids_b, y_b, arg_b, P_b = load_csv(TCGA_DIR / "predictions_20x_benign.csv")
    assert np.array_equal(arg_c, P_c.argmax(1)) and np.array_equal(arg_b, P_b.argmax(1))
    assert (y_b == 0).all() and (y_c >= 1).all()
    d = dict(ids_c=ids_c, y_c=y_c, arg_c=arg_c, P_c=P_c, ids_b=ids_b, y_b=y_b, arg_b=arg_b, P_b=P_b)
    d["pat_c"] = np.array([patient_of(s) for s in ids_c])
    d["pat_b"] = np.array([patient_of(s) for s in ids_b])
    d["site_c"] = np.array([site_of(s) for s in ids_c])
    d["ids_f"] = np.concatenate([ids_c, ids_b])
    d["y_f"] = np.concatenate([y_c, y_b])
    d["P_f"] = np.concatenate([P_c, P_b])
    d["pat_f"] = np.concatenate([d["pat_c"], d["pat_b"]])
    pid_c, py_c, pP_c = patient_level(d["pat_c"], y_c, P_c)
    pid_b, py_b, pP_b = patient_level(d["pat_b"], y_b, P_b)
    d.update(pid_c=pid_c, py_c=py_c, pP_c=pP_c, pid_b=pid_b, py_b=py_b, pP_b=pP_b,
             pid_f=np.concatenate([pid_c, pid_b]), py_f=np.concatenate([py_c, py_b]), pP_f=np.concatenate([pP_c, pP_b]))
    return d


def random20_qwk(y_c, pred_c, y_b, pred_b, seeds=range(1, 21)):
    """ia02 verbatim: matched composition = all cancer slides + 20 benign slides drawn without replacement, seeds 1..20."""
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        i = rng.choice(len(y_b), 20, replace=False)
        out.append(qwk(np.concatenate([y_c, y_b[i]]), np.concatenate([pred_c, pred_b[i]])))
    return np.array(out)


def random20_indices(n_b, seeds=range(1, 21)):
    return [np.random.default_rng(s).choice(n_b, 20, replace=False) for s in seeds]


# ---------------------------------------------------------------------------------------------------------------
# temperature fitting (ia02 cv_tune_T construction)
# ---------------------------------------------------------------------------------------------------------------
GRID100 = np.linspace(0.5, 15.0, 100)   # the grid used for the submitted R5/R6 temperatures (gate only)
GRID300 = np.linspace(0.5, 15.0, 300)   # the grid used for the B1 analysis


def patient_folds(y_units, seed=42):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_units)), y_units))


def fit_T_qwk(P, y, grid):
    q = np.array([qwk(y, e_isup(P, t)) for t in grid])
    return float(grid[int(np.argmax(q))]), q


def fit_T_nll(P, y, grid):
    v = np.array([nll(P, y, t) for t in grid])
    return float(grid[int(np.argmin(v))]), v


# ---------------------------------------------------------------------------------------------------------------
# resampling helpers
# ---------------------------------------------------------------------------------------------------------------
def cluster_index_lists(groups, B, rng):
    """Cluster bootstrap: draw len(unique groups) groups with replacement, return the concatenated member indices."""
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def pct_ci(v, lo=2.5, hi=97.5):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))]


# ---------------------------------------------------------------------------------------------------------------
# PANDA loaders (ia01 verbatim)
# ---------------------------------------------------------------------------------------------------------------
def load_panda(hps=("bestHP",)):
    data = {}
    for e in ENC:
        for a in AGG:
            for h in hps:
                for f in range(K):
                    d = json.loads((PANDA_DIR / e / "predictions" / f"{a}_{h}_fold{f}_predictions.json").read_text(encoding="utf-8"))
                    ids = np.array(d["slide_ids"])
                    o = np.argsort(ids)
                    data[(e, a, h, f)] = (ids[o], np.array(d["labels"], int)[o], np.array(d["predictions"], int)[o])
    ref = {f: data[("UNI", "ABMIL", hps[0], f)] for f in range(K)}
    for key, (ids, lab, _) in data.items():
        assert np.array_equal(ids, ref[key[3]][0]) and np.array_equal(lab, ref[key[3]][1]), key
    all_ids = np.concatenate([ref[f][0] for f in range(K)])
    assert len(set(all_ids)) == len(all_ids) == 9128
    return data, ref


# ---------------------------------------------------------------------------------------------------------------
# output helpers
# ---------------------------------------------------------------------------------------------------------------
class Gates:
    def __init__(self):
        self.rows = []

    def check(self, name, got, want, tol):
        ok = bool(abs(got - want) <= tol)
        self.rows.append(dict(name=name, got=float(got), want=float(want), tol=float(tol), status="PASS" if ok else "FAIL"))
        print(f"GATE {'PASS' if ok else 'FAIL'}: {name}: got {got:.6f}, expected {want} (tol {tol})")
        return ok

    def all_pass(self):
        return all(r["status"] == "PASS" for r in self.rows)


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, float):
        return None if not np.isfinite(x) else x
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def write_json(path, obj):
    Path(path).write_text(json.dumps(to_jsonable(obj), indent=1), encoding="utf-8")


def f4(x, d=4):
    return f"{x:.{d}f}"


def fs(x, d=4):
    """signed number in LaTeX math mode."""
    return f"${'+' if x >= 0 else '-'}{abs(x):.{d}f}$"


def fp(p):
    if p < 0.0001:
        return "$<0.0001$"
    return f"{min(p, 1.0):.4f}"


def fci(lo, hi, d=4, signed=False):
    if signed:
        return f"$[{'+' if lo >= 0 else '-'}{abs(lo):.{d}f},\\,{'+' if hi >= 0 else '-'}{abs(hi):.{d}f}]$"
    return f"$[{lo:.{d}f},\\,{hi:.{d}f}]$"
