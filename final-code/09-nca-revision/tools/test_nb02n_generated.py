"""test_nb02n_generated.py -- CPU test of a generated R1_02n notebook (synthetic features, no GPU, RAM < 1 GB).

    python -P test_nb02n_generated.py [NOTEBOOK] [--driver] [--keep]

Level 1 (always): executes the notebook's OWN cells (CheckpointManager, PANDADataset + collate_fn, model components,
model classes, create_model, losses, metrics, EarlyStopping, cell 11b = NESTED_CELL, cell 11c = R1 runner) with the
notebook's own CONFIG / HP_SETS / EXPERIMENTS / DRY_RUN settings (parsed from its config cell, DRY_RUN switched on as a
user would) and runs 1 outer fold x 2 epochs of ABMIL on synthetic features (written as .pt or .h5 files in the
encoder's format) through the notebook's `_run_single_fold_nested` (via `_r1_fold_job`, which also runs the
notebook's per-fold gates). Independently of the notebook it then checks every spec Section 4 field of the prediction
JSON, a strict checkpoint reload, fp32 / no optimizer state, and the spec Section 6 parameter counts of all six
configurations for both encoders.

Level 2 (--driver): "Run all" of the notebook on a synthetic 600-slide cohort in a temporary folder (/content paths
redirected; heavy imports timm/torchvision stripped; DRY_RUN = True): v20 Phase 0, pre-run gates against synthetic
published prediction files, dry-run subset, CPU -> sequential path, six configurations x 5 folds x 2 epochs, an injected
crash at fold 3 of the first configuration followed by a fold-level resume, a no-op third run, run_info.json, and the
parallel (threaded) fold path with a check that every fold's initial weights depend only on 1000*SEED + fold.
"""
import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nested_training import NESTED_CELL  # noqa: E402

# Spec numbers typed independently of the notebook (09_execution_protocol_spec.md Sections 4 and 6)
SPEC_PARAMS = {"UNI": {"ABMIL_bestHP": 790_791, "DualBranch_bestHP": 790_791, "SpatialMult_bestHP": 1_839_879,
                       "SpatialAdd_bestHP": 1_839_879, "RetNet_bestHP": 4_204_295, "SpatialMultRetNet_bestHP": 4_204_295},
               "UNI2-h": {"ABMIL_bestHP": 1_052_935, "DualBranch_bestHP": 1_052_935, "SpatialMult_bestHP": 2_102_023,
                          "SpatialAdd_bestHP": 2_102_023, "RetNet_bestHP": 4_466_439, "SpatialMultRetNet_bestHP": 4_466_439}}
SPEC_FIELDS = ["slide_ids", "labels", "predictions", "probs", "selection_metric", "selected_epoch", "inner_val_best_qwk",
               "outer_qwk_at_selected", "outer_qwk_max_over_epochs", "outer_epoch_of_max", "outer_qwk_last_epoch",
               "n_epochs_run", "curves", "inner_split", "hp", "config", "seed", "fold"]
CURVE_FIELDS = ["train_loss", "inner_val_qwk", "outer_test_qwk", "lr", "epoch_sec"]
CKPT_FIELDS = ["model_state_dict", "hp", "config", "seed", "fold", "selected_epoch"]
PROVIDERS = ["karolinska", "radboud"]


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ notebook helpers
def load_cells(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(c["cell_type"], "".join(c["source"]) if isinstance(c["source"], list) else c["source"]) for c in nb["cells"]]


def find(cells, marker, startswith=False):
    hits = [i for i, (t, s) in enumerate(cells) if t == "code" and (s.startswith(marker) if startswith else marker in s)]
    assert len(hits) == 1, f"expected one code cell with {marker!r}, found {hits}"
    return hits[0]


def base_namespace():
    import concurrent.futures
    import queue
    import random
    import threading
    from collections import OrderedDict
    from contextlib import nullcontext
    from datetime import datetime

    import h5py
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, confusion_matrix, f1_score,
                                 precision_score, recall_score)
    from torch.utils.data import DataLoader, Dataset
    return dict(np=np, pd=pd, torch=torch, nn=nn, F=F, random=random, os=os, time=time, json=json, shutil=shutil,
                threading=threading, queue=queue, concurrent=concurrent, h5py=h5py, nullcontext=nullcontext,
                datetime=datetime, OrderedDict=OrderedDict, Dataset=Dataset, DataLoader=DataLoader,
                cohen_kappa_score=cohen_kappa_score, accuracy_score=accuracy_score, confusion_matrix=confusion_matrix,
                precision_score=precision_score, recall_score=recall_score, f1_score=f1_score,
                classification_report=classification_report, __name__="__main__")


def config_statements(cfg_src):
    """The config cell's constant definitions (no paths, no Drive access): R1 settings, ENCODERS, ACTIVE_ENCODERS,
    AUTO_RUN, CONFIG, HP_SETS, EXPERIMENTS, the CONFIG tag lines and the DRY_RUN epoch override."""
    keep_names = {"DRY_RUN", "DRY_RUN_SLIDES_PER_FOLD", "DRY_RUN_EPOCHS", "GPU_PARALLEL_MIN_FREE_GB", "USE_TORCH_COMPILE",
                  "R1_RUN_TAG", "ENCODERS", "ACTIVE_ENCODERS", "AUTO_RUN", "CONFIG", "HP_SETS", "EXPERIMENTS"}
    body = []
    for node in ast.parse(cfg_src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name) and t.id in keep_names:
                body.append(node)
            elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "CONFIG":
                body.append(node)
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "DRY_RUN":
            body.append(node)
    return compile(ast.Module(body=body, type_ignores=[]), "<config cell constants>", "exec")


# ------------------------------------------------------------------ synthetic data
def make_cohort(per_stratum_per_fold, seed=0):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(5):
        for g in range(6):
            for prov in PROVIDERS:
                for _ in range(per_stratum_per_fold):
                    rows.append((f"syn{len(rows):05d}", prov, g, "x+y", k))
    df = pd.DataFrame(rows, columns=["image_id", "data_provider", "isup_grade", "gleason_score", "kfold"])
    return df.sample(frac=1.0, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)


def write_features(df, feat_dir, dim, ext, seed=0, n_range=(20, 60)):
    import h5py
    import numpy as np
    import torch
    rng = np.random.default_rng(seed)
    os.makedirs(feat_dir, exist_ok=True)
    for sid, g in zip(df["image_id"], df["isup_grade"]):
        n = int(rng.integers(*n_range))
        f = (rng.standard_normal((n, dim)) + 0.3 * g).astype(np.float32)     # clear grade signal
        c = (rng.integers(0, 40, (n, 2)) * 256).astype(np.float32)
        if ext == ".pt":
            torch.save({"features": torch.from_numpy(f), "coords": torch.from_numpy(c)}, os.path.join(feat_dir, f"{sid}.pt"))
        else:
            with h5py.File(os.path.join(feat_dir, f"{sid}.h5"), "w") as h:
                h["features"] = f[None]
                h["coords"] = c[None]


def write_published(df, v20_dir, enc, exps):
    pred = os.path.join(v20_dir, enc, "predictions")
    os.makedirs(pred, exist_ok=True)
    for e in exps:
        for k in range(5):
            d = df[df["kfold"] == k].sample(frac=1.0, random_state=k)
            json.dump({"slide_ids": d["image_id"].tolist(), "predictions": d["isup_grade"].astype(int).tolist(),
                       "labels": d["isup_grade"].astype(int).tolist()},
                      open(os.path.join(pred, f"{e}_fold{k}_predictions.json"), "w"))
    json.dump({"best_lr": 0.0002, "results": {}}, open(os.path.join(v20_dir, enc, "best_lr.json"), "w"))


# ------------------------------------------------------------------ independent output checks
def check_fold_outputs(res_dir, exp, fold, seed, enc, create_model, expected_ids):
    import numpy as np
    import torch
    rec = json.load(open(os.path.join(res_dir, "predictions", f"{exp}_fold{fold}_predictions.json")))
    missing = [k for k in SPEC_FIELDS if k not in rec]
    assert not missing, f"{exp} fold {fold}: prediction JSON lacks {missing}"
    assert set(rec["slide_ids"]) == set(expected_ids) and len(rec["slide_ids"]) == len(expected_ids)
    P = np.asarray(rec["probs"])
    assert P.shape == (len(expected_ids), 6) and np.abs(P.sum(1) - 1).max() <= 1e-4
    assert P.argmax(1).tolist() == rec["predictions"] and len(rec["labels"]) == len(expected_ids)
    assert rec["selection_metric"] == "inner_val_qwk" and rec["seed"] == seed and rec["fold"] == fold
    assert 1 <= rec["selected_epoch"] <= rec["n_epochs_run"] == len(rec["curves"])
    assert all(k in c for c in rec["curves"] for k in CURVE_FIELDS)
    assert rec["outer_qwk_max_over_epochs"] >= rec["outer_qwk_at_selected"]
    assert {"n_inner_train", "n_inner_val", "n_outer_test", "frac", "random_state", "strata"} <= set(rec["inner_split"])
    assert rec["inner_split"]["random_state"] == 1000 * seed + fold and abs(rec["hp"]["lr"] - 2e-4) < 1e-12
    assert rec["config"]["protocol"] == "R1_nested_inner_val_v1" and rec["config"]["encoder_name"] == enc
    ck = torch.load(os.path.join(res_dir, "checkpoints", f"{exp}_seed{seed}_fold{fold}_selected.pt"),
                    map_location="cpu", weights_only=False)
    assert all(k in ck for k in CKPT_FIELDS) and "optimizer_state_dict" not in ck and ck["selected_epoch"] == rec["selected_epoch"]
    assert all(v.dtype == torch.float32 for v in ck["model_state_dict"].values() if torch.is_floating_point(v))
    model, _ = create_model(exp, "best")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    n = sum(p.numel() for p in model.parameters())
    assert n == SPEC_PARAMS[enc][exp], f"{exp}: {n} parameters"
    return rec


def sd_hash(model):
    h = hashlib.sha1()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def peak_rss_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", getattr(mi, "rss", 0)) / 1e9
    except Exception:
        return float("nan")


# ------------------------------------------------------------------ level 1
def level1(cells, tmp):
    import torch
    say("=== Level 1: notebook cells + 1 outer fold x 2 epochs of ABMIL on synthetic features ===")
    ns = base_namespace()
    c4 = cells[find(cells, "# ── Imports ──", startswith=True)][1]
    seed = int(re.search(r"^SEED = (\d+)", c4, re.M).group(1))
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", c4) and "HF_TOKEN = None" in c4 and "from contextlib import nullcontext" in c4
    assert "os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')" in c4
    ns["SEED"] = seed
    cfg = cells[find(cells, "ENCODERS = {")][1]
    assert cfg.count("DRY_RUN = False") == 1, "config cell must contain one DRY_RUN = False constant"
    exec(config_statements(cfg.replace("DRY_RUN = False", "DRY_RUN = True")), ns)
    enc = ns["ACTIVE_ENCODERS"][0]
    dim, ext = ns["ENCODERS"][enc]["input_dim"], ns["ENCODERS"][enc]["file_ext"]
    feat_dir, res_dir, v20 = (os.path.join(tmp, d) for d in ("features", f"results/{enc}", "v20_fullscale"))
    os.makedirs(res_dir, exist_ok=True)
    ns["CONFIG"].update(input_dim=dim, encoder_name=enc, file_ext=ext)          # what set_encoder() does
    ns["HP_SETS"]["best"]["lr"] = ns["HP_SETS"]["default"]["lr"] = 2e-4        # auto-loaded best_lr.json
    ns.update(FEATURES_DIR=feat_dir, RESULTS_DIR=res_dir, V20_RESULTS_DIR=v20, CHECKPOINT_DIR=os.path.join(tmp, "local"),
              DRIVE_CHECKPOINT_DIR=os.path.join(tmp, "local_drive"), drive_syncer=None, device=torch.device("cpu"))
    assert ns["CONFIG"]["seed"] == seed and ns["CONFIG"]["epochs"] == 2 and ns["CONFIG"]["dry_run"] is True
    order = ["class CheckpointManager", "class PANDADataset(Dataset)", "Shared Components", "class ABMIL(nn.Module)",
             "def create_model(", "class LabelSmoothingLoss", "def compute_detailed_metrics", "class EarlyStopping"]
    for marker in order:
        exec(cells[find(cells, marker)][1], ns)
    i_nested = [i for i, (t, s) in enumerate(cells) if t == "code" and s == NESTED_CELL]
    assert len(i_nested) == 1, "NESTED_CELL is not in the notebook verbatim"
    exec(cells[i_nested[0]][1], ns)
    exec(cells[find(cells, "NCA revision R1 -- gates, hardware auto-detection")][1], ns)
    for name in ["CONFIG", "PANDADataset", "collate_fn", "FEATURES_DIR", "create_model", "HP_SETS", "EarlyStopping",
                 "create_loss", "compute_detailed_metrics", "CheckpointManager", "_run_single_fold_nested", "r1_fold_gates"]:
        assert name in ns, name
    assert getattr(ns["create_loss"], "_r1_wrapped", False)

    df = make_cohort(per_stratum_per_fold=3, seed=seed)              # 180 slides, 36 per fold
    write_features(df, feat_dir, dim, ext, seed=seed)
    write_published(df, v20, enc, [e for e, _ in ns["EXPERIMENTS"]])
    ns["R1_EXPECTED_N_SLIDES"] = len(df)
    gates = ns["r1_pre_run_gates"](df)
    assert gates["param_counts"] == SPEC_PARAMS[enc], gates["param_counts"]
    df_run = ns["r1_dry_run_subset"](df, ns["DRY_RUN_SLIDES_PER_FOLD"], seed)
    assert len(df_run) == 150 and all((df_run["kfold"] == k).sum() == 30 for k in range(5))
    path = ns["r1_select_execution_path"](torch.device("cpu"), df_run["image_id"].tolist())
    assert path["execution_path"] == "cpu_resident_sequential_folds" and ns["R1_STATE"]["parallel"] is False
    t0 = time.time()
    fold, sm = ns["_r1_fold_job"](0, "ABMIL_bestHP", "best", df_run, torch.device("cpu"), False, None)
    assert fold == 0 and sm["gates"]["passed"] and sm["n_epochs_run"] == 2 and sm["params"] == SPEC_PARAMS[enc]["ABMIL_bestHP"]
    rec = check_fold_outputs(res_dir, "ABMIL_bestHP", 0, seed, enc, ns["create_model"],
                             df_run.loc[df_run["kfold"] == 0, "image_id"].tolist())
    say(f"[L1] {enc} seed {seed}: fold 0 ABMIL, 2 epochs in {time.time() - t0:.1f}s: inner-train "
        f"{rec['inner_split']['n_inner_train']} / inner-val {rec['inner_split']['n_inner_val']} / outer-test "
        f"{rec['inner_split']['n_outer_test']}; selected epoch {rec['selected_epoch']}; outer QWK at selected "
        f"{rec['outer_qwk_at_selected']:.3f}, legacy max {rec['outer_qwk_max_over_epochs']:.3f}; all {len(SPEC_FIELDS)} "
        f"spec fields present; checkpoint reloads strict (fp32, no optimizer state); notebook gates passed "
        f"(reload max |dp| {sm['gates']['reload_prob_max_diff']:.1e})")
    # parameter counts of all six configurations for BOTH encoders with the notebook's own model code
    for e2, d2 in (("UNI", 1024), ("UNI2-h", 1536)):
        ns["CONFIG"]["input_dim"] = d2
        for exp, hp in ns["EXPERIMENTS"]:
            m, _ = ns["create_model"](exp, hp)
            n = sum(p.numel() for p in m.parameters())
            assert n == SPEC_PARAMS[e2][exp], (e2, exp, n)
            del m
    ns["CONFIG"]["input_dim"] = dim
    say("[L1] parameter counts of all six configurations match spec Section 6 for UNI (1024-d) and UNI2-h (1536-d)")
    ns["PANDADataset"].clear_cache()
    return enc, seed


# ------------------------------------------------------------------ level 2
def level2(cells, tmp):
    import pandas as pd
    import torch
    say("\n=== Level 2: 'Run all' (DRY_RUN = True) on a synthetic 600-slide cohort ===")
    tposix = Path(tmp).as_posix()
    subst = [("/content/drive/MyDrive", f"{tposix}/drive"), ("/content/local_checkpoints", f"{tposix}/local_checkpoints"),
             ("/content/local_features", f"{tposix}/local_features"), ("/content/local_slides_temp", f"{tposix}/slides_tmp")]
    ns = base_namespace()
    i_setup = find(cells, "from google.colab import drive")
    i_pipeline = [i for i, (t, s) in enumerate(cells) if t == "code" and "def extract_uni_features" in s]   # needs timm
    assert len(i_pipeline) == 1
    i_cfg = find(cells, "ENCODERS = {")
    i_driver = find(cells, "run_r1_nested()\nelse:")
    i_runner = find(cells, "NCA revision R1 -- gates, hardware auto-detection")
    code_cells = [i for i, (t, _) in enumerate(cells) if t == "code" and i not in (i_setup, i_pipeline[0], i_driver)]

    def prepared(i):
        s = cells[i][1]
        for a, b in subst:
            s = s.replace(a, b)
        if i == i_cfg:
            assert s.count("DRY_RUN = False") == 1
            s = s.replace("DRY_RUN = False", "DRY_RUN = True")
        if s.startswith("# ── Imports ──"):      # not installed / broken locally; unused because HF_TOKEN is None
            stubs = {"import timm": "", "from torchvision import transforms": "",
                     "from huggingface_hub import hf_hub_download, login as hf_login": "hf_hub_download = hf_login = None"}
            s = "\n".join(stubs.get(ln.strip(), ln) for ln in s.splitlines())
        assert "/content/" not in s, f"cell {i}: unredirected /content path"
        return s

    # synthetic Drive: labels CSV (kfold 1..5 as in the Kaggle file), features, published v20 files
    cfg_text = prepared(i_cfg)
    labels_path = re.search(r"^LABELS_PATH = '([^']+)'", cfg_text, re.M).group(1)
    df = make_cohort(per_stratum_per_fold=10, seed=1)                  # 600 slides (Phase 0's probe needs >= 500)
    os.makedirs(os.path.dirname(labels_path), exist_ok=True)
    out = df.copy()
    out["kfold"] = out["kfold"] + 1
    out.to_csv(labels_path)
    tmp_ns = {"SEED": 0}                                                  # only ENCODERS / EXPERIMENTS are read here
    exec(config_statements(cells[i_cfg][1]), tmp_ns)
    enc = tmp_ns["ACTIVE_ENCODERS"][0]
    e = tmp_ns["ENCODERS"][enc]
    feat_dir = e["features_dir"].replace("/content/drive/MyDrive", f"{tposix}/drive")
    write_features(df, feat_dir, e["input_dim"], e["file_ext"], seed=1, n_range=(8, 25))   # small bags: CPU time
    write_published(df, f"{tposix}/drive/CLAM_TR_Results/v20_fullscale", enc, [x for x, _ in tmp_ns["EXPERIMENTS"]])

    for i in code_cells:                                                 # "Run all" up to the driver
        exec(compile(prepared(i), f"<cell {i}>", "exec"), ns)
        if i == i_runner:
            ns["R1_EXPECTED_N_SLIDES"] = len(df)
            ns["R1_BARRIER_TIMEOUT_SEC"] = 120
    seed = ns["SEED"]
    res_dir = ns["RESULTS_DIR"]
    assert Path(res_dir).as_posix().endswith(f"CLAM_TR_Results/revision_R1/dryrun/seed{seed}_nested/{enc}"), res_dir
    exps = [x for x, _ in ns["EXPERIMENTS"]]
    driver = compile(prepared(i_driver), "<driver cell>", "exec")
    real_job = ns["_r1_fold_job"]
    calls = []

    def job(fold, exp_name, *a, **k):
        calls.append((exp_name, fold))
        if inject[0] and exp_name == exps[0] and fold == 3:
            raise RuntimeError("injected crash (test)")
        return real_job(fold, exp_name, *a, **k)

    ns["_r1_fold_job"] = job
    inject = [True]
    t0 = time.time()
    try:
        exec(driver, ns)
        raise AssertionError("the injected crash did not stop the run")
    except RuntimeError as err:
        assert "injected crash" in str(err), err
    fp = json.load(open(os.path.join(res_dir, "fold_progress.json")))
    assert fp[exps[0]]["completed_folds"] == [0, 1, 2], fp
    assert exps[0] not in json.load(open(os.path.join(res_dir, "experiment_progress.json"))) if os.path.exists(
        os.path.join(res_dir, "experiment_progress.json")) else True
    ri = json.load(open(os.path.join(res_dir, "run_info.json")))
    assert ri["status"] == "failed" and len(ri["sessions"]) == 1
    say(f"[L2] run 1: injected crash at {exps[0]} fold 3 stopped the run after folds 0-2 ({time.time() - t0:.0f}s); "
        f"bookkeeping and run_info.json status 'failed' written")

    inject[0] = False
    calls.clear()
    t0 = time.time()
    exec(driver, ns)
    assert [f for x, f in calls if x == exps[0]] == [3, 4], calls
    assert all(sorted(f for x, f in calls if x == e2) == [0, 1, 2, 3, 4] for e2 in exps[1:]), calls
    say(f"[L2] run 2 (resume): {exps[0]} re-ran only folds 3-4, the other five configurations all 5 folds "
        f"({len(calls)} folds, {time.time() - t0:.0f}s)")
    calls.clear()
    exec(driver, ns)
    assert calls == [], calls
    ri = json.load(open(os.path.join(res_dir, "run_info.json")))
    assert ri["status"] == "completed" and ri["end_time"] and [s["status"] for s in ri["sessions"]] == ["failed", "completed", "completed"]
    for k in ("gpu_name", "versions", "execution_path", "start_time", "end_time", "path_info", "summary"):
        assert k in ri, k
    assert {"torch", "numpy", "sklearn"} <= set(ri["versions"]) and ri["execution_path"] == "cpu_resident_sequential_folds"
    say("[L2] run 3: nothing re-trained (all 6 x 5 folds verified on Drive); run_info.json: 3 sessions "
        "[failed, completed, completed], versions, execution path, start/end times")

    prog = json.load(open(os.path.join(res_dir, "experiment_progress.json")))
    assert sorted(prog) == sorted(exps)
    df_run = ns["R1_STATE"]["df_run"]
    for x in exps:
        r = prog[x]["results"]
        assert r["fold_order"] == [0, 1, 2, 3, 4] and [m["fold"] for m in r["fold_metrics"]] == [0, 1, 2, 3, 4]
        assert all(m["gates"]["passed"] for m in r["fold_metrics"]) and r["params"] == SPEC_PARAMS[enc][x]
        for f in range(5):
            check_fold_outputs(res_dir, x, f, seed, enc, ns["create_model"], df_run.loc[df_run["kfold"] == f, "image_id"].tolist())
    assert not os.listdir(ns["CHECKPOINT_DIR"]) or all(not n.endswith(".pt") for n in os.listdir(ns["CHECKPOINT_DIR"]))
    say(f"[L2] outputs: 30 prediction JSONs with all spec fields, 30 selected checkpoints reload strict with the spec "
        f"parameter counts, experiment_progress.json fold-ordered; nothing written to the v20 epoch-checkpoint folder")

    # parallel (threaded) path: every fold's initial weights must depend only on 1000*SEED + fold
    par_dir = os.path.join(tmp, "parallel_check", enc)
    os.makedirs(par_dir, exist_ok=True)
    ns["RESULTS_DIR"] = par_dir
    cm = ns["create_model"]
    expected = {}
    for f in range(5):
        torch.manual_seed(ns["fold_seed"](seed, f))
        expected[f] = sd_hash(cm("ABMIL_bestHP", "best")[0])
    seen = {}

    def recording_create_model(exp_name, hp_name):
        m, hp = cm(exp_name, hp_name)
        tls = ns["_R1_TLS"]
        if getattr(tls, "holds_init_lock", False):
            seen[tls.fold] = sd_hash(m)
        return m, hp

    ns["create_model"] = recording_create_model
    ns["_r1_fold_job"] = real_job
    t0 = time.time()
    res = ns["r1_run_experiment"]("ABMIL_bestHP", "best", df_run, torch.device("cpu"), ns["CheckpointManager"](par_dir),
                                  parallel=True)
    ns["create_model"] = cm
    assert seen == expected, "parallel fold initialisation differs from the per-fold seeded reference"
    assert res["fold_order"] == [0, 1, 2, 3, 4] and all(m["gates"]["passed"] for m in res["fold_metrics"])
    say(f"[L2] parallel path (5 threads, init lock + barrier): all 5 folds passed the gates in {time.time() - t0:.0f}s; "
        f"each fold's initial weights identical to torch.manual_seed(1000*{seed} + fold) + create_model")
    ns["RESULTS_DIR"] = res_dir
    ns["PANDADataset"].clear_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook", nargs="?", default=str(HERE.parent / "R1_02n_seed43_UNI.ipynb"))
    ap.add_argument("--driver", action="store_true", help="also run Level 2 (full 'Run all' emulation, ~5-10 min CPU)")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)        # the notebook cells' prints reach a redirected log live
    except AttributeError:
        pass
    import torch
    torch.set_num_threads(a.threads)
    cells = load_cells(a.notebook)
    text = Path(a.notebook).read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", text), "token in notebook"
    say(f"notebook: {a.notebook}")
    tmp = tempfile.mkdtemp(prefix="r1_02n_test_")
    try:
        level1(cells, os.path.join(tmp, "L1"))
        if a.driver:
            level2(cells, os.path.join(tmp, "L2"))
    finally:
        if a.keep:
            say(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    say(f"peak process memory {peak_rss_gb():.2f} GB")
    say("TEST PASSED")


if __name__ == "__main__":
    main()
