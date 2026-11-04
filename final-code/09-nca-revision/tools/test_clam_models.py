"""test_clam_models.py -- CPU tests for tools/clam_models.py (NCA R1). No GPU, no Drive access, RAM < 1 GB.

    python -P tools/test_clam_models.py                       # unit + adapter tests; writes tools/clam_param_counts.json
    python -P tools/test_clam_models.py --notebooks           # + executes the generated R1_03b / R1_03 notebooks
                                                              #   (DRY_RUN=True, CPU) on a synthetic fake-Drive tree
    options: --workdir DIR (scratch folder; default: a new temp dir)

Sections
  [1] fidelity: our CLAM_SB / CLAM_MB vs the official CLAM-master/clam-framework/models/model_clam.py (state dicts load
      strictly into the official classes; identical logits, instance losses, instance targets/predictions, attention)
  [2] forward / backward / optimizer step on synthetic bags (N = 300; d = 1024 and 1536), instance-loss path
      (in-class and out-of-class classifiers receive gradients), bag smaller than k_sample
  [3] parameter counts (both input dims; analytic cross-check; CLAM_SB = v20 ABMIL + 6 instance classifiers)
  [4] 2-epoch nested mini-run through the adapter in a notebook-like namespace (v20 cells 19/21/23/25/27/29/31 +
      NESTED_CELL + derived CLAM cell + runner): every field of protocol spec Section 4, checkpoints reload strictly,
      progress / run_info files, resume skips finished folds, pre-built-model path = sequential path, threaded folds
  [5] external inference (.pt and provider .h5 bags), resume, summaries, E[ISUP] and matched-20 identical to the audit
"""
import argparse
import concurrent.futures
import importlib.util
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import psutil
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from torch.utils.data import DataLoader, Dataset

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[3]
sys.path.insert(0, str(TOOLS))
import clam_models as cm  # noqa: E402
from nested_training import NESTED_CELL  # noqa: E402

torch.set_num_threads(2)
PROC = psutil.Process()
RESULTS = {"started": datetime.now().isoformat(timespec="seconds"), "sections": {}}
SPEC_ABMIL = {1024: 790791, 1536: 1052935}            # protocol spec Section 6 (v20 ABMIL parameter gates)
SPEC_V20 = {"ABMIL_bestHP": 790791, "RetNet_bestHP": 4204295, "SpatialMultRetNet_bestHP": 4204295}   # UNI v1


def rss_mb():
    mi = PROC.memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 1e6


def ok(section, msg):
    print(f"[{section}] {msg}")
    RESULTS["sections"].setdefault(section, []).append(msg)


def load_official():
    path = ROOT / "CLAM-master/clam-framework/models/model_clam.py"
    spec = importlib.util.spec_from_file_location("official_model_clam", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(name, d, mod=cm, subtyping=True):
    return getattr(mod, name)(gate=True, size_arg="small", dropout=0.25, k_sample=8, n_classes=6,
                              instance_loss_fn=nn.CrossEntropyLoss(), subtyping=subtyping, embed_dim=d)


# ----------------------------------------------------------------------------------------------------------------------
def test_fidelity():
    off = load_official()
    for name in ("CLAM_SB", "CLAM_MB"):
        for d in (1024, 1536):
            for subtyping in (True, False):
                torch.manual_seed(0)
                ours = build(name, d, cm, subtyping)
                theirs = build(name, d, off, subtyping)
                theirs.load_state_dict(ours.state_dict(), strict=True)
                assert list(ours.state_dict()) == list(theirs.state_dict())
                ours.eval()
                theirs.eval()
                ours.log_inst_preds = True
                h = torch.randn(300, d)
                worst = 0.0
                with torch.no_grad():
                    lo = ours(h)
                    lt, _, _, at, _ = theirs(h)
                    worst = max(worst, float((lo - lt).abs().max()))
                    assert torch.equal(ours(h, attention_only=True), theirs(h, attention_only=True))
                    for lab in range(6):
                        y = torch.tensor([lab])
                        lo2, il = ours(h, label=y, instance_eval=True)
                        lt2, _, _, _, rd = theirs(h, label=y, instance_eval=True)
                        worst = max(worst, float((lo2 - lt2).abs().max()), abs(float(il) - float(rd["instance_loss"])))
                        full = ours(h, label=y, instance_eval=True, return_all=True)
                        assert np.array_equal(full[4]["inst_labels"], rd["inst_labels"])
                        assert np.array_equal(full[4]["inst_preds"], rd["inst_preds"])
                        assert torch.equal(full[3], at)
                assert worst < 1e-6, (name, d, subtyping, worst)
                ok("1", f"{name} d={d} subtyping={subtyping}: strict state-dict load into the official class; "
                        f"logits / instance loss for labels 0-5 / instance targets+preds / attention identical (max |diff| {worst:.1e})")


def test_train_step():
    for name in ("CLAM_SB", "CLAM_MB"):
        for d in (1024, 1536):
            torch.manual_seed(1)
            m = build(name, d)
            m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-5)
            before = {k: v.clone() for k, v in m.state_dict().items()}
            crit = nn.CrossEntropyLoss()   # bag-loss stand-in; the pipeline focal loss is exercised in section [4]
            h, y = torch.randn(300, d), torch.tensor([3])
            logits, loss, bag, inst = cm.train_step_clam(m, h, y, crit, 0.7)
            assert logits.shape == (1, 6) and loss.requires_grad and inst.requires_grad and inst.ndim == 0
            assert abs(loss.item() - (0.7 * bag.item() + 0.3 * inst.item())) < 1e-6
            opt.zero_grad()
            loss.backward()
            g = lambda p: 0.0 if p.grad is None else float(p.grad.abs().sum())
            assert g(m.instance_classifiers[3].weight) > 0, "in-class instance classifier got no gradient"
            assert all(g(m.instance_classifiers[i].weight) > 0 for i in (0, 1, 2, 4, 5)), "out-of-class (subtyping) path"
            assert g(m.attention_net[0].weight) > 0 and g(m.attention_net[3].attention_c.weight) > 0
            bag_w = m.classifiers.weight if name == "CLAM_SB" else m.classifiers[3].weight
            assert g(bag_w) > 0
            opt.step()
            changed = sum(not torch.equal(before[k], v) for k, v in m.state_dict().items())
            assert changed == len(before), f"{changed}/{len(before)} tensors changed"
            # instance loss alone: reaches the shared fc layer and the instance classifiers, NOT the attention weights
            # (official CLAM design: patches are chosen by non-differentiable top-k on the attention scores)
            opt.zero_grad()
            _, il = m(h, label=y, instance_eval=True)
            il.backward()
            assert g(m.attention_net[0].weight) > 0 and g(m.instance_classifiers[3].weight) > 0
            assert g(m.attention_net[3].attention_c.weight) == 0 and g(m.attention_net[3].attention_a[0].weight) == 0
            # bag smaller than k_sample (official topk would raise)
            opt.zero_grad()
            _, loss5, _, _ = cm.train_step_clam(m, torch.randn(5, d), torch.tensor([0]), crit, 0.7)
            loss5.backward()
            m.eval()
            with torch.no_grad():
                p = F.softmax(m(torch.randn(300, d), temperature=1.0), dim=-1)
            assert abs(float(p.sum()) - 1) < 1e-5
            ok("2", f"{name} d={d}: forward/backward/AdamW step OK; total = 0.7 bag + 0.3 instance; in-class + "
                    f"out-of-class instance classifiers and attention receive gradients; all {len(before)} tensors "
                    f"updated; instance loss alone reaches fc + instance classifiers but not attention (top-k); "
                    f"5-patch bag OK")


def test_param_counts(out_json):
    counts = {"CLAM_SB": {}, "CLAM_MB": {}}
    for name, mb in (("CLAM_SB", False), ("CLAM_MB", True)):
        for d in (1024, 1536):
            m = build(name, d)
            n = sum(p.numel() for p in m.parameters())
            assert n == sum(p.numel() for p in m.parameters() if p.requires_grad)
            assert n == cm.clam_param_count(d, 6, mb), (name, d, n)
            counts[name][str(d)] = int(n)
    for d in (1024, 1536):
        assert counts["CLAM_SB"][str(d)] == SPEC_ABMIL[d] + 6 * (512 * 2 + 2)
    payload = {
        "generated_by": "tools/test_clam_models.py", "date": datetime.now().isoformat(timespec="seconds"),
        "counts_by_input_dim": counts,
        "by_encoder": {"UNI": {k: v["1024"] for k, v in counts.items()}, "UNI2-h": {k: v["1536"] for k, v in counts.items()}},
        "reference_v20_ABMIL": {"UNI": SPEC_ABMIL[1024], "UNI2-h": SPEC_ABMIL[1536]},
        "breakdown_UNI_v1": {
            "fc_1024_to_512": 1024 * 512 + 512, "gated_attention_SB": 2 * (512 * 256 + 256) + 257,
            "gated_attention_MB": 2 * (512 * 256 + 256) + 256 * 6 + 6, "bag_classifiers": 6 * 513,
            "instance_classifiers": 6 * 1026},
        "note": "CLAM_SB = v20 ABMIL architecture (fc 512 + gated attention 256 + linear 6) + 6 instance classifiers "
                "(512 -> 2); CLAM_MB adds 5 attention heads (6-way attention_c) and uses 6 one-output bag classifiers.",
        "clam_settings": cm.CLAM_SETTINGS,
    }
    Path(out_json).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    ok("3", f"parameter counts {counts['CLAM_SB']} (SB) / {counts['CLAM_MB']} (MB); analytic formula matches; "
            f"SB = ABMIL spec gate + 6,156; written to {Path(out_json).name}")
    return counts


# ----------------------------------------------------------------------------------------------------------------------
def notebook_namespace(out_root):
    v20 = cm.load_v20_cells(ROOT)
    ns = dict(np=np, pd=pd, torch=torch, nn=nn, F=F, random=random, os=os, sys=sys, time=time, json=json, h5py=h5py,
              threading=threading, concurrent=concurrent, shutil=shutil, traceback=traceback, platform=platform,
              sklearn=sklearn, datetime=datetime, nullcontext=nullcontext, Dataset=Dataset, DataLoader=DataLoader,
              cohen_kappa_score=cohen_kappa_score, accuracy_score=accuracy_score, confusion_matrix=confusion_matrix,
              precision_score=precision_score, recall_score=recall_score, f1_score=f1_score,
              classification_report=classification_report, stats=stats)
    ns["CONFIG"] = {"input_dim": 1024, "encoder_name": "UNI", "file_ext": ".pt", "hidden_dim": 512, "n_classes": 6,
                    "num_heads": 8, "K": 128, "ffn_expansion": 4, "num_groups": 8, "epochs": 2, "patience": 10,
                    "early_stop_threshold": 0.001, "max_grad_norm": 1.0, "n_folds": 5, "seed": 42,
                    "use_class_weights": True}
    ns["HP_SETS"] = {"best": {"attention_temperature": 0.7, "dropout": 0.15, "optimizer": "adamw", "lr": 2e-4,
                              "weight_decay": 1e-5, "loss": "focal", "label_smoothing": 0.1, "focal_gamma": 1.0,
                              "gamma_values": [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]}}
    ns["EXPERIMENTS"] = [("ABMIL_bestHP", "best"), ("RetNet_bestHP", "best"), ("SpatialMultRetNet_bestHP", "best")]
    ns["PROTOCOL"] = "unit_test"
    ns["OUT_ROOT"] = str(out_root)
    ns["FEATURES_DIR"] = None
    for src in (v20[19], v20[21], v20[23], v20[25], cm.CLAM_MODELS_CELL, v20[27], v20[29], v20["early_stopping"],
                NESTED_CELL, cm.build_clam_nested_cell(NESTED_CELL), cm.RUNNER_CELL, cm.EXTERNAL_CELL):
        exec(src, ns)
    for exp, n in SPEC_V20.items():
        m, _ = ns["create_model"](exp, "best")
        assert sum(p.numel() for p in m.parameters()) == n, exp
    return ns


def synthetic_cohort(n=180, seed=0):
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    df = pd.DataFrame({"image_id": [f"s{j:04d}" for j in i], "isup_grade": i % 6, "kfold": (i // 6) % 5,
                       "data_provider": np.where((i // 30) % 2 == 0, "karolinska", "radboud")})
    df["data_provider"] = rng.permutation(df["data_provider"].values)
    return df


def fill_cache(ns, df, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    ns["PANDADataset"]._cache.clear()
    for sid, y in zip(df["image_id"], df["isup_grade"]):
        npatch = int(torch.randint(20, 41, (1,), generator=g))
        feats = torch.randn(npatch, d, generator=g) + 0.3 * float(y)
        coords = torch.randint(0, 5000, (npatch, 2), generator=g).float()
        ns["PANDADataset"]._cache[sid] = (feats, coords)


SECTION4_FIELDS = ["slide_ids", "labels", "predictions", "probs", "selection_metric", "selected_epoch",
                   "inner_val_best_qwk", "outer_qwk_at_selected", "outer_qwk_max_over_epochs", "outer_epoch_of_max",
                   "outer_qwk_last_epoch", "n_epochs_run", "curves", "inner_split", "hp", "config", "seed", "fold"]


def check_record(rec, exp, d):
    missing = [k for k in SECTION4_FIELDS if k not in rec]
    assert not missing, missing
    for c in rec["curves"]:
        for k in ("epoch", "train_loss", "inner_val_qwk", "outer_test_qwk", "lr", "epoch_sec"):
            assert k in c, k
        if exp.startswith("CLAM"):
            assert c["train_bag_loss"] > 0 and c["train_inst_loss"] > 0
            assert abs(c["train_loss"] - (0.7 * c["train_bag_loss"] + 0.3 * c["train_inst_loss"])) < 1e-4
    assert set(rec["inner_split"]) == {"n_inner_train", "n_inner_val", "n_outer_test", "frac", "random_state", "strata"}
    assert rec["selection_metric"] == "inner_val_qwk" and 1 <= rec["selected_epoch"] <= rec["n_epochs_run"] <= 2
    assert np.allclose(np.asarray(rec["probs"]).sum(1), 1, atol=1e-4)
    assert rec["outer_qwk_max_over_epochs"] >= rec["outer_qwk_at_selected"] - 1e-12
    assert rec["config"]["input_dim"] == d and rec["exp"] == exp and rec["protocol"] == "unit_test"
    if exp.startswith("CLAM"):
        assert rec["hp"]["bag_weight"] == 0.7 and rec["hp"]["clam"]["k_sample"] == 8 and rec["hp"]["dropout"] == 0.25
        assert rec["hp"]["attention_temperature"] == 1.0 and rec["hp"]["lr"] == 2e-4


def test_nested_minirun(work, counts):
    out_root = Path(work) / "out_root"
    ns = notebook_namespace(out_root)
    cpu = torch.device("cpu")
    df = synthetic_cohort()
    fill_cache(ns, df, 1024)
    rdir = str(out_root / "seed42_nested" / "UNI")
    ns["log_run_info"](rdir, "start", seed=42, encoder="UNI")
    t0 = time.time()
    s = ns["run_nested_experiment"]("CLAM_SB", "best", df, cpu, 42, rdir, counts["CLAM_SB"]["1024"])
    ns["log_run_info"](rdir, "end", seed=42, encoder="UNI")
    for k in range(5):
        rec = json.load(open(ns["pred_path"](rdir, "CLAM_SB", k)))
        check_record(rec, "CLAM_SB", 1024)
        assert set(rec["slide_ids"]) == set(df.loc[df.kfold == k, "image_id"])
        ck = torch.load(ns["ckpt_path"](rdir, "CLAM_SB", 42, k), map_location="cpu", weights_only=False)
        m, _ = ns["make_model"]("CLAM_SB", "best")
        m.load_state_dict(ck["model_state_dict"], strict=True)
        assert set(ck) == {"model_state_dict", "hp", "config", "seed", "fold", "selected_epoch", "exp_name"}
    for f in ("experiment_progress.json", "fold_progress.json", "run_info.json"):
        assert os.path.exists(os.path.join(rdir, f)), f
    ep = json.load(open(os.path.join(rdir, "experiment_progress.json")))["CLAM_SB"]
    assert ep["status"] == "complete" and len(ep["fold_qwks_nested"]) == 5
    assert json.load(open(os.path.join(rdir, "fold_progress.json")))["CLAM_SB"]["completed_folds"] == [0, 1, 2, 3, 4]
    assert [e["event"] for e in json.load(open(os.path.join(rdir, "run_info.json")))["sessions"]] == ["start", "end"]
    ok("4", f"CLAM_SB d=1024: 5 folds x 2 epochs through run_nested_experiment ({time.time() - t0:.0f} s); all spec "
            f"Section 4 fields + train_bag_loss/train_inst_loss present; nested QWK {s['mean_qwk_nested']:.3f} "
            f"+/- {s['sd_qwk_nested_ddof1']:.3f}; checkpoints reload strictly; progress/run_info files written")

    # resume: nothing is retrained
    mt = {k: os.path.getmtime(ns["pred_path"](rdir, "CLAM_SB", k)) for k in range(5)}
    t1 = time.time()
    ns["run_nested_experiment"]("CLAM_SB", "best", df, cpu, 42, rdir, counts["CLAM_SB"]["1024"])
    assert all(os.path.getmtime(ns["pred_path"](rdir, "CLAM_SB", k)) == mt[k] for k in range(5))
    ok("4", f"resume: second call trained nothing (gates only, {time.time() - t1:.1f} s)")

    # a corrupted record is detected and that fold alone is retrained
    p3 = ns["pred_path"](rdir, "CLAM_SB", 3)
    Path(p3).write_text(Path(p3).read_text()[:-50])
    ns["run_nested_experiment"]("CLAM_SB", "best", df, cpu, 42, rdir, counts["CLAM_SB"]["1024"])
    assert os.path.getmtime(p3) > mt[3] and all(os.path.getmtime(ns["pred_path"](rdir, "CLAM_SB", k)) == mt[k] for k in (0, 1, 2, 4))
    ok("4", "resume: a truncated fold-3 record was detected and only fold 3 was retrained")

    # pre-built model path (used by parallel folds) == sequential reference path on CPU
    seq = json.load(open(ns["pred_path"](rdir, "CLAM_SB", 1)))
    torch.manual_seed(ns["fold_seed"](42, 1))
    m, hp = ns["make_model"]("CLAM_SB", "best")
    rdir_pb = str(out_root / "prebuilt")
    ns["_run_single_fold_nested_r1"](1, "CLAM_SB", "best", df, cpu, 42, rdir_pb, model=m, hp=hp)
    pb = json.load(open(ns["pred_path"](rdir_pb, "CLAM_SB", 1)))
    assert pb["probs"] == seq["probs"] and pb["selected_epoch"] == seq["selected_epoch"]
    ok("4", "pre-built-model path (parallel folds) gives identical probabilities to the sequential path for the same seed")

    # v20 model through the same dispatcher (R1_03 uses it for ABMIL / RetNet / SpatialMultRetNet)
    rdir_v = str(out_root / "v20")
    ns["_run_single_fold_nested_r1"](0, "ABMIL_bestHP", "best", df, cpu, 42, rdir_v)
    rec = json.load(open(ns["pred_path"](rdir_v, "ABMIL_bestHP", 0)))
    check_record(rec, "ABMIL_bestHP", 1024)
    assert "train_inst_loss" not in rec["curves"][0] and rec["hp"]["attention_temperature"] == 0.7
    assert not ns["check_fold_record"](rec, "ABMIL_bestHP", 42, 0, df.loc[df.kfold == 0, "image_id"].tolist())
    ok("4", "v20 ABMIL_bestHP dispatched to the reference train_one_fold_nested (no instance loss, T = 0.7); record valid")

    # two folds trained concurrently in threads with pre-built models (thread-safety of the fold function)
    rdir_t = str(out_root / "threads")
    built = {}
    for k in (2, 4):
        torch.manual_seed(ns["fold_seed"](42, k))
        built[k] = ns["make_model"]("CLAM_MB", "best")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(ns["_run_single_fold_nested_r1"], k, "CLAM_MB", "best", df, cpu, 42, rdir_t,
                            model=built[k][0], hp=built[k][1]) for k in (2, 4)]
        res = [f.result() for f in futs]
    for k in (2, 4):
        rec = json.load(open(ns["pred_path"](rdir_t, "CLAM_MB", k)))
        assert not ns["check_fold_record"](rec, "CLAM_MB", 42, k, df.loc[df.kfold == k, "image_id"].tolist())
    ok("4", f"two CLAM_MB folds trained concurrently in threads: both records pass the gates ({[r[0] for r in res]})")

    # 1536-d (UNI2-h) CLAM_MB, five folds
    ns["CONFIG"].update({"input_dim": 1536, "encoder_name": "UNI2-h", "file_ext": ".h5"})
    fill_cache(ns, df, 1536, seed=1)
    rdir2 = str(out_root / "seed42_nested" / "UNI2-h")
    s2 = ns["run_nested_experiment"]("CLAM_MB", "best", df, cpu, 42, rdir2, counts["CLAM_MB"]["1536"])
    for k in range(5):
        check_record(json.load(open(ns["pred_path"](rdir2, "CLAM_MB", k))), "CLAM_MB", 1536)
    ok("4", f"CLAM_MB d=1536: 5 folds x 2 epochs; all fields present; nested QWK {s2['mean_qwk_nested']:.3f}; gates passed")
    return ns, rdir, rdir2


def _audit_e_isup(probs, T=1.0):   # verbatim logic of e_isup in scripts/audit_dspa_decision_rule_sweep.py
    sl = np.log(np.clip(probs, 1e-10, 1.0)) / T
    sl -= sl.max(axis=1, keepdims=True)
    p = np.exp(sl)
    p /= p.sum(axis=1, keepdims=True)
    e = (p * np.arange(6)).sum(axis=1)
    return np.clip(np.round(e).astype(int), 0, 5)


def test_external(ns, work, rdir, rdir2, counts):
    cpu = torch.device("cpu")
    ns["CONFIG"].update({"input_dim": 1024, "encoder_name": "UNI", "file_ext": ".pt"})
    inp = Path(work) / "tcga_inputs"
    (inp / "uni_20x").mkdir(parents=True, exist_ok=True)
    (inp / "uni_20x_benign").mkdir(parents=True, exist_ok=True)
    (inp / "provider" / "sub").mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(3)
    cancer = [f"TCGA-XX-{i:04d}-01Z-00-DX1.ABC{i:03d}" for i in range(12)]
    benign = [f"TCGA-YY-{i:04d}-11A-01-TS1.def{i:03d}" for i in range(25)]
    labels = {s: 1 + i % 5 for i, s in enumerate(cancer)}
    labels.update({s: 0 for s in benign})
    for s in cancer + benign:
        n = int(torch.randint(30, 80, (1,), generator=g))
        sub = "uni_20x" if s in cancer else "uni_20x_benign"
        torch.save({"features": torch.randn(n, 1024, generator=g) + 0.3 * labels[s],
                    "coords": torch.randint(0, 9000, (n, 2), generator=g).float()}, inp / sub / f"{s}.pt")
    for i, s in enumerate(cancer):
        n = int(torch.randint(30, 80, (1,), generator=g))
        with h5py.File(inp / "provider" / ("sub" if i % 2 else "") / f"{s}.h5", "w") as f:
            f["features"] = (torch.randn(1, n, 1536, generator=g) + 0.3 * labels[s]).numpy()
            f["coords"] = np.random.default_rng(i).integers(0, 9000, (1, n, 2))
    idx_c = ns["index_feature_files"]([str(inp / "missing_dir"), str(inp / "uni_20x")])
    idx_b = ns["index_feature_files"]([str(inp / "uni_20x_benign")])
    idx_h = ns["index_feature_files"]([str(inp / "provider")])
    assert len(idx_c) == 12 and len(idx_b) == 25 and len(idx_h) == 12 and set(idx_h) == set(cancer)
    f1, c1 = ns["load_bag"](idx_c[cancer[0]])
    f2, c2 = ns["load_bag"](idx_h[cancer[1]])
    assert f1.ndim == 2 and f1.shape[1] == 1024 and c1.shape == (f1.shape[0], 2)
    assert f2.ndim == 2 and f2.shape[1] == 1536 and c2.shape == (f2.shape[0], 2) and f2.dtype == torch.float32
    ok("5", "index_feature_files (nested provider folders, missing dirs) and load_bag (.pt dict, provider .h5 [1,N,d]) OK")

    slides = pd.DataFrame([{"slide_id": s, "label": labels[s], "cohort": "tcga_cancer", "path": idx_c[s]} for s in cancer] +
                          [{"slide_id": s, "label": 0, "cohort": "tcga_benign", "path": idx_b[s]} for s in benign])
    slides["feature_source"] = "uni_v1_20x"
    specs = ns["load_selected_models"](rdir, [("CLAM_SB", "best")], 42, cpu, {"CLAM_SB": counts["CLAM_SB"]["1024"]})
    out_dir = Path(ns["OUT_ROOT"]) / "tcga"
    out_csv = str(out_dir / "per_fold_probs_UNI.csv")
    a = ns["run_external_inference"](specs, slides, out_csv, cpu, get_bag=lambda r: ns["load_bag"](r.path), amp=True, flush_every=10)
    assert list(pd.read_csv(out_csv).columns) == ns["OUT_COLS"] == ["seed", "exp", "encoder", "fold", "cohort", "feature_source",
                                                                    "slide_id", "label"] + [f"prob_{i}" for i in range(6)]
    assert set(a["feature_source"]) == {"uni_v1_20x"}
    assert len(a) == 37 * 5 and np.allclose(a[ns["P_COLS"]].to_numpy().sum(axis=1), 1, atol=1e-5)
    b = ns["run_external_inference"](specs, slides, out_csv, cpu, get_bag=lambda r: ns["load_bag"](r.path))
    assert len(b) == len(a)
    full = pd.read_csv(out_csv)
    drop = set(benign[-3:])
    full[~full["slide_id"].isin(drop)].iloc[:-2].to_csv(out_csv, index=False)   # 3 missing slides + 1 partial slide
    c = ns["run_external_inference"](specs, slides, out_csv, cpu, get_bag=lambda r: ns["load_bag"](r.path))
    key = ["fold", "slide_id"]
    m1 = full.sort_values(key).reset_index(drop=True)
    m2 = c.sort_values(key).reset_index(drop=True)
    assert len(m2) == len(m1) and np.allclose(m1[ns["P_COLS"]].values, m2[ns["P_COLS"]].values, atol=1e-6)
    ok("5", "run_external_inference: exact OUT_COLS schema; 37 slides x 5 fold models; resume after interruption "
            "recomputes only the missing / partial slides and reproduces the same probabilities")
    foreign = c.head(7).assign(seed=43)       # rows of another model set (e.g. a seed run in another session)
    pd.concat([pd.read_csv(out_csv), foreign], ignore_index=True).to_csv(out_csv, index=False)
    d = ns["run_external_inference"](specs, slides, out_csv, cpu, get_bag=lambda r: ns["load_bag"](r.path))
    f2 = pd.read_csv(out_csv)
    assert len(d) == len(c) and set(d.seed) == {42} and int((f2.seed == 43).sum()) == 7 and len(f2) == len(c) + 7
    f2[f2.seed != 43].to_csv(out_csv, index=False)
    ok("5", "run_external_inference keeps rows of other model sets (other seeds / sessions) untouched")

    benign_order = list(np.random.default_rng(5).permutation(benign))
    per_model, tab = ns["external_summary"](c, benign_order)
    assert set(per_model["model"]) == {f"fold{k}" for k in range(5)} | {"ensemble5"}
    need = {"tcga_cancer_qwk", "tcga_full_qwk", "tcga_matched20_qwk", "tcga_benign_isup0"}
    assert need <= set(tab["metric"]) and tab["n_fold_models"].eq(5).all()
    # independent re-implementation of the published audit's random-20 composition and E[ISUP]
    sub = c[c["fold"] == 2]
    P = sub[ns["P_COLS"]].values
    assert np.array_equal(ns["decode"](P, "eisup"), _audit_e_isup(P))
    rng = np.random.default_rng(11)
    Pr = rng.dirichlet(np.ones(6) * 0.3, size=500)
    assert np.array_equal(ns["decode"](Pr, "eisup"), _audit_e_isup(Pr))
    pred = dict(zip(sub["slide_id"], _audit_e_isup(P)))
    y_c = np.array([labels[s] for s in cancer])
    p_c = np.array([pred[s] for s in cancer])
    y_b = np.zeros(len(benign_order), dtype=int)
    p_b = np.array([pred[s] for s in benign_order])
    qs = []
    for seed in range(1, 21):
        i = np.random.default_rng(seed).choice(len(y_b), size=20, replace=False)
        qs.append(cohen_kappa_score(np.concatenate([y_c, y_b[i]]), np.concatenate([p_c, p_b[i]]), weights="quadratic", labels=list(range(6))))
    row = per_model[(per_model["model"] == "fold2") & (per_model["rule"] == "eisup")].iloc[0]
    assert abs(row["tcga_matched20_qwk"] - np.mean(qs)) < 1e-12 and row["tcga_benign_order_complete"]
    ens = c.groupby(["cohort", "slide_id", "label"], as_index=False)[ns["P_COLS"]].mean()
    e_row = per_model[(per_model["model"] == "ensemble5") & (per_model["rule"] == "argmax")].iloc[0]
    q_ens = cohen_kappa_score(ens[ens.cohort == "tcga_cancer"]["label"], ens[ens.cohort == "tcga_cancer"][ns["P_COLS"]].values.argmax(1), weights="quadratic", labels=list(range(6)))
    assert abs(e_row["tcga_cancer_qwk"] - q_ens) < 1e-12
    fm = tab[(tab.metric == "tcga_cancer_qwk") & (tab.rule == "argmax")].iloc[0]
    folds_q = per_model[(per_model.model.str.startswith("fold")) & (per_model.rule == "argmax")]["tcga_cancer_qwk"]
    assert abs(fm["fold_models_mean"] - folds_q.mean()) < 1e-12 and abs(fm["fold_models_sd_ddof1"] - folds_q.std(ddof=1)) < 1e-12
    ok("5", "external_summary: fold-model mean/SD(ddof 1) + five-fold ensemble; E[ISUP] and the matched-20 composition "
            "(default_rng(s).choice, s = 1..20, published benign ordering) identical to an independent audit re-implementation")

    # UNI2-h branch (R1_05 layout): primary arm reproduced_clam DX + ts_reproduced TS; sensitivity arm trident_archive DX
    (inp / "trident").mkdir(exist_ok=True)
    (inp / "ts_rep").mkdir(exist_ok=True)
    for j, s in enumerate(cancer + benign):
        n = int(torch.randint(30, 80, (1,), generator=g))
        with h5py.File(inp / ("trident" if s in cancer else "ts_rep") / f"{s}.h5", "w") as f:
            f["features"] = (torch.randn(1, n, 1536, generator=g) + 0.3 * labels[s]).numpy()
            f["coords"] = np.random.default_rng(100 + j).integers(0, 9000, (1, n, 2))
    idx_t = ns["index_feature_files"]([str(inp / "trident")])
    idx_ts = ns["index_feature_files"]([str(inp / "ts_rep")])
    ns["CONFIG"].update({"input_dim": 1536, "encoder_name": "UNI2-h", "file_ext": ".h5"})
    specs2 = ns["load_selected_models"](rdir2, [("CLAM_MB", "best")], 42, cpu, {"CLAM_MB": counts["CLAM_MB"]["1536"]})
    sl2 = pd.DataFrame([{"slide_id": s, "label": labels[s], "cohort": "tcga_cancer", "feature_source": "reproduced_clam", "path": idx_h[s]} for s in cancer] +
                       [{"slide_id": s, "label": labels[s], "cohort": "tcga_cancer", "feature_source": "trident_archive", "path": idx_t[s]} for s in cancer] +
                       [{"slide_id": s, "label": 0, "cohort": "tcga_benign", "feature_source": "ts_reproduced", "path": idx_ts[s]} for s in benign])
    d2 = ns["run_external_inference"](specs2, sl2, str(out_dir / "per_fold_probs_UNI2-h.csv"), cpu, get_bag=lambda r: ns["load_bag"](r.path))
    assert len(d2) == (12 + 12 + 25) * 5 and set(d2.feature_source) == {"reproduced_clam", "trident_archive", "ts_reproduced"}
    d2b = ns["run_external_inference"](specs2, sl2, str(out_dir / "per_fold_probs_UNI2-h.csv"), cpu, get_bag=lambda r: ns["load_bag"](r.path))
    assert len(d2b) == len(d2)    # resume: the same DX slide on two pipelines counts as two slides, both complete
    merged = ns["merge_per_fold_csvs"](sorted(str(p) for p in out_dir.glob("per_fold_probs_*.csv")), str(out_dir / "per_fold_probs.csv"))
    assert set(merged["encoder"]) == {"UNI", "UNI2-h"} and len(merged) == len(c) + len(d2)
    pm2, tab2 = ns["external_summary"](merged, benign_order)
    assert set(pm2[pm2.encoder == "UNI2-h"]["arm"]) == {"reproduced_clam", "trident_archive"} and set(pm2[pm2.encoder == "UNI"]["arm"]) == {"uni_v1"}
    rep_m = set(tab2[(tab2.encoder == "UNI2-h") & (tab2.arm == "reproduced_clam")]["metric"])
    tri_m = set(tab2[(tab2.encoder == "UNI2-h") & (tab2.arm == "trident_archive")]["metric"])
    assert {"tcga_matched20_qwk", "tcga_full_qwk"} <= rep_m and "tcga_matched20_qwk" not in tri_m and "tcga_cancer_qwk" in tri_m
    dl = ns["pipeline_delta"](pm2)
    assert dl is not None and len(dl) == 12 and set(dl["model"]) == {f"fold{k}" for k in range(5)} | {"ensemble5"}
    assert np.allclose(dl["delta_trident_archive_minus_reproduced_clam"], dl["trident_archive"] - dl["reproduced_clam"])
    assert ns["pipeline_delta"](pm2[pm2.arm != "trident_archive"]) is None
    ps = ns["panda_summary"]([("UNI", 42, "CLAM_SB", rdir), ("UNI2-h", 42, "CLAM_MB", rdir2), ("UNI", 43, "CLAM_SB", rdir + "_none")])
    assert ps["complete"].tolist() == [True, True, False] and ps.loc[0, "n_slides"] == 180
    ok("5", "UNI2-h R1_05 layout: DX on both arms (reproduced_clam, trident_archive) + ts_reproduced benign; feature_source "
            "column; per-arm summaries (matched-20 only in the primary arm); pipeline_delta (12 rows); merged CSV; panda_summary OK")
    try:
        ns["assert_output_path"](str(Path(work) / "elsewhere.csv"))
        raise RuntimeError("assert_output_path did not refuse a path outside OUT_ROOT")
    except AssertionError:
        ok("5", "assert_output_path refuses to write outside OUT_ROOT")


# ----------------------------------------------------------------------------------------------------------------------
# --notebooks: execute the generated notebooks on a synthetic fake-Drive tree (DRY_RUN = True, CPU)
# ----------------------------------------------------------------------------------------------------------------------
KAGGLE_CSV = ("panda-data/prostate-cancer-grade-assessment/Kaggle-PANDA-1st-place-solution-master/input/"
              "train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv")


def build_fake_drive(base, per_cell=5):
    drive = Path(base) / "MyDrive"
    if (drive / "_complete").exists():
        return drive
    rng = np.random.default_rng(7)
    g = torch.Generator().manual_seed(7)
    rows, i = [], 0
    for kf in range(1, 6):
        for y in range(6):
            for prov in ("karolinska", "radboud"):
                for _ in range(per_cell):
                    rows.append({"image_id": f"{i:032x}", "data_provider": prov, "isup_grade": y, "gleason_score": "x",
                                 "kfold": kf, "probs_raw": 0.0, "probs_without_tta_raw": 0.0, "preds": y,
                                 "preds_without_tta": y})
                    i += 1
    df = pd.DataFrame(rows)
    (drive / KAGGLE_CSV).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(drive / KAGGLE_CSV)
    (drive / "UNI_features").mkdir(parents=True, exist_ok=True)
    (drive / "UNI_PANDA_Features").mkdir(parents=True, exist_ok=True)
    for sid, y in zip(df.image_id, df.isup_grade):
        n = int(torch.randint(16, 33, (1,), generator=g))
        torch.save({"features": torch.randn(n, 1024, generator=g) + 0.3 * y,
                    "coords": torch.randint(0, 20000, (n, 2), generator=g).float()}, drive / "UNI_features" / f"{sid}.pt")
        with h5py.File(drive / "UNI_PANDA_Features" / f"{sid}.h5", "w") as f:
            f["features"] = (torch.randn(1, n, 1536, generator=g) + 0.3 * y).numpy()
            f["coords"] = rng.integers(0, 20000, (1, n, 2))
    for enc in ("UNI", "UNI2-h"):
        pdir = drive / "CLAM_TR_Results/v20_fullscale" / enc / "predictions"
        pdir.mkdir(parents=True, exist_ok=True)
        for k in range(5):
            sub = df[df.kfold == k + 1]
            json.dump({"slide_ids": sub.image_id.tolist(), "predictions": sub.isup_grade.tolist(),
                       "labels": sub.isup_grade.tolist()}, open(pdir / f"ABMIL_bestHP_fold{k}_predictions.json", "w"))
        json.dump({"best_lr": 0.0002, "results": {}}, open(drive / "CLAM_TR_Results/v20_fullscale" / enc / "best_lr.json", "w"))
    cancer = [f"TCGA-ZZ-{i:04d}-01Z-00-DX1.F{i:07d}" for i in range(12)]
    benign = [f"TCGA-ZZ-{i:04d}-11A-01-TS1.b{i:07d}" for i in range(25)]
    (drive / "TCGA_PRAD").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"slide_id": cancer, "gdc_file_uuid": "u", "submitter_id": "s", "gleason_primary": 3,
                  "gleason_secondary": 4, "gleason_score": 7, "isup_grade": [1 + i % 5 for i in range(12)]}).to_csv(drive / "TCGA_PRAD/labels.csv", index=False)
    pd.DataFrame({"slide_id": benign, "gdc_file_uuid": "u", "file_size_bytes": 1, "isup_grade": 0,
                  "gleason_primary": 0, "gleason_secondary": 0}).to_csv(drive / "TCGA_PRAD/labels_benign.csv", index=False)
    for sub, ids in (("uni_20x", cancer), ("uni_20x_benign", benign)):
        d = drive / "CLAM_TR_Features/TCGA_PRAD" / sub
        d.mkdir(parents=True, exist_ok=True)
        for j, s in enumerate(ids):
            n = int(torch.randint(40, 90, (1,), generator=g))
            torch.save({"features": torch.randn(n, 1024, generator=g) + 0.3 * (1 + j % 5 if sub == "uni_20x" else 0),
                        "coords": torch.randint(0, 30000, (n, 2), generator=g).float()}, d / f"{s}.pt")
    bo = drive / "CLAM_TR_Results/TCGA_PRAD"     # (UNI2-h TCGA features: ensure_uni2h_sources, R1_05 layout)
    bo.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"slide_id": list(np.random.default_rng(3).permutation(benign)), "true_isup": 0}).to_csv(bo / "predictions_20x_benign.csv", index=False)
    (drive / "_complete").write_text("ok")
    return drive


def ensure_uni2h_sources(drive, content):
    """R1_05 output layout: primary arm reproduced_clam (Drive cache here), sensitivity arm trident_archive
    (local /content/uni2h_tcga here), 118-benign TS ts_reproduced (Drive cache here); provider-format .h5 files."""
    cancer = pd.read_csv(drive / "TCGA_PRAD/labels.csv")
    benign = pd.read_csv(drive / "TCGA_PRAD/labels_benign.csv")
    r1 = drive / "CLAM_TR_Results/revision_R1/uni2h_features"
    g = torch.Generator().manual_seed(11)
    for d, df in ((r1 / "reproduced_clam", cancer), (Path(content) / "uni2h_tcga", cancer), (r1 / "ts_reproduced", benign)):
        if d.exists() and any(d.iterdir()):
            continue
        d.mkdir(parents=True, exist_ok=True)
        for j, (s, y) in enumerate(zip(df.slide_id, df.isup_grade)):
            n = int(torch.randint(40, 90, (1,), generator=g))
            with h5py.File(d / f"{s}.h5", "w") as f:
                f["features"] = (torch.randn(1, n, 1536, generator=g) + 0.3 * y).numpy()
                f["coords"] = np.random.default_rng(j).integers(0, 30000, (1, n, 2))


def snapshot(drive):
    return {str(p.relative_to(drive)): p.stat().st_mtime for p in drive.rglob("*") if p.is_file()}


def short_path(p):
    """Windows without long-path support: use the 8.3 form of the folder so the Drive-like paths stay < 260 chars."""
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, 1024):
            return Path(buf.value)
    return p


def exec_notebook(nb_path):
    """Run every code cell of a generated notebook in one namespace (DRY_RUN forced to True)."""
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    ns = {"__name__": "__main__"}
    n_dry = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "DRY_RUN = False" in src:
            src = src.replace("DRY_RUN = False", "DRY_RUN = True", 1)
            n_dry += 1
        if os.environ.get("R1_SMOKE_SMALL"):   # smaller Karolinska dry subset (keeps >= 1 inner-val slide per stratum)
            src = src.replace("dry_subset(KAR, per_cell=6)", "dry_subset(KAR, per_cell=3)")
        print(f"\n######## cell {i} ########", flush=True)
        exec(compile(src, f"{Path(nb_path).name}:cell{i}", "exec"), ns)
    assert n_dry == 1, "DRY_RUN switch not found exactly once"
    print(f"\nNOTEBOOK OK; peak RSS {rss_mb():.0f} MB")


def test_notebooks(work, only=None, keep=False, small=False):
    drive = build_fake_drive(short_path(Path(work) / "fd"))
    content = short_path(Path(work) / "fc")
    ensure_uni2h_sources(drive, content)
    nbdir = TOOLS.parent
    checks = {
        "R1_03b_clam_baselines_nested.ipynb": "CLAM_TR_Results/revision_R1/clam_baselines/dry_run",
        "R1_03_karolinska_only_protocol.ipynb": "CLAM_TR_Results/revision_R1/karolinska_only/dry_run",
    }
    for name, out_rel in checks.items():
        if only and only not in name:
            continue
        out = drive / out_rel
        if out.exists() and not keep:     # --keep: resume from an interrupted smoke run (exercises the resume path)
            shutil.rmtree(out)
        before = snapshot(drive)
        env = dict(os.environ, R1_DRIVE_ROOT=str(drive).replace("\\", "/"), R1_CONTENT_ROOT=str(content).replace("\\", "/"),
                   PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        if small:
            env["R1_SMOKE_SMALL"] = "1"
        log = Path(work) / f"{name}.log"
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run([sys.executable, "-P", "-X", "utf8", str(Path(__file__).resolve()), "--exec-notebook",
                                str(nbdir / name)], env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=3600,
                               cwd=str(work))
        tail = log.read_text(encoding="utf-8", errors="replace")[-3000:]
        assert r.returncode == 0, f"{name} failed:\n{tail}"
        after = snapshot(drive)
        changed = [p for p in after if (p not in before or after[p] != before[p])]
        outside = [p for p in changed if not p.replace("\\", "/").startswith("CLAM_TR_Results/revision_R1/")]
        assert not outside, f"{name} wrote outside revision_R1: {outside[:5]}"
        peak = [ln for ln in tail.splitlines() if "peak RSS" in ln]
        ok("NB", f"{name}: all cells ran (DRY_RUN, CPU, {time.time() - t0:.0f} s, {len(changed)} files written, all "
                 f"under revision_R1/); {peak[-1].strip() if peak else ''}")
        if name.startswith("R1_03b"):
            for enc in ("UNI", "UNI2-h"):
                rd = out / "seed42_nested" / enc
                for e in ("CLAM_SB", "CLAM_MB"):
                    for k in range(5):
                        assert (rd / "predictions" / f"{e}_fold{k}_predictions.json").exists()
                        assert (rd / "checkpoints" / f"{e}_seed42_fold{k}_selected.pt").exists()
                for f in ("experiment_progress.json", "fold_progress.json", "run_info.json"):
                    assert (rd / f).exists()
            m = pd.read_csv(out / "tcga" / "per_fold_probs.csv")
            assert list(m.columns) == ["seed", "exp", "encoder", "fold", "cohort", "feature_source", "slide_id", "label"] + [f"prob_{i}" for i in range(6)]
            assert set(m.encoder) == {"UNI", "UNI2-h"} and set(m[m.encoder == "UNI"].feature_source) == {"uni_v1_20x"}
            assert set(m[m.encoder == "UNI2-h"].feature_source) == {"reproduced_clam", "trident_archive", "ts_reproduced"}
            assert set(m[m.encoder == "UNI"].cohort) == set(m[m.encoder == "UNI2-h"].cohort) == {"tcga_cancer", "tcga_benign"}
            for f in ("summary_fold_models_and_ensemble.csv", "summary_uni2h_pipeline_delta.csv", "summary_seed_average.csv"):
                assert (out / "tcga" / f).exists(), f
            assert (out / "summary_panda_nested.csv").exists()
            ok("NB", f"R1_03b outputs: 2 encoders x 2 models x 5 folds (predictions + checkpoints + progress files), "
                     f"per_fold_probs.csv {m.shape} with feature_source (UNI v1 uni_v1_20x; UNI2-h reproduced_clam + "
                     f"trident_archive DX, ts_reproduced TS), per-arm summaries, UNI2-h pipeline delta")
        else:
            rd = out / "seed42_nested" / "UNI"
            for e in ("ABMIL_bestHP", "RetNet_bestHP", "SpatialMultRetNet_bestHP", "CLAM_SB", "CLAM_MB"):
                for k in range(5):
                    assert (rd / "predictions" / f"{e}_fold{k}_predictions.json").exists()
            m = pd.read_csv(out / "external" / "per_fold_probs.csv")
            assert set(m.cohort) == {"karolinska_test", "radboud", "tcga_cancer", "tcga_benign"}
            assert set(m.feature_source) == {"panda_uni_v1", "uni_v1_20x"} and "feature_source" in m.columns
            assert m.exp.nunique() == 5 and (out / "external" / "summary_fold_models_and_ensemble.csv").exists()
            rec = json.load(open(rd / "predictions" / "RetNet_bestHP_fold0_predictions.json"))
            ids = set(rec["slide_ids"]) | set(json.load(open(rd / "predictions" / "CLAM_SB_fold0_predictions.json"))["slide_ids"])
            prov = pd.read_csv(drive / KAGGLE_CSV).set_index("image_id")["data_provider"]
            assert set(prov.loc[list(ids)]) == {"karolinska"}
            ok("NB", f"R1_03 outputs: 5 models x 5 Karolinska folds; per_fold_probs.csv {m.shape} with karolinska_test / "
                     f"radboud / tcga_cancer / tcga_benign; outer-test sets are Karolinska only")


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--notebooks", action="store_true")
    ap.add_argument("--skip-unit", action="store_true")
    ap.add_argument("--exec-notebook", default=None)
    ap.add_argument("--only", default=None, help="run only the notebook whose name contains this text")
    ap.add_argument("--keep", action="store_true", help="keep earlier dry-run outputs (resume)")
    ap.add_argument("--small", action="store_true", help="smaller Karolinska dry subset for R1_03 (slow machines)")
    a = ap.parse_args()
    if a.exec_notebook:
        exec_notebook(a.exec_notebook)
        return
    work = Path(a.workdir) if a.workdir else Path(tempfile.mkdtemp(prefix="a5_clam_test_"))
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not a.skip_unit:
        test_fidelity()
        test_train_step()
        counts = test_param_counts(TOOLS / "clam_param_counts.json")
        unit_out = work / "unit"
        if unit_out.exists():
            shutil.rmtree(unit_out)
        ns, rdir, rdir2 = test_nested_minirun(unit_out, counts)
        test_external(ns, unit_out, rdir, rdir2, counts)
        peak = rss_mb()
        assert peak < 1000, f"peak RSS {peak:.0f} MB >= 1 GB"
        ok("RAM", f"peak resident memory {peak:.0f} MB (< 1 GB)")
    if a.notebooks:
        test_notebooks(work, only=a.only, keep=a.keep, small=a.small)
    RESULTS["finished"] = datetime.now().isoformat(timespec="seconds")
    RESULTS["seconds"] = round(time.time() - t0, 1)
    RESULTS["platform"] = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                           "pandas": pd.__version__, "sklearn": sklearn.__version__}
    (work / "test_results.json").write_text(json.dumps(RESULTS, indent=1), encoding="utf-8")
    print(f"\nALL TESTS PASSED in {RESULTS['seconds']} s (results: {work / 'test_results.json'})")


if __name__ == "__main__":
    main()
