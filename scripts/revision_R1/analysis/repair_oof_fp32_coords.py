"""Local repair of the R1_01 PANDA out-of-fold probability files (Drive): rows whose probabilities are not finite
(the 15 slides with coordinates above 65,504 px, float16 overflow of the v20 packing emulation; plus a few last-epoch
RetNet rows that overflow under AMP) are recomputed on the CPU in fp32 (features rounded to float16 as before,
coordinates exact). Backups go to panda_oof_seed42/_before_fp32_coords_repair_2026-10-31/. Same logic as the repair
block added to R1_01 extra cell (1) on 31 Oct 2026."""
import gc, json, os, shutil, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score

torch.set_num_threads(4)
ROOT = Path(r"<PROJECT_ROOT>")
V20 = "G:/My Drive/CLAM_TR_Results/v20_fullscale/UNI"
OOF = "G:/My Drive/CLAM_TR_Results/revision_R1/panda_oof_seed42"
FEAT = "G:/My Drive/UNI_features"
BACKUP = f"{OOF}/_before_fp32_coords_repair_2026-10-31"
AGGS = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
FOLDS = [0, 1, 2, 3, 4]
EP = [f'prob_{i}' for i in range(6)]
T_ATTN = 0.7


def qwk(y, yhat):
    return cohen_kappa_score(y, yhat, weights='quadratic', labels=list(range(6)))


# ---- v20 model code (cells 21, 23, 25 of the UNI notebook), UNI v1 configuration
nb = json.loads((ROOT / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb").read_text(encoding="utf-8"))
src = lambda i: "".join(nb["cells"][i]["source"])
ns: dict = dict(np=np, torch=torch, nn=nn, F=F)
ns["CONFIG"] = {"input_dim": 1024, "encoder_name": "UNI", "file_ext": ".pt", "hidden_dim": 512, "n_classes": 6,
                "num_heads": 8, "K": 128, "ffn_expansion": 4, "num_groups": 8, "epochs": 50, "patience": 10,
                "early_stop_threshold": 0.001, "max_grad_norm": 1.0, "n_folds": 5, "seed": 42, "use_class_weights": True}
ns["HP_SETS"] = {"best": {"attention_temperature": 0.7, "dropout": 0.15, "optimizer": "adamw", "lr": 2e-4,
                          "weight_decay": 1e-5, "loss": "focal", "label_smoothing": 0.1, "focal_gamma": 1.0,
                          "gamma_values": [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]}}
ns["EXPERIMENTS"] = [(f"{a}_bestHP", "best") for a in AGGS]
for i in (21, 23, 25):
    exec(src(i), ns)
create_model = ns["create_model"]
EXPECTED_PARAMS = {'ABMIL': 790791, 'DualBranch': 790791, 'SpatialMult': 1839879, 'SpatialAdd': 1839879,
                   'RetNet': 4204295, 'SpatialMultRetNet': 4204295}

_ck_cache = {}


def model_for(a, k, state):
    key = (a, k)
    if key not in _ck_cache:
        # Memory (8 GB PC, 2026-11-03): keep ONE checkpoint and only its two state dicts (best and last of the same
        # (a, k) are processed consecutively); the loaded weights and every output are unchanged.
        _ck_cache.clear()
        gc.collect()
        full = torch.load(f"{V20}/checkpoints/{a}_bestHP_fold{k}_epoch.pt", map_location="cpu", weights_only=False)
        _ck_cache[key] = {s: full[s] for s in ("best_model_state_dict", "model_state_dict")}
        del full
    ck = _ck_cache[key]
    m, _ = create_model(f"{a}_bestHP", "best")
    n = sum(p.numel() for p in m.parameters())
    assert n == EXPECTED_PARAMS[a], (a, n)
    m.load_state_dict(ck["best_model_state_dict" if state == "best" else "model_state_dict"], strict=True)
    return m.eval()


def load_panda(sid):
    d = torch.load(f"{FEAT}/{sid}.pt", map_location="cpu", weights_only=False)
    feats = d["features"].float()
    coords = d["coords"].float()
    if feats.ndim == 3:
        feats = feats.squeeze(0)
    if coords.ndim == 3:
        coords = coords.squeeze(0)
    return feats, coords


def forward_fp32(m, feats, coords):
    """Features rounded to float16 (as packed by v20), coordinates exact, fp32 arithmetic, no autocast (CPU)."""
    x = feats.half().float()
    with torch.inference_mode():
        return (m(x, coords, T_ATTN) if m.needs_coords else m(x, temperature=T_ATTN)).float()


oof_path = lambda a, k, s: f"{OOF}/{a}_bestHP_fold{k}_{s}_probs.csv"
summary = json.load(open(f"{OOF}/summary.json"))
saved_pred = {}
for k in FOLDS:
    for a in AGGS:
        pj = json.load(open(f"{V20}/predictions/{a}_bestHP_fold{k}_predictions.json"))
        saved_pred[(a, k)] = dict(zip(pj["slide_ids"], pj["predictions"]))

os.makedirs(BACKUP, exist_ok=True)
if not os.path.exists(f"{BACKUP}/summary.json"):
    shutil.copyfile(f"{OOF}/summary.json", f"{BACKUP}/summary.json")

t0 = time.time()
repaired = {}
for k in FOLDS:
    for a in AGGS:
        for s in ("best", "last"):
            p = oof_path(a, k, s)
            df = pd.read_csv(p, dtype={"slide_id": str})
            bad = df.index[~np.isfinite(df[EP].to_numpy(dtype=float)).all(axis=1)].tolist()
            if not bad:
                continue
            bp = f"{BACKUP}/{os.path.basename(p)}"
            if not os.path.exists(bp):
                shutil.copyfile(p, bp)
            m = model_for(a, k, s)
            if any(torch.isnan(v).any().item() for v in m.state_dict().values() if torch.is_floating_point(v)):
                # the weights themselves are NaN (SpatialMultRetNet fold 1, last epoch): every row stays NaN, nothing to load
                repaired[f"{a}|{k}|{s}"] = [{"slide_id": "ALL", "finite": False, "forward": "skipped: state_dict contains NaN",
                                             "n_rows": len(bad)}]
                print(f"{a:18s} fold {k} {s:4s}: {len(bad)} rows left NaN (the last-epoch weights are NaN)", flush=True)
                continue
            rows = []
            for i in bad:
                sid = df.at[i, "slide_id"]
                feats, coords = load_panda(sid)
                logits = forward_fp32(m, feats, coords)
                finite = bool(torch.isfinite(logits).all())
                if finite:
                    pred = int(logits.argmax().item())
                    df.loc[i, "pred"] = pred
                    df.loc[i, EP] = F.softmax(logits, dim=-1).numpy()
                else:
                    pred = None
                rows.append({"slide_id": sid, "finite": finite, "forward": "fp32_no_autocast_cpu_coords_fp32",
                             "max_abs_coord": float(coords.abs().max()), "n_patches": int(feats.shape[0]),
                             "label": int(df.at[i, "label"]), "pred": pred,
                             "published_pred": int(saved_pred[(a, k)][sid])})
            tmp = p + ".tmp"
            df.to_csv(tmp, index=False)
            os.replace(tmp, p)
            repaired[f"{a}|{k}|{s}"] = rows
            print(f"{a:18s} fold {k} {s:4s}: {len(rows)} rows repaired "
                  f"(finite {sum(r['finite'] for r in rows)}/{len(rows)}; best==published "
                  f"{sum(r['pred'] == r['published_pred'] for r in rows if r['finite'])}/{len(rows)})", flush=True)
print(f"forward passes done in {time.time() - t0:.0f} s")

# ---- summary.json: per-fold entries of every configuration/fold with a repaired file (this run or an earlier,
# interrupted run: every repaired file has a backup copy), then per_config for every configuration
touched = set(repaired)
for f in os.listdir(BACKUP):
    if f.endswith("_probs.csv"):                      # e.g. SpatialMult_bestHP_fold2_best_probs.csv
        a, rest = f.split("_bestHP_fold")
        k, s = rest.split("_")[0], rest.split("_")[1]
        touched.add(f"{a}|{k}|{s}")
for key in sorted(touched):
    a, k, s = key.split("|")
    k = int(k)
    fs = summary["folds"][str(k)][a]
    dfb = pd.read_csv(oof_path(a, k, "best"), dtype={"slide_id": str})
    dfl = pd.read_csv(oof_path(a, k, "last"), dtype={"slide_id": str})
    published = np.array([saved_pred[(a, k)][x] for x in dfb["slide_id"]])
    fs.update({"qwk_best": qwk(dfb["label"], dfb["pred"]), "qwk_last": qwk(dfl["label"], dfl["pred"]),
               "agree_best_vs_published": float((dfb["pred"].values == published).mean()),
               "agree_last_vs_published": float((dfl["pred"].values == published).mean()),
               "n_best_differs_from_published": int((dfb["pred"].values != published).sum())})
    fs["best_minus_last"] = fs["qwk_best"] - fs["qwk_last"]
per_cfg = {}
for a in AGGS:
    fs = [summary["folds"][str(k)][a] for k in FOLDS]
    d = np.array([f["best_minus_last"] for f in fs])
    qb, ql = np.array([f["qwk_best"] for f in fs]), np.array([f["qwk_last"] for f in fs])
    pb = pd.concat([pd.read_csv(oof_path(a, k, "best")) for k in FOLDS])
    pl = pd.concat([pd.read_csv(oof_path(a, k, "last")) for k in FOLDS])
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else None
    per_cfg[a] = {"qwk_best_mean": float(qb.mean()), "qwk_best_sd": sd(qb),
                  "qwk_last_mean": float(ql.mean()), "qwk_last_sd": sd(ql),
                  "best_minus_last_mean": float(d.mean()), "best_minus_last_sd": sd(d),
                  "best_minus_last_min": float(d.min()), "best_minus_last_max": float(d.max()),
                  "n_folds_best_above_last": int((d > 0).sum()),
                  "pooled_oof_qwk_best": qwk(pb["label"], pb["pred"]), "pooled_oof_qwk_last": qwk(pl["label"], pl["pred"]),
                  "min_agree_best_vs_published": float(min(f["agree_best_vs_published"] for f in fs))}
old_per = json.load(open(f"{BACKUP}/summary.json"))["per_config"]
summary["per_config"] = per_cfg
summary["protocol"]["forward_probs"] = (
    "v20 final evaluation: eager, eval, no_grad, AMP autocast on CUDA, features rounded to float16 (v20 GPU packing), "
    "attention temperature 0.7, coordinates only for needs_coords models. Coordinates: until 30 Oct 2026 also rounded to "
    "float16, which overflows to inf above 65,504 px (15 slides) and gave NaN rows for the three spatial configurations; "
    "those rows (and a few last-epoch RetNet rows that overflow under AMP) were recomputed on 31 Oct 2026 in fp32 on the "
    "CPU with exact float32 coordinates (see 'repairs').")
summary.setdefault("repairs", []).append({
    "date": datetime.now().isoformat(timespec="seconds"),
    "what": "non-finite probability rows recomputed with float32 coordinates (float16 overflow above 65,504 px); "
            "CPU fp32 forward without autocast, features rounded to float16 as in v20; backups in "
            "_before_fp32_coords_repair_2026-10-31/",
    "rows": repaired})
tmp = f"{OOF}/summary.json.tmp"
json.dump(summary, open(tmp, "w"), indent=2)
os.replace(tmp, f"{OOF}/summary.json")

print("\nper-config before -> after (best mean QWK | last mean QWK | best-last mean | min agreement with published):")
for a in AGGS:
    o, n = old_per[a], per_cfg[a]
    print(f"  {a:18s} {o['qwk_best_mean']:.4f}->{n['qwk_best_mean']:.4f} | {o['qwk_last_mean']:.4f}->{n['qwk_last_mean']:.4f} | "
          f"{o['best_minus_last_mean']:+.4f}->{n['best_minus_last_mean']:+.4f} | {o['min_agree_best_vs_published']:.4f}->{n['min_agree_best_vs_published']:.4f}")
left = 0
for k in FOLDS:
    for a in AGGS:
        for s in ("best", "last"):
            df = pd.read_csv(oof_path(a, k, s))
            left += int((~np.isfinite(df[EP].to_numpy(dtype=float)).all(axis=1)).sum())
print(f"non-finite rows remaining in the 60 files: {left} (expected 1787 = SpatialMultRetNet fold 1 last, whose weights are NaN)")
print("REPAIR DONE")
