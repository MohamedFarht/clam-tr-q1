"""nested_training.py -- reference implementation of the nested-selection training protocol for the NCA R1 re-runs.

The code strings below are inserted verbatim into the R1_02n notebooks (replacing v20 cells 19's
`create_fold_loaders` and 31's `train_one_fold` / 35's `_run_single_fold`). They are kept here as plain source so the
same text can be (a) smoke-tested on CPU with synthetic data (`python -I nested_training.py --selftest`) and
(b) copied into notebooks by the generator without divergence.

Protocol (see papers/NCA 2026/revision_R1/09_execution_protocol_spec.md):
  * outer fold k = Kaggle `kfold` column (unchanged, 5 folds);
  * inner validation = 10 % of the outer-training slides, stratified on (ISUP grade x data provider),
    StratifiedShuffleSplit(random_state = 1000*SEED + fold); disjoint from the outer test fold by construction;
  * early stopping (patience 10, threshold 0.001) and best-epoch selection use the INNER validation QWK only;
  * the outer test fold is evaluated every epoch for monitoring and for the legacy statistic
    (max over epochs of outer QWK = what v20 reported), but never influences selection;
  * class weights are computed on the outer-training partition (never on the test fold);
  * final outputs per fold: outer-test slide ids, labels, argmax predictions, 6-way softmax probabilities at the
    selected epoch; per-epoch curves; selected-epoch checkpoint written directly to the results directory;
  * seeds: SEED in {42, 43, 44} seeds torch/numpy/random at start; each fold re-seeds with 1000*SEED + fold before model
    construction and uses a dedicated torch.Generator for shuffling. Bitwise GPU reproducibility is not claimed.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

NESTED_CELL = r'''
# ============================================================
# NCA revision R1 -- nested model selection (replaces v20 create_fold_loaders / train_one_fold / _run_single_fold)
# ============================================================
from sklearn.model_selection import StratifiedShuffleSplit

INNER_VAL_FRAC = 0.10


def fold_seed(seed, fold):
    return int(1000 * seed + fold)


def make_inner_split(train_df, seed, fold, frac=INNER_VAL_FRAC):
    """Stratified (ISUP x provider) inner validation split of the OUTER-training slides. Deterministic per (seed, fold)."""
    strat = train_df['isup_grade'].astype(int).astype(str) + '_' + train_df['data_provider'].astype(str)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=fold_seed(seed, fold))
    tr_idx, va_idx = next(sss.split(np.zeros(len(train_df)), strat))
    inner_train = train_df.iloc[tr_idx].reset_index(drop=True)
    inner_val = train_df.iloc[va_idx].reset_index(drop=True)
    assert not set(inner_train['image_id']) & set(inner_val['image_id'])
    return inner_train, inner_val


def create_fold_loaders_nested(df, fold, seed, features_dir=None):
    """Outer test = kfold == fold; inner train/val from the remaining slides. Returns 3 loaders + 3 frames."""
    if features_dir is None:
        features_dir = FEATURES_DIR
    outer_train = df[df['kfold'] != fold].reset_index(drop=True)
    outer_test = df[df['kfold'] == fold].reset_index(drop=True)
    inner_train, inner_val = make_inner_split(outer_train, seed, fold)
    assert not set(outer_test['image_id']) & set(outer_train['image_id'])
    ext = CONFIG.get('file_ext', '.h5')
    g = torch.Generator()
    g.manual_seed(fold_seed(seed, fold))
    mk = lambda d: PANDADataset(d['image_id'], d['isup_grade'], features_dir, ext)
    train_loader = DataLoader(mk(inner_train), batch_size=1, shuffle=True, collate_fn=collate_fn, num_workers=0, generator=g)
    val_loader = DataLoader(mk(inner_val), batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(mk(outer_test), batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
    return train_loader, val_loader, test_loader, inner_train, inner_val, outer_test


def class_weights_from(df_part):
    counts = df_part['isup_grade'].value_counts().reindex(range(CONFIG['n_classes']), fill_value=0).values.astype(float)
    w = counts.sum() / np.maximum(counts, 1.0) / CONFIG['n_classes']
    return torch.tensor(w, dtype=torch.float32)


def _evaluate(model, loader, device, attn_temp, use_amp, with_ids=False):
    """Evaluation forward. Under AMP a slide whose float16 output is not finite (overflow inside the model; seen for
    RetNet on UNI v1, 3 slides in two folds of seed 42) is recomputed in float32 for that slide only [R1, 31 Oct 2026];
    every other slide keeps the v20 AMP output. The number of such slides is left in _evaluate.last_n_fp32."""
    model.eval()
    probs, labels, sids = [], [], []
    n_fp32 = 0
    with torch.no_grad():
        for feat, coord, label, sid in loader:
            feat = feat.to(device, non_blocking=True)
            ctx = torch.amp.autocast('cuda', enabled=use_amp) if device.type == 'cuda' else nullcontext()
            with ctx:
                if model.needs_coords:
                    out = model(feat, coord.to(device, non_blocking=True), attn_temp)
                else:
                    out = model(feat, temperature=attn_temp)
            if use_amp and not bool(torch.isfinite(out).all()):          # float16 overflow for this slide -> float32
                n_fp32 += 1
                if model.needs_coords:
                    out = model(feat, coord.to(device, non_blocking=True), attn_temp)
                else:
                    out = model(feat, temperature=attn_temp)
            probs.append(F.softmax(out.float(), dim=-1).cpu().numpy().ravel().tolist())
            labels.append(int(label))
            sids.append(sid)
    _evaluate.last_n_fp32 = n_fp32
    preds = [int(np.argmax(p)) for p in probs]
    q = cohen_kappa_score(labels, preds, weights='quadratic', labels=list(range(CONFIG['n_classes'])))
    return (q, probs, preds, labels, sids) if with_ids else q


_evaluate.last_n_fp32 = 0


def train_one_fold_nested(model, hp, train_loader, val_loader, test_loader, class_weights_tensor, device,
                          fold_num, exp_name, seed, use_compile=False):
    """Train on inner-train, select on inner-val, report on the outer test fold. Returns the metrics dict."""
    torch.manual_seed(fold_seed(seed, fold_num))
    np.random.seed(fold_seed(seed, fold_num) % (2 ** 32))
    random.seed(fold_seed(seed, fold_num))
    model = model.to(device)
    train_model = model
    if use_compile and hasattr(torch, 'compile'):
        try:
            train_model = torch.compile(model)
        except Exception:
            train_model = model
    criterion = create_loss(hp, class_weights_tensor.to(device))
    Opt = torch.optim.AdamW if hp['optimizer'] == 'adamw' else torch.optim.Adam
    optimizer = Opt(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'])
    early_stop = EarlyStopping(CONFIG['patience'], CONFIG['early_stop_threshold'])
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    attn_temp = hp['attention_temperature']
    best_inner, best_epoch, best_state = float('-inf'), 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    curves = []
    t_fold = time.time()
    for epoch in range(CONFIG['epochs']):
        t_ep = time.time()
        train_model.train()
        tot, n = 0.0, 0
        tot_finite, n_finite, n_nonfinite = 0.0, 0, 0       # [R1] AMP steps with a non-finite loss are skipped by GradScaler; count them
        for feat, coord, label, _ in train_loader:
            feat = feat.to(device, non_blocking=True)
            label_t = torch.tensor([label], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast('cuda', enabled=use_amp) if device.type == 'cuda' else nullcontext()
            with ctx:
                if train_model.needs_coords:
                    out = train_model(feat, coord.to(device, non_blocking=True), attn_temp)
                else:
                    out = train_model(feat, temperature=attn_temp)
                loss = criterion(out.unsqueeze(0) if out.dim() == 1 else out, label_t)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['max_grad_norm'])
            scaler.step(optimizer)
            scaler.update()
            _lv = float(loss.item())
            if np.isfinite(_lv):
                tot_finite += _lv
                n_finite += 1
            else:
                n_nonfinite += 1
            tot += float(loss.item())
            n += 1
        scheduler.step()
        inner_q = _evaluate(model, val_loader, device, attn_temp, use_amp)
        fb_inner = _evaluate.last_n_fp32
        outer_q = _evaluate(model, test_loader, device, attn_temp, use_amp)          # monitoring + legacy statistic only
        fb_outer = _evaluate.last_n_fp32
        curves.append({'epoch': epoch + 1, 'train_loss': tot / max(n, 1), 'inner_val_qwk': float(inner_q),
                       'outer_test_qwk': float(outer_q), 'lr': float(optimizer.param_groups[0]['lr']),
                       'epoch_sec': time.time() - t_ep,
                       'train_loss_finite': tot_finite / max(n_finite, 1), 'n_nonfinite_loss': n_nonfinite,   # [R1]
                       'n_fp32_fallback_inner': fb_inner, 'n_fp32_fallback_outer': fb_outer})
        stop = early_stop(inner_q)
        if inner_q > best_inner:
            best_inner, best_epoch = float(inner_q), epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if stop:
            break
    model.load_state_dict(best_state)
    q_sel, probs, preds, labels, sids = _evaluate(model, test_loader, device, attn_temp, use_amp, with_ids=True)
    n_fb_sel = _evaluate.last_n_fp32
    outer_curve = [c['outer_test_qwk'] for c in curves]
    metrics = compute_detailed_metrics(labels, preds)
    metrics.update({
        'n_fp32_fallback_outer_selected': int(n_fb_sel),     # [R1] slides recomputed in float32 at the selected epoch
        'selection_metric': 'inner_val_qwk', 'selected_epoch': best_epoch, 'inner_val_best_qwk': best_inner,
        'outer_qwk_at_selected': float(q_sel), 'outer_qwk_max_over_epochs': float(max(outer_curve)),
        'outer_epoch_of_max': int(np.argmax(outer_curve)) + 1, 'outer_qwk_last_epoch': float(outer_curve[-1]),
        'n_epochs_run': len(curves), 'curves': curves, 'fold_time_min': (time.time() - t_fold) / 60,
        'params': sum(p.numel() for p in model.parameters()), 'seed': seed, 'fold': fold_num,
        'predictions': preds, 'probs': probs, 'labels': labels, 'slide_ids': sids,
        'best_state': best_state,
    })
    assert abs(metrics['qwk'] - q_sel) < 1e-9
    return metrics


def _run_single_fold_nested(fold, exp_name, hp_name, df, device, seed, results_dir, use_compile=False):
    train_loader, val_loader, test_loader, itr, iva, ote = create_fold_loaders_nested(df, fold, seed)
    cw = class_weights_from(pd.concat([itr, iva]))
    torch.manual_seed(fold_seed(seed, fold))
    model, hp = create_model(exp_name, hp_name)
    m = train_one_fold_nested(model, hp, train_loader, val_loader, test_loader, cw, device, fold, exp_name, seed, use_compile)
    pred_dir = os.path.join(results_dir, 'predictions'); os.makedirs(pred_dir, exist_ok=True)
    ckpt_dir = os.path.join(results_dir, 'checkpoints'); os.makedirs(ckpt_dir, exist_ok=True)
    rec = {k: m[k] for k in ['slide_ids', 'predictions', 'probs', 'labels', 'selection_metric', 'selected_epoch',
                              'inner_val_best_qwk', 'outer_qwk_at_selected', 'outer_qwk_max_over_epochs',
                              'outer_epoch_of_max', 'outer_qwk_last_epoch', 'n_epochs_run', 'curves', 'seed', 'fold',
                              'n_fp32_fallback_outer_selected']}
    rec['inner_split'] = {'n_inner_train': int(len(itr)), 'n_inner_val': int(len(iva)), 'n_outer_test': int(len(ote)),
                          'frac': INNER_VAL_FRAC, 'random_state': fold_seed(seed, fold), 'strata': 'isup_grade x data_provider'}
    rec['hp'] = hp; rec['config'] = {k: v for k, v in CONFIG.items() if not callable(v)}
    with open(os.path.join(pred_dir, f'{exp_name}_fold{fold}_predictions.json'), 'w') as f:
        json.dump(rec, f)
    torch.save({'model_state_dict': m['best_state'], 'hp': hp, 'config': rec['config'], 'seed': seed, 'fold': fold,
                'selected_epoch': m['selected_epoch'], 'exp_name': exp_name},
               os.path.join(ckpt_dir, f'{exp_name}_seed{seed}_fold{fold}_selected.pt'))
    save_metrics = {k: v for k, v in m.items() if k not in ['predictions', 'probs', 'labels', 'slide_ids', 'best_state', 'curves']}
    return fold, save_metrics
'''


def _selftest():
    """CPU smoke test: exec the v20 model cells + this cell on synthetic data; check every protocol property."""
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import random
    import os
    import time
    from contextlib import nullcontext
    from torch.utils.data import Dataset, DataLoader
    from sklearn.metrics import (cohen_kappa_score, accuracy_score, confusion_matrix, precision_score, recall_score,
                                 f1_score, classification_report)

    root = Path(__file__).resolve().parents[4]
    nb = json.loads((root / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb").read_text(encoding="utf-8"))
    src = lambda i: "".join(nb["cells"][i]["source"])
    ns = dict(np=np, pd=pd, torch=torch, nn=nn, F=F, random=random, os=os, time=time, json=json, nullcontext=nullcontext,
              Dataset=Dataset, DataLoader=DataLoader, cohen_kappa_score=cohen_kappa_score, accuracy_score=accuracy_score,
              confusion_matrix=confusion_matrix, precision_score=precision_score, recall_score=recall_score,
              f1_score=f1_score, classification_report=classification_report)
    ns["CONFIG"] = {"input_dim": 32, "encoder_name": "SYN", "file_ext": ".pt", "hidden_dim": 32, "n_classes": 6, "num_heads": 8,
                    "K": 16, "ffn_expansion": 2, "num_groups": 8, "epochs": 4, "patience": 2, "early_stop_threshold": 0.001,
                    "max_grad_norm": 1.0, "n_folds": 5, "seed": 43, "use_class_weights": True}
    ns["HP_SETS"] = {"best": {"attention_temperature": 0.7, "dropout": 0.15, "optimizer": "adamw", "lr": 2e-4, "weight_decay": 1e-5,
                              "loss": "focal", "label_smoothing": 0.1, "focal_gamma": 1.0,
                              "gamma_values": [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]}}
    ns["EXPERIMENTS"] = [("ABMIL_bestHP", "best"), ("RetNet_bestHP", "best"), ("SpatialMultRetNet_bestHP", "best")]
    for i in (21, 23, 25, 27, 29, 31):          # components, models, factory, losses, metrics, EarlyStopping(+v20 train fn)
        exec(src(i), ns)
    # synthetic slides in the RAM cache of PANDADataset (cell 19) -> use a minimal stand-in dataset instead
    class SynDataset(Dataset):
        _cache = {}
        def __init__(self, ids, labels, features_dir, file_ext=None):
            self.ids, self.labels = list(ids), list(labels)
        def __len__(self):
            return len(self.ids)
        def __getitem__(self, i):
            f, c = SynDataset._cache[self.ids[i]]
            return f, c, self.labels[i], self.ids[i]
    ns["PANDADataset"] = SynDataset
    ns["collate_fn"] = lambda b: b[0]
    ns["FEATURES_DIR"] = None
    exec(NESTED_CELL, ns)
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"image_id": [f"s{i:04d}" for i in range(n)], "isup_grade": rng.integers(0, 6, n),
                       "data_provider": rng.choice(["karolinska", "radboud"], n), "kfold": rng.integers(0, 5, n)})
    for i, r in df.iterrows():
        npatch = int(rng.integers(20, 60))
        feats = torch.randn(npatch, 32) + 0.5 * r.isup_grade           # weak class signal so training is non-trivial
        coords = torch.tensor(rng.integers(0, 5000, (npatch, 2)), dtype=torch.float32)
        SynDataset._cache[r.image_id] = (feats, coords)
    with tempfile.TemporaryDirectory() as td:
        dev = torch.device("cpu")
        # property 1: inner split deterministic, stratified, disjoint from the outer fold
        a = ns["make_inner_split"](df[df.kfold != 0].reset_index(drop=True), 43, 0)
        b = ns["make_inner_split"](df[df.kfold != 0].reset_index(drop=True), 43, 0)
        assert list(a[1].image_id) == list(b[1].image_id), "inner split not deterministic"
        c = ns["make_inner_split"](df[df.kfold != 0].reset_index(drop=True), 44, 0)
        assert list(c[1].image_id) != list(a[1].image_id), "inner split does not depend on seed"
        tr, va, te, itr, iva, ote = ns["create_fold_loaders_nested"](df, 0, 43)
        assert not set(iva.image_id) & set(ote.image_id) and not set(itr.image_id) & set(ote.image_id)
        assert abs(len(iva) / (len(itr) + len(iva)) - 0.10) < 0.03
        print(f"[1] inner split OK: outer-train {len(itr)+len(iva)} -> inner-train {len(itr)} / inner-val {len(iva)}; outer-test {len(ote)}")
        for exp, hp in ns["EXPERIMENTS"]:
            fold, m = ns["_run_single_fold_nested"](0, exp, hp, df, dev, 43, td)
            rec = json.load(open(os.path.join(td, "predictions", f"{exp}_fold0_predictions.json")))
            assert len(rec["probs"]) == len(ote) and all(abs(sum(p) - 1) < 1e-4 for p in rec["probs"])
            assert rec["selection_metric"] == "inner_val_qwk" and 1 <= rec["selected_epoch"] <= rec["n_epochs_run"] <= 4
            assert rec["outer_qwk_max_over_epochs"] >= rec["outer_qwk_at_selected"] - 1e-12
            assert set(rec["slide_ids"]) == set(ote.image_id)
            ck = torch.load(os.path.join(td, "checkpoints", f"{exp}_seed43_fold0_selected.pt"), map_location="cpu", weights_only=False)
            model, _ = ns["create_model"](exp, hp)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            print(f"[2] {exp}: epochs {rec['n_epochs_run']}, selected {rec['selected_epoch']} (inner-val {rec['inner_val_best_qwk']:.3f}), "
                  f"outer at selected {rec['outer_qwk_at_selected']:.3f}, outer max {rec['outer_qwk_max_over_epochs']:.3f} (epoch {rec['outer_epoch_of_max']}), "
                  f"probs saved {len(rec['probs'])}x6, checkpoint reloads strict")
        # property 3: same seed -> identical selected weights on CPU (determinism of init + data order)
        _, m1 = ns["_run_single_fold_nested"](1, "ABMIL_bestHP", "best", df, dev, 43, td)
        r1 = json.load(open(os.path.join(td, "predictions", "ABMIL_bestHP_fold1_predictions.json")))
        _, m2 = ns["_run_single_fold_nested"](1, "ABMIL_bestHP", "best", df, dev, 43, td)
        r2 = json.load(open(os.path.join(td, "predictions", "ABMIL_bestHP_fold1_predictions.json")))
        assert r1["probs"] == r2["probs"], "CPU re-run with the same seed is not identical"
        _, _ = ns["_run_single_fold_nested"](1, "ABMIL_bestHP", "best", df, dev, 44, td)
        r3 = json.load(open(os.path.join(td, "predictions", "ABMIL_bestHP_fold1_predictions.json")))
        assert r3["probs"] != r1["probs"], "different seed gave identical run"
        print("[3] determinism OK: same seed -> identical probabilities on CPU; different seed -> different run")
    print("SELFTEST PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--print-cell", action="store_true")
    a = ap.parse_args()
    if a.print_cell:
        print(NESTED_CELL)
    if a.selftest:
        _selftest()
