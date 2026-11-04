"""Build R1_01_tcga_inference_all_uni_configs.ipynb (NCA revision: Reviewer 2 comments 4/5/6/8/13,
Reviewer 3 point 1, E17).

Model cells are copied verbatim from the v20 UNI notebook (cells 21, 23, 25) so the saved
checkpoints load with strict=True.

Extra analyses (added 2026-10-30; they run only after the published-number gate has passed):
  (1) PANDA out-of-fold re-inference of the seed-42 checkpoints, best-epoch and last-epoch states
      (E17 lower bound; out-of-fold probabilities for R2-13b and the source-fitted temperature);
  (2) bag-size subsampling of the TCGA bags (R2-6b, E26b);
  (3) inference-time top-K sweep with the same weights (R2-8i);
  (4) attention concentration (rank-1 attention) on TCGA DX / TS and the PANDA out-of-fold slides.

Usage: python make_nb01.py <project root>
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
V20 = ROOT / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb"
OUT = ROOT / "CLAM-master/final-code/09-nca-revision/R1_01_tcga_inference_all_uni_configs.ipynb"

v20 = json.loads(V20.read_text(encoding="utf-8"))
src = lambda i: "".join(v20["cells"][i]["source"])
assert "class GatedAttention" in src(21) and "class DualBranchModel" in src(23) and "def create_model" in src(25)
# K must be a plain constructor value (used as min(self.K, N) in forward), not a parameter or buffer
assert "self.K = K" in src(23) and "K_actual = min(self.K, h.size(0))" in src(23)
assert "register_buffer" not in src(21) + src(23)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


cells = [
    md(r"""
# NCA revision R1-01: TCGA-PRAD external validation for all six UNI v1 aggregators, plus four mechanism analyses

**Answers:** Reviewer 2 comment 4 (all configurations on the external cohort, UNI v1 half), comment 5 (ABMIL reproduced under our own pipeline) and Reviewer 3 point 1 (per-fold-model mean +/- SD, the reporting style of the competitor paper). The extra cells answer E17 (model selection on the evaluation fold: last-epoch vs best-epoch bound), R2-13b (PANDA out-of-fold probabilities for the detection-then-grading rule and a source-fitted temperature), R2-6b / E26b (is the TCGA bag size causal?), R2-8i (sensitivity to top-K at inference) and the rank-1 attention question (Section 4C of the assessment).

**What it does**
1. Loads the existing v20 checkpoints for the 6 bestHP UNI v1 aggregators x 5 folds (30 models), both the best-epoch and the last-epoch weights. No training.
2. Checks that every checkpoint matches its recorded PANDA fold QWK (catches overwritten files).
3. Runs every model on the TCGA-PRAD UNI v1 features: 426 cancer Diagnostic Slides + 118 benign Tissue Slides.
4. Saves per-fold-model softmax probabilities and per-slide inference time.
5. **Gate:** the RetNet ensemble must reproduce the published numbers (cancer-only argmax QWK 0.4712; full-cohort E[ISUP] QWK 0.6381; 11/118 benign decoded to ISUP 0) before any other number is trusted. The extra cells refuse to run until this gate has passed.
6. **(1) PANDA out-of-fold re-inference:** every fold model (best and last epoch) on its own held-out PANDA fold, with exactly the forward pass of the v20 evaluation (AMP, fp16-packed features, attention temperature 0.7). Gate: the best-epoch argmax must agree with the published prediction files on >= 99 % of slides in every configuration and fold.
7. **(2) Bag-size subsampling:** every TCGA bag subsampled to 128 ... 4096 patches (5 fixed random draws, coordinates kept) and run through the five-fold ensemble of all six configurations.
8. **(3) Top-K sweep:** the five top-K configurations re-run on TCGA with K in {32, 64, 128, 256, 512} and the same weights (K = 128 must reproduce step 3 exactly).
9. **(4) Attention concentration:** rank-1 attention weight, attention entropy and the number of patches holding 90 % of the attention mass, per slide and fold model (TCGA DX, TS and the PANDA out-of-fold slides). Read with a forward hook; the model code is unchanged.

**Writes only to** `CLAM_TR_Results/revision_R1/tcga_uni_all6/` and `CLAM_TR_Results/revision_R1/panda_oof_seed42/` (nothing older is overwritten). Every cell is resume-safe: if Colab disconnects, run all cells again.

**Outputs**
- `tcga_uni_all6/per_fold_probs.csv`, `summary_by_model.csv`, `summary_table.csv`, `run_info.json` (steps 1-5)
- `panda_oof_seed42/{exp}_fold{k}_{best,last}_probs.csv` (columns `slide_id,label,pred,prob_0..prob_5`) and `summary.json` (QWK best / last / best - last per configuration and fold, agreement with the published predictions)
- `tcga_uni_all6/bag_subsampling/{exp}_K{size}_draw{d}.csv` (+ `summary_per_draw.csv`, `summary_mean_over_draws.csv`)
- `tcga_uni_all6/inference_K/{exp}_K{K}.csv` (+ `summary.csv`)
- `tcga_uni_all6/attention_stats_{tcga_dx,tcga_ts,panda_oof}.csv` (+ `attention_stats_summary.csv`)
- `tcga_uni_all6/extra_analyses_manifest.json` (settings, versions, list of files)

**Runtime / GPU:** any GPU (T4 is enough), standard RAM, ~30 GB free local disk. Estimate, not measured: steps 1-5 about 1-1.5 h (mostly copying ~25 GB of TCGA features to the local disk); (1) 25-40 min (reads 17.3 GB of PANDA features from Drive); (2) 20-40 min; (3) 10-15 min; (4) about 5 min. In total about 2.5-3.5 h on a T4, less on an L4 or A100.
"""),
    code(r"""
from google.colab import drive
drive.mount('/content/drive')

import os, json, time, shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from tqdm.auto import tqdm


def _remount_drive():
    '''Re-mount Google Drive after a FUSE drop (OSError errno 107, "Transport endpoint is not connected").'''
    try:
        from google.colab import drive as _drive
    except ImportError:
        return  # not on Colab (CPU test)
    try:
        _drive.flush_and_unmount()
    except Exception as _e:
        print('   unmount skipped:', _e)
    _drive.mount('/content/drive', force_remount=True)
    print('   Drive remounted')


def _with_drive_retry(fn, what, attempts=8):
    '''Run fn(); on an OSError from the Drive mount, remount Drive and retry (15 s, 30 s, ... between attempts).'''
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except OSError as err:
            if attempt == attempts:
                raise
            wait = 15 * attempt
            print(f'\n   {what}: {err} -> remounting Drive, retry {attempt}/{attempts} in {wait} s')
            time.sleep(wait)
            _remount_drive()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
print('torch', torch.__version__)
"""),
    code(r"""
DRIVE = '/content/drive/MyDrive'
CKPT_DIR = f'{DRIVE}/CLAM_TR_Results/v20_fullscale/UNI/checkpoints'
PANDA_PRED_DIR = f'{DRIVE}/CLAM_TR_Results/v20_fullscale/UNI/predictions'
FEAT_DIRS = {'cancer': f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x',
             'benign': f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign'}
LABELS = {'cancer': f'{DRIVE}/TCGA_PRAD/labels.csv',
          'benign': f'{DRIVE}/TCGA_PRAD/labels_benign.csv'}
OUT_DIR = f'{DRIVE}/CLAM_TR_Results/revision_R1/tcga_uni_all6'
OUT_CSV = f'{OUT_DIR}/per_fold_probs.csv'
LOCAL_FEAT = '/content/local_tcga_uni'
os.makedirs(OUT_DIR, exist_ok=True)

# v20 configuration (CLAM_TR_v20_UNI_Colab.ipynb cell 6), UNI v1 input
CONFIG = {
    'input_dim': 1024, 'encoder_name': 'UNI', 'file_ext': '.pt',
    'hidden_dim': 512, 'n_classes': 6, 'num_heads': 8, 'K': 128,
    'ffn_expansion': 4, 'num_groups': 8, 'epochs': 50, 'patience': 10,
    'early_stop_threshold': 0.001, 'max_grad_norm': 1.0, 'n_folds': 5,
    'seed': 42, 'use_class_weights': True,
}
HP_SETS = {
    'default': {'attention_temperature': 1.0, 'dropout': 0.25, 'optimizer': 'adam', 'lr': 1e-4,
                'weight_decay': 1e-5, 'loss': 'ce', 'label_smoothing': 0.1, 'focal_gamma': None,
                'gamma_values': [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99]},
    'best': {'attention_temperature': 0.7, 'dropout': 0.15, 'optimizer': 'adamw', 'lr': 1e-4,
             'weight_decay': 1e-5, 'loss': 'focal', 'label_smoothing': 0.1, 'focal_gamma': 1.0,
             'gamma_values': [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]},
}
AGGS = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
EXPERIMENTS = [(f'{a}_bestHP', 'best') for a in AGGS]
EXPECTED_PARAMS = {'ABMIL': 790791, 'DualBranch': 790791, 'SpatialMult': 1839879,
                   'SpatialAdd': 1839879, 'RetNet': 4204295, 'SpatialMultRetNet': 4204295}

# Published RetNet numbers this run must reproduce (gate in the last cell)
GATE = {'cancer_R1': 0.4712, 'full_R2': 0.6381, 'benign_isup0_R2': 11}
print('Output folder:', OUT_DIR)
"""),
    md("## Model code (verbatim from `CLAM_TR_v20_UNI_Colab.ipynb` cells 21, 23 and 25)"),
    code(src(21)),
    code(src(23)),
    code(src(25)),
    md("## Load the 30 checkpoints and check them against the recorded PANDA fold QWKs\n\n"
       "The best-epoch weights (`best_model_state_dict`, the published models) are loaded onto the GPU. The last-epoch "
       "weights (`model_state_dict`, the state after the final epoch that was run) and the checkpoint metadata are kept "
       "on the CPU for the E17 analysis in extra cell (1)."),
    code(r"""
def qwk(y, yhat):
    return cohen_kappa_score(y, yhat, weights='quadratic', labels=list(range(6)))

models, problems = {}, []
last_states, ckpt_meta = {}, {}      # last-epoch weights + metadata, used by extra cell (1)
for exp, hp_name in EXPERIMENTS:
    agg = exp.replace('_bestHP', '')
    for fold in range(5):
        ck = _with_drive_retry(lambda: torch.load(f'{CKPT_DIR}/{exp}_fold{fold}_epoch.pt', map_location='cpu', weights_only=False),
                               f'{exp}_fold{fold} checkpoint')
        state = ck.get('best_model_state_dict')
        assert state is not None, f'{exp} fold {fold}: no best_model_state_dict in checkpoint'
        assert ck.get('model_state_dict') is not None, f'{exp} fold {fold}: no model_state_dict (last epoch) in checkpoint'
        last_states[(agg, fold)] = ck['model_state_dict']
        m, hp = create_model(exp, hp_name)
        n_params = sum(p.numel() for p in m.parameters())
        assert n_params == EXPECTED_PARAMS[agg], (exp, n_params)
        m.load_state_dict(state, strict=True)
        models[(agg, fold)] = m.to(device).eval()

        meta = json.load(open(f'{CKPT_DIR}/{exp}_fold{fold}_epoch_meta.json'))
        ckpt_meta[(agg, fold)] = meta
        pred = json.load(open(f'{PANDA_PRED_DIR}/{exp}_fold{fold}_predictions.json'))
        fold_qwk = qwk(pred['labels'], pred['predictions'])
        ok = abs(meta['best_qwk'] - fold_qwk) < 1e-6
        if not ok:
            problems.append((exp, fold, meta['best_qwk'], fold_qwk))
        print(f'{exp:26s} fold {fold}: best_epoch {meta["best_epoch"]:>2}  best_qwk {meta["best_qwk"]:.4f}  '
              f'PANDA prediction file {fold_qwk:.4f}  {"OK" if ok else "MISMATCH"}')
        del ck

assert not problems, f'Checkpoint / prediction mismatch: {problems}'
print(f'\nLoaded {len(models)} models; all match their recorded PANDA fold QWK.')
"""),
    md("## Copy TCGA features from Drive to the local disk (avoids Drive read errors; resume-safe)"),
    code(r"""
labels = _with_drive_retry(lambda: pd.concat([
    pd.read_csv(LABELS['cancer'])[['slide_id', 'isup_grade']].assign(cohort='cancer'),
    pd.read_csv(LABELS['benign'])[['slide_id', 'isup_grade']].assign(cohort='benign'),
], ignore_index=True), 'labels')
print(labels.groupby('cohort').size())

for cohort, d in FEAT_DIRS.items():
    dst_dir = os.path.join(LOCAL_FEAT, cohort)
    os.makedirs(dst_dir, exist_ok=True)
    files = sorted(_with_drive_retry(lambda: [f for f in os.listdir(d) if f.endswith('.pt')], f'list {cohort}'))
    copied = 0
    for f in tqdm(files, desc=f'copy {cohort}'):
        src_p, dst_p = os.path.join(d, f), os.path.join(dst_dir, f)

        def _copy_one():
            # resume-safe: a complete copy (same size) is skipped; a partial copy never carries the final name
            if os.path.exists(dst_p) and os.path.getsize(dst_p) == os.path.getsize(src_p):
                return 0
            shutil.copyfile(src_p, dst_p + '.part')
            if os.path.getsize(dst_p + '.part') != os.path.getsize(src_p):
                raise OSError(f'size mismatch after copy: {f}')
            os.replace(dst_p + '.part', dst_p)
            return 1

        copied += _with_drive_retry(_copy_one, f)
    print(f'{cohort}: {len(files)} feature files ({copied} copied now)')
"""),
    md("## Inference: every slide through all 30 models (attention temperature 0.7, as in training)"),
    code(r"""
T_ATTN = HP_SETS['best']['attention_temperature']
P = [f'p{i}' for i in range(6)]
COLS = ['slide_id', 'cohort', 'true_isup', 'aggregator', 'fold', 'n_patches', 'ms'] + P

if os.path.exists(OUT_CSV):
    prev = pd.read_csv(OUT_CSV)
    complete = prev.groupby('slide_id').size()
    done = set(complete[complete == len(models)].index)
    rows = prev[prev['slide_id'].isin(done)].to_dict('records')
    print(f'Resuming: {len(done)} slides already done')
else:
    done, rows = set(), []

todo = labels[~labels['slide_id'].isin(done)]
missing = []
for i, r in enumerate(tqdm(todo.itertuples(index=False), total=len(todo), desc='slides')):
    path = os.path.join(LOCAL_FEAT, r.cohort, f'{r.slide_id}.pt')
    if not os.path.exists(path):
        missing.append(r.slide_id)
        continue
    d = torch.load(path, map_location='cpu', weights_only=False)
    x = d['features'].float().to(device)
    c = d['coords'].float().to(device)
    with torch.inference_mode():
        for (agg, fold), m in models.items():
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            p = F.softmax(m(x, c, temperature=T_ATTN), dim=-1)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            p = p.float().cpu().numpy()
            rows.append({'slide_id': r.slide_id, 'cohort': r.cohort, 'true_isup': int(r.isup_grade),
                         'aggregator': agg, 'fold': fold, 'n_patches': int(x.shape[0]), 'ms': round(ms, 3),
                         **{P[k]: float(p[k]) for k in range(6)}})
    if (i + 1) % 25 == 0:
        pd.DataFrame(rows, columns=COLS).to_csv(OUT_CSV, index=False)

pd.DataFrame(rows, columns=COLS).to_csv(OUT_CSV, index=False)
print(f'Saved {OUT_CSV} ({len(rows)} rows). Missing feature files: {len(missing)} {missing[:5]}')
"""),
    md("## Gate (must reproduce the published RetNet numbers) and summary"),
    code(r"""
df = pd.read_csv(OUT_CSV)
assert df.groupby('slide_id').size().eq(len(models)).all(), 'some slides are incomplete: re-run the inference cell'

def r1(pr):                       # argmax
    return pr.argmax(1)

def r2(pr):                       # expected value at T = 1, rounded (same as audit_dspa_decision_rule_sweep.py)
    return np.clip(np.round((pr * np.arange(6)).sum(1)).astype(int), 0, 5)

def metrics(sub):
    y, pr = sub['true_isup'].values, sub[P].values
    can = sub['cohort'].values == 'cancer'
    return {'cancer_R1': qwk(y[can], r1(pr[can])), 'cancer_R2': qwk(y[can], r2(pr[can])),
            'full_R1': qwk(y, r1(pr)), 'full_R2': qwk(y, r2(pr)),
            'benign_isup0_R1': int((r1(pr[~can]) == 0).sum()), 'benign_isup0_R2': int((r2(pr[~can]) == 0).sum()),
            'n_cancer': int(can.sum()), 'n_benign': int((~can).sum())}

ens = df.groupby(['aggregator', 'slide_id', 'cohort', 'true_isup'], as_index=False)[P].mean()
out = []
for agg in AGGS:
    e = metrics(ens[ens['aggregator'] == agg])
    out.append({'aggregator': agg, 'level': 'ensemble', **e})
    for fold in range(5):
        out.append({'aggregator': agg, 'level': f'fold{fold}', **metrics(df[(df['aggregator'] == agg) & (df['fold'] == fold)])})
summary = pd.DataFrame(out)
summary.to_csv(f'{OUT_DIR}/summary_by_model.csv', index=False)

g = summary[(summary['aggregator'] == 'RetNet') & (summary['level'] == 'ensemble')].iloc[0]
print(f"GATE  RetNet ensemble: cancer argmax QWK {g['cancer_R1']:.4f} (published {GATE['cancer_R1']}), "
      f"full E[ISUP] QWK {g['full_R2']:.4f} (published {GATE['full_R2']}), "
      f"benign ISUP0 {g['benign_isup0_R2']} (published {GATE['benign_isup0_R2']})")
assert abs(g['cancer_R1'] - GATE['cancer_R1']) < 0.002 and abs(g['full_R2'] - GATE['full_R2']) < 0.002 \
    and g['benign_isup0_R2'] == GATE['benign_isup0_R2'], 'GATE FAILED: do not use these results; inspect the output'
print('GATE PASSED\n')
GATE_PASSED = True                # the extra analyses below check this flag

fold_rows = summary[summary['level'] != 'ensemble']
table = []
for agg in AGGS:
    e = summary[(summary['aggregator'] == agg) & (summary['level'] == 'ensemble')].iloc[0]
    f = fold_rows[fold_rows['aggregator'] == agg]
    table.append({'aggregator': agg,
                  'ens_cancer_R1': e['cancer_R1'], 'ens_cancer_R2': e['cancer_R2'],
                  'ens_full_R1': e['full_R1'], 'ens_full_R2': e['full_R2'],
                  'folds_full_R2_mean': f['full_R2'].mean(), 'folds_full_R2_sd': f['full_R2'].std(ddof=1),
                  'folds_cancer_R1_mean': f['cancer_R1'].mean(), 'folds_cancer_R1_sd': f['cancer_R1'].std(ddof=1),
                  'benign_isup0_R2': e['benign_isup0_R2']})
table = pd.DataFrame(table)
table.to_csv(f'{OUT_DIR}/summary_table.csv', index=False)
print(table.round(4).to_string(index=False))

timing = df.groupby('aggregator')['ms'].median()
json.dump({'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
           'torch': torch.__version__, 'median_ms_per_slide': timing.round(2).to_dict(),
           'median_patches_per_slide': float(df.drop_duplicates('slide_id')['n_patches'].median())},
          open(f'{OUT_DIR}/run_info.json', 'w'), indent=2)
print('\nMedian aggregator inference time per slide (ms):')
print(timing.round(2).to_string())
print(f'\nMain inference done (files in {OUT_DIR}). The extra analyses below continue automatically.')
"""),
    md(r"""
## Extra analyses (run only after the gate above has passed)

Shared rules for the four analyses:
- **TCGA forward pass** = exactly the inference cell above (and the published TCGA audit): fp32, no autocast, attention temperature 0.7, coordinates passed to every model (models without `needs_coords` ignore them), five-fold softmax-mean ensemble, R1 = argmax, R2 = E[ISUP] at T = 1 rounded (the `r1` / `r2` functions of the gate cell).
- **PANDA forward pass** = exactly the v20 final evaluation (cell 31 `train_one_fold` after `load_state_dict(best_state)`): eager model in eval mode, `torch.no_grad`, AMP autocast on CUDA, attention temperature 0.7, coordinates only for `needs_coords` models, and the features rounded to float16 because v20 packed all PANDA features on the GPU in float16 (cell 19); the coordinates are kept in float32 (float16 overflows above 65,504 px for 15 PANDA slides and the spatial heads return NaN -- rows affected by the earlier rounding are repaired at the start of extra cell (1)). This is what makes the >= 99 % agreement gate meaningful.
- **Attention** is read with a forward hook on `model.attention` (the gated-attention module). Its output is the raw score vector; `softmax(scores, dim=0)` is exactly the attention the model uses (ABMIL pools all patches with it; the CLAM branch of the dual-branch models takes its top-K entries without renormalisation). The hook only stores a reference, so the model code and every output are unchanged (checked in the next cell).
- **Top-K** is a constructor value (`DualBranchModel.K`, used as `min(K, N)` in `forward`), not a learned parameter: the state dict is identical for every K, so the same weights load with `strict=True`. ABMIL has no top-K (it pools all patches).
- Every cell writes atomically (temporary file, then rename) and skips work whose complete output already exists.
"""),
    code(r"""
# Shared helpers for the four extra analyses. No new model code: every forward pass goes through the verbatim
# v20 classes above; attention is read with a forward hook.
import collections, concurrent.futures, contextlib, hashlib, itertools, math, pickle, platform, zlib
from datetime import datetime
import sklearn

assert globals().get('GATE_PASSED', False), 'Run the gate cell above first: the extra analyses are only trusted after it passes'

R1_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R1'
FOLDS = sorted({f for (_, f) in models})
TOPK_AGGS = [a for a in AGGS if hasattr(models[(a, FOLDS[0])], 'K')]   # dual-branch models; ABMIL pools all patches
EP = [f'prob_{i}' for i in range(6)]                                      # five-fold-mean (ensemble) probabilities
USE_AMP = device.type == 'cuda'
PANDA_FP16_PACKED = True       # v20 UNI v1 packed all PANDA features and coordinates on the GPU in float16 (cell 19)

# TCGA slides that went through the gate-checked inference, with their full-bag per-fold-model probabilities
_gate_df = pd.read_csv(OUT_CSV)
tcga = labels[labels['slide_id'].isin(set(_gate_df['slide_id']))].reset_index(drop=True)
full_probs = {(r.slide_id, r.aggregator, int(r.fold)): np.array([r.p0, r.p1, r.p2, r.p3, r.p4, r.p5], dtype=np.float64)
              for r in _gate_df.itertuples(index=False)}
n_patches_of = _gate_df.drop_duplicates('slide_id').set_index('slide_id')['n_patches'].astype(int).to_dict()
del _gate_df
print(f'{len(tcga)} TCGA slides ({int((tcga.cohort == "cancer").sum())} DX, {int((tcga.cohort == "benign").sum())} TS); '
      f'folds {FOLDS}; top-K configurations {TOPK_AGGS}')


def tcga_forward(m, x, c):
    '''Forward used for every TCGA number in this notebook: the same call as the inference cell above and the
    published TCGA audit (fp32, no autocast, attention temperature 0.7, coordinates passed to every model).
    Call inside torch.inference_mode().'''
    return F.softmax(m(x, c, temperature=T_ATTN), dim=-1)


def v20_inputs(feats, coords):
    '''PANDA inputs as the v20 UNI v1 run saw them: features packed on the GPU in float16 and cast back to float32 per
    slide (cell 19, PANDADataset.move_to_gpu and __getitem__). The coordinates are NOT rounded (31 Oct 2026): float16
    overflows above 65,504 px for 15 PANDA slides, which made the three spatial configurations return NaN, whereas the
    published prediction files are finite for those slides (an fp32 forward agrees with them on 15/15).'''
    if PANDA_FP16_PACKED:
        feats = feats.half().float()    # coordinates stay float32 (31 Oct 2026): .half() overflows to inf above 65,504 px
                                        # for 15 PANDA slides and the spatial heads return NaN; the published files are finite there
    return feats.to(device), coords.to(device)


def v20_eval_logits(m, x, c):
    '''v20 final evaluation (cell 31, train_one_fold after load_state_dict(best_state)): eager model, eval mode,
    torch.no_grad, AMP autocast on CUDA, attention temperature 0.7, coordinates only for needs_coords models.'''
    amp = torch.amp.autocast('cuda') if USE_AMP else contextlib.nullcontext()
    with torch.no_grad(), amp:
        return m(x, c, T_ATTN) if m.needs_coords else m(x, temperature=T_ATTN)


class AttentionTap:
    '''Read-only forward hook on model.attention (GatedAttention). Its output is the raw score vector A (already
    divided by the attention temperature); softmax(A, dim=0) is exactly the attention the model uses.'''
    def __init__(self, model):
        self.scores = None
        self._handle = model.attention.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.scores = output.detach()

    def remove(self):
        self._handle.remove()


def attention_stats(scores, k_ref=128):
    '''Attention concentration of one slide: rank-1 weight, entropy (nats; normalised by log N), effective number
    of patches exp(H), number / fraction of patches holding 90 % of the mass, and the mass on the top-k_ref
    patches (= total weight of the CLAM branch of the dual-branch models at K = 128).'''
    a = torch.softmax(scores.float(), dim=0)
    n = int(a.numel())
    s = torch.sort(a, descending=True).values
    n90 = min(int((torch.cumsum(s, 0) < 0.9).sum().item()) + 1, n)
    H = float(torch.special.entr(a).sum().item())
    return {'n_patches': n, 'max_attn': float(s[0].item()), 'entropy': H,
            'entropy_norm': H / math.log(n) if n > 1 else 0.0, 'eff_n': math.exp(H),
            'n90': n90, 'n90_frac': n90 / n, 'topk_mass': float(s[:min(k_ref, n)].sum().item())}


def prob_row(base, fold_probs):
    '''One output row: identifying columns, five-fold-mean probabilities prob_0..prob_5, pred_R1 (argmax) and
    pred_R2 (E[ISUP] at T = 1, rounded; the r1 / r2 rules of the gate cell), and the per-fold-model
    probabilities f{k}_prob_{i}.'''
    Pf = np.stack([np.asarray(fold_probs[k], dtype=np.float64) for k in FOLDS])
    e = Pf.mean(0)
    row = dict(base)
    row['pred_R1'] = int(r1(e[None])[0])
    row['pred_R2'] = int(r2(e[None])[0])
    row.update({EP[i]: float(e[i]) for i in range(6)})
    row.update({f'f{k}_prob_{i}': float(Pf[j, i]) for j, k in enumerate(FOLDS) for i in range(6)})
    return row


SUBSAMPLE_SEED = 20261030

def subset_indices(slide_id, n, size, draw):
    '''Reproducible random patch subset (without replacement, original patch order kept). The same subset is
    used for every configuration and fold model, so configurations are compared on identical bags.'''
    rng = np.random.default_rng([SUBSAMPLE_SEED, zlib.crc32(slide_id.encode()), int(size), int(draw)])
    return np.sort(rng.choice(n, size=int(size), replace=False))


def idx_hash(idx):
    return hashlib.sha1(np.ascontiguousarray(idx, dtype=np.int64).tobytes()).hexdigest()[:12]


def build_with_K(agg, fold, K):
    '''Rebuild a fold model with another top-K and load the same best-epoch weights (strict).'''
    backup = CONFIG['K']
    CONFIG['K'] = K
    try:
        m, _ = create_model(f'{agg}_bestHP', 'best')
    finally:
        CONFIG['K'] = backup
    m.load_state_dict(models[(agg, fold)].state_dict(), strict=True)
    assert m.K == K
    return m.to(device).eval()


def load_with_retry(path, tries=3):
    '''torch.load with retries; a Drive-mount drop (OSError) triggers a remount via _with_drive_retry.'''
    def _load():
        return torch.load(path, map_location='cpu', weights_only=False)
    for t in range(tries):
        try:
            return _with_drive_retry(_load, os.path.basename(path))
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(3 * (t + 1))


def unpack_v20_pt(data):
    '''Same unpacking as v20 PANDADataset._load_one for .pt feature files.'''
    if isinstance(data, dict):
        feats = data.get('features', data.get('embeddings', list(data.values())[0]))
        feats = torch.tensor(feats, dtype=torch.float32) if isinstance(feats, np.ndarray) else feats.float()
        if feats.ndim == 3:
            feats = feats.squeeze(0)
        if 'coords' in data or 'coordinates' in data:
            coords = data.get('coords', data.get('coordinates'))
            coords = torch.tensor(coords, dtype=torch.float32) if isinstance(coords, np.ndarray) else coords.float()
            if coords.ndim == 3:
                coords = coords.squeeze(0)
        else:
            coords = torch.zeros(feats.shape[0], 2, dtype=torch.float32)
    else:
        feats = data.float()
        if feats.ndim == 3:
            feats = feats.squeeze(0)
        coords = torch.zeros(feats.shape[0], 2, dtype=torch.float32)
    return feats, coords


def load_tcga_local(r):
    d = load_with_retry(os.path.join(LOCAL_FEAT, r.cohort, f'{r.slide_id}.pt'))
    return d['features'].float(), d['coords'].float()


_END = object()

def prefetch(items, load_fn, workers=4, window=8):
    '''Yield (item, load_fn(item)) in input order with at most `window` files loading in parallel (bounded RAM).'''
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(items)
        pending = collections.deque((i, ex.submit(load_fn, i)) for i in itertools.islice(it, window))
        while pending:
            item, fut = pending.popleft()
            nxt = next(it, _END)
            if nxt is not _END:
                pending.append((nxt, ex.submit(load_fn, nxt)))
            yield item, fut.result()


def save_csv(frame, path):
    tmp = path + '.tmp'
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=2, default=_jsonable)
    os.replace(tmp, path)


def save_pickle(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        pickle.dump(obj, fh, protocol=4)
    os.replace(tmp, path)


def csv_complete(path, n_rows):
    if not os.path.exists(path):
        return False
    try:
        return len(pd.read_csv(path, usecols=['slide_id'])) == n_rows
    except Exception:
        return False


def env_info():
    return {'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            'torch': torch.__version__, 'cuda': torch.version.cuda, 'numpy': np.__version__,
            'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'python': platform.python_version(),
            'time': datetime.now().isoformat(timespec='seconds')}


# Self-check on a synthetic bag: the hook leaves every output unchanged, and K is not a learned parameter
_g = torch.Generator().manual_seed(0)
_x = torch.randn(300, CONFIG['input_dim'], generator=_g).to(device)
_c = (torch.randint(0, 60, (300, 2), generator=_g) * 256).float().to(device)
for _a in AGGS:
    _m = models[(_a, FOLDS[0])]
    with torch.inference_mode():
        _p0 = tcga_forward(_m, _x, _c)
        _tap = AttentionTap(_m)
        _p1 = tcga_forward(_m, _x, _c)
        _tap.remove()
    assert _tap.scores is not None and tuple(_tap.scores.shape) == (300,), _a
    assert float((_p0 - _p1).abs().max()) <= 1e-6, f'{_a}: the attention hook changed the output'
    if _a in TOPK_AGGS:
        _m32 = build_with_K(_a, FOLDS[0], 32)
        assert list(_m32.state_dict()) == list(_m.state_dict()), f'{_a}: state dict depends on K'
        del _m32
assert 'ABMIL' not in TOPK_AGGS
del _x, _c, _p0, _p1, _tap, _m
print('Helpers ready: the attention hook leaves outputs unchanged; top-K is a constructor value '
      '(identical state dict for every K, strict load); ABMIL has no top-K.')
"""),
    md(r"""
### (1) PANDA out-of-fold re-inference with the seed-42 checkpoints (E17 lower bound; probabilities for R2-13b)

Every fold model is evaluated on its own held-out PANDA fold (the Kaggle 1st-place `kfold` column used by v20; the slide sets are asserted identical to the published prediction files and to the fold sizes 1,803 / 1,787 / 1,816 / 1,933 / 1,789), twice: with the best-epoch weights (the published models, selected on this same fold) and with the last-epoch weights (the state after the final epoch that was run, which no epoch selection touched; early stopping still watched the fold). QWK(best) - QWK(last) per configuration and fold is the cheap E17 bound; the proper estimate comes from the nested re-runs (R1_02n).

**Gate:** the best-epoch argmax must agree with `v20_fullscale/UNI/predictions/{exp}_fold{k}_predictions.json` on >= 99 % of slides in every configuration and fold, otherwise the cell stops before writing that fold.

The probability files (`slide_id,label,pred,prob_0..prob_5`; `pred` = argmax of the v20 forward) are the input for the two-stage detection rule (R2-13b) and the source-fitted temperature. The same pass records the attention statistics of the best-epoch models on the fp32 TCGA-identical forward (file `attention_stats_panda_oof.csv`, used in extra cell 4) and an fp32-vs-v20-forward agreement check (`summary.json`). Reads ~17 GB of PANDA features from Drive (8 threads, bounded memory); resume-safe per fold.
"""),
    code(r"""
# (1) PANDA out-of-fold re-inference with the seed-42 checkpoints: best-epoch and last-epoch states
PANDA_FEAT_DIR = f'{DRIVE}/UNI_features'
PANDA_CSV = (f'{DRIVE}/panda-data/prostate-cancer-grade-assessment/Kaggle-PANDA-1st-place-solution-master/'
             'input/train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv')       # LABELS_PATH of v20 cell 6
OOF_DIR = f'{R1_ROOT}/panda_oof_seed42'
OOF_SUMMARY = f'{OOF_DIR}/summary.json'
ATT_PANDA = f'{OUT_DIR}/attention_stats_panda_oof.csv'
EXPECTED_FOLD_SIZES = {0: 1803, 1: 1787, 2: 1816, 3: 1933, 4: 1789}
AGREE_MIN = 0.99
PCOLS = ['slide_id', 'label', 'pred'] + EP
os.makedirs(OOF_DIR, exist_ok=True)

kag = pd.read_csv(PANDA_CSV, dtype={'image_id': str})
if kag['kfold'].min() == 1:                          # v20 cell 37 converts kfold 1-5 to 0-4
    kag['kfold'] = kag['kfold'] - 1
kfold_of = dict(zip(kag['image_id'], kag['kfold'].astype(int)))
label_of = dict(zip(kag['image_id'], kag['isup_grade'].astype(int)))
have_feat = {f[:-3] for f in os.listdir(PANDA_FEAT_DIR) if f.endswith('.pt')}

saved_pred, fold_ids = {}, {}
for k in FOLDS:
    for a in AGGS:
        pj = json.load(open(f'{PANDA_PRED_DIR}/{a}_bestHP_fold{k}_predictions.json'))
        assert all(label_of[s] == int(y) for s, y in zip(pj['slide_ids'], pj['labels'])), f'{a} fold {k}: labels differ from the CSV'
        saved_pred[(a, k)] = {s: int(v) for s, v in zip(pj['slide_ids'], pj['predictions'])}
    ref = set(saved_pred[(AGGS[0], k)])
    assert all(set(saved_pred[(a, k)]) == ref for a in AGGS), f'fold {k}: configurations were evaluated on different slides'
    csv_k = {s for s, f in kfold_of.items() if f == k and s in have_feat}
    assert csv_k == ref, (f'fold {k}: kfold == {k} in the Kaggle CSV (with features) has {len(csv_k)} slides, '
                          f'the published predictions {len(ref)}')
    assert len(ref) == EXPECTED_FOLD_SIZES[k], f'fold {k}: {len(ref)} slides, expected {EXPECTED_FOLD_SIZES[k]}'
    fold_ids[k] = sorted(ref)
print('PANDA folds identical to the published prediction files and the Kaggle CSV:', {k: len(v) for k, v in fold_ids.items()})


def oof_path(a, k, state):
    return f'{OOF_DIR}/{a}_bestHP_fold{k}_{state}_probs.csv'


def load_panda(sid):
    return unpack_v20_pt(load_with_retry(os.path.join(PANDA_FEAT_DIR, f'{sid}.pt')))


oof_summary = json.load(open(OOF_SUMMARY)) if os.path.exists(OOF_SUMMARY) else {'folds': {}}
att_panda = pd.read_csv(ATT_PANDA) if os.path.exists(ATT_PANDA) else pd.DataFrame()


def panda_fold_done(k):
    return (str(k) in oof_summary['folds']
            and all(csv_complete(oof_path(a, k, s), len(fold_ids[k])) for a in AGGS for s in ('best', 'last'))
            and len(att_panda) > 0 and int((att_panda['fold'] == k).sum()) == len(AGGS) * len(fold_ids[k]))


# Repair (31 Oct 2026): rows whose probabilities are not finite. Until 30 Oct 2026 v20_inputs rounded the coordinates to
# float16 as well, which overflows to inf for the 15 PANDA slides with coordinates above 65,504 px and made the three
# spatial configurations return NaN (15 rows per state and configuration; the published predictions are finite there).
# A few last-epoch rows of RetNet overflow under AMP and are recomputed in fp32 without autocast. Idempotent.
def _finite_forward(m, feats, coords):
    x16, c32 = feats.half().float().to(device), coords.float().to(device)
    logits = v20_eval_logits(m, x16, c32)
    how = 'amp_coords_fp32'
    if not torch.isfinite(logits).all():
        with torch.inference_mode():
            logits = m(feats.to(device), c32, T_ATTN) if m.needs_coords else m(feats.to(device), temperature=T_ATTN)
        how = 'fp32_no_autocast'
    return logits.float(), how


repaired = {}
for k in FOLDS:
    for a in AGGS:
        for s in ('best', 'last'):
            p = oof_path(a, k, s)
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p, dtype={'slide_id': str})
            bad = df.index[~np.isfinite(df[EP].to_numpy(dtype=float)).all(axis=1)].tolist()
            if not bad:
                continue
            if s == 'best':
                m = models[(a, k)]
            else:
                m, _ = create_model(f'{a}_bestHP', 'best')
                m.load_state_dict(last_states[(a, k)], strict=True)
                m = m.to(device).eval()
            rows = []
            for i in bad:
                sid = df.at[i, 'slide_id']
                feats, coords = load_panda(sid)
                logits, how = _finite_forward(m, feats, coords)
                finite = bool(torch.isfinite(logits).all())
                if finite:
                    df.loc[i, 'pred'] = int(logits.argmax().item())
                    df.loc[i, EP] = F.softmax(logits, dim=-1).cpu().numpy()
                rows.append({'slide_id': sid, 'finite': finite, 'forward': how,
                             'max_abs_coord': float(coords.abs().max()) if coords.numel() else 0.0})
            save_csv(df, p)
            repaired[f'{a}|{k}|{s}'] = rows
            if s == 'last':
                del m
if repaired:
    for key in repaired:
        a, k, s = key.split('|')
        k = int(k)
        fs = oof_summary['folds'].get(str(k), {}).get(a)
        if fs is None:
            continue
        dfb = pd.read_csv(oof_path(a, k, 'best'), dtype={'slide_id': str})
        dfl = pd.read_csv(oof_path(a, k, 'last'), dtype={'slide_id': str})
        published = np.array([saved_pred[(a, k)][x] for x in dfb['slide_id']])
        fs.update({'qwk_best': qwk(dfb['label'], dfb['pred']), 'qwk_last': qwk(dfl['label'], dfl['pred']),
                   'agree_best_vs_published': float((dfb['pred'].values == published).mean()),
                   'agree_last_vs_published': float((dfl['pred'].values == published).mean()),
                   'n_best_differs_from_published': int((dfb['pred'].values != published).sum())})
        fs['best_minus_last'] = fs['qwk_best'] - fs['qwk_last']
    oof_summary.setdefault('repairs', []).append({
        'date': datetime.now().isoformat(timespec='seconds'),
        'what': 'non-finite probability rows recomputed with float32 coordinates (float16 overflow above 65,504 px)',
        'rows': repaired})
    save_json(oof_summary, OOF_SUMMARY)
    print(f'repaired non-finite rows in {len(repaired)} files: ' + ', '.join(f'{k} ({len(v)})' for k, v in repaired.items()))


for k in FOLDS:
    if panda_fold_done(k):
        print(f'fold {k}: already done')
        continue
    t_fold = time.time()
    best = {a: models[(a, k)] for a in AGGS}
    last = {}
    for a in AGGS:
        m_last, _ = create_model(f'{a}_bestHP', 'best')
        m_last.load_state_dict(last_states[(a, k)], strict=True)
        last[a] = m_last.to(device).eval()
    taps = {a: AttentionTap(best[a]) for a in AGGS}
    res = {(a, s): [] for a in AGGS for s in ('best', 'last')}
    att_rows, agree32, maxdp, n_coord_overflow = [], collections.Counter(), collections.defaultdict(float), 0
    try:
        for sid, (feats, coords) in tqdm(prefetch(fold_ids[k], load_panda, workers=8, window=32),
                                         total=len(fold_ids[k]), desc=f'PANDA fold {k}'):
            y = label_of[sid]
            x16, c16 = v20_inputs(feats, coords)          # exact v20 evaluation inputs
            x32, c32 = feats.to(device), coords.to(device)
            n_coord_overflow += int(coords.numel() > 0 and float(coords.abs().max()) > 65504)
            for a in AGGS:
                for s, m in (('best', best[a]), ('last', last[a])):
                    logits = v20_eval_logits(m, x16, c16)
                    pr = F.softmax(logits.float(), dim=-1).cpu().numpy()
                    res[(a, s)].append([sid, y, int(logits.argmax().item())] + [float(v) for v in pr])
                with torch.inference_mode():                 # fp32 forward of the best state (= TCGA path)
                    p32 = tcga_forward(best[a], x32, c32).cpu().numpy()
                att_rows.append({'slide_id': sid, 'cohort': 'panda_oof', 'true_isup': y, 'aggregator': a, 'fold': k,
                                 'state': 'best', **attention_stats(taps[a].scores),
                                 'pred_R1_fold_model': int(p32.argmax())})
                v20_best = res[(a, 'best')][-1]
                agree32[a] += int(int(p32.argmax()) == v20_best[2])
                maxdp[a] = max(maxdp[a], float(np.abs(p32 - np.array(v20_best[3:])).max()))
    finally:
        for t in taps.values():
            t.remove()

    fold_sum, failures = {}, []
    for a in AGGS:
        dfb = pd.DataFrame(res[(a, 'best')], columns=PCOLS)
        dfl = pd.DataFrame(res[(a, 'last')], columns=PCOLS)
        published = np.array([saved_pred[(a, k)][s] for s in dfb['slide_id']])
        agree_b = float((dfb['pred'].values == published).mean())
        agree_l = float((dfl['pred'].values == published).mean())
        q_b, q_l, q_pub = qwk(dfb['label'], dfb['pred']), qwk(dfl['label'], dfl['pred']), qwk(dfb['label'], published)
        meta = ckpt_meta[(a, k)]
        fold_sum[a] = {'n_slides': len(dfb), 'qwk_best': q_b, 'qwk_last': q_l, 'best_minus_last': q_b - q_l,
                       'qwk_published_predictions': q_pub, 'agree_best_vs_published': agree_b,
                       'agree_last_vs_published': agree_l, 'n_best_differs_from_published': int((dfb['pred'].values != published).sum()),
                       'agree_fp32_vs_v20_forward': agree32[a] / len(dfb),
                       'max_abs_prob_diff_fp32_vs_v20_forward': maxdp[a],
                       'best_epoch': meta.get('best_epoch'), 'last_epoch': meta.get('epoch', -1) + 1,
                       'early_stop_counter': meta.get('early_stop_counter'), 'meta_best_qwk': meta.get('best_qwk'),
                       'n_slides_coords_above_fp16_max': n_coord_overflow}
        print(f'fold {k} {a:18s} agreement {agree_b:.4f} | QWK best {q_b:.4f} (published {q_pub:.4f}) '
              f'last {q_l:.4f} | best - last {q_b - q_l:+.4f} | epoch best {meta.get("best_epoch")} '
              f'last {meta.get("epoch", -1) + 1} | fp32 agreement {agree32[a] / len(dfb):.4f}')
        if agree_b < AGREE_MIN:
            failures.append((a, round(agree_b, 4)))
    if failures:
        save_json({'fold': k, 'failures': failures, 'fold_summary': fold_sum}, f'{OOF_DIR}/GATE_FAILED_fold{k}.json')
        raise AssertionError(f'PANDA GATE FAILED (fold {k}, agreement < {AGREE_MIN}): {failures}. '
                             'Do not use these results; inspect the output.')
    for a in AGGS:
        for s in ('best', 'last'):
            save_csv(pd.DataFrame(res[(a, s)], columns=PCOLS), oof_path(a, k, s))
    keep = att_panda[att_panda['fold'] != k] if len(att_panda) else att_panda
    att_panda = pd.concat([keep, pd.DataFrame(att_rows)], ignore_index=True)
    save_csv(att_panda, ATT_PANDA)
    oof_summary['folds'][str(k)] = fold_sum
    save_json(oof_summary, OOF_SUMMARY)
    del last, res, taps
    print(f'fold {k}: done in {(time.time() - t_fold) / 60:.1f} min')

per_cfg = {}
for a in AGGS:
    fs = [oof_summary['folds'][str(k)][a] for k in FOLDS]
    d = np.array([f['best_minus_last'] for f in fs])
    qb, ql = np.array([f['qwk_best'] for f in fs]), np.array([f['qwk_last'] for f in fs])
    pb = pd.concat([pd.read_csv(oof_path(a, k, 'best')) for k in FOLDS])
    pl = pd.concat([pd.read_csv(oof_path(a, k, 'last')) for k in FOLDS])
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else None
    per_cfg[a] = {'qwk_best_mean': float(qb.mean()), 'qwk_best_sd': sd(qb),
                  'qwk_last_mean': float(ql.mean()), 'qwk_last_sd': sd(ql),
                  'best_minus_last_mean': float(d.mean()), 'best_minus_last_sd': sd(d),
                  'best_minus_last_min': float(d.min()), 'best_minus_last_max': float(d.max()),
                  'n_folds_best_above_last': int((d > 0).sum()),
                  'pooled_oof_qwk_best': qwk(pb['label'], pb['pred']), 'pooled_oof_qwk_last': qwk(pl['label'], pl['pred']),
                  'min_agree_best_vs_published': float(min(f['agree_best_vs_published'] for f in fs))}
oof_summary['per_config'] = per_cfg
oof_summary['protocol'] = {
    'checkpoints': CKPT_DIR, 'features': PANDA_FEAT_DIR, 'folds_csv': PANDA_CSV, 'folds': FOLDS,
    'states': {'best': 'best_model_state_dict: epoch with the highest QWK on the held-out fold (the published model)',
               'last': 'model_state_dict: state after the final epoch that was run (early stop or epoch 50)'},
    'forward_probs': ('v20 final evaluation: eager, eval, no_grad, AMP autocast on CUDA, features and coordinates '
                      'rounded to float16 (v20 GPU packing), coordinates float32 (31 Oct 2026: float16 overflows above 65,504 px), '
                      'attention temperature 0.7, coordinates only for needs_coords models'),
    'forward_attention': 'fp32 forward of the best state, identical to the TCGA inference (attention statistics, fp32 agreement check)',
    'gate': f'best-state argmax agrees with the published predictions on >= {AGREE_MIN:.0%} of slides for every configuration and fold',
    'csv_columns': PCOLS}
oof_summary['env'] = env_info()
save_json(oof_summary, OOF_SUMMARY)
tab = pd.DataFrame(per_cfg).T.apply(pd.to_numeric, errors='coerce')
print(tab[['qwk_best_mean', 'qwk_last_mean', 'best_minus_last_mean', 'best_minus_last_sd', 'n_folds_best_above_last',
           'pooled_oof_qwk_best', 'pooled_oof_qwk_last', 'min_agree_best_vs_published']].round(4).to_string())
print(f'\nPANDA GATE PASSED. Files in {OOF_DIR}')
"""),
    md(r"""
### (2) Bag-size subsampling of the TCGA bags (R2-6b, E26b)

TCGA DX bags are ~30x larger than PANDA bags (median ~13,500 vs ~457 patches). Each TCGA bag (426 DX + 118 TS) is subsampled to 128, 256, 512, 1024, 2048 and 4096 patches, 5 random draws per size (fixed seeds: `numpy.random.default_rng([20261030, crc32(slide_id), size, draw])`, without replacement, patches keep their own coordinates, original order kept). The **same** subset is fed to all 6 configurations x 5 fold models (paired comparison); the five-fold softmax mean gives the ensemble. A bag that is not larger than the target size is used whole; its rows equal the full-bag result (`n_used` < target, `subset_sha1 = all`). `full` = the complete bag, taken from the gate-checked `per_fold_probs.csv`; its five draws are identical by construction.

Each file `bag_subsampling/{exp}_K{size}_draw{d}.csv` has one row per slide: `slide_id, cohort, true_isup, n_patches, bag_size, n_used, draw, subset_sha1, pred_R1` (argmax), `pred_R2` (E[ISUP]), `prob_0..prob_5` (ensemble) and `f{k}_prob_{i}` (per fold model). Printed: cancer-only QWK and mean signed error (prediction - truth) versus bag size per configuration. Resume-safe (partial state saved every 50 slides).
"""),
    code(r"""
# (2) Bag-size subsampling of the TCGA bags
BAG_DIR = f'{OUT_DIR}/bag_subsampling'
BAG_SIZES = [128, 256, 512, 1024, 2048, 4096]     # plus 'full' (whole bag, from per_fold_probs.csv)
ALL_SIZES = BAG_SIZES + ['full']
N_DRAWS = 5
BAG_PARTIAL = f'{BAG_DIR}/_partial.pkl'
os.makedirs(BAG_DIR, exist_ok=True)


def bag_path(a, size, d):
    return f'{BAG_DIR}/{a}_bestHP_K{size}_draw{d}.csv'


def bag_base(r):
    return {'slide_id': r.slide_id, 'cohort': r.cohort, 'true_isup': int(r.isup_grade), 'n_patches': n_patches_of[r.slide_id]}


if all(csv_complete(bag_path(a, s, d), len(tcga)) for a in AGGS for s in ALL_SIZES for d in range(N_DRAWS)):
    print('Bag subsampling: already done')
else:
    t_bag = time.time()
    state = pickle.load(open(BAG_PARTIAL, 'rb')) if os.path.exists(BAG_PARTIAL) else {'done': set(), 'rows': {}}
    todo = [r for r in tcga.itertuples(index=False)
            if r.slide_id not in state['done'] and n_patches_of[r.slide_id] > BAG_SIZES[0]]
    print(f'Bag subsampling: {len(state["done"])} slides already done, {len(todo)} to go')
    for i, (r, (feats, coords)) in enumerate(tqdm(prefetch(todo, load_tcga_local), total=len(todo), desc='bag subsampling')):
        n = int(feats.shape[0])
        assert n == n_patches_of[r.slide_id], (r.slide_id, n, n_patches_of[r.slide_id])
        x, c = feats.to(device), coords.to(device)
        for size in BAG_SIZES:
            if size >= n:
                continue                      # whole bag: identical to the full-bag result, filled in below
            for d in range(N_DRAWS):
                idx = subset_indices(r.slide_id, n, size, d)
                sel = torch.from_numpy(idx).to(device)
                xs, cs = x.index_select(0, sel), c.index_select(0, sel)
                base = {**bag_base(r), 'bag_size': size, 'n_used': size, 'draw': d, 'subset_sha1': idx_hash(idx)}
                with torch.inference_mode():
                    for a in AGGS:
                        fp = {k: tcga_forward(models[(a, k)], xs, cs).cpu().numpy() for k in FOLDS}
                        state['rows'][(r.slide_id, a, size, d)] = prob_row(base, fp)
        state['done'].add(r.slide_id)
        if (i + 1) % 50 == 0:
            save_pickle(state, BAG_PARTIAL)
    save_pickle(state, BAG_PARTIAL)
    for a in AGGS:
        for size in ALL_SIZES:
            for d in range(N_DRAWS):
                rows = []
                for r in tcga.itertuples(index=False):
                    n = n_patches_of[r.slide_id]
                    if size != 'full' and size < n:
                        rows.append(state['rows'][(r.slide_id, a, size, d)])
                    else:                     # whole bag ('full', or a bag not larger than the target size)
                        fp = {k: full_probs[(r.slide_id, a, k)] for k in FOLDS}
                        rows.append(prob_row({**bag_base(r), 'bag_size': size, 'n_used': n, 'draw': d,
                                              'subset_sha1': 'all'}, fp))
                save_csv(pd.DataFrame(rows), bag_path(a, size, d))
    os.remove(BAG_PARTIAL)
    print(f'Bag subsampling written in {(time.time() - t_bag) / 60:.1f} min')

bag_rows = []
for a in AGGS:
    for size in ALL_SIZES:
        for d in range(N_DRAWS):
            b = pd.read_csv(bag_path(a, size, d))
            can = (b['cohort'] == 'cancer').values
            y, Pm = b['true_isup'].values, b[EP].values
            bag_rows.append({'aggregator': a, 'bag_size': str(size), 'draw': d,
                             'cancer_qwk_R1': qwk(y[can], r1(Pm[can])), 'cancer_qwk_R2': qwk(y[can], r2(Pm[can])),
                             'cancer_signed_error_R1': float((r1(Pm[can]) - y[can]).mean()),
                             'cancer_signed_error_R2': float((r2(Pm[can]) - y[can]).mean()),
                             'full_qwk_R2': qwk(y, r2(Pm)), 'benign_isup0_R2': int((r2(Pm[~can]) == 0).sum()),
                             'cancer_median_n_used': float(np.median(b.loc[can, 'n_used']))})
bag_sum = pd.DataFrame(bag_rows)
save_csv(bag_sum, f'{BAG_DIR}/summary_per_draw.csv')
bag_mean = (bag_sum.groupby(['aggregator', 'bag_size'], sort=False)
            [['cancer_qwk_R1', 'cancer_qwk_R2', 'cancer_signed_error_R1', 'cancer_signed_error_R2', 'full_qwk_R2', 'benign_isup0_R2']]
            .agg(['mean', 'std']))
bag_mean.columns = [f'{x}_{y}' for x, y in bag_mean.columns]
bag_mean = bag_mean.reset_index()
save_csv(bag_mean, f'{BAG_DIR}/summary_mean_over_draws.csv')
n_dx = int((tcga.cohort == 'cancer').sum())
for a in AGGS:
    print(f'\n{a}: cancer-only ({n_dx} DX), mean over {N_DRAWS} draws (SD)')
    for _, t in bag_mean[bag_mean['aggregator'] == a].iterrows():
        print(f"  bag {t['bag_size']:>5}: QWK R1 {t['cancer_qwk_R1_mean']:.4f} ({t['cancer_qwk_R1_std']:.4f})  "
              f"QWK R2 {t['cancer_qwk_R2_mean']:.4f} ({t['cancer_qwk_R2_std']:.4f})  "
              f"signed error R2 {t['cancer_signed_error_R2_mean']:+.3f}  R1 {t['cancer_signed_error_R1_mean']:+.3f}")
"""),
    md(r"""
### (3) Inference-time top-K sweep on TCGA with the same weights (R2-8i)

`K` (the number of top-attention patches passed to the CLAM and retention branches) is a constructor value of `DualBranchModel` (`K_actual = min(K, N)` in `forward`), not a parameter or buffer, so each fold model is rebuilt with K in {32, 64, 128, 256, 512} and loaded with the same best-epoch weights (`strict=True`; checked in the helper cell). ABMIL pools all patches and has no K, so it is not part of the sweep. K = 128 is the training value and must reproduce `per_fold_probs.csv` (max absolute difference < 1e-4), otherwise the cell stops. This measures sensitivity of the **trained** models to K at inference; the train-time K ablation is a separate notebook (R1_04).

Output per configuration and K: `inference_K/{exp}_K{K}.csv` (one row per TCGA slide: `n_patches, K, K_used`, `pred_R1`, `pred_R2`, ensemble `prob_0..prob_5`, per-fold `f{k}_prob_{i}`) and `inference_K/summary.csv`. Resume-safe per K.
"""),
    code(r"""
# (3) Inference-time top-K sweep on TCGA with the same weights
KDIR = f'{OUT_DIR}/inference_K'
K_SWEEP = [32, 64, 128, 256, 512]
os.makedirs(KDIR, exist_ok=True)


def k_path(a, K):
    return f'{KDIR}/{a}_bestHP_K{K}.csv'


print('Top-K configurations:', TOPK_AGGS, '| ABMIL pools all patches (no K) and is not part of the sweep.')
for K in K_SWEEP:
    if all(csv_complete(k_path(a, K), len(tcga)) for a in TOPK_AGGS):
        print(f'K = {K}: already done')
        continue
    t_k = time.time()
    mk = {(a, k): build_with_K(a, k, K) for a in TOPK_AGGS for k in FOLDS}
    krows, max_dev = collections.defaultdict(list), 0.0
    for r, (feats, coords) in tqdm(prefetch(list(tcga.itertuples(index=False)), load_tcga_local),
                                   total=len(tcga), desc=f'K = {K}'):
        x, c = feats.to(device), coords.to(device)
        n = int(x.shape[0])
        with torch.inference_mode():
            for a in TOPK_AGGS:
                fp = {k: tcga_forward(mk[(a, k)], x, c).cpu().numpy() for k in FOLDS}
                if K == CONFIG['K']:
                    max_dev = max(max_dev, max(float(np.abs(fp[k] - full_probs[(r.slide_id, a, k)]).max()) for k in FOLDS))
                krows[a].append(prob_row({'slide_id': r.slide_id, 'cohort': r.cohort, 'true_isup': int(r.isup_grade),
                                          'n_patches': n, 'K': K, 'K_used': min(K, n)}, fp))
    if K == CONFIG['K']:
        print(f'K = {K} (training value) reproduces the inference cell: max |difference| = {max_dev:.2e}')
        assert max_dev < 1e-4, 'K = 128 does not reproduce per_fold_probs.csv: stop and inspect the output'
    for a in TOPK_AGGS:
        save_csv(pd.DataFrame(krows[a]), k_path(a, K))
    del mk, krows
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f'K = {K}: {(time.time() - t_k) / 60:.1f} min')

k_rows = []
for a in TOPK_AGGS:
    for K in K_SWEEP:
        b = pd.read_csv(k_path(a, K))
        can = (b['cohort'] == 'cancer').values
        y, Pm = b['true_isup'].values, b[EP].values
        k_rows.append({'aggregator': a, 'K': K,
                       'cancer_qwk_R1': qwk(y[can], r1(Pm[can])), 'cancer_qwk_R2': qwk(y[can], r2(Pm[can])),
                       'cancer_signed_error_R2': float((r2(Pm[can]) - y[can]).mean()),
                       'full_qwk_R1': qwk(y, r1(Pm)), 'full_qwk_R2': qwk(y, r2(Pm)),
                       'benign_isup0_R2': int((r2(Pm[~can]) == 0).sum())})
k_sum = pd.DataFrame(k_rows)
save_csv(k_sum, f'{KDIR}/summary.csv')
for col in ['cancer_qwk_R1', 'cancer_qwk_R2', 'cancer_signed_error_R2', 'full_qwk_R2', 'benign_isup0_R2']:
    print(f'\n{col} (rows: K at inference; ensemble of the five fold models)')
    print(k_sum.pivot(index='K', columns='aggregator', values=col)[TOPK_AGGS].round(4).to_string())
"""),
    md(r"""
### (4) Attention concentration (rank-1 attention) on TCGA DX and TS, every fold model

For each slide and each of the 30 fold models: `max_attn` (rank-1 attention weight), `entropy` (nats), `entropy_norm` (entropy / log N, comparable across bag sizes), `eff_n` = exp(entropy), `n90` / `n90_frac` (number / fraction of patches holding 90 % of the attention mass) and `topk_mass` (mass on the top-128 patches = the total weight of the CLAM branch of the dual-branch models), plus the fold model's argmax. The attention is the softmax of the gated-attention scores over all N patches at the inference temperature 0.7, read with the forward hook on the TCGA forward pass (no model change). The PANDA out-of-fold rows (best-epoch models, same definitions) were written by extra cell (1).

Note: the earlier T2.9 PANDA rank-1 table (`v20_fullscale/rank1_attention/`) used temperature 1.0 and the last-epoch `model_state_dict`, so it is not directly comparable with these numbers.

Outputs: `attention_stats_tcga_dx.csv`, `attention_stats_tcga_ts.csv` (and `attention_stats_panda_oof.csv` from cell 1), `attention_stats_summary.csv`. Resume-safe per cohort.
"""),
    code(r"""
# (4) Attention concentration on TCGA DX and TS, every fold model
ATT_FILES = {'cancer': f'{OUT_DIR}/attention_stats_tcga_dx.csv', 'benign': f'{OUT_DIR}/attention_stats_tcga_ts.csv'}
COHORT_NAME = {'cancer': 'tcga_dx', 'benign': 'tcga_ts'}
for cohort, path in ATT_FILES.items():
    sub = tcga[tcga['cohort'] == cohort]
    if csv_complete(path, len(sub) * len(models)):
        print(f'{COHORT_NAME[cohort]}: already done')
        continue
    taps = {key: AttentionTap(m) for key, m in models.items()}
    arows = []
    try:
        for r, (feats, coords) in tqdm(prefetch(list(sub.itertuples(index=False)), load_tcga_local),
                                       total=len(sub), desc=f'attention {COHORT_NAME[cohort]}'):
            x, c = feats.to(device), coords.to(device)
            with torch.inference_mode():
                for (a, k), m in models.items():
                    p = tcga_forward(m, x, c)
                    arows.append({'slide_id': r.slide_id, 'cohort': COHORT_NAME[cohort], 'true_isup': int(r.isup_grade),
                                  'aggregator': a, 'fold': k, 'state': 'best', **attention_stats(taps[(a, k)].scores),
                                  'pred_R1_fold_model': int(p.argmax())})
    finally:
        for t in taps.values():
            t.remove()
    save_csv(pd.DataFrame(arows), path)
    print(f'{COHORT_NAME[cohort]}: {len(arows)} rows')

att_all = pd.concat([pd.read_csv(p) for p in list(ATT_FILES.values()) + [f'{OUT_DIR}/attention_stats_panda_oof.csv']
                     if os.path.exists(p)], ignore_index=True)
att_sum = att_all.groupby(['cohort', 'aggregator'], sort=False).agg(
    n_rows=('slide_id', 'size'), n_slides=('slide_id', 'nunique'), median_n_patches=('n_patches', 'median'),
    max_attn_median=('max_attn', 'median'), max_attn_q25=('max_attn', lambda v: v.quantile(0.25)),
    max_attn_q75=('max_attn', lambda v: v.quantile(0.75)),
    frac_max_ge_050=('max_attn', lambda v: (v >= 0.5).mean()), frac_max_ge_090=('max_attn', lambda v: (v >= 0.9).mean()),
    frac_max_ge_099=('max_attn', lambda v: (v >= 0.99).mean()),
    n90_median=('n90', 'median'), n90_frac_median=('n90_frac', 'median'),
    entropy_norm_median=('entropy_norm', 'median'), eff_n_median=('eff_n', 'median'),
    topk_mass_median=('topk_mass', 'median')).reset_index()
save_csv(att_sum, f'{OUT_DIR}/attention_stats_summary.csv')
print(att_sum.round(4).to_string(index=False))
"""),
    md("### Manifest of the extra analyses"),
    code(r"""
outputs = {}
for root in [OOF_DIR, OUT_DIR]:
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.endswith('.tmp') or f.startswith('_partial'):
                continue
            p = os.path.join(dp, f)
            outputs[os.path.relpath(p, R1_ROOT).replace(os.sep, '/')] = os.path.getsize(p)
manifest = {'notebook': 'R1_01_tcga_inference_all_uni_configs.ipynb', 'env': env_info(),
            'gate': {**GATE, 'passed': True},
            'settings': {'attention_temperature': T_ATTN, 'folds': FOLDS, 'aggregators': AGGS,
                         'top_k_aggregators': TOPK_AGGS, 'bag_sizes': [str(s) for s in ALL_SIZES],
                         'n_draws': N_DRAWS, 'subsample_seed': SUBSAMPLE_SEED,
                         'subset_rule': ('numpy default_rng([seed, crc32(slide_id), size, draw]).choice(n, size, '
                                         'replace=False), sorted; the same subset for every model'),
                         'k_sweep': K_SWEEP, 'panda_agreement_min': AGREE_MIN, 'panda_fp16_packed': PANDA_FP16_PACKED,
                         'tcga_forward': 'fp32, no autocast, attention temperature 0.7, coords to every model',
                         'panda_forward': oof_summary['protocol']['forward_probs']},
            'n_output_files': len(outputs), 'outputs_bytes': outputs}
save_json(manifest, f'{OUT_DIR}/extra_analyses_manifest.json')
print(f'Extra analyses complete: {len(outputs)} files under {R1_ROOT}.')
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
text = json.dumps(nb, indent=1, ensure_ascii=False)
assert not re.search(r"hf_[A-Za-z0-9]{20,}", text), "token left in notebook"
for c in nb["cells"]:                     # every code cell must at least compile
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "<cell>", "exec")
OUT.write_text(text, encoding="utf-8")
print("wrote", OUT, len(cells), "cells")
