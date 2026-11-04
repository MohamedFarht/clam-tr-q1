"""make_nb04_ablations.py -- build R1_04_ablations_nested.ipynb (NCA revision R1, Reviewer 2 comment 8).

  python -I make_nb04_ablations.py              writes CLAM-master/final-code/09-nca-revision/R1_04_ablations_nested.ipynb
  python -I make_nb04_ablations.py --selftest   also executes the generated notebook's code cells on CPU against a
                                                synthetic fake Drive (DRY_RUN) and checks outputs, gates, parallel mode,
                                                resume and recovery from a corrupted checkpoint

The notebook is self-contained. Cell order: run settings -> (Colab) Drive mount -> imports -> configuration (v20 cell-6
CONFIG and HP_SETS verbatim, UNI v1) -> v20 cell 19 (dataset) -> v20 cells 21/23/25 (models, verbatim) ->
VARIANT_CELL (tools/variant_models.py) -> parameter-count gate -> v20 cells 27/29/31 (losses, metrics, early stopping)
-> NESTED_CELL (tools/nested_training.py, imported, not copied) -> v20 cell 37 (Phase 0) -> data + fold-identity gate +
feature preload + GPU decision -> runner -> run -> summary.
"""
import argparse
import contextlib
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import variant_models as vm  # noqa: E402
from nested_training import NESTED_CELL  # noqa: E402
from coords_fp32 import COORDS_FP32_CELL, MD_COORDS_FP32  # noqa: E402  (31 Oct 2026: float32 coordinates in the GPU cache)

ROOT = vm.PROJECT_ROOT
OUT = ROOT / "CLAM-master" / "final-code" / "09-nca-revision" / "R1_04_ablations_nested.ipynb"
TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")
V20_MIN = {"RetNet": 133.5, "SpatialMultRetNet": 136.5}   # v20_final_summary.json total_time_min, best HP, UNI v1, 5 folds in parallel
NESTED_OVERHEAD = 1.15                                     # 08_execution_readiness.md Section 4.2 assumption

CONSTANTS_CELL = r'''
# ===== R1_04 run settings: the only cell you normally edit =====
SEEDS = [42]                  # training seeds, run one after another. 42 = the replicate paired with the seed-42 nested factorial
                              # (R1_02n). 43 / 44 can be appended later (outputs go to seed{S}_nested/); whether and when the
                              # ablations are extended to more seeds is a pre-specified rule decided separately, not here.
DRY_RUN = True                # True: 36 slides per outer fold (3 per ISUP x provider stratum), 2 epochs, all 14 runs, outputs under
                              # revision_R1/dryrun/ablations/ (about 15-30 min). Set False for the real run (about 36 h).
RUN_ONLY = None               # None = all 14 runs in the pre-specified order; or a sub-list, e.g. ['RetNet_K32', 'RetNet_K64'],
                              # only for an optional parallel copy of the notebook (disjoint lists per copy); not needed: None runs all 14 in this one file.
FOLD_MODE = 'auto'            # 'auto': GPU with >= MIN_VRAM_GB_FOR_GPU_PACK GB -> features packed on the GPU (fp16) and the five
                              # folds trained in parallel CUDA streams; otherwise CPU-resident features and sequential folds.
                              # 'parallel' / 'sequential' force the fold mode.
MIN_VRAM_GB_FOR_GPU_PACK = 20 # T4 (15 GB): after the R1_00 probe confirms the memory, set FOLD_MODE = 'parallel' and this to 14
                              # to reproduce the March UNI v1 mode (8.8 GB fp16 tensor on the GPU, five folds in parallel).
MONITOR_EVERY_MIN = 10        # progress print interval (minutes) while folds are training
'''

MOUNT_CELL = r'''
from google.colab import drive
drive.mount('/content/drive')
'''

IMPORTS_CELL = r'''
# ===== imports, device, global seeding (protocol spec Section 5) =====
import os
# cuBLAS is bitwise reproducible with several concurrent CUDA streams (parallel folds) only with this workspace setting;
# it must be set before the first cuBLAS call. Math unchanged.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json, time, h5py, threading, shutil, random, platform, traceback, gc
import concurrent.futures
from contextlib import nullcontext
from datetime import datetime
from collections import OrderedDict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import sklearn
from sklearn.metrics import (cohen_kappa_score, accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score, classification_report)
from sklearn.linear_model import LogisticRegression
from scipy import stats
from tqdm.auto import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GPU_NAME = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
GPU_TOTAL_GB = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if device.type == 'cuda' else 0.0


def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


seed_everything(SEEDS[0])
print(f'Device: {device} | {GPU_NAME} ({GPU_TOTAL_GB} GB) | torch {torch.__version__} | DRY_RUN={DRY_RUN} | SEEDS={SEEDS}')
'''

PARAM_GATE_CELL = r'''
# ===== gate: parameter counts (six published configurations + the ablation runs) =====
for _exp, _hpn in EXPERIMENTS:
    _m, _ = create_model(_exp, _hpn)
    assert sum(p.numel() for p in _m.parameters()) == EXPECTED_BASELINE_PARAMS[_exp], _exp
    del _m
assert list(ABLATION_RUNS) == list(EXPECTED_PARAMS), 'run list / order differs from the generator'
PARAM_COUNTS = OrderedDict()
print(f"{'run':22s} {'params':>11s} {'coords':>6s} {'K':>4s}  what changes (vs the published configuration, best HP)")
for _name, _n, _coords, _K, _note in variant_param_table(ABLATION_RUNS):
    PARAM_COUNTS[_name] = _n
    print(f'{_name:22s} {_n:>11,} {str(_coords):>6s} {_K:>4d}  {_note}')
    assert _n == EXPECTED_PARAMS[_name], (_name, _n, EXPECTED_PARAMS[_name])
print(f'Parameter-count gate PASSED (6 published configurations + {len(ABLATION_RUNS)} ablation runs)')
'''

DATA_CELL = r'''
# ===== data: v20 Phase 0, DRY_RUN subsample, fold-identity gate, RAM preload, GPU decision =====
DF_FULL, _ = run_phase_0(device)   # v20 cell 37: CSV, kfold 1-5 -> 0-4, feature files, shapes, patch counts, linear-probe gate
for _c in ('image_id', 'isup_grade', 'data_provider', 'kfold'):
    assert _c in DF_FULL.columns, f'column {_c} missing in {LABELS_PATH}'
assert sorted(DF_FULL['kfold'].unique().tolist()) == FOLDS_ALL
_strata = DF_FULL.groupby(['kfold', 'isup_grade', 'data_provider']).size()
if DRY_RUN:
    # the nested inner split stratifies on 12 ISUP x provider strata, so StratifiedShuffleSplit needs >= 12 inner-val slides:
    # 3 slides per stratum per fold = 36 per fold -> 144 outer-train -> 15 inner-val (20 per fold would give 8 and fail)
    assert len(_strata) == 5 * 12 and _strata.min() >= DRY_RUN_PER_STRATUM, _strata.min()
    DF = (DF_FULL.groupby(['kfold', 'isup_grade', 'data_provider'])
                 .sample(n=DRY_RUN_PER_STRATUM, random_state=0).reset_index(drop=True))
else:
    DF = DF_FULL.reset_index(drop=True)
_sizes = [int((DF['kfold'] == k).sum()) for k in FOLDS_ALL]
for _k in FOLDS_ALL:
    _ids = set(DF.loc[DF['kfold'] == _k, 'image_id'])
    for _base in ('RetNet_bestHP', 'SpatialMultRetNet_bestHP'):
        with open(f'{PUBLISHED_PRED_DIR}/{_base}_fold{_k}_predictions.json') as _f:
            _pub = set(json.load(_f)['slide_ids'])
        assert (_ids <= _pub) if DRY_RUN else (_ids == _pub), f'fold {_k}: slide set differs from the published {_base} file'
if not DRY_RUN:
    assert _sizes == EXPECTED_FOLD_SIZES, _sizes
print(f'Fold-identity gate PASSED: outer folds {_sizes} slides ' +
      ('(subset of the published folds, DRY_RUN)' if DRY_RUN else '(identical to the published v20 prediction files)'))

_ids = DF['image_id'].tolist()
if PANDADataset._on_gpu and not all(s in PANDADataset._gpu_offsets for s in _ids):
    PANDADataset.clear_cache()                   # different slide set than the packed cache (e.g. dry run -> real run)
if not (PANDADataset._on_gpu and all(s in PANDADataset._gpu_offsets for s in _ids)):
    PANDADataset.preload_all(_ids, FEATURES_DIR, CONFIG['file_ext'], max_workers=8)
    _missing = [s for s in _ids if s not in PANDADataset._cache]
    assert not _missing, f'{len(_missing)} feature files failed to load, e.g. {_missing[:3]}'
    if device.type == 'cuda' and GPU_TOTAL_GB >= MIN_VRAM_GB_FOR_GPU_PACK:
        PANDADataset.move_to_gpu(device)         # v20 fit check inside: packs only if the fp16 tensor needs <= 85 % of free memory
        torch.cuda.synchronize()
        if PANDADataset._on_gpu:
            r1_check_coords_fp32(device, EXPERIMENTS, create_model)   # 31 Oct 2026: float32 coordinates, finite logits
FEATURES_ON_GPU = bool(PANDADataset._on_gpu)
RUN_MODE = FOLD_MODE if FOLD_MODE != 'auto' else ('parallel' if FEATURES_ON_GPU else 'sequential')
assert RUN_MODE in ('parallel', 'sequential'), RUN_MODE
print(f'{len(DF)} slides | features on GPU: {FEATURES_ON_GPU} | fold mode: {RUN_MODE} '
      f'({GPU_NAME}, {GPU_TOTAL_GB} GB; packing threshold {MIN_VRAM_GB_FOR_GPU_PACK} GB)')
'''

RUNNER_CELL = r'''
# ============================================================
# R1_04 runner: per seed, the ablation runs x 5 outer folds with nested selection (NESTED_CELL functions, unchanged).
# Resume-safe at fold granularity; gates after every fold; bookkeeping rebuilt from the per-fold files.
# ============================================================
FAIL_FAST = DRY_RUN           # dry run: stop at the first error; real run: report a failed fold, go on, fail at the end
_PROGRESS, _PROGRESS_LOCK = {}, threading.Lock()


class GateError(AssertionError):
    pass


_ES_BASE = globals().get('_V20_EARLY_STOPPING', EarlyStopping)
_V20_EARLY_STOPPING = _ES_BASE


class ProgressEarlyStopping(_ES_BASE):
    """v20 EarlyStopping (cell 31) + progress logging only: the stopping decisions are unchanged."""
    def __call__(self, score):
        stop = super().__call__(score)
        key = getattr(_FOLD_CTX, 'key', None)
        if key is not None:
            with _PROGRESS_LOCK:
                p = _PROGRESS.setdefault(key, {'epochs': 0})
                p.update(epochs=p['epochs'] + 1, inner_val_qwk=float(score), best=float(self.best),
                         counter=int(self.counter))
        return stop


EarlyStopping = ProgressEarlyStopping       # train_one_fold_nested (NESTED_CELL) looks the name up at call time

REQUIRED_FIELDS = ['slide_ids', 'labels', 'predictions', 'probs', 'selection_metric', 'selected_epoch',
                   'inner_val_best_qwk', 'outer_qwk_at_selected', 'outer_qwk_max_over_epochs', 'outer_epoch_of_max',
                   'outer_qwk_last_epoch', 'n_epochs_run', 'curves', 'inner_split', 'hp', 'config', 'seed', 'fold']


def seed_dir(seed):
    return os.path.join(RESULTS_ROOT, f'seed{seed}_nested', ENCODER)


def pred_path(rdir, run, fold):
    return os.path.join(rdir, 'predictions', f'{run}_fold{fold}_predictions.json')


def ckpt_path(rdir, run, seed, fold):
    return os.path.join(rdir, 'checkpoints', f'{run}_seed{seed}_fold{fold}_selected.pt')


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def fold_ids(fold):
    return set(DF.loc[DF['kfold'] == fold, 'image_id'])


def n_patches(sid):
    if PANDADataset._on_gpu:
        a, b = PANDADataset._gpu_offsets[sid]
        return b - a
    return int(PANDADataset._cache[sid][0].shape[0])


def reinfer_probs(model, slide_ids, attn_temp):
    """Softmax of a reloaded model on a few outer-test slides, exactly as _evaluate (NESTED_CELL) computes them."""
    ds = PANDADataset(slide_ids, [0] * len(slide_ids), FEATURES_DIR, CONFIG['file_ext'])
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(len(ds)):
            feat, coord, _, _ = ds[i]
            feat, coord = feat.to(device), coord.to(device)
            ctx = torch.amp.autocast('cuda') if device.type == 'cuda' else nullcontext()
            with ctx:
                logits = model(feat, coord, attn_temp) if model.needs_coords else model(feat, temperature=attn_temp)
            out.append(F.softmax(logits.float(), dim=-1).cpu().numpy().ravel())
    return np.stack(out)


def verify_fold(run, seed, fold, rdir, reinfer=True, n_reinfer=8):
    """Per-fold gates (spec Section 6): fields, fold identity, probabilities, nested/legacy consistency, parameter
    count, strict reload of the fp32 checkpoint and (reinfer=True) re-computation of saved probabilities."""
    problems, info = [], {}
    pp, cp = pred_path(rdir, run, fold), ckpt_path(rdir, run, seed, fold)
    if not (os.path.exists(pp) and os.path.exists(cp)):
        return ['prediction or checkpoint file missing'], info
    try:
        with open(pp) as f:
            rec = json.load(f)
    except Exception as e:
        return [f'prediction file unreadable ({e})'], info
    miss = [k for k in REQUIRED_FIELDS if k not in rec]
    if miss:
        return [f'missing fields {miss}'], info
    if rec['seed'] != seed or rec['fold'] != fold or rec['selection_metric'] != 'inner_val_qwk':
        problems.append('seed / fold / selection_metric mismatch')
    if rec['hp'].get('variant', {}).get('name') != run:
        problems.append('hp.variant.name does not match the run')
    ids = rec['slide_ids']
    if len(ids) != len(set(ids)) or set(ids) != fold_ids(fold):
        problems.append('outer-test slide set differs from kfold == fold')
    P = np.asarray(rec['probs'], dtype=np.float64)
    if P.shape != (len(ids), CONFIG['n_classes']) or not np.all(np.abs(P.sum(1) - 1) < 1e-4):
        problems.append(f'probabilities malformed (shape {P.shape})')
    elif [int(v) for v in P.argmax(1)] != [int(v) for v in rec['predictions']]:
        problems.append('argmax(probs) != predictions')
    q = cohen_kappa_score(rec['labels'], rec['predictions'], weights='quadratic', labels=list(range(CONFIG['n_classes'])))
    if abs(q - rec['outer_qwk_at_selected']) > 1e-9:
        problems.append('outer_qwk_at_selected does not match labels / predictions')
    gap = rec['outer_qwk_max_over_epochs'] - rec['outer_qwk_at_selected']
    if gap < -1e-3:
        problems.append(f'legacy max-over-epochs QWK < nested QWK by {-gap:.4g}')
    elif gap < -1e-12:            # re-evaluation of the selected weights differs in the last digits (GPU kernels)
        info['legacy_below_nested_by'] = float(-gap)
    if not (1 <= rec['selected_epoch'] <= rec['n_epochs_run'] == len(rec['curves'])):
        problems.append('selected_epoch / n_epochs_run / curves inconsistent')
    else:
        iv = np.array([c['inner_val_qwk'] for c in rec['curves']], dtype=float)
        oc = [c['outer_test_qwk'] for c in rec['curves']]
        if int(np.argmax(np.where(np.isfinite(iv), iv, -np.inf))) + 1 != rec['selected_epoch']:
            problems.append('selected_epoch is not the first argmax of the inner-validation curve')
        if (rec['outer_qwk_max_over_epochs'], rec['outer_epoch_of_max'], rec['outer_qwk_last_epoch']) != \
                (max(oc), int(np.argmax(oc)) + 1, oc[-1]):
            problems.append('legacy fields inconsistent with the outer-test curve')
    try:
        ck = torch.load(cp, map_location='cpu', weights_only=False)
        model, hp = create_model(run, HP_NAME)
        n = sum(p.numel() for p in model.parameters())
        if n != EXPECTED_PARAMS[run]:
            problems.append(f'parameter count {n} != {EXPECTED_PARAMS[run]}')
        model.load_state_dict(ck['model_state_dict'], strict=True)
        if any(t.is_floating_point() and t.dtype != torch.float32 for t in ck['model_state_dict'].values()):
            problems.append('checkpoint is not fp32')
        if (ck.get('exp_name'), ck.get('seed'), ck.get('fold'), ck.get('selected_epoch')) != (run, seed, fold, rec['selected_epoch']):
            problems.append('checkpoint metadata mismatch')
        info['params'] = n
        if reinfer and not problems:
            order = sorted(range(len(ids)), key=lambda i: -n_patches(ids[i]))[:n_reinfer]
            P2 = reinfer_probs(model, [ids[i] for i in order], hp['attention_temperature'])
            info['reinfer_max_abs_diff'] = float(np.abs(P2 - P[order]).max())
            if info['reinfer_max_abs_diff'] > 1e-2:
                problems.append(f"reloaded checkpoint does not reproduce the saved probabilities "
                                f"(max diff {info['reinfer_max_abs_diff']:.3g})")
        del model, ck
    except Exception as e:
        problems.append(f'checkpoint reload failed ({e})')
    info.update(nested_qwk=float(rec['outer_qwk_at_selected']), legacy_qwk=float(rec['outer_qwk_max_over_epochs']),
                selected_epoch=int(rec['selected_epoch']), n_epochs_run=int(rec['n_epochs_run']),
                inner_val_best_qwk=float(rec['inner_val_best_qwk']),
                train_min=float(sum(c['epoch_sec'] for c in rec['curves']) / 60))
    return problems, info


def quarantine(rdir, run, seed, fold, why):
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    for p in (pred_path(rdir, run, fold), ckpt_path(rdir, run, seed, fold)):
        if os.path.exists(p):
            os.replace(p, f'{p}.bad-{stamp}')
    print(f'    {run} fold {fold}: existing outputs failed verification ({why}); moved aside, the fold is re-trained')


def prebuild_init_states(run, seed, folds):
    """Initial weights per fold, built in the main thread right after torch.manual_seed(1000*seed + fold) -- the same
    sequence _run_single_fold_nested uses -- so parallel fold threads cannot perturb each other's initialisation."""
    for k in folds:
        torch.manual_seed(fold_seed(seed, k))
        m, _ = create_model(run, HP_NAME)
        INIT_STATE_CACHE[(run, HP_NAME, k)] = {n: t.detach().clone() for n, t in m.state_dict().items()}
        del m


def _fold_worker(run, seed, fold, rdir, stream=None):
    _FOLD_CTX.key = (run, HP_NAME, fold)
    try:
        with (torch.cuda.stream(stream) if stream is not None else nullcontext()):
            result = _run_single_fold_nested(fold, run, HP_NAME, DF, device, seed, rdir)
        if stream is not None:
            stream.synchronize()
        return result
    finally:
        _FOLD_CTX.key = None
        with _PROGRESS_LOCK:
            _PROGRESS.pop((run, HP_NAME, fold), None)


def _after_fold(run, seed, fold, rdir):
    problems, info = verify_fold(run, seed, fold, rdir, reinfer=True)
    if problems:
        raise GateError(f'{run} fold {fold}: GATE FAILED -- ' + '; '.join(problems))
    print(f"    {run} fold {fold}: nested QWK {info['nested_qwk']:.4f} (epoch {info['selected_epoch']}/{info['n_epochs_run']}, "
          f"inner-val {info['inner_val_best_qwk']:.4f}) | legacy max-over-epochs {info['legacy_qwk']:.4f} | "
          f"{info['train_min']:.1f} min | gates OK (reload diff {info.get('reinfer_max_abs_diff', float('nan')):.1e})",
          flush=True)


def _monitor(stop_evt, t0):
    while not stop_evt.wait(MONITOR_EVERY_MIN * 60):
        with _PROGRESS_LOCK:
            items = sorted(_PROGRESS.items())
        if items:
            print(f'    [{(time.time() - t0) / 60:.0f} min] ' + ' | '.join(
                f"{k[0]} fold {k[2]}: epoch {v['epochs']}, inner-val {v['inner_val_qwk']:.4f} (best {v['best']:.4f}, "
                f"patience {v['counter']}/{CONFIG['patience']})" for k, v in items), flush=True)


def summarize_run(run, seed, rdir):
    """Run-level summary from the five per-fold files (None if a fold is missing). Lists are in FOLDS_ALL order."""
    recs = {}
    for k in FOLDS_ALL:
        p = pred_path(rdir, run, k)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            recs[k] = json.load(f)
        assert int(recs[k]['fold']) == k, p
    nested = [float(recs[k]['outer_qwk_at_selected']) for k in FOLDS_ALL]
    legacy = [float(recs[k]['outer_qwk_max_over_epochs']) for k in FOLDS_ALL]
    y = np.concatenate([np.asarray(recs[k]['labels'], int) for k in FOLDS_ALL])
    yhat = np.concatenate([np.asarray(recs[k]['predictions'], int) for k in FOLDS_ALL])
    return {'run': run, 'seed': seed, 'encoder': ENCODER, 'variant': recs[0]['hp'].get('variant'),
            'params': EXPECTED_PARAMS.get(run), 'folds': list(FOLDS_ALL),
            'fold_qwk_nested': nested, 'mean_qwk_nested': float(np.mean(nested)),
            'sd_qwk_nested_ddof1': float(np.std(nested, ddof=1)),
            'fold_qwk_legacy_max_over_epochs': legacy, 'mean_qwk_legacy': float(np.mean(legacy)),
            'mean_legacy_minus_nested_E17': float(np.mean(np.subtract(legacy, nested))),
            'fold_qwk_last_epoch': [float(recs[k]['outer_qwk_last_epoch']) for k in FOLDS_ALL],
            'pooled_oof_qwk_nested': float(cohen_kappa_score(y, yhat, weights='quadratic', labels=list(range(CONFIG['n_classes'])))),
            'selected_epochs': [int(recs[k]['selected_epoch']) for k in FOLDS_ALL],
            'n_epochs_run': [int(recs[k]['n_epochs_run']) for k in FOLDS_ALL],
            'train_min_per_fold': [round(sum(c['epoch_sec'] for c in recs[k]['curves']) / 60, 2) for k in FOLDS_ALL]}


def rebuild_progress(rdir, seed):
    """fold_progress.json and experiment_progress.json, rebuilt from the per-fold files (the files are the source of truth)."""
    ep_path = os.path.join(rdir, 'experiment_progress.json')
    old = {}
    if os.path.exists(ep_path):
        try:
            with open(ep_path) as f:
                old = json.load(f)
        except Exception:
            old = {}
    fold_prog, exp_prog = {}, {}
    for run in ABLATION_RUNS:
        done = []
        for k in FOLDS_ALL:
            p = pred_path(rdir, run, k)
            if os.path.exists(p) and os.path.exists(ckpt_path(rdir, run, seed, k)):
                with open(p) as f:
                    r = json.load(f)
                done.append({'fold': k, 'outer_qwk_at_selected': r['outer_qwk_at_selected'],
                             'outer_qwk_max_over_epochs': r['outer_qwk_max_over_epochs'],
                             'inner_val_best_qwk': r['inner_val_best_qwk'], 'selected_epoch': r['selected_epoch'],
                             'n_epochs_run': r['n_epochs_run'],
                             'train_min': round(sum(c['epoch_sec'] for c in r['curves']) / 60, 2)})
        if done:
            fold_prog[run] = {'completed_folds': [d['fold'] for d in done], 'fold_results': done}
        if len(done) == len(FOLDS_ALL):
            exp_prog[run] = {'results': summarize_run(run, seed, rdir),
                             'completed_at': old.get(run, {}).get('completed_at', datetime.now().isoformat(timespec='seconds'))}
    write_json(os.path.join(rdir, 'fold_progress.json'), fold_prog)
    write_json(ep_path, exp_prog)
    return exp_prog


def run_ablation(run, seed, rdir):
    """Train the folds of one run that have no verified outputs yet. Returns the list of folds that failed."""
    spec = variant_spec(run)
    K_eff = int(spec['K']) if spec['K'] is not None else R1_04_BASE_K
    todo = []
    for k in FOLDS:
        if os.path.exists(pred_path(rdir, run, k)) or os.path.exists(ckpt_path(rdir, run, seed, k)):
            problems, _ = verify_fold(run, seed, k, rdir, reinfer=False)
            if not problems:
                continue
            quarantine(rdir, run, seed, k, '; '.join(problems))
        todo.append(k)
    print(f'\n[{ABLATION_RUNS.index(run) + 1}/{len(ABLATION_RUNS)}] {run} (seed {seed}) -- {VARIANT_NOTES[run]}')
    print(f'    params {EXPECTED_PARAMS[run]:,} | K {K_eff} | folds done {[k for k in FOLDS if k not in todo]} | '
          f'to train {todo} | mode {RUN_MODE}', flush=True)
    if not todo:
        return []
    failures, t0, old_K = [], time.time(), CONFIG['K']
    CONFIG['K'] = K_eff            # only so that 'config' in this run's JSON / checkpoint records the K actually used
    try:
        prebuild_init_states(run, seed, todo)
        if RUN_MODE == 'parallel' and len(todo) > 1:
            streams = {k: (torch.cuda.Stream(device) if device.type == 'cuda' else None) for k in todo}
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(todo)) as ex:
                futs = {ex.submit(_fold_worker, run, seed, k, rdir, streams[k]): k for k in todo}
                for fut in concurrent.futures.as_completed(futs):
                    k = futs[fut]
                    try:
                        fut.result()
                        _after_fold(run, seed, k, rdir)
                    except Exception as e:
                        failures.append(k)
                        print(f'    !!! {run} fold {k} FAILED: {e}')
                        traceback.print_exc()
                        if FAIL_FAST or isinstance(e, GateError):
                            raise
        else:
            for k in todo:
                try:
                    _fold_worker(run, seed, k, rdir)
                    _after_fold(run, seed, k, rdir)
                except Exception as e:
                    failures.append(k)
                    print(f'    !!! {run} fold {k} FAILED: {e}')
                    traceback.print_exc()
                    if FAIL_FAST or isinstance(e, GateError):
                        raise
    finally:
        CONFIG['K'] = old_K
        for k in todo:
            INIT_STATE_CACHE.pop((run, HP_NAME, k), None)
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()
        rebuild_progress(rdir, seed)
    print(f'    {run}: {len(todo) - len(failures)}/{len(todo)} fold(s) trained in {(time.time() - t0) / 60:.1f} min', flush=True)
    return failures


def run_all_seeds():
    if RUN_ONLY is not None:
        unknown = sorted(set(RUN_ONLY) - set(ABLATION_RUNS))
        assert not unknown, f'RUN_ONLY contains unknown runs {unknown}'
    runs = [r for r in ABLATION_RUNS if RUN_ONLY is None or r in RUN_ONLY]
    incomplete = {}
    for seed in SEEDS:
        seed_everything(seed)
        CONFIG['seed'] = seed
        rdir = seed_dir(seed)
        for sub in ('predictions', 'checkpoints'):
            os.makedirs(os.path.join(rdir, sub), exist_ok=True)
        write_json(os.path.join(rdir, 'param_counts.json'),
                   {'encoder': ENCODER, 'input_dim': CONFIG['input_dim'], 'ablation_runs': dict(PARAM_COUNTS),
                    'published_baselines': EXPECTED_BASELINE_PARAMS, 'all_match_expected': dict(PARAM_COUNTS) == EXPECTED_PARAMS})
        info_path = os.path.join(rdir, 'run_info.json')
        info = None
        if os.path.exists(info_path):
            try:
                with open(info_path) as f:
                    info = json.load(f)
            except Exception:
                info = None
        if info is None:
            info = {'notebook': NOTEBOOK_ID, 'generated_by': GENERATED_BY, 'protocol': PROTOCOL, 'seed': seed,
                    'encoder': ENCODER, 'dry_run': DRY_RUN, 'results_dir': rdir, 'runs': list(ABLATION_RUNS), 'sessions': []}
        session = {'started_at': datetime.now().isoformat(timespec='seconds'), 'gpu': GPU_NAME, 'gpu_total_gb': GPU_TOTAL_GB,
                   'features_on_gpu': FEATURES_ON_GPU, 'fold_mode': RUN_MODE,
                   'min_vram_gb_for_gpu_pack': MIN_VRAM_GB_FOR_GPU_PACK, 'runs_requested': runs, 'n_slides': int(len(DF)),
                   'fold_sizes': [int((DF['kfold'] == k).sum()) for k in FOLDS_ALL], 'inner_val_frac': INNER_VAL_FRAC,
                   'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                                'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__},
                   'config': {k: v for k, v in CONFIG.items() if not callable(v)}, 'hp': HP_SETS[HP_NAME], 'errors': []}
        info['sessions'].append(session)
        write_json(info_path, info)
        stop_evt = threading.Event()
        mon = threading.Thread(target=_monitor, args=(stop_evt, time.time()), daemon=True)
        mon.start()
        exp = {}
        try:
            for run in runs:
                try:
                    failed = run_ablation(run, seed, rdir)
                    if failed:
                        session['errors'].append({'run': run, 'failed_folds': failed})
                except Exception as e:
                    session['errors'].append({'run': run, 'error': repr(e)})
                    if FAIL_FAST or isinstance(e, GateError):
                        raise
                    traceback.print_exc()
        finally:
            stop_evt.set()
            mon.join(timeout=5)
            exp = rebuild_progress(rdir, seed)
            session.update(finished_at=datetime.now().isoformat(timespec='seconds'),
                           runs_complete=[r for r in runs if r in exp])
            write_json(info_path, info)
        incomplete[seed] = [r for r in runs if r not in exp]
    for seed, missing in incomplete.items():
        print(f'seed {seed}: {len(runs) - len(missing)}/{len(runs)} requested runs complete' + (f'; incomplete {missing}' if missing else ''))
    assert not any(incomplete.values()), 'some runs are incomplete: run all cells again to resume (completed folds are kept)'
    print('ALL REQUESTED RUNS COMPLETE' + ('  ** DRY RUN: set DRY_RUN = False in the first cell for the real run **' if DRY_RUN else ''))
'''

RUN_CELL = r'''
run_all_seeds()
'''

SUMMARY_CELL = r'''
# ===== summary: nested QWK per run, paired BY FOLD INDEX with the seed-matched nested baseline of R1_02n (if present) =====
def fold_qwks(pred_dir, exp):
    out = {}
    for k in FOLDS_ALL:
        p = os.path.join(pred_dir, f'{exp}_fold{k}_predictions.json')
        if not os.path.exists(p):
            return None
        with open(p) as f:
            r = json.load(f)
        assert int(r.get('fold', k)) == k, p
        out[k] = float(r['outer_qwk_at_selected']) if 'outer_qwk_at_selected' in r else float(
            cohen_kappa_score(r['labels'], r['predictions'], weights='quadratic', labels=list(range(CONFIG['n_classes']))))
    return out


_pub = {b: fold_qwks(PUBLISHED_PRED_DIR, f'{b}_bestHP') for b in ('RetNet', 'SpatialMultRetNet')}
print('v20 published, epoch selected on the TEST fold (orientation only, not comparable): ' +
      ', '.join(f'{b} {np.mean(list(v.values())):.4f}' for b, v in _pub.items() if v))
for seed in SEEDS:
    rdir = seed_dir(seed)
    base_dir = f'{RESULTS_PARENT}/seed{seed}_nested/{ENCODER}/predictions'      # R1_02n nested factorial, same seed
    bases = {b: fold_qwks(base_dir, f'{b}_bestHP') for b in ('RetNet', 'SpatialMultRetNet')}
    rows = []
    for run in ABLATION_RUNS:
        s = summarize_run(run, seed, rdir)
        if s is None:
            continue
        b, v = s['variant']['base'], s['variant']
        ranker = (('untrained (mean pool)' if v.get('pooling') == 'mean' else 'trained (attn pool)')
                  if v.get('single_branch') else 'trained (CLAM branch)')
        row = {'run': run, 'base': b, 'ranker': ranker, 'params': s['params'], 'nested_mean': s['mean_qwk_nested'],
               'nested_sd': s['sd_qwk_nested_ddof1'], 'pooled_oof': s['pooled_oof_qwk_nested'],
               'legacy_mean': s['mean_qwk_legacy'], 'E17': s['mean_legacy_minus_nested_E17'],
               'epochs_selected': s['selected_epochs']}
        bq = bases.get(b)
        if bq is not None:
            by_fold = dict(zip(s['folds'], s['fold_qwk_nested']))
            diffs = [by_fold[k] - bq[k] for k in FOLDS_ALL]
            row.update(base_nested_mean=float(np.mean(list(bq.values()))), delta_mean=float(np.mean(diffs)),
                       delta_sd=float(np.std(diffs, ddof=1)), folds_better=int(sum(d > 0 for d in diffs)),
                       delta_by_fold=[round(d, 4) for d in diffs])
        rows.append(row)
    if not rows:
        print(f'seed {seed}: no complete run yet')
        continue
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(rdir, 'ablation_summary.csv'), index=False)
    print(f'\nseed {seed} ({"DRY RUN" if DRY_RUN else "real run"}): {len(rows)} complete run(s); saved {rdir}/ablation_summary.csv')
    if all(v is None for v in bases.values()):
        print(f'  (seed-matched nested baselines not found under {base_dir}: run R1_02n for seed {seed} first)')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(tab.drop(columns=[c for c in ('epochs_selected', 'delta_by_fold') if c in tab.columns]).round(4).to_string(index=False))
'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text, tags=None):
    meta = {"tags": list(tags)} if tags else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def _dict_literal(name, d, comment=""):
    lines = [f"{name} = {{" + (f"   # {comment}" if comment else "")]
    lines += [f"    '{k}': {v}," for k, v in d.items()]
    return "\n".join(lines + ["}"])


def config_cell(expected, baseline):
    c6 = vm.v20_cell(6)
    m = re.search(r"LABELS_PATH = '/content/drive/MyDrive/([^']+)'", c6)
    assert m, "LABELS_PATH not found in v20 cell 6"
    assert "'features_dir': '/content/drive/MyDrive/UNI_features'" in c6 and "'input_dim': 1024" in c6
    config_text, config = vm.v20_assignment("CONFIG")
    hp_text, hps = vm.v20_assignment("HP_SETS")
    assert config["K"] == 128 and config["n_folds"] == 5 and hps["best"]["optimizer"] == "adamw"
    head = (
        "# ===== configuration: v20 CONFIG and HP_SETS verbatim (CLAM_TR_v20_UNI_Colab.ipynb cell 6), UNI v1 encoder =====\n"
        "DRIVE = '/content/drive/MyDrive'\n"
        f"LABELS_PATH = f'{{DRIVE}}/{m.group(1)}'\n"
        "FEATURES_DIR = f'{DRIVE}/UNI_features'                        # v20 ENCODERS['UNI'] (9,128 .pt files, 1024-d)\n"
        "V20_UNI_DIR = f'{DRIVE}/CLAM_TR_Results/v20_fullscale/UNI'    # READ ONLY: best_lr.json + published prediction files\n"
        "PUBLISHED_PRED_DIR = f'{V20_UNI_DIR}/predictions'\n"
        "RESULTS_PARENT = f'{DRIVE}/CLAM_TR_Results/revision_R1' + ('/dryrun' if DRY_RUN else '')\n"
        "RESULTS_ROOT = f'{RESULTS_PARENT}/ablations'                  # -> {RESULTS_ROOT}/seed{S}_nested/UNI/\n"
        "ENCODER = 'UNI'\n"
        "NOTEBOOK_ID = 'R1_04_ablations_nested'\n"
        "GENERATED_BY = 'CLAM-master/final-code/09-nca-revision/tools/make_nb04_ablations.py (2026-10-30)'\n"
        "PROTOCOL = 'papers/NCA 2026/revision_R1/09_execution_protocol_spec.md v1.0 (nested selection)'\n\n"
        "# ---- v20 cell 6, verbatim ----\n"
    )
    tail = (
        "\n# ---- end of the verbatim block ----\n\n"
        "CONFIG.update(input_dim=1024, encoder_name='UNI', file_ext='.pt')     # what v20 set_encoder('UNI') does\n"
        "with open(f'{V20_UNI_DIR}/best_lr.json') as _f:                       # tuned LR of the published runs (no new sweep)\n"
        "    _BEST_LR = json.load(_f)['best_lr']\n"
        "assert abs(_BEST_LR - 2e-4) < 1e-12, _BEST_LR\n"
        "for _hp in HP_SETS.values():\n"
        "    _hp['lr'] = _BEST_LR\n"
        "HP_NAME = 'best'                       # every R1_04 run = best-HP set + its own override (K, fusion, block flag, gamma bank)\n"
        "if DRY_RUN:\n"
        "    CONFIG['epochs'] = 2\n"
        "FOLDS_ALL = list(range(CONFIG['n_folds']))\n"
        "FOLDS = list(FOLDS_ALL)\n"
        "EXPECTED_FOLD_SIZES = [1803, 1787, 1816, 1933, 1789]\n"
        "DRY_RUN_PER_STRATUM = 3\n"
        "AUTO_RUN = True                        # v20 cell 37 then only defines run_phase_0(); it is called explicitly below\n"
        "EXPERIMENTS = [(f'{a}_bestHP', 'best') for a in\n"
        "               ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']]\n"
        "# ^ used only by the factory self-test printed at the end of v20 cell 25 (the six published configurations)\n"
        + _dict_literal("EXPECTED_BASELINE_PARAMS", baseline, "v20 cell 25 output, UNI v1") + "\n"
        + _dict_literal("EXPECTED_PARAMS", expected, "UNI v1; tools/variant_models.py, verified by tools/test_variant_models.py") + "\n"
        "os.makedirs(RESULTS_ROOT, exist_ok=True)\n"
        "print(f\"lr {HP_SETS['best']['lr']} | epochs {CONFIG['epochs']} | K {CONFIG['K']} | outputs -> {RESULTS_ROOT}\")\n"
    )
    return head + config_text + "\n\n" + hp_text + "\n" + tail


def intro(expected):
    rows = []
    for i, name in enumerate(EXPECTED_ORDER, 1):
        base = "SpatialMultRetNet" if name.startswith("SMRN") else "RetNet"
        est = V20_MIN[base] * NESTED_OVERHEAD / 60
        rows.append(f"| {i} | `{name}` | {base} | {NOTES[name]} | {expected[name]:,} | ~{est:.1f} h | |")
    table = "\n".join(rows)
    total = sum(V20_MIN["SpatialMultRetNet" if n.startswith("SMRN") else "RetNet"] * NESTED_OVERHEAD / 60 for n in EXPECTED_ORDER)
    return f"""
# NCA revision R1-04: architectural ablations under the nested protocol (UNI v1)

**Answers** Reviewer 2 comment 8 ("which individual components are responsible for the improvement"); compliance-matrix rows **R2-8c** (RetNet only), **R2-8g** (gate / residual / norm / FFN), **R2-8h** (alternative spatial-decay settings), **R2-8i** (top-K sensitivity), **R2-8j** (fusion vs simpler fusion). Rows R2-8a/b/d/e/f are the six published configurations (ABMIL; DualBranch; RetNet = DualBranch + enhanced block; SpatialMultRetNet vs RetNet = spatial decay; DualBranch / SpatialMult = block removed), re-run under the same protocol by R1_02n.

**Protocol** (identical to the R1_02n seed runs; `papers/NCA 2026/revision_R1/09_execution_protocol_spec.md` v1.0): outer folds = Kaggle `kfold` (1,803 / 1,787 / 1,816 / 1,933 / 1,789 slides, checked against the published prediction files); inner validation = 10 % of the outer-training slides, `StratifiedShuffleSplit(random_state = 1000*SEED + fold)` on ISUP x provider; early stopping (patience 10, threshold 0.001) and epoch selection on the inner-validation QWK only; the outer fold is evaluated every epoch for monitoring and for the legacy max-over-epochs statistic only; class weights from the outer-training partition; best-HP set (AdamW, LR 2e-4 from the published `best_lr.json`, weight decay 1e-5, cosine T_max 50, focal loss gamma 1 + label smoothing 0.1, attention temperature 0.7, dropout 0.15, gradient clip 1.0, AMP, one slide per batch, at most 50 epochs). Model code = v20 cells 21/23/25 verbatim + the R1_04 variant cell (thin subclasses / constructor switches; the published checkpoints still load with `strict=True`). Training/selection code = `NESTED_CELL` of `tools/nested_training.py`, unchanged.

**Comparator:** every run is compared fold by fold with the seed-matched nested baseline from R1_02n (`RetNet_bestHP` or `SpatialMultRetNet_bestHP` under `revision_R1/seed{{S}}_nested/UNI/`): same outer folds, inner split, class weights and data order. Under the same per-fold seed the K, gamma, noResidual, noNorm and RetNetOnly runs also start from exactly the baseline's initial weights (fusion runs: all but the new layer; noGate / noFFN: a missing module shifts the random stream). This holds because both notebooks build each fold's initial weights as `torch.manual_seed(1000*SEED + fold)` + `create_model` even with parallel folds (R1_02n: lock + barrier; this notebook: weights built in the main thread).

**Runs** (UNI v1, best HP; per-run runtime estimate: the March-2026 base run took {V20_MIN['RetNet']} min (RetNet) / {V20_MIN['SpatialMultRetNet']} min (SpatialMultRetNet) for five folds in parallel (`v20_final_summary.json`), x {NESTED_OVERHEAD} for nested selection; the R1_00 timing probe of 30 Oct 2026 agrees (L4: RetNet 117 s per epoch on fold 0, i.e. 3.3 h per run at 20 epochs with the folds one after another, about 2-2.5 h with the five folds in parallel on the GPU-packed features); the `measured` column is filled from the `train_min` values as the runs finish):

| # | run | base | what changes | params | est. runtime | measured |
|---|---|---|---|---|---|---|
{table}

Total about {total:.0f} h of GPU time for the {len(EXPECTED_ORDER)} runs (longer than one 24-h Colab session: open this same notebook and Run all again, finished runs and folds are skipped; one file, no copies, nothing to edit between sessions. `RUN_ONLY` only serves an optional parallel copy of the notebook; the run plan does not use it). Single-branch pair: in `RetNetOnly` (run 1) the gated-attention ranker receives no gradient once the CLAM branch is removed (top-K indices are not differentiable), so it stays at its seeded initialisation -- this degenerate case is kept visible on purpose; `RetNetOnly_attnPool` (run 14) pools the block output with `softmax(A_topk)`, which trains the ranker. Both are reported (the summary table has a `ranker` column).

**Outputs** (`CLAM_TR_Results/revision_R1/ablations/seed{{S}}_nested/UNI/`; dry run: `revision_R1/dryrun/ablations/...`; nothing else is written): `predictions/{{run}}_fold{{k}}_predictions.json` (spec Section 4: slide ids, labels, argmax, 6-way probabilities at the selected epoch, selection fields, legacy statistic, per-epoch curves, inner split, hp incl. the variant spec, config, seed, fold); `checkpoints/{{run}}_seed{{S}}_fold{{k}}_selected.pt` (fp32 state_dict + metadata, 8-19 MB, about 1.1 GB for all 70); `fold_progress.json`, `experiment_progress.json`, `run_info.json`, `param_counts.json`, `ablation_summary.csv`.

**Gates** (a failure stops the notebook): parameter counts (6 published configurations + {len(EXPECTED_ORDER)} runs); outer folds identical to the published v20 prediction files; after every fold: required fields, outer-test slide set, probabilities sum to 1 and match the argmax, nested <= legacy statistic, strict reload of the fp32 checkpoint and re-computation of the saved probabilities on the 8 largest slides.

**How to run:** Runtime -> Change runtime type -> GPU (L4 or A100; >= 20 GB VRAM packs the features on the GPU and trains the five folds in parallel, a smaller GPU runs them sequentially from RAM) + **High-RAM** (17.3 GB of features are preloaded). **On a T4 (15 GB)**, after the R1_00 probe has confirmed the memory, set `FOLD_MODE = 'parallel'` and `MIN_VRAM_GB_FOR_GPU_PACK = 14` in the first cell: this reproduces the March UNI v1 mode (the 8.8-GB fp16 feature tensor packed on the GPU, five folds in parallel); otherwise a T4 trains the folds sequentially from RAM, which is much slower. (1) Keep `DRY_RUN = True` and Run all (about 15-30 min; 36 slides per fold, 2 epochs). (2) Set `DRY_RUN = False` and Run all. If Colab disconnects, Run all again: verified folds are skipped; a fold that was training when the session died restarts from epoch 1. `SEEDS = [42]`: seeds 43/44 can be appended later (the rule for extending seeds is decided separately). No Hugging Face token is needed (features are pre-extracted).
"""


EXPECTED_ORDER = []
NOTES = {}


def build(write=True):
    global EXPECTED_ORDER, NOTES
    ns = vm.build_namespace(input_dim=1024)
    EXPECTED_ORDER = list(ns["ABLATION_RUNS"])
    NOTES = dict(ns["VARIANT_NOTES"])
    expected = {}
    for name, n, *_ in ns["variant_param_table"](EXPECTED_ORDER):
        expected[name] = n
    baseline = {}
    for agg in vm.BASELINE_AGGREGATORS:
        m, _ = ns["create_model"](f"{agg}_bestHP", "best")
        baseline[f"{agg}_bestHP"] = sum(p.numel() for p in m.parameters())
        assert baseline[f"{agg}_bestHP"] == vm.PUBLISHED_PARAMS[1024][agg], agg
        del m
    pc = TOOLS / "variant_param_counts.json"
    if pc.exists():                                   # cross-check against the test output
        rec = json.loads(pc.read_text(encoding="utf-8"))["variants"]["UNI"]
        assert all(rec[k]["total"] == v for k, v in expected.items()), "variant_param_counts.json disagrees"
    assert EXPECTED_ORDER == ["RetNetOnly", "RetNet_fusionConcat", "RetNet_fusionGated", "RetNet_noGate",
                              "RetNet_noResidual", "RetNet_noNorm", "RetNet_noFFN", "RetNet_K32", "RetNet_K64",
                              "RetNet_K256", "RetNet_K512", "SMRN_gammaA", "SMRN_gammaB", "RetNetOnly_attnPool"]
    cells = [
        md(intro(expected)),
        code(CONSTANTS_CELL),
        code(MOUNT_CELL, tags=["colab_only"]),
        code(IMPORTS_CELL),
        code(config_cell(expected, baseline)),
        md("## Dataset: v20 cell 19 verbatim (RAM preload + optional fp16 GPU packing)"),
        code(vm.v20_cell(19)),
        md(MD_COORDS_FP32),
        code(COORDS_FP32_CELL),
        md("## Model code: v20 cells 21, 23, 25 verbatim, then the R1_04 variant cell (`tools/variant_models.py`)"),
        code(vm.v20_cell(21)),
        code(vm.v20_cell(23)),
        code(vm.v20_cell(25)),
        code(vm.VARIANT_CELL),
        code(PARAM_GATE_CELL),
        md("## Losses, metrics, early stopping (v20 cells 27, 29, 31 verbatim) and the nested-selection protocol "
           "(`NESTED_CELL` of `tools/nested_training.py`, unchanged)"),
        code(vm.v20_cell(27)),
        code(vm.v20_cell(29)),
        code(vm.v20_cell(31)),
        code(NESTED_CELL),
        md("## Data: v20 Phase 0 (cell 37 verbatim; it prints 'Phase 0 deferred', the call follows), fold-identity gate, "
           "feature preload, GPU decision"),
        code(vm.v20_cell(37)),
        code(DATA_CELL),
        md("## Runner (definitions) and run"),
        code(RUNNER_CELL),
        code(RUN_CELL),
        md("## Summary (fold-paired with the seed-matched R1_02n baselines when they exist)"),
        code(SUMMARY_CELL),
    ]
    for c in cells:
        c["source"] = c["source"].splitlines(keepends=True)
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU",
                       "colab": {"gpuType": "L4", "machine_shape": "hm", "provenance": []},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    text = json.dumps(nb, indent=1, ensure_ascii=False)
    assert not TOKEN_RE.search(text), "Hugging Face token pattern found in the notebook"
    assert "HF_TOKEN" not in text and "hf_login" not in text
    try:
        import nbformat
        nbformat.validate(nbformat.reads(text, as_version=4))
    except ImportError:
        pass
    if write:
        OUT.write_text(text, encoding="utf-8")
        print("wrote", OUT, f"({len(cells)} cells, {len(text) / 1e3:.0f} kB)")
    return nb, text


# ------------------------------------------------------------------ selftest
class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _fake_drive(root):
    """540 synthetic slides (5 folds x 6 ISUP x 2 providers x 9), 1024-d features with an ISUP signal, coords, labels CSV,
    published-prediction files with the fold slide sets, best_lr.json -- the paths the notebook expects under DRIVE."""
    import numpy as np
    import pandas as pd
    import torch
    rng = np.random.default_rng(0)
    rows = []
    for fold in range(1, 6):
        for isup in range(6):
            for prov in ("karolinska", "radboud"):
                for j in range(9):
                    rows.append((f"syn{fold}{isup}{prov[0]}{j}", prov, isup, f"{isup}+{isup}", fold))
    df = pd.DataFrame(rows, columns=["image_id", "data_provider", "isup_grade", "gleason_score", "kfold"])
    lab = root / "panda-data/prostate-cancer-grade-assessment/Kaggle-PANDA-1st-place-solution-master/input"
    lab.mkdir(parents=True)
    df.to_csv(lab / "train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv")
    feat = root / "UNI_features"
    feat.mkdir()
    for r in df.itertuples():
        n = int(rng.integers(20, 48))
        x = torch.randn(n, 1024)
        x[:, :32] += 0.8 * r.isup_grade
        xy = torch.tensor(rng.integers(0, 40, (n, 2)) * 256, dtype=torch.float32)
        torch.save({"features": x, "coords": xy}, feat / f"{r.image_id}.pt")
    v20 = root / "CLAM_TR_Results/v20_fullscale/UNI"
    (v20 / "predictions").mkdir(parents=True)
    (v20 / "best_lr.json").write_text(json.dumps({"best_lr": 0.0002}))
    for k in range(5):
        ids = df.loc[df.kfold == k + 1, "image_id"].tolist()
        for b in ("RetNet_bestHP", "SpatialMultRetNet_bestHP"):
            (v20 / "predictions" / f"{b}_fold{k}_predictions.json").write_text(
                json.dumps({"slide_ids": ids, "predictions": [0] * len(ids), "labels": [0] * len(ids)}))
    return df


def selftest(nb, workdir=None):
    import numpy as np
    import torch
    torch.set_num_threads(2)
    tmp = Path(tempfile.mkdtemp(prefix="r1_04_selftest_", dir=workdir))
    drive = tmp / "MyDrive"
    drive.mkdir()
    print(f"[selftest] fake Drive at {drive}", flush=True)
    _fake_drive(drive)
    subs = {"DRIVE = '/content/drive/MyDrive'": f"DRIVE = r'{drive.as_posix()}'",
            "RUN_ONLY = None ": "RUN_ONLY = ['RetNetOnly', 'SMRN_gammaB'] ",
            "MONITOR_EVERY_MIN = 10 ": "MONITOR_EVERY_MIN = 0.05 "}
    used = {k: 0 for k in subs}
    ns = {"__name__": "__main__"}
    log = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, log)):
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code" or "colab_only" in cell["metadata"].get("tags", []):
                continue
            src = "".join(cell["source"])
            for old, new in subs.items():
                if old in src:
                    src = src.replace(old, new)
                    used[old] += 1
            exec(compile(src, f"<R1_04 cell {i}>", "exec"), ns)
    assert all(v == 1 for v in used.values()), used
    out = log.getvalue()
    S, rdir = 42, Path(ns["seed_dir"](42))
    assert ns["DRY_RUN"] and ns["RUN_MODE"] == "sequential" and len(ns["DF"]) == 5 * 36
    assert "Parameter-count gate PASSED" in out and "Fold-identity gate PASSED" in out
    assert "ALL REQUESTED RUNS COMPLETE" in out and re.search(r"\[\d+ min\] \w+ fold \d", out), "monitor did not print"
    assert str(rdir).replace("\\", "/").endswith("revision_R1/dryrun/ablations/seed42_nested/UNI")
    for run in ("RetNetOnly", "SMRN_gammaB"):
        for k in range(5):
            rec = json.loads((rdir / "predictions" / f"{run}_fold{k}_predictions.json").read_text())
            assert all(f in rec for f in ns["REQUIRED_FIELDS"]) and rec["hp"]["variant"]["name"] == run
            assert rec["inner_split"]["random_state"] == 1000 * S + k and rec["config"]["epochs"] == 2
            assert (rdir / "checkpoints" / f"{run}_seed{S}_fold{k}_selected.pt").exists()
    rec = json.loads((rdir / "predictions" / "SMRN_gammaB_fold0_predictions.json").read_text())
    assert rec["hp"]["gamma_values"] == ns["GAMMA_BANK_B"] and rec["config"]["K"] == 128
    print("[selftest] outputs of RetNetOnly + SMRN_gammaB (sequential, 5 folds) OK", flush=True)
    # RetNetOnly end to end: the trained, selected checkpoint still has the seeded initial attention weights
    ck = torch.load(rdir / "checkpoints" / f"RetNetOnly_seed{S}_fold2_selected.pt", map_location="cpu", weights_only=False)
    torch.manual_seed(1000 * S + 2)
    m0, _ = ns["create_model"]("RetNetOnly", "best")
    s0 = m0.state_dict()
    att_same = all(torch.equal(ck["model_state_dict"][k], s0[k]) for k in s0 if k.startswith("attention."))
    clf_moved = not torch.equal(ck["model_state_dict"]["classifier.weight"], s0["classifier.weight"])
    assert att_same and clf_moved, (att_same, clf_moved)
    print("[selftest] RetNetOnly: selected checkpoint keeps the seeded attention weights (ranker untrained), head trained", flush=True)
    # the progress-logging EarlyStopping makes exactly the v20 decisions and counts every epoch
    scores = [0.50, 0.52, 0.5205, 0.51, 0.53, 0.5301, 0.529, 0.528, 0.527, 0.526, 0.525, 0.524, 0.523, 0.522, 0.521, 0.520]
    ref_es, new_es = ns["_V20_EARLY_STOPPING"](10, 0.001), ns["EarlyStopping"](10, 0.001)
    assert ns["EarlyStopping"] is ns["ProgressEarlyStopping"] and ns["_V20_EARLY_STOPPING"].__name__ == "EarlyStopping"
    ns["_FOLD_CTX"].key = ("ES_CHECK", "best", 0)
    decisions = [(ref_es(s), new_es(s)) for s in scores]
    ns["_FOLD_CTX"].key = None
    logged = ns["_PROGRESS"].pop(("ES_CHECK", "best", 0))
    assert all(a == b for a, b in decisions) and any(a for a, _ in decisions) and logged["epochs"] == len(scores)
    assert (new_es.best, new_es.counter) == (ref_es.best, ref_es.counter) and logged["best"] == ref_es.best
    print("[selftest] progress EarlyStopping: identical stop decisions to v20 EarlyStopping; every epoch logged", flush=True)
    # parallel mode (threads, 2 folds) + K override recorded + init cache emptied
    calls = {"n": 0}
    orig = ns["_run_single_fold_nested"]

    def counting(*a, **kw):
        calls["n"] += 1
        return orig(*a, **kw)

    ns["_run_single_fold_nested"] = counting
    ns["RUN_MODE"], ns["FOLDS"] = "parallel", [0, 1]
    with contextlib.redirect_stdout(_Tee(sys.stdout, log)):
        failed = ns["run_ablation"]("RetNet_K32", S, str(rdir))
    assert failed == [] and calls["n"] == 2 and ns["CONFIG"]["K"] == 128 and not ns["INIT_STATE_CACHE"]
    for k in (0, 1):
        rec = json.loads((rdir / "predictions" / f"RetNet_K32_fold{k}_predictions.json").read_text())
        assert rec["config"]["K"] == 32 and rec["hp"]["variant"]["K_effective"] == 32
    with contextlib.redirect_stdout(_Tee(sys.stdout, log)):                 # run 14, also in parallel mode
        failed = ns["run_ablation"]("RetNetOnly_attnPool", S, str(rdir))
    assert failed == [] and calls["n"] == 4
    ck = torch.load(rdir / "checkpoints" / f"RetNetOnly_attnPool_seed{S}_fold1_selected.pt", map_location="cpu", weights_only=False)
    torch.manual_seed(1000 * S + 1)
    m1, _ = ns["create_model"]("RetNetOnly_attnPool", "best")
    s1 = m1.state_dict()
    assert any(not torch.equal(ck["model_state_dict"][k], s1[k]) for k in s1 if k.startswith("attention.")), "ranker did not train"
    fp = json.loads((rdir / "fold_progress.json").read_text())
    ep = json.loads((rdir / "experiment_progress.json").read_text())
    assert fp["RetNet_K32"]["completed_folds"] == [0, 1] and fp["RetNetOnly_attnPool"]["completed_folds"] == [0, 1]
    assert set(ep) == {"RetNetOnly", "SMRN_gammaB"}
    import pandas as pd
    tab = pd.read_csv(rdir / "ablation_summary.csv")
    assert dict(zip(tab["run"], tab["ranker"])) == {"RetNetOnly": "untrained (mean pool)", "SMRN_gammaB": "trained (CLAM branch)"}
    print("[selftest] parallel mode (2 fold threads): K = 32 recorded in config; run 14 RetNetOnly_attnPool trains its "
          "ranker; progress files and the summary 'ranker' column OK", flush=True)
    # resume: nothing to train; then a corrupted checkpoint is detected, moved aside and only that fold re-trained
    ns["RUN_MODE"], ns["FOLDS"] = "sequential", list(range(5))
    calls["n"] = 0
    with contextlib.redirect_stdout(_Tee(sys.stdout, log)):
        ns["run_all_seeds"]()
    assert calls["n"] == 0, calls
    bad = rdir / "checkpoints" / f"SMRN_gammaB_seed{S}_fold3_selected.pt"
    bad.write_bytes(b"truncated")
    with contextlib.redirect_stdout(_Tee(sys.stdout, log)):
        ns["run_all_seeds"]()
    assert calls["n"] == 1 and list((rdir / "checkpoints").glob("SMRN_gammaB_seed42_fold3_selected.pt.bad-*"))
    probs, _ = ns["verify_fold"]("SMRN_gammaB", S, 3, str(rdir))
    assert not probs, probs
    info = json.loads((rdir / "run_info.json").read_text())
    pc = json.loads((rdir / "param_counts.json").read_text())
    assert len(info["sessions"]) == 3 and pc["all_match_expected"] and (rdir / "ablation_summary.csv").exists()
    print("[selftest] resume skips verified folds; corrupted checkpoint quarantined and only that fold re-trained", flush=True)
    try:
        import psutil
        mi = psutil.Process().memory_info()
        print(f"[selftest] peak process memory {getattr(mi, 'peak_wset', mi.rss) / 1e6:.0f} MB")
    except Exception:
        pass
    shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--workdir", default=None, help="parent directory for the selftest's temporary fake Drive")
    a = ap.parse_args()
    nb, _ = build(write=True)
    if a.selftest:
        selftest(nb, a.workdir)
