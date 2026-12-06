"""Build R2_02_slides_removed_by_label_denoising.ipynb (NCA revision R2: QWK of the trained models on the 1,488 PANDA
slides removed by the first-place team's label denoising, and on all 10,616 development slides). Inference only.

The notebook re-uses, verbatim, the shared cells of the R1 notebooks (helpers, pipeline constants and model tools from
tools/make_nb05_uni2h_tcga.py, as R1_08 does), the v20 model cells 21 / 23 / 25 and the project's UNI v1 preprocessing
and encoder cell (01-data-preparation/UNI_Feature_Extraction.ipynb cell 6, as R1_06 does). Every code cell is compiled,
checked for Python 3.11-compatible f-strings, and the notebook is asserted free of Hugging Face tokens before it is written.

Usage:  python -P make_nb_r2_02.py [--repo PROJECT_ROOT] [--out NOTEBOOK_PATH]
"""
import argparse
import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = Path("<PROJECT_ROOT>")
NB_NAME = "R2_02_slides_removed_by_label_denoising.ipynb"
EM_DASH = "\u2014"

# =====================================================================================================================
# R2_02 CELLS
# =====================================================================================================================

MD_HEADER = r"""
# NCA revision R2-02: the slides removed by label denoising, scored by the trained models (inference only)

**Why.** A reviewer wrote that the in-distribution QWK of about 0.95 is far above published PANDA results and above inter-pathologist agreement, "plausibly due to removing noisy slides before evaluation". The 9,128-slide development cohort is the PANDA development set (10,616 slides) after the first-place team's model-based label denoising, which removed 1,488 slides (Radboud 1,153, Karolinska 335) whose labels disagreed with the out-of-fold predictions of that team's own models. The paper says that this filter raises the in-distribution QWK; this notebook measures by how much. No training, no change to any model.

**What it does (pre-specified; one Run all does everything):**
1. **Removed slides.** The release fold file `train-5kfold.csv` (10,616 slides, the first-place team's `kfold` column) minus the denoised cohort file (9,128 slides) gives the 1,488 removed slides; each keeps its fold label (`kfold` - 1). Hard gates on every count (total, per provider, per fold).
2. **Features.** UNI2-h: the provider's pre-computed PANDA features (public Hugging Face dataset `MahmoodLab/UNI2-h-features`, archive `PANDA/panda.tar.gz`, extracted to `MyDrive/UNI_PANDA_Features`) are the same files and the same loading code as for the cohort slides; they cover 1,487 of the 1,488 removed slides. The missing slide, `3790f55cad63053e956fb73027179707` (Karolinska, ISUP 0, fold 1), has no provider file; the first-place repository lists it as an all-white image (`src/dataset.py`, `NOT_GOOD_IMAGE_IDS`). UNI v1: our features exist for the 9,128 cohort slides only. Step 2 looks for the raw images of the removed slides on Drive; the UNI v1 arm (extraction with the project's own pipeline after a reproduction gate, then the same scoring) runs only if every removed slide that the UNI2-h arm scores has a raw image. On 5 Dec 2026 this is not the case (the full release folder is gone from Drive, `PANDA_Subset_600/images` holds 86 removed slides, and `noisy_slides.zip` at the Drive root is a truncated archive), so the UNI v1 arm is skipped and reported as skipped.
3. **Models.** The nested runs (`CLAM_TR_Results/revision_R1/seed{42,43,44}_nested/{encoder}`): 3 seeds x 6 configurations x 5 folds = 90 fold models per encoder, each loaded with its SELECTED-epoch weights (`*_selected.pt`, `model_state_dict`), its attention temperature and gamma bank, after checking the checkpoint's seed, fold, configuration name, protocol and architecture against the run artefacts. The stored out-of-fold predictions are checked (slide sets = cohort folds, labels = cohort file, argmax = stored prediction, recorded QWK recomputed to 1e-9).
4. **Gate (before anything new).** Every fold model must reproduce its stored out-of-fold predictions with the thresholds of R1_05 and R1_08: abs(QWK recomputed - QWK of the stored predictions) <= 1e-3 and argmax agreement >= 0.99. First, fast check: a fixed sample of 300 held-out cohort slides of the model's fold (`numpy.random.default_rng([20261205, fold])`, the same sample for every model of a fold). A model that fails on the sample is then decided on its WHOLE held-out fold, the unit on which R1_05 and R1_08 applied these thresholds; only a whole-fold failure stops the notebook. The gate table records which level decided and the values of both. Forward variants are tried in a fixed order until one passes; the first is the evaluation of the nested runs (features rounded to float16 as packed on the GPU, AMP autocast, coordinates float32, float32 recomputation of a slide whose AMP output is not finite). The variant that passes is the one used for that model's removed slides. **No removed slide is scored unless every model passes.**
5. **Scoring.** Every removed slide goes through all five fold models of every configuration and seed. Primary arm: the fold model whose held-out fold equals the slide's fold label (the removed slides were in no training set, so this mirrors cross-validation). Secondary arm: the five-fold softmax-average ensemble. Decoding: argmax, the rule of the paper's PANDA QWK; the expected grade is stored too. Every output must be finite (the run stops on NaN).
6. **Outputs** (written incrementally, resume-safe): per fold model one part file; per encoder `removed_slides_predictions_{encoder}.csv` (per configuration, seed, slide and arm: probabilities, argmax grade, expected grade, fold model used) and `cohort_oof_predictions_{encoder}.csv` (the stored out-of-fold predictions of the 9,128 cohort slides in the same layout); a quick summary. The full analysis (QWK on the cohort, on the removed slides and on all slides, per provider, confusion matrices, signed error, rankings) is done locally by `r2_02_analysis.py` from these files.

**Read this before using the numbers.** QWK on the removed slides alone is low by construction: these slides were removed because their labels and the predictions of the first-place team's models disagreed. The informative value is the QWK on all development slides together (stored out-of-fold predictions of the 9,128 cohort slides plus the new predictions of the removed slides), compared with the QWK on the 9,128-slide cohort.

**How to run.** Runtime -> Change runtime type -> GPU (L4 recommended; T4 or A100 also work; standard RAM is enough). Run all. Leave `DRY_RUN = False` (`DRY_RUN = True` runs one model set per encoder, seed 42 SpatialMultRetNet with its five fold models, on 3 gate slides and 2 removed slides per fold, and writes to `revision_R2/dryrun/removed_slides/`). If Colab disconnects or a cell stops with `OSError: [Errno 107]`, open the same notebook and Run all: passed gate rows are re-used (same checkpoint size and time stamp) and finished slide x model rows are skipped.

**Expected time (estimate, L4, UNI2-h only):** read the 90 stored prediction files 2-5 min; gate 15-25 min (1,500 cohort feature files, about 5 GB, and 90 models x 300 slides; plus about 10-15 min for each fold in which a model needs the whole-fold decision); scoring 15-30 min (1,487 feature files, 4.5 GB, x 90 models); outputs 2-5 min. Total about 40-70 min. If the UNI v1 arm ever runs, add about 2.5-3.5 h for the extraction of the removed slides plus about 30 min for its gate and scoring.

**Writes only to** `CLAM_TR_Results/revision_R2/removed_slides/` (dry run: `revision_R2/dryrun/removed_slides/`). Nothing is written next to the inputs. The Hugging Face token is needed only by the UNI v1 arm; it is read from Colab Secrets (`HF_TOKEN`) and never written to any output file.
"""

CELL_SETUP = r"""
# ---- Step 0: setup (Drive, optional Hugging Face token, versions, GPU) ----
import subprocess, sys, os, time, json, platform, shutil
T_START = time.time()
try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:                       # local CPU test: Drive paths come from the environment variable R2_DRIVE
    IN_COLAB = False
if IN_COLAB:
    drive.mount('/content/drive')
# Hugging Face token: needed only by the UNI v1 arm (gated MahmoodLab/UNI weights); the UNI2-h arm downloads nothing
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get('HF_TOKEN')          # Colab Secrets; never printed, never written to any file
except Exception as _e:
    HF_TOKEN = None
    print('Colab Secrets error:', type(_e).__name__)
HF_TOKEN_OK = bool(HF_TOKEN and HF_TOKEN.startswith('hf_') and not HF_TOKEN.startswith('hf_YOUR'))
print('Hugging Face token available:', HF_TOKEN_OK, '(needed only if the UNI v1 arm runs)')

import numpy as np, pandas as pd, sklearn, scipy
import torch, torch.nn as nn, torch.nn.functional as F
from contextlib import nullcontext
from tqdm.auto import tqdm
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GPU = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if device.type == 'cuda' else 0.0
try:
    import psutil
    RAM_GB = psutil.virtual_memory().total / 1e9
except Exception:
    RAM_GB = float('nan')
VERSIONS = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'scipy': scipy.__version__,
            'gpu': GPU, 'vram_gb': round(VRAM_GB, 1), 'ram_gb': round(RAM_GB, 1), 'cpus': os.cpu_count(), 'in_colab': IN_COLAB}
print(json.dumps(VERSIONS, indent=1))


def _remount_drive():
    '''Re-mount Google Drive after a FUSE drop (OSError errno 107, "Transport endpoint is not connected").'''
    if not IN_COLAB:
        return
    from google.colab import drive as _drive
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
"""

CELL_CONFIG = r"""
# ---- Configuration ----
# SETTINGS: the only setting you ever change is DRY_RUN -------------------------------------------------------------
DRY_RUN = False                 # True = one model set per encoder (seed 42, SpatialMultRetNet, five fold models), a few slides
# -------------------------------------------------------------------------------------------------------------------
DRY_RUN_SEED, DRY_RUN_EXP = 42, 'SpatialMultRetNet_bestHP'   # a coordinate-using configuration: exercises the float32 path
DRY_RUN_GATE_SLIDES, DRY_RUN_REMOVED_PER_FOLD, DRY_RUN_UNI_V1_GATE_SLIDES = 3, 2, 2
RERUN_CKPT_GATE = False         # gate rows of an earlier PASS are re-used when the checkpoint size + mtime are unchanged

DRIVE = os.environ.get('R2_DRIVE', '/content/drive/MyDrive')        # R2_DRIVE / R2_OUT: local CPU test only
R1_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R1'
R2_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R2'
OUT = os.environ.get('R2_OUT') or (f'{R2_ROOT}/dryrun/removed_slides' if DRY_RUN else f'{R2_ROOT}/removed_slides')
GATES, PARTS, PROGRESS = f'{OUT}/gates', f'{OUT}/parts', f'{OUT}/progress'
NOTEBOOK_NAME = 'R2_02_slides_removed_by_label_denoising'

# ---- inputs (read only; every path verified on 5 Dec 2026) ----
KAGGLE_INPUT = f'{DRIVE}/panda-data/prostate-cancer-grade-assessment/Kaggle-PANDA-1st-place-solution-master/input'
RELEASE_CSV = f'{KAGGLE_INPUT}/train-5kfold.csv'          # 10,616 development slides; kfold 1-5 = the first-place fold file
COHORT_CSV = f'{KAGGLE_INPUT}/train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv'   # the 9,128 kept slides (v20 LABELS_PATH)
NESTED_ROOT = R1_ROOT                                       # seed{42,43,44}_nested/{UNI,UNI2-h}/{checkpoints,predictions}
NESTED_PROTOCOL = 'R1_nested_inner_val_v1'                 # CONFIG['protocol'] of the nested runs (R1_02n)
ENCODERS = ['UNI2-h', 'UNI']
FEATURE_DIRS = {'UNI2-h': f'{DRIVE}/UNI_PANDA_Features',   # provider .h5 (extracted from PANDA/panda.tar.gz): 10,615 slides
                'UNI': f'{DRIVE}/UNI_features'}            # our UNI v1 .pt: the 9,128 cohort slides only
FEATURE_EXT = {'UNI2-h': '.h5', 'UNI': '.pt'}
FEATURE_SOURCE = {'UNI2-h': 'provider_uni2h_panda', 'UNI': 'uni_v1_ours_r2_extraction'}

# ---- UNI v1 arm: raw images of the removed slides, looked up by file name (first folder that has the slide wins) ----
RAW_IMAGE_DIRS = [f'{DRIVE}/PANDA_removed_1488/images',                                  # restored slides would go here
                  f'{DRIVE}/panda-data/prostate-cancer-grade-assessment/train_images',   # the full release (not on Drive)
                  f'{DRIVE}/PANDA_Subset_600/images',                                    # 86 removed slides on 5 Dec 2026
                  f'{DRIVE}/PANDA_Subset_9128/images']                                   # cohort slides
UNI_V1_CACHE = f'{OUT}/uni_v1_features_removed'            # our UNI v1 features of the removed slides (only if the arm runs)
LOCAL_TMP = '/content/r2_02_slides' if IN_COLAB else os.path.join(OUT, '_local_tmp')
# reproduction gate of the extraction: the ten PANDA slides of R1_06 (CLAM_TR_Results/revision_R1/benchmark/benchmark.json)
UNI_V1_GATE_SLIDES = ['0ecca6926d339cd17e1c3bdb3a6bdc18', '117e082dcd41f3e3244100693ceef2b8', '30b5ee6b12c39a6b22f0ed0875e0452d',
                      '35e310aa5194c62964c02048ac88ca64', '3a565cdeac048c3fafbba7b913061689', '4aaa6b030833ec19f2ccea7530fbfeb4',
                      '742e58363ad59930dd29cd4d23e3e2e0', '7ea51e31d596215a29b15b7c2127365b', '8c32b55128cb5d99d9c50b7904f9bf80',
                      'cec6d31b042009cc924bffbe794b1da1']
UNI_V1_GATE_SLIDE_DIRS = [f'{DRIVE}/PANDA_Subset_9128/images', f'{DRIVE}/PANDA_Subset_600/images']
# statistic and thresholds of the same check in R1_06 (papers/NCA 2026/revision_R1/analysis/r1_06_cost.py, gates G5 and G11)
UNI_V1_GATE = {'min_of_per_slide_min_cosine_gt': 0.99999, 'same_tiling_level': 0, 'same_tiling_read_size': 256,
               'same_tiling_objective_power': 20.0}
UNI_V1_WEIGHTS_SHA256_METHODS = '56ef09b44a25dc5c7eedc55551b3d47bcd17659a7a33837cf9abc9ec4e2ffb40'   # Methods 2.2 (recorded only)
# settings of the project's UNI v1 extraction (01-data-preparation/UNI_Feature_Extraction.ipynb cell 4; R1_06)
EXTRACTION_CONFIG = {'slide_ext': '.tiff', 'patch_size': 256, 'target_magnification': 20, 'encoder_batch_size': 256,
                     'min_tissue_ratio': 0.5, 'sat_thresh': 8, 'median_blur': 7, 'morph_close': 4, 'white_sat_thresh': 5,
                     'black_rgb_thresh': 40, 'min_patches_per_slide': 10}

# ---- checkpoint gate: thresholds of R1_05 (tools/make_nb05_uni2h_tcga.py CKPT_GATE) and R1_08 (make_nb08_uni_nested_tcga.py) ----
CKPT_GATE = {'max_abs_dqwk': 1e-3, 'min_agreement': 0.99}
GATE_VARIANTS = ['r1_02n_eval', 'amp_fp32in', 'fp32']      # tried in this order until one reproduces the stored predictions
GATE_SAMPLE_PER_FOLD, GATE_SAMPLE_SEED = 300, 20261205     # fast check; a model failing it is decided on its whole held-out fold
ARCH_KEYS = ('input_dim', 'hidden_dim', 'n_classes', 'num_heads', 'K', 'ffn_expansion', 'num_groups')
PROB_SUM_TOL = 1e-4
FLUSH_EVERY, LOAD_WORKERS = 100, 8

# ---- expected counts (verified from the files on 5 Dec 2026); any difference stops the notebook ----
EXPECTED = {'release': 10616, 'cohort': 9128, 'removed': 1488,
            'removed_by_provider': {'karolinska': 335, 'radboud': 1153},
            'removed_by_fold': {0: 293, 1: 255, 2: 319, 3: 328, 4: 293},
            'cohort_by_fold': {0: 1803, 1: 1787, 2: 1816, 3: 1933, 4: 1789},
            'uni2h_missing': ['3790f55cad63053e956fb73027179707'],
            'models_per_encoder': 90, 'seeds': [42, 43, 44]}
if DRY_RUN:
    print('*' * 100 + f'\nDRY_RUN = True: one model set per encoder ({DRY_RUN_EXP}, seed {DRY_RUN_SEED}, five fold models); '
          f'gate on {DRY_RUN_GATE_SLIDES} cohort slides per fold; {DRY_RUN_REMOVED_PER_FOLD} removed slides per fold\n' + '*' * 100)
print(f'Output: {OUT}')
"""

CELL_TOOLS = r"""
# ---- R2-02 tools: removed-slide selection, fold routing, checkpoint loading with run-artefact checks, the forward of
#      the nested runs, the checkpoint gate on a fixed cohort sample, resume-safe scoring and the output tables ----
import gc, glob, collections, itertools, concurrent.futures

R2_MARKER = '.r2_owner'
PART_COLS = ['encoder', 'protocol', 'seed', 'exp', 'fold', 'slide_id', 'label', 'data_provider', 'fold_label',
             'feature_source', 'n_patches', 'forward_variant', 'fp32_fallback', 'ms'] + PROB_COLS
PART_KEY = ['encoder', 'seed', 'exp', 'fold', 'slide_id']
OUT_COLS = ['encoder', 'seed', 'agg', 'exp', 'slide_id', 'data_provider', 'isup_label', 'gleason_score', 'fold_label',
            'arm', 'fold_model_used', 'n_fold_models', 'n_patches', 'feature_source', 'forward_variant'] + PROB_COLS + [
            'pred_argmax', 'expected_grade']
COHORT_COLS = ['encoder', 'seed', 'agg', 'exp', 'slide_id', 'data_provider', 'isup_label', 'fold'] + PROB_COLS + [
               'pred_argmax', 'expected_grade', 'source']


def ensure_out_dir(path):
    # never write into a pre-existing folder that this notebook did not create
    if os.path.isdir(path) and os.listdir(path) and not os.path.exists(os.path.join(path, R2_MARKER)):
        raise RuntimeError(f'{path} exists and was not created by this notebook: refusing to write into it')
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, R2_MARKER), 'a').close()
    return path


def write_csv_atomic(df, path):
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def select_removed(release, cohort):
    '''Removed slides = release fold file minus the denoised cohort file (by image_id). The fold label of a removed slide
    is its release kfold - 1 (kfold 1-5 -> folds 0-4, as v20 cell 37 converts the cohort file).'''
    rel = release.copy()
    coh = cohort.copy()
    rel['image_id'] = rel['image_id'].astype(str)
    coh['image_id'] = coh['image_id'].astype(str)
    assert rel['image_id'].is_unique and coh['image_id'].is_unique, 'duplicate image ids in a fold file'
    assert set(coh['image_id']) <= set(rel['image_id']), 'the cohort file has slides that are not in the release file'
    rel = rel.set_index('image_id')
    kept = coh.set_index('image_id')
    assert (kept['kfold'].astype(int) == rel.loc[kept.index, 'kfold'].astype(int)).all(), 'cohort kfold differs from the release'
    assert (kept['isup_grade'].astype(int) == rel.loc[kept.index, 'isup_grade'].astype(int)).all(), 'cohort ISUP differs'
    removed_ids = sorted(set(rel.index) - set(kept.index))
    out = rel.loc[removed_ids, ['data_provider', 'isup_grade', 'gleason_score', 'kfold']].reset_index()
    out = out.rename(columns={'image_id': 'slide_id'})
    out['isup_grade'] = out['isup_grade'].astype(int)
    out['kfold'] = out['kfold'].astype(int)
    out['fold_label'] = out['kfold'] - 1
    assert out['fold_label'].between(0, 4).all(), 'kfold outside 1-5'
    return out[['slide_id', 'data_provider', 'isup_grade', 'gleason_score', 'kfold', 'fold_label']].reset_index(drop=True)


def cohort_maps(cohort):
    c = cohort.copy()
    c['image_id'] = c['image_id'].astype(str)
    fold = c['kfold'].astype(int) - 1
    fold_ids = {int(k): set(c.loc[fold == k, 'image_id']) for k in sorted(fold.unique())}
    return fold_ids, dict(zip(c['image_id'], c['isup_grade'].astype(int))), dict(zip(c['image_id'], c['data_provider']))


def entry_order(e):
    return (int(e['seed']), AGGS.index(e['agg']), int(e['fold']))


def gate_sample(ids, fold, n):
    '''Fixed gate sample: n slides of the fold drawn once with default_rng([GATE_SAMPLE_SEED, fold]) from the sorted ids.'''
    ids = sorted(str(s) for s in ids)
    if n >= len(ids):
        return ids
    rng = np.random.default_rng([int(GATE_SAMPLE_SEED), int(fold)])
    return sorted(rng.choice(np.asarray(ids, dtype=object), size=int(n), replace=False).tolist())


def safe_qwk_v20(y, yhat):
    try:
        v = qwk_v20(y, yhat)
        return float(v) if np.isfinite(v) else float('nan')
    except Exception:
        return float('nan')


def load_fold_model(e, enc, rec=None):
    '''Selected-epoch weights of one nested fold model, after checking the checkpoint against the run artefacts.'''
    ck = _with_drive_retry(lambda: torch.load(e['ckpt'], map_location='cpu', weights_only=False), e['ckpt'])
    assert isinstance(ck, dict) and 'model_state_dict' in ck, f"{e['ckpt']}: no model_state_dict"
    assert int(ck['seed']) == int(e['seed']) and int(ck['fold']) == int(e['fold']) and ck['exp_name'] == e['exp'], \
        f"{e['ckpt']}: checkpoint says seed {ck.get('seed')}, fold {ck.get('fold')}, {ck.get('exp_name')}"
    cfg = ck.get('config') or {}
    assert cfg.get('protocol') == NESTED_PROTOCOL and cfg.get('dry_run') is False, \
        f"{e['ckpt']}: protocol {cfg.get('protocol')}, dry_run {cfg.get('dry_run')}"
    assert cfg.get('encoder_name') == enc, f"{e['ckpt']}: encoder {cfg.get('encoder_name')}, expected {enc}"
    want = dict(CONFIG, input_dim=ENCODER_DIM[enc])
    for k in ARCH_KEYS:
        assert cfg.get(k) == want[k], f"{e['ckpt']}: config {k} = {cfg.get(k)}, expected {want[k]}"
    state = ck['model_state_dict']
    assert all(v.dtype == torch.float32 for v in state.values() if torch.is_floating_point(v)), f"{e['ckpt']}: not float32"
    hp_over = ck.get('hp') if isinstance(ck.get('hp'), dict) else None
    model, hp = build_model(e['exp'], ENCODER_DIM[enc], hp_over)
    n = sum(p.numel() for p in model.parameters())
    assert n == EXPECTED_PARAMS[enc][e['agg']], f"{e['exp']} ({enc}): {n:,} parameters, expected {EXPECTED_PARAMS[enc][e['agg']]:,}"
    model.load_state_dict(state, strict=True)
    meta = {'selected_epoch': int(ck['selected_epoch']), 'attention_temperature': float(hp['attention_temperature']),
            'gamma_values': hp.get('gamma_values')}
    if rec is not None:
        assert int(rec['selected_epoch']) == meta['selected_epoch'], \
            f"{e['ckpt']}: selected epoch {meta['selected_epoch']} != stored predictions {rec['selected_epoch']}"
        rh = rec.get('hp') or {}
        assert float(rh.get('attention_temperature', hp['attention_temperature'])) == meta['attention_temperature'], e['ckpt']
        assert list(rh.get('gamma_values', hp.get('gamma_values')) or []) == list(hp.get('gamma_values') or []), e['ckpt']
    del ck, state
    return model.to(device).eval(), float(hp['attention_temperature']), hp, meta


def eval_logits(model, x32, c32, temp, variant):
    '''Forward of one bag. r1_02n_eval = the evaluation of the nested runs (nested_training._evaluate on features packed on
    the GPU in float16): features rounded to float16, AMP autocast on CUDA, coordinates only for needs_coords models and
    always float32, float32 recomputation of a slide whose AMP output is not finite. amp_fp32in = the same with float32
    features (CPU-resident path). fp32 = no autocast (the external-inference forward of R1_01 / R1_05 / R1_08).'''
    assert c32.dtype == torch.float32, 'coordinates must be float32 (never float16)'
    assert variant in ('r1_02n_eval', 'amp_fp32in', 'fp32'), variant
    x = x32.to(device)
    if variant == 'r1_02n_eval':
        x = x.half().float()
    c = c32.to(device)
    amp = variant in ('r1_02n_eval', 'amp_fp32in') and device.type == 'cuda'
    fwd = (lambda: model(x, c, temp)) if model.needs_coords else (lambda: model(x, temperature=temp))
    fb = False
    with torch.no_grad():
        with (torch.autocast('cuda', dtype=torch.float16) if amp else nullcontext()):
            out = fwd()
        if amp and not bool(torch.isfinite(out).all()):
            out, fb = fwd(), True
    return out.float().reshape(-1), fb


def probs_of(model, x32, c32, temp, variant):
    lg, fb = eval_logits(model, x32, c32, temp, variant)
    return F.softmax(lg, dim=-1).cpu().numpy().astype(np.float64), fb


def read_bag(path, dim):
    f_, c_, _ = _with_drive_retry(lambda: read_feature_file(path), path)
    assert f_.ndim == 2 and f_.shape[1] == dim and f_.shape[0] > 0, (path, f_.shape)
    return (torch.from_numpy(np.ascontiguousarray(f_, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(c_, dtype=np.float32)))


def feature_path(enc, sid, removed):
    if enc == 'UNI' and removed:
        return f'{UNI_V1_CACHE}/{sid}.pt'
    return f'{FEATURE_DIRS[enc]}/{sid}{FEATURE_EXT[enc]}'


def prefetch(items, load_fn, workers=4, window=8):
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(items)
        pending = collections.deque((i, ex.submit(load_fn, i)) for i in itertools.islice(it, window))
        while pending:
            item, fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(load_fn, nxt)))
            yield item, fut.result()


def check_stored_predictions(enc, entries, fold_ids, label_of):
    '''Stored out-of-fold predictions of the nested runs: slide set = cohort fold, labels = cohort file, stored argmax =
    argmax of the stored probabilities, recorded fold QWK recomputed to 1e-9.'''
    recs, rows = {}, []
    for e in tqdm(entries, desc=f'{enc}: stored predictions'):
        r = _with_drive_retry(lambda: json.load(open(e['pred'])), e['pred'])
        k = int(e['fold'])
        ids = [str(s) for s in r['slide_ids']]
        P = np.asarray(r['probs'], dtype=np.float64)
        y = np.asarray(r['labels']).astype(int)
        pr = np.asarray(r['predictions']).astype(int)
        assert int(r['seed']) == int(e['seed']) and int(r['fold']) == k, (e['pred'], r.get('seed'), r.get('fold'))
        assert P.shape == (len(ids), N_CLASSES) and len(y) == len(ids) and len(pr) == len(ids), e['pred']
        assert np.isfinite(P).all() and np.abs(P.sum(1) - 1.0).max() < PROB_SUM_TOL, f"{e['pred']}: stored probabilities"
        assert (P.argmax(1) == pr).all(), f"{e['pred']}: stored predictions are not the argmax of the stored probabilities"
        assert len(set(ids)) == len(ids) and set(ids) == fold_ids[k], f"{e['pred']}: slide set differs from cohort fold {k}"
        assert all(label_of[s] == int(v) for s, v in zip(ids, y)), f"{e['pred']}: labels differ from the cohort file"
        q = qwk_v20(y, pr)
        assert abs(q - float(r['outer_qwk_at_selected'])) < 1e-9, f"{e['pred']}: {q} != outer_qwk_at_selected"
        r.pop('curves', None)
        r['slide_ids'] = ids
        recs[entry_key(e)] = r
        rows.append({'key': entry_key(e), 'n': len(ids), 'outer_qwk_at_selected': float(r['outer_qwk_at_selected']),
                     'selected_epoch': int(r['selected_epoch']), 'n_fp32_fallback_outer_selected': r.get('n_fp32_fallback_outer_selected')})
    return recs, {'encoder': enc, 'n_files': len(rows), 'files': rows, 'PASS': True, 'utc': now_utc()}


def cohort_table(enc, entries, recs, provider_of):
    frames = []
    for e in entries:
        r = recs[entry_key(e)]
        P = np.asarray(r['probs'], dtype=np.float64)
        d = pd.DataFrame(P, columns=PROB_COLS)
        d.insert(0, 'encoder', enc)
        d.insert(1, 'seed', int(e['seed']))
        d.insert(2, 'agg', e['agg'])
        d.insert(3, 'exp', e['exp'])
        d.insert(4, 'slide_id', r['slide_ids'])
        d.insert(5, 'data_provider', [provider_of[s] for s in r['slide_ids']])
        d.insert(6, 'isup_label', np.asarray(r['labels']).astype(int))
        d.insert(7, 'fold', int(e['fold']))
        d['pred_argmax'] = np.asarray(r['predictions']).astype(int)
        d['expected_grade'] = expected_isup(P)
        d['source'] = 'stored_oof'
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)[COHORT_COLS]
    per_set = df.groupby(['seed', 'exp'])['slide_id'].agg(['size', 'nunique'])
    assert (per_set['size'] == per_set['nunique']).all(), 'a cohort slide appears twice in one model set'
    return df


def sample_rule():
    return f"default_rng([{GATE_SAMPLE_SEED}, fold]) x {DRY_RUN_GATE_SLIDES if DRY_RUN else GATE_SAMPLE_PER_FOLD} per fold"


def stored_arrays(rec, ids):
    pos = {s: i for i, s in enumerate(rec['slide_ids'])}
    return (np.asarray([rec['labels'][pos[s]] for s in ids]).astype(int),
            np.asarray([rec['predictions'][pos[s]] for s in ids]).astype(int),
            np.asarray([rec['probs'][pos[s]] for s in ids], dtype=np.float64))


def gate_record(y, st_pred, st_prob, P, n_fb):
    '''Recomputed probabilities P (one row per slide) against the stored predictions of the same slides; PASS = finite,
    abs(QWK recomputed - QWK stored) <= 1e-3 and argmax agreement >= 0.99 (the R1_05 / R1_08 thresholds).'''
    finite = bool(np.isfinite(P).all())
    preds = np.where(np.isfinite(P).all(1), np.nan_to_num(P, nan=-1.0, posinf=-1.0, neginf=-1.0).argmax(1), -1)
    agree = float((preds == st_pred).mean())
    q_st, q_new = safe_qwk_v20(y, st_pred), safe_qwk_v20(y, preds)
    ok = bool(finite and abs(q_new - q_st) <= CKPT_GATE['max_abs_dqwk'] and agree >= CKPT_GATE['min_agreement'])
    return {'n': int(len(y)), 'qwk_stored': q_st, 'qwk_recomputed': q_new, 'abs_dqwk': abs(q_new - q_st), 'agreement': agree,
            'max_abs_prob_diff': float(np.abs(P - st_prob).max()) if finite else None, 'finite': finite,
            'n_fp32_fallback': int(n_fb), 'pass': ok}


def _gate_line(key, level, t, chosen):
    dp = t['max_abs_prob_diff'] if t['max_abs_prob_diff'] is not None else float('nan')
    return (f"{key:44s} {level:16s} QWK stored {t['qwk_stored']:.4f} | recomputed {t['qwk_recomputed']:.4f} | "
            f"agreement {t['agreement']:.4f} | max |dp| {dp:.2e} | {chosen}")


def whole_fold_check(enc, fold_ids, failing):
    '''Whole held-out fold for the fold models that failed on the sample (the unit on which R1_05 and R1_08 applied the
    thresholds). Every slide of the fold is read once and run through every failing model with every variant; the first
    variant (in GATE_VARIANTS order) that meets the thresholds on the whole fold decides.'''
    P = {entry_key(e): {v: [] for v in GATE_VARIANTS} for e, _, _, _ in failing}
    nfb = {entry_key(e): {v: 0 for v in GATE_VARIANTS} for e, _, _, _ in failing}
    load = lambda s: read_bag(feature_path(enc, s, removed=False), ENCODER_DIM[enc])
    for sid, (x, c) in tqdm(prefetch(fold_ids, load, LOAD_WORKERS), total=len(fold_ids), desc=f'{enc}: whole held-out fold'):
        x, c = x.to(device), c.to(device)
        for e, model, temp, rec in failing:
            for v in GATE_VARIANTS:
                p, fb = probs_of(model, x, c, temp, v)
                P[entry_key(e)][v].append(p)
                nfb[entry_key(e)][v] += int(fb)
        del x, c
    out = {}
    for e, model, temp, rec in failing:
        key = entry_key(e)
        y, st_pred, st_prob = stored_arrays(rec, fold_ids)
        tried, chosen = {}, None
        for v in GATE_VARIANTS:
            tried[v] = gate_record(y, st_pred, st_prob, np.stack(P[key][v]), nfb[key][v])
            if tried[v]['pass'] and chosen is None:
                chosen = v
        out[key] = {'n': len(fold_ids), 'tried': tried, 'variant': chosen, 'pass': chosen is not None}
    return out


def run_checkpoint_gate(enc, entries, recs):
    '''Two levels. (1) Fast check: every fold model re-predicts a fixed sample of its held-out cohort slides; PASS =
    abs(dQWK) <= 1e-3 against the QWK of the stored predictions on the same slides AND argmax agreement >= 0.99 (R1_05 /
    R1_08 thresholds), variants tried in the order of GATE_VARIANTS. (2) A model that fails on the sample is decided on its
    WHOLE held-out fold with the same thresholds (the unit on which R1_05 and R1_08 applied them); only a whole-fold
    failure stops the notebook. The variant that passed is used for the model's removed slides. In DRY_RUN only finite
    outputs on a few slides are required and there is no second level.'''
    gate_json = f'{GATES}/checkpoint_reproduction_{enc}.json'
    prev = json.load(open(gate_json)) if os.path.exists(gate_json) else {}
    results = prev.get('results', {})
    rule = sample_rule()
    todo = [e for e in entries if RERUN_CKPT_GATE or DRY_RUN or not (
        entry_key(e) in results and results[entry_key(e)].get('pass') and
        results[entry_key(e)].get('fingerprint') == fingerprint(e['ckpt']) and results[entry_key(e)].get('sample_rule') == rule)]
    print(f'{enc}: {len(entries) - len(todo)} fold models re-used from an earlier PASS; {len(todo)} to evaluate')
    n_per_fold = DRY_RUN_GATE_SLIDES if DRY_RUN else GATE_SAMPLE_PER_FOLD
    for k in sorted({int(e['fold']) for e in todo}):
        fe = [e for e in todo if int(e['fold']) == k]
        fold_ids = sorted(recs[entry_key(fe[0])]['slide_ids'])
        sample = gate_sample(fold_ids, k, n_per_fold)
        bags = {}
        for sid, bag in tqdm(prefetch(sample, lambda s: read_bag(feature_path(enc, s, removed=False), ENCODER_DIM[enc]),
                                      LOAD_WORKERS), total=len(sample), desc=f'{enc} fold {k}: gate sample'):
            bags[sid] = bag
        sid_max = max(bags, key=lambda s: float(bags[s][1].abs().max()))
        cmax = float(bags[sid_max][1].abs().max())
        failing = []
        for e in fe:
            key = entry_key(e)
            rec = recs[key]
            y, st_pred, st_prob = stored_arrays(rec, sample)
            model, temp, hp, meta = load_fold_model(e, enc, rec)
            coords_check = None
            if model.needs_coords:          # largest-coordinate slide of the sample first (the float16 lesson of 31 Oct)
                p_, fb_ = probs_of(model, bags[sid_max][0], bags[sid_max][1], temp, GATE_VARIANTS[0])
                assert np.isfinite(p_).all(), f'{key}: non-finite output on {sid_max} (max coordinate {cmax})'
                coords_check = {'slide': sid_max, 'max_coordinate': cmax, 'finite': True, 'fp32_fallback': bool(fb_)}
            tried, chosen = {}, None
            for variant in GATE_VARIANTS:
                outs = [probs_of(model, bags[s][0], bags[s][1], temp, variant) for s in sample]
                tried[variant] = gate_record(y, st_pred, st_prob, np.stack([o[0] for o in outs]), sum(o[1] for o in outs))
                if DRY_RUN:
                    tried[variant]['pass'] = tried[variant]['finite']
                if tried[variant]['pass']:
                    chosen = variant
                    break
            results[key] = {'protocol': e['protocol'], 'seed': int(e['seed']), 'exp': e['exp'], 'fold': k,
                            'ckpt': e['ckpt'], 'fingerprint': fingerprint(e['ckpt']), 'sample_rule': rule,
                            'n_sample': len(sample), 'n_fold': len(fold_ids), 'selected_epoch': meta['selected_epoch'],
                            'attention_temperature': temp, 'gamma_values': meta['gamma_values'],
                            'stored_outer_qwk': float(rec['outer_qwk_at_selected']), 'coords_check': coords_check,
                            'tried': tried, 'sample': {'n': len(sample), 'tried': tried, 'variant': chosen, 'pass': chosen is not None},
                            'whole_fold': None, 'decided_by': 'sample', 'variant': chosen, 'pass': chosen is not None,
                            'dry_run': bool(DRY_RUN), 'utc': now_utc()}
            print(_gate_line(key, f'sample ({len(sample)})', tried[chosen or GATE_VARIANTS[-1]], chosen or 'FAIL on the sample'))
            if chosen is None and not DRY_RUN:
                failing.append((e, model, temp, rec))      # keep the model for the whole-fold decision
            else:
                del model
        del bags
        gc.collect()
        if failing:
            print(f'{enc} fold {k}: {len(failing)} fold model(s) failed on the {len(sample)}-slide sample; deciding them on the '
                  f'whole held-out fold ({len(fold_ids)} slides), the unit of the R1_05 / R1_08 gate')
            wf = whole_fold_check(enc, fold_ids, failing)
            for e, model, temp, rec in failing:
                key = entry_key(e)
                w = wf[key]
                results[key].update({'whole_fold': w, 'decided_by': 'whole_fold', 'variant': w['variant'], 'pass': w['pass'],
                                     'utc': now_utc()})
                print(_gate_line(key, f'whole fold ({w["n"]})', w['tried'][w['variant'] or GATE_VARIANTS[0]],
                                 (w['variant'] + ' (PASS on the whole fold)') if w['pass'] else 'FAIL on the whole fold'))
            del failing, wf
            gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        json_dump({'results': results, 'thresholds': CKPT_GATE, 'variants': GATE_VARIANTS, 'sample_rule': rule}, gate_json)
    cur = {entry_key(e): results[entry_key(e)] for e in entries}
    failed = sorted(k_ for k_, r in cur.items() if not r['pass'])
    fallback = sorted(k_ for k_, r in cur.items() if r.get('decided_by') == 'whole_fold')
    json_dump({'results': results, 'current_entries': sorted(cur), 'PASS': bool(cur) and not failed, 'failed': failed,
               'whole_fold_fallback': fallback,
               'decided_by': dict(collections.Counter(r.get('decided_by', 'sample') for r in cur.values())),
               'dry_run': bool(DRY_RUN), 'thresholds': CKPT_GATE, 'variants': GATE_VARIANTS, 'sample_rule': rule,
               'rule': 'fixed sample first; a model that fails it is decided on its whole held-out fold',
               'threshold_source': 'R1_05 (make_nb05_uni2h_tcga.py CKPT_GATE) and R1_08 (make_nb08_uni_nested_tcga.py CKPT_GATE)',
               'utc': now_utc()}, gate_json)
    assert cur, f'no nested {enc} fold models'
    assert not failed, (f'GATE FAILED (checkpoint reproduction, {enc}) for {failed}, decided on '
                        f"{[cur[k_]['decided_by'] for k_ in failed]}: no removed slide is scored; see {gate_json}")
    if DRY_RUN:
        print(f'DRY_RUN: {len(cur)} models gave finite outputs on the gate sample; the full gate runs with DRY_RUN = False')
    else:
        print(f"GATE PASSED ({enc}): all {len(cur)} fold models reproduce their stored predictions (abs dQWK <= "
              f"{CKPT_GATE['max_abs_dqwk']}, argmax agreement >= {CKPT_GATE['min_agreement']}); decided on the sample: "
              f'{len(cur) - len(fallback)}, on the whole held-out fold after failing the sample: {len(fallback)} {fallback}; '
              f"variants used: {dict(collections.Counter(r['variant'] for r in cur.values()))}")
    return cur


def part_path(enc, e):
    return f"{PARTS}/{enc}/nested__seed{e['seed']}__{e['exp']}__fold{e['fold']}.csv"


def read_parts(paths, key_cols):
    '''merge_part_files with the exact (round-trip) float parser, so that the output probabilities are the computed ones.'''
    frames = [pd.read_csv(p, float_precision='round_trip', dtype={'slide_id': str}) for p in sorted(paths)
              if os.path.exists(p) and os.path.getsize(p) > 0]
    if not frames:
        return pd.DataFrame(columns=PART_COLS)
    df = pd.concat(frames, ignore_index=True)
    dup = df[list(key_cols)].astype(str).duplicated(keep='last')
    return df[~dup].reset_index(drop=True)


def score_removed(enc, models, items):
    '''Every removed slide through every fold model; one part file per fold model, flushed every FLUSH_EVERY slides;
    finished slide x model rows are skipped on resume. Every probability vector must be finite and sum to 1.'''
    os.makedirs(f'{PARTS}/{enc}', exist_ok=True)
    parts = {entry_key(e): PartFile(part_path(enc, e), PART_COLS, PART_KEY) for e, _, _, _ in models}

    def key_row(e, sid):
        return {'encoder': enc, 'seed': int(e['seed']), 'exp': e['exp'], 'fold': int(e['fold']), 'slide_id': sid}

    def done(it):
        return all(parts[entry_key(e)].has(key_row(e, it['slide_id'])) for e, _, _, _ in models)

    def flush(n):
        for p in parts.values():
            p.flush()
        json_dump({'encoder': enc, 'n_slides_done_this_session': n, 'n_slides_total': len(items), 'utc': now_utc()},
                  f'{PROGRESS}/scoring_{enc}.json')

    todo = [it for it in items if not done(it)]
    print(f'{enc}: {len(items) - len(todo)} of {len(items)} removed slides already scored by all {len(models)} fold models; '
          f'{len(todo)} to run')
    t0, n, cmax, n_fb = time.time(), 0, 0.0, 0
    load = lambda it: read_bag(feature_path(enc, it['slide_id'], removed=True), ENCODER_DIM[enc])
    for it, (x, c) in tqdm(prefetch(todo, load, LOAD_WORKERS), total=len(todo), desc=f'{enc}: removed slides'):
        sid = it['slide_id']
        assert c.dtype == torch.float32, sid
        cmax = max(cmax, float(c.abs().max()))
        x, c = x.to(device), c.to(device)
        for e, m, temp, variant in models:
            part = parts[entry_key(e)]
            r = key_row(e, sid)
            if part.has(r):
                continue
            if x.is_cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            p, fb = probs_of(m, x, c, temp, variant)
            if x.is_cuda:
                torch.cuda.synchronize()
            assert np.isfinite(p).all() and abs(p.sum() - 1.0) < PROB_SUM_TOL, f'{entry_key(e)} {sid}: probabilities {p}'
            n_fb += int(fb)
            r.update({'protocol': e['protocol'], 'label': int(it['isup_grade']), 'data_provider': it['data_provider'],
                      'fold_label': int(it['fold_label']), 'feature_source': FEATURE_SOURCE[enc], 'n_patches': int(x.shape[0]),
                      'forward_variant': variant, 'fp32_fallback': bool(fb), 'ms': round((time.perf_counter() - t1) * 1000, 3)})
            r.update({PROB_COLS[i]: float(p[i]) for i in range(N_CLASSES)})
            part.add(r)
        del x, c
        n += 1
        if n % FLUSH_EVERY == 0:
            flush(n)
    flush(n)
    print(f'{enc}: {n} slides scored in {(time.time() - t0) / 60:.1f} min; largest coordinate {cmax:,.0f} px (float32); '
          f'{n_fb} slide x model outputs recomputed in float32 after a non-finite AMP output; every output finite')
    return parts


def primary_from_parts(parts, removed):
    '''Primary arm: for each removed slide the row of the fold model whose held-out fold equals the slide's fold label.'''
    fl = dict(zip(removed['slide_id'], removed['fold_label'].astype(int)))
    p = parts.copy()
    p['fold'] = p['fold'].astype(int)
    p['_fl'] = p['slide_id'].map(fl)
    assert p['_fl'].notna().all(), 'part rows for slides that are not removed slides'
    d = p[p['fold'] == p['_fl'].astype(int)].copy()
    key = ['encoder', 'seed', 'exp', 'slide_id']
    want = p[key].drop_duplicates()
    got = d.groupby(key).size()
    assert len(got) == len(want) and (got == 1).all(), 'primary arm: a slide has no (or more than one) model of its own fold'
    assert (d['fold'].values == d['_fl'].astype(int).values).all()
    d['fold_model_used'] = d['fold'].astype(str)
    d['n_fold_models'] = 1
    return d.drop(columns=['_fl'])


def secondary_from_parts(parts, n_folds=5):
    '''Secondary arm: the five-fold softmax-average ensemble (mean of the five fold models' probability vectors).'''
    key = ['encoder', 'seed', 'exp', 'slide_id']
    p = parts.copy()
    p['fold'] = p['fold'].astype(int)
    g = p.groupby(key, sort=True)
    nf = g['fold'].nunique()
    assert (nf == n_folds).all() and (g.size() == n_folds).all(), 'secondary arm: a slide is not scored by all five fold models'
    P = g[PROB_COLS].mean()
    other = g.agg(n_patches=('n_patches', 'first'), feature_source=('feature_source', 'first'),
                  forward_variant=('forward_variant', lambda v: '|'.join(sorted(set(map(str, v))))),
                  folds=('fold', lambda v: '_'.join(str(x) for x in sorted(v))))
    d = P.join(other).reset_index()
    d['fold_model_used'] = 'ensemble_' + d['folds']
    d['n_fold_models'] = n_folds
    return d.drop(columns=['folds'])


def removed_table(enc, parts, removed, n_folds=5):
    meta = removed.set_index('slide_id')
    frames = []
    for arm, d in (('primary', primary_from_parts(parts, removed)), ('secondary', secondary_from_parts(parts, n_folds))):
        d = d.sort_values(['seed', 'exp', 'slide_id']).reset_index(drop=True)
        P = d[PROB_COLS].to_numpy(dtype=np.float64)
        sid = d['slide_id'].astype(str).values
        out = pd.DataFrame({'encoder': enc, 'seed': d['seed'].astype(int).values,
                            'agg': d['exp'].str.replace('_bestHP', '', regex=False).values, 'exp': d['exp'].values,
                            'slide_id': sid, 'data_provider': meta.loc[sid, 'data_provider'].values,
                            'isup_label': meta.loc[sid, 'isup_grade'].astype(int).values,
                            'gleason_score': meta.loc[sid, 'gleason_score'].values,
                            'fold_label': meta.loc[sid, 'fold_label'].astype(int).values, 'arm': arm,
                            'fold_model_used': d['fold_model_used'].astype(str).values,
                            'n_fold_models': d['n_fold_models'].astype(int).values,
                            'n_patches': d['n_patches'].astype(int).values, 'feature_source': d['feature_source'].values,
                            'forward_variant': d['forward_variant'].astype(str).values})
        for i, col in enumerate(PROB_COLS):
            out[col] = P[:, i]
        out['pred_argmax'] = P.argmax(1)
        out['expected_grade'] = expected_isup(P)
        frames.append(out)
    res = pd.concat(frames, ignore_index=True)[OUT_COLS]
    Q = res[PROB_COLS].to_numpy(dtype=np.float64)
    assert np.isfinite(Q).all() and np.abs(Q.sum(1) - 1.0).max() < PROB_SUM_TOL, 'output probabilities'
    prim = res[res['arm'] == 'primary']
    assert (prim['fold_model_used'].astype(int) == prim['fold_label'].astype(int)).all(), 'primary routing'
    return res


def quick_summary(coh, rem, arm='primary'):
    '''Per (seed, configuration): QWK (argmax) on the cohort (stored OOF), on the removed slides and on all slides.'''
    rows = []
    r = rem[rem['arm'] == arm]
    for (seed, agg), gc_ in coh.groupby(['seed', 'agg']):
        gr = r[(r['seed'] == seed) & (r['agg'] == agg)]
        yc, pc = gc_['isup_label'].astype(int).values, gc_['pred_argmax'].astype(int).values
        yr, pr = gr['isup_label'].astype(int).values, gr['pred_argmax'].astype(int).values
        qa = qwk(np.concatenate([yc, yr]), np.concatenate([pc, pr]))
        qc = qwk(yc, pc)
        rows.append({'seed': int(seed), 'agg': agg, 'arm': arm, 'n_cohort': len(gc_), 'n_removed': len(gr),
                     'n_all': len(gc_) + len(gr), 'qwk_cohort': qc,
                     'qwk_removed': qwk(yr, pr) if len(gr) > 1 and len(set(yr)) > 1 else float('nan'),
                     'qwk_all': qa, 'qwk_all_minus_cohort': qa - qc})
    return pd.DataFrame(rows)


# ---------- UNI v1 arm (used only if every raw image is found in Step 2) ----------
def sha256_file(path, chunk=1 << 24):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def local_copy(src, local_dir):
    os.makedirs(local_dir, exist_ok=True)
    dst = os.path.join(local_dir, os.path.basename(src))
    tmp = dst + '.part'
    _with_drive_retry(lambda: shutil.copyfile(src, tmp), src)
    assert os.path.getsize(tmp) == os.path.getsize(src), f'incomplete copy of {src}'
    os.replace(tmp, dst)
    return dst


def uni_v1_encode(encoder, patches, batch_size):
    '''The GPU loop of the original extraction (UNI_Feature_Extraction.ipynb cell 6, extract_uni_features): uint8 ->
    [0, 1] -> bilinear 224 x 224 -> ImageNet normalisation -> UNI v1 under fp16 autocast -> float32 features.'''
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    patch_tensors = torch.from_numpy(np.stack(patches))
    feats = []
    with torch.inference_mode(), (torch.amp.autocast('cuda') if device.type == 'cuda' else nullcontext()):
        for b in range(0, len(patch_tensors), batch_size):
            batch_raw = patch_tensors[b:b + batch_size]
            batch_gpu = batch_raw.to(device).permute(0, 3, 1, 2).float() / 255.0
            batch_gpu = torch.nn.functional.interpolate(batch_gpu, size=(224, 224), mode='bilinear', align_corners=False)
            batch_gpu = (batch_gpu - mean) / std
            feats.append(encoder(batch_gpu).float().cpu())
    return torch.cat(feats, dim=0)


def extract_uni_v1_slide(path, pre, encoder):
    '''One slide with the project's SlidePreprocessor (tiling) and the original encoding loop. Returns (features float32
    [N, D], coords float32 [N, 2], info); (None, None, info) below the minimum patch count of the original extraction.'''
    slide = openslide.OpenSlide(path)
    try:
        level, read_size, step_l0, actual_mag, obj_power = pre.get_extraction_params(slide)
        patches, coords = pre.extract_patches_and_coords(slide)
    finally:
        slide.close()
    info = {'n_patches': len(patches), 'level': int(level), 'read_size': int(read_size), 'step_l0': int(step_l0),
            'objective_power': float(obj_power), 'effective_mag': float(actual_mag)}
    if len(patches) < EXTRACTION_CONFIG['min_patches_per_slide']:
        return None, None, info
    feats = uni_v1_encode(encoder, patches, EXTRACTION_CONFIG['encoder_batch_size'])
    return feats, torch.tensor(coords, dtype=torch.float32), info


def uni_v1_gate_verdict(rows, n_expected):
    '''R1_06 gates (papers/NCA 2026/revision_R1/analysis/r1_06_cost.py): G5 = every slide tiled exactly as the cached
    features (same coordinates and patch count; level 0, 256-pixel reads, 20x objective); G11 = smallest per-slide
    minimum cosine to the cached features > 0.99999.'''
    g = UNI_V1_GATE
    g5 = len(rows) == n_expected and all(
        r['same_tiling_as_cache'] and r['n_patches'] == r['n_patches_cache'] and r['level'] == g['same_tiling_level']
        and r['read_size'] == g['same_tiling_read_size'] and r['objective_power'] == g['same_tiling_objective_power'] for r in rows)
    g11 = bool(g5 and min(r['cos_min'] for r in rows) > g['min_of_per_slide_min_cosine_gt'])
    return {'rows': rows, 'G5_same_tiling': bool(g5), 'G11_cosine': g11, 'PASS': bool(g5 and g11),
            'thresholds': dict(g), 'source': 'R1_06 gates G5 and G11 (analysis/r1_06_cost.py L349-351, L457)'}


def run_uni_v1_reproduction_gate(encoder, pre, slides, slide_dirs, cache_dir, local_dir):
    rows = []
    for sid in slides:
        src = next((f'{d}/{sid}{EXTRACTION_CONFIG["slide_ext"]}' for d in slide_dirs
                    if os.path.exists(f'{d}/{sid}{EXTRACTION_CONFIG["slide_ext"]}')), None)
        assert src, f'gate slide {sid}: no raw image in {slide_dirs}'
        loc = local_copy(src, local_dir)
        try:
            feats, coords, info = extract_uni_v1_slide(loc, pre, encoder)
        finally:
            os.remove(loc)
        ref = _with_drive_retry(lambda: torch.load(f'{cache_dir}/{sid}.pt', map_location='cpu', weights_only=False), sid)
        rc = ref['coords']
        ref_c = (rc.numpy() if torch.is_tensor(rc) else np.asarray(rc)).astype(np.int64).reshape(-1, 2)
        same = bool(feats is not None and len(ref_c) == len(coords) and
                    np.array_equal(ref_c, coords.numpy().astype(np.int64)))
        r = dict(slide_id=sid, **info, n_patches_cache=int(len(ref_c)), same_tiling_as_cache=same, source=src)
        if same:
            rf = ref['features'].float()
            cos = F.cosine_similarity(feats.float(), rf, dim=1)
            r.update(cos_median=float(cos.median()), cos_min=float(cos.min()), max_abs_diff=float((feats.float() - rf).abs().max()))
        rows.append(r)
        print(f"gate slide {sid}: {info['n_patches']} patches (cache {len(ref_c)}), same tiling {same}, "
              f"cosine median {r.get('cos_median', float('nan')):.7f} min {r.get('cos_min', float('nan')):.7f}")
    return uni_v1_gate_verdict(rows, len(slides))


def extract_removed_uni_v1(encoder, pre, items, cache_dir, local_dir, record_path):
    '''UNI v1 features of the removed slides, one .pt per slide ({'features': [N, 1024] float32, 'coords': [N, 2]
    float32}, the format of UNI_features); atomic writes; finished and excluded slides are skipped on resume.'''
    os.makedirs(cache_dir, exist_ok=True)
    rec = json.load(open(record_path)) if os.path.exists(record_path) else {'excluded': {}, 'info': {}}
    todo = [it for it in items if not os.path.exists(f"{cache_dir}/{it['slide_id']}.pt") and it['slide_id'] not in rec['excluded']]
    print(f'UNI v1 extraction: {len(items) - len(todo)} of {len(items)} removed slides done or excluded; {len(todo)} to run')
    t0 = time.time()
    for i, it in enumerate(tqdm(todo, desc='UNI v1 extraction')):
        sid = it['slide_id']
        loc = local_copy(it['raw_image'], local_dir)
        try:
            feats, coords, info = extract_uni_v1_slide(loc, pre, encoder)
        finally:
            os.remove(loc)
        rec['info'][sid] = info
        if feats is None:
            rec['excluded'][sid] = f"only {info['n_patches']} patches (minimum {EXTRACTION_CONFIG['min_patches_per_slide']})"
        else:
            assert torch.isfinite(feats).all() and coords.dtype == torch.float32, sid
            tmp = f'{cache_dir}/{sid}.pt.tmp'
            torch.save({'features': feats, 'coords': coords}, tmp)
            os.replace(tmp, f'{cache_dir}/{sid}.pt')
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            json_dump(rec, record_path)
    json_dump(rec, record_path)
    done = [it['slide_id'] for it in items if os.path.exists(f"{cache_dir}/{it['slide_id']}.pt")]
    print(f'UNI v1 extraction: {len(done)} slides with features, {len(rec["excluded"])} excluded, '
          f'{(time.time() - t0) / 60:.1f} min this session')
    return done, rec
"""

CELL_STEP1 = r"""
# ---- Step 1: the removed slides, their fold labels, and the UNI2-h provider features ----
for _d in (OUT, GATES, PARTS, PROGRESS):
    ensure_out_dir(_d)
release = _with_drive_retry(lambda: pd.read_csv(RELEASE_CSV, dtype={'image_id': str}), RELEASE_CSV)
cohort = _with_drive_retry(lambda: pd.read_csv(COHORT_CSV, dtype={'image_id': str}), COHORT_CSV)
REMOVED = select_removed(release, cohort)
COHORT_FOLD_IDS, COHORT_LABEL, COHORT_PROVIDER = cohort_maps(cohort)
COUNTS = {'release': len(release), 'cohort': len(cohort), 'removed': len(REMOVED),
          'removed_by_provider': {str(k): int(v) for k, v in REMOVED['data_provider'].value_counts().sort_index().items()},
          'removed_by_fold': {int(k): int(v) for k, v in REMOVED['fold_label'].value_counts().sort_index().items()},
          'cohort_by_fold': {int(k): len(v) for k, v in sorted(COHORT_FOLD_IDS.items())}}
for _k in ('release', 'cohort', 'removed', 'removed_by_provider', 'removed_by_fold', 'cohort_by_fold'):
    assert COUNTS[_k] == EXPECTED[_k], f'GATE FAILED (counts): {_k} = {COUNTS[_k]}, expected {EXPECTED[_k]}'
print(f"Release {COUNTS['release']:,} - cohort {COUNTS['cohort']:,} = {COUNTS['removed']:,} removed slides; per provider "
      f"{COUNTS['removed_by_provider']}; per fold label {COUNTS['removed_by_fold']}")
print('Removed slides per ISUP grade:', REMOVED['isup_grade'].value_counts().sort_index().to_dict())

_names = set(_with_drive_retry(lambda: os.listdir(FEATURE_DIRS['UNI2-h']), FEATURE_DIRS['UNI2-h']))
_cohort_missing = sorted(s for s in COHORT_LABEL if f'{s}.h5' not in _names)
assert not _cohort_missing, f'{len(_cohort_missing)} cohort slides without provider UNI2-h features, e.g. {_cohort_missing[:3]}'
REMOVED['uni2h_features'] = [f'{s}.h5' in _names for s in REMOVED['slide_id']]
UNI2H_MISSING = REMOVED.loc[~REMOVED['uni2h_features'], 'slide_id'].tolist()
assert UNI2H_MISSING == EXPECTED['uni2h_missing'], f'GATE FAILED: removed slides without provider features {UNI2H_MISSING}'
del _names
AVAILABILITY = {'UNI2-h': {'feature_dir': FEATURE_DIRS['UNI2-h'], 'n_removed': len(REMOVED),
                           'n_with_features': int(REMOVED['uni2h_features'].sum()), 'missing': UNI2H_MISSING,
                           'missing_note': 'no provider file; listed as an all-white image in the first-place repository '
                                           '(src/dataset.py NOT_GOOD_IMAGE_IDS)'}}
print(f"UNI2-h provider features: {AVAILABILITY['UNI2-h']['n_with_features']:,} of {len(REMOVED):,} removed slides "
      f'(missing: {UNI2H_MISSING})')
"""

CELL_STEP2 = r"""
# ---- Step 2: UNI v1 arm, are the raw images of the removed slides on Drive? (named-file lookup; the arm needs all) ----
RAW_LISTING = {}
for _d in RAW_IMAGE_DIRS:
    RAW_LISTING[_d] = set(_with_drive_retry(lambda: os.listdir(_d), _d)) if os.path.isdir(_d) else None


def raw_image_of(sid):
    name = f"{sid}{EXTRACTION_CONFIG['slide_ext']}"
    for d in RAW_IMAGE_DIRS:
        if RAW_LISTING[d] is not None and name in RAW_LISTING[d]:
            return f'{d}/{name}'
    return None


REMOVED['raw_image'] = [raw_image_of(s) for s in REMOVED['slide_id']]
UNI_V1_REQUIRED = REMOVED.loc[REMOVED['uni2h_features'], 'slide_id'].tolist()     # the slides the UNI2-h arm scores
_have = REMOVED.loc[REMOVED['uni2h_features'], 'raw_image'].notna()
UNI_V1_ARM = bool(len(_have) and _have.all())
AVAILABILITY['UNI'] = {
    'rule': 'UNI v1 arm runs only if every removed slide scored by the UNI2-h arm has a raw image in RAW_IMAGE_DIRS',
    'raw_image_dirs': {d: (None if RAW_LISTING[d] is None else
                           int(sum(f"{s}{EXTRACTION_CONFIG['slide_ext']}" in RAW_LISTING[d] for s in REMOVED['slide_id'])))
                       for d in RAW_IMAGE_DIRS},
    'n_required': len(UNI_V1_REQUIRED), 'n_required_with_raw_image': int(_have.sum()),
    'n_removed_with_raw_image': int(REMOVED['raw_image'].notna().sum()), 'arm_runs': UNI_V1_ARM,
    'not_used': 'noisy_slides.zip at the Drive root (17.0 GB, 25 Feb 2026) lists exactly the 1,488 removed slides in '
                'noisy_slides.csv but is a truncated stored zip without a central directory (at most about 590 complete '
                'members); it is not read by this notebook'}
del RAW_LISTING
write_csv_atomic(REMOVED, f'{OUT}/removed_slides.csv')
json_dump(AVAILABILITY, f'{OUT}/availability.json')
ENCODERS_TO_RUN = ['UNI2-h'] + (['UNI'] if UNI_V1_ARM else [])
print('Raw images of removed slides per folder (None = folder absent):', AVAILABILITY['UNI']['raw_image_dirs'])
if UNI_V1_ARM:
    print(f'UNI v1 arm RUNS: all {len(UNI_V1_REQUIRED):,} required raw images found.')
else:
    print('!' * 100 + f"\nUNI v1 arm SKIPPED: raw images found for {AVAILABILITY['UNI']['n_required_with_raw_image']:,} of the "
          f'{len(UNI_V1_REQUIRED):,} removed slides that the UNI2-h arm scores. Our UNI v1 features exist for the cohort '
          'only, and the raw images of the removed slides are not on Drive, so no UNI v1 result is produced.\n' + '!' * 100)
print('Encoders scored in this run:', ENCODERS_TO_RUN)
"""

CELL_STEP2B = r"""
# ---- Step 2b: UNI v1 features of the removed slides (runs only if Step 2 found every raw image) ----
UNI_V1_EXTRACTED, UNI_V1_RECORD, UNI_V1_WEIGHTS, UNI_V1_GATE_RESULT = [], None, None, None
if not UNI_V1_ARM:
    print('UNI v1 arm skipped (Step 2): nothing to extract.')
else:
    if IN_COLAB:
        subprocess.run(['apt-get', 'install', '-y', '-q', 'openslide-tools'], capture_output=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openslide-python', 'timm', 'opencv-python-headless',
                        'huggingface_hub'], capture_output=True)
    import cv2, openslide, timm
    from PIL import Image
    from huggingface_hub import hf_hub_download, login as _hf_login
    assert HF_TOKEN_OK or not IN_COLAB, ('the UNI v1 arm needs a Hugging Face token with access to MahmoodLab/UNI: add it '
                                         'to Colab Secrets under the name HF_TOKEN and allow this notebook to read it')
    if IN_COLAB:
        _hf_login(token=HF_TOKEN, add_to_git_credential=False)
    enc_uni = UNIv1Encoder().to(device).eval()
    _w = hf_hub_download('MahmoodLab/UNI', 'pytorch_model.bin')
    UNI_V1_WEIGHTS = {'path': _w, 'snapshot_commit': os.path.basename(os.path.dirname(_w)), 'sha256': sha256_file(_w),
                      'sha256_methods': UNI_V1_WEIGHTS_SHA256_METHODS}
    UNI_V1_WEIGHTS['equal_to_methods'] = UNI_V1_WEIGHTS['sha256'] == UNI_V1_WEIGHTS_SHA256_METHODS
    print('UNI v1 weights:', UNI_V1_WEIGHTS)
    pre = SlidePreprocessor(patch_size=EXTRACTION_CONFIG['patch_size'], target_mag=EXTRACTION_CONFIG['target_magnification'],
                            min_tissue_ratio=EXTRACTION_CONFIG['min_tissue_ratio'], sat_thresh=EXTRACTION_CONFIG['sat_thresh'],
                            median_blur=EXTRACTION_CONFIG['median_blur'], morph_close=EXTRACTION_CONFIG['morph_close'],
                            white_sat_thresh=EXTRACTION_CONFIG['white_sat_thresh'],
                            black_rgb_thresh=EXTRACTION_CONFIG['black_rgb_thresh'])
    _gate_slides = UNI_V1_GATE_SLIDES[:DRY_RUN_UNI_V1_GATE_SLIDES] if DRY_RUN else UNI_V1_GATE_SLIDES
    UNI_V1_GATE_RESULT = run_uni_v1_reproduction_gate(enc_uni, pre, _gate_slides, UNI_V1_GATE_SLIDE_DIRS,
                                                      FEATURE_DIRS['UNI'], LOCAL_TMP)
    UNI_V1_GATE_RESULT['weights'] = UNI_V1_WEIGHTS
    json_dump(UNI_V1_GATE_RESULT, f'{GATES}/uni_v1_extraction_reproduction.json')
    assert UNI_V1_GATE_RESULT['PASS'], ('GATE FAILED (UNI v1 extraction reproduction): no UNI v1 feature is extracted; see '
                                        f'{GATES}/uni_v1_extraction_reproduction.json')
    print('UNI v1 extraction reproduction gate PASSED (identical tiling on every gate slide; smallest per-slide minimum cosine '
          f"{min(r['cos_min'] for r in UNI_V1_GATE_RESULT['rows']):.7f} > {UNI_V1_GATE['min_of_per_slide_min_cosine_gt']})")
    _sel = REMOVED[REMOVED['raw_image'].notna()]
    if DRY_RUN:
        _sel = _sel.groupby('fold_label', group_keys=False).head(DRY_RUN_REMOVED_PER_FOLD)
    ensure_out_dir(UNI_V1_CACHE)
    UNI_V1_EXTRACTED, UNI_V1_RECORD = extract_removed_uni_v1(enc_uni, pre, _sel.sort_values('slide_id').to_dict('records'),
                                                             UNI_V1_CACHE, LOCAL_TMP, f'{PROGRESS}/uni_v1_extraction.json')
    del enc_uni
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
"""

CELL_STEP3 = r"""
# ---- Step 3: the nested fold models of each encoder and their stored out-of-fold predictions ----
ENTRIES, STORED, DISCOVERY_NOTES = {}, {}, {}
for enc in ENCODERS_TO_RUN:
    _all, DISCOVERY_NOTES[enc] = discover_model_entries(enc, f'{OUT}/__no_v20__', NESTED_ROOT)
    ents = sorted([e for e in _all if e['protocol'] == 'nested'], key=entry_order)
    _sets = collections.defaultdict(list)
    for e in ents:
        _sets[(int(e['seed']), e['agg'])].append(int(e['fold']))
    assert (len(ents) == EXPECTED['models_per_encoder'] and {s for s, _ in _sets} == set(EXPECTED['seeds'])
            and len(_sets) == len(EXPECTED['seeds']) * len(AGGS) and all(sorted(f) == [0, 1, 2, 3, 4] for f in _sets.values())), \
        f'GATE FAILED: {len(ents)} nested {enc} fold models found, expected {EXPECTED["models_per_encoder"]}; notes {DISCOVERY_NOTES[enc]}'
    if DRY_RUN:
        ents = [e for e in ents if int(e['seed']) == DRY_RUN_SEED and e['exp'] == DRY_RUN_EXP]
        assert len(ents) == 5, ents
    recs, report = check_stored_predictions(enc, ents, COHORT_FOLD_IDS, COHORT_LABEL)
    json_dump(report, f'{GATES}/stored_predictions_check_{enc}.json')
    coh = cohort_table(enc, ents, recs, COHORT_PROVIDER)
    write_csv_atomic(coh, f'{OUT}/cohort_oof_predictions_{enc}.csv')
    ENTRIES[enc], STORED[enc] = ents, recs
    print(f'{enc}: {len(ents)} fold models; stored predictions checked ({len(coh):,} cohort rows = '
          f"{coh.groupby(['seed', 'exp']).ngroups} model sets x {COUNTS['cohort']:,} slides)")
    del coh
"""

CELL_STEP4 = r"""
# ---- Step 4: checkpoint gate (every fold model re-predicts a fixed sample of its held-out cohort slides) ----
GATE_RESULTS = {}
for enc in ENCODERS_TO_RUN:
    GATE_RESULTS[enc] = run_checkpoint_gate(enc, ENTRIES[enc], STORED[enc])
"""

CELL_STEP5 = r"""
# ---- Step 5: score the removed slides with every fold model (resume-safe; one part file per fold model) ----
REMOVED_ITEMS = {}
for enc in ENCODERS_TO_RUN:
    if enc == 'UNI2-h':
        _sel = REMOVED[REMOVED['uni2h_features']]
    else:
        _sel = REMOVED[REMOVED['slide_id'].isin(set(UNI_V1_EXTRACTED))]
    if DRY_RUN:
        _sel = _sel.groupby('fold_label', group_keys=False).head(DRY_RUN_REMOVED_PER_FOLD)
    REMOVED_ITEMS[enc] = _sel.sort_values('slide_id').to_dict('records')
    _models = []
    for e in tqdm(ENTRIES[enc], desc=f'{enc}: load fold models'):
        m, temp, hp, meta = load_fold_model(e, enc, STORED[enc][entry_key(e)])
        _models.append((e, m, temp, GATE_RESULTS[enc][entry_key(e)]['variant']))
    score_removed(enc, _models, REMOVED_ITEMS[enc])
    del _models
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
"""

CELL_STEP6 = r"""
# ---- Step 6: merge, per-slide output tables (both arms), hard gates, quick summary ----
OUTPUT_FILES, QUICK = {}, {}
for enc in ENCODERS_TO_RUN:
    ents, items = ENTRIES[enc], REMOVED_ITEMS[enc]
    parts = read_parts([part_path(enc, e) for e in ents], PART_KEY)
    _want = {(int(e['seed']), e['exp'], int(e['fold'])) for e in ents}
    _ids = {it['slide_id'] for it in items}
    parts['slide_id'] = parts['slide_id'].astype(str)
    parts = parts[[(int(s), x, int(f)) in _want for s, x, f in zip(parts['seed'], parts['exp'], parts['fold'])]]
    parts = parts[parts['slide_id'].isin(_ids)].reset_index(drop=True)
    assert len(parts) == len(ents) * len(items), f'GATE FAILED: {len(parts)} rows, expected {len(ents)} x {len(items)}'
    _P = parts[PROB_COLS].to_numpy(dtype=np.float64)
    assert np.isfinite(_P).all() and np.abs(_P.sum(1) - 1.0).max() < PROB_SUM_TOL, 'GATE FAILED: probabilities'
    rem = removed_table(enc, parts, REMOVED, n_folds=5)
    OUTPUT_FILES[f'removed_{enc}'] = write_csv_atomic(rem, f'{OUT}/removed_slides_predictions_{enc}.csv')
    OUTPUT_FILES[f'cohort_{enc}'] = f'{OUT}/cohort_oof_predictions_{enc}.csv'
    coh = pd.read_csv(OUTPUT_FILES[f'cohort_{enc}'], dtype={'slide_id': str})
    assert not set(coh['slide_id']) & set(rem['slide_id']), 'a removed slide is also a cohort slide'
    q = pd.concat([quick_summary(coh, rem, 'primary'), quick_summary(coh, rem, 'secondary')], ignore_index=True)
    OUTPUT_FILES[f'summary_{enc}'] = write_csv_atomic(q, f'{OUT}/summary_quick_{enc}.csv')
    QUICK[enc] = q
    print(f'\n{enc}: {len(rem):,} output rows ({len(items):,} removed slides x {len(ents) // 5} model sets x 2 arms); every '
          'primary-arm slide scored by the model of its own fold')
    with pd.option_context('display.width', 200):
        print(q.groupby(['arm', 'agg'])[['n_cohort', 'n_removed', 'n_all', 'qwk_cohort', 'qwk_removed', 'qwk_all',
                                         'qwk_all_minus_cohort']].mean().round(4).to_string())
    del parts, rem, coh
print('\nQWK on the removed slides alone is low by construction (these slides were removed because labels and model '
      'predictions disagreed); the informative value is qwk_all, against qwk_cohort.')


def _fallback_values(r):
    pick = ('n', 'qwk_stored', 'qwk_recomputed', 'abs_dqwk', 'agreement', 'max_abs_prob_diff', 'pass')
    return {'sample': {v: {m: t[m] for m in pick} for v, t in r['sample']['tried'].items()},
            'whole_fold': {v: {m: t[m] for m in pick} for v, t in r['whole_fold']['tried'].items()},
            'variant_used': r['variant'], 'pass': r['pass']}


GATE_FALLBACK = {enc: {k: _fallback_values(r) for k, r in sorted(GATE_RESULTS[enc].items()) if r.get('decided_by') == 'whole_fold'}
                 for enc in ENCODERS_TO_RUN}
print('\nCheckpoint gate: fold models decided on the WHOLE held-out fold after failing the fixed sample')
for enc in ENCODERS_TO_RUN:
    if not GATE_FALLBACK[enc]:
        print(f'  {enc}: none (all {len(GATE_RESULTS[enc])} fold models passed on the sample)')
    for k, fv in GATE_FALLBACK[enc].items():
        v0 = GATE_VARIANTS[0]
        s, w = fv['sample'][v0], fv['whole_fold'][fv['variant_used'] or v0]
        print(f"  {enc} {k}: sample ({s['n']}, {v0}) agreement {s['agreement']:.4f}, abs dQWK {s['abs_dqwk']:.5f} -> FAIL; "
              f"whole fold ({w['n']}, {fv['variant_used']}) agreement {w['agreement']:.4f}, abs dQWK {w['abs_dqwk']:.5f} -> "
              f"{'PASS' if fv['pass'] else 'FAIL'}")
RUN_INFO = {'notebook': NOTEBOOK_NAME, 'dry_run': bool(DRY_RUN), 'versions': VERSIONS, 'counts': COUNTS,
            'gate_whole_fold_fallback': GATE_FALLBACK,
            'gate_decided_by': {enc: dict(collections.Counter(r.get('decided_by', 'sample') for r in GATE_RESULTS[enc].values()))
                                for enc in ENCODERS_TO_RUN},
            'availability': AVAILABILITY, 'encoders_scored': ENCODERS_TO_RUN,
            'n_removed_scored': {enc: len(REMOVED_ITEMS[enc]) for enc in ENCODERS_TO_RUN},
            'n_models': {enc: len(ENTRIES[enc]) for enc in ENCODERS_TO_RUN},
            'gate_variants_used': {enc: dict(collections.Counter(r['variant'] for r in GATE_RESULTS[enc].values()))
                                   for enc in ENCODERS_TO_RUN},
            'gate_thresholds': CKPT_GATE, 'gate_sample_rule': sample_rule(),
            'uni_v1_extraction_gate': None if UNI_V1_GATE_RESULT is None else {k: UNI_V1_GATE_RESULT[k] for k in
                                                                               ('G5_same_tiling', 'G11_cosine', 'PASS')},
            'uni_v1_weights': UNI_V1_WEIGHTS, 'decoding': 'argmax (the rule of the paper PANDA QWK); expected grade stored',
            'output_files': OUTPUT_FILES, 'discovery_notes': DISCOVERY_NOTES,
            'wall_min': (time.time() - T_START) / 60, 'utc': now_utc()}
json_dump(RUN_INFO, f"{OUT}/run_info_{now_utc().replace(':', '')}.json")
print(f'\nDone. Files are in {OUT}')
print('Send back: the output of this cell and of the Step 4 cell (gate lines), and the folder name; the local script '
      'r2_02_analysis.py reads removed_slides.csv, cohort_oof_predictions_*.csv and removed_slides_predictions_*.csv.')
"""

MD_STEP2 = r"""
## Step 2: UNI v1 arm, raw images of the removed slides

Our UNI v1 features (`MyDrive/UNI_features`) exist for the 9,128 cohort slides only. Extracting them for the removed slides needs the raw images, which this step looks up by file name in `RAW_IMAGE_DIRS`. State on 5 Dec 2026: the full PANDA release folder (`panda-data/prostate-cancer-grade-assessment/train_images`, the source of the cohort copy `PANDA_Subset_9128/images`) is no longer on Drive; `PANDA_Subset_9128/images` holds cohort slides only; `PANDA_Subset_600/images` holds 86 removed slides. The archive `noisy_slides.zip` at the Drive root lists the 1,488 removed slides in `noisy_slides.csv`, but the zip is truncated (no central directory; about 590 complete members by size) and is not used. The UNI v1 arm therefore stays off unless all the raw images are restored, for example into `MyDrive/PANDA_removed_1488/images/`; then this notebook runs it automatically on its next Run all (extraction gate, extraction, model gate, scoring).
"""

MD_FX = r"""
## Project preprocessing and UNI v1 encoder (verbatim from `01-data-preparation/UNI_Feature_Extraction.ipynb` cell 6)

Used only by the UNI v1 arm (Step 2b), exactly as R1_06 used it: `SlidePreprocessor` (tissue mask and tiling at 20x) and `UNIv1Encoder` (the UNI v1 wrapper of the extraction). The original multi-worker function `extract_uni_features` is defined but never called (it stops for a keyboard answer when its slide check fails); Step 2b calls the classes with the same GPU loop (fp16 autocast, batch 256, bilinear 224, ImageNet normalisation).
"""

MD_STEP2B = r"""
## Step 2b: UNI v1 extraction for the removed slides (only if Step 2 found every raw image)

Reproduction gate first: the ten PANDA cohort slides of R1_06 are re-extracted and compared with the cached features in `UNI_features`. The statistic and thresholds are those of the same check in R1_06 (`papers/NCA 2026/revision_R1/analysis/r1_06_cost.py`): gate G5, identical tiling on every slide (same coordinates and patch count; level 0, 256-pixel reads, 20x objective), and gate G11, smallest per-slide minimum cosine similarity > 0.99999 (R1_06 measured 0.9999989). Only if it passes are the removed slides extracted, into `removed_slides/uni_v1_features_removed/` (one `.pt` per slide, resume-safe). Slides with fewer than 10 patches are excluded, as in the original extraction.
"""

MD_STEP4 = r"""
## Step 4: checkpoint gate (must pass before any removed slide is scored)

Thresholds of R1_05 and R1_08: abs(QWK of the recomputed argmax - QWK of the stored argmax) <= 1e-3 and argmax agreement >= 0.99 (on 2-3 Nov all 90 UNI v1 models reproduced their stored predictions exactly with the first variant below, and all 90 UNI2-h models passed with plain float32, both on whole folds).

1. **Fast check on a fixed sample.** For each fold, 300 held-out cohort slides (`numpy.random.default_rng([20261205, fold])` on the sorted slide ids; the same sample for every model of the fold) are re-predicted by each of the 18 fold models of that fold (6 configurations x 3 seeds). Variants in order: `r1_02n_eval` (the evaluation of the nested runs), `amp_fp32in`, `fp32`; the first that passes is used. The coordinate-using models are first run on the sample slide with the largest coordinate.
2. **Whole-fold decision for a model that fails on the sample.** On 300 slides a single argmax flip by two grades already moves QWK by more than 1e-3, so a sample failure can be spurious. Such a model is re-evaluated on its whole held-out fold (about 1,800 slides, the unit on which R1_05 and R1_08 applied the thresholds; all variants, the first that passes decides). Only a whole-fold failure stops the notebook. The fold's feature files are read once for all its failing models (about 10-15 extra minutes per such fold).

`gates/checkpoint_reproduction_{encoder}.json` records for every model which level decided (`decided_by`: `sample` or `whole_fold`) and the values of both levels; Step 6 lists every model that needed the whole-fold decision.
"""

MD_STEP5 = r"""
## Step 5: score the removed slides

Each removed slide is read once and run through all fold models of the encoder (90), each with the forward variant that passed its gate. Primary arm (derived in Step 6): the fold model whose held-out fold equals the slide's fold label; secondary arm: the five-fold softmax-average ensemble. One part file per fold model under `parts/{encoder}/`, flushed every 100 slides; a resumed run skips finished slide x model rows.
"""

MD_STEP6 = r"""
## Step 6: per-slide outputs, hard gates and a quick summary

`removed_slides_predictions_{encoder}.csv`: one row per configuration, seed, removed slide and arm, with the six probabilities, the argmax grade (the paper's PANDA rule), the expected grade and the fold model used (`0`-`4` in the primary arm, `ensemble_0_1_2_3_4` in the secondary arm). `cohort_oof_predictions_{encoder}.csv`: the stored out-of-fold predictions of the cohort in the same layout. The quick summary (QWK on the cohort, on the removed slides and on all slides, per configuration and seed) is a first look only; `r2_02_analysis.py` produces the full, checked summaries. QWK on the removed slides alone is low by construction; the informative value is QWK on all slides.
"""


# =====================================================================================================================
# builder
# =====================================================================================================================

def py311_fstring_problems(src):
    """f-string constructs that Python 3.11 rejects (PEP 701 is 3.12+): a quote character inside a replacement field
    equal to the quote of an enclosing f-string, or a backslash inside a replacement field. Uses the 3.12+ tokenizer."""
    problems = []
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    stack = []          # per open f-string: [quote_char, brace_depth]
    for t in toks:
        name = tokenize.tok_name[t.type]
        if name == "FSTRING_START":
            q = t.string.lstrip("rRbBfFuU")[:1]
            if stack and stack[-1][1] > 0 and any(s[0] == q for s in stack):
                problems.append((t.start, "nested f-string reuses an enclosing quote"))
            stack.append([q, 0])
            continue
        if name == "FSTRING_END":
            stack.pop()
            continue
        if not stack:
            continue
        if t.type == tokenize.OP and t.string == "{":
            stack[-1][1] += 1
        elif t.type == tokenize.OP and t.string == "}":
            stack[-1][1] -= 1
        elif stack[-1][1] > 0:
            if t.type == tokenize.STRING:
                q = t.string.lstrip("rRbBfFuU")[:1]
                if any(s[0] == q for s in stack):
                    problems.append((t.start, f"string {t.string[:20]!r} reuses an enclosing f-string quote"))
                if "\\" in t.string:
                    problems.append((t.start, "backslash inside a replacement field"))
            elif name == "COMMENT":
                problems.append((t.start, "comment inside a replacement field"))
    return problems


COMMENT_EDITS = [(EM_DASH, "-"), ("(subset_indices)", "(subset_indices)")]


def clean_comments(src):
    """Comment-only edits of a copied cell (em dash -> hyphen; an internal label removed). The code is asserted to be
    unchanged: the abstract syntax tree before and after the edit must be identical."""
    lines = src.split("\n")
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type != tokenize.COMMENT:
            continue
        new = t.string
        for a, b in COMMENT_EDITS:
            new = new.replace(a, b)
        if new != t.string:
            (r, c0), (r2, c1) = t.start, t.end
            assert r == r2 and lines[r - 1][c0:c1] == t.string
            lines[r - 1] = lines[r - 1][:c0] + new + lines[r - 1][c1:]
    out = "\n".join(lines)
    assert ast.dump(ast.parse(out)) == ast.dump(ast.parse(src)), "a comment edit changed the code"
    return out


def build(repo, out_path):
    tools = repo / "CLAM-master/final-code/09-nca-revision/tools"
    sys.dont_write_bytecode = True                # never write .pyc files into the project tree
    sys.path.insert(0, str(tools))
    import make_nb05_uni2h_tcga as nb5          # noqa: E402  (shared R1 cells; importing builds nothing)
    import colab_secret_block as emb            # noqa: E402  (the Colab-Secrets block B_ORIG)

    m21, m23, m25 = nb5.v20_model_cells(repo)
    v20_uni = json.loads((repo / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb").read_text(encoding="utf-8"))
    assert ["".join(v20_uni["cells"][i]["source"]) for i in (21, 23, 25)] == [m21, m23, m25], "v20 UNI / UNI2-h model cells differ"
    fx = json.loads((repo / "CLAM-master/final-code/01-data-preparation/UNI_Feature_Extraction.ipynb").read_text(encoding="utf-8"))
    fx_cell = "".join(fx["cells"][6]["source"])
    assert "class SlidePreprocessor" in fx_cell and "class UNIv1Encoder" in fx_cell and "def extract_uni_features" in fx_cell
    assert "def __init__(self, patch_size=256, target_mag=20" in fx_cell
    assert nb5.TOKEN_RE.search(fx_cell) is None, "token in the copied extraction cell"

    own = {"MD_HEADER": MD_HEADER, "CELL_SETUP": CELL_SETUP, "CELL_CONFIG": CELL_CONFIG, "CELL_TOOLS": CELL_TOOLS,
           "CELL_STEP1": CELL_STEP1, "CELL_STEP2": CELL_STEP2, "CELL_STEP2B": CELL_STEP2B, "CELL_STEP3": CELL_STEP3,
           "CELL_STEP4": CELL_STEP4, "CELL_STEP5": CELL_STEP5, "CELL_STEP6": CELL_STEP6, "MD_STEP2": MD_STEP2,
           "MD_FX": MD_FX, "MD_STEP2B": MD_STEP2B, "MD_STEP4": MD_STEP4, "MD_STEP5": MD_STEP5, "MD_STEP6": MD_STEP6}
    bad_label = re.compile(r"\bagent\b|\bS1[0-9]{2}\b", re.IGNORECASE)
    for name, text in own.items():
        assert EM_DASH not in text, f"em dash in {name}"
        m = bad_label.search(text)
        assert m is None, f"internal label {m.group(0)!r} in {name}"
        if name.startswith("CELL_"):
            probs = py311_fstring_problems(text.strip("\n"))
            assert not probs, f"{name}: Python 3.11 f-string problems {probs}"
    # the Colab-Secrets block of tools/colab_secret_block.py must appear exactly once, verbatim
    setup_lines = CELL_SETUP.strip("\n").split("\n")
    hits = [i for i in range(len(setup_lines)) if setup_lines[i:i + len(emb.B_ORIG)] == emb.B_ORIG]
    assert len(hits) == 1, "the Colab-Secrets block of colab_secret_block.py must appear exactly once"
    assert CELL_CONFIG.count("\nDRY_RUN = False ") == 1, "the DRY_RUN switch must appear exactly once"

    md, code = nb5.md, nb5.code
    helpers, constants, model_tools = (clean_comments(nb5.CELL_HELPERS.strip("\n")),
                                       clean_comments(nb5.CELL_PIPELINE_CONSTANTS.strip("\n")),
                                       clean_comments(nb5.CELL_MODEL_TOOLS.strip("\n")))
    m21, m23, m25, fx_cell = (clean_comments(x) for x in (m21, m23, m25, fx_cell))
    cells = [
        md(MD_HEADER),
        md("## Step 0: setup and configuration"),
        code(CELL_SETUP), code(helpers), code(constants), code(CELL_CONFIG),
        md("## Model code (code verbatim from `CLAM_TR_v20_UNI2h_Colab.ipynb` cells 21, 23 and 25, identical in the UNI v1 "
           "notebook; only comment punctuation normalised) and model tools (shared with R1_05 and R1_08)"),
        code(m21), code(m23), code(m25), code(model_tools), code(CELL_TOOLS),
        md("## Step 1: the removed slides (release fold file minus the denoised cohort file) and the UNI2-h features"),
        code(CELL_STEP1),
        md(MD_STEP2), code(CELL_STEP2),
        md(MD_FX), code(fx_cell),
        md(MD_STEP2B), code(CELL_STEP2B),
        md("## Step 3: the nested fold models and their stored out-of-fold predictions"),
        code(CELL_STEP3),
        md(MD_STEP4), code(CELL_STEP4),
        md(MD_STEP5), code(CELL_STEP5),
        md(MD_STEP6), code(CELL_STEP6),
    ]
    for i, c in enumerate(cells):                 # whole notebook, copied cells included
        assert EM_DASH not in c["source"], f"em dash in cell {i}"
        m = bad_label.search(c["source"])
        assert m is None, f"internal label {m.group(0)!r} in cell {i}"
    text = nb5.check_and_write(cells, out_path, gpu="L4")
    nb = json.loads(text)
    n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
    assert nb5.TOKEN_RE.search(text) is None
    return out_path, len(nb["cells"]), n_code, len(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    # placed in 09-nca-revision/tools (as the R1 generators): the notebook goes next to the R1 notebooks
    ap.add_argument("--out", default=str((HERE.parent if HERE.name == "tools" else HERE) / NB_NAME))
    a = ap.parse_args()
    out, n, n_code, size = build(Path(a.repo), Path(a.out))
    print(f"wrote {out}: {n} cells ({n_code} code), {size:,} bytes; every code cell compiles; Python 3.11 f-string check, "
          f"token check, em-dash and label checks passed")


if __name__ == "__main__":
    main()
