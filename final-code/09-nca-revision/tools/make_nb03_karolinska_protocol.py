"""Build R1_03_karolinska_only_protocol.ipynb (NCA revision R1; Reviewer #3 point 1, compliance-matrix rows R3-1b, R2-5d).

The competitor's evaluation protocol (Hao et al., MIA 110 (2026) 104005; facts in papers/NCA 2026/revision_R1/
01_revision_plan.md Section 1.2) replicated on our cohort: train on PANDA Karolinska only (the Karolinska slides of the
9,128-slide Kaggle cohort, Kaggle `kfold` restricted to Karolinska as the five outer folds, nested inner validation),
evaluate EVERY fold model separately on Radboud (all Radboud slides of the cohort, never trained on), TCGA-PRAD 426 DX
and the 118 benign TS; report mean +/- SD over the five fold models (competitor style) and the five-fold ensemble,
under argmax and E[ISUP]. Models: ABMIL, RetNet, SpatialMultRetNet (v20 cells 21/23/25, verbatim) + CLAM-SB, CLAM-MB
(tools/clam_models.py). UNI v1 only, seed 42.

    python -P tools/make_nb03_karolinska_protocol.py [PROJECT_ROOT]

Requires tools/clam_param_counts.json (written by tools/test_clam_models.py) for the parameter-count gates.
"""
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import clam_models as cm  # noqa: E402
from nested_training import NESTED_CELL  # noqa: E402
from coords_fp32 import COORDS_FP32_CELL, MD_COORDS_FP32  # noqa: E402  (31 Oct 2026: float32 coordinates in the GPU cache)

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else cm.project_root()
OUT = TOOLS.parent / "R1_03_karolinska_only_protocol.ipynb"
V20 = cm.load_v20_cells(ROOT)
COUNTS = json.loads((TOOLS / "clam_param_counts.json").read_text(encoding="utf-8"))["by_encoder"]["UNI"]
EXPECTED = {"ABMIL_bestHP": 790791, "RetNet_bestHP": 4204295, "SpatialMultRetNet_bestHP": 4204295,   # spec Section 6
            "CLAM_SB": COUNTS["CLAM_SB"], "CLAM_MB": COUNTS["CLAM_MB"]}
md, code = cm.md_cell, cm.code_cell

INTRO = r"""
# NCA revision R1-03: the competitor's evaluation protocol replicated on our cohort (Karolinska-only training)

**Answers:** Reviewer 3 point 1 ("a fairer comparison might require testing the proposed aggregator under the competitor's evaluation protocol too"; compliance-matrix row **R3-1b**) and Reviewer 2 comment 5 (row **R2-5d**: qualify literature comparisons).

**Competitor protocol** (Hao et al., MIA 110 (2026) 104005, as read in `01_revision_plan.md` Section 1.2): training on PANDA **Karolinska only** (5,448 WSIs), five fold models, **each fold model evaluated separately** on the test cohorts, **mean +/- SD over the five fold models**; tests on Radboud (4,506 WSIs) and TCGA-PRAD (449 cancer + 20 benign); decoding rule not stated.

**What this notebook does (protocol replication on our cohort, not an exact reproduction)**
1. Training set = the Karolinska slides of our denoised 9,128-slide Kaggle cohort (**5,121 slides**; the data cell computes and prints the number). The competitor trained on all 5,448 Karolinska WSIs; our Karolinska part is the model-based-denoised subset of the Kaggle 1st-place solution, so the training sets differ.
2. Outer folds = the Kaggle `kfold` column restricted to Karolinska; nested inner validation (10 %, stratified on ISUP), selection and early stopping on inner-validation QWK, class weights from the Karolinska outer-training partition (protocol spec `09_execution_protocol_spec.md`, as in R1_02n). Seed 42. UNI v1 features.
3. Models: ABMIL, RetNet, SpatialMultRetNet (v20 classes, cells 21/23/25 verbatim, best-HP set) and CLAM-SB, CLAM-MB (official CLAM code, `tools/clam_models.py`).
4. Every fold model is evaluated separately on: (i) its own held-out Karolinska fold (in-distribution), (ii) **all Radboud slides** of the cohort (never seen in training; 4,007 vs the competitor's 4,506), (iii) TCGA-PRAD **426** Diagnostic Slides (the competitor used 449; 23 of the 449 have no mappable Gleason label), (iv) the **118** benign Tissue Slides (frozen sections; the competitor used 20 benign slides of unstated type).
5. Reported: per-fold-model mean +/- SD (competitor style) **and** the five-fold softmax ensemble, under argmax (R1) and E[ISUP] at T = 1 (R2); TCGA compositions cancer-only (426), matched-20 benign (20 of the 118, seeds 1-20, benign ordering of the published `predictions_20x_benign.csv`, as in the published audit) and full (544).
6. Gates: fold identity against the published v20 folds; record fields of spec Section 4; probability sums; legacy >= selected; strict reload reproducing the saved probabilities; fp32 state dicts; parameter counts (ABMIL 790,791; RetNet / SpatialMultRetNet 4,204,295; CLAM-SB __SB__; CLAM-MB __MB__).

**Writes only to** `CLAM_TR_Results/revision_R1/karolinska_only/` (`seed42_nested/UNI/predictions|checkpoints`, progress files, `external/per_fold_probs.csv` with `seed,exp,encoder,fold,cohort,feature_source,slide_id,label,prob_0..prob_5` (`feature_source`: `panda_uni_v1` for Karolinska / Radboud, `uni_v1_20x` for TCGA-PRAD), summaries). Resume-safe: run all cells again after a disconnect.

**How to run:** Runtime -> GPU (T4 / L4, **High-RAM**), first `DRY_RUN = True` once (a few minutes), then `DRY_RUN = False` and Run all. Estimated GPU time (from the R1_00 timing probe of 30 Oct 2026 on an L4: 43 s per epoch for ABMIL and 117 s for RetNet on a full fold; Karolinska-only training uses 56 % of the slides): about 4-6 h on an L4. One notebook, one Run all; after a disconnect open the same notebook and Run all again.
""".replace("__SB__", f"{EXPECTED['CLAM_SB']:,}").replace("__MB__", f"{EXPECTED['CLAM_MB']:,}")

SETUP = r"""
# ── Setup (no Hugging Face token needed: all features are pre-extracted) ──
import os, sys, json, time, glob, random, shutil, threading, concurrent.futures, traceback, platform
from contextlib import nullcontext
from datetime import datetime
import numpy as np
import pandas as pd
import h5py
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (cohen_kappa_score, accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score, classification_report)
from scipy import stats

try:
    from google.colab import drive as _gdrive
    _gdrive.mount('/content/drive')
except ImportError:
    print('Not on Colab (local CPU smoke test): paths come from R1_DRIVE_ROOT / R1_CONTENT_ROOT')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '(no GPU: only DRY_RUN is practical)')
print('torch', torch.__version__, '| numpy', np.__version__, '| pandas', pd.__version__, '| sklearn', sklearn.__version__)
"""

CONFIG_CELL = r"""
# ============================================================
# Configuration (edit only this cell)
# ============================================================
DRY_RUN = False                 # True first: small Karolinska / Radboud / TCGA subsets, 2 epochs, outputs in .../dry_run/
SEEDS = [42]                    # one training realisation (R3-1b)
ENCODER = 'UNI'                 # UNI v1 only (the competitor used UNI)
PARALLEL_FOLDS = True           # five folds in parallel CUDA streams when the features fit on the GPU (as v20)

DRIVE = os.environ.get('R1_DRIVE_ROOT', '/content/drive/MyDrive')      # env overrides: local CPU smoke test only
CONTENT = os.environ.get('R1_CONTENT_ROOT', '/content')
PROTOCOL = 'karolinska_only_nested'
OUT_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R1/karolinska_only' + ('/dry_run' if DRY_RUN else '')
LABELS_PATH = (f'{DRIVE}/panda-data/prostate-cancer-grade-assessment/Kaggle-PANDA-1st-place-solution-master/input/'
               'train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv')
V20_DIR = f'{DRIVE}/CLAM_TR_Results/v20_fullscale'        # read only: published folds and tuned LR
ENCODERS = {'UNI': {'input_dim': 1024, 'features_dir': f'{DRIVE}/UNI_features', 'file_ext': '.pt'}}
TCGA_LABELS = {'tcga_cancer': f'{DRIVE}/TCGA_PRAD/labels.csv', 'tcga_benign': f'{DRIVE}/TCGA_PRAD/labels_benign.csv'}
TCGA_FEATURE_DIRS = {   # (feature_source, cohort, folders searched in order)
    'UNI': [('uni_v1_20x', 'tcga_cancer', [f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x']),          # 426 DX
            ('uni_v1_20x', 'tcga_benign', [f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign'])],  # 118 TS
}
PANDA_SOURCE = 'panda_uni_v1'   # feature_source of the Karolinska-test and Radboud rows (UNI_features)
TCGA_N = {'tcga_cancer': 426, 'tcga_benign': 118}
TCGA_DRY_N = {'tcga_cancer': 10, 'tcga_benign': 25}
BENIGN_ORDER_CSV = f'{DRIVE}/CLAM_TR_Results/TCGA_PRAD/predictions_20x_benign.csv'   # matched-20 ordering (published audit)
EXTERNAL_AMP = True
COMPETITOR = {'karolinska_train_wsis': 5448, 'radboud_test_wsis': 4506, 'tcga_cancer': 449, 'tcga_benign': 20}  # 01 Sec 1.2

CONFIG = {   # v20 cell 6 (V7 exact except input_dim)
    'input_dim': None, 'encoder_name': None, 'file_ext': None, 'hidden_dim': 512, 'n_classes': 6, 'num_heads': 8,
    'K': 128, 'ffn_expansion': 4, 'num_groups': 8, 'epochs': 50, 'patience': 10, 'early_stop_threshold': 0.001,
    'max_grad_norm': 1.0, 'n_folds': 5, 'seed': None, 'use_class_weights': True,
}
if DRY_RUN:
    CONFIG.update({'epochs': 2, 'patience': 2})
HP_SETS = {   # v20 cell 6 best-HP set; lr replaced by the tuned value from best_lr.json (2e-4)
    'best': {'attention_temperature': 0.7, 'dropout': 0.15, 'optimizer': 'adamw', 'lr': None, 'weight_decay': 1e-5,
             'loss': 'focal', 'label_smoothing': 0.1, 'focal_gamma': 1.0,
             'gamma_values': [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]},
}
EXPERIMENTS = [('ABMIL_bestHP', 'best'), ('RetNet_bestHP', 'best'), ('SpatialMultRetNet_bestHP', 'best')]  # v20 (cell 25 test)
CLAM_EXPERIMENTS = [('CLAM_SB', 'best'), ('CLAM_MB', 'best')]
ALL_EXPERIMENTS = EXPERIMENTS + CLAM_EXPERIMENTS
EXPECTED_PARAMS = __EXPECTED__   # spec Section 6 + tools/clam_param_counts.json
FEATURES_DIR = None


def set_encoder(enc):
    # Encoder switch (v20 cell 6 logic): CONFIG dims, feature folder (complete local copy if present), tuned LR.
    global FEATURES_DIR
    e = ENCODERS[enc]
    CONFIG.update({'input_dim': e['input_dim'], 'encoder_name': enc, 'file_ext': e['file_ext']})
    local = f'{CONTENT}/local_features/{enc}'
    n_local = len([f for f in os.listdir(local) if f.endswith(e['file_ext'])]) if os.path.isdir(local) else 0
    FEATURES_DIR = local if n_local >= 9128 else e['features_dir']
    with open(f'{V20_DIR}/{enc}/best_lr.json') as f:
        lr = json.load(f)['best_lr']
    assert abs(lr - 2e-4) < 1e-12, f'unexpected tuned LR {lr} for {enc} (protocol spec invariant 3: 2e-4)'
    HP_SETS['best']['lr'] = lr
    print(f"Encoder {enc}: {e['input_dim']}-d {e['file_ext']} features from {FEATURES_DIR}; LR {lr}")


def results_dir_for(seed, enc):
    return f'{OUT_ROOT}/seed{seed}_nested/{enc}'


set_encoder(ENCODER)
print('Outputs under', OUT_ROOT, '| DRY_RUN =', DRY_RUN)
""".replace("__EXPECTED__", json.dumps(EXPECTED))

DATA_CELL = r"""
# ── Cohort: Karolinska part (training, 5 outer folds) and Radboud part (external test); gates ──
DF_ALL = pd.read_csv(LABELS_PATH)
if DF_ALL['kfold'].min() == 1:                 # the Kaggle CSV stores folds 1-5 (v20 phase 0 converts to 0-4)
    DF_ALL['kfold'] = DF_ALL['kfold'] - 1
DF_ALL = DF_ALL[['image_id', 'isup_grade', 'data_provider', 'kfold']].reset_index(drop=True)
assert sorted(DF_ALL['kfold'].unique().tolist()) == [0, 1, 2, 3, 4]
if not DRY_RUN:
    assert len(DF_ALL) == 9128, len(DF_ALL)
KAR = DF_ALL[DF_ALL['data_provider'] == 'karolinska'].reset_index(drop=True)
RAD = DF_ALL[DF_ALL['data_provider'] == 'radboud'].reset_index(drop=True)
assert not set(KAR['image_id']) & set(RAD['image_id'])
print(f"Karolinska part of our denoised {len(DF_ALL):,}-slide cohort: {len(KAR):,} slides "
      f"(competitor: all {COMPETITOR['karolinska_train_wsis']:,} PANDA Karolinska WSIs) -> protocol replication, "
      f"not an exact reproduction")
print(f"Radboud slides of the cohort (external test, never trained on): {len(RAD):,} "
      f"(competitor Radboud test: {COMPETITOR['radboud_test_wsis']:,})")
print('Karolinska outer-fold sizes:', KAR['kfold'].value_counts().sort_index().tolist())
print(pd.crosstab(KAR['kfold'], KAR['isup_grade']).to_string())

# Gate: Karolinska outer fold k = published v20 fold k restricted to Karolinska
kar_ids = set(KAR['image_id'])
for k in range(5):
    pub = read_json(f'{V20_DIR}/{ENCODER}/predictions/ABMIL_bestHP_fold{k}_predictions.json')
    assert pub is not None, f'published fold {k} prediction file not found'
    assert set(DF_ALL.loc[DF_ALL['kfold'] == k, 'image_id']) == set(pub['slide_ids']), f'GATE FAILED: fold {k}'
    assert set(KAR.loc[KAR['kfold'] == k, 'image_id']) == set(pub['slide_ids']) & kar_ids, f'GATE FAILED: Karolinska fold {k}'
print('GATE PASSED fold identity: Karolinska outer folds = published v20 folds restricted to Karolinska')


def dry_subset(df, per_cell, seed=0):
    # DRY_RUN subset: up to per_cell slides per (fold, ISUP, provider), so every fold keeps every class.
    return (df.sample(frac=1.0, random_state=seed).groupby(['kfold', 'isup_grade', 'data_provider']).head(per_cell)
            .sort_values('image_id').reset_index(drop=True))


KAR_RUN = dry_subset(KAR, per_cell=6) if DRY_RUN else KAR
RAD_RUN = RAD.sample(frac=1.0, random_state=0).groupby('isup_grade').head(5).reset_index(drop=True) if DRY_RUN else RAD
print(f'This session: {len(KAR_RUN)} Karolinska training slides, {len(RAD_RUN)} Radboud test slides'
      + (' (DRY_RUN subsets)' if DRY_RUN else ''))
"""

TRAIN_CELL = r"""
# ── Training: five models, Karolinska-only, nested protocol (Radboud features are loaded for evaluation only) ──
set_encoder(ENCODER)
ALL_RUN_IDS = KAR_RUN['image_id'].tolist() + RAD_RUN['image_id'].tolist()
present = set(os.listdir(FEATURES_DIR))
missing = [s for s in ALL_RUN_IDS if s + CONFIG['file_ext'] not in present]
assert not missing, f'{len(missing)} feature files missing, e.g. {missing[:3]}'
PANDADataset.clear_cache()
t0 = time.time()
PANDADataset.preload_all(ALL_RUN_IDS, FEATURES_DIR, CONFIG['file_ext'], max_workers=8)
assert len(PANDADataset._cache) == len(ALL_RUN_IDS), 'some feature files failed to load (see the WARN lines above)'
preload_sec = time.time() - t0
on_gpu = bool(PANDADataset.move_to_gpu(device)) if device.type == 'cuda' else False
if on_gpu:
    r1_check_coords_fp32(device, EXPERIMENTS, create_model)   # 31 Oct 2026: float32 coordinates, finite logits
parallel = bool(PARALLEL_FOLDS and on_gpu)
print(f'Features on GPU = {on_gpu}; folds in parallel = {parallel}')
for seed in SEEDS:
    set_global_seed(seed)
    CONFIG['seed'] = seed
    rdir = results_dir_for(seed, ENCODER)
    log_run_info(rdir, 'start', seed=seed, encoder=ENCODER, protocol=PROTOCOL, dry_run=DRY_RUN,
                 n_train_cohort=len(KAR_RUN), n_radboud=len(RAD_RUN), features_on_gpu=on_gpu, parallel_folds=parallel,
                 preload_sec=round(preload_sec, 1), clam_settings=CLAM_SETTINGS, hp=HP_SETS['best'],
                 config=dict(CONFIG), experiments=ALL_EXPERIMENTS)
    for exp, hp_name in ALL_EXPERIMENTS:
        run_nested_experiment(exp, hp_name, KAR_RUN, device, seed, rdir, EXPECTED_PARAMS[exp], parallel=parallel)
    log_run_info(rdir, 'end', seed=seed, encoder=ENCODER)
print('\nTraining cell finished (the feature cache stays loaded for the Radboud evaluation).')
"""

EXTERNAL_RUN_CELL = r"""
# ── Every fold model separately on Radboud (from the feature cache) and TCGA-PRAD (from files) ──
BENIGN_ORDER = load_benign_order(BENIGN_ORDER_CSV)
assert DRY_RUN or len(BENIGN_ORDER) == TCGA_N['tcga_benign'], len(BENIGN_ORDER)


def tcga_slides(enc):
    # TCGA slides with feature files, one block per (feature_source, cohort); incomplete blocks are not evaluated
    # -> DataFrame slide_id, label, path, cohort, feature_source (None if nothing).
    labels = {c: pd.read_csv(p)[['slide_id', 'isup_grade']].rename(columns={'isup_grade': 'label'})
              for c, p in TCGA_LABELS.items()}
    parts = []
    for source, cohort, dirs in TCGA_FEATURE_DIRS[enc]:
        lab = labels[cohort].copy()
        lab['path'] = lab['slide_id'].map(index_feature_files(dirs))
        n_found = int(lab['path'].notna().sum())
        print(f'  {enc} {source} ({cohort}): {n_found}/{len(lab)} labelled slides have feature files')
        lab = lab[lab['path'].notna()].assign(cohort=cohort, feature_source=source)
        if DRY_RUN:
            lab = lab.head(TCGA_DRY_N[cohort])
        elif n_found != TCGA_N[cohort]:
            print(f'  -> {source} ({cohort}): {n_found} of {TCGA_N[cohort]} slides available: not evaluated')
            continue
        if len(lab):
            parts.append(lab)
    return pd.concat(parts, ignore_index=True) if parts else None


def internal_rows(rdir, experiments, seed):
    # The held-out Karolinska fold of every fold model (probabilities from the nested prediction files).
    rows = []
    for exp, _ in experiments:
        for k in range(CONFIG['n_folds']):
            rec = read_json(pred_path(rdir, exp, k))
            for sid, lab, p in zip(rec['slide_ids'], rec['labels'], rec['probs']):
                rows.append({'seed': seed, 'exp': exp, 'encoder': ENCODER, 'fold': k, 'cohort': 'karolinska_test',
                             'feature_source': PANDA_SOURCE, 'slide_id': sid, 'label': int(lab),
                             **{P_COLS[j]: float(p[j]) for j in range(6)}})
    return pd.DataFrame(rows, columns=OUT_COLS)


set_encoder(ENCODER)
EXT_DIR = f'{OUT_ROOT}/external'
os.makedirs(EXT_DIR, exist_ok=True)
for seed in SEEDS:
    rdir = results_dir_for(seed, ENCODER)
    internal_rows(rdir, ALL_EXPERIMENTS, seed).to_csv(
        assert_output_path(f'{EXT_DIR}/per_fold_probs_karolinska_test_seed{seed}.csv'), index=False)
    specs = load_selected_models(rdir, ALL_EXPERIMENTS, seed, device, EXPECTED_PARAMS)
    print(f'seed {seed}: {len(specs)} fold models loaded strictly')
    rad = (RAD_RUN.rename(columns={'image_id': 'slide_id', 'isup_grade': 'label'})[['slide_id', 'label']]
           .assign(cohort='radboud', feature_source=PANDA_SOURCE))
    run_external_inference(specs, rad, f'{EXT_DIR}/per_fold_probs_radboud_seed{seed}.csv', device,
                           get_bag=lambda r: bag_from_cache(r.slide_id), amp=EXTERNAL_AMP, flush_every=1000, desc='Radboud')
    slides = tcga_slides(ENCODER)
    if slides is None:
        print('No TCGA-PRAD features found -- TCGA skipped')
    else:
        run_external_inference(specs, slides, f'{EXT_DIR}/per_fold_probs_tcga_seed{seed}.csv', device,
                               get_bag=lambda r: load_bag(r.path), amp=EXTERNAL_AMP, flush_every=25, desc='TCGA-PRAD')
    del specs
    if device.type == 'cuda':
        torch.cuda.empty_cache()
MERGED = merge_per_fold_csvs(sorted(glob.glob(f'{EXT_DIR}/per_fold_probs_*.csv')), f'{EXT_DIR}/per_fold_probs.csv')
print('Merged per-fold probabilities:', None if MERGED is None else MERGED.shape)
"""

SUMMARY_CELL = r"""
# ── Summary: competitor-style mean +/- SD over the five fold models, and the five-fold ensemble ──
entries = [(ENCODER, s, exp, results_dir_for(s, ENCODER)) for s in SEEDS for exp, _ in ALL_EXPERIMENTS]
PANDA_SUMMARY = panda_summary(entries)
PANDA_SUMMARY.to_csv(assert_output_path(f'{OUT_ROOT}/summary_karolinska_nested.csv'), index=False)
print('Karolinska held-out folds (in-distribution; nested selection; QWK mean +/- SD over folds, ddof 1):')
cols = [c for c in ['exp', 'seed', 'complete', 'qwk_mean', 'qwk_sd_ddof1', 'qwk_pooled_oof', 'legacy_max_mean',
                    'e17_optimism', 'selected_epoch_mean', 'params'] if c in PANDA_SUMMARY.columns]
print(PANDA_SUMMARY[cols].round(4).to_string(index=False))

merged = pd.read_csv(f'{OUT_ROOT}/external/per_fold_probs.csv')
per_model, tab = external_summary(merged, BENIGN_ORDER)
if not DRY_RUN:
    fm = per_model[per_model['model'].str.startswith('fold')]
    assert fm['radboud_n'].eq(len(RAD)).all(), 'Radboud cohort incomplete'
    if 'tcga_cancer_n' in fm:
        assert fm['tcga_cancer_n'].eq(TCGA_N['tcga_cancer']).all() and fm['tcga_benign_n'].eq(TCGA_N['tcga_benign']).all()
per_model.to_csv(assert_output_path(f'{OUT_ROOT}/external/summary_by_model.csv'), index=False)
tab.to_csv(assert_output_path(f'{OUT_ROOT}/external/summary_fold_models_and_ensemble.csv'), index=False)
print('\nEvery fold model separately (mean +/- SD over the five fold models, ddof 1 = competitor style) and the '
      'five-fold ensemble; argmax = R1, eisup = E[ISUP] at T = 1 = R2:')
show_external(tab, metrics=('karolinska_test_qwk', 'radboud_qwk', 'tcga_cancer_qwk', 'tcga_matched20_qwk',
                            'tcga_full_qwk', 'tcga_benign_isup0'))
print(f"\nCohort differences to keep in every comparison: training {len(KAR):,} denoised Karolinska slides vs "
      f"{COMPETITOR['karolinska_train_wsis']:,}; Radboud {len(RAD):,} vs {COMPETITOR['radboud_test_wsis']:,}; TCGA "
      f"{TCGA_N['tcga_cancer']} cancer + 20 of 118 frozen benign TS vs {COMPETITOR['tcga_cancer']} + "
      f"{COMPETITOR['tcga_benign']}; competitor decoding rule not stated (we report argmax and E[ISUP]).")
print(f'\nDone. Files are in {OUT_ROOT}.')
"""

cells = [
    md(INTRO),
    code(SETUP),
    code(CONFIG_CELL),
    md("## Dataset (verbatim v20 cell 19: RAM preload + optional fp16 GPU packing with automatic CPU fallback)"),
    code(V20[19]),
    md(MD_COORDS_FP32),
    code(COORDS_FP32_CELL),
    md("## v20 model code (verbatim cells 21, 23 and 25; cell 25 ends with a factory self-test over `EXPERIMENTS`)"),
    code(V20[21]),
    code(V20[23]),
    code(V20[25]),
    md("## CLAM-SB / CLAM-MB (official code with minimal [R1] changes; `tools/clam_models.CLAM_MODELS_CELL`)"),
    code(cm.CLAM_MODELS_CELL + "\nprint('CLAM models defined:', CLAM_SETTINGS)"),
    md("## Losses, metrics and early stopping (verbatim v20 cells 27, 29 and the EarlyStopping class of cell 31)"),
    code(V20[27]),
    code(V20[29]),
    code(V20["early_stopping"] + "\nprint('EarlyStopping defined (v20 cell 31).')"),
    md("## Nested protocol (verbatim `tools/nested_training.NESTED_CELL`, the R1_02n reference implementation)"),
    code(NESTED_CELL),
    md("## CLAM extension of the nested protocol (derived from NESTED_CELL by asserted exact-once substitutions)"),
    code(cm.build_clam_nested_cell(NESTED_CELL)),
    md("## Shared runner and gates (`tools/clam_models.RUNNER_CELL`)"),
    code(cm.RUNNER_CELL),
    md("## External-evaluation helpers (`tools/clam_models.EXTERNAL_CELL`)"),
    code(cm.EXTERNAL_CELL),
    md("## Data and gates"),
    code(DATA_CELL),
    md("## Training (Karolinska only; resume-safe; gates after every experiment)"),
    code(TRAIN_CELL),
    md("## Every fold model on Radboud and TCGA-PRAD"),
    code(EXTERNAL_RUN_CELL),
    md("## Summary"),
    code(SUMMARY_CELL),
]
cm.write_notebook(cells, OUT, gpu_type="L4")
print("wrote", OUT, len(cells), "cells")
