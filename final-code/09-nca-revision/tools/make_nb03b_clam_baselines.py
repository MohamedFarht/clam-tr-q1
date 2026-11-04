"""Build R1_03b_clam_baselines_nested.ipynb (NCA revision R1; Reviewer #2 comment 5, compliance-matrix row R2-5c).

CLAM-SB and CLAM-MB (official CLAM code, tools/clam_models.py) trained under OUR protocol: same features, same 9,128-slide
Kaggle cohort and outer folds, same nested model selection as the R1_02n re-runs (tools/nested_training.NESTED_CELL),
same optimisation recipe; then TCGA-PRAD inference with every selected fold model.

    python -P tools/make_nb03b_clam_baselines.py [PROJECT_ROOT]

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
OUT = TOOLS.parent / "R1_03b_clam_baselines_nested.ipynb"
V20 = cm.load_v20_cells(ROOT)
COUNTS = json.loads((TOOLS / "clam_param_counts.json").read_text(encoding="utf-8"))["by_encoder"]
md, code = cm.md_cell, cm.code_cell

INTRO = r"""
# NCA revision R1-03b: CLAM-SB and CLAM-MB reproduced under our protocol

**Answers:** Reviewer 2 comment 5 / compliance-matrix row **R2-5c** ("reproduce ABMIL, CLAM-SB, and CLAM-MB using the same feature extraction, data composition, and evaluation protocol"). ABMIL is already part of our factorial (R1_01, R1_02n); this notebook adds CLAM-SB and CLAM-MB.

**What it does**
1. **Models:** the official CLAM-SB / CLAM-MB code (`CLAM-master/clam-framework/models/model_clam.py`) with minimal, marked changes (`tools/clam_models.py`, CPU-tested by `tools/test_clam_models.py`, which also proves numerical identity with the official classes). Official defaults: gated attention, `small` size (fc to 512, attention 256), dropout 0.25, `k_sample` 8, cross-entropy instance loss, `subtyping=True` (the official multi-class setting), `bag_weight` 0.7.
2. **Same pipeline as every other aggregator:** UNI v1 features (`UNI_features/*.pt`) and UNI2-h features (`UNI_PANDA_Features/*.h5`, the v20 UNI2-h loader); the 9,128-slide Kaggle cohort and its five outer folds (`kfold`); the nested protocol of `09_execution_protocol_spec.md` (inner 10 % validation stratified on ISUP x provider, selection and early stopping on inner-validation QWK, class weights from the outer-training partition); AdamW, LR 2e-4 (published `best_lr.json`), weight decay 1e-5, cosine T_max 50, focal gamma 1 + label smoothing 0.1 + class weights for the bag loss, clip 1.0, AMP, batch 1, at most 50 epochs, patience 10.
3. **Seeds:** UNI v1 42 / 43 / 44, UNI2-h 42 (`SEEDS_UNI`, `SEEDS_UNI2H`).
4. **TCGA-PRAD:** UNI v1 on the 426 Diagnostic Slides + 118 benign Tissue Slides (`CLAM_TR_Features/TCGA_PRAD/uni_20x`, `uni_20x_benign`; `feature_source = uni_v1_20x`). UNI2-h on the R1_05 features (local folder first, Drive cache `CLAM_TR_Results/revision_R1/uni2h_features/...` second): primary arm `reproduced_clam` (426 DX, `/content/uni2h_dx_reproduced`) with `ts_reproduced` (118 benign TS, `/content/uni2h_ts`), and sensitivity arm `trident_archive` (426 DX, provider TRIDENT archive, `/content/uni2h_tcga`); the DX cohort is evaluated on both arms when both exist (pipeline-sensitivity delta for CLAM-SB/MB); missing or incomplete blocks are skipped with a message. Output: `tcga/per_fold_probs.csv` (`seed,exp,encoder,fold,cohort,feature_source,slide_id,label,prob_0..prob_5`).
5. **Gates** (a failed gate stops the run): fold identity against the published v20 prediction files; every record field of spec Section 4; probability rows sum to 1; argmax and QWK recompute from the saved file; legacy max-over-epochs >= selected; strict checkpoint reload that reproduces the saved probabilities; fp32 state dict; parameter counts (UNI v1: CLAM-SB __SB1__, CLAM-MB __MB1__; UNI2-h: __SB2__ / __MB2__).

**Writes only to** `CLAM_TR_Results/revision_R1/clam_baselines/` (`seed{S}_nested/{encoder}/predictions|checkpoints`, progress and `run_info.json` files; checkpoints are fp32 state dicts only, a few MB each). Nothing published is touched. **Resume-safe:** run all cells again after a disconnect; finished folds are skipped (a fold that was interrupted restarts from epoch 1).

**How to run:** Runtime -> Change runtime type -> GPU (L4 or A100, **High-RAM**; a T4 is enough for UNI v1). First set `DRY_RUN = True` and Run all once (about 240 slides, 2 epochs, first seed of each encoder, outputs in `clam_baselines/dry_run/`; a few minutes), then set `DRY_RUN = False` and Run all. Both encoders run one after the other in this one notebook (keep `ENCODERS_TO_RUN` as it is; no copies of the notebook); after a disconnect open the same notebook and Run all again, finished folds are skipped. Estimated GPU time (from the R1_00 timing probe of 30 Oct 2026 on an L4, taking CLAM-SB/MB at twice the ABMIL cost of 43 s per epoch for UNI v1 and 37 s for UNI2-h, nested selection +15 %): about 9-14 h for the three UNI v1 seeds with parallel folds and about 4-6 h for UNI2-h seed 42 (of which about 100 min is loading its 31 GB of features from Drive), about 13-20 h in total.
""".replace("__SB1__", f"{COUNTS['UNI']['CLAM_SB']:,}").replace("__MB1__", f"{COUNTS['UNI']['CLAM_MB']:,}") \
   .replace("__SB2__", f"{COUNTS['UNI2-h']['CLAM_SB']:,}").replace("__MB2__", f"{COUNTS['UNI2-h']['CLAM_MB']:,}")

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
DRY_RUN = False                 # True first: ~240-slide subset, 2 epochs, first seed per encoder, outputs in .../dry_run/
SEEDS_UNI = [42, 43, 44]        # UNI v1: three independent training realisations (protocol spec Section 5)
SEEDS_UNI2H = [42]              # UNI2-h: one realisation (R2-5c asks for >= 1 seed; UNI2-h epochs cost ~2x)
ENCODERS_TO_RUN = ['UNI', 'UNI2-h']   # both encoders, one after the other, in this one notebook (default; keep it)
PARALLEL_FOLDS = True           # five folds in parallel CUDA streams when the features fit on the GPU (as v20, UNI v1)
RUN_TCGA = True                 # TCGA-PRAD inference after training

DRIVE = os.environ.get('R1_DRIVE_ROOT', '/content/drive/MyDrive')      # env overrides: local CPU smoke test only
CONTENT = os.environ.get('R1_CONTENT_ROOT', '/content')
PROTOCOL = 'nested_full9128'
OUT_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R1/clam_baselines' + ('/dry_run' if DRY_RUN else '')
LABELS_PATH = (f'{DRIVE}/panda-data/prostate-cancer-grade-assessment/Kaggle-PANDA-1st-place-solution-master/input/'
               'train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv')
V20_DIR = f'{DRIVE}/CLAM_TR_Results/v20_fullscale'        # read only: published folds and tuned LR
ENCODERS = {
    'UNI':    {'input_dim': 1024, 'features_dir': f'{DRIVE}/UNI_features', 'file_ext': '.pt'},
    'UNI2-h': {'input_dim': 1536, 'features_dir': f'{DRIVE}/UNI_PANDA_Features', 'file_ext': '.h5'},
}
SEEDS_BY_ENCODER = {'UNI': SEEDS_UNI, 'UNI2-h': SEEDS_UNI2H}
TCGA_LABELS = {'tcga_cancer': f'{DRIVE}/TCGA_PRAD/labels.csv', 'tcga_benign': f'{DRIVE}/TCGA_PRAD/labels_benign.csv'}
R1_DIR = f'{DRIVE}/CLAM_TR_Results/revision_R1'
TCGA_FEATURE_DIRS = {   # (feature_source, cohort, folders searched in order: local first, Drive cache second)
    'UNI': [('uni_v1_20x', 'tcga_cancer', [f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x']),          # 426 DX
            ('uni_v1_20x', 'tcga_benign', [f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign'])],  # 118 TS
    'UNI2-h': [   # written by R1_05 (never under CLAM_TR_Features); the DX cohort is evaluated on every complete arm
        ('reproduced_clam', 'tcga_cancer', [f'{CONTENT}/uni2h_dx_reproduced', f'{R1_DIR}/uni2h_features/reproduced_clam']),
        ('trident_archive', 'tcga_cancer', [f'{CONTENT}/uni2h_tcga', f'{R1_DIR}/uni2h_features/trident_archive']),
        ('ts_reproduced', 'tcga_benign', [f'{CONTENT}/uni2h_ts', f'{R1_DIR}/uni2h_features/ts_reproduced']),
    ],
}
TCGA_N = {'tcga_cancer': 426, 'tcga_benign': 118}
TCGA_DRY_N = {'tcga_cancer': 10, 'tcga_benign': 25}
BENIGN_ORDER_CSV = f'{DRIVE}/CLAM_TR_Results/TCGA_PRAD/predictions_20x_benign.csv'   # matched-20 ordering (published audit)
EXTERNAL_AMP = True             # external inference under the same autocast as the training-time evaluation

CONFIG = {   # v20 cell 6 (V7 exact except input_dim); input_dim / encoder_name / file_ext are set by set_encoder()
    'input_dim': None, 'encoder_name': None, 'file_ext': None, 'hidden_dim': 512, 'n_classes': 6, 'num_heads': 8,
    'K': 128, 'ffn_expansion': 4, 'num_groups': 8, 'epochs': 50, 'patience': 10, 'early_stop_threshold': 0.001,
    'max_grad_norm': 1.0, 'n_folds': 5, 'seed': None, 'use_class_weights': True,
}
if DRY_RUN:
    CONFIG.update({'epochs': 2, 'patience': 2})
HP_SETS = {   # v20 cell 6 best-HP set; lr is replaced by the tuned value from best_lr.json in set_encoder() (2e-4)
    'best': {'attention_temperature': 0.7, 'dropout': 0.15, 'optimizer': 'adamw', 'lr': None, 'weight_decay': 1e-5,
             'loss': 'focal', 'label_smoothing': 0.1, 'focal_gamma': 1.0,
             'gamma_values': [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]},
}
EXPERIMENTS = [('CLAM_SB', 'best'), ('CLAM_MB', 'best')]
EXPECTED_PARAMS = __EXPECTED__   # tools/clam_param_counts.json (tools/test_clam_models.py)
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


set_encoder(ENCODERS_TO_RUN[0])
print('Outputs under', OUT_ROOT, '| DRY_RUN =', DRY_RUN, '| seeds', {e: SEEDS_BY_ENCODER[e] for e in ENCODERS_TO_RUN})
""".replace("__EXPECTED__", json.dumps(COUNTS))

DATA_CELL = r"""
# ── Cohort, outer folds and the fold-identity gate ──
DF_ALL = pd.read_csv(LABELS_PATH)
if DF_ALL['kfold'].min() == 1:                 # the Kaggle CSV stores folds 1-5 (v20 phase 0 converts to 0-4)
    DF_ALL['kfold'] = DF_ALL['kfold'] - 1
DF_ALL = DF_ALL[['image_id', 'isup_grade', 'data_provider', 'kfold']].reset_index(drop=True)
assert sorted(DF_ALL['kfold'].unique().tolist()) == [0, 1, 2, 3, 4]
if not DRY_RUN:
    assert len(DF_ALL) == 9128, len(DF_ALL)
print(f'Cohort: {len(DF_ALL)} slides; outer fold sizes {DF_ALL.kfold.value_counts().sort_index().tolist()}; '
      f'providers {DF_ALL.data_provider.value_counts().to_dict()}')


def gate_fold_identity(df, enc):
    # Gate: the five outer folds are the published v20 folds (identical slide sets per fold).
    for k in range(5):
        pub = read_json(f'{V20_DIR}/{enc}/predictions/ABMIL_bestHP_fold{k}_predictions.json')
        assert pub is not None, f'published {enc} fold {k} prediction file not found'
        assert set(df.loc[df['kfold'] == k, 'image_id']) == set(pub['slide_ids']), \
            f'GATE FAILED: {enc} fold {k} differs from the published fold'
    print(f'GATE PASSED fold identity ({enc}): the five outer folds equal the published v20 folds')


for _enc in ENCODERS_TO_RUN:
    gate_fold_identity(DF_ALL, _enc)


def dry_subset(df, per_cell=4, seed=0):
    # DRY_RUN subset: up to per_cell slides per (fold, ISUP, provider), so every fold keeps every class.
    return (df.sample(frac=1.0, random_state=seed).groupby(['kfold', 'isup_grade', 'data_provider']).head(per_cell)
            .sort_values('image_id').reset_index(drop=True))


DF_RUN = dry_subset(DF_ALL) if DRY_RUN else DF_ALL
print(f'Training cohort for this session: {len(DF_RUN)} slides' + (' (DRY_RUN subset)' if DRY_RUN else ''))
"""

TRAIN_CELL = r"""
# ── Training: CLAM-SB and CLAM-MB under the nested protocol, every encoder and seed of this session ──
for enc in ENCODERS_TO_RUN:
    seeds = SEEDS_BY_ENCODER[enc][:1] if DRY_RUN else SEEDS_BY_ENCODER[enc]
    set_encoder(enc)
    present = set(os.listdir(FEATURES_DIR))
    missing = [s for s in DF_RUN['image_id'] if s + CONFIG['file_ext'] not in present]
    assert not missing, f'{len(missing)} {enc} feature files missing, e.g. {missing[:3]}'
    PANDADataset.clear_cache()
    t0 = time.time()
    PANDADataset.preload_all(DF_RUN['image_id'].tolist(), FEATURES_DIR, CONFIG['file_ext'], max_workers=8)
    assert len(PANDADataset._cache) == len(DF_RUN), 'some feature files failed to load (see the WARN lines above)'
    preload_sec = time.time() - t0
    on_gpu = bool(PANDADataset.move_to_gpu(device)) if device.type == 'cuda' else False
    if on_gpu:
        r1_check_coords_fp32(device, [], None)   # CLAM-SB/MB read no coordinates; checks the float32 packing only
    parallel = bool(PARALLEL_FOLDS and on_gpu)
    print(f'{enc}: features on GPU = {on_gpu}; folds in parallel = {parallel}')
    for seed in seeds:
        set_global_seed(seed)
        CONFIG['seed'] = seed
        rdir = results_dir_for(seed, enc)
        log_run_info(rdir, 'start', seed=seed, encoder=enc, protocol=PROTOCOL, dry_run=DRY_RUN, n_slides=len(DF_RUN),
                     features_on_gpu=on_gpu, parallel_folds=parallel, preload_sec=round(preload_sec, 1),
                     clam_settings=CLAM_SETTINGS, hp=HP_SETS['best'], config=dict(CONFIG), experiments=EXPERIMENTS)
        for exp, hp_name in EXPERIMENTS:
            run_nested_experiment(exp, hp_name, DF_RUN, device, seed, rdir, EXPECTED_PARAMS[enc][exp], parallel=parallel)
        log_run_info(rdir, 'end', seed=seed, encoder=enc)
    PANDADataset.clear_cache()
print('\nTraining cell finished.')
"""

TCGA_CELL = r"""
# ── TCGA-PRAD inference with every selected fold model (one pass over the slides per encoder; resume-safe) ──
BENIGN_ORDER = load_benign_order(BENIGN_ORDER_CSV)
assert DRY_RUN or len(BENIGN_ORDER) == TCGA_N['tcga_benign'], len(BENIGN_ORDER)


def tcga_slides(enc):
    # TCGA slides with feature files for this encoder, one block per (feature_source, cohort); a block is evaluated only
    # if complete (426 DX / 118 TS) -> DataFrame slide_id, label, path, cohort, feature_source (None if nothing).
    labels = {c: pd.read_csv(p)[['slide_id', 'isup_grade']].rename(columns={'isup_grade': 'label'})
              for c, p in TCGA_LABELS.items()}
    parts = []
    for source, cohort, dirs in TCGA_FEATURE_DIRS[enc]:
        lab = labels[cohort].copy()
        lab['path'] = lab['slide_id'].map(index_feature_files(dirs))
        n_found = int(lab['path'].notna().sum())
        where = {d: int(sum(str(p).startswith(d) for p in lab['path'].dropna())) for d in dirs}
        print(f'  {enc} {source} ({cohort}): {n_found}/{len(lab)} labelled slides found {where}')
        lab = lab[lab['path'].notna()].assign(cohort=cohort, feature_source=source)
        if DRY_RUN:
            lab = lab.head(TCGA_DRY_N[cohort])
        elif n_found != TCGA_N[cohort]:
            print(f'  -> {source} ({cohort}): {n_found} of {TCGA_N[cohort]} slides available: not evaluated')
            continue
        if len(lab):
            parts.append(lab)
    return pd.concat(parts, ignore_index=True) if parts else None


if RUN_TCGA:
    for enc in ENCODERS_TO_RUN:
        set_encoder(enc)
        slides = tcga_slides(enc)
        if slides is None:
            print(f'{enc}: no TCGA features available -- skipped' +
                  (' (UNI2-h TCGA features are written by R1_05)' if enc == 'UNI2-h' else ''))
            continue
        seeds = SEEDS_BY_ENCODER[enc][:1] if DRY_RUN else SEEDS_BY_ENCODER[enc]
        ready = [s for s in seeds if all(os.path.exists(ckpt_path(results_dir_for(s, enc), e, s, k))
                                         for e, _ in EXPERIMENTS for k in range(CONFIG['n_folds']))]
        if not ready:
            print(f'{enc}: no seed has all selected checkpoints yet -- run the training cell first')
            continue
        if len(ready) < len(seeds):
            print(f'{enc}: only seeds {ready} are complete; re-run this cell when the others finish '
                  f'(it then recomputes the slides with the full model set)')
        specs = []
        for s in ready:
            specs += load_selected_models(results_dir_for(s, enc), EXPERIMENTS, s, device, EXPECTED_PARAMS[enc])
        run_external_inference(specs, slides, f'{OUT_ROOT}/tcga/per_fold_probs_{enc}.csv', device,
                               get_bag=lambda r: load_bag(r.path), amp=EXTERNAL_AMP, flush_every=25, desc=f'TCGA {enc}')
        del specs
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    MERGED = merge_per_fold_csvs(sorted(glob.glob(f'{OUT_ROOT}/tcga/per_fold_probs_*.csv')),
                                 f'{OUT_ROOT}/tcga/per_fold_probs.csv')
    print('Merged per-fold probabilities:', None if MERGED is None else MERGED.shape)
"""

SUMMARY_CELL = r"""
# ── Summary: PANDA (nested selection) and TCGA (per-fold-model mean +/- SD and five-fold ensemble) ──
entries = [(enc, s, exp, results_dir_for(s, enc)) for enc in ENCODERS
           for s in (SEEDS_BY_ENCODER[enc][:1] if DRY_RUN else SEEDS_BY_ENCODER[enc])
           for exp, _ in EXPERIMENTS if os.path.isdir(results_dir_for(s, enc))]
PANDA_SUMMARY = panda_summary(entries)
PANDA_SUMMARY.to_csv(assert_output_path(f'{OUT_ROOT}/summary_panda_nested.csv'), index=False)
cols = [c for c in ['encoder', 'seed', 'exp', 'complete', 'qwk_mean', 'qwk_sd_ddof1', 'qwk_pooled_oof', 'legacy_max_mean',
                    'e17_optimism', 'selected_epoch_mean', 'params'] if c in PANDA_SUMMARY.columns]
print('PANDA, nested selection (QWK mean +/- SD over the five outer folds, ddof 1; pooled = out-of-fold QWK):')
print(PANDA_SUMMARY[cols].round(4).to_string(index=False))

merged_path = f'{OUT_ROOT}/tcga/per_fold_probs.csv'
if os.path.exists(merged_path):
    BENIGN_ORDER = load_benign_order(BENIGN_ORDER_CSV)
    merged = pd.read_csv(merged_path)
    per_model, tab = external_summary(merged, BENIGN_ORDER)
    if not DRY_RUN:
        for col, n in (('tcga_cancer_n', TCGA_N['tcga_cancer']), ('tcga_benign_n', TCGA_N['tcga_benign'])):
            if col in per_model.columns:
                assert per_model[col].dropna().eq(n).all(), f'incomplete TCGA cohort in the summary ({col})'
    per_model.to_csv(assert_output_path(f'{OUT_ROOT}/tcga/summary_by_model.csv'), index=False)
    tab.to_csv(assert_output_path(f'{OUT_ROOT}/tcga/summary_fold_models_and_ensemble.csv'), index=False)
    delta = pipeline_delta(per_model)       # UNI2-h: trident_archive - reproduced_clam on the same 426 DX slides
    if delta is not None:
        delta.to_csv(assert_output_path(f'{OUT_ROOT}/tcga/summary_uni2h_pipeline_delta.csv'), index=False)
        print('UNI2-h feature-pipeline sensitivity (cancer-only QWK, trident_archive - reproduced_clam):')
        print(delta.round(4).to_string(index=False))
    seed_avg = (tab.groupby(['encoder', 'arm', 'exp', 'rule', 'metric'])
                .agg(n_seeds=('seed', 'nunique'), fold_models_mean_over_seeds=('fold_models_mean', 'mean'),
                     sd_over_seeds=('fold_models_mean', 'std'), ensemble_mean_over_seeds=('ensemble', 'mean'))
                .reset_index())
    seed_avg.to_csv(assert_output_path(f'{OUT_ROOT}/tcga/summary_seed_average.csv'), index=False)
    print('\nTCGA-PRAD (argmax = R1, eisup = E[ISUP] at T = 1 = R2; compositions: cancer-only 426, matched-20 benign '
          '(seeds 1-20, published ordering), full 426 + 118):')
    show_external(tab)
    print('\nSeed average (UNI v1: 3 seeds):')
    print(seed_avg[seed_avg['metric'].isin(['tcga_cancer_qwk', 'tcga_matched20_qwk', 'tcga_full_qwk'])].round(4).to_string(index=False))
else:
    print('No TCGA per-fold probabilities yet.')
print('\nLiterature CLAM-SB / CLAM-MB numbers (Hao et al. 2026) use a different protocol (Karolinska-only training, 449 + 20 '
      'TCGA slides, SD over fold models): see R1_03 and the manuscript protocol table before any comparison.')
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
    md("## Training (resume-safe; gates after every experiment)"),
    code(TRAIN_CELL),
    md("## TCGA-PRAD inference"),
    code(TCGA_CELL),
    md("## Summary"),
    code(SUMMARY_CELL),
]
cm.write_notebook(cells, OUT, gpu_type="L4")
print("wrote", OUT, len(cells), "cells")
