"""Build the six nested-selection training notebooks for the NCA revision (R1_02n, decision D-1 as recommended).

    python -P make_nb02n_nested.py [PROJECT_ROOT]

Writes CLAM-master/final-code/09-nca-revision/R1_02n_seed{42,43,44}_{UNI,UNI2h}.ipynb from the ORIGINAL v20 notebooks
(model, loss, optimiser, scheduler, HP and dataset code unchanged) and implements
papers/NCA 2026/revision_R1/09_execution_protocol_spec.md v1.0, Sections 1-6:
  - cell 4  (imports/seed): HF token removed (features are pre-extracted, no login), SEED = 42/43/44,
            `nullcontext` imported (UNI2-h base lacks it), CUBLAS_WORKSPACE_CONFIG=:4096:8 (deterministic cuBLAS under
            the concurrent CUDA streams of the parallel folds; set before torch initialises cuBLAS);
  - cell 6  (config): R1 run settings incl. DRY_RUN; results -> CLAM_TR_Results/revision_R1/seed{S}_nested/{enc}/
            (dry run: revision_R1/dryrun/seed{S}_nested/{enc}/); seed-specific local folder; the v20 Drive->local
            epoch-checkpoint restore disabled; CONFIG tags; the six bestHP configurations and the tuned-LR copy
            block of make_nb02_seeds.py (read from that file with `ast`, not executed);
  - after cell 35: cell 11b = NESTED_CELL imported from nested_training.py (verbatim), cell 11c = R1 runner
            (gates, hardware auto-detection, parallel/sequential folds, fold-level resume, run_info.json);
  - the v20 driver (run_all_encoders) is replaced by the R1 driver; the UNI base's spatial-diagnostics cell
    (it trained ABMIL/SpatialMult on fold 0 for 15 epochs during "Run all") is removed;
  - outputs cleared; executionInfo/outputId cell metadata dropped; every notebook asserted token-free and every
    code cell compiled before it is written.
"""
import ast
import copy
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3]
OUT_DIR = ROOT / "CLAM-master/final-code/09-nca-revision"
sys.path.insert(0, str(HERE))
from nested_training import NESTED_CELL  # noqa: E402  (verbatim protocol code; importing has no side effects)
from coords_fp32 import COORDS_FP32_CELL, MD_COORDS_FP32  # noqa: E402  (31 Oct 2026: float32 coordinates in the GPU cache)

SEEDS = (42, 43, 44)
R1_PROTOCOL = "R1_nested_inner_val_v1"
TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")

# Expected run times quoted in the intro cell (R1_00 timing probe, L4, 30 Oct 2026; see the README).
EXPECTED = {
    'UNI': {"dry": 'about 10-20 min on an L4 (only the dry-run slides are loaded; 2 epochs, six configurations, every gate).',
            "run": 'about 10 h per seed on an L4 (R1_00 timing probe, 30 Oct 2026: 43 s per epoch for ABMIL and 117 s for RetNet on fold 0 with the features packed on the GPU; 8-12 h with the five folds in parallel, up to 15 h if they run one after another), plus about 17 min to load the 17 GB of features from Drive at each start.'},
    'UNI2-h': {"dry": 'about 15-30 min on an L4 (only the dry-run slides are loaded; 2 epochs, six configurations, every gate).',
            "run": 'about 10 h per seed on an L4 (R1_00 timing probe, 30 Oct 2026: 37 s per epoch for ABMIL and 98 s for RetNet on fold 0 with the features packed on the GPU, peak 15.3 GB; 8-13 h), of which about 100 min is loading the 31 GB of features from Drive at each start -- so avoid unnecessary restarts.'},
}

# Cell map of the two base notebooks (verified by content below; the indices are those of the v20 originals).
BASES = {
    "UNI": dict(path="CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb",
                imports=4, config=6, cv_runner=35, drop=(54, 55), driver=(56, 57), gpu="L4", par_gb="12.0",
                par_note="12 GB: the March v20 UNI v1 runs packed the ~8.8 GB fp16 tensor on a 15 GB T4 and trained the "
                         "5 folds in parallel",
                runtime="**T4 or L4, High-RAM** (both have at least 12 GB free, so the UNI fp16 feature tensor, about "
                        "8.8 GB according to the v20 notes, is packed on the GPU and the five folds train in parallel, "
                        "as in the March v20 UNI runs on a 15 GB T4)"),
    "UNI2-h": dict(path="CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI2h_Colab.ipynb",
                   imports=4, config=6, cv_runner=35, drop=(), driver=(54, 55), gpu="A100", par_gb="20.0",
                   par_note="20 GB: the UNI2-h fp16 tensor is ~15.3 GB, so a 15 GB T4 falls back to the v20 UNI2-h "
                            "sequential mode",
                   runtime="**L4 or A100, High-RAM** (the UNI2-h fp16 feature tensor, about 15.3 GB according to the "
                           "v20 notes, is packed on the GPU only with at least 20 GB free; a 15 GB GPU falls back to "
                           "the slower sequential mode with CPU-resident features)"),
}


def _seed_notebook_constants():
    """NEW_EXPERIMENTS and LR_COPY of make_nb02_seeds.py, read without executing that script (it writes R1_02a-d)."""
    tree = ast.parse((HERE / "make_nb02_seeds.py").read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("NEW_EXPERIMENTS", "LR_COPY")):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    assert set(out) == {"NEW_EXPERIMENTS", "LR_COPY"}, out.keys()
    return out["NEW_EXPERIMENTS"], out["LR_COPY"]


NEW_EXPERIMENTS, LR_COPY = _seed_notebook_constants()


def replace_once(text, old, new, where):
    n = text.count(old)
    assert n == 1, f"{where}: expected 1 match for {old[:70]!r}, found {n}"
    return text.replace(old, new)


def src(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


R1_SETTINGS = '''# ============================================================
# NCA revision R1-02n -- run settings (nested model selection; spec 09_execution_protocol_spec.md v1.0)
# ============================================================
DRY_RUN = False                  # True = Colab dry run: 30 slides per outer fold (stratified), 2 epochs, outputs under
                                 #        CLAM_TR_Results/revision_R1/dryrun/...; every gate still runs
DRY_RUN_SLIDES_PER_FOLD = 30     # >= 2 per (ISUP x provider) stratum: the 10 % stratified inner split needs >= 12
                                 # inner-validation slides (12 strata), i.e. >= 111 outer-training slides
DRY_RUN_EPOCHS = 2
GPU_PARALLEL_MIN_FREE_GB = __PAR_GB__  # >= this much FREE GPU memory: fp16 features packed on the GPU and the 5 folds
                                 # trained in parallel CUDA streams (v20 UNI mode); otherwise CPU-resident features
                                 # and sequential folds (v20 UNI2-h mode). __PAR_NOTE__
USE_TORCH_COMPILE = False        # sequential path only (v20 compiled the sequential UNI2-h model; parallel never did)
V20_RESULTS_DIR = '/content/drive/MyDrive/CLAM_TR_Results/v20_fullscale'   # read only: published predictions
R1_RUN_TAG = '__RUN_TAG__'

'''

R1_CONFIG_TAGS = f"""# NCA revision R1-02n: protocol tags recorded in every output file; dry-run epoch override
CONFIG['protocol'] = '{R1_PROTOCOL}'
CONFIG['dry_run'] = bool(DRY_RUN)
if DRY_RUN:
    CONFIG['epochs'] = DRY_RUN_EPOCHS

"""

RUNNER_CELL = r'''# ============================================================
# NCA revision R1 -- gates, hardware auto-detection, resume bookkeeping, run manifest
# Spec: papers/NCA 2026/revision_R1/09_execution_protocol_spec.md v1.0 (Sections 1-6).
# Uses the unchanged v20 cells above (CONFIG, HP_SETS, PANDADataset, collate_fn, create_model, losses,
# CheckpointManager, run_phase_0, validate_encoder_features) and the nested-selection cell 11b.
# ============================================================
import platform
import traceback
import sklearn

R1_PROTOCOL = '__R1_PROTOCOL__'
R1_EXPECTED_N_SLIDES = 9128
R1_EXPECTED_LR = 2e-4
R1_EXPECTED_INPUT_DIM = {'UNI': 1024, 'UNI2-h': 1536}
R1_EXPECTED_CONFIG = {'hidden_dim': 512, 'n_classes': 6, 'num_heads': 8, 'K': 128, 'ffn_expansion': 4,
                      'num_groups': 8, 'patience': 10, 'early_stop_threshold': 0.001, 'max_grad_norm': 1.0,
                      'n_folds': 5, 'use_class_weights': True}
R1_EXPECTED_BEST_HP = {'attention_temperature': 0.7, 'dropout': 0.15, 'optimizer': 'adamw', 'weight_decay': 1e-5,
                       'loss': 'focal', 'label_smoothing': 0.1, 'focal_gamma': 1.0,
                       'gamma_values': [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]}
R1_EXPECTED_EXPERIMENTS = ['ABMIL_bestHP', 'RetNet_bestHP', 'SpatialMultRetNet_bestHP',
                           'DualBranch_bestHP', 'SpatialMult_bestHP', 'SpatialAdd_bestHP']
# spec Section 6: ABMIL = DualBranch / SpatialMult = SpatialAdd / RetNet = SpatialMultRetNet
R1_EXPECTED_PARAMS = {
    'UNI':    {'ABMIL_bestHP': 790791, 'DualBranch_bestHP': 790791, 'SpatialMult_bestHP': 1839879,
               'SpatialAdd_bestHP': 1839879, 'RetNet_bestHP': 4204295, 'SpatialMultRetNet_bestHP': 4204295},
    'UNI2-h': {'ABMIL_bestHP': 1052935, 'DualBranch_bestHP': 1052935, 'SpatialMult_bestHP': 2102023,
               'SpatialAdd_bestHP': 2102023, 'RetNet_bestHP': 4466439, 'SpatialMultRetNet_bestHP': 4466439},
}
R1_PRED_FIELDS = ['slide_ids', 'labels', 'predictions', 'probs', 'selection_metric', 'selected_epoch',
                  'inner_val_best_qwk', 'outer_qwk_at_selected', 'outer_qwk_max_over_epochs', 'outer_epoch_of_max',
                  'outer_qwk_last_epoch', 'n_epochs_run', 'curves', 'inner_split', 'hp', 'config', 'seed', 'fold']
R1_CURVE_FIELDS = ['epoch', 'train_loss', 'inner_val_qwk', 'outer_test_qwk', 'lr', 'epoch_sec']
R1_RESUME_KEYS = ['protocol', 'seed', 'encoder_name', 'input_dim', 'epochs', 'dry_run']
R1_RELOAD_CHECK_N = 64            # outer-test slides re-predicted from the reloaded checkpoint (gate)
R1_RELOAD_PROB_TOL = 1e-3
R1_BARRIER_TIMEOUT_SEC = 900
R1_MONITOR_EVERY_SEC = 600
R1_STATE = {'parallel': False, 'published_folds': {}, 'path_info': {}, 'df_run': None}

_R1_INIT_LOCK = threading.RLock()
_R1_TLS = threading.local()
_R1_BOOK_LOCK = threading.Lock()

# Parallel folds share torch's global RNG. Each fold thread therefore holds _R1_INIT_LOCK from before its per-fold
# re-seed until create_loss() inside train_one_fold_nested (i.e. after torch.manual_seed(1000*SEED + fold) and
# create_model), and the fold threads then meet at a barrier before any of them trains, so every fold's initial
# weights depend only on its own seed. Dropout masks and CUDA kernels under parallel streams remain
# non-deterministic, as stated in spec Section 5.
if not getattr(create_loss, '_r1_wrapped', False):
    _r1_create_loss_v20 = create_loss

    def create_loss(hp, class_weights_tensor):
        criterion = _r1_create_loss_v20(hp, class_weights_tensor)
        if getattr(_R1_TLS, 'holds_init_lock', False):
            _R1_TLS.holds_init_lock = False
            _R1_INIT_LOCK.release()
            barrier = getattr(_R1_TLS, 'barrier', None)
            if barrier is not None:
                try:
                    barrier.wait(timeout=R1_BARRIER_TIMEOUT_SEC)
                except threading.BrokenBarrierError:
                    pass
        return criterion

    create_loss._r1_wrapped = True


def _r1_now():
    return datetime.now().isoformat(timespec='seconds')


def r1_read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {} if default is None else default


def r1_write_json(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def r1_update_run_info(**fields):
    path = os.path.join(RESULTS_DIR, 'run_info.json')
    info = r1_read_json(path)
    info.update(fields)
    r1_write_json(path, info)
    return info


def r1_versions():
    return {'python': platform.python_version(), 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            'numpy': np.__version__, 'sklearn': sklearn.__version__, 'pandas': pd.__version__,
            'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
            'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}


def r1_fold_paths(exp_name, fold):
    return (os.path.join(RESULTS_DIR, 'predictions', f'{exp_name}_fold{fold}_predictions.json'),
            os.path.join(RESULTS_DIR, 'checkpoints', f'{exp_name}_seed{SEED}_fold{fold}_selected.pt'))


def r1_pre_run_gates(df):
    """Spec Section 6 gates before any training: cohort, published fold identity, HP/CONFIG/LR, parameter counts."""
    enc = CONFIG['encoder_name']
    n_folds = CONFIG['n_folds']
    assert df['image_id'].is_unique, '[gate] duplicate slide ids in the cohort'
    assert len(df) == R1_EXPECTED_N_SLIDES, (f'[gate] cohort has {len(df)} slides, expected {R1_EXPECTED_N_SLIDES} '
                                             '(Phase 0 drops slides whose feature file is missing)')
    assert sorted(df['kfold'].unique().tolist()) == list(range(n_folds)), '[gate] kfold values are not 0..4'
    assert sorted(df['isup_grade'].astype(int).unique().tolist()) == list(range(CONFIG['n_classes'])), '[gate] ISUP grades'
    assert df['data_provider'].notna().all(), '[gate] data_provider missing'
    labels = dict(zip(df['image_id'], df['isup_grade'].astype(int)))
    # (1) identical slide sets (and labels) per fold to the published v20 prediction files
    published, missing = {}, []
    for exp_name, _ in EXPERIMENTS:
        for k in range(n_folds):
            p = os.path.join(V20_RESULTS_DIR, enc, 'predictions', f'{exp_name}_fold{k}_predictions.json')
            if not os.path.exists(p):
                missing.append(f'{exp_name}_fold{k}')
                continue
            d = r1_read_json(p)
            ids = d['slide_ids']
            mine = set(df.loc[df['kfold'] == k, 'image_id'])
            assert len(ids) == len(set(ids)) and set(ids) == mine, \
                f'[gate] fold {k}: slide set differs from the published {exp_name} file ({len(set(ids) ^ mine)} slides)'
            assert all(labels[s] == int(y) for s, y in zip(ids, d['labels'])), f'[gate] fold {k}: labels differ from {p}'
            published.setdefault(k, set(ids))
    no_ref = [k for k in range(n_folds) if k not in published]
    assert not no_ref, f'[gate] no published prediction file for folds {no_ref} under {V20_RESULTS_DIR}/{enc}/predictions'
    if missing:
        print(f'  WARNING: {len(missing)} published prediction files not found (identity checked on the others): {missing}')
    R1_STATE['published_folds'] = published
    # (2) published best-HP set, tuned LR from the copied best_lr.json, CONFIG, experiment list
    hp = HP_SETS['best']
    for k, v in R1_EXPECTED_BEST_HP.items():
        assert hp[k] == v, f"[gate] best-HP '{k}' = {hp[k]!r}, expected {v!r}"
    assert abs(hp['lr'] - R1_EXPECTED_LR) < 1e-12, f"[gate] LR {hp['lr']} != {R1_EXPECTED_LR} (best_lr.json not copied/loaded?)"
    for k, v in R1_EXPECTED_CONFIG.items():
        assert CONFIG[k] == v, f"[gate] CONFIG['{k}'] = {CONFIG[k]!r}, expected {v!r}"
    assert CONFIG['epochs'] == (DRY_RUN_EPOCHS if DRY_RUN else 50), f"[gate] CONFIG['epochs'] = {CONFIG['epochs']}"
    assert CONFIG['input_dim'] == R1_EXPECTED_INPUT_DIM[enc], f"[gate] input_dim {CONFIG['input_dim']} for {enc}"
    assert CONFIG['seed'] == SEED and CONFIG['protocol'] == R1_PROTOCOL and CONFIG['dry_run'] == bool(DRY_RUN), '[gate] CONFIG tags'
    assert [e for e, _ in EXPERIMENTS] == R1_EXPECTED_EXPERIMENTS and all(h == 'best' for _, h in EXPERIMENTS), '[gate] EXPERIMENTS'
    # (3) parameter counts
    counts = {}
    for exp_name, hp_name in EXPERIMENTS:
        with _R1_INIT_LOCK:
            m, _ = create_model(exp_name, hp_name)
        counts[exp_name] = int(sum(p.numel() for p in m.parameters()))
        del m
        assert counts[exp_name] == R1_EXPECTED_PARAMS[enc][exp_name], \
            f'[gate] {exp_name}: {counts[exp_name]:,} parameters, expected {R1_EXPECTED_PARAMS[enc][exp_name]:,}'
    sizes = [int((df['kfold'] == k).sum()) for k in range(n_folds)]
    n_checked = len(EXPERIMENTS) * n_folds - len(missing)
    print(f'  [gate] cohort {len(df)} slides; folds {sizes} identical to the published v20 prediction files '
          f'({n_checked} files); best-HP set and LR {hp["lr"]} OK; parameter counts OK')
    return {'n_slides': int(len(df)), 'fold_sizes': sizes, 'published_files_checked': n_checked,
            'published_files_missing': missing, 'param_counts': counts, 'lr': hp['lr']}


def r1_dry_run_subset(df, n_per_fold, seed):
    """DRY_RUN cohort: per outer fold 2 slides of every (ISUP x provider) stratum, filled at random to n_per_fold.
    (sklearn's stratified 10 % inner split needs >= 12 inner-validation slides for the 12 strata, i.e. >= 111
    outer-training slides; 20 slides per fold would give 80, 30 per fold gives 120.)"""
    keep = []
    for k in range(CONFIG['n_folds']):
        d = df[df['kfold'] == k]
        strat = d['isup_grade'].astype(int).astype(str) + '_' + d['data_provider'].astype(str)
        base = []
        for s in sorted(strat.unique()):
            idx = pd.Series(d.index[strat == s])
            base += idx.sample(n=min(2, len(idx)), random_state=seed).tolist()
        rest = d.drop(index=base)
        n_extra = max(0, min(n_per_fold - len(base), len(rest)))
        keep += base + rest.sample(n=n_extra, random_state=seed).index.tolist()
    sub = df.loc[keep].reset_index(drop=True)
    per_fold = [int((sub['kfold'] == k).sum()) for k in range(CONFIG['n_folds'])]
    print(f"  DRY_RUN: {len(sub)} slides {per_fold} per fold, {CONFIG['epochs']} epochs")
    return sub


def r1_select_execution_path(device, slide_ids):
    """>= GPU_PARALLEL_MIN_FREE_GB free GPU memory -> fp16 features packed on the GPU and the folds in parallel CUDA
    streams (v20 UNI mode); otherwise CPU-resident features and sequential folds (v20 UNI2-h mode)."""
    slide_ids = list(slide_ids)
    info = {'device': str(device), 'parallel_min_free_gb': float(GPU_PARALLEL_MIN_FREE_GB)}
    if device.type == 'cuda':
        free_b, total_b = torch.cuda.mem_get_info(device)
        info.update({'gpu_name': torch.cuda.get_device_name(device), 'gpu_total_gb': round(total_b / 1e9, 2),
                     'gpu_free_gb_at_detection': round(free_b / 1e9, 2)})
        want_gpu = free_b / 1e9 >= GPU_PARALLEL_MIN_FREE_GB
    else:
        info.update({'gpu_name': None, 'gpu_total_gb': 0.0, 'gpu_free_gb_at_detection': 0.0})
        want_gpu = False
    if PANDADataset._on_gpu and not all(s in PANDADataset._gpu_offsets for s in slide_ids):
        PANDADataset.clear_cache()                       # stale GPU cache from an earlier run in this session
    already_packed = bool(PANDADataset._on_gpu)          # re-run in the same session: reuse the packed tensor
    t0 = time.time()
    if not PANDADataset._on_gpu:
        PANDADataset.preload_all(slide_ids, FEATURES_DIR, CONFIG['file_ext'], max_workers=8)
        cache = PANDADataset._cache
        missing = [s for s in slide_ids if s not in cache]
        assert not missing, f'[gate] {len(missing)} slides failed to load into RAM, e.g. {missing[:5]}'
        bad = [s for s in slide_ids if cache[s][0].ndim != 2 or cache[s][0].shape[0] < 1
               or cache[s][0].shape[1] != CONFIG['input_dim'] or tuple(cache[s][1].shape) != (cache[s][0].shape[0], 2)]
        assert not bad, f'[gate] {len(bad)} slides with a wrong feature/coordinate shape, e.g. {bad[:5]}'
        info['n_patches_total'] = int(sum(cache[s][0].shape[0] for s in slide_ids))
        info['fp16_tensor_gb'] = round(info['n_patches_total'] * (CONFIG['input_dim'] * 2 + 2 * 4) / 1e9, 2)   # fp16 features + fp32 coordinates
    info['preload_sec'] = round(time.time() - t0, 1)
    try:
        import psutil
        vm = psutil.virtual_memory()
        info['cpu_ram_used_gb_after_preload'] = round((vm.total - vm.available) / 1e9, 1)
        info['cpu_ram_total_gb'] = round(vm.total / 1e9, 1)
    except Exception:
        pass
    packed = already_packed or (want_gpu and bool(PANDADataset.move_to_gpu(device)))
    if packed:
        torch.cuda.synchronize(device)                   # packing writes are on the default stream
        missing = [s for s in slide_ids if s not in PANDADataset._gpu_offsets]
        assert not missing, f'[gate] {len(missing)} slides missing from the GPU feature tensor'
        info['coords_check'] = r1_check_coords_fp32(device, EXPERIMENTS, create_model)   # 31 Oct 2026: float32 coordinates, finite logits
        reason = ('fp16 features already packed on the GPU earlier in this session' if already_packed else
                  f"free GPU memory {info['gpu_free_gb_at_detection']} GB >= {GPU_PARALLEL_MIN_FREE_GB} GB and the fp16 tensor fits")
    elif device.type != 'cuda':
        reason = 'no CUDA device'
    elif not want_gpu:
        reason = f"free GPU memory {info['gpu_free_gb_at_detection']} GB < {GPU_PARALLEL_MIN_FREE_GB} GB"
    else:
        reason = 'PANDADataset.move_to_gpu declined (fp16 tensor larger than 85 % of the free GPU memory)'
    info.update({'features_on_gpu': packed, 'path_reason': reason,
                 'execution_path': 'gpu_packed_parallel_folds' if packed else 'cpu_resident_sequential_folds'})
    if device.type == 'cuda':
        info['gpu_free_gb_after_pack'] = round(torch.cuda.mem_get_info(device)[0] / 1e9, 2)
    R1_STATE['parallel'] = packed
    R1_STATE['path_info'] = info
    print(f"  Execution path: {info['execution_path']} ({reason})")
    return info


def r1_fold_gates(fold, exp_name, hp_name, df_run, device, save_metrics):
    """Spec Section 6 per-fold gates; an AssertionError stops the run before the fold is recorded as complete."""
    enc = CONFIG['encoder_name']
    tag = f'[gate] {enc} {exp_name} seed {SEED} fold {fold}'
    pred_path, ckpt_path = r1_fold_paths(exp_name, fold)
    rec = r1_read_json(pred_path)
    miss = [k for k in R1_PRED_FIELDS if k not in rec]
    assert not miss, f'{tag}: prediction JSON lacks {miss}'
    assert rec['fold'] == fold and rec['seed'] == SEED and rec['selection_metric'] == 'inner_val_qwk', tag
    assert rec['config'].get('protocol') == R1_PROTOCOL and rec['hp'].get('lr') == HP_SETS[hp_name]['lr'], f'{tag}: config/hp record'
    ids = rec['slide_ids']
    expected = set(df_run.loc[df_run['kfold'] == fold, 'image_id'])
    assert len(ids) == len(set(ids)) == len(expected) and set(ids) == expected, f'{tag}: outer-test slides differ from kfold == {fold}'
    pub = R1_STATE['published_folds'].get(fold)
    assert pub is not None and (set(ids) <= pub if DRY_RUN else set(ids) == pub), f'{tag}: slide set differs from the published fold'
    lab = dict(zip(df_run['image_id'], df_run['isup_grade'].astype(int)))
    assert [lab[s] for s in ids] == [int(y) for y in rec['labels']], f'{tag}: labels differ from the CSV'
    split = rec['inner_split']
    n_outer_train = int((df_run['kfold'] != fold).sum())
    assert (split['n_outer_test'] == len(ids) and split['n_inner_train'] + split['n_inner_val'] == n_outer_train
            and split['random_state'] == fold_seed(SEED, fold)), f'{tag}: inner-split record {split}'
    P = np.asarray(rec['probs'], dtype=np.float64)
    assert P.shape == (len(ids), CONFIG['n_classes']) and np.isfinite(P).all() and (P >= 0).all(), f'{tag}: probs {P.shape}'
    row_err = float(np.abs(P.sum(axis=1) - 1.0).max())
    assert row_err <= 1e-4, f'{tag}: probability rows sum to 1 only within {row_err:.2e}'
    assert P.argmax(axis=1).tolist() == [int(p) for p in rec['predictions']], f'{tag}: argmax(probs) != predictions'
    curves = rec['curves']
    assert len(curves) == rec['n_epochs_run'] >= 1 and all(k in c for c in curves for k in R1_CURVE_FIELDS), f'{tag}: curves'
    inner = [c['inner_val_qwk'] for c in curves]
    outer = [c['outer_test_qwk'] for c in curves]
    assert rec['selected_epoch'] == int(np.argmax(inner)) + 1 and rec['inner_val_best_qwk'] == max(inner), \
        f'{tag}: selected epoch is not the first epoch with the best inner-validation QWK'
    assert (rec['outer_qwk_max_over_epochs'] == max(outer) and rec['outer_epoch_of_max'] == int(np.argmax(outer)) + 1
            and rec['outer_qwk_last_epoch'] == outer[-1]), f'{tag}: legacy-statistic record'
    assert rec['outer_qwk_max_over_epochs'] >= rec['outer_qwk_at_selected'], \
        (f"{tag}: legacy max-over-epochs QWK {rec['outer_qwk_max_over_epochs']:.6f} < "
         f"QWK at the selected epoch {rec['outer_qwk_at_selected']:.6f}")
    recheck = abs(outer[rec['selected_epoch'] - 1] - rec['outer_qwk_at_selected'])
    # selected checkpoint: fp32 state_dict only, strict reload, parameter count, reproduces the saved probabilities
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    miss = [k for k in ['model_state_dict', 'hp', 'config', 'seed', 'fold', 'selected_epoch', 'exp_name'] if k not in ck]
    assert not miss and 'optimizer_state_dict' not in ck, f'{tag}: checkpoint keys {sorted(ck)}'
    assert (ck['seed'] == SEED and ck['fold'] == fold and ck['selected_epoch'] == rec['selected_epoch']
            and ck['exp_name'] == exp_name), f'{tag}: checkpoint metadata'
    sd = ck['model_state_dict']
    assert all(v.dtype == torch.float32 for v in sd.values() if torch.is_floating_point(v)), f'{tag}: checkpoint is not fp32'
    with _R1_INIT_LOCK:
        model, hp = create_model(exp_name, hp_name)
    model.load_state_dict(sd, strict=True)
    n_params = int(sum(p.numel() for p in model.parameters()))
    assert n_params == R1_EXPECTED_PARAMS[enc][exp_name] == int(save_metrics['params']), f'{tag}: {n_params:,} parameters'
    sub = ids[:R1_RELOAD_CHECK_N]
    loader = DataLoader(PANDADataset(sub, [lab[s] for s in sub], FEATURES_DIR, CONFIG['file_ext']), batch_size=1,
                        shuffle=False, collate_fn=collate_fn, num_workers=0)
    model = model.to(device)
    _, p2, _, _, sid2 = _evaluate(model, loader, device, hp['attention_temperature'], device.type == 'cuda', with_ids=True)
    del model
    assert list(sid2) == list(sub), tag
    reload_diff = float(np.abs(np.asarray(p2, dtype=np.float64) - P[:len(sub)]).max())
    assert reload_diff <= R1_RELOAD_PROB_TOL, \
        f'{tag}: reloaded checkpoint does not reproduce the saved probabilities (max |dp| = {reload_diff:.2e})'
    return {'passed': True, 'prob_row_sum_max_err': row_err, 'reload_prob_max_diff': reload_diff,
            'reload_checked_slides': len(sub), 'selected_outer_qwk_recheck_diff': float(recheck), 'params': n_params}


def _r1_fold_job(fold, exp_name, hp_name, df_run, device, parallel, barrier):
    """Train one outer fold under the nested protocol (cell 11b), then run the per-fold gates. -> (fold, metrics)."""
    def _body():
        _R1_TLS.fold, _R1_TLS.exp, _R1_TLS.barrier = fold, exp_name, barrier
        _R1_INIT_LOCK.acquire()
        _R1_TLS.holds_init_lock = True
        try:
            _, sm = _run_single_fold_nested(fold, exp_name, hp_name, df_run, device, SEED, RESULTS_DIR,
                                            use_compile=bool(USE_TORCH_COMPILE and not parallel))
        except BaseException:
            if getattr(_R1_TLS, 'holds_init_lock', False):   # failed before create_loss(): unblock the other folds
                _R1_TLS.holds_init_lock = False
                _R1_INIT_LOCK.release()
                if barrier is not None:
                    barrier.abort()
            raise
        finally:
            _R1_TLS.barrier = None
        sm['gates'] = r1_fold_gates(fold, exp_name, hp_name, df_run, device, sm)
        return fold, sm
    if parallel and device.type == 'cuda':
        stream = torch.cuda.Stream(device)
        with torch.cuda.stream(stream):
            out = _body()
        stream.synchronize()
        return out
    return _body()


def r1_resume_state(book, exp_name):
    """Folds already finished in an earlier session (files on Drive, same protocol/config) -> ({fold: metrics}, complete)."""
    n_folds = CONFIG['n_folds']
    exp_res = book.load_experiment_result(exp_name)
    cand = {}
    for r in (exp_res or {}).get('fold_metrics', []) + book.get_fold_progress(exp_name).get('fold_results', []):
        cand[int(r['fold'])] = r
    done = {}
    for f, r in sorted(cand.items()):
        pred, ck = r1_fold_paths(exp_name, f)
        if not (os.path.exists(pred) and os.path.exists(ck)):
            print(f'    resume: {exp_name} fold {f}: files missing on Drive -> the fold is re-run')
            continue
        cfg = r1_read_json(pred).get('config', {})
        diff = [k for k in R1_RESUME_KEYS if cfg.get(k) != CONFIG.get(k)]
        assert not diff, f'[gate] {exp_name} fold {f} on Drive was produced with a different {diff}; use a new results folder'
        done[f] = r
    complete = exp_res is not None and sorted(done) == list(range(n_folds))
    if not complete:          # rewrite the bookkeeping so that it lists exactly the verified folds
        with _R1_BOOK_LOCK:
            prog = book._read_json(book.progress_file)
            if exp_name in prog:
                del prog[exp_name]
                book._write_json(book.progress_file, prog)
            fp = book._read_json(book.fold_progress_file)
            if done or exp_name in fp:
                fp[exp_name] = {'completed_folds': sorted(done), 'fold_results': [done[f] for f in sorted(done)],
                                'started_at': fp.get(exp_name, {}).get('started_at', _r1_now())}
                book._write_json(book.fold_progress_file, fp)
    return done, complete


def r1_run_experiment(exp_name, hp_name, df_run, device, book, parallel=None):
    """5 outer folds of one configuration: parallel CUDA streams or sequential, fold-level resume, aggregation by fold."""
    n_folds = CONFIG['n_folds']
    pos = [e for e, _ in EXPERIMENTS].index(exp_name) + 1 if exp_name in [e for e, _ in EXPERIMENTS] else 0
    done, complete = r1_resume_state(book, exp_name)
    if complete:
        print(f'\n  [{pos}/{len(EXPERIMENTS)}] {exp_name}: already completed ({n_folds} folds verified on Drive)')
        return book.load_experiment_result(exp_name)
    remaining = [f for f in range(n_folds) if f not in done]
    parallel = bool(R1_STATE['parallel'] if parallel is None else parallel) and len(remaining) > 1
    print(f"\n  [{pos}/{len(EXPERIMENTS)}] {exp_name}: folds {remaining} "
          f"({'parallel CUDA streams' if parallel else 'sequential'}){'; resumed with folds ' + str(sorted(done)) + ' done' if done else ''}")
    t0 = time.time()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    errors = {}
    stop = threading.Event()

    def _monitor():
        while not stop.wait(R1_MONITOR_EVERY_SEC):
            print(f'    [{(time.time() - t0) / 60:.0f} min] {exp_name}: folds done {sorted(done)}')

    def _record(fold, sm):
        with _R1_BOOK_LOCK:
            book.save_fold_result(exp_name, fold, sm)
            done[fold] = sm
        print(f"    fold {fold}: nested QWK {sm['qwk']:.4f} (selected epoch {sm['selected_epoch']}/{sm['n_epochs_run']}, "
              f"inner-val {sm['inner_val_best_qwk']:.4f}) | legacy max {sm['outer_qwk_max_over_epochs']:.4f} "
              f"(epoch {sm['outer_epoch_of_max']}) | {sm['fold_time_min']:.1f} min | gates passed")

    threading.Thread(target=_monitor, daemon=True).start()
    try:
        if parallel:
            barrier = threading.Barrier(len(remaining))
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(remaining)) as ex:
                futs = {ex.submit(_r1_fold_job, f, exp_name, hp_name, df_run, device, True, barrier): f for f in remaining}
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        _record(*fut.result())
                    except Exception as e:
                        errors[futs[fut]] = f'{type(e).__name__}: {e}'
                        traceback.print_exc()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
        else:
            for f in remaining:
                try:
                    _record(*_r1_fold_job(f, exp_name, hp_name, df_run, device, False, None))
                except Exception as e:
                    errors[f] = f'{type(e).__name__}: {e}'
                    traceback.print_exc()
                    break
                finally:
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
    finally:
        stop.set()
    if errors:
        raise RuntimeError(f'{exp_name}: fold(s) {sorted(errors)} failed: {errors}. '
                           'Completed folds are saved; re-run the notebook to retry the remaining folds.')
    folds = sorted(done)
    assert folds == list(range(n_folds)), (exp_name, folds)
    fm = [done[f] for f in folds]                         # always fold-indexed, never completion order
    q = [float(r['qwk']) for r in fm]
    leg = [float(r['outer_qwk_max_over_epochs']) for r in fm]
    res = {
        'experiment': exp_name, 'hp_set': hp_name, 'encoder': CONFIG['encoder_name'], 'seed': SEED,
        'protocol': R1_PROTOCOL, 'dry_run': bool(DRY_RUN), 'selection_metric': 'inner_val_qwk', 'fold_order': folds,
        'fold_qwks': q, 'mean_qwk': float(np.mean(q)), 'sd_qwk_ddof1': float(np.std(q, ddof=1)),
        'fold_legacy_max_qwks': leg, 'mean_legacy_max_qwk': float(np.mean(leg)),
        'fold_optimism_legacy_minus_nested': [float(a - b) for a, b in zip(leg, q)],
        'mean_optimism_legacy_minus_nested': float(np.mean(leg) - np.mean(q)),
        'fold_last_epoch_qwks': [float(r['outer_qwk_last_epoch']) for r in fm],
        'fold_selected_epochs': [int(r['selected_epoch']) for r in fm],
        'fold_epochs_run': [int(r['n_epochs_run']) for r in fm],
        'fold_inner_val_best_qwks': [float(r['inner_val_best_qwk']) for r in fm],
        'fold_accs': [float(r['grading_accuracy']) for r in fm],
        'mean_acc': float(np.mean([r['grading_accuracy'] for r in fm])),
        'params': int(fm[0]['params']),
        'execution_path': R1_STATE['path_info'].get('execution_path'),
        'fold_time_min_sum': float(sum(r.get('fold_time_min', 0.0) for r in fm)),
        'wall_time_min_this_session': (time.time() - t0) / 60,
        'peak_gpu_mem_gb_this_session': (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == 'cuda' else None,
        'fold_metrics': fm,
    }
    with _R1_BOOK_LOCK:
        book.save_experiment_result(exp_name, res)
        book.clear_fold_progress(exp_name)
    print(f"  === {exp_name}: nested QWK {res['mean_qwk']:.4f} +/- {res['sd_qwk_ddof1']:.4f} (SD, ddof=1) | legacy "
          f"max-over-epochs {res['mean_legacy_max_qwk']:.4f} | optimism {res['mean_optimism_legacy_minus_nested']:+.4f} | "
          f"{res['wall_time_min_this_session']:.1f} min")
    return res


def r1_summary(book):
    allr = book.get_all_results()
    keys = ['mean_qwk', 'sd_qwk_ddof1', 'mean_legacy_max_qwk', 'mean_optimism_legacy_minus_nested',
            'fold_selected_epochs', 'params']
    return {e: {k: allr[e][k] for k in keys} for e, _ in EXPERIMENTS if e in allr}


def r1_print_summary(book):
    print(f"\n{'experiment':26s} {'nested QWK':>10s} {'SD':>7s} {'legacy max':>10s} {'optimism':>9s}  selected epochs")
    for e, r in r1_summary(book).items():
        print(f"{e:26s} {r['mean_qwk']:>10.4f} {r['sd_qwk_ddof1']:>7.4f} {r['mean_legacy_max_qwk']:>10.4f} "
              f"{r['mean_optimism_legacy_minus_nested']:>+9.4f}  {r['fold_selected_epochs']}")


def run_r1_nested():
    """Phase 0 -> pre-run gates -> (dry-run subset) -> hardware path -> 6 configurations x 5 folds -> run_info.json."""
    global drive_syncer
    assert len(ACTIVE_ENCODERS) == 1, 'R1_02n runs exactly one encoder per notebook'
    enc = ACTIVE_ENCODERS[0]
    set_encoder(enc)
    drive_syncer = None                                  # the v20 sync-then-clear mechanism is not used here
    os.makedirs(RESULTS_DIR, exist_ok=True)
    session = {'session_start': _r1_now(), 'status': 'running'}
    print('=' * 70)
    print(f'{R1_RUN_TAG}: nested model selection, seed {SEED}, encoder {enc}, DRY_RUN={DRY_RUN}')
    print(f'  results -> {RESULTS_DIR}')
    print('=' * 70)
    assert validate_encoder_features(enc), '[gate] v20 feature validation failed'
    df, _cw_all_slides = run_phase_0(device)            # v20 Phase 0; its all-slide class weights are NOT used
    gates = r1_pre_run_gates(df)
    df_run = r1_dry_run_subset(df, DRY_RUN_SLIDES_PER_FOLD, SEED) if DRY_RUN else df
    R1_STATE['df_run'] = df_run
    path = r1_select_execution_path(device, df_run['image_id'].tolist())
    info = r1_read_json(os.path.join(RESULTS_DIR, 'run_info.json'))
    sessions = info.get('sessions', []) + [dict(session, execution_path=path['execution_path'],
                                                 gpu_name=path.get('gpu_name'), path_info=path)]
    r1_update_run_info(
        notebook=R1_RUN_TAG, protocol=R1_PROTOCOL, spec='papers/NCA 2026/revision_R1/09_execution_protocol_spec.md v1.0',
        seed=SEED, encoder=enc, dry_run=bool(DRY_RUN), status='running',
        start_time=info.get('start_time') or session['session_start'], end_time=None,
        gpu_name=path.get('gpu_name'), execution_path=path['execution_path'], path_info=path, versions=r1_versions(),
        results_dir=RESULTS_DIR, features_dir=FEATURES_DIR, labels_path=LABELS_PATH,
        published_reference=os.path.join(V20_RESULTS_DIR, enc, 'predictions'),
        experiments=[e for e, _ in EXPERIMENTS], hp=HP_SETS['best'],
        config={k: v for k, v in CONFIG.items() if not callable(v)}, n_slides_run=int(len(df_run)),
        gpu_parallel_min_free_gb=float(GPU_PARALLEL_MIN_FREE_GB), use_torch_compile=bool(USE_TORCH_COMPILE),
        pre_run_gates=gates, sessions=sessions)
    book = CheckpointManager(RESULTS_DIR)                # experiment_progress.json / fold_progress.json on Drive
    status = 'failed'
    try:
        for exp_name, hp_name in EXPERIMENTS:
            r1_run_experiment(exp_name, hp_name, df_run, device, book)
        status = 'completed'
    finally:
        sessions[-1].update(session_end=_r1_now(), status=status)
        upd = {'sessions': sessions, 'status': status}
        if status == 'completed':
            upd.update(end_time=_r1_now(), summary=r1_summary(book))
        r1_update_run_info(**upd)
    r1_print_summary(book)
    print(f'\n{R1_RUN_TAG}: all {len(EXPERIMENTS)} configurations x {CONFIG["n_folds"]} folds complete. Outputs: {RESULTS_DIR}')


print('NCA R1 runner defined: run_r1_nested() (gates, hardware auto-detection, fold-level resume, run_info.json).')
'''.replace("__R1_PROTOCOL__", R1_PROTOCOL)

DRIVER_CELL = '''# -- NCA revision R1-02n: run (replaces the v20 run_all_encoders cell) --
# Re-running the notebook resumes from the last completed fold / experiment (bookkeeping on Drive).
if AUTO_RUN:
    run_r1_nested()
else:
    print('AUTO_RUN is False: call run_r1_nested() to start or resume the nested-selection run.')
'''

MD_NESTED = """## 11b. NCA R1: nested model selection (protocol code)
Verbatim copy of `NESTED_CELL` from `CLAM-master/final-code/09-nca-revision/tools/nested_training.py` (CPU self-test passed). For every run in this notebook it replaces the v20 `create_fold_loaders` / `train_one_fold` / `_run_single_fold`, which stay defined above but are not called."""

MD_RUNNER = """## 11c. NCA R1: gates, hardware auto-detection, resume, run manifest"""

MD_DRIVER = """## Run (NCA R1 nested protocol)"""


def intro(seed, enc, b):
    return f"""# NCA revision R1-02n: nested model selection -- seed {seed}, encoder {enc}

**Answers:** Reviewer 2 comments 1, 2 and 12 (interaction test, fold dependence, multiple seeds) and the test-fold model-selection issue (E17). Protocol: `papers/NCA 2026/revision_R1/09_execution_protocol_spec.md` v1.0.

This is the original v20 {enc} notebook: model, loss, optimiser, scheduler, hyperparameter and dataset code are unchanged, except cell 19b (31 Oct 2026), which keeps the patch coordinates in float32 when the features are packed on the GPU (float16 overflows above 65,504 px for 15 PANDA slides and made the three spatial configurations return NaN). Only the fold runner differs otherwise (cell 11b, inserted verbatim from `tools/nested_training.py`):
- outer test fold = the Kaggle `kfold` column (unchanged); inner validation = 10 % of the outer-training slides, stratified on ISUP grade x data provider (`random_state = 1000*SEED + fold`);
- early stopping (patience 10, threshold 0.001) and best-epoch selection use the inner-validation QWK only; the outer test fold is evaluated every epoch for monitoring and for the legacy max-over-epochs statistic, never for a decision;
- class weights from the outer-training partition only; seed {seed} at start and `1000*SEED + fold` before each fold's model construction and data shuffling;
- the published best-HP set with the tuned LR of the original runs (2e-4, copied `best_lr.json`, no LR sweep); the six bestHP configurations (ABMIL, RetNet, SpatialMultRetNet first).

**Outputs** (`CLAM_TR_Results/revision_R1/seed{seed}_nested/{enc}/`; the published `v20_fullscale` results are only read): `predictions/{{exp}}_fold{{k}}_predictions.json` (slide ids, labels, argmax predictions, 6-way probabilities at the selected epoch, selected epoch, inner-validation QWK, outer QWK at the selected epoch, legacy max-over-epochs QWK and its epoch, last-epoch QWK, per-epoch curves, inner-split record, HP, CONFIG); `checkpoints/{{exp}}_seed{seed}_fold{{k}}_selected.pt` (fp32 `model_state_dict` + metadata, no optimizer state, written directly to Drive); `experiment_progress.json`, `fold_progress.json`, `run_info.json` (GPU, library versions, execution path, start/end times). No features are copied to Drive.

**Gates** (a failing gate stops the run before the fold is recorded): identical slide sets per fold to the published prediction files; best-HP set, LR and CONFIG as published; parameter counts (UNI: 790,791 / 1,839,879 / 4,204,295; UNI2-h: 1,052,935 / 2,102,023 / 4,466,439); probability rows sum to 1 within 1e-4; legacy max-over-epochs QWK >= QWK at the selected epoch; the selected checkpoint reloads with `strict=True` and reproduces the saved probabilities; all probabilities finite (this gate caught the float16 coordinate overflow on 31 Oct 2026).

**Hardware (auto-detected):** with at least {b['par_gb'].split('.')[0]} GB free GPU memory (`GPU_PARALLEL_MIN_FREE_GB = {b['par_gb']}` in the configuration cell; {b['par_note']}) the fp16 feature tensor is packed on the GPU (coordinates in a separate float32 tensor, cell 19b; the packing is checked at once with a forward pass of every spatial configuration on the slide with the largest coordinate) and the five folds train in parallel CUDA streams (v20 UNI mode); otherwise the features stay in CPU RAM and the folds run one after another (v20 UNI2-h mode). The path taken is recorded in `run_info.json`.

**Runtime to pick:** Runtime -> Change runtime type -> GPU {b['runtime']}.

**1. Dry run first.** In the configuration cell (section 2) set `DRY_RUN = True`, then Runtime -> Run all. It uses 30 slides per outer fold (stratified; 20 per fold is too few for a 10 % inner split stratified on 12 strata), 2 epochs, all six configurations and every gate, and writes to `CLAM_TR_Results/revision_R1/dryrun/seed{seed}_nested/{enc}/`. Expected time: {EXPECTED[enc]['dry']}

**2. Normal run.** Set `DRY_RUN = False`, Runtime -> Restart session, Run all. Expected time: {EXPECTED[enc]['run']} If Colab disconnects, open the notebook again and Run all: it resumes from the last completed fold / experiment (a fold interrupted mid-training restarts from its first epoch).

No Hugging Face token is needed (PANDA features are pre-extracted)."""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "source": text, "outputs": [], "execution_count": None}


def edit_imports(c4, seed):
    c4 = re.sub(r'HF_TOKEN = "hf_[A-Za-z0-9]+"[^\n]*',
                'HF_TOKEN = None  # not needed for this run: PANDA features are already extracted', c4)
    c4 = replace_once(c4, 'hf_login(token=HF_TOKEN)\nprint("HuggingFace: Logged in")',
                      'if HF_TOKEN:\n    hf_login(token=HF_TOKEN)\n    print("HuggingFace: Logged in")', "cell 4")
    c4 = replace_once(c4, "SEED = 42\n", f"SEED = {seed}  # NCA revision R1-02n nested-selection seed (spec Section 5)\n", "cell 4")
    c4 = replace_once(c4, "import os\nimport json\n",
                      "import os\nos.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # NCA R1: deterministic "
                      "cuBLAS under the parallel folds' CUDA streams (set before torch initialises cuBLAS)\nimport json\n",
                      "cell 4")
    if "from contextlib import nullcontext" not in c4:
        c4 = replace_once(c4, "import concurrent.futures\n",
                          "import concurrent.futures\nfrom contextlib import nullcontext  # NCA R1: used by cell 11b\n", "cell 4")
    return c4


def edit_config(c6, seed, enc):
    settings = (R1_SETTINGS.replace("__RUN_TAG__", f"R1_02n_seed{seed}_{enc.replace('-', '')}")
                .replace("__PAR_GB__", BASES[enc]["par_gb"]).replace("__PAR_NOTE__", BASES[enc]["par_note"]))
    assert "__" + "PAR" not in settings
    c6 = settings + c6
    c6 = re.sub(r"ACTIVE_ENCODERS = \[[^\]]*\][^\n]*", f"ACTIVE_ENCODERS = ['{enc}']  # one encoder per R1_02n notebook", c6, count=1)
    c6 = replace_once(c6, "BASE_RESULTS_DIR = '/content/drive/MyDrive/CLAM_TR_Results/v20_fullscale'",
                      "BASE_RESULTS_DIR = (f'/content/drive/MyDrive/CLAM_TR_Results/revision_R1/dryrun/seed{SEED}_nested' if DRY_RUN\n"
                      "                    else f'/content/drive/MyDrive/CLAM_TR_Results/revision_R1/seed{SEED}_nested')", "cell 6")
    c6 = replace_once(c6, "CHECKPOINT_DIR = f'/content/local_checkpoints/{encoder_name}'",
                      "CHECKPOINT_DIR = f'/content/local_checkpoints/seed{SEED}_nested{\"_dryrun\" if DRY_RUN else \"\"}/{encoder_name}'",
                      "cell 6")
    c6 = replace_once(c6, "    if drive_files and not local_files:\n",
                      "    if False and drive_files and not local_files:  # NCA R1: no v20 epoch-checkpoint restore "
                      "(the selected checkpoints stay on Drive)\n", "cell 6")
    c6 = replace_once(c6, "    'seed': 42,", "    'seed': SEED,", "cell 6")
    c6, n = re.subn(r"EXPERIMENTS = \[\n.*?\n\]", NEW_EXPERIMENTS, c6, count=1, flags=re.S)
    assert n == 1, "cell 6: EXPERIMENTS block"
    c6 = replace_once(c6, "# Initialize with first active encoder\nset_encoder(ACTIVE_ENCODERS[0])",
                      R1_CONFIG_TAGS + LR_COPY, "cell 6")
    return c6


def check_base(cells, b, enc):
    t = lambda i: (cells[i]["cell_type"], src(cells[i]))
    assert t(b["imports"])[0] == "code" and t(b["imports"])[1].startswith("# ── Imports ──"), enc
    assert t(b["config"])[0] == "code" and "ENCODERS = {" in t(b["config"])[1] and "EXPERIMENTS = [" in t(b["config"])[1], enc
    assert t(b["cv_runner"])[0] == "code" and "def run_experiment(" in t(b["cv_runner"])[1], enc
    for i, marker in zip(b["drop"], ("Spatial Training Failure Diagnostics", "SPATIAL TRAINING FAILURE DIAGNOSTICS")):
        assert marker in src(cells[i]), (enc, i)
    assert "Run All Active Encoders" in src(cells[b["driver"][0]]), enc
    assert cells[b["driver"][1]]["cell_type"] == "code" and src(cells[b["driver"][1]]).startswith("def run_all_encoders():"), enc
    assert b["driver"][1] == len(cells) - 1, enc
    for i, start in ((17, "class CheckpointManager"), (19, "# ====="), (21, "# ====="), (23, "class ABMIL"),
                     (25, "def create_model"), (27, "class LabelSmoothingLoss"), (29, "def compute_detailed_metrics"),
                     (31, "class EarlyStopping"), (37, "def run_phase_0")):
        assert src(cells[i]).startswith(start), (enc, i, start)


def build(seed, enc):
    b = BASES[enc]
    nb = json.loads((ROOT / b["path"]).read_text(encoding="utf-8"))
    cells = copy.deepcopy(nb["cells"])
    check_base(cells, b, enc)
    cells[b["imports"]]["source"] = edit_imports(src(cells[b["imports"]]), seed)
    cells[b["config"]]["source"] = edit_config(src(cells[b["config"]]), seed, enc)
    out = []
    for i, c in enumerate(cells):
        if i in b["drop"]:
            continue
        if i == b["driver"][0]:
            out.append(md(MD_DRIVER))
            continue
        if i == b["driver"][1]:
            out.append(code(DRIVER_CELL))
            continue
        out.append(c)
        if i == 19:                                     # right after the v20 dataset cell
            out += [md(MD_COORDS_FP32), code(COORDS_FP32_CELL)]
        if i == b["cv_runner"]:
            out += [md(MD_NESTED), code(NESTED_CELL), md(MD_RUNNER), code(RUNNER_CELL)]
    out.insert(0, md(intro(seed, enc, b)))
    for c in out:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
            body = src(c)
            assert not re.search(r"^\s*[!%]", body, flags=re.M), "shell/magic line in a code cell"
            compile(body, f"<{enc} seed {seed} cell>", "exec")            # every code cell must at least parse
        for k in ("executionInfo", "outputId"):
            c.get("metadata", {}).pop(k, None)
        if isinstance(c["source"], str):
            c["source"] = c["source"].splitlines(keepends=True)
    nb["cells"] = out
    nb.setdefault("metadata", {}).setdefault("colab", {})["gpuType"] = b["gpu"]
    nb["metadata"]["colab"]["machine_shape"] = "hm"
    nb["metadata"]["accelerator"] = "GPU"
    # generation-time checks
    nested = [c for c in out if c["cell_type"] == "code" and "".join(c["source"]) == NESTED_CELL]
    assert len(nested) == 1, "NESTED_CELL not present verbatim exactly once"
    text = json.dumps(nb, indent=1, ensure_ascii=False)
    assert not TOKEN_RE.search(text), "token left in notebook"
    assert "BASE_RESULTS_DIR = '/content/drive/MyDrive/CLAM_TR_Results/v20_fullscale'" not in text
    all_code = "".join("".join(c["source"]) for c in out if c["cell_type"] == "code")
    assert "def run_all_encoders" not in all_code and "diagnostic_3_training_dynamics" not in all_code   # v20 driver/diagnostics gone
    name = f"R1_02n_seed{seed}_{enc.replace('-', '')}.ipynb"
    (OUT_DIR / name).write_text(text, encoding="utf-8")
    idx_nested = next(i for i, c in enumerate(out) if c is nested[0])
    print(f"wrote {name}: {len(out)} cells (base {len(cells)}); base cells modified: imports {b['imports']}, config {b['config']}; "
          f"inserted after base cell {b['cv_runner']}: 11b NESTED (new index {idx_nested}), 11c runner (new index {idx_nested + 2}); "
          f"removed: {list(b['drop'])}; driver {list(b['driver'])} replaced (new indices {len(out) - 2}, {len(out) - 1})")
    return OUT_DIR / name


if __name__ == "__main__":
    for enc in ("UNI", "UNI2-h"):
        for seed in SEEDS:
            build(seed, enc)
