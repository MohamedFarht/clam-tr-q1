"""Build R1_08_tcga_uni_nested.ipynb (NCA revision R1: TCGA-PRAD zero-shot predictions of the NESTED UNI v1 models).

Purpose: H4 (Kendall tau between the 12 PANDA cell means and the 12 TCGA-PRAD cell values) and the per-seed site-bias
analysis need TCGA-PRAD predictions from the nested UNI v1 checkpoints of all three seeds (3 seeds x 6 configurations x
5 folds = 90 fold models). R1_01 evaluated only the published seed-42 UNI v1 checkpoints; R1_05 the nested UNI2-h ones.

R1_08 = R1_05-style discovery + checkpoint gate on the nested UNI v1 runs (`seed*_nested/UNI/checkpoints/*_selected.pt`),
followed by R1_01-style TCGA inference (fp32, no autocast, attention temperature from the checkpoint, coordinates in
float32) on the CACHED UNI v1 TCGA features (`CLAM_TR_Features/TCGA_PRAD/uni_20x` 426 DX + `uni_20x_benign` 118 TS).
No feature extraction.

The shared cells (helpers, constants, model tools) are imported from make_nb05_uni2h_tcga.py, so R1_05 and R1_08 run the
same discovery / loading / PartFile / decoding code. The model cells are v20 UNI v1 cells 21, 23, 25 (as R1_01).

Usage:  python -P make_nb08_uni_nested_tcga.py [PROJECT_ROOT]
Local CPU dry run of the generated notebook:  python -P test_nb08_local.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import make_nb05_uni2h_tcga as nb5  # noqa: E402

DEFAULT_ROOT = nb5.DEFAULT_ROOT
md, code = nb5.md, nb5.code


def v20_uni_model_cells(root):
    """Cells 21 / 23 / 25 of the v20 UNI v1 notebook, verbatim (as R1_01 and R1_02n UNI)."""
    nb = json.loads((root / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb").read_text(encoding="utf-8"))
    src = lambda i: "".join(nb["cells"][i]["source"])
    assert "class GatedAttention" in src(21) and "class DualBranchModel" in src(23) and "def create_model" in src(25)
    for i in (21, 23, 25):
        assert nb5.TOKEN_RE.search(src(i)) is None
    return [src(21), src(23), src(25)]


MD_HEADER_08 = r"""
# NCA revision R1-08: TCGA-PRAD zero-shot predictions of the nested UNI v1 models (3 seeds x 6 configurations x 5 folds)

**Why.** The pre-registered hypothesis H4 (Kendall tau between the 12 PANDA cell means and the 12 TCGA-PRAD cell values) and the per-seed site-bias analysis need TCGA-PRAD predictions from the NESTED UNI v1 checkpoints of all three seeds. R1_01 evaluated only the published seed-42 UNI v1 checkpoints and R1_05 the nested UNI2-h ones. This notebook closes the gap: 90 fold models, no training, no feature extraction.

**What it does (one Run all):**
1. **Discovery** (as R1_05): every complete nested UNI v1 set `CLAM_TR_Results/revision_R1/seed{42,43,44}_nested/UNI/checkpoints/{exp}_seed{S}_fold{k}_selected.pt` with its prediction file. Hard gate: exactly 90 fold models (3 seeds x 6 configurations x 5 folds).
2. **Checkpoint gate** (as R1_05, but on the UNI v1 PANDA features `UNI_features/*.pt`): every fold model is re-evaluated on its own PANDA outer fold with the forward pass that produced the recorded predictions in R1_02n (features rounded to float16 as in the GPU packing, coordinates float32, AMP autocast, float32 recomputation of a slide whose AMP output is not finite); a plain fp32 forward is tried second. PASS = recomputed outer QWK equal to the recorded one within 1e-4 AND per-slide argmax agreement >= 0.999. Right after each fold is loaded, every coordinate-using model is run on the slide with the largest coordinate (the float16 lesson of 31 Oct) and must return finite logits. **No TCGA inference unless every model passes.**
3. **TCGA inference** (as R1_01): every slide (426 DX cancer + 118 TS benign, cached UNI v1 features) through all 90 models, fp32, no autocast, coordinates float32, attention temperature of each checkpoint; the six softmax probabilities are stored per slide and model (decoding, argmax and expected value, is done locally). Each slide is read once from Drive; the rows go to one part file per fold model, flushed to Drive every 50 slides (resume-safe: finished slide x model pairs are skipped).
4. **Merge + hard gates + summary:** `per_fold_probs.csv` (columns identical to R1_05's file) with 90 x 544 = 48,960 rows; probabilities finite and summing to 1; slide ids identical to R1_01's; per (seed, configuration) the five-fold ensemble cancer-only QWK under argmax and E[ISUP].

**How to run.** Runtime -> Change runtime type -> **L4 + High-RAM**. Run all. Leave `DRY_RUN = False` (a dry run, `DRY_RUN = True`, uses 2 slides per cohort x 1 fold model per seed, checks the gate on 3 PANDA slides only and writes to `revision_R1/dryrun/tcga_uni_nested/`). If Colab disconnects or a cell stops with `OSError: [Errno 107]`, open the same notebook and Run all: the gate re-uses passed models (by checkpoint size + mtime) and the inference skips finished rows.

**Expected time (estimate, L4):** gate about 30-40 min (reads the 9,128 PANDA UNI v1 feature files once, about 17 GB, then 90 models x one outer fold each); TCGA inference about 20-40 min (544 feature files read once, 90 models per slide); total about 1-1.5 h.

**Writes only to** `CLAM_TR_Results/revision_R1/tcga_uni_nested/` (`per_fold_probs.csv`, `per_fold_probs_parts/`, `progress/`, `gates/checkpoint_reproduction.json`, `summary_by_seed_exp.csv`, `run_info_*.json`). Builder: `tools/make_nb08_uni_nested_tcga.py`; local CPU dry run: `tools/test_nb08_local.py`.
"""

CELL_SETUP_08 = r"""
# ---- Step 0: setup (Drive, Hugging Face token, packages, versions, GPU) ----
import subprocess, sys, os, time, json, platform, shutil
T_START = time.time()
try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:                       # local CPU test (tools/test_nb08_local.py): Drive paths come from R1_DRIVE
    IN_COLAB = False
if IN_COLAB:
    drive.mount('/content/drive')
# ── HuggingFace token: NOT needed in this notebook (no download); the block is kept for the shared token tooling ──
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get('HF_TOKEN')          # Colab Secrets; never printed, never written to any file
except Exception as _e:
    HF_TOKEN = None
    print('Colab Secrets error:', type(_e).__name__)
if HF_TOKEN and HF_TOKEN.startswith('hf_') and not HF_TOKEN.startswith('hf_YOUR'):
    try:
        from huggingface_hub import login as _hf_login
        _hf_login(token=HF_TOKEN, add_to_git_credential=False)
    except Exception as _e:
        print('Hugging Face login skipped:', type(_e).__name__)
else:
    print('No Hugging Face token: fine, this notebook downloads nothing.')

import numpy as np, pandas as pd, sklearn, scipy
import torch, torch.nn as nn, torch.nn.functional as F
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

CELL_CONFIG_08 = r"""
# ---- Configuration ----
# SETTINGS -- the only setting you ever change is DRY_RUN ----------------------------------------------------------
DRY_RUN = False                 # True = 2 TCGA slides per cohort x 1 fold model per seed; gate on 3 PANDA slides only
DRY_RUN_SEEDS = (42, 43, 44)    # dry run: one fold model per listed seed
DRY_RUN_EXP = 'SpatialMultRetNet_bestHP'   # coordinate-using configuration: exercises the float32 coordinate path
DRY_RUN_SLIDES = 2              # dry run: TCGA slides per cohort (DX, TS)
DRY_GATE_SLIDES = 3             # dry run: PANDA slides per gate check
RERUN_CKPT_GATE = False         # the gate re-uses earlier PASS rows (same checkpoint size + mtime) unless True
# -------------------------------------------------------------------------------------------------------------------
DRIVE = os.environ.get('R1_DRIVE', '/content/drive/MyDrive')       # R1_DRIVE: local test only (G:/My Drive)
R1_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R1'
OUT = os.environ.get('R1_OUT') or (f'{R1_ROOT}/dryrun/tcga_uni_nested' if DRY_RUN else f'{R1_ROOT}/tcga_uni_nested')
GATES, PARTS, PROGRESS = f'{OUT}/gates', f'{OUT}/per_fold_probs_parts', f'{OUT}/progress'
NOTEBOOK_NAME = 'R1_08_tcga_uni_nested'
# inputs (read only)
NESTED_ROOT = R1_ROOT                                              # seed{S}_nested/UNI/{checkpoints,predictions} (R1_02n)
PANDA_FEAT_DIR = f'{DRIVE}/UNI_features'                           # PANDA UNI v1 features (.pt), the R1_02n training input
TCGA_FEAT = {'DX': f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x',          # 426 DX cancer slides (R1_01 FEAT_DIRS)
             'TS': f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign'}   # 118 TS benign slides
LABELS_DX = f'{DRIVE}/TCGA_PRAD/labels.csv'
LABELS_TS = f'{DRIVE}/TCGA_PRAD/labels_benign.csv'
R1_01_CSV = f'{R1_ROOT}/tcga_uni_all6/per_fold_probs.csv'          # slide ids must be identical to R1_01's
ENC, FS_OURS = 'UNI', 'uni_v1_ours'
N_DX, N_TS, N_MODELS_EXPECTED = 426, 118, 90
CKPT_GATE = {'max_abs_dqwk': 1e-3, 'min_agreement': 0.99}   # same thresholds as R1_05 (all 115 UNI2-h models passed them on 2 Nov)
GATE_VARIANTS = ['r1_02n_eval', 'fp32']     # tried in order until one reproduces the recorded fold
INFER_PRECISION = 'fp32'                    # TCGA forward = R1_01 (fp32, no autocast)
FLUSH_EVERY, LOAD_WORKERS, PANDA_WORKERS = 50, 4, 8
# UNI v1 (v20 UNI cell 6); build_model() also sets input_dim per call -- this line only makes the factory test print UNI v1
CONFIG.update({'input_dim': 1024, 'encoder_name': 'UNI', 'file_ext': '.pt'})

for _d in (OUT, GATES, PARTS, PROGRESS):
    ensure_r1_dir(_d)
dx_labels = _with_drive_retry(lambda: pd.read_csv(LABELS_DX), 'labels.csv')
ts_labels = _with_drive_retry(lambda: pd.read_csv(LABELS_TS), 'labels_benign.csv')
DX_IDS, TS_IDS = sorted(dx_labels['slide_id']), sorted(ts_labels['slide_id'])
assert len(DX_IDS) == N_DX and dx_labels['slide_id'].is_unique, f'labels.csv: {len(DX_IDS)} rows'
assert len(TS_IDS) == N_TS and ts_labels['slide_id'].is_unique, f'labels_benign.csv: {len(TS_IDS)} rows'
assert (ts_labels['isup_grade'] == 0).all(), 'labels_benign.csv: every benign slide must have ISUP 0'
if DRY_RUN:
    print('*' * 100 + '\nDRY_RUN = True: 2 slides per cohort x 1 fold model per seed; gate on 3 PANDA slides only; output '
          f'{OUT}\n' + '*' * 100)
print(f'Output: {OUT}')
"""

CELL_STEP1_08 = r"""
# ---- Step 1: discovery of the nested UNI v1 fold models (R1_05 discover_model_entries; v20 checkpoints not used) ----
_all, NOTES = discover_model_entries(ENC, f'{OUT}/__no_v20__', NESTED_ROOT)
ENTRIES_ALL = [e for e in _all if e['protocol'] == 'nested']
for _n in NOTES:
    print('NOTE:', _n)
for _s in sorted({e['seed'] for e in ENTRIES_ALL}):
    _g = [e for e in ENTRIES_ALL if e['seed'] == _s]
    print(f"seed {_s}: {len(_g)} fold models, {sorted({e['exp'] for e in _g})}")
_cells = {(e['seed'], e['exp']): sorted(x['fold'] for x in ENTRIES_ALL if (x['seed'], x['exp']) == (e['seed'], e['exp']))
          for e in ENTRIES_ALL}
assert len(ENTRIES_ALL) == N_MODELS_EXPECTED, (f'GATE FAILED: {len(ENTRIES_ALL)} nested UNI v1 fold models found, expected '
                                               f'{N_MODELS_EXPECTED} (3 seeds x 6 configurations x 5 folds); notes: {NOTES}')
assert {s for s, _ in _cells} == {42, 43, 44} and len(_cells) == 18 and all(f == [0, 1, 2, 3, 4] for f in _cells.values()), _cells
if DRY_RUN:
    ENTRIES = [next(e for e in ENTRIES_ALL if e['seed'] == s and e['exp'] == DRY_RUN_EXP and e['fold'] == 0)
               for s in DRY_RUN_SEEDS]
else:
    ENTRIES = list(ENTRIES_ALL)
print(f'All {len(ENTRIES_ALL)} nested UNI v1 fold models found; this run uses {len(ENTRIES)}.')
"""

CELL_STEP2_08 = r"""
# ---- Step 2: checkpoint-reproduction gate on the PANDA UNI v1 features (must PASS before any TCGA inference) ----
GATE_JSON = f'{GATES}/checkpoint_reproduction.json'
FP16_MAX = 65504.0


def load_panda_bag(sid):
    # RAM cache = the R1_02n GPU packing: features rounded to float16 (cell 19), coordinates exact float32 (cell 19b)
    f_, c_, _ = _with_drive_retry(lambda: read_feature_file(f'{PANDA_FEAT_DIR}/{sid}.pt'), sid)
    return sid, torch.from_numpy(f_).half(), torch.from_numpy(np.ascontiguousarray(c_, dtype=np.float32))


def eval_logits(model, x16, c32, temp, variant):
    # 'r1_02n_eval' = nested_training._evaluate: fp16-rounded features cast to float32, AMP autocast on CUDA, coordinates
    # only for needs_coords models, float32 recomputation of a slide whose AMP output is not finite.  'fp32' = no autocast.
    assert c32.dtype == torch.float32, 'coordinates must be float32 (never float16)'
    x, c = x16.to(device).float(), c32.to(device)
    amp = variant == 'r1_02n_eval' and device.type == 'cuda'
    fwd = (lambda: model(x, c, temp)) if model.needs_coords else (lambda: model(x, temperature=temp))
    fb = False
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            out = fwd()
        if amp and not bool(torch.isfinite(out).all()):
            out, fb = fwd(), True
    return out.float().reshape(-1), fb


def run_checkpoint_gate(entries):
    prev = json.load(open(GATE_JSON)) if os.path.exists(GATE_JSON) else {}
    results = prev.get('results', {})
    todo = [e for e in entries if RERUN_CKPT_GATE or DRY_RUN or not (
        entry_key(e) in results and results[entry_key(e)].get('pass') and results[entry_key(e)].get('fingerprint') == fingerprint(e['ckpt']))]
    print(f'{len(entries) - len(todo)} fold models re-used from an earlier PASS; {len(todo)} to evaluate')
    if DRY_RUN:
        print('!' * 100 + f'\nDRY_RUN: full gate skipped -- each model is checked on its first {DRY_GATE_SLIDES} PANDA outer-fold '
              'slides only (agreement reported, not asserted)\n' + '!' * 100)
    for k in sorted({e['fold'] for e in todo}):
        fe = [e for e in todo if e['fold'] == k]
        recs = {entry_key(e): _with_drive_retry(lambda: json.load(open(e['pred'])), e['pred']) for e in fe}
        id_sets = {tuple(sorted(r['slide_ids'])) for r in recs.values()}
        assert len(id_sets) == 1, f'fold {k}: the fold models were evaluated on different PANDA slide sets'
        ids = sorted(id_sets.pop())
        if DRY_RUN:
            ids = sorted({s for r in recs.values() for s in r['slide_ids'][:DRY_GATE_SLIDES]})
        bags = {}
        with concurrent.futures.ThreadPoolExecutor(PANDA_WORKERS) as ex:
            for sid, f_, c_ in tqdm(ex.map(load_panda_bag, ids), total=len(ids), desc=f'fold {k}: PANDA UNI v1 features'):
                bags[sid] = (f_, c_)
        sid_max = max(bags, key=lambda s: float(bags[s][1].abs().max()) if bags[s][1].numel() else 0.0)
        cmax = float(bags[sid_max][1].abs().max())
        print(f'fold {k}: {len(bags)} slides in RAM (features float16, coordinates {bags[sid_max][1].dtype}); largest '
              f'coordinate {cmax:,.0f} px on {sid_max} ({"above" if cmax > FP16_MAX else "below"} the float16 limit)')
        for e in fe:
            rec = recs[entry_key(e)]
            model, temp, hp = load_entry_model(e, ENCODER_DIM[ENC])
            coords_check = None
            if model.needs_coords:      # forward check on the largest-coordinate slide, right after packing
                lg, fb = eval_logits(model, bags[sid_max][0], bags[sid_max][1], temp, GATE_VARIANTS[0])
                assert bool(torch.isfinite(lg).all()), f'{entry_key(e)}: non-finite logits on {sid_max} (max coordinate {cmax})'
                coords_check = {'slide': sid_max, 'max_coordinate': cmax, 'finite': True, 'fp32_fallback': fb}
            use = [s for s in rec['slide_ids'] if s in bags]
            pos = {s: i for i, s in enumerate(rec['slide_ids'])}
            y = np.asarray([rec['labels'][pos[s]] for s in use]).astype(int)
            rec_pred = np.asarray([rec['predictions'][pos[s]] for s in use]).astype(int)
            rec_prob = np.asarray([rec['probs'][pos[s]] for s in use], dtype=np.float64)
            q_rec = qwk_v20(y, rec_pred)
            q_rec_file = rec.get('outer_qwk_at_selected')
            if not DRY_RUN:
                assert abs(q_rec - float(q_rec_file)) < 1e-9, f'{entry_key(e)}: recorded predictions {q_rec} != outer_qwk_at_selected {q_rec_file}'
            tried, chosen = {}, None
            for variant in GATE_VARIANTS:
                outs = [eval_logits(model, bags[s][0], bags[s][1], temp, variant) for s in use]
                P = np.stack([F.softmax(o, dim=-1).cpu().numpy() for o, _ in outs]).astype(np.float64)
                preds = P.argmax(1)
                agree, q_new = float((preds == rec_pred).mean()), qwk_v20(y, preds)
                finite = bool(np.isfinite(P).all())
                ok = (finite and abs(q_new - q_rec) <= CKPT_GATE['max_abs_dqwk'] and agree >= CKPT_GATE['min_agreement']
                      if not DRY_RUN else finite)
                tried[variant] = {'qwk_recomputed': q_new, 'agreement': agree, 'abs_dqwk': abs(q_new - q_rec),
                                  'max_abs_prob_diff': float(np.abs(P - rec_prob).max()), 'finite': finite,
                                  'n_fp32_fallback': int(sum(fb for _, fb in outs)), 'pass': bool(ok)}
                if ok:
                    chosen = variant
                    break
            results[entry_key(e)] = {'protocol': e['protocol'], 'seed': e['seed'], 'exp': e['exp'], 'fold': k, 'ckpt': e['ckpt'],
                                     'fingerprint': fingerprint(e['ckpt']), 'n_slides': len(use), 'dry_run': bool(DRY_RUN),
                                     'qwk_recorded_predictions': q_rec, 'qwk_recorded_file': q_rec_file,
                                     'recorded_n_fp32_fallback': rec.get('n_fp32_fallback_outer_selected'),
                                     'selected_epoch': rec.get('selected_epoch'), 'attention_temperature': temp,
                                     'gamma_values': hp.get('gamma_values'), 'coords_check': coords_check,
                                     'tried': tried, 'variant': chosen, 'pass': chosen is not None, 'utc': now_utc()}
            t = tried[chosen or GATE_VARIANTS[-1]]
            print(f"{entry_key(e):42s} recorded {q_rec:.4f} | recomputed {t['qwk_recomputed']:.4f} | agreement "
                  f"{t['agreement']:.4f} | max |dp| {t['max_abs_prob_diff']:.2e} | {chosen or 'FAIL'}")
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        del bags
        gc.collect()
        json_dump({'results': results, 'thresholds': CKPT_GATE, 'variants': GATE_VARIANTS}, GATE_JSON)
    cur = {entry_key(e): results[entry_key(e)] for e in entries}
    failed = [k_ for k_, r in cur.items() if not r['pass']]
    json_dump({'results': results, 'current_entries': sorted(cur), 'PASS': bool(cur) and not failed, 'failed': failed,
               'dry_run': bool(DRY_RUN), 'thresholds': CKPT_GATE, 'variants': GATE_VARIANTS, 'utc': now_utc()}, GATE_JSON)
    assert cur, 'no nested UNI v1 checkpoints found'
    assert not failed, (f'GATE FAILED (checkpoint reproduction) for {failed}: no TCGA inference; see {GATE_JSON}')
    if DRY_RUN:
        print(f'DRY_RUN: subset check done for {len(cur)} models (finite outputs); the full gate runs with DRY_RUN = False')
    else:
        print(f"GATE PASSED: all {len(cur)} nested UNI v1 fold models reproduce their recorded PANDA outer-fold QWK "
              f"(abs dQWK <= {CKPT_GATE['max_abs_dqwk']}, argmax agreement >= {CKPT_GATE['min_agreement']})")
    return cur


CKPT_RESULTS = run_checkpoint_gate(ENTRIES)
MODELS = load_models(ENTRIES, ENCODER_DIM[ENC])
print(f'{len(MODELS)} fold models on {device}')
"""

CELL_STEP3_08 = r"""
# ---- Step 3: TCGA-PRAD inference, cached UNI v1 features (R1_01 forward: fp32, no autocast, float32 coordinates) ----
_r101 = _with_drive_retry(lambda: pd.read_csv(R1_01_CSV, usecols=['slide_id', 'cohort']), 'R1_01 per_fold_probs.csv')
R101_IDS = {'DX': set(_r101.loc[_r101['cohort'] == 'cancer', 'slide_id']), 'TS': set(_r101.loc[_r101['cohort'] == 'benign', 'slide_id'])}
del _r101
assert R101_IDS['DX'] == set(DX_IDS) and R101_IDS['TS'] == set(TS_IDS), 'GATE FAILED: TCGA slide ids differ from R1_01'
print(f"TCGA slide ids identical to R1_01: {len(R101_IDS['DX'])} DX + {len(R101_IDS['TS'])} TS")

ITEMS = ([(r.slide_id, int(r.isup_grade), 'DX') for r in dx_labels.sort_values('slide_id').itertuples()]
         + [(r.slide_id, 0, 'TS') for r in ts_labels.sort_values('slide_id').itertuples()])
if DRY_RUN:
    ITEMS = [it for it in ITEMS if it[2] == 'DX'][:DRY_RUN_SLIDES] + [it for it in ITEMS if it[2] == 'TS'][:DRY_RUN_SLIDES]


def part_path(e):
    return f"{PARTS}/nested__seed{e['seed']}__{e['exp']}__fold{e['fold']}.csv"


PARTS_BY = {entry_key(e): PartFile(part_path(e), INFER_COLS, INFER_KEY) for e, _, _ in MODELS}


def base_row(sid, label, cohort):
    return {'slide_id': sid, 'label': int(label), 'cohort': cohort, 'feature_source': FS_OURS, 'encoder': ENC}


def row_for(e, base):
    return dict(base, protocol=e['protocol'], seed=int(e['seed']), exp=e['exp'], fold=int(e['fold']))


def slide_done(it):
    b = base_row(*it)
    return all(PARTS_BY[entry_key(e)].has(row_for(e, b)) for e, _, _ in MODELS)


def load_tcga(it):
    sid, _, cohort = it
    f_, c_, _ = _with_drive_retry(lambda: read_feature_file(f'{TCGA_FEAT[cohort]}/{sid}.pt'), sid)
    return f_, np.ascontiguousarray(c_, dtype=np.float32)


def prefetch(items, load_fn, workers=LOAD_WORKERS, window=6):
    import collections, itertools
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(items)
        pending = collections.deque((i, ex.submit(load_fn, i)) for i in itertools.islice(it, window))
        while pending:
            item, fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(load_fn, nxt)))
            yield item, fut.result()


def flush_all(n_done):
    for p in PARTS_BY.values():
        p.flush()
    json_dump({'n_slides_done_this_session': n_done, 'n_slides_total': len(ITEMS), 'utc': now_utc()},
              f'{PROGRESS}/inference_progress.json')


TODO = [it for it in ITEMS if not slide_done(it)]
print(f'{len(ITEMS) - len(TODO)} of {len(ITEMS)} slides already complete for all {len(MODELS)} models; {len(TODO)} to run')
_t0, _n, _max_c = time.time(), 0, 0.0
for it, (feats, coords) in tqdm(prefetch(TODO, load_tcga), total=len(TODO), desc='TCGA slides'):
    sid, label, cohort = it
    assert coords.dtype == np.float32
    _max_c = max(_max_c, float(np.abs(coords).max()) if coords.size else 0.0)
    x = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).to(device)
    c = torch.from_numpy(coords).to(device)
    b = dict(base_row(sid, label, cohort), n_patches=int(feats.shape[0]))
    for e, m, temp in MODELS:
        r = row_for(e, b)
        part = PARTS_BY[entry_key(e)]
        if part.has(r):
            continue
        if x.is_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        p = model_probs(m, x, c, temp, INFER_PRECISION)
        if x.is_cuda:
            torch.cuda.synchronize()
        r['ms'] = round((time.perf_counter() - t1) * 1000, 3)
        p = p.cpu().numpy().astype(np.float64)
        assert np.isfinite(p).all() and abs(p.sum() - 1.0) < 1e-4, f'{entry_key(e)} {sid}: probabilities {p}'
        r.update({PROB_COLS[i]: float(p[i]) for i in range(N_CLASSES)})
        part.add(r)
    del x, c, feats, coords
    _n += 1
    if _n % FLUSH_EVERY == 0:
        flush_all(_n)
flush_all(_n)
print(f'{_n} slides run in {(time.time() - _t0) / 60:.1f} min; largest TCGA coordinate this session {_max_c:,.0f} px '
      f'(float32, finite outputs asserted per row)')
"""

CELL_STEP4_08 = r"""
# ---- Step 4: merge + hard gates + summary ----
ALL = merge_part_files([part_path(e) for e, _, _ in MODELS], INFER_KEY)
_keys = {entry_key(e) for e, _, _ in MODELS}
ALL = ALL[ALL.apply(lambda r: f"{r['protocol']}|{r['seed']}|{r['exp']}|{r['fold']}" in _keys, axis=1)].reset_index(drop=True)
N_EXPECTED = len(MODELS) * len(ITEMS)
assert len(ALL) == N_EXPECTED, f'GATE FAILED: {len(ALL)} rows, expected {len(MODELS)} x {len(ITEMS)} = {N_EXPECTED}'
if not DRY_RUN:
    assert N_EXPECTED == 48960, N_EXPECTED
_P = ALL[PROB_COLS].to_numpy(dtype=np.float64)
assert np.isfinite(_P).all(), 'GATE FAILED: non-finite probabilities'
assert np.abs(_P.sum(1) - 1.0).max() < 1e-4, f'GATE FAILED: probability rows do not sum to 1 (max dev {np.abs(_P.sum(1) - 1).max()})'
_want = {(s, c) for s, _, c in ITEMS}
for _k, _g in ALL.groupby(['seed', 'exp', 'fold']):
    assert set(zip(_g['slide_id'], _g['cohort'])) == _want and len(_g) == len(ITEMS), f'{_k}: slide set incomplete'
if not DRY_RUN:
    assert set(ALL.loc[ALL['cohort'] == 'DX', 'slide_id']) == R101_IDS['DX'] and \
        set(ALL.loc[ALL['cohort'] == 'TS', 'slide_id']) == R101_IDS['TS'], 'GATE FAILED: slide ids differ from R1_01'
ALL = ALL[INFER_COLS].sort_values(['seed', 'exp', 'fold', 'cohort', 'slide_id']).reset_index(drop=True)
_tmp = f'{OUT}/per_fold_probs.csv.tmp'
ALL.to_csv(_tmp, index=False)
os.replace(_tmp, f'{OUT}/per_fold_probs.csv')
print(f'per_fold_probs.csv: {len(ALL):,} rows = {len(MODELS)} fold models x {len(ITEMS)} slides; finite; rows sum to 1')

print('\nCancer-only DX (426 slides), nested UNI v1: per-fold-model mean/SD and five-fold ensemble QWK, argmax / E[ISUP] at T = 1')
try:
    SUMMARY = summarize_tcga(ALL, 'DX')
    _ts = ALL[ALL['cohort'] == 'TS'].groupby(['seed', 'exp', 'slide_id'])[PROB_COLS].mean()
    _b0 = pd.DataFrame({'benign_isup0_argmax': (decode_argmax(_ts.values) == 0), 'benign_isup0_eisup': (decode_eisup(_ts.values) == 0)},
                       index=_ts.index).groupby(level=['seed', 'exp']).sum().reset_index()
    SUMMARY = SUMMARY.merge(_b0, on=['seed', 'exp'], how='left')
    SUMMARY.to_csv(f'{OUT}/summary_by_seed_exp.csv', index=False)
    print('\nBenign TS slides decoded to ISUP 0 by the five-fold ensemble (of 118):')
    print(_b0.to_string(index=False))
except Exception as _e:          # a 2-slide dry run cannot always form a QWK
    print('summary skipped:', type(_e).__name__, _e)
json_dump({'notebook': NOTEBOOK_NAME, 'dry_run': bool(DRY_RUN), 'versions': VERSIONS, 'gpu': GPU,
           'n_models': len(MODELS), 'n_slides': len(ITEMS), 'n_rows': len(ALL), 'gate_json': GATE_JSON,
           'gate_variants_used': sorted({r['variant'] for r in CKPT_RESULTS.values() if r.get('variant')}),
           'infer_precision': INFER_PRECISION, 'feature_source': FS_OURS, 'tcga_features': TCGA_FEAT,
           'model_sets': sorted({f"{e['seed']}|{e['exp']}" for e, _, _ in MODELS}), 'notes': NOTES,
           'wall_min': (time.time() - T_START) / 60, 'utc': now_utc()},
          f"{OUT}/run_info_{now_utc().replace(':', '')}.json")
print(f'\nDone. Files are in {OUT}')
"""


def build_nb08(root=DEFAULT_ROOT, out_path=None):
    root = Path(root)
    out_path = Path(out_path) if out_path else root / "CLAM-master/final-code/09-nca-revision/R1_08_tcga_uni_nested.ipynb"
    m21, m23, m25 = v20_uni_model_cells(root)
    cells = [
        md(MD_HEADER_08),
        md("## Step 0: setup and configuration"),
        code(CELL_SETUP_08), code(nb5.CELL_HELPERS), code(nb5.CELL_PIPELINE_CONSTANTS), code(CELL_CONFIG_08),
        md("## Model code (verbatim from `CLAM_TR_v20_UNI_Colab.ipynb` cells 21, 23 and 25) and model tools (shared with R1_05)"),
        code(m21), code(m23), code(m25), code(nb5.CELL_MODEL_TOOLS),
        md("## Step 1: discovery of the 90 nested UNI v1 fold models"),
        code(CELL_STEP1_08),
        md("## Step 2: checkpoint-reproduction gate on the PANDA outer folds (must pass before any TCGA inference)"),
        code(CELL_STEP2_08),
        md("## Step 3: TCGA-PRAD inference (426 DX + 118 TS, cached UNI v1 features, 90 fold models)"),
        code(CELL_STEP3_08),
        md("## Step 4: merge, hard gates and summary"),
        code(CELL_STEP4_08),
    ]
    nb5.check_and_write(cells, out_path, gpu="L4")
    print("wrote", out_path, len(cells), "cells")
    return out_path


if __name__ == "__main__":
    build_nb08(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT)
