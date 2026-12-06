"""Build R2_01_coordinate_permutation_and_no_decay.ipynb (NCA revision R2: inference-only check of the spatial decay on
the TRAINED nested models; no training, no feature extraction).

Pre-specified job (papers/NCA 2026/revision_R2/01_decision_and_plan.md, inference-only check of Reviewer 3, concern 9):
  * the three configurations that use coordinates (SpatialMult, SpatialAdd, SpatialMultRetNet), both encoders (UNI v1,
    UNI2-h), the nested runs of seeds 42, 43 and 44 (five fold models each) = 90 fold models, each evaluated on its
    own held-out PANDA fold;
  * arm T: the unchanged forward pass, gated against the stored out-of-fold predictions of the run with the thresholds
    of the R1_05 / R1_08 checkpoint gates (read from those generators below, never typed here);
  * arm P: the coordinate rows permuted among the patches of the slide (features unchanged), five fixed permutations
    per slide, numpy default_rng([20261205, crc32(slide_id), p]);
  * arm N: the decay neutralised inside every spatial head (multiplicative heads: decay matrix of ones; additive head:
    additive term zero), checked against the plain v20 heads loaded with the same weights;
  * secondary: the same three arms on the 426 TCGA-PRAD DX slides for UNI v1 (whole bags), gated against the stored
    R1_08 predictions of the same checkpoints.

The shared cells (helpers, constants, model tools) come from make_nb05_uni2h_tcga.py and the model cells from the v20
UNI v1 notebook (cells 21, 23, 25; identical to the UNI2-h cells, asserted), exactly as R1_08 does.

Usage:   python -P make_nb_r2_01.py [PROJECT_ROOT] [--out NOTEBOOK_PATH]
CPU test of the generated notebook:   python -P test_nb_r2_01.py
"""
import argparse
import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(r"<PROJECT_ROOT>")
NB_NAME = "R2_01_coordinate_permutation_and_no_decay.ipynb"
TOOLS_REL = "CLAM-master/final-code/09-nca-revision/tools"


def find_tools(root):
    """The folder that holds the R1 generators (this folder if the builder was copied next to them)."""
    for cand in (HERE, Path(root) / TOOLS_REL):
        if (cand / "make_nb05_uni2h_tcga.py").exists() and (cand / "make_nb08_uni_nested_tcga.py").exists():
            return cand
    raise SystemExit(f"make_nb05_uni2h_tcga.py / make_nb08_uni_nested_tcga.py not found in {HERE} or {Path(root) / TOOLS_REL}")


# =====================================================================================================================
# CELLS
# =====================================================================================================================

MD_HEADER = r"""
# NCA revision R2-01: coordinate permutation and decay switched off at inference (trained models, no training)

**Why.** Reviewer 3 (concern 9) points out that with distances normalised to [0, 1] and gamma between 0.88 and 0.995 the decay factor is at least 0.88 everywhere, that the 128 selected patches are chosen by attention and are not contiguous, and that there is no ablation with shuffled coordinates or a no-decay control. This notebook runs both controls on the TRAINED models, at inference only.

**Scope (pre-specified).** The three configurations that use coordinates (SpatialMult, SpatialAdd, SpatialMultRetNet), both encoders (UNI v1, UNI2-h) and the nested runs of seeds 42, 43 and 44 with five fold models each: 2 x 3 x 3 x 5 = 90 fold models, each evaluated on its own held-out PANDA fold (all 9,128 slides per encoder, configuration and seed). Secondary: the same arms on the 426 TCGA-PRAD cancer (DX) slides for UNI v1 (whole bags, the 45 UNI v1 fold models).

**The three arms.**
- **T, true coordinates:** the unchanged forward pass with the selected-epoch weights and the attention temperature stored in each checkpoint. **Gate:** arm T must reproduce the stored out-of-fold predictions of the run, with the thresholds of the R1_05 and R1_08 checkpoint gates (recomputed QWK within 1e-3 of the recorded one and argmax agreement of at least 0.99). A fold model that fails the gate is stopped and recorded; arms P and N are not run for it.
- **P, permuted coordinates:** the coordinate rows are permuted among the patches of the slide before the forward pass, the features stay unchanged; five fixed permutations per slide, `numpy.random.default_rng([20261205, zlib.crc32(slide_id.encode()), p]).permutation(n)` for p = 0 to 4.
- **N, decay switched off:** inside every spatial head the decay matrix is replaced by ones (multiplicative heads of SpatialMult and SpatialMultRetNet) or the additive term log(D + 1e-6) by zeros (additive heads of SpatialAdd). A spatial head then computes softmax(QK^T / sqrt(d_h)) V, the plain head of RetNet. This is checked on synthetic inputs against the plain v20 heads loaded with the same weights (start-up check, and again for every fold model).

**Stored per (encoder, configuration, seed, fold, slide, arm, permutation):** the six class probabilities, the argmax grade (the PANDA QWK of the paper) and the expected grade with its rounded value (rule R2 of the paper; for TCGA-PRAD the local analysis applies it to the five-fold ensemble). The summaries (QWK per arm, fold-aligned paired differences, share of changed grades, change of the expected grade) are computed by the local analysis script from these files.

**How to run.** Runtime -> Change runtime type -> **L4 GPU + High-RAM**. Run all. Leave `DRY_RUN = False`. (`DRY_RUN = True` runs one fold model, UNI v1 SpatialMultRetNet seed 42 fold 0, on 6 PANDA and 3 TCGA slides, checks the UNI2-h feature reader on 2 slides and writes to `revision_R2/dryrun/`; about 5 to 10 min.) If Colab disconnects or a cell stops with `OSError: [Errno 107]`, open the same notebook and Run all: finished fold models and finished TCGA slides are skipped.

**Expected time (estimate, L4 + High-RAM):** about 2 to 3 h in total. PANDA UNI v1 about 40 to 50 min (9,128 feature files, 17 GB, read once; 45 fold models x 7 forward passes per slide), PANDA UNI2-h about 45 to 100 min (31 GB of .h5 files; the reading of the next fold overlaps with the computation of the current one), TCGA-PRAD about 25 to 40 min (426 large bags read once, 45 fold models x 7 forward passes). The notebook prints the measured time per fold model and the remaining time.

**Writes only to** `CLAM_TR_Results/revision_R2/r2_01_coord_perm_nodecay/`. Builder: `make_nb_r2_01.py`; CPU test: `test_nb_r2_01.py`; local analysis: `r2_01_analysis.py`.
"""

CELL_SETUP = r"""
# ---- Step 0: setup (Drive, packages, versions, GPU) ----
import subprocess, sys, os, time, json, platform, shutil
T_START = time.time()
try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:                       # local CPU test: the Drive paths come from R2_DRIVE and R2_OUT
    IN_COLAB = False
if IN_COLAB:
    drive.mount('/content/drive')
# No Hugging Face token is needed: this notebook downloads nothing (features, checkpoints and predictions are on Drive).

import numpy as np, pandas as pd, sklearn, scipy, h5py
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
try:
    _TF32 = bool(torch.backends.cuda.matmul.allow_tf32)
except Exception:
    _TF32 = None
VERSIONS = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'scipy': scipy.__version__,
            'h5py': h5py.__version__, 'gpu': GPU, 'vram_gb': round(VRAM_GB, 1), 'ram_gb': round(RAM_GB, 1),
            'cpus': os.cpu_count(), 'in_colab': IN_COLAB, 'matmul_allow_tf32': _TF32}
print(json.dumps(VERSIONS, indent=1))
if IN_COLAB and device.type != 'cuda':
    print('WARNING: no GPU. Runtime -> Change runtime type -> L4 GPU + High-RAM, then Run all again.')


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
# SETTINGS -- the only setting you ever change is DRY_RUN ----------------------------------------------------------
DRY_RUN = False                 # True = one fold model (UNI v1, SpatialMultRetNet, seed 42, fold 0) on 6 PANDA and 3 TCGA
                                #        slides + UNI2-h feature-reader check on 2 slides; writes to revision_R2/dryrun/
# -------------------------------------------------------------------------------------------------------------------
DRY_RUN_MODEL = ('UNI', 'SpatialMultRetNet_bestHP', 42, 0)        # (encoder, configuration, seed, fold)
DRY_RUN_PANDA_SLIDES, DRY_RUN_TCGA_SLIDES, DRY_RUN_H5_SLIDES = 6, 3, 2
DRIVE = os.environ.get('R2_DRIVE', '/content/drive/MyDrive')         # R2_DRIVE / R2_OUT: local CPU test only
R1_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R1'
R2_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R2'
OUT = os.environ.get('R2_OUT') or (f'{R2_ROOT}/dryrun/r2_01_coord_perm_nodecay' if DRY_RUN else f'{R2_ROOT}/r2_01_coord_perm_nodecay')
RECORDS, PANDA_OUT, CHECKS = f'{OUT}/records', f'{OUT}/panda', f'{OUT}/checks'
TCGA_DIR = f'{OUT}/tcga'
TCGA_PARTS, TCGA_RECORDS = f'{TCGA_DIR}/parts', f'{TCGA_DIR}/records'
NOTEBOOK_NAME = 'R2_01_coordinate_permutation_and_no_decay'
# inputs (read only)
NESTED_ROOT = R1_ROOT                                                 # seed{S}_nested/{encoder}/ checkpoints, predictions, run_info.json (R1_02n)
PANDA_FEAT = {'UNI': (f'{DRIVE}/UNI_features', '.pt'),                # the R1_02n training inputs (v20 cell 6, ENCODERS)
              'UNI2-h': (f'{DRIVE}/UNI_PANDA_Features', '.h5')}
TCGA_FEAT_DX = f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x'          # 426 DX cancer slides, UNI v1 (the R1_01 / R1_08 cache)
LABELS_DX = f'{DRIVE}/TCGA_PRAD/labels.csv'
R1_08_CSV = f'{R1_ROOT}/tcga_uni_nested/per_fold_probs.csv'           # stored TCGA-PRAD predictions of the same checkpoints
R1_08_FS = __R1_08_FS__                                               # feature_source of those rows
# design (pre-specified)
ENCODERS = ('UNI', 'UNI2-h')
SPATIAL_EXPS = ['SpatialMult_bestHP', 'SpatialAdd_bestHP', 'SpatialMultRetNet_bestHP']
SEEDS, N_FOLDS = (42, 43, 44), 5
N_PERM, PERM_BASE_SEED = 5, 20261205
N_TCGA_DX = 426
EXPECTED_MODELS_PER_ENCODER = len(SPATIAL_EXPS) * len(SEEDS) * N_FOLDS      # 45
# gate thresholds: those of the R1_05 and R1_08 checkpoint gates, copied from their generators by the builder
CKPT_GATE = __CKPT_GATE__
TCGA_VARIANT = __TCGA_VARIANT__        # the R1_08 TCGA forward (its INFER_PRECISION): float32, no autocast
# loading and writing
PANDA_WORKERS, TCGA_WORKERS, TCGA_WINDOW, FLUSH_EVERY = 8, 4, 6, 25
FP16_MAX = 65504.0
R2_MARKER = '.r2_owner'


def ensure_r2_dir(path):
    # never write into a pre-existing folder that an R2 notebook did not create
    if os.path.isdir(path) and os.listdir(path) and not os.path.exists(os.path.join(path, R2_MARKER)):
        raise RuntimeError(f'{path} exists and was not created by an R2 notebook: refusing to write into it')
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, R2_MARKER), 'a').close()
    return path


for _d in (OUT, RECORDS, PANDA_OUT, CHECKS, TCGA_DIR, TCGA_PARTS, TCGA_RECORDS):
    _with_drive_retry(lambda: ensure_r2_dir(_d), _d)
if DRY_RUN:
    print('*' * 100 + f'\nDRY_RUN = True: one fold model {DRY_RUN_MODEL}, {DRY_RUN_PANDA_SLIDES} PANDA and '
          f'{DRY_RUN_TCGA_SLIDES} TCGA slides; output {OUT}\n' + '*' * 100)
print(f'Output: {OUT}')
print(f'Gate thresholds (R1_05 / R1_08): {CKPT_GATE}; TCGA forward: {TCGA_VARIANT}')
"""

CELL_R2_TOOLS = r"""
# ---- R2_01 tools: the three arms, the decay switch, the non-spatial reference, feature readers, outputs ----
import contextlib, io, zlib, gc, collections, itertools, concurrent.futures

SPATIAL_HEAD_TYPES = (SpatialRetentionHeadMult, SpatialRetentionHeadAdd)
OUT_COLS = ['cohort', 'encoder', 'exp', 'seed', 'fold', 'slide_id', 'label', 'n_patches', 'arm', 'perm', 'variant',
            'fp32_fallback'] + PROB_COLS + ['pred_argmax', 'expected_grade', 'pred_eisup']
OUT_KEY = ['slide_id', 'arm', 'perm']
SPECS_T = [('T', -1)]                                          # (arm, permutation index); -1 = no permutation
SPECS_PN = [('P', p) for p in range(N_PERM)] + [('N', -1)]
SPECS_ALL = SPECS_T + SPECS_PN                                 # 7 forward passes per slide and fold model
# forward variants: name -> (features rounded to float16 first, AMP autocast on CUDA with float32 recomputation of a
# non-finite output). Coordinates are float32 in every variant.
VARIANTS = {'r1_02n_eval': (True, True),       # R1_02n _evaluate with the features packed on the GPU in float16 (R1_08 gate)
            'amp_fp32in_eval': (False, True),  # R1_02n _evaluate with the features kept in CPU RAM in float32
            'fp32': (False, False)}            # R1_01 / R1_08 TCGA forward: float32, no autocast
ARM_N_ATOL = 1e-5                              # tolerance (logits) of the arm-N checks; the values are recorded
STATS = {'panda_models_reused': 0, 'panda_models_run': 0, 'tcga_slides_run': 0}


def load_json(path):
    def _rd():
        with open(path) as f:
            return json.load(f)
    return _with_drive_retry(_rd, path)


def mkey(e):
    # fold-model key WITH the encoder (the R1 entry_key has none: R1_05 and R1_08 each ran one encoder)
    return f"{e['encoder']}|{e['exp']}|seed{e['seed']}|fold{e['fold']}"


def perm_indices(slide_id, n, p):
    '''Pre-specified arm-P rule: permutation p (0 to 4) of the n coordinate rows of a slide.'''
    rng = np.random.default_rng([PERM_BASE_SEED, zlib.crc32(str(slide_id).encode()), int(p)])
    return rng.permutation(int(n))


# ---------- decay switch (arm N) ----------
def _mult_head_forward(self, x, coords, decay_on=True):
    # SpatialRetentionHeadMult.forward of v20 cell 21, line for line; decay_on=False: the decay matrix D is all ones
    Q, K, V = self.W_Q(x), self.W_K(x), self.W_V(x)
    diff = coords.unsqueeze(0) - coords.unsqueeze(1)
    distances = torch.norm(diff.float(), dim=-1)
    normalized = distances / (distances.max() + 1e-6)
    D = self.gamma ** normalized if decay_on else torch.ones_like(normalized)
    scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale * D
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V)


def _add_head_forward(self, x, coords, decay_on=True):
    # SpatialRetentionHeadAdd.forward of v20 cell 21, line for line; decay_on=False: the additive term log(D + 1e-6) is zero
    Q, K, V = self.W_Q(x), self.W_K(x), self.W_V(x)
    diff = coords.unsqueeze(0) - coords.unsqueeze(1)
    distances = torch.norm(diff.float(), dim=-1)
    normalized = distances / (distances.max() + 1e-6)
    D = self.gamma ** normalized
    scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
    scores = scores + (torch.log(D + 1e-6) if decay_on else torch.zeros_like(normalized))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V)


def spatial_heads(model):
    return [m for m in model.modules() if isinstance(m, SPATIAL_HEAD_TYPES)]


@contextlib.contextmanager
def head_patch(model, decay_on):
    '''Inside the block every spatial head of `model` runs the copied forward above: decay_on=False is arm N;
    decay_on=True (true decay) is used only to prove that the copy equals the v20 forward. On exit the instance
    attribute is removed, so the v20 class forward is used again.'''
    heads = spatial_heads(model)
    assert heads, 'the model has no spatial head'
    for h in heads:
        fn = _mult_head_forward if isinstance(h, SpatialRetentionHeadMult) else _add_head_forward
        h.forward = (lambda x, coords, _h=h, _fn=fn: _fn(_h, x, coords, decay_on=decay_on))
    try:
        yield len(heads)
    finally:
        for h in heads:
            h.__dict__.pop('forward', None)


def decay_off(model):
    '''Arm N: inside this block the decay of every spatial head of `model` is switched off.'''
    return head_patch(model, decay_on=False)


# ---------- the non-spatial computation that arm N must equal ----------
class PlainRetentionStandalone(nn.Module):
    '''Reference for arm N of SpatialMult and SpatialAdd: the standalone module of v20 cell 21 (eight heads,
    concatenation, output projection; no dropout, norm or residual) built from the plain v20 RetentionHead (no decay,
    no coordinates). It has exactly the parameters of SpatialRetentionMult / SpatialRetentionAdd.'''
    def __init__(self, hidden_dim=512, num_heads=8):
        super().__init__()
        self.heads = nn.ModuleList([RetentionHead(hidden_dim, num_heads) for _ in range(num_heads)])
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        return self.output_proj(torch.cat([head(x) for head in self.heads], dim=-1))


def build_nodecay_reference(exp, model, hp, input_dim):
    '''An independent model with the same weights: SpatialMultRetNet -> the v20 RetNet configuration (plain heads and
    the same enhancement block); SpatialMult / SpatialAdd -> DualBranchModel with PlainRetentionStandalone.'''
    if exp.startswith('SpatialMultRetNet'):
        ref, _ = build_model('RetNet_bestHP', input_dim, hp)
    elif exp.startswith('SpatialMult_') or exp.startswith('SpatialAdd'):
        ref = DualBranchModel(input_dim, CONFIG['hidden_dim'], CONFIG['n_classes'], hp['dropout'], CONFIG['K'],
                              retention_module=PlainRetentionStandalone(CONFIG['hidden_dim'], CONFIG['num_heads']),
                              needs_coords=False)
    else:
        raise ValueError(f'no non-spatial reference for {exp}')
    ref.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()}, strict=True)
    return ref.to(device).eval()


def arm_n_check(model, exp, hp, temp, input_dim, n=300, seed=PERM_BASE_SEED):
    '''Synthetic bag (random features; coordinates up to 100,000 px in float32), float32 forward without autocast:
    (a) the copied head forward with the true decay equals the v20 forward; (b) arm N equals the non-spatial reference
    with the same weights; (c) arm N does not depend on the coordinates; (d) after the block the v20 forward is back.'''
    g = torch.Generator().manual_seed(int(seed))
    x = torch.randn(n, input_dim, generator=g).to(device)
    c = (torch.rand(n, 2, generator=g) * 100000.0).float().to(device)
    perm = torch.randperm(n, generator=g).to(device)
    ref = build_nodecay_reference(exp, model, hp, input_dim)
    with torch.no_grad():
        t0 = model(x, c, temp).float()
        with head_patch(model, decay_on=True):
            t_copy = model(x, c, temp).float()
        with decay_off(model):
            n0 = model(x, c, temp).float()
            n_perm = model(x, c[perm], temp).float()
        t1 = model(x, c, temp).float()
        r = ref(x, temperature=temp).float()
        t_perm = model(x, c[perm], temp).float()
    dmax = lambda a, b: float((a - b).abs().max())
    out = {'n_patches': n, 'n_spatial_heads': len(spatial_heads(model)),
           'copy_vs_v20': dmax(t_copy, t0), 'restored_vs_v20': dmax(t1, t0), 'armN_vs_reference': dmax(n0, r),
           'armN_perm_vs_armN': dmax(n_perm, n0), 'armT_vs_armN': dmax(t0, n0), 'armT_perm_vs_armT': dmax(t_perm, t0),
           'finite': bool(torch.isfinite(torch.stack([t0, t_copy, n0, n_perm, t1, r, t_perm])).all())}
    req = ('copy_vs_v20', 'restored_vs_v20', 'armN_vs_reference', 'armN_perm_vs_armN')
    out['bitwise'] = {k: out[k] == 0.0 for k in req}
    out['pass'] = bool(out['finite'] and all(out[k] <= ARM_N_ATOL for k in req))
    del ref
    return out


# ---------- forward passes ----------
def to_device_inputs(feats, coords, variant):
    x = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).to(device)
    if VARIANTS[variant][0]:
        x = x.half().float()            # the R1_02n GPU packing stored the features in float16
    c = torch.from_numpy(np.ascontiguousarray(coords, dtype=np.float32)).to(device)
    assert c.dtype == torch.float32, 'coordinates must stay float32 (float16 turns values above 65,504 into inf)'
    return x, c


def _logits(model, x, c, temp, autocast):
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16, enabled=autocast):
            out = model(x, c, temp) if model.needs_coords else model(x, temperature=temp)
    return out.float().reshape(-1)


def run_arms(model, x, c, temp, variant, specs, perms):
    '''Forward passes of one slide for the arms in `specs` [(arm, p)], perms = {p: index tensor}. Returns the softmax
    probabilities (len(specs) x 6, float64) and a float32-fallback flag per arm. AMP variants: an output that is not
    finite is recomputed in float32 (the R1_02n _evaluate rule). Raises if a probability is still not finite.'''
    amp_variant = VARIANTS[variant][1]
    autocast = amp_variant and x.is_cuda

    def one(arm, p, use_autocast):
        cc = c[perms[p]] if arm == 'P' else c
        if arm == 'N':
            with decay_off(model):
                return _logits(model, x, cc, temp, use_autocast)
        return _logits(model, x, cc, temp, use_autocast)

    L = torch.stack([one(a, p, autocast) for a, p in specs])
    fb = np.zeros(len(specs), dtype=bool)
    if amp_variant:
        for i in (~torch.isfinite(L).all(dim=1)).nonzero().flatten().tolist():
            L[i] = one(*specs[i], False)
            fb[i] = True
    P = F.softmax(L, dim=-1).double().cpu().numpy()
    if not np.isfinite(P).all():
        raise FloatingPointError(f'non-finite probabilities for arms {specs} (variant {variant}); stopping')
    return P, fb


def make_rows(base, specs, P, fb, variant):
    A, E, D = decode_argmax(P), expected_isup(P), decode_eisup(P)
    rows = []
    for i, (arm, p) in enumerate(specs):
        r = dict(base, arm=arm, perm=int(p), variant=variant, fp32_fallback=int(fb[i]))
        r.update({PROB_COLS[j]: float(P[i, j]) for j in range(N_CLASSES)})
        r.update(pred_argmax=int(A[i]), expected_grade=float(E[i]), pred_eisup=int(D[i]))
        rows.append(r)
    return rows


def load_model_meta(e, input_dim):
    '''Selected-epoch weights of a nested run (model_state_dict of *_selected.pt) with the run's own hp dict
    (attention temperature, gamma bank, dropout): the steps of load_entry_model above plus the checkpoint metadata.'''
    def _ld():
        return torch.load(e['ckpt'], map_location='cpu', weights_only=False)
    ck = _with_drive_retry(_ld, e['ckpt'])
    state = ck.get(e['state_key']) if isinstance(ck, dict) else None
    assert state is not None, f"{e['ckpt']}: key {e['state_key']} missing"
    hp_over = ck.get('hp') if isinstance(ck.get('hp'), dict) else None
    model, hp = build_model(e['exp'], input_dim, hp_over)
    n = sum(p.numel() for p in model.parameters())
    n_exp = EXPECTED_PARAMS[e['encoder']][e['agg']]
    assert n == n_exp, f"{e['exp']} ({e['encoder']}): {n:,} parameters, expected {n_exp:,}"
    model.load_state_dict(state, strict=True)
    meta = {k: ck.get(k) for k in ('selected_epoch', 'seed', 'fold', 'exp_name')}
    meta.update(hp_in_checkpoint=hp_over is not None, n_params=int(n))
    del ck, state
    return model.to(device).eval(), float(hp['attention_temperature']), hp, meta


# ---------- feature readers and outputs ----------
def read_h5_via_bytes(path):
    '''The arrays of read_feature_file(path) for a provider .h5 file, but the file is first read into memory with one
    plain read, so parallel threads are not serialised by the h5py lock during the slow Drive read. Checked against
    read_feature_file on the first slides of every run (h5_reader_check).'''
    with open(path, 'rb') as fh:
        buf = io.BytesIO(fh.read())
    with h5py.File(buf, 'r') as f:
        coords = np.asarray(f['coords'][()])
        feats = np.asarray(f['features'][()], dtype=np.float32)
    if feats.ndim == 3 and feats.shape[0] == 1:
        feats = feats[0]
    if coords.ndim == 3 and coords.shape[0] == 1:
        coords = coords[0]
    coords = np.asarray(coords).reshape(-1, 2)
    assert feats.ndim == 2 and feats.shape[0] == coords.shape[0], (path, feats.shape, coords.shape)
    return feats, coords.astype(np.float32)


def h5_reader_check(ids):
    d, ext = PANDA_FEAT['UNI2-h']
    res = []
    for s in ids:
        p = f'{d}/{s}{ext}'
        a_f, a_c = _with_drive_retry(lambda: read_h5_via_bytes(p), p)
        b_f, b_c, _ = _with_drive_retry(lambda: read_feature_file(p), p)
        res.append({'slide': s, 'shape': list(a_f.shape), 'features_equal': bool(np.array_equal(a_f, b_f)),
                    'coords_equal': bool(np.array_equal(a_c, b_c)), 'coords_dtype': str(a_c.dtype)})
    ok = bool(res) and all(r['features_equal'] and r['coords_equal'] for r in res)
    json_dump({'pass': ok, 'slides': res, 'utc': now_utc()}, f'{CHECKS}/h5_reader_check.json')
    assert ok, f'UNI2-h feature reader check failed: {res}'
    print(f'UNI2-h feature reader check passed on {len(res)} slides (in-memory read = h5py path read, features and coordinates)')
    return res


def write_csv_gz(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False, compression='gzip')
    os.replace(tmp, path)


def prefetch(items, load_fn, workers, window):
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(items)
        pending = collections.deque((i, ex.submit(load_fn, i)) for i in itertools.islice(it, window))
        while pending:
            item, fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(load_fn, nxt)))
            yield item, fut.result()


print('R2_01 tools defined.')
"""

CELL_STEP1 = r"""
# ---- Step 1: synthetic start-up checks of the arms (random weights, both encoder dimensions, no Drive input) ----
torch.manual_seed(PERM_BASE_SEED)
STARTUP = {}
for _enc in ENCODERS:
    for _exp in SPATIAL_EXPS:
        _m, _hp = build_model(_exp, ENCODER_DIM[_enc])
        _m = _m.to(device).eval()
        _chk = arm_n_check(_m, _exp, _hp, float(_hp['attention_temperature']), ENCODER_DIM[_enc])
        STARTUP[f'{_enc}|{_exp}'] = _chk
        print(f"{_enc:7s} {_exp:26s} heads {_chk['n_spatial_heads']} | copy = v20 {_chk['copy_vs_v20']:.1e} | arm N = plain "
              f"reference {_chk['armN_vs_reference']:.1e} | arm N coordinate-free {_chk['armN_perm_vs_armN']:.1e} | restored "
              f"{_chk['restored_vs_v20']:.1e} | T-N {_chk['armT_vs_armN']:.2e} | {'PASS' if _chk['pass'] else 'FAIL'}")
        assert _chk['pass'], f'start-up arm-N check failed for {_enc} {_exp}: {_chk}'
        del _m
    # a configuration without coordinates ignores the permutation: arm P = arm T
    _m, _hp = build_model('RetNet_bestHP', ENCODER_DIM[_enc])
    _m = _m.to(device).eval()
    _g = torch.Generator().manual_seed(1)
    _n = 300
    _x, _c = to_device_inputs(torch.randn(_n, ENCODER_DIM[_enc], generator=_g).numpy(),
                              (torch.rand(_n, 2, generator=_g) * 100000.0).numpy(), 'fp32')
    _perms = {p: torch.from_numpy(perm_indices('synthetic', _n, p)).to(device) for p in range(N_PERM)}
    _P, _ = run_arms(_m, _x, _c, float(_hp['attention_temperature']), 'fp32', SPECS_T + SPECS_PN[:N_PERM], _perms)
    _d = float(np.abs(_P[1:] - _P[0]).max())
    STARTUP[f'{_enc}|RetNet_bestHP|permutation'] = {'max_abs_prob_diff': _d, 'pass': _d <= 1e-6}
    print(f'{_enc:7s} RetNet_bestHP (no coordinates): permuted coordinates change the probabilities by at most {_d:.1e}')
    assert _d <= 1e-6, f'{_enc}: a model without coordinates changed its output under the permutation ({_d})'
    del _m, _x, _c
json_dump({'checks': STARTUP, 'atol_logits': ARM_N_ATOL, 'device': str(device), 'utc': now_utc()}, f'{CHECKS}/startup_checks.json')
print('Start-up checks passed: arm N = plain heads with the same weights, arm N ignores the coordinates, the switch is '
      'undone on exit, and a model without coordinates is unchanged by the permutation.')
"""

CELL_STEP2 = r"""
# ---- Step 2: discovery of the nested fold models of the three spatial configurations ----
ENTRIES_ALL, NOTES, ENCODERS_RUN = [], [], []
for _enc in ENCODERS:
    _fdir = PANDA_FEAT[_enc][0]
    if not _with_drive_retry(lambda: os.path.isdir(_fdir), _fdir):
        NOTES.append(f'{_enc}: PANDA feature folder {_fdir} not found -> encoder skipped')
        print('NOTE:', NOTES[-1])
        continue
    _found, _notes = discover_model_entries(_enc, f'{OUT}/__no_v20__', NESTED_ROOT)
    _ents = [e for e in _found if e['protocol'] == 'nested' and e['exp'] in SPATIAL_EXPS and e['seed'] in SEEDS]
    NOTES += [n for n in _notes if any(x in n for x in SPATIAL_EXPS)]
    _cells = {}
    for e in _ents:
        _cells.setdefault((e['seed'], e['exp']), []).append(e['fold'])
    for (_s, _x), _f in sorted(_cells.items()):
        print(f'{_enc:7s} seed {_s} {_x:26s} folds {sorted(_f)}')
    if not DRY_RUN:
        assert (len(_ents) == EXPECTED_MODELS_PER_ENCODER and len(_cells) == len(SEEDS) * len(SPATIAL_EXPS)
                and all(sorted(f) == list(range(N_FOLDS)) for f in _cells.values())), (
            f'GATE FAILED: {len(_ents)} nested {_enc} spatial fold models found, expected {EXPECTED_MODELS_PER_ENCODER} '
            f'(3 configurations x 3 seeds x 5 folds); notes: {_notes}')
    ENTRIES_ALL += _ents
    ENCODERS_RUN.append(_enc)
for _n in NOTES:
    print('NOTE:', _n)
assert ENTRIES_ALL, 'no nested spatial fold model found'
if DRY_RUN:
    RUN_ENTRIES = [e for e in ENTRIES_ALL if (e['encoder'], e['exp'], e['seed'], e['fold']) == DRY_RUN_MODEL]
    assert len(RUN_ENTRIES) == 1, f'dry-run model {DRY_RUN_MODEL} not found'
else:
    RUN_ENTRIES = list(ENTRIES_ALL)
_RUN_INFO = {}


def run_info_of(seed, enc):
    # execution path of the R1_02n run (GPU-packed float16 features or CPU-resident float32 features)
    if (seed, enc) not in _RUN_INFO:
        p = f'{NESTED_ROOT}/seed{seed}_nested/{enc}/run_info.json'
        try:
            info = load_json(p)
        except Exception as err:
            info = {'_error': f'{type(err).__name__}: {err}'}
        paths = sorted({s.get('execution_path') for s in info.get('sessions', []) if s.get('execution_path')}
                       | ({info['execution_path']} if info.get('execution_path') else set()))
        _RUN_INFO[(seed, enc)] = {'execution_path': info.get('execution_path'), 'paths_seen': paths,
                                  'coords_dtype': (info.get('path_info') or {}).get('coords_check', {}).get('coords_dtype'),
                                  'error': info.get('_error')}
    return _RUN_INFO[(seed, enc)]


def variant_order(seed, enc):
    # the variant that matches the recorded execution path is tried first; the gate decides
    ri = run_info_of(seed, enc)
    if ri['execution_path'] == 'cpu_resident_sequential_folds':
        return ['amp_fp32in_eval', 'r1_02n_eval', 'fp32']
    return ['r1_02n_eval', 'amp_fp32in_eval', 'fp32']


for _enc in ENCODERS_RUN:
    for _s in SEEDS:
        _ri = run_info_of(_s, _enc)
        print(f"run_info seed {_s} {_enc:7s}: execution path {_ri['execution_path']} (seen {_ri['paths_seen']}); "
              f"gate variants in order {variant_order(_s, _enc)}")
print(f'{len(ENTRIES_ALL)} nested spatial fold models found on {ENCODERS_RUN}; this run uses {len(RUN_ENTRIES)}.')
"""

CELL_STEP3 = r"""
# ---- Step 3: PANDA held-out folds: arm T (gate), then arms P and N, one fold model at a time ----
def panda_rec_path(e):
    return f"{RECORDS}/panda__{e['encoder']}__{e['exp']}__seed{e['seed']}__fold{e['fold']}.json"


def panda_out_path(e):
    return f"{PANDA_OUT}/{e['encoder']}/{e['exp']}_seed{e['seed']}_fold{e['fold']}.csv.gz"


def panda_record(e):
    p = panda_rec_path(e)
    return load_json(p) if os.path.exists(p) else None


def panda_status(e):
    # 'done' or 'gate_failed' for a fold model finished with this checkpoint, else None
    r = panda_record(e)
    if not r or r.get('dry_run') != bool(DRY_RUN) or r.get('fingerprint') != fingerprint(e['ckpt']):
        return None
    if r.get('status') == 'gate_failed' or (r.get('status') == 'done' and os.path.exists(panda_out_path(e))):
        return r['status']
    return None


def read_panda_bag(enc, sid):
    d, ext = PANDA_FEAT[enc]
    p = f'{d}/{sid}{ext}'
    f_, c_ = read_h5_via_bytes(p) if ext == '.h5' else read_feature_file(p)[:2]
    return np.ascontiguousarray(f_, dtype=np.float32), np.ascontiguousarray(c_, dtype=np.float32)


def load_bags(enc, ids):
    t0 = time.time()
    def job(s):
        return s, _with_drive_retry(lambda: read_panda_bag(enc, s), f'{enc} {s}')
    bags = {}
    with concurrent.futures.ThreadPoolExecutor(PANDA_WORKERS) as ex:
        for s, b in ex.map(job, ids):
            bags[s] = b
    gb = sum(f.nbytes + c.nbytes for f, c in bags.values()) / 1e9
    print(f'   [features] {enc}: {len(bags)} slides read in {(time.time() - t0) / 60:.1f} min ({gb:.1f} GB, float32 features, float32 coordinates)')
    return bags


def unit_entries(unit):
    return sorted([e for e in RUN_ENTRIES if (e['encoder'], e['fold']) == unit], key=lambda e: (e['exp'], e['seed']))


def unit_plan(unit):
    todo = [e for e in unit_entries(unit) if panda_status(e) is None]
    recs = {mkey(e): load_json(e['pred']) for e in todo}
    id_sets = {tuple(sorted(r['slide_ids'])) for r in recs.values()}
    assert len(id_sets) == 1, f'{unit}: the fold models were evaluated on different PANDA slide sets'
    ids = sorted(id_sets.pop())
    if DRY_RUN:
        ids = list(recs[mkey(todo[0])]['slide_ids'][:DRY_RUN_PANDA_SLIDES])
    return todo, recs, ids


def panda_gate(model, temp, bags, ids, rec, variant):
    # arm T on every slide of the held-out fold, compared with the stored out-of-fold predictions of the run
    pos = {s: i for i, s in enumerate(rec['slide_ids'])}
    y = np.asarray([rec['labels'][pos[s]] for s in ids]).astype(int)
    rec_pred = np.asarray([rec['predictions'][pos[s]] for s in ids]).astype(int)
    rec_prob = np.asarray([rec['probs'][pos[s]] for s in ids], dtype=np.float64)
    PT, FB = np.zeros((len(ids), N_CLASSES)), np.zeros(len(ids), dtype=bool)
    for i, s in enumerate(ids):
        x, c = to_device_inputs(*bags[s], variant)
        P, fb = run_arms(model, x, c, temp, variant, SPECS_T, {})
        PT[i], FB[i] = P[0], fb[0]
    preds = PT.argmax(1)
    q_rec, q_new = qwk_v20(y, rec_pred), qwk_v20(y, preds)
    st = {'n_slides': len(ids), 'qwk_recorded_predictions': q_rec, 'qwk_recomputed': q_new, 'abs_dqwk': abs(q_new - q_rec),
          'agreement': float((preds == rec_pred).mean()), 'max_abs_prob_diff': float(np.abs(PT - rec_prob).max()),
          'eisup_agreement': float((decode_eisup(PT) == decode_eisup(rec_prob)).mean()),
          'n_fp32_fallback': int(FB.sum()), 'finite': bool(np.isfinite(PT).all())}
    ok = (st['finite'] and st['abs_dqwk'] <= CKPT_GATE['max_abs_dqwk'] and st['agreement'] >= CKPT_GATE['min_agreement']
          if not DRY_RUN else st['finite'])
    st['pass'] = bool(ok)
    return st, PT, FB, y


def process_panda_model(e, rec, ids, bags):
    t0 = time.time()
    enc = e['encoder']
    model, temp, hp, meta = load_model_meta(e, ENCODER_DIM[enc])
    # the selected-epoch weights and the settings of the run (checkpoint metadata against the stored prediction file)
    assert meta['hp_in_checkpoint'], f"{e['ckpt']}: no hp dict in the checkpoint (attention temperature, gamma bank)"
    assert meta['selected_epoch'] == rec['selected_epoch'], (
        f"{mkey(e)}: checkpoint epoch {meta['selected_epoch']} != prediction file epoch {rec['selected_epoch']}")
    assert int(meta['seed']) == e['seed'] and int(meta['fold']) == e['fold'] and meta['exp_name'] == e['exp'], meta
    if not DRY_RUN:
        q_file = float(rec['outer_qwk_at_selected'])
        assert abs(qwk_v20(rec['labels'], rec['predictions']) - q_file) < 1e-9, f'{mkey(e)}: prediction file inconsistent'
    gam = [float(h.gamma) for h in spatial_heads(model)]
    assert gam == [float(g) for g in hp['gamma_values']], f'{mkey(e)}: head gammas {gam} != checkpoint bank {hp["gamma_values"]}'
    nchk = arm_n_check(model, e['exp'], hp, temp, ENCODER_DIM[enc])
    assert nchk['pass'], f'{mkey(e)}: arm-N check failed {nchk}'
    order = variant_order(e['seed'], enc)
    # the slide with the largest coordinate of the fold: all seven arms must be finite (float32 coordinates)
    smax = max(ids, key=lambda s: float(np.abs(bags[s][1]).max()) if bags[s][1].size else 0.0)
    cmax = float(np.abs(bags[smax][1]).max()) if bags[smax][1].size else 0.0
    x, c = to_device_inputs(*bags[smax], order[0])
    perms = {p: torch.from_numpy(perm_indices(smax, x.shape[0], p)).to(device) for p in range(N_PERM)}
    _, fbm = run_arms(model, x, c, temp, order[0], SPECS_ALL, perms)
    big = {'slide': smax, 'max_coordinate': cmax, 'above_float16_max': cmax > FP16_MAX, 'finite': True,
           'variant': order[0], 'n_fp32_fallback': int(fbm.sum())}
    tried, chosen = {}, None
    for variant in order:
        st, PT, FBT, y = panda_gate(model, temp, bags, ids, rec, variant)
        tried[variant] = st
        if st['pass']:
            chosen = variant
            break
    record = {'key': mkey(e), 'cohort': 'PANDA', 'encoder': enc, 'exp': e['exp'], 'seed': int(e['seed']),
              'fold': int(e['fold']), 'ckpt': e['ckpt'], 'fingerprint': fingerprint(e['ckpt']), 'pred_file': e['pred'],
              'dry_run': bool(DRY_RUN), 'selected_epoch': meta['selected_epoch'], 'attention_temperature': temp,
              'gamma_values': [float(g) for g in hp['gamma_values']], 'head_gammas': gam, 'n_params': meta['n_params'],
              'run_info': run_info_of(e['seed'], enc), 'variants_order': order, 'tried': tried, 'variant': chosen,
              'gate_pass': chosen is not None, 'thresholds': CKPT_GATE, 'qwk_recorded_file': rec.get('outer_qwk_at_selected'),
              'arm_n_check': nchk, 'largest_coordinate_check': big, 'n_slides': len(ids), 'utc': now_utc()}
    if chosen is None:
        record.update(status='gate_failed', seconds=time.time() - t0)
        json_dump(record, panda_rec_path(e))
        print('!' * 100 + f"\nGATE FAILED {mkey(e)}: arm T does not reproduce the stored predictions with any variant "
              f"{ {v: (round(t['abs_dqwk'], 5), round(t['agreement'], 4)) for v, t in tried.items()} }; model stopped, "
              f"arms P and N not run; record {panda_rec_path(e)}\n" + '!' * 100)
        del model
        return record
    rows = []
    for i, s in enumerate(ids):
        feats, coords = bags[s]
        n = int(feats.shape[0])
        base = {'cohort': 'PANDA', 'encoder': enc, 'exp': e['exp'], 'seed': int(e['seed']), 'fold': int(e['fold']),
                'slide_id': s, 'label': int(y[i]), 'n_patches': n}
        rows += make_rows(base, SPECS_T, PT[i:i + 1], FBT[i:i + 1], chosen)
        x, c = to_device_inputs(feats, coords, chosen)
        perms = {p: torch.from_numpy(perm_indices(s, n, p)).to(device) for p in range(N_PERM)}
        P, fb = run_arms(model, x, c, temp, chosen, SPECS_PN, perms)
        rows += make_rows(base, SPECS_PN, P, fb, chosen)
    df = pd.DataFrame(rows, columns=OUT_COLS)
    assert len(df) == len(ids) * len(SPECS_ALL) and np.isfinite(df[PROB_COLS].to_numpy(float)).all()
    write_csv_gz(df, panda_out_path(e))
    fbc = df.groupby('arm')['fp32_fallback'].sum().to_dict()
    record.update(status='done', output=panda_out_path(e), n_rows=int(len(df)),
                  n_fp32_fallback={a: int(fbc.get(a, 0)) for a in ('T', 'P', 'N')}, seconds=time.time() - t0)
    json_dump(record, panda_rec_path(e))
    t = tried[chosen]
    print(f"   {mkey(e):46s} {chosen:15s} recorded {t['qwk_recorded_predictions']:.4f} recomputed {t['qwk_recomputed']:.4f} "
          f"agreement {t['agreement']:.4f} | arm N = plain {nchk['armN_vs_reference']:.0e} | {record['seconds']:.0f} s")
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return record


def run_panda():
    units = [(enc, k) for enc in ENCODERS_RUN for k in range(N_FOLDS)
             if any(panda_status(e) is None for e in unit_entries((enc, k)))]
    n_left = sum(panda_status(e) is None for e in RUN_ENTRIES)
    STATS['panda_models_reused'] = len(RUN_ENTRIES) - n_left
    print(f"{STATS['panda_models_reused']} of {len(RUN_ENTRIES)} fold models already finished (re-used); {n_left} to run in "
          f'{len(units)} encoder x fold units')
    if not units:
        return
    loader = concurrent.futures.ThreadPoolExecutor(max_workers=1)      # reads the next fold while this one computes

    def plan_and_load(u):
        todo, recs, ids = unit_plan(u)
        return todo, recs, ids, loader.submit(load_bags, u[0], ids)

    times, h5_checked = [], False
    nxt = plan_and_load(units[0])
    try:
        for ui, u in enumerate(units):
            todo, recs, ids, fut = nxt
            tw = time.time()
            bags = fut.result()
            print(f'\n=== {u[0]} fold {u[1]}: {len(bags)} slides in RAM (waited {time.time() - tw:.0f} s); {len(todo)} fold models ===')
            nxt = plan_and_load(units[ui + 1]) if ui + 1 < len(units) else None
            if u[0] == 'UNI2-h' and not h5_checked:
                h5_reader_check(ids[:2])
                h5_checked = True
            for e in todo:
                r = process_panda_model(e, recs[mkey(e)], ids, bags)
                times.append(r['seconds'])
                STATS['panda_models_run'] += 1
                left = n_left - STATS['panda_models_run']
                print(f"   [{STATS['panda_models_run']}/{n_left}] mean {np.mean(times):.0f} s per fold model; about "
                      f"{left * np.mean(times) / 60:.0f} min of PANDA computation left")
            del bags
            gc.collect()
    finally:
        loader.shutdown(wait=True)


run_panda()
if DRY_RUN and 'UNI2-h' in ENCODERS_RUN:
    _dry_ids = load_json(RUN_ENTRIES[0]['pred'])['slide_ids'][:DRY_RUN_H5_SLIDES]
    h5_reader_check(_dry_ids)
PANDA_STATUS = {mkey(e): panda_status(e) for e in RUN_ENTRIES}
PANDA_FAILED = sorted(k for k, s in PANDA_STATUS.items() if s == 'gate_failed')
print(f"\nPANDA: {sum(s == 'done' for s in PANDA_STATUS.values())} fold models done, {len(PANDA_FAILED)} stopped by the gate "
      f'{PANDA_FAILED}, {sum(s is None for s in PANDA_STATUS.values())} unfinished')
"""

CELL_STEP4 = r"""
# ---- Step 4 (secondary): TCGA-PRAD DX slides, UNI v1, the same three arms on whole bags ----
def tcga_part_path(e):
    return f"{TCGA_PARTS}/{e['exp']}_seed{e['seed']}_fold{e['fold']}.csv"


def tcga_rec_path(e):
    return f"{TCGA_RECORDS}/tcga__{e['encoder']}__{e['exp']}__seed{e['seed']}__fold{e['fold']}.json"


def load_tcga(it):
    sid = it[0]
    p = f'{TCGA_FEAT_DX}/{sid}.pt'
    f_, c_, _ = _with_drive_retry(lambda: read_feature_file(p), sid)
    return np.ascontiguousarray(f_, dtype=np.float32), np.ascontiguousarray(c_, dtype=np.float32)


def run_tcga():
    uni = [e for e in RUN_ENTRIES if e['encoder'] == 'UNI']
    entries = [e for e in uni if panda_status(e) == 'done']
    skipped = [mkey(e) for e in uni if panda_status(e) != 'done']
    if skipped:
        print(f'{len(skipped)} UNI v1 fold models did not pass the PANDA gate and are not run on TCGA-PRAD: {skipped}')
    if not entries:
        print('No UNI v1 fold model to run on TCGA-PRAD.')
        return {'n_models': 0, 'skipped_panda_gate': skipped, 'records': {}}
    lab = _with_drive_retry(lambda: pd.read_csv(LABELS_DX, dtype={'slide_id': str}), 'labels.csv')
    assert lab['slide_id'].is_unique, 'labels.csv: duplicate slide ids'
    items = sorted((str(r.slide_id), int(r.isup_grade)) for r in lab.itertuples())
    if not DRY_RUN:
        assert len(items) == N_TCGA_DX, f'labels.csv: {len(items)} rows, expected {N_TCGA_DX}'
    lab_map = dict(items)
    st = _with_drive_retry(lambda: pd.read_csv(R1_08_CSV, dtype={'slide_id': str}), 'R1_08 per_fold_probs.csv')
    st = st[(st['protocol'] == 'nested') & (st['encoder'] == 'UNI') & (st['cohort'] == 'DX')
            & (st['feature_source'] == R1_08_FS) & st['exp'].isin(SPATIAL_EXPS)]
    stored = {(int(s), x_, int(k)): g.set_index('slide_id') for (s, x_, k), g in st.groupby(['seed', 'exp', 'fold'])}
    for e in entries:
        g = stored.get((e['seed'], e['exp'], e['fold']))
        assert g is not None, f'{mkey(e)}: no stored R1_08 TCGA rows'
        assert g.index.is_unique and set(g.index) == set(lab_map), f'{mkey(e)}: stored slide set differs from labels.csv'
        assert all(int(g.at[s, 'label']) == lab_map[s] for s in lab_map), f'{mkey(e)}: stored labels differ from labels.csv'
    if DRY_RUN:
        items = items[:DRY_RUN_TCGA_SLIDES]
    ids = [s for s, _ in items]
    models = []
    for e in tqdm(entries, desc='load UNI v1 fold models'):
        m, temp, hp, meta = load_model_meta(e, ENCODER_DIM['UNI'])
        models.append((e, m, temp))
    parts = {mkey(e): PartFile(tcga_part_path(e), OUT_COLS, OUT_KEY) for e in entries}
    s_arg = {mkey(e): dict(zip(ids, stored[(e['seed'], e['exp'], e['fold'])].loc[ids, PROB_COLS].to_numpy(float).argmax(1)))
             for e in entries}
    dis = {k: {str(r['slide_id']) for r in parts[k].rows if r['arm'] == 'T' and str(r['slide_id']) in s_arg[k]
               and int(np.argmax([float(r[c]) for c in PROB_COLS])) != int(s_arg[k][str(r['slide_id'])])} for k in parts}
    max_dis = int(np.floor((1.0 - CKPT_GATE['min_agreement']) * len(items) + 1e-9))

    def stopped(k):
        return (not DRY_RUN) and len(dis[k]) > max_dis

    def complete(sid, k):
        return all(parts[k].has({'slide_id': sid, 'arm': a, 'perm': p}) for a, p in SPECS_ALL)

    todo = [it for it in items if any(not stopped(mkey(e)) and not complete(it[0], mkey(e)) for e in entries)]
    print(f'TCGA-PRAD: {len(models)} UNI v1 fold models x {len(items)} DX slides; {len(items) - len(todo)} slides already '
          f'complete, {len(todo)} to run; a model is stopped after more than {max_dis} argmax disagreements with its stored predictions')
    n_run, t0 = 0, time.time()
    for it, (feats, coords) in tqdm(prefetch(todo, load_tcga, TCGA_WORKERS, TCGA_WINDOW), total=len(todo), desc='TCGA slides'):
        sid, label = it
        n = int(feats.shape[0])
        x, c = to_device_inputs(feats, coords, TCGA_VARIANT)
        perms = {p: torch.from_numpy(perm_indices(sid, n, p)).to(device) for p in range(N_PERM)}
        for e, m, temp in models:
            k = mkey(e)
            if stopped(k) or complete(sid, k):
                continue
            srow = stored[(e['seed'], e['exp'], e['fold'])].loc[sid]
            assert int(srow['n_patches']) == n, f"{k} {sid}: {n} patches, stored {int(srow['n_patches'])}"
            base = {'cohort': 'TCGA_DX', 'encoder': 'UNI', 'exp': e['exp'], 'seed': int(e['seed']), 'fold': int(e['fold']),
                    'slide_id': sid, 'label': int(label), 'n_patches': n}
            P, fb = run_arms(m, x, c, temp, TCGA_VARIANT, SPECS_T, perms)
            for r in make_rows(base, SPECS_T, P, fb, TCGA_VARIANT):
                parts[k].add(r)
            if int(P[0].argmax()) != int(s_arg[k][sid]):
                dis[k].add(sid)
                if stopped(k):
                    print(f'\n{k}: {len(dis[k])} argmax disagreements with the stored TCGA predictions (more than {max_dis}): '
                          'the TCGA gate cannot pass, this model is stopped')
                    continue
            P, fb = run_arms(m, x, c, temp, TCGA_VARIANT, SPECS_PN, perms)
            for r in make_rows(base, SPECS_PN, P, fb, TCGA_VARIANT):
                parts[k].add(r)
        del x, c, feats, coords
        n_run += 1
        STATS['tcga_slides_run'] += 1
        if n_run % FLUSH_EVERY == 0:
            for p_ in parts.values():
                p_.flush()
            print(f'   {n_run}/{len(todo)} TCGA slides, {(time.time() - t0) / 60:.1f} min')
    for p_ in parts.values():
        p_.flush()
    # TCGA gate per fold model: arm T against the stored R1_08 predictions (the R1_05 / R1_08 thresholds)
    y = np.asarray([lab_map[s] for s in ids], dtype=int)
    records, frames = {}, []
    for e, m, temp in models:
        k = mkey(e)
        df = parts[k].frame()
        df['slide_id'] = df['slide_id'].astype(str)
        T = df[df['arm'] == 'T'].drop_duplicates('slide_id').set_index('slide_id').reindex(ids)
        rec = {'key': k, 'cohort': 'TCGA_DX', 'encoder': 'UNI', 'exp': e['exp'], 'seed': int(e['seed']), 'fold': int(e['fold']),
               'ckpt': e['ckpt'], 'fingerprint': fingerprint(e['ckpt']), 'dry_run': bool(DRY_RUN), 'variant': TCGA_VARIANT,
               'thresholds': CKPT_GATE, 'n_slides': len(ids), 'max_disagreements_allowed': max_dis,
               'n_argmax_disagreements': len(dis[k]), 'stopped_early': stopped(k), 'part_file': tcga_part_path(e), 'utc': now_utc()}
        ok = False
        if T[PROB_COLS].notna().all(axis=1).all():
            Pn = T[PROB_COLS].to_numpy(float)
            Pr = stored[(e['seed'], e['exp'], e['fold'])].loc[ids, PROB_COLS].to_numpy(float)
            q_rec, q_new = qwk_v20(y, Pr.argmax(1)), qwk_v20(y, Pn.argmax(1))
            rec.update(qwk_recorded_predictions=q_rec, qwk_recomputed=q_new, abs_dqwk=abs(q_new - q_rec),
                       agreement=float((Pn.argmax(1) == Pr.argmax(1)).mean()), max_abs_prob_diff=float(np.abs(Pn - Pr).max()),
                       eisup_agreement=float((decode_eisup(Pn) == decode_eisup(Pr)).mean()),
                       eisup_abs_dqwk=abs(qwk_v20(y, decode_eisup(Pn)) - qwk_v20(y, decode_eisup(Pr))),
                       finite=bool(np.isfinite(Pn).all()))
            ok = rec['finite'] and (DRY_RUN or (rec['abs_dqwk'] <= CKPT_GATE['max_abs_dqwk']
                                                and rec['agreement'] >= CKPT_GATE['min_agreement']))
        complete_all = all(complete(s, k) for s in ids)
        rec.update(complete=complete_all, gate_pass=bool(ok), status='done' if (ok and complete_all) else 'gate_failed')
        json_dump(rec, tcga_rec_path(e))
        records[k] = rec
        if rec['status'] == 'done':
            d = df.copy()
            assert len(d) == len(ids) * len(SPECS_ALL) and set(d['slide_id']) == set(ids), f'{k}: TCGA rows incomplete'
            frames.append(d)
        else:
            print('!' * 100 + f'\nTCGA GATE FAILED {k}: {rec}\n' + '!' * 100)
    if frames:
        allt = pd.concat(frames, ignore_index=True)[OUT_COLS].sort_values(['exp', 'seed', 'fold', 'slide_id', 'arm', 'perm'])
        assert np.isfinite(allt[PROB_COLS].to_numpy(float)).all()
        write_csv_gz(allt.reset_index(drop=True), f'{OUT}/tcga_arms_all.csv.gz')
        print(f'tcga_arms_all.csv.gz: {len(allt):,} rows = {len(frames)} fold models x {len(ids)} slides x {len(SPECS_ALL)} arms')
    for e, m, temp in models:
        del m
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    gp = [r for r in records.values() if r['status'] == 'done']
    print(f'TCGA gate: {len(gp)} of {len(records)} fold models reproduce their stored R1_08 predictions'
          + (f" (largest abs dQWK {max(r['abs_dqwk'] for r in gp):.2e}, smallest agreement {min(r['agreement'] for r in gp):.4f}, "
             f"largest max |dp| {max(r['max_abs_prob_diff'] for r in gp):.2e})" if gp and not DRY_RUN else ''))
    return {'n_models': len(models), 'n_slides': len(ids), 'skipped_panda_gate': skipped, 'records': records,
            'failed': sorted(k for k, r in records.items() if r['status'] != 'done'), 'minutes': (time.time() - t0) / 60}


TCGA_SUMMARY = run_tcga()
"""

CELL_STEP5 = r"""
# ---- Step 5: merge, hard gates and a quick summary (the full summaries are computed by the local analysis script) ----
def merge_panda():
    frames, failed, unfinished = [], [], []
    for e in RUN_ENTRIES:
        s = panda_status(e)
        if s == 'gate_failed':
            failed.append(mkey(e))
            continue
        if s != 'done':
            unfinished.append(mkey(e))
            continue
        r = panda_record(e)
        p = panda_out_path(e)
        df = _with_drive_retry(lambda: pd.read_csv(p, dtype={'slide_id': str}), p)
        assert list(df.columns) == OUT_COLS, f'{p}: columns {list(df.columns)}'
        assert len(df) == r['n_slides'] * len(SPECS_ALL) == r['n_rows'], f'{p}: {len(df)} rows'
        cnt = df.groupby(['slide_id', 'arm', 'perm']).size()
        assert (cnt == 1).all() and df['slide_id'].nunique() == r['n_slides'], f'{p}: duplicate or missing arms'
        P = df[PROB_COLS].to_numpy(float)
        assert np.isfinite(P).all() and np.abs(P.sum(1) - 1.0).max() < 1e-4, f'{p}: probabilities'
        frames.append(df)
    assert not unfinished, f'unfinished PANDA fold models: {unfinished}'
    allp = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OUT_COLS)
    if frames:
        allp = allp.sort_values(['encoder', 'exp', 'seed', 'fold', 'slide_id', 'arm', 'perm']).reset_index(drop=True)
        for (enc, k), g in allp.groupby(['encoder', 'fold']):          # every fold model of a fold saw the same slides
            sets = {tuple(sorted(gg['slide_id'].unique())) for _, gg in g.groupby(['exp', 'seed'])}
            assert len(sets) == 1, f'{enc} fold {k}: slide sets differ between fold models'
        write_csv_gz(allp, f'{OUT}/panda_arms_all.csv.gz')
    return allp, failed


def quick_panda(df):
    out = []
    for (enc, exp, seed), g in df.groupby(['encoder', 'exp', 'seed']):
        fq = {}
        for k, gk in g.groupby('fold'):
            t = gk[gk['arm'] == 'T'].set_index('slide_id').sort_index()
            nn_ = gk[gk['arm'] == 'N'].set_index('slide_id').loc[t.index]
            qp = [qwk(t['label'], gk[(gk['arm'] == 'P') & (gk['perm'] == p)].set_index('slide_id').loc[t.index, 'pred_argmax'])
                  for p in range(N_PERM)]
            fq[int(k)] = (qwk(t['label'], t['pred_argmax']), float(np.mean(qp)), qwk(t['label'], nn_['pred_argmax']))
        a = np.array([fq[k] for k in sorted(fq)])                        # rows in fold order (fold-aligned differences)
        tt = g[g['arm'] == 'T'].set_index('slide_id')[['pred_argmax', 'expected_grade']]
        pj = g[g['arm'] == 'P'].join(tt, on='slide_id', rsuffix='_T')
        nj = g[g['arm'] == 'N'].join(tt, on='slide_id', rsuffix='_T')
        out.append({'encoder': enc, 'exp': exp.replace('_bestHP', ''), 'seed': int(seed), 'folds': len(fq),
                    'QWK_T': a[:, 0].mean(), 'QWK_P': a[:, 1].mean(), 'QWK_N': a[:, 2].mean(),
                    'P_minus_T': (a[:, 1] - a[:, 0]).mean(), 'N_minus_T': (a[:, 2] - a[:, 0]).mean(),
                    'changed_P': float((pj['pred_argmax'] != pj['pred_argmax_T']).mean()),
                    'changed_N': float((nj['pred_argmax'] != nj['pred_argmax_T']).mean()),
                    'mean_abs_dE_P': float((pj['expected_grade'] - pj['expected_grade_T']).abs().mean()),
                    'mean_abs_dE_N': float((nj['expected_grade'] - nj['expected_grade_T']).abs().mean())})
    return pd.DataFrame(out)


def quick_tcga(df):
    out = []
    for (exp, seed), g in df.groupby(['exp', 'seed']):
        if g['fold'].nunique() != N_FOLDS:
            continue

        def ens(sub):
            E = sub.groupby('slide_id')[PROB_COLS].mean().sort_index()
            y = sub.groupby('slide_id')['label'].first().loc[E.index]
            return qwk(y, decode_eisup(E.values)), qwk(y, decode_argmax(E.values))
        tq, nq = ens(g[g['arm'] == 'T']), ens(g[g['arm'] == 'N'])
        pq = np.array([ens(g[(g['arm'] == 'P') & (g['perm'] == p)]) for p in range(N_PERM)])
        out.append({'exp': exp.replace('_bestHP', ''), 'seed': int(seed), 'R2_T': tq[0], 'R2_P': pq[:, 0].mean(),
                    'R2_N': nq[0], 'R1_T': tq[1], 'R1_P': pq[:, 1].mean(), 'R1_N': nq[1]})
    return pd.DataFrame(out)


ALL_PANDA, _failed = merge_panda()
print(f'panda_arms_all.csv.gz: {len(ALL_PANDA):,} rows ({ALL_PANDA["slide_id"].nunique() if len(ALL_PANDA) else 0} distinct slides)')
QUICK = None
try:
    QUICK = quick_panda(ALL_PANDA)
    QUICK.to_csv(f'{OUT}/summary_quick_panda.csv', index=False)
    print('\nPANDA, argmax decoding (mean fold-level QWK; P = mean over the five permutations; changed = share of slide x '
          'permutation pairs whose argmax grade differs from arm T; dE = expected grade minus arm T):')
    print(QUICK.round(4).to_string(index=False))
except Exception as _e:              # a 6-slide dry run cannot always form a QWK
    print('PANDA quick summary skipped:', type(_e).__name__, _e)
_tq = None
if os.path.exists(f'{OUT}/tcga_arms_all.csv.gz'):
    try:
        _tq = quick_tcga(pd.read_csv(f'{OUT}/tcga_arms_all.csv.gz', dtype={'slide_id': str}))
        if len(_tq):
            _tq.to_csv(f'{OUT}/summary_quick_tcga.csv', index=False)
            print('\nTCGA-PRAD DX, five-fold ensemble, cancer-only QWK (R2 = rounded expected grade, R1 = argmax):')
            print(_tq.round(4).to_string(index=False))
    except Exception as _e:
        print('TCGA quick summary skipped:', type(_e).__name__, _e)
json_dump({'notebook': NOTEBOOK_NAME, 'dry_run': bool(DRY_RUN), 'versions': VERSIONS, 'gpu': GPU, 'thresholds': CKPT_GATE,
           'n_perm': N_PERM, 'perm_base_seed': PERM_BASE_SEED, 'encoders_run': ENCODERS_RUN, 'notes': NOTES,
           'n_entries': len(RUN_ENTRIES), 'panda_status': PANDA_STATUS, 'panda_gate_failed': _failed,
           'panda_variants_used': sorted({(panda_record(e) or {}).get('variant') or 'none' for e in RUN_ENTRIES}),
           'panda_rows': int(len(ALL_PANDA)), 'tcga': {k: v for k, v in TCGA_SUMMARY.items() if k != 'records'},
           'run_info_nested': {f'{s}|{e}': v for (s, e), v in _RUN_INFO.items()}, 'stats': STATS,
           'wall_min': (time.time() - T_START) / 60, 'utc': now_utc()},
          f"{OUT}/run_info_{now_utc().replace(':', '')}.json")
if _failed or TCGA_SUMMARY.get('failed'):
    print('!' * 100 + f"\nSTOPPED BY A GATE: PANDA {_failed}; TCGA {TCGA_SUMMARY.get('failed')}. Their records are in "
          f'{RECORDS} and {TCGA_RECORDS}.\n' + '!' * 100)
print(f'\nDone. Files are in {OUT} ({(time.time() - T_START) / 60:.0f} min in this session).')
"""


# =====================================================================================================================
# BUILD
# =====================================================================================================================

def sibling_value(text, name):
    """Right-hand side of `name = ...` in a sibling cell (a trailing comment is dropped)."""
    m = re.search(rf"^{re.escape(name)} = (.+?)(?:\s+#.*)?$", text, re.M)
    assert m, f"{name} not found in the sibling cell"
    return m.group(1).strip()


def v20_feature_dirs(root, token_re):
    """features_dir / file_ext per encoder from cell 6 of the v20 UNI v1 notebook (the R1_02n source); only these
    values are read from the cell."""
    nb = json.loads((Path(root) / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][6]["source"])
    out = {}
    for m in re.finditer(r"'(UNI2-h|UNI)':\s*\{\s*'input_dim':\s*(\d+),\s*'features_dir':\s*'([^']+)',\s*'file_ext':\s*'([^']+)'", src):
        out[m.group(1)] = (int(m.group(2)), m.group(3), m.group(4))
        assert token_re.search(m.group(3)) is None
    return out


def comment_only_edit(src, old, new, count=None):
    """Replace text that occurs only in comments; the Python AST (code without comments) must stay identical."""
    n = src.count(old)
    assert n and (count is None or n == count), f"{old!r}: {n} occurrences"
    out = src.replace(old, new)
    assert ast.dump(ast.parse(out)) == ast.dump(ast.parse(src)), f"replacing {old!r} changed the code, not only a comment"
    return out


def build(root=DEFAULT_ROOT, out_path=None):
    root = Path(root)
    tools = find_tools(root)
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    import make_nb05_uni2h_tcga as nb5          # noqa: E402  (shared R1 cells, notebook writer)
    import make_nb08_uni_nested_tcga as nb8     # noqa: E402  (R1_08: thresholds, TCGA forward, model cells)

    # thresholds and TCGA forward copied from the sibling generators (never typed here)
    gate_src = sibling_value(nb8.CELL_CONFIG_08, "CKPT_GATE")
    assert ast.literal_eval(gate_src) == ast.literal_eval(sibling_value(nb5.CELL_CONFIG_05, "CKPT_GATE")), \
        "R1_05 and R1_08 use different checkpoint-gate thresholds"
    infer_src = sibling_value(nb8.CELL_CONFIG_08, "INFER_PRECISION")
    assert ast.literal_eval(infer_src) == "fp32", infer_src
    fs_line = sibling_value(nb8.CELL_CONFIG_08, "ENC, FS_OURS")
    enc08, fs08 = ast.literal_eval(fs_line)
    assert enc08 == "UNI", fs_line
    # input locations used below must be the ones the R1 notebooks used
    for frag in ("f'{R1_ROOT}/tcga_uni_nested'", "f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x'",
                 "f'{DRIVE}/TCGA_PRAD/labels.csv'", "f'{DRIVE}/UNI_features'"):
        assert frag in nb8.CELL_CONFIG_08, f"R1_08 no longer contains {frag}"
    assert "f'{DRIVE}/UNI_PANDA_Features'" in nb5.CELL_CONFIG_05
    dirs = v20_feature_dirs(root, nb5.TOKEN_RE)
    assert dirs == {"UNI2-h": (1536, "/content/drive/MyDrive/UNI_PANDA_Features", ".h5"),
                    "UNI": (1024, "/content/drive/MyDrive/UNI_features", ".pt")}, dirs
    assert "ENCODER_DIM = {'UNI': 1024, 'UNI2-h': 1536}" in nb5.CELL_PIPELINE_CONSTANTS

    # model cells: v20 UNI v1 cells 21 / 23 / 25 (identical to the UNI2-h ones, which is asserted)
    m21, m23, m25 = nb8.v20_uni_model_cells(root)
    assert [m21, m23, m25] == nb5.v20_model_cells(root), "v20 UNI v1 and UNI2-h model cells differ"
    for name, cell in (("SpatialRetentionHeadMult", m21), ("SpatialRetentionHeadAdd", m21)):
        assert f"class {name}(nn.Module)" in cell
    # the copied head forwards must contain the v20 lines verbatim (the CPU test also checks bitwise equality)
    for line in ("D = self.gamma ** normalized", "scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale * D",
                 "scores = scores + torch.log(D + 1e-6)  # Additive in log-space",
                 "normalized = distances / (distances.max() + 1e-6)", "distances = torch.norm(diff.float(), dim=-1)"):
        assert line in m21, f"v20 cell 21 changed: {line}"

    # plain-English comments: three dashes in v20 comments and one internal label in a shared helper comment (code unchanged)
    m21 = comment_only_edit(m21, "—", "-", count=2)
    m25 = comment_only_edit(m25, "—", "-", count=1)
    helpers = comment_only_edit(nb5.CELL_HELPERS, "R1_01 (subset_indices)", "R1_01 (subset_indices)", count=1)
    config = (CELL_CONFIG.replace("__CKPT_GATE__", gate_src).replace("__TCGA_VARIANT__", infer_src)
              .replace("__R1_08_FS__", repr(fs08)))
    assert not re.findall(r"__[A-Z0-9_]+__", config), "unreplaced placeholder in the configuration cell"
    md, code = nb5.md, nb5.code
    cells = [
        md(MD_HEADER),
        md("## Step 0: setup and configuration"),
        code(CELL_SETUP), code(helpers), code(nb5.CELL_PIPELINE_CONSTANTS), code(config),
        md("## Model code (from `CLAM_TR_v20_UNI_Colab.ipynb` cells 21, 23 and 25, identical in the UNI2-h notebook; the code "
           "is unchanged, three dashes in comments are written as hyphens), model tools shared with R1_05 / R1_08, and the "
           "R2_01 tools"),
        code(m21), code(m23), code(m25), code(nb5.CELL_MODEL_TOOLS), code(CELL_R2_TOOLS),
        md("## Step 1: synthetic start-up checks (random weights; arm N against the plain heads; no Drive input)"),
        code(CELL_STEP1),
        md("## Step 2: discovery of the 90 nested spatial fold models and of the execution path of each run"),
        code(CELL_STEP2),
        md("## Step 3: PANDA held-out folds (arm T with the gate, then arms P and N; one fold model at a time, resume-safe)"),
        code(CELL_STEP3),
        md("## Step 4 (secondary): TCGA-PRAD DX slides, UNI v1, whole bags (gate against the stored R1_08 predictions)"),
        code(CELL_STEP4),
        md("## Step 5: merge, hard gates and a quick summary"),
        code(CELL_STEP5),
    ]
    own = [MD_HEADER, CELL_SETUP, config, CELL_R2_TOOLS, CELL_STEP1, CELL_STEP2, CELL_STEP3, CELL_STEP4, CELL_STEP5]
    for c in cells:                                       # every cell, including the shared and v20 ones
        t = c["source"]
        assert "—" not in t and "–" not in t, "em or en dash in a cell"
        assert re.search(r"\bagents?\b", t) is None, "internal label in a cell"
    for t in own:
        assert "\u2014" not in t and "\u2013" not in t, "em or en dash in an R2_01 cell"
        assert nb5.TOKEN_RE.search(t) is None
        assert "entry_key(" not in t, "R2_01 cells must use mkey() (the R1 entry_key has no encoder)"
    if out_path is None:
        out_path = (HERE.parent if HERE.name == "tools" else HERE) / NB_NAME
    out_path = Path(out_path)
    nb5.check_and_write(cells, out_path, gpu="L4")
    print(f"wrote {out_path} ({len(cells)} cells); gate thresholds {gate_src} (R1_05 = R1_08); TCGA forward {infer_src}; "
          f"R1_08 feature_source {fs08!r}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(a.root, a.out)
