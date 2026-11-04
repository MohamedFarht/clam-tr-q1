"""Build R1_06_cost_benchmark.ipynb (NCA revision, Reviewer 2 comment 9 a-g -> Table 12; minor comment 15).

One Colab session on one GPU measures: encoder and aggregator parameter counts; patch-encoding throughput and
peak GPU memory of UNI v1 and UNI2-h on the same patches; end-to-end per-slide extraction time; aggregator
inference time and peak GPU memory per WSI (six aggregators x two encoders, identical slides); storage per
patch / per slide / per cache; plus the current Hugging Face commit SHA of both encoder repositories, the
SHA256 of the downloaded weight files and all library versions.

Copied verbatim: the project's preprocessing + UNI v1 encoder cell (01-data-preparation/UNI_Feature_Extraction.ipynb
cell 6; that notebook's setup cell is NOT copied because it embeds a token) and the v20 model cells 21/23/25.
The Hugging Face token is read from Colab Secrets only.

Usage: python make_nb06_benchmark.py <project root>
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
V20 = ROOT / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb"
FX = ROOT / "CLAM-master/final-code/01-data-preparation/UNI_Feature_Extraction.ipynb"
OUT = ROOT / "CLAM-master/final-code/09-nca-revision/R1_06_cost_benchmark.ipynb"
TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")

v20 = json.loads(V20.read_text(encoding="utf-8"))
fx = json.loads(FX.read_text(encoding="utf-8"))
src = lambda nb, i: "".join(nb["cells"][i]["source"])
assert "class GatedAttention" in src(v20, 21) and "class DualBranchModel" in src(v20, 23) and "def create_model" in src(v20, 25)
FX_CELL = src(fx, 6)
assert "class SlidePreprocessor" in FX_CELL and "class UNIv1Encoder" in FX_CELL and "def extract_uni_features" in FX_CELL
assert "def __init__(self, patch_size=256, target_mag=20" in FX_CELL
assert not TOKEN_RE.search(FX_CELL), "token in the copied extraction cell"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


cells = [
    md(r"""
# NCA revision R1-06: cost benchmark (Table 12; Reviewer 2 comment 9 a-g, minor comment 15)

**Answers:** Reviewer 2 comment 9: (a) encoder parameter count, (b) aggregator parameter count, (c) feature-extraction time, (d) WSI inference time, (e) GPU memory, (f) total inference cost per slide, (g) storage; and minor comment 15 (exact checkpoint versions).

**What it measures, all in ONE Colab session on ONE GPU (name, driver and library versions are recorded):**
- **(a) parameters** of UNI v1 (ViT-L/16) and UNI2-h (ViT-H/14), and of the six aggregators for 1024-d (UNI v1) and 1536-d (UNI2-h) input, asserted against the expected counts (790,791 / 1,839,879 / 4,204,295 and 1,052,935 / 2,102,023 / 4,466,439).
- **(b) feature extraction:** 10 PANDA slides (from `PANDA_Subset_600`, preferring slides whose UNI v1 features are cached) are copied to the local disk and tiled with the project's own preprocessing (`SlidePreprocessor`, target 20x passed explicitly; copied verbatim from `UNI_Feature_Extraction.ipynb`). Throughput (patches/s) and peak GPU memory of both encoders on the **same** 224x224 patches, batch 64 and 128, fp32 and fp16 autocast. End-to-end time per slide (read + tile + encode) for both encoders with the production settings of the original UNI v1 extraction (fp16 autocast, batch 256). The re-extracted UNI v1 features are compared with the cached ones (same tiling? cosine similarity), which also shows whether today's UNI weights reproduce the cached features.
- **(c) aggregation:** inference time and peak GPU memory per WSI for the six aggregators on both encoders, on identical slides: 50 PANDA slides (UNI v1 `.pt` and UNI2-h `.h5` features of the same slides) and the 20 largest TCGA DX bags; fp32 (the TCGA evaluation path) and fp16 autocast; median of 3 timed repeats per slide after warm-up.
- **(d) storage:** bytes per patch and the measured size of every feature cache (sum of file sizes, equivalent to `du -sb`), per-slide medians.
- **Versions (minor comment 15):** the current default-revision commit SHA of `MahmoodLab/UNI` and `MahmoodLab/UNI2-h`, the snapshot commit and SHA256 of every weight file downloaded, and torch / timm / huggingface_hub versions.

**Notes for the manuscript**
- The PANDA and TCGA UNI v1 features used in the paper were extracted in January-May 2026 **without a pinned Hugging Face revision**. This notebook records the **current** default revision of both repositories and the SHA256 of the weight files it downloads now, which is not necessarily the revision used then. The cosine check in (b) tests whether today's UNI v1 weights reproduce the cached features.
- The UNI2-h features used in the paper are the provider's pre-computed features (`MahmoodLab/UNI2-h-features`, a different tiling pipeline). The UNI2-h extraction timing here is UNI2-h run on **our** patches: it measures the encoder's cost, not the provider's pipeline.
- No UNI2-h features exist for TCGA in our cache (the archive route is R1_05), so the UNI2-h aggregators are timed on the 20 largest TCGA bags with **synthetic** 1536-d features of the same bag sizes and coordinates (timing does not depend on feature values). Provider UNI2-h bags on TCGA are smaller than ours (median ratio ~0.61), so these times are conservative for UNI2-h.
- Aggregator timings use the seed-42 fold-0 best-epoch checkpoints (all twelve exist on Drive); a missing checkpoint would be replaced by a randomly initialised model (timing only) and flagged in the output.
- The TCGA UNI v1 cache is `CLAM_TR_Features/TCGA_PRAD/uni_20x` (426 DX) + `uni_20x_benign` (118 TS), the same folders as R1_01. (`TCGA_PRAD/UNI_features`, named in the plan, is empty; it is listed in the storage table only to document that.)
- No training. Writes only to `CLAM_TR_Results/revision_R1/benchmark/`: `benchmark.json` (everything, including per-slide raw timings) and `benchmark_table.csv` (one row per Table 12 quantity, long format). Both files are checked to contain no token before they are written.

**Requirements:** the Hugging Face token set in the auth cell below (paste it into that cell, or add a Colab secret named `HF_TOKEN`) with access to the gated `MahmoodLab/UNI` and `MahmoodLab/UNI2-h` repositories. GPU: L4 recommended; any GPU works, but every row must come from the same session. Standard RAM, ~10 GB local disk. Runtime estimate (not measured): 30-60 min (downloads ~4 GB of encoder weights, tiles 10 slides, reads ~3 GB of features).
"""),
    code(r"""
# Setup: OpenSlide system library, Drive, imports, GPU and library versions
import subprocess, sys
subprocess.run(['apt-get', 'install', '-y', '-q', 'openslide-tools'], capture_output=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openslide-python'], capture_output=True)

from google.colab import drive, userdata
drive.mount('/content/drive')

import os, json, time, shutil, threading, queue, random, hashlib, platform, re, gc, contextlib, zlib
from datetime import datetime
import numpy as np
import pandas as pd
import h5py
import cv2
import openslide
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm
import timm
import huggingface_hub
from huggingface_hub import hf_hub_download, model_info

assert torch.cuda.is_available(), 'Select a GPU runtime (Runtime > Change runtime type); L4 recommended'
device = torch.device('cuda')


def _smi(field):
    try:
        return subprocess.run(['nvidia-smi', f'--query-gpu={field}', '--format=csv,noheader'],
                              capture_output=True, text=True).stdout.strip()
    except Exception as e:
        return f'unavailable ({e})'


ENV = {'gpu_name': torch.cuda.get_device_name(0),
       'gpu_total_memory_gib': round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2),
       'nvidia_driver': _smi('driver_version'), 'nvidia_smi_name': _smi('name'),
       'cuda_runtime': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
       'torch': torch.__version__, 'timm': timm.__version__, 'huggingface_hub': huggingface_hub.__version__,
       'numpy': np.__version__, 'pandas': pd.__version__, 'h5py': h5py.__version__,
       'openslide_python': openslide.__version__, 'openslide_library': getattr(openslide, '__library_version__', None),
       'opencv': cv2.__version__, 'python': platform.python_version(),
       'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
       'cpu_count': os.cpu_count(), 'started': datetime.now().isoformat(timespec='seconds')}
print(json.dumps(ENV, indent=1))
"""),
    code(r"""
# Hugging Face access (token from the auth cell; a Colab secret HF_TOKEN is the fallback), and the CURRENT revision of both encoder repositories (minor comment 15)
HF_TOKEN = userdata.get('HF_TOKEN')
assert HF_TOKEN, 'Add the Colab secret HF_TOKEN (key icon on the left) with access to MahmoodLab/UNI and MahmoodLab/UNI2-h'
os.environ['HF_TOKEN'] = HF_TOKEN            # read by huggingface_hub and timm; never printed or saved
REPOS = {'UNI': 'MahmoodLab/UNI', 'UNI2-h': 'MahmoodLab/UNI2-h'}
HF_INFO = {}
for enc, repo in REPOS.items():
    mi = model_info(repo, token=HF_TOKEN)
    HF_INFO[enc] = {'repo': repo, 'default_revision_sha': mi.sha,
                    'last_modified': str(getattr(mi, 'last_modified', None)),
                    'repo_files': sorted(s.rfilename for s in (mi.siblings or [])),
                    'queried': datetime.now().isoformat(timespec='seconds')}
    print(f'{repo}: current default revision {mi.sha} (last modified {HF_INFO[enc]["last_modified"]})')
print('These are the CURRENT revisions; the paper features were extracted in Jan-May 2026 without a pinned revision.')
"""),
    code(r"""
# Paths and settings
DRIVE = '/content/drive/MyDrive'
OUT_DIR = f'{DRIVE}/CLAM_TR_Results/revision_R1/benchmark'
SLIDES_DIR = f'{DRIVE}/PANDA_Subset_600/images'
PANDA_PT = f'{DRIVE}/UNI_features'                 # UNI v1 PANDA features (.pt, our pipeline)
PANDA_H5 = f'{DRIVE}/UNI_PANDA_Features'           # UNI2-h PANDA features (.h5, provider pre-computed)
TCGA_FEAT_DIRS = {'cancer': f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x',            # same folders as R1_01
                  'benign': f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign'}
CKPT_DIRS = {'UNI': f'{DRIVE}/CLAM_TR_Results/v20_fullscale/UNI/checkpoints',
             'UNI2-h': f'{DRIVE}/CLAM_TR_Results/v20_fullscale/UNI2-h/checkpoints'}
R1_01_PROBS = f'{DRIVE}/CLAM_TR_Results/revision_R1/tcga_uni_all6/per_fold_probs.csv'   # exact TCGA bag sizes, if R1_01 ran
STORAGE_DIRS = {'PANDA UNI v1 (.pt, ours)': PANDA_PT,
                'PANDA UNI2-h (.h5, provider)': PANDA_H5,
                'TCGA DX UNI v1 (.pt, ours)': TCGA_FEAT_DIRS['cancer'],
                'TCGA TS UNI v1 (.pt, ours)': TCGA_FEAT_DIRS['benign'],
                'TCGA_PRAD/UNI_features (named in the plan; empty on 2026-10-30)': f'{DRIVE}/TCGA_PRAD/UNI_features'}
LOCAL = '/content/bench_local'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOCAL, exist_ok=True)

SEED = 42
N_EXTRACT_SLIDES = 10
N_PANDA_AGG = 50
N_TCGA_LARGEST = 20
THROUGHPUT_BATCHES = [64, 128]
N_TIMED_PATCHES = 2048
N_WARMUP_BATCHES = 2
E2E_BATCH = 256            # encoder batch of the original UNI v1 extraction (EXTRACTION_CONFIG['encoder_batch_size'])
AGG_REPEATS = 3            # timed repeats per slide (median), after warm-up
T_ATTN = 0.7               # attention temperature of the bestHP models (as at TCGA evaluation)

# Settings of the project's UNI v1 extraction (01-data-preparation/UNI_Feature_Extraction.ipynb, cell 4)
EXTRACTION_CONFIG = {'slides_dir': SLIDES_DIR, 'slide_ext': '.tiff', 'patch_size': 256, 'target_magnification': 20,
                     'encoder_batch_size': 256, 'min_tissue_ratio': 0.5, 'sat_thresh': 8, 'median_blur': 7,
                     'morph_close': 4, 'white_sat_thresh': 5, 'black_rgb_thresh': 40, 'min_patches_per_slide': 10}

# Aggregator configuration (v20 cell 6); input_dim is switched per encoder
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
ENC_DIM = {'UNI': 1024, 'UNI2-h': 1536}
EXPECTED_PARAMS = {
    'UNI': {'ABMIL': 790791, 'DualBranch': 790791, 'SpatialMult': 1839879, 'SpatialAdd': 1839879,
            'RetNet': 4204295, 'SpatialMultRetNet': 4204295},
    'UNI2-h': {'ABMIL': 1052935, 'DualBranch': 1052935, 'SpatialMult': 2102023, 'SpatialAdd': 2102023,
               'RetNet': 4466439, 'SpatialMultRetNet': 4466439},
}
print('Output folder:', OUT_DIR)
"""),
    md("## Project preprocessing and UNI v1 encoder (verbatim from `01-data-preparation/UNI_Feature_Extraction.ipynb` cell 6)\n\n"
       "Only the class and function definitions are used: `SlidePreprocessor` (tiling) and `UNIv1Encoder` (the exact UNI v1 "
       "wrapper of the extraction). `extract_uni_features` is defined but never called here."),
    code(FX_CELL),
    md("## Aggregator model code (verbatim from `CLAM_TR_v20_UNI_Colab.ipynb` cells 21, 23 and 25)"),
    code(src(v20, 21)),
    code(src(v20, 23)),
    code(src(v20, 25)),
    md("## (a) Parameter counts and encoder versions (R2-9a, R2-9b, minor comment 15)"),
    code(r"""
PARAMS = {'aggregators': {}, 'encoders': {}}
for enc, dim in ENC_DIM.items():
    CONFIG['input_dim'] = dim
    PARAMS['aggregators'][enc] = {}
    for a in AGGS:
        m, _ = create_model(f'{a}_bestHP', 'best')
        n = sum(p.numel() for p in m.parameters())
        assert n == EXPECTED_PARAMS[enc][a], f'{enc} {a}: {n} parameters, expected {EXPECTED_PARAMS[enc][a]}'
        PARAMS['aggregators'][enc][a] = int(n)
        del m
CONFIG['input_dim'] = 1024
print(pd.DataFrame(PARAMS['aggregators']).to_string())


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def cached_weight_files(repo):
    '''Weight files of `repo` in the local Hugging Face cache: name, path, size and snapshot commit.'''
    found = []
    try:
        cached_repos = huggingface_hub.scan_cache_dir().repos
    except Exception as e:                   # e.g. no cache directory yet
        print(f'WARNING: Hugging Face cache scan failed ({e}); weight files not recorded for {repo}')
        return found
    for r in cached_repos:
        if r.repo_id != repo:
            continue
        for rev in r.revisions:
            for f in rev.files:
                if f.file_name.endswith(('.bin', '.safetensors', '.pth', '.pt')):
                    found.append({'file': f.file_name, 'path': str(f.file_path), 'bytes': int(f.size_on_disk),
                                  'snapshot_commit': rev.commit_hash})
    return found


# UNI v1: the project's extraction wrapper (timm ViT-L/16 + hf_hub_download('MahmoodLab/UNI', 'pytorch_model.bin'))
enc_uni = UNIv1Encoder().eval()
uni_weight_path = hf_hub_download('MahmoodLab/UNI', 'pytorch_model.bin')
# UNI2-h: timm hub loader with the model-card arguments
UNI2H_KWARGS = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                    mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                    act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
enc_uni2h = timm.create_model('hf-hub:MahmoodLab/UNI2-h', pretrained=True, **UNI2H_KWARGS).eval()
for p in enc_uni2h.parameters():
    p.requires_grad = False
ENCODERS = {'UNI': enc_uni, 'UNI2-h': enc_uni2h}
for enc, m in ENCODERS.items():
    PARAMS['encoders'][enc] = int(sum(p.numel() for p in m.parameters()))

WEIGHTS = {}
for enc, repo in REPOS.items():
    files = cached_weight_files(repo)
    for f in files:
        f['sha256'] = sha256_file(f['path'])
    WEIGHTS[enc] = files
WEIGHTS['UNI_file_loaded_by_extraction_wrapper'] = {
    'path': uni_weight_path, 'snapshot_commit': os.path.basename(os.path.dirname(uni_weight_path)),
    'bytes': os.path.getsize(uni_weight_path), 'sha256': sha256_file(uni_weight_path)}
print('Encoder parameters:', PARAMS['encoders'])
for enc in REPOS:
    for f in WEIGHTS[enc]:
        print(f"{enc}: {f['file']} {f['bytes'] / 1e9:.2f} GB snapshot {f['snapshot_commit']} sha256 {f['sha256']}")
"""),
    md("## (b) Feature extraction: tiling, encoder throughput / GPU memory, end-to-end time per slide (R2-9c, R2-9e)"),
    code(r"""
# (b1) Ten PANDA slides: copy to the local disk (timed), then tile with the project's preprocessing (timed)
slide_files = sorted(f for f in os.listdir(SLIDES_DIR) if f.endswith(EXTRACTION_CONFIG['slide_ext']))
have_pt = {f[:-3] for f in os.listdir(PANDA_PT) if f.endswith('.pt')}
cands = [f for f in slide_files if f[:-len('.tiff')] in have_pt]
pool = cands if len(cands) >= N_EXTRACT_SLIDES else slide_files
sel = sorted(random.Random(SEED).sample(pool, N_EXTRACT_SLIDES))
pre = SlidePreprocessor(patch_size=EXTRACTION_CONFIG['patch_size'],
                        target_mag=EXTRACTION_CONFIG['target_magnification'],      # 20x, passed explicitly
                        min_tissue_ratio=EXTRACTION_CONFIG['min_tissue_ratio'],
                        sat_thresh=EXTRACTION_CONFIG['sat_thresh'], median_blur=EXTRACTION_CONFIG['median_blur'],
                        morph_close=EXTRACTION_CONFIG['morph_close'],
                        white_sat_thresh=EXTRACTION_CONFIG['white_sat_thresh'],
                        black_rgb_thresh=EXTRACTION_CONFIG['black_rgb_thresh'])
assert pre.target_mag == 20 and pre.patch_size == 256
SLIDES = []
for f in tqdm(sel, desc='copy + tile'):
    sid = f[:-len('.tiff')]
    dst = os.path.join(LOCAL, f)
    t0 = time.perf_counter()
    shutil.copy2(os.path.join(SLIDES_DIR, f), dst)
    t_copy = time.perf_counter() - t0
    t0 = time.perf_counter()
    slide = openslide.OpenSlide(dst)
    level, read_size, step_l0, actual_mag, obj_power = pre.get_extraction_params(slide)
    patches, coords = pre.extract_patches_and_coords(slide)
    slide.close()
    t_tile = time.perf_counter() - t0
    rec = {'slide_id': sid, 'slide_bytes': os.path.getsize(dst), 'copy_s': t_copy, 'tile_s': t_tile,
           'n_patches': len(patches), 'level': level, 'read_size': read_size, 'objective_power': obj_power,
           'effective_mag': actual_mag, 'same_tiling_as_cache': None, 'n_patches_cache': None}
    ref_path = os.path.join(PANDA_PT, f'{sid}.pt')
    if os.path.exists(ref_path):
        ref = torch.load(ref_path, map_location='cpu', weights_only=False)
        ref_c = ref['coords'].numpy() if torch.is_tensor(ref['coords']) else np.asarray(ref['coords'])
        rec['n_patches_cache'] = int(len(ref_c))
        rec['same_tiling_as_cache'] = bool(len(ref_c) == len(coords) and
                                           np.array_equal(ref_c.astype(np.int64), np.asarray(coords).astype(np.int64)))
        rec['_ref_features'] = ref['features'].float()
    rec['_patches'] = torch.from_numpy(np.stack(patches)) if len(patches) else None
    SLIDES.append(rec)
    os.remove(dst)
print(pd.DataFrame([{k: v for k, v in s.items() if not k.startswith('_')} for s in SLIDES]).round(3).to_string(index=False))
"""),
    code(r"""
# (b2) Patch-encoding throughput and peak GPU memory: both encoders on the SAME 224x224 patches
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def gpu_transform(batch_raw):
    '''GPU transform of the extraction loop (UNI_Feature_Extraction.ipynb cell 6, extract_uni_features):
    uint8 -> [0, 1] -> bilinear 224 x 224 -> ImageNet normalisation.'''
    batch_gpu = batch_raw.to(device).permute(0, 3, 1, 2).float() / 255.0
    batch_gpu = torch.nn.functional.interpolate(batch_gpu, size=(224, 224), mode='bilinear', align_corners=False)
    return (batch_gpu - MEAN) / STD


def amp_ctx(amp):
    return torch.amp.autocast('cuda') if amp else contextlib.nullcontext()


def only_on_gpu(name):
    '''Keep exactly one encoder on the GPU so that its memory is measured alone.'''
    for n, m in ENCODERS.items():
        m.to(device if n == name else 'cpu')
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


POOL = torch.cat([s['_patches'] for s in SLIDES if s['_patches'] is not None])[:N_TIMED_PATCHES]
print(f'Throughput pool: {len(POOL)} patches from {len(SLIDES)} slides (identical for both encoders)')
THROUGHPUT = []
for name, enc in ENCODERS.items():
    only_on_gpu(name)
    weights_mb = torch.cuda.memory_allocated() / 2 ** 20
    for bs in THROUGHPUT_BATCHES:
        for amp in (False, True):
            batches = [POOL[i:i + bs] for i in range(0, len(POOL), bs)]
            rec = {'encoder': name, 'batch_size': bs, 'precision': 'fp16_autocast' if amp else 'fp32',
                   'weights_gpu_mib': weights_mb}
            try:
                with torch.inference_mode(), amp_ctx(amp):
                    for b in batches[:N_WARMUP_BATCHES]:
                        enc(gpu_transform(b)).float().cpu()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    for b in batches:
                        enc(gpu_transform(b)).float().cpu()
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                n = sum(len(b) for b in batches)
                rec.update({'n_patches': n, 'seconds': dt, 'patches_per_s': n / dt, 's_per_1k_patches': 1000 * dt / n,
                            'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'oom': False})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec['oom'] = True
            THROUGHPUT.append(rec)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()})
"""),
    code(r"""
# (b3) End-to-end extraction time per slide with the production settings (fp16 autocast, batch 256):
#      read + tile (measured once in b1, identical for both encoders) + encode; check against the cached UNI v1 features
E2E = []
for name, enc in ENCODERS.items():
    only_on_gpu(name)
    with torch.inference_mode(), amp_ctx(True):            # warm-up after moving the model
        enc(gpu_transform(POOL[:E2E_BATCH])).float().cpu()
    for s in SLIDES:
        if s['_patches'] is None:
            continue
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        feats = []
        with torch.inference_mode(), amp_ctx(True):
            for b in range(0, len(s['_patches']), E2E_BATCH):
                feats.append(enc(gpu_transform(s['_patches'][b:b + E2E_BATCH])).float().cpu())
        torch.cuda.synchronize()
        t_enc = time.perf_counter() - t0
        feats = torch.cat(feats)
        rec = {'encoder': name, 'slide_id': s['slide_id'], 'n_patches': s['n_patches'], 'copy_s': s['copy_s'],
               'tile_s': s['tile_s'], 'encode_s': t_enc, 'extract_s': s['tile_s'] + t_enc,
               'extract_s_per_1k_patches': 1000 * (s['tile_s'] + t_enc) / s['n_patches'],
               'encode_s_per_1k_patches': 1000 * t_enc / s['n_patches'], 'feature_dim': int(feats.shape[1])}
        if name == 'UNI' and s.get('same_tiling_as_cache'):
            cos = F.cosine_similarity(feats, s['_ref_features'], dim=1)
            rec.update({'cos_to_cached_median': float(cos.median()), 'cos_to_cached_min': float(cos.min()),
                        'max_abs_diff_to_cached': float((feats - s['_ref_features']).abs().max())})
        E2E.append(rec)
e2e_df = pd.DataFrame(E2E)
print(e2e_df.groupby('encoder', sort=False)[['n_patches', 'tile_s', 'encode_s', 'extract_s',
                                             'extract_s_per_1k_patches']].median().round(3).to_string())
if 'cos_to_cached_median' in e2e_df:
    print('\nRe-extracted UNI v1 vs cached features (same tiling): median cosine per slide')
    print(e2e_df.loc[e2e_df['encoder'] == 'UNI', ['slide_id', 'cos_to_cached_median', 'cos_to_cached_min']].round(5).to_string(index=False))
"""),
    md("## (c) Aggregator inference time and peak GPU memory per WSI (R2-9d, R2-9e)\n\n"
       "Same forward call as the TCGA evaluation of R1_01 (`model(x, coords, temperature=0.7)`, inference mode), in fp32 "
       "and with fp16 autocast. The six aggregators of one encoder stay on the GPU together; each bag is moved to the GPU "
       "once and every aggregator is timed on it (median of 3 repeats; the first bag is also run twice as warm-up). "
       "`peak_increment` = peak allocated memory during the forward minus memory allocated before it (activations); "
       "`peak_total` also contains the six aggregators and the bag."),
    code(r"""
if 'ENCODERS' in globals():                  # the encoders are no longer needed: free CPU RAM and GPU memory
    del ENCODERS, enc_uni, enc_uni2h
    POOL = None
    for s in SLIDES:
        s.pop('_patches', None)
        s.pop('_ref_features', None)
    gc.collect()
    torch.cuda.empty_cache()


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


def load_pt(path):
    return unpack_v20_pt(torch.load(path, map_location='cpu', weights_only=False))


def load_h5(path):
    '''v20 UNI2-h loader (cell 19): features [1, N, 1536] and coords [1, N, 2], squeezed.'''
    with h5py.File(path, 'r') as f:
        return (torch.tensor(f['features'][:], dtype=torch.float32).squeeze(0),
                torch.tensor(f['coords'][:], dtype=torch.float32).squeeze(0))


have_h5 = {f[:-3] for f in os.listdir(PANDA_H5) if f.endswith('.h5')}
panda_ids = sorted(random.Random(SEED + 1).sample(sorted(have_pt & have_h5), N_PANDA_AGG))
tcga_dir = TCGA_FEAT_DIRS['cancer']
tcga_sizes = sorted(((os.path.getsize(os.path.join(tcga_dir, f)), f[:-3]) for f in os.listdir(tcga_dir) if f.endswith('.pt')),
                    reverse=True)
tcga_ids = [sid for _, sid in tcga_sizes[:N_TCGA_LARGEST]]
BAGS = {enc: {'PANDA': [], 'TCGA_DX_largest': []} for enc in ENC_DIM}
for sid in tqdm(panda_ids, desc='PANDA features (both encoders)'):
    BAGS['UNI']['PANDA'].append((sid, *load_pt(os.path.join(PANDA_PT, f'{sid}.pt')), False))
    BAGS['UNI2-h']['PANDA'].append((sid, *load_h5(os.path.join(PANDA_H5, f'{sid}.h5')), False))
for sid in tqdm(tcga_ids, desc='TCGA DX largest bags (UNI v1)'):
    x, c = load_pt(os.path.join(tcga_dir, f'{sid}.pt'))
    BAGS['UNI']['TCGA_DX_largest'].append((sid, x, c, False))
    BAGS['UNI2-h']['TCGA_DX_largest'].append((sid, None, c, True))     # synthetic 1536-d features, same N and coords


def load_agg(enc, a):
    CONFIG['input_dim'] = ENC_DIM[enc]
    try:
        m, _ = create_model(f'{a}_bestHP', 'best')
    finally:
        CONFIG['input_dim'] = 1024
    path = f'{CKPT_DIRS[enc]}/{a}_bestHP_fold0_epoch.pt'
    if os.path.exists(path):
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['best_model_state_dict'], strict=True)
        source = 'seed-42 checkpoint, fold 0, best epoch'
    else:
        source = 'random initialisation (timing only; checkpoint missing)'
    return m.to(device).eval(), source


def timed_forward(m, x, c, amp):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    with torch.inference_mode(), amp_ctx(amp):
        for _ in range(AGG_REPEATS):
            t0 = time.perf_counter()
            m(x, c, temperature=T_ATTN)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated()
    return 1000 * float(np.median(times)), (peak - base) / 2 ** 20, peak / 2 ** 20


AGG_RAW, AGG_SOURCE = [], {}
for enc, dim in ENC_DIM.items():
    mods = {}
    for a in AGGS:
        mods[a], AGG_SOURCE[f'{enc}/{a}'] = load_agg(enc, a)
    for cohort, bags in BAGS[enc].items():
        for i, (sid, x_cpu, c_cpu, synthetic) in enumerate(tqdm(bags, desc=f'{enc} {cohort}')):
            c = c_cpu.to(device)
            if synthetic:
                g = torch.Generator(device=device).manual_seed(zlib.crc32(sid.encode()))
                x = torch.randn(c.shape[0], dim, device=device, generator=g)
            else:
                x = x_cpu.to(device)
            assert x.shape[1] == dim, (enc, sid, x.shape)
            for a, m in mods.items():
                for amp in (False, True):
                    if i == 0:
                        for _ in range(2):
                            timed_forward(m, x, c, amp)
                    ms, inc_mib, peak_mib = timed_forward(m, x, c, amp)
                    AGG_RAW.append({'encoder': enc, 'cohort': cohort, 'aggregator': a,
                                    'precision': 'fp16_autocast' if amp else 'fp32', 'slide_id': sid,
                                    'n_patches': int(x.shape[0]), 'synthetic_features': synthetic,
                                    'ms': ms, 'peak_increment_mib': inc_mib, 'peak_total_mib': peak_mib})
            del x, c
    del mods
    torch.cuda.empty_cache()
agg_df = pd.DataFrame(AGG_RAW)
print('Aggregator weights:', AGG_SOURCE)
print(agg_df.groupby(['encoder', 'cohort', 'precision', 'aggregator'], sort=False)
      [['n_patches', 'ms', 'peak_increment_mib']].median().round(2).to_string())
"""),
    md("## (d) Storage per patch, per slide and per cache (R2-9g)"),
    code(r"""
def scan_sizes(d):
    if not os.path.isdir(d):
        return np.array([], dtype=np.int64)
    with os.scandir(d) as it:
        return np.array([e.stat().st_size for e in it if e.is_file() and e.name.endswith(('.pt', '.h5'))], dtype=np.int64)


STORAGE, SIZES = {}, {}
for name, d in STORAGE_DIRS.items():
    t0 = time.time()
    s = scan_sizes(d)
    SIZES[name] = s
    STORAGE[name] = {'path': d, 'n_files': int(len(s)), 'total_bytes': int(s.sum()),
                     'median_bytes_per_slide': float(np.median(s)) if len(s) else None,
                     'mean_bytes_per_slide': float(s.mean()) if len(s) else None,
                     'scan_seconds': round(time.time() - t0, 1)}
    print(f"{name}: {len(s)} files, {s.sum() / 1e9:.2f} GB, median {(STORAGE[name]['median_bytes_per_slide'] or 0) / 1e6:.2f} MB per slide")

ex_pt = torch.load(os.path.join(PANDA_PT, f'{panda_ids[0]}.pt'), map_location='cpu', weights_only=False)
with h5py.File(os.path.join(PANDA_H5, f'{panda_ids[0]}.h5'), 'r') as f:
    h5_feat_dtype, h5_coord_dtype = f['features'].dtype, f['coords'].dtype
    h5_dim, h5_compression = int(f['features'].shape[-1]), f['features'].compression
BYTES_PER_PATCH = {
    'UNI': {'feature_dim': int(ex_pt['features'].shape[-1]), 'feature_dtype': str(ex_pt['features'].dtype),
            'feature_bytes': int(ex_pt['features'].shape[-1] * ex_pt['features'].element_size()),
            'coord_bytes': int(2 * ex_pt['coords'].element_size()), 'container': '.pt (torch.save)'},
    'UNI2-h': {'feature_dim': h5_dim, 'feature_dtype': str(h5_feat_dtype), 'feature_bytes': int(h5_dim * h5_feat_dtype.itemsize),
               'coord_bytes': int(2 * h5_coord_dtype.itemsize), 'container': f'.h5 (compression: {h5_compression})'}}
for v in BYTES_PER_PATCH.values():
    v['total_bytes'] = v['feature_bytes'] + v['coord_bytes']
print(json.dumps(BYTES_PER_PATCH, indent=1))

if os.path.exists(R1_01_PROBS):
    pf = pd.read_csv(R1_01_PROBS, usecols=['slide_id', 'cohort', 'n_patches']).drop_duplicates('slide_id')
    TCGA_N = {'source': 'R1_01 per_fold_probs.csv (exact)',
              'median_dx': float(pf.loc[pf['cohort'] == 'cancer', 'n_patches'].median()),
              'median_ts': float(pf.loc[pf['cohort'] == 'benign', 'n_patches'].median())}
else:
    per = BYTES_PER_PATCH['UNI']['total_bytes']
    TCGA_N = {'source': 'estimated from file size / bytes per patch (R1_01 output not found)',
              'median_dx': float(np.median(SIZES['TCGA DX UNI v1 (.pt, ours)']) / per),
              'median_ts': float(np.median(SIZES['TCGA TS UNI v1 (.pt, ours)']) / per)}
print('TCGA bag sizes (UNI v1 pipeline):', TCGA_N)
"""),
    md("## Assemble `benchmark.json` and `benchmark_table.csv` (Table 12 rows)"),
    code(r"""
REFERENCE_VALUES = {   # documented elsewhere, NOT measured by this notebook; kept for the Table 12 footnotes
    'tcga_uni2h_provider_archive_bytes': {
        'value': 24572426954, 'unit': 'bytes',
        'source': 'MahmoodLab/UNI2-h-features TCGA/TCGA-PRAD.tar.gz, Hugging Face listing 2026-10-30 (08_execution_readiness.md Sec. 3.1)'},
    'tcga_dx_streaming_extraction_min_per_slide': {
        'value': 2.3, 'unit': 'min',
        'source': 'GDC download + UNI v1 extraction, 4 workers, feature-file timestamps 21-22 May 2026 (08_execution_readiness.md Sec. 4.1); GPU not logged'},
}
NOTES = [
    'PANDA/TCGA UNI v1 features of the paper were extracted Jan-May 2026 without a pinned Hugging Face revision; '
    'hugging_face.*.default_revision_sha and weights.* record the CURRENT revision and files, not necessarily those used then.',
    'UNI2-h features of the paper are the provider pre-computed features (different tiling pipeline); the UNI2-h '
    'extraction timing here is UNI2-h run on our patches (encoder cost only).',
    'UNI2-h aggregators on TCGA are timed with synthetic 1536-d features of the UNI v1 bag sizes and coordinates '
    '(timing only); provider UNI2-h TCGA bags are smaller (median ratio ~0.61), so these times are conservative.',
    'Extraction time excludes the Drive-to-local copy (reported separately as copy_time_per_slide).',
    'TCGA total cost = PANDA-measured extraction rate per 1k patches x bag size + measured aggregation; TCGA DX are 40x '
    'scans whose tiles are read at 512 px and resized, so the extraction part is a lower bound.',
    'TCGA UNI v1 cache = CLAM_TR_Features/TCGA_PRAD/uni_20x (+ uni_20x_benign), as in R1_01; TCGA_PRAD/UNI_features is empty.',
]
ROWS = []


def add(quantity, value, unit, encoder='', aggregator='', cohort='', precision='', batch_size='', statistic='', n='', notes=''):
    ROWS.append({'quantity': quantity, 'encoder': encoder, 'aggregator': aggregator, 'cohort': cohort,
                 'precision': precision, 'batch_size': batch_size, 'statistic': statistic, 'n': n,
                 'value': None if value is None else float(value), 'unit': unit, 'notes': notes})


for enc, n in PARAMS['encoders'].items():
    add('encoder_parameters', n, 'parameters', encoder=enc)
for enc, d in PARAMS['aggregators'].items():
    for a, n in d.items():
        add('aggregator_parameters', n, 'parameters', encoder=enc, aggregator=a, notes=f'input dimension {ENC_DIM[enc]}')
for enc in ENC_DIM:
    r0 = next(r for r in THROUGHPUT if r['encoder'] == enc)
    add('encoder_weights_gpu_memory', r0['weights_gpu_mib'], 'MiB', encoder=enc, notes='fp32 weights resident on the GPU')
for r in THROUGHPUT:
    common = dict(encoder=r['encoder'], precision=r['precision'], batch_size=r['batch_size'])
    if r['oom']:
        add('encoder_throughput', None, 'patches/s', notes='out of memory', **common)
        continue
    add('encoder_throughput', r['patches_per_s'], 'patches/s', n=r['n_patches'],
        notes='224x224 patches; includes host-to-device copy, GPU resize/normalisation and copy of features to CPU', **common)
    add('encoder_time_per_1k_patches', r['s_per_1k_patches'], 's', n=r['n_patches'], **common)
    add('encoder_peak_gpu_memory', r['peak_gpu_mib'], 'MiB', n=r['n_patches'],
        notes='torch.cuda.max_memory_allocated, includes the weights', **common)

e2e_df = pd.DataFrame(E2E)
PANDA10 = f'PANDA ({e2e_df["slide_id"].nunique()} slides)'
for enc, g in e2e_df.groupby('encoder', sort=False):
    common = dict(encoder=enc, cohort=PANDA10, precision='fp16_autocast', batch_size=E2E_BATCH, statistic='median', n=len(g))
    add('extraction_time_per_slide', g['extract_s'].median(), 's',
        notes='read + tile (project preprocessing, 20x) + encode; slide already on local disk', **common)
    add('extraction_encode_time_per_slide', g['encode_s'].median(), 's', **common)
    add('extraction_time_per_1k_patches', g['extract_s_per_1k_patches'].median(), 's', **common)
    add('encode_time_per_1k_patches', g['encode_s_per_1k_patches'].median(), 's', **common)
    if enc == 'UNI' and 'cos_to_cached_median' in g:
        add('reextracted_vs_cached_cosine', g['cos_to_cached_median'].median(), 'cosine', statistic='median over slides of per-slide median',
            n=int(g['cos_to_cached_median'].notna().sum()), encoder=enc, cohort=PANDA10,
            notes='UNI v1 features re-extracted now (current revision) vs cached features, same tiling')
g0 = e2e_df.drop_duplicates('slide_id')
add('tile_time_per_slide', g0['tile_s'].median(), 's', cohort=PANDA10, statistic='median', n=len(g0),
    notes='OpenSlide read + tissue segmentation + patch filtering; identical for both encoders')
add('copy_time_per_slide', g0['copy_s'].median(), 's', cohort=PANDA10, statistic='median', n=len(g0),
    notes='Google Drive to local disk; not included in the extraction time')
add('patches_per_slide', g0['n_patches'].median(), 'patches', cohort=PANDA10, statistic='median', n=len(g0), notes='our tiling')

agg_df = pd.DataFrame(AGG_RAW)
for (enc, cohort, a, prec), g in agg_df.groupby(['encoder', 'cohort', 'aggregator', 'precision'], sort=False):
    note = AGG_SOURCE[f'{enc}/{a}']
    if g['synthetic_features'].any():
        note = 'synthetic 1536-d features with the UNI v1 TCGA bag sizes and coordinates (timing only); ' + note
    common = dict(encoder=enc, aggregator=a, cohort=cohort, precision=prec, n=len(g))
    add('wsi_inference_time', g['ms'].median(), 'ms', statistic='median', notes=note, **common)
    add('wsi_inference_time', g['ms'].max(), 'ms', statistic='max', notes=note, **common)
    add('wsi_activation_gpu_memory', g['peak_increment_mib'].median(), 'MiB', statistic='median',
        notes='peak during the forward minus memory allocated before it', **common)
    add('wsi_peak_gpu_memory', g['peak_total_mib'].max(), 'MiB', statistic='max',
        notes='includes the six resident aggregators and the bag', **common)
for (enc, cohort), g in agg_df.drop_duplicates(['encoder', 'cohort', 'slide_id']).groupby(['encoder', 'cohort'], sort=False):
    add('patches_per_slide', g['n_patches'].median(), 'patches', encoder=enc, cohort=cohort, statistic='median', n=len(g),
        notes='provider tiling' if (enc == 'UNI2-h' and cohort == 'PANDA') else 'our tiling')

for enc in ENC_DIM:
    ext = e2e_df[e2e_df['encoder'] == enc]
    rate = ext['extract_s_per_1k_patches'].median()
    for a in AGGS:
        sel_ = (agg_df['encoder'] == enc) & (agg_df['aggregator'] == a) & (agg_df['precision'] == 'fp32')
        pa = agg_df[sel_ & (agg_df['cohort'] == 'PANDA')]
        add('total_inference_cost_per_slide', ext['extract_s'].median() + pa['ms'].median() / 1000, 's',
            encoder=enc, aggregator=a, cohort='PANDA', precision='extraction fp16_autocast + aggregation fp32',
            statistic='median extraction (10 slides) + median aggregation (50 slides)', notes='measured; slide on local disk')
        tc = agg_df[sel_ & (agg_df['cohort'] == 'TCGA_DX_largest')]
        tot = rate * tc['n_patches'].values / 1000 + tc['ms'].values / 1000
        add('total_inference_cost_per_slide', float(np.median(tot)), 's', encoder=enc, aggregator=a, cohort='TCGA_DX_largest',
            precision='extraction fp16_autocast + aggregation fp32', statistic=f'median over the {len(tc)} largest bags', n=len(tc),
            notes='derived: PANDA-measured extraction rate x bag size + measured aggregation (lower bound, see notes)')

for enc, v in BYTES_PER_PATCH.items():
    add('storage_bytes_per_patch', v['total_bytes'], 'bytes', encoder=enc,
        notes=f"{v['feature_dim']} x {v['feature_dtype']} features + coordinates; {v['container']}")
for name, v in STORAGE.items():
    add('storage_cache_total', v['total_bytes'], 'bytes', cohort=name, n=v['n_files'], notes=v['path'])
    add('storage_per_slide', v['median_bytes_per_slide'], 'bytes', cohort=name, statistic='median', n=v['n_files'])
add('tcga_patches_per_slide', TCGA_N['median_dx'], 'patches', encoder='UNI', cohort='TCGA DX', statistic='median', notes=TCGA_N['source'])
add('tcga_patches_per_slide', TCGA_N['median_ts'], 'patches', encoder='UNI', cohort='TCGA TS', statistic='median', notes=TCGA_N['source'])
for k, v in REFERENCE_VALUES.items():
    add(k, v['value'], v['unit'], statistic='reference (not measured here)', notes=v['source'])


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


BENCH = {
    'env': {**ENV, 'finished': datetime.now().isoformat(timespec='seconds')},
    'hugging_face': HF_INFO, 'weights': WEIGHTS, 'params': PARAMS,
    'settings': {'seed': SEED, 'n_extract_slides': N_EXTRACT_SLIDES, 'n_panda_aggregator_slides': N_PANDA_AGG,
                 'n_tcga_largest': N_TCGA_LARGEST, 'throughput_batches': THROUGHPUT_BATCHES,
                 'n_timed_patches': N_TIMED_PATCHES, 'n_warmup_batches': N_WARMUP_BATCHES, 'e2e_batch': E2E_BATCH,
                 'aggregator_repeats': AGG_REPEATS, 'attention_temperature': T_ATTN,
                 'extraction_config': EXTRACTION_CONFIG, 'uni2h_timm_kwargs': {k: str(v) for k, v in UNI2H_KWARGS.items()}},
    'extraction_slides': [{k: v for k, v in s.items() if not k.startswith('_')} for s in SLIDES],
    'throughput': THROUGHPUT, 'end_to_end': E2E,
    'aggregator_weights': AGG_SOURCE, 'aggregator_slides': {'PANDA': panda_ids, 'TCGA_DX_largest': tcga_ids},
    'aggregator_raw': AGG_RAW, 'storage': STORAGE, 'bytes_per_patch': BYTES_PER_PATCH, 'tcga_bag_sizes': TCGA_N,
    'reference_values': REFERENCE_VALUES, 'notes': NOTES,
}
table = pd.DataFrame(ROWS)
blob = json.dumps(BENCH, indent=1, default=_jsonable)
csv_text = table.to_csv(index=False)
for t in (blob, csv_text):                      # token-free assertion before anything is written
    assert HF_TOKEN not in t and not re.search(r'hf_[A-Za-z0-9]{20,}', t), 'a token string is in the output: nothing saved'
with open(f'{OUT_DIR}/benchmark.json', 'w') as fh:
    fh.write(blob)
with open(f'{OUT_DIR}/benchmark_table.csv', 'w') as fh:
    fh.write(csv_text)
pd.set_option('display.max_colwidth', 60)
print(table.drop(columns=['notes']).to_string(index=False))
print(f'\nSaved {OUT_DIR}/benchmark.json and benchmark_table.csv ({len(table)} rows).')
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "L4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
text = json.dumps(nb, indent=1, ensure_ascii=False)
assert not TOKEN_RE.search(text), "token left in notebook"
for c in nb["cells"]:                     # every code cell must at least compile
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "<cell>", "exec")
OUT.write_text(text, encoding="utf-8")
print("wrote", OUT, len(cells), "cells")
