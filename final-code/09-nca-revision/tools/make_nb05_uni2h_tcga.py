"""Build R1_05_tcga_uni2h_archive_route.ipynb (NCA revision R1, UNI2-h half of the 12-configuration TCGA-PRAD evaluation).

Two feature arms for the 426 labelled TCGA-PRAD diagnostic (DX) slides:
  * PRIMARY  (feature_source = reproduced_clam_pipeline): every DX slide is self-extracted from GDC with the provider's
    TRAINING-side pipeline as identified in ia05 (official CLAM patching, level 0, sthresh 8 / mthresh 7 / close 4 /
    a_t 4 / a_h 16, four_pt, padding; 256 px at 20x = 512 level-0 px on 40x slides, resized 512 -> 256 -> 224) and
    UNI2-h at the transform/precision variant that passed gate B20. The 118 benign Tissue Slides (and the R1_07 tumour
    Tissue Slides) use the same pipeline, so training, DX and TS features share one pipeline.
  * SENSITIVITY (feature_source = provider_trident_archive): the public MahmoodLab/UNI2-h-features TCGA-PRAD archive,
    which was produced with the TRIDENT toolkit (h5 attrs: savetodir .../trident/20x_256px_0px_overlap), i.e. a
    different toolkit from the CLAM pipeline behind the PANDA training features.

Gates: B20 (feature-level reproduction on 4 PANDA slides), B21 (provider 20x convention on TCGA, read from the h5 attrs),
archive completeness / shape gate (426/426, [1,N,1536], coords), checkpoint-reproduction gate (each UNI2-h checkpoint
reproduces its recorded PANDA fold QWK on the provider PANDA features), plus provenance capture of every h5 attribute.

Usage:  python make_nb05_uni2h_tcga.py [PROJECT_ROOT]
The cell texts are module-level constants so that make_nb07_frozen_tumour_control.py and test_nb05_nb07_cells.py can
import exactly the same text (no divergence between notebooks and tests).
"""
import base64
import hashlib
import json
import re
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[3]
TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")
CLAM_VENDOR_FILES = ["create_patches_fp.py", "wsi_core/__init__.py", "wsi_core/WholeSlideImage.py",
                     "wsi_core/wsi_utils.py", "wsi_core/util_classes.py", "wsi_core/batch_process_utils.py",
                     "utils/__init__.py", "utils/file_utils.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def v20_model_cells(root):
    """Cells 21 / 23 / 25 of the v20 UNI2-h notebook, verbatim (checkpoints load with strict=True)."""
    nb = json.loads((root / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI2h_Colab.ipynb").read_text(encoding="utf-8"))
    src = lambda i: "".join(nb["cells"][i]["source"])
    assert "class GatedAttention" in src(21) and "class DualBranchModel" in src(23) and "def create_model" in src(25)
    for i in (21, 23, 25):
        assert TOKEN_RE.search(src(i)) is None
    return [src(21), src(23), src(25)]


def clam_vendor_literal(root):
    """{relpath: [sha256, base64(zlib(bytes))]} for the CLAM files needed by create_patches_fp.seg_and_patch."""
    out = {}
    for rel in CLAM_VENDOR_FILES:
        data = (root / "CLAM-master/clam-framework" / rel).read_bytes()
        out[rel] = [hashlib.sha256(data).hexdigest(), base64.b64encode(zlib.compress(data, 9)).decode("ascii")]
    return out


# =====================================================================================================================
# SHARED CELLS (identical text in R1_05 and R1_07)
# =====================================================================================================================

CELL_SETUP = r"""
# ---- Step 0: setup (Drive, Hugging Face token, packages, versions, GPU) ----
import subprocess, sys, os, time, json, platform, shutil
T_START = time.time()
_r = subprocess.run(['apt-get', 'install', '-y', '-q', 'openslide-tools', 'aria2'], capture_output=True, text=True)
print('apt openslide-tools + aria2:', 'ok' if _r.returncode == 0 else _r.stderr[-300:])
_r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openslide-python', 'h5py', 'timm',
                     'opencv-python-headless', 'huggingface_hub', 'requests'], capture_output=True, text=True)
print('pip:', 'ok' if _r.returncode == 0 else _r.stderr[-500:])
try:
    import openslide
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openslide-bin'], capture_output=True)
    import openslide

from google.colab import drive
drive.mount('/content/drive')
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get('HF_TOKEN')          # Colab Secrets; never printed, never written to any file
except Exception as _e:
    HF_TOKEN = None
    print('Colab Secrets error:', type(_e).__name__)
assert HF_TOKEN and HF_TOKEN.startswith('hf_'), ('Add your Hugging Face token to Colab Secrets under the name HF_TOKEN '
                                                 '(key icon on the left) and allow this notebook to access it.')
from huggingface_hub import login as _hf_login
_hf_login(token=HF_TOKEN, add_to_git_credential=False)

import numpy as np, pandas as pd, h5py, cv2, PIL, sklearn, scipy, requests
import torch, torch.nn as nn, torch.nn.functional as F
import timm, huggingface_hub
from tqdm.auto import tqdm
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GPU = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if device.type == 'cuda' else 0.0
try:
    import psutil
    RAM_GB = psutil.virtual_memory().total / 1e9
except Exception:
    RAM_GB = float('nan')
VERSIONS = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'timm': timm.__version__,
            'numpy': np.__version__, 'pandas': pd.__version__, 'h5py': h5py.__version__, 'opencv': cv2.__version__,
            'pillow': PIL.__version__, 'sklearn': sklearn.__version__, 'scipy': scipy.__version__,
            'huggingface_hub': huggingface_hub.__version__, 'openslide_python': openslide.__version__,
            'openslide_library': getattr(openslide, '__library_version__', '?'), 'gpu': GPU, 'vram_gb': round(VRAM_GB, 1),
            'ram_gb': round(RAM_GB, 1), 'cpus': os.cpu_count(), 'content_disk_free_gb': round(shutil.disk_usage('/content').free / 1e9, 1)}
print(json.dumps(VERSIONS, indent=1))
"""

CELL_HELPERS = r"""
# ============================================================
# R1 shared helpers (pure python / numpy / h5py). Identical text in R1_05 and R1_07.
# CPU-tested by tools/test_nb05_nb07_cells.py (no GPU, no network).
# ============================================================
import os, re, io, sys, json, time, math, glob, zlib, base64, shutil, hashlib, tarfile, datetime
import numpy as np

TOKEN_RE = re.compile(r'hf_[A-Za-z0-9]{20,}')
N_CLASSES = 6
PROB_COLS = [f'prob_{i}' for i in range(N_CLASSES)]
GDC_FILES_ENDPOINT = 'https://api.gdc.cancer.gov/files'
GDC_DATA_ENDPOINT = 'https://api.gdc.cancer.gov/data'
GDC_DEFAULT_FIELDS = ['file_id', 'file_name', 'file_size', 'md5sum', 'data_type', 'data_format', 'experimental_strategy',
                      'access', 'cases.submitter_id', 'cases.case_id', 'cases.samples.sample_type',
                      'cases.samples.submitter_id']


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def assert_no_token(text, where=''):
    assert TOKEN_RE.search(text) is None, f'a Hugging Face token string was found in {where}; refusing to continue'


def to_py(v):
    # numpy / bytes attribute values -> JSON-serialisable python values
    if isinstance(v, bytes):
        return v.decode('utf-8', 'replace')
    if isinstance(v, np.ndarray):
        return [to_py(x) for x in v.tolist()] if v.dtype.kind in 'OSU' else v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [to_py(x) for x in v]
    return v


def attrs_to_dict(attrs):
    return {str(k): to_py(v) for k, v in attrs.items()}


def _json_default(o):
    return to_py(o) if isinstance(o, (np.ndarray, np.generic, bytes)) else str(o)


def json_dump(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def free_gb(path):
    try:
        return shutil.disk_usage(path).free / 1e9
    except Exception:
        return float('nan')


# ---------- archive member selection ----------
def slide_stem(member_name):
    base = os.path.basename(str(member_name))
    return base[:-3] if base.endswith('.h5') else os.path.splitext(base)[0]


def select_needed_members(member_names, wanted_ids):
    # members whose stem is a wanted slide id, in archive order (first occurrence); returns (needed, skipped, missing)
    wanted, needed, skipped, seen = set(wanted_ids), [], [], set()
    for m in member_names:
        s = slide_stem(m)
        if s in wanted and s not in seen:
            needed.append(m)
            seen.add(s)
        else:
            skipped.append(m)
    return needed, skipped, sorted(wanted - seen)


# ---------- coordinate conventions (gate B21) ----------
def min_positive_step(values):
    v = np.unique(np.asarray(values, dtype=np.int64).ravel())
    d = np.diff(v)
    d = d[d > 0]
    return int(d.min()) if d.size else None


def footprint_from_attrs(attrs):
    # level-0 patch footprint declared in h5 coords attributes (TRIDENT: patch_size_level0; CLAM: patch_size x downsample)
    if not attrs:
        return None
    if 'patch_size_level0' in attrs:
        return int(np.ravel(attrs['patch_size_level0'])[0])
    if 'patch_size' in attrs:
        ds = float(np.ravel(attrs.get('downsample', [1.0]))[0])
        return int(round(float(np.ravel(attrs['patch_size'])[0]) * ds))
    return None


def coord_step_info(coords, attrs=None):
    c = np.asarray(coords, dtype=np.int64).reshape(-1, 2)
    sx, sy = (min_positive_step(c[:, 0]), min_positive_step(c[:, 1])) if c.size else (None, None)
    obs = [s for s in (sx, sy) if s]
    step = min(obs) if obs else None
    fp = footprint_from_attrs(attrs)
    return {'n': int(c.shape[0]), 'min_step_x': sx, 'min_step_y': sy, 'observed_step': step,
            'grid_multiple_of_step': bool(step and np.all(c % step == 0)),
            'attr_footprint': fp, 'attr_consistent': None if (fp is None or step is None) else bool(fp == step),
            'x_min': int(c[:, 0].min()) if c.size else None, 'y_min': int(c[:, 1].min()) if c.size else None}


B21_ATTR_KEYS = ('level0_magnification', 'target_magnification', 'patch_size', 'patch_size_level0', 'patch_level',
                 'overlap', 'savetodir')


def b21_row(slide_id, provider_coords, provider_attrs, our_coords):
    p = coord_step_info(provider_coords, provider_attrs)
    o = coord_step_info(our_coords)
    prov_step = p['attr_footprint'] if p['attr_footprint'] is not None else p['observed_step']
    return {'slide_id': slide_id, 'provider_step_level0': prov_step, 'provider_observed_step': p['observed_step'],
            'provider_attr_consistent': p['attr_consistent'], 'provider_grid_multiple': p['grid_multiple_of_step'],
            'our_step_level0': o['observed_step'], 'our_grid_multiple': o['grid_multiple_of_step'],
            'n_provider': p['n'], 'n_ours': o['n'],
            'provider_attrs': {k: (provider_attrs or {}).get(k) for k in B21_ATTR_KEYS if k in (provider_attrs or {})},
            'equal': bool(prov_step is not None and o['observed_step'] is not None and prov_step == o['observed_step'])}


def b21_verdict(rows, min_frac=0.95, min_slides=5):
    usable = [r for r in rows if r['provider_step_level0'] is not None and r['our_step_level0'] is not None]
    frac = float(np.mean([r['equal'] for r in usable])) if usable else 0.0
    return {'n_checked': len(rows), 'n_usable': len(usable), 'frac_equal': frac, 'min_frac': min_frac,
            'min_slides': min_slides, 'PASS': bool(len(usable) >= min_slides and frac >= min_frac)}


# ---------- tiling overlap on a lattice (E26b, as ia03 on PANDA) ----------
def lattice_keys(coords, footprint, lattice=32):
    # lattice cells (lattice x lattice level-0 px) whose CENTRE lies inside a patch [x, x+fp) x [y, y+fp)
    c = np.asarray(coords, dtype=np.int64).reshape(-1, 2)
    if c.shape[0] == 0 or not footprint:
        return np.zeros(0, dtype=np.int64)
    L, fp = int(lattice), int(footprint)
    i0 = -((L - 2 * c) // (2 * L))              # first cell whose centre >= x       (ceil((2x - L) / 2L))
    i1 = -((L - 2 * (c + fp)) // (2 * L))       # first cell whose centre >= x + fp  (exclusive end)
    n = i1 - i0
    nmax = int(n.max())
    if nmax <= 0:
        return np.zeros(0, dtype=np.int64)
    off = np.arange(nmax, dtype=np.int64)
    ix, vx = i0[:, 0:1] + off[None, :], off[None, :] < n[:, 0:1]
    iy, vy = i0[:, 1:2] + off[None, :], off[None, :] < n[:, 1:2]
    S = np.int64(1) << 24
    keys = (ix[:, :, None] + S) * (2 * S) + (iy[:, None, :] + S)
    return np.unique(keys[vx[:, :, None] & vy[:, None, :]])


def grid_compare(coords_a, fp_a, coords_b, fp_b, lattice=32):
    ka, kb = lattice_keys(coords_a, fp_a, lattice), lattice_keys(coords_b, fp_b, lattice)
    inter = int(np.intersect1d(ka, kb, assume_unique=True).size)
    union = int(ka.size + kb.size - inter)
    na = int(np.asarray(coords_a).reshape(-1, 2).shape[0])
    nb = int(np.asarray(coords_b).reshape(-1, 2).shape[0])
    return {'n_a': na, 'n_b': nb, 'ratio_a_over_b': (na / nb) if nb else None, 'cells_a': int(ka.size),
            'cells_b': int(kb.size), 'cells_inter': inter, 'jaccard': (inter / union) if union else None,
            'frac_a_in_b': (inter / ka.size) if ka.size else None, 'frac_b_in_a': (inter / kb.size) if kb.size else None}


# ---------- GDC ----------
def build_gdc_files_query(project='TCGA-PRAD', data_type='Slide Image', experimental_strategy='Tissue Slide',
                          sample_types=('Primary Tumor',), data_format='SVS', size=2000, offset=0, fields=None):
    content = [{'op': 'in', 'content': {'field': 'cases.project.project_id', 'value': [project]}},
               {'op': 'in', 'content': {'field': 'data_type', 'value': [data_type]}},
               {'op': 'in', 'content': {'field': 'experimental_strategy', 'value': [experimental_strategy]}},
               {'op': 'in', 'content': {'field': 'cases.samples.sample_type', 'value': list(sample_types)}}]
    if data_format:
        content.append({'op': 'in', 'content': {'field': 'data_format', 'value': [data_format]}})
    payload = {'filters': {'op': 'and', 'content': content}, 'fields': ','.join(fields or GDC_DEFAULT_FIELDS),
               'format': 'JSON', 'size': int(size), 'from': int(offset)}
    return GDC_FILES_ENDPOINT, payload


def gdc_query_all(post, max_pages=50, **query_kwargs):
    # paginate a GDC /files query; post(url, payload) -> parsed JSON (injected: requests in Colab, a fake in the tests)
    hits, offset = [], 0
    for _ in range(max_pages):
        url, payload = build_gdc_files_query(offset=offset, **query_kwargs)
        data = post(url, payload)['data']
        hits += data['hits']
        offset += len(data['hits'])
        if not data['hits'] or offset >= int(data['pagination']['total']):
            break
    return hits


def parse_tcga_slide_barcode(slide_id):
    base = os.path.basename(str(slide_id))
    base = base[:-4] if base.lower().endswith('.svs') else base
    base = base.split('.')[0]
    p = base.split('-')
    if len(p) < 6 or p[0] != 'TCGA':
        return None
    return {'barcode': base, 'patient': '-'.join(p[:3]), 'sample_code': p[3][:2], 'vial': p[3][2:], 'portion': p[4],
            'slide_code': p[5], 'slide_type': re.sub(r'[0-9]+$', '', p[5])}


def is_primary_tumour_tissue_slide(slide_id):
    b = parse_tcga_slide_barcode(slide_id)
    return bool(b and b['sample_code'] == '01' and b['slide_code'].startswith('TS'))


def gdc_hits_to_manifest(hits, patients=None):
    # all rows (sorted) + rows kept: primary-tumour (01) frozen Tissue Slides (TS*) of the given patients
    rows = []
    for h in hits:
        fname = h['file_name']
        sid = fname[:-4] if fname.lower().endswith('.svs') else fname
        b = parse_tcga_slide_barcode(sid) or {}
        cases = h.get('cases') or [{}]
        stypes = sorted({s.get('sample_type') for c in cases for s in (c.get('samples') or []) if s.get('sample_type')})
        rows.append({'slide_id': sid, 'gdc_file_uuid': h['file_id'], 'file_name': fname,
                     'file_size_bytes': int(h.get('file_size') or 0), 'md5sum': h.get('md5sum', ''),
                     'submitter_id': cases[0].get('submitter_id', b.get('patient')), 'patient_from_barcode': b.get('patient'),
                     'sample_code': b.get('sample_code'), 'slide_code': b.get('slide_code'), 'sample_types': ';'.join(stypes),
                     'is_tumour_ts': is_primary_tumour_tissue_slide(sid)})
    rows.sort(key=lambda r: r['slide_id'])
    kept = [r for r in rows if r['is_tumour_ts'] and r['submitter_id'] == r['patient_from_barcode']]
    if patients is not None:
        P = set(patients)
        kept = [r for r in kept if r['submitter_id'] in P]
    return rows, kept


# ---------- feature files ----------
def read_feature_file(path, with_features=True, mmap=False):
    # provider h5 ([1,N,D] / [1,N,2], v20 squeeze(0)) or plain [N,D]; our .pt dict {'features','coords'}
    info = {'path': path}
    if path.endswith('.h5'):
        import h5py
        with h5py.File(path, 'r') as f:
            info['keys'] = sorted(f.keys())
            info['file_attrs'] = attrs_to_dict(f.attrs)
            info['coords_attrs'] = attrs_to_dict(f['coords'].attrs)
            info['features_shape'] = list(f['features'].shape)
            coords = np.asarray(f['coords'][()])
            feats = np.asarray(f['features'][()], dtype=np.float32) if with_features else None
    elif path.endswith('.pt'):
        import torch
        try:
            d = torch.load(path, map_location='cpu', weights_only=False, mmap=mmap)
        except Exception:                     # mmap unsupported (old torch / FUSE): plain load
            d = torch.load(path, map_location='cpu', weights_only=False)
        f_ = d['features'] if isinstance(d, dict) else d
        c_ = d.get('coords') if isinstance(d, dict) else None
        info['keys'] = sorted(d.keys()) if isinstance(d, dict) else ['<tensor>']
        info['features_shape'] = list(f_.shape)
        info['coords_attrs'] = {}
        feats = (f_.float().numpy() if hasattr(f_, 'float') else np.asarray(f_, dtype=np.float32)) if with_features else None
        if c_ is None:
            coords = np.zeros((int(f_.shape[-2]), 2), dtype=np.float32)
        else:
            coords = c_.numpy() if hasattr(c_, 'numpy') else np.asarray(c_)
    else:
        raise ValueError(f'unknown feature file type: {path}')
    if feats is not None and feats.ndim == 3 and feats.shape[0] == 1:
        feats = feats[0]
    if coords.ndim == 3 and coords.shape[0] == 1:
        coords = coords[0]
    coords = np.asarray(coords).reshape(-1, 2)
    if feats is not None:
        assert feats.ndim == 2 and feats.shape[0] == coords.shape[0], (path, feats.shape, coords.shape)
    return feats, coords.astype(np.float32), info


def verify_provider_h5(path, feat_dim=1536):
    # gate: features [1,N,feat_dim], coords [1,N,2], N > 0; returns (ok, provenance info with every attribute)
    import h5py
    try:
        with h5py.File(path, 'r') as f:
            fs, cs = tuple(f['features'].shape), tuple(f['coords'].shape)
            ok = (len(fs) == 3 and fs[0] == 1 and fs[2] == feat_dim and fs[1] > 0 and len(cs) == 3 and cs[0] == 1
                  and cs[2] == 2 and cs[1] == fs[1])
            info = {'features_shape': list(fs), 'coords_shape': list(cs), 'keys': sorted(f.keys()),
                    'file_attrs': attrs_to_dict(f.attrs),
                    'datasets': {k: {'shape': list(f[k].shape), 'dtype': str(f[k].dtype), 'attrs': attrs_to_dict(f[k].attrs)}
                                 for k in f.keys() if isinstance(f[k], h5py.Dataset)}}
        return bool(ok), info
    except Exception as e:
        return False, {'error': f'{type(e).__name__}: {e}'}


def _h5_attr_value(v):
    # h5py stores plain str as variable-length UTF-8, but str SUBCLASSES (e.g. torch.__version__, a TorchVersion) and
    # lists of str go through numpy as fixed-length '<U..' arrays, which h5py rejects -> convert them first
    if v is None:
        return 'None'
    if isinstance(v, dict):
        return json.dumps(v, default=_json_default)
    if isinstance(v, str):
        return str(v)
    if isinstance(v, (list, tuple)) and any(isinstance(x, str) for x in v):
        return json.dumps([str(x) if isinstance(x, str) else x for x in v], default=_json_default)
    if isinstance(v, np.ndarray) and v.dtype.kind in 'USO':
        return json.dumps(to_py(v))
    return v


def write_provider_h5(path, features, coords, coords_attrs=None, file_attrs=None):
    # provider layout: features [1,N,D] float32, coords [1,N,2] int64 (+ coords_patching [N,2]); atomic rename
    import h5py
    feats = np.asarray(features, dtype=np.float32)
    c = np.asarray(coords).reshape(-1, 2).astype(np.int64)
    assert feats.ndim == 2 and feats.shape[0] == c.shape[0] > 0, (feats.shape, c.shape)
    tmp = path + '.part'
    with h5py.File(tmp, 'w') as f:
        f.create_dataset('features', data=feats[None])
        d = f.create_dataset('coords', data=c[None])
        dp = f.create_dataset('coords_patching', data=c)
        for k, v in (coords_attrs or {}).items():
            d.attrs[k] = _h5_attr_value(v)
            dp.attrs[k] = _h5_attr_value(v)
        for k, v in (file_attrs or {}).items():
            f.attrs[k] = _h5_attr_value(v)
    os.replace(tmp, path)
    return path


# ---------- decoding and metrics ----------
def decode_argmax(P):
    return np.asarray(P, dtype=np.float64).argmax(1)


def expected_isup(P):
    return (np.asarray(P, dtype=np.float64) * np.arange(N_CLASSES)).sum(1)


def decode_eisup(P):
    # R2 rule: expected ISUP at T = 1, numpy round (half to even), clipped to 0..5 -- identical to R1_01's r2()
    return np.clip(np.round(expected_isup(P)).astype(int), 0, N_CLASSES - 1)


def qwk(y, yhat):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(np.asarray(y).astype(int), np.asarray(yhat).astype(int), weights='quadratic',
                                   labels=list(range(N_CLASSES))))


def qwk_v20(y, yhat):
    # exactly the call used by the v20 notebook when it recorded the PANDA fold QWK
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(list(np.asarray(y).astype(int)), list(np.asarray(yhat).astype(int)), weights='quadratic'))


# ---------- session splitting, bag subsampling, resume-safe part files ----------
def slide_range_select(ids, slide_range):
    ids = list(ids)
    a, b = slide_range if slide_range is not None else (0, None)
    a = max(0, int(a or 0))
    b = len(ids) if b is None else min(len(ids), int(b))
    return ids[a:b]


def bag_subsample_indices(n_full, target_n, draw, slide_id, base_seed=20261030):
    # the SAME rule as R1_01 (subset_indices): default_rng([20261030, crc32(slide_id), size, draw])
    # .choice(n, size, replace=False), sorted (original patch order kept); a bag not larger than the target size
    # (or target None = 'full') is used whole (capped=True). Patch sets differ between pipelines, so only the RULE is
    # shared with the UNI v1 half, not the exact subsets.
    if target_n is None or int(target_n) >= int(n_full):
        return np.arange(int(n_full)), True
    rng = np.random.default_rng([int(base_seed), zlib.crc32(str(slide_id).encode()), int(target_n), int(draw)])
    return np.sort(rng.choice(int(n_full), size=int(target_n), replace=False)), False


def b20_select(variant_stats, coords_identical_all, thresh):
    # pre-specified gate-B20 rule: every variant is run; the one with the highest median cosine (ties: higher minimum)
    # is selected; PASS only if the coordinates were identical on every slide AND that selected variant reaches
    # median >= thresh['median_cos'] and minimum >= thresh['min_cos']
    if not variant_stats:
        return None, False
    best = max(variant_stats, key=lambda k: (variant_stats[k]['median'], variant_stats[k]['min']))
    ok = bool(coords_identical_all and variant_stats[best]['median'] >= thresh['median_cos']
              and variant_stats[best]['min'] >= thresh['min_cos'])
    return best, ok


class PartFile:
    # CSV owned by ONE session (no concurrent writers); resume by key; atomic rewrite on flush
    def __init__(self, path, columns, key_cols):
        import pandas as pd
        self.path, self.columns, self.key_cols = path, list(columns), list(key_cols)
        self.rows = []
        if os.path.exists(path) and os.path.getsize(path) > 0:
            self.rows = pd.read_csv(path).to_dict('records')
        self.done = {self.key(r) for r in self.rows}
        self.dirty = 0

    def key(self, r):
        return tuple(str(r[k]) for k in self.key_cols)

    def has(self, r):
        return self.key(r) in self.done

    def add(self, r):
        k = self.key(r)
        if k in self.done:
            return False
        self.rows.append(r)
        self.done.add(k)
        self.dirty += 1
        return True

    def frame(self):
        import pandas as pd
        return pd.DataFrame(self.rows, columns=self.columns)

    def flush(self, force=False):
        if not (self.dirty or force or not os.path.exists(self.path)):
            return
        os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
        tmp = self.path + '.tmp'
        self.frame().to_csv(tmp, index=False)
        os.replace(tmp, self.path)
        self.dirty = 0


def merge_part_files(paths, key_cols):
    import pandas as pd
    frames = [pd.read_csv(p) for p in sorted(paths) if os.path.exists(p) and os.path.getsize(p) > 0]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    dup = df[list(key_cols)].astype(str).duplicated(keep='last')   # compare keys as text: 128 (int) == '128' (str)
    return df[~dup].reset_index(drop=True)


# ---------- feature-level comparison (gate B20) ----------
def coord_set(coords):
    return {(int(x), int(y)) for x, y in np.asarray(coords).reshape(-1, 2).astype(np.int64)}


def match_by_coords(coords_a, coords_b):
    a = np.asarray(coords_a).reshape(-1, 2).astype(np.int64)
    b = np.asarray(coords_b).reshape(-1, 2).astype(np.int64)
    index_b = {(int(x), int(y)): j for j, (x, y) in enumerate(b)}
    ia, ib = [], []
    for i, (x, y) in enumerate(a):
        j = index_b.get((int(x), int(y)))
        if j is not None:
            ia.append(i)
            ib.append(j)
    return np.asarray(ia, dtype=np.int64), np.asarray(ib, dtype=np.int64)


def cosine_rows(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def describe(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {'n': 0}
    q = np.quantile(x, [0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {'n': int(x.size), 'mean': float(x.mean()), 'sd': float(x.std(ddof=1)) if x.size > 1 else 0.0,
            'min': float(q[0]), 'p0.1': float(q[1]), 'p1': float(q[2]), 'p5': float(q[3]), 'q25': float(q[4]),
            'median': float(q[5]), 'q75': float(q[6]), 'p95': float(q[7]), 'max': float(q[8])}


# ---------- magnification -> 20x-equivalent level-0 patch size ----------
def level0_magnification(props):
    # same priority as our UNI v1 SlidePreprocessor (openslide.objective-power, default 20) + AppMag / MPP fallbacks
    for k in ('openslide.objective-power', 'aperio.AppMag'):
        v = props.get(k)
        if v not in (None, ''):
            try:
                return float(v), k
            except ValueError:
                pass
    for k in ('openslide.mpp-x', 'aperio.MPP'):
        v = props.get(k)
        if v not in (None, ''):
            try:
                mpp = float(v)
                return (40.0 if mpp < 0.375 else 20.0 if mpp < 0.75 else 10.0), k
            except ValueError:
                pass
    return 20.0, 'default'


def patch_size_level0(mag, target_mag=20, target_px=256):
    return int(round(float(target_px) * float(mag) / float(target_mag)))
"""

CELL_PIPELINE_CONSTANTS = r"""
# ---- Pipeline / model constants shared by R1_05 and R1_07 (they DEFINE the reproduced pipeline: do not edit) ----
TARGET_MAG, TARGET_PX, ENCODER_PX = 20, 256, 224
CLAM_SEG_PARAMS = {'seg_level': -1, 'sthresh': 8, 'mthresh': 7, 'close': 4, 'use_otsu': False,
                   'keep_ids': 'none', 'exclude_ids': 'none'}
CLAM_FILTER_PARAMS = {'a_t': 4, 'a_h': 16, 'max_n_holes': 8}
CLAM_VIS_PARAMS = {'vis_level': -1, 'line_thickness': 250}
CLAM_PATCH_PARAMS = {'use_padding': True, 'contour_fn': 'four_pt'}
PIPELINE_NAME = 'reproduced_clam_ia05'
FS_ARCHIVE, FS_REPRO = 'provider_trident_archive', 'reproduced_clam_pipeline'
PIPELINE_SPEC = {
    'patching': ('official CLAM create_patches_fp.seg_and_patch (vendored verbatim, sha256-checked), patch_level 0, '
                 'patch = step = 256 px at 20x = round(256 * level-0 magnification / 20) level-0 px (512 on 40x slides), '
                 'padding, four_pt contour test; auto seg level (best level for downsample 64)'),
    'segmentation': dict(CLAM_SEG_PARAMS), 'filter': dict(CLAM_FILTER_PARAMS),
    'magnification': 'openslide.objective-power (default 20; aperio.AppMag / MPP fallbacks)',
    'reading': 'openslide read_region at level 0 -> RGB; 40x: PIL bicubic 512 -> 256 (CLAM custom_downsample semantics)',
    'encoder': 'MahmoodLab/UNI2-h (timm), 224 px input, ImageNet mean/std; transform + precision = gate-B20 selection',
    'identified_by': 'ia05 (exact coordinates on 4/4 PANDA test slides) + gate B20 (feature level, R1_05)'}
AGGS = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
EXPECTED_PARAMS = {'UNI': {'ABMIL': 790791, 'DualBranch': 790791, 'SpatialMult': 1839879, 'SpatialAdd': 1839879,
                           'RetNet': 4204295, 'SpatialMultRetNet': 4204295},
                   'UNI2-h': {'ABMIL': 1052935, 'DualBranch': 1052935, 'SpatialMult': 2102023, 'SpatialAdd': 2102023,
                              'RetNet': 4466439, 'SpatialMultRetNet': 4466439}}
ENCODER_DIM = {'UNI': 1024, 'UNI2-h': 1536}
R1_MARKER = '.r1_owner'


def ensure_r1_dir(path):
    # never write into a pre-existing folder that an R1 notebook did not create (protects v20 / TCGA_PRAD / features)
    if os.path.isdir(path) and os.listdir(path) and not os.path.exists(os.path.join(path, R1_MARKER)):
        raise RuntimeError(f'{path} exists and was not created by an R1 notebook: refusing to write into it')
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, R1_MARKER), 'a').close()
    return path


# v20 configuration (CLAM_TR_v20_UNI2h_Colab.ipynb cell 6); input_dim is set per encoder by build_model()
CONFIG = {'input_dim': 1536, 'encoder_name': 'UNI2-h', 'file_ext': '.h5', 'hidden_dim': 512, 'n_classes': 6, 'num_heads': 8,
          'K': 128, 'ffn_expansion': 4, 'num_groups': 8, 'epochs': 50, 'patience': 10, 'early_stop_threshold': 0.001,
          'max_grad_norm': 1.0, 'n_folds': 5, 'seed': 42, 'use_class_weights': True}
HP_SETS = {
    'default': {'attention_temperature': 1.0, 'dropout': 0.25, 'optimizer': 'adam', 'lr': 1e-4, 'weight_decay': 1e-5,
                'loss': 'ce', 'label_smoothing': 0.1, 'focal_gamma': None,
                'gamma_values': [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99]},
    'best': {'attention_temperature': 0.7, 'dropout': 0.15, 'optimizer': 'adamw', 'lr': 1e-4, 'weight_decay': 1e-5,
             'loss': 'focal', 'label_smoothing': 0.1, 'focal_gamma': 1.0,
             'gamma_values': [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]},
}
EXPERIMENTS = [(f'{a}_bestHP', 'best') for a in AGGS]
"""

CELL_MODEL_TOOLS = r"""
# ---- Model discovery (v20 seed-42 + nested seeds), strict loading, the v20 forward, resume-safe inference ----
import gc, concurrent.futures
from tqdm.auto import tqdm


def build_model(exp, input_dim, hp_override=None):
    # create_model() reads the globals CONFIG / HP_SETS: set the encoder dimension (and a checkpoint's own gamma bank /
    # temperature, which are python floats and not part of the state_dict) for this one call, then restore them
    old_dim, hp_name = CONFIG['input_dim'], 'best'
    CONFIG['input_dim'] = int(input_dim)
    try:
        if hp_override:
            merged = dict(HP_SETS['best'])
            merged.update({k: hp_override[k] for k in ('gamma_values', 'attention_temperature', 'dropout') if k in hp_override})
            HP_SETS['_r1_override'], hp_name = merged, '_r1_override'
        model, hp = create_model(exp, hp_name)
    finally:
        CONFIG['input_dim'] = old_dim
        HP_SETS.pop('_r1_override', None)
    return model, hp


def discover_model_entries(encoder, v20_dir, nested_root):
    # v20 (published, seed 42; best_model_state_dict) needs all 5 folds; nested seeds come from R1_02n (model_state_dict)
    entries, notes = [], []
    for agg in AGGS:
        exp = f'{agg}_bestHP'
        found = []
        for k in range(5):
            ck = f'{v20_dir}/checkpoints/{exp}_fold{k}_epoch.pt'
            if os.path.exists(ck):
                found.append({'protocol': 'v20_submitted', 'seed': 42, 'exp': exp, 'agg': agg, 'fold': k, 'encoder': encoder,
                              'ckpt': ck, 'pred': f'{v20_dir}/predictions/{exp}_fold{k}_predictions.json',
                              'meta': f'{v20_dir}/checkpoints/{exp}_fold{k}_epoch_meta.json', 'state_key': 'best_model_state_dict'})
        if len(found) == 5:
            entries += found
        elif found:
            notes.append(f'v20 {encoder} {exp}: only {len(found)}/5 fold checkpoints on Drive -> not used (no ensemble possible)')
    pat = re.compile(r'^(?P<exp>[A-Za-z]+_bestHP)_seed(?P<seed>[0-9]+)_fold(?P<fold>[0-9])_selected[.]pt$')
    groups = {}
    for ck in sorted(glob.glob(f'{nested_root}/seed*_nested/{encoder}/checkpoints/*_selected.pt')):
        m = pat.match(os.path.basename(ck))
        if not m:
            continue
        exp, seed, fold = m['exp'], int(m['seed']), int(m['fold'])
        res_dir = os.path.dirname(os.path.dirname(ck))
        groups.setdefault((seed, exp), []).append(
            {'protocol': 'nested', 'seed': seed, 'exp': exp, 'agg': exp.replace('_bestHP', ''), 'fold': fold, 'encoder': encoder,
             'ckpt': ck, 'pred': f'{res_dir}/predictions/{exp}_fold{fold}_predictions.json', 'meta': None,
             'state_key': 'model_state_dict'})
    for (seed, exp), g in sorted(groups.items()):
        folds = sorted(e['fold'] for e in g)
        if folds == [0, 1, 2, 3, 4] and all(os.path.exists(e['pred']) for e in g):
            entries += sorted(g, key=lambda e: e['fold'])
        else:
            notes.append(f'nested seed {seed} {encoder} {exp}: folds {folds} (or prediction files) incomplete -> not used yet')
    if not any(e['protocol'] == 'nested' and e['agg'] == 'ABMIL' for e in entries):
        notes.append(f'{encoder} ABMIL: no complete seed*_nested checkpoint set yet (R1_02n) -> ABMIL skipped for {encoder}')
    return entries, notes


def entry_key(e):
    return f"{e['protocol']}|{e['seed']}|{e['exp']}|{e['fold']}"


def fingerprint(path):
    st = os.stat(path)
    return [int(st.st_size), int(st.st_mtime)]


def load_entry_model(e, input_dim):
    ck = torch.load(e['ckpt'], map_location='cpu', weights_only=False)
    state = ck.get(e['state_key']) if isinstance(ck, dict) else None
    assert state is not None, f"{e['ckpt']}: key {e['state_key']} missing"
    hp_over = ck.get('hp') if isinstance(ck.get('hp'), dict) else None
    model, hp = build_model(e['exp'], input_dim, hp_over)
    n = sum(p.numel() for p in model.parameters())
    n_exp = EXPECTED_PARAMS[e['encoder']][e['agg']]
    assert n == n_exp, f"{e['exp']} ({e['encoder']}): {n:,} parameters, expected {n_exp:,}"
    model.load_state_dict(state, strict=True)
    del ck
    return model.to(device).eval(), float(hp['attention_temperature']), hp


def load_models(entries, input_dim):
    out = []
    for e in tqdm(entries, desc='load fold models'):
        m, t, _ = load_entry_model(e, input_dim)
        out.append((e, m, t))
    return out


def model_probs(model, x, c, temp, variant='fp32'):
    # v20 forward: needs_coords models take (features, coords, temperature); others (features, temperature=)
    # variants: fp32 (R1_01 style) | amp_fp32in (v20 eval, CPU-resident features) | amp_fp16in (v20 eval, GPU-packed fp16)
    if variant == 'amp_fp16in':
        x, c = x.half().float(), c.half().float()
    amp = variant.startswith('amp') and x.is_cuda
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        out = model(x, c, temp) if model.needs_coords else model(x, temperature=temp)
    return F.softmax(out.float().reshape(-1), dim=-1)


INFER_COLS = ['protocol', 'seed', 'exp', 'fold', 'slide_id', 'label', 'cohort', 'feature_source', 'encoder',
              'n_patches', 'ms'] + PROB_COLS
INFER_KEY = ['protocol', 'seed', 'exp', 'fold', 'slide_id', 'cohort', 'feature_source']


def infer_bag(models, feats, coords, part, base_row, variant='fp32'):
    x = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).to(device)
    c = torch.from_numpy(np.ascontiguousarray(coords, dtype=np.float32)).to(device)
    added = 0
    for e, m, temp in models:
        r = dict(base_row, protocol=e['protocol'], seed=int(e['seed']), exp=e['exp'], fold=int(e['fold']))
        if part.has(r):
            continue
        if x.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = model_probs(m, x, c, temp, variant)
        if x.is_cuda:
            torch.cuda.synchronize()
        r['ms'] = round((time.perf_counter() - t0) * 1000, 3)
        p = p.cpu().numpy()
        r.update({PROB_COLS[i]: float(p[i]) for i in range(N_CLASSES)})
        part.add(r)
        added += 1
    return added


def infer_slides(items, models, part, cohort, feature_source, encoder, variant='fp32', flush_every=10, desc=None):
    # items: (slide_id, label, feature_file); resume-safe: (protocol, seed, exp, fold, slide, cohort, source) done -> skipped
    n_new = 0
    items = list(items)
    for i, (sid, label, path) in enumerate(tqdm(items, desc=desc or f'{feature_source} {cohort}', disable=len(items) < 5)):
        base = {'slide_id': sid, 'label': int(label), 'cohort': cohort, 'feature_source': feature_source, 'encoder': encoder}
        if all(part.has(dict(base, protocol=e['protocol'], seed=int(e['seed']), exp=e['exp'], fold=int(e['fold'])))
               for e, _, _ in models):
            continue
        feats, coords, _ = read_feature_file(path)
        base['n_patches'] = int(feats.shape[0])
        n_new += infer_bag(models, feats, coords, part, base, variant)
        if (i + 1) % flush_every == 0:
            part.flush()
    part.flush()
    return n_new


def summarize_tcga(df, cohort):
    rows = []
    d = df[df['cohort'] == cohort]
    for (fs, prot, seed, exp), g in d.groupby(['feature_source', 'protocol', 'seed', 'exp']):
        per_fold = []
        for k, gf in g.groupby('fold'):
            P, y = gf[PROB_COLS].values, gf['label'].values
            per_fold.append((qwk(y, decode_argmax(P)), qwk(y, decode_eisup(P))))
        pf = np.asarray(per_fold)
        ens = g.groupby('slide_id').agg({**{c: 'mean' for c in PROB_COLS}, 'label': 'first', 'fold': 'nunique'})
        ens = ens[ens['fold'] == g['fold'].nunique()]
        P, y = ens[PROB_COLS].values, ens['label'].values
        rows.append({'feature_source': fs, 'protocol': prot, 'seed': seed, 'exp': exp, 'n_slides': len(ens),
                     'n_fold_models': len(pf), 'fold_argmax_mean': pf[:, 0].mean(),
                     'fold_argmax_sd': pf[:, 0].std(ddof=1) if len(pf) > 1 else 0.0,
                     'fold_eisup_mean': pf[:, 1].mean(), 'fold_eisup_sd': pf[:, 1].std(ddof=1) if len(pf) > 1 else 0.0,
                     'ens_argmax': qwk(y, decode_argmax(P)), 'ens_eisup': qwk(y, decode_eisup(P))})
    out = pd.DataFrame(rows)
    if len(out):
        print(out.round(4).to_string(index=False))
    return out
"""

CELL_CLAM = r"""
# ---- Vendored official CLAM patching code + one-slide wrapper ----
# The files below are verbatim copies of CLAM-master/clam-framework (the public mahmoodlab/CLAM code used in ia05);
# they are embedded so the notebook does not depend on any private repository, and each is sha256-checked on install.
CLAM_VENDOR = __CLAM_VENDOR_DICT__
CLAM_DIR = '/content/clam_vendor'


def install_clam_vendor(target=None):
    target = target or CLAM_DIR
    for rel, (sha, blob) in CLAM_VENDOR.items():
        data = zlib.decompress(base64.b64decode(blob))
        assert hashlib.sha256(data).hexdigest() == sha, f'vendored CLAM file corrupted: {rel}'
        p = os.path.join(target, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as fh:
            fh.write(data)
    if target not in sys.path:
        sys.path.insert(0, target)
    return target


install_clam_vendor()
import create_patches_fp as clam_cpf
CLAM_VENDOR_SHA = {rel: v[0] for rel, v in CLAM_VENDOR.items()}
print(f'CLAM vendored: {len(CLAM_VENDOR)} files, sha256 verified; seg_and_patch from {clam_cpf.__file__}')


def _link_or_copy(src, dst):
    try:
        os.symlink(os.path.abspath(src), dst)
    except (OSError, NotImplementedError):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def clam_patch_slide(slide_path, work_dir, ps0, quiet=True):
    # CLAM's own seg_and_patch (the function create_patches_fp.py calls, use_default_params=False) on ONE slide at the
    # ia05 provider settings: level 0, patch = step = ps0 level-0 px. Returns (coords int64 [N,2] or None, attrs, status)
    import contextlib, h5py
    import pandas as pd
    if os.path.isdir(work_dir):
        shutil.rmtree(work_dir)
    src = os.path.join(work_dir, 'src')
    dirs = {k: os.path.join(work_dir, k) for k in ('patches', 'masks', 'stitches')}
    for d in [src] + list(dirs.values()):
        os.makedirs(d)
    _link_or_copy(slide_path, os.path.join(src, os.path.basename(slide_path)))
    stem = os.path.splitext(os.path.basename(slide_path))[0]
    log, t0 = io.StringIO(), time.time()
    out_ctx = contextlib.redirect_stdout(log) if quiet else contextlib.nullcontext()
    err_ctx = contextlib.redirect_stderr(log) if quiet else contextlib.nullcontext()
    with out_ctx, err_ctx:
        clam_cpf.seg_and_patch(source=src, save_dir=work_dir, patch_save_dir=dirs['patches'], mask_save_dir=dirs['masks'],
                               stitch_save_dir=dirs['stitches'], patch_size=int(ps0), step_size=int(ps0),
                               seg_params=dict(CLAM_SEG_PARAMS), filter_params=dict(CLAM_FILTER_PARAMS),
                               vis_params=dict(CLAM_VIS_PARAMS), patch_params=dict(CLAM_PATCH_PARAMS), patch_level=0,
                               use_default_params=False, seg=True, save_mask=False, stitch=False, patch=True,
                               auto_skip=False, process_list=None)
    status = 'unknown'
    try:
        status = str(pd.read_csv(os.path.join(work_dir, 'process_list_autogen.csv'))['status'].iloc[0])
    except Exception:
        pass
    h5p = os.path.join(dirs['patches'], stem + '.h5')
    if not os.path.exists(h5p):
        return None, {}, {'status': 'no_patches' if status == 'processed' else status, 'seconds': time.time() - t0,
                          'log_tail': log.getvalue()[-1500:]}
    with h5py.File(h5p, 'r') as f:
        coords = np.asarray(f['coords'][()]).reshape(-1, 2).astype(np.int64)
        attrs = attrs_to_dict(f['coords'].attrs)
    return coords, attrs, {'status': status, 'seconds': time.time() - t0, 'n': int(len(coords))}
"""

CELL_UNI2H = r"""
# ---- UNI2-h encoder + CLAM-style region reader (read_region at level 0 -> RGB -> resize -> transform) ----
import contextlib
import timm
from torchvision import transforms
from PIL import Image

UNI2H_TIMM_KWARGS = {'img_size': 224, 'patch_size': 14, 'depth': 24, 'num_heads': 24, 'init_values': 1e-5,
                     'embed_dim': 1536, 'mlp_ratio': 2.66667 * 2, 'num_classes': 0, 'no_embed_class': True,
                     'mlp_layer': timm.layers.SwiGLUPacked, 'act_layer': torch.nn.SiLU, 'reg_tokens': 8,
                     'dynamic_img_size': True}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TRANSFORM_VARIANTS = ['tv_bilinear', 'tv_bicubic', 'pil_bicubic']
_CAP = torch.cuda.get_device_capability(0) if device.type == 'cuda' else (0, 0)
PRECISION_VARIANTS = (['fp32'] + (['tf32'] if _CAP[0] >= 8 else []) + (['fp16_autocast'] if device.type == 'cuda' else [])
                      + (['bf16_autocast'] if _CAP[0] >= 8 else []))


class PilResizeBicubic:
    def __init__(self, px):
        self.px = int(px)

    def __call__(self, img):
        return img.resize((self.px, self.px), Image.BICUBIC)


def make_transform(name):
    norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if name == 'tv_bilinear':      # CLAM get_eval_transforms (extract_features_fp.py): Resize(224), ToTensor, Normalize
        first = transforms.Resize(ENCODER_PX)
    elif name == 'tv_bicubic':     # timm create_transform for UNI2-h (bicubic; the centre crop is a no-op on squares)
        first = transforms.Resize(ENCODER_PX, interpolation=transforms.InterpolationMode.BICUBIC)
    elif name == 'pil_bicubic':    # legacy CLAM Whole_Slide_Bag_FP(target_patch_size=224): PIL img.resize (bicubic)
        first = PilResizeBicubic(ENCODER_PX)
    else:
        raise ValueError(name)
    return transforms.Compose([first, transforms.ToTensor(), norm])


@contextlib.contextmanager
def precision_ctx(prec):
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        if prec in ('fp32', 'tf32'):
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = (prec == 'tf32')
            yield
        elif prec in ('fp16_autocast', 'bf16_autocast'):
            with torch.autocast('cuda', dtype=torch.float16 if prec.startswith('fp16') else torch.bfloat16):
                yield
        else:
            raise ValueError(prec)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


_UNI2H = {}


def load_uni2h():
    if 'model' not in _UNI2H:
        t0 = time.time()
        m = timm.create_model('hf-hub:MahmoodLab/UNI2-h', pretrained=True, **UNI2H_TIMM_KWARGS)
        _UNI2H['model'] = m.eval().to(device)
        try:
            from huggingface_hub import HfApi
            _UNI2H['revision'] = HfApi().model_info('MahmoodLab/UNI2-h').sha
        except Exception as e:
            _UNI2H['revision'] = f'unknown ({type(e).__name__})'
        _UNI2H['n_params'] = sum(p.numel() for p in m.parameters())
        print(f"UNI2-h loaded in {time.time() - t0:.0f} s: {_UNI2H['n_params']:,} parameters, HF revision {_UNI2H['revision']}")
    return _UNI2H['model']


def encoder_batch_size(prec):
    base = 256 if VRAM_GB >= 35 else 128 if VRAM_GB >= 20 else 64
    return base * (2 if prec.endswith('autocast') else 1)


def read_patch(wsi, x, y, read_px, target_px):
    img = wsi.read_region((int(x), int(y)), 0, (int(read_px), int(read_px))).convert('RGB')
    if int(read_px) != int(target_px):      # 40x: 512-px level-0 region -> 256 px (CLAM custom_downsample, PIL bicubic)
        img = img.resize((int(target_px), int(target_px)), Image.BICUBIC)
    return img


class RegionDataset(torch.utils.data.Dataset):
    def __init__(self, slide_path, coords, read_px, target_px, tf):
        self.slide_path, self.tf = slide_path, tf
        self.coords = np.asarray(coords, dtype=np.int64).reshape(-1, 2)
        self.read_px, self.target_px = int(read_px), int(target_px)
        self._wsi = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self._wsi is None:                 # opened lazily inside each DataLoader worker process
            import openslide
            self._wsi = openslide.OpenSlide(self.slide_path)
        x, y = self.coords[i]
        return self.tf(read_patch(self._wsi, x, y, self.read_px, self.target_px))


@torch.inference_mode()
def encode_batches(model, batches, prec):
    out = []
    with precision_ctx(prec):
        for x in batches:
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


def extract_uni2h_features(slide_path, coords, read_px, transform_name, prec, num_workers=None):
    ds = RegionDataset(slide_path, coords, read_px, TARGET_PX, make_transform(transform_name))
    nw = min(8, os.cpu_count() or 2) if num_workers is None else num_workers
    dl = torch.utils.data.DataLoader(ds, batch_size=encoder_batch_size(prec), shuffle=False, num_workers=nw,
                                     pin_memory=(device.type == 'cuda'))
    return encode_batches(load_uni2h(), dl, prec)
"""

CELL_GDC_REPRO = r"""
# ---- GDC streaming download (aria2c multi-connection, requests fallback: the T2_2 pattern) ----
# ---- + one-slide extraction with the reproduced provider pipeline (CLAM coords -> UNI2-h -> provider-layout h5) ----
import subprocess, requests
ARIA2 = shutil.which('aria2c') is not None


def start_download(uuid, dest_dir, fname, connections=4):
    # non-blocking: returns the aria2c process (no Python thread, so CLAM's multiprocessing fork stays safe)
    os.makedirs(dest_dir, exist_ok=True)
    if not ARIA2:
        return None
    return subprocess.Popen(['aria2c', '-x', str(connections), '-s', str(connections), '--max-tries=5', '--retry-wait=10',
                             '--allow-overwrite=true', '--auto-file-renaming=false', '--console-log-level=error',
                             '--summary-interval=0', '-d', dest_dir, '-o', fname, f'{GDC_DATA_ENDPOINT}/{uuid}'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def finish_download(proc, uuid, dest_dir, fname, expected_size=None, timeout=5400):
    path = os.path.join(dest_dir, fname)
    if proc is not None:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
    good = lambda: (os.path.exists(path) and os.path.getsize(path) > 0
                    and (not expected_size or os.path.getsize(path) == int(expected_size)))
    if not good():                          # single-connection fallback (T2_2 "path B")
        try:
            os.makedirs(dest_dir, exist_ok=True)
            with requests.get(f'{GDC_DATA_ENDPOINT}/{uuid}', stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8 << 20):
                        if chunk:
                            f.write(chunk)
        except Exception as e:
            print(f'  DOWNLOAD FAILED {uuid[:8]}: {type(e).__name__}: {e}')
    return path if good() else None


def process_slide_reproduced(slide_id, slide_path, out_h5, variant, work_root, notebook):
    # CLAM coordinates at the ia05 settings + UNI2-h features at the B20 variant -> provider-layout h5 with provenance
    import openslide
    t0 = time.time()
    with openslide.OpenSlide(slide_path) as s:
        props = dict(s.properties)
    mag, mag_src = level0_magnification(props)
    ps0 = patch_size_level0(mag, TARGET_MAG, TARGET_PX)
    work = os.path.join(work_root, slide_id)
    coords, cattrs, st = clam_patch_slide(slide_path, work, ps0)
    shutil.rmtree(work, ignore_errors=True)
    t_patch = time.time() - t0
    if coords is None or len(coords) == 0:
        return {'status': 'no_patches', 'clam_status': st.get('status'), 'mag': mag, 'ps0': ps0, 't_patch': t_patch}
    t1 = time.time()
    feats = extract_uni2h_features(slide_path, coords, ps0, variant['transform'], variant['precision'])
    t_ext = time.time() - t1
    attrs = {k: v for k, v in cattrs.items() if k != 'save_path'}
    attrs.update({'custom_downsample': int(max(1, round(ps0 / TARGET_PX))), 'patch_size_level0': int(ps0),
                  'level0_magnification': float(mag), 'level0_magnification_source': mag_src,
                  'target_magnification': TARGET_MAG, 'target_patch_size': TARGET_PX, 'encoder_input_px': ENCODER_PX,
                  'pipeline': PIPELINE_NAME})
    keep = ('openslide.objective-power', 'aperio.AppMag', 'openslide.mpp-x', 'openslide.mpp-y', 'openslide.vendor',
            'aperio.ScanScope ID', 'openslide.level-count')
    fattrs = {'pipeline': PIPELINE_NAME, 'pipeline_spec': json.dumps(PIPELINE_SPEC), 'encoder': 'MahmoodLab/UNI2-h',
              'encoder_revision': str(_UNI2H.get('revision', '')), 'transform': variant['transform'],
              'precision': variant['precision'], 'created_utc': now_utc(), 'notebook': notebook,
              'clam_vendor_sha256': json.dumps(CLAM_VENDOR_SHA), 'clam_status': str(st.get('status')),
              'openslide_properties': json.dumps({k: props.get(k) for k in keep}),
              'timm': str(timm.__version__), 'torch': str(torch.__version__)}
    write_provider_h5(out_h5, feats, coords, attrs, fattrs)
    return {'status': 'ok', 'n': int(len(coords)), 'mag': float(mag), 'ps0': int(ps0), 't_patch': round(t_patch, 1),
            't_extract': round(t_ext, 1)}
"""

# === END OF SHARED CELLS ===

# =====================================================================================================================
# R1_05-SPECIFIC CELLS
# =====================================================================================================================

MD_HEADER_05 = r"""
# NCA revision R1-05: UNI2-h half of the TCGA-PRAD evaluation (two feature arms) + benign Tissue Slides

**Answers:** Reviewer 2 comments 4-6 (all twelve configurations on the external cohort; specimen and pipeline shift) and Reviewer 3 point 1 (per-fold-model mean +/- SD). Protocol: `papers/NCA 2026/revision_R1/09_execution_protocol_spec.md` Sections 6-7; gates B20/B21 of `10_go_no_go_checklist.md`.

**Why two arms.** The provider features on which the UNI2-h aggregators were TRAINED (PANDA, `UNI_PANDA_Features/*.h5`) carry CLAM attributes and were reproduced exactly by CLAM patching (ia05). The public TCGA-PRAD archive (`MahmoodLab/UNI2-h-features/TCGA/TCGA-PRAD.tar.gz`) was produced with TRIDENT (`savetodir .../trident/20x_256px_0px_overlap`, `patch_size_level0` 512 on 40x slides). Therefore:
* **PRIMARY arm** (`feature_source = reproduced_clam_pipeline`): every labelled DX slide (426) and every benign Tissue Slide (118) is streamed from GDC and extracted with the training-side pipeline (CLAM, level 0, sthresh 8 / mthresh 7 / close 4 / a_t 4 / a_h 16, four_pt, padding; 256 px at 20x = 512 level-0 px on 40x slides, resized 512 -> 256 -> 224; UNI2-h at the variant that passed gate B20). Training, DX and TS features then share one pipeline.
* **SENSITIVITY arm** (`feature_source = provider_trident_archive`): the TRIDENT archive features (DX only; the archive has no Tissue Slides).

**Disclosed assumption (40x path).** Gate B20 verifies the reproduced pipeline on 20x PANDA slides only. On 40x TCGA slides the pipeline reads 512 level-0 px, resizes 512 -> 256 (PIL bicubic, CLAM `custom_downsample` semantics) and then 256 -> 224 with the B20-selected transform; CLAM's area filter a_t = 4 stays in its 512 x 512 level-0 reference units. This 40x path cannot be checked against provider training-side features (none exist at 40x); its 20x-equivalent convention is supported by gate B21 (the provider's TRIDENT TCGA features use the same 512-px level-0 step on 40x slides as our pipeline). It is reported as a disclosed assumption.

**Gates** (each writes a JSON under `gates/`; a failed gate stops everything that depends on it, with a message):

| Gate | Check | PASS rule | If it fails |
|---|---|---|---|
| B20 (step 1) | CLAM coordinates + UNI2-h features on 4 PANDA slides vs the provider PANDA features; all transform x precision variants (up to 12) are run and recorded | coordinate sets identical on 4/4 AND the variant with the highest median cosine reaches median >= 0.995 and minimum >= 0.98 (that variant is then used for extraction) | primary arm and TS extraction skipped (UNI2-h half = archive arm, cancer-only) |
| B21 (step 2) | provider level-0 step (attr `patch_size_level0`) vs our UNI v1 step, first 10 archive members | equal on >= 95 % of checked slides | TS extraction blocked (`TS_REQUIRES_B21`); DX inference continues |
| archive (step 3) | 426/426 labelled DX members; features [1,N,1536]; coords [1,N,2]; N > 0 | all | hard stop |
| checkpoints (step 5) | every UNI2-h fold model re-run on the provider PANDA features of its held-out fold | abs(dQWK) <= 1e-3 vs the recorded fold QWK and argmax agreement >= 99 % | hard stop (no TCGA inference) |

**How to run: one notebook, one Run all, no copies.** Leave the settings cell as it is (`RUN_ARCHIVE_ARM = True`, `RUN_PRIMARY_ARM = True`, `SLIDE_RANGE = (0, 426)`, `RUN_TS = True`, `RUN_BAG = True`): Run all does every step in order in this one file, and the measured total (see the runtime line) fits one Colab session. If Colab disconnects anyway, open the same notebook and Run all again: every step is resume-safe, finished slides and steps are skipped, and nothing has to be edited between sessions. (A partial `SLIDE_RANGE` only serves an optional parallel copy of the notebook; the run plan does not use it.)

**Runtime (steps 1-6b measured in the first run on 30 Oct 2026; TS and bag subsampling still estimated).** B20 4 min; B21 0.5 min; archive stream 7 min; coordinate statistics 4 min; checkpoint gate 60 min (31 GB of PANDA features read from Drive); archive inference 2 min; primary arm 0.8-0.9 min per DX slide (GDC download overlapped with CLAM + UNI2-h), i.e. about 6 h for the 426 slides; TS about 1-2 h; bag subsampling ~0.5-3 h depending on the number of model sets. Whole notebook about 9-12 h.

**Writes only to** `CLAM_TR_Results/revision_R1/tcga_uni2h_all6/` and, only if Drive has room (checked with `shutil.disk_usage`), the feature caches `CLAM_TR_Results/revision_R1/uni2h_features/{trident_archive, reproduced_clam, ts_reproduced}/`. Nothing is written under `CLAM_TR_Features/` or any other pre-R1 folder. The Hugging Face token is set in the setup cell (paste it into that cell, or add a Colab secret named `HF_TOKEN`) and is never written to any output file.
"""

CELL_CONFIG_05 = r"""
# ---- Configuration ----
# SETTINGS -- the defaults run everything in this one notebook; nothing needs editing ------------------------------------------------------------------------------
RUN_ARCHIVE_ARM = True      # steps 3, 4a, 6: stream the 24.6 GB TRIDENT archive once (sensitivity arm)
RUN_PRIMARY_ARM = True      # step 6b: self-extract SLIDE_RANGE of the 426 DX slides with the reproduced CLAM pipeline
SLIDE_RANGE = (0, 426)      # (0, 426) = all DX slides in this one notebook (default; keep it). A partial range only serves an optional parallel copy
RUN_TS = True               # step 7: the 118 benign Tissue Slides with the same reproduced pipeline
RUN_BAG = True              # step 8: bag-size subsampling
BAG_PROTOCOLS = None        # None = every model set that passed step 5; e.g. ['v20_submitted'] to limit the cost
RERUN_B20 = False           # gates are re-used from their JSON unless set to True
RERUN_B21 = False
RERUN_CKPT_GATE = False
# -------------------------------------------------------------------------------------------------------------------
DRIVE = '/content/drive/MyDrive'
OUT = f'{DRIVE}/CLAM_TR_Results/revision_R1/tcga_uni2h_all6'
GATES, PARTS, BAG_DIR, PROGRESS = f'{OUT}/gates', f'{OUT}/per_fold_probs_parts', f'{OUT}/bag_subsampling', f'{OUT}/progress'
NOTEBOOK_NAME = 'R1_05_tcga_uni2h_archive_route'
# inputs (read only)
LABELS_DX = f'{DRIVE}/TCGA_PRAD/labels.csv'                        # 426 labelled DX slides (slide_id, gdc_file_uuid, isup_grade)
LABELS_TS = f'{DRIVE}/TCGA_PRAD/labels_benign.csv'                 # 118 benign Tissue Slides (sample type 11)
GDC_MANIFEST = f'{DRIVE}/TCGA_PRAD/gdc_manifest.tsv'               # 449 DX: id, filename, md5, size
OUR_UNI_DX = f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x'         # our UNI v1 cache (make_nb01.py FEAT_DIRS)
OUR_UNI_TS = f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign'
PANDA_TIFF_DIR = f'{DRIVE}/PANDA_Subset_9128/images'               # raw PANDA tiffs (ia05 test slides)
PROVIDER_PANDA_H5 = f'{DRIVE}/UNI_PANDA_Features'                  # provider PANDA UNI2-h features (the v20 training input)
PROVIDER_PANDA_PT = f'{DRIVE}/UNI2h_PT_Features'                   # .pt copy (fallback only)
V20_UNI2H = f'{DRIVE}/CLAM_TR_Results/v20_fullscale/UNI2-h'
NESTED_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R1'               # seed{S}_nested/UNI2-h/checkpoints (R1_02n)
ARCHIVE_URL = 'https://huggingface.co/datasets/MahmoodLab/UNI2-h-features/resolve/main/TCGA/TCGA-PRAD.tar.gz'
ARCHIVE_BYTES = 24_572_426_954
# Colab VM local disk
LOCAL_ARCHIVE_DIR, LOCAL_REPRO_DX, LOCAL_TS_DIR = '/content/uni2h_tcga', '/content/uni2h_dx_reproduced', '/content/uni2h_ts'
LOCAL_SLIDES, CLAM_WORK = '/content/r1_slides', '/content/r1_clam_work'
# optional Drive caches (spec invariant 1: nothing is written under CLAM_TR_Features; all new data under revision_R1/);
# written only if Drive has room -- checked with shutil.disk_usage before every cache step
UNI2H_FEATURE_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R1/uni2h_features'
FEATURE_CACHE = {'archive': f'{UNI2H_FEATURE_ROOT}/trident_archive',
                 'repro_dx': f'{UNI2H_FEATURE_ROOT}/reproduced_clam',
                 'ts': f'{UNI2H_FEATURE_ROOT}/ts_reproduced'}
DRIVE_MIN_FREE_GB = {'archive': 40, 'repro_dx': 40, 'ts': 5}
# gates
B20_SLIDES = ['0005f7aaab2800f6170c399693a96917', '000920ad0b612851f8e01bcc880d9b3d',
              '0018ae58b01bdadc8e347995b69f99aa', '003046e27c8ead3e3db155780dc5498e']   # ia05 test slides (1,833 patches)
B20_THRESH = {'median_cos': 0.995, 'min_cos': 0.98}   # applied to the variant with the highest median cosine
B21_THRESH = {'min_frac_equal': 0.95, 'n_slides': 10}
CKPT_GATE = {'max_abs_dqwk': 1e-3, 'min_agreement': 0.99}
CKPT_GATE_VARIANTS = ['fp32', 'amp_fp32in', 'amp_fp16in']   # tried in order until one reproduces the recorded fold
TS_REQUIRES_B21, PRIMARY_REQUIRES_B21 = True, False
INFER_PRECISION = 'fp32'      # aggregator forward for TCGA (same as R1_01 for the UNI v1 half)
BAG_SIZES, BAG_DRAWS = [128, 256, 512, 1024, 2048, 4096, None], 5   # None = full bag

for _d in (OUT, GATES, PARTS, BAG_DIR, PROGRESS):
    ensure_r1_dir(_d)
for _d in (LOCAL_ARCHIVE_DIR, LOCAL_REPRO_DX, LOCAL_TS_DIR, LOCAL_SLIDES, CLAM_WORK):
    os.makedirs(_d, exist_ok=True)
dx_labels = pd.read_csv(LABELS_DX)
DX_IDS = sorted(dx_labels['slide_id'])
assert len(DX_IDS) == 426 and dx_labels['slide_id'].is_unique, f'labels.csv: {len(DX_IDS)} rows'
print(f'Output: {OUT}')
print(f"Drive free {free_gb(DRIVE):.0f} GB | /content free {free_gb('/content'):.0f} GB | session plan: archive {RUN_ARCHIVE_ARM}, "
      f'primary {RUN_PRIMARY_ARM} {SLIDE_RANGE}, TS {RUN_TS}, bags {RUN_BAG}')
"""

CELL_B20 = r"""
# ---- Step 1: Gate B20 -- does the reproduced pipeline give the provider's PANDA UNI2-h features? ----
B20_JSON = f'{GATES}/B20_feature_level.json'


def run_gate_b20():
    if os.path.exists(B20_JSON) and not RERUN_B20:
        g = json.load(open(B20_JSON))
        print(f"B20 re-used from {B20_JSON}: {'PASS' if g['PASS'] else 'FAIL'}; selected {g.get('selected')}")
        return g
    import openslide
    model = load_uni2h()
    loc = '/content/r1_b20'
    os.makedirs(loc, exist_ok=True)
    per_slide, pooled, speed = [], {}, {}
    for si, sid in enumerate(B20_SLIDES):
        dst = f'{loc}/{sid}.tiff'
        if not os.path.exists(dst):
            shutil.copy2(f'{PANDA_TIFF_DIR}/{sid}.tiff', dst)
        coords, cattrs, st = clam_patch_slide(dst, f'{CLAM_WORK}/b20_{sid}', 256)     # PANDA level 0 = 20x
        prov_path = first_existing(f'{PROVIDER_PANDA_H5}/{sid}.h5', f'{PROVIDER_PANDA_PT}/{sid}.pt')
        pf, pc, pinfo = read_feature_file(prov_path)
        cs, ps = (coord_set(coords) if coords is not None else set()), coord_set(pc)
        rec = {'slide_id': sid, 'n_clam': len(cs), 'n_provider': len(ps), 'coords_identical': bool(cs == ps),
               'coords_jaccard': len(cs & ps) / max(1, len(cs | ps)), 'clam_status': st, 'clam_coords_attrs': cattrs,
               'provider_file': prov_path, 'provider_coords_attrs': pinfo.get('coords_attrs'), 'variants': {}}
        if coords is not None and len(coords):
            ia, ib = match_by_coords(coords, pc)
            rec['n_matched'] = int(len(ia))
            with openslide.OpenSlide(dst) as wsi:
                imgs = [read_patch(wsi, x, y, 256, TARGET_PX) for x, y in coords[ia]]
            for tname in TRANSFORM_VARIANTS:
                tf = make_transform(tname)
                X = torch.stack([tf(im) for im in imgs])
                for prec in PRECISION_VARIANTS:
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    t0 = time.time()
                    feats = encode_batches(model, X.split(encoder_batch_size(prec)), prec)
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    dt = time.time() - t0
                    cos = cosine_rows(feats, pf[ib])
                    key = f'{tname}|{prec}'
                    pooled.setdefault(key, []).append(cos)
                    if si > 0:                     # slide 0 includes warm-up / autotuning
                        speed.setdefault(key, []).append(len(X) / max(dt, 1e-6))
                    rec['variants'][key] = describe(cos)
                del X
        per_slide.append(rec)
        print(f"{sid[:8]}: CLAM {rec['n_clam']} vs provider {rec['n_provider']} patches | coordinates identical "
              f"{rec['coords_identical']} | matched {rec.get('n_matched', 0)}")
    coords_ok = len(per_slide) == len(B20_SLIDES) and all(r['coords_identical'] for r in per_slide)
    variants = {}
    for key, parts in pooled.items():               # every variant's numbers are recorded
        c = np.concatenate(parts)
        d = describe(c)
        d['meets_thresholds'] = bool(d['median'] >= B20_THRESH['median_cos'] and d['min'] >= B20_THRESH['min_cos'])
        d['images_per_s'] = float(np.median(speed[key])) if speed.get(key) else None
        d['cosines'] = [round(float(v), 6) for v in c]
        variants[key] = d
    best, ok = b20_select(variants, coords_ok, B20_THRESH)
    g = {'gate': 'B20', 'PASS': ok, 'coords_identical_all': coords_ok, 'thresholds': B20_THRESH,
         'selection_rule': ('pre-specified: all transform x precision variants are run; the variant with the highest median '
                            'cosine (ties: higher minimum) is selected; PASS only if coordinates are identical on 4/4 slides '
                            f'and the selected variant has median >= {B20_THRESH["median_cos"]} and minimum >= '
                            f'{B20_THRESH["min_cos"]}'),
         'best_matching': best,
         'selected': ({'key': best, 'transform': best.split('|')[0], 'precision': best.split('|')[1]} if ok else None),
         'variants': variants, 'per_slide': per_slide, 'uni2h_revision': _UNI2H.get('revision'),
         'timm_kwargs': {k: str(v) for k, v in UNI2H_TIMM_KWARGS.items()}, 'transform_variants': TRANSFORM_VARIANTS,
         'precision_variants': PRECISION_VARIANTS, 'clam': {'seg': CLAM_SEG_PARAMS, 'filter': CLAM_FILTER_PARAMS,
                                                            'patch': CLAM_PATCH_PARAMS, 'vendor_sha256': CLAM_VENDOR_SHA},
         'versions': VERSIONS, 'utc': now_utc()}
    json_dump(g, B20_JSON)
    return g


B20 = run_gate_b20()
print(f"{'variant':28s} {'median':>8s} {'min':>8s} {'p1':>8s} {'img/s':>7s}  meets thresholds")
for k, v in sorted(B20['variants'].items(), key=lambda kv: -kv[1]['median']):
    print(f"{k:28s} {v['median']:8.5f} {v['min']:8.5f} {v['p1']:8.5f} {(v['images_per_s'] or 0):7.0f}  {v['meets_thresholds']}")
print('\n' + '=' * 90)
print(f"GATE B20 {'PASS' if B20['PASS'] else 'FAIL'}: coordinates identical on all slides = {B20['coords_identical_all']}; "
      f"selected (highest median cosine) {B20['best_matching']}; used for extraction: {B20['selected']}")
if B20['PASS'] and B20['variants'][B20['selected']['key']]['images_per_s']:
    _ips = B20['variants'][B20['selected']['key']]['images_per_s']
    print(f'  measured {_ips:.0f} patches/s -> ~{13500 / _ips / 60:.1f} min of UNI2-h per DX slide of 13,500 patches '
          '(plus ~1-2 min download, overlapped)')
if not B20['PASS']:
    print('  -> the PRIMARY arm (6b) and the TS extraction (7) will be SKIPPED; the UNI2-h half falls back to the TRIDENT '
          'archive arm, cancer-only, with the mismatch disclosed. See gates/B20_feature_level.json.')
print('=' * 90)
"""

CELL_ARCHIVE = r"""
# ---- TRIDENT archive streaming (used by steps 2 and 3) + provenance of every h5 attribute ----
PROV_JSON = f'{GATES}/archive_provenance.json'


def first_existing(*paths):
    return next((p for p in paths if p and os.path.exists(p)), None)


def load_provenance():
    if os.path.exists(PROV_JSON):
        p = json.load(open(PROV_JSON))
    else:
        p = {'archive': ARCHIVE_URL}
    for k in ('members_seen', 'files', 'bad'):
        p.setdefault(k, {})
    return p


def provenance_summary(prov):
    from collections import Counter
    cnt = {}
    for info in prov['files'].values():
        cnt.setdefault('keys', Counter())[json.dumps(info.get('keys'))] += 1
        for k, v in info.get('file_attrs', {}).items():
            cnt.setdefault(f'file.{k}', Counter())[json.dumps(v)] += 1
        for dname, d in info.get('datasets', {}).items():
            cnt.setdefault(f'{dname}.dtype', Counter())[d.get('dtype')] += 1
            for k, v in d.get('attrs', {}).items():
                if k != 'name':
                    cnt.setdefault(f'{dname}.{k}', Counter())[json.dumps(v)] += 1
    return {k: dict(c.most_common(25)) for k, c in cnt.items()}


class _CountingReader:
    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def read(self, size=-1):
        b = self.raw.read(size)
        self.n += len(b)
        return b


def _open_archive():
    import urllib.request
    req = urllib.request.Request(ARCHIVE_URL, headers={'Authorization': f'Bearer {HF_TOKEN}',
                                                       'User-Agent': 'clam-tr-nca-r1-05/1.0'})
    return urllib.request.urlopen(req, timeout=600)


def archive_files_on_disk(wanted):
    return {s: f'{LOCAL_ARCHIVE_DIR}/{s}.h5' for s in wanted if os.path.exists(f'{LOCAL_ARCHIVE_DIR}/{s}.h5')}


def stream_extract_archive(wanted_ids, stop_when_on_disk=None, retries=3):
    # stream TCGA-PRAD.tar.gz (tarfile mode r|gz), write ONLY wanted members to local disk (atomic .part -> .h5) and
    # verify each; resume-safe (members already on disk are streamed through without writing); stop_when_on_disk ends
    # the stream early (gate B21 needs only the first 10 members)
    wanted = set(wanted_ids)
    prov = load_provenance()
    have = set(archive_files_on_disk(wanted))
    target = len(wanted) if stop_when_on_disk is None else min(len(wanted), int(stop_when_on_disk))
    if len(have) >= target:
        print(f'archive: {len(have)}/{len(wanted)} wanted members already on local disk')
        return prov
    cache = FEATURE_CACHE['archive']
    if stop_when_on_disk is None and os.path.isdir(cache):
        cached = {f[:-3] for f in os.listdir(cache) if f.endswith('.h5')}
        if wanted <= cached:
            for s in tqdm(sorted(wanted - have), desc='archive members from the Drive cache'):
                shutil.copy2(f'{cache}/{s}.h5', f'{LOCAL_ARCHIVE_DIR}/{s}.h5')
            return prov
    for attempt in range(1, retries + 1):
        try:
            resp = _open_archive()
            src, t0 = _CountingReader(resp), time.time()
            with tarfile.open(fileobj=src, mode='r|gz') as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    stem = slide_stem(m.name)
                    prov['members_seen'][m.name] = int(m.size)       # archive order + size of every member seen
                    if stem not in wanted or stem in have:
                        continue
                    dst = f'{LOCAL_ARCHIVE_DIR}/{stem}.h5'
                    tmp = dst + '.part'
                    with tf.extractfile(m) as fh, open(tmp, 'wb') as out:
                        shutil.copyfileobj(fh, out, 16 << 20)
                    ok, info = verify_provider_h5(tmp)
                    info.update({'member': m.name, 'size_bytes': int(m.size), 'extracted_utc': now_utc()})
                    if not ok:
                        prov['bad'][stem] = info
                        os.remove(tmp)
                        print(f'  BAD member {m.name}: {info}')
                        continue
                    os.replace(tmp, dst)
                    prov['files'][stem] = info
                    have.add(stem)
                    if len(have) % 25 == 0 or len(have) >= target:
                        el = time.time() - t0
                        rate = src.n / max(el, 1.0)
                        print(f'  {len(have)}/{len(wanted)} on disk | {src.n / 1e9:.1f}/{ARCHIVE_BYTES / 1e9:.1f} GB read | '
                              f'{rate / 1e6:.0f} MB/s | eta {(ARCHIVE_BYTES - src.n) / max(rate, 1.0) / 60:.0f} min | '
                              f"/content free {free_gb('/content'):.0f} GB")
                        json_dump(prov, PROV_JSON)
                    if len(have) >= target:
                        break
            resp.close()
            json_dump(prov, PROV_JSON)
            if len(have) >= target:
                break
        except Exception as e:
            json_dump(prov, PROV_JSON)
            print(f'archive stream attempt {attempt}/{retries} failed: {type(e).__name__}: {e}')
            time.sleep(30)
    return prov
"""

CELL_B21 = r"""
# ---- Step 2: Gate B21 -- the provider's 20x convention on TCGA (h5 attributes + observed steps vs our UNI v1 cache) ----
B21_JSON = f'{GATES}/B21_convention.json'


def run_gate_b21():
    if os.path.exists(B21_JSON) and not RERUN_B21:
        g = json.load(open(B21_JSON))
        print(f"B21 re-used from {B21_JSON}: {'PASS' if g['PASS'] else 'FAIL'} ({g['verdict']['frac_equal']:.0%} equal)")
        return g
    n = B21_THRESH['n_slides']
    prov = stream_extract_archive(DX_IDS, stop_when_on_disk=n)
    on_disk = archive_files_on_disk(DX_IDS)
    order = [slide_stem(m) for m in prov['members_seen']]
    pick = [s for s in order if s in on_disk][:n]
    pick += [s for s in sorted(on_disk) if s not in pick][:n - len(pick)]
    rows = []
    for sid in pick:
        _, pc, pinfo = read_feature_file(on_disk[sid], with_features=False)
        _, oc, _ = read_feature_file(f'{OUR_UNI_DX}/{sid}.pt', with_features=False, mmap=True)
        r = b21_row(sid, pc, pinfo['coords_attrs'], oc)
        rows.append(r)
        print(f"{sid[:23]}  provider step {r['provider_step_level0']} (observed {r['provider_observed_step']}, attrs "
              f"{r['provider_attrs']})  ours {r['our_step_level0']}  equal {r['equal']}")
    verdict = b21_verdict(rows, B21_THRESH['min_frac_equal'], min_slides=min(5, n))
    g = {'gate': 'B21', 'PASS': verdict['PASS'], 'verdict': verdict, 'thresholds': B21_THRESH,
         'rule': ('provider level-0 step (coords attribute patch_size_level0, else the minimum positive coordinate step) '
                  'equals the minimum positive step of our UNI v1 coordinates on >= 95 % of the first archive members'),
         'rows': rows, 'utc': now_utc()}
    json_dump(g, B21_JSON)
    return g


B21 = run_gate_b21()
print('\n' + '=' * 90)
print(f"GATE B21 {'PASS' if B21['PASS'] else 'FAIL'}: provider convention == ours on {B21['verdict']['frac_equal']:.0%} of "
      f"{B21['verdict']['n_usable']} slides")
if not B21['PASS']:
    print('  -> DX inference (steps 3-6) continues; the TS extraction (step 7) is blocked while TS_REQUIRES_B21 = True')
print('=' * 90)
"""

CELL_STEP3 = r"""
# ---- Step 3: archive extraction (only the 426 labelled DX members) + completeness / shape gate + provenance ----
if RUN_ARCHIVE_ARM:
    print(f"/content free {free_gb('/content'):.0f} GB (the 426 members need ~26.1 GB; streamed, so peak ~27 GB)")
    prov = stream_extract_archive(DX_IDS)
    on_disk = archive_files_on_disk(DX_IDS)
    for s, p in on_disk.items():                 # provenance of members extracted by an earlier session
        if s not in prov['files']:
            ok, info = verify_provider_h5(p)
            info['member'] = os.path.basename(p)
            prov['files'][s] = info
    bad = sorted(s for s, p in on_disk.items() if not verify_provider_h5(p)[0])
    missing = sorted(set(DX_IDS) - set(on_disk))
    skipped = sorted(m for m in prov['members_seen'] if slide_stem(m) not in set(DX_IDS))
    prov['summary'] = {'n_wanted': len(DX_IDS), 'n_on_disk': len(on_disk), 'n_missing': len(missing), 'n_bad': len(bad),
                       'n_members_seen': len(prov['members_seen']), 'n_skipped_not_labelled': len(skipped),
                       'skipped_members': skipped, 'attribute_values': provenance_summary(prov), 'utc': now_utc()}
    json_dump(prov, PROV_JSON)
    print(json.dumps({k: v for k, v in prov['summary'].items() if k not in ('attribute_values', 'skipped_members')}, indent=1))
    for k in ('keys', 'coords.savetodir', 'coords.level0_magnification', 'coords.patch_size_level0', 'coords.target_magnification',
              'coords.patch_size', 'features.dtype'):
        print(f"  {k}: {prov['summary']['attribute_values'].get(k)}")
    assert not missing, f'GATE FAILED: {len(missing)} labelled DX slides are missing from the archive: {missing[:5]}'
    assert not bad, f'GATE FAILED: {len(bad)} archive files fail the [1,N,1536] / [1,N,2] check: {bad[:5]}'
    print('GATE PASSED: 426/426 labelled DX slides present; features [1,N,1536]; coords [1,N,2]; N > 0')
    if free_gb(DRIVE) > DRIVE_MIN_FREE_GB['archive']:
        ensure_r1_dir(FEATURE_CACHE['archive'])
        for s, p in tqdm(sorted(on_disk.items()), desc='cache archive members on Drive'):
            dst = f"{FEATURE_CACHE['archive']}/{s}.h5"
            if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(p)):
                shutil.copy2(p, dst)
    else:
        print(f"Drive free {free_gb(DRIVE):.0f} GB <= {DRIVE_MIN_FREE_GB['archive']} GB: archive members kept on local disk only")
else:
    print('RUN_ARCHIVE_ARM = False: steps 3, 4a and 6 are skipped in this session')
"""

CELL_GRID = r"""
# ---- Step 4: coordinate-overlap statistics on the 426 DX slides (E26b): ours (UNI v1) / TRIDENT provider / reproduced CLAM ----
from scipy.stats import spearmanr
GRID_JSON = f'{OUT}/grid_comparison_tcga426.json'
OUR_COORDS_CACHE = f'{OUT}/grid_cache/ours_uni_v1_coords.npz'
GRID_LATTICE = 32           # level-0 px, as ia03 on PANDA
GRID_PAIRS = [('provider_trident', 'ours_uni_v1'), ('reproduced_clam', 'ours_uni_v1'), ('reproduced_clam', 'provider_trident')]


def load_our_coords(slide_ids):
    os.makedirs(os.path.dirname(OUR_COORDS_CACHE), exist_ok=True)
    cache = dict(np.load(OUR_COORDS_CACHE)) if os.path.exists(OUR_COORDS_CACHE) else {}
    missing = [s for s in slide_ids if s not in cache]
    if missing:
        def _one(s):
            _, c, _ = read_feature_file(f'{OUR_UNI_DX}/{s}.pt', with_features=False, mmap=True)
            return s, c.astype(np.int64)
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            for s, c in tqdm(ex.map(_one, missing), total=len(missing), desc='our UNI v1 coordinates (Drive, once)'):
                cache[s] = c
        tmp = OUR_COORDS_CACHE[:-4] + '.tmp.npz'
        np.savez_compressed(tmp, **cache)
        os.replace(tmp, OUR_COORDS_CACHE)
    return cache


def grid_sources(sid, ours):
    out = {}
    if sid in ours and len(ours[sid]):
        out['ours_uni_v1'] = (ours[sid], coord_step_info(ours[sid])['observed_step'])
    for name, paths in (('provider_trident', (f'{LOCAL_ARCHIVE_DIR}/{sid}.h5', f"{FEATURE_CACHE['archive']}/{sid}.h5")),
                        ('reproduced_clam', (f'{LOCAL_REPRO_DX}/{sid}.h5', f"{FEATURE_CACHE['repro_dx']}/{sid}.h5"))):
        p = first_existing(*paths)
        if p:
            _, c, info = read_feature_file(p, with_features=False)
            c = c.astype(np.int64)
            out[name] = (c, footprint_from_attrs(info['coords_attrs']) or coord_step_info(c)['observed_step'])
    return out


def run_grid_comparison():
    ours = load_our_coords(DX_IDS)
    per = []
    for sid in tqdm(DX_IDS, desc='grid comparison'):
        src = grid_sources(sid, ours)
        rec = {'slide_id': sid}
        for k, (c, fp) in src.items():
            rec[f'n_{k}'], rec[f'footprint_{k}'] = int(len(c)), fp
            rec[f'origin_mod_footprint_{k}'] = [int(c[:, 0].min() % fp), int(c[:, 1].min() % fp)] if fp else None
        for a, b in GRID_PAIRS:
            if a in src and b in src:
                rec[f'{a}__vs__{b}'] = grid_compare(src[a][0], src[a][1], src[b][0], src[b][1], GRID_LATTICE)
        per.append(rec)
    summ = {}
    for a, b in GRID_PAIRS:
        key = f'{a}__vs__{b}'
        rs = [r[key] for r in per if key in r]
        if not rs:
            continue
        s = {'n_slides': len(rs), 'median_n_a': float(np.median([r['n_a'] for r in rs])),
             'median_n_b': float(np.median([r['n_b'] for r in rs]))}
        for m in ('ratio_a_over_b', 'jaccard', 'frac_a_in_b', 'frac_b_in_a'):
            v = np.asarray([r[m] for r in rs if r[m] is not None], dtype=float)
            s[m] = {'median': float(np.median(v)), 'q25': float(np.quantile(v, 0.25)), 'q75': float(np.quantile(v, 0.75))}
        s['spearman_counts'] = float(spearmanr([r['n_a'] for r in rs], [r['n_b'] for r in rs]).correlation) if len(rs) > 2 else None
        summ[key] = s
    out = {'lattice_px_level0': GRID_LATTICE,
           'rasterisation': 'a lattice cell is tiled if its centre lies inside a patch footprint (footprint = level-0 patch size)',
           'pairs': [f'{a}__vs__{b}' for a, b in GRID_PAIRS], 'summary': summ, 'per_slide': per, 'utc': now_utc()}
    json_dump(out, GRID_JSON)
    for k, s in summ.items():
        print(f"{k}: n={s['n_slides']} | patches {s['median_n_a']:.0f} vs {s['median_n_b']:.0f} | ratio "
              f"{s['ratio_a_over_b']['median']:.3f} [{s['ratio_a_over_b']['q25']:.3f}, {s['ratio_a_over_b']['q75']:.3f}] | "
              f"Jaccard {s['jaccard']['median']:.3f} | a in b {s['frac_a_in_b']['median']:.3f} | b in a "
              f"{s['frac_b_in_a']['median']:.3f} | Spearman {s['spearman_counts']}")
    return out


if RUN_ARCHIVE_ARM:
    GRID = run_grid_comparison()      # step 4a (ours vs TRIDENT); re-run in step 4b once reproduced slides exist
"""

CELL_STEP5 = r"""
# ---- Step 5: checkpoint-reproduction gate (each UNI2-h fold model reproduces its recorded PANDA fold QWK) ----
CKPT_GATE_JSON = f'{GATES}/checkpoint_reproduction.json'
ENTRIES, NOTES = discover_model_entries('UNI2-h', V20_UNI2H, NESTED_ROOT)
for _n in NOTES:
    print('NOTE:', _n)
for _ps in sorted({(e['protocol'], e['seed']) for e in ENTRIES}):
    print(f"{_ps[0]} seed {_ps[1]}: {sorted({e['exp'] for e in ENTRIES if (e['protocol'], e['seed']) == _ps})}")


def load_panda_bag(sid):
    p = first_existing(f'{PROVIDER_PANDA_H5}/{sid}.h5', f'{PROVIDER_PANDA_PT}/{sid}.pt')
    assert p, f'no provider PANDA UNI2-h features for {sid}'
    f_, c_, _ = read_feature_file(p)
    return sid, f_, c_


def run_checkpoint_gate(entries):
    prev = json.load(open(CKPT_GATE_JSON)) if os.path.exists(CKPT_GATE_JSON) else {}
    results = prev.get('results', {})
    todo = [e for e in entries if RERUN_CKPT_GATE or not (entry_key(e) in results and results[entry_key(e)].get('pass')
                                                          and results[entry_key(e)].get('fingerprint') == fingerprint(e['ckpt']))]
    print(f'{len(entries) - len(todo)} fold models re-used from an earlier PASS; {len(todo)} to evaluate')
    for k in sorted({e['fold'] for e in todo}):
        fe = [e for e in todo if e['fold'] == k]
        recs = {entry_key(e): json.load(open(e['pred'])) for e in fe}
        id_sets = {tuple(sorted(r['slide_ids'])) for r in recs.values()}
        ids = sorted(set().union(*[set(r['slide_ids']) for r in recs.values()]))
        bags = {}
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            for sid, f_, c_ in tqdm(ex.map(load_panda_bag, ids), total=len(ids), desc=f'fold {k}: provider PANDA features'):
                bags[sid] = (torch.from_numpy(f_), torch.from_numpy(c_))
        for e in fe:
            rec = recs[entry_key(e)]
            model, temp, hp = load_entry_model(e, ENCODER_DIM['UNI2-h'])
            y, rec_pred = np.asarray(rec['labels']).astype(int), np.asarray(rec['predictions']).astype(int)
            q_rec = qwk_v20(y, rec_pred)
            q_meta = (json.load(open(e['meta'])).get('best_qwk') if e.get('meta') and os.path.exists(e['meta'])
                      else rec.get('outer_qwk_at_selected'))
            tried, chosen = {}, None
            for variant in CKPT_GATE_VARIANTS:
                preds = np.asarray([int(model_probs(model, bags[s][0].to(device), bags[s][1].to(device), temp, variant).argmax())
                                    for s in rec['slide_ids']])
                agree, q_new = float((preds == rec_pred).mean()), qwk_v20(y, preds)
                ok = abs(q_new - q_rec) <= CKPT_GATE['max_abs_dqwk'] and agree >= CKPT_GATE['min_agreement']
                tried[variant] = {'qwk_recomputed': q_new, 'agreement': agree, 'abs_dqwk': abs(q_new - q_rec), 'pass': bool(ok)}
                if ok:
                    chosen = variant
                    break
            results[entry_key(e)] = {'protocol': e['protocol'], 'seed': e['seed'], 'exp': e['exp'], 'fold': k, 'ckpt': e['ckpt'],
                                     'fingerprint': fingerprint(e['ckpt']), 'n_slides': len(rec['slide_ids']),
                                     'fold_slide_sets_identical_across_models': len(id_sets) == 1,
                                     'qwk_recorded_predictions': q_rec, 'qwk_recorded_meta': q_meta,
                                     'attention_temperature': temp, 'gamma_values': hp.get('gamma_values'),
                                     'tried': tried, 'variant': chosen, 'pass': chosen is not None, 'utc': now_utc()}
            t = tried[chosen or CKPT_GATE_VARIANTS[-1]]
            print(f"{entry_key(e):42s} recorded {q_rec:.4f} (meta {q_meta}) | recomputed {t['qwk_recomputed']:.4f} | "
                  f"agreement {t['agreement']:.4f} | {chosen or 'FAIL'}")
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        del bags
        gc.collect()
        json_dump({'results': results, 'thresholds': CKPT_GATE, 'variants': CKPT_GATE_VARIANTS}, CKPT_GATE_JSON)
    cur = {entry_key(e): results[entry_key(e)] for e in entries}
    failed = [k_ for k_, r in cur.items() if not r['pass']]
    json_dump({'results': results, 'current_entries': sorted(cur), 'PASS': bool(cur) and not failed, 'failed': failed,
               'thresholds': CKPT_GATE, 'variants': CKPT_GATE_VARIANTS, 'utc': now_utc()}, CKPT_GATE_JSON)
    assert cur, 'no UNI2-h checkpoints found'
    assert not failed, (f'GATE FAILED (checkpoint reproduction) for {failed}: do not run or use TCGA inference; '
                        f'see {CKPT_GATE_JSON}')
    print(f"GATE PASSED: all {len(cur)} UNI2-h fold models reproduce their recorded PANDA fold QWK "
          f"(abs dQWK <= {CKPT_GATE['max_abs_dqwk']}, argmax agreement >= {CKPT_GATE['min_agreement']})")
    return cur


CKPT_RESULTS = run_checkpoint_gate(ENTRIES)
MODELS = load_models(ENTRIES, ENCODER_DIM['UNI2-h'])
print(f'{len(MODELS)} fold models on {device}')
"""

CELL_STEP6 = r"""
# ---- Step 6: TCGA DX inference on the TRIDENT archive features (SENSITIVITY arm) ----
def part_path(fs, cohort, tag='all'):
    return f'{PARTS}/{fs}__{cohort}__{tag}.csv'


def merge_all_parts():
    df = merge_part_files(glob.glob(f'{PARTS}/*.csv'), INFER_KEY)
    if len(df):
        tmp = f'{OUT}/per_fold_probs.csv.tmp'
        df.to_csv(tmp, index=False)
        os.replace(tmp, f'{OUT}/per_fold_probs.csv')
    return df


if RUN_ARCHIVE_ARM:
    _items = [(r.slide_id, int(r.isup_grade), f'{LOCAL_ARCHIVE_DIR}/{r.slide_id}.h5')
              for r in dx_labels.sort_values('slide_id').itertuples()]
    _part = PartFile(part_path(FS_ARCHIVE, 'DX'), INFER_COLS, INFER_KEY)
    _t0 = time.time()
    _n = infer_slides(_items, MODELS, _part, 'DX', FS_ARCHIVE, 'UNI2-h', INFER_PRECISION, desc='TRIDENT archive, DX')
    print(f'{_n} new rows in {(time.time() - _t0) / 60:.1f} min')
    ALL = merge_all_parts()
    print('\nCancer-only DX, TRIDENT archive (per-fold-model mean/SD and 5-fold ensemble; argmax / E[ISUP] at T = 1):')
    summarize_tcga(ALL[ALL['feature_source'] == FS_ARCHIVE], 'DX')
"""

CELL_REPRO_RUNNER = r"""
# ---- Reproduced-pipeline runner: GDC download (next slide prefetched) -> CLAM -> UNI2-h -> h5 -> inference -> delete ----
TIMING_COLS = ['slide_id', 'cohort', 'status', 'size_gb', 'mag', 'ps0', 'n_patches', 'download_s', 'patch_s', 'extract_s',
               'infer_s', 'utc']


def extraction_variant(b20):
    # the pre-specified B20 selection (highest median cosine), used only when B20 passed; no manual override
    assert b20 and b20.get('PASS') and b20.get('selected'), 'gate B20 did not pass: the reproduced pipeline is not established'
    return dict(b20['selected'])


def h5_ok(p):
    return bool(p) and os.path.exists(p) and verify_provider_h5(p)[0]


def run_reproduced_arm(items, cohort, local_dir, cache_dir, min_free_cache_gb, part, progress_path, timing_path, variant):
    os.makedirs(local_dir, exist_ok=True)
    prog = json.load(open(progress_path)) if os.path.exists(progress_path) else {'completed': [], 'failed': {}, 'no_patches': []}
    timing = PartFile(timing_path, TIMING_COLS, ['slide_id'])
    use_cache = free_gb(DRIVE) > min_free_cache_gb
    if use_cache:
        ensure_r1_dir(cache_dir)
    todo = []
    for it in items:
        sid = it['slide_id']
        have = next((p for p in (f'{local_dir}/{sid}.h5', f'{cache_dir}/{sid}.h5') if h5_ok(p)), None)
        if have:
            if use_cache and not os.path.exists(f'{cache_dir}/{sid}.h5'):
                shutil.copy2(have, f'{cache_dir}/{sid}.h5')
            infer_slides([(sid, it['label'], have)], MODELS, part, cohort, FS_REPRO, 'UNI2-h', INFER_PRECISION)
        elif sid not in prog['no_patches']:
            todo.append(it)
    print(f"{cohort}: {len(items)} slides, {len(items) - len(todo)} already extracted, {len(todo)} to extract | variant "
          f"{variant['key']} | Drive cache {'on' if use_cache else 'off'} ({free_gb(DRIVE):.0f} GB free)")
    procs = {}

    def prefetch(j):
        if j < len(todo):
            it = todo[j]
            procs[j] = start_download(it['uuid'], f"{LOCAL_SLIDES}/{it['slide_id']}", it['slide_id'] + '.svs')

    prefetch(0)
    t_loop = time.time()
    for j, it in enumerate(todo):
        sid, d = it['slide_id'], f"{LOCAL_SLIDES}/{it['slide_id']}"
        t0 = time.time()
        path = finish_download(procs.pop(j, None), it['uuid'], d, sid + '.svs', it.get('size'))
        row = {'slide_id': sid, 'cohort': cohort, 'size_gb': round((it.get('size') or 0) / 1e9, 3),
               'download_s': round(time.time() - t0, 1), 'utc': now_utc()}
        prefetch(j + 1)                       # the next slide downloads while this one is processed
        if path is None:
            prog['failed'][sid] = row['status'] = 'download_failed'
        else:
            try:
                res = process_slide_reproduced(sid, path, f'{local_dir}/{sid}.h5', variant, CLAM_WORK, NOTEBOOK_NAME)
            except Exception as e:
                res = {'status': f'error: {type(e).__name__}: {e}'}
            row.update({'status': res['status'], 'mag': res.get('mag'), 'ps0': res.get('ps0'), 'n_patches': res.get('n'),
                        'patch_s': res.get('t_patch'), 'extract_s': res.get('t_extract')})
            if res['status'] == 'ok':
                t1 = time.time()
                infer_slides([(sid, it['label'], f'{local_dir}/{sid}.h5')], MODELS, part, cohort, FS_REPRO, 'UNI2-h',
                             INFER_PRECISION, flush_every=10 ** 9)
                row['infer_s'] = round(time.time() - t1, 1)
                if use_cache:
                    shutil.copy2(f'{local_dir}/{sid}.h5', f'{cache_dir}/{sid}.h5')
                prog['completed'] = sorted(set(prog['completed']) | {sid})
                prog['failed'].pop(sid, None)
            elif res['status'] == 'no_patches':
                prog['no_patches'] = sorted(set(prog['no_patches']) | {sid})
            else:
                prog['failed'][sid] = res['status']
        shutil.rmtree(d, ignore_errors=True)
        timing.add(row)
        timing.flush()
        json_dump(prog, progress_path)
        if (j + 1) % 5 == 0:
            part.flush()
        if (j + 1) % 20 == 0 and use_cache and free_gb(DRIVE) < min_free_cache_gb:
            use_cache = False
            print('  Drive free space fell below the threshold: Drive caching switched off')
        el = (time.time() - t_loop) / 60
        print(f"[{j + 1}/{len(todo)}] {sid[:23]} {row['status']} n={row.get('n_patches')} mag={row.get('mag')} | dl "
              f"{row['download_s']}s patch {row.get('patch_s')}s extract {row.get('extract_s')}s | {el / (j + 1):.1f} "
              f"min/slide, eta {el / (j + 1) * (len(todo) - j - 1) / 60:.1f} h")
    part.flush()
    timing.flush()
    if prog['failed']:
        print(f"{len(prog['failed'])} slides failed (re-run this cell to retry): {list(prog['failed'].items())[:5]}")
    return prog
"""

CELL_STEP6B = r"""
# ---- Step 6b: PRIMARY arm -- self-extract the DX slides of SLIDE_RANGE with the reproduced CLAM pipeline ----
VARIANT = extraction_variant(B20) if B20['PASS'] else None
primary_reasons = []
if not B20['PASS']:
    primary_reasons.append('gate B20 did not pass (the reproduced pipeline is not established at feature level)')
if PRIMARY_REQUIRES_B21 and not B21['PASS']:
    primary_reasons.append('gate B21 did not pass and PRIMARY_REQUIRES_B21 = True')
if RUN_PRIMARY_ARM and not primary_reasons:
    _gdc = pd.read_csv(GDC_MANIFEST, sep='\t')
    _size_of = dict(zip(_gdc['id'], _gdc['size']))
    _dx = dx_labels.sort_values('slide_id').reset_index(drop=True)
    _sel = set(slide_range_select(list(_dx['slide_id']), SLIDE_RANGE))
    _items = [{'slide_id': r.slide_id, 'label': int(r.isup_grade), 'uuid': r.gdc_file_uuid, 'size': _size_of.get(r.gdc_file_uuid)}
              for r in _dx.itertuples() if r.slide_id in _sel]
    _tag = f'range{SLIDE_RANGE[0]}-{SLIDE_RANGE[1]}'
    print(f"PRIMARY arm {SLIDE_RANGE}: {len(_items)} slides, {sum((i['size'] or 0) for i in _items) / 1e9:.0f} GB from GDC, "
          f"/content free {free_gb('/content'):.0f} GB")
    _part = PartFile(part_path(FS_REPRO, 'DX', _tag), INFER_COLS, INFER_KEY)
    run_reproduced_arm(_items, 'DX', LOCAL_REPRO_DX, FEATURE_CACHE['repro_dx'], DRIVE_MIN_FREE_GB['repro_dx'], _part,
                       f'{PROGRESS}/reproduced_dx_{_tag}.json', f'{PROGRESS}/timing_reproduced_dx_{_tag}.csv', VARIANT)
    ALL = merge_all_parts()
    print('\nCancer-only DX, reproduced CLAM pipeline (all slides done so far, all sessions):')
    summarize_tcga(ALL[ALL['feature_source'] == FS_REPRO], 'DX')
elif RUN_PRIMARY_ARM:
    print('=' * 90 + '\nPRIMARY ARM SKIPPED: ' + '; '.join(primary_reasons) +
          '\nFallback: the UNI2-h half is reported from the TRIDENT archive arm only (cancer-only); disclose the mismatch.\n'
          + '=' * 90)
"""

CELL_STEP7 = r"""
# ---- Step 7: the 118 benign Tissue Slides with the same reproduced pipeline (decision B5) ----
ts_reasons = [] if B20['PASS'] else ['gate B20 did not pass']
if TS_REQUIRES_B21 and not B21['PASS']:
    ts_reasons.append('gate B21 did not pass (TS_REQUIRES_B21 = True)')


def benign_summary(df):
    rows = []
    for (fs, prot, seed, exp), g in df[df['cohort'] == 'TS'].groupby(['feature_source', 'protocol', 'seed', 'exp']):
        ens = g.groupby('slide_id')[PROB_COLS].mean()
        P = ens.values
        rows.append({'feature_source': fs, 'protocol': prot, 'seed': seed, 'exp': exp, 'n_benign': len(ens),
                     'isup0_argmax': int((decode_argmax(P) == 0).sum()), 'isup0_eisup': int((decode_eisup(P) == 0).sum())})
    out = pd.DataFrame(rows)
    if len(out):
        print(out.to_string(index=False))
    return out


if RUN_TS and not ts_reasons:
    _ts = pd.read_csv(LABELS_TS).sort_values('slide_id')
    assert len(_ts) == 118, len(_ts)
    _items = [{'slide_id': r.slide_id, 'label': int(r.isup_grade), 'uuid': r.gdc_file_uuid, 'size': int(r.file_size_bytes)}
              for r in _ts.itertuples()]
    _part = PartFile(part_path(FS_REPRO, 'TS'), INFER_COLS, INFER_KEY)
    run_reproduced_arm(_items, 'TS', LOCAL_TS_DIR, FEATURE_CACHE['ts'], DRIVE_MIN_FREE_GB['ts'], _part,
                       f'{PROGRESS}/reproduced_ts.json', f'{PROGRESS}/timing_reproduced_ts.csv', VARIANT)
    ALL = merge_all_parts()
    print('\nBenign Tissue Slides (5-fold ensembles) decoded to ISUP 0:')
    benign_summary(ALL)
elif RUN_TS:
    print('=' * 90 + '\nTS EXTRACTION SKIPPED: ' + '; '.join(ts_reasons) +
          '\nThe UNI2-h half is reported on cancer-only compositions; our UNI v1 benign features are never mixed in.\n'
          + '=' * 90)
"""

CELL_GRID_4B = r"""
# ---- Step 4b: three-grid comparison (ours / TRIDENT / reproduced CLAM) on every slide that now has all of them ----
if any(os.path.exists(f'{LOCAL_REPRO_DX}/{s}.h5') or os.path.exists(f"{FEATURE_CACHE['repro_dx']}/{s}.h5") for s in DX_IDS):
    GRID = run_grid_comparison()
else:
    print('no reproduced DX slides yet: step 4b skipped')
"""

CELL_STEP8 = r"""
# ---- Step 8: bag-size subsampling (sizes 128 ... 4096 and the full bag, 5 draws, every passing configuration) ----
BAG_COLS = ['protocol', 'seed', 'exp', 'fold', 'slide_id', 'label', 'cohort', 'feature_source', 'n_full', 'target_n', 'n_used',
            'draw', 'capped'] + PROB_COLS
BAG_KEY = ['protocol', 'seed', 'exp', 'fold', 'slide_id', 'cohort', 'feature_source', 'target_n', 'draw']


def bag_sources():
    lab_dx = dict(zip(dx_labels['slide_id'], dx_labels['isup_grade']))
    _t = pd.read_csv(LABELS_TS)
    lab_ts = dict(zip(_t['slide_id'], _t['isup_grade']))
    out = []
    for fs, cohort, dirs, lab in ((FS_ARCHIVE, 'DX', (LOCAL_ARCHIVE_DIR, FEATURE_CACHE['archive']), lab_dx),
                                  (FS_REPRO, 'DX', (LOCAL_REPRO_DX, FEATURE_CACHE['repro_dx']), lab_dx),
                                  (FS_REPRO, 'TS', (LOCAL_TS_DIR, FEATURE_CACHE['ts']), lab_ts)):
        files = {}
        for d in dirs[::-1]:                       # local copies take precedence over Drive copies
            if os.path.isdir(d):
                files.update({f[:-3]: f'{d}/{f}' for f in os.listdir(d) if f.endswith('.h5') and f[:-3] in lab})
        out.append((fs, cohort, files, lab))
    return out


def summarize_bags(df, fs, cohort):
    if df.empty:
        return None
    df = df.copy()
    df['target_n'] = df['target_n'].astype(str)
    df['capped'] = df['capped'].astype(str).isin(['True', 'true', '1'])
    rows = []
    for (prot, seed, exp, tn), g in df.groupby(['protocol', 'seed', 'exp', 'target_n']):
        vals = []
        for dr in range(BAG_DRAWS):
            gd = g[g['draw'] == dr]
            if dr > 0:                              # slides whose bag is <= target size only have the capped draw 0
                gd = pd.concat([gd, g[(g['draw'] == 0) & g['capped']]])
            gd = gd.drop_duplicates(['slide_id', 'fold'], keep='first')
            ens = gd.groupby('slide_id').agg({**{c: 'mean' for c in PROB_COLS}, 'label': 'first'})
            P, y = ens[PROB_COLS].values, ens['label'].values
            vals.append((qwk(y, decode_eisup(P)), qwk(y, decode_argmax(P))) if cohort == 'DX'
                        else (float((decode_eisup(P) == 0).mean()), float((decode_argmax(P) == 0).mean())))
        v = np.asarray(vals)
        rows.append({'feature_source': fs, 'cohort': cohort, 'protocol': prot, 'seed': seed, 'exp': exp, 'target_n': tn,
                     'metric': 'qwk' if cohort == 'DX' else 'frac_isup0', 'eisup_mean': v[:, 0].mean(),
                     'eisup_sd': v[:, 0].std(ddof=1) if len(v) > 1 else 0.0, 'argmax_mean': v[:, 1].mean(),
                     'argmax_sd': v[:, 1].std(ddof=1) if len(v) > 1 else 0.0, 'n_slides': int(g['slide_id'].nunique())})
    s = pd.DataFrame(rows)
    s.to_csv(f'{BAG_DIR}/summary__{fs}__{cohort}.csv', index=False)
    print(s.pivot_table(index=['protocol', 'seed', 'exp'], columns='target_n', values='eisup_mean').round(3).to_string())
    return s


def run_bag_subsampling(models):
    for fs, cohort, files, lab in bag_sources():
        if not files:
            print(f'{fs} {cohort}: no feature files in this session -> skipped')
            continue
        part = PartFile(f'{BAG_DIR}/bag_probs__{fs}__{cohort}.csv', BAG_COLS, BAG_KEY)
        n_bags = len(files) * ((len(BAG_SIZES) - 1) * BAG_DRAWS + 1)
        print(f'{fs} {cohort}: {len(files)} slides, <= {n_bags:,} bags x {len(models)} fold models')
        for i, (sid, path) in enumerate(tqdm(sorted(files.items()), desc=f'bags {fs} {cohort}')):
            feats, coords, _ = read_feature_file(path)
            N = feats.shape[0]
            x_full, c_full = torch.from_numpy(feats).to(device), torch.from_numpy(coords).to(device)
            for tn in BAG_SIZES:
                for dr in ([0] if (tn is None or tn >= N) else range(BAG_DRAWS)):
                    idx, capped = bag_subsample_indices(N, tn, dr, sid)
                    it = torch.from_numpy(idx).to(device)
                    xi, ci = x_full[it], c_full[it]
                    for e, m, temp in models:
                        r = {'protocol': e['protocol'], 'seed': int(e['seed']), 'exp': e['exp'], 'fold': int(e['fold']),
                             'slide_id': sid, 'label': int(lab[sid]), 'cohort': cohort, 'feature_source': fs, 'n_full': int(N),
                             'target_n': 'full' if tn is None else int(tn), 'n_used': int(len(idx)), 'draw': int(dr),
                             'capped': bool(capped)}
                        if part.has(r):
                            continue
                        p = model_probs(m, xi, ci, temp, INFER_PRECISION).cpu().numpy()
                        r.update({PROB_COLS[k]: float(p[k]) for k in range(N_CLASSES)})
                        part.add(r)
            if (i + 1) % 10 == 0:
                part.flush()
        part.flush()
        summarize_bags(part.frame(), fs, cohort)


if RUN_BAG:
    _bag_models = [m for m in MODELS if BAG_PROTOCOLS is None or m[0]['protocol'] in BAG_PROTOCOLS]
    run_bag_subsampling(_bag_models)
"""

CELL_STEP9 = r"""
# ---- Step 9: summary -- what passed, what exists, what is analysed locally ----
ALL = merge_all_parts()


def gate_status(path):
    if not os.path.exists(path):
        return 'not run'
    return 'PASS' if json.load(open(path)).get('PASS') else 'FAIL'


print('GATES')
for _name, _p in (('B20 feature level (PANDA)', B20_JSON), ('B21 20x convention (TCGA)', B21_JSON),
                  ('checkpoint reproduction', CKPT_GATE_JSON)):
    print(f'  {_name:30s} {gate_status(_p):8s} {_p}')
_s = load_provenance().get('summary', {})
print(f"  archive completeness           {_s.get('n_on_disk', 0)}/{_s.get('n_wanted', 426)} on disk, missing "
      f"{_s.get('n_missing', '?')}, bad {_s.get('n_bad', '?')}   {PROV_JSON}")
if len(ALL):
    print('\nSlides with predictions, by arm / cohort / protocol / seed:')
    print(ALL.groupby(['feature_source', 'cohort', 'protocol', 'seed'])['slide_id'].nunique().rename('slides').to_string())
    _done = set(ALL[(ALL['feature_source'] == FS_REPRO) & (ALL['cohort'] == 'DX')]['slide_id'])
    _todo = [i for i, s in enumerate(DX_IDS) if s not in _done]
    print(f'\nPRIMARY arm coverage: {len(_done)}/426 DX slides; TS '
          f"{ALL[(ALL['feature_source'] == FS_REPRO) & (ALL['cohort'] == 'TS')]['slide_id'].nunique()}/118")
    if _todo:
        print(f'  slide indices still to extract (sorted order): {_todo[:10]}{" ..." if len(_todo) > 10 else ""} '
              f'(first {_todo[0]}, last {_todo[-1]})')
json_dump({'notebook': NOTEBOOK_NAME, 'versions': VERSIONS, 'session_plan': {'RUN_ARCHIVE_ARM': RUN_ARCHIVE_ARM,
           'RUN_PRIMARY_ARM': RUN_PRIMARY_ARM, 'SLIDE_RANGE': SLIDE_RANGE, 'RUN_TS': RUN_TS, 'RUN_BAG': RUN_BAG},
           'variant': VARIANT, 'infer_precision': INFER_PRECISION, 'n_models': len(MODELS),
           'model_sets': sorted({f"{e['protocol']}|{e['seed']}" for e, _, _ in MODELS}), 'notes': NOTES,
           'wall_min': (time.time() - T_START) / 60, 'utc': now_utc()},
          f"{OUT}/run_info_{now_utc().replace(':', '')}.json")
print(f'\nFor the local analysis: {OUT}/per_fold_probs.csv (columns {INFER_COLS}); gates/*.json; grid_comparison_tcga426.json; '
      f'bag_subsampling/; progress/timing_*.csv.')
"""


def notebook(cells, gpu="A100"):
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": gpu, "provenance": [], "machine_shape": "hm"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    for c in nb["cells"]:
        c["source"] = c["source"].splitlines(keepends=True)
    return nb


def check_and_write(cells, out_path, gpu="A100"):
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            compile(c["source"], f"<cell {i}>", "exec")          # syntax check of every code cell
    text = json.dumps(notebook(cells, gpu), indent=1, ensure_ascii=False)
    assert TOKEN_RE.search(text) is None, "Hugging Face token pattern found in the generated notebook"
    out_path.write_text(text, encoding="utf-8")
    return text


def clam_cell(root):
    return CELL_CLAM.replace("__CLAM_VENDOR_DICT__", json.dumps(clam_vendor_literal(root), indent=0))


def build_nb05(root=DEFAULT_ROOT, out_path=None):
    root = Path(root)
    out_path = Path(out_path) if out_path else root / "CLAM-master/final-code/09-nca-revision/R1_05_tcga_uni2h_archive_route.ipynb"
    m21, m23, m25 = v20_model_cells(root)
    cells = [
        md(MD_HEADER_05),
        md("## Step 0: setup and configuration"),
        code(CELL_SETUP), code(CELL_HELPERS), code(CELL_PIPELINE_CONSTANTS), code(CELL_CONFIG_05),
        md("## Model code (verbatim from `CLAM_TR_v20_UNI2h_Colab.ipynb` cells 21, 23 and 25) and model tools"),
        code(m21), code(m23), code(m25), code(CELL_MODEL_TOOLS),
        md("## Pipeline code: vendored CLAM patching, UNI2-h encoder, GDC download and one-slide extraction"),
        code(clam_cell(root)), code(CELL_UNI2H), code(CELL_GDC_REPRO), code(CELL_ARCHIVE),
        md("## Step 1: gate B20 (feature-level check of the reproduced provider pipeline, 4 PANDA slides, ~10-20 min)"),
        code(CELL_B20),
        md("## Step 2: gate B21 (provider 20x convention on TCGA; streams only the first ~10 archive members)"),
        code(CELL_B21),
        md("## Step 3: archive extraction (426 labelled DX members to the local disk) + completeness gate + provenance"),
        code(CELL_STEP3),
        md("## Step 4a: coordinate-overlap statistics, ours vs TRIDENT (E26b)"),
        code(CELL_GRID),
        md("## Step 5: checkpoint-reproduction gate on the provider PANDA features (must pass before any TCGA inference)"),
        code(CELL_STEP5),
        md("## Step 6: DX inference on the TRIDENT archive features (sensitivity arm)"),
        code(CELL_STEP6),
        md("## Step 6b: PRIMARY arm, self-extraction of `SLIDE_RANGE` with the reproduced CLAM pipeline + inference"),
        code(CELL_REPRO_RUNNER), code(CELL_STEP6B),
        md("## Step 7: benign Tissue Slides with the reproduced pipeline (runs only if B20 and B21 passed)"),
        code(CELL_STEP7),
        md("## Step 4b: three-grid comparison (ours / TRIDENT / reproduced CLAM)"),
        code(CELL_GRID_4B),
        md("## Step 8: bag-size subsampling (mirror of the R1_01 analysis)\n\nSame rule as R1_01 (UNI v1 half): sizes "
           "128, 256, 512, 1024, 2048, 4096 and the full bag, five draws, subset = "
           "`numpy.random.default_rng([20261030, zlib.crc32(slide_id.encode()), size, draw]).choice(n, size, replace=False)`, "
           "sorted; a bag not larger than the target size is used whole. The patch sets differ between pipelines "
           "(our UNI v1 tiling, the TRIDENT archive, the reproduced CLAM tiling), so only the rule is shared, not the "
           "exact subsets."),
        code(CELL_STEP8),
        md("## Step 9: summary"),
        code(CELL_STEP9),
    ]
    check_and_write(cells, out_path)
    print("wrote", out_path, len(cells), "cells")
    return out_path


if __name__ == "__main__":
    build_nb05(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT)
