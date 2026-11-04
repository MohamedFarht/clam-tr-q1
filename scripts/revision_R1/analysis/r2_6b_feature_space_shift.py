"""R2-6b / R3-2: feature-space analysis of specimen-, preparation- and cohort-shift on UNI v1 slide embeddings.

Groups (UNI v1 features from our own extraction pipeline, 256 px patches at 20x):
  A  PANDA benign, ISUP 0 (FFPE needle biopsy)             G:/My Drive/UNI_features/<image_id>.pt
  B  PANDA cancer, ISUP 1-5 (FFPE needle biopsy)           G:/My Drive/UNI_features/<image_id>.pt
  C  TCGA-PRAD Diagnostic Slides, cancer (FFPE resection)  G:/My Drive/CLAM_TR_Features/TCGA_PRAD/uni_20x/<slide>.pt
  D  TCGA-PRAD Tissue Slides, benign (frozen section)      G:/My Drive/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign/<slide>.pt

Stages (run in order; every stage is resumable / idempotent):
  stream       stream every selected feature file chunk-wise from the torch zip container (never the whole tensor in
               RAM), keep the exact per-slide mean embedding (float64), the patch count and a random 16-patch sample
               (per-slide seed); one small .npz per slide under r2_6b_cache/<group>/ so an interrupted run resumes.
  consolidate  merge the per-slide files into r2_6b_slide_cache.npz.
  analyze      metrics (i)-(vi) -> r2_6b_results.json, r2_6b_report.md, r2_6b_embedding_2d.npz (for Fig. 8).
  selftest     compare the chunked reader with torch.load on a few files (exactness check).

PANDA subsample (seed 0): 600 benign slides (group A, stratified by provider) + 600 cancer slides (group B,
stratified on ISUP 1-5 x provider), proportional allocation with largest remainders inside each group. TCGA: all
426 labelled DX slides and all 118 benign TS slides.

Usage:  python -I r2_6b_feature_space_shift.py stream [--workers 6]
        python -I r2_6b_feature_space_shift.py consolidate
        python -I r2_6b_feature_space_shift.py analyze
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
import pickle
import shutil
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # project root
PANDA_CSV = ROOT / 'Kaggle-PANDA-1st-place-solution' / 'Kaggle-PANDA-1st-place-solution-master' / 'input' / \
    'train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv'
PANDA_FEAT = Path('G:/My Drive/UNI_features')
TCGA_DX_FEAT = Path('G:/My Drive/CLAM_TR_Features/TCGA_PRAD/uni_20x')
TCGA_TS_FEAT = Path('G:/My Drive/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign')
TCGA_DX_LABELS = Path('G:/My Drive/TCGA_PRAD/labels.csv')
TCGA_TS_LABELS = Path('G:/My Drive/TCGA_PRAD/labels_benign.csv')
TCGA_DX_PRED = Path('G:/My Drive/CLAM_TR_Results/TCGA_PRAD/predictions_20x.csv')

CACHE_DIR = HERE / 'r2_6b_cache'
CACHE_NPZ = HERE / 'r2_6b_slide_cache.npz'
STREAM_LOG = CACHE_DIR / 'stream_log.jsonl'
PROGRESS_TXT = HERE / 'r2_6b_stream.progress.txt'
OUT_JSON = HERE / 'r2_6b_results.json'
OUT_MD = HERE / 'r2_6b_report.md'
OUT_EMB = HERE / 'r2_6b_embedding_2d.npz'

DIM = 1024
K_SAMPLE = 16
N_BENIGN = 600
N_CANCER = 600
SEED = 0
CHUNK_ROWS = 1024
MIN_FREE_GB = 4.0      # pause streaming when C: has less free space than this (Drive for desktop content cache)
RESUME_FREE_GB = 5.0
GROUP_NAMES = {
    'A': 'PANDA benign ISUP 0 (FFPE biopsy)',
    'B': 'PANDA cancer ISUP 1-5 (FFPE biopsy)',
    'C': 'TCGA-PRAD DX cancer (FFPE resection)',
    'D': 'TCGA-PRAD TS benign (frozen)',
}


# ----------------------------------------------------------------------------------------------------------------
# Selection of slides
# ----------------------------------------------------------------------------------------------------------------
def read_csv_rows(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def largest_remainder(counts, total):
    """Proportional allocation of `total` over cells with sizes `counts` (dict), largest remainders, capped."""
    n = sum(counts.values())
    raw = {k: total * v / n for k, v in counts.items()}
    alloc = {k: min(int(np.floor(r)), counts[k]) for k, r in raw.items()}
    rest = total - sum(alloc.values())
    order = sorted(counts, key=lambda k: (-(raw[k] - np.floor(raw[k])), str(k)))
    i = 0
    while rest > 0:
        k = order[i % len(order)]
        if alloc[k] < counts[k]:
            alloc[k] += 1
            rest -= 1
        i += 1
    return alloc


def panda_population():
    rows = read_csv_rows(PANDA_CSV)
    return [dict(slide=r['image_id'], provider=r['data_provider'], isup=int(r['isup_grade']),
                 kfold=int(r['kfold'])) for r in rows]


def select_slides():
    """Deterministic selection; returns list of dicts with group, slide, path, provider, isup, patient."""
    pop = panda_population()
    rng = np.random.default_rng(SEED)
    sel = []
    for grp, isups, n_target in (('A', {0}, N_BENIGN), ('B', {1, 2, 3, 4, 5}, N_CANCER)):
        cells = collections.defaultdict(list)
        for r in pop:
            if r['isup'] in isups:
                cells[(r['isup'], r['provider'])].append(r)
        n_avail = sum(len(v) for v in cells.values())
        n_take = min(n_target, n_avail)  # 'all of group A up to 600'
        alloc = largest_remainder({k: len(v) for k, v in cells.items()}, n_take)
        for key in sorted(cells):
            members = sorted(cells[key], key=lambda r: r['slide'])
            idx = rng.choice(len(members), size=alloc[key], replace=False)
            for i in sorted(idx):
                r = members[i]
                sel.append(dict(group=grp, slide=r['slide'], path=str(PANDA_FEAT / (r['slide'] + '.pt')),
                                provider=r['provider'], isup=r['isup'], patient=r['slide'], site=r['provider']))
    for grp, lab_path, feat_dir in (('C', TCGA_DX_LABELS, TCGA_DX_FEAT), ('D', TCGA_TS_LABELS, TCGA_TS_FEAT)):
        for r in read_csv_rows(lab_path):
            sid = r['slide_id']
            sel.append(dict(group=grp, slide=sid, path=str(feat_dir / (sid + '.pt')), provider='tcga',
                            isup=int(r['isup_grade']), patient=sid[:12], site=sid.split('-')[1]))
    return sel, pop


# ----------------------------------------------------------------------------------------------------------------
# Chunked reader for torch.save zip containers (no torch import, no full-tensor allocation)
# ----------------------------------------------------------------------------------------------------------------
_STORAGE_DTYPES = {'FloatStorage': '<f4', 'HalfStorage': '<f2', 'DoubleStorage': '<f8'}


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None,
                       metadata=None):
    return dict(storage=storage, offset=int(storage_offset), size=tuple(size), stride=tuple(stride))


class _MetaUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch._utils' and name == '_rebuild_tensor_v2':
            return _rebuild_tensor_v2
        if module == 'torch' and name in _STORAGE_DTYPES:
            return name
        if module == 'collections' and name == 'OrderedDict':
            return collections.OrderedDict
        raise pickle.UnpicklingError(f'refusing to load {module}.{name}')

    def persistent_load(self, pid):
        typename, storage_type, key, location, numel = pid
        if typename != 'storage':
            raise pickle.UnpicklingError(f'unexpected persistent id {typename}')
        return dict(key=str(key), dtype=_STORAGE_DTYPES[storage_type], numel=int(numel))


def stream_features(path, slide_id, k=K_SAMPLE, dim=DIM):
    """Exact per-slide mean (float64), patch count and a seeded random k-patch sample, streamed in chunks."""
    with zipfile.ZipFile(path) as zf:
        pkl = next(n for n in zf.namelist() if n.endswith('data.pkl'))
        prefix = pkl[:-len('data.pkl')]
        meta = _MetaUnpickler(io.BytesIO(zf.read(pkl))).load()
        t = meta['features']
        n, d = t['size']
        if d != dim or t['stride'] != (dim, 1) or t['offset'] != 0 or t['storage']['dtype'] != '<f4':
            raise ValueError(f'unexpected tensor layout {t}')
        seed = int(hashlib.sha256(slide_id.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        kk = min(k, n)
        idx = np.sort(rng.choice(n, size=kk, replace=False))
        sample = np.zeros((kk, dim), np.float32)
        acc = np.zeros(dim, np.float64)
        nbytes_row = 4 * dim
        with zf.open(prefix + 'data/' + t['storage']['key']) as fh:
            r0 = 0
            while r0 < n:
                nr = min(CHUNK_ROWS, n - r0)
                need = nr * nbytes_row
                parts, got = [], 0
                while got < need:
                    b = fh.read(need - got)
                    if not b:
                        raise IOError('truncated storage record')
                    parts.append(b)
                    got += len(b)
                block = np.frombuffer(b''.join(parts) if len(parts) > 1 else parts[0], dtype='<f4').reshape(nr, dim)
                acc += block.sum(axis=0, dtype=np.float64)
                sel = (idx >= r0) & (idx < r0 + nr)
                if sel.any():
                    sample[np.nonzero(sel)[0]] = block[idx[sel] - r0]
                r0 += nr
            rest = fh.read(nbytes_row * dim)  # storage may be larger than n*dim (it is not for these files)
            while rest:
                rest = fh.read(1 << 20)  # read to EOF so zipfile verifies the CRC
    if not np.isfinite(acc).all():
        raise ValueError('non-finite features')
    return dict(n=int(n), mean=acc / n, sample=sample, idx=idx.astype(np.int64))


# ----------------------------------------------------------------------------------------------------------------
# Stage: stream
# ----------------------------------------------------------------------------------------------------------------
def cache_path(rec):
    return CACHE_DIR / rec['group'] / (rec['slide'] + '.npz')


def c_free_gb():
    return shutil.disk_usage('C:/').free / 1e9


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except Exception:
        return float('nan')


def stage_stream(workers, max_seconds=None, rss_limit_mb=None):
    sel, _ = select_slides()
    for g in 'ABCD':
        (CACHE_DIR / g).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 1)
    todo = [r for r in sel if not cache_path(r).exists()]
    order = {'A': 0, 'B': 0, 'D': 1, 'C': 2}
    # PANDA (small files) first, then the 118 benign TS slides, then the 426 DX slides in a random order so that
    # an interrupted run still leaves a random DX subset.
    pri = {r['slide']: (order[r['group']], rng.random()) for r in todo}
    todo.sort(key=lambda r: pri[r['slide']])
    print(f'{len(sel)} selected slides; {len(sel) - len(todo)} cached; {len(todo)} to stream; workers={workers}')
    lock = threading.Lock()
    stats = dict(done=0, failed=0, bytes=0, t0=time.time())
    stop = threading.Event()
    failures = []

    def wait_for_disk():
        if c_free_gb() >= MIN_FREE_GB:
            return True
        t_wait = time.time()
        while time.time() - t_wait < 900:
            time.sleep(20)
            if c_free_gb() >= RESUME_FREE_GB:
                return True
        return False

    budget = dict(time_stop=False, rss_abort=False, max_rss_mb=rss_mb())

    def work(rec):
        if stop.is_set():
            return
        if max_seconds is not None and time.time() - stats['t0'] > max_seconds:
            budget['time_stop'] = True  # time budget used: leave the rest for the next invocation
            return
        with lock:
            ok = wait_for_disk()
        if not ok:
            stop.set()
            return
        last = None
        for attempt in range(4):
            try:
                t = time.time()
                size = os.path.getsize(rec['path'])
                res = stream_features(rec['path'], rec['slide'])
                out = cache_path(rec)
                tmp = out.with_name(out.name + '.tmp.npz')
                np.savez(tmp, mean=res['mean'], n=np.int64(res['n']), sample=res['sample'].astype(np.float16),
                         idx=res['idx'])
                os.replace(tmp, out)
                dt = time.time() - t
                n_patches = res['n']
                del res
                r_now = rss_mb()
                with lock:
                    budget['max_rss_mb'] = max(budget['max_rss_mb'], r_now)
                    if rss_limit_mb is not None and r_now > rss_limit_mb:
                        budget['rss_abort'] = True  # graceful stop: this slide is saved, no new slide starts
                        stop.set()
                    stats['done'] += 1
                    stats['bytes'] += size
                    with open(STREAM_LOG, 'a', encoding='utf-8') as fh:
                        fh.write(json.dumps(dict(group=rec['group'], slide=rec['slide'], n=n_patches, bytes=size,
                                                 secs=round(dt, 2), attempt=attempt,
                                                 time=time.strftime('%Y-%m-%dT%H:%M:%S'))) + '\n')
                return
            except Exception as e:  # network hiccups on the Drive stream
                last = repr(e)
                time.sleep(5 * (attempt + 1))
        with lock:
            stats['failed'] += 1
            failures.append(dict(slide=rec['slide'], group=rec['group'], error=last))

    def progress_writer():
        while not done_evt.is_set():
            write_progress()
            done_evt.wait(30)

    def write_progress(final=False):
        with lock:
            el = time.time() - stats['t0']
            n_cached = {g: len(list((CACHE_DIR / g).glob('*.npz'))) - len(list((CACHE_DIR / g).glob('*.tmp.npz')))
                        for g in 'ABCD'}
            txt = (f"{'FINAL ' if final else ''}{time.strftime('%Y-%m-%dT%H:%M:%S')} streamed {stats['done']}/{len(todo)} "
                   f"this run, failed {stats['failed']}, {stats['bytes'] / 1e9:.2f} GB in {el / 60:.1f} min "
                   f"({stats['bytes'] / 1e6 / max(el, 1):.2f} MB/s); cached per group {n_cached}; "
                   f"C: free {c_free_gb():.2f} GB; stop={stop.is_set()}\n")
        PROGRESS_TXT.write_text(txt, encoding='utf-8')

    done_evt = threading.Event()
    pw = threading.Thread(target=progress_writer, daemon=True)
    pw.start()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, r) for r in todo]
        for _ in as_completed(futs):
            pass
    done_evt.set()
    write_progress(final=True)
    if failures:
        (HERE / 'r2_6b_stream_failures.json').write_text(json.dumps(failures, indent=1), encoding='utf-8')
    remaining = sum(1 for r in sel if not cache_path(r).exists())
    print(PROGRESS_TXT.read_text(encoding='utf-8').strip())
    print(f"remaining={remaining} max_rss_mb={budget['max_rss_mb']:.1f} time_stop={budget['time_stop']} "
          f"rss_abort={budget['rss_abort']} failures={len(failures)}")
    if budget['rss_abort']:
        return 3
    return 0 if not failures and not (stop.is_set() and not budget['time_stop']) else 1


# ----------------------------------------------------------------------------------------------------------------
# Stage: consolidate
# ----------------------------------------------------------------------------------------------------------------
def stage_consolidate():
    sel, _ = select_slides()
    keep = [r for r in sel if cache_path(r).exists()]
    missing = [r['slide'] for r in sel if not cache_path(r).exists()]
    means = np.zeros((len(keep), DIM), np.float64)
    n_patches = np.zeros(len(keep), np.int64)
    pf, ps, pidx = [], [], []
    for i, r in enumerate(keep):
        with np.load(cache_path(r)) as z:
            means[i] = z['mean']
            n_patches[i] = int(z['n'])
            pf.append(z['sample'])
            ps.append(np.full(len(z['sample']), i, np.int32))
            pidx.append(z['idx'])
    np.savez(CACHE_NPZ,
             slide=np.array([r['slide'] for r in keep]), group=np.array([r['group'] for r in keep]),
             provider=np.array([r['provider'] for r in keep]), isup=np.array([r['isup'] for r in keep]),
             patient=np.array([r['patient'] for r in keep]), site=np.array([r['site'] for r in keep]),
             mean=means, n_patches=n_patches, patch_feat=np.concatenate(pf).astype(np.float16),
             patch_slide=np.concatenate(ps), patch_index=np.concatenate(pidx))
    cnt = collections.Counter(r['group'] for r in keep)
    print(f'consolidated {len(keep)} slides {dict(sorted(cnt.items()))} -> {CACHE_NPZ.name}; missing {len(missing)}')
    return missing


# ----------------------------------------------------------------------------------------------------------------
# Stage: selftest
# ----------------------------------------------------------------------------------------------------------------
def stage_selftest(paths):
    import torch
    out = []
    for p in paths:
        sid = Path(p).stem
        r = stream_features(p, sid)
        d = torch.load(p, map_location='cpu', weights_only=True)
        f = d['features'].numpy()
        m = f.astype(np.float64).mean(0)
        out.append(dict(file=Path(p).name, n=r['n'], n_torch=int(f.shape[0]),
                        max_abs_mean_diff=float(np.abs(m - r['mean']).max()),
                        sample_equal=bool(np.array_equal(f[r['idx']], r['sample']))))
        del d, f
    print(json.dumps(out, indent=1))
    (HERE / 'r2_6b_selftest.json').write_text(json.dumps(dict(
        run=time.strftime('%Y-%m-%dT%H:%M:%S'), check='chunked torch-zip reader vs torch.load(weights_only=True)',
        files=out), indent=1), encoding='utf-8')
    return out


# ----------------------------------------------------------------------------------------------------------------
# Stage: analyze
# ----------------------------------------------------------------------------------------------------------------
def load_cache():
    z = np.load(CACHE_NPZ, allow_pickle=False)
    return {k: z[k] for k in z.files}


def cluster_index(units):
    """Map unit labels to integer ids."""
    uniq, inv = np.unique(units, return_inverse=True)
    return inv, len(uniq)


def boot_group_means(X, units, B, rng, strata=None):
    """Cluster-bootstrap replicates of the mean of rows of X, resampling units (patients/slides) within strata."""
    inv, nu = cluster_index(units)
    sums = np.zeros((nu, X.shape[1]))
    np.add.at(sums, inv, X)
    cnt = np.bincount(inv, minlength=nu).astype(float)
    if strata is None:
        strata_u = np.zeros(nu, int)
    else:
        su = np.zeros(nu, object)
        su[inv] = strata
        _, strata_u = np.unique(su.astype(str), return_inverse=True)
    out = np.zeros((B, X.shape[1]))
    groups = [np.nonzero(strata_u == s)[0] for s in np.unique(strata_u)]
    for b in range(B):
        w = np.zeros(nu)
        for g in groups:
            draw = rng.choice(g, size=len(g), replace=True)
            np.add.at(w, draw, 1.0)
        out[b] = (w @ sums) / (w @ cnt)
    return out


def euclid(a, b):
    return float(np.linalg.norm(a - b))


def cosdist(a, b):
    return float(1.0 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def cluster_boot_auc(y, s, units, B, rng):
    inv, nu = cluster_index(units)
    members = [np.nonzero(inv == u)[0] for u in range(nu)]
    vals = []
    for _ in range(B):
        draw = rng.integers(0, nu, nu)
        ii = np.concatenate([members[u] for u in draw])
        if len(np.unique(y[ii])) < 2:
            continue
        vals.append(auroc(y[ii], s[ii]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], len(vals)


def cv_domain_auc(X, y, groups, n_repeats, Cs, seed0, n_inner=3):
    """Pooled out-of-fold AUROC of an L2 logistic-regression domain classifier, folds grouped by patient/slide,
    C chosen by inner grouped CV (AUROC) inside every outer training fold. Returns per-repeat AUROC and scores."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    res = []
    for rep in range(n_repeats):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed0 + rep)
        oof = np.zeros(len(y))
        chosen = []
        for tr, te in outer.split(X, y, groups):
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            inner = list(GroupKFold(n_splits=n_inner).split(Xtr, y[tr], groups[tr]))
            best = None
            for C in Cs:
                aucs = []
                for itr, ite in inner:
                    m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced')
                    m.fit(Xtr[itr], y[tr][itr])
                    if len(np.unique(y[tr][ite])) == 2:
                        aucs.append(roc_auc_score(y[tr][ite], m.decision_function(Xtr[ite])))
                a = float(np.mean(aucs))
                if best is None or a > best[0] + 1e-12:
                    best = (a, C)
            m = LogisticRegression(C=best[1], max_iter=3000, class_weight='balanced').fit(Xtr, y[tr])
            oof[te] = m.decision_function(Xte)
            chosen.append(best[1])
        res.append(dict(auc=float(roc_auc_score(y, oof)), C=chosen, oof=oof))
    return res


def spearman(x, y):
    from scipy import stats
    r = stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def partial_spearman_within_grade(x, y, grade):
    """Correlation of within-grade-centred ranks (rank-based partial association controlling for true ISUP)."""
    from scipy import stats
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    cx, cy = rx.copy(), ry.copy()
    for g in np.unique(grade):
        m = grade == g
        cx[m] -= cx[m].mean()
        cy[m] -= cy[m].mean()
    r = float(np.corrcoef(cx, cy)[0, 1])
    n = len(x)
    k = len(np.unique(grade))
    dof = n - 2 - (k - 1)
    tstat = r * np.sqrt(dof / max(1e-12, 1 - r * r))
    p = float(2 * stats.t.sf(abs(tstat), dof))
    return r, p


def weighted_pca(X, w, k):
    w = w / w.sum()
    mu = w @ X
    Xc = X - mu
    cov = (Xc * w[:, None]).T @ Xc
    cov /= (1.0 - (w ** 2).sum())
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1][:k]
    return mu, evals[order], evecs[:, order]


def mahalanobis_pca(X, mu, evals, evecs):
    z = (X - mu) @ evecs
    return np.sqrt((z ** 2 / evals).sum(1))


def stage_analyze(quick=False):
    from scipy import stats
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_samples
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    t_start = time.time()
    c = load_cache()
    grp = c['group'].astype(str)
    X = c['mean']
    units = np.where(np.isin(grp, ['C', 'D']), c['patient'].astype(str), c['slide'].astype(str))
    sel, pop = select_slides()
    n_sel = collections.Counter(r['group'] for r in sel)
    n_have = collections.Counter(grp.tolist())
    rng = np.random.default_rng(SEED)
    B = 300 if quick else 2000
    NPERM = 200 if quick else 1000
    out = dict(meta=dict(
        script='analysis/r2_6b_feature_space_shift.py', run=time.strftime('%Y-%m-%dT%H:%M:%S'),
        encoder='UNI v1 (our extraction pipeline; 256 px at 20x)',
        groups=GROUP_NAMES, n_selected=dict(sorted(n_sel.items())), n_in_cache=dict(sorted(n_have.items())),
        sampling=f'PANDA: {N_BENIGN} benign (stratified by provider) + {N_CANCER} cancer (stratified ISUP 1-5 x provider), '
                 f'seed {SEED}, proportional allocation with largest remainders, from the 9,128-slide training cohort; '
                 'TCGA: all labelled DX slides and all benign TS slides',
        per_slide='exact mean of all patch embeddings (float64 accumulation, chunked stream), patch count, '
                  f'{K_SAMPLE} random patches per slide (seed = first 32 bits of sha256(slide id))',
        bootstrap_units='TCGA: patients (cluster bootstrap); PANDA: slides (no patient ids), stratified by provider',
        n_bootstrap=B, n_permutations=NPERM, quick=quick))
    gidx = {g: np.nonzero(grp == g)[0] for g in 'ABCD'}
    strata = np.array([f"{c['provider'][i]}" for i in range(len(grp))])

    # ---------------- (i) centroid distances ----------------
    cent = {g: X[gidx[g]].mean(0) for g in 'ABCD'}
    boot = {g: boot_group_means(X[gidx[g]], units[gidx[g]], B, rng,
                                strata=strata[gidx[g]] if g in 'AB' else None) for g in 'ABCD'}
    spread = {}
    for g in 'ABCD':
        dists = np.linalg.norm(X[gidx[g]] - cent[g], axis=1)
        spread[g] = dict(mean_dist_to_own_centroid=float(dists.mean()), median=float(np.median(dists)),
                         rms=float(np.sqrt((dists ** 2).mean())), n=int(len(dists)))
    pairs = [('A', 'B'), ('A', 'C'), ('A', 'D'), ('B', 'C'), ('B', 'D'), ('C', 'D')]
    cd = {}
    for a, b in pairs:
        e = euclid(cent[a], cent[b])
        cs = cosdist(cent[a], cent[b])
        eb = np.linalg.norm(boot[a] - boot[b], axis=1)
        cb = 1 - (boot[a] * boot[b]).sum(1) / (np.linalg.norm(boot[a], axis=1) * np.linalg.norm(boot[b], axis=1))
        ia, ib = gidx[a], gidx[b]
        pool = np.concatenate([ia, ib])
        null = np.zeros(NPERM)
        for p in range(NPERM):
            perm = rng.permutation(pool)
            null[p] = euclid(X[perm[:len(ia)]].mean(0), X[perm[len(ia):]].mean(0))
        cd[f'{a}-{b}'] = dict(
            euclidean=e, euclidean_ci95=[float(np.percentile(eb, 2.5)), float(np.percentile(eb, 97.5))],
            cosine_distance=cs, cosine_ci95=[float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5))],
            perm_null_euclid_mean=float(null.mean()), perm_null_euclid_p95=float(np.percentile(null, 95)),
            perm_p=float((1 + (null >= e).sum()) / (NPERM + 1)),
            ratio_to_mean_within_spread=e / np.mean([spread[a]['rms'], spread[b]['rms']]))
    out['i_centroid_distances'] = dict(pairs=cd, within_group_spread=spread,
                                       note='Distances between group centroids of slide-mean embeddings (1024-d). '
                                            'CI: percentile bootstrap; perm_null: label-permutation distribution '
                                            '(sampling-noise floor); ratio: centroid distance / mean within-group '
                                            'RMS distance of slides to their own centroid.')
    # D closer to A (benign) or to B (cancer)?
    dDA, dDB = np.linalg.norm(boot['D'] - boot['A'], axis=1), np.linalg.norm(boot['D'] - boot['B'], axis=1)
    out['i_centroid_distances']['D_closer_to_A_than_B'] = dict(
        diff_dDA_minus_dDB=euclid(cent['D'], cent['A']) - euclid(cent['D'], cent['B']),
        ci95=[float(np.percentile(dDA - dDB, 2.5)), float(np.percentile(dDA - dDB, 97.5))])
    dCB, dCA = np.linalg.norm(boot['C'] - boot['B'], axis=1), np.linalg.norm(boot['C'] - boot['A'], axis=1)
    out['i_centroid_distances']['C_closer_to_B_than_A'] = dict(
        diff_dCB_minus_dCA=euclid(cent['C'], cent['B']) - euclid(cent['C'], cent['A']),
        ci95=[float(np.percentile(dCB - dCA, 2.5)), float(np.percentile(dCB - dCA, 97.5))])
    print(f'(i) done {time.time() - t_start:.0f}s', flush=True)

    # ---------------- (ii) domain classifiers ----------------
    Cs_slide = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    Cs_patch = [1e-4, 1e-3, 1e-2, 1e-1]
    reps_slide = 2 if quick else 5
    reps_patch = 1
    pf = c['patch_feat']
    ps = c['patch_slide']
    dom = {}
    for a, b in [('A', 'D'), ('B', 'C'), ('C', 'D'), ('A', 'B')]:
        ii = np.concatenate([gidx[a], gidx[b]])
        y = np.concatenate([np.zeros(len(gidx[a]), int), np.ones(len(gidx[b]), int)])
        g_units = units[ii]
        t0 = time.time()
        rs = cv_domain_auc(X[ii], y, g_units, reps_slide, Cs_slide, seed0=100)
        ci, nb = cluster_boot_auc(y, rs[0]['oof'], g_units, B if not quick else 200, rng)
        slide_res = dict(n=[int(len(gidx[a])), int(len(gidx[b]))], auc_per_repeat=[r['auc'] for r in rs],
                         auc_mean=float(np.mean([r['auc'] for r in rs])),
                         auc_sd=float(np.std([r['auc'] for r in rs], ddof=1)) if len(rs) > 1 else None,
                         auc_repeat0_ci95=ci, C_chosen_repeat0=rs[0]['C'], secs=round(time.time() - t0, 1))
        # patch level (16 sampled patches per slide; folds grouped by patient/slide so no slide is split)
        t0 = time.time()
        pm = np.isin(ps, ii)
        Xp = pf[pm].astype(np.float32)
        slide_of_patch = ps[pm]
        yp = (grp[slide_of_patch] == b).astype(int)
        gp = units[slide_of_patch]
        rp = cv_domain_auc(Xp, yp, gp, reps_patch, Cs_patch, seed0=200)
        cip, _ = cluster_boot_auc(yp, rp[0]['oof'], gp, 200 if quick else 1000, rng)
        patch_res = dict(n_patches=[int((yp == 0).sum()), int((yp == 1).sum())], auc=rp[0]['auc'],
                         auc_ci95=cip, C_chosen=rp[0]['C'], secs=round(time.time() - t0, 1))
        dom[f'{a}-vs-{b}'] = dict(slide_level=slide_res, patch_level=patch_res)
        del Xp
        print(f'(ii) {a}-vs-{b} slide AUC {slide_res["auc_mean"]:.4f} patch AUC {patch_res["auc"]:.4f} '
              f'({time.time() - t_start:.0f}s)', flush=True)
    out['ii_domain_classifier'] = dict(
        pairs=dom,
        contrasts={'A-vs-D': 'benign vs benign: cohort + specimen (biopsy vs resection-derived normal) + preparation (FFPE vs frozen)',
                   'B-vs-C': 'cancer vs cancer: cohort + specimen (biopsy vs resection), both FFPE',
                   'C-vs-D': 'within TCGA: preparation (FFPE vs frozen) + biology (cancer vs benign)',
                   'A-vs-B': 'within PANDA: biology only (benign vs cancer), same preparation and cohort'},
        method='StandardScaler + L2 logistic regression (class_weight balanced); 5-fold StratifiedGroupKFold '
               '(groups: TCGA patient / PANDA slide, so a patient never contributes to both training and test, '
               'including the DX and TS slides of the same TCGA patient); C chosen per outer fold by inner 3-fold '
               'GroupKFold on AUROC; pooled out-of-fold AUROC; CI: cluster bootstrap of the repeat-0 out-of-fold '
               f'scores. Slide level: slide means, Cs {Cs_slide}, {reps_slide} repeats. Patch level: {K_SAMPLE} '
               f'random patches per slide, Cs {Cs_patch}, {reps_patch} repeat.')

    # ---------------- (iii) silhouette ----------------
    sil = {}
    for metric in ('euclidean', 'cosine'):
        s = silhouette_samples(X, grp, metric=metric)
        sil[metric] = dict(overall=float(s.mean()), per_group={g: float(s[gidx[g]].mean()) for g in 'ABCD'})
    out['iii_silhouette'] = dict(values=sil, note='silhouette of slide-mean embeddings labelled by group A/B/C/D '
                                                 '(raw 1024-d); range -1..1, > 0 means slides sit closer to their '
                                                 'own group than to the nearest other group.')
    print(f'(iii) done ({time.time() - t_start:.0f}s)', flush=True)

    # ---------------- (iv) Mahalanobis distance from the PANDA training centroid vs over-grading ----------------
    panda_idx = np.concatenate([gidx['A'], gidx['B']])
    pop_cells = collections.Counter((r['isup'], r['provider']) for r in pop)
    smp_cells = collections.Counter((int(c['isup'][i]), str(c['provider'][i])) for i in panda_idx)
    w = np.array([pop_cells[(int(c['isup'][i]), str(c['provider'][i]))] / smp_cells[(int(c['isup'][i]), str(c['provider'][i]))]
                  for i in panda_idx], float)
    KPC = 50
    mu, ev, evec = weighted_pca(X[panda_idx], w, KPC)
    dist_all = mahalanobis_pca(X, mu, ev, evec)
    # honest PANDA reference: out-of-fold distances (reference fitted on the other 4/5 of the PANDA sample)
    fold = np.random.default_rng(SEED + 7).integers(0, 5, len(panda_idx))
    d_panda_oof = np.zeros(len(panda_idx))
    for f in range(5):
        trm, tem = fold != f, fold == f
        mu_f, ev_f, evec_f = weighted_pca(X[panda_idx[trm]], w[trm], KPC)
        d_panda_oof[tem] = mahalanobis_pca(X[panda_idx[tem]], mu_f, ev_f, evec_f)
    p99 = float(np.percentile(d_panda_oof, 99))
    p95 = float(np.percentile(d_panda_oof, 95))

    # complementary out-of-subspace distance (squared prediction error, SPE): the part of the deviation from the
    # PANDA centroid that the PANDA PCA-50 basis does not represent (the in-subspace Mahalanobis ignores it)
    def spe(Xq, mu_, evec_):
        dq = Xq - mu_
        return np.sqrt(((dq - (dq @ evec_) @ evec_.T) ** 2).sum(1))
    spe_all = spe(X, mu, evec)
    spe_panda_oof = np.zeros(len(panda_idx))
    for f in range(5):
        trm, tem = fold != f, fold == f
        mu_f, ev_f, evec_f = weighted_pca(X[panda_idx[trm]], w[trm], KPC)
        spe_panda_oof[tem] = spe(X[panda_idx[tem]], mu_f, evec_f)
    spe_p99 = float(np.percentile(spe_panda_oof, 99))
    # cancer-only PANDA reference (sensitivity)
    bidx = gidx['B']
    wb = np.array([pop_cells[(int(c['isup'][i]), str(c['provider'][i]))] / smp_cells[(int(c['isup'][i]), str(c['provider'][i]))]
                   for i in bidx], float)
    mu_b, ev_b, evec_b = weighted_pca(X[bidx], wb, KPC)
    dist_b = mahalanobis_pca(X, mu_b, ev_b, evec_b)
    # predictions of the headline model on TCGA DX
    pred = {r['slide_id']: r for r in read_csv_rows(TCGA_DX_PRED)}
    lab = {r['slide_id']: int(r['isup_grade']) for r in read_csv_rows(TCGA_DX_LABELS)}
    ci_idx = gidx['C']
    sids = c['slide'][ci_idx].astype(str)
    P = np.array([[float(pred[s][f'prob_isup_{k}']) for k in range(6)] for s in sids])
    true = np.array([int(pred[s]['true_isup']) for s in sids])
    assert all(true[i] == lab[s] == int(c['isup'][ci_idx][i]) for i, s in enumerate(sids)), 'label mismatch'
    E = P @ np.arange(6)
    R2 = np.clip(np.round(E).astype(int), 0, 5)
    err = R2 - true
    errE = E - true
    dC = dist_all[ci_idx]
    dCb = dist_b[ci_idx]
    npatch = c['n_patches'][ci_idx].astype(float)
    pat_c = c['patient'][ci_idx].astype(str)

    def boot_spear(xv, yv):
        inv, nu = cluster_index(pat_c)
        members = [np.nonzero(inv == u)[0] for u in range(nu)]
        vals = []
        for _ in range(B):
            draw = rng.integers(0, nu, nu)
            ii = np.concatenate([members[u] for u in draw])
            vals.append(stats.spearmanr(xv[ii], yv[ii]).statistic)
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    rho, p = spearman(dC, err)
    rhoE, pE = spearman(dC, errE)
    prho, pp = partial_spearman_within_grade(dC, err, true)
    prhoE, ppE = partial_spearman_within_grade(dC, errE, true)
    rho_b, p_b = spearman(dCb, err)
    prho_b, pp_b = partial_spearman_within_grade(dCb, err, true)
    per_grade = {}
    for g in sorted(np.unique(true)):
        m = true == g
        r_, p_ = spearman(dC[m], err[m]) if m.sum() > 3 and len(np.unique(err[m])) > 1 else (None, None)
        per_grade[int(g)] = dict(n=int(m.sum()), spearman=r_, p=p_, mean_signed_error=float(err[m].mean()),
                                 median_distance=float(np.median(dC[m])))
    over = (err > 0).astype(int)
    auc_over = auroc(over, dC) if 0 < over.sum() < len(over) else None
    rho_np, p_np = spearman(npatch, err)
    rho_dn, p_dn = spearman(dC, npatch)
    sC = spe_all[ci_idx]
    rho_s, p_s = spearman(sC, err)
    prho_s, pp_s = partial_spearman_within_grade(sC, err, true)
    auc_over_s = auroc(over, sC) if 0 < over.sum() < len(over) else None
    out['iv_distance_vs_error'] = dict(
        reference='PANDA sample (A+B) reweighted to the ISUP x provider composition of the 9,128-slide training '
                  f'cohort; weighted PCA-{KPC}; Mahalanobis distance in the whitened PCA space',
        panda_heldout_distance=dict(median=float(np.median(d_panda_oof)), p95=p95, p99=p99,
                                    note='out-of-fold distances of the PANDA sample slides (reference fitted on '
                                         'the other four fifths) = what an in-distribution slide looks like'),
        tcga_dx_distance=dict(median=float(np.median(dC)), iqr=[float(np.percentile(dC, 25)), float(np.percentile(dC, 75))],
                              frac_above_panda_p95=float((dC > p95).mean()), frac_above_panda_p99=float((dC > p99).mean())),
        tcga_ts_distance=dict(median=float(np.median(dist_all[gidx['D']])),
                              frac_above_panda_p99=float((dist_all[gidx['D']] > p99).mean())),
        error_definition='signed error = R2 - true ISUP, R2 = clip(round(E[ISUP]), 0, 5) from the prob_isup_* columns '
                         'of predictions_20x.csv (headline RetNet / UNI v1 five-fold ensemble); errE = E[ISUP] - true',
        n=int(len(dC)), mean_signed_error=float(err.mean()), frac_overgraded=float(over.mean()),
        spearman_dist_vs_signed_error=dict(rho=rho, p=p, ci95=boot_spear(dC, err)),
        spearman_dist_vs_expected_error=dict(rho=rhoE, p=pE, ci95=boot_spear(dC, errE)),
        partial_within_grade_dist_vs_signed_error=dict(rho=prho, p=pp),
        partial_within_grade_dist_vs_expected_error=dict(rho=prhoE, p=ppE),
        per_true_grade=per_grade,
        auc_distance_predicts_overgrading=auc_over,
        cancer_only_reference=dict(spearman_rho=rho_b, p=p_b, partial_within_grade_rho=prho_b, partial_p=pp_b),
        out_of_subspace_residual=dict(
            definition='norm of the deviation from the PANDA centroid outside the PANDA PCA-50 subspace (SPE)',
            panda_heldout_median=float(np.median(spe_panda_oof)), panda_heldout_p99=spe_p99,
            tcga_dx_median=float(np.median(sC)), tcga_dx_frac_above_panda_p99=float((sC > spe_p99).mean()),
            tcga_ts_median=float(np.median(spe_all[gidx['D']])),
            tcga_ts_frac_above_panda_p99=float((spe_all[gidx['D']] > spe_p99).mean()),
            spearman_vs_signed_error=dict(rho=rho_s, p=p_s, ci95=boot_spear(sC, err)),
            partial_within_grade=dict(rho=prho_s, p=pp_s), auc_predicts_overgrading=auc_over_s),
        bag_size_controls=dict(spearman_npatches_vs_signed_error=dict(rho=rho_np, p=p_np),
                               spearman_dist_vs_npatches=dict(rho=rho_dn, p=p_dn)))
    print(f'(iv) done ({time.time() - t_start:.0f}s)', flush=True)

    # ---------------- (vi) transfer of the PANDA benign-vs-cancer direction ----------------
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    ya = (grp[panda_idx] == 'B').astype(int)
    sc = StandardScaler().fit(X[panda_idx])
    Xa = sc.transform(X[panda_idx])
    best = None
    for C in Cs_slide:
        aucs = []
        for tr, te in GroupKFold(5).split(Xa, ya, units[panda_idx]):
            m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Xa[tr], ya[tr])
            aucs.append(roc_auc_score(ya[te], m.decision_function(Xa[te])))
        if best is None or np.mean(aucs) > best[0] + 1e-12:
            best = (float(np.mean(aucs)), C)
    probe = LogisticRegression(C=best[1], max_iter=3000, class_weight='balanced').fit(Xa, ya)
    pc = probe.predict_proba(sc.transform(X[gidx['C']]))[:, 1]
    pd_ = probe.predict_proba(sc.transform(X[gidx['D']]))[:, 1]
    ycd = np.concatenate([np.ones(len(pc), int), np.zeros(len(pd_), int)])
    out['vi_panda_benign_cancer_probe'] = dict(
        probe='logistic regression trained on PANDA slide means, benign (A) vs cancer (B); C by 5-fold CV',
        C=best[1], panda_cv_auc=best[0],
        tcga_dx_cancer=dict(mean_p_cancer=float(pc.mean()), frac_called_cancer=float((pc > 0.5).mean())),
        tcga_ts_benign=dict(mean_p_cancer=float(pd_.mean()), frac_called_cancer=float((pd_ > 0.5).mean())),
        auc_probe_tcga_dx_vs_ts=auroc(ycd, np.concatenate([pc, pd_])))
    print(f'(vi) done ({time.time() - t_start:.0f}s)', flush=True)

    # ---------------- (vii) yardstick: the provider shift the PANDA models were trained across ----------------
    prov = c['provider'].astype(str)
    sub = {f'{g}_{pv}': X[gidx[g][prov[gidx[g]] == pv]].mean(0) for g in 'AB' for pv in ('karolinska', 'radboud')}
    yprov = (prov[panda_idx] == 'radboud').astype(int)
    rsp = cv_domain_auc(X[panda_idx], yprov, units[panda_idx], 2 if quick else 3, Cs_slide, seed0=300)
    yard = dict(
        n_benign=[int((prov[gidx['A']] == pv).sum()) for pv in ('karolinska', 'radboud')],
        n_cancer=[int((prov[gidx['B']] == pv).sum()) for pv in ('karolinska', 'radboud')],
        provider_auc_slide_level=float(np.mean([r['auc'] for r in rsp])),
        provider_distance_within_benign=euclid(sub['A_karolinska'], sub['A_radboud']),
        provider_distance_within_cancer=euclid(sub['B_karolinska'], sub['B_radboud']),
        tcga_dx_to_panda_cancer=dict(karolinska=euclid(cent['C'], sub['B_karolinska']),
                                     radboud=euclid(cent['C'], sub['B_radboud'])),
        tcga_ts_to_panda_benign=dict(karolinska=euclid(cent['D'], sub['A_karolinska']),
                                     radboud=euclid(cent['D'], sub['A_radboud'])),
        tcga_dx_to_cancer_provider_midpoint=euclid(cent['C'], (sub['B_karolinska'] + sub['B_radboud']) / 2),
        tcga_ts_to_benign_provider_midpoint=euclid(cent['D'], (sub['A_karolinska'] + sub['A_radboud']) / 2),
        note='Karolinska vs Radboud within PANDA = the inter-site shift already present in the training data; '
             'compare with the distance of each TCGA centroid to the nearer provider-specific PANDA centroid of the '
             'same diagnostic class.')
    out['vii_panda_provider_yardstick'] = yard
    print(f'(vii) done ({time.time() - t_start:.0f}s)', flush=True)

    # ---------------- (v) 2-D embeddings for Fig. 8 ----------------
    pca2 = PCA(n_components=2, random_state=SEED).fit(X)
    xy_pca = pca2.transform(X)
    pca50 = PCA(n_components=50, random_state=SEED).fit_transform(X)
    tsne = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto', random_state=SEED,
                max_iter=1000).fit_transform(pca50)
    np.savez(OUT_EMB, group=grp, slide=c['slide'], provider=c['provider'], xy_pca=xy_pca, xy_tsne=tsne,
             pca_explained=pca2.explained_variance_ratio_)
    a1 = auroc(yprov, xy_pca[panda_idx, 0])
    out['vii_panda_provider_yardstick']['pc1_provider_separation_auc'] = max(a1, 1 - a1)
    a2 = auroc((grp[panda_idx] == 'B').astype(int), xy_pca[panda_idx, 0])
    out['vii_panda_provider_yardstick']['pc1_benign_cancer_separation_auc'] = max(a2, 1 - a2)
    out['v_embedding'] = dict(file=OUT_EMB.name, pca_explained_variance_ratio=pca2.explained_variance_ratio_.tolist(),
                              tsne=dict(perplexity=30, init='pca', input='PCA-50 of the slide means', seed=SEED,
                                        max_iter=1000, kl_divergence=None),
                              pca_fit='all slides of the four groups, unweighted')
    out['meta']['runtime_s'] = round(time.time() - t_start, 1)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding='utf-8')
    write_report(out)
    print(f'saved {OUT_JSON.name}, {OUT_MD.name}, {OUT_EMB.name} in {time.time() - t_start:.0f}s')


def f3(x):
    return 'n/a' if x is None else f'{x:.3f}'


def reading(o):
    """Interpretation sentences; every number is formatted from the results dict (nothing typed by hand)."""
    cd = o['i_centroid_distances']['pairs']
    dom = o['ii_domain_classifier']['pairs']
    iv = o['iv_distance_vs_error']
    vi = o['vi_panda_benign_cancer_probe']
    sl = lambda k: dom[k]['slide_level']['auc_mean']
    pt = lambda k: dom[k]['patch_level']['auc']
    eu = lambda k: cd[k]['euclidean']
    out = []
    out.append(
        f"1. **TCGA material is a different domain from PANDA material, for benign and for cancer slides alike.** A linear "
        f"classifier on slide means separates PANDA benign biopsies from TCGA frozen benign Tissue Slides with AUROC "
        f"{sl('A-vs-D'):.3f} and PANDA cancer biopsies from TCGA FFPE cancer resections with AUROC {sl('B-vs-C'):.3f}; "
        f"single 256-pixel patches suffice (patch-level AUROC {pt('A-vs-D'):.3f} and {pt('B-vs-C'):.3f}). The "
        f"external cohort therefore lies outside the training distribution before any biological question is asked.")
    ratio = eu('A-D') / eu('B-C')
    side = 'larger' if ratio > 1 else 'smaller'
    apart = (cd['A-D']['euclidean_ci95'][0] > cd['B-C']['euclidean_ci95'][1] or
             cd['B-C']['euclidean_ci95'][0] > cd['A-D']['euclidean_ci95'][1])
    head2 = ('The benign side carries the larger shift.' if ratio > 1 and apart else
             'The benign-side and cancer-side shifts are of similar size.' if not apart else
             'The cancer side carries the larger shift.')
    out.append(
        f"2. **{head2}** The centroid distance between PANDA benign and TCGA frozen "
        f"benign slides is {eu('A-D'):.3f} (95% CI {cd['A-D']['euclidean_ci95'][0]:.3f}-{cd['A-D']['euclidean_ci95'][1]:.3f}), "
        f"{ratio:.2f} times the distance between PANDA and TCGA cancer slides ({eu('B-C'):.3f}, "
        f"{cd['B-C']['euclidean_ci95'][0]:.3f}-{cd['B-C']['euclidean_ci95'][1]:.3f}); the two intervals "
        f"{'do not overlap' if (cd['A-D']['euclidean_ci95'][0] > cd['B-C']['euclidean_ci95'][1] or cd['B-C']['euclidean_ci95'][0] > cd['A-D']['euclidean_ci95'][1]) else 'overlap'}. "
        + (f"The benign-side shift is {side} than the cancer-side shift, which is what an additional preparation change "
           f"(FFPE to frozen section) on top of the shared cohort and specimen change would produce. "
           if ratio > 1 and apart else
           f"The benign-side shift is not clearly larger than the cancer-side shift, so the feature space gives no "
           f"evidence of an extra preparation-specific displacement on top of the shared cohort shift. ")
        + f"Both distances lie {'far ' if min(eu('A-D') / cd['A-D']['perm_null_euclid_p95'], eu('B-C') / cd['B-C']['perm_null_euclid_p95']) > 3 else ''}"
          f"above their label-permutation noise floors (95th percentiles {cd['A-D']['perm_null_euclid_p95']:.3f} and "
          f"{cd['B-C']['perm_null_euclid_p95']:.3f}).")
    y = o['vii_panda_provider_yardstick']
    nd = min(y['tcga_dx_to_panda_cancer'].values())
    nt = min(y['tcga_ts_to_panda_benign'].values())
    pc_, pb_ = y['provider_distance_within_cancer'], y['provider_distance_within_benign']
    mc, mb = y['tcga_dx_to_cancer_provider_midpoint'], y['tcga_ts_to_benign_provider_midpoint']
    off_axis = mc > pc_ / 2 and mb > pb_ / 2
    cmp_ = lambda a, b: 'smaller than' if a < b else 'larger than'
    head3 = ('TCGA is a third site, not a blend of the two training sites.' if off_axis else
             'TCGA lies partly between the two training sites.')
    out.append(
        f"**{head3}** The PANDA training data already span two sites whose slides are themselves separable (Karolinska vs "
        f"Radboud, AUROC {y['provider_auc_slide_level']:.3f}; centroid distance {pc_:.3f} within cancer and {pb_:.3f} within benign"
        + (f"; this provider split is the main axis of Fig. 8a, PC1 separating the providers with AUROC "
           f"{y['pc1_provider_separation_auc']:.3f}" if y.get('pc1_provider_separation_auc', 0) > 0.9 else '')
        + f"). The TCGA cancer centroid is {nd:.3f} from the nearer PANDA cancer centroid ({cmp_(nd, pc_)} the inter-site "
          f"distance) and the TCGA frozen benign centroid {nt:.3f} from the nearer PANDA benign centroid ({cmp_(nt, pb_)} the "
          f"inter-site distance). Measured from the midpoint between the two PANDA sites, the TCGA centroids lie {mc:.3f} "
          f"(cancer) and {mb:.3f} (benign) away, against half-distances of {pc_ / 2:.3f} and {pb_ / 2:.3f}"
        + ('; they sit off the axis joining the two training sites. The size of the cancer-side shift is therefore '
           'comparable to a site difference the models were trained across, but its direction is new; for the frozen '
           'benign slides the shift is also larger than the site difference present in the training data.'
           if off_axis and nd < pc_ and nt > pb_ else
           '; they sit off the axis joining the two training sites, so the external material differs from the training '
           'sites in direction, not only in size.' if off_axis else '.'))
    x = o['i_centroid_distances']['D_closer_to_A_than_B']
    closer = 'PANDA cancer' if x['diff_dDA_minus_dDB'] > 0 else 'PANDA benign'
    sig = (x['ci95'][0] > 0) or (x['ci95'][1] < 0)
    out.append(
        f"3. **Where the frozen benign slides land relative to the PANDA classes.** The TCGA frozen benign centroid is "
        f"closer to the {closer} centroid (d(D,A) - d(D,B) = {x['diff_dDA_minus_dDB']:.3f}, 95% CI "
        f"{x['ci95'][0]:.3f} to {x['ci95'][1]:.3f}{'' if sig else '; not resolved'}). A benign-versus-cancer linear probe "
        f"trained on PANDA slide means (cross-validated AUROC {vi['panda_cv_auc']:.3f}) calls "
        f"{100 * vi['tcga_ts_benign']['frac_called_cancer']:.1f}% of the TCGA frozen benign slides 'cancer' (and "
        f"{100 * vi['tcga_dx_cancer']['frac_called_cancer']:.1f}% of the TCGA cancer slides), and its score separates TCGA "
        f"cancer from TCGA benign with AUROC {vi['auc_probe_tcga_dx_vs_ts']:.3f}. The benign-versus-cancer direction "
        f"learned on PANDA {'does not transfer cleanly' if vi['tcga_ts_benign']['frac_called_cancer'] > 0.25 else 'largely transfers'} "
        f"to frozen benign material. Benign-side errors of the PANDA-trained aggregators are therefore consistent with where "
        f"these slides sit in feature space and cannot, on their own, be read as a failure of biological discrimination.")
    weaker = eu('A-B') < min(eu('A-D'), eu('B-C'))
    head4 = ('Biology is a weaker signal than the cross-cohort signal in this embedding.' if weaker else
             'Biology is a signal of the same order as the cross-cohort shift in this embedding.')
    out.append(
        f"4. **{head4}** Within PANDA (same "
        f"preparation, same cohort) benign and cancer slides separate with AUROC {sl('A-vs-B'):.3f} at slide level and "
        f"{pt('A-vs-B'):.3f} for single patches, and their centroid distance is {eu('A-B'):.3f}, against {eu('A-D'):.3f} "
        f"(benign across cohorts) and {eu('B-C'):.3f} (cancer across cohorts). Within TCGA, FFPE cancer and frozen benign "
        f"slides separate with AUROC {sl('C-vs-D'):.3f} (distance {eu('C-D'):.3f}); this contrast mixes preparation and "
        f"biology and cannot be split further without frozen tumour slides of the same patients (the planned "
        f"preparation-shift control, R2-6d).")
    a = iv['spearman_dist_vs_signed_error']
    pw = iv['partial_within_grade_dist_vs_signed_error']
    resolved = a['ci95'][0] > 0 or a['ci95'][1] < 0
    out.append(
        f"5. **Distance from the training distribution and over-grading.** {100 * iv['tcga_dx_distance']['frac_above_panda_p99']:.1f}% "
        f"of the TCGA cancer slides lie beyond the 99th percentile of held-out PANDA slides in the whitened PCA-50 space "
        f"(median distance {iv['tcga_dx_distance']['median']:.2f} vs {iv['panda_heldout_distance']['median']:.2f}); measured "
        f"outside that subspace (residual not represented by the PANDA principal components), "
        f"{100 * iv['out_of_subspace_residual']['tcga_dx_frac_above_panda_p99']:.1f}% of them exceed the PANDA 99th percentile "
        f"(residual rho with the signed error {iv['out_of_subspace_residual']['spearman_vs_signed_error']['rho']:.3f}, "
        f"95% CI {iv['out_of_subspace_residual']['spearman_vs_signed_error']['ci95'][0]:.3f} to "
        f"{iv['out_of_subspace_residual']['spearman_vs_signed_error']['ci95'][1]:.3f}). Across the "
        f"{iv['n']} TCGA cancer slides the per-slide distance correlates with the signed grading error at Spearman rho = "
        f"{a['rho']:.3f} (95% CI {a['ci95'][0]:.3f} to {a['ci95'][1]:.3f}{'' if resolved else ', includes zero'}); within true "
        f"grade the association is rho = {pw['rho']:.3f} (p = {pw['p']:.2g}). AUROC of the distance for flagging over-graded "
        f"slides: {f3(iv['auc_distance_predicts_overgrading'])}. "
        + ("Because nearly every TCGA slide is out of distribution and the association is weak, the per-slide distance "
           "has little leverage to rank which slides will be over-graded; the shift is cohort-wide rather than "
           "concentrated in a subset of atypical slides."
           if iv['tcga_dx_distance']['frac_above_panda_p99'] > 0.8 and abs(a['rho']) < 0.2 else
           "Slides further from the training distribution tend to receive higher grades relative to their label."
           if resolved and a['rho'] > 0 else
           "Slides further from the training distribution tend to receive lower grades relative to their label."
           if resolved and a['rho'] < 0 else
           "The per-slide distance does not resolve which slides are over-graded."))
    out.append(
        "6. **What this does and does not show.** The analysis shows that specimen/preparation/cohort shift is present, "
        "large, and larger on the benign side; it does not measure how much of the benign-side error is caused by the "
        "frozen-section preparation itself, because no TCGA-PRAD benign FFPE material exists and tumour frozen sections "
        "were not analysed here. PCA and t-SNE panels (Fig. 8) are descriptive; the AUROCs and distances above are the "
        "quantitative evidence.")
    import re
    return [f"{i}. " + re.sub(r'^\d+\.\s*', '', s) for i, s in enumerate(out, 1)]


def write_report(o):
    m = o['meta']
    cd = o['i_centroid_distances']
    dom = o['ii_domain_classifier']['pairs']
    sil = o['iii_silhouette']['values']
    iv = o['iv_distance_vs_error']
    vi = o['vi_panda_benign_cancer_probe']
    L = []
    L.append('# R2-6b / R3-2 -- Feature-space separation of specimen, preparation and cohort shift (UNI v1)\n')
    L.append(f"Generated by `{m['script']}` on {m['run']}; results in `r2_6b_results.json`; per-slide cache "
             f"`r2_6b_slide_cache.npz`. Slides analysed per group: {m['n_in_cache']} (selected: {m['n_selected']}).\n")
    L.append(f"Sampling: {m['sampling']}. Per slide: {m['per_slide']}. Bootstrap: {m['bootstrap_units']}, "
             f"{m['n_bootstrap']} resamples; permutation null: {m['n_permutations']} label permutations.\n")
    L.append('| Group | Material | n slides |\n|---|---|---|')
    for g in 'ABCD':
        L.append(f"| {g} | {m['groups'][g]} | {m['n_in_cache'].get(g, 0)} |")
    L.append('\n## (i) Distances between group centroids of slide-mean embeddings\n')
    L.append('| Pair | Euclidean [95% CI] | Permutation noise floor (mean / 95th pct) | Distance / within-group RMS spread | Cosine distance [95% CI] |')
    L.append('|---|---|---|---|---|')
    for k, v in cd['pairs'].items():
        L.append(f"| {k} | {v['euclidean']:.3f} [{v['euclidean_ci95'][0]:.3f}, {v['euclidean_ci95'][1]:.3f}] | "
                 f"{v['perm_null_euclid_mean']:.3f} / {v['perm_null_euclid_p95']:.3f} | {v['ratio_to_mean_within_spread']:.3f} | "
                 f"{v['cosine_distance']:.4f} [{v['cosine_ci95'][0]:.4f}, {v['cosine_ci95'][1]:.4f}] |")
    sp = cd['within_group_spread']
    L.append('\nWithin-group RMS distance of slides to their own centroid: ' +
             ', '.join(f"{g} {sp[g]['rms']:.3f}" for g in 'ABCD') + '.')
    x = cd['D_closer_to_A_than_B']
    L.append(f"\nTCGA frozen benign (D): d(D,A) - d(D,B) = {x['diff_dDA_minus_dDB']:.3f} [95% CI {x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}] "
             "(negative = closer to PANDA benign than to PANDA cancer).")
    x = cd['C_closer_to_B_than_A']
    L.append(f"TCGA FFPE cancer (C): d(C,B) - d(C,A) = {x['diff_dCB_minus_dCA']:.3f} [95% CI {x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}] "
             "(negative = closer to PANDA cancer than to PANDA benign).\n")
    L.append('## (ii) Domain-classifier AUROC (5-fold grouped cross-validation, logistic regression)\n')
    L.append('| Pair | What differs | Slide level AUROC (mean of repeats; repeat-0 95% CI) | Patch level AUROC [95% CI] | n (slides) |')
    L.append('|---|---|---|---|---|')
    for k, v in dom.items():
        s, p = v['slide_level'], v['patch_level']
        L.append(f"| {k} | {o['ii_domain_classifier']['contrasts'][k]} | {s['auc_mean']:.4f} "
                 f"[{s['auc_repeat0_ci95'][0]:.4f}, {s['auc_repeat0_ci95'][1]:.4f}] | {p['auc']:.4f} "
                 f"[{p['auc_ci95'][0]:.4f}, {p['auc_ci95'][1]:.4f}] | {s['n'][0]} / {s['n'][1]} |")
    L.append(f"\nMethod: {o['ii_domain_classifier']['method']}\n")
    L.append('## (iii) Silhouette by group\n')
    L.append('| Metric | Overall | A | B | C | D |\n|---|---|---|---|---|---|')
    for mt, v in sil.items():
        L.append(f"| {mt} | {v['overall']:.3f} | " + ' | '.join(f"{v['per_group'][g]:.3f}" for g in 'ABCD') + ' |')
    L.append('\n## (iv) Distance from the PANDA training distribution and over-grading (TCGA DX, n = %d)\n' % iv['n'])
    L.append(f"Reference: {iv['reference']}. In-distribution reference (PANDA held-out): median {iv['panda_heldout_distance']['median']:.2f}, "
             f"95th pct {iv['panda_heldout_distance']['p95']:.2f}, 99th pct {iv['panda_heldout_distance']['p99']:.2f}. "
             f"TCGA DX: median {iv['tcga_dx_distance']['median']:.2f} (IQR {iv['tcga_dx_distance']['iqr'][0]:.2f}-{iv['tcga_dx_distance']['iqr'][1]:.2f}); "
             f"{100 * iv['tcga_dx_distance']['frac_above_panda_p99']:.1f} % above the PANDA 99th percentile "
             f"({100 * iv['tcga_dx_distance']['frac_above_panda_p95']:.1f} % above the 95th). TCGA TS benign: median "
             f"{iv['tcga_ts_distance']['median']:.2f}, {100 * iv['tcga_ts_distance']['frac_above_panda_p99']:.1f} % above the PANDA 99th percentile.\n")
    L.append(f"Error: {iv['error_definition']}. Mean signed error {iv['mean_signed_error']:.3f}; over-graded "
             f"{100 * iv['frac_overgraded']:.1f} %.\n")
    a = iv['spearman_dist_vs_signed_error']
    b = iv['spearman_dist_vs_expected_error']
    L.append('| Association | rho | p | 95% CI (patient bootstrap) |\n|---|---|---|---|')
    L.append(f"| distance vs signed error (R2 - true) | {a['rho']:.3f} | {a['p']:.2g} | [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] |")
    L.append(f"| distance vs E[ISUP] - true | {b['rho']:.3f} | {b['p']:.2g} | [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}] |")
    x = iv['partial_within_grade_dist_vs_signed_error']
    L.append(f"| same, within true grade (partial, ranks centred per grade) | {x['rho']:.3f} | {x['p']:.2g} | -- |")
    x = iv['partial_within_grade_dist_vs_expected_error']
    L.append(f"| E[ISUP] - true, within true grade | {x['rho']:.3f} | {x['p']:.2g} | -- |")
    x = iv['cancer_only_reference']
    L.append(f"| cancer-only PANDA reference: distance vs signed error / within grade | {x['spearman_rho']:.3f} / {x['partial_within_grade_rho']:.3f} | {x['p']:.2g} / {x['partial_p']:.2g} | -- |")
    x = iv['bag_size_controls']
    L.append(f"| patch count vs signed error | {x['spearman_npatches_vs_signed_error']['rho']:.3f} | {x['spearman_npatches_vs_signed_error']['p']:.2g} | -- |")
    L.append(f"| distance vs patch count | {x['spearman_dist_vs_npatches']['rho']:.3f} | {x['spearman_dist_vs_npatches']['p']:.2g} | -- |")
    L.append(f"\nAUROC of the distance for predicting over-grading (R2 > true): {f3(iv['auc_distance_predicts_overgrading'])}.\n")
    s = iv['out_of_subspace_residual']
    L.append(f"Out-of-subspace residual ({s['definition']}): PANDA held-out median {s['panda_heldout_median']:.2f} "
             f"(99th pct {s['panda_heldout_p99']:.2f}); TCGA DX median {s['tcga_dx_median']:.2f}, "
             f"{100 * s['tcga_dx_frac_above_panda_p99']:.1f} % above the PANDA 99th percentile; TCGA TS median "
             f"{s['tcga_ts_median']:.2f}, {100 * s['tcga_ts_frac_above_panda_p99']:.1f} % above. Residual vs signed error: "
             f"rho {s['spearman_vs_signed_error']['rho']:.3f} [{s['spearman_vs_signed_error']['ci95'][0]:.3f}, "
             f"{s['spearman_vs_signed_error']['ci95'][1]:.3f}], within grade {s['partial_within_grade']['rho']:.3f} "
             f"(p {s['partial_within_grade']['p']:.2g}); AUROC for over-grading {f3(s['auc_predicts_overgrading'])}.\n")
    L.append('Per true grade: ' + '; '.join(
        f"ISUP {g}: n {v['n']}, rho {f3(v['spearman'])}, mean signed error {v['mean_signed_error']:.2f}, median distance {v['median_distance']:.2f}"
        for g, v in iv['per_true_grade'].items()) + '.\n')
    L.append('## (vi) Does the PANDA benign-vs-cancer direction transfer to TCGA?\n')
    L.append(f"Probe: {vi['probe']} (C = {vi['C']}, PANDA CV AUROC {vi['panda_cv_auc']:.4f}). Applied to TCGA: DX cancer "
             f"called cancer {100 * vi['tcga_dx_cancer']['frac_called_cancer']:.1f} % (mean P {vi['tcga_dx_cancer']['mean_p_cancer']:.3f}); "
             f"TS frozen benign called cancer {100 * vi['tcga_ts_benign']['frac_called_cancer']:.1f} % (mean P {vi['tcga_ts_benign']['mean_p_cancer']:.3f}); "
             f"probe AUROC DX vs TS {vi['auc_probe_tcga_dx_vs_ts']:.4f}.\n")
    y = o['vii_panda_provider_yardstick']
    L.append('## (vii) Yardstick: the inter-provider shift inside the PANDA training data\n')
    L.append(f"Karolinska vs Radboud slides (benign {y['n_benign']}, cancer {y['n_cancer']}) separate with slide-level AUROC "
             f"{y['provider_auc_slide_level']:.4f}; provider centroid distance {y['provider_distance_within_benign']:.3f} "
             f"within benign and {y['provider_distance_within_cancer']:.3f} within cancer. TCGA DX cancer centroid to the "
             f"PANDA cancer centroids: Karolinska {y['tcga_dx_to_panda_cancer']['karolinska']:.3f}, Radboud "
             f"{y['tcga_dx_to_panda_cancer']['radboud']:.3f}. TCGA TS benign centroid to the PANDA benign centroids: Karolinska "
             f"{y['tcga_ts_to_panda_benign']['karolinska']:.3f}, Radboud {y['tcga_ts_to_panda_benign']['radboud']:.3f}. "
             f"In the 2-D PCA of Fig. 8, PC1 separates the two PANDA providers with AUROC {y.get('pc1_provider_separation_auc', float('nan')):.3f} "
             f"(benign vs cancer: {y.get('pc1_benign_cancer_separation_auc', float('nan')):.3f}).\n")
    L.append('## (v) Figure\n')
    L.append(f"`manuscript/figures_new/make_fig8_feature_space.py` -> `fig8_feature_space_shift.pdf` (PCA of the slide means, "
             f"explained variance {100 * o['v_embedding']['pca_explained_variance_ratio'][0]:.1f} % / "
             f"{100 * o['v_embedding']['pca_explained_variance_ratio'][1]:.1f} %; t-SNE on PCA-50).\n")
    L.append('## Plain-language reading (Reviewer #2 comment 6; Reviewer #3 point 2)\n')
    L.extend(reading(o))
    L.append(f"Runtime of the analysis stage: {m.get('runtime_s', 'n/a')} s.")
    OUT_MD.write_text('\n'.join(L) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['stream', 'consolidate', 'analyze', 'report', 'selftest', 'select'])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--max-seconds', type=float, default=None, help='stop starting new slides after this many seconds')
    ap.add_argument('--rss-limit-mb', type=float, default=None, help='graceful stop when process RSS exceeds this')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('paths', nargs='*')
    a = ap.parse_args()
    if a.stage == 'select':
        sel, pop = select_slides()
        cnt = collections.Counter((r['group'], r['isup'], r['provider']) for r in sel if r['group'] in 'AB')
        print(len(sel), collections.Counter(r['group'] for r in sel))
        for k in sorted(cnt):
            print(k, cnt[k])
        miss = [r for r in sel if not os.path.exists(r['path'])]
        print('missing feature files:', len(miss), [r['slide'] for r in miss[:5]])
        return 0
    if a.stage == 'stream':
        return stage_stream(a.workers, a.max_seconds, a.rss_limit_mb)
    if a.stage == 'consolidate':
        stage_consolidate()
        return 0
    if a.stage == 'selftest':
        stage_selftest(a.paths)
        return 0
    if a.stage == 'analyze':
        stage_analyze(quick=a.quick)
        return 0
    if a.stage == 'report':  # re-render r2_6b_report.md from r2_6b_results.json (no recomputation)
        write_report(json.loads(OUT_JSON.read_text(encoding='utf-8')))
        print(f'rewrote {OUT_MD.name} from {OUT_JSON.name}')
        return 0


if __name__ == '__main__':
    sys.exit(main())
