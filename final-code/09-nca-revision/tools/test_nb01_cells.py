"""CPU test of R1_01_tcga_inference_all_uni_configs.ipynb (NCA revision).

Runs the generated notebook's OWN cells (setup, config, the verbatim v20 model cells, checkpoint loading, copy,
TCGA inference, the decoders of the gate cell, and all extra-analysis cells) on a tiny synthetic "Drive":
2 folds, 5 TCGA bags (4500 / 300 / 130 DX patches, 100 / 700 TS patches), 20 PANDA slides, 1024-d features.
The real parameter counts are checked at full size first; the integration part then uses hidden width 64 so that
RAM stays well below 1 GB (the model classes themselves are unchanged).

Checked: real parameter counts; PANDA out-of-fold files (exact columns, probabilities, gate agreement 1.0,
best != last); bag subsampling (file count, n_used / subset rules, ensemble = mean of folds, one subset row
recomputed independently from the documented seed rule); top-K sweep (K = 128 reproduces the inference cell,
K_used = min(K, N), K changes outputs only when N > K); attention statistics (recomputed independently from
feature_transform + attention, topk_mass = CLAM-branch weight); manifest; skip-when-done resume of every
extra cell; mid-run crash + resume of the bag cell (identical output); the PANDA gate stops on a corrupted
prediction file and writes nothing for that fold. Not testable on CPU: the AMP branch of the v20 forward.

Usage: python test_nb01_cells.py <project root> [--tmp DIR] [--keep]
"""
import argparse
import ast
import contextlib
import io
import json
import re
import shutil
import sys
import tempfile
import time
import types
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score

NB_REL = 'CLAM-master/final-code/09-nca-revision/R1_01_tcga_inference_all_uni_configs.ipynb'
FOLDS = [0, 1]
HIDDEN = 64
N_PANDA_PER_FOLD = 10
TCGA_BAGS = {'cancer': [4500, 300, 130], 'benign': [100, 700]}
T_ATTN = 0.7


def log(msg):
    print(f'[test] {msg}', flush=True)


def peak_rss_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, 'peak_wset', mi.rss) / 2 ** 20
    except Exception:
        return float('nan')


def qwk(y, yhat):
    return cohen_kappa_score(y, yhat, weights='quadratic', labels=list(range(6)))


class Notebook:
    def __init__(self, path):
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'hf_[A-Za-z0-9]{20,}', text), 'Hugging Face token found in the notebook'
        nb = json.loads(text)
        self.code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        self.ns = {'__name__': '__r1_01_test__'}

    def cell(self, marker):
        hits = [s for s in self.code if marker in s]
        assert len(hits) == 1, f'{marker!r} found in {len(hits)} code cells'
        return hits[0]

    @staticmethod
    def patch(src, old, new):
        assert src.count(old) == 1, f'patch target not found exactly once: {old!r}'
        return src.replace(old, new)

    def run(self, src, name, quiet=False):
        buf = io.StringIO()
        ctx = contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()
        with ctx:
            exec(compile(src, f'<R1_01 {name}>', 'exec'), self.ns)
        return buf.getvalue()


def coords_for(n, rng):
    """Unique grid positions, multiples of 256 (exactly representable in float16)."""
    side = int(np.ceil(np.sqrt(n))) + 2
    cells = rng.choice(side * side, size=n, replace=False)
    return torch.tensor(np.stack([cells % side, cells // side], 1) * 256, dtype=torch.float32)


def v20_reference_logits(m, feats, coords):
    """Independent re-implementation of the v20 final evaluation on CPU (cell 31; no AMP on CPU) with the
    float16 GPU packing of cell 19."""
    x, c = feats.half().float(), coords.half().float()
    with torch.no_grad():
        return m(x, c, T_ATTN) if m.needs_coords else m(x, temperature=T_ATTN)


def make_fake_drive(ns, root):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    aggs, create_model = ns['AGGS'], ns['create_model']
    res = root / 'CLAM_TR_Results' / 'v20_fullscale' / 'UNI'
    ck_dir, pred_dir = res / 'checkpoints', res / 'predictions'
    ck_dir.mkdir(parents=True)
    pred_dir.mkdir(parents=True)

    # TCGA features (DX + TS) and labels
    (root / 'TCGA_PRAD').mkdir(parents=True)
    feat_dirs = {'cancer': root / 'CLAM_TR_Features' / 'TCGA_PRAD' / 'uni_20x',
                 'benign': root / 'CLAM_TR_Features' / 'TCGA_PRAD' / 'uni_20x_benign'}
    for cohort, sizes in TCGA_BAGS.items():
        feat_dirs[cohort].mkdir(parents=True)
        rows = []
        for i, n in enumerate(sizes):
            kind = 'DX1' if cohort == 'cancer' else 'TS1'
            sid = f'TCGA-Z{i}-{n:04d}-01Z-00-{kind}.FAKE{i}'
            torch.save({'features': torch.randn(n, 1024), 'coords': coords_for(n, rng)}, feat_dirs[cohort] / f'{sid}.pt')
            rows.append({'slide_id': sid, 'isup_grade': int(rng.integers(1, 6)) if cohort == 'cancer' else 0,
                         'gleason': 'x'})
        name = 'labels.csv' if cohort == 'cancer' else 'labels_benign.csv'
        pd.DataFrame(rows).to_csv(root / 'TCGA_PRAD' / name, index=False)

    # PANDA features, Kaggle-style CSV (kfold 1-5 plus rows the notebook must ignore)
    panda_dir = root / 'UNI_features'
    panda_dir.mkdir()
    ids = {k: [f'f{k}e{j:02d}' + 'abcdef0123456789abcdef0123' for j in range(N_PANDA_PER_FOLD)] for k in FOLDS}
    label_of, panda_data = {}, {}
    for k in FOLDS:
        for j, sid in enumerate(ids[k]):
            n = int(rng.integers(20, 600))
            feats = torch.randn(n, 1024)
            coords = coords_for(n, rng)
            stored = feats.unsqueeze(0) if j == 0 else feats          # one 3-D file exercises the v20 squeeze
            torch.save({'features': stored, 'coords': coords}, panda_dir / f'{sid}.pt')
            label_of[sid] = j % 6
            panda_data[sid] = (feats, coords)
    kag = [{'image_id': s, 'data_provider': 'karolinska', 'isup_grade': label_of[s], 'gleason_score': '0+0',
            'kfold': k + 1} for k in FOLDS for s in ids[k]]
    kag += [{'image_id': 'no_feature_file', 'data_provider': 'radboud', 'isup_grade': 3, 'gleason_score': '4+3', 'kfold': 1},
            {'image_id': 'another_fold', 'data_provider': 'radboud', 'isup_grade': 2, 'gleason_score': '3+4', 'kfold': 5}]
    csv_path = (root / 'panda-data' / 'prostate-cancer-grade-assessment' / 'Kaggle-PANDA-1st-place-solution-master'
                / 'input' / 'train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv')
    csv_path.parent.mkdir(parents=True)
    pd.DataFrame(kag).to_csv(csv_path, index=False)

    # Checkpoints (best != last), metadata and published-style prediction files
    for ai, a in enumerate(aggs):
        exp = f'{a}_bestHP'
        for k in FOLDS:
            torch.manual_seed(1000 + 10 * k + ai)
            best, _ = create_model(exp, 'best')
            torch.manual_seed(5000 + 10 * k + ai)
            last, _ = create_model(exp, 'best')
            best.eval()
            preds = [int(v20_reference_logits(best, *panda_data[s]).argmax()) for s in ids[k]]
            labs = [label_of[s] for s in ids[k]]
            with open(pred_dir / f'{exp}_fold{k}_predictions.json', 'w') as fh:
                json.dump({'slide_ids': ids[k], 'predictions': preds, 'labels': labs}, fh)
            torch.save({'model_state_dict': last.state_dict(), 'optimizer_state_dict': {},
                        'best_model_state_dict': best.state_dict()}, ck_dir / f'{exp}_fold{k}_epoch.pt')
            with open(ck_dir / f'{exp}_fold{k}_epoch_meta.json', 'w') as fh:
                json.dump({'epoch': 14, 'best_qwk': qwk(labs, preds), 'best_epoch': 5, 'early_stop_counter': 10,
                           'early_stop_best': 0.5}, fh)
            del best, last
    return ids, label_of, panda_data, csv_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--tmp', default=None)
    ap.add_argument('--keep', action='store_true')
    args = ap.parse_args()
    t_start = time.time()
    nbk = Notebook(Path(args.root) / NB_REL)
    tmp = Path(tempfile.mkdtemp(prefix='r1_01_test_', dir=args.tmp))
    try:
        run_all(nbk, tmp)
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    rss = peak_rss_mb()
    log(f'peak RSS {rss:.0f} MB, runtime {time.time() - t_start:.0f} s')
    assert not rss >= 1024, f'peak RSS {rss:.0f} MB exceeds 1 GB'
    log('ALL R1_01 CPU TESTS PASSED')


def run_all(nbk, tmp):
    ns = nbk.ns
    drive_root = tmp / 'drive' / 'MyDrive'
    local_feat = tmp / 'local_tcga_uni'
    colab = types.ModuleType('google.colab')
    colab.drive = types.SimpleNamespace(mount=lambda *a, **k: None)
    try:
        import google  # noqa: F401
    except ImportError:
        sys.modules['google'] = types.ModuleType('google')
    sys.modules['google.colab'] = colab

    # 1. setup + config (Drive paths redirected to the synthetic Drive)
    nbk.run(nbk.cell("drive.mount('/content/drive')"), 'setup', quiet=True)
    cfg = nbk.patch(nbk.cell("GATE = {'cancer_R1'"), "DRIVE = '/content/drive/MyDrive'", f'DRIVE = {str(drive_root)!r}')
    cfg = nbk.patch(cfg, "LOCAL_FEAT = '/content/local_tcga_uni'", f'LOCAL_FEAT = {str(local_feat)!r}')
    nbk.run(cfg, 'config', quiet=True)

    # 2. verbatim v20 model cells; real-size parameter counts
    for marker in ('class GatedAttention', 'class DualBranchModel', 'def create_model'):
        nbk.run(nbk.cell(marker), marker, quiet=True)
    for exp, hp in ns['EXPERIMENTS']:
        m, _ = ns['create_model'](exp, hp)
        n = sum(p.numel() for p in m.parameters())
        assert n == ns['EXPECTED_PARAMS'][exp.replace('_bestHP', '')], (exp, n)
        del m
    log('real-size parameter counts match EXPECTED_PARAMS (790,791 / 1,839,879 / 4,204,295)')

    # 3. smaller hidden width for the integration test (classes unchanged; expected counts updated accordingly)
    ns['CONFIG']['hidden_dim'] = HIDDEN
    for exp, hp in ns['EXPERIMENTS']:
        m, _ = ns['create_model'](exp, hp)
        ns['EXPECTED_PARAMS'][exp.replace('_bestHP', '')] = sum(p.numel() for p in m.parameters())
        del m
    ids, label_of, panda_data, csv_path = make_fake_drive(ns, drive_root)
    log('synthetic Drive written')

    # 4. existing cells: checkpoint loading (2 folds), copy, TCGA inference
    load_src = nbk.patch(nbk.cell('models, problems = {}, []'), 'for fold in range(5):', f'for fold in range({len(FOLDS)}):')
    nbk.run(load_src, 'load', quiet=True)
    assert len(ns['models']) == 12 and len(ns['last_states']) == 12 and len(ns['ckpt_meta']) == 12
    nbk.run(nbk.cell('for cohort, d in FEAT_DIRS.items():'), 'copy', quiet=True)
    nbk.run(nbk.cell("T_ATTN = HP_SETS['best']['attention_temperature']"), 'inference', quiet=True)
    per_fold = pd.read_csv(ns['OUT_CSV'])
    assert len(per_fold) == 5 * 12, len(per_fold)

    # 5. gate cell: the published-number gate cannot hold on synthetic data; use its decoders only
    tree = ast.parse(nbk.cell('GATE_PASSED = True'))
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('r1', 'r2', 'metrics')]
    assert len(defs) == 3
    exec(compile(ast.Module(body=defs, type_ignores=[]), '<gate decoders>', 'exec'), ns)
    ns['GATE_PASSED'] = True

    # 6. helper cell (contains its own hook / K self-check)
    out = nbk.run(nbk.cell('class AttentionTap'), 'helpers', quiet=True)
    assert 'Helpers ready' in out, out
    assert ns['TOPK_AGGS'] == ['DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
    log('helper cell self-check passed (hook leaves outputs unchanged; state dict independent of K)')

    test_panda(nbk, ids, label_of)
    test_bag(nbk)
    test_topk(nbk)
    test_attention(nbk, panda_data)
    out = nbk.run(nbk.cell('extra_analyses_manifest.json'), 'manifest', quiet=True)
    man = json.load(open(f"{ns['OUT_DIR']}/extra_analyses_manifest.json"))
    assert man['n_output_files'] >= 210 + 25 + 12 + 5 and man['gate']['passed'] is True, man['n_output_files']
    log(f"manifest: {man['n_output_files']} files")
    test_resume_skip(nbk)
    test_bag_crash_resume(nbk)
    test_panda_gate_failure(nbk)


def panda_src(nbk):
    return nbk.patch(nbk.cell('PANDA_FEAT_DIR ='),
                     'EXPECTED_FOLD_SIZES = {0: 1803, 1: 1787, 2: 1816, 3: 1933, 4: 1789}',
                     'EXPECTED_FOLD_SIZES = {0: %d, 1: %d}' % (N_PANDA_PER_FOLD, N_PANDA_PER_FOLD))


def test_panda(nbk, ids, label_of):
    ns = nbk.ns
    out = nbk.run(panda_src(nbk), 'panda', quiet=True)
    assert 'PANDA GATE PASSED' in out, out
    summ = json.load(open(ns['OOF_SUMMARY']))
    cols = ['slide_id', 'label', 'pred'] + [f'prob_{i}' for i in range(6)]
    for a in ns['AGGS']:
        for k in FOLDS:
            f = summ['folds'][str(k)][a]
            assert f['agree_best_vs_published'] == 1.0 and f['n_slides'] == N_PANDA_PER_FOLD, (a, k, f)
            assert f['last_epoch'] == 15 and f['best_epoch'] == 5
            b = pd.read_csv(ns['oof_path'](a, k, 'best'))
            l = pd.read_csv(ns['oof_path'](a, k, 'last'))
            assert list(b.columns) == cols and list(l.columns) == cols
            assert list(b['slide_id']) == ids[k] and list(b['label']) == [label_of[s] for s in ids[k]]
            assert np.allclose(b[cols[3:]].sum(axis=1), 1, atol=1e-5) and np.allclose(l[cols[3:]].sum(axis=1), 1, atol=1e-5)
            assert (b['pred'].values == b[cols[3:]].values.argmax(1)).all()
            assert not np.allclose(b[cols[3:]].values, l[cols[3:]].values), f'{a} fold {k}: best == last'
            assert abs(f['qwk_best'] - qwk(b['label'], b['pred'])) < 1e-12
    for a in ns['AGGS']:
        assert set(summ['per_config'][a]) >= {'qwk_best_mean', 'qwk_last_mean', 'best_minus_last_mean', 'pooled_oof_qwk_best'}
    att = pd.read_csv(ns['ATT_PANDA'])
    assert len(att) == len(ns['AGGS']) * len(FOLDS) * N_PANDA_PER_FOLD
    log('(1) PANDA out-of-fold: columns, probabilities, gate agreement 1.0, best != last, summary: OK')


def test_bag(nbk):
    ns = nbk.ns
    nbk.run(nbk.cell('BAG_SIZES ='), 'bag', quiet=True)
    bag_dir = Path(ns['BAG_DIR'])
    files = sorted(p.name for p in bag_dir.glob('*_bestHP_K*_draw*.csv'))
    assert len(files) == 6 * 7 * 5, len(files)
    assert not (bag_dir / '_partial.pkl').exists()
    EP, FP = ns['EP'], [[f'f{k}_prob_{i}' for i in range(6)] for k in FOLDS]
    sizes = {r.slide_id: int(r.n_patches) for r in pd.read_csv(ns['OUT_CSV']).drop_duplicates('slide_id').itertuples()}
    for a in ns['AGGS']:
        for size in ns['ALL_SIZES']:
            hashes = []
            for d in range(5):
                b = pd.read_csv(ns['bag_path'](a, size, d))
                assert len(b) == 5
                ens = np.mean([b[c].values for c in FP], axis=0)
                assert np.allclose(b[EP].values, ens, atol=1e-12)
                assert (b['pred_R1'].values == b[EP].values.argmax(1)).all()
                assert (b['pred_R2'].values == ns['r2'](b[EP].values)).all()
                for r in b.itertuples():
                    n = sizes[r.slide_id]
                    if size == 'full' or int(size) >= n:
                        assert r.n_used == n and r.subset_sha1 == 'all', (a, size, r.slide_id)
                    else:
                        assert r.n_used == int(size) and r.subset_sha1 != 'all'
                hashes.append(tuple(b['subset_sha1']))
            if size != 'full' and int(size) < 4500:
                big = [h[0] for h in hashes]             # first row = the 4500-patch DX bag
                assert len(set(big)) == 5, f'{a} size {size}: draws are not distinct'
    full = pd.read_csv(ns['bag_path']('RetNet', 'full', 0))
    pf = pd.read_csv(ns['OUT_CSV'])
    pf = pf[pf['aggregator'] == 'RetNet'].groupby('slide_id')[[f'p{i}' for i in range(6)]].mean()
    assert np.allclose(full.set_index('slide_id')[EP].values, pf.loc[full['slide_id']].values, atol=1e-12)

    # one subset row recomputed independently from the documented seed rule
    big_id = [s for s, n in sizes.items() if n == 4500][0]
    d = torch.load(Path(ns['LOCAL_FEAT']) / 'cancer' / f'{big_id}.pt', weights_only=False)
    idx = np.sort(np.random.default_rng([20261030, zlib.crc32(big_id.encode()), 512, 3]).choice(4500, size=512, replace=False))
    row = pd.read_csv(ns['bag_path']('SpatialMultRetNet', 512, 3)).set_index('slide_id').loc[big_id]
    import hashlib
    assert row['subset_sha1'] == hashlib.sha1(idx.astype(np.int64).tobytes()).hexdigest()[:12]
    sel = torch.from_numpy(idx)
    x, c = d['features'].float()[sel], d['coords'].float()[sel]
    for k in FOLDS:
        with torch.inference_mode():
            p = torch.softmax(ns['models'][('SpatialMultRetNet', k)](x, c, temperature=T_ATTN), -1).numpy()
        assert np.allclose(p, row[[f'f{k}_prob_{i}' for i in range(6)]].values.astype(float), atol=1e-6)
    log('(2) bag subsampling: 210 files, n_used / subset rules, ensemble, distinct draws, independent recompute: OK')


def test_topk(nbk):
    ns = nbk.ns
    out = nbk.run(nbk.cell('K_SWEEP ='), 'topk', quiet=True)
    assert 'reproduces the inference cell' in out, out
    files = list(Path(ns['KDIR']).glob('*_bestHP_K*.csv'))
    assert len(files) == 5 * 5, len(files)
    EP = ns['EP']
    changed = False
    for a in ns['TOPK_AGGS']:
        tabs = {K: pd.read_csv(ns['k_path'](a, K)).set_index('slide_id') for K in ns['K_SWEEP']}
        for K, t in tabs.items():
            assert (t['K_used'] == np.minimum(K, t['n_patches'])).all()
        small = tabs[128].index[tabs[128]['n_patches'] == 100][0]          # N = 100 < 128: K >= 128 identical
        for K in (256, 512):
            assert np.allclose(tabs[K].loc[small, EP].values.astype(float), tabs[128].loc[small, EP].values.astype(float), atol=1e-7)
        big = tabs[128].index[tabs[128]['n_patches'] == 4500][0]
        changed |= not np.allclose(tabs[32].loc[big, EP].values.astype(float), tabs[512].loc[big, EP].values.astype(float), atol=1e-6)
    assert changed, 'K had no effect on the 4500-patch bag for any configuration'
    assert 'ABMIL' not in ' '.join(p.name for p in files)
    log('(3) top-K sweep: 25 files, K = 128 reproduces inference, K_used = min(K, N), K effective when N > K: OK')


def test_attention(nbk, panda_data):
    ns = nbk.ns
    nbk.run(nbk.cell('ATT_FILES ='), 'attention', quiet=True)
    dx = pd.read_csv(ns['ATT_FILES']['cancer'])
    ts = pd.read_csv(ns['ATT_FILES']['benign'])
    pa = pd.read_csv(ns['ATT_PANDA'])
    assert len(dx) == 3 * 12 and len(ts) == 2 * 12 and len(pa) == 6 * 2 * N_PANDA_PER_FOLD
    for t in (dx, ts, pa):
        assert ((t['max_attn'] > 0) & (t['max_attn'] <= 1 + 1e-6)).all()
        assert ((t['n90'] >= 1) & (t['n90'] <= t['n_patches'])).all()
        assert ((t['entropy_norm'] >= -1e-9) & (t['entropy_norm'] <= 1 + 1e-6)).all()
        assert (t['topk_mass'] <= 1 + 1e-6).all()
        assert np.allclose(t.loc[t['n_patches'] <= 128, 'topk_mass'], 1, atol=1e-5)
    # independent recomputation for one TCGA slide and two models
    sid = dx['slide_id'].iloc[0]
    d = torch.load(Path(ns['LOCAL_FEAT']) / 'cancer' / f'{sid}.pt', weights_only=False)
    x = d['features'].float()
    for a in ('ABMIL', 'RetNet'):
        m = ns['models'][(a, 1)]
        with torch.inference_mode():
            A = m.attention(m.feature_transform(x), T_ATTN)
            w = torch.softmax(A, 0)
        r = dx[(dx['slide_id'] == sid) & (dx['aggregator'] == a) & (dx['fold'] == 1)].iloc[0]
        s = torch.sort(w, descending=True).values
        assert abs(float(s[0]) - r['max_attn']) < 1e-6
        assert int((torch.cumsum(s, 0) < 0.9).sum()) + 1 == r['n90']
        assert abs(float(-(w * torch.log(w)).sum()) - r['entropy']) < 1e-4
        if a == 'RetNet':          # topk_mass = total weight of the CLAM branch at K = 128
            clam = float(w[torch.topk(A, 128).indices].sum())
            assert abs(clam - r['topk_mass']) < 1e-6
    # one PANDA row (fp32 forward of the best model)
    pr = pa.iloc[7]
    m = ns['models'][(pr['aggregator'], int(pr['fold']))]
    feats, _ = panda_data[pr['slide_id']]
    with torch.inference_mode():
        w = torch.softmax(m.attention(m.feature_transform(feats), T_ATTN), 0)
    assert abs(float(w.max()) - pr['max_attn']) < 1e-6
    assert Path(f"{ns['OUT_DIR']}/attention_stats_summary.csv").exists()
    log('(4) attention statistics: row counts, ranges, independent recomputation (TCGA + PANDA): OK')


def test_resume_skip(nbk):
    ns = nbk.ns
    out_dir = Path(ns['OUT_DIR'])
    watched = [Path(ns['oof_path']('RetNet', 1, 'best')), Path(ns['bag_path']('ABMIL', 256, 2)),
               Path(ns['k_path']('SpatialAdd', 64)), Path(ns['ATT_FILES']['benign'])]
    mtimes = [p.stat().st_mtime_ns for p in watched]
    outs = [nbk.run(panda_src(nbk), 'panda', quiet=True), nbk.run(nbk.cell('BAG_SIZES ='), 'bag', quiet=True),
            nbk.run(nbk.cell('K_SWEEP ='), 'topk', quiet=True), nbk.run(nbk.cell('ATT_FILES ='), 'attention', quiet=True)]
    assert all('already done' in o for o in outs), outs
    assert [p.stat().st_mtime_ns for p in watched] == mtimes, 'a finished output was rewritten'
    assert out_dir.exists()
    log('resume: every extra cell skips finished work without rewriting it: OK')


def test_bag_crash_resume(nbk):
    ns = nbk.ns
    bag_dir = Path(ns['BAG_DIR'])
    reference = {p.name: pd.read_csv(p) for p in bag_dir.glob('*_bestHP_K*_draw*.csv')}
    for p in bag_dir.glob('*_bestHP_K*_draw*.csv'):
        p.unlink()
    real_loader = ns['load_tcga_local']
    calls = {'n': 0}

    def flaky(r):
        calls['n'] += 1
        if calls['n'] == 2:
            raise RuntimeError('simulated Colab disconnect')
        return real_loader(r)

    ns['load_tcga_local'] = flaky
    crash_src = nbk.patch(nbk.cell('BAG_SIZES ='), 'if (i + 1) % 50 == 0:', 'if (i + 1) % 1 == 0:')
    try:
        nbk.run(crash_src, 'bag-crash', quiet=True)
        raise AssertionError('the simulated disconnect did not stop the bag cell')
    except RuntimeError as e:
        assert 'simulated Colab disconnect' in str(e)
    ns['load_tcga_local'] = real_loader
    assert (bag_dir / '_partial.pkl').exists()
    out = nbk.run(nbk.cell('BAG_SIZES ='), 'bag-resume', quiet=True)
    assert '1 slides already done' in out, out
    for name, ref in reference.items():
        pd.testing.assert_frame_equal(pd.read_csv(bag_dir / name), ref, check_exact=False, rtol=0, atol=1e-12)
    log('bag subsampling: crash after 1 slide + resume gives identical files: OK')


def test_panda_gate_failure(nbk):
    ns = nbk.ns
    oof_dir = Path(ns['OOF_DIR'])
    for p in oof_dir.glob('*'):
        p.unlink()
    Path(ns['ATT_PANDA']).unlink()
    pj_path = Path(ns['PANDA_PRED_DIR']) / 'RetNet_bestHP_fold1_predictions.json'
    original = pj_path.read_text()
    pj = json.loads(original)
    pj['predictions'][0] = (pj['predictions'][0] + 1) % 6
    pj['predictions'][1] = (pj['predictions'][1] + 1) % 6
    pj_path.write_text(json.dumps(pj))
    try:
        nbk.run(panda_src(nbk), 'panda-corrupt', quiet=True)
        raise RuntimeError('the PANDA gate did not stop on a corrupted prediction file')
    except AssertionError as e:
        assert 'PANDA GATE FAILED' in str(e) and 'RetNet' in str(e), str(e)
    finally:
        pj_path.write_text(original)
    assert (oof_dir / 'GATE_FAILED_fold1.json').exists()
    assert Path(ns['oof_path']('RetNet', 0, 'best')).exists()          # fold 0 passed and was written
    assert not Path(ns['oof_path']('RetNet', 1, 'best')).exists()      # nothing written for the failed fold
    log('PANDA gate: stops on 80 % agreement, writes the diagnostic, writes nothing for that fold: OK')


if __name__ == '__main__':
    main()
