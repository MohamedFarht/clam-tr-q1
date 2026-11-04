"""R1_07 frozen-tumour preparation control: hard gates, independent recomputation and analysis (NCA R1, item R2-6d / R3-2).

Inputs (read-only, Google Drive G:, named files only):
  CLAM_TR_Results/revision_R1/frozen_tumour_control/
      manifest.tsv, gdc_query.json, gates_r107.json, progress.json, run_info_2026-11-03T083518Z.json,
      patch_counts.csv, per_fold_probs_ts_tumour.csv, paired_dx_vs_ts.csv, paired_summary.csv
  CLAM_TR_Results/revision_R1/tcga_uni_all6/per_fold_probs.csv      R1_01: UNI v1 DX + benign TS (seed-42 submitted models)
  CLAM_TR_Results/revision_R1/tcga_uni2h_all6/per_fold_probs.csv    R1_05: UNI2-h DX (both sources) + benign TS
  CLAM_TR_Results/revision_R1/tcga_uni_all6/bag_subsampling/{exp}_K{n}_draw{d}.csv            UNI v1 DX subsampled bags
  CLAM_TR_Results/revision_R1/tcga_uni2h_all6/bag_subsampling/bag_probs__reproduced_clam_pipeline__DX.csv   UNI2-h
  TCGA_PRAD/labels.csv, TCGA_PRAD/labels_benign.csv
Output: analysis/r1_07_results.json (rewritten after every section, so a partial run keeps the finished sections).

Conventions copied from the R1_07 notebook (generator tools/make_nb07_frozen_tumour_control.py, cells 16-17):
  * fold-model ensemble = mean softmax over the five fold models of one (encoder, source, protocol, seed, exp) block;
  * patient level = mean of the slide ensembles over the patient's slides (equal weight per slide), then E[ISUP];
  * label of a patient = mode of the ISUP grades of the patient's labelled DX slides (labels.csv);
  * SIGN: shift = frozen tumour Tissue Slide (TS) MINUS FFPE Diagnostic Slide (DX); negative = frozen graded lower;
  * CI = percentile bootstrap over patients, numpy default_rng(0) re-seeded per row, 10,000 resamples;
  * Wilcoxon signed-rank, two-sided, zero_method='wilcox' (scipy default method, normal approximation at n = 355).
SD everywhere ddof = 1.  Run:  python -P r1_07_frozen_tumour.py [--skip-uni2h-bag]
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, roc_auc_score

DRIVE = Path('G:/My Drive')
OUT7 = DRIVE / 'CLAM_TR_Results/revision_R1/frozen_tumour_control'
R101 = DRIVE / 'CLAM_TR_Results/revision_R1/tcga_uni_all6'
R105 = DRIVE / 'CLAM_TR_Results/revision_R1/tcga_uni2h_all6'
LABELS = DRIVE / 'TCGA_PRAD/labels.csv'
LABELS_BENIGN = DRIVE / 'TCGA_PRAD/labels_benign.csv'
RUN_INFO = OUT7 / 'run_info_2026-11-03T083518Z.json'
HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / 'r1_07_results.json'

N = 6
PROB = [f'prob_{i}' for i in range(N)]
AGGS = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
EXPS = [f'{a}_bestHP' for a in AGGS]
FS_OURS, FS_REPRO, FS_ARCH = 'our_uni_v1_pipeline', 'reproduced_clam_pipeline', 'provider_trident_archive'
DX_UNI = 'R1_01_uni_v1'
SIZES = [128, 256, 512, 1024, 2048, 4096]
N_BOOT = 10000
TOL = 1e-4
SNAP = 1e-12
GROUP = ['encoder', 'dx_source', 'ts_source', 'protocol', 'seed', 'exp']
# bag-size sensitivity as classified by the bag-subsampling analysis of the manuscript (Results 3.9 / Supplementary S13):
# UNI v1 ABMIL and SpatialAdd change by < 0.03 QWK with bag size; on UNI2-h only ABMIL is insensitive
BAG_INSENSITIVE = {('UNI', 'ABMIL_bestHP'), ('UNI', 'SpatialAdd_bestHP'), ('UNI2-h', 'ABMIL_bestHP')}

R = {}


# ---------------------------------------------------------------- helpers
def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def save():
    tmp = str(OUT_JSON) + '.part'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(to_py(R), f, indent=1)
    os.replace(tmp, OUT_JSON)


def file_meta(p, sha=True):
    st = os.stat(p)
    d = {'path': str(p).replace('\\', '/'), 'bytes': int(st.st_size),
         'mtime_local': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st.st_mtime))}
    if sha:
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        d['sha256'] = h.hexdigest()
    return d


def expected_isup(P):
    return (np.asarray(P, dtype=np.float64) * np.arange(N)).sum(1)


def decode_eisup(P):          # rule R2: expected ISUP at T = 1, numpy round (half to even), clipped
    return np.clip(np.round(expected_isup(P)).astype(int), 0, N - 1)


def decode_argmax(P):         # rule R1
    return np.asarray(P, dtype=np.float64).argmax(1)


def qwk(y, yhat):
    return float(cohen_kappa_score(np.asarray(y).astype(int), np.asarray(yhat).astype(int), weights='quadratic',
                                   labels=list(range(N))))


def bootstrap_mean_ci(x, n_boot=N_BOOT, seed=0, alpha=0.05):      # verbatim from the notebook
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(int(n_boot), x.size))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def wilcox_p(s, snap=False):                                        # verbatim from the notebook (snap=False)
    s = np.asarray(s, dtype=float)
    if snap:      # float64 summation-order noise (|s| < 1e-12) is a zero difference; makes p independent of library versions
        s = np.where(np.abs(s) < SNAP, 0.0, s)
    try:
        return float(wilcoxon(s, zero_method='wilcox', alternative='two-sided').pvalue) if np.any(s != 0) else 1.0
    except ValueError:
        return float('nan')


def patient_of(slide_ids):
    return pd.Series(slide_ids).astype(str).str[:12].values


def ensemble(df, group_cols):
    return df.groupby(list(group_cols) + ['slide_id'], as_index=False)[PROB].mean()


def patient_level(ens, group_cols):
    e = ens.copy()
    e['patient'] = patient_of(e['slide_id'])
    agg = {**{c: 'mean' for c in PROB}, 'slide_id': 'count'}
    return e.groupby(list(group_cols) + ['patient'], as_index=False).agg(agg).rename(columns={'slide_id': 'n_slides'})


def paired_table(dx_pat, ts_pat, on_cols, patient_labels):
    m = dx_pat.merge(ts_pat, on=list(on_cols) + ['patient'], suffixes=('_dx', '_ts'))
    Pdx = m[[f'{c}_dx' for c in PROB]].values
    Pts = m[[f'{c}_ts' for c in PROB]].values
    m['label'] = m['patient'].map(patient_labels)
    m['dx_expected'], m['ts_expected'] = expected_isup(Pdx), expected_isup(Pts)
    m['dx_eisup'], m['ts_eisup'] = decode_eisup(Pdx), decode_eisup(Pts)
    m['dx_argmax'], m['ts_argmax'] = decode_argmax(Pdx), decode_argmax(Pts)
    m['shift_expected'] = m['ts_expected'] - m['dx_expected']
    m['shift_eisup'] = m['ts_eisup'] - m['dx_eisup']
    m['shift_argmax'] = m['ts_argmax'] - m['dx_argmax']
    m['same_label_eisup'] = m['dx_eisup'] == m['ts_eisup']
    m['same_label_argmax'] = m['dx_argmax'] == m['ts_argmax']
    return m


def summary_row(g, snap=False):
    """The notebook's paired_summary fields, computed on one group (rows in the given order)."""
    s = g['shift_expected'].values.astype(float)
    lo, hi = bootstrap_mean_ci(s)
    y = g['label'].values.astype(int)
    return {'n_patients': int(len(g)), 'mean_shift_expected': float(s.mean()), 'ci95_lo': lo, 'ci95_hi': hi,
            'median_shift_expected': float(np.median(s)), 'wilcoxon_p': wilcox_p(s, snap),
            'mean_abs_shift_expected': float(np.abs(s).mean()), 'mean_shift_eisup': float(g['shift_eisup'].mean()),
            'mean_shift_argmax': float(g['shift_argmax'].mean()),
            'frac_same_label_eisup': float(g['same_label_eisup'].mean()),
            'frac_same_label_argmax': float(g['same_label_argmax'].mean()),
            'qwk_dx_eisup': qwk(y, g['dx_eisup'].values), 'qwk_ts_eisup': qwk(y, g['ts_eisup'].values),
            'qwk_dx_argmax': qwk(y, g['dx_argmax'].values), 'qwk_ts_argmax': qwk(y, g['ts_argmax'].values)}


SUMMARY_COLS = ['n_patients', 'mean_shift_expected', 'ci95_lo', 'ci95_hi', 'median_shift_expected', 'wilcoxon_p',
                'mean_abs_shift_expected', 'mean_shift_eisup', 'mean_shift_argmax', 'frac_same_label_eisup',
                'frac_same_label_argmax', 'qwk_dx_eisup', 'qwk_ts_eisup', 'qwk_dx_argmax', 'qwk_ts_argmax']


def row_key(encoder, dx_source, protocol, seed, exp):
    return f'{encoder}/{dx_source}/{protocol}/{int(seed)}/{exp}'


def q(x, p):
    return float(np.quantile(np.asarray(x, dtype=float), p))


def nearest_size(n):
    n = max(float(n), 1.0)
    return SIZES[int(np.argmin([abs(np.log2(n) - np.log2(s)) for s in SIZES]))]


# ---------------------------------------------------------------- section 0: inputs
def section_inputs():
    t0 = time.time()
    R['meta'] = {
        'script': 'analysis/r1_07_frozen_tumour.py', 'run_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'sign_convention': ('shift = frozen tumour Tissue Slide (TS) minus FFPE Diagnostic Slide (DX) of the same patient; '
                            'E[ISUP] = sum_k k * p_k of the patient-level probability vector; negative = frozen slide '
                            'predicted lower than the FFPE slide'),
        'patient_aggregation': ('slide ensemble = mean softmax over the 5 fold models; patient = mean of the slide '
                                'ensembles over the patient\'s slides (equal weight per slide); every patient has one '
                                'TS slide, DX side 1-n slides'),
        'label': 'mode of isup_grade over the patient\'s labelled DX slides (labels.csv), as PATIENT_LABEL in the notebook',
        'bootstrap': 'percentile, 10,000 patient resamples, numpy default_rng(0) re-seeded for every row (shared resamples)',
        'wilcoxon': "scipy.stats.wilcoxon(s, zero_method='wilcox', alternative='two-sided'), default method",
        'decoders': 'R2 = round(E[ISUP]) (numpy half-to-even, clipped 0..5); R1 = argmax',
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__,
                     'scipy': __import__('scipy').__version__, 'sklearn': __import__('sklearn').__version__},
        'inputs': {}}
    small = ['manifest.tsv', 'gdc_query.json', 'gates_r107.json', 'progress.json', RUN_INFO.name, 'patch_counts.csv',
             'per_fold_probs_ts_tumour.csv', 'paired_dx_vs_ts.csv', 'paired_summary.csv']
    for f in small:
        R['meta']['inputs'][f] = file_meta(OUT7 / f)
    for p in (R101 / 'per_fold_probs.csv', R105 / 'per_fold_probs.csv', LABELS, LABELS_BENIGN):
        R['meta']['inputs'][str(p.relative_to(DRIVE)).replace('\\', '/')] = file_meta(p)
    print(f'[inputs] metadata + sha256 in {time.time() - t0:.0f}s')
    save()


# ---------------------------------------------------------------- section 1: labels (gate 3) and raw loads
def section_labels(D):
    lab = pd.read_csv(LABELS)
    lab['patient'] = patient_of(lab['slide_id'])
    assert (lab['patient'] == lab['submitter_id']).all(), 'labels.csv: submitter_id != slide barcode patient'
    assert lab['slide_id'].is_unique
    n_isup = lab.groupby('submitter_id')['isup_grade'].nunique()
    plabel = lab.groupby('submitter_id')['isup_grade'].agg(lambda s: int(s.mode().iloc[0])).to_dict()
    n_dx = lab.groupby('submitter_id').size()
    D['lab'], D['plabel'] = lab, plabel
    g3 = {'labels_csv_slides': int(len(lab)), 'labels_csv_patients': int(lab['submitter_id'].nunique()),
          'patients_with_more_than_one_dx_slide': int((n_dx > 1).sum()),
          'patients_with_discordant_dx_labels': int((n_isup > 1).sum()),
          'label_values': sorted(int(v) for v in lab['isup_grade'].unique())}
    # R1_01 / R1_05 DX rows carry the same slide labels as labels.csv
    r101 = pd.read_csv(R101 / 'per_fold_probs.csv')
    r105 = pd.read_csv(R105 / 'per_fold_probs.csv')
    D['r101'], D['r105'] = r101, r105
    sl = lab.set_index('slide_id')['isup_grade']
    c1 = r101[r101['cohort'] == 'cancer']
    g3['r101_cancer_rows'] = int(len(c1))
    g3['r101_true_isup_mismatch_vs_labels_csv'] = int((c1['true_isup'].values != sl.reindex(c1['slide_id']).values).sum())
    c5 = r105[r105['cohort'] == 'DX']
    g3['r105_dx_rows'] = int(len(c5))
    g3['r105_label_mismatch_vs_labels_csv'] = int((c5['label'].values != sl.reindex(c5['slide_id']).values).sum())
    assert g3['r101_true_isup_mismatch_vs_labels_csv'] == 0 and g3['r105_label_mismatch_vs_labels_csv'] == 0
    assert set(c1['slide_id']) == set(lab['slide_id']) and set(c5['slide_id']) == set(lab['slide_id'])
    R['gate3_labels'] = g3
    print('[gate 3] labels:', g3)
    save()


# ---------------------------------------------------------------- section 2: gate 1 (TS structure + manifest)
def section_gate1(D):
    plabel, lab = D['plabel'], D['lab']
    ts = pd.read_csv(OUT7 / 'per_fold_probs_ts_tumour.csv')
    D['ts'] = ts
    exp_cols = ['protocol', 'seed', 'exp', 'fold', 'slide_id', 'label', 'cohort', 'feature_source', 'encoder',
                'n_patches', 'ms'] + PROB
    assert list(ts.columns) == exp_cols, list(ts.columns)
    g = {'n_rows': int(len(ts))}
    assert len(ts) == 83425
    g['duplicate_keys'] = int(ts.duplicated(['protocol', 'seed', 'exp', 'fold', 'slide_id', 'cohort', 'feature_source']).sum())
    assert g['duplicate_keys'] == 0
    assert set(ts['cohort']) == {'TS_tumour'}
    fs = ts.groupby('encoder')['feature_source'].unique().apply(sorted).to_dict()
    assert fs == {'UNI': [FS_OURS], 'UNI2-h': [FS_REPRO]}, fs
    g['encoder_feature_source'] = fs
    # expected model blocks
    exp_blocks = set()
    for enc in ('UNI', 'UNI2-h'):
        for e in EXPS:
            if not (enc == 'UNI2-h' and e == 'ABMIL_bestHP'):
                exp_blocks.add((enc, 'v20_submitted', 42, e))
            for s in (42, 43, 44):
                exp_blocks.add((enc, 'nested', s, e))
    blocks = ts.groupby(['encoder', 'protocol', 'seed', 'exp'])
    got = set(blocks.groups.keys())
    assert got == exp_blocks, (sorted(got ^ exp_blocks))
    man = pd.read_csv(OUT7 / 'manifest.tsv', sep='\t', dtype=str)
    man_slides = set(man['slide_id'])
    per_block = blocks.agg(n_rows=('slide_id', 'size'), n_folds=('fold', 'nunique'), n_slides=('slide_id', 'nunique'))
    assert (per_block['n_folds'] == 5).all() and (per_block['n_slides'] == 355).all() and (per_block['n_rows'] == 1775).all()
    pf = ts.groupby(['encoder', 'protocol', 'seed', 'exp', 'fold'])['slide_id'].agg(['size', 'nunique'])
    assert (pf['size'] == 355).all() and (pf['nunique'] == 355).all()
    assert all(set(gg['slide_id']) == man_slides for _, gg in ts.groupby(['encoder', 'protocol', 'seed', 'exp', 'fold']))
    models = ts.drop_duplicates(['encoder', 'protocol', 'seed', 'exp', 'fold'])
    mc = models.groupby(['encoder', 'protocol']).size().to_dict()
    g['fold_models'] = {f'{k[0]}|{k[1]}': int(v) for k, v in mc.items()}
    g['fold_models_total'] = int(len(models))
    assert g['fold_models_total'] == 235
    assert mc[('UNI', 'nested')] == 90 and mc[('UNI', 'v20_submitted')] == 30
    assert mc[('UNI2-h', 'nested')] == 90 and mc[('UNI2-h', 'v20_submitted')] == 25
    assert not ((models['encoder'] == 'UNI2-h') & (models['protocol'] == 'v20_submitted') & (models['exp'] == 'ABMIL_bestHP')).any()
    P = ts[PROB].values.astype(np.float64)
    g['probs_all_finite'] = bool(np.isfinite(P).all())
    g['probs_min'] = float(P.min())
    g['probs_max_abs_sum_minus_1'] = float(np.abs(P.sum(1) - 1).max())
    assert g['probs_all_finite'] and g['probs_min'] >= 0 and g['probs_max_abs_sum_minus_1'] < 1e-5
    g['n_patches_constant_per_encoder_slide'] = bool(ts.groupby(['encoder', 'slide_id'])['n_patches'].nunique().max() == 1)
    assert g['n_patches_constant_per_encoder_slide']
    # slide -> patient and label
    pat = patient_of(ts['slide_id'])
    m_sub = man.set_index('slide_id')['submitter_id']
    g['slide_patient_mismatch_vs_manifest'] = int((pat != m_sub.reindex(ts['slide_id']).values).sum())
    assert g['slide_patient_mismatch_vs_manifest'] == 0
    g['ts_label_mismatch_vs_patient_dx_label'] = int((ts['label'].values != pd.Series(pat).map(plabel).values).sum())
    assert g['ts_label_mismatch_vs_patient_dx_label'] == 0
    R['gate1_ts_structure'] = g
    print('[gate 1] per-fold TS structure:', g)

    # ---- manifest / GDC
    gm = {'n_slides': int(len(man)), 'unique_slide_ids': bool(man['slide_id'].is_unique),
          'unique_gdc_uuids': bool(man['gdc_file_uuid'].is_unique), 'n_patients': int(man['submitter_id'].nunique())}
    assert gm['n_slides'] == 355 and gm['unique_slide_ids'] and gm['unique_gdc_uuids'] and gm['n_patients'] == 355
    parts = man['slide_id'].str.split('.').str[0].str.split('-')
    bc_patient = parts.str[:3].str.join('-')
    bc_sample = parts.str[3].str[:2]
    bc_slide = parts.str[5]
    gm['all_sample_code_01'] = bool(((man['sample_code'] == '01') & (bc_sample == '01')).all())
    gm['all_slide_code_TS'] = bool((man['slide_code'].str.startswith('TS') & bc_slide.str.startswith('TS')).all())
    gm['all_is_tumour_ts'] = bool((man['is_tumour_ts'] == 'True').all())
    gm['all_case_equals_barcode'] = bool(((man['submitter_id'] == man['patient_from_barcode']) & (bc_patient == man['submitter_id'])).all())
    gm['sample_types'] = man['sample_types'].value_counts().to_dict()
    gm['all_svs'] = bool(man['file_name'].str.lower().str.endswith('.svs').all())
    gm['slide_codes'] = man['slide_code'].value_counts().to_dict()
    gm['vials'] = parts.str[3].value_counts().to_dict()
    lab_pat = set(lab['submitter_id'])
    gm['all_patients_labelled'] = bool(set(man['submitter_id']) <= lab_pat)
    gm['labelled_patients_without_tumour_ts'] = int(len(lab_pat - set(man['submitter_id'])))
    for k in ('all_sample_code_01', 'all_slide_code_TS', 'all_is_tumour_ts', 'all_case_equals_barcode', 'all_svs',
              'all_patients_labelled'):
        assert gm[k], k
    assert gm['sample_types'] == {'Primary Tumor': 355}, gm['sample_types']
    ben = pd.read_csv(LABELS_BENIGN)
    gm['overlap_with_benign_uuids'] = int(len(set(man['gdc_file_uuid']) & set(ben['gdc_file_uuid'])))
    gm['overlap_with_benign_slide_ids'] = int(len(man_slides & set(ben['slide_id'])))
    assert gm['overlap_with_benign_uuids'] == 0 and gm['overlap_with_benign_slide_ids'] == 0
    gm['total_gb'] = float(man['file_size_bytes'].astype(float).sum() / 1e9)
    gq = json.load(open(OUT7 / 'gdc_query.json'))
    flt = {c['content']['field']: c['content']['value'] for c in gq['query']['filters']['content']}
    gm['gdc_filters'] = flt
    assert flt['experimental_strategy'] == ['Tissue Slide'] and flt['cases.samples.sample_type'] == ['Primary Tumor']
    assert flt['cases.project.project_id'] == ['TCGA-PRAD']
    gm['gdc_n_hits'], gm['gdc_n_kept'], gm['gdc_excluded'] = gq['n_hits'], gq['n_kept'], gq['excluded_counts']
    assert gq['n_hits'] == gq['n_kept'] + sum(gq['excluded_counts'].values()) and gq['n_kept'] == 355
    assert gq['n_patients_kept'] == 355
    gm['gdc_query_utc'] = gq['utc']
    prog = json.load(open(OUT7 / 'progress.json'))
    gm['progress_entries'] = len(prog)
    gm['progress_all_ok'] = bool(set(prog) == man_slides and all(v.get('UNI') == 'ok' and v.get('UNI2-h') == 'ok' for v in prog.values()))
    assert gm['progress_all_ok']
    run = json.load(open(RUN_INFO))
    gm['run_info'] = {k: run[k] for k in ('n_manifest', 'uni2h_half', 'variant', 'n_uni1_models', 'n_uni2h_models', 'status_counts',
                                          'wall_min', 'utc')}
    gm['run_info']['gpu'] = run['versions'].get('gpu')
    assert run['n_uni1_models'] == 120 and run['n_uni2h_models'] == 115
    gates = json.load(open(OUT7 / 'gates_r107.json'))
    gm['notebook_gates'] = {'G07a_PASS': gates['G07a']['PASS'], 'G07a_n_models': gates['G07a']['n_models'],
                            'G07b_PASS': gates['G07b']['PASS'],
                            'G07b_max_abs_diff': max(s['max_abs_diff'] for s in gates['G07b']['slides'])}
    assert gates['G07a']['PASS'] and gates['G07b']['PASS'] and gates['G07a']['n_models'] == 120
    # patch counts: one row per slide and encoder, all ok, equal to the per-fold n_patches
    pc = pd.read_csv(OUT7 / 'patch_counts.csv')
    gm['patch_counts_rows'] = int(len(pc))
    assert len(pc) == 710 and not pc.duplicated(['slide_id', 'encoder']).any() and (pc['status'] == 'ok').all()
    ts_np = ts.drop_duplicates(['encoder', 'slide_id']).set_index(['encoder', 'slide_id'])['n_patches']
    pcx = pc.set_index(['encoder', 'slide_id'])['n_patches']
    gm['patch_counts_mismatch_vs_inference_bags'] = int((ts_np.reindex(pcx.index).values != pcx.values).sum())
    assert gm['patch_counts_mismatch_vs_inference_bags'] == 0
    gm['uni2h_mag_counts'] = pc[pc['encoder'] == 'UNI2-h']['mag'].value_counts().to_dict()
    R['gate1_manifest'] = gm
    print('[gate 1] manifest:', {k: gm[k] for k in ('n_slides', 'n_patients', 'labelled_patients_without_tumour_ts', 'gdc_n_hits',
                                                     'gdc_excluded', 'slide_codes')})
    D['man'] = man
    save()


# ---------------------------------------------------------------- section 3: gate 2 (recompute paired + summary)
def section_gate2(D):
    r101, r105, ts, plabel = D['r101'], D['r105'], D['ts'], D['plabel']
    gg = {}
    d1 = r101[r101['cohort'].isin(['cancer', 'DX'])].rename(columns={f'p{i}': f'prob_{i}' for i in range(N)}).copy()
    d1['exp'] = d1['aggregator'].astype(str) + '_bestHP'
    d1 = d1.assign(encoder='UNI', dx_source=DX_UNI, protocol='v20_submitted', seed=42)
    gg['dx_uni_folds_per_slide'] = sorted(set(d1.groupby(['exp', 'slide_id'])['fold'].nunique()))
    gg['dx_uni_finite'] = bool(np.isfinite(d1[PROB].values).all())
    d2 = r105[r105['cohort'] == 'DX'].copy()
    d2['dx_source'] = d2['feature_source']
    gg['dx_uni2h_folds_per_slide'] = sorted(set(d2.groupby(['protocol', 'seed', 'exp', 'dx_source', 'slide_id'])['fold'].nunique()))
    gg['dx_uni2h_finite'] = bool(np.isfinite(d2[PROB].values).all())
    gg['dx_uni2h_blocks'] = int(d2.groupby(['protocol', 'seed', 'exp', 'dx_source']).ngroups)
    assert gg['dx_uni_folds_per_slide'] == [5] and gg['dx_uni2h_folds_per_slide'] == [5]
    assert gg['dx_uni_finite'] and gg['dx_uni2h_finite'] and gg['dx_uni2h_blocks'] == 46
    G5 = ['encoder', 'dx_source', 'protocol', 'seed', 'exp']
    dx_ens = pd.concat([ensemble(d1, G5), ensemble(d2, G5)], ignore_index=True)
    t = ts.rename(columns={'feature_source': 'ts_source'})
    ts_ens = ensemble(t, ['encoder', 'ts_source', 'protocol', 'seed', 'exp'])
    on = ['encoder', 'protocol', 'seed', 'exp']
    dx_pat = patient_level(dx_ens, on + ['dx_source'])
    ts_pat = patient_level(ts_ens, on + ['ts_source'])
    paired = paired_table(dx_pat, ts_pat, on, plabel)
    paired = paired.sort_values(GROUP + ['patient'], kind='mergesort').reset_index(drop=True)
    D['dx_ens'], D['ts_ens'], D['dx_pat'], D['ts_pat'], D['paired'] = dx_ens, ts_ens, dx_pat, ts_pat, paired
    gg['paired_rows'] = int(len(paired))
    gg['paired_groups'] = int(paired.groupby(GROUP).ngroups)
    gg['paired_patients'] = int(paired['patient'].nunique())
    gg['n_slides_ts_values'] = sorted(int(v) for v in paired['n_slides_ts'].unique())
    nsd = paired.drop_duplicates('patient')['n_slides_dx']
    gg['n_slides_dx_distribution'] = {int(k): int(v) for k, v in nsd.value_counts().sort_index().items()}
    gg['paired_label_mismatch_vs_mode_rule'] = int((paired['label'] != paired['patient'].map(plabel)).sum())
    lab = D['lab']
    pp = set(paired['patient'])
    disc = lab[lab['submitter_id'].isin(pp)].groupby('submitter_id')['isup_grade'].nunique()
    gg['paired_patients_with_discordant_dx_labels'] = int((disc > 1).sum())
    assert gg['paired_rows'] == 18460 and gg['paired_groups'] == 52 and gg['paired_patients'] == 355
    assert gg['n_slides_ts_values'] == [1]
    # ---- compare with the notebook's paired table
    nb = pd.read_csv(OUT7 / 'paired_dx_vs_ts.csv')
    keys = ['encoder', 'protocol', 'seed', 'exp', 'dx_source', 'ts_source', 'patient']
    assert not nb.duplicated(keys).any() and len(nb) == len(paired)
    mm = paired.merge(nb, on=keys, how='outer', suffixes=('', '_nb'), indicator=True)
    gg['paired_key_match'] = mm['_merge'].value_counts().to_dict()
    assert (mm['_merge'] == 'both').all()
    num = [f'{c}_dx' for c in PROB] + [f'{c}_ts' for c in PROB] + ['dx_expected', 'ts_expected', 'shift_expected']
    ints = ['n_slides_dx', 'n_slides_ts', 'label', 'dx_eisup', 'ts_eisup', 'dx_argmax', 'ts_argmax', 'shift_eisup',
            'shift_argmax', 'same_label_eisup', 'same_label_argmax']
    diffs = {c: float(np.abs(mm[c].astype(float) - mm[c + '_nb'].astype(float)).max()) for c in num}
    exact = {c: int((mm[c].astype(int).values != mm[c + '_nb'].astype(int).values).sum()) for c in ints}
    gg['paired_max_abs_diff'] = diffs
    gg['paired_int_bool_mismatches'] = exact
    gg['paired_n_values_over_tol'] = int(sum((np.abs(mm[c].astype(float) - mm[c + '_nb'].astype(float)) > TOL).sum() for c in num))
    # notebook order of patients within each group (affects only which resample indices the bootstrap uses)
    gg['notebook_rows_in_patient_order_within_group'] = bool(all(g['patient'].is_monotonic_increasing
                                                                 for _, g in nb.groupby(GROUP, sort=False)))
    # ---- recompute the summary and compare with the notebook's paired_summary.csv
    rows = []
    for key, g in paired.groupby(GROUP, sort=True):
        rows.append({**dict(zip(GROUP, key)), **summary_row(g)})
    summ = pd.DataFrame(rows)
    D['summary'] = summ
    nbs = pd.read_csv(OUT7 / 'paired_summary.csv')
    assert len(nbs) == 52 and len(summ) == 52
    ms = summ.merge(nbs, on=GROUP, how='outer', suffixes=('', '_nb'), indicator=True)
    assert (ms['_merge'] == 'both').all()
    sd = {}
    over = []
    for c in SUMMARY_COLS:
        d = np.abs(ms[c].astype(float) - ms[c + '_nb'].astype(float))
        sd[c] = float(d.max())
        for i in np.where(d > TOL)[0]:
            over.append({'row': row_key(*[ms.loc[i, k] for k in ('encoder', 'dx_source', 'protocol', 'seed', 'exp')]),
                         'column': c, 'ours': float(ms.loc[i, c]), 'notebook': float(ms.loc[i, c + '_nb'])})
    gg['summary_max_abs_diff'] = sd
    gg['summary_mismatches_over_tol'] = over
    # explain Wilcoxon mismatches: a shift that is exactly 0 in one implementation and float64 noise in the other is
    # dropped by zero_method='wilcox' in one version only; with the same zero rule both versions give the same p
    expl = []
    for m_ in over:
        if m_['column'] != 'wilcoxon_p':
            continue
        enc, dxs, prot, seed, exp = m_['row'].split('/')

        def sel(d):
            return d[(d['encoder'] == enc) & (d['dx_source'] == dxs) & (d['protocol'] == prot) & (d['seed'] == int(seed)) &
                     (d['exp'] == exp)].sort_values('patient')
        a, b = sel(paired), sel(nb)
        assert (a['patient'].values == b['patient'].values).all()
        sa, sb = a['shift_expected'].values, b['shift_expected'].values
        flip = (sa == 0) != (sb == 0)
        expl.append({'row': m_['row'], 'patients_zero_in_one_version_only': a['patient'].values[flip].tolist(),
                     'max_abs_shift_of_those': float(np.abs(np.r_[sa[flip], sb[flip]]).max()) if flip.any() else None,
                     'p_snapped_ours': wilcox_p(sa, True), 'p_snapped_notebook': wilcox_p(sb, True)})
    gg['wilcoxon_mismatch_explanation'] = expl
    other = [m_ for m_ in over if m_['column'] != 'wilcoxon_p']
    gg['PASS'] = bool(gg['paired_n_values_over_tol'] == 0 and all(v == 0 for v in exact.values()) and not other and
                      all(e['max_abs_shift_of_those'] is not None and e['max_abs_shift_of_those'] < SNAP and
                          abs(e['p_snapped_ours'] - e['p_snapped_notebook']) < 1e-12 for e in expl))
    assert gg['PASS'], 'gate 2 failed'
    R['gate2_recompute'] = gg
    print('[gate 2] paired max abs diffs:', {k: f'{v:.2e}' for k, v in diffs.items() if 'shift' in k or 'expected' in k},
          'int mismatches:', sum(exact.values()))
    print('[gate 2] summary max abs diffs:', {k: f'{v:.2e}' for k, v in sd.items()}, 'mismatches > tol:', len(over))
    save()


# ---------------------------------------------------------------- section 3b: gate 1b (TS image distinct from the DX images)
def section_duplicates(D):
    """A 'frozen' Tissue Slide whose image is identical to one of the patient's FFPE DX slides is not a frozen section.
    Criterion: equal bag size in BOTH pipelines (our UNI v1 tiling and the reproduced CLAM tiling) and equal slide-level
    ensemble probabilities (max abs difference < 1e-6 over the 23 UNI2-h blocks, < 1e-4 over the 6 UNI v1 blocks)."""
    ts, r101, r105 = D['ts'], D['r101'], D['r105']
    tsn = ts.drop_duplicates(['encoder', 'slide_id'])
    tsn = tsn.assign(patient=patient_of(tsn['slide_id']))
    ts_u = tsn[tsn['encoder'] == 'UNI'].set_index('patient')['n_patches']
    ts_h = tsn[tsn['encoder'] == 'UNI2-h'].set_index('patient')['n_patches']
    tsfile = D['man'].set_index('submitter_id')['file_size_bytes'].astype(float)
    dxu = r101[r101['cohort'] == 'cancer'].drop_duplicates('slide_id').set_index('slide_id')['n_patches']
    dxh = r105[(r105['cohort'] == 'DX') & (r105['feature_source'] == FS_REPRO)].drop_duplicates('slide_id').set_index('slide_id')['n_patches']

    def maxdiff(enc, dx_src, prot_filter=None):
        te = D['ts_ens'][D['ts_ens']['encoder'] == enc].copy()
        de = D['dx_ens'][(D['dx_ens']['encoder'] == enc) & (D['dx_ens']['dx_source'] == dx_src)].copy()
        if prot_filter:
            te, de = te[te['protocol'] == prot_filter], de[de['protocol'] == prot_filter]
        te['patient'], de['patient'] = patient_of(te['slide_id']), patient_of(de['slide_id'])
        m = de.merge(te.drop(columns=['slide_id']), on=['protocol', 'seed', 'exp', 'patient'], suffixes=('_dx', '_ts'))
        m = m[m['patient'].isin(set(ts_u.index))]
        m['d'] = np.abs(m[[c + '_dx' for c in PROB]].values - m[[c + '_ts' for c in PROB]].values).max(1)
        return m.groupby('slide_id')['d'].agg(['max', 'size'])
    mh, mu = maxdiff('UNI2-h', FS_REPRO), maxdiff('UNI', DX_UNI, 'v20_submitted')
    assert (mh['size'] == 23).all() and (mu['size'] == 6).all()
    rec = pd.DataFrame({'dx_slide': mh.index})
    rec['patient'] = patient_of(rec['dx_slide'])
    rec['ts_n_uni'] = rec['patient'].map(ts_u).values
    rec['dx_n_uni'] = dxu.reindex(rec['dx_slide']).values
    rec['ts_n_uni2h'] = rec['patient'].map(ts_h).values
    rec['dx_n_uni2h'] = dxh.reindex(rec['dx_slide']).values
    rec['maxdiff_uni2h_23blocks'] = mh['max'].reindex(rec['dx_slide']).values
    rec['maxdiff_uni_6blocks'] = mu['max'].reindex(rec['dx_slide']).values
    rec['same_n_uni'] = rec['ts_n_uni'] == rec['dx_n_uni']
    rec['same_n_uni2h'] = rec['ts_n_uni2h'] == rec['dx_n_uni2h']
    rec['duplicate'] = rec['same_n_uni'] & rec['same_n_uni2h'] & (rec['maxdiff_uni2h_23blocks'] < 1e-6) & (rec['maxdiff_uni_6blocks'] < 1e-4)
    dup = rec[rec['duplicate']]
    out = {'criterion': section_duplicates.__doc__.split('\n', 1)[1].strip().replace('\n   ', ''),
           'n_dx_slides_compared': int(len(rec)), 'n_same_bag_size_uni': int(rec['same_n_uni'].sum()),
           'n_same_bag_size_uni2h': int(rec['same_n_uni2h'].sum()),
           'n_uni2h_maxdiff_below_1e-3': int((rec['maxdiff_uni2h_23blocks'] < 1e-3).sum()),
           'n_uni_maxdiff_below_1e-4': int((rec['maxdiff_uni_6blocks'] < 1e-4).sum()),
           'note_uni_near_identical': ('UNI v1 near-identical probabilities without equal bag sizes come from saturated '
                                       'predictions on different images (bag sizes and UNI2-h probabilities differ)'),
           'duplicates': [{**{k: (v.item() if hasattr(v, 'item') else v) for k, v in r.items()},
                           'ts_file_gb': float(tsfile[r['patient']] / 1e9)} for _, r in dup.iterrows()],
           'ts_file_gb_rank_of_duplicate': [int((tsfile >= tsfile[p]).sum()) for p in dup['patient']]}
    D['dup_patients'] = set(dup['patient'])
    assert D['dup_patients'] == {'TCGA-XK-AAJU'}, D['dup_patients']   # the fills state ONE duplicate; re-check if this fails
    R['gate1b_duplicate_images'] = out
    print('[gate 1b] duplicate TS images:', out['duplicates'], '| same bag size UNI/UNI2-h:', out['n_same_bag_size_uni'],
          out['n_same_bag_size_uni2h'])
    save()


# ---------------------------------------------------------------- section 4: per-row analysis and consistency
def extra_row_stats(g):
    s = g['shift_expected'].values.astype(float)
    y = g['label'].values.astype(int)
    up = (g['ts_eisup'] > g['dx_eisup']).values
    down = (g['ts_eisup'] < g['dx_eisup']).values
    out = {'sd_shift_expected': float(np.std(s, ddof=1)),
           'n_shift_expected_pos': int((s > 0).sum()), 'n_shift_expected_neg': int((s < 0).sum()),
           'n_ts_higher_eisup': int(up.sum()), 'n_ts_lower_eisup': int(down.sum()),
           'n_same_eisup': int((~up & ~down).sum()),
           'frac_within1_eisup': float((np.abs(g['shift_eisup'].values) <= 1).mean()),
           'qwk_dx_vs_ts_eisup': qwk(g['dx_eisup'].values, g['ts_eisup'].values),
           'mean_dx_expected': float(g['dx_expected'].mean()), 'mean_ts_expected': float(g['ts_expected'].mean()),
           'signed_error_dx_eisup': float((g['dx_eisup'].values - y).mean()),
           'signed_error_ts_eisup': float((g['ts_eisup'].values - y).mean()),
           'signed_error_dx_argmax': float((g['dx_argmax'].values - y).mean()),
           'signed_error_ts_argmax': float((g['ts_argmax'].values - y).mean()),
           'n_dx_eisup_isup0': int((g['dx_eisup'] == 0).sum()), 'n_ts_eisup_isup0': int((g['ts_eisup'] == 0).sum()),
           'n_dx_argmax_isup0': int((g['dx_argmax'] == 0).sum()), 'n_ts_argmax_isup0': int((g['ts_argmax'] == 0).sum()),
           'mean_p0_dx': float(g['prob_0_dx'].mean()), 'mean_p0_ts': float(g['prob_0_ts'].mean()),
           'n_dx_eisup_isup5': int((g['dx_eisup'] == 5).sum()), 'n_ts_eisup_isup5': int((g['ts_eisup'] == 5).sum())}
    pl = {}
    for k in range(1, N):
        gk = g[g['label'] == k]
        pl[str(k)] = {'n': int(len(gk)), 'mean_shift_expected': float(gk['shift_expected'].mean()) if len(gk) else None,
                      'mean_dx_expected': float(gk['dx_expected'].mean()) if len(gk) else None,
                      'mean_ts_expected': float(gk['ts_expected'].mean()) if len(gk) else None}
    out['per_label'] = pl
    return out


def section_analysis(D):
    paired_all, summ_all, ts = D['paired'], D['summary'], D['ts']
    dup = D['dup_patients']
    # as run by the notebook (355 patients, unsnapped Wilcoxon): kept for the record
    R['rows_as_run'] = {row_key(r['encoder'], r['dx_source'], r['protocol'], r['seed'], r['exp']): {c: r[c] for c in SUMMARY_COLS}
                        for _, r in summ_all.iterrows()}
    # primary: the duplicate-image patient removed (its 'frozen' slide is a copy of its FFPE slide)
    paired = paired_all[~paired_all['patient'].isin(dup)].reset_index(drop=True)
    D['paired_primary'] = paired
    n_prim = 355 - len(dup)
    R['primary_cohort'] = {'n_patients': n_prim, 'excluded_patients': sorted(dup),
                           'reason': 'Tissue Slide image identical to the patient\'s Diagnostic Slide (gate 1b)'}
    rows = {}
    for key, g in paired.groupby(GROUP, sort=True):
        enc, dxs, tss, prot, seed, exp = key
        k = row_key(enc, dxs, prot, seed, exp)
        assert len(g) == n_prim
        rec = {'key': k}
        rec.update(dict(zip(GROUP, key)))
        rec.update(summary_row(g, snap=True))
        rec.update(extra_row_stats(g))
        rec['ci_excludes_zero'] = bool(rec['ci95_hi'] < 0 or rec['ci95_lo'] > 0)
        rec['direction'] = 'frozen lower' if rec['mean_shift_expected'] < 0 else 'frozen higher'
        rec['bag_size_insensitive_config'] = (enc, exp) in BAG_INSENSITIVE
        rows[k] = rec
    R['rows'] = rows
    # ---- bag sizes of the paired slides
    bs = {}
    tsb = ts.drop_duplicates(['encoder', 'slide_id'])
    tsb = tsb[~pd.Series(patient_of(tsb['slide_id'])).isin(dup).values]
    for enc in ('UNI', 'UNI2-h'):
        x = tsb[tsb['encoder'] == enc]['n_patches'].values
        bs[f'ts_{enc}'] = {'n': int(len(x)), 'median': float(np.median(x)), 'q25': q(x, .25), 'q75': q(x, .75),
                           'min': int(x.min()), 'max': int(x.max())}
    pats = set(paired['patient'])
    r101 = D['r101']
    dxu = r101[(r101['cohort'] == 'cancer') & (r101['aggregator'] == 'ABMIL') & (r101['fold'] == 0)][['slide_id', 'n_patches']]
    dxu = dxu[pd.Series(patient_of(dxu['slide_id'])).isin(pats).values]
    bs['dx_UNI_paired_patients_slides'] = {'n': int(len(dxu)), 'median': float(dxu['n_patches'].median()),
                                           'q25': q(dxu['n_patches'], .25), 'q75': q(dxu['n_patches'], .75)}
    r105 = D['r105']
    for src in (FS_REPRO, FS_ARCH):
        x = r105[(r105['cohort'] == 'DX') & (r105['feature_source'] == src)].drop_duplicates('slide_id')[['slide_id', 'n_patches']]
        x = x[pd.Series(patient_of(x['slide_id'])).isin(pats).values]
        bs[f'dx_UNI2-h_{src}_paired_patients_slides'] = {'n': int(len(x)), 'median': float(x['n_patches'].median()),
                                                          'q25': q(x['n_patches'], .25), 'q75': q(x['n_patches'], .75)}
    # per-patient ratio DX / TS (patient DX bag = mean over its DX slides)
    u_ts = tsb[tsb['encoder'] == 'UNI'].assign(patient=lambda d: patient_of(d['slide_id'])).set_index('patient')['n_patches']
    u_dx = dxu.assign(patient=lambda d: patient_of(d['slide_id'])).groupby('patient')['n_patches'].mean()
    ratio = (u_dx / u_ts.reindex(u_dx.index)).values
    bs['ratio_dx_over_ts_UNI_per_patient'] = {'median': float(np.median(ratio)), 'q25': q(ratio, .25), 'q75': q(ratio, .75),
                                              'n_ts_larger_than_dx': int((ratio < 1).sum())}
    R['bag_sizes'] = bs
    # ---- consistency
    c = {}
    allrows = list(rows.values())
    c['n_rows'] = len(allrows)
    c['n_rows_negative_mean'] = sum(r['mean_shift_expected'] < 0 for r in allrows)
    c['n_rows_ci_below_zero'] = sum(r['ci95_hi'] < 0 for r in allrows)
    c['n_rows_ci_above_zero'] = sum(r['ci95_lo'] > 0 for r in allrows)
    c['n_rows_ci_covers_zero'] = sum(r['ci95_lo'] <= 0 <= r['ci95_hi'] for r in allrows)
    c['n_rows_qwk_ts_below_dx_eisup'] = sum(r['qwk_ts_eisup'] < r['qwk_dx_eisup'] for r in allrows)
    c['n_rows_ts_more_isup0_than_dx_eisup'] = sum(r['n_ts_eisup_isup0'] > r['n_dx_eisup_isup0'] for r in allrows)
    c['n_rows_mean_p0_ts_above_dx'] = sum(r['mean_p0_ts'] > r['mean_p0_dx'] for r in allrows)
    fam = {}

    def famstats(sel, name):
        xs = [r for r in allrows if sel(r)]
        v = np.array([r['mean_shift_expected'] for r in xs])
        fam[name] = {'n_rows': len(xs), 'n_negative': int((v < 0).sum()), 'n_ci_below_zero': int(sum(r['ci95_hi'] < 0 for r in xs)),
                     'n_ci_above_zero': int(sum(r['ci95_lo'] > 0 for r in xs)), 'min_mean_shift': float(v.min()),
                     'max_mean_shift': float(v.max()), 'mean_of_mean_shifts': float(v.mean()),
                     'qwk_dx_eisup_range': [float(min(r['qwk_dx_eisup'] for r in xs)), float(max(r['qwk_dx_eisup'] for r in xs))],
                     'qwk_ts_eisup_range': [float(min(r['qwk_ts_eisup'] for r in xs)), float(max(r['qwk_ts_eisup'] for r in xs))],
                     'rows': sorted(f"{r['exp']}|{r['protocol']}|{r['seed']}: {r['mean_shift_expected']:+.3f} "
                                    f"[{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}]" for r in xs)}
    famstats(lambda r: r['encoder'] == 'UNI', 'UNI_submitted_seed42')
    famstats(lambda r: r['encoder'] == 'UNI2-h' and r['dx_source'] == FS_REPRO and r['protocol'] == 'nested', 'UNI2h_repro_nested')
    famstats(lambda r: r['encoder'] == 'UNI2-h' and r['dx_source'] == FS_REPRO and r['protocol'] == 'v20_submitted', 'UNI2h_repro_submitted')
    famstats(lambda r: r['encoder'] == 'UNI2-h' and r['dx_source'] == FS_ARCH and r['protocol'] == 'nested', 'UNI2h_archive_nested')
    famstats(lambda r: r['encoder'] == 'UNI2-h' and r['dx_source'] == FS_ARCH and r['protocol'] == 'v20_submitted', 'UNI2h_archive_submitted')
    famstats(lambda r: r['bag_size_insensitive_config'], 'bag_size_insensitive_configs')
    famstats(lambda r: not r['bag_size_insensitive_config'], 'bag_size_sensitive_configs')
    # primary checkpoint set of the manuscript for UNI2-h: submitted seed-42, ABMIL from nested seed 42; reproduced DX
    prim = {r['key'] for r in allrows if r['encoder'] == 'UNI2-h' and r['dx_source'] == FS_REPRO and
            ((r['protocol'] == 'v20_submitted') or (r['protocol'] == 'nested' and r['seed'] == 42 and r['exp'] == 'ABMIL_bestHP'))}
    assert len(prim) == 6
    c['uni2h_primary_set_keys'] = sorted(prim)
    famstats(lambda r: r['key'] in prim, 'UNI2h_primary_set_repro')
    c['families'] = fam
    # sign agreement over the three nested UNI2-h seeds, per configuration and DX source
    sa = {}
    for src in (FS_REPRO, FS_ARCH):
        for e in EXPS:
            v = [rows[row_key('UNI2-h', src, 'nested', s, e)] for s in (42, 43, 44)]
            ms = [r['mean_shift_expected'] for r in v]
            sa[f'{src}/{e}'] = {'mean_shifts': ms, 'signs_agree': bool(all(m < 0 for m in ms) or all(m > 0 for m in ms)),
                                'n_ci_below_zero': int(sum(r['ci95_hi'] < 0 for r in v)),
                                'n_ci_above_zero': int(sum(r['ci95_lo'] > 0 for r in v)),
                                'mean_over_seeds': float(np.mean(ms)), 'sd_over_seeds': float(np.std(ms, ddof=1))}
    c['uni2h_nested_seed_sign_agreement'] = sa
    c['uni2h_nested_n_configs_signs_agree'] = {src: int(sum(sa[f'{src}/{e}']['signs_agree'] for e in EXPS)) for src in (FS_REPRO, FS_ARCH)}
    # same-model contrast of the two UNI2-h DX sources (TS identical): archive minus reproduced shift
    dd = []
    for r in allrows:
        if r['encoder'] == 'UNI2-h' and r['dx_source'] == FS_ARCH:
            r2 = rows[row_key('UNI2-h', FS_REPRO, r['protocol'], r['seed'], r['exp'])]
            dd.append(r['mean_shift_expected'] - r2['mean_shift_expected'])
    c['uni2h_archive_minus_repro_shift'] = {'n': len(dd), 'mean': float(np.mean(dd)), 'min': float(np.min(dd)), 'max': float(np.max(dd))}
    R['consistency'] = c
    # ---- TS-only statistics for the nested UNI v1 models (no DX pairing yet; for later use only)
    tso = {}
    tsu = D['ts_ens'][(D['ts_ens']['encoder'] == 'UNI') & (D['ts_ens']['protocol'] == 'nested')]
    tsu = tsu[~pd.Series(patient_of(tsu['slide_id'])).isin(dup).values]
    for (seed, exp), g in tsu.groupby(['seed', 'exp']):
        P = g[PROB].values
        y = pd.Series(patient_of(g['slide_id'])).map(D['plabel']).values
        tso[f'{seed}/{exp}'] = {'n': int(len(g)), 'qwk_ts_eisup': qwk(y, decode_eisup(P)), 'mean_ts_expected': float(expected_isup(P).mean()),
                                'n_ts_eisup_isup0': int((decode_eisup(P) == 0).sum())}
    R['ts_only_uni_nested_no_dx_pairing_yet'] = tso
    print('[analysis] consistency:', {k: v for k, v in c.items() if k.startswith('n_')})
    for name, f in fam.items():
        print(f"  {name}: n={f['n_rows']} neg={f['n_negative']} ci<0={f['n_ci_below_zero']} ci>0={f['n_ci_above_zero']} "
              f"range [{f['min_mean_shift']:+.3f}, {f['max_mean_shift']:+.3f}]")
    print('[analysis] bag sizes:', {k: (v.get('median'), v.get('q25'), v.get('q75')) for k, v in bs.items()})
    save()


# ---------------------------------------------------------------- section 5: frozen benign vs frozen tumour (same preparation)
def section_benign_contrast(D):
    r101, r105, ts_ens, dx_ens, plabel = D['r101'], D['r105'], D['ts_ens'], D['dx_ens'], D['plabel']
    ben_lab = pd.read_csv(LABELS_BENIGN)
    ben_pat = set(patient_of(ben_lab['slide_id']))
    dup = D['dup_patients']
    tum_pat = set(patient_of(D['man']['slide_id'])) - dup
    out = {'benign_ts_slides': int(len(ben_lab)), 'benign_patients': len(ben_pat),
           'patients_with_benign_and_tumour_ts': len(ben_pat & tum_pat)}
    b1 = r101[r101['cohort'] == 'benign'].rename(columns={f'p{i}': f'prob_{i}' for i in range(N)}).copy()
    b1['exp'] = b1['aggregator'].astype(str) + '_bestHP'
    b1 = b1.assign(encoder='UNI', protocol='v20_submitted', seed=42)
    b2 = r105[(r105['cohort'] == 'TS') & (r105['feature_source'] == FS_REPRO)].copy()
    G4 = ['encoder', 'protocol', 'seed', 'exp']
    ben_ens = pd.concat([ensemble(b1, G4), ensemble(b2, G4)], ignore_index=True)
    assert ben_ens.groupby(G4)['slide_id'].nunique().eq(118).all()
    res = {}
    for key, gb in ben_ens.groupby(G4):
        enc, prot, seed, exp = key
        gt = ts_ens[(ts_ens['encoder'] == enc) & (ts_ens['protocol'] == prot) & (ts_ens['seed'] == seed) & (ts_ens['exp'] == exp)]
        gt = gt[pd.Series(patient_of(gt['slide_id'])).isin(tum_pat).values]
        dxs = DX_UNI if enc == 'UNI' else FS_REPRO
        gd = dx_ens[(dx_ens['encoder'] == enc) & (dx_ens['dx_source'] == dxs) & (dx_ens['protocol'] == prot) &
                    (dx_ens['seed'] == seed) & (dx_ens['exp'] == exp)]
        if len(gt) == 0 or len(gd) == 0:
            continue
        assert len(gt) == len(tum_pat) and len(gd) == 426
        pb, pt, pd_ = gb[PROB].values, gt[PROB].values, gd[PROB].values
        gd_pat = gd[pd.Series(patient_of(gd['slide_id'])).isin(tum_pat).values]

        def auc(pos, neg):
            yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            return float(roc_auc_score(yy, np.r_[pos[:, 0], neg[:, 0]]))
        rec = {'n_benign_ts': len(pb), 'n_tumour_ts': len(pt), 'n_dx_slides': len(pd_),
               'auroc_p0_benignTS_vs_tumourTS': auc(pb, pt),
               'auroc_p0_benignTS_vs_DX426': auc(pb, pd_),
               'auroc_p0_benignTS_vs_DX_slides_of_355': auc(pb, gd_pat[PROB].values),
               'n_isup0_R2_benign_ts': int((decode_eisup(pb) == 0).sum()), 'n_isup0_R2_tumour_ts': int((decode_eisup(pt) == 0).sum()),
               'n_isup0_R2_dx426': int((decode_eisup(pd_) == 0).sum()),
               'mean_expected_benign_ts': float(expected_isup(pb).mean()), 'mean_expected_tumour_ts': float(expected_isup(pt).mean()),
               'mean_expected_dx426': float(expected_isup(pd_).mean()),
               'mean_p0_benign_ts': float(pb[:, 0].mean()), 'mean_p0_tumour_ts': float(pt[:, 0].mean()), 'mean_p0_dx426': float(pd_[:, 0].mean())}
        # within-patient: benign TS vs tumour TS of the same patient (both frozen)
        both = sorted(ben_pat & tum_pat)
        rec['within_patient_n'] = len(both)
        if both:
            bmap = gb.assign(patient=patient_of(gb['slide_id'])).groupby('patient')[PROB].mean()
            tmap = gt.assign(patient=patient_of(gt['slide_id'])).groupby('patient')[PROB].mean()
            eb, et = expected_isup(bmap.loc[both].values), expected_isup(tmap.loc[both].values)
            rec['within_patient_mean_expected_tumour_minus_benign'] = float((et - eb).mean())
            rec['within_patient_frac_tumour_higher'] = float((et > eb).mean())
            rec['within_patient_auroc_p0_benign_vs_tumour'] = float(roc_auc_score(
                np.r_[np.ones(len(both)), np.zeros(len(both))], np.r_[bmap.loc[both, 'prob_0'].values, tmap.loc[both, 'prob_0'].values]))
        res[row_key(enc, dxs, prot, seed, exp)] = rec
    out['rows'] = res
    a = np.array([v['auroc_p0_benignTS_vs_tumourTS'] for v in res.values()])
    b = np.array([v['auroc_p0_benignTS_vs_DX_slides_of_355'] for v in res.values()])
    out['auroc_tumourTS_range'] = [float(a.min()), float(a.max())]
    out['auroc_dx355_range'] = [float(b.min()), float(b.max())]
    out['n_rows_auroc_tumourTS_lower_than_dx'] = int((a < b).sum())
    out['n_rows'] = len(res)
    R['frozen_benign_vs_frozen_tumour'] = out
    k = row_key('UNI', DX_UNI, 'v20_submitted', 42, 'RetNet_bestHP')
    print('[benign contrast] RetNet UNI v1:', res[k])
    print('[benign contrast] AUROC benign TS vs tumour TS range', out['auroc_tumourTS_range'], ' vs DX', out['auroc_dx355_range'])
    save()


# ---------------------------------------------------------------- section 6/7: bag-size-matched DX (subsampled) vs TS
def matched_rows(dx_bag_pat, dx_full_pat, ts_pat, ts_np, plabel, label):
    """dx_bag_pat: dict size -> DataFrame(patient, PROB) ; returns stats for nearest-size and fixed-2048 matching."""
    pats = sorted(set(ts_pat.index) & set(ts_np))
    ets = expected_isup(ts_pat.loc[pats].values)
    efull = expected_isup(dx_full_pat.loc[pats].values)
    out = {}
    nearest = {p: nearest_size(ts_np[p]) for p in pats}
    out['nearest_size_counts'] = {int(k): int(v) for k, v in pd.Series(list(nearest.values())).value_counts().sort_index().items()}
    for mode in ('nearest', '2048'):
        em = np.array([expected_isup(dx_bag_pat[nearest[p] if mode == 'nearest' else 2048].loc[[p]].values)[0] for p in pats])
        s = ets - em
        lo, hi = bootstrap_mean_ci(s)
        y = np.array([plabel[p] for p in pats])
        dm = np.clip(np.round(em).astype(int), 0, N - 1)
        out[mode] = {'n_patients': len(pats), 'mean_shift_expected': float(s.mean()), 'ci95_lo': lo, 'ci95_hi': hi,
                     'median_shift_expected': float(np.median(s)), 'wilcoxon_p': wilcox_p(s, True),
                     'mean_dx_full_minus_dx_matched': float((efull - em).mean()),
                     'mean_dx_matched_expected': float(em.mean()), 'mean_ts_expected': float(ets.mean()),
                     'mean_dx_full_expected': float(efull.mean()),
                     'qwk_dx_matched_eisup': qwk(y, dm), 'signed_error_dx_matched_eisup': float((dm - y).mean())}
    out['full_bag_mean_shift_expected'] = float((ets - efull).mean())
    out['label'] = label
    return out


def section_bag_uni(D):
    ts_ens, dx_ens, plabel, ts = D['ts_ens'], D['dx_ens'], D['plabel'], D['ts']
    tsb = ts[ts['encoder'] == 'UNI'].drop_duplicates('slide_id')
    ts_np = {p: n for p, n in zip(patient_of(tsb['slide_id']), tsb['n_patches']) if p not in D['dup_patients']}
    pats355 = set(ts_np)
    res, checks = {}, {}
    bag_dir = R101 / 'bag_subsampling'
    t0 = time.time()
    for exp in EXPS:
        per_size = {}
        for size in SIZES + ['full']:
            frames = []
            for d in range(5):
                f = bag_dir / f'{exp}_K{size}_draw{d}.csv'
                cols = ['slide_id', 'cohort', 'n_patches', 'n_used', 'draw'] + PROB
                if exp == 'RetNet_bestHP' and size == 2048 and d == 0:
                    cols = None
                df = pd.read_csv(f, usecols=cols)
                if cols is None:      # verify prob_k = mean of the five fold columns
                    fold_mean = np.stack([df[[f'f{k}_prob_{i}' for i in range(N)]].values for k in range(5)]).mean(0)
                    checks['prob_equals_fold_mean_max_abs_diff'] = float(np.abs(fold_mean - df[PROB].values).max())
                    assert checks['prob_equals_fold_mean_max_abs_diff'] < 1e-6
                df = df[df['cohort'] == 'cancer']
                assert len(df) == 426 and df['slide_id'].is_unique
                if size != 'full':
                    assert (df['n_used'] == np.minimum(df['n_patches'], size)).all()
                frames.append(df[['slide_id'] + PROB])
            m = pd.concat(frames).groupby('slide_id')[PROB].mean()
            per_size[size] = m
        # full-bag check against the R1_01 per-fold ensemble used in the pairing
        ref = dx_ens[(dx_ens['encoder'] == 'UNI') & (dx_ens['exp'] == exp)].set_index('slide_id')[PROB]
        checks[f'{exp}_full_vs_R1_01_max_abs_diff'] = float(np.abs(per_size['full'].loc[ref.index].values - ref.values).max())
        pat = {}
        for size, m in per_size.items():
            mm = m.reset_index()
            mm['patient'] = patient_of(mm['slide_id'])
            pat[size] = mm[mm['patient'].isin(pats355)].groupby('patient')[PROB].mean()
        tsp = ts_ens[(ts_ens['encoder'] == 'UNI') & (ts_ens['protocol'] == 'v20_submitted') & (ts_ens['exp'] == exp)].copy()
        tsp['patient'] = patient_of(tsp['slide_id'])
        tsp = tsp.groupby('patient')[PROB].mean()
        # full bag via the R1_01 per-fold ensemble (identical to the pairing)
        dxp = D['dx_pat']
        dfull = dxp[(dxp['encoder'] == 'UNI') & (dxp['exp'] == exp)].set_index('patient')[PROB]
        res[row_key('UNI', DX_UNI, 'v20_submitted', 42, exp)] = matched_rows(pat, dfull, tsp, ts_np, plabel, exp)
        print(f'[bag UNI] {exp}: full {res[row_key("UNI", DX_UNI, "v20_submitted", 42, exp)]["full_bag_mean_shift_expected"]:+.3f} '
              f'nearest {res[row_key("UNI", DX_UNI, "v20_submitted", 42, exp)]["nearest"]["mean_shift_expected"]:+.3f} '
              f'({time.time() - t0:.0f}s)')
    assert max(v for k, v in checks.items() if k.endswith('R1_01_max_abs_diff')) < 1e-6, checks
    R['bag_matched_uni'] = {'rule': ('DX bag of each patient subsampled at inference to the power-of-two size (128-4,096) '
                                     'nearest in log2 to the patient\'s frozen-slide bag (UNI v1 patches), probabilities '
                                     'averaged over the five draws; second rule: every DX bag at 2,048 patches'),
                            'checks': checks, 'rows': res}
    save()


def section_bag_uni2h(D):
    ts_ens, plabel, ts = D['ts_ens'], D['plabel'], D['ts']
    tsb = ts[ts['encoder'] == 'UNI2-h'].drop_duplicates('slide_id')
    ts_np = {p: n for p, n in zip(patient_of(tsb['slide_id']), tsb['n_patches']) if p not in D['dup_patients']}
    pats355 = set(ts_np)
    path = R105 / 'bag_subsampling' / 'bag_probs__reproduced_clam_pipeline__DX.csv'
    R.setdefault('meta', {}).setdefault('inputs', {})[str(path.relative_to(DRIVE)).replace('\\', '/')] = file_meta(path, sha=False)
    gk = ['protocol', 'seed', 'exp', 'slide_id', 'target_n']
    sums, t0, nrows = [], time.time(), 0
    for ch in pd.read_csv(path, usecols=gk + PROB, chunksize=400000, dtype={'target_n': str}):
        nrows += len(ch)
        ch = ch[pd.Series(patient_of(ch['slide_id'])).isin(pats355).values]
        assert np.isfinite(ch[PROB].values).all()
        a = ch.groupby(gk)[PROB].sum()
        a['n'] = ch.groupby(gk).size()
        sums.append(a)
        print(f'  [bag UNI2-h] {nrows:,} rows read ({time.time() - t0:.0f}s)', flush=True)
    tot = pd.concat(sums).groupby(level=list(range(len(gk)))).sum()
    cnt = tot['n']
    tot = tot[PROB].div(cnt, axis=0)
    info = {'rows_read': nrows, 'count_per_group_values': sorted(int(v) for v in cnt.unique())}
    tot = tot.reset_index()
    tot['patient'] = patient_of(tot['slide_id'])
    res = {}
    dxp = D['dx_pat']
    for (prot, seed, exp), g in tot.groupby(['protocol', 'seed', 'exp']):
        pat = {}
        for size in SIZES + ['full']:
            gs = g[g['target_n'] == str(size)]
            pat[size] = gs.groupby('patient')[PROB].mean()
        dfull = dxp[(dxp['encoder'] == 'UNI2-h') & (dxp['dx_source'] == FS_REPRO) & (dxp['protocol'] == prot) &
                    (dxp['seed'] == seed) & (dxp['exp'] == exp)].set_index('patient')[PROB]
        common = sorted(set(pat['full'].index) & set(dfull.index))
        assert len(common) == len(pats355), (prot, seed, exp, len(common))
        info[f'{prot}/{seed}/{exp}_full_vs_R1_05_max_abs_diff'] = float(np.abs(pat['full'].loc[common].values -
                                                                               dfull.loc[common].values).max())
        tsp = ts_ens[(ts_ens['encoder'] == 'UNI2-h') & (ts_ens['protocol'] == prot) & (ts_ens['seed'] == seed) & (ts_ens['exp'] == exp)].copy()
        tsp['patient'] = patient_of(tsp['slide_id'])
        tsp = tsp.groupby('patient')[PROB].mean()
        res[row_key('UNI2-h', FS_REPRO, prot, seed, exp)] = matched_rows(pat, dfull, tsp, ts_np, plabel, exp)
    assert len(res) == 23
    R['bag_matched_uni2h_repro'] = {'rule': R['bag_matched_uni']['rule'].replace('UNI v1 patches', 'UNI2-h reproduced-pipeline patches'),
                                    'checks': info, 'rows': res}
    for k, v in res.items():
        print(f"[bag UNI2-h] {k}: full {v['full_bag_mean_shift_expected']:+.3f} nearest {v['nearest']['mean_shift_expected']:+.3f}")
    save()


def section_bag_summary():
    out = {}
    for name in ('bag_matched_uni', 'bag_matched_uni2h_repro'):
        if name not in R:
            continue
        rows = R[name]['rows']
        for mode in ('nearest', '2048'):
            v = np.array([r[mode]['mean_shift_expected'] for r in rows.values()])
            out[f'{name}/{mode}'] = {'n_rows': len(v), 'n_negative': int((v < 0).sum()),
                                     'n_ci_below_zero': int(sum(r[mode]['ci95_hi'] < 0 for r in rows.values())),
                                     'n_ci_above_zero': int(sum(r[mode]['ci95_lo'] > 0 for r in rows.values())),
                                     'min': float(v.min()), 'max': float(v.max()), 'mean': float(v.mean())}
        f = np.array([r['full_bag_mean_shift_expected'] for r in rows.values()])
        out[f'{name}/full'] = {'n_rows': len(f), 'n_negative': int((f < 0).sum()), 'min': float(f.min()), 'max': float(f.max()),
                               'mean': float(f.mean())}
    if 'bag_matched_uni2h_repro' in R:
        rows = R['bag_matched_uni2h_repro']['rows']
        per = {}
        for e in EXPS:
            v = [rows[row_key('UNI2-h', FS_REPRO, 'nested', s, e)] for s in (42, 43, 44)]
            nm = [r['nearest']['mean_shift_expected'] for r in v]
            per[e] = {'full': [r['full_bag_mean_shift_expected'] for r in v], 'nearest': nm,
                      'nearest_mean_over_seeds': float(np.mean(nm)), 'nearest_sd_over_seeds': float(np.std(nm, ddof=1)),
                      'nearest_signs_agree': bool(all(x < 0 for x in nm) or all(x > 0 for x in nm)),
                      'nearest_ci_below_zero': int(sum(r['nearest']['ci95_hi'] < 0 for r in v)),
                      'nearest_ci_above_zero': int(sum(r['nearest']['ci95_lo'] > 0 for r in v))}
        out['uni2h_nested_per_config'] = per
        for fam, keys in (('uni2h_primary_set', R['consistency']['uni2h_primary_set_keys']),
                          ('uni2h_nested', [k for k in rows if '/nested/' in k]),
                          ('uni2h_submitted', [k for k in rows if '/v20_submitted/' in k])):
            v = [rows[k] for k in keys]
            a = np.array([r['nearest']['mean_shift_expected'] for r in v])
            out[f'{fam}/nearest'] = {'n_rows': len(v), 'n_negative': int((a < 0).sum()), 'min': float(a.min()), 'max': float(a.max()),
                                     'mean': float(a.mean()), 'n_ci_below_zero': int(sum(r['nearest']['ci95_hi'] < 0 for r in v)),
                                     'n_ci_above_zero': int(sum(r['nearest']['ci95_lo'] > 0 for r in v))}
    R['bag_matched_summary'] = out
    print('[bag summary]', json.dumps(to_py(out), indent=0)[:2000])
    save()


# ---------------------------------------------------------------- section 8: rendered tables (numbers read from R only)
AGG_LABEL = {'ABMIL': 'ABMIL', 'DualBranch': 'DualBranch', 'SpatialMult': 'SpatialMult', 'SpatialAdd': 'SpatialAdd',
             'RetNet': 'RetNet', 'SpatialMultRetNet': 'SpatialMultRetNet'}


def _sh(x, nd=2):
    return f'{x:+.{nd}f}'


def _ci_tex(m, lo, hi, nd=2):
    return f'${_sh(m, nd)}$ [${_sh(lo, nd)}$, ${_sh(hi, nd)}$]'


def _ci_md(m, lo, hi, nd=3):
    return f'{_sh(m, nd)} [{_sh(lo, nd)}, {_sh(hi, nd)}]'.replace('-', '−')


def _p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def uni2h_primary_key(agg):
    return row_key('UNI2-h', FS_REPRO, 'nested' if agg == 'ABMIL' else 'v20_submitted', 42, f'{agg}_bestHP')


def section_render():
    rows, bu, bh = R['rows'], R['bag_matched_uni']['rows'], R['bag_matched_uni2h_repro']['rows']
    n = R['primary_cohort']['n_patients']
    # ---- main-text table
    L = ['% SOURCE: revision_R1/analysis/r1_07_frozen_tumour.py -> r1_07_results.json: rows[<key>].{mean_shift_expected,ci95_lo,ci95_hi,',
         '% qwk_dx_eisup,qwk_ts_eisup}; bag_matched_uni.rows[<key>].nearest and bag_matched_uni2h_repro.rows[<key>].nearest',
         '% (mean_shift_expected, ci95_lo, ci95_hi). Keys: UNI/R1_01_uni_v1/v20_submitted/42/<agg>_bestHP;',
         '% UNI2-h/reproduced_clam_pipeline/v20_submitted/42/<agg>_bestHP (ABMIL: .../nested/42/ABMIL_bestHP).',
         '\\begin{table}[!tbp]', '\\centering',
         ('\\caption{Preparation control: frozen primary-tumour Tissue Slides against the FFPE Diagnostic Slides of the same '
          f'{n} TCGA-PRAD patients (five-fold ensembles, patient level). Shift: frozen minus FFPE expected ISUP grade '
          '($T = 1$), mean over patients with percentile bootstrap 95\\% CI (10,000 patient resamples); negative values mean '
          'that the frozen slide is graded lower. Full bags: all patches of both slides. Bag-matched: each FFPE bag subsampled '
          'at inference to the power-of-two size (128--4,096 patches) closest to the patient\'s frozen bag, mean over five '
          'draws. QWK: agreement of the FFPE and of the frozen prediction with the case-level grade (rule R2). UNI~v1: '
          'seed-42 checkpoints, our pipeline on both slides. UNI2-h: primary checkpoint set (seed-42 checkpoints of the '
          'submitted protocol; ABMIL from the nested seed-42 run), reproduced-pipeline features on both slides.}'),
         '\\label{tab:frozen-control}', '\\small',
         '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lcccccc@{}}', '\\toprule',
         ' & \\multicolumn{3}{c}{UNI~v1} & \\multicolumn{3}{c}{UNI2-h} \\\\',
         '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
         'Aggregator & Shift, full bags & Shift, bag-matched & QWK FFPE / frozen & Shift, full bags & Shift, bag-matched & QWK FFPE / frozen \\\\',
         '\\midrule']
    for agg in AGGS:
        ku, kh = row_key('UNI', DX_UNI, 'v20_submitted', 42, f'{agg}_bestHP'), uni2h_primary_key(agg)
        ru, rh = rows[ku], rows[kh]
        mu, mh = bu[ku]['nearest'], bh[kh]['nearest']
        L.append(f"{AGG_LABEL[agg]} & {_ci_tex(ru['mean_shift_expected'], ru['ci95_lo'], ru['ci95_hi'])} & "
                 f"{_ci_tex(mu['mean_shift_expected'], mu['ci95_lo'], mu['ci95_hi'])} & "
                 f"{ru['qwk_dx_eisup']:.2f} / {ru['qwk_ts_eisup']:.2f} & "
                 f"{_ci_tex(rh['mean_shift_expected'], rh['ci95_lo'], rh['ci95_hi'])} & "
                 f"{_ci_tex(mh['mean_shift_expected'], mh['ci95_lo'], mh['ci95_hi'])} & "
                 f"{rh['qwk_dx_eisup']:.2f} / {rh['qwk_ts_eisup']:.2f} \\\\")
    L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    # ---- supplementary table (all 52 rows)
    S = ['| Encoder | FFPE features | Checkpoints | Aggregator | Shift, full bags [95% CI] | Wilcoxon *p* | Same grade (R2) | '
         'QWK FFPE | QWK frozen | Shift, bag-matched [95% CI] |',
         '|---|---|---|---|---|---|---|---|---|---|']
    order = []
    for agg in AGGS:
        order.append(row_key('UNI', DX_UNI, 'v20_submitted', 42, f'{agg}_bestHP'))
    for src in (FS_REPRO, FS_ARCH):
        for prot, seed in (('v20_submitted', 42), ('nested', 42), ('nested', 43), ('nested', 44)):
            for agg in AGGS:
                k = row_key('UNI2-h', src, prot, seed, f'{agg}_bestHP')
                if k in rows:
                    order.append(k)
    assert len(order) == 52 and len(set(order)) == 52
    src_name = {DX_UNI: 'ours', FS_REPRO: 'reproduced', FS_ARCH: 'provider archive'}
    for k in order:
        r = rows[k]
        b = (bu.get(k) or bh.get(k) or {}).get('nearest')
        ck = 'seed 42, submitted' if r['protocol'] == 'v20_submitted' else f"seed {r['seed']}, nested"
        S.append(f"| {'UNI v1' if r['encoder'] == 'UNI' else 'UNI2-h'} | {src_name[r['dx_source']]} | {ck} | "
                 f"{r['exp'].replace('_bestHP', '')} | {_ci_md(r['mean_shift_expected'], r['ci95_lo'], r['ci95_hi'])} | "
                 f"{_p(r['wilcoxon_p'])} | {100 * r['frac_same_label_eisup']:.1f}% | {r['qwk_dx_eisup']:.3f} | "
                 f"{r['qwk_ts_eisup']:.3f} | "
                 f"{_ci_md(b['mean_shift_expected'], b['ci95_lo'], b['ci95_hi']) if b else 'n/a'} |")
    R['rendered'] = {'main_table_tex': '\n'.join(L), 'supp_table_md': '\n'.join(S)}
    save()
    print('[render] main table + supplementary table written to the JSON (key rendered)')


# ---------------------------------------------------------------- section 9: numbers and qualifiers used by the fills (asserted)
def section_fill_numbers():
    rows, bu, bh = R['rows'], R['bag_matched_uni']['rows'], R['bag_matched_uni2h_repro']['rows']
    fb = R['frozen_benign_vs_frozen_tumour']['rows']
    F = {}
    uk = [row_key('UNI', DX_UNI, 'v20_submitted', 42, f'{a}_bestHP') for a in AGGS]
    hk = [uni2h_primary_key(a) for a in AGGS]
    nk = {a: [row_key('UNI2-h', FS_REPRO, 'nested', s, f'{a}_bestHP') for s in (42, 43, 44)] for a in AGGS}

    def rng(vals):
        return [float(min(vals)), float(max(vals))]

    def arg(keys, f, which):
        v = [f(k) for k in keys]
        i = int(np.argmin(v) if which == 'min' else np.argmax(v))
        return keys[i].split('/')[-1].replace('_bestHP', '')
    F['n_patients'] = R['primary_cohort']['n_patients']
    F['n_manifest_slides'] = R['gate1_manifest']['n_slides']
    F['n_labelled_patients'] = R['gate3_labels']['labels_csv_patients']
    F['n_labelled_without_tumour_ts'] = R['gate1_manifest']['labelled_patients_without_tumour_ts']
    F['n_duplicates'] = len(R['primary_cohort']['excluded_patients'])
    assert F['n_patients'] == F['n_manifest_slides'] - F['n_duplicates'] == 354 and F['n_duplicates'] == 1
    F['gdc_n_hits'] = R['gate1_manifest']['gdc_n_hits']
    # bag sizes
    F['ts_bag_median_uni'] = R['bag_sizes']['ts_UNI']['median']
    F['dx_bag_median_uni_paired_slides'] = R['bag_sizes']['dx_UNI_paired_patients_slides']['median']
    F['ratio_dx_over_ts_uni_median'] = R['bag_sizes']['ratio_dx_over_ts_UNI_per_patient']['median']
    F['n_patients_ts_bag_larger_than_dx'] = R['bag_sizes']['ratio_dx_over_ts_UNI_per_patient']['n_ts_larger_than_dx']
    # UNI v1, full bags
    fu = [rows[k]['mean_shift_expected'] for k in uk]
    F['uni_full_all_negative'] = bool(all(x < 0 for x in fu))
    assert F['uni_full_all_negative']
    F['uni_full_range'] = rng(fu)
    F['uni_full_min_config'] = arg(uk, lambda k: rows[k]['mean_shift_expected'], 'min')
    F['uni_full_max_config'] = arg(uk, lambda k: rows[k]['mean_shift_expected'], 'max')
    F['uni_full_n_ci_below_zero'] = int(sum(rows[k]['ci95_hi'] < 0 for k in uk))
    # UNI v1, bag-matched
    mu = [bu[k]['nearest']['mean_shift_expected'] for k in uk]
    F['uni_matched_range'] = rng(mu)
    F['uni_matched_min_config'] = arg(uk, lambda k: bu[k]['nearest']['mean_shift_expected'], 'min')
    F['uni_matched_max_config'] = arg(uk, lambda k: bu[k]['nearest']['mean_shift_expected'], 'max')
    F['uni_matched_configs_ci_excludes_zero'] = [k.split('/')[-1].replace('_bestHP', '') for k in uk
                                                 if bu[k]['nearest']['ci95_hi'] < 0 or bu[k]['nearest']['ci95_lo'] > 0]
    F['uni_matched_mean_of_configs'] = float(np.mean(mu))
    F['uni_bag_component_range'] = rng([bu[k]['nearest']['mean_dx_full_minus_dx_matched'] for k in uk])
    # UNI v1 accuracy and agreement
    F['uni_qwk_ts_range'] = rng([rows[k]['qwk_ts_eisup'] for k in uk])
    F['uni_qwk_dx_full_range'] = rng([rows[k]['qwk_dx_eisup'] for k in uk])
    F['uni_qwk_dx_matched_range'] = rng([bu[k]['nearest']['qwk_dx_matched_eisup'] for k in uk])
    F['uni_n_ts_qwk_below_dx_matched'] = int(sum(rows[k]['qwk_ts_eisup'] < bu[k]['nearest']['qwk_dx_matched_eisup'] for k in uk))
    F['uni_qwk_gap_matched_minus_ts_range'] = rng([bu[k]['nearest']['qwk_dx_matched_eisup'] - rows[k]['qwk_ts_eisup'] for k in uk])
    F['uni_same_grade_r2_range'] = rng([rows[k]['frac_same_label_eisup'] for k in uk])
    F['uni_within_one_r2_range'] = rng([rows[k]['frac_within1_eisup'] for k in uk])
    F['uni_mean_abs_shift_range'] = rng([rows[k]['mean_abs_shift_expected'] for k in uk])
    # UNI2-h primary set
    fh = [rows[k]['mean_shift_expected'] for k in hk]
    mh = [bh[k]['nearest']['mean_shift_expected'] for k in hk]
    F['uni2h_primary_full_range'] = rng(fh)
    F['uni2h_primary_full_n_negative'] = int(sum(x < 0 for x in fh))
    F['uni2h_primary_matched_range'] = rng(mh)
    hk_na = hk[1:]
    assert hk[0].endswith('ABMIL_bestHP')
    mh_na = [bh[k]['nearest']['mean_shift_expected'] for k in hk_na]
    F['uni2h_primary_matched_nonabmil_all_positive'] = bool(all(x > 0 for x in mh_na))
    assert F['uni2h_primary_matched_nonabmil_all_positive']
    F['uni2h_primary_matched_nonabmil_range'] = rng(mh_na)
    F['uni2h_primary_matched_nonabmil_n_ci_above_zero'] = int(sum(bh[k]['nearest']['ci95_lo'] > 0 for k in hk_na))
    F['uni2h_primary_matched_abmil'] = bh[hk[0]]['nearest']['mean_shift_expected']
    F['uni2h_primary_qwk_ts_range'] = rng([rows[k]['qwk_ts_eisup'] for k in hk])
    F['uni2h_primary_qwk_dx_full_range'] = rng([rows[k]['qwk_dx_eisup'] for k in hk])
    F['uni2h_primary_qwk_dx_matched_range'] = rng([bh[k]['nearest']['qwk_dx_matched_eisup'] for k in hk])
    F['uni2h_primary_n_ts_qwk_below_dx_matched'] = int(sum(rows[k]['qwk_ts_eisup'] < bh[k]['nearest']['qwk_dx_matched_eisup'] for k in hk))
    # UNI2-h nested, three seeds
    na = [k for a in AGGS[1:] for k in nk[a]]
    mn = [bh[k]['nearest']['mean_shift_expected'] for k in na]
    F['uni2h_nested_matched_nonabmil_n_positive'] = int(sum(x > 0 for x in mn))
    F['uni2h_nested_matched_nonabmil_n'] = len(mn)
    F['uni2h_nested_matched_nonabmil_n_ci_above_zero'] = int(sum(bh[k]['nearest']['ci95_lo'] > 0 for k in na))
    F['uni2h_nested_matched_nonabmil_range'] = rng(mn)
    assert F['uni2h_nested_matched_nonabmil_n_positive'] == F['uni2h_nested_matched_nonabmil_n'] == 15
    F['uni2h_nested_matched_abmil_by_seed'] = [bh[k]['nearest']['mean_shift_expected'] for k in nk['ABMIL']]
    F['uni2h_nested_full_configs_sign_agree'] = [a for a in AGGS if R['consistency']['uni2h_nested_seed_sign_agreement'][f'{FS_REPRO}/{a}_bestHP']['signs_agree']]
    fnest = [rows[k]['mean_shift_expected'] for a in AGGS for k in nk[a]]
    F['uni2h_nested_full_n_negative'] = int(sum(x < 0 for x in fnest))
    F['uni2h_nested_full_range'] = rng(fnest)
    allh = list(bh)
    F['uni2h_repro_matched_n_positive'] = int(sum(bh[k]['nearest']['mean_shift_expected'] > 0 for k in allh))
    F['uni2h_repro_matched_n_ci_above_zero'] = int(sum(bh[k]['nearest']['ci95_lo'] > 0 for k in allh))
    F['uni2h_repro_matched_n'] = len(allh)
    F['uni2h_repro_full_n_negative'] = int(sum(rows[k]['mean_shift_expected'] < 0 for k in allh))
    # provider-archive DX sensitivity (TS features still from the reproduced pipeline)
    ak = [k for k in rows if '/provider_trident_archive/' in k]
    F['uni2h_archive_full_range'] = rng([rows[k]['mean_shift_expected'] for k in ak])
    F['uni2h_archive_full_n_positive'] = int(sum(rows[k]['mean_shift_expected'] > 0 for k in ak))
    F['uni2h_archive_n'] = len(ak)
    F['uni2h_archive_minus_repro_mean'] = R['consistency']['uni2h_archive_minus_repro_shift']['mean']
    # ISUP 0 decodes and benign contrast
    F['ts_isup0_r2_max_over_rows'] = int(max(r['n_ts_eisup_isup0'] for r in rows.values()))
    F['dx_isup0_r2_range_over_rows'] = [int(min(r['n_dx_eisup_isup0'] for r in rows.values())), int(max(r['n_dx_eisup_isup0'] for r in rows.values()))]
    assert F['ts_isup0_r2_max_over_rows'] == 0
    F['n_rows_qwk_ts_below_dx_full'] = int(sum(r['qwk_ts_eisup'] < r['qwk_dx_eisup'] for r in rows.values()))
    F['n_rows'] = len(rows)
    F['uni_auroc_benign_vs_frozen_tumour_range'] = rng([fb[k]['auroc_p0_benignTS_vs_tumourTS'] for k in uk])
    F['uni_auroc_benign_vs_ffpe_range'] = rng([fb[k]['auroc_p0_benignTS_vs_DX_slides_of_355'] for k in uk])
    F['uni_auroc_frozen_minus_ffpe_range'] = rng([fb[k]['auroc_p0_benignTS_vs_tumourTS'] - fb[k]['auroc_p0_benignTS_vs_DX_slides_of_355'] for k in uk])
    hkeys_all = [k for k in fb if k.startswith('UNI2-h/')]
    F['uni2h_n_rows_auroc_frozen_below_ffpe'] = int(sum(fb[k]['auroc_p0_benignTS_vs_tumourTS'] < fb[k]['auroc_p0_benignTS_vs_DX_slides_of_355'] for k in hkeys_all))
    F['uni2h_n_rows_auroc'] = len(hkeys_all)
    F['uni2h_primary_auroc_frozen_minus_ffpe_range'] = rng([fb[k]['auroc_p0_benignTS_vs_tumourTS'] - fb[k]['auroc_p0_benignTS_vs_DX_slides_of_355'] for k in hk])
    F['uni2h_benign_isup0_r2_range'] = [int(min(fb[k]['n_isup0_R2_benign_ts'] for k in hkeys_all)), int(max(fb[k]['n_isup0_R2_benign_ts'] for k in hkeys_all))]
    F['uni2h_primary_benign_isup0_r2_range'] = [int(min(fb[k]['n_isup0_R2_benign_ts'] for k in hk)), int(max(fb[k]['n_isup0_R2_benign_ts'] for k in hk))]
    F['uni_benign_isup0_r2_range'] = [int(min(fb[k]['n_isup0_R2_benign_ts'] for k in uk)), int(max(fb[k]['n_isup0_R2_benign_ts'] for k in uk))]
    F['uni2h_primary_matched_nonabmil_min_config'] = arg(hk_na, lambda k: bh[k]['nearest']['mean_shift_expected'], 'min')
    F['uni2h_primary_matched_nonabmil_max_config'] = arg(hk_na, lambda k: bh[k]['nearest']['mean_shift_expected'], 'max')
    F['uni2h_primary_full_min_configs'] = [k.split('/')[-1].replace('_bestHP', '') for k in hk
                                           if round(rows[k]['mean_shift_expected'], 2) == round(min(fh), 2)]
    F['uni2h_primary_full_max_config'] = arg(hk, lambda k: rows[k]['mean_shift_expected'], 'max')
    rk = row_key('UNI', DX_UNI, 'v20_submitted', 42, 'RetNet_bestHP')
    F['retnet_uni'] = {'full': [rows[rk][c] for c in ('mean_shift_expected', 'ci95_lo', 'ci95_hi')],
                       'matched': [bu[rk]['nearest'][c] for c in ('mean_shift_expected', 'ci95_lo', 'ci95_hi')],
                       'qwk_dx_full': rows[rk]['qwk_dx_eisup'], 'qwk_ts': rows[rk]['qwk_ts_eisup'],
                       'qwk_dx_matched': bu[rk]['nearest']['qwk_dx_matched_eisup'],
                       'same_grade_r2': rows[rk]['frac_same_label_eisup'], 'within_one_r2': rows[rk]['frac_within1_eisup'],
                       'mean_p0_ts': rows[rk]['mean_p0_ts'], 'mean_p0_dx': rows[rk]['mean_p0_dx'],
                       'benign_isup0_r2': fb[rk]['n_isup0_R2_benign_ts'], 'benign_mean_p0': fb[rk]['mean_p0_benign_ts'],
                       'auroc_benign_vs_frozen_tumour': fb[rk]['auroc_p0_benignTS_vs_tumourTS'],
                       'auroc_benign_vs_ffpe_dx_355': fb[rk]['auroc_p0_benignTS_vs_DX_slides_of_355'],
                       'auroc_benign_vs_ffpe_dx_426': fb[rk]['auroc_p0_benignTS_vs_DX426'],
                       'within_patient_n': fb[rk]['within_patient_n'],
                       'within_patient_tumour_minus_benign': fb[rk]['within_patient_mean_expected_tumour_minus_benign'],
                       'within_patient_frac_tumour_higher': fb[rk]['within_patient_frac_tumour_higher'],
                       'within_patient_auroc': fb[rk]['within_patient_auroc_p0_benign_vs_tumour']}
    assert F['retnet_uni']['benign_isup0_r2'] == 11      # the manuscript's 11 of 118 (sanity check of the benign inputs)
    hr = uni2h_primary_key('RetNet')
    F['retnet_uni2h_primary'] = {'full': [rows[hr][c] for c in ('mean_shift_expected', 'ci95_lo', 'ci95_hi')],
                                 'matched': [bh[hr]['nearest'][c] for c in ('mean_shift_expected', 'ci95_lo', 'ci95_hi')],
                                 'qwk_dx_full': rows[hr]['qwk_dx_eisup'], 'qwk_ts': rows[hr]['qwk_ts_eisup'],
                                 'qwk_dx_matched': bh[hr]['nearest']['qwk_dx_matched_eisup']}
    # distinct frozen-slide prediction sets behind the 52 rows (archive rows share the TS side with the reproduced rows)
    F['n_ts_checkpoint_sets_paired'] = len({(r['encoder'], r['protocol'], r['seed'], r['exp']) for r in rows.values()})
    assert F['n_ts_checkpoint_sets_paired'] == 29
    tso = R['ts_only_uni_nested_no_dx_pairing_yet']
    F['ts_only_uni_nested_isup0_max'] = int(max(v['n_ts_eisup_isup0'] for v in tso.values()))
    F['ts_only_uni_nested_n_sets'] = len(tso)
    # DX slides per primary patient (labels.csv; manifest minus the excluded duplicate)
    man = pd.read_csv(OUT7 / 'manifest.tsv', sep='\t', dtype=str)
    prim = set(man['submitter_id']) - set(R['primary_cohort']['excluded_patients'])
    lab = pd.read_csv(LABELS)
    nd = lab[lab['submitter_id'].isin(prim)].groupby('submitter_id').size()
    assert len(nd) == F['n_patients']
    F['primary_n_patients_one_dx_slide'] = int((nd == 1).sum())
    F['primary_n_patients_several_dx_slides'] = int((nd > 1).sum())
    F['primary_max_dx_slides_per_patient'] = int(nd.max())
    F['nearest_size_counts_uni'] = R['bag_matched_uni']['rows'][row_key('UNI', DX_UNI, 'v20_submitted', 42, 'RetNet_bestHP')]['nearest_size_counts']
    R['fill_numbers'] = F
    save()
    print('[fill numbers]', json.dumps(to_py(F))[:3000])
    print('[fill numbers, tail]', {k: F[k] for k in ('n_ts_checkpoint_sets_paired', 'ts_only_uni_nested_isup0_max',
                                                     'primary_n_patients_one_dx_slide', 'primary_n_patients_several_dx_slides',
                                                     'primary_max_dx_slides_per_patient', 'nearest_size_counts_uni')})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-uni2h-bag', action='store_true')
    ap.add_argument('--render-only', action='store_true', help='load the existing JSON and (re)render the tables only')
    a = ap.parse_args()
    if a.render_only:
        R.update(json.load(open(OUT_JSON, encoding='utf-8')))
        section_render()
        section_fill_numbers()
        return
    D = {}
    section_inputs()
    section_labels(D)
    section_gate1(D)
    section_gate2(D)
    section_duplicates(D)
    section_analysis(D)
    section_benign_contrast(D)
    section_bag_uni(D)
    section_bag_summary()
    if not a.skip_uni2h_bag:
        section_bag_uni2h(D)
        section_bag_summary()
        section_render()
        section_fill_numbers()
    R['status'] = 'complete' if not a.skip_uni2h_bag else 'complete_without_uni2h_bag'
    save()
    print('wrote', OUT_JSON)


if __name__ == '__main__':
    main()
