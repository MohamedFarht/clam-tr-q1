"""Bag sizes (patches per slide) for every cohort x feature pipeline used in the paper (E26 / E26b, R2-6).

Count sources
  * torch .pt feature files (ours, UNI v1; provider UNI2-h .pt copy for PANDA) store features [N, D] float32 and
    coords [N, 2] float32 uncompressed in a zip container, so N = floor(file_size / (4 D + 8)) exactly (the zip
    overhead is ~2-3 kB, below one patch). The rule is verified here against every slide whose tensor was actually
    read: the streamed slides of analysis/r2_6b_feature_space_shift.py (r2_6b_cache/*/*.npz) and the ia03 sample
    (independent_audit/ia03_grid_comparison_sample300.json, counts from loading the files).
  * Provider UNI2-h TCGA-PRAD archive (h5, never downloaded): estimated from the tar member sizes in
    analysis/tcga_prad_uni2h_archive_manifest.csv. ia04 used 6,152 bytes per patch (fp32 features + fp32 coords).
    The h5 files actually carry int64 coords plus extra datasets; the 8 members read exactly by
    analysis/hf_archive_coords_probe.py give a linear size model (bytes = a + b * N) that is used here, with the
    ia04 rule reported alongside. Leave-one-out errors of both rules on the 8 members are reported.

Outputs: bag_sizes.json, ../manuscript/tables/tab_bag_sizes.tex.   Usage: python -I bag_sizes.py
"""
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PANDA_CSV = ROOT / 'Kaggle-PANDA-1st-place-solution' / 'Kaggle-PANDA-1st-place-solution-master' / 'input' / \
    'train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv'
H5_DIR = Path('G:/My Drive/UNI_PANDA_Features')
DIRS = dict(panda_uni1=Path('G:/My Drive/UNI_features'), panda_uni2h=Path('G:/My Drive/UNI2h_PT_Features'),
            tcga_dx_uni1=Path('G:/My Drive/CLAM_TR_Features/TCGA_PRAD/uni_20x'),
            tcga_ts_uni1=Path('G:/My Drive/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign'))
TCGA_DX_LABELS = Path('G:/My Drive/TCGA_PRAD/labels.csv')
TCGA_TS_LABELS = Path('G:/My Drive/TCGA_PRAD/labels_benign.csv')
IA03 = HERE / 'independent_audit' / 'ia03_grid_comparison_sample300.json'
MANIFEST = HERE / 'tcga_prad_uni2h_archive_manifest.csv'
PROBE = HERE / 'hf_archive_coords_probe.json'
CACHE = HERE / 'r2_6b_cache'
OUT_JSON = HERE / 'bag_sizes.json'
OUT_TEX = HERE.parent / 'manuscript' / 'tables' / 'tab_bag_sizes.tex'
BPP = {'uni1': 4 * 1024 + 8, 'uni2h': 4 * 1536 + 8}   # bytes per patch in the .pt containers
OVERHEAD_RANGE = (1500, 3500)  # zip-container overhead of an intact .pt file (observed 2,1xx-2,6xx bytes)


def read_rows(p, delim=','):
    with open(p, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh, delimiter=delim))


def sizes(d):
    out = {}
    with os.scandir(d) as it:
        for e in it:
            if e.name.endswith('.pt'):
                out[e.name[:-3]] = e.stat().st_size
    return out


def summ(v):
    v = np.asarray(sorted(v), float)
    return dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.percentile(v, 25)),
                q75=float(np.percentile(v, 75)), min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                total=float(v.sum()))


def main():
    t0 = time.time()
    panda_ids = [r['image_id'] for r in read_rows(PANDA_CSV)]
    dx_ids = [r['slide_id'] for r in read_rows(TCGA_DX_LABELS)]
    ts_ids = [r['slide_id'] for r in read_rows(TCGA_TS_LABELS)]
    sz = {k: sizes(v) for k, v in DIRS.items()}
    # PANDA UNI2-h: the .pt copy is exact where it is non-empty; 0-byte or absent copies are read from the
    # provider h5 header (features [1, N, 1536]) that the UNI2-h models were trained on.
    import h5py
    h5_sizes = {}
    with os.scandir(H5_DIR) as it:
        for e in it:
            if e.name.endswith('.h5'):
                h5_sizes[e.name[:-3]] = e.stat().st_size
    rem_ok = lambda s, bpp: OVERHEAD_RANGE[0] <= s % bpp <= OVERHEAD_RANGE[1] and s // bpp >= 1
    cand = {i: sz['panda_uni2h'][i] // BPP['uni2h'] for i in panda_ids
            if i in sz['panda_uni2h'] and rem_ok(sz['panda_uni2h'][i], BPP['uni2h'])}
    hs = np.array([h5_sizes[i] for i in cand], float)
    hn = np.array([cand[i] for i in cand], float)
    hb, ha = np.polyfit(hn, hs, 1)
    pt_ok = {i: n for i, n in cand.items() if abs((h5_sizes[i] - ha) / hb - n) <= 2.0}
    need_h5 = [i for i in panda_ids if i not in pt_ok]
    rng = np.random.default_rng(0)
    check_ids = list(rng.choice(sorted(pt_ok), size=20, replace=False))

    def h5_n(i):
        with h5py.File(H5_DIR / (i + '.h5'), 'r') as f:
            return int(f['features'].shape[1])
    from_h5 = {i: h5_n(i) for i in need_h5}
    h5_check = [(pt_ok[i], h5_n(i)) for i in check_ids]
    panda_uni2h_counts = dict(pt_ok)
    panda_uni2h_counts.update(from_h5)
    n_size = {
        'panda_uni1': {i: sz['panda_uni1'][i] // BPP['uni1'] for i in panda_ids if i in sz['panda_uni1']},
        'panda_uni2h': panda_uni2h_counts,
        'tcga_dx_uni1': {i: sz['tcga_dx_uni1'][i] // BPP['uni1'] for i in dx_ids if i in sz['tcga_dx_uni1']},
        'tcga_ts_uni1': {i: sz['tcga_ts_uni1'][i] // BPP['uni1'] for i in ts_ids if i in sz['tcga_ts_uni1']},
    }
    missing = {'panda_uni1': [i for i in panda_ids if i not in sz['panda_uni1']],
               'panda_uni2h_pt_copy_empty_or_absent': need_h5,
               'panda_uni2h': [i for i in panda_ids if i not in panda_uni2h_counts],
               'tcga_dx_uni1': [i for i in dx_ids if i not in sz['tcga_dx_uni1']],
               'tcga_ts_uni1': [i for i in ts_ids if i not in sz['tcga_ts_uni1']]}
    # ---- verification of the size rule against tensors that were actually read ----
    streamed = {}
    for g in 'ABCD':
        for f in (CACHE / g).glob('*.npz') if (CACHE / g).exists() else []:
            if f.name.endswith('.tmp.npz'):
                continue
            with np.load(f) as z:
                streamed[(g, f.name[:-4])] = int(z['n'])
    ver = {}
    for key, groups in (('panda_uni1', 'AB'), ('tcga_dx_uni1', 'C'), ('tcga_ts_uni1', 'D')):
        pairs = [(n, n_size[key].get(s)) for (g, s), n in streamed.items() if g in groups]
        ver[key + '_vs_streamed'] = dict(n_checked=len(pairs), n_equal=sum(1 for a, b in pairs if a == b))
    ia03 = json.load(open(IA03, encoding='utf-8'))
    pu1 = [(r['n_uni1'], n_size['panda_uni1'].get(r['slide'])) for r in ia03]
    pu2 = [(r['n_uni2h'], n_size['panda_uni2h'].get(r['slide'])) for r in ia03]
    ver['panda_uni1_vs_ia03'] = dict(n_checked=len(pu1), n_equal=sum(1 for a, b in pu1 if a == b))
    ver['panda_uni2h_vs_ia03'] = dict(n_checked=len(pu2), n_equal=sum(1 for a, b in pu2 if a == b))
    ver['panda_uni2h_pt_vs_h5_random20'] = dict(n_checked=len(h5_check), n_equal=sum(1 for a, b in h5_check if a == b))
    ver['panda_uni2h_source'] = dict(
        pt_copy=len(pt_ok), h5_header=len(from_h5),
        pt_copy_zero_bytes=sum(1 for i in panda_ids if sz['panda_uni2h'].get(i, -1) == 0),
        pt_copy_absent=sum(1 for i in panda_ids if i not in sz['panda_uni2h']),
        pt_copy_bad_container=sum(1 for i in panda_ids if sz['panda_uni2h'].get(i, 0) > 0 and not rem_ok(sz['panda_uni2h'][i], BPP['uni2h'])),
        pt_copy_bad_container_sizes=sorted(sz['panda_uni2h'][i] for i in panda_ids
                                           if sz['panda_uni2h'].get(i, 0) > 0 and not rem_ok(sz['panda_uni2h'][i], BPP['uni2h'])),
        pt_copy_inconsistent_with_h5_size=len(cand) - len(pt_ok),
        h5_size_model=dict(slope=float(hb), intercept=float(ha), n_fit=len(cand)),
        rule='a .pt copy is used when its zip overhead (size mod bytes-per-patch) lies in the intact range and its '
             'count agrees within 2 patches with the count implied by the h5 file size; otherwise the h5 header is read')
    ver['container_overhead_bytes'] = {k: [int(min(s % BPP['uni2h' if k == 'panda_uni2h' else 'uni1'] for s in v.values())),
                                           int(max(s % BPP['uni2h' if k == 'panda_uni2h' else 'uni1'] for s in v.values()))]
                                       for k, v in ((k2, {i: sz[k2][i] for i in ids_k if i in sz[k2] and (k2 != 'panda_uni2h' or i in pt_ok)})
                                                    for k2, ids_k in (('panda_uni1', panda_ids), ('panda_uni2h', panda_ids),
                                                                      ('tcga_dx_uni1', dx_ids), ('tcga_ts_uni1', ts_ids)))}
    # ---- provider TCGA archive estimate ----
    man = {r['member'][:-3]: int(r['size_bytes']) for r in read_rows(MANIFEST) if r['member'].endswith('.h5')}
    probe = json.load(open(PROBE, encoding='utf-8'))
    ex = [(int(p['size_bytes']), int(p['n_patches'])) for p in probe]
    S = np.array([s for s, _ in ex], float)
    N = np.array([n for _, n in ex], float)
    b, a = np.polyfit(N, S, 1)
    loo_cal, loo_ia04 = [], []
    for i in range(len(ex)):
        m = np.arange(len(ex)) != i
        bi, ai = np.polyfit(N[m], S[m], 1)
        loo_cal.append(((S[i] - ai) / bi - N[i]) / N[i])
        loo_ia04.append((S[i] / BPP['uni2h'] - N[i]) / N[i])
    est_cal = {k: max(1, int(round((v - a) / b))) for k, v in man.items() if k in set(dx_ids)}
    est_ia04 = {k: v / BPP['uni2h'] for k, v in man.items() if k in set(dx_ids)}
    calib = dict(n_exact_members=len(ex), slope_bytes_per_patch=float(b), intercept_bytes=float(a),
                 loo_rel_error_calibrated=dict(max_abs=float(np.max(np.abs(loo_cal))), mean=float(np.mean(loo_cal))),
                 rel_error_ia04_rule=dict(max_abs=float(np.max(np.abs(loo_ia04))), mean=float(np.mean(loo_ia04))),
                 members=[dict(size=s, n=n) for s, n in ex])
    # ---- summaries ----
    def pick(d, ids):
        return [d[i] for i in ids if i in d]
    streamed_panda = [n for (g, s), n in streamed.items() if g in 'AB']
    rows = {
        'panda_uni1_ours_full': dict(cohort='PANDA training cohort (9,128)', material='FFPE needle biopsy',
                                     features='UNI v1, our pipeline', count_source='exact (file size; verified)',
                                     **summ(pick(n_size['panda_uni1'], panda_ids))),
        'panda_uni2h_provider_full': dict(cohort='PANDA training cohort (9,128)', material='FFPE needle biopsy',
                                          features='UNI2-h, provider pipeline (MahmoodLab/UNI2-h-features)',
                                          count_source='exact (file size of the .pt copy; h5 header where the copy is '
                                                       'empty or absent; verified)',
                                          **summ(pick(n_size['panda_uni2h'], panda_ids))),
        'tcga_dx_uni1_ours': dict(cohort='TCGA-PRAD DX (426)', material='FFPE radical prostatectomy',
                                  features='UNI v1, our pipeline', count_source='exact (file size; verified)',
                                  **summ(pick(n_size['tcga_dx_uni1'], dx_ids))),
        'tcga_dx_uni2h_provider': dict(cohort='TCGA-PRAD DX (426)', material='FFPE radical prostatectomy',
                                       features='UNI2-h, provider archive TCGA/TCGA-PRAD.tar.gz',
                                       count_source='estimated from archive member sizes (calibrated)',
                                       **summ(pick(est_cal, dx_ids))),
        'tcga_ts_uni1_ours': dict(cohort='TCGA-PRAD TS benign (118)', material='frozen section, solid tissue normal',
                                  features='UNI v1, our pipeline', count_source='exact (file size; verified)',
                                  **summ(pick(n_size['tcga_ts_uni1'], ts_ids))),
    }
    extra = {
        'panda_uni1_ours_streamed_sample': summ(streamed_panda) if streamed_panda else None,
        'panda_uni1_ours_ia03_sample300': summ([r['n_uni1'] for r in ia03]),
        'panda_uni2h_provider_ia03_sample300': summ([r['n_uni2h'] for r in ia03]),
        'tcga_dx_uni2h_provider_ia04_rule_6152': summ(pick(est_ia04, dx_ids)),
        'tcga_all449_uni2h_provider_ia04_rule_6152': summ([v / BPP['uni2h'] for v in man.values()]),
        'tcga_all449_uni2h_provider_calibrated': summ([max(1, int(round((v - a) / b))) for v in man.values()]),
        'tcga_dx_uni1_ours_streamed': summ([n for (g, s), n in streamed.items() if g == 'C']) if any(g == 'C' for g, _ in streamed) else None,
        'tcga_ts_uni1_ours_streamed': summ([n for (g, s), n in streamed.items() if g == 'D']) if any(g == 'D' for g, _ in streamed) else None,
    }
    # ---- ratios ----
    both_p = [i for i in panda_ids if i in n_size['panda_uni1'] and i in n_size['panda_uni2h']]
    rp = np.array([n_size['panda_uni2h'][i] / n_size['panda_uni1'][i] for i in both_p])
    both_t = [i for i in dx_ids if i in n_size['tcga_dx_uni1'] and i in est_cal]
    rt = np.array([est_cal[i] / n_size['tcga_dx_uni1'][i] for i in both_t])
    from scipy import stats
    ratios = dict(
        panda_to_tcga_dx_median_ratio=dict(
            uni1_ours=rows['tcga_dx_uni1_ours']['median'] / rows['panda_uni1_ours_full']['median'],
            uni2h_provider=rows['tcga_dx_uni2h_provider']['median'] / rows['panda_uni2h_provider_full']['median'],
            uni2h_provider_ia04_rule=extra['tcga_dx_uni2h_provider_ia04_rule_6152']['median'] / rows['panda_uni2h_provider_full']['median']),
        panda_to_tcga_dx_mean_ratio=dict(
            uni1_ours=rows['tcga_dx_uni1_ours']['mean'] / rows['panda_uni1_ours_full']['mean'],
            uni2h_provider=rows['tcga_dx_uni2h_provider']['mean'] / rows['panda_uni2h_provider_full']['mean']),
        panda_to_tcga_ts_median_ratio_uni1=rows['tcga_ts_uni1_ours']['median'] / rows['panda_uni1_ours_full']['median'],
        provider_over_ours_same_slide=dict(
            panda=dict(n=len(both_p), median=float(np.median(rp)), q25=float(np.percentile(rp, 25)),
                       q75=float(np.percentile(rp, 75)), spearman=float(stats.spearmanr(
                           [n_size['panda_uni2h'][i] for i in both_p], [n_size['panda_uni1'][i] for i in both_p]).statistic)),
            tcga_dx=dict(n=len(both_t), median=float(np.median(rt)), q25=float(np.percentile(rt, 25)),
                         q75=float(np.percentile(rt, 75)), spearman=float(stats.spearmanr(
                             [est_cal[i] for i in both_t], [n_size['tcga_dx_uni1'][i] for i in both_t]).statistic))))
    res = dict(meta=dict(script='analysis/bag_sizes.py', run=time.strftime('%Y-%m-%dT%H:%M:%S'),
                         runtime_s=None, bytes_per_patch_pt=BPP,
                         note='IQR = 25th-75th percentile (numpy linear interpolation)'),
               rows=rows, extra_rows=extra, ratios=ratios, verification=ver, provider_tcga_calibration=calib,
               missing_files={k: dict(n=len(v), ids=v[:10]) for k, v in missing.items()})
    res['meta']['runtime_s'] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding='utf-8')
    write_tex(res)
    print(json.dumps(dict(rows={k: {x: v[x] for x in ('n', 'median', 'q25', 'q75', 'min', 'max')} for k, v in rows.items()},
                          ratios=ratios, verification=ver,
                          calib={k: calib[k] for k in ('slope_bytes_per_patch', 'intercept_bytes', 'loo_rel_error_calibrated', 'rel_error_ia04_rule')},
                          missing={k: len(v) for k, v in missing.items()}), indent=1))


def fmt_int(x):
    s = f'{int(np.floor(x + 0.5)):,}'  # round half up (quartiles/medians of even-sized sets can end in .5)
    return s.replace(',', '{,}')


def write_tex(r):
    R = r['rows']
    ra = r['ratios']
    v = r['verification']
    c = r['provider_tcga_calibration']
    order = [('panda_uni1_ours_full', 'PANDA training', 'FFPE biopsy', 'UNI~v1 (ours)', ''),
             ('panda_uni2h_provider_full', 'PANDA training', 'FFPE biopsy', 'UNI2-h (provider)', ''),
             ('tcga_dx_uni1_ours', 'TCGA-PRAD DX', 'FFPE resection', 'UNI~v1 (ours)', ''),
             ('tcga_dx_uni2h_provider', 'TCGA-PRAD DX', 'FFPE resection', 'UNI2-h (provider)', '$^{a}$'),
             ('tcga_ts_uni1_ours', 'TCGA-PRAD TS', 'Frozen, benign', 'UNI~v1 (ours)', '')]
    L = ['%% SOURCE: papers/NCA 2026/revision_R1/analysis/bag_sizes.py -> analysis/bag_sizes.json '
         f"(generated {r['meta']['run']}); every number below is read from that JSON by the script.",
         '%% Exact counts: N = floor(file size / bytes per patch) of the uncompressed torch .pt containers, verified '
         f"against loaded tensors (UNI v1 PANDA {v['panda_uni1_vs_streamed']['n_equal']}/{v['panda_uni1_vs_streamed']['n_checked']} streamed + "
         f"{v['panda_uni1_vs_ia03']['n_equal']}/{v['panda_uni1_vs_ia03']['n_checked']} ia03; UNI2-h PANDA {v['panda_uni2h_vs_ia03']['n_equal']}/{v['panda_uni2h_vs_ia03']['n_checked']} ia03; "
         f"TCGA DX {v['tcga_dx_uni1_vs_streamed']['n_equal']}/{v['tcga_dx_uni1_vs_streamed']['n_checked']}; TCGA TS {v['tcga_ts_uni1_vs_streamed']['n_equal']}/{v['tcga_ts_uni1_vs_streamed']['n_checked']} streamed).",
         '\\begin{table}[!t]',
         '\\centering',
         '\\caption{Bag sizes (256-pixel patches at $20\\times$ per slide) by cohort and feature pipeline. '
         'The PANDA-to-TCGA bag-size shift differs between the two encoder pipelines: the ratio of median bag sizes '
         f"(TCGA-PRAD DX / PANDA) is {ra['panda_to_tcga_dx_median_ratio']['uni1_ours']:.1f} for UNI~v1 (our pipeline) and "
         f"{ra['panda_to_tcga_dx_median_ratio']['uni2h_provider']:.1f} for UNI2-h (provider pipeline). On the same slides the provider "
         f"pipeline yields a median of {ra['provider_over_ours_same_slide']['panda']['median']:.2f}$\\times$ our patch count on PANDA biopsies "
         f"but {ra['provider_over_ours_same_slide']['tcga_dx']['median']:.2f}$\\times$ on TCGA-PRAD resections. "
         f"$^{{a}}$Estimated from the archive member sizes with a size model fitted on {c['n_exact_members']} archive files whose patch "
         f"counts were read exactly (leave-one-out error at most {100 * c['loo_rel_error_calibrated']['max_abs']:.2f}\\%); "
         'the archive itself was not downloaded.}',
         '\\label{tab:bag-sizes}',
         '\\small',
         '\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lllrrrrr}',
         '\\toprule',
         'Cohort & Material & Features (pipeline) & $n$ slides & Median & IQR & Min & Max \\\\',
         '\\midrule']
    for key, coh, mat, feat, note in order:
        x = R[key]
        L.append(f"{coh} & {mat} & {feat}{note} & {fmt_int(x['n'])} & {fmt_int(x['median'])} & "
                 f"{fmt_int(x['q25'])}--{fmt_int(x['q75'])} & {fmt_int(x['min'])} & {fmt_int(x['max'])} \\\\")
    L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
