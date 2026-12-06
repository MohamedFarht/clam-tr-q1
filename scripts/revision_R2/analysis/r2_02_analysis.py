"""r2_02_analysis.py -- local analysis of the outputs of the Colab notebook R2_02 (PANDA slides removed by the first-place
team's label denoising, scored by the trained nested fold models).

Inputs (the notebook's output folder, read only):
  removed_slides.csv                         the 1,488 removed slides (fold label, provider, ISUP, feature availability)
  cohort_oof_predictions_{encoder}.csv       stored out-of-fold predictions of the 9,128 cohort slides (18 model sets)
  removed_slides_predictions_{encoder}.csv   new predictions of the removed slides, primary and secondary arm
Reference (paper values): papers/NCA 2026/revision_R1/analysis/multiseed_tables_final_2026-11-02.json
  (seedcells["{seed}|{encoder}|{configuration}"]: pooled_oof and fold_qwks of the nested runs)

For each encoder, arm (primary = the held-out fold model of the slide's fold label; secondary = five-fold softmax-average
ensemble), configuration and seed, and averaged over the seeds: QWK (argmax decoding, six classes, quadratic weights, as
the paper's PANDA QWK) on the cohort (pooled out of fold; must reproduce the paper's values to 1e-9), on the removed
slides and on all slides together; the same per data provider; the confusion matrix and the mean signed error (argmax
grade and expected grade minus label) of the removed slides; the ranking of the six configurations on all slides
against their ranking on the cohort (Kendall tau, descriptive).

QWK on the removed slides alone is low by construction (the slides were removed because labels and model predictions
disagreed); the informative value is the QWK on all slides.

Outputs: r2_02_results.json and r2_02_report.md in --out-dir (default: the folder of this script).
Usage:
  python -P r2_02_analysis.py [--outputs DIR] [--reference JSON] [--out-dir DIR]
  python -P r2_02_analysis.py --selftest
Exit code 1 if any check fails (the files are still written, with the failures listed).
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata
from sklearn.metrics import cohen_kappa_score, confusion_matrix

HERE = Path(__file__).resolve().parent
REPO = Path('<PROJECT_ROOT>')
DEFAULT_OUTPUTS = Path('G:/My Drive/CLAM_TR_Results/revision_R2/removed_slides')
DEFAULT_REFERENCE = REPO / 'papers/NCA 2026/revision_R1/analysis/multiseed_tables_final_2026-11-02.json'
AGGS = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
ARMS = ['primary', 'secondary']
PC = [f'prob_{i}' for i in range(6)]
LAB = list(range(6))
PROVIDERS = ['karolinska', 'radboud']
STATEMENT = ('QWK on the removed slides alone is low by construction: these slides were removed because their labels and '
             "the predictions of the first-place team's models disagreed. The informative value is the QWK on all "
             'development slides (stored out-of-fold predictions of the cohort plus the new predictions of the removed '
             'slides), compared with the QWK on the cohort.')
ARM_TEXT = {'primary': 'each removed slide scored by the fold model whose held-out fold equals its fold label (mirrors '
                       'cross-validation)',
            'secondary': 'each removed slide scored by the five-fold softmax-average ensemble'}
TOL_REF = 1e-9


def qwk(y, p):
    '''Six-class quadratic weighted kappa (sklearn, labels 0-5), as the paper's PANDA QWK; NaN when undefined.'''
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    if len(y) < 2:
        return float('nan')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            v = float(cohen_kappa_score(y, p, weights='quadratic', labels=LAB))
        except Exception:
            return float('nan')
    return v if math.isfinite(v) else float('nan')


def _f(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def load_outputs(d):
    d = Path(d)
    removed = pd.read_csv(d / 'removed_slides.csv', dtype={'slide_id': str})
    encs = sorted(p.name[len('cohort_oof_predictions_'):-len('.csv')] for p in d.glob('cohort_oof_predictions_*.csv'))
    data = {}
    for enc in encs:       # round_trip: the probabilities are read back exactly as written
        coh = pd.read_csv(d / f'cohort_oof_predictions_{enc}.csv', dtype={'slide_id': str}, float_precision='round_trip')
        rp = d / f'removed_slides_predictions_{enc}.csv'
        rem = (pd.read_csv(rp, dtype={'slide_id': str, 'fold_model_used': str}, float_precision='round_trip')
               if rp.exists() else None)
        data[enc] = (coh, rem)
    return removed, data


def check_encoder(enc, coh, rem, removed, ref, checks):
    def add(name, cond, detail=''):
        checks.append({'encoder': enc, 'name': name, 'status': 'PASS' if cond else 'FAIL', 'detail': str(detail)[:500]})
        return bool(cond)

    # ---- cohort table (stored out-of-fold predictions) ----
    g = coh.groupby(['seed', 'agg'])['slide_id']
    sets = g.apply(lambda s: tuple(sorted(s)))
    add('cohort: every model set covers the same slides, each once', sets.nunique() == 1 and g.apply(lambda s: s.is_unique).all(),
        f'{len(sets)} model sets')
    add('cohort: one label per slide across model sets', (coh.groupby('slide_id')['isup_label'].nunique() == 1).all())
    P = coh[PC].to_numpy(float)
    add('cohort: stored probabilities finite and normalised (1e-4)', np.isfinite(P).all() and np.abs(P.sum(1) - 1).max() < 1e-4)
    add('cohort: stored argmax = argmax of the stored probabilities', (coh['pred_argmax'].to_numpy() == P.argmax(1)).all())
    if ref is None:
        checks.append({'encoder': enc, 'name': 'reference: file not available, paper values not checked', 'status': 'WARN',
                       'detail': ''})
    else:
        for (seed, agg), gs in coh.groupby(['seed', 'agg']):
            key = f'{int(seed)}|{enc}|{agg}'
            cell = ref.get('seedcells', {}).get(key)
            if not add(f'reference: {key} present', cell is not None):
                continue
            q = qwk(gs['isup_label'], gs['pred_argmax'])
            fq = [qwk(gf['isup_label'], gf['pred_argmax']) for _, gf in gs.groupby('fold')]
            add(f'reference: pooled out-of-fold QWK {key} = paper value ({TOL_REF})', abs(q - cell['pooled_oof']) <= TOL_REF,
                f"{q:.12f} vs {cell['pooled_oof']:.12f}")
            add(f'reference: five fold QWKs {key} = paper values ({TOL_REF})',
                len(fq) == len(cell['fold_qwks']) and max(abs(a - b) for a, b in zip(fq, cell['fold_qwks'])) <= TOL_REF)
    # ---- removed table ----
    if not add('removed: predictions table present', rem is not None):
        return None
    add('removed: both arms present', set(rem['arm']) == set(ARMS))
    add('removed: same model sets as the cohort table',
        set(map(tuple, rem[['seed', 'agg']].drop_duplicates().to_numpy().tolist())) ==
        set(map(tuple, coh[['seed', 'agg']].drop_duplicates().to_numpy().tolist())))
    gr = rem.groupby(['seed', 'agg', 'arm'])['slide_id']
    rsets = gr.apply(lambda s: tuple(sorted(s)))
    add('removed: every model set and arm covers the same slides, each once', rsets.nunique() == 1 and gr.apply(lambda s: s.is_unique).all())
    rid = set(rsets.iloc[0])
    add('removed: scored slides are removed slides and never cohort slides',
        rid <= set(removed['slide_id']) and not rid & set(coh['slide_id']))
    meta = removed.set_index('slide_id')
    known = rem['slide_id'].isin(meta.index)
    sub = rem[known]
    sid = sub['slide_id'].to_numpy()
    add('removed: label, provider and fold label equal removed_slides.csv', bool(known.all()) and
        (sub['isup_label'].to_numpy() == meta.loc[sid, 'isup_grade'].astype(int).to_numpy()).all() and
        (sub['data_provider'].to_numpy() == meta.loc[sid, 'data_provider'].to_numpy()).all() and
        (sub['fold_label'].to_numpy() == meta.loc[sid, 'fold_label'].astype(int).to_numpy()).all(),
        f'{int((~known).sum())} rows with slides not in removed_slides.csv')
    prim, sec = rem[rem['arm'] == 'primary'], rem[rem['arm'] == 'secondary']
    add("removed: primary arm = the model of the slide's own fold (never another fold model)",
        (prim['fold_model_used'].astype(int) == prim['fold_label']).all() and (prim['n_fold_models'] == 1).all())
    add('removed: secondary arm = five-fold ensemble', (sec['n_fold_models'] == 5).all() and
        sec['fold_model_used'].astype(str).str.startswith('ensemble_').all())
    Q = rem[PC].to_numpy(float)
    add('removed: probabilities finite and normalised (1e-4)', np.isfinite(Q).all() and np.abs(Q.sum(1) - 1).max() < 1e-4)
    add('removed: pred_argmax = argmax and expected_grade = sum i p_i',
        (rem['pred_argmax'].to_numpy() == Q.argmax(1)).all() and np.abs(rem['expected_grade'].to_numpy() - Q @ np.arange(6)).max() < 1e-9)
    not_scored = sorted(set(removed['slide_id']) - rid)
    if enc == 'UNI2-h' and 'uni2h_features' in removed.columns:
        nf = set(removed.loc[~removed['uni2h_features'].astype(bool), 'slide_id'])
        add('removed: the slides not scored are exactly those without provider features', set(not_scored) == nf, not_scored)
    return {'n_cohort': len(sets.iloc[0]), 'n_removed_scored': len(rid), 'n_removed_total': len(removed),
            'not_scored': not_scored, 'model_sets': int(len(sets))}


def metrics(coh_s, rem_s, with_confusion=True):
    yc, pc = coh_s['isup_label'].to_numpy(int), coh_s['pred_argmax'].to_numpy(int)
    yr, pr = rem_s['isup_label'].to_numpy(int), rem_s['pred_argmax'].to_numpy(int)
    er = rem_s['expected_grade'].to_numpy(float)
    m = {'n_cohort': int(len(yc)), 'n_removed': int(len(yr)), 'n_all': int(len(yc) + len(yr)),
         'qwk_cohort': qwk(yc, pc), 'qwk_removed': qwk(yr, pr), 'qwk_all': qwk(np.r_[yc, yr], np.r_[pc, pr])}
    m['qwk_all_minus_cohort'] = m['qwk_all'] - m['qwk_cohort']
    m['removed_mean_signed_error_argmax'] = float(np.mean(pr - yr)) if len(yr) else float('nan')
    m['removed_mean_signed_error_expected_grade'] = float(np.mean(er - yr)) if len(yr) else float('nan')
    if with_confusion:
        m['removed_confusion'] = confusion_matrix(yr, pr, labels=LAB).tolist() if len(yr) else [[0] * 6 for _ in LAB]
    return m


def per_seed_metrics(coh, rem):
    out = {}
    for arm in ARMS:
        out[arm] = {}
        ra = rem[rem['arm'] == arm]
        for agg in [a for a in AGGS if a in set(coh['agg'])]:
            out[arm][agg] = {}
            for seed in sorted(set(coh['seed'])):
                cs = coh[(coh['seed'] == seed) & (coh['agg'] == agg)]
                rs = ra[(ra['seed'] == seed) & (ra['agg'] == agg)]
                m = metrics(cs, rs)
                m['by_provider'] = {pv: metrics(cs[cs['data_provider'] == pv], rs[rs['data_provider'] == pv], False)
                                    for pv in PROVIDERS}
                out[arm][agg][str(int(seed))] = m
    return out


def _stats(vals):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return {'mean': float(np.mean(v)) if v else None, 'sd': float(np.std(v, ddof=1)) if len(v) > 1 else None,
            'min': float(min(v)) if v else None, 'max': float(max(v)) if v else None, 'n_seeds': len(v)}


SCALARS = ['n_cohort', 'n_removed', 'n_all', 'qwk_cohort', 'qwk_removed', 'qwk_all', 'qwk_all_minus_cohort',
           'removed_mean_signed_error_argmax', 'removed_mean_signed_error_expected_grade']


def seed_means(per_seed):
    out = {}
    for arm, by_agg in per_seed.items():
        out[arm] = {}
        for agg, by_seed in by_agg.items():
            ms = list(by_seed.values())
            s = {k: _stats([m[k] for m in ms]) for k in SCALARS}
            s['by_provider'] = {pv: {k: _stats([m['by_provider'][pv][k] for m in ms]) for k in SCALARS} for pv in PROVIDERS}
            s['removed_confusion_sum_over_seeds'] = np.sum([m['removed_confusion'] for m in ms], axis=0).astype(int).tolist()
            out[arm][agg] = s
    return out


def ranking(per_seed, means):
    out = {}
    for arm in per_seed:
        aggs = list(means[arm])
        qc = np.array([means[arm][a]['qwk_cohort']['mean'] for a in aggs], float)
        qa = np.array([means[arm][a]['qwk_all']['mean'] for a in aggs], float)
        rc, ra = rankdata(-qc, method='average'), rankdata(-qa, method='average')
        tau = kendalltau(qc, qa)
        per = {}
        for seed in sorted({s for a in aggs for s in per_seed[arm][a]}):
            c = np.array([per_seed[arm][a][seed]['qwk_cohort'] for a in aggs], float)
            al = np.array([per_seed[arm][a][seed]['qwk_all'] for a in aggs], float)
            t = kendalltau(c, al)
            per[seed] = {'rank_cohort': dict(zip(aggs, rankdata(-c, method='average').tolist())),
                         'rank_all': dict(zip(aggs, rankdata(-al, method='average').tolist())),
                         'kendall_tau': _f(t.statistic), 'p_exact': _f(t.pvalue)}
        out[arm] = {'configurations': aggs, 'qwk_cohort_seed_mean': dict(zip(aggs, qc.tolist())),
                    'qwk_all_seed_mean': dict(zip(aggs, qa.tolist())),
                    'rank_cohort': dict(zip(aggs, rc.tolist())), 'rank_all': dict(zip(aggs, ra.tolist())),
                    'kendall_tau_all_vs_cohort': _f(tau.statistic), 'p_value': _f(tau.pvalue),
                    'best_on_cohort': aggs[int(np.argmax(qc))], 'best_on_all': aggs[int(np.argmax(qa))], 'per_seed': per,
                    'note': 'descriptive; six configurations; ranks 1 = highest QWK (ties averaged)'}
    return out


def run_analysis(outputs, reference=None, out_dir=None):
    t0 = time.time()
    outputs = Path(outputs)
    out_dir = Path(out_dir) if out_dir else HERE
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = json.loads(Path(reference).read_text(encoding='utf-8')) if reference and Path(reference).exists() else None
    removed, data = load_outputs(outputs)
    checks, encs = [], {}
    if not data:
        checks.append({'encoder': '-', 'name': 'at least one encoder table in the outputs folder', 'status': 'FAIL', 'detail': ''})
    for enc, (coh, rem) in data.items():
        info = check_encoder(enc, coh, rem, removed, ref, checks)
        if info is None:
            continue
        ps = per_seed_metrics(coh, rem)
        sm = seed_means(ps)
        encs[enc] = {'counts': info, 'per_seed': ps, 'seed_mean': sm, 'ranking': ranking(ps, sm)}
    n_failed = sum(c['status'] == 'FAIL' for c in checks)
    res = {'meta': {'script': 'r2_02_analysis.py', 'run': time.strftime('%Y-%m-%dT%H:%M:%S'), 'outputs': str(outputs),
                    'reference': str(reference) if ref is not None else None, 'decoding': 'argmax (paper PANDA rule)',
                    'qwk': 'sklearn cohen_kappa_score, weights quadratic, labels 0-5', 'arms': ARM_TEXT,
                    'runtime_s': None},
           'statement': STATEMENT, 'n_removed_total': int(len(removed)),
           'removed_by_provider': removed['data_provider'].value_counts().sort_index().to_dict(),
           'checks': checks, 'n_checks': len(checks), 'n_failed': n_failed, 'encoders': encs}
    res['meta']['runtime_s'] = round(time.time() - t0, 2)
    (out_dir / 'r2_02_results.json').write_text(json.dumps(res, indent=1, default=_json_default), encoding='utf-8')
    (out_dir / 'r2_02_report.md').write_text(report(res), encoding='utf-8')
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return _f(float(o))
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _x(v, nd=4, sign=False):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return 'n/a'
    return f'{v:+.{nd}f}' if sign else f'{v:.{nd}f}'


def _ms(s, nd=4, sign=False):
    if s['mean'] is None:
        return 'n/a'
    return _x(s['mean'], nd, sign) + (f" ({s['sd']:.{nd}f})" if s.get('sd') is not None else '')


def report(res):
    L = ['# R2-02: PANDA slides removed by label denoising, scored by the trained models', '',
         f"Generated by `r2_02_analysis.py` on {res['meta']['run']} from `{res['meta']['outputs']}`.", '',
         f"**{res['statement']}**", '',
         f"Removed slides: {res['n_removed_total']:,} ({', '.join(f'{k} {v:,}' for k, v in res['removed_by_provider'].items())}). "
         f"Decoding: {res['meta']['decoding']}; QWK: {res['meta']['qwk']}. Primary arm: {ARM_TEXT['primary']}; secondary "
         f"arm: {ARM_TEXT['secondary']}. Values are means over the three seeds with the SD over seeds in brackets.", '',
         f"Checks: {res['n_checks'] - res['n_failed']} of {res['n_checks']} passed"
         + ('' if not res['n_failed'] else ' -- FAILED: ' + '; '.join(f"{c['encoder']}: {c['name']}" for c in res['checks']
                                                                       if c['status'] == 'FAIL')) + '.']
    warn = [c for c in res['checks'] if c['status'] == 'WARN']
    if warn:
        L.append('Warnings: ' + '; '.join(f"{c['encoder']}: {c['name']}" for c in warn) + '.')
    for enc, E in res['encoders'].items():
        c = E['counts']
        L += ['', f'## {enc}', '',
              f"Cohort slides {c['n_cohort']:,}; removed slides scored {c['n_removed_scored']:,} of {c['n_removed_total']:,}"
              + (f" (not scored: {', '.join(c['not_scored'])})" if c['not_scored'] else '') + f"; model sets {c['model_sets']}."]
        for arm in ARMS:
            S = E['seed_mean'][arm]
            n0 = next(iter(S.values()))
            L += ['', f"### {arm.capitalize()} arm: QWK on the cohort, the removed slides and all slides", '',
                  f"| Configuration | Cohort (n = {n0['n_cohort']['mean']:,.0f}) | Removed (n = {n0['n_removed']['mean']:,.0f}) | "
                  f"All (n = {n0['n_all']['mean']:,.0f}) | All minus cohort | Removed: mean signed error, argmax grade | "
                  "Removed: mean signed error, expected grade |", '|---|---|---|---|---|---|---|']
            for agg, s in S.items():
                L.append(f"| {agg} | {_ms(s['qwk_cohort'])} | {_ms(s['qwk_removed'])} | {_ms(s['qwk_all'])} | "
                         f"{_ms(s['qwk_all_minus_cohort'], sign=True)} | {_ms(s['removed_mean_signed_error_argmax'], 3, True)} | "
                         f"{_ms(s['removed_mean_signed_error_expected_grade'], 3, True)} |")
        S = E['seed_mean']['primary']
        L += ['', '### By data provider (primary arm; QWK, seed means)', '',
              '| Configuration | ' + ' | '.join(f'{pv.capitalize()} {w}' for pv in PROVIDERS for w in ('cohort', 'removed', 'all', 'all minus cohort')) + ' |',
              '|---|' + '---|' * 8]
        for agg, s in S.items():
            L.append(f'| {agg} | ' + ' | '.join(
                _x(s['by_provider'][pv][k]['mean'], 4, k.endswith('minus_cohort')) for pv in PROVIDERS
                for k in ('qwk_cohort', 'qwk_removed', 'qwk_all', 'qwk_all_minus_cohort')) + ' |')
        pv_n = {pv: (next(iter(S.values()))['by_provider'][pv]['n_cohort']['mean'], next(iter(S.values()))['by_provider'][pv]['n_removed']['mean'])
                for pv in PROVIDERS}
        L.append('Slides per provider (cohort / removed): ' + '; '.join(f'{pv} {a:,.0f} / {b:,.0f}' for pv, (a, b) in pv_n.items()) + '.')
        L += ['', '### Per seed (primary arm)', '', '| Configuration | Seed | Cohort | Removed | All | All minus cohort |', '|---|---|---|---|---|---|']
        for agg, by_seed in E['per_seed']['primary'].items():
            for seed, m in by_seed.items():
                L.append(f"| {agg} | {seed} | {_x(m['qwk_cohort'])} | {_x(m['qwk_removed'])} | {_x(m['qwk_all'])} | "
                         f"{_x(m['qwk_all_minus_cohort'], 4, True)} |")
        for arm in ARMS:
            R = E['ranking'][arm]
            L += ['', f'### Ranking of the six configurations, all slides against the cohort ({arm} arm, seed means)', '',
                  '| Configuration | QWK cohort | Rank cohort | QWK all | Rank all | Rank change |', '|---|---|---|---|---|---|']
            for agg in R['configurations']:
                L.append(f"| {agg} | {_x(R['qwk_cohort_seed_mean'][agg])} | {R['rank_cohort'][agg]:g} | "
                         f"{_x(R['qwk_all_seed_mean'][agg])} | {R['rank_all'][agg]:g} | {R['rank_cohort'][agg] - R['rank_all'][agg]:+g} |")
            per_seed_tau = ', '.join(s + ' ' + _x(v['kendall_tau'], 3) for s, v in R['per_seed'].items())
            L.append(f"Kendall tau between the two rankings: {_x(R['kendall_tau_all_vs_cohort'], 3)} (descriptive; "
                     f"per seed: {per_seed_tau}). Best on the cohort: {R['best_on_cohort']}; best on all slides: "
                     f"{R['best_on_all']}.")
        L += ['', '### Confusion matrices of the removed slides (primary arm, summed over the seeds; rows = label 0-5, '
                  'columns = predicted grade 0-5)', '']
        for agg, s in S.items():
            L += [f'**{agg}**', '', '| label \\ predicted | 0 | 1 | 2 | 3 | 4 | 5 |', '|---|---|---|---|---|---|---|']
            for i, row in enumerate(s['removed_confusion_sum_over_seeds']):
                L.append(f'| {i} | ' + ' | '.join(str(v) for v in row) + ' |')
            L.append('')
    return '\n'.join(L) + '\n'


# =====================================================================================================================
# self-test on synthetic outputs (independent recomputation of every reported quantity)
# =====================================================================================================================
def selftest():
    rng = np.random.default_rng(1)
    tmp = Path(os.environ.get('R2_ANALYSIS_TMP') or tempfile.mkdtemp(prefix='r202a_'))   # removed at the end
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    enc, seeds = 'UNI2-h', [42, 43, 44]
    n_coh, n_rem = 200, 40
    coh_ids = [f'c{i:04d}' for i in range(n_coh)]
    rem_ids = [f'r{i:04d}' for i in range(n_rem + 1)]          # the last one has no features (not scored)
    y_coh = rng.integers(0, 6, n_coh)
    y_rem = rng.integers(0, 6, n_rem + 1)
    prov_c = np.where(np.arange(n_coh) % 3 == 0, 'radboud', 'karolinska')
    prov_r = np.where(np.arange(n_rem + 1) % 2 == 0, 'radboud', 'karolinska')
    removed = pd.DataFrame({'slide_id': rem_ids, 'data_provider': prov_r, 'isup_grade': y_rem, 'gleason_score': 'x',
                            'kfold': np.arange(n_rem + 1) % 5 + 1, 'fold_label': np.arange(n_rem + 1) % 5,
                            'uni2h_features': [True] * n_rem + [False]})
    removed.to_csv(tmp / 'removed_slides.csv', index=False)

    def probs_for(y, acc, noise):
        P = rng.dirichlet(np.ones(6) * 0.3, size=len(y))
        pred = np.where(rng.random(len(y)) < acc, y, np.clip(y + rng.choice([-noise, noise], len(y)), 0, 5))
        P[np.arange(len(y)), pred] += 2.0
        return P / P.sum(1, keepdims=True)

    acc_c = dict(zip(AGGS, [0.70, 0.74, 0.78, 0.82, 0.86, 0.90]))   # cohort quality rises with the index
    acc_r = dict(zip(AGGS, [0.60, 0.50, 0.40, 0.30, 0.20, 0.10]))   # removed-slide quality falls: rankings can change
    crow, rrow = [], []
    for seed in seeds:
        for agg in AGGS:
            P = probs_for(y_coh, acc_c[agg], 1)
            d = pd.DataFrame(P, columns=PC)
            d.insert(0, 'encoder', enc)
            d.insert(1, 'seed', seed)
            d.insert(2, 'agg', agg)
            d.insert(3, 'exp', f'{agg}_bestHP')
            d.insert(4, 'slide_id', coh_ids)
            d.insert(5, 'data_provider', prov_c)
            d.insert(6, 'isup_label', y_coh)
            d.insert(7, 'fold', np.arange(n_coh) % 5)
            d['pred_argmax'] = P.argmax(1)
            d['expected_grade'] = P @ np.arange(6)
            d['source'] = 'stored_oof'
            crow.append(d)
            for arm in ARMS:
                Q = probs_for(y_rem[:n_rem], acc_r[agg], 2)
                r = pd.DataFrame(Q, columns=PC)
                r.insert(0, 'encoder', enc)
                r.insert(1, 'seed', seed)
                r.insert(2, 'agg', agg)
                r.insert(3, 'exp', f'{agg}_bestHP')
                r.insert(4, 'slide_id', rem_ids[:n_rem])
                r.insert(5, 'data_provider', prov_r[:n_rem])
                r.insert(6, 'isup_label', y_rem[:n_rem])
                r.insert(7, 'gleason_score', 'x')
                r.insert(8, 'fold_label', np.arange(n_rem) % 5)
                r.insert(9, 'arm', arm)
                r.insert(10, 'fold_model_used', [str(k) for k in np.arange(n_rem) % 5] if arm == 'primary' else 'ensemble_0_1_2_3_4')
                r.insert(11, 'n_fold_models', 1 if arm == 'primary' else 5)
                r.insert(12, 'n_patches', 100)
                r.insert(13, 'feature_source', 'provider_uni2h_panda')
                r.insert(14, 'forward_variant', 'r1_02n_eval')
                r['pred_argmax'] = Q.argmax(1)
                r['expected_grade'] = Q @ np.arange(6)
                rrow.append(r)
    C = pd.concat(crow, ignore_index=True)
    R = pd.concat(rrow, ignore_index=True)
    C.to_csv(tmp / f'cohort_oof_predictions_{enc}.csv', index=False)
    R.to_csv(tmp / f'removed_slides_predictions_{enc}.csv', index=False)
    # reference computed independently (sklearn directly, folds in order)
    ref = {'seedcells': {}}
    for (seed, agg), g in C.groupby(['seed', 'agg']):
        ref['seedcells'][f'{seed}|{enc}|{agg}'] = {
            'pooled_oof': float(cohen_kappa_score(g['isup_label'], g['pred_argmax'], weights='quadratic', labels=LAB)),
            'fold_qwks': [float(cohen_kappa_score(gf['isup_label'], gf['pred_argmax'], weights='quadratic', labels=LAB))
                          for _, gf in g.groupby('fold')]}
    (tmp / 'ref.json').write_text(json.dumps(ref))
    res = run_analysis(tmp, tmp / 'ref.json', tmp / 'out')
    E = res['encoders'][enc]
    assert res['n_failed'] == 0, [c for c in res['checks'] if c['status'] == 'FAIL']
    print(f"[1] all {res['n_checks']} checks pass on consistent synthetic outputs (incl. 36 paper-value checks)")
    assert E['counts']['n_removed_scored'] == n_rem and E['counts']['not_scored'] == [rem_ids[-1]]
    m = E['per_seed']['primary']['RetNet']['43']
    cs = C[(C['seed'] == 43) & (C['agg'] == 'RetNet')]
    rs = R[(R['seed'] == 43) & (R['agg'] == 'RetNet') & (R['arm'] == 'primary')]
    assert len(cs) == n_coh and len(rs) == n_rem
    y_all, p_all = np.r_[cs.isup_label, rs.isup_label], np.r_[cs.pred_argmax, rs.pred_argmax]
    assert m['n_all'] == n_coh + n_rem == len(y_all)
    assert abs(m['qwk_all'] - cohen_kappa_score(y_all, p_all, weights='quadratic', labels=LAB)) < 1e-12
    assert abs(m['qwk_removed'] - cohen_kappa_score(rs.isup_label, rs.pred_argmax, weights='quadratic', labels=LAB)) < 1e-12
    assert abs(m['removed_mean_signed_error_argmax'] - np.mean(rs.pred_argmax - rs.isup_label)) < 1e-12
    assert abs(m['removed_mean_signed_error_expected_grade'] - np.mean(rs.expected_grade - rs.isup_label)) < 1e-12
    cm = np.asarray(m['removed_confusion'])
    assert cm.sum() == n_rem and np.trace(cm) == int((rs.pred_argmax.to_numpy() == rs.isup_label.to_numpy()).sum())
    kp = m['by_provider']['karolinska']
    ck, rk = cs[cs.data_provider == 'karolinska'], rs[rs.data_provider == 'karolinska']
    assert kp['n_all'] == len(ck) + len(rk) and m['by_provider']['radboud']['n_all'] + kp['n_all'] == m['n_all']
    assert abs(kp['qwk_all'] - cohen_kappa_score(np.r_[ck.isup_label, rk.isup_label], np.r_[ck.pred_argmax, rk.pred_argmax],
                                                 weights='quadratic', labels=LAB)) < 1e-12
    print('[2] QWK on removed / all slides, per provider, signed errors and confusion matrix equal independent recomputations')
    sm = E['seed_mean']['secondary']['ABMIL']['qwk_all']
    vals = [E['per_seed']['secondary']['ABMIL'][s]['qwk_all'] for s in ('42', '43', '44')]
    assert abs(sm['mean'] - np.mean(vals)) < 1e-12 and abs(sm['sd'] - np.std(vals, ddof=1)) < 1e-12
    csum = np.sum([E['per_seed']['primary']['ABMIL'][s]['removed_confusion'] for s in ('42', '43', '44')], axis=0)
    assert (np.asarray(E['seed_mean']['primary']['ABMIL']['removed_confusion_sum_over_seeds']) == csum).all()
    print('[3] seed means / SDs (ddof 1) and summed confusion matrices correct')
    Rk = E['ranking']['primary']
    qa = np.array([np.mean([E['per_seed']['primary'][a][s]['qwk_all'] for s in ('42', '43', '44')]) for a in AGGS])
    qc = np.array([np.mean([E['per_seed']['primary'][a][s]['qwk_cohort'] for s in ('42', '43', '44')]) for a in AGGS])
    assert [Rk['rank_all'][a] for a in AGGS] == rankdata(-qa).tolist()
    assert [Rk['rank_cohort'][a] for a in AGGS] == rankdata(-qc).tolist()
    assert abs(Rk['kendall_tau_all_vs_cohort'] - kendalltau(qc, qa).statistic) < 1e-12
    print(f"[4] rankings and Kendall tau correct (synthetic tau {Rk['kendall_tau_all_vs_cohort']:.3f}; best on cohort "
          f"{Rk['best_on_cohort']}, on all slides {Rk['best_on_all']})")
    # negative checks: a wrong paper value and a misrouted primary row must be caught
    bad = json.loads((tmp / 'ref.json').read_text())
    bad['seedcells'][f'42|{enc}|RetNet']['pooled_oof'] += 1e-6
    (tmp / 'ref_bad.json').write_text(json.dumps(bad))
    r2 = run_analysis(tmp, tmp / 'ref_bad.json', tmp / 'out_bad')
    assert r2['n_failed'] == 1 and 'pooled out-of-fold QWK 42|UNI2-h|RetNet' in [c for c in r2['checks'] if c['status'] == 'FAIL'][0]['name']
    R2 = R.copy()
    i = R2.index[(R2.arm == 'primary')][0]
    R2.loc[i, 'fold_model_used'] = str((int(R2.loc[i, 'fold_label']) + 1) % 5)
    R2.to_csv(tmp / f'removed_slides_predictions_{enc}.csv', index=False)
    r3 = run_analysis(tmp, tmp / 'ref.json', tmp / 'out_bad2')
    assert r3['n_failed'] == 1 and 'primary arm' in [c for c in r3['checks'] if c['status'] == 'FAIL'][0]['name']
    R3 = R.copy()
    R3.loc[R3.index[0], 'slide_id'] = coh_ids[0]
    R3.to_csv(tmp / f'removed_slides_predictions_{enc}.csv', index=False)
    r4 = run_analysis(tmp, tmp / 'ref.json', tmp / 'out_bad3')
    assert r4['n_failed'] >= 1 and any('never cohort slides' in c['name'] for c in r4['checks'] if c['status'] == 'FAIL')
    print('[5] a paper value off by 1e-6, a misrouted primary row and a cohort slide among the removed slides are all caught')
    md = (tmp / 'out' / 'r2_02_report.md').read_text(encoding='utf-8')
    assert STATEMENT in md and '\u2014' not in md and 'Ranking of the six configurations' in md
    print('[6] report written (statement on the removed-slide QWK present; no em dash)')
    shutil.rmtree(tmp, ignore_errors=True)
    print('SELFTEST PASSED')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outputs', default=str(DEFAULT_OUTPUTS))
    ap.add_argument('--reference', default=str(DEFAULT_REFERENCE))
    ap.add_argument('--out-dir', default=str(HERE))
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    res = run_analysis(a.outputs, a.reference, a.out_dir)
    print(f"{res['n_checks'] - res['n_failed']} of {res['n_checks']} checks passed; results in {a.out_dir}")
    for enc, E in res['encoders'].items():
        for arm in ARMS:
            print(f'\n{enc}, {arm} arm (seed means): QWK cohort / removed / all')
            for agg, s in E['seed_mean'][arm].items():
                print(f"  {agg:18s} {_x(s['qwk_cohort']['mean'])} / {_x(s['qwk_removed']['mean'])} / {_x(s['qwk_all']['mean'])}"
                      f"  (all minus cohort {_x(s['qwk_all_minus_cohort']['mean'], 4, True)})")
    print('\n' + STATEMENT)
    return 1 if res['n_failed'] else 0


if __name__ == '__main__':
    sys.exit(main())
