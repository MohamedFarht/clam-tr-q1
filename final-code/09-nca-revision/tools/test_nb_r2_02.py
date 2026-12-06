"""CPU test of R2_02_slides_removed_by_label_denoising.ipynb (light: synthetic data, small models, no GPU, no network,
nothing read from or written to Google Drive).

Executes the notebook's OWN code cells (read from the generated .ipynb) in fresh namespaces against synthetic Drive trees.
Main world: 5 folds x 12 cohort slides, 16 removed slides of which one has no provider features, 3 seeds x 6
configurations x 5 folds = 90 small fold models whose stored predictions were made with the notebook's own forward.
  T0  real-size parameter counts of the six configurations equal the notebook's EXPECTED_PARAMS (both encoders)
  T1  removed-slide selection on the REAL local fold files: 1,488 slides, per provider / fold label / ISUP counts
  T2  full run (DRY_RUN = False): counts, availability, gate PASS on the sample for all 90 (exact reproduction), every
      removed slide x every model, primary arm = the model of the slide's own fold (never another), secondary = mean
      of the five, finite outputs, cohort table = stored predictions, totals cohort + removed = all
  T3  resume: a second Run all of steps 4-6 re-uses the gate and scores nothing; an interrupted scoring run, resumed,
      gives outputs identical to the uninterrupted run
  T4  a checkpoint with permuted classifier rows fails on the sample AND on the whole held-out fold: the notebook stops
      before any removed slide is scored, and the gate table records both levels
  T5  routing unit test: a missing own-fold model or a duplicated row stops the primary arm
  T6  the local analysis script on the notebook outputs: reference check, totals, QWK on all slides
  T7  UNI v1 arm: availability decision; the verbatim SlidePreprocessor on fake slides with a stub encoder; reproduction
      gate PASS, G5 and G11 failures; extraction with resume and exclusion of a slide without tissue
  T8  DRY_RUN = True: one model set, two removed slides per fold, dry-run outputs
  T9  whole-fold fallback: in a world with 400-slide folds, one stored prediction is moved by one grade so that one
      model FAILS on its 100-slide sample but PASSES on its whole fold; the notebook decides on the whole fold, carries
      on, records both levels and lists the model in the final cell
Usage:  python -P test_nb_r2_02.py [--keep]
Environment (optional): R2_TEST_WORK = work folder (default: a new folder in the system temp directory; keep the path
short, Windows has a 260-character path limit here).
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['TQDM_DISABLE'] = '1'                     # keep the log readable
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
import torch                                          # noqa: E402

HERE = Path(__file__).resolve().parent
NB_NAME = 'R2_02_slides_removed_by_label_denoising.ipynb'
NB = (HERE.parent if HERE.name == 'tools' else HERE) / NB_NAME     # placed in 09-nca-revision/tools: notebook one level up
REPO = Path('<PROJECT_ROOT>')
KAGGLE_LOCAL = REPO / 'Kaggle-PANDA-1st-place-solution/Kaggle-PANDA-1st-place-solution-master/input'
ANALYSIS_DIRS = [HERE, HERE.parent, REPO / 'papers/NCA 2026/revision_R2/analysis']
WORK = Path(os.environ['R2_TEST_WORK']) if os.environ.get('R2_TEST_WORK') else Path(tempfile.mkdtemp(prefix='r202t_'))
AGGS6 = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
SMALL = {'hidden_dim': 32, 'num_heads': 8, 'K': 8, 'ffn_expansion': 2, 'num_groups': 8}
DIMS = {'UNI2-h': 12, 'UNI': 10}
SEEDS = [42, 43, 44]
GLEASON = {0: '0+0', 1: '3+3', 2: '3+4', 3: '4+3', 4: '4+4', 5: '4+5'}
RESULTS = []


def ok(name, cond, detail=''):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f' -- {detail}' if detail else ''))
    if not cond:
        raise AssertionError(f'{name}: {detail}')


def code_cells():
    nb = json.loads(NB.read_text(encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def marker(src):
    if src.startswith('# ---- Step 0: setup'):
        return 'setup'
    if 'R1 shared helpers' in src[:300]:
        return 'helpers'
    if src.startswith('# ---- Pipeline / model constants'):
        return 'constants'
    if src.startswith('# ---- Configuration ----'):
        return 'config'
    if 'class GatedAttention' in src:
        return 'm21'
    if 'class DualBranchModel' in src:
        return 'm23'
    if src.startswith('def create_model'):
        return 'm25'
    if src.startswith('# ---- Model discovery'):
        return 'model_tools'
    if src.startswith('# ---- R2-02 tools'):
        return 'tools'
    if 'class SlidePreprocessor' in src:
        return 'fx'
    for s in ('Step 1', 'Step 2b', 'Step 2', 'Step 3', 'Step 4', 'Step 5', 'Step 6'):
        if src.startswith(f'# ---- {s}:'):
            return s.lower().replace(' ', '')
    raise AssertionError('unknown cell: ' + src[:80])


CELLS = None
BASE_MARKERS = ['setup', 'helpers', 'constants', 'config', 'm21', 'm23', 'm25', 'model_tools', 'tools', 'fx']
ALL_STEPS = ['step1', 'step2', 'step2b', 'step3', 'step4', 'step5', 'step6']


def run(ns, markers, patch=None, dry_run=False, quiet=False):
    for src in CELLS:
        m = marker(src)
        if m not in markers:
            continue
        if m == 'config' and dry_run:
            assert src.count('\nDRY_RUN = False ') == 1
            src = src.replace('\nDRY_RUN = False ', '\nDRY_RUN = True  ', 1)
        buf = io.StringIO()
        with (contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()):
            exec(compile(src, f'<R2_02 {m}>', 'exec'), ns)
        if patch:
            patch(m, ns)
    return ns


def make_patch(world, extra=None):
    def patch(m, ns):
        if m == 'constants':
            ns['CONFIG'].update(SMALL)
            ns['CONFIG']['input_dim'] = DIMS['UNI2-h']
            ns['ENCODER_DIM'].clear()
            ns['ENCODER_DIM'].update(DIMS)
        elif m == 'config':
            ns['EXPECTED'] = json.loads(json.dumps(world['expected']), object_hook=lambda d: {
                (int(k) if k.isdigit() else k): v for k, v in d.items()})
            ns['GATE_SAMPLE_PER_FOLD'], ns['FLUSH_EVERY'], ns['LOAD_WORKERS'] = 6, 2, 2
            ns['RELEASE_CSV'], ns['COHORT_CSV'] = world['release_csv'], world['cohort_csv']   # short paths (260-char limit)
            if extra:
                extra(ns)
        elif m == 'model_tools':
            ep = {enc: {a: sum(p.numel() for p in ns['build_model'](f'{a}_bestHP', d)[0].parameters()) for a in AGGS6}
                  for enc, d in DIMS.items()}
            ns['EXPECTED_PARAMS'].clear()
            ns['EXPECTED_PARAMS'].update(ep)
    return patch


def env_for(out_dir, fake):
    os.environ['R2_DRIVE'] = str(fake).replace('\\', '/')
    os.environ['R2_OUT'] = str(out_dir).replace('\\', '/')


def hexid(i, tag='r202'):
    return hashlib.md5(f'{tag}-slide-{i}'.encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def import_analysis():
    for d in ANALYSIS_DIRS:
        if (d / 'r2_02_analysis.py').exists():
            sys.path.insert(0, str(d))
            import r2_02_analysis
            return r2_02_analysis
    raise FileNotFoundError(f'r2_02_analysis.py not found in {ANALYSIS_DIRS}')


# =====================================================================================================================
# synthetic worlds
# =====================================================================================================================
def build_world(root, sub='fd', n_coh=12, n_rem=3, seeds=SEEDS, tag='r202'):
    import h5py
    rng = np.random.default_rng(7)
    fake = root / sub
    (fake / 'kag').mkdir(parents=True, exist_ok=True)
    rows, i = [], 0
    for k in range(5):
        for j in range(n_coh + n_rem):
            removed = j >= n_coh
            isup = j % 6 if not removed else int(rng.integers(0, 6))
            rows.append(dict(image_id=hexid(i, tag), data_provider='karolinska' if j % 2 == 0 else 'radboud', isup_grade=isup,
                             gleason_score=GLEASON[isup], kfold=k + 1, removed=removed))
            i += 1
    no_feat = hexid(i, tag)                            # like the real all-white slide: removed, fold 1, Karolinska, ISUP 0
    rows.append(dict(image_id=no_feat, data_provider='karolinska', isup_grade=0, gleason_score='0+0', kfold=2, removed=True))
    df = pd.DataFrame(rows)
    rel = df[['image_id', 'data_provider', 'isup_grade', 'gleason_score', 'kfold']].sample(frac=1.0, random_state=3)
    coh = df[~df['removed']][['image_id', 'data_provider', 'isup_grade', 'gleason_score', 'kfold']].reset_index(drop=True)
    coh['probs_raw'] = coh['isup_grade'] + 0.1
    world = {'fake': fake, 'release_csv': str(fake / 'kag' / 'train-5kfold.csv').replace('\\', '/'),
             'cohort_csv': str(fake / 'kag' / 'denoised.csv').replace('\\', '/'), 'no_feat': no_feat, 'df': df, 'seeds': list(seeds)}
    rel.to_csv(world['release_csv'], index=False)
    coh.to_csv(world['cohort_csv'])                     # keeps an unnamed index column, as the real file
    rem = df[df['removed']]
    world['expected'] = {'release': len(df), 'cohort': int((~df['removed']).sum()), 'removed': len(rem),
                         'removed_by_provider': {str(k): int(v) for k, v in rem['data_provider'].value_counts().sort_index().items()},
                         'removed_by_fold': {str(k - 1): int(v) for k, v in rem['kfold'].value_counts().sort_index().items()},
                         'cohort_by_fold': {str(k): n_coh for k in range(5)}, 'uni2h_missing': [no_feat],
                         'models_per_encoder': 6 * 5 * len(seeds), 'seeds': list(seeds)}
    # provider-layout UNI2-h features ([1, N, D] float32, [1, N, 2] int64) for every slide but the no-feature one
    fd = fake / 'UNI_PANDA_Features'
    fd.mkdir(parents=True, exist_ok=True)
    big = {df[(~df['removed']) & (df['kfold'] == 1)]['image_id'].iloc[0], rem[rem['kfold'] == 3]['image_id'].iloc[0]}
    world['big_coord_slides'] = sorted(big)
    for r in df.itertuples():
        if r.image_id == no_feat:
            continue
        n = int(rng.integers(5, 40))
        x = (rng.normal(size=(n, DIMS['UNI2-h'])) + 0.4 * r.isup_grade).astype(np.float32)
        base = 70_000 if r.image_id in big else 0     # above the float16 limit 65,504
        c = (base + 256 * rng.choice(400, size=(n, 2), replace=True)).astype(np.int64)
        with h5py.File(fd / f'{r.image_id}.h5', 'w') as f:
            f['features'] = x[None]
            f['coords'] = c[None]
    (fake / 'UNI_features').mkdir(exist_ok=True)
    return world


def build_models(world, gen):
    '''Nested checkpoints + stored predictions made with the notebook's own forward (r1_02n_eval).'''
    rng = np.random.default_rng(11)
    fake, df = world['fake'], world['df']
    coh = df[~df['removed']]
    cache = {}
    for seed in world['seeds']:
        rs = fake / 'CLAM_TR_Results/revision_R1' / f'seed{seed}_nested' / 'UNI2-h'
        (rs / 'checkpoints').mkdir(parents=True, exist_ok=True)
        (rs / 'predictions').mkdir(parents=True, exist_ok=True)
        for ai, a in enumerate(AGGS6):
            exp = f'{a}_bestHP'
            for k in range(5):
                torch.manual_seed(1000 * seed + 10 * ai + k)
                model, hp = gen['build_model'](exp, DIMS['UNI2-h'])
                model.eval()
                fold = coh[coh['kfold'] == k + 1].sample(frac=1.0, random_state=seed + k)   # stored order is not sorted
                ids, labels, probs = list(fold['image_id']), [int(v) for v in fold['isup_grade']], []
                for sid in ids:
                    if sid not in cache:
                        cache[sid] = gen['read_bag'](str(fake / 'UNI_PANDA_Features' / f'{sid}.h5'), DIMS['UNI2-h'])
                    x, c = cache[sid]
                    p, _ = gen['probs_of'](model, x, c, float(hp['attention_temperature']), 'r1_02n_eval')
                    probs.append([float(v) for v in p])
                preds = [int(np.argmax(p)) for p in probs]
                q = gen['qwk_v20'](labels, preds)
                se = int(rng.integers(1, 20))
                cfg = dict(gen['CONFIG'], input_dim=DIMS['UNI2-h'], encoder_name='UNI2-h', protocol='R1_nested_inner_val_v1',
                           dry_run=False, seed=seed)
                rec = {'slide_ids': ids, 'predictions': preds, 'probs': probs, 'labels': labels, 'selection_metric': 'inner_val_qwk',
                       'selected_epoch': se, 'inner_val_best_qwk': 0.5, 'outer_qwk_at_selected': q, 'outer_qwk_max_over_epochs': q,
                       'outer_epoch_of_max': se, 'outer_qwk_last_epoch': q, 'n_epochs_run': se + 3,
                       'curves': [{'epoch': 1}], 'seed': seed, 'fold': k, 'n_fp32_fallback_outer_selected': 0, 'hp': hp, 'config': cfg}
                with open(rs / 'predictions' / f'{exp}_fold{k}_predictions.json', 'w') as f:
                    json.dump(rec, f)
                torch.save({'model_state_dict': {n: v.detach().clone() for n, v in model.state_dict().items()}, 'hp': hp,
                            'config': cfg, 'seed': seed, 'fold': k, 'selected_epoch': se, 'exp_name': exp},
                           rs / 'checkpoints' / f'{exp}_seed{seed}_fold{k}_selected.pt')


# =====================================================================================================================
# tests
# =====================================================================================================================
def t0_real_param_counts():
    ns = run({'__name__': 'r2_02_t0'}, ['setup', 'helpers', 'constants', 'config', 'm21', 'm23', 'm25', 'model_tools'], quiet=True)
    got = {enc: {a: sum(p.numel() for p in ns['build_model'](f'{a}_bestHP', ns['ENCODER_DIM'][enc])[0].parameters())
                 for a in AGGS6} for enc in ('UNI', 'UNI2-h')}
    ok('T0 real-size parameter counts = EXPECTED_PARAMS (790,791 / 1,839,879 / 4,204,295; 1,052,935 / 2,102,023 / 4,466,439)',
       got == ns['EXPECTED_PARAMS'], json.dumps(got))


def t1_real_selection(gen):
    rel = pd.read_csv(KAGGLE_LOCAL / 'train-5kfold.csv', dtype={'image_id': str})
    coh = pd.read_csv(KAGGLE_LOCAL / 'train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv', dtype={'image_id': str})
    R = gen['select_removed'](rel, coh)
    fold_ids, _, _ = gen['cohort_maps'](coh)
    ok('T1 real files: 10,616 release - 9,128 cohort = 1,488 removed', (len(rel), len(coh), len(R)) == (10616, 9128, 1488))
    ok('T1 removed per provider = Radboud 1,153 / Karolinska 335',
       R['data_provider'].value_counts().to_dict() == {'radboud': 1153, 'karolinska': 335})
    ok('T1 removed per fold label 0-4 = 293 / 255 / 319 / 328 / 293',
       R['fold_label'].value_counts().sort_index().to_dict() == {0: 293, 1: 255, 2: 319, 3: 328, 4: 293})
    ok('T1 removed per ISUP 0-5 = 134 / 228 / 210 / 417 / 265 / 234',
       R['isup_grade'].value_counts().sort_index().to_dict() == {0: 134, 1: 228, 2: 210, 3: 417, 4: 265, 5: 234})
    ok('T1 cohort folds = 1,803 / 1,787 / 1,816 / 1,933 / 1,789',
       {k: len(v) for k, v in fold_ids.items()} == {0: 1803, 1: 1787, 2: 1816, 3: 1933, 4: 1789})
    r = R.set_index('slide_id').loc['3790f55cad63053e956fb73027179707']
    ok('T1 the all-white slide is a removed slide (Karolinska, ISUP 0, fold label 1)',
       (r['data_provider'], int(r['isup_grade']), int(r['fold_label'])) == ('karolinska', 0, 1))
    ok('T1 removed and cohort sets are disjoint and together the release',
       not set(R['slide_id']) & set(coh['image_id']) and set(R['slide_id']) | set(coh['image_id']) == set(rel['image_id']))


def check_full_outputs(out, world, gen, ns):
    import h5py
    fake, df = world['fake'], world['df']
    rem_df = df[df['removed']]
    scored = sorted(set(rem_df['image_id']) - {world['no_feat']})
    R = pd.read_csv(out / 'removed_slides.csv', dtype={'slide_id': str})
    ok('T2 removed_slides.csv = the synthetic removed set, fold label = kfold - 1',
       set(R['slide_id']) == set(rem_df['image_id']) and
       all(int(fl) == int(df.set_index('image_id').loc[s, 'kfold']) - 1 for s, fl in zip(R['slide_id'], R['fold_label'])))
    av = json.load(open(out / 'availability.json'))
    ok('T2 UNI2-h availability: only the no-feature slide missing', av['UNI2-h']['missing'] == [world['no_feat']])
    ok('T2 UNI v1 arm skipped (no raw images)', av['UNI']['arm_runs'] is False and ns['ENCODERS_TO_RUN'] == ['UNI2-h'])
    g = json.load(open(out / 'gates' / 'checkpoint_reproduction_UNI2-h.json'))
    cur = [g['results'][k] for k in g['current_entries']]
    ok('T2 gate PASS for all 90 models with the first variant (r1_02n_eval), agreement 1.0, max |dp| 0',
       g['PASS'] and len(cur) == 90 and all(r['variant'] == 'r1_02n_eval' for r in cur) and
       all(r['tried']['r1_02n_eval']['agreement'] == 1.0 and r['tried']['r1_02n_eval']['max_abs_prob_diff'] == 0.0 for r in cur))
    ok('T2 gate: every model decided on the sample (no whole-fold fallback), recorded as such',
       all(r['decided_by'] == 'sample' and r['whole_fold'] is None and r['sample']['pass'] for r in cur) and
       g['whole_fold_fallback'] == [] and g['decided_by'] == {'sample': 90} and ns['GATE_FALLBACK'] == {'UNI2-h': {}})
    ok('T2 gate sample = 6 slides per fold, coordinate check on the largest-coordinate slide for spatial models',
       all(r['n_sample'] == 6 and r['n_fold'] == 12 for r in cur) and
       all((r['coords_check'] is not None) == (r['exp'].startswith('Spatial')) for r in cur))
    parts = sorted((out / 'parts' / 'UNI2-h').glob('*.csv'))
    P = pd.concat([pd.read_csv(p, dtype={'slide_id': str}, float_precision='round_trip') for p in parts], ignore_index=True)
    ok('T2 90 part files x 15 removed slides, every slide scored by every fold model',
       len(parts) == 90 and len(P) == 90 * 15 and P.groupby(['seed', 'exp', 'fold'])['slide_id'].apply(set).map(
           lambda s: s == set(scored)).all())
    Q = P[[f'prob_{i}' for i in range(6)]].to_numpy()
    ok('T2 part probabilities finite and normalised', np.isfinite(Q).all() and np.abs(Q.sum(1) - 1).max() < 1e-6)
    big_rem = sorted(set(world['big_coord_slides']) & set(scored))
    with h5py.File(fake / 'UNI_PANDA_Features' / f'{big_rem[0]}.h5', 'r') as f:
        cmax = float(np.abs(f['coords'][()]).max())
    rows_big = P[P['slide_id'] == big_rem[0]]
    ok('T2 a removed slide with coordinates above the float16 limit (65,504) gets finite outputs from all 90 models',
       len(big_rem) == 1 and cmax > 65504 and len(rows_big) == 90 and np.isfinite(rows_big[[f'prob_{i}' for i in range(6)]].to_numpy()).all(),
       f'max coordinate {cmax:,.0f}')
    O = pd.read_csv(out / 'removed_slides_predictions_UNI2-h.csv', dtype={'slide_id': str, 'fold_model_used': str},
                    float_precision='round_trip')
    ok('T2 output rows = 15 slides x 18 model sets x 2 arms', len(O) == 15 * 18 * 2)
    prim, sec = O[O['arm'] == 'primary'], O[O['arm'] == 'secondary']
    ok('T2 primary arm: fold model used = fold label for every row',
       (prim['fold_model_used'].astype(int) == prim['fold_label']).all() and (prim['n_fold_models'] == 1).all())
    pc = [f'prob_{i}' for i in range(6)]
    Pk = P.set_index(['seed', 'exp', 'fold', 'slide_id'])
    own = np.stack([Pk.loc[(s, e, fl, sid), pc].to_numpy(dtype=float) for s, e, fl, sid in
                    zip(prim['seed'], prim['exp'], prim['fold_label'], prim['slide_id'])])
    ok('T2 primary probabilities = the part row of the slide\'s own fold model (exact)',
       np.array_equal(own, prim[pc].to_numpy(dtype=float)))
    other = [np.abs(Pk.loc[(s, e, (fl + 1) % 5, sid), pc].to_numpy(dtype=float) - Pk.loc[(s, e, fl, sid), pc].to_numpy(dtype=float)).max()
             for s, e, fl, sid in zip(prim['seed'], prim['exp'], prim['fold_label'], prim['slide_id'])]
    ok('T2 routing matters: another fold model gives different probabilities for most slides', np.mean(np.asarray(other) > 1e-9) > 0.9)
    ens = P.groupby(['seed', 'exp', 'slide_id'])[pc].mean()
    se = sec.set_index(['seed', 'exp', 'slide_id'])[pc]
    ok('T2 secondary arm = mean of the five fold models (1e-12)', np.abs(ens.loc[se.index].to_numpy() - se.to_numpy()).max() < 1e-12
       and (sec['n_fold_models'] == 5).all() and (sec['fold_model_used'] == 'ensemble_0_1_2_3_4').all())
    A = O[pc].to_numpy(dtype=float)
    ok('T2 pred_argmax = argmax, expected_grade = sum i p_i, finite',
       np.isfinite(A).all() and (O['pred_argmax'].to_numpy() == A.argmax(1)).all() and
       np.abs(O['expected_grade'].to_numpy() - (A * np.arange(6)).sum(1)).max() < 1e-12)
    C = pd.read_csv(out / 'cohort_oof_predictions_UNI2-h.csv', dtype={'slide_id': str}, float_precision='round_trip')
    rec = json.load(open(fake / 'CLAM_TR_Results/revision_R1/seed43_nested/UNI2-h/predictions/RetNet_bestHP_fold2_predictions.json'))
    c2 = C[(C['seed'] == 43) & (C['exp'] == 'RetNet_bestHP') & (C['fold'] == 2)].set_index('slide_id').loc[rec['slide_ids']]
    ok('T2 cohort table: 60 slides x 18 model sets; rows = stored predictions (probabilities, argmax, labels)',
       len(C) == 60 * 18 and np.array_equal(c2[pc].to_numpy(), np.asarray(rec['probs'])) and
       list(c2['pred_argmax']) == rec['predictions'] and list(c2['isup_label']) == rec['labels'])
    S = pd.read_csv(out / 'summary_quick_UNI2-h.csv')
    ok('T2 totals: n_all = n_cohort + n_removed = 60 + 15 for every seed x configuration x arm',
       (S['n_all'] == 75).all() and (S['n_cohort'] == 60).all() and (S['n_removed'] == 15).all() and len(S) == 36)
    s0 = S[(S['seed'] == 44) & (S['agg'] == 'SpatialAdd') & (S['arm'] == 'primary')].iloc[0]
    cc = C[(C['seed'] == 44) & (C['agg'] == 'SpatialAdd')]
    rr = prim[(prim['seed'] == 44) & (prim['agg'] == 'SpatialAdd')]
    q_all = gen['qwk'](np.r_[cc['isup_label'], rr['isup_label']], np.r_[cc['pred_argmax'], rr['pred_argmax']])
    ok('T2 QWK on all slides = QWK of the concatenation (independent recomputation)', abs(s0['qwk_all'] - q_all) < 1e-12)
    ri = [json.load(open(p)) for p in out.glob('run_info_*.json')]
    ok('T2 run_info written, with the gate decision levels and an empty fallback list',
       len(ri) == 1 and ri[0]['gate_decided_by'] == {'UNI2-h': {'sample': 90}} and ri[0]['gate_whole_fold_fallback'] == {'UNI2-h': {}})


def t9_whole_fold_fallback(gen_base):
    '''A model that fails on the 100-slide sample but passes on its 400-slide fold is decided on the whole fold.'''
    w9 = build_world(WORK, sub='fd9', n_coh=400, n_rem=1, seeds=[42], tag='r202f')
    fake = w9['fake']
    env_for(WORK / 'o9g', fake)
    gen = run({'__name__': 'r2_02_gen9'}, BASE_MARKERS, patch=make_patch(w9), quiet=True)
    t_b = time.time()
    build_models(w9, gen)
    key, k = 'nested|42|RetNet_bestHP|2', 2
    pj = fake / 'CLAM_TR_Results/revision_R1/seed42_nested/UNI2-h/predictions/RetNet_bestHP_fold2_predictions.json'
    rec = json.load(open(pj))
    ids_sorted = sorted(rec['slide_ids'])
    sample = gen['gate_sample'](ids_sorted, k, 100)
    pos = {s: i for i, s in enumerate(rec['slide_ids'])}
    y_s = [rec['labels'][pos[s]] for s in sample]
    y_f = [rec['labels'][pos[s]] for s in ids_sorted]
    pr_s = [rec['predictions'][pos[s]] for s in sample]
    pr_f = [rec['predictions'][pos[s]] for s in ids_sorted]
    q = gen['qwk_v20']
    e9 = {'ckpt': str(fake / 'CLAM_TR_Results/revision_R1/seed42_nested/UNI2-h/checkpoints/RetNet_bestHP_seed42_fold2_selected.pt'),
          'seed': 42, 'fold': 2, 'exp': 'RetNet_bestHP', 'agg': 'RetNet', 'protocol': 'nested'}
    m9, t9, _, _ = gen['load_fold_model'](e9, 'UNI2-h')
    # A one-grade change of one stored prediction such that the sample check fails (abs dQWK > 1e-3) and the whole-fold
    # check passes (abs dQWK <= 1e-3; agreement 399/400). The notebook computes exactly these quantities on the same
    # arrays, so the gate's own thresholds are used; among the candidates the widest margin on both sides is taken.
    cands = []
    for s in sample:
        xb, cb = gen['read_bag'](str(fake / 'UNI_PANDA_Features' / f'{s}.h5'), DIMS['UNI2-h'])
        p0 = rec['predictions'][pos[s]]
        if any(int(np.argmax(gen['probs_of'](m9, xb, cb, t9, v)[0])) != p0 for v in ('r1_02n_eval', 'amp_fp32in', 'fp32')):
            continue                                    # every forward variant must keep predicting the original grade
        for d in (1, -1):
            p1 = p0 + d
            if not 0 <= p1 <= 5:
                continue
            st_s = [p1 if x == s else rec['predictions'][pos[x]] for x in sample]
            st_f = [p1 if x == s else rec['predictions'][pos[x]] for x in ids_sorted]
            dq_s, dq_f = abs(q(y_s, pr_s) - q(y_s, st_s)), abs(q(y_f, pr_f) - q(y_f, st_f))
            if dq_s > 1e-3 and dq_f <= 1e-3:
                cands.append((min(dq_s - 1e-3, 1e-3 - dq_f), s, p0, p1, dq_s, dq_f))
    chosen = max(cands)[1:] if cands else None
    ok('T9 a one-grade change of one stored prediction exists that fails the sample check but not the whole-fold check',
       chosen is not None, f'slide {chosen[0][:8]}, {chosen[1]} -> {chosen[2]}: expected |dQWK| sample {chosen[3]:.5f}, '
                           f'whole fold {chosen[4]:.5f}' if chosen else '')
    s, p0, p1, _, _ = chosen
    i = pos[s]
    pv = list(rec['probs'][i])
    pv[p0], pv[p1] = pv[p1], pv[p0]                     # argmax moves from p0 to p1; still a probability vector
    rec['probs'][i], rec['predictions'][i] = pv, p1
    rec['outer_qwk_at_selected'] = q(rec['labels'], rec['predictions'])   # the stored file stays self-consistent
    json.dump(rec, open(pj, 'w'))
    print(f'fallback world: {len(w9["df"])} slides, 30 fold models in {time.time() - t_b:.1f} s; stored prediction of '
          f'{s[:8]} in {key} moved {p0} -> {p1}')

    def sample100(ns_):
        ns_['GATE_SAMPLE_PER_FOLD'] = 100

    out9 = WORK / 'o9'
    env_for(out9, fake)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ns9 = run({'__name__': 'r2_02_fallback'}, BASE_MARKERS + ALL_STEPS, patch=make_patch(w9, sample100))
    txt = buf.getvalue()
    g = json.load(open(out9 / 'gates' / 'checkpoint_reproduction_UNI2-h.json'))
    r = g['results'][key]
    others = [g['results'][x] for x in g['current_entries'] if x != key]
    s0, wf = r['sample']['tried']['r1_02n_eval'], r['whole_fold']['tried']['r1_02n_eval'] if r['whole_fold'] else None
    ok('T9 the model fails on the 100-slide sample (agreement 0.99, abs dQWK > 1e-3)',
       r['sample']['pass'] is False and r['n_sample'] == 100 and s0['agreement'] == 0.99 and s0['abs_dqwk'] > 1e-3 and
       set(r['sample']['tried']) == {'r1_02n_eval', 'amp_fp32in', 'fp32'}, f"sample agreement {s0['agreement']}, abs dQWK {s0['abs_dqwk']:.5f}")
    ok('T9 the whole-fold check ran (400 slides, all three variants) and decided PASS with r1_02n_eval',
       r['decided_by'] == 'whole_fold' and wf is not None and r['whole_fold']['n'] == 400 and r['n_fold'] == 400 and
       set(r['whole_fold']['tried']) == {'r1_02n_eval', 'amp_fp32in', 'fp32'} and r['whole_fold']['pass'] and
       r['pass'] and r['variant'] == 'r1_02n_eval' and wf['agreement'] == 0.9975 and wf['abs_dqwk'] <= 1e-3,
       f"whole-fold agreement {wf['agreement'] if wf else None}, abs dQWK {wf['abs_dqwk'] if wf else float('nan'):.5f}")
    ok('T9 every other model decided on the sample; the gate table lists the fallback',
       g['PASS'] and g['whole_fold_fallback'] == [key] and g['decided_by'] == {'sample': 29, 'whole_fold': 1} and
       all(x['decided_by'] == 'sample' and x['pass'] for x in others))
    lines = [ln for ln in txt.splitlines() if key in ln]
    ok('T9 the gate printed the sample failure and the whole-fold decision for the model',
       any('FAIL on the sample' in ln for ln in lines) and any('whole fold (400)' in ln and 'PASS on the whole fold' in ln for ln in lines),
       ' || '.join(ln.strip()[:150] for ln in lines[:3]))
    fin = txt[txt.find('decided on the WHOLE held-out fold'):]
    ri = [json.load(open(p)) for p in out9.glob('run_info_*.json')]
    fv = ri[0]['gate_whole_fold_fallback']['UNI2-h'].get(key) if ri else None
    ok('T9 the final cell lists the model with its sample and whole-fold values; run_info records both levels',
       f'UNI2-h {key}: sample (100, r1_02n_eval) agreement 0.9900' in fin and 'whole fold (400, r1_02n_eval) agreement 0.9975' in fin
       and '-> PASS' in fin and fv is not None and fv['sample']['r1_02n_eval']['n'] == 100 and fv['whole_fold']['r1_02n_eval']['n'] == 400
       and ri[0]['gate_decided_by'] == {'UNI2-h': {'sample': 29, 'whole_fold': 1}},
       [ln.strip() for ln in fin.splitlines()[1:2]])
    O = pd.read_csv(out9 / 'removed_slides_predictions_UNI2-h.csv', dtype={'slide_id': str, 'fold_model_used': str})
    prim = O[O['arm'] == 'primary']
    ok('T9 the run carried on: 5 removed slides x 6 model sets x 2 arms scored, primary arm routed to the own fold',
       len(O) == 5 * 6 * 2 and (prim['fold_model_used'].astype(int) == prim['fold_label']).all() and 'Done. Files are in' in txt)
    del ns9, gen


def main():
    global CELLS
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', action='store_true')
    a = ap.parse_args()
    t_start = time.time()
    CELLS = code_cells()
    print(f'Notebook: {NB}, {len(CELLS)} code cells:', [marker(s) for s in CELLS])
    print(f'Work folder: {WORK}')
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    t0_real_param_counts()

    world = build_world(WORK)
    fake = world['fake']
    env_for(WORK / 'o0', fake)
    gen = run({'__name__': 'r2_02_gen'}, BASE_MARKERS, patch=make_patch(world), quiet=True)
    t1_real_selection(gen)
    t_b = time.time()
    build_models(world, gen)
    print(f'synthetic world: {len(world["df"])} slides, 90 fold models in {time.time() - t_b:.1f} s')

    # ---- T2: full run ----
    out1 = WORK / 'o1'
    env_for(out1, fake)
    ns = run({'__name__': 'r2_02_full'}, BASE_MARKERS + ALL_STEPS, patch=make_patch(world))
    check_full_outputs(out1, world, gen, ns)

    # ---- T3a: second Run all of steps 4-6 ----
    f_out = out1 / 'removed_slides_predictions_UNI2-h.csv'
    h_before = sha(f_out)
    g_before = json.load(open(out1 / 'gates' / 'checkpoint_reproduction_UNI2-h.json'))['results']
    parts_before = {p.name: sha(p) for p in (out1 / 'parts' / 'UNI2-h').glob('*.csv')}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run(ns, ['step4', 'step5', 'step6'])
    txt = buf.getvalue()
    ok('T3 resume: gate re-used (90 re-used, 0 to evaluate) and nothing re-scored (0 to run)',
       'UNI2-h: 90 fold models re-used from an earlier PASS; 0 to evaluate' in txt and '15 of 15 removed slides already scored' in txt
       and '; 0 to run' in txt)
    ok('T3 resume: gate results, part files and outputs unchanged',
       json.load(open(out1 / 'gates' / 'checkpoint_reproduction_UNI2-h.json'))['results'] == g_before and
       {p.name: sha(p) for p in (out1 / 'parts' / 'UNI2-h').glob('*.csv')} == parts_before and sha(f_out) == h_before)

    # ---- T3b: interrupted scoring, then resume ----
    out2 = WORK / 'o2'
    env_for(out2, fake)
    ns2 = run({'__name__': 'r2_02_interrupt'}, BASE_MARKERS + ['step1', 'step2', 'step2b', 'step3', 'step4'],
              patch=make_patch(world), quiet=True)
    real_read_bag, calls, lock = ns2['read_bag'], {'n': 0}, threading.Lock()

    def flaky_read_bag(path, dim):
        with lock:                                     # the loader runs in two threads
            calls['n'] += 1
            fail = calls['n'] == 12
        if fail:
            raise RuntimeError('simulated disconnect')
        return real_read_bag(path, dim)

    ns2['read_bag'] = flaky_read_bag
    try:
        run(ns2, ['step5'], quiet=True)
        interrupted = False
    except RuntimeError as e:
        interrupted = 'simulated disconnect' in str(e)
    ns2['read_bag'] = real_read_bag
    part_rows = sum(len(pd.read_csv(p)) for p in (out2 / 'parts' / 'UNI2-h').glob('*.csv'))
    ok('T3 interruption: scoring stopped part-way with some rows flushed', interrupted and 0 < part_rows < 90 * 15,
       f'{part_rows} rows on disk')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run(ns2, ['step5', 'step6'])
    m = [ln for ln in buf.getvalue().splitlines() if 'removed slides already scored' in ln]
    ok('T3 resumed run skipped the finished slides', bool(m) and not m[0].startswith('UNI2-h: 0 of'), m[0] if m else '')
    o1 = pd.read_csv(f_out, dtype={'slide_id': str})
    o2 = pd.read_csv(out2 / 'removed_slides_predictions_UNI2-h.csv', dtype={'slide_id': str})
    pd.testing.assert_frame_equal(o1, o2)
    ok('T3 interrupted + resumed outputs identical to the uninterrupted run', True)

    # ---- T4: corrupted checkpoint fails on the sample and on the whole fold; nothing is scored ----
    ck = fake / 'CLAM_TR_Results/revision_R1/seed43_nested/UNI2-h/checkpoints/RetNet_bestHP_seed43_fold2_selected.pt'
    backup = ck.read_bytes()
    d = torch.load(ck, map_location='cpu', weights_only=False)
    d['model_state_dict']['classifier.weight'] = torch.roll(d['model_state_dict']['classifier.weight'], 1, dims=0)
    d['model_state_dict']['classifier.bias'] = torch.roll(d['model_state_dict']['classifier.bias'], 1, dims=0)
    torch.save(d, ck)
    out3 = WORK / 'o3'
    env_for(out3, fake)
    failed_msg = ''
    try:
        run({'__name__': 'r2_02_badckpt'}, BASE_MARKERS + ALL_STEPS, patch=make_patch(world), quiet=True)
    except AssertionError as e:
        failed_msg = str(e)
    finally:
        ck.write_bytes(backup)
    ok('T4 corrupted checkpoint: GATE FAILED names the model, decided on the whole fold, and no removed slide was scored',
       'GATE FAILED (checkpoint reproduction, UNI2-h)' in failed_msg and 'nested|43|RetNet_bestHP|2' in failed_msg and
       "decided on ['whole_fold']" in failed_msg and not list((out3 / 'parts').glob('**/*.csv')), failed_msg[:200])
    g3 = json.load(open(out3 / 'gates' / 'checkpoint_reproduction_UNI2-h.json'))
    r3 = g3['results']['nested|43|RetNet_bestHP|2']
    ok('T4 gate table: sample FAIL and whole-fold FAIL both recorded (12 slides, three variants each)',
       g3['PASS'] is False and r3['decided_by'] == 'whole_fold' and r3['sample']['pass'] is False and
       r3['whole_fold']['pass'] is False and r3['whole_fold']['n'] == 12 and len(r3['whole_fold']['tried']) == 3 and
       r3['whole_fold']['tried']['r1_02n_eval']['agreement'] < 0.99, f"whole-fold agreement {r3['whole_fold']['tried']['r1_02n_eval']['agreement']}")

    # ---- T5: routing unit tests ----
    pc = [f'prob_{i}' for i in range(6)]
    rem5 = pd.DataFrame({'slide_id': ['a', 'b'], 'fold_label': [0, 3]})
    rows = []
    for sid in ('a', 'b'):
        for k in range(5):
            p = np.full(6, 0.1)
            p[k] = 0.5
            rows.append(dict(encoder='X', seed=1, exp='RetNet_bestHP', fold=k, slide_id=sid, n_patches=5, feature_source='f',
                             forward_variant='fp32', **{c: v for c, v in zip(pc, p)}))
    p5 = pd.DataFrame(rows)
    pr = ns['primary_from_parts'](p5, rem5).set_index('slide_id')
    ok('T5 primary arm picks fold 0 for a slide with fold label 0 and fold 3 for fold label 3',
       pr.loc['a', 'fold'] == 0 and pr.loc['b', 'fold'] == 3 and pr.loc['b', 'prob_3'] == 0.5)
    for what, bad in (('missing own-fold model', p5[~((p5['slide_id'] == 'b') & (p5['fold'] == 3))]),
                      ('duplicated own-fold row', pd.concat([p5, p5.iloc[[0]]], ignore_index=True))):
        try:
            ns['primary_from_parts'](bad, rem5)
            raised = False
        except AssertionError:
            raised = True
        ok(f'T5 primary arm stops on a {what}', raised)
    try:
        ns['secondary_from_parts'](p5[~((p5['slide_id'] == 'b') & (p5['fold'] == 3))])
        raised = False
    except AssertionError:
        raised = True
    ok('T5 secondary arm stops when a slide lacks one of the five fold models', raised)

    # ---- T6: the local analysis script on the notebook outputs ----
    an = import_analysis()
    ref = {'seedcells': {}}
    for seed in SEEDS:
        for agg in AGGS6:
            folds = [json.load(open(fake / f'CLAM_TR_Results/revision_R1/seed{seed}_nested/UNI2-h/predictions/{agg}_bestHP_fold{k}_predictions.json'))
                     for k in range(5)]
            y = np.concatenate([f['labels'] for f in folds])
            p = np.concatenate([f['predictions'] for f in folds])
            ref['seedcells'][f'{seed}|UNI2-h|{agg}'] = {'pooled_oof': float(an.qwk(y, p)),
                                                        'fold_qwks': [float(an.qwk(f['labels'], f['predictions'])) for f in folds]}
    ref_path = WORK / 'ref.json'
    ref_path.write_text(json.dumps(ref))
    res = an.run_analysis(out1, ref_path, WORK / 'an_out')
    ok('T6 analysis: every check passes on the notebook outputs (reference, routing, totals, disjointness)',
       res['n_failed'] == 0, f"{res['n_checks']} checks")
    cell = res['encoders']['UNI2-h']['per_seed']['primary']['SpatialAdd']['44']
    ok('T6 analysis: n_all = 75 and QWK on all slides equal to the notebook quick summary',
       cell['n_all'] == 75 and abs(cell['qwk_all'] - float(pd.read_csv(out1 / 'summary_quick_UNI2-h.csv').query(
           "seed == 44 and agg == 'SpatialAdd' and arm == 'primary'")['qwk_all'].iloc[0])) < 1e-12)
    ok('T6 analysis report written', (WORK / 'an_out' / 'r2_02_report.md').exists() and (WORK / 'an_out' / 'r2_02_results.json').exists())

    # ---- T7: UNI v1 arm ----
    t7_uni_v1(world, ns, gen)

    # ---- T8: DRY_RUN ----
    out5 = WORK / 'o5'
    env_for(out5, fake)
    os.environ.pop('R2_OUT')           # DRY_RUN chooses its own folder under R2_DRIVE
    run({'__name__': 'r2_02_dry'}, BASE_MARKERS + ALL_STEPS, patch=make_patch(world), dry_run=True, quiet=True)
    dry_out = fake / 'CLAM_TR_Results/revision_R2/dryrun/removed_slides'
    O = pd.read_csv(dry_out / 'removed_slides_predictions_UNI2-h.csv', dtype={'slide_id': str})
    g = json.load(open(dry_out / 'gates' / 'checkpoint_reproduction_UNI2-h.json'))
    ok('T8 DRY_RUN: one model set (5 fold models), 2 removed slides per fold, both arms, dry-run folder, no fallback',
       len(O) == 10 * 2 and set(O['exp']) == {'SpatialMultRetNet_bestHP'} and set(O['seed']) == {42} and
       g['dry_run'] and len(g['current_entries']) == 5 and all(r['n_sample'] == 3 and r['decided_by'] == 'sample'
                                                                for r in g['results'].values()))
    ok('T8 DRY_RUN wrote nothing to the full-run folder', not (fake / 'CLAM_TR_Results/revision_R2/removed_slides').exists())

    # ---- T9: whole-fold fallback ----
    del ns, ns2
    t9_whole_fold_fallback(gen)

    print(f"\n{sum(r[1] for r in RESULTS)} of {len(RESULTS)} checks passed in {time.time() - t_start:.0f} s")
    try:
        import psutil
        print(f'peak working set of this process: {psutil.Process().memory_info().peak_wset / 1e9:.2f} GB')
    except Exception:
        pass
    if not a.keep:
        shutil.rmtree(WORK, ignore_errors=True)
    print('ALL TESTS PASSED')


class _FakeSlide:
    '''Minimal OpenSlide stand-in: an RGB array saved with numpy under a .tiff name; two levels (downsample 1 and 4).'''

    def __init__(self, path):
        self.img = np.load(path)
        h, w = self.img.shape[:2]
        self.level_count = 2
        self.level_downsamples = (1.0, 4.0)
        self.level_dimensions = ((w, h), (w // 4, h // 4))
        self.properties = {'openslide.objective-power': '20'}
        self._levels = [self.img, self.img[::4, ::4]]

    def read_region(self, loc, level, size):
        from PIL import Image
        ds = self.level_downsamples[level]
        x0, y0 = int(loc[0] / ds), int(loc[1] / ds)
        w, h = size
        a = np.full((h, w, 3), 255, np.uint8)
        src = self._levels[level][y0:y0 + h, x0:x0 + w]
        a[:src.shape[0], :src.shape[1]] = src
        return Image.fromarray(a).convert('RGBA')

    def close(self):
        pass


def _fake_tiff(path, tissue):
    rng = np.random.default_rng(int(hashlib.md5(str(path).encode()).hexdigest()[:8], 16))
    img = np.full((1536, 1536, 3), 255, np.uint8)
    if tissue:
        img[:, :1024] = (np.array([200, 100, 150]) + rng.integers(-20, 20, size=(1536, 1024, 3))).clip(0, 255).astype(np.uint8)
    with open(path, 'wb') as f:
        np.save(f, img)


def t7_uni_v1(world, ns, gen):
    import cv2
    from PIL import Image
    fake = world['fake']
    ns['cv2'], ns['Image'] = cv2, Image
    ns['openslide'] = types.SimpleNamespace(OpenSlide=_FakeSlide)

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.pool = torch.nn.AdaptiveAvgPool2d(2)
            self.fc = torch.nn.Linear(12, DIMS['UNI'])

        def forward(self, x):
            return self.fc(self.pool(x).flatten(1))

    stub = Stub().eval()
    pre = ns['SlidePreprocessor'](patch_size=256, target_mag=20, min_tissue_ratio=0.5, sat_thresh=8, median_blur=7, morph_close=4,
                                  white_sat_thresh=5, black_rgb_thresh=40)
    # (a) verdict rules
    row = dict(same_tiling_as_cache=True, n_patches=24, n_patches_cache=24, level=0, read_size=256, objective_power=20.0,
               cos_min=0.999995)
    v = ns['uni_v1_gate_verdict']
    ok('T7 gate verdict: pass; G5 fails on a different tiling; G11 fails at cosine 0.99999 (strict >)',
       v([row], 1)['PASS'] and not v([dict(row, same_tiling_as_cache=False)], 1)['PASS'] and
       not v([dict(row, cos_min=0.99999)], 1)['PASS'] and not v([row], 2)['PASS'])
    # (b) extraction with the verbatim SlidePreprocessor + reproduction gate
    gdir = fake / 'PANDA_Subset_9128' / 'images'
    gdir.mkdir(parents=True, exist_ok=True)
    gate_ids = [hexid(9001), hexid(9002)]
    for sid in gate_ids:
        _fake_tiff(gdir / f'{sid}.tiff', True)
        f_, c_, info = ns['extract_uni_v1_slide'](str(gdir / f'{sid}.tiff'), pre, stub)
        torch.save({'features': f_, 'coords': c_}, fake / 'UNI_features' / f'{sid}.pt')
    ok('T7 extraction: 24 patches of 256 px at level 0, features [N, D] float32, coordinates float32',
       info['n_patches'] == 24 and info['level'] == 0 and info['read_size'] == 256 and f_.shape == (24, DIMS['UNI'])
       and f_.dtype == torch.float32 and c_.dtype == torch.float32)
    local = WORK / 'o1' / '_local_tmp'
    g = ns['run_uni_v1_reproduction_gate'](stub, pre, gate_ids, [str(gdir)], str(fake / 'UNI_features'), str(local))
    ok('T7 reproduction gate PASS on identical re-extraction (G5 and G11)', g['PASS'] and g['G5_same_tiling'] and g['G11_cosine'],
       f"min cosine {min(r['cos_min'] for r in g['rows']):.8f}")
    p2 = fake / 'UNI_features' / f'{gate_ids[1]}.pt'
    orig = p2.read_bytes()
    d = torch.load(p2, weights_only=False)
    torch.save({'features': d['features'] + 0.3 * torch.randn_like(d['features']), 'coords': d['coords']}, p2)
    g11 = ns['run_uni_v1_reproduction_gate'](stub, pre, gate_ids, [str(gdir)], str(fake / 'UNI_features'), str(local))
    torch.save({'features': d['features'], 'coords': d['coords'] + 256}, p2)
    g5 = ns['run_uni_v1_reproduction_gate'](stub, pre, gate_ids, [str(gdir)], str(fake / 'UNI_features'), str(local))
    p2.write_bytes(orig)
    ok('T7 reproduction gate fails on changed cached features (G11) and on changed coordinates (G5)',
       (not g11['PASS']) and g11['G5_same_tiling'] and (not g11['G11_cosine']) and (not g5['PASS']) and not g5['G5_same_tiling'])
    # (c) extraction of removed slides with resume and exclusion
    rdir = fake / 'PANDA_removed_1488' / 'images'
    rdir.mkdir(parents=True, exist_ok=True)
    items = []
    for sid, tissue in [(hexid(9101), True), (hexid(9102), False), (hexid(9103), True)]:
        _fake_tiff(rdir / f'{sid}.tiff', tissue)
        items.append({'slide_id': sid, 'raw_image': str(rdir / f'{sid}.tiff')})
    cache, record = WORK / 'o1' / 'uni_v1_test_cache', WORK / 'o1' / 'progress' / 'uni_v1_test.json'
    done, rec = ns['extract_removed_uni_v1'](stub, pre, items, str(cache), str(local), str(record))
    t_mod = {p.name: p.stat().st_mtime_ns for p in cache.glob('*.pt')}
    d1 = torch.load(cache / f'{hexid(9101)}.pt', weights_only=False)
    ok('T7 extraction of removed slides: 2 with features, the slide without tissue excluded (< 10 patches)',
       sorted(done) == sorted([hexid(9101), hexid(9103)]) and list(rec['excluded']) == [hexid(9102)] and
       d1['features'].shape == (24, DIMS['UNI']) and d1['coords'].dtype == torch.float32)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        done2, _ = ns['extract_removed_uni_v1'](stub, pre, items, str(cache), str(local), str(record))
    ok('T7 extraction resume: nothing re-extracted, files untouched',
       '3 of 3 removed slides done or excluded; 0 to run' in buf.getvalue() and sorted(done2) == sorted(done) and
       {p.name: p.stat().st_mtime_ns for p in cache.glob('*.pt')} == t_mod)
    # (d) availability decision of Step 2
    scored = sorted(set(world['df'][world['df']['removed']]['image_id']) - {world['no_feat']})
    for sid in scored:
        (rdir / f'{sid}.tiff').write_bytes(b'')

    def raw_dirs(ns_):
        ns_['RAW_IMAGE_DIRS'] = [str(rdir).replace('\\', '/')]

    env_for(WORK / 'o4', fake)
    nsa = run({'__name__': 'r2_02_avail'}, BASE_MARKERS + ['step1', 'step2'], patch=make_patch(world, raw_dirs), quiet=True)
    arm_all = nsa['UNI_V1_ARM'] and nsa['ENCODERS_TO_RUN'] == ['UNI2-h', 'UNI']
    (rdir / f'{scored[0]}.tiff').unlink()
    env_for(WORK / 'o4b', fake)
    nsb = run({'__name__': 'r2_02_avail2'}, BASE_MARKERS + ['step1', 'step2'], patch=make_patch(world, raw_dirs), quiet=True)
    ok('T7 Step 2: the UNI v1 arm runs only when every required raw image is found (15 of 15 yes, 14 of 15 no)',
       arm_all and not nsb['UNI_V1_ARM'] and nsb['AVAILABILITY']['UNI']['n_required_with_raw_image'] == 14 and
       nsb['ENCODERS_TO_RUN'] == ['UNI2-h'])


if __name__ == '__main__':
    main()
