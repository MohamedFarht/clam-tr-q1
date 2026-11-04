"""Build R1_07_frozen_tumour_control.ipynb (NCA revision R1, preparation-shift control; matrix rows R2-6a/6b/6d, R3-2).

Frozen PRIMARY-TUMOUR Tissue Slides (sample type 01, slide code TS*) of the labelled TCGA-PRAD patients are streamed from
GDC, featurised with OUR UNI v1 pipeline (the T2_2 phase-3 code, target_mag = 20 passed explicitly), run through every
UNI v1 fold model (v20 seed 42 + any nested seeds), and paired with the same patients' FFPE diagnostic-slide predictions.
Optional UNI2-h half: the same slides through the reproduced provider (CLAM) pipeline + UNI2-h fold models, only if
R1_05 recorded PASS for gates B20, B21 and the checkpoint-reproduction gate.

Shared cell texts are imported from make_nb05_uni2h_tcga.py so both notebooks run identical helper/pipeline code.
Usage:  python make_nb07_frozen_tumour_control.py [PROJECT_ROOT]
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import make_nb05_uni2h_tcga as nb5  # noqa: E402

DEFAULT_ROOT = nb5.DEFAULT_ROOT


def t2_2_pipeline_cell(root):
    """T2_2 phase-3 cell 11 (SlidePreprocessor + UNIv1Encoder), verbatim."""
    nb = json.loads((root / "CLAM-master/final-code/07-q1-sprint/T2_2_phase3_tcga_prad_benign_extraction_colab.ipynb")
                    .read_text(encoding="utf-8"))
    src = "".join(nb["cells"][11]["source"])
    assert "class SlidePreprocessor" in src and "class UNIv1Encoder" in src and "target_mag=5" in src
    assert nb5.TOKEN_RE.search(src) is None
    return src


MD_HEADER_07 = r"""
# NCA revision R1-07: frozen-tumour preparation-shift control (patient-paired FFPE DX vs frozen tumour Tissue Slides)

**Answers:** Reviewer 2 comments 6a/6b/6d and Reviewer 3 point 2 (the frozen-section confound must be separated from miscalibration). The benign TCGA material is frozen Tissue Slides (sample type 11) while every cancer slide is an FFPE diagnostic slide, so benign-side behaviour mixes biology and preparation. This notebook holds the biology fixed: **frozen primary-tumour Tissue Slides (sample type 01, slide code `TS*`) of the same patients** whose FFPE DX slides are in the labelled cohort.

**Steps**
1. GDC query (public API, no token): TCGA-PRAD, `data_type = Slide Image`, `experimental_strategy = Tissue Slide`, sample type `Primary Tumor`, restricted to the 380 labelled patients -> `manifest.tsv`.
2. Stream each slide from GDC (one at a time, next one prefetched, deleted after use), extract **UNI v1 features with our pipeline** (T2_2 phase-3 code; `target_mag = 20` passed explicitly, because the class default is 5), run all UNI v1 fold models (v20 seed 42 + nested seeds when present). Features stay on the local disk; only probabilities and per-slide patch counts go to Drive.
3. Patient-paired table: E[ISUP] and argmax on DX vs TS, signed difference, same label; mean paired shift with a patient bootstrap CI and the Wilcoxon signed-rank test -> `paired_dx_vs_ts.csv`, `paired_summary.csv`.
4. Optional UNI2-h half: only if R1_05 wrote PASS for gates B20, B21 and the checkpoint gate; the same slides through the reproduced provider (CLAM) pipeline + UNI2-h fold models.

**Gates:** G07a (as R1_01) every UNI v1 checkpoint's recorded QWK equals the QWK of its PANDA prediction file; G07b the v20 RetNet UNI v1 ensemble reproduces the published `predictions_20x.csv` probabilities on 3 DX slides (max abs difference <= 1e-3) before any TS number is produced.

**Runtime:** ~0.4-1 min per Tissue Slide for UNI v1 (measured 0.43 min/slide for the 118 benign TS), about 1-2 h for ~100-200 slides; +2-4 min per slide for the UNI2-h half. Resume-safe: re-run all cells after a disconnect. **Writes only to** `CLAM_TR_Results/revision_R1/frozen_tumour_control/`. The Hugging Face token (needed for the gated UNI / UNI2-h weights) is set in the setup cell (paste it into that cell, or add a Colab secret named `HF_TOKEN`).
"""

CELL_CONFIG_07 = r"""
# ---- Configuration ----
UNI2H_HALF = 'auto'      # 'auto': run the UNI2-h half only if R1_05 gates B20, B21 and the checkpoint gate passed; False: never
SLIDE_LIMIT = None       # e.g. 3 for a first subset proof; None = every manifest slide
N_BOOT = 10000
DRIVE = '/content/drive/MyDrive'
OUT7 = f'{DRIVE}/CLAM_TR_Results/revision_R1/frozen_tumour_control'
NOTEBOOK_NAME = 'R1_07_frozen_tumour_control'
R105_OUT = f'{DRIVE}/CLAM_TR_Results/revision_R1/tcga_uni2h_all6'
R101_OUT = f'{DRIVE}/CLAM_TR_Results/revision_R1/tcga_uni_all6'
LABELS_DX = f'{DRIVE}/TCGA_PRAD/labels.csv'
LABELS_TS_BENIGN = f'{DRIVE}/TCGA_PRAD/labels_benign.csv'
OUR_UNI_DX = f'{DRIVE}/CLAM_TR_Features/TCGA_PRAD/uni_20x'          # make_nb01.py FEAT_DIRS['cancer']
PRED_20X = f'{DRIVE}/CLAM_TR_Results/TCGA_PRAD/predictions_20x.csv'   # published RetNet UNI v1 ensemble (cancer DX)
V20_UNI = f'{DRIVE}/CLAM_TR_Results/v20_fullscale/UNI'
V20_UNI2H = f'{DRIVE}/CLAM_TR_Results/v20_fullscale/UNI2-h'
NESTED_ROOT = f'{DRIVE}/CLAM_TR_Results/revision_R1'
LOCAL_SLIDES, CLAM_WORK = '/content/r107_slides', '/content/r107_clam_work'
LOCAL_UNI_TS, LOCAL_UNI2H_TS = '/content/r107_uni_ts', '/content/r107_uni2h_ts'
FS_OURS = 'our_uni_v1_pipeline'
COHORT_TS = 'TS_tumour'
# T2_2 phase-3 extraction settings (identical to the DX / benign UNI v1 caches); target magnification EXPLICIT
EXTRACTION_CONFIG = {'patch_size': 256, 'target_magnification': 20, 'encoder_batch_size': 512 if VRAM_GB > 25 else 256,
                     'min_tissue_ratio': 0.5, 'sat_thresh': 8, 'median_blur': 7, 'morph_close': 4, 'white_sat_thresh': 5,
                     'black_rgb_thresh': 40, 'min_patches_per_slide': 10, 'aria2c_connections': 4}
ensure_r1_dir(OUT7)
for _d in (LOCAL_SLIDES, CLAM_WORK, LOCAL_UNI_TS, LOCAL_UNI2H_TS):
    os.makedirs(_d, exist_ok=True)
dx_labels = pd.read_csv(LABELS_DX)
PATIENTS = sorted(dx_labels['submitter_id'].unique())
PATIENT_LABEL = dx_labels.groupby('submitter_id')['isup_grade'].agg(lambda s: int(s.mode().iloc[0])).to_dict()
print(f'{len(dx_labels)} labelled DX slides from {len(PATIENTS)} patients; output {OUT7}')
"""

CELL_GDC_QUERY_07 = r"""
# ---- Step 1: GDC query -> frozen primary-tumour Tissue Slides of the labelled patients -> manifest.tsv ----
MANIFEST_TSV = f'{OUT7}/manifest.tsv'


def _gdc_post(url, payload):
    r = requests.post(url, json=payload, timeout=120,
                      headers={'Content-Type': 'application/json', 'User-Agent': 'clam-tr-nca-r1-07/1.0'})
    r.raise_for_status()
    return r.json()


_hits = gdc_query_all(_gdc_post)
_all_rows, _kept = gdc_hits_to_manifest(_hits, patients=PATIENTS)
_benign_uuids = set(pd.read_csv(LABELS_TS_BENIGN)['gdc_file_uuid'])
assert not ({r['gdc_file_uuid'] for r in _kept} & _benign_uuids), 'a tumour Tissue Slide overlaps the benign (sample 11) set'
MAN = pd.DataFrame(_kept, columns=list(_all_rows[0].keys()) if _all_rows else None)
MAN.to_csv(MANIFEST_TSV, sep='\t', index=False)
_kept_ids, _P, _reasons = {r['slide_id'] for r in _kept}, set(PATIENTS), {}
for r in _all_rows:
    if r['slide_id'] in _kept_ids:
        continue
    if not r['is_tumour_ts']:
        why = 'not a sample-01 TS slide'
    elif r['submitter_id'] != r['patient_from_barcode']:
        why = 'case / barcode mismatch'
    elif r['submitter_id'] not in _P:
        why = 'patient not in the labelled cohort'
    else:
        why = 'other'
    _reasons[why] = _reasons.get(why, 0) + 1
json_dump({'query': build_gdc_files_query()[1], 'n_hits': len(_hits), 'n_kept': len(MAN),
           'n_patients_kept': int(MAN['submitter_id'].nunique()) if len(MAN) else 0,
           'total_gb': float(MAN['file_size_bytes'].sum() / 1e9) if len(MAN) else 0.0,
           'largest_gb': float(MAN['file_size_bytes'].max() / 1e9) if len(MAN) else 0.0,
           'excluded_counts': _reasons, 'utc': now_utc()}, f'{OUT7}/gdc_query.json')
print(f'GDC: {len(_hits)} TCGA-PRAD primary-tumour Tissue-Slide image files; kept {len(MAN)} slides of '
      f"{MAN['submitter_id'].nunique() if len(MAN) else 0} labelled patients "
      f"({MAN['file_size_bytes'].sum() / 1e9 if len(MAN) else 0:.1f} GB; largest {MAN['file_size_bytes'].max() / 1e9 if len(MAN) else 0:.2f} GB)")
print('excluded:', _reasons)
print(f"slides per patient: {MAN.groupby('submitter_id').size().value_counts().sort_index().to_dict() if len(MAN) else {}}")
"""

CELL_UNI1_SETUP_07 = r"""
# ---- Our UNI v1 pipeline (T2_2 phase 3) instantiated at 20x, plus the T2_2 GPU encode loop ----
preprocessor = SlidePreprocessor(
    patch_size=EXTRACTION_CONFIG['patch_size'], target_mag=EXTRACTION_CONFIG['target_magnification'],
    min_tissue_ratio=EXTRACTION_CONFIG['min_tissue_ratio'], sat_thresh=EXTRACTION_CONFIG['sat_thresh'],
    median_blur=EXTRACTION_CONFIG['median_blur'], morph_close=EXTRACTION_CONFIG['morph_close'],
    white_sat_thresh=EXTRACTION_CONFIG['white_sat_thresh'], black_rgb_thresh=EXTRACTION_CONFIG['black_rgb_thresh'])
assert preprocessor.target_mag == 20 and preprocessor.patch_size == 256, \
    'the UNI v1 Tissue-Slide extraction must run at 20x / 256 px, like the DX and benign caches (class default is 5x)'
uni1_encoder = UNIv1Encoder().to(device).eval()
_GPU_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
_GPU_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def encode_uni_v1(patches, batch_size=None):
    # identical to the T2_2 phase-3 GPU loop: uint8 -> [0,1] -> bilinear 224 -> ImageNet normalisation -> UNI v1 (autocast)
    batch_size = batch_size or EXTRACTION_CONFIG['encoder_batch_size']
    patch_tensors = torch.from_numpy(np.stack(patches))
    feats = []
    with torch.inference_mode(), torch.amp.autocast('cuda'):
        for b in range(0, len(patch_tensors), batch_size):
            batch_gpu = patch_tensors[b:b + batch_size].to(device).permute(0, 3, 1, 2).float() / 255.0
            batch_gpu = F.interpolate(batch_gpu, size=(224, 224), mode='bilinear', align_corners=False)
            batch_gpu = (batch_gpu - _GPU_MEAN) / _GPU_STD
            feats.append(uni1_encoder(batch_gpu).float().cpu())
    return torch.cat(feats, dim=0)
"""

CELL_UNI1_MODELS_07 = r"""
# ---- UNI v1 fold models (v20 seed 42 + nested seeds) and gates G07a / G07b ----
UNI1_ENTRIES, UNI1_NOTES = discover_model_entries('UNI', V20_UNI, NESTED_ROOT)
for _n in UNI1_NOTES:
    print('NOTE:', _n)
_problems = []
for e in UNI1_ENTRIES:                       # G07a: as R1_01, recorded QWK == QWK of the PANDA prediction file
    rec = json.load(open(e['pred']))
    q = qwk_v20(rec['labels'], rec['predictions'])
    ref = json.load(open(e['meta']))['best_qwk'] if e['meta'] and os.path.exists(e['meta']) else rec.get('outer_qwk_at_selected')
    if ref is None or abs(float(ref) - q) > 1e-6:
        _problems.append((entry_key(e), ref, q))
assert not _problems, f'GATE G07a FAILED (checkpoint / prediction mismatch): {_problems[:5]}'
UNI1_MODELS = load_models(UNI1_ENTRIES, ENCODER_DIM['UNI'])
print(f'G07a PASSED: {len(UNI1_MODELS)} UNI v1 fold models match their recorded PANDA fold QWK')

_p20 = pd.read_csv(PRED_20X)
_retnet = [m for m in UNI1_MODELS if m[0]['protocol'] == 'v20_submitted' and m[0]['exp'] == 'RetNet_bestHP']
assert len(_retnet) == 5, 'the v20 RetNet UNI v1 fold models are required for gate G07b'
_check = [s for s in sorted(_p20['slide_id']) if os.path.exists(f'{OUR_UNI_DX}/{s}.pt')][:3]
G07B = {'tolerance': 1e-3, 'slides': [], 'utc': now_utc()}
for s in _check:
    f_, c_, _ = read_feature_file(f'{OUR_UNI_DX}/{s}.pt')
    x, c = torch.from_numpy(f_).to(device), torch.from_numpy(c_).to(device)
    P = np.mean([model_probs(m, x, c, t, 'fp32').cpu().numpy() for _, m, t in _retnet], axis=0)
    ref = _p20.loc[_p20['slide_id'] == s, [f'prob_isup_{i}' for i in range(N_CLASSES)]].values[0].astype(float)
    G07B['slides'].append({'slide_id': s, 'max_abs_diff': float(np.abs(P - ref).max()), 'argmax_equal': bool(P.argmax() == ref.argmax())})
G07B['PASS'] = bool(_check) and all(r['max_abs_diff'] <= G07B['tolerance'] and r['argmax_equal'] for r in G07B['slides'])
json_dump({'G07a': {'PASS': True, 'n_models': len(UNI1_MODELS), 'notes': UNI1_NOTES}, 'G07b': G07B}, f'{OUT7}/gates_r107.json')
print('G07b:', G07B['slides'])
assert G07B['PASS'], 'GATE G07b FAILED: our UNI v1 inference does not reproduce predictions_20x.csv; inspect this output'
print('G07b PASSED: the published RetNet UNI v1 TCGA probabilities are reproduced')
"""

CELL_UNI2H_DECISION_07 = r"""
# ---- Optional UNI2-h half: only if R1_05 established the reproduced pipeline (B20, B21) and the UNI2-h checkpoints ----
def _r105_gate(name):
    p = f'{R105_OUT}/gates/{name}'
    return json.load(open(p)) if os.path.exists(p) else None


G20, G21, GCK = (_r105_gate('B20_feature_level.json'), _r105_gate('B21_convention.json'),
                 _r105_gate('checkpoint_reproduction.json'))
uni2h_reasons = []
if UNI2H_HALF is False:
    uni2h_reasons.append('UNI2H_HALF = False')
if not (G20 and G20.get('PASS')):
    uni2h_reasons.append('R1_05 gate B20 not run or FAIL')
if not (G21 and G21.get('PASS')):
    uni2h_reasons.append('R1_05 gate B21 not run or FAIL')
if not (GCK and GCK.get('PASS')):
    uni2h_reasons.append('R1_05 checkpoint-reproduction gate not run or FAIL')
UNI2H_MODELS, VARIANT = [], None
if not uni2h_reasons:
    VARIANT = dict(G20['selected'])
    _ents, _notes = discover_model_entries('UNI2-h', V20_UNI2H, NESTED_ROOT)
    _res = GCK.get('results', {})
    _ok = [e for e in _ents if _res.get(entry_key(e), {}).get('pass') and _res[entry_key(e)].get('fingerprint') == fingerprint(e['ckpt'])]
    _groups = {}
    for e in _ok:
        _groups.setdefault((e['protocol'], e['seed'], e['exp']), []).append(e)
    _ents_ok = [e for g in _groups.values() if len(g) == 5 for e in sorted(g, key=lambda e: e['fold'])]
    if _ents_ok:
        load_uni2h()
        UNI2H_MODELS = load_models(_ents_ok, ENCODER_DIM['UNI2-h'])
    else:
        uni2h_reasons.append('no complete set of UNI2-h fold models passed the R1_05 checkpoint gate')
UNI2H_GO = not uni2h_reasons
print('=' * 90)
print(f"UNI2-h half: {'RUN with variant ' + VARIANT['key'] + f' ({len(UNI2H_MODELS)} fold models)' if UNI2H_GO else 'SKIPPED: ' + '; '.join(uni2h_reasons)}")
print('=' * 90)
"""

CELL_EXTRACT_07 = r"""
# ---- Step 2: stream each tumour Tissue Slide -> our UNI v1 features (+ reproduced UNI2-h) -> fold models -> delete ----
PART_TS = PartFile(f'{OUT7}/per_fold_probs_ts_tumour.csv', INFER_COLS, INFER_KEY)
COUNTS = PartFile(f'{OUT7}/patch_counts.csv', ['slide_id', 'patient', 'encoder', 'feature_source', 'status', 'mag',
                                              'n_patches', 'size_gb', 'download_s', 'extract_s', 'utc'], ['slide_id', 'encoder'])
PROG_JSON = f'{OUT7}/progress.json'
prog = json.load(open(PROG_JSON)) if os.path.exists(PROG_JSON) else {}
FINAL = {'ok', 'insufficient_tissue', 'no_patches'}


def _rows_done(sid, models, fs):
    return all(PART_TS.has({'protocol': e['protocol'], 'seed': int(e['seed']), 'exp': e['exp'], 'fold': int(e['fold']),
                            'slide_id': sid, 'cohort': COHORT_TS, 'feature_source': fs}) for e, _, _ in models)


def _needs(sid):
    st = prog.get(sid, {})
    n1 = not (st.get('UNI') in ('insufficient_tissue',) or (st.get('UNI') == 'ok' and _rows_done(sid, UNI1_MODELS, FS_OURS)))
    n2 = UNI2H_GO and not (st.get('UNI2-h') == 'no_patches' or (st.get('UNI2-h') == 'ok' and _rows_done(sid, UNI2H_MODELS, FS_REPRO)))
    dl = (n1 and not os.path.exists(f'{LOCAL_UNI_TS}/{sid}.pt')) or (n2 and not os.path.exists(f'{LOCAL_UNI2H_TS}/{sid}.h5'))
    return n1, n2, dl


_man = pd.read_csv(MANIFEST_TSV, sep='\t').sort_values('slide_id')
if SLIDE_LIMIT:
    _man = _man.head(SLIDE_LIMIT)
todo = [r for r in _man.itertuples() if any(_needs(r.slide_id)[:2])]
print(f'{len(_man)} manifest slides, {len(todo)} still to process (UNI2-h half {"on" if UNI2H_GO else "off"})')
_dl = [_needs(r.slide_id)[2] for r in todo]
_procs = {}


def _prefetch(j):
    while j < len(todo) and not _dl[j]:
        j += 1
    if j < len(todo) and j not in _procs:
        r = todo[j]
        _procs[j] = start_download(r.gdc_file_uuid, f'{LOCAL_SLIDES}/{r.slide_id}', r.slide_id + '.svs')


_prefetch(0)
_t_loop = time.time()
for j, r in enumerate(todo):
    sid, d = r.slide_id, f'{LOCAL_SLIDES}/{r.slide_id}'
    label, patient = int(PATIENT_LABEL[r.submitter_id]), r.submitter_id
    need1, need2, need_dl = _needs(sid)
    st = prog.setdefault(sid, {})
    path, t_dl = None, 0.0
    if need_dl:
        t0 = time.time()
        path = finish_download(_procs.pop(j, None), r.gdc_file_uuid, d, sid + '.svs', int(r.file_size_bytes))
        t_dl = time.time() - t0
    _prefetch(j + 1)
    pt_local, h5_local = f'{LOCAL_UNI_TS}/{sid}.pt', f'{LOCAL_UNI2H_TS}/{sid}.h5'
    if need1 and not os.path.exists(pt_local) and path:
        t0 = time.time()
        try:
            slide = openslide.OpenSlide(path)
            patches, coords = preprocessor.extract_patches_and_coords(slide)
            slide.close()
            if len(patches) < EXTRACTION_CONFIG['min_patches_per_slide']:
                st['UNI'] = 'insufficient_tissue'
            else:
                feats = encode_uni_v1(patches)
                torch.save({'features': feats, 'coords': torch.tensor(coords, dtype=torch.float32)}, pt_local)
                st['UNI'] = 'ok'
            n1 = len(patches)
            del patches
        except Exception as e:
            st['UNI'], n1 = f'error: {type(e).__name__}: {e}', None
        COUNTS.rows = [x for x in COUNTS.rows if not (x['slide_id'] == sid and x['encoder'] == 'UNI')]
        COUNTS.done.discard((sid, 'UNI'))
        COUNTS.add({'slide_id': sid, 'patient': patient, 'encoder': 'UNI', 'feature_source': FS_OURS, 'status': st['UNI'],
                    'mag': None, 'n_patches': n1, 'size_gb': round(int(r.file_size_bytes) / 1e9, 3),
                    'download_s': round(t_dl, 1), 'extract_s': round(time.time() - t0, 1), 'utc': now_utc()})
    if need1 and os.path.exists(pt_local):
        st['UNI'] = 'ok'
        infer_slides([(sid, label, pt_local)], UNI1_MODELS, PART_TS, COHORT_TS, FS_OURS, 'UNI', 'fp32')
    if need2 and not os.path.exists(h5_local) and path:
        try:
            res = process_slide_reproduced(sid, path, h5_local, VARIANT, CLAM_WORK, NOTEBOOK_NAME)
        except Exception as e:
            res = {'status': f'error: {type(e).__name__}: {e}'}
        st['UNI2-h'] = res['status']
        COUNTS.rows = [x for x in COUNTS.rows if not (x['slide_id'] == sid and x['encoder'] == 'UNI2-h')]
        COUNTS.done.discard((sid, 'UNI2-h'))
        COUNTS.add({'slide_id': sid, 'patient': patient, 'encoder': 'UNI2-h', 'feature_source': FS_REPRO,
                    'status': res['status'], 'mag': res.get('mag'), 'n_patches': res.get('n'),
                    'size_gb': round(int(r.file_size_bytes) / 1e9, 3), 'download_s': round(t_dl, 1),
                    'extract_s': res.get('t_extract'), 'utc': now_utc()})
    if need2 and os.path.exists(h5_local):
        st['UNI2-h'] = 'ok'
        infer_slides([(sid, label, h5_local)], UNI2H_MODELS, PART_TS, COHORT_TS, FS_REPRO, 'UNI2-h', 'fp32')
    shutil.rmtree(d, ignore_errors=True)
    COUNTS.flush()
    PART_TS.flush()
    json_dump(prog, PROG_JSON)
    el = (time.time() - _t_loop) / 60
    print(f"[{j + 1}/{len(todo)}] {sid[:24]} UNI {st.get('UNI')} UNI2-h {st.get('UNI2-h', '-')} | dl {t_dl:.0f}s | "
          f'{el / (j + 1):.2f} min/slide, eta {el / (j + 1) * (len(todo) - j - 1):.0f} min')
print('done:', {k: sum(1 for v in prog.values() if v.get('UNI') == k) for k in sorted({v.get('UNI') for v in prog.values()})})
"""

CELL_PAIRED_FUNCS_07 = r"""
# ---- Patient-paired analysis functions (pure pandas / numpy / scipy; CPU-tested) ----
import pandas as pd


def patient_id(slide_id):
    return str(slide_id)[:12]


def ensemble_slide_probs(df, group_cols):
    # mean softmax over the fold models of each (group, slide)
    return df.groupby(list(group_cols) + ['slide_id'], as_index=False)[PROB_COLS].mean()


def normalise_r101(df):
    # R1_01 per_fold_probs.csv (slide_id, cohort, true_isup, aggregator, fold, n_patches, ms, p0..p5) -> common schema
    d = df.rename(columns={f'p{i}': f'prob_{i}' for i in range(N_CLASSES)}).copy()
    if 'exp' not in d.columns and 'aggregator' in d.columns:
        d['exp'] = d['aggregator'].astype(str) + '_bestHP'
    if 'label' not in d.columns and 'true_isup' in d.columns:
        d['label'] = d['true_isup']
    if 'protocol' not in d.columns:
        d['protocol'] = 'v20_submitted'
    if 'seed' not in d.columns:
        d['seed'] = 42
    if 'cohort' in d.columns:
        d = d[d['cohort'].astype(str).isin(['cancer', 'DX'])]
    return d


def patient_level(ens, group_cols):
    e = ens.copy()
    e['patient'] = e['slide_id'].map(patient_id)
    agg = {**{c: 'mean' for c in PROB_COLS}, 'slide_id': 'count'}
    return e.groupby(list(group_cols) + ['patient'], as_index=False).agg(agg).rename(columns={'slide_id': 'n_slides'})


def paired_dx_ts(dx_pat, ts_pat, on_cols, patient_labels):
    m = dx_pat.merge(ts_pat, on=list(on_cols) + ['patient'], suffixes=('_dx', '_ts'))
    if m.empty:
        return m
    Pdx = m[[f'{c}_dx' for c in PROB_COLS]].values
    Pts = m[[f'{c}_ts' for c in PROB_COLS]].values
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


def bootstrap_mean_ci(x, n_boot=10000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(int(n_boot), x.size))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_summary(tab, group_cols, n_boot=10000, seed=0):
    from scipy.stats import wilcoxon
    rows = []
    for key, g in tab.groupby(list(group_cols)):
        key = key if isinstance(key, tuple) else (key,)
        s = g['shift_expected'].values.astype(float)
        lo, hi = bootstrap_mean_ci(s, n_boot, seed)
        try:
            p = float(wilcoxon(s, zero_method='wilcox', alternative='two-sided').pvalue) if np.any(s != 0) else 1.0
        except ValueError:
            p = float('nan')
        y = g['label'].values.astype(int)
        rows.append({**dict(zip(group_cols, key)), 'n_patients': int(len(g)), 'mean_shift_expected': float(s.mean()),
                     'ci95_lo': lo, 'ci95_hi': hi, 'median_shift_expected': float(np.median(s)), 'wilcoxon_p': p,
                     'mean_abs_shift_expected': float(np.abs(s).mean()), 'mean_shift_eisup': float(g['shift_eisup'].mean()),
                     'mean_shift_argmax': float(g['shift_argmax'].mean()),
                     'frac_same_label_eisup': float(g['same_label_eisup'].mean()),
                     'frac_same_label_argmax': float(g['same_label_argmax'].mean()),
                     'qwk_dx_eisup': qwk(y, g['dx_eisup'].values), 'qwk_ts_eisup': qwk(y, g['ts_eisup'].values),
                     'qwk_dx_argmax': qwk(y, g['dx_argmax'].values), 'qwk_ts_argmax': qwk(y, g['ts_argmax'].values)})
    return pd.DataFrame(rows)
"""

CELL_PAIRED_RUN_07 = r"""
# ---- Step 3: patient-paired DX (FFPE) vs frozen tumour TS predictions ----
_dx_frames = []
_r101 = f'{R101_OUT}/per_fold_probs.csv'
if os.path.exists(_r101):                   # UNI v1 DX, all six configurations (R1_01)
    _d = normalise_r101(pd.read_csv(_r101)).assign(encoder='UNI', dx_source='R1_01_uni_v1')
    _dx_frames.append(ensemble_slide_probs(_d, ['encoder', 'dx_source', 'protocol', 'seed', 'exp']))
else:                                        # published RetNet UNI v1 ensemble only
    _p = pd.read_csv(PRED_20X).rename(columns={f'prob_isup_{i}': f'prob_{i}' for i in range(N_CLASSES)})
    _p = _p.assign(encoder='UNI', dx_source='predictions_20x_retnet', protocol='v20_submitted', seed=42, exp='RetNet_bestHP')
    _dx_frames.append(_p[['encoder', 'dx_source', 'protocol', 'seed', 'exp', 'slide_id'] + PROB_COLS])
    print('R1_01 output not found: UNI v1 DX side = the published RetNet ensemble (predictions_20x.csv)')
_r105 = f'{R105_OUT}/per_fold_probs.csv'
if UNI2H_GO and os.path.exists(_r105):     # UNI2-h DX, both R1_05 arms
    _d = pd.read_csv(_r105)
    _d = _d[_d['cohort'] == 'DX'].assign(dx_source=lambda x: x['feature_source'])
    _dx_frames.append(ensemble_slide_probs(_d, ['encoder', 'dx_source', 'protocol', 'seed', 'exp']))
DX_ENS = pd.concat(_dx_frames, ignore_index=True)
TS_ENS = ensemble_slide_probs(PART_TS.frame().rename(columns={'feature_source': 'ts_source'}),
                              ['encoder', 'ts_source', 'protocol', 'seed', 'exp'])
_on = ['encoder', 'protocol', 'seed', 'exp']
DX_PAT = patient_level(DX_ENS, _on + ['dx_source'])
TS_PAT = patient_level(TS_ENS, _on + ['ts_source'])
PAIRED = paired_dx_ts(DX_PAT, TS_PAT, _on, PATIENT_LABEL)
PAIRED.to_csv(f'{OUT7}/paired_dx_vs_ts.csv', index=False)
_gcols = ['encoder', 'dx_source', 'ts_source', 'protocol', 'seed', 'exp']
SUMMARY = paired_summary(PAIRED, _gcols, n_boot=N_BOOT) if len(PAIRED) else pd.DataFrame()
SUMMARY.to_csv(f'{OUT7}/paired_summary.csv', index=False)
print(f"{PAIRED['patient'].nunique() if len(PAIRED) else 0} patients with both an FFPE DX and a frozen tumour TS prediction")
if len(SUMMARY):
    print(SUMMARY[_gcols + ['n_patients', 'mean_shift_expected', 'ci95_lo', 'ci95_hi', 'wilcoxon_p', 'frac_same_label_eisup',
                            'qwk_dx_eisup', 'qwk_ts_eisup']].round(4).to_string(index=False))
"""

CELL_SUMMARY_07 = r"""
# ---- Step 4: summary ----
json_dump({'notebook': NOTEBOOK_NAME, 'versions': VERSIONS, 'n_manifest': int(len(MAN)), 'uni2h_half': UNI2H_GO,
           'uni2h_reasons': uni2h_reasons, 'variant': VARIANT, 'n_uni1_models': len(UNI1_MODELS),
           'n_uni2h_models': len(UNI2H_MODELS), 'status_counts': {enc: {k: sum(1 for v in prog.values() if v.get(enc) == k)
                                                                       for k in sorted({str(v.get(enc)) for v in prog.values()})}
                                                                 for enc in ('UNI', 'UNI2-h')},
           'wall_min': (time.time() - T_START) / 60, 'utc': now_utc()}, f"{OUT7}/run_info_{now_utc().replace(':', '')}.json")
print('Files for the local analysis:')
for _f in ('manifest.tsv', 'gdc_query.json', 'gates_r107.json', 'per_fold_probs_ts_tumour.csv', 'patch_counts.csv',
           'paired_dx_vs_ts.csv', 'paired_summary.csv'):
    print(f'  {OUT7}/{_f}  {"(present)" if os.path.exists(f"{OUT7}/{_f}") else "(missing)"}')
print('Done.')
"""


def build_nb07(root=DEFAULT_ROOT, out_path=None):
    root = Path(root)
    out_path = Path(out_path) if out_path else root / "CLAM-master/final-code/09-nca-revision/R1_07_frozen_tumour_control.ipynb"
    m21, m23, m25 = nb5.v20_model_cells(root)
    md, code = nb5.md, nb5.code
    cells = [
        md(MD_HEADER_07),
        md("## Setup, shared helpers and configuration"),
        code(nb5.CELL_SETUP), code(nb5.CELL_HELPERS), code(nb5.CELL_PIPELINE_CONSTANTS), code(CELL_CONFIG_07),
        md("## Model code (verbatim from the v20 notebook cells 21, 23 and 25) and model tools"),
        code(m21), code(m23), code(m25), code(nb5.CELL_MODEL_TOOLS),
        md("## Step 1: GDC query for frozen primary-tumour Tissue Slides of the labelled patients"),
        code(CELL_GDC_QUERY_07),
        md("## Our UNI v1 pipeline (T2_2 phase-3 cell 11, verbatim) and gates G07a / G07b"),
        code(t2_2_pipeline_cell(root)), code(CELL_UNI1_SETUP_07), code(CELL_UNI1_MODELS_07),
        md("## Reproduced provider pipeline code (shared with R1_05) and the UNI2-h decision"),
        code(nb5.clam_cell(root)), code(nb5.CELL_UNI2H), code(nb5.CELL_GDC_REPRO), code(CELL_UNI2H_DECISION_07),
        md("## Step 2: streaming extraction + inference"),
        code(CELL_EXTRACT_07),
        md("## Step 3: patient-paired DX vs TS analysis"),
        code(CELL_PAIRED_FUNCS_07), code(CELL_PAIRED_RUN_07),
        md("## Step 4: summary"),
        code(CELL_SUMMARY_07),
    ]
    nb5.check_and_write(cells, out_path, gpu="L4")
    print("wrote", out_path, len(cells), "cells")
    return out_path


if __name__ == "__main__":
    build_nb07(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT)
