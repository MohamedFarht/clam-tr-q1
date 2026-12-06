"""Local test of R2_03_flop_counts.ipynb WITHOUT timm and fvcore (neither is installed on this PC, by design).

What is tested here (torch only):
  1  every code cell compiles (the generator also checks this);
  2  the constants, configuration, v20 model and tools cells run; the aggregator-build cell builds the six best-HP
     configurations at 1024-d and 1536-d and its parameter gate passes (counts = the manuscript's components table,
     re-read here from the LaTeX source), including the ablation-table cross-check;
  3  every one of the 12 aggregators, wrapped exactly as in the notebook, is traced by torch.jit._get_trace_graph (the
     tracer fvcore uses) at a bag above and below top-K; the census contains the matrix-product operators fvcore counts;
  4  the affine-in-N check and the summary cell (table, derived total N x F_encoder + F_aggregator(N), JSON file) on
     synthetic counts;
  5  the encoder constructor texts in the notebook are the ones in the cost-benchmark sources.
Not tested here: the setup cell (pip install of fvcore, imports of timm and fvcore), the aggregator FLOP cell (fvcore),
the encoder cell (timm architectures, their parameter gate, fvcore counts, the fused / unfused attention switch).
Usage:  python -P test_nb_r2_03.py
"""
import collections
import datetime
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import torch.nn as nn                  # noqa: E402
import torch.nn.functional as F        # noqa: E402

HERE = Path(__file__).resolve().parent
NB = (HERE.parent if HERE.name == 'tools' else HERE) / 'R2_03_flop_counts.ipynb'
REPO = Path('<PROJECT_ROOT>')
MAN = REPO / 'papers/NCA 2026/revision_R2/manuscript'
AGGS = ['ABMIL', 'DualBranch', 'SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet']
RESULTS = []


def ok(name, cond, detail=''):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f' -- {detail}' if detail else ''))
    if not cond:
        raise AssertionError(name)


def marker(src):
    first = src.lstrip().splitlines()[0]
    for key, pref in (('setup', '# ---- Setup'), ('constants', '# ---- Pipeline / model constants'),
                      ('config', '# ---- Configuration'), ('tools', '# ---- Tools'),
                      ('agg_build', '# ---- Aggregators: the six'), ('agg_flops', '# ---- Aggregators: FLOPs'),
                      ('encoders', '# ---- Encoders'), ('summary', '# ---- Summary')):
        if first.startswith(pref):
            return key
    if 'class GatedAttention' in src:
        return 'm21'
    if 'class DualBranchModel' in src:
        return 'm23'
    if src.startswith('def create_model'):
        return 'm25'
    raise AssertionError('unknown cell ' + first[:60])


def main():
    t0 = time.time()
    nb = json.loads(NB.read_text(encoding='utf-8'))
    cells = {}
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            s = ''.join(c['source'])
            cells[marker(s)] = s
    ok('1 notebook has the 11 expected code cells and each compiles',
       sorted(cells) == sorted(['setup', 'constants', 'config', 'm21', 'm23', 'm25', 'tools', 'agg_build', 'agg_flops',
                                'encoders', 'summary'])
       and all(compile(s, k, 'exec') for k, s in cells.items()))
    work = Path(tempfile.mkdtemp(prefix='r203t_'))
    os.environ['R2_OUT'] = str(work / 'flop_counts').replace('\\', '/')
    # what the setup cell provides, without timm / fvcore
    ns = {'__name__': 'r2_03_local', 'os': os, 'sys': sys, 'time': time, 'json': json, 're': re, 'platform': platform,
          'collections': collections, 'datetime': datetime, 'np': np, 'torch': torch, 'nn': nn, 'F': F,
          'T_START': time.time(), 'IN_COLAB': False, 'device': torch.device('cpu'),
          'VERSIONS': {'torch': torch.__version__, 'timm': 'not installed (local test)', 'fvcore': 'not installed (local test)'}}
    for k in ('constants', 'config', 'm21', 'm23', 'm25', 'tools'):
        exec(compile(cells[k], k, 'exec'), ns)
    # manuscript values, re-read here from the LaTeX sources
    methods = (MAN / 'sections/2_methods.tex').read_text(encoding='utf-8')
    cost = (MAN / 'tables/tab_cost.tex').read_text(encoding='utf-8')
    comp = {}
    for agg in AGGS:
        (a, b), = re.findall(rf'^{agg} &[^\n]*& ([\d,]+) & ([\d,]+) \\\\', methods, re.M)
        comp[agg] = (int(a.replace(',', '')), int(b.replace(',', '')))
    m = re.search(r'Parameters & \\multicolumn\{2\}\{c\}\{([\d,]+)\} & \\multicolumn\{2\}\{c\}\{([\d,]+)\}', cost)
    ok('2a notebook gate values = the manuscript (components table; cost table 303,350,784 / 681,394,176)',
       all(ns['EXPECTED_AGG_PARAMS']['UNI'][a] == comp[a][0] and ns['EXPECTED_AGG_PARAMS']['UNI2-h'][a] == comp[a][1] for a in AGGS)
       and ns['EXPECTED_ENCODER_PARAMS'] == {'UNI': int(m.group(1).replace(',', '')), 'UNI2-h': int(m.group(2).replace(',', ''))}
       and ns['EXPECTED_ENCODER_PARAMS'] == {'UNI': 303350784, 'UNI2-h': 681394176})
    exec(compile(cells['agg_build'], 'agg_build', 'exec'), ns)
    got = {(e, a): n for (e, a), n in ns['AGG_PARAMS'].items()}
    ok('2b the aggregator cell builds the 12 models with torch only; parameter gate passes',
       len(got) == 12 and all(got[('UNI', a)] == comp[a][0] and got[('UNI2-h', a)] == comp[a][1] for a in AGGS),
       ', '.join(f"{a} {got[('UNI', a)]:,}/{got[('UNI2-h', a)]:,}" for a in AGGS))
    # 3: tracing as fvcore does
    linear_ok, n_traced = True, 0
    for (enc, agg), mdl in ns['AGG_MODELS'].items():
        w = ns['AggregatorForward'](mdl, ns['ATTN_TEMPERATURE']).eval()
        for n in (200, 50):
            x, c = ns['synthetic_bag'](n, ns['ENCODER_INPUT_DIM'][enc])
            assert c.dtype == torch.float32
            with torch.no_grad():
                census = ns['op_census'](w, (x, c))
            n_traced += 1
            linear_ok &= census.get('aten::linear', 0) >= 3
            if agg in ('SpatialMult', 'SpatialAdd', 'RetNet', 'SpatialMultRetNet'):
                linear_ok &= census.get('aten::matmul', 0) >= 16      # 8 heads x (Q K^T, attn V)
    ok('3 all 12 aggregators trace with torch.jit (fvcore\'s tracer) at N = 200 and N = 50 (below top-K); the census holds '
       'the linear and matmul operators fvcore counts', linear_ok and n_traced == 24, f'{n_traced} traces')
    # 4: affine check and summary cell on synthetic counts
    sizes = sorted({n for _, n in ns['BAG_SIZES']})
    a0, b0 = 1.5e6, 7.4e5
    counts = {n: int(a0 + b0 * n) for n in sizes}
    af = ns['affine_check'](counts)
    ok('4a affine check recovers F(N) = a + b N', abs(af['b_per_patch'] - b0) < 1e-6 and af['max_abs_deviation_at_other_sizes'] <= 1.0)
    Fe = {'UNI': 61_600_000_000, 'UNI2-h': 160_000_000_000}
    ns['ENC_RESULTS'] = {e: {'params': ns['EXPECTED_ENCODER_PARAMS'][e], 'flops_per_patch': Fe[e],
                             'flops_per_patch_timm_default_fused_attention': Fe[e] - 1, 'unfused': {'unsupported': {'aten::add': 1}, 'skipped': {}},
                             'timm_default': {}} for e in ('UNI', 'UNI2-h')}
    ns['AGG_RESULTS'] = {(e, a): {'flops': {n: int(1e6 * (i + 1) + 1000 * n) for n in sizes},
                                  'detail_at_median_bag': {'unsupported': {'aten::softmax': 2}, 'skipped': {'aten::view': 3}},
                                  'affine': {}, 'params': ns['AGG_PARAMS'][(e, a)], 'input_dim': ns['ENCODER_INPUT_DIM'][e]}
                         for e in ('UNI', 'UNI2-h') for i, a in enumerate(AGGS)}
    exec(compile(cells['summary'], 'summary', 'exec'), ns)
    out = Path(os.environ['R2_OUT'])
    res = json.loads((out / 'flop_counts.json').read_text())
    N = ns['MEDIAN_BAG']['UNI']
    want = N * Fe['UNI'] + ns['AGG_RESULTS'][('UNI', 'RetNet')]['flops'][N]
    ok('4b summary cell: JSON and table written; derived total = N x F_encoder + F_aggregator(N)',
       (out / 'flop_counts_table.txt').exists() and res['derived_per_panda_slide']['UNI']['total_per_slide']['RetNet'] == want
       and res['median_bag'] == {'UNI': 457, 'UNI2-h': 538} and 'N x F_encoder + F_aggregator(N)' in res['derived_formula'])
    # 5: constructor texts against the sources
    nb06 = (REPO / 'CLAM-master/final-code/09-nca-revision/tools/make_nb06_benchmark.py').read_text(encoding='utf-8')
    k = nb06.index('UNI2H_KWARGS = dict(')
    kw_src = ' '.join(x.strip() for x in nb06[k:nb06.index('\n', nb06.index('dynamic_img_size=True', k))].splitlines())
    fx = json.loads((REPO / 'CLAM-master/final-code/01-data-preparation/UNI_Feature_Extraction.ipynb').read_text(encoding='utf-8'))
    fx6 = ''.join(fx['cells'][6]['source'])
    call = ' '.join(re.search(r'timm\.create_model\(\s*("vit_large_patch16_224".*?)\s*\)', fx6, re.S).group(1).split())
    enc_cell = cells['encoders']
    code_only = '\n'.join(ln.split('#')[0] for ln in enc_cell.splitlines())     # comments explain the hub call; code must not use it
    ok('5 encoder constructors in the notebook = make_nb06_benchmark.py (UNI2H_KWARGS) and the UNIv1Encoder call; no '
       'download in the code (no pretrained=True, no hub name, no hf_hub_download)',
       kw_src in enc_cell and f'timm.create_model({call})' in enc_cell and ns['UNI2H_KWARGS_TEXT'] == kw_src
       and ns['UNI_V1_CREATE_ARGS_TEXT'] == call and 'pretrained=True' not in code_only and 'hf-hub' not in code_only
       and 'hf_hub_download' not in code_only, call)
    shutil.rmtree(work, ignore_errors=True)
    print(f'\n{sum(r[1] for r in RESULTS)} of {len(RESULTS)} checks passed in {time.time() - t0:.0f} s')
    print('NOT TESTED LOCALLY (timm and fvcore are not installed here): the setup cell, the aggregator FLOP counts, the '
          'encoder architectures and their parameter gate, the encoder FLOP counts and the fused / unfused attention switch.')
    try:
        import psutil
        print(f'peak working set: {psutil.Process().memory_info().peak_wset / 1e9:.2f} GB')
    except Exception:
        pass
    print('LOCAL TESTS PASSED')


if __name__ == '__main__':
    main()
