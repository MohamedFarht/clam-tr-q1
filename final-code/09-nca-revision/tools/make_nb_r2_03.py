"""Build R2_03_flop_counts.ipynb (NCA revision R2: FLOP counts of the two encoders and the six aggregators).

Specification fixed before any count existed: encoders built in timm with exactly the constructor arguments of the
project's cost benchmark (random weights, no download), one 224 x 224 patch, batch size 1, fp32, eval mode; the six
best-HP aggregators from the v20 model cells (random weights) at the bag sizes of the cost benchmark, for input
dimension 1024 and 1536; fvcore.nn.FlopCountAnalysis; parameter-count gates against the manuscript.

The generator reads every copied value from the project files instead of typing it:
  * UNI2-h constructor keyword arguments: CLAM-master/final-code/09-nca-revision/tools/make_nb06_benchmark.py
    (UNI2H_KWARGS = dict(...), used with timm.create_model('hf-hub:MahmoodLab/UNI2-h', pretrained=True, **UNI2H_KWARGS));
  * UNI v1 constructor call: the UNIv1Encoder class that make_nb06_benchmark.py embeds verbatim
    (CLAM-master/final-code/01-data-preparation/UNI_Feature_Extraction.ipynb cell 6, timm.create_model(...));
  * parameter counts: papers/NCA 2026/revision_R2/manuscript/tables/tab_cost.tex (encoders),
    sections/2_methods.tex Table tab:components (aggregators), cross-checked with tables/tab7_ablations.tex and the
    shared constants of the R1 notebooks;
  * bag sizes: 2_methods.tex (Table tab:confounds and Section 2.9) and tab_cost.tex.
It also imports tools/make_nb05_uni2h_tcga.py (shared constants cell, v20 model cells, notebook writer).

Usage:  python -P make_nb_r2_03.py [--repo PROJECT_ROOT] [--out NOTEBOOK_PATH]
"""
import argparse
import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = Path("<PROJECT_ROOT>")
NB_NAME = "R2_03_flop_counts.ipynb"
EM_DASH = "\u2014"
AGGS = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
BAD_LABEL = re.compile(r"\bagent\b|\bS1[0-9]{2}\b", re.IGNORECASE)
COMMENT_EDITS = [(EM_DASH, "-"), ("(subset_indices)", "(subset_indices)")]


# =====================================================================================================================
# extraction of the copied values from the project files
# =====================================================================================================================
def num(s):
    return int(str(s).replace(",", ""))


def extract_sources(repo):
    src = {}
    nb06_path = repo / "CLAM-master/final-code/09-nca-revision/tools/make_nb06_benchmark.py"
    lines = nb06_path.read_text(encoding="utf-8").splitlines()
    i0 = [i for i, ln in enumerate(lines) if ln.startswith("UNI2H_KWARGS = dict(")]
    assert len(i0) == 1, "UNI2H_KWARGS = dict( must appear exactly once in make_nb06_benchmark.py"
    j, depth, buf = i0[0], 0, []
    while True:
        buf.append(lines[j])
        depth += lines[j].count("(") - lines[j].count(")")
        if depth == 0:
            break
        j += 1
    src["uni2h_kwargs_text"] = " ".join(x.strip() for x in buf)
    src["uni2h_kwargs_lines"] = [i0[0] + 1, j + 1]
    k = [i for i, ln in enumerate(lines) if "timm.create_model('hf-hub:MahmoodLab/UNI2-h', pretrained=True, **UNI2H_KWARGS)" in ln]
    assert len(k) == 1
    src["uni2h_create_line"] = k[0] + 1
    u = [i for i, ln in enumerate(lines) if ln.strip().startswith("enc_uni = UNIv1Encoder()")]
    f = [i for i, ln in enumerate(lines) if "FX_CELL = src(fx, 6)" in ln]
    assert len(u) == 1 and len(f) == 1, "make_nb06_benchmark.py must build UNIv1Encoder() from cell 6 of the extraction notebook"
    src["uni_v1_encoder_line"], src["fx_cell_line"] = u[0] + 1, f[0] + 1
    fx = json.loads((repo / "CLAM-master/final-code/01-data-preparation/UNI_Feature_Extraction.ipynb").read_text(encoding="utf-8"))
    fx6 = "".join(fx["cells"][6]["source"])
    m = list(re.finditer(r'timm\.create_model\(\s*("vit_large_patch16_224".*?)\s*\)', fx6, re.S))
    assert len(m) == 1, "exactly one UNI v1 timm.create_model call expected in UNI_Feature_Extraction.ipynb cell 6"
    src["uni_v1_args_text"] = " ".join(m[0].group(1).split())
    src["uni_v1_call_line_in_cell6"] = fx6[:m[0].start()].count("\n") + 1
    assert "weights_path = hf_hub_download(\"MahmoodLab/UNI\", \"pytorch_model.bin\")" in fx6   # the weights we do NOT load
    for text in (src["uni2h_kwargs_text"], "f(" + src["uni_v1_args_text"] + ")"):
        ast.parse(text)
    # ---- manuscript: parameter counts and bag sizes ----
    man = repo / "papers/NCA 2026/revision_R2/manuscript"
    cost = (man / "tables/tab_cost.tex").read_text(encoding="utf-8")
    methods = (man / "sections/2_methods.tex").read_text(encoding="utf-8")
    abl = (man / "tables/tab7_ablations.tex").read_text(encoding="utf-8")
    m = re.search(r"Parameters & \\multicolumn\{2\}\{c\}\{([\d,]+)\} & \\multicolumn\{2\}\{c\}\{([\d,]+)\}", cost)
    assert m, "encoder parameter row not found in tab_cost.tex"
    src["encoder_params"] = {"UNI": num(m.group(1)), "UNI2-h": num(m.group(2))}
    comp = {}
    for agg in AGGS:
        mm = re.findall(rf"^{agg} &[^\n]*& ([\d,]+) & ([\d,]+) \\\\", methods, re.M)
        assert len(mm) == 1, f"components-table row for {agg} not found exactly once"
        comp[agg] = {"UNI": num(mm[0][0]), "UNI2-h": num(mm[0][1])}
    src["aggregator_params"] = {enc: {a: comp[a][enc] for a in AGGS} for enc in ("UNI", "UNI2-h")}
    k_rows = [num(x) for x in re.findall(r"\$K = \d+\$ & ([\d,]+) &", abl)]
    g_rows = [num(x) for x in re.findall(r"\$\\gamma\$ bank [AB] & ([\d,]+) &", abl)]
    assert len(k_rows) == 4 and set(k_rows) == {comp["RetNet"]["UNI"]}, ("ablation table K rows", k_rows)
    assert len(g_rows) == 2 and set(g_rows) == {comp["SpatialMultRetNet"]["UNI"]}, ("ablation table gamma rows", g_rows)
    src["ablation_crosscheck"] = {"RetNet_UNI_in_K_rows": k_rows, "SpatialMultRetNet_UNI_in_gamma_rows": g_rows}
    m1 = re.search(r"Bag size, UNI~v1 & ([\d,]+) & ([\d,]+)", methods)
    m2 = re.search(r"Bag size, UNI2-h & ([\d,]+) \(provider\)", methods)
    m3 = re.search(r"median ([\d.]+) patches with our tiling for UNI~v1 and ([\d,]+) with the provider", cost)
    m4 = re.search(r"largest UNI~v1 bags \(median ([\d,]+) patches\)", cost)
    m5 = re.search(r"largest UNI~v1 bags \(([\d,]+) to ([\d,]+) patches\)", methods)
    assert all((m1, m2, m3, m4, m5)), "a bag size was not found in the manuscript"
    src["bags"] = {"panda_cohort_median_uni_v1": num(m1.group(1)), "panda_cohort_median_uni2h": num(m2.group(1)),
                   "panda_benchmark_median_uni_v1": float(m3.group(1)), "panda_benchmark_median_uni2h": num(m3.group(2)),
                   "tcga_benchmark_median": num(m4.group(1)), "tcga_benchmark_min": num(m5.group(1)),
                   "tcga_benchmark_max": num(m5.group(2))}
    return src


# =====================================================================================================================
# cells
# =====================================================================================================================
MD_HEADER = r"""
# NCA revision R2-03: FLOP counts of the two encoders and the six aggregators

**Why.** A reviewer noted that no encoder FLOPs are reported; the paper says that floating-point operations were not measured. This notebook counts them. It trains nothing, downloads no weights and needs no Hugging Face token.

**Specification (fixed before any count was made).**
1. **Encoders.** UNI v1 and UNI2-h are built in `timm` with exactly the constructor arguments of the project's cost benchmark (copied by the generator from `make_nb06_benchmark.py` and from the UNI v1 extraction cell it embeds), with random weights (`pretrained=False`, no download). FLOPs of one forward pass on one 224 x 224 patch (batch size 1, fp32, eval mode) with `fvcore.nn.FlopCountAnalysis`. Gate: the parameter counts must equal those of the manuscript's cost table (303,350,784 and 681,394,176).
2. **Aggregators.** The six best-HP configurations, built from the v20 model cells used by every other notebook, random weights, attention temperature 0.7. FLOPs of one forward pass on one slide at the bag sizes of the cost benchmark and the PANDA median bags, for input dimension 1024 (UNI v1) and 1536 (UNI2-h). Gate: the parameter counts must equal those of the manuscript's components table (cross-checked with the ablation table).
3. **Convention.** fvcore counts one fused multiply-add as one FLOP (so its FLOPs are multiply-accumulate operations, MACs), and it counts only operators for which it has a handler (linear and matrix products, convolution, normalisation layers, interpolation). Element-wise operators (additions, activations, softmax) are reported as unsupported and shape operators are skipped; every such operator is listed below with its call count, so that the paper can state what the count leaves out.
4. **Attention in the encoders.** By default `timm` computes attention with the fused kernel `scaled_dot_product_attention`, which fvcore does not count. Both counts are reported: the default one (attention products missing) and one with timm's fused attention switched off (`fused_attn = False`; explicit `q @ k^T` and `attn @ v`, numerically checked to give the same output), in which fvcore's own matrix-product handler counts the attention products. The second is the primary count; no custom handler is added.
5. **Derived line.** FLOPs per PANDA slide for "encode all patches + aggregate" = N x F_encoder + F_aggregator(N), with N the median PANDA bag of the encoder's features.

**Runs on a CPU or any GPU runtime in a few minutes.** Writes `flop_counts.json` and `flop_counts_table.txt` to `CLAM_TR_Results/revision_R2/flop_counts/` and shows the table in the last cell.
"""

CELL_SETUP = r"""
# ---- Setup: install fvcore, versions, device, Drive ----
import subprocess, sys, os, time, json, platform, re, collections, datetime
T_START = time.time()
_r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'fvcore'], capture_output=True, text=True)
print('pip install fvcore:', 'ok' if _r.returncode == 0 else _r.stderr[-500:])
try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if IN_COLAB:
    drive.mount('/content/drive')
import importlib.metadata
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import timm, fvcore
from fvcore.nn import FlopCountAnalysis
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
VERSIONS = {'python': platform.python_version(), 'torch': torch.__version__, 'timm': timm.__version__,
            'fvcore': importlib.metadata.version('fvcore'), 'numpy': np.__version__,
            'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}
print(json.dumps(VERSIONS, indent=1))
"""

CELL_CONFIG = r"""
# ---- Configuration (fixed before any count was made; every value below was read from the project files) ----
DRIVE = os.environ.get('R2_DRIVE', '/content/drive/MyDrive')
OUT = os.environ.get('R2_OUT') or f'{DRIVE}/CLAM_TR_Results/revision_R2/flop_counts'
NOTEBOOK_NAME = 'R2_03_flop_counts'
SEED = 0
PATCH_INPUT_SHAPE = (1, 3, 224, 224)      # one 224 x 224 patch, batch size 1, fp32, eval mode
ATTN_TEMPERATURE = HP_SETS['best']['attention_temperature']   # best-HP attention temperature (0.7)
ENCODER_INPUT_DIM = {'UNI': 1024, 'UNI2-h': 1536}

# encoder constructors, copied from the cost benchmark (see the Encoders cell for the exact calls)
UNI_V1_CREATE_ARGS_TEXT = __UNI_V1_ARGS_REPR__
UNI2H_KWARGS_TEXT = __UNI2H_KWARGS_REPR__
ENCODER_SOURCES = __ENCODER_SOURCES__

# parameter counts printed in the manuscript (gates)
EXPECTED_ENCODER_PARAMS = __ENCODER_PARAMS__      # tables/tab_cost.tex, row "Parameters"
EXPECTED_AGG_PARAMS = __AGG_PARAMS__              # sections/2_methods.tex, Table tab:components
ABLATION_CROSSCHECK = __ABLATION__                 # tables/tab7_ablations.tex (UNI v1 rows of the RetNet / SpatialMultRetNet ablations)
assert EXPECTED_AGG_PARAMS == EXPECTED_PARAMS, 'manuscript components table differs from the shared constants of the R1 notebooks'

# bag sizes (patches per slide), read from the manuscript
BAGS = __BAGS__
BAG_SIZES = [('PANDA median bag, UNI v1 features (Table tab:confounds)', BAGS['panda_cohort_median_uni_v1']),
             ('PANDA median bag, UNI2-h provider features (Table tab:confounds)', BAGS['panda_cohort_median_uni2h']),
             ('cost benchmark, PANDA 50-slide median, UNI2-h (Table tab:cost)', BAGS['panda_benchmark_median_uni2h']),
             ('cost benchmark, 20 largest TCGA-PRAD bags, smallest (Section 2.9)', BAGS['tcga_benchmark_min']),
             ('cost benchmark, 20 largest TCGA-PRAD bags, median (Table tab:cost)', BAGS['tcga_benchmark_median']),
             ('cost benchmark, 20 largest TCGA-PRAD bags, largest (Section 2.9)', BAGS['tcga_benchmark_max'])]
MEDIAN_BAG = {'UNI': BAGS['panda_cohort_median_uni_v1'], 'UNI2-h': BAGS['panda_cohort_median_uni2h']}
DERIVED_FORMULA = ('FLOPs per PANDA slide (encode all patches + aggregate) = N x F_encoder + F_aggregator(N); F_encoder = FLOPs '
                   'of one 224 x 224 patch (primary count, attention products included); N = median PANDA bag of the '
                   'encoder features (UNI v1: %d patches, our tiling; UNI2-h: %d patches, provider tiling)'
                   % (MEDIAN_BAG['UNI'], MEDIAN_BAG['UNI2-h']))
FVCORE_CONVENTION = ('fvcore.nn.FlopCountAnalysis: one fused multiply-add counts as one FLOP (the counts are multiply-accumulate '
                     'operations); only operators with an fvcore handler are counted (linear, matmul / bmm / einsum, '
                     'convolution, normalisation layers, interpolation); operators without a handler are listed as '
                     'unsupported and shape / indexing operators are skipped, both with their call counts')
print(f'Output: {OUT}')
print('Bag sizes:', [n for _, n in BAG_SIZES], '| median PANDA bags:', MEDIAN_BAG)
"""

CELL_TOOLS = r"""
# ---- Tools: aggregator builder and forward wrapper, synthetic bags, fvcore count with operator census ----
R2_MARKER = '.r2_owner'


def ensure_out_dir(path):
    # never write into a pre-existing folder that a revision notebook did not create
    if os.path.isdir(path) and os.listdir(path) and not os.path.exists(os.path.join(path, R2_MARKER)):
        raise RuntimeError(f'{path} exists and was not created by a revision notebook: refusing to write into it')
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, R2_MARKER), 'a').close()
    return path


def build_aggregator(exp, input_dim, seed=SEED):
    '''One best-HP configuration from the v20 factory (create_model reads the global CONFIG / HP_SETS), random weights.'''
    old = CONFIG['input_dim']
    CONFIG['input_dim'] = int(input_dim)
    try:
        torch.manual_seed(seed)
        model, hp = create_model(exp, 'best')
    finally:
        CONFIG['input_dim'] = old
    return model.eval(), hp


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


class AggregatorForward(nn.Module):
    '''The evaluation call of every notebook: model(x, coords, temperature) for coordinate-using models, model(x,
    temperature=...) otherwise (attention temperature 0.7). Coordinates are float32 and unused by the other models.'''

    def __init__(self, model, temperature):
        super().__init__()
        self.model = model
        self.temperature = float(temperature)

    def forward(self, x, coords):
        if self.model.needs_coords:
            return self.model(x, coords, self.temperature)
        return self.model(x, temperature=self.temperature)


def synthetic_bag(n, dim, seed=SEED):
    '''n random features of dimension dim and float32 level-0 coordinates on a 256-pixel grid (the counts do not
    depend on the values).'''
    g = torch.Generator().manual_seed(int(seed))
    x = torch.randn(int(n), int(dim), generator=g)
    side = int(np.ceil(np.sqrt(n)))
    idx = torch.arange(int(n))
    coords = (torch.stack([idx % side, idx // side], dim=1) * 256).to(torch.float32)
    return x, coords


def op_census(module, inputs):
    '''Every operator node of the traced graph (the graph fvcore analyses), with its count.'''
    graph, _ = torch.jit._get_trace_graph(module, inputs)
    kinds = collections.Counter()

    def walk(g):
        for node in g.nodes():
            kinds[node.kind()] += 1
            for b in node.blocks():
                walk(b)
    walk(graph)
    return kinds


def count_flops(module, inputs):
    '''fvcore total and per-operator FLOPs, the operators fvcore reports as unsupported (with call counts) and the
    operators of the traced graph that fvcore skips by design (with call counts).'''
    from fvcore.nn import FlopCountAnalysis
    from fvcore.nn import jit_analysis
    fca = FlopCountAnalysis(module, inputs)
    fca.unsupported_ops_warnings(False)
    fca.uncalled_modules_warnings(False)
    total = int(fca.total())
    by_op = {str(k): int(v) for k, v in sorted(fca.by_operator().items())}
    unsupported = {str(k): int(v) for k, v in sorted(fca.unsupported_ops().items())}
    ignored = set(getattr(fca, '_ignored_ops', None) or getattr(jit_analysis, '_IGNORED_OPS', set()))
    handled = set(getattr(fca, '_op_handles', {}).keys())
    census = op_census(module, inputs)
    skipped = {k: int(v) for k, v in sorted(census.items()) if k in ignored}
    counted_kinds = {k: int(v) for k, v in sorted(census.items()) if k in handled}
    return {'flops': total, 'by_operator': by_op, 'unsupported': unsupported, 'skipped': skipped,
            'counted_operator_calls': counted_kinds, 'skipped_list_available': bool(ignored)}


def affine_check(counts):
    '''The aggregator count is affine in the bag size N above top-K (per-patch layers on all N patches, top-K part
    constant): F(N) = a + b N from the two PANDA median bags; the largest deviation at the other sizes is reported.'''
    n1, n2 = MEDIAN_BAG['UNI'], MEDIAN_BAG['UNI2-h']
    b = (counts[n2] - counts[n1]) / (n2 - n1)
    a = counts[n1] - b * n1
    dev = max(abs(counts[n] - (a + b * n)) for n in counts)
    return {'a_constant': a, 'b_per_patch': b, 'max_abs_deviation_at_other_sizes': dev}
"""

CELL_AGG_BUILD = r"""
# ---- Aggregators: the six best-HP configurations from the v20 model cells (random weights); parameter gate ----
AGG_MODELS, AGG_PARAMS = {}, {}
for enc, dim in ENCODER_INPUT_DIM.items():
    for agg in AGGS:
        m, hp = build_aggregator(f'{agg}_bestHP', dim)
        AGG_PARAMS[(enc, agg)] = n_params(m)
        assert AGG_PARAMS[(enc, agg)] == EXPECTED_AGG_PARAMS[enc][agg], \
            f'GATE FAILED: {agg} at {dim}-d has {AGG_PARAMS[(enc, agg)]:,} parameters, the manuscript prints {EXPECTED_AGG_PARAMS[enc][agg]:,}'
        assert float(hp['attention_temperature']) == ATTN_TEMPERATURE
        AGG_MODELS[(enc, agg)] = m
for k, v in ABLATION_CROSSCHECK.items():
    ref = AGG_PARAMS[('UNI', 'RetNet' if k.startswith('RetNet') else 'SpatialMultRetNet')]
    assert all(x == ref for x in v), f'GATE FAILED: ablation table {k} = {v}, model {ref:,}'
print('Parameter gate PASSED: the 12 aggregator counts equal Table tab:components (and the ablation-table rows)')
for agg in AGGS:
    print(f"  {agg:18s} {AGG_PARAMS[('UNI', agg)]:>10,} (1024-d)  {AGG_PARAMS[('UNI2-h', agg)]:>10,} (1536-d)")
"""

CELL_AGG_FLOPS = r"""
# ---- Aggregators: FLOPs of one forward pass per slide at every bag size ----
AGG_RESULTS = {}
_sizes = sorted({n for _, n in BAG_SIZES})
for (enc, agg), m in AGG_MODELS.items():
    w = AggregatorForward(m, ATTN_TEMPERATURE).to(device).eval()
    per_n, detail = {}, None
    for n in _sizes:
        x, c = synthetic_bag(n, ENCODER_INPUT_DIM[enc])
        with torch.no_grad():
            r = count_flops(w, (x.to(device), c.to(device)))
        per_n[n] = r['flops']
        if n == MEDIAN_BAG[enc]:
            detail = r
        del x, c
    AGG_RESULTS[(enc, agg)] = {'flops': per_n, 'detail_at_median_bag': detail, 'affine': affine_check(per_n),
                               'params': AGG_PARAMS[(enc, agg)], 'input_dim': ENCODER_INPUT_DIM[enc]}
    print(f"{enc:6s} {agg:18s} N = {MEDIAN_BAG[enc]}: {per_n[MEDIAN_BAG[enc]] / 1e6:10.2f} MFLOPs | N = "
          f"{BAGS['tcga_benchmark_median']:,}: {per_n[BAGS['tcga_benchmark_median']] / 1e6:12.2f} MFLOPs | unsupported at the "
          f"median bag: {detail['unsupported']}")
    w.cpu()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
"""

CELL_ENCODERS = r"""
# ---- Encoders: UNI v1 and UNI2-h architectures in timm, random weights, no download; parameter gate; FLOPs per patch ----
from timm.models.vision_transformer import VisionTransformer


def build_encoders():
    torch.manual_seed(SEED)
    # UNI v1: the timm call of UNIv1Encoder (UNI_Feature_Extraction.ipynb cell 6, embedded by make_nb06_benchmark.py);
    # the class then loads the MahmoodLab/UNI weights, which is not done here (random weights)
    enc_uni = timm.create_model(__UNI_V1_ARGS__)
    # UNI2-h: the keyword arguments of make_nb06_benchmark.py; there they go to timm.create_model('hf-hub:MahmoodLab/UNI2-h',
    # pretrained=True, ...), which needs the gated hub; here they go to timm's VisionTransformer class directly (every
    # architecture argument is in the keyword arguments; the parameter gate below confirms the architecture)
    __UNI2H_KWARGS__
    enc_uni2h = VisionTransformer(**UNI2H_KWARGS)
    return {'UNI': enc_uni, 'UNI2-h': enc_uni2h}


ENC_RESULTS = {}
for name, model in build_encoders().items():
    n = n_params(model)
    assert n == EXPECTED_ENCODER_PARAMS[name], \
        f'GATE FAILED: {name} has {n:,} parameters, the manuscript cost table prints {EXPECTED_ENCODER_PARAMS[name]:,}'
    model = model.eval().to(device)
    x = torch.randn(PATCH_INPUT_SHAPE, generator=torch.Generator().manual_seed(SEED)).to(device)
    with torch.no_grad():
        y_default = model(x)
        r_default = count_flops(model, (x,))
    switched = 0
    for mod in model.modules():                 # timm attention: fused kernel off -> explicit q @ k^T and attn @ v
        if isinstance(getattr(mod, 'fused_attn', None), bool):
            mod.fused_attn = False
            switched += 1
    with torch.no_grad():
        y_unfused = model(x)
        r_unfused = count_flops(model, (x,))
    diff = float((y_default - y_unfused).abs().max())
    assert torch.allclose(y_default, y_unfused, rtol=1e-3, atol=1e-4), f'{name}: unfused attention changed the output ({diff})'
    sdpa = 'aten::scaled_dot_product_attention'
    assert sdpa not in r_unfused['unsupported'], f'{name}: the primary count still misses the fused attention kernel'
    assert switched == len(model.blocks) or sdpa not in r_default['unsupported'], \
        f'{name}: {switched} attention modules switched for {len(model.blocks)} blocks'
    ENC_RESULTS[name] = {'params': n, 'params_expected': EXPECTED_ENCODER_PARAMS[name], 'input_shape': list(PATCH_INPUT_SHAPE),
                         'output_shape': list(y_default.shape), 'flops_per_patch': r_unfused['flops'],
                         'flops_per_patch_timm_default_fused_attention': r_default['flops'],
                         'attention_modules_switched_to_unfused': switched, 'max_abs_output_diff_fused_vs_unfused': diff,
                         'unfused': r_unfused, 'timm_default': r_default, 'constructor': ENCODER_SOURCES[name]}
    print(f"{name}: {n:,} parameters (gate PASSED) | {r_unfused['flops'] / 1e9:.3f} GFLOPs per patch (attention products "
          f"counted; {switched} attention modules) | timm default path {r_default['flops'] / 1e9:.3f} GFLOPs (unsupported "
          f"there: {r_default['unsupported']})")
    del model, x, y_default, y_unfused
    if device.type == 'cuda':
        torch.cuda.empty_cache()
"""

CELL_SUMMARY = r"""
# ---- Summary: derived total per PANDA slide, JSON, table ----
ensure_out_dir(OUT)
DERIVED = {}
for enc in ENCODER_INPUT_DIM:
    N, Fe = MEDIAN_BAG[enc], ENC_RESULTS[enc]['flops_per_patch']
    per_agg = {agg: N * Fe + AGG_RESULTS[(enc, agg)]['flops'][N] for agg in AGGS}
    DERIVED[enc] = {'median_bag': N, 'encoder_flops_all_patches': N * Fe, 'total_per_slide': per_agg,
                    'aggregator_share_max': max(AGG_RESULTS[(enc, a)]['flops'][N] / per_agg[a] for a in AGGS)}
L = ['FLOP counts (fvcore; one multiply-add = one FLOP)', '',
     'Encoders, one 224 x 224 patch (batch 1, fp32, eval)',
     f"{'encoder':8s} {'parameters':>13s} {'GFLOPs/patch':>13s} {'timm default*':>14s}"]
for enc, r in ENC_RESULTS.items():
    L.append(f"{enc:8s} {r['params']:>13,} {r['flops_per_patch'] / 1e9:>13.3f} {r['flops_per_patch_timm_default_fused_attention'] / 1e9:>14.3f}")
L += ['* timm default path: attention products inside scaled_dot_product_attention are not counted by fvcore', '',
      'Aggregators, one slide (MFLOPs)',
      f"{'configuration':18s} {'params 1024-d':>14s} {'params 1536-d':>14s} {'1024-d N=%d' % MEDIAN_BAG['UNI']:>13s} "
      f"{'1536-d N=%d' % MEDIAN_BAG['UNI2-h']:>13s} {'1024-d N=%d' % BAGS['tcga_benchmark_median']:>15s} "
      f"{'1536-d N=%d' % BAGS['tcga_benchmark_median']:>15s}"]
for agg in AGGS:
    a, b = AGG_RESULTS[('UNI', agg)], AGG_RESULTS[('UNI2-h', agg)]
    L.append(f"{agg:18s} {a['params']:>14,} {b['params']:>14,} {a['flops'][MEDIAN_BAG['UNI']] / 1e6:>13.2f} "
             f"{b['flops'][MEDIAN_BAG['UNI2-h']] / 1e6:>13.2f} {a['flops'][BAGS['tcga_benchmark_median']] / 1e6:>15.2f} "
             f"{b['flops'][BAGS['tcga_benchmark_median']] / 1e6:>15.2f}")
L += ['', 'Derived: ' + DERIVED_FORMULA]
for enc, d in DERIVED.items():
    t = d['total_per_slide']
    L.append(f"{enc:8s} N = {d['median_bag']}: encoding {d['encoder_flops_all_patches'] / 1e12:.3f} TFLOPs; encode + aggregate "
             f"{min(t.values()) / 1e12:.3f} to {max(t.values()) / 1e12:.3f} TFLOPs per slide over the six aggregators "
             f"(aggregator share at most {100 * d['aggregator_share_max']:.3f} %)")
TABLE = '\n'.join(L)
RESULT = {'notebook': NOTEBOOK_NAME, 'utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
          'versions': VERSIONS, 'convention': FVCORE_CONVENTION, 'seed': SEED,
          'encoders': ENC_RESULTS,
          'aggregators': {f'{enc}|{agg}': {**r, 'flops': {str(k): v for k, v in r['flops'].items()}}
                          for (enc, agg), r in AGG_RESULTS.items()},
          'bag_sizes': [{'label': lab, 'n': n} for lab, n in BAG_SIZES], 'bags_from_manuscript': BAGS,
          'median_bag': MEDIAN_BAG, 'derived_per_panda_slide': DERIVED, 'derived_formula': DERIVED_FORMULA,
          'expected_params': {'encoders': EXPECTED_ENCODER_PARAMS, 'aggregators': EXPECTED_AGG_PARAMS,
                              'ablation_crosscheck': ABLATION_CROSSCHECK}, 'table': TABLE,
          'wall_s': round(time.time() - T_START, 1)}
with open(os.path.join(OUT, 'flop_counts.json.tmp'), 'w') as f:
    json.dump(RESULT, f, indent=1, default=str)
os.replace(os.path.join(OUT, 'flop_counts.json.tmp'), os.path.join(OUT, 'flop_counts.json'))
with open(os.path.join(OUT, 'flop_counts_table.txt'), 'w') as f:
    f.write(TABLE + '\n')
print(TABLE)
print('\nOperators not counted (call counts), per model:')
for enc, r in ENC_RESULTS.items():
    print(f"  {enc} encoder, primary count: unsupported {r['unfused']['unsupported']}; skipped {r['unfused']['skipped']}")
for (enc, agg), r in AGG_RESULTS.items():
    d = r['detail_at_median_bag']
    print(f"  {enc} {agg} at N = {MEDIAN_BAG[enc]}: unsupported {d['unsupported']}; skipped {d['skipped']}")
print(f'\nDone. Files are in {OUT}')
"""


# =====================================================================================================================
# builder
# =====================================================================================================================
def clean_comments(src):
    lines = src.split("\n")
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type != tokenize.COMMENT:
            continue
        new = t.string
        for a, b in COMMENT_EDITS:
            new = new.replace(a, b)
        if new != t.string:
            (r, c0), (r2, c1) = t.start, t.end
            assert r == r2 and lines[r - 1][c0:c1] == t.string
            lines[r - 1] = lines[r - 1][:c0] + new + lines[r - 1][c1:]
    out = "\n".join(lines)
    assert ast.dump(ast.parse(out)) == ast.dump(ast.parse(src)), "a comment edit changed the code"
    return out


def py311_fstring_problems(src):
    problems, stack = [], []
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        name = tokenize.tok_name[t.type]
        if name == "FSTRING_START":
            q = t.string.lstrip("rRbBfFuU")[:1]
            if stack and stack[-1][1] > 0 and any(s[0] == q for s in stack):
                problems.append((t.start, "nested f-string reuses an enclosing quote"))
            stack.append([q, 0])
            continue
        if name == "FSTRING_END":
            stack.pop()
            continue
        if not stack:
            continue
        if t.type == tokenize.OP and t.string == "{":
            stack[-1][1] += 1
        elif t.type == tokenize.OP and t.string == "}":
            stack[-1][1] -= 1
        elif stack[-1][1] > 0 and t.type == tokenize.STRING:
            q = t.string.lstrip("rRbBfFuU")[:1]
            if any(s[0] == q for s in stack):
                problems.append((t.start, "string reuses an enclosing f-string quote"))
            if "\\" in t.string:
                problems.append((t.start, "backslash inside a replacement field"))
    return problems


def build(repo, out_path):
    tools = repo / "CLAM-master/final-code/09-nca-revision/tools"
    sys.dont_write_bytecode = True                # never write .pyc files into the project tree
    sys.path.insert(0, str(tools))
    import make_nb05_uni2h_tcga as nb5          # noqa: E402  (shared constants, v20 model cells, writer)

    s = extract_sources(repo)
    assert f"{s['encoder_params']['UNI']:,}" in MD_HEADER and f"{s['encoder_params']['UNI2-h']:,}" in MD_HEADER, \
        "the encoder parameter counts in the header text differ from the manuscript cost table"
    ns = {}
    exec(compile(nb5.CELL_PIPELINE_CONSTANTS, "<constants>", "exec"), {"os": __import__("os")}, ns)
    assert ns["EXPECTED_PARAMS"] == s["aggregator_params"], "manuscript components table differs from the shared constants"
    m21, m23, m25 = (clean_comments(x) for x in nb5.v20_model_cells(repo))
    uni2h_kwargs = s["uni2h_kwargs_text"]
    nb06_rel = "CLAM-master/final-code/09-nca-revision/tools/make_nb06_benchmark.py"
    enc_sources = {
        "UNI": f"timm.create_model({s['uni_v1_args_text']}) -- UNIv1Encoder, {nb06_rel} L{s['uni_v1_encoder_line']} "
               f"(class from CLAM-master/final-code/01-data-preparation/UNI_Feature_Extraction.ipynb cell 6, call at line "
               f"{s['uni_v1_call_line_in_cell6']} of the cell, embedded at L{s['fx_cell_line']}); weights not loaded",
        "UNI2-h": f"VisionTransformer(**UNI2H_KWARGS), {uni2h_kwargs} -- {nb06_rel} L{s['uni2h_kwargs_lines'][0]}-"
                  f"L{s['uni2h_kwargs_lines'][1]}, used there at L{s['uni2h_create_line']} with "
                  "timm.create_model('hf-hub:MahmoodLab/UNI2-h', pretrained=True, ...); weights not loaded"}
    enc_sources = {k: v.replace(" -- ", "; ") for k, v in enc_sources.items()}
    config = (CELL_CONFIG.replace("__UNI_V1_ARGS_REPR__", repr(s["uni_v1_args_text"]))
              .replace("__UNI2H_KWARGS_REPR__", repr(uni2h_kwargs))
              .replace("__ENCODER_SOURCES__", repr(enc_sources))
              .replace("__ENCODER_PARAMS__", repr(s["encoder_params"]))
              .replace("__AGG_PARAMS__", repr(s["aggregator_params"]))
              .replace("__ABLATION__", repr(s["ablation_crosscheck"]))
              .replace("__BAGS__", repr(s["bags"])))
    encoders = CELL_ENCODERS.replace("__UNI_V1_ARGS__", s["uni_v1_args_text"]).replace("__UNI2H_KWARGS__", uni2h_kwargs)
    assert "__" + "UNI" not in config + encoders and "__ENC" not in config and "__AGG" not in config and "__BAG" not in config
    own = {"MD_HEADER": MD_HEADER, "CELL_SETUP": CELL_SETUP, "CELL_CONFIG": config, "CELL_TOOLS": CELL_TOOLS,
           "CELL_AGG_BUILD": CELL_AGG_BUILD, "CELL_AGG_FLOPS": CELL_AGG_FLOPS, "CELL_ENCODERS": encoders,
           "CELL_SUMMARY": CELL_SUMMARY}
    for name, text in own.items():
        if name.startswith("CELL_"):
            probs = py311_fstring_problems(text.strip("\n"))
            assert not probs, f"{name}: Python 3.11 f-string problems {probs}"
    md, code = nb5.md, nb5.code
    constants = clean_comments(nb5.CELL_PIPELINE_CONSTANTS.strip("\n"))
    cells = [
        md(MD_HEADER),
        md("## Setup (installs fvcore; prints the versions of torch, timm and fvcore)"), code(CELL_SETUP),
        md("## Constants shared with the R1 notebooks and configuration"), code(constants), code(config),
        md("## Aggregator model code (code verbatim from `CLAM_TR_v20_UNI2h_Colab.ipynb` cells 21, 23 and 25; only comment "
           "punctuation normalised) and tools"),
        code(m21), code(m23), code(m25), code(CELL_TOOLS),
        md("## Aggregators: build the six configurations and check their parameter counts against the manuscript"),
        code(CELL_AGG_BUILD),
        md("## Aggregators: FLOPs per slide at the bag sizes of the cost benchmark and the PANDA median bags"),
        code(CELL_AGG_FLOPS),
        md("## Encoders: build, check the parameter counts against the manuscript, count FLOPs per patch"),
        code(encoders),
        md("## Summary: table, operators not counted, derived total per PANDA slide, JSON"),
        code(CELL_SUMMARY),
    ]
    for i, c in enumerate(cells):
        assert EM_DASH not in c["source"], f"em dash in cell {i}"
        m = BAD_LABEL.search(c["source"])
        assert m is None, f"internal label {m.group(0)!r} in cell {i}"
    text = nb5.check_and_write(cells, out_path, gpu="T4")
    assert nb5.TOKEN_RE.search(text) is None
    nb = json.loads(text)
    return out_path, len(nb["cells"]), sum(c["cell_type"] == "code" for c in nb["cells"]), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument("--out", default=str((HERE.parent if HERE.name == "tools" else HERE) / NB_NAME))
    a = ap.parse_args()
    out, n, n_code, s = build(Path(a.repo), Path(a.out))
    print(f"wrote {out}: {n} cells ({n_code} code); every code cell compiles; Python 3.11 f-string, token, em-dash and "
          f"label checks passed")
    print("UNI v1 constructor:", s["uni_v1_args_text"])
    print(f"UNI2-h constructor (make_nb06_benchmark.py L{s['uni2h_kwargs_lines'][0]}-L{s['uni2h_kwargs_lines'][1]}):",
          s["uni2h_kwargs_text"])
    print("encoder parameters:", s["encoder_params"], "| aggregator parameters:", s["aggregator_params"])
    print("bags:", s["bags"])


if __name__ == "__main__":
    main()
