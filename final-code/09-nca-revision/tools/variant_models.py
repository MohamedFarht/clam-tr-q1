"""variant_models.py -- R1_04 architectural ablation variants (NCA revision R1; Reviewer 2 comment 8).

The v20 model classes are NOT re-typed here. They are executed VERBATIM from the source cells of
CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb (cell 21 components, 23 models, 25 factory),
exactly as make_nb01.py inserts them, so published checkpoints still load with strict=True. The ablation variants
(VARIANT_CELL below) are thin subclasses / constructor switches on top of those classes; nothing in the v20 classes
or in the v20 create_model is changed, and every v20 experiment name is delegated unchanged to the v20 factory.

One text, two uses (no divergence between the CPU test and the Colab notebook):
  * local / tests:  ns = build_namespace(input_dim=1024)   -> dict with every v20 class, the variants, create_model
  * notebook:       make_nb04_ablations.py inserts v20 cells 21, 23, 25 verbatim and then VARIANT_CELL

Facts verified in the v20 code (cells 6, 21, 23, 25), not taken from documents:
  * RetNet_* = DualBranchModel(RetentionBlock(use_spatial=False, use_norm=True [GroupNorm(8, 512)], use_residual=True,
    use_gate=True [SwishGate], use_ffn=True [FFNBlock, x4, GELU]), needs_coords=False); its heads are RetentionHead =
    plain scaled dot-product attention without any decay matrix (cell 21);
  * top-K comes from CONFIG['K'] = 128 (cell 25: `K = CONFIG['K']`), NOT from the HP set;
  * fusion is additive: `self.classifier(M_clam + M_retention)` with classifier = Linear(512, 6) (cell 23);
  * the gamma bank HP_SETS[hp]['gamma_values'] is passed only to SpatialMult, SpatialAdd and SpatialMultRetNet (cell 25).

CLI:  python variant_models.py --table      (parameter table for UNI v1 and UNI2-h)
      python variant_models.py --print-cell (prints VARIANT_CELL)
"""
import argparse
import ast
import contextlib
import io
import json
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parents[3]
V20_NOTEBOOK = PROJECT_ROOT / "CLAM-master" / "final-code" / "04-final-v20" / "CLAM_TR_v20_UNI_Colab.ipynb"

# v20 cell index -> text that must be present (guards against a re-ordered or edited notebook)
V20_CELL_MARKERS = {
    6: "HP_SETS = {",
    19: "class PANDADataset(Dataset):",
    21: "class RetentionBlock(nn.Module):",
    23: "class DualBranchModel(nn.Module):",
    25: "def create_model(experiment_name, hp_name):",
    27: "class FocalLoss(nn.Module):",
    29: "def compute_detailed_metrics(y_true, y_pred):",
    31: "class EarlyStopping:",
    37: "def run_phase_0(device):",
}

BASELINE_AGGREGATORS = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
# v20 cell 25 printed output + _v20_results_extracted.txt; keyed by encoder input dimension
PUBLISHED_PARAMS = {
    1024: {"ABMIL": 790791, "DualBranch": 790791, "SpatialMult": 1839879, "SpatialAdd": 1839879,
           "RetNet": 4204295, "SpatialMultRetNet": 4204295},
    1536: {"ABMIL": 1052935, "DualBranch": 1052935, "SpatialMult": 2102023, "SpatialAdd": 2102023,
           "RetNet": 4466439, "SpatialMultRetNet": 4466439},
}
ENCODER_OF_DIM = {1024: "UNI", 1536: "UNI2-h"}

_NB_CACHE = {}


def v20_cell(i, nb_path=V20_NOTEBOOK):
    """Source text of v20 notebook cell i, verbatim."""
    key = str(nb_path)
    if key not in _NB_CACHE:
        _NB_CACHE[key] = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    src = "".join(_NB_CACHE[key]["cells"][i]["source"])
    marker = V20_CELL_MARKERS.get(i)
    assert marker is None or marker in src, f"v20 cell {i}: marker {marker!r} not found -- has the notebook changed?"
    return src


def v20_assignment(name, nb_path=V20_NOTEBOOK):
    """(source text, value) of the dict literal `name = {...}` in v20 cell 6 (CONFIG or HP_SETS), verbatim."""
    src = v20_cell(6, nb_path)
    tag = f"\n{name} = {{"
    assert src.count(tag) == 1, f"expected exactly one '{name} = {{' in v20 cell 6"
    start = src.index(tag) + 1
    depth = 0
    for j in range(src.index("{", start), len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                text = src[start:j + 1]
                return text, ast.literal_eval(text.split("=", 1)[1].strip())
    raise ValueError(f"unbalanced braces after {name} in v20 cell 6")


VARIANT_CELL = r'''
# ============================================================
# NCA revision R1 -- R1_04 architectural ablation variants (Reviewer 2 comment 8; matrix rows R2-8c/g/h/i/j)
# Thin subclasses / constructor switches on top of the VERBATIM v20 classes defined by the three cells above.
# Nothing in the v20 classes or in the v20 create_model is modified; every v20 experiment name (e.g. 'RetNet_bestHP')
# is delegated unchanged to the v20 factory, so published checkpoints load with strict=True.
# Source of truth: CLAM-master/final-code/09-nca-revision/tools/variant_models.py (VARIANT_CELL).
# ============================================================
import threading
from collections import OrderedDict

for _name in ('GatedAttention', 'RetentionBlock', 'DualBranchModel', 'create_model', 'CONFIG', 'HP_SETS'):
    assert _name in globals(), f'{_name} missing: run the verbatim v20 model cells (21, 23, 25) first'
if not getattr(create_model, '_r1_04_wrapper', False):      # keep the original v20 factory (safe to re-run this cell)
    _V20_CREATE_MODEL = create_model
R1_04_BASE_K = int(CONFIG['K'])                               # published top-K (v20 cell 6), read once, never mutated here
assert R1_04_BASE_K == 128, R1_04_BASE_K

# ---- gamma banks: 8 heads, one gamma per head, ascending (head i gets bank[i]) ----
GAMMA_BANK_PUBLISHED = [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]    # v20 best-HP bank (cell 6)
GAMMA_BANK_A = [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99]             # v20 default-HP bank (cell 6)
# bank B: eight values spaced uniformly in log(1 - gamma) between 0.50 and 0.995: 1 - gamma_i = 0.5 * 0.01 ** (i / 7)
GAMMA_BANK_B = [0.5000, 0.7410, 0.8659, 0.9305, 0.9640, 0.9814, 0.9903, 0.9950]   # rounded to 4 decimals
assert all(abs(g - (1.0 - 0.5 * 0.01 ** (i / 7))) < 5e-5 for i, g in enumerate(GAMMA_BANK_B))
assert HP_SETS['best']['gamma_values'] == GAMMA_BANK_PUBLISHED and HP_SETS['default']['gamma_values'] == GAMMA_BANK_A


def dual_branch_embeddings(model, x, coords=None, temperature=1.0):
    """Body of the v20 DualBranchModel.forward (cell 23) line for line, stopped before the fusion: returns
    (M_clam, M_retention) instead of classifier(M_clam + M_retention). test_variant_models.py checks that
    model.classifier(M_clam + M_retention) is bit-identical to the v20 forward."""
    h = model.feature_transform(x)
    A = model.attention(h, temperature)
    A_softmax = F.softmax(A, dim=0)
    K_actual = min(model.K, h.size(0))
    topk_indices = torch.topk(A, K_actual).indices
    h_topk = h[topk_indices]
    A_topk = A_softmax[topk_indices]
    M_clam = torch.sum(A_topk.unsqueeze(-1) * h_topk, dim=0)
    if model.retention_module is None:
        M_retention = h_topk.mean(dim=0)
    elif model.needs_coords:
        M_retention = model.retention_module(h_topk, coords[topk_indices]).mean(dim=0)
    else:
        M_retention = model.retention_module(h_topk).mean(dim=0)
    return M_clam, M_retention


class FusionDualBranchModel(DualBranchModel):
    """v20 DualBranchModel with another fusion of the two slide embeddings (R2-8j). Everything before the fusion
    (feature transform, gated attention, top-K, CLAM branch, retention branch) is the v20 code.
      fusion='add'    : classifier(M_clam + M_ret), classifier = Linear(hidden, 6)            (= v20; tests only)
      fusion='concat' : classifier([M_clam; M_ret]), classifier = Linear(2*hidden, 6) replaces the v20 head
      fusion='gated'  : g = sigmoid(W_g [M_clam; M_ret] + b_g), g in (0,1)^hidden (element-wise, GMU-style),
                        M = g * M_clam + (1 - g) * M_ret, then the v20 head Linear(hidden, 6)
    New layers use the PyTorch default initialisation."""
    FUSIONS = ('add', 'concat', 'gated')

    def __init__(self, input_dim, hidden_dim=512, n_classes=6, dropout=0.25, K=128,
                 retention_module=None, needs_coords=False, fusion='concat'):
        super().__init__(input_dim, hidden_dim, n_classes, dropout, K, retention_module, needs_coords)
        assert fusion in self.FUSIONS, fusion
        self.fusion = fusion
        if fusion == 'concat':
            self.classifier = nn.Linear(2 * hidden_dim, n_classes)
        elif fusion == 'gated':
            self.fusion_gate = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(self, x, coords=None, temperature=1.0):
        M_clam, M_retention = dual_branch_embeddings(self, x, coords, temperature)
        if self.fusion == 'add':
            return self.classifier(M_clam + M_retention)
        z = torch.cat([M_clam, M_retention], dim=-1)
        if self.fusion == 'concat':
            return self.classifier(z)
        g = torch.sigmoid(self.fusion_gate(z))
        return self.classifier(g * M_clam + (1.0 - g) * M_retention)


class RetNetOnlyModel(DualBranchModel):
    """Single-branch RetNet (R2-8c): the v20 DualBranchModel WITHOUT the CLAM weighted-pooling branch.
    Kept    : feature transform; gated attention, used ONLY to rank patches for the top-K selection; top-K
              (K_actual = min(K, N)); the enhanced RetentionBlock over the top-K patches; mean pooling of the block
              output (M_ret); classifier Linear(hidden, 6) on M_ret alone.
    Removed : M_clam = sum_i softmax(A)_i h_i over the top-K patches, and the additive fusion M_clam + M_ret.
    Consequence: torch.topk indices carry no gradient and A enters the loss only through M_clam, so with
    pooling='mean' the gated-attention parameters receive NO gradient and stay at their seeded initialisation; the
    ranking is then a fixed (untrained) gated-attention score applied to the learned feature transform.
    pooling='attn' (run 14, RetNetOnly_attnPool; scheduled next to RetNetOnly so that the untrained-ranker case stays
    visible): M_ret = sum_i softmax(A_topk)_i out_i, which gives the ranker a learning signal at the price of attention
    pooling inside the single branch."""
    POOLINGS = ('mean', 'attn')

    def __init__(self, input_dim, hidden_dim=512, n_classes=6, dropout=0.25, K=128,
                 retention_module=None, needs_coords=False, pooling='mean'):
        assert retention_module is not None, 'RetNetOnlyModel needs a retention block'
        super().__init__(input_dim, hidden_dim, n_classes, dropout, K, retention_module, needs_coords)
        assert pooling in self.POOLINGS, pooling
        self.pooling = pooling

    def forward(self, x, coords=None, temperature=1.0):
        h = self.feature_transform(x)
        A = self.attention(h, temperature)                       # ranking scores (no CLAM pooling with them)
        K_actual = min(self.K, h.size(0))
        topk_indices = torch.topk(A, K_actual).indices
        h_topk = h[topk_indices]
        if self.needs_coords:
            out = self.retention_module(h_topk, coords[topk_indices])
        else:
            out = self.retention_module(h_topk)
        if self.pooling == 'mean':
            M_retention = out.mean(dim=0)
        else:
            w = F.softmax(A[topk_indices], dim=0)
            M_retention = torch.sum(w.unsqueeze(-1) * out, dim=0)
        return self.classifier(M_retention)


# ---- registry: the 14 scheduled runs, order fixed (run 14 added on 2026-10-30) ----
VARIANT_DEFAULTS = {'base': 'RetNet', 'single_branch': False, 'pooling': 'mean', 'fusion': 'add',
                    'use_norm': True, 'use_residual': True, 'use_gate': True, 'use_ffn': True,
                    'K': None, 'gamma_values': None}
ABLATION_VARIANTS = OrderedDict([
    ('RetNetOnly',          {'single_branch': True}),
    ('RetNet_fusionConcat', {'fusion': 'concat'}),
    ('RetNet_fusionGated',  {'fusion': 'gated'}),
    ('RetNet_noGate',       {'use_gate': False}),
    ('RetNet_noResidual',   {'use_residual': False}),
    ('RetNet_noNorm',       {'use_norm': False}),
    ('RetNet_noFFN',        {'use_ffn': False}),
    ('RetNet_K32',          {'K': 32}),
    ('RetNet_K64',          {'K': 64}),
    ('RetNet_K256',         {'K': 256}),
    ('RetNet_K512',         {'K': 512}),
    ('SMRN_gammaA',         {'base': 'SpatialMultRetNet', 'gamma_values': GAMMA_BANK_A}),
    ('SMRN_gammaB',         {'base': 'SpatialMultRetNet', 'gamma_values': GAMMA_BANK_B}),
    ('RetNetOnly_attnPool', {'single_branch': True, 'pooling': 'attn'}),
])
ABLATION_RUNS = list(ABLATION_VARIANTS)
OPTIONAL_VARIANTS = OrderedDict()             # registered but not scheduled (none at present)
VARIANT_NOTES = {
    'RetNetOnly': 'CLAM weighted-pooling branch removed: classifier on the mean-pooled block output only; gated attention '
                  'only ranks patches for top-K and receives no gradient (stays at its seeded initialisation)',
    'RetNet_fusionConcat': 'fusion: Linear(2x512 -> 6) on [M_clam; M_ret] instead of Linear(512 -> 6) on M_clam + M_ret',
    'RetNet_fusionGated': 'fusion: g = sigmoid(W_g [M_clam; M_ret] + b), 512-d element-wise gate; M = g*M_clam + (1-g)*M_ret; '
                          'same Linear(512 -> 6) head',
    'RetNet_noGate': 'block without the Swish gate (x * sigmoid(Linear(x)))',
    'RetNet_noResidual': 'block without the residual connection around the attention sub-layer (FFN internal residual kept)',
    'RetNet_noNorm': 'block without GroupNorm(8, 512) after the attention output projection (FFN pre-LayerNorm kept)',
    'RetNet_noFFN': 'block without the FFN sub-layer (LayerNorm + 512 -> 2048 -> 512 GELU MLP + its internal residual)',
    'RetNet_K32': 'top-K = 32 (published 128) for both branches (CLAM weighted sum and block input); K_actual = min(K, N)',
    'RetNet_K64': 'top-K = 64 (published 128) for both branches (CLAM weighted sum and block input); K_actual = min(K, N)',
    'RetNet_K256': 'top-K = 256 (published 128) for both branches (CLAM weighted sum and block input); K_actual = min(K, N)',
    'RetNet_K512': 'top-K = 512 (published 128) for both branches (CLAM weighted sum and block input); K_actual = min(K, N)',
    'SMRN_gammaA': 'SpatialMultRetNet with the v20 default-HP gamma bank {0.80, ..., 0.99}; all other HPs best-HP',
    'SMRN_gammaB': 'SpatialMultRetNet with 8 gammas log-uniform in (1 - gamma) from 0.50 to 0.995; all other HPs best-HP',
    'RetNetOnly_attnPool': 'RetNetOnly with softmax(A_topk)-weighted pooling of the block output, so the gated-attention '
                           'ranker receives a gradient (trained-ranker counterpart of RetNetOnly)',
}


def variant_spec(name=None, **overrides):
    """Full spec of a registered variant (name) or of an ad-hoc spec (name=None, tests)."""
    table = OrderedDict(ABLATION_VARIANTS)
    table.update(OPTIONAL_VARIANTS)
    spec = dict(VARIANT_DEFAULTS)
    if name is not None:
        if name not in table:
            raise KeyError(f'unknown R1_04 variant {name!r}')
        spec.update(table[name])
    spec.update(overrides)
    unknown = set(spec) - set(VARIANT_DEFAULTS)
    assert not unknown, f'unknown spec keys {unknown}'
    spec['name'] = name if name is not None else 'adhoc'
    assert spec['base'] in ('RetNet', 'SpatialMultRetNet'), spec['base']
    assert spec['fusion'] in FusionDualBranchModel.FUSIONS and spec['pooling'] in RetNetOnlyModel.POOLINGS
    assert not (spec['single_branch'] and spec['fusion'] != 'add'), 'the single-branch model has no fusion'
    assert spec['gamma_values'] is None or spec['base'] == 'SpatialMultRetNet', 'gamma banks act only on spatial heads'
    return spec


def build_variant(spec, hp_name):
    """Build (model, hp) for a spec. Same construction order as the v20 factory (cell 25): retention block first, then
    the model, so an empty spec reproduces the v20 RetNet / SpatialMultRetNet initialisation exactly under the same seed."""
    hp = HP_SETS[hp_name].copy()
    spatial = spec['base'] == 'SpatialMultRetNet'
    if spec['gamma_values'] is not None:
        hp['gamma_values'] = [float(g) for g in spec['gamma_values']]
    K = int(spec['K']) if spec['K'] is not None else R1_04_BASE_K
    retention = RetentionBlock(
        hidden_dim=CONFIG['hidden_dim'], num_heads=CONFIG['num_heads'],
        gamma_values=hp['gamma_values'] if spatial else None,
        use_spatial=spatial, spatial_mode='multiplicative',
        use_norm=spec['use_norm'], norm_type='group', num_groups=CONFIG['num_groups'],
        use_residual=spec['use_residual'], use_gate=spec['use_gate'], use_ffn=spec['use_ffn'],
        ffn_expansion=CONFIG['ffn_expansion'], dropout=hp['dropout'])
    args = (CONFIG['input_dim'], CONFIG['hidden_dim'], CONFIG['n_classes'], hp['dropout'], K)
    if spec['single_branch']:
        model = RetNetOnlyModel(*args, retention_module=retention, needs_coords=spatial, pooling=spec['pooling'])
    elif spec['fusion'] != 'add':
        model = FusionDualBranchModel(*args, retention_module=retention, needs_coords=spatial, fusion=spec['fusion'])
    else:
        model = DualBranchModel(*args, retention_module=retention, needs_coords=spatial)
    hp['variant'] = {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in spec.items()}
    hp['variant'].update(K_effective=K, gamma_values_effective=list(hp['gamma_values']) if spatial else None,
                         note=VARIANT_NOTES.get(spec['name'], ''))
    return model, hp


_FOLD_CTX = threading.local()   # the R1_04 runner sets _FOLD_CTX.key = (experiment_name, hp_name, fold) in each fold worker
INIT_STATE_CACHE = {}           # (experiment_name, hp_name, fold) -> initial state_dict built in the main thread after seeding


def create_model(experiment_name, hp_name):
    """R1_04 factory. Registered ablation names -> build_variant(); every other name -> the verbatim v20 create_model.
    Inside an R1_04 fold worker the freshly built weights are replaced by the state the runner built in the main thread
    right after torch.manual_seed(1000*SEED + fold): the same initialisation as the sequential protocol, but immune to
    other fold threads re-seeding the global RNG while this model is being built."""
    if experiment_name in ABLATION_VARIANTS or experiment_name in OPTIONAL_VARIANTS:
        model, hp = build_variant(variant_spec(experiment_name), hp_name)
    else:
        model, hp = _V20_CREATE_MODEL(experiment_name, hp_name)
    key = getattr(_FOLD_CTX, 'key', None)
    if key is not None and tuple(key[:2]) == (experiment_name, hp_name) and key in INIT_STATE_CACHE:
        model.load_state_dict(INIT_STATE_CACHE[key], strict=True)
    return model, hp


create_model._r1_04_wrapper = True


def variant_param_table(names=None, hp_name='best'):
    """[(name, n_params, needs_coords, K_effective, note)] for the given variant names (default: the 13 runs)."""
    rows = []
    for name in (names if names is not None else ABLATION_RUNS):
        m, hp = create_model(name, hp_name)
        rows.append((name, sum(p.numel() for p in m.parameters()), m.needs_coords, hp['variant']['K_effective'],
                     hp['variant']['note']))
        del m
    return rows


print(f'R1_04 variants defined: {len(ABLATION_RUNS)} scheduled runs + {len(OPTIONAL_VARIANTS)} optional; '
      f'published K = {R1_04_BASE_K}; v20 experiment names are delegated to the v20 factory.')
'''


def build_namespace(input_dim=1024, lr=2e-4, extra_cells=(), experiments=(), quiet=True, nb_path=V20_NOTEBOOK):
    """Execute v20 cells 21, 23, 25 (verbatim) + VARIANT_CELL into a fresh namespace and return it.

    CONFIG / HP_SETS are the v20 cell-6 literals (verbatim) with input_dim / encoder / file_ext set as v20 set_encoder()
    does and the learning rate set to the tuned value (2e-4, best_lr.json). `experiments` feeds the factory self-test
    loop at the end of cell 25 (empty by default to keep the build cheap). `extra_cells` are further v20 cells to run
    afterwards (e.g. 27 for the losses)."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _, config = v20_assignment("CONFIG", nb_path)
    _, hp_sets = v20_assignment("HP_SETS", nb_path)
    config.update(input_dim=input_dim, encoder_name=ENCODER_OF_DIM.get(input_dim, f"SYN{input_dim}"),
                  file_ext=".h5" if input_dim == 1536 else ".pt")
    for hp in hp_sets.values():
        hp["lr"] = lr
    ns = dict(np=np, torch=torch, nn=nn, F=F, CONFIG=config, HP_SETS=hp_sets, EXPERIMENTS=list(experiments),
              __name__="r1_04_namespace")
    log = io.StringIO()
    with (contextlib.redirect_stdout(log) if quiet else contextlib.nullcontext()):
        for i in (21, 23, 25):
            exec(compile(v20_cell(i, nb_path), f"<v20 cell {i}>", "exec"), ns)
        exec(compile(VARIANT_CELL, "<VARIANT_CELL>", "exec"), ns)
        for i in extra_cells:
            exec(compile(v20_cell(i, nb_path), f"<v20 cell {i}>", "exec"), ns)
    ns["_build_log"] = log.getvalue()
    return ns


def param_table(input_dim):
    """{name: n_params} for the six published best-HP configurations and every R1_04 variant (scheduled + optional)."""
    ns = build_namespace(input_dim=input_dim)
    out = {}
    for agg in BASELINE_AGGREGATORS:
        m, _ = ns["create_model"](f"{agg}_bestHP", "best")
        out[f"{agg}_bestHP"] = sum(p.numel() for p in m.parameters())
        del m
    for name, n, *_ in ns["variant_param_table"](ns["ABLATION_RUNS"] + list(ns["OPTIONAL_VARIANTS"])):
        out[name] = n
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--print-cell", action="store_true")
    a = ap.parse_args()
    if a.print_cell:
        print(VARIANT_CELL)
    if a.table:
        for d in (1024, 1536):
            t = param_table(d)
            print(f"\n{ENCODER_OF_DIM[d]} ({d}-d input)")
            for k, v in t.items():
                print(f"  {k:28s} {v:>12,}")
