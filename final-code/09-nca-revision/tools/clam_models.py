"""clam_models.py -- CLAM-SB / CLAM-MB baselines and the shared nested-protocol adapter for the NCA R1 revision
(manuscript NCAA-D-26-03151; Reviewer #2 comment 5 = matrix row R2-5c; Reviewer #3 point 1 = rows R3-1b / R2-5d).

Single source of truth (same pattern as nested_training.py): every code string below is exec'd on CPU by
tools/test_clam_models.py AND inserted verbatim into the generated notebooks
(R1_03b_clam_baselines_nested.ipynb, R1_03_karolinska_only_protocol.ipynb), so the tested text and the run text
cannot diverge.

  CLAM_MODELS_CELL        Attn_Net / Attn_Net_Gated / CLAM_SB / CLAM_MB copied from the official
                          CLAM-master/clam-framework/models/model_clam.py with the minimal [R1] changes listed in the
                          cell header; CLAM_SETTINGS (official defaults); create_clam_model(); train_step_clam()
                          (official objective bag_weight * bag + (1 - bag_weight) * instance); make_model() (shared
                          factory: CLAM_* -> CLAM, anything else -> the v20 create_model of cells 21/23/25).
  build_clam_nested_cell  derives, by exact-once text substitutions on nested_training.NESTED_CELL (each asserted),
                          train_one_fold_nested_clam() (same loop, inner-validation selection, early stopping, legacy
                          statistic; only the training step adds the instance-clustering loss) and
                          _run_single_fold_nested_r1() (model dispatch + optional pre-built model so that parallel
                          folds keep the deterministic per-fold initialisation of the sequential reference path).
  RUNNER_CELL             resume-safe experiment runner (fold granularity) + gates: record fields of protocol spec
                          Section 4, probability sums, argmax/QWK consistency, legacy >= selected, outer-test slide set,
                          strict checkpoint reload with re-evaluation, fp32 state dict, parameter count.
  EXTERNAL_CELL           bag loader (.pt / provider .h5), external inference -> per_fold_probs CSV
                          (seed,exp,encoder,fold,cohort,feature_source,slide_id,label,prob_0..prob_5), decoding
                          (argmax; E[ISUP] at T = 1 as in the published audit), TCGA compositions (cancer-only,
                          matched-20 benign with the published ordering and seeds 1-20, full), per-arm (feature
                          pipeline) per-fold-model mean +/- SD (competitor style) and five-fold ensemble summaries,
                          UNI2-h pipeline-sensitivity delta (trident_archive - reproduced_clam), PANDA nested summary.

Importing this module exec's CLAM_MODELS_CELL into the module namespace, so `from clam_models import CLAM_SB, CLAM_MB`
works (create_clam_model needs CONFIG / HP_SETS, which the caller sets as module attributes).
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")

# ======================================================================================================================
CLAM_MODELS_CELL = r'''
# ============================================================
# CLAM-SB / CLAM-MB baselines (NCA R1): official CLAM code with minimal, marked [R1] changes
# Source: CLAM-master/clam-framework/models/model_clam.py (mahmoodlab/CLAM); training defaults from main.py and
# utils/core_utils.py of the same repository.
# [R1] changes (parameter names unchanged, so official state dicts load with strict=True):
#   1. forward(): extra keywords `temperature` (1.0 = official CLAM, which has no attention temperature) and `coords`
#      (ignored: CLAM is coordinate-free), so the shared nested loop calls every model the same way. Returns logits
#      (1 x C) by default, (logits, instance_loss) with instance_eval=True, the official 5-tuple with return_all=True.
#   2. inst_eval / inst_eval_out: k = min(k_sample, N) (the official topk raises for bags with < k_sample patches).
#   3. the slide label is read once per slide (official: one .item() per class) and instance predictions are copied
#      to the CPU only when log_inst_preds=True (logging only): fewer host-device syncs, identical loss.
#   4. class attributes needs_coords = False and is_clam = True (dispatch in the shared runner).
# ============================================================

class Attn_Net(nn.Module):
    """Attention network without gating (official, 2 fc layers)."""
    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net, self).__init__()
        self.module = [nn.Linear(L, D), nn.Tanh()]
        if dropout:
            self.module.append(nn.Dropout(0.25))
        self.module.append(nn.Linear(D, n_classes))
        self.module = nn.Sequential(*self.module)

    def forward(self, x):
        return self.module(x), x  # N x n_classes


class Attn_Net_Gated(nn.Module):
    """Attention network with sigmoid gating (official, 3 fc layers; `dropout` is a flag, p is fixed at 0.25)."""
    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [nn.Linear(L, D), nn.Tanh()]
        self.attention_b = [nn.Linear(L, D), nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))
        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = a.mul(b)
        A = self.attention_c(A)  # N x n_classes
        return A, x


class CLAM_SB(nn.Module):
    """CLAM with a single attention branch (official) + [R1] interface changes."""
    needs_coords = False   # [R1] 4
    is_clam = True         # [R1] 4

    def __init__(self, gate=True, size_arg="small", dropout=0., k_sample=8, n_classes=2,
                 instance_loss_fn=nn.CrossEntropyLoss(), subtyping=False, embed_dim=1024):
        super().__init__()
        self.size_dict = {"small": [embed_dim, 512, 256], "big": [embed_dim, 512, 384]}
        size = self.size_dict[size_arg]
        fc = [nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout)]
        if gate:
            attention_net = Attn_Net_Gated(L=size[1], D=size[2], dropout=dropout, n_classes=1)
        else:
            attention_net = Attn_Net(L=size[1], D=size[2], dropout=dropout, n_classes=1)
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)
        self.classifiers = nn.Linear(size[1], n_classes)
        instance_classifiers = [nn.Linear(size[1], 2) for i in range(n_classes)]
        self.instance_classifiers = nn.ModuleList(instance_classifiers)
        self.k_sample = k_sample
        self.instance_loss_fn = instance_loss_fn
        self.n_classes = n_classes
        self.subtyping = subtyping
        self.log_inst_preds = False   # [R1] 3

    @staticmethod
    def create_positive_targets(length, device):
        return torch.full((length, ), 1, device=device).long()

    @staticmethod
    def create_negative_targets(length, device):
        return torch.full((length, ), 0, device=device).long()

    # instance-level evaluation for the in-the-class attention branch
    def inst_eval(self, A, h, classifier):
        device = h.device
        if len(A.shape) == 1:
            A = A.view(1, -1)
        k = min(self.k_sample, A.shape[-1])   # [R1] 2
        top_p_ids = torch.topk(A, k)[1][-1]
        top_p = torch.index_select(h, dim=0, index=top_p_ids)
        top_n_ids = torch.topk(-A, k, dim=1)[1][-1]
        top_n = torch.index_select(h, dim=0, index=top_n_ids)
        p_targets = self.create_positive_targets(k, device)
        n_targets = self.create_negative_targets(k, device)

        all_targets = torch.cat([p_targets, n_targets], dim=0)
        all_instances = torch.cat([top_p, top_n], dim=0)
        logits = classifier(all_instances)
        all_preds = torch.topk(logits, 1, dim=1)[1].squeeze(1)
        instance_loss = self.instance_loss_fn(logits, all_targets)
        return instance_loss, all_preds, all_targets

    # instance-level evaluation for the out-of-the-class attention branch
    def inst_eval_out(self, A, h, classifier):
        device = h.device
        if len(A.shape) == 1:
            A = A.view(1, -1)
        k = min(self.k_sample, A.shape[-1])   # [R1] 2
        top_p_ids = torch.topk(A, k)[1][-1]
        top_p = torch.index_select(h, dim=0, index=top_p_ids)
        p_targets = self.create_negative_targets(k, device)
        logits = classifier(top_p)
        p_preds = torch.topk(logits, 1, dim=1)[1].squeeze(1)
        instance_loss = self.instance_loss_fn(logits, p_targets)
        return instance_loss, p_preds, p_targets

    def forward(self, h, label=None, instance_eval=False, return_features=False, attention_only=False,
                temperature=1.0, coords=None, return_all=False):   # [R1] 1: temperature, coords, return_all
        A, h = self.attention_net(h)  # NxK
        A = torch.transpose(A, 1, 0)  # KxN
        if temperature != 1.0:        # [R1] 1 (CLAM has no attention temperature; R1 always passes 1.0)
            A = A / temperature
        if attention_only:
            return A
        A_raw = A
        A = F.softmax(A, dim=1)  # softmax over N

        if instance_eval:
            total_inst_loss = 0.0
            all_preds = []
            all_targets = []
            # [R1] 3: official = F.one_hot(label, num_classes).squeeze()[i].item() for every class i (same targets)
            lab = int(label.reshape(-1)[0]) if torch.is_tensor(label) else int(label)
            for i in range(len(self.instance_classifiers)):
                inst_label = 1 if i == lab else 0
                classifier = self.instance_classifiers[i]
                if inst_label == 1:  # in-the-class
                    instance_loss, preds, targets = self.inst_eval(A, h, classifier)
                else:  # out-of-the-class
                    if self.subtyping:
                        instance_loss, preds, targets = self.inst_eval_out(A, h, classifier)
                    else:
                        continue
                if self.log_inst_preds:   # [R1] 3
                    all_preds.extend(preds.cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())
                total_inst_loss += instance_loss

            if self.subtyping:
                total_inst_loss /= len(self.instance_classifiers)

        M = torch.mm(A, h)
        logits = self.classifiers(M)
        if not return_all:   # [R1] 1
            return (logits, total_inst_loss) if instance_eval else logits
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        Y_prob = F.softmax(logits, dim=1)
        if instance_eval:
            results_dict = {'instance_loss': total_inst_loss, 'inst_labels': np.array(all_targets),
                            'inst_preds': np.array(all_preds)}
        else:
            results_dict = {}
        if return_features:
            results_dict.update({'features': M})
        return logits, Y_prob, Y_hat, A_raw, results_dict


class CLAM_MB(CLAM_SB):
    """CLAM with one attention branch and one bag classifier per class (official) + [R1] interface changes."""
    def __init__(self, gate=True, size_arg="small", dropout=0., k_sample=8, n_classes=2,
                 instance_loss_fn=nn.CrossEntropyLoss(), subtyping=False, embed_dim=1024):
        nn.Module.__init__(self)
        self.size_dict = {"small": [embed_dim, 512, 256], "big": [embed_dim, 512, 384]}
        size = self.size_dict[size_arg]
        fc = [nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout)]
        if gate:
            attention_net = Attn_Net_Gated(L=size[1], D=size[2], dropout=dropout, n_classes=n_classes)
        else:
            attention_net = Attn_Net(L=size[1], D=size[2], dropout=dropout, n_classes=n_classes)
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)
        bag_classifiers = [nn.Linear(size[1], 1) for i in range(n_classes)]  # an independent linear layer per class
        self.classifiers = nn.ModuleList(bag_classifiers)
        instance_classifiers = [nn.Linear(size[1], 2) for i in range(n_classes)]
        self.instance_classifiers = nn.ModuleList(instance_classifiers)
        self.k_sample = k_sample
        self.instance_loss_fn = instance_loss_fn
        self.n_classes = n_classes
        self.subtyping = subtyping
        self.log_inst_preds = False   # [R1] 3

    def forward(self, h, label=None, instance_eval=False, return_features=False, attention_only=False,
                temperature=1.0, coords=None, return_all=False):   # [R1] 1: temperature, coords, return_all
        A, h = self.attention_net(h)  # NxK
        A = torch.transpose(A, 1, 0)  # KxN
        if temperature != 1.0:        # [R1] 1
            A = A / temperature
        if attention_only:
            return A
        A_raw = A
        A = F.softmax(A, dim=1)  # softmax over N

        if instance_eval:
            total_inst_loss = 0.0
            all_preds = []
            all_targets = []
            lab = int(label.reshape(-1)[0]) if torch.is_tensor(label) else int(label)   # [R1] 3
            for i in range(len(self.instance_classifiers)):
                inst_label = 1 if i == lab else 0
                classifier = self.instance_classifiers[i]
                if inst_label == 1:  # in-the-class
                    instance_loss, preds, targets = self.inst_eval(A[i], h, classifier)
                else:  # out-of-the-class
                    if self.subtyping:
                        instance_loss, preds, targets = self.inst_eval_out(A[i], h, classifier)
                    else:
                        continue
                if self.log_inst_preds:   # [R1] 3
                    all_preds.extend(preds.cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())
                total_inst_loss += instance_loss

            if self.subtyping:
                total_inst_loss /= len(self.instance_classifiers)

        M = torch.mm(A, h)

        logits = torch.empty(1, self.n_classes).float().to(M.device)
        for c in range(self.n_classes):
            logits[0, c] = self.classifiers[c](M[c])

        if not return_all:   # [R1] 1
            return (logits, total_inst_loss) if instance_eval else logits
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        Y_prob = F.softmax(logits, dim=1)
        if instance_eval:
            results_dict = {'instance_loss': total_inst_loss, 'inst_labels': np.array(all_targets),
                            'inst_preds': np.array(all_preds)}
        else:
            results_dict = {}
        if return_features:
            results_dict.update({'features': M})
        return logits, Y_prob, Y_hat, A_raw, results_dict


# ── CLAM settings: official defaults unless stated (sources: main.py argparse, utils/core_utils.py) ──
CLAM_SETTINGS = {
    'gate': True,            # official default (CLAM_SB/CLAM_MB gate=True; core_utils never overrides it)
    'size_arg': 'small',     # official default (--model_size small): fc embed_dim->512, gated attention 512->256
    'dropout': 0.25,         # official CLI default (--drop_out 0.25): fc dropout p=0.25; gated-attention dropout p=0.25
    'k_sample': 8,           # official default (--B 8): top/bottom-attended patches per instance classifier
    'inst_loss': 'ce',       # official argparse default (--inst_loss None -> nn.CrossEntropyLoss in core_utils); the
                             # README example commands use 'svm' (SmoothTop1SVM from the external `topk` package)
    'subtyping': True,       # official multi-class setting (main.py asserts --subtyping for its multi-class task)
    'bag_weight': 0.7,       # official default (--bag_weight 0.7): loss = 0.7 * bag + 0.3 * instance
    'attention_temperature': 1.0,   # CLAM has no attention temperature
}


def create_clam_model(experiment_name, hp_name='best'):
    """CLAM_SB* / CLAM_MB* -> (model, hp). hp = the pipeline's optimisation settings HP_SETS[hp_name] (optimizer, LR,
    weight decay, focal + label-smoothing bag loss; class weights via CONFIG) plus the CLAM settings above."""
    s = CLAM_SETTINGS
    if s['inst_loss'] != 'ce':
        raise NotImplementedError("inst_loss='svm' needs the external topk package (SmoothTop1SVM); R1 uses 'ce'")
    hp = HP_SETS[hp_name].copy()
    hp.pop('gamma_values', None)                       # spatial gamma bank: not used by CLAM
    hp.update({'dropout': s['dropout'], 'attention_temperature': s['attention_temperature'],
               'bag_weight': s['bag_weight'], 'clam': dict(s)})
    kwargs = dict(gate=s['gate'], size_arg=s['size_arg'], dropout=s['dropout'], k_sample=s['k_sample'],
                  n_classes=CONFIG['n_classes'], instance_loss_fn=nn.CrossEntropyLoss(),
                  subtyping=s['subtyping'], embed_dim=CONFIG['input_dim'])
    if experiment_name.startswith('CLAM_SB'):
        model = CLAM_SB(**kwargs)
    elif experiment_name.startswith('CLAM_MB'):
        model = CLAM_MB(**kwargs)
    else:
        raise ValueError(f'Unknown CLAM experiment: {experiment_name}')
    return model, hp


def make_model(experiment_name, hp_name):
    """Shared factory: CLAM_* -> create_clam_model(); anything else -> the v20 create_model() (cells 21/23/25)."""
    if experiment_name.startswith('CLAM_'):
        return create_clam_model(experiment_name, hp_name)
    return create_model(experiment_name, hp_name)


def train_step_clam(model, feat, label_t, criterion, bag_weight, temperature=1.0):
    """One CLAM training forward with the official objective of utils/core_utils.train_loop_clam:
    total = bag_weight * bag_loss + (1 - bag_weight) * instance_loss. The bag loss is the pipeline's criterion
    (create_loss: focal gamma 1 + label smoothing 0.1 + outer-training class weights), as for every other aggregator.
    Returns (logits, total_loss, bag_loss, instance_loss)."""
    logits, inst_loss = model(feat, label=label_t, instance_eval=True, temperature=temperature)
    bag_loss = criterion(logits, label_t)
    return logits, bag_weight * bag_loss + (1 - bag_weight) * inst_loss, bag_loss, inst_loss


def clam_param_count(embed_dim, n_classes=6, multi_branch=False, hidden=512, attn=256):
    """Analytic parameter count of the gated 'small' CLAM (cross-check of the instantiated models)."""
    n_att = n_classes if multi_branch else 1
    fc = embed_dim * hidden + hidden
    gated = 2 * (hidden * attn + attn) + attn * n_att + n_att
    bag = n_classes * (hidden + 1)                 # SB: Linear(512, C); MB: C x Linear(512, 1)
    inst = n_classes * (hidden * 2 + 2)            # C x Linear(512, 2)
    return fc + gated + bag + inst
'''

# ======================================================================================================================
# Derivation of the CLAM trainer / dispatching runner from nested_training.NESTED_CELL (exact-once substitutions)
# ======================================================================================================================
_OLD_STEP = """            with ctx:
                if train_model.needs_coords:
                    out = train_model(feat, coord.to(device, non_blocking=True), attn_temp)
                else:
                    out = train_model(feat, temperature=attn_temp)
                loss = criterion(out.unsqueeze(0) if out.dim() == 1 else out, label_t)
"""
_NEW_STEP = """            with ctx:
                # [R1-CLAM] official CLAM objective: bag_weight * bag loss + (1 - bag_weight) * instance-clustering loss
                out, loss, bag_loss, inst_loss = train_step_clam(train_model, feat, label_t, criterion, bag_weight, attn_temp)
"""
_OLD_BUILD = """    torch.manual_seed(fold_seed(seed, fold))
    model, hp = create_model(exp_name, hp_name)
    m = train_one_fold_nested(model, hp, train_loader, val_loader, test_loader, cw, device, fold, exp_name, seed, use_compile)
"""
_NEW_BUILD = """    if model is None:                      # [R1] sequential path: identical to the reference (seed, then build)
        torch.manual_seed(fold_seed(seed, fold))
        model, hp = make_model(exp_name, hp_name)
    # [R1] parallel path: the caller built the model in the main thread right after torch.manual_seed(fold_seed(seed, fold))
    trainer = train_one_fold_nested_clam if getattr(model, 'is_clam', False) else train_one_fold_nested
    m = trainer(model, hp, train_loader, val_loader, test_loader, cw, device, fold, exp_name, seed, use_compile)
"""
_OLD_REC = "    rec['hp'] = hp; rec['config'] = {k: v for k, v in CONFIG.items() if not callable(v)}\n"
_NEW_REC = _OLD_REC + ("    rec.update({'exp': exp_name, 'encoder': CONFIG['encoder_name'], 'protocol': PROTOCOL,   # [R1]\n"
                       "                'params': int(m['params']), 'fold_time_min': float(m['fold_time_min'])})\n")


def _rep1(text, old, new, where):
    n = text.count(old)
    assert n == 1, f"{where}: expected exactly 1 match for {old[:70]!r}, found {n}"
    return text.replace(old, new)


def _function_block(text, name, end_marker=None):
    start = text.index(f"\ndef {name}(") + 1
    end = text.index(end_marker, start) if end_marker else len(text)
    return text[start:end].rstrip() + "\n"


def build_clam_nested_cell(nested_cell):
    """Return the notebook cell text with train_one_fold_nested_clam() and _run_single_fold_nested_r1(), derived from
    the reference NESTED_CELL by exact-once substitutions (any upstream edit that breaks a match fails loudly)."""
    train_src = _function_block(nested_cell, "train_one_fold_nested", "\ndef _run_single_fold_nested(")
    run_src = _function_block(nested_cell, "_run_single_fold_nested")

    t = _rep1(train_src, "def train_one_fold_nested(", "def train_one_fold_nested_clam(", "trainer name")
    t = _rep1(t, '"""Train on inner-train, select on inner-val, report on the outer test fold. Returns the metrics dict."""',
              '"""[R1-CLAM] train_one_fold_nested with the CLAM training step (bag + instance-clustering loss); loop,\n'
              '    inner-validation selection, early stopping, legacy statistic and outputs are unchanged."""', "docstring")
    t = _rep1(t, "    attn_temp = hp['attention_temperature']\n",
              "    attn_temp = hp['attention_temperature']\n"
              "    bag_weight = float(hp['bag_weight'])                                 # [R1-CLAM] official default 0.7\n",
              "bag weight")
    t = _rep1(t, "        tot, n = 0.0, 0\n",
              "        tot, n = 0.0, 0\n"
              "        tot_bag, tot_inst = 0.0, 0.0                                         # [R1-CLAM] loss components\n",
              "accumulators")
    t = _rep1(t, _OLD_STEP, _NEW_STEP, "training step")
    t = _rep1(t, "            tot += float(loss.item())\n",
              "            tot += float(loss.item())\n"
              "            tot_bag = tot_bag + bag_loss.detach().float()                    # [R1-CLAM] no extra host sync\n"
              "            tot_inst = tot_inst + inst_loss.detach().float()\n",
              "component sums")
    t = _rep1(t, "'train_loss': tot / max(n, 1), ",
              "'train_loss': tot / max(n, 1), 'train_bag_loss': float(tot_bag) / max(n, 1),\n"
              "                       'train_inst_loss': float(tot_inst) / max(n, 1), ", "curves")

    r = _rep1(run_src,
              "def _run_single_fold_nested(fold, exp_name, hp_name, df, device, seed, results_dir, use_compile=False):",
              "def _run_single_fold_nested_r1(fold, exp_name, hp_name, df, device, seed, results_dir, use_compile=False,\n"
              "                               model=None, hp=None):\n"
              '    """[R1] _run_single_fold_nested + model dispatch (CLAM or v20) + optional pre-built model (parallel folds)."""',
              "runner signature")
    r = _rep1(r, _OLD_BUILD, _NEW_BUILD, "model build + trainer dispatch")
    r = _rep1(r, _OLD_REC, _NEW_REC, "record extras")

    header = ("# ============================================================\n"
              "# [R1] CLAM extension of the nested protocol, DERIVED from nested_training.NESTED_CELL by exact-once\n"
              "# substitutions (tools/clam_models.build_clam_nested_cell). Differences from the reference:\n"
              "#   train_one_fold_nested_clam: training step = bag_weight * bag + (1 - bag_weight) * instance loss;\n"
              "#       per-epoch curves also record train_bag_loss / train_inst_loss.\n"
              "#   _run_single_fold_nested_r1: make_model() dispatch (CLAM_* or v20), trainer dispatch, optional\n"
              "#       pre-built model (parallel folds), record extras (exp, encoder, protocol, params, fold_time_min).\n"
              "# ============================================================\n\n")
    return header + t + "\n\n" + r


# ======================================================================================================================
RUNNER_CELL = r'''
# ============================================================
# NCA R1 shared runner (R1_03 / R1_03b): resume-safe at fold granularity, gated, folds sequential or parallel
# ============================================================
REQUIRED_FIELDS = ['slide_ids', 'labels', 'predictions', 'probs', 'selection_metric', 'selected_epoch',
                   'inner_val_best_qwk', 'outer_qwk_at_selected', 'outer_qwk_max_over_epochs', 'outer_epoch_of_max',
                   'outer_qwk_last_epoch', 'n_epochs_run', 'curves', 'inner_split', 'hp', 'config', 'seed', 'fold']
CURVE_FIELDS = ['epoch', 'train_loss', 'inner_val_qwk', 'outer_test_qwk', 'lr', 'epoch_sec']


def assert_output_path(path):
    """Protocol spec invariant 1: every new output lives under OUT_ROOT (never under v20_fullscale / TCGA_PRAD /
    feature folders)."""
    root = os.path.abspath(OUT_ROOT)
    p = os.path.abspath(path)
    assert p == root or p.startswith(root + os.sep), f'refusing to write outside {OUT_ROOT}: {path}'
    return path


def pred_path(results_dir, exp, fold):
    return os.path.join(results_dir, 'predictions', f'{exp}_fold{fold}_predictions.json')


def ckpt_path(results_dir, exp, seed, fold):
    return os.path.join(results_dir, 'checkpoints', f'{exp}_seed{seed}_fold{fold}_selected.pt')


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def write_json_atomic(path, obj):
    assert_output_path(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=str)
    try:
        os.replace(tmp, path)
    except OSError:
        shutil.copyfile(tmp, path)
        os.remove(tmp)


def set_global_seed(seed):
    """Protocol spec Section 5: global seeds at the start of every seed run."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log_run_info(results_dir, event, **fields):
    """run_info.json (append-only): GPU, library versions, settings, start/end time of every session."""
    path = os.path.join(results_dir, 'run_info.json')
    info = read_json(path, {'sessions': []})
    entry = {'event': event, 'time': datetime.now().isoformat(timespec='seconds'), **fields}
    if event == 'start':
        cuda = torch.cuda.is_available()
        entry.update({'gpu': torch.cuda.get_device_name(0) if cuda else 'cpu',
                      'gpu_total_gb': round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if cuda else None,
                      'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                      'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__})
    info['sessions'].append(entry)
    write_json_atomic(path, info)


def check_fold_record(rec, exp, seed, fold, expected_ids=None):
    """Gate on one saved fold record (protocol spec Sections 4 and 6). Returns a list of problems (empty = valid)."""
    problems = [f'missing field {k}' for k in REQUIRED_FIELDS if k not in rec]
    if problems:
        return problems
    probs = np.asarray(rec['probs'], dtype=float)
    n = len(rec['slide_ids'])
    if probs.shape != (n, CONFIG['n_classes']) or len(rec['labels']) != n or len(rec['predictions']) != n:
        return [f'shape mismatch: probs {probs.shape}, {n} slide ids']
    dev = float(np.abs(probs.sum(1) - 1.0).max()) if n else 0.0
    if dev > 1e-4:
        problems.append(f'probability rows do not sum to 1 (max deviation {dev:.2e})')
    if [int(p) for p in probs.argmax(1)] != [int(p) for p in rec['predictions']]:
        problems.append('saved argmax predictions disagree with the saved probabilities')
    if rec['selection_metric'] != 'inner_val_qwk':
        problems.append(f"selection metric is {rec['selection_metric']}")
    if not 1 <= int(rec['selected_epoch']) <= int(rec['n_epochs_run']):
        problems.append('selected epoch outside the run')
    if rec['outer_qwk_max_over_epochs'] < rec['outer_qwk_at_selected'] - 1e-9:
        problems.append('legacy max-over-epochs QWK below the selected-epoch QWK')
    q = cohen_kappa_score(rec['labels'], rec['predictions'], weights='quadratic', labels=list(range(CONFIG['n_classes'])))
    if abs(q - rec['outer_qwk_at_selected']) > 1e-9:
        problems.append('outer QWK does not recompute from the saved labels/predictions')
    if int(rec['seed']) != int(seed) or int(rec['fold']) != int(fold):
        problems.append('seed/fold mismatch')
    if len(rec['curves']) != int(rec['n_epochs_run']) or any(k not in c for c in rec['curves'] for k in CURVE_FIELDS):
        problems.append('per-epoch curves incomplete')
    if expected_ids is not None and set(rec['slide_ids']) != set(expected_ids):
        problems.append('outer-test slide set differs from the expected fold')
    return problems


def fold_is_done(results_dir, exp, seed, fold, expected_ids=None):
    p, c = pred_path(results_dir, exp, fold), ckpt_path(results_dir, exp, seed, fold)
    if not (os.path.exists(p) and os.path.exists(c) and os.path.getsize(c) > 0):
        return False
    rec = read_json(p)
    return rec is not None and not check_fold_record(rec, exp, seed, fold, expected_ids)


def verify_checkpoint(results_dir, exp, hp_name, seed, fold, device, expected_params, n_check=8):
    """Gate: parameter count, fp32 state dict, strict reload, and re-evaluation of the first n_check outer-test slides
    against the saved probabilities. Returns the maximum absolute probability deviation."""
    ck = torch.load(ckpt_path(results_dir, exp, seed, fold), map_location='cpu', weights_only=False)
    model, hp = make_model(exp, hp_name)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == expected_params, f'{exp}: {n_params:,} parameters, expected {expected_params:,}'
    sd = ck['model_state_dict']
    assert all(v.dtype == torch.float32 for v in sd.values() if torch.is_floating_point(v)), f'{exp}: checkpoint not fp32'
    model.load_state_dict(sd, strict=True)
    assert int(ck['seed']) == int(seed) and int(ck['fold']) == int(fold) and ck['exp_name'] == exp
    rec = read_json(pred_path(results_dir, exp, fold))
    ids, labels = rec['slide_ids'][:n_check], rec['labels'][:n_check]
    loader = DataLoader(PANDADataset(ids, labels, FEATURES_DIR, CONFIG['file_ext']), batch_size=1, shuffle=False,
                        collate_fn=collate_fn, num_workers=0)
    model = model.to(device)
    _, probs, _, _, sids = _evaluate(model, loader, device, hp['attention_temperature'], device.type == 'cuda',
                                     with_ids=True)
    assert list(sids) == list(ids)
    dev = float(np.abs(np.asarray(probs) - np.asarray(rec['probs'][:n_check])).max())
    assert dev < 2e-3, f'{exp} fold {fold}: reloaded checkpoint does not reproduce the saved probabilities ({dev:.2e})'
    del model
    return dev


def update_progress(results_dir, exp, completed_folds, summary=None):
    """fold_progress.json / experiment_progress.json (bookkeeping; the authoritative completion test is
    fold_is_done on the prediction file + checkpoint)."""
    fp = os.path.join(results_dir, 'fold_progress.json')
    prog = read_json(fp, {})
    prog[exp] = {'completed_folds': sorted(int(k) for k in completed_folds),
                 'updated': datetime.now().isoformat(timespec='seconds')}
    write_json_atomic(fp, prog)
    if summary is not None:
        ep = os.path.join(results_dir, 'experiment_progress.json')
        e = read_json(ep, {})
        e[exp] = summary
        write_json_atomic(ep, e)


def _fold_line(k, m):
    return (f"   fold {k}: outer QWK {m['outer_qwk_at_selected']:.4f} at selected epoch {m['selected_epoch']} "
            f"(inner-val {m['inner_val_best_qwk']:.4f}; legacy max {m['outer_qwk_max_over_epochs']:.4f}); "
            f"{m['n_epochs_run']} epochs, {m['fold_time_min']:.1f} min")


def run_nested_experiment(exp, hp_name, df, device, seed, results_dir, expected_params, parallel=False):
    """Train every outer fold of one (seed, encoder, experiment) that has no valid record yet, then gate all five."""
    assert_output_path(results_dir)
    n_folds = CONFIG['n_folds']
    fold_ids = {k: df.loc[df['kfold'] == k, 'image_id'].tolist() for k in range(n_folds)}
    todo = [k for k in range(n_folds) if not fold_is_done(results_dir, exp, seed, k, fold_ids[k])]
    mode = 'parallel' if (parallel and len(todo) > 1 and device.type == 'cuda') else 'sequential'
    print(f"\n[{CONFIG['encoder_name']} | seed {seed} | {exp}] valid folds {sorted(set(range(n_folds)) - set(todo))}, "
          f"to train {todo} ({mode})")
    done = [k for k in range(n_folds) if k not in todo]
    update_progress(results_dir, exp, done)
    t0 = time.time()
    if todo and mode == 'parallel':
        built = {}
        for k in todo:   # initialise in the main thread: same weights as the sequential reference path
            torch.manual_seed(fold_seed(seed, k))
            built[k] = make_model(exp, hp_name)

        def worker(k):
            stream = torch.cuda.Stream(device)
            with torch.cuda.stream(stream):
                out = _run_single_fold_nested_r1(k, exp, hp_name, df, device, seed, results_dir,
                                                 model=built[k][0], hp=built[k][1])
            stream.synchronize()
            return out

        failed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(todo)) as pool:
            futures = {pool.submit(worker, k): k for k in todo}
            for fut in concurrent.futures.as_completed(futures):
                k = futures[fut]
                try:
                    _, m = fut.result()
                    print(_fold_line(k, m))
                    done.append(k)
                    update_progress(results_dir, exp, done)
                except Exception:
                    traceback.print_exc()
                    failed.append(k)
        torch.cuda.synchronize()
        built.clear()
        for k in failed:
            print(f'   fold {k} failed in parallel mode: retrying sequentially')
            _, m = _run_single_fold_nested_r1(k, exp, hp_name, df, device, seed, results_dir)
            print(_fold_line(k, m))
            done.append(k)
            update_progress(results_dir, exp, done)
    else:
        for k in todo:
            _, m = _run_single_fold_nested_r1(k, exp, hp_name, df, device, seed, results_dir)
            print(_fold_line(k, m))
            done.append(k)
            update_progress(results_dir, exp, done)
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    recs = []
    for k in range(n_folds):
        rec = read_json(pred_path(results_dir, exp, k))
        assert rec is not None, f'GATE FAILED {exp} fold {k}: no prediction file'
        problems = check_fold_record(rec, exp, seed, k, fold_ids[k])
        assert not problems, f'GATE FAILED {exp} fold {k}: {problems}'
        recs.append(rec)
    devs = [verify_checkpoint(results_dir, exp, hp_name, seed, k, device, expected_params) for k in range(n_folds)]
    q = [float(r['outer_qwk_at_selected']) for r in recs]
    leg = [float(r['outer_qwk_max_over_epochs']) for r in recs]
    summary = {'status': 'complete', 'protocol': PROTOCOL, 'encoder': CONFIG['encoder_name'], 'seed': seed,
               'fold_qwks_nested': q, 'mean_qwk_nested': float(np.mean(q)), 'sd_qwk_nested_ddof1': float(np.std(q, ddof=1)),
               'fold_qwks_legacy_max_over_epochs': leg, 'mean_qwk_legacy': float(np.mean(leg)),
               'e17_optimism': float(np.mean(leg) - np.mean(q)),
               'selected_epochs': [int(r['selected_epoch']) for r in recs], 'n_epochs_run': [int(r['n_epochs_run']) for r in recs],
               'params': int(expected_params), 'max_reload_prob_deviation': float(max(devs)),
               'wall_min_this_call': (time.time() - t0) / 60,
               'gates_passed': ['fold slide sets', 'record fields', 'probability sums', 'argmax/QWK consistency',
                                'legacy >= selected', 'strict reload + re-evaluation', 'fp32 state dict', 'parameter count']}
    update_progress(results_dir, exp, range(n_folds), summary)
    print(f"   GATES PASSED | nested QWK {summary['mean_qwk_nested']:.4f} +/- {summary['sd_qwk_nested_ddof1']:.4f} "
          f"(SD over folds, ddof 1) | legacy max-over-epochs {summary['mean_qwk_legacy']:.4f} | params {expected_params:,}")
    return summary
'''

# ======================================================================================================================
EXTERNAL_CELL = r'''
# ============================================================
# NCA R1 external evaluation helpers (shared by R1_03 / R1_03b)
# ============================================================
P_COLS = [f'prob_{i}' for i in range(6)]
OUT_COLS = ['seed', 'exp', 'encoder', 'fold', 'cohort', 'feature_source', 'slide_id', 'label'] + P_COLS
RULES = ('argmax', 'eisup')   # R1 argmax; R2 E[ISUP] at T = 1 (as e_isup in scripts/audit_dspa_decision_rule_sweep.py)
# feature_source -> evaluation arm (one consistent feature pipeline per arm; every summary is computed per arm)
ARM_OF_SOURCE = {'uni_v1_20x': 'uni_v1', 'panda_uni_v1': 'uni_v1',                 # UNI v1: our extraction (TCGA, PANDA)
                 'reproduced_clam': 'reproduced_clam', 'ts_reproduced': 'reproduced_clam',   # UNI2-h primary arm (R1_05)
                 'trident_archive': 'trident_archive'}                                       # UNI2-h sensitivity arm (DX only)


def qwk6(y, p):
    return float(cohen_kappa_score(np.asarray(y, dtype=int), np.asarray(p, dtype=int), weights='quadratic',
                                   labels=list(range(6))))


def decode(P, rule):
    P = np.asarray(P, dtype=float)
    if rule == 'argmax':
        return P.argmax(1)
    z = np.log(np.clip(P, 1e-10, 1.0))        # E[ISUP] at T = 1, identical to e_isup(P, T=1) of the published audit
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return np.clip(np.round((p * np.arange(6)).sum(1)).astype(int), 0, 5)


def load_bag(path):
    """(features N x d, coords N x 2) as float32 CPU tensors from a v20 / TCGA .pt file or a provider .h5 file."""
    if path.endswith('.h5'):
        with h5py.File(path, 'r') as f:
            feats = torch.from_numpy(np.asarray(f['features'][:])).float()
            coords = torch.from_numpy(np.asarray(f['coords'][:])).float() if 'coords' in f else None
    else:
        d = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(d, dict):
            feats = d['features'] if 'features' in d else d['embeddings']
            coords = d.get('coords', d.get('coordinates'))
        else:
            feats, coords = d, None
        feats = torch.as_tensor(feats).float()
        coords = torch.as_tensor(coords).float() if coords is not None else None
    if feats.ndim == 3:
        feats = feats.squeeze(0)
    if coords is not None and coords.ndim == 3:
        coords = coords.squeeze(0)
    if coords is None:
        coords = torch.zeros(feats.shape[0], 2)
    return feats, coords


def bag_from_cache(sid):
    """A PANDA slide from the PANDADataset RAM / GPU cache (same tensors the training loop sees)."""
    if PANDADataset._on_gpu:
        s, e = PANDADataset._gpu_offsets[sid]
        return PANDADataset._gpu_features[s:e].float(), PANDADataset._gpu_coords[s:e].float()
    return PANDADataset._cache[sid]


def index_feature_files(dirs, exts=('.h5', '.pt'), max_depth=2):
    """slide id (file stem) -> path for every feature file below the given directories (first directory wins)."""
    found = {}
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for root, subdirs, files in os.walk(d):
            rel = os.path.relpath(root, d)
            depth = 0 if rel == '.' else rel.count(os.sep) + 1
            if depth >= max_depth:
                subdirs[:] = []
            for fn in files:
                stem, ext = os.path.splitext(fn)
                if ext in exts and stem not in found:
                    found[stem] = os.path.join(root, fn)
    return found


def load_selected_models(results_dir, experiments, seed, device, expected_params):
    """Every (experiment, fold) selected checkpoint of one seed, loaded strictly -> list of model specs."""
    specs = []
    for exp, hp_name in experiments:
        for k in range(CONFIG['n_folds']):
            ck = torch.load(ckpt_path(results_dir, exp, seed, k), map_location='cpu', weights_only=False)
            model, hp = make_model(exp, hp_name)
            assert sum(p.numel() for p in model.parameters()) == expected_params[exp], f'{exp}: parameter count'
            model.load_state_dict(ck['model_state_dict'], strict=True)
            assert int(ck['seed']) == int(seed) and int(ck['fold']) == k and ck['exp_name'] == exp
            specs.append({'seed': int(seed), 'exp': exp, 'encoder': CONFIG['encoder_name'], 'fold': k,
                          'model': model.to(device).eval(), 'temperature': hp['attention_temperature']})
    return specs


def _spec_key(seed, exp, encoder, fold):
    return f'{int(seed)}|{exp}|{encoder}|{int(fold)}'


def _with_source(df):
    df = df.copy()
    df['feature_source'] = df['feature_source'].fillna('').astype(str) if 'feature_source' in df.columns else ''
    return df


def run_external_inference(specs, slides, out_csv, device, get_bag, amp=True, flush_every=25, desc='slides'):
    """Every slide through every model spec; rows (OUT_COLS) -> out_csv. A slide is identified by
    (feature_source, cohort, slide_id), so the same slide can be evaluated on two feature pipelines. Resume-safe at
    slide granularity for the current model set; rows of OTHER model sets already in out_csv (e.g. other seeds run in
    another session) are kept untouched. slides: DataFrame with slide_id, label, cohort, feature_source (+ columns
    get_bag needs). Returns this model set's rows."""
    assert_output_path(out_csv)
    assert 'feature_source' in slides.columns, 'slides need a feature_source column'
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    keys = {_spec_key(s['seed'], s['exp'], s['encoder'], s['fold']) for s in specs}
    rows, done, keep = [], set(), pd.DataFrame(columns=OUT_COLS)
    if os.path.exists(out_csv):
        prev = _with_source(pd.read_csv(out_csv))
        if len(prev):
            k = [_spec_key(a, b, c, d) for a, b, c, d in zip(prev['seed'], prev['exp'], prev['encoder'], prev['fold'])]
            mine = np.array([x in keys for x in k], dtype=bool)
            keep = prev[~mine][OUT_COLS].reset_index(drop=True)
            prev = prev[mine]
            cnt = prev.groupby(['feature_source', 'cohort', 'slide_id']).size()
            done = set(cnt[cnt == len(keys)].index)
            prev = prev[[(f, c, s) in done for f, c, s in zip(prev['feature_source'], prev['cohort'], prev['slide_id'])]]
            rows = prev[OUT_COLS].to_dict('records')
        print(f'Resuming {os.path.basename(out_csv)}: {len(done)} slides already complete for {len(keys)} models'
              f' ({len(keep)} rows of other model sets kept)')

    def _write():
        cur = pd.DataFrame(rows, columns=OUT_COLS)
        (pd.concat([keep, cur], ignore_index=True) if len(keep) else cur).to_csv(out_csv, index=False)
        return cur

    todo = slides[[(f, c, s) not in done for f, c, s in zip(slides['feature_source'], slides['cohort'], slides['slide_id'])]]
    print(f'{desc}: {len(todo)} slides x {len(specs)} models to run')
    t0 = time.time()
    for i, r in enumerate(todo.itertuples(index=False)):
        feats, coords = get_bag(r)
        x = feats.to(device, non_blocking=True)
        c = coords.to(device, non_blocking=True)
        ctx = torch.amp.autocast('cuda', enabled=amp) if device.type == 'cuda' else nullcontext()
        with torch.inference_mode(), ctx:
            logits = torch.stack([s['model'](x, coords=c, temperature=s['temperature']).float().reshape(-1)
                                  for s in specs])
        P = F.softmax(logits, dim=-1).cpu().numpy()
        for s, p in zip(specs, P):
            rows.append({'seed': s['seed'], 'exp': s['exp'], 'encoder': s['encoder'], 'fold': s['fold'],
                         'cohort': r.cohort, 'feature_source': r.feature_source, 'slide_id': r.slide_id,
                         'label': int(r.label), **{P_COLS[j]: float(p[j]) for j in range(6)}})
        if (i + 1) % flush_every == 0:
            _write()
            el = time.time() - t0
            print(f'   {i + 1}/{len(todo)} slides ({el / 60:.1f} min, ~{el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min left)')
    out = _write()
    print(f'Saved {out_csv}: {len(out)} rows for this model set ({out.slide_id.nunique()} slides)')
    return out


def merge_per_fold_csvs(files, out_csv):
    parts = [_with_source(pd.read_csv(f)) for f in files if os.path.exists(f)]
    parts = [p for p in parts if len(p)]
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)[OUT_COLS]
    df = df.drop_duplicates(subset=['seed', 'exp', 'encoder', 'fold', 'cohort', 'feature_source', 'slide_id'], keep='last')
    df.to_csv(assert_output_path(out_csv), index=False)
    return df


def load_benign_order(path):
    """Slide order of the published benign predictions file: defines the matched-20 draws (seeds 1-20)."""
    order = pd.read_csv(path)['slide_id'].tolist()
    assert len(order) == len(set(order)), 'duplicate benign slide ids'
    return order


def cohort_metrics(sub, benign_order, rule):
    """QWK per cohort for ONE model (fold model or ensemble); TCGA compositions: cancer-only, full (cancer + all
    benign), matched-20 (cancer + 20 benign; np.random.default_rng(s).choice(len(order), 20, replace=False), s = 1..20,
    over the published benign ordering, exactly as the published audit)."""
    out = {}
    pred = decode(sub[P_COLS].values, rule)
    y = sub['label'].values.astype(int)
    coh = sub['cohort'].values
    for c in sorted(set(coh)):
        m = coh == c
        out[f'{c}_n'] = int(m.sum())
        if c != 'tcga_benign':
            out[f'{c}_qwk'] = qwk6(y[m], pred[m])
    mc, mb = coh == 'tcga_cancer', coh == 'tcga_benign'
    if mc.any() and mb.any():
        out['tcga_full_qwk'] = qwk6(y[mc | mb], pred[mc | mb])
        out['tcga_benign_isup0'] = int((pred[mb] == 0).sum())
        bpred = dict(zip(sub['slide_id'].values[mb], pred[mb]))
        order = [s for s in benign_order if s in bpred]
        out['tcga_benign_order_complete'] = bool(len(order) == len(benign_order) == int(mb.sum()))
        if len(order) >= 20:
            pb = np.array([bpred[s] for s in order])
            qs = []
            for s in range(1, 21):
                idx = np.random.default_rng(s).choice(len(order), 20, replace=False)
                qs.append(qwk6(np.concatenate([y[mc], np.zeros(20, dtype=int)]), np.concatenate([pred[mc], pb[idx]])))
            out['tcga_matched20_qwk'] = float(np.mean(qs))
            out['tcga_matched20_sd0_over_draws'] = float(np.std(qs))
    return out


def external_summary(df, benign_order):
    """Per arm (feature pipeline, ARM_OF_SOURCE) and model (each fold model + the five-fold softmax-average ensemble) x
    rule, then the competitor-style aggregate: mean and SD (ddof 1) over the five fold models, next to the ensemble
    value. The in-distribution test fold (cohort karolinska_test) differs per fold model: fold-model rows only."""
    df = _with_source(df)
    df['arm'] = [ARM_OF_SOURCE.get(s, s) for s in df['feature_source']]
    rows = []
    for (enc, seed, exp, arm), g in df.groupby(['encoder', 'seed', 'exp', 'arm']):
        head = {'encoder': enc, 'seed': int(seed), 'exp': exp, 'arm': arm}
        for fold, gf in g.groupby('fold'):
            for rule in RULES:
                rows.append({**head, 'model': f'fold{int(fold)}', 'rule': rule, **cohort_metrics(gf, benign_order, rule)})
        ext = g[g['cohort'] != 'karolinska_test']
        if len(ext):
            nf = ext.groupby(['cohort', 'slide_id'])['fold'].nunique()
            assert (nf == nf.max()).all(), f'{enc}/{seed}/{exp}/{arm}: not every slide has every fold model'
            assert not ext.duplicated(['fold', 'cohort', 'slide_id']).any(), f'{arm}: a slide occurs twice in one arm'
            ens = ext.groupby(['cohort', 'slide_id', 'label'], as_index=False)[P_COLS].mean()
            for rule in RULES:
                rows.append({**head, 'model': f'ensemble{int(nf.max())}', 'rule': rule,
                             **cohort_metrics(ens, benign_order, rule)})
    per_model = pd.DataFrame(rows)
    metric_cols = [c for c in per_model.columns if c.endswith('_qwk') or c.endswith('_isup0')]
    long = per_model.melt(id_vars=['encoder', 'seed', 'exp', 'arm', 'model', 'rule'], value_vars=metric_cols,
                          var_name='metric', value_name='value').dropna(subset=['value'])
    long['value'] = long['value'].astype(float)
    key = ['encoder', 'seed', 'exp', 'arm', 'rule', 'metric']
    fm = long[long['model'].str.startswith('fold')].groupby(key)['value']
    tab = pd.DataFrame({'fold_models_mean': fm.mean(), 'fold_models_sd_ddof1': fm.std(ddof=1),
                        'n_fold_models': fm.size()})
    ens = long[long['model'].str.startswith('ensemble')].set_index(key)['value']
    tab['ensemble'] = ens.reindex(tab.index)
    return per_model, tab.reset_index()


def pipeline_delta(per_model, metric='tcga_cancer_qwk', base='reproduced_clam', alt='trident_archive'):
    """UNI2-h feature-pipeline sensitivity on the same DX slides: alt arm minus base arm, per fold model / ensemble and
    rule (None if one of the arms is missing)."""
    if per_model.empty or metric not in per_model.columns or not {base, alt} <= set(per_model['arm']):
        return None
    idx = ['encoder', 'seed', 'exp', 'model', 'rule']
    a = per_model[per_model['arm'] == base].set_index(idx)[metric]
    b = per_model[per_model['arm'] == alt].set_index(idx)[metric]
    d = pd.concat({base: a, alt: b}, axis=1).dropna()
    d[f'delta_{alt}_minus_{base}'] = d[alt] - d[base]
    return d.reset_index()


def panda_summary(entries):
    """entries: (encoder, seed, exp, results_dir). Fold-indexed nested outer QWKs, mean / SD (ddof 1), pooled
    out-of-fold QWK, legacy max-over-epochs statistic and the E17 optimism (legacy - nested)."""
    rows = []
    for enc, seed, exp, rdir in entries:
        recs = [read_json(pred_path(rdir, exp, k)) for k in range(CONFIG['n_folds'])]
        if any(r is None for r in recs):
            rows.append({'encoder': enc, 'seed': seed, 'exp': exp, 'complete': False})
            continue
        q = [float(r['outer_qwk_at_selected']) for r in recs]
        leg = [float(r['outer_qwk_max_over_epochs']) for r in recs]
        y = np.concatenate([r['labels'] for r in recs])
        p = np.concatenate([r['predictions'] for r in recs])
        rows.append({'encoder': enc, 'seed': seed, 'exp': exp, 'complete': True,
                     **{f'qwk_fold{k}': q[k] for k in range(len(q))},
                     'qwk_mean': float(np.mean(q)), 'qwk_sd_ddof1': float(np.std(q, ddof=1)),
                     'qwk_pooled_oof': qwk6(y, p), 'legacy_max_mean': float(np.mean(leg)),
                     'e17_optimism': float(np.mean(leg) - np.mean(q)),
                     'selected_epoch_mean': float(np.mean([r['selected_epoch'] for r in recs])),
                     'n_epochs_mean': float(np.mean([r['n_epochs_run'] for r in recs])),
                     'params': recs[0].get('params'), 'n_slides': int(len(y))})
    return pd.DataFrame(rows)


def show_external(tab, metrics=('tcga_cancer_qwk', 'tcga_matched20_qwk', 'tcga_full_qwk', 'tcga_benign_isup0')):
    t = tab[tab['metric'].isin(metrics)].copy()
    t['fold models (mean +/- SD)'] = [f'{m:.4f} +/- {s:.4f}' for m, s in zip(t['fold_models_mean'], t['fold_models_sd_ddof1'])]
    t['ensemble'] = t['ensemble'].map(lambda v: f'{v:.4f}' if pd.notna(v) else '')
    print(t[['encoder', 'arm', 'seed', 'exp', 'rule', 'metric', 'fold models (mean +/- SD)', 'ensemble']].to_string(index=False))
'''


# ======================================================================================================================
# Notebook-building helpers shared by make_nb03b_clam_baselines.py and make_nb03_karolinska_protocol.py
# ======================================================================================================================
def project_root():
    return Path(__file__).resolve().parents[4]


def load_v20_cells(root=None):
    """Verbatim v20 UNI cells used by the R1_03 / R1_03b notebooks (+ the EarlyStopping class sliced from cell 31)."""
    root = Path(root) if root else project_root()
    nb = json.loads((root / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb").read_text(encoding="utf-8"))
    src = {i: "".join(nb["cells"][i]["source"]) for i in (19, 21, 23, 25, 27, 29, 31)}
    assert "class PANDADataset" in src[19] and "def collate_fn" in src[19]
    assert "class GatedAttention" in src[21] and "class DualBranchModel" in src[23] and "def create_model" in src[25]
    assert "class FocalLoss" in src[27] and "def create_loss" in src[27] and "def compute_detailed_metrics" in src[29]
    c31 = src[31]
    a, b = c31.index("class EarlyStopping:"), c31.index("\n\ndef train_one_fold(")
    src["early_stopping"] = c31[a:b].rstrip() + "\n"
    for k, v in src.items():
        assert not TOKEN_RE.search(v), f"token in v20 cell {k}"
    return src


def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def write_notebook(cells, out_path, gpu_type="L4"):
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": gpu_type, "provenance": [], "machine_shape": "hm"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    for c in nb["cells"]:
        c["source"] = c["source"].splitlines(keepends=True)
    text = json.dumps(nb, indent=1, ensure_ascii=False)
    assert not TOKEN_RE.search(text), "Hugging Face token pattern found in the notebook: refusing to save"
    Path(out_path).write_text(text, encoding="utf-8")
    return out_path


exec(CLAM_MODELS_CELL, globals())   # module-level CLAM_SB / CLAM_MB / helpers for tests and generators
