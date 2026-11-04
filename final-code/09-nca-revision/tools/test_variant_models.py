"""test_variant_models.py -- CPU checks of tools/variant_models.py for the R1_04 ablations (NCA revision R1).

Run:
  python -I "CLAM-master/final-code/09-nca-revision/tools/test_variant_models.py"            # all checks (needs G: Drive)
  python -I "CLAM-master/final-code/09-nca-revision/tools/test_variant_models.py" --no-ckpt  # skip the Drive checkpoint checks
Writes tools/variant_param_counts.json; exit code 0 only if every check passed.

Synthetic bags: N = 300 patches, batch = one slide, d = 1024 (UNI v1) and d = 1536 (UNI2-h), PANDA-like 256-px grid coords.
  1  published configurations built through the module reproduce the v20 parameter counts exactly (both HP sets);
  2  the variant builder with an empty spec reproduces the v20 factory bit for bit (same initial state under the same
     seed, same logits, same hp) for RetNet and SpatialMultRetNet;
  2b under the same seed the K / gamma / noResidual / noNorm / RetNetOnly runs start from exactly the baseline's initial
     weights (fusion runs: all but the new layer), i.e. the fold-paired comparison with R1_02n is also init-paired;
  3  dual_branch_embeddings() is the v20 forward split at the fusion (classifier(M_clam + M_ret) == v20 logits) and
     each branch equals an independent re-computation;
  4  every block flag removes exactly its module (unexpected keys, parameter delta) and only its step (functional
     reference forward), and changes the output; RetNet_noResidual keeps the state layout;
  5  RetNetOnly: classifier input == mean of the block output over the top-K; gated attention gets no gradient and is
     unchanged by an optimizer step (RetNetOnly_attnPool, run 14, restores the gradient);
  6  fusion variants: head shapes; concat / gated classifier inputs re-computed by hand; fusion='add' == v20;
  7  top-K variants: the block sees min(K, N) patches; gamma banks reach the heads in order; RetNet ignores the bank;
  8  forward + backward + AdamW step (v20 focal loss) for the 14 scheduled variants, both encoders;
     parameter counts (total / receiving gradient / delta vs base) -> variant_param_counts.json;
  9  init-cache hook used by the parallel runner;
 10  published checkpoints (best_model_state_dict) RetNet_bestHP and SpatialMultRetNet_bestHP fold 0 load with
     strict=True into the module's models and give the same logits as the notebook-cell classes (independent exec of
     cells 21/23/25) on the same synthetic bag (max abs diff < 1e-5); real-slide spot check vs the published fold-0
     predictions (fp16 feature round trip as in the v20 GPU cache);
 11  peak process memory < 1 GB.
"""
import argparse
import contextlib
import gc
import io
import json
import math
import platform
import sys
from datetime import datetime
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import variant_models as vm  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

DEFAULT_DRIVE = "G:/My Drive"
N_PATCHES = 300
T_ATTN = 0.7          # best-HP attention temperature (v20 cell 6)
RESULTS = []          # (name, passed, detail)


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""), flush=True)
    return bool(cond)


def bag(d, n=N_PATCHES, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    coords = torch.randint(0, 60, (n, 2), generator=g).float() * 256.0
    return x, coords


def fwd(model, x, coords, t=T_ATTN):
    return model(x, coords, t) if model.needs_coords else model(x, temperature=t)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def maxdiff(a, b):
    return float((a.detach().float() - b.detach().float()).abs().max())


def peak_mem_bytes():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return int(getattr(mi, "peak_wset", 0) or mi.rss)
    except Exception:
        return -1


# ---------------------------------------------------------------- 1
def t1_published_counts(ns, d):
    ok = True
    for agg in vm.BASELINE_AGGREGATORS:
        for hpn, suffix in (("best", "bestHP"), ("default", "defaultHP")):
            m, hp = ns["create_model"](f"{agg}_{suffix}", hpn)
            n = nparams(m)
            ok &= n == vm.PUBLISHED_PARAMS[d][agg] and "variant" not in hp
            del m
    check(f"[{d}] six published configurations (both HP sets) reproduce the v20 parameter counts", ok,
          ", ".join(f"{a} {vm.PUBLISHED_PARAMS[d][a]:,}" for a in vm.BASELINE_AGGREGATORS))


# ---------------------------------------------------------------- 2
def t2_identity_builder(ns, d):
    x, c = bag(d)
    for base, v20name in (("RetNet", "RetNet_bestHP"), ("SpatialMultRetNet", "SpatialMultRetNet_bestHP")):
        torch.manual_seed(1234)
        m_ref, hp_ref = ns["_V20_CREATE_MODEL"](v20name, "best")
        torch.manual_seed(1234)
        m_var, hp_var = ns["build_variant"](ns["variant_spec"](None, base=base), "best")
        sr, sv = m_ref.state_dict(), m_var.state_dict()
        same_state = list(sr) == list(sv) and all(torch.equal(sr[k], sv[k]) for k in sr)
        m_ref.eval(), m_var.eval()
        with torch.no_grad():
            same_logits = torch.equal(fwd(m_ref, x, c), fwd(m_var, x, c))
        same_hp = {k: v for k, v in hp_var.items() if k != "variant"} == hp_ref
        same_type = type(m_var) is ns["DualBranchModel"] and type(m_var.retention_module) is ns["RetentionBlock"]
        check(f"[{d}] empty-spec builder == v20 factory for {base} (state under same seed, logits, hp, classes)",
              same_state and same_logits and same_hp and same_type)
        del m_ref, m_var


def t2b_paired_init(ns, d, record):
    """Under the same seed, which parameters a variant shares bit-for-bit with the seeded v20 baseline initialisation
    (the per-fold seed 1000*SEED + fold is the same in R1_02n and R1_04)."""
    out = {}
    for name in list(ns["ABLATION_RUNS"]):
        base = "SpatialMultRetNet_bestHP" if name.startswith("SMRN") else "RetNet_bestHP"
        torch.manual_seed(1000 * 42 + 0)
        mb, _ = ns["_V20_CREATE_MODEL"](base, "best")
        torch.manual_seed(1000 * 42 + 0)
        mv, _ = ns["create_model"](name, "best")
        sb, sv = mb.state_dict(), mv.state_dict()
        shared = [k for k in sv if k in sb and sv[k].shape == sb[k].shape]
        same = [k for k in shared if torch.equal(sv[k], sb[k])]
        n_same = sum(sv[k].numel() for k in same)
        out[name] = {"identical_init_params": n_same, "total_params": sum(t.numel() for t in sv.values()),
                     "all_identical": n_same == sum(t.numel() for t in sv.values())}
        del mb, mv
    record["paired_init_vs_seeded_baseline"] = out
    expect_all = ["RetNetOnly", "RetNetOnly_attnPool", "RetNet_noResidual", "RetNet_noNorm", "RetNet_K32", "RetNet_K64",
                  "RetNet_K256", "RetNet_K512", "SMRN_gammaA", "SMRN_gammaB"]   # GroupNorm's affine init consumes no RNG
    ok = all(out[n]["all_identical"] for n in expect_all)
    gated = out["RetNet_fusionGated"]["identical_init_params"] == out["RetNet_fusionGated"]["total_params"] - (1024 * 512 + 512)
    concat = out["RetNet_fusionConcat"]["identical_init_params"] == out["RetNet_fusionConcat"]["total_params"] - (1024 * 6 + 6)
    check(f"[{d}] same seed -> identical initial weights to the baseline for K / gamma / noResidual / noNorm / RetNetOnly "
          f"runs; fusion runs share all but the new layer", ok and gated and concat,
          ", ".join(f"{n}: {v['identical_init_params']:,}/{v['total_params']:,}" for n, v in out.items()
                    if n in ("RetNet_noGate", "RetNet_noFFN")) + " identical (a missing module shifts the RNG stream)")


# ---------------------------------------------------------------- 3
def t3_branch_split(ns, d):
    x, c = bag(d)
    ok_split, ok_indep = True, True
    for agg in ("DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"):
        m, _ = ns["create_model"](f"{agg}_bestHP", "best")
        m.eval()
        with torch.no_grad():
            logits = fwd(m, x, c)
            mc, mr = ns["dual_branch_embeddings"](m, x, c, T_ATTN)
            ok_split &= torch.equal(m.classifier(mc + mr), logits)
            h = m.feature_transform(x)
            a = m.attention(h, T_ATTN)
            idx = torch.topk(a, min(128, x.shape[0])).indices
            mc_ref = (torch.softmax(a, 0)[idx].unsqueeze(-1) * h[idx]).sum(0)
            if m.retention_module is None:
                mr_ref = h[idx].mean(0)
            elif m.needs_coords:
                mr_ref = m.retention_module(h[idx], c[idx]).mean(0)
            else:
                mr_ref = m.retention_module(h[idx]).mean(0)
            ok_indep &= maxdiff(mc, mc_ref) < 1e-6 and maxdiff(mr, mr_ref) < 1e-6
        del m
    check(f"[{d}] dual_branch_embeddings: classifier(M_clam + M_ret) bit-identical to the v20 forward (5 dual-branch configs)", ok_split)
    check(f"[{d}] dual_branch_embeddings: M_clam and M_ret each equal an independent re-computation", ok_indep)


# ---------------------------------------------------------------- 4
def ref_block(blk, t, skip):
    """Step-by-step v20 RetentionBlock (no spatial) with one step skipped, built from the baseline block's modules."""
    out = blk.dropout(blk.output_proj(torch.cat([hd(t) for hd in blk.heads], dim=-1)))
    if skip != "norm":
        out = blk.norm(out)
    if skip != "residual":
        out = out + t
    if skip != "gate":
        out = blk.gate(out)
    if skip != "ffn":
        out = blk.ffn(out)
    return out


def t4_block_flags(ns, d):
    torch.manual_seed(7)
    base, _ = ns["create_model"]("RetNet_bestHP", "best")
    base.eval()
    sd = base.state_dict()
    x, c = bag(d)
    t = torch.randn(128, 512, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        ok_ref = torch.equal(ref_block(base.retention_module, t, None), base.retention_module(t))
        base_logits = fwd(base, x, c)
    check(f"[{d}] reference block forward == v20 RetentionBlock forward (all components on)", ok_ref)
    sizes = {"gate": 512 * 512 + 512, "norm": 2 * 512, "ffn": 512 + 512 + 512 * 2048 + 2048 + 2048 * 512 + 512, "residual": 0}
    for flag, name in (("gate", "RetNet_noGate"), ("residual", "RetNet_noResidual"), ("norm", "RetNet_noNorm"),
                       ("ffn", "RetNet_noFFN")):
        m, hp = ns["create_model"](name, "best")
        m.eval()
        blk = m.retention_module
        flags_ok = (blk.use_gate, blk.use_residual, blk.use_norm, blk.use_ffn) == tuple(
            f != flag for f in ("gate", "residual", "norm", "ffn"))
        attr_absent = flag == "residual" or not hasattr(blk, flag)
        res = m.load_state_dict(sd, strict=False)
        expected_unexp = sorted(k for k in sd if flag != "residual" and k.startswith(f"retention_module.{flag}."))
        keys_ok = list(res.missing_keys) == [] and sorted(res.unexpected_keys) == expected_unexp
        delta_ok = nparams(base) - nparams(m) == sizes[flag]
        with torch.no_grad():
            func_ok = torch.equal(blk(t), ref_block(base.retention_module, t, flag))
            changes = maxdiff(blk(t), base.retention_module(t)) > 1e-4 and maxdiff(fwd(m, x, c), base_logits) > 1e-6
        check(f"[{d}] {name}: flag removes exactly '{flag}' (module, keys, -{sizes[flag]:,} params, step) and changes the output",
              flags_ok and attr_absent and keys_ok and delta_ok and func_ok and changes,
              f"unexpected keys {len(res.unexpected_keys)}, param delta {nparams(base) - nparams(m):,}")
        del m
    del base


# ---------------------------------------------------------------- 5
def t5_retnet_only(ns, d):
    x, c = bag(d)
    torch.manual_seed(11)
    m, hp = ns["create_model"]("RetNetOnly", "best")
    cap = {}
    hook = m.classifier.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("z", inp[0].detach().clone()))
    m.eval()
    with torch.no_grad():
        logits = fwd(m, x, c)
        h = m.feature_transform(x)
        a = m.attention(h, T_ATTN)
        idx = torch.topk(a, min(m.K, x.shape[0])).indices
        out = m.retention_module(h[idx])
        z_ref = out.mean(0)
        mc = (torch.softmax(a, 0)[idx].unsqueeze(-1) * h[idx]).sum(0)
    hook.remove()
    check(f"[{d}] RetNetOnly: classifier input == mean-pooled block output over the top-K (M_ret only, no M_clam)",
          torch.equal(cap["z"], z_ref) and maxdiff(cap["z"], z_ref + mc) > 1e-4 and torch.equal(m.classifier(z_ref), logits))
    ns_keys_ok = type(m) is ns["RetNetOnlyModel"] and m.pooling == "mean" and not m.needs_coords and m.K == 128
    m.train()
    crit = ns["create_loss"](hp, torch.ones(6))
    loss = crit(fwd(m, x, c).unsqueeze(0), torch.tensor([4]))
    loss.backward()
    att_none = all(p.grad is None for n, p in m.named_parameters() if n.startswith("attention."))
    rest_grad = all(p.grad is not None for n, p in m.named_parameters() if not n.startswith("attention."))
    snap = {n: p.detach().clone() for n, p in m.named_parameters()}
    opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    att_frozen = all(torch.equal(p, snap[n]) for n, p in m.named_parameters() if n.startswith("attention."))
    clf_moved = not torch.equal(m.classifier.weight, snap["classifier.weight"])
    n_att = sum(p.numel() for n, p in m.named_parameters() if n.startswith("attention."))
    check(f"[{d}] RetNetOnly: gated attention receives no gradient and is unchanged by AdamW (ranker stays at init)",
          ns_keys_ok and att_none and rest_grad and att_frozen and clf_moved, f"{n_att:,} attention parameters untrained")
    del m, opt
    m2, hp2 = ns["create_model"]("RetNetOnly_attnPool", "best")
    m2.train()
    loss = ns["create_loss"](hp2, torch.ones(6))(fwd(m2, x, c).unsqueeze(0), torch.tensor([4]))
    loss.backward()
    check(f"[{d}] RetNetOnly_attnPool (run 14): attention-weighted pooling gives the ranker a gradient",
          all(p.grad is not None for n, p in m2.named_parameters() if n.startswith("attention.")))
    del m2


# ---------------------------------------------------------------- 6
def t6_fusion(ns, d):
    x, c = bag(d)
    for name, fusion in (("RetNet_fusionConcat", "concat"), ("RetNet_fusionGated", "gated")):
        m, _ = ns["create_model"](name, "best")
        m.eval()
        cap = {}
        hook = m.classifier.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("z", inp[0].detach().clone()))
        with torch.no_grad():
            logits = fwd(m, x, c)
            h = m.feature_transform(x)
            a = m.attention(h, T_ATTN)
            idx = torch.topk(a, min(128, x.shape[0])).indices
            mc = (torch.softmax(a, 0)[idx].unsqueeze(-1) * h[idx]).sum(0)
            mr = m.retention_module(h[idx]).mean(0)
            zc = torch.cat([mc, mr], dim=-1)
            if fusion == "concat":
                z_ref = zc
                shapes = tuple(m.classifier.weight.shape) == (6, 1024) and not hasattr(m, "fusion_gate")
            else:
                g = torch.sigmoid(m.fusion_gate(zc))
                z_ref = g * mc + (1 - g) * mr
                shapes = tuple(m.fusion_gate.weight.shape) == (512, 1024) and tuple(m.classifier.weight.shape) == (6, 512)
        hook.remove()
        check(f"[{d}] {name}: classifier input re-computed by hand ({fusion}); head shapes",
              shapes and maxdiff(cap["z"], z_ref) < 1e-6 and maxdiff(m.classifier(z_ref), logits) < 1e-6,
              f"max diff {maxdiff(cap['z'], z_ref):.2e}")
        del m
    torch.manual_seed(5)
    base, hp = ns["create_model"]("RetNet_bestHP", "best")
    blk = ns["RetentionBlock"](hidden_dim=512, num_heads=8, use_spatial=False, use_norm=True, norm_type="group",
                               num_groups=8, use_residual=True, use_gate=True, use_ffn=True, ffn_expansion=4,
                               dropout=hp["dropout"])
    add = ns["FusionDualBranchModel"](d, 512, 6, hp["dropout"], 128, retention_module=blk, needs_coords=False, fusion="add")
    add.load_state_dict(base.state_dict(), strict=True)
    base.eval(), add.eval()
    with torch.no_grad():
        same = torch.equal(fwd(add, x, c), fwd(base, x, c))
    check(f"[{d}] FusionDualBranchModel(fusion='add') loads the RetNet state strictly and reproduces the v20 logits", same)
    del base, add


# ---------------------------------------------------------------- 7
def t7_topk_gamma(ns, d):
    x, c = bag(d)
    seen = {}
    for name, K in (("RetNet_bestHP", 128), ("RetNet_K32", 32), ("RetNet_K64", 64), ("RetNet_K256", 256), ("RetNet_K512", 512)):
        m, hp = ns["create_model"](name, "best")
        m.eval()
        hk = m.retention_module.register_forward_pre_hook(lambda mod, inp: seen.__setitem__(name, inp[0].shape[0]))
        with torch.no_grad():
            fwd(m, x, c)
        hk.remove()
        k_ok = m.K == K and seen[name] == min(K, x.shape[0]) and (name == "RetNet_bestHP" or hp["variant"]["K_effective"] == K)
        check(f"[{d}] {name}: model.K = {K}, block input = min(K, N={x.shape[0]}) = {seen[name]} patches", k_ok)
        del m
    banks = {"SpatialMultRetNet_bestHP": ns["GAMMA_BANK_PUBLISHED"], "SMRN_gammaA": ns["GAMMA_BANK_A"],
             "SMRN_gammaB": ns["GAMMA_BANK_B"]}
    for name, bank in banks.items():
        m, hp = ns["create_model"](name, "best")
        gammas = [float(hd.gamma) for hd in m.retention_module.heads]
        heads_ok = all(type(hd) is ns["SpatialRetentionHeadMult"] for hd in m.retention_module.heads)
        check(f"[{d}] {name}: heads use gammas {gammas} in order (multiplicative spatial heads, needs_coords)",
              gammas == list(bank) and hp["gamma_values"] == list(bank) and heads_ok and m.needs_coords)
        del m
    m, hp = ns["create_model"]("RetNet_K32", "best")
    no_gamma = all(type(hd) is ns["RetentionHead"] and not hasattr(hd, "gamma") for hd in m.retention_module.heads)
    check(f"[{d}] RetNet variants use plain RetentionHead (no decay) and record gamma_values_effective = None",
          no_gamma and hp["variant"]["gamma_values_effective"] is None)
    del m
    with torch.no_grad():
        outs = {}
        for name in ("SpatialMultRetNet_bestHP", "SMRN_gammaA", "SMRN_gammaB"):
            torch.manual_seed(21)
            m, _ = ns["create_model"](name, "best")
            m.eval()
            outs[name] = fwd(m, x, c)
            del m
    check(f"[{d}] same initial weights + different gamma bank -> different logits",
          maxdiff(outs["SMRN_gammaA"], outs["SpatialMultRetNet_bestHP"]) > 1e-6
          and maxdiff(outs["SMRN_gammaB"], outs["SpatialMultRetNet_bestHP"]) > 1e-6)
    errs = 0
    for bad in (dict(base="RetNet", gamma_values=[0.9] * 8), dict(single_branch=True, fusion="gated"), dict(K=None, foo=1)):
        try:
            ns["variant_spec"](None, **bad)
        except (AssertionError, KeyError):
            errs += 1
    try:
        ns["variant_spec"]("NoSuchRun")
    except KeyError:
        errs += 1
    check(f"[{d}] invalid specs are rejected (gamma on RetNet, fusion on single branch, unknown key, unknown name)", errs == 4)


# ---------------------------------------------------------------- 8
def t8_train_steps(ns, d, record):
    x, c = bag(d, seed=1)
    names = list(ns["ABLATION_RUNS"]) + list(ns["OPTIONAL_VARIANTS"])
    base_n = {"RetNet": vm.PUBLISHED_PARAMS[d]["RetNet"], "SpatialMultRetNet": vm.PUBLISHED_PARAMS[d]["SpatialMultRetNet"]}
    expected_delta = {"RetNet_fusionConcat": 512 * 6, "RetNet_fusionGated": 1024 * 512 + 512,
                      "RetNet_noGate": -(512 * 512 + 512), "RetNet_noNorm": -1024,
                      "RetNet_noFFN": -(1024 + 512 * 2048 + 2048 + 2048 * 512 + 512)}
    all_ok = True
    for name in names:
        torch.manual_seed(0)
        m, hp = ns["create_model"](name, "best")
        m.train()
        crit = ns["create_loss"](hp, torch.ones(6))
        opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        out = fwd(m, x, c)
        loss = crit(out.unsqueeze(0), torch.tensor([3]))
        loss.backward()
        n_total, n_grad = nparams(m), sum(p.numel() for p in m.parameters() if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        w0 = m.classifier.weight.detach().clone()
        opt.step()
        moved = not torch.equal(w0, m.classifier.weight)
        spec = hp["variant"]
        delta = n_total - base_n[spec["base"]]
        n_att = sum(p.numel() for nm, p in m.named_parameters() if nm.startswith("attention."))
        grad_ok = n_grad == (n_total - n_att if (spec["single_branch"] and spec["pooling"] == "mean") else n_total)
        ok = (tuple(out.shape) == (6,) and math.isfinite(float(loss)) and moved and grad_ok
              and delta == expected_delta.get(name, 0))
        all_ok &= ok
        record[name] = {"total": n_total, "receives_gradient": n_grad, "base": spec["base"], "delta_vs_base": delta,
                        "K_effective": spec["K_effective"], "needs_coords": bool(m.needs_coords),
                        "scheduled": name in ns["ABLATION_VARIANTS"], "note": spec["note"]}
        print(f"    {name:22s} params {n_total:>10,}  receiving grad {n_grad:>10,}  delta vs {spec['base']:17s} "
              f"{delta:>+10,}  loss {float(loss):.4f}  {'ok' if ok else 'FAIL'}", flush=True)
        del m, opt, out, loss
        gc.collect()
    check(f"[{d}] forward + backward + AdamW step for {len(names)} variants; parameter deltas as derived analytically", all_ok)


# ---------------------------------------------------------------- 9
def t9_init_cache(ns, d):
    torch.manual_seed(1000 * 42 + 3)
    ref, _ = ns["create_model"]("RetNet_K32", "best")
    key = ("RetNet_K32", "best", 3)
    ns["INIT_STATE_CACHE"][key] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    ns["_FOLD_CTX"].key = key
    torch.manual_seed(999)
    got, _ = ns["create_model"]("RetNet_K32", "best")
    applied = all(torch.equal(v, ref.state_dict()[k]) for k, v in got.state_dict().items())
    torch.manual_seed(999)
    other, _ = ns["create_model"]("RetNet_K64", "best")              # key does not match -> not applied
    not_applied = not torch.equal(other.state_dict()["classifier.weight"], ref.state_dict()["classifier.weight"])
    ns["_FOLD_CTX"].key = None
    ns["INIT_STATE_CACHE"].clear()
    check(f"[{d}] init-cache hook: fold worker gets the main-thread seeded state; other names untouched", applied and not_applied)
    del ref, got, other


# ---------------------------------------------------------------- 10
def notebook_cell_namespace():
    """Independent reference: read the v20 notebook here and exec cells 21/23/25 (not through variant_models)."""
    nb = json.loads(vm.V20_NOTEBOOK.read_text(encoding="utf-8"))
    src = lambda i: "".join(nb["cells"][i]["source"])
    _, config = vm.v20_assignment("CONFIG")
    _, hps = vm.v20_assignment("HP_SETS")
    config.update(input_dim=1024, encoder_name="UNI", file_ext=".pt")
    ref = dict(torch=torch, nn=nn, F=F, np=np, CONFIG=config, HP_SETS=hps, EXPERIMENTS=[])
    with contextlib.redirect_stdout(io.StringIO()):
        for i in (21, 23, 25):
            exec(src(i), ref)
    return ref


def load_best_state(path):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    st = ck["best_model_state_dict"]
    del ck
    gc.collect()
    return st


def t10_checkpoints(ns, drive, record, n_real):
    ckdir = f"{drive}/CLAM_TR_Results/v20_fullscale/UNI/checkpoints"
    ref = notebook_cell_namespace()
    x, c = bag(1024, seed=42)
    for v20name, base, extra in (("RetNet_bestHP", "RetNet", ["RetNet_K32", "RetNet_noResidual", "RetNetOnly"]),
                                 ("SpatialMultRetNet_bestHP", "SpatialMultRetNet", ["SMRN_gammaA", "SMRN_gammaB"])):
        path = f"{ckdir}/{v20name}_fold0_epoch.pt"
        st = load_best_state(path)
        m_ref, _ = ref["create_model"](v20name, "best")
        m_ref.load_state_dict(st, strict=True)
        m_mod, _ = ns["create_model"](v20name, "best")                                         # module, v20-factory path
        m_mod.load_state_dict(st, strict=True)
        m_spec, _ = ns["build_variant"](ns["variant_spec"](None, base=base), "best")           # module, variant-builder path
        m_spec.load_state_dict(st, strict=True)
        for m in (m_ref, m_mod, m_spec):
            m.eval()
        with torch.no_grad():
            l_ref, l_mod, l_spec = fwd(m_ref, x, c), fwd(m_mod, x, c), fwd(m_spec, x, c)
        d_mod, d_spec = maxdiff(l_mod, l_ref), maxdiff(l_spec, l_ref)
        record[v20name] = {"checkpoint": path, "strict_load": True, "max_abs_logit_diff_module_v20_path": d_mod,
                           "max_abs_logit_diff_module_builder_path": d_spec, "n_params": nparams(m_mod),
                           "logits_reference": [round(float(v), 6) for v in l_ref]}
        check(f"[1024] {v20name} fold 0 best_model_state_dict: strict load into the module (v20 path + builder path); "
              f"logits vs notebook-cell class", d_mod < 1e-5 and d_spec < 1e-5 and nparams(m_mod) == vm.PUBLISHED_PARAMS[1024][base],
              f"max abs diff {d_mod:.3g} / {d_spec:.3g}")
        for name in extra:                                     # same state layout -> strict load succeeds
            mv, _ = ns["create_model"](name, "best")
            mv.load_state_dict(st, strict=True)
            mv.eval()
            with torch.no_grad():
                dv = maxdiff(fwd(mv, x, c), l_ref)
            record[v20name][f"{name}_logit_shift_with_published_weights"] = dv
            check(f"[1024] {name} accepts the published {base} state with strict=True (same layout)", True,
                  f"logit shift vs the published model on the same bag {dv:.3g}")
            del mv
        if v20name == "RetNet_bestHP" and n_real > 0:
            try:
                pub = json.load(open(f"{drive}/CLAM_TR_Results/v20_fullscale/UNI/predictions/RetNet_bestHP_fold0_predictions.json"))
                step = max(1, len(pub["slide_ids"]) // n_real)
                picks = list(range(0, len(pub["slide_ids"]), step))[:n_real]
                agree = 0
                for i in picks:
                    try:
                        dct = torch.load(f"{drive}/UNI_features/{pub['slide_ids'][i]}.pt", map_location="cpu", weights_only=True)
                    except Exception:
                        dct = torch.load(f"{drive}/UNI_features/{pub['slide_ids'][i]}.pt", map_location="cpu", weights_only=False)
                    f = dct["features"].float()
                    f = f.squeeze(0) if f.ndim == 3 else f
                    f = f.half().float()                       # v20 GPU cache stores features in fp16
                    with torch.no_grad():
                        agree += int(int(fwd(m_mod, f, None).argmax()) == int(pub["predictions"][i]))
                    del dct, f
                record[v20name]["real_slide_argmax_agreement"] = f"{agree}/{len(picks)}"
                check("[1024] real-slide spot check: module RetNet + published weights vs published fold-0 predictions "
                      "(CPU fp32 vs GPU AMP)", agree >= math.ceil(0.75 * len(picks)), f"{agree}/{len(picks)} argmax agree")
            except Exception as e:  # informational only
                print(f"    real-slide spot check skipped: {e}")
        del m_ref, m_mod, m_spec, st
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ckpt", action="store_true", help="skip the published-checkpoint checks (no Drive access)")
    ap.add_argument("--drive", default=DEFAULT_DRIVE)
    ap.add_argument("--real-slides", type=int, default=8)
    ap.add_argument("--out", default=str(TOOLS / "variant_param_counts.json"))
    a = ap.parse_args()
    torch.set_num_threads(2)
    report = {"generated_by": "tools/test_variant_models.py", "date": datetime.now().isoformat(timespec="seconds"),
              "torch": torch.__version__, "python": platform.python_version(), "n_patches_synthetic": N_PATCHES,
              "v20_notebook": str(vm.V20_NOTEBOOK.relative_to(vm.PROJECT_ROOT)).replace("\\", "/"),
              "published_baselines": {}, "variants": {}, "gamma_banks": {}, "checkpoint_equivalence": {}}
    for d in (1024, 1536):
        enc = vm.ENCODER_OF_DIM[d]
        print(f"\n===== {enc} ({d}-d input) =====", flush=True)
        ns = vm.build_namespace(input_dim=d, extra_cells=(27,))
        report["published_baselines"][enc] = {f"{a_}_bestHP": vm.PUBLISHED_PARAMS[d][a_] for a_ in vm.BASELINE_AGGREGATORS}
        t1_published_counts(ns, d)
        t2_identity_builder(ns, d)
        report.setdefault("paired_init", {})[enc] = {}
        t2b_paired_init(ns, d, report["paired_init"][enc])
        t3_branch_split(ns, d)
        t4_block_flags(ns, d)
        t5_retnet_only(ns, d)
        t6_fusion(ns, d)
        t7_topk_gamma(ns, d)
        rec = {}
        t8_train_steps(ns, d, rec)
        report["variants"][enc] = rec
        t9_init_cache(ns, d)
        if d == 1024:
            report["gamma_banks"] = {"published": ns["GAMMA_BANK_PUBLISHED"], "A_v20_defaultHP": ns["GAMMA_BANK_A"],
                                     "B_loguniform_1mg_0.50_to_0.995": ns["GAMMA_BANK_B"]}
            if not a.no_ckpt:
                print("\n===== published checkpoints (CPU) =====", flush=True)
                t10_checkpoints(ns, a.drive, report["checkpoint_equivalence"], a.real_slides)
        del ns
        gc.collect()
    peak = peak_mem_bytes()
    check("peak process memory < 1 GB", 0 < peak < 1024 ** 3, f"{peak / 1e6:.0f} MB")
    report["peak_memory_mb"] = round(peak / 1e6, 1)
    report["checks"] = [{"check": n, "passed": p, "detail": dt} for n, p, dt in RESULTS]
    report["all_passed"] = all(p for _, p, _ in RESULTS)
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    n_fail = sum(1 for _, p, _ in RESULTS if not p)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed; wrote {a.out}")
    print("ALL CHECKS PASSED" if n_fail == 0 else f"{n_fail} CHECK(S) FAILED")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
