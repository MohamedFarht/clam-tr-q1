"""coords_fp32.py -- NCA R1 fix of 31 Oct 2026: keep the patch coordinates in float32 when the v20 PANDADataset packs
the features on the GPU.

v20 cell 19 (PANDADataset.move_to_gpu) packs features AND coordinates in float16. float16 cannot represent values above
65,504, so the 15 PANDA slides whose level-0 patch coordinates exceed it (0.16 % of the 9,128-slide cohort; largest
96,528 px) get +inf coordinates after `.half()`. Every spatial head computes `diff = coords[None] - coords[:, None]`,
which is inf - inf = NaN for the overflowing patches; `distances.max()` becomes NaN and the output of the whole slide is
NaN (SpatialMult, SpatialAdd, SpatialMultRetNet). In training the NaN losses make torch.amp.GradScaler halve its scale at
every such step (about 15 of the 7,300 steps of an epoch) until the scale underflows, after which no weight is updated.
Observed in R1_02n_seed42_UNI2h (31 Oct 2026): SpatialMultRetNet froze after 3-4 epochs in every fold and the gate
`np.isfinite(probs)` stopped the run. ABMIL, RetNet and DualBranch do not read coordinates and are unaffected. The
published v20 prediction files contain finite predictions for all 15 slides (an fp32 forward agrees on 15/15).

COORDS_FP32_CELL is inserted right after v20 cell 19 in every notebook that calls PANDADataset.move_to_gpu
(R1_02n x 6, R1_03, R1_03b, R1_04). It replaces only move_to_gpu: features stay float16 as in the published v20 UNI v1
runs, coordinates go to a separate float32 tensor (40 MB for the UNI2-h cohort). PANDADataset.__getitem__ is unchanged
(its `.float()` on the coordinate slice is a no-op). r1_check_coords_fp32() is called by the notebooks right after
packing: it verifies the dtype and runs every coordinate-using configuration on the packed slide with the largest
coordinate, asserting finite logits -- so a regression is caught minutes after the start, not hours later at the gate.

Self-test on the CPU with a synthetic cache that contains one overflowing slide:  python -P coords_fp32.py
"""
import json
from pathlib import Path

MD_COORDS_FP32 = """## 19b. NCA R1 fix (31 Oct 2026): float32 coordinates in the GPU feature cache
v20 cell 19 packs the coordinates in float16, which overflows to +inf above 65,504 px (15 PANDA slides) and makes the three spatial configurations return NaN for those slides; under AMP the NaN losses then freeze training. This cell replaces `PANDADataset.move_to_gpu` so that only the features are float16; the coordinates are stored exactly in float32. Source and CPU self-test: `tools/coords_fp32.py`."""

COORDS_FP32_CELL = r'''# ---- NCA R1 fix (31 Oct 2026): coordinates stay float32 when the features are packed on the GPU ----
# v20 cell 19 packs features AND coordinates in float16. float16 cannot hold values above 65,504, so the 15 PANDA slides
# with larger level-0 coordinates get +inf coordinates and the spatial heads (SpatialMult, SpatialAdd, SpatialMultRetNet)
# return NaN for the whole slide (diff = inf - inf); under AMP the NaN losses drive the GradScaler scale to zero and the
# weights freeze (seen in R1_02n_seed42_UNI2h, SpatialMultRetNet, 31 Oct 2026). Features stay float16 as in the published
# v20 UNI v1 runs; the coordinates go to a separate float32 tensor. Source + CPU self-test: tools/coords_fp32.py
R1_COORDS_FP32 = True
R1_FP16_MAX = 65504.0


def _r1_move_to_gpu(cls, device):
    """v20 PANDADataset.move_to_gpu with float32 coordinates; everything else is identical to cell 19."""
    if cls._on_gpu:
        print(f"GPU cache already active ({len(cls._gpu_offsets)} slides)")
        return True
    if not cls._cache:
        print("No CPU cache to transfer!")
        return False
    sids = sorted(cls._cache.keys())
    total_patches = sum(cls._cache[sid][0].shape[0] for sid in sids)
    feat_dim = next(iter(cls._cache.values()))[0].shape[1]
    needed_gb = (total_patches * feat_dim * 2 + total_patches * 2 * 4) / 1e9
    if torch.cuda.is_available():
        free_mem = torch.cuda.mem_get_info(device)[0] / 1e9
        total_mem = torch.cuda.mem_get_info(device)[1] / 1e9
        print(f"GPU transfer: need {needed_gb:.1f}GB, available {free_mem:.1f}/{total_mem:.1f}GB")
        if needed_gb > free_mem * 0.85:
            print("  NOT ENOUGH GPU MEMORY -- staying on CPU")
            print("  Training will use CPU->GPU transfers per slide (still fast from RAM)")
            return False
    print(f"Packing {len(sids)} slides ({total_patches:,} patches, {feat_dim}d) to GPU: features float16, "
          f"coordinates float32 (R1 fix of 31 Oct 2026)...")
    t0 = time.time()
    try:
        all_feat = torch.empty(total_patches, feat_dim, dtype=torch.float16, device=device)
        all_coord = torch.empty(total_patches, 2, dtype=torch.float32, device=device)
    except RuntimeError as e:
        print(f"  GPU allocation failed: {e}")
        return False
    idx = 0
    n_over = 0
    for sid in sids:
        feat, coord = cls._cache[sid]
        n = feat.shape[0]
        all_feat[idx:idx + n] = feat.half().to(device)
        all_coord[idx:idx + n] = coord.float().to(device)
        if coord.numel() and float(coord.abs().max()) > R1_FP16_MAX:
            n_over += 1
            assert torch.equal(all_coord[idx:idx + n].cpu(), coord.float()), f"{sid}: coordinates were not stored exactly"
        cls._gpu_offsets[sid] = (idx, idx + n)
        idx += n
    cls._gpu_features = all_feat
    cls._gpu_coords = all_coord
    cls._on_gpu = True
    gpu_gb = (all_feat.nelement() * 2 + all_coord.nelement() * 4) / 1e9
    print(f"GPU cache ready: {gpu_gb:.1f}GB in {time.time() - t0:.1f}s; {n_over} slides have coordinates above "
          f"{R1_FP16_MAX:.0f} (kept exact in float32; float16 would turn them into inf)")
    cpu_gb = sum(f.nelement() * f.element_size() + c.nelement() * c.element_size()
                 for f, c in cls._cache.values()) / 1e9
    cls._cache.clear()
    import gc; gc.collect()
    print(f"  Freed {cpu_gb:.1f}GB CPU RAM")
    if torch.cuda.is_available():
        used = torch.cuda.memory_allocated(device) / 1e9
        total = torch.cuda.mem_get_info(device)[1] / 1e9
        print(f"  GPU memory: {used:.1f}/{total:.1f}GB")
    return True


PANDADataset.move_to_gpu = classmethod(_r1_move_to_gpu)
assert PANDADataset.move_to_gpu.__func__ is _r1_move_to_gpu, "move_to_gpu was not replaced"


def r1_check_coords_fp32(device, experiments, create_model_fn, attention_temperature=0.7):
    """Call right after packing. Asserts that the packed coordinates are float32 and that every coordinate-using
    configuration in `experiments` gives finite logits on the packed slide with the largest coordinate (the kind of
    slide that overflowed float16). Returns a small record for run_info."""
    assert PANDADataset._on_gpu, 'features are not packed on the GPU'
    assert PANDADataset._gpu_coords.dtype == torch.float32, f'coordinates are {PANDADataset._gpu_coords.dtype}, not float32'
    sid_max, c_max = None, -1.0
    for sid, (a, b) in PANDADataset._gpu_offsets.items():
        if b > a:
            m = float(PANDADataset._gpu_coords[a:b].abs().max())
            if m > c_max:
                sid_max, c_max = sid, m
    a, b = PANDADataset._gpu_offsets[sid_max]
    x = PANDADataset._gpu_features[a:b].float()
    c = PANDADataset._gpu_coords[a:b]
    checked = []
    for exp_name, hp_name in (experiments or []):
        m, hp = create_model_fn(exp_name, hp_name)
        if not getattr(m, 'needs_coords', False):
            continue
        m = m.to(device).eval()
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            out = m(x, c, hp.get('attention_temperature', attention_temperature))
        assert torch.isfinite(out.float()).all(), \
            f'{exp_name}: non-finite logits on slide {sid_max} (largest coordinate {c_max:.0f})'
        checked.append(exp_name)
        del m
    print(f"[coords check] float32 coordinates on the GPU; largest coordinate {c_max:.0f} (slide {sid_max}, "
          f"{b - a} patches); finite logits for {checked if checked else 'no coordinate-using configuration'}")
    return {'coords_dtype': 'float32', 'max_coordinate': c_max, 'slide_max_coordinate': sid_max, 'checked': checked}
'''


def _self_test():
    import concurrent.futures
    import gc
    import os
    import threading
    import time

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    try:
        import h5py
    except ImportError:          # cell 19 only needs h5py when it reads .h5 files
        h5py = None

    root = Path(__file__).resolve().parents[4]
    nb = json.loads((root / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb").read_text(encoding="utf-8"))
    src = lambda i: "".join(nb["cells"][i]["source"])
    ns: dict = dict(np=np, torch=torch, nn=nn, F=F, os=os, time=time, gc=gc, threading=threading, concurrent=concurrent,
                    h5py=h5py, Dataset=Dataset, DataLoader=DataLoader)
    ns["CONFIG"] = {"input_dim": 32, "encoder_name": "SYN", "file_ext": ".pt", "hidden_dim": 32, "n_classes": 6,
                    "num_heads": 8, "K": 16, "ffn_expansion": 2, "num_groups": 8, "epochs": 2, "patience": 10,
                    "early_stop_threshold": 0.001, "max_grad_norm": 1.0, "n_folds": 5, "seed": 42, "use_class_weights": True}
    ns["HP_SETS"] = {"best": {"attention_temperature": 0.7, "dropout": 0.15, "optimizer": "adamw", "lr": 2e-4,
                              "weight_decay": 1e-5, "loss": "focal", "label_smoothing": 0.1, "focal_gamma": 1.0,
                              "gamma_values": [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]}}
    ns["EXPERIMENTS"] = [(f"{a}_bestHP", "best") for a in
                         ("ABMIL", "RetNet", "SpatialMultRetNet", "DualBranch", "SpatialMult", "SpatialAdd")]
    exec(src(19), ns)                                   # v20 dataset (float16 packing of features AND coordinates)
    exec(COORDS_FP32_CELL, ns)                          # the fix
    exec(src(21), ns)
    exec(src(23), ns)
    exec(src(25), ns)                                   # models + factory (prints its own factory test)
    PANDADataset = ns["PANDADataset"]
    torch.manual_seed(0)
    over = torch.tensor([[70000.0 + 256 * i, 1024.0 + 512 * (i % 7)] for i in range(40)])     # x above 65,504
    small = torch.tensor([[256.0 * i, 512.0 * (i % 5)] for i in range(30)])
    PANDADataset._cache = {"s_over": (torch.randn(40, 32), over), "s_small": (torch.randn(30, 32), small)}
    PANDADataset._gpu_offsets, PANDADataset._on_gpu = {}, False
    device = torch.device("cpu")
    assert PANDADataset.move_to_gpu(device) is True
    assert PANDADataset._gpu_coords.dtype == torch.float32 and PANDADataset._gpu_features.dtype == torch.float16
    ds = PANDADataset(["s_over", "s_small"], [3, 1], None)
    x, c, y, sid = ds[0]
    assert sid == "s_over" and torch.equal(c, over) and x.dtype == torch.float32 and x.shape == (40, 32)
    assert torch.isfinite(c).all() and float(c.max()) == float(over.max())
    rec = ns["r1_check_coords_fp32"](device, ns["EXPERIMENTS"], ns["create_model"])
    assert rec["slide_max_coordinate"] == "s_over" and set(rec["checked"]) == {"SpatialMultRetNet_bestHP",
                                                                                 "SpatialMult_bestHP", "SpatialAdd_bestHP"}
    # negative control: the float16 rounding of cell 19 turns the same coordinates into inf and the heads into NaN
    assert torch.isinf(over.half()).any()
    m, hp = ns["create_model"]("SpatialMult_bestHP", "best")
    m.eval()
    with torch.no_grad():
        bad = m(x, over.half().float(), hp["attention_temperature"])
        good = m(x, over, hp["attention_temperature"])
    assert not torch.isfinite(bad).all() and torch.isfinite(good).all()
    print("coords_fp32 self-test PASSED: float32 packing exact, finite logits for the three spatial configurations, "
          "float16 rounding of the same slide reproduces the NaN")


if __name__ == "__main__":
    _self_test()
