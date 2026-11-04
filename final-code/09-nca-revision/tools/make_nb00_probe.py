"""Build R1_00_timing_probe.ipynb -- the resource probe that must run BEFORE any seed/ablation session.

It is a copy of the original v20 UNI notebook (so every code path is the one the real runs use) with:
  - ACTIVE_ENCODERS = ['UNI', 'UNI2-h'] (both encoders in one session; caches are cleared between them);
  - results under CLAM_TR_Results/revision_R1/probe/ (nothing published is touched);
  - EXPERIMENTS = ABMIL_bestHP + RetNet_bestHP only, fold 0 only, exactly 2 epochs (patience 2);
  - the tuned LR file copied so no LR sweep runs;
  - the Hugging Face token removed;
  - the v20 spatial-diagnostics cell removed (2026-10-30; it trained ABMIL + SpatialMult on fold 0 for 15 epochs
    during "Run all", before the probe's own measurements);
  - a final cell that writes probe_report.json with: GPU name / total memory, peak GPU memory per config,
    CPU RAM after feature preload, whether the fp16 feature tensor fitted on the GPU, preload seconds,
    per-epoch seconds per config and encoder, /content disk usage, library versions.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
BASE = ROOT / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb"
OUT = ROOT / "CLAM-master/final-code/09-nca-revision/R1_00_timing_probe.ipynb"

nb = json.loads(BASE.read_text(encoding="utf-8"))
cells = nb["cells"]


def rep1(text, old, new, where):
    assert text.count(old) == 1, f"{where}: expected 1 match for {old[:70]!r}, found {text.count(old)}"
    return text.replace(old, new)


c4 = "".join(cells[4]["source"])
c4 = re.sub(r'HF_TOKEN = "hf_[A-Za-z0-9]+"[^\n]*', 'HF_TOKEN = None  # probe: features are pre-extracted, no download needed', c4)
c4 = rep1(c4, 'hf_login(token=HF_TOKEN)\nprint("HuggingFace: Logged in")', 'if HF_TOKEN:\n    hf_login(token=HF_TOKEN)', "cell 4")
c4 += "\n\n# probe instrumentation\nimport psutil, subprocess, shutil as _sh\nPROBE = {'events': []}\n" \
      "def probe_mark(label):\n    vm = psutil.virtual_memory()\n    PROBE['events'].append({'label': label, 't': time.time(), 'ram_used_gb': round(vm.used/1e9, 2), 'ram_total_gb': round(vm.total/1e9, 2),\n" \
      "        'gpu_alloc_gb': round(torch.cuda.memory_allocated()/1e9, 2) if torch.cuda.is_available() else None,\n" \
      "        'gpu_peak_gb': round(torch.cuda.max_memory_allocated()/1e9, 2) if torch.cuda.is_available() else None,\n" \
      "        'disk_used_gb': round(_sh.disk_usage('/content').used/1e9, 1)})\n    print('[probe]', PROBE['events'][-1])\nprobe_mark('start')\n"
cells[4]["source"] = c4

c6 = "".join(cells[6]["source"])
c6 = re.sub(r"ACTIVE_ENCODERS = \[[^\]]*\][^\n]*", "ACTIVE_ENCODERS = ['UNI', 'UNI2-h']  # probe: both encoders, one after the other", c6, count=1)
c6 = rep1(c6, "BASE_RESULTS_DIR = '/content/drive/MyDrive/CLAM_TR_Results/v20_fullscale'",
          "BASE_RESULTS_DIR = '/content/drive/MyDrive/CLAM_TR_Results/revision_R1/probe'", "cell 6")
c6 = rep1(c6, "CHECKPOINT_DIR = f'/content/local_checkpoints/{encoder_name}'", "CHECKPOINT_DIR = f'/content/local_checkpoints/probe/{encoder_name}'", "cell 6")
c6 = rep1(c6, "    'epochs': 50,\n    'patience': 10,", "    'epochs': 2,          # probe: exactly two epochs\n    'patience': 2,", "cell 6")
c6 = re.sub(r"EXPERIMENTS = \[\n.*?\n\]", "EXPERIMENTS = [\n    ('ABMIL_bestHP',  'best'),\n    ('RetNet_bestHP', 'best'),\n]", c6, count=1, flags=re.S)
c6 = rep1(c6, "# Initialize with first active encoder\nset_encoder(ACTIVE_ENCODERS[0])",
          "for _enc in ACTIVE_ENCODERS:\n    _src = f'/content/drive/MyDrive/CLAM_TR_Results/v20_fullscale/{_enc}/best_lr.json'\n"
          "    _dst_dir = os.path.join(BASE_RESULTS_DIR, _enc); os.makedirs(_dst_dir, exist_ok=True)\n"
          "    if not os.path.exists(os.path.join(_dst_dir, 'best_lr.json')):\n        shutil.copy2(_src, os.path.join(_dst_dir, 'best_lr.json'))\n\n"
          "# Initialize with first active encoder\nset_encoder(ACTIVE_ENCODERS[0])", "cell 6")
cells[6]["source"] = c6

# fold 0 only + timing per experiment
c35 = "".join(cells[35]["source"])
c35 = rep1(c35, "remaining_folds = [f for f in range(CONFIG['n_folds']) if f not in completed_folds]",
           "remaining_folds = [f for f in [0] if f not in completed_folds]   # probe: fold 0 only", "cell 35")
c35 = rep1(c35, "    for exp_name, hp_name in to_run:\n        try:\n            run_experiment(exp_name, hp_name, df, class_weights_tensor, device)",
           "    for exp_name, hp_name in to_run:\n        try:\n            probe_mark(f'before {CONFIG[\"encoder_name\"]} {exp_name}')\n"
           "            if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()\n            _t0 = time.time()\n"
           "            run_experiment(exp_name, hp_name, df, class_weights_tensor, device)\n"
           "            PROBE[f'{CONFIG[\"encoder_name\"]}/{exp_name}'] = {'wall_sec_2_epochs_fold0': round(time.time() - _t0, 1), 'sec_per_epoch': round((time.time() - _t0) / CONFIG['epochs'], 1),\n"
           "                'gpu_peak_gb': round(torch.cuda.max_memory_allocated()/1e9, 2) if torch.cuda.is_available() else None}\n"
           "            probe_mark(f'after {CONFIG[\"encoder_name\"]} {exp_name}')", "cell 35")
cells[35]["source"] = c35

# preload + GPU-pack instrumentation
c57 = "".join(cells[57]["source"])
c57 = rep1(c57, "            PANDADataset.preload_all(", "            _tp = time.time(); probe_mark(f'before preload {enc_name}')\n            PANDADataset.preload_all(", "cell 57")
c57 = rep1(c57, "            gpu_ok = PANDADataset.move_to_gpu(device)",
           "            PROBE[f'{enc_name}/preload_sec'] = round(time.time() - _tp, 1); probe_mark(f'after preload {enc_name}')\n"
           "            gpu_ok = PANDADataset.move_to_gpu(device)\n            PROBE[f'{enc_name}/features_fit_on_gpu'] = bool(gpu_ok); probe_mark(f'after gpu pack {enc_name}')", "cell 57")
c57 = rep1(c57, "            lr_quick_test(df, cw, device)\n", "            # probe: LR sweep skipped (tuned LR file copied)\n", "cell 57")
cells[57]["source"] = c57

# 2026-10-30: drop the v20 spatial-diagnostics cell (base 54 markdown + 55 code). Its top-level calls ran
# on "Run all": Phase 0, feature preload + move_to_gpu inside diagnostic 3, and ABMIL + SpatialMult trained on fold 0
# for 15 epochs each -- before the probe's own measurements, so it cost GPU time and pre-empted the probe's
# preload / GPU-pack timings. Deleted after the index-based edits above (cells 4, 6, 35, 57).
assert "Spatial Training Failure Diagnostics" in "".join(cells[54]["source"]), "cell 54 is not the diagnostics header"
assert "SPATIAL TRAINING FAILURE DIAGNOSTICS" in "".join(cells[55]["source"]), "cell 55 is not the diagnostics cell"
del cells[54:56]
assert not any("diagnostic_3_training_dynamics" in "".join(c["source"]) for c in cells)

report = r'''
# ============================================================
# PROBE REPORT (run after everything above finished)
# ============================================================
import platform
PROBE['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
PROBE['gpu_total_gb'] = round(torch.cuda.get_device_properties(0).total_memory/1e9, 1) if torch.cuda.is_available() else None
PROBE['ram_total_gb'] = round(psutil.virtual_memory().total/1e9, 1)
PROBE['disk_total_gb'] = round(_sh.disk_usage('/content').total/1e9, 1)
PROBE['versions'] = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'numpy': np.__version__}
PROBE['measured_feature_cache_gb'] = {'UNI_features_pt': 17.3, 'UNI_PANDA_Features_h5_subset9128': 31.3}   # measured 2026-10-30 on Drive
PROBE['extrapolation'] = {}
for k, v in list(PROBE.items()):
    if isinstance(v, dict) and 'sec_per_epoch' in v:
        # v20 runs stopped after 11-45 epochs (median about 20): give the range for one 5-fold config at 20 epochs
        PROBE['extrapolation'][k] = {'hours_per_5fold_config_at_20_epochs_sequential': round(v['sec_per_epoch']*20*5/3600, 2)}
os.makedirs(BASE_RESULTS_DIR, exist_ok=True)
with open(os.path.join(BASE_RESULTS_DIR, 'probe_report.json'), 'w') as f:
    json.dump(PROBE, f, indent=1)
print(json.dumps({k: v for k, v in PROBE.items() if k != 'events'}, indent=1))
print('\nSaved', os.path.join(BASE_RESULTS_DIR, 'probe_report.json'))
'''
cells.append({"cell_type": "markdown", "metadata": {}, "source": "## Probe report"})
cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": report.strip("\n")})

intro = """# NCA revision R1-00: timing / memory / storage probe (run this FIRST, before any seed or ablation session)

**Change 2026-10-30:** the v20 spatial-diagnostics cell has been removed from this probe. On "Run all" it ran Phase 0, preloaded and GPU-packed the features and trained ABMIL and SpatialMult on fold 0 for 15 epochs each before the probe's own measurements, which cost GPU time and pre-empted the preload / GPU-pack timings. Re-download this notebook if you copied an earlier version.

**Purpose:** replace the March-2026 log-based runtime estimates with measured numbers for the exact code paths the new runs will use.

**What it does:** for each encoder (UNI v1, then UNI2-h) it preloads the PANDA features, tries to pack them on the GPU (fp16), then trains ABMIL and RetNet (best-HP) for exactly 2 epochs on fold 0. It records GPU name and total memory, peak GPU memory per configuration, CPU RAM after preload, preload time, seconds per epoch, /content disk usage and library versions, and writes `CLAM_TR_Results/revision_R1/probe/probe_report.json`.

**Runtime:** roughly 45-90 min, dominated by the two feature preloads. **Recommended runtime:** L4 or A100, High-RAM (so the 1536-d UNI2-h features can be tested on the GPU). Writes only under `CLAM_TR_Results/revision_R1/probe/`.

**How to run:** Runtime -> Change runtime type -> GPU (L4 or A100) + High-RAM -> Runtime -> Run all. When it finishes, the measurements are in `probe_report.json` (the report is also printed)."""
cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": intro})

for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
    if isinstance(c["source"], str):
        c["source"] = c["source"].splitlines(keepends=True)
nb.setdefault("metadata", {}).setdefault("colab", {})["gpuType"] = "L4"
nb["metadata"]["accelerator"] = "GPU"
text = json.dumps(nb, indent=1, ensure_ascii=False)
assert not re.search(r"hf_[A-Za-z0-9]{20,}", text), "token left in notebook"
OUT.write_text(text, encoding="utf-8")
print("wrote", OUT.name, len(cells), "cells")
