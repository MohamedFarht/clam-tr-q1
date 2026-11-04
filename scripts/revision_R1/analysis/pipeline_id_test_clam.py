"""pipeline_id_test_clam.py -- can the official CLAM patching reproduce the provider's PANDA UNI2-h coordinates?

For a handful of PANDA slides with known provider coordinates (from the public UNI2-h features), run
CLAM-master/clam-framework/create_patches_fp.py (level 0 = 20x for PANDA, 256 px, step 256) under each preset and
compare the resulting coordinate sets with (a) the provider's coordinates and (b) our UNI v1 pipeline's coordinates.
CPU only; nothing is written outside the scratch directory and the JSON report next to this script.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[4]
CLAM = ROOT / "CLAM-master/clam-framework"
SCRATCH = Path(os.environ.get("CLAM_TEST_SCRATCH", r"<SCRATCH_DIR>/clam_pipeline_test"))
SLIDES = ["0005f7aaab2800f6170c399693a96917", "000920ad0b612851f8e01bcc880d9b3d", "0018ae58b01bdadc8e347995b69f99aa",
          "0029ef6f7e7ff0d4a4e8f0f5f6b1b5c1", "003046e27c8ead3e3db155780dc5498e"]
PANDA_IMG = Path("G:/My Drive/PANDA_Subset_9128/images")
PROV = Path("G:/My Drive/UNI2h_PT_Features")
OURS = Path("G:/My Drive/UNI_features")
PRESETS = [None, "bwh_biopsy.csv", "tcga.csv", "bwh_resection.csv"]

src = SCRATCH / "slides"
src.mkdir(parents=True, exist_ok=True)
slides = []
for s in SLIDES:
    p = PANDA_IMG / f"{s}.tiff"
    if p.exists() and (PROV / f"{s}.pt").exists() and (OURS / f"{s}.pt").exists():
        if not (src / p.name).exists():
            shutil.copy2(p, src / p.name)
        slides.append(s)
print(f"{len(slides)} test slides copied to {src}")


def coords_set(a):
    return {(int(x), int(y)) for x, y in np.asarray(a).reshape(-1, 2)}


report = {"slides": slides, "presets": {}}
for preset in PRESETS:
    tag = preset.replace(".csv", "") if preset else "default"
    save = SCRATCH / f"out_{tag}"
    if save.exists():
        shutil.rmtree(save)
    cmd = [sys.executable, "create_patches_fp.py", "--source", str(src), "--save_dir", str(save), "--patch_size", "256",
           "--step_size", "256", "--patch_level", "0", "--seg", "--patch"]
    if preset:
        cmd += ["--preset", preset]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(CLAM), capture_output=True, text=True)
    el = time.time() - t0
    if r.returncode != 0:
        print(f"[{tag}] FAILED ({el:.0f}s):", r.stderr[-800:])
        report["presets"][tag] = {"error": r.stderr[-800:]}
        continue
    res = {}
    for s in slides:
        h5 = save / "patches" / f"{s}.h5"
        if not h5.exists():
            res[s] = {"clam": None}
            continue
        with h5py.File(h5, "r") as f:
            c = f["coords"][:]
            attrs = {k: (v.tolist() if hasattr(v, "tolist") else str(v)) for k, v in f["coords"].attrs.items()}
        clam = coords_set(c)
        prov = coords_set(torch.load(PROV / f"{s}.pt", map_location="cpu", weights_only=False)["coords"].numpy())
        ours = coords_set(torch.load(OURS / f"{s}.pt", map_location="cpu", weights_only=False)["coords"].numpy())
        res[s] = {"n_clam": len(clam), "n_provider": len(prov), "n_ours": len(ours),
                  "clam_vs_provider_exact": clam == prov, "clam_vs_provider_jaccard": len(clam & prov) / len(clam | prov),
                  "clam_vs_ours_jaccard": len(clam & ours) / len(clam | ours),
                  "provider_minus_clam": len(prov - clam), "clam_minus_provider": len(clam - prov), "attrs": attrs}
        print(f"[{tag}] {s[:8]}: CLAM {len(clam)} | provider {len(prov)} | ours {len(ours)} | exact match {clam == prov} | "
              f"Jaccard(CLAM,provider) {res[s]['clam_vs_provider_jaccard']:.3f} | Jaccard(CLAM,ours) {res[s]['clam_vs_ours_jaccard']:.3f}")
    report["presets"][tag] = {"seconds": el, "results": res}
out = Path(__file__).with_name("pipeline_id_test_clam_report.json")
out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
print("saved", out)
