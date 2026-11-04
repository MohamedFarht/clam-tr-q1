"""Small parameter sweep for the one PANDA test slide (000920ad...) where CLAM defaults find no contour at the
auto-selected segmentation level but the provider has 210 patches. Uses CLAM's --process_list CSV to vary
(seg_level, a_t, a_h) with the default thresholds (sthresh 8, mthresh 7, close 4) fixed, and reports which setting
reproduces the provider coordinates exactly. CPU only; writes only under the scratch directory + a JSON next to this file.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[4]
CLAM = ROOT / "CLAM-master/clam-framework"
S = Path(r"<SCRATCH_DIR>/clam_pipeline_test")
SLIDE = "000920ad0b612851f8e01bcc880d9b3d"
prov = {(int(x), int(y)) for x, y in torch.load(f"G:/My Drive/UNI2h_PT_Features/{SLIDE}.pt", map_location="cpu", weights_only=False)["coords"].numpy()}
print("provider patches", len(prov))
hdr = ["slide_id", "process", "status", "seg_level", "sthresh", "mthresh", "close", "use_otsu", "keep_ids", "exclude_ids",
       "a_t", "a_h", "max_n_holes", "vis_level", "line_thickness", "use_padding", "contour_fn"]
results = []
for seg_level in [-1, 0, 1, 2, 3]:
    for a_t in [1, 4, 8, 16, 25, 50, 100]:
        for a_h in [1, 4, 16]:
            tag = f"sl{seg_level}_at{a_t}_ah{a_h}"
            out = S / "sweep" / tag
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True)
            pl = out / "process_list.csv"
            with pl.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(hdr)
                w.writerow([f"{SLIDE}.tiff", 1, "tbp", seg_level, 8, 7, 4, False, "none", "none", a_t, a_h, 8, -1, 250, True, "four_pt"])
            r = subprocess.run([sys.executable, "create_patches_fp.py", "--source", str(S / "one"), "--save_dir", str(out),
                                "--patch_size", "256", "--step_size", "256", "--patch_level", "0", "--seg", "--patch",
                                "--process_list", str(pl)], cwd=str(CLAM), capture_output=True, text=True)
            h5 = out / "patches" / f"{SLIDE}.h5"
            if not h5.exists():
                results.append((tag, 0, 0.0, False))
                continue
            with h5py.File(h5, "r") as f:
                c = {(int(x), int(y)) for x, y in f["coords"][:].reshape(-1, 2)}
            jac = len(c & prov) / len(c | prov)
            results.append((tag, len(c), jac, c == prov))
            if c == prov or jac > 0.9:
                print(f"{tag}: n={len(c)} jaccard={jac:.3f} exact={c == prov}")
best = sorted(results, key=lambda r: -r[2])[:8]
print("top settings:", best)
json.dump(results, open(Path(__file__).with_name("pipeline_id_test_clam_sweep.json"), "w"), indent=0)
