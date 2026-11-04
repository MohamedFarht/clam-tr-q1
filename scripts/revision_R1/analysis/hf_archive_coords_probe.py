"""hf_archive_coords_probe.py -- read the patch-coordinate convention of the first N members of
MahmoodLab/UNI2-h-features :: TCGA/TCGA-PRAD.tar.gz (gate B21 of 10_go_no_go_checklist.md) without a GPU.

Streams the gated archive through the Hugging Face resolve endpoint (token read at runtime from the local v20
notebook, never written or printed), decompresses on the fly, extracts the first N .h5 members one at a time to a
temporary file, reads `coords` (and the `features` shape) with h5py, deletes the temporary file, and stops.
For each member it records: patch count, feature dim, coordinate ranges, the minimum positive step in x and y
(= the level-0 pixel step between neighbouring patches), and whether all coordinates are multiples of that step.
It then compares with OUR UNI v1 cache for the same slide (G:/My Drive/TCGA_PRAD/UNI_features/<slide>.pt: coords
[N,2] at level 0) to see whether the provider patched at the same level-0 step (512 at 40x = 20x-equivalent, or
256 = native level 0) as we did.

Usage: python -I hf_archive_coords_probe.py [N_MEMBERS] [MAX_BYTES_GB]
Outputs: hf_archive_coords_probe.json / .progress.txt next to this script. Nothing from the archive is kept.
"""
import json
import re
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import h5py
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NB = ROOT / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb"
URL = "https://huggingface.co/datasets/MahmoodLab/UNI2-h-features/resolve/main/TCGA/TCGA-PRAD.tar.gz"
OUT = HERE / "hf_archive_coords_probe.json"
PROG = HERE / "hf_archive_coords_probe.progress.txt"
OUR_FEAT = Path("G:/My Drive/TCGA_PRAD/UNI_features")
N_MEMBERS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MAX_GB = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5

tok = re.search(r"hf_[A-Za-z0-9]{20,}", NB.read_text(encoding="utf-8")).group(0)


class Counting:
    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def read(self, size=-1):
        b = self.raw.read(size)
        self.n += len(b)
        return b


def step_stats(coords):
    coords = np.asarray(coords, dtype=np.int64).reshape(-1, 2)
    out = {}
    for ax, name in ((0, "x"), (1, "y")):
        v = np.unique(coords[:, ax])
        d = np.diff(v)
        d = d[d > 0]
        step = int(d.min()) if d.size else None
        out[name] = dict(min=int(v.min()), max=int(v.max()), n_unique=int(v.size), min_step=step,
                         all_multiples_of_min_step=bool(step and np.all(v % step == 0)),
                         gcd_of_values=int(np.gcd.reduce(v)) if v.size else None)
    return out


def our_cache_stats(slide_id):
    import torch  # local import (CPU torch is installed)
    p = OUR_FEAT / f"{slide_id}.pt"
    if not p.exists():
        return {"present": False}
    d = torch.load(p, map_location="cpu", weights_only=False)
    coords = d["coords"].numpy() if hasattr(d["coords"], "numpy") else np.asarray(d["coords"])
    feats_shape = tuple(d["features"].shape)
    extra = {k: (v if isinstance(v, (int, float, str)) else str(type(v))) for k, v in d.items()
             if k not in ("features", "coords")}
    return {"present": True, "n_patches": int(coords.shape[0]), "features_shape": list(feats_shape),
            "coords": step_stats(coords), "extra_keys": extra}


req = urllib.request.Request(URL, headers={"Authorization": f"Bearer {tok}", "User-Agent": "clam-tr-r1-coords-probe/1.0"})
resp = urllib.request.urlopen(req, timeout=120)
src = Counting(resp)
t0 = time.time()
results = []
with tarfile.open(fileobj=src, mode="r|gz") as tf:
    for m in tf:
        if not m.isfile() or not m.name.endswith(".h5"):
            continue
        f = tf.extractfile(m)
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
            while True:
                chunk = f.read(16 << 20)
                if not chunk:
                    break
                tmp.write(chunk)
            tmp_path = Path(tmp.name)
        try:
            with h5py.File(tmp_path, "r") as h:
                keys = list(h.keys())
                coords = h["coords"][()]
                feats_shape = list(h["features"].shape)
                attrs = {k: (v.tolist() if hasattr(v, "tolist") else str(v)) for k, v in h.attrs.items()}
                cattrs = {k: (v.tolist() if hasattr(v, "tolist") else str(v)) for k, v in h["coords"].attrs.items()}
                fattrs = {k: (v.tolist() if hasattr(v, "tolist") else str(v)) for k, v in h["features"].attrs.items()}
        finally:
            tmp_path.unlink(missing_ok=True)
        slide_id = Path(m.name).name[:-3]
        rec = dict(member=m.name, size_bytes=int(m.size), h5_keys=keys, features_shape=feats_shape,
                   n_patches=int(np.asarray(coords).reshape(-1, 2).shape[0]),
                   coords_dtype=str(np.asarray(coords).dtype), provider_coords=step_stats(coords),
                   file_attrs=attrs, coords_attrs=cattrs, features_attrs=fattrs,
                   ours=our_cache_stats(slide_id))
        results.append(rec)
        el = time.time() - t0
        PROG.write_text(f"members {len(results)}/{N_MEMBERS}  bytes {src.n/1e9:.2f} GB  elapsed {el/60:.1f} min\n",
                        encoding="utf-8")
        OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
        if len(results) >= N_MEMBERS or src.n > MAX_GB * 1e9:
            break
resp.close()
el = time.time() - t0
PROG.write_text(f"DONE members {len(results)} bytes {src.n/1e9:.2f} GB in {el/60:.1f} min\n", encoding="utf-8")
for r in results:
    pc = r["provider_coords"]
    o = r["ours"]
    print(f"{r['member'][:40]:40s} prov n={r['n_patches']:6d} dim={r['features_shape']} step x/y={pc['x']['min_step']}/{pc['y']['min_step']}"
          f" mult={pc['x']['all_multiples_of_min_step']}/{pc['y']['all_multiples_of_min_step']} |"
          f" ours n={o.get('n_patches')} step={o.get('coords', {}).get('x', {}).get('min_step')}/{o.get('coords', {}).get('y', {}).get('min_step')}")
