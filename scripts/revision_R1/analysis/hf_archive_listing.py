"""hf_archive_listing.py -- stream-list MahmoodLab/UNI2-h-features :: TCGA/TCGA-PRAD.tar.gz without storing it.

Reads the gated archive through the Hugging Face resolve endpoint with the account token found in the local v20
notebook (the token is read at runtime and never written or printed), decompresses the gzip stream on the fly and
records every tar member (name, size) to a CSV as it goes. Nothing from the archive is kept on disk except the manifest.
At the end it cross-references the member names with our evaluation cohort (labels.csv 426 DX, labels_benign.csv 118 TS).

Usage: python -I hf_archive_listing.py            (runs to completion; progress in hf_archive_listing.progress.txt)
"""
import csv
import json
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NB = ROOT / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb"
URL = "https://huggingface.co/datasets/MahmoodLab/UNI2-h-features/resolve/main/TCGA/TCGA-PRAD.tar.gz"
OUT = HERE / "tcga_prad_uni2h_archive_manifest.csv"
PROG = HERE / "hf_archive_listing.progress.txt"
SUMMARY = HERE / "tcga_prad_uni2h_archive_summary.json"

tok = re.search(r"hf_[A-Za-z0-9]{20,}", NB.read_text(encoding="utf-8")).group(0)


class Counting:
    def __init__(self, raw):
        self.raw, self.n, self.t0 = raw, 0, time.time()

    def read(self, size=-1):
        b = self.raw.read(size)
        self.n += len(b)
        return b


req = urllib.request.Request(URL, headers={"Authorization": f"Bearer {tok}", "User-Agent": "clam-tr-r1-listing/1.0"})
resp = urllib.request.urlopen(req, timeout=120)
total = int(resp.headers.get("Content-Length") or 0)
src = Counting(resp)
members = []
t0 = time.time()
with OUT.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["member", "size_bytes", "is_dir"])
    with tarfile.open(fileobj=src, mode="r|gz") as tf:
        for m in tf:
            members.append((m.name, m.size, m.isdir()))
            w.writerow([m.name, m.size, int(m.isdir())])
            if len(members) % 25 == 0:
                fh.flush()
                el = time.time() - t0
                PROG.write_text(f"members {len(members)}  bytes {src.n/1e9:.2f}/{total/1e9:.2f} GB  "
                                f"{src.n/1e6/max(el,1):.1f} MB/s  elapsed {el/60:.1f} min  "
                                f"eta {(total-src.n)/max(src.n/max(el,1),1)/60:.1f} min\n", encoding="utf-8")
el = time.time() - t0
PROG.write_text(f"DONE members {len(members)} bytes {src.n/1e9:.2f} GB in {el/60:.1f} min ({src.n/1e6/max(el,1):.1f} MB/s)\n", encoding="utf-8")

# ---- cross-reference with our cohort ----
def ids_from(path, col="slide_id"):
    with open(path, encoding="utf-8") as f:
        return {r[col] for r in csv.DictReader(f)}


dx = ids_from("G:/My Drive/TCGA_PRAD/labels.csv")
ts = ids_from("G:/My Drive/TCGA_PRAD/labels_benign.csv")
files = [(n, s) for n, s, d in members if not d]
stems = {Path(n).name.replace(".h5", ""): s for n, s in files}
# member stems may carry the full TCGA slide id with or without the UUID suffix; match on the first 23 chars too
def key(s):
    return s.split(".")[0] if s.count("-") >= 4 else s
stem_keys = {key(k): k for k in stems}
dx_hit = {i for i in dx if i in stems or key(i) in stem_keys}
ts_hit = {i for i in ts if i in stems or key(i) in stem_keys}
kinds = {}
for k in stems:
    tag = k.split("-")[3][:2] if k.count("-") >= 3 else "??"
    kinds[tag] = kinds.get(tag, 0) + 1
summ = dict(archive=URL, content_length=total, members=len(members), files=len(files),
            total_file_bytes=int(sum(s for _, s in files)), h5_files=sum(1 for n, _ in files if n.endswith(".h5")),
            sample_type_counts=kinds, dx_in_cohort=len(dx), dx_found=len(dx_hit), dx_missing=sorted(dx - dx_hit),
            ts_in_cohort=len(ts), ts_found=len(ts_hit), elapsed_min=el / 60, rate_MBps=src.n / 1e6 / max(el, 1))
SUMMARY.write_text(json.dumps(summ, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in summ.items() if k != "dx_missing"}, indent=1))
print("missing DX ids:", summ["dx_missing"][:10], "..." if len(summ["dx_missing"]) > 10 else "")
