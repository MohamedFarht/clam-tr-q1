"""CPU tests for the pure-python / CPU-runnable pieces of R1_05 and R1_07 (no GPU, no network, no Colab).

The tests execute the EXACT cell texts that the generators put into the notebooks (imported from
make_nb05_uni2h_tcga.py / make_nb07_frozen_tumour_control.py), so a passing test covers the notebook code itself.

Covered:
  1 archive-member filtering against analysis/tcga_prad_uni2h_archive_manifest.csv + labels.csv (426 / 23 / 0)
  2 gate-B21 step computation on synthetic coordinates (attrs and observed steps, verdict rule)
  3 lattice Jaccard / coverage on synthetic grids, checked against a brute-force rasteriser
  4 GDC query construction, pagination with a fake transport, barcode parsing, manifest filtering (network blocked)
  5 h5 / .pt readers and the provider-layout writer on tiny synthetic files; verify_provider_h5
  6 decoding rules (E[ISUP] identical to R1_01's r2), QWK, part files, bag subsampling, slide ranges, magnification
  7 v20 model code + model tools: parameter counts (both encoders), checkpoint discovery on a synthetic Drive tree,
    strict loading with the nested gamma override, resume-safe inference into part files, summaries
  8 R1_07 patient-paired analysis on synthetic predictions
  9 vendored CLAM: sha256 of the embedded files == local CLAM-master/clam-framework
 10 [real data, optional] vendored CLAM + clam_patch_slide on PANDA slide 000920ad == provider coordinates (210 exact)
 11 [real data, optional] process_slide_reproduced end to end (stub encoder) -> provider-layout h5 with provenance
 12 generated notebooks: token-free, every code cell compiles, required markers / paths present

Usage:  python test_nb05_nb07_cells.py [--scratch DIR] [--no-real-data]
(not -I: on this machine pandas' dependency `six` lives in the user site-packages; the tests read only local files)
"""
import argparse
import json
import os
import shutil
import socket
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import make_nb05_uni2h_tcga as nb5  # noqa: E402
import make_nb07_frozen_tumour_control as nb7  # noqa: E402

ROOT = nb5.DEFAULT_ROOT
MANIFEST = ROOT / "papers/NCA 2026/revision_R1/analysis/tcga_prad_uni2h_archive_manifest.csv"
DRIVE = Path("G:/My Drive")
LABELS = DRIVE / "TCGA_PRAD/labels.csv"
PANDA_SLIDE = "000920ad0b612851f8e01bcc880d9b3d"
RESULTS = []


def run(name, fn, *a):
    t0 = time.time()
    try:
        detail = fn(*a)
        RESULTS.append((name, "PASS", detail or "", time.time() - t0))
    except SkipTest as s:
        RESULTS.append((name, "SKIP", str(s), time.time() - t0))
    except Exception:
        RESULTS.append((name, "FAIL", traceback.format_exc(limit=6), time.time() - t0))
    r = RESULTS[-1]
    print(f"[{r[1]}] {name} ({r[3]:.1f}s) {r[2] if r[1] != 'FAIL' else ''}")
    if r[1] == "FAIL":
        print(r[2])


class SkipTest(Exception):
    pass


def ns_with(*cells, extra=None):
    ns = {"__name__": "r1_cells"}
    if extra:
        ns.update(extra)
    for i, c in enumerate(cells):
        exec(compile(c, f"<cell {i}>", "exec"), ns)
    return ns


class NoNetwork:
    """Any socket creation raises: proves the tested functions never touch the network."""
    def __enter__(self):
        self._orig = socket.socket

        def _blocked(*a, **k):
            raise RuntimeError("network access attempted during a CPU test")
        socket.socket = _blocked
        return self

    def __exit__(self, *exc):
        socket.socket = self._orig
        return False


# ---------------------------------------------------------------------------------------------------------------------
def t1_manifest_filtering():
    import csv
    H = ns_with(nb5.CELL_HELPERS)
    members = [r["member"] for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))]
    assert len(members) == 449, len(members)
    if LABELS.exists():
        wanted = [r["slide_id"] for r in csv.DictReader(open(LABELS, encoding="utf-8"))]
        src = "labels.csv"
    else:  # Drive not mounted: the 426 labelled ids are a subset of the manifest by construction (ia04)
        raise SkipTest("G:/My Drive/TCGA_PRAD/labels.csv not reachable")
    needed, skipped, missing = H["select_needed_members"](members, wanted)
    assert len(wanted) == 426 and len(needed) == 426 and len(skipped) == 23 and missing == [], (len(needed), len(skipped), missing[:3])
    assert needed == [m for m in members if H["slide_stem"](m) in set(wanted)], "archive order not preserved"
    assert all(H["slide_stem"](m).startswith("TCGA-") and "-DX" in H["slide_stem"](m) for m in needed)
    assert H["slide_stem"]("TCGA/x/TCGA-AA-0001-01Z-00-DX1.ABC.h5") == "TCGA-AA-0001-01Z-00-DX1.ABC"
    n2, s2, m2 = H["select_needed_members"](members[:5] + members[:1], wanted[:2] + ["TCGA-NOPE-0000-01Z-00-DX1.X"])
    assert "TCGA-NOPE-0000-01Z-00-DX1.X" in m2 and len(n2) + len(s2) == 6
    return f"449 members -> 426 needed / 23 skipped / 0 missing ({src}); order preserved"


def t2_b21_steps():
    H = ns_with(nb5.CELL_HELPERS)
    gx, gy = np.meshgrid(12288 + 512 * np.arange(20), 9216 + 512 * np.arange(7))
    prov = np.stack([gx.ravel(), gy.ravel()], 1)
    attrs = {"level0_magnification": 40, "target_magnification": 20, "patch_size": 256, "patch_size_level0": 512,
             "patch_level": 0, "overlap": 0, "savetodir": "../../feature_extraction/TCGA/trident/20x_256px_0px_overlap"}
    ours40 = np.stack(np.meshgrid(512 * np.arange(3, 30), 512 * np.arange(2, 9)), -1).reshape(-1, 2)
    ours20 = np.stack(np.meshgrid(256 * np.arange(3, 30), 256 * np.arange(2, 9)), -1).reshape(-1, 2)
    info = H["coord_step_info"](prov, attrs)
    assert info["observed_step"] == 512 and info["attr_footprint"] == 512 and info["attr_consistent"] is True
    assert info["grid_multiple_of_step"] is True
    r = H["b21_row"]("s1", prov, attrs, ours40)
    assert r["equal"] and r["provider_step_level0"] == 512 and r["our_step_level0"] == 512
    assert r["provider_attrs"]["savetodir"].endswith("20x_256px_0px_overlap")
    assert not H["b21_row"]("s2", prov, attrs, ours20)["equal"]
    # attribute-free provider file: the observed step is used; CLAM-style attrs: patch_size x downsample
    assert H["b21_row"]("s3", prov, {}, ours40)["provider_step_level0"] == 512
    assert H["footprint_from_attrs"]({"patch_size": 256, "downsample": [2.0, 2.0]}) == 512
    assert H["footprint_from_attrs"]({"patch_size": 512, "patch_level": 0, "downsample": [1.0, 1.0]}) == 512
    # irregular / degenerate inputs
    assert H["min_positive_step"]([5, 5, 5]) is None
    assert H["coord_step_info"](np.array([[100, 200]]))["observed_step"] is None
    off = prov + np.array([100, 0])
    assert H["coord_step_info"](off)["grid_multiple_of_step"] is False
    two_rows = np.array([[0, 0], [512, 0], [1024, 0]])
    assert H["coord_step_info"](two_rows)["observed_step"] == 512        # one axis constant -> the other axis decides
    rows = [H["b21_row"](f"s{i}", prov, attrs, ours40) for i in range(10)]
    assert H["b21_verdict"](rows, 0.95, 5)["PASS"]
    rows9 = rows[:9] + [H["b21_row"]("bad", prov, attrs, ours20)]
    v = H["b21_verdict"](rows9, 0.95, 5)
    assert not v["PASS"] and abs(v["frac_equal"] - 0.9) < 1e-12
    assert not H["b21_verdict"](rows[:3], 0.95, 5)["PASS"]               # too few usable slides
    return "steps from attrs / observed steps / CLAM attrs correct; 10/10 -> PASS, 9/10 -> FAIL, 3 slides -> FAIL"


def _brute_cells(coords, fp, L):
    cells = set()
    for x, y in np.asarray(coords).reshape(-1, 2):
        for i in range(int(x) // L - 2, (int(x) + fp) // L + 2):
            cx = (i + 0.5) * L
            if not (x <= cx < x + fp):
                continue
            for j in range(int(y) // L - 2, (int(y) + fp) // L + 2):
                cy = (j + 0.5) * L
                if y <= cy < y + fp:
                    cells.add((i, j))
    return cells


def t3_lattice_jaccard():
    H = ns_with(nb5.CELL_HELPERS)
    L = 32
    grid = lambda ox, oy, step, nx, ny: np.stack(np.meshgrid(ox + step * np.arange(nx), oy + step * np.arange(ny)), -1).reshape(-1, 2)
    A = grid(0, 0, 512, 4, 4)
    cases = {"identical": (A, 512, A, 512), "shift_half": (A, 512, grid(256, 0, 512, 4, 4), 512),
             "unaligned_offset": (A, 512, grid(100, 37, 512, 4, 3), 512), "fine_vs_coarse": (A, 512, grid(0, 0, 256, 8, 8), 256),
             "disjoint": (A, 512, grid(10_000, 10_000, 512, 2, 2), 512), "fp_not_multiple": (A, 512, grid(7, 3, 320, 5, 5), 320)}
    out = {}
    for name, (a, fa, b, fb) in cases.items():
        r = H["grid_compare"](a, fa, b, fb, L)
        ca, cb = _brute_cells(a, fa, L), _brute_cells(b, fb, L)
        ka = H["lattice_keys"](a, fa, L)
        assert ka.size == len(ca), (name, ka.size, len(ca))
        jb = len(ca & cb) / len(ca | cb)
        assert abs(r["jaccard"] - jb) < 1e-12 and r["cells_a"] == len(ca) and r["cells_b"] == len(cb), (name, r, jb)
        assert abs(r["frac_a_in_b"] - len(ca & cb) / len(ca)) < 1e-12 and abs(r["frac_b_in_a"] - len(ca & cb) / len(cb)) < 1e-12
        out[name] = round(r["jaccard"], 4)
    assert out["identical"] == 1.0 and out["fine_vs_coarse"] == 1.0 and out["disjoint"] == 0.0
    assert abs(r_half := H["grid_compare"](*cases["shift_half"], L)["jaccard"]) and abs(r_half - 1792 / 2304) < 1e-12
    # 4x4 grid of 512-px patches vs the same grid shifted 256 px in x: overlap [256, 2048) / union [0, 2304) = 7/9
    e = H["grid_compare"](np.zeros((0, 2)), 512, A, 512, L)
    assert e["cells_a"] == 0 and e["jaccard"] == 0.0 and e["frac_a_in_b"] is None
    return f"lattice cells == brute force on 6 synthetic cases; Jaccard {out}"


def t4_gdc_query():
    H = ns_with(nb5.CELL_HELPERS)
    with NoNetwork():
        url, payload = H["build_gdc_files_query"]()
        assert url == "https://api.gdc.cancer.gov/files"
        json.dumps(payload)
        flt = {c["content"]["field"]: c["content"]["value"] for c in payload["filters"]["content"]}
        assert payload["filters"]["op"] == "and" and flt["cases.project.project_id"] == ["TCGA-PRAD"]
        assert flt["data_type"] == ["Slide Image"] and flt["experimental_strategy"] == ["Tissue Slide"]
        assert flt["cases.samples.sample_type"] == ["Primary Tumor"] and flt["data_format"] == ["SVS"]
        assert "cases.submitter_id" in payload["fields"] and payload["size"] == 2000 and payload["from"] == 0
        assert H["build_gdc_files_query"](offset=2000)[1]["from"] == 2000
        pages = [[{"file_id": f"u{i}", "file_name": f"TCGA-AA-{i:04d}-01A-01-TS1.X.svs", "file_size": 10,
                   "cases": [{"submitter_id": f"TCGA-AA-{i:04d}", "samples": [{"sample_type": "Primary Tumor"}]}]}
                  for i in range(k, k + 3)] for k in (0, 3)]
        calls = []

        def fake_post(u, p):
            calls.append(p["from"])
            return {"data": {"hits": pages[len(calls) - 1], "pagination": {"total": 6}}}
        hits = H["gdc_query_all"](fake_post)
        assert len(hits) == 6 and calls == [0, 3], calls
        P = H["parse_tcga_slide_barcode"]
        b = P("TCGA-EJ-7123-01A-01-TS1.1234ABCD-0000.svs")
        assert b["patient"] == "TCGA-EJ-7123" and b["sample_code"] == "01" and b["slide_code"] == "TS1" and b["slide_type"] == "TS"
        isT = H["is_primary_tumour_tissue_slide"]
        assert isT("TCGA-EJ-7123-01A-01-TS1.x") and isT("TCGA-EJ-7123-01A-02-TSA.x")
        assert not isT("TCGA-CH-5761-11A-01-TS1.x") and not isT("TCGA-EJ-7123-01Z-00-DX1.x") and not isT("TCGA-EJ-7123-01A-01-BS1.x")
        assert P("not-a-barcode") is None and not isT("garbage")
        hits2 = hits + [{"file_id": "n1", "file_name": "TCGA-CH-5761-11A-01-TS1.Y.svs", "file_size": 5,
                         "cases": [{"submitter_id": "TCGA-CH-5761", "samples": [{"sample_type": "Solid Tissue Normal"}]}]},
                        {"file_id": "m1", "file_name": "TCGA-AA-0001-01A-01-TS1.Z.svs", "file_size": 5,
                         "cases": [{"submitter_id": "TCGA-ZZ-9999", "samples": [{"sample_type": "Primary Tumor"}]}]}]
        rows, kept = H["gdc_hits_to_manifest"](hits2, patients=["TCGA-AA-0000", "TCGA-AA-0001", "TCGA-AA-0004"])
        assert len(rows) == 8 and [r["slide_id"] for r in kept] == ["TCGA-AA-0000-01A-01-TS1.X", "TCGA-AA-0001-01A-01-TS1.X",
                                                                  "TCGA-AA-0004-01A-01-TS1.X"], [r["slide_id"] for r in kept]
    return "payload fields/filters correct, JSON-serialisable; pagination 2 pages; barcodes; manifest filter (no network)"


def t5_feature_io(scratch):
    import h5py
    import torch
    H = ns_with(nb5.CELL_HELPERS)
    d = Path(scratch) / "t5"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    N, D = 7, 1536
    feats = rng.normal(size=(N, D)).astype(np.float32)
    coords = (np.arange(N * 2).reshape(N, 2) * 512).astype(np.int64)
    p = str(d / "TCGA-AA-0001-01Z-00-DX1.X.h5")
    with h5py.File(p, "w") as f:
        f.create_dataset("features", data=feats[None])
        c = f.create_dataset("coords", data=coords[None])
        c.attrs["patch_size_level0"] = 512
        c.attrs["savetodir"] = "../../feature_extraction/TCGA/trident/20x_256px_0px_overlap"
        f.create_dataset("annots", data=np.zeros((1, N, 1), np.int64))
    fe, co, info = H["read_feature_file"](p)
    assert fe.shape == (N, D) and fe.dtype == np.float32 and np.allclose(fe, feats)
    assert co.shape == (N, 2) and co.dtype == np.float32 and np.array_equal(co.astype(np.int64), coords)
    assert info["coords_attrs"]["patch_size_level0"] == 512 and info["features_shape"] == [1, N, D] and "annots" in info["keys"]
    assert H["read_feature_file"](p, with_features=False)[0] is None
    ok, vinfo = H["verify_provider_h5"](p)
    assert ok and vinfo["datasets"]["coords"]["attrs"]["savetodir"].endswith("overlap") and vinfo["features_shape"] == [1, N, D]
    p2 = str(d / "plain.h5")
    with h5py.File(p2, "w") as f:
        f.create_dataset("features", data=feats)
        f.create_dataset("coords", data=coords)
    fe2, co2, _ = H["read_feature_file"](p2)
    assert fe2.shape == (N, D) and co2.shape == (N, 2)
    assert not H["verify_provider_h5"](p2)[0], "[N,D] layout must fail the provider-layout gate"
    p3 = str(d / "wrongdim.h5")
    with h5py.File(p3, "w") as f:
        f.create_dataset("features", data=feats[None, :, :1024])
        f.create_dataset("coords", data=coords[None])
    assert not H["verify_provider_h5"](p3)[0]
    assert not H["verify_provider_h5"](str(d / "missing.h5"))[0]
    p4 = str(d / "written.h5")
    H["write_provider_h5"](p4, feats, coords, {"patch_size": 512, "pipeline": "reproduced_clam_ia05", "spec": {"a": 1}, "none": None,
                                               "names": ["a", "bb"], "downsample": [1.0, 1.0]},
                           {"pipeline": "reproduced_clam_ia05", "transform": "tv_bilinear",
                            "torch": torch.__version__})          # TorchVersion: a str subclass h5py cannot store as-is
    with h5py.File(p4, "r") as f:
        assert f.attrs["torch"] == str(torch.__version__) and json.loads(f["coords"].attrs["names"]) == ["a", "bb"]
    assert not os.path.exists(p4 + ".part")
    ok4, i4 = H["verify_provider_h5"](p4)
    assert ok4 and set(i4["keys"]) == {"features", "coords", "coords_patching"}
    assert i4["file_attrs"]["pipeline"] == "reproduced_clam_ia05" and json.loads(i4["datasets"]["coords"]["attrs"]["spec"]) == {"a": 1}
    assert i4["datasets"]["coords"]["dtype"] == "int64" and i4["datasets"]["coords_patching"]["shape"] == [N, 2]
    fe4, co4, _ = H["read_feature_file"](p4)
    assert np.allclose(fe4, feats) and np.array_equal(co4.astype(np.int64), coords)
    pt = str(d / "ours.pt")
    torch.save({"features": torch.from_numpy(feats[:, :1024]), "coords": torch.from_numpy(coords.astype(np.float32))}, pt)
    for mm in (False, True):
        f5, c5, i5 = H["read_feature_file"](pt, mmap=mm)
        assert f5.shape == (N, 1024) and np.array_equal(c5.astype(np.int64), coords) and i5["keys"] == ["coords", "features"]
    assert H["read_feature_file"](pt, with_features=False, mmap=True)[0] is None
    return "provider h5 [1,N,D]/[N,D], attrs, verify gate (4 negative cases), writer round-trip + JSON attrs, .pt (mmap on/off)"


def fresh(scratch, name):
    d = Path(scratch) / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return str(d)


def t6_decoding_and_utils(scratch):
    import pandas as pd
    H = ns_with(nb5.CELL_HELPERS)
    scratch = fresh(scratch, "t6")
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(6), size=500)
    r2 = np.clip(np.round((P * np.arange(6)).sum(1)).astype(int), 0, 5)        # R1_01's r2 verbatim
    assert np.array_equal(H["decode_eisup"](P), r2) and np.array_equal(H["decode_argmax"](P), P.argmax(1))
    half = np.array([[0.5, 0, 0, 0, 0, 0.5 / 1]])                               # E = 2.5 -> numpy rounds half to even -> 2
    half = half / half.sum()
    assert H["decode_eisup"](half)[0] == int(np.round(2.5))
    y = rng.integers(0, 6, 300)
    assert H["qwk"](y, y) == 1.0 and abs(H["qwk"](y, y) - H["qwk_v20"](y, y)) < 1e-12
    yhat = np.clip(y + rng.integers(-1, 2, 300), 0, 5)
    assert abs(H["qwk"](y, yhat) - H["qwk_v20"](y, yhat)) < 1e-12              # all 6 classes present -> identical
    ids = [f"s{i:03d}" for i in range(426)]
    assert H["slide_range_select"](ids, (0, 142)) == ids[:142] and H["slide_range_select"](ids, (284, 426)) == ids[284:]
    assert H["slide_range_select"](ids, (400, None)) == ids[400:] and H["slide_range_select"](ids, (0, 10_000)) == ids
    parts = [H["slide_range_select"](ids, r) for r in ((0, 142), (142, 284), (284, 426))]
    assert sum(len(p) for p in parts) == 426 and len(set().union(*map(set, parts))) == 426
    import zlib
    a, ca = H["bag_subsample_indices"](5000, 512, 3, "TCGA-X")
    b, cb = H["bag_subsample_indices"](5000, 512, 3, "TCGA-X")
    c, _ = H["bag_subsample_indices"](5000, 512, 4, "TCGA-X")
    assert np.array_equal(a, b) and not np.array_equal(a, c) and not ca and len(a) == 512 and len(set(a)) == 512
    # the shared rule with R1_01: default_rng([20261030, crc32(slide_id), size, draw]).choice(n, size), sorted
    for sid, n, size, draw in (("TCGA-X", 5000, 512, 3), ("TCGA-EJ-7123-01Z-00-DX1.c61e236b", 13506, 4096, 0), ("s", 300, 128, 4)):
        ref = np.sort(np.random.default_rng([20261030, zlib.crc32(sid.encode()), size, draw]).choice(n, size, replace=False))
        assert np.array_equal(H["bag_subsample_indices"](n, size, draw, sid)[0], ref), (sid, size, draw)
    sel = H["b20_select"]
    th = {"median_cos": 0.995, "min_cos": 0.98}
    v = {"tv_bilinear|fp32": {"median": 0.9991, "min": 0.990}, "pil_bicubic|fp32": {"median": 0.9995, "min": 0.985},
         "tv_bicubic|fp16_autocast": {"median": 0.9970, "min": 0.990}}
    assert sel(v, True, th) == ("pil_bicubic|fp32", True)                       # highest median selected, meets both
    v2 = dict(v, **{"pil_bicubic|fp32": {"median": 0.9995, "min": 0.950}})
    assert sel(v2, True, th) == ("pil_bicubic|fp32", False)                     # best-median variant fails min -> FAIL
    assert sel(v, False, th) == ("pil_bicubic|fp32", False)                     # coordinates not identical -> FAIL
    assert sel({}, True, th) == (None, False)
    tie = {"a|fp32": {"median": 0.999, "min": 0.981}, "b|fp32": {"median": 0.999, "min": 0.99}}
    assert sel(tie, True, th) == ("b|fp32", True)                               # tie on median -> higher minimum
    assert np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < 5000
    f, cf = H["bag_subsample_indices"](300, 512, 0, "TCGA-X")
    assert cf and np.array_equal(f, np.arange(300))
    assert H["bag_subsample_indices"](300, None, 0, "s")[1]
    cols, key = ["protocol", "seed", "exp", "fold", "slide_id", "target_n", "v"], ["protocol", "seed", "exp", "fold", "slide_id", "target_n"]
    pp = str(Path(scratch) / "part.csv")
    pf = H["PartFile"](pp, cols, key)
    assert pf.add({"protocol": "v20_submitted", "seed": 42, "exp": "RetNet_bestHP", "fold": 0, "slide_id": "s1", "target_n": 128, "v": 1})
    assert pf.add({"protocol": "v20_submitted", "seed": 42, "exp": "RetNet_bestHP", "fold": 0, "slide_id": "s1", "target_n": "full", "v": 2})
    assert not pf.add({"protocol": "v20_submitted", "seed": 42, "exp": "RetNet_bestHP", "fold": 0, "slide_id": "s1", "target_n": 128, "v": 9})
    pf.flush()
    pf2 = H["PartFile"](pp, cols, key)                                           # reload: str(42)/'128' keys still match
    assert pf2.has({"protocol": "v20_submitted", "seed": 42, "exp": "RetNet_bestHP", "fold": 0, "slide_id": "s1", "target_n": 128})
    assert pf2.has({"protocol": "v20_submitted", "seed": 42, "exp": "RetNet_bestHP", "fold": 0, "slide_id": "s1", "target_n": "full"})
    assert len(pf2.rows) == 2 and not os.path.exists(pp + ".tmp")
    pq = str(Path(scratch) / "part2.csv")
    pd.DataFrame([{"protocol": "v20_submitted", "seed": 42, "exp": "RetNet_bestHP", "fold": 0, "slide_id": "s1", "target_n": 128, "v": 5}]).to_csv(pq, index=False)
    m = H["merge_part_files"]([pp, pq, str(Path(scratch) / "absent.csv")], key)
    assert len(m) == 2 and int(m.loc[m["target_n"].astype(str) == "128", "v"].iloc[0]) == 5
    lm = H["level0_magnification"]
    assert lm({"openslide.objective-power": "40"}) == (40.0, "openslide.objective-power")
    assert lm({"aperio.AppMag": "20"})[0] == 20.0 and lm({"openslide.mpp-x": "0.2527"}) == (40.0, "openslide.mpp-x")
    assert lm({"openslide.mpp-x": "0.5040"})[0] == 20.0 and lm({}) == (20.0, "default") and lm({"openslide.objective-power": ""})[0] == 20.0
    assert H["patch_size_level0"](40) == 512 and H["patch_size_level0"](20) == 256 and H["patch_size_level0"](25) == 320
    ia, ib = H["match_by_coords"](np.array([[0, 0], [256, 0], [512, 0]]), np.array([[512, 0], [0, 0], [9, 9]]))
    assert ia.tolist() == [0, 2] and ib.tolist() == [1, 0]
    v = np.random.default_rng(2).normal(size=(4, 8))
    assert np.allclose(H["cosine_rows"](v, v), 1.0) and np.allclose(H["cosine_rows"](v, -v), -1.0)
    dsc = H["describe"](np.linspace(0, 1, 101))
    assert abs(dsc["median"] - 0.5) < 1e-12 and dsc["min"] == 0.0 and dsc["n"] == 101 and H["describe"]([])["n"] == 0
    jp = str(Path(scratch) / "x.json")
    H["json_dump"]({"a": np.float32(1.5), "b": np.arange(3), "c": b"x", "d": Path("p")}, jp)
    assert json.load(open(jp)) == {"a": 1.5, "b": [0, 1, 2], "c": "x", "d": "p"}
    H["assert_no_token"]("clean text hf_[A-Za-z0-9]{20,}")
    try:
        H["assert_no_token"]("hf_" + "a" * 30)
        raise RuntimeError("token not detected")
    except AssertionError:
        pass
    return "E[ISUP] == R1_01 r2 (500 rows), QWK, ranges, bag draws, part files (resume/merge), magnification, JSON, token check"


def _model_namespace():
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    m21, m23, m25 = nb5.v20_model_cells(ROOT)
    return ns_with(nb5.CELL_HELPERS, nb5.CELL_PIPELINE_CONSTANTS, m21, m23, m25, nb5.CELL_MODEL_TOOLS,
                   extra={"torch": torch, "nn": nn, "F": F, "pd": pd, "device": torch.device("cpu")})


def t7_models_and_inference(scratch):
    import contextlib
    import io
    import torch
    with contextlib.redirect_stdout(io.StringIO()):
        M = _model_namespace()
    scratch = fresh(scratch, "t7")
    counts = {}
    for enc, dim in M["ENCODER_DIM"].items():
        for agg in M["AGGS"]:
            m, hp = M["build_model"](f"{agg}_bestHP", dim)
            n = sum(p.numel() for p in m.parameters())
            assert n == M["EXPECTED_PARAMS"][enc][agg], (enc, agg, n)
            counts[f"{enc}/{agg}"] = n
    assert M["CONFIG"]["input_dim"] == 1536 and "_r1_override" not in M["HP_SETS"], "build_model must restore the globals"
    # synthetic Drive tree: v20 (RetNet 5 folds, ABMIL fold 0 only) + nested seed 43 (SpatialMult complete, ABMIL 3 folds)
    root = Path(scratch) / "drive"
    v20 = root / "v20_fullscale/UNI2-h"
    nest = root / "revision_R1"
    (v20 / "checkpoints").mkdir(parents=True, exist_ok=True)
    (v20 / "predictions").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    torch.manual_seed(0)
    for k in range(5):
        m, _ = M["build_model"]("RetNet_bestHP", 1536)
        torch.save({"model_state_dict": m.state_dict(), "best_model_state_dict": m.state_dict(), "optimizer_state_dict": {}},
                   v20 / f"checkpoints/RetNet_bestHP_fold{k}_epoch.pt")
        json.dump({"slide_ids": ["a"], "predictions": [1], "labels": [1]}, open(v20 / f"predictions/RetNet_bestHP_fold{k}_predictions.json", "w"))
    m, _ = M["build_model"]("ABMIL_bestHP", 1536)
    torch.save({"best_model_state_dict": m.state_dict()}, v20 / "checkpoints/ABMIL_bestHP_fold0_epoch.pt")
    gam = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
    for exp, folds in (("SpatialMult_bestHP", range(5)), ("ABMIL_bestHP", range(3))):
        d = nest / "seed43_nested/UNI2-h"
        (d / "checkpoints").mkdir(parents=True, exist_ok=True)
        (d / "predictions").mkdir(parents=True, exist_ok=True)
        for k in folds:
            m, hp = M["build_model"](exp, 1536)
            torch.save({"model_state_dict": m.state_dict(), "hp": dict(hp, gamma_values=gam, lr=2e-4), "seed": 43, "fold": k},
                       d / f"checkpoints/{exp}_seed43_fold{k}_selected.pt")
            json.dump({"slide_ids": ["a"], "predictions": [1], "labels": [1], "outer_qwk_at_selected": 1.0},
                      open(d / f"predictions/{exp}_fold{k}_predictions.json", "w"))
    ents, notes = M["discover_model_entries"]("UNI2-h", str(v20), str(nest))
    got = sorted({(e["protocol"], e["seed"], e["exp"]) for e in ents})
    assert got == [("nested", 43, "SpatialMult_bestHP"), ("v20_submitted", 42, "RetNet_bestHP")], got
    assert len(ents) == 10 and any("ABMIL_bestHP: only 1/5" in n for n in notes) and any("seed 43" in n and "ABMIL" in n for n in notes)
    assert any("ABMIL: no complete seed*_nested" in n for n in notes)
    sm = [e for e in ents if e["exp"] == "SpatialMult_bestHP"][0]
    model, temp, hp = M["load_entry_model"](sm, 1536)
    assert hp["gamma_values"] == gam and model.retention_module.heads[0].gamma == gam[0] and temp == 0.7
    assert M["CONFIG"]["input_dim"] == 1536 and "_r1_override" not in M["HP_SETS"]
    models = M["load_models"](ents, 1536)
    fdir = Path(scratch) / "feats"
    fdir.mkdir(exist_ok=True)
    items = []
    for i, n in enumerate((40, 300)):
        p = str(fdir / f"TCGA-AA-{i:04d}-01Z-00-DX1.X.h5")
        M["write_provider_h5"](p, rng.normal(size=(n, 1536)).astype(np.float32),
                               np.stack([512 * rng.integers(0, 200, n), 512 * rng.integers(0, 200, n)], 1), {"patch_size_level0": 512})
        items.append((Path(p).stem, i + 1, p))
    part = M["PartFile"](str(Path(scratch) / "pf.csv"), M["INFER_COLS"], M["INFER_KEY"])
    n_new = M["infer_slides"](items, models, part, "DX", "provider_trident_archive", "UNI2-h", "fp32")
    assert n_new == 2 * len(models) == 20, n_new
    df = part.frame()
    assert list(df.columns) == M["INFER_COLS"] and np.allclose(df[M["PROB_COLS"]].sum(axis=1), 1.0, atol=1e-5)
    assert set(df["n_patches"]) == {40, 300} and (df["ms"] > 0).all()
    part2 = M["PartFile"](str(Path(scratch) / "pf.csv"), M["INFER_COLS"], M["INFER_KEY"])
    assert M["infer_slides"](items, models, part2, "DX", "provider_trident_archive", "UNI2-h", "fp32") == 0, "resume failed"
    assert M["infer_slides"](items, models, part2, "DX", "reproduced_clam_pipeline", "UNI2-h", "fp32") == 20
    x = torch.from_numpy(rng.normal(size=(50, 1536)).astype(np.float32))
    c_small = torch.from_numpy((512 * rng.integers(0, 100, (50, 2))).astype(np.float32))     # < 65,504 (fp16 range)
    c_large = torch.from_numpy((512 * rng.integers(150, 300, (50, 2))).astype(np.float32))   # > 65,504 (TCGA-like)
    for e, mdl, t in models[:1] + models[-1:]:
        p1, p2 = M["model_probs"](mdl, x, c_large, t, "fp32"), M["model_probs"](mdl, x, c_small, t, "amp_fp16in")
        assert abs(float(p1.sum()) - 1) < 1e-5 and p1.shape == (6,) and abs(float(p2.sum()) - 1) < 1e-5
    # documented behaviour: the 'amp_fp16in' variant (v20 GPU-packed fp16 coordinates) overflows on coordinates
    # > 65,504 for spatial models -- only used as a last-resort reproduction variant on PANDA, never for TCGA
    sp = [m for m in models if m[1].needs_coords][0]
    assert torch.isnan(M["model_probs"](sp[1], x, c_large, sp[2], "amp_fp16in")).any()
    with contextlib.redirect_stdout(io.StringIO()):
        s = M["summarize_tcga"](part2.frame(), "DX")
    assert set(s["feature_source"]) == {"provider_trident_archive", "reproduced_clam_pipeline"} and (s["n_fold_models"] == 5).all()
    return f"param counts OK for 12 encoder x aggregator cells; discovery/notes; nested gamma override; 20 rows, resume 0 new"


def t8_paired(scratch):
    import pandas as pd
    H = ns_with(nb5.CELL_HELPERS, nb7.CELL_PAIRED_FUNCS_07)
    rng = np.random.default_rng(4)
    pts = [f"TCGA-AA-{i:04d}" for i in range(30)]
    lab = {p: int(rng.integers(1, 6)) for p in pts}
    rows_dx, rows_ts = [], []
    for p in pts:
        for s_i in range(1 if p != pts[0] else 2):                     # patient 0 has two DX slides
            for k in range(5):
                pr = rng.dirichlet(np.ones(6) + 3 * np.eye(6)[lab[p]])
                rows_dx.append({"encoder": "UNI", "protocol": "v20_submitted", "seed": 42, "exp": "RetNet_bestHP", "fold": k,
                                "slide_id": f"{p}-01Z-00-DX{s_i + 1}.U", **{f"prob_{j}": pr[j] for j in range(6)}})
        if p in pts[:25]:
            for k in range(5):
                pr = rng.dirichlet(np.ones(6) + 3 * np.eye(6)[max(0, lab[p] - 1)])  # frozen slides shifted one grade down
                rows_ts.append({"encoder": "UNI", "ts_source": "our_uni_v1_pipeline", "protocol": "v20_submitted", "seed": 42,
                                "exp": "RetNet_bestHP", "fold": k, "slide_id": f"{p}-01A-01-TS1.V", **{f"prob_{j}": pr[j] for j in range(6)}})
    dx = H["ensemble_slide_probs"](pd.DataFrame(rows_dx).assign(dx_source="R1_01_uni_v1"), ["encoder", "dx_source", "protocol", "seed", "exp"])
    ts = H["ensemble_slide_probs"](pd.DataFrame(rows_ts), ["encoder", "ts_source", "protocol", "seed", "exp"])
    on = ["encoder", "protocol", "seed", "exp"]
    dxp, tsp = H["patient_level"](dx, on + ["dx_source"]), H["patient_level"](ts, on + ["ts_source"])
    assert int(dxp.loc[dxp["patient"] == pts[0], "n_slides"].iloc[0]) == 2
    tab = H["paired_dx_ts"](dxp, tsp, on, lab)
    assert len(tab) == 25 and set(tab["patient"]) == set(pts[:25])
    assert np.allclose(tab["shift_expected"], tab["ts_expected"] - tab["dx_expected"])
    assert (tab["same_label_eisup"] == (tab["dx_eisup"] == tab["ts_eisup"])).all()
    summ = H["paired_summary"](tab, ["encoder", "dx_source", "ts_source", "protocol", "seed", "exp"], n_boot=2000)
    r = summ.iloc[0]
    assert r["n_patients"] == 25 and r["ci95_lo"] <= r["mean_shift_expected"] <= r["ci95_hi"] and 0 <= r["wilcoxon_p"] <= 1
    assert r["mean_shift_expected"] < 0 and r["wilcoxon_p"] < 0.05, "a simulated one-grade downward shift must be detected"
    r101 = pd.DataFrame([{"slide_id": "s", "cohort": "cancer", "true_isup": 3, "aggregator": "RetNet", "fold": 0, "n_patches": 9,
                          "ms": 1.0, **{f"p{i}": 1 / 6 for i in range(6)}},
                         {"slide_id": "b", "cohort": "benign", "true_isup": 0, "aggregator": "RetNet", "fold": 0, "n_patches": 9,
                          "ms": 1.0, **{f"p{i}": 1 / 6 for i in range(6)}}])
    nr = H["normalise_r101"](r101)
    assert list(nr["exp"]) == ["RetNet_bestHP"] and nr["label"].iloc[0] == 3 and nr["protocol"].iloc[0] == "v20_submitted"
    assert "prob_0" in nr.columns and nr["seed"].iloc[0] == 42
    return f"25 paired patients; mean shift {r['mean_shift_expected']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}], Wilcoxon p {r['wilcoxon_p']:.2g}"


def t9_vendor_hashes():
    import base64
    import hashlib
    import zlib
    lit = nb5.clam_vendor_literal(ROOT)
    for rel, (sha, blob) in lit.items():
        data = zlib.decompress(base64.b64decode(blob))
        assert hashlib.sha256(data).hexdigest() == sha == hashlib.sha256((ROOT / "CLAM-master/clam-framework" / rel).read_bytes()).hexdigest()
    cell = nb5.clam_cell(ROOT)
    assert "__CLAM_VENDOR_DICT__" not in cell and all(rel in cell for rel in lit)
    return f"{len(lit)} vendored files == local clam-framework (sha256); {sum(len(b) for _, b in lit.values()) / 1e3:.0f} kB embedded"


def _clam_namespace(scratch):
    import contextlib
    import io
    import pandas as pd
    vend = str(Path(scratch) / "clam_vendor")
    cell = nb5.clam_cell(ROOT).replace("CLAM_DIR = '/content/clam_vendor'", f"CLAM_DIR = {vend!r}")
    assert repr(vend) in cell
    with contextlib.redirect_stdout(io.StringIO()):
        return ns_with(nb5.CELL_HELPERS, nb5.CELL_PIPELINE_CONSTANTS, cell, extra={"pd": pd})


def _panda_inputs(scratch):
    tiff = DRIVE / f"PANDA_Subset_9128/images/{PANDA_SLIDE}.tiff"
    prov = DRIVE / f"UNI_PANDA_Features/{PANDA_SLIDE}.h5"
    if not (tiff.exists() and prov.exists()):
        raise SkipTest("PANDA test slide / provider features not reachable on G:/My Drive")
    src = Path(scratch) / "panda"
    src.mkdir(exist_ok=True)
    local = src / tiff.name
    if not local.exists():
        shutil.copy2(tiff, local)
    return str(local), str(prov)


def t10_clam_wrapper_real(scratch):
    C = _clam_namespace(scratch)
    tiff, prov = _panda_inputs(scratch)
    coords, attrs, st = C["clam_patch_slide"](tiff, str(Path(scratch) / "work_b20"), 256)
    _, pc, _ = C["read_feature_file"](prov, with_features=False)
    assert coords is not None and st["status"] == "processed", st
    assert C["coord_set"](coords) == C["coord_set"](pc), (len(coords), len(pc))
    assert attrs["patch_size"] == 256 and attrs["patch_level"] == 0
    return f"vendored CLAM via clam_patch_slide: {len(coords)} coordinates == provider {len(pc)} (exact), {st['seconds']:.1f}s"


class _StubEncoder:
    """Deterministic CPU stand-in for UNI2-h: 3x224x224 -> 1536 features."""
    def __init__(self):
        import torch
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(3 * 8 * 8, 1536, generator=g)

    def __call__(self, x):
        import torch.nn.functional as F
        return F.adaptive_avg_pool2d(x, 8).flatten(1) @ self.w


def _stub_transform(img):
    import torch
    a = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)


def t11_reproduced_slide_real(scratch):
    import contextlib
    import io
    import pandas as pd
    import torch
    import torch.nn.functional as F
    tiff, prov = _panda_inputs(scratch)
    vend = str(Path(scratch) / "clam_vendor")
    timm_stub = types.ModuleType("timm")
    timm_stub.layers = types.SimpleNamespace(SwiGLUPacked=object)
    timm_stub.__version__ = "stub"
    tv = types.ModuleType("torchvision")
    tv.transforms = types.SimpleNamespace(InterpolationMode=types.SimpleNamespace(BICUBIC="bicubic"))
    saved = {k: sys.modules.get(k) for k in ("timm", "torchvision")}
    sys.modules["timm"], sys.modules["torchvision"] = timm_stub, tv
    try:
        cell = nb5.clam_cell(ROOT).replace("CLAM_DIR = '/content/clam_vendor'", f"CLAM_DIR = {vend!r}")
        with contextlib.redirect_stdout(io.StringIO()):
            R = ns_with(nb5.CELL_HELPERS, nb5.CELL_PIPELINE_CONSTANTS, cell, nb5.CELL_UNI2H, nb5.CELL_GDC_REPRO,
                        extra={"pd": pd, "torch": torch, "F": F, "device": torch.device("cpu"), "VRAM_GB": 0.0})
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert R["PRECISION_VARIANTS"] == ["fp32"], R["PRECISION_VARIANTS"]
    R["_UNI2H"].update({"model": _StubEncoder(), "revision": "stub"})
    R["make_transform"] = lambda name: _stub_transform
    orig = R["extract_uni2h_features"]
    R["extract_uni2h_features"] = lambda *a, **k: orig(*a, **{**k, "num_workers": 0})
    # read_patch: 512-px level-0 region -> 256 px (the 40x path), 256 -> 256 (20x path)
    import openslide
    with openslide.OpenSlide(tiff) as w:
        assert R["read_patch"](w, 6720, 11424, 512, 256).size == (256, 256)
        assert R["read_patch"](w, 6720, 11424, 256, 256).size == (256, 256)
    with R["precision_ctx"]("fp32"):
        assert torch.backends.cuda.matmul.allow_tf32 is False
    out = str(Path(scratch) / "repro.h5")
    res = R["process_slide_reproduced"](PANDA_SLIDE, tiff, out, {"key": "tv_bilinear|fp32", "transform": "tv_bilinear",
                                                                 "precision": "fp32"}, str(Path(scratch) / "work_repro"), "TEST")
    assert res["status"] == "ok" and res["ps0"] == 256, res
    ok, info = R["verify_provider_h5"](out)
    assert ok, info
    ca = info["datasets"]["coords"]["attrs"]
    assert info["file_attrs"]["pipeline"] == "reproduced_clam_ia05" and ca["pipeline"] == "reproduced_clam_ia05"
    assert ca["patch_size_level0"] == 256 and ca["custom_downsample"] == 1 and ca["target_magnification"] == 20
    assert json.loads(info["file_attrs"]["pipeline_spec"])["filter"]["a_t"] == 4
    _, c_out, _ = R["read_feature_file"](out, with_features=False)
    _, c_prov, _ = R["read_feature_file"](prov, with_features=False)
    assert R["coord_set"](c_out) == R["coord_set"](c_prov)
    return f"end-to-end one slide: {res['n']} patches (== provider coordinates), provider-layout h5 with pipeline provenance"


def t13_bags_and_grid(scratch):
    """R1_05 step 8 (bag subsampling + summary with capped bags) and step 4 (three-grid driver) on synthetic files."""
    import contextlib
    import io
    import pandas as pd
    import torch
    with contextlib.redirect_stdout(io.StringIO()):
        M = _model_namespace()
    d = Path(fresh(scratch, "t13"))
    ids = [f"TCGA-AA-{i:04d}-01Z-00-DX1.X" for i in range(4)]
    lab = pd.DataFrame({"slide_id": ids, "isup_grade": [1, 2, 4, 5]})
    lab.to_csv(d / "labels.csv", index=False)
    pd.DataFrame({"slide_id": ["TCGA-BB-0001-11A-01-TS1.Y"], "isup_grade": [0]}).to_csv(d / "labels_benign.csv", index=False)
    for sub in ("archive", "repro", "ts", "ours", "out", "bags"):
        (d / sub).mkdir()
    rng = np.random.default_rng(5)
    for i, s in enumerate(ids):
        n = (100, 700, 3000, 5000)[i]
        g = np.stack(np.meshgrid(512 * np.arange(80), 512 * np.arange(80)), -1).reshape(-1, 2)[:n]
        M["write_provider_h5"](str(d / "archive" / f"{s}.h5"), rng.normal(size=(n, 1536)).astype(np.float32), g, {"patch_size_level0": 512})
        if i < 2:                                                      # reproduced arm: offset CLAM-style grid, 2 slides only
            M["write_provider_h5"](str(d / "repro" / f"{s}.h5"), rng.normal(size=(n, 1536)).astype(np.float32), g + 100,
                                   {"patch_size": 512, "patch_level": 0, "downsample": [1.0, 1.0]})
        torch.save({"features": torch.zeros(n, 4), "coords": torch.from_numpy(g.astype(np.float32))}, d / "ours" / f"{s}.pt")
    g = {"dx_labels": lab, "DX_IDS": ids, "LABELS_TS": str(d / "labels_benign.csv"), "LOCAL_ARCHIVE_DIR": str(d / "archive"),
         "LOCAL_REPRO_DX": str(d / "repro"), "LOCAL_TS_DIR": str(d / "ts"), "OUR_UNI_DX": str(d / "ours"), "OUT": str(d / "out"),
         "FEATURE_CACHE": {"archive": str(d / "none1"), "repro_dx": str(d / "none2"), "ts": str(d / "none3")},
         "BAG_DIR": str(d / "bags"), "BAG_SIZES": [128, 1024, 4096, None], "BAG_DRAWS": 3, "INFER_PRECISION": "fp32",
         "RUN_ARCHIVE_ARM": False, "first_existing": lambda *ps: next((p for p in ps if p and os.path.exists(p)), None)}
    M.update(g)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(nb5.CELL_GRID, "CELL_GRID", "exec"), M)          # defines the driver (flag False: no auto-run)
        out = M["run_grid_comparison"]()
    s = out["summary"]
    assert set(s) == {"provider_trident__vs__ours_uni_v1", "reproduced_clam__vs__ours_uni_v1", "reproduced_clam__vs__provider_trident"}
    assert s["provider_trident__vs__ours_uni_v1"]["n_slides"] == 4 and s["provider_trident__vs__ours_uni_v1"]["jaccard"]["median"] == 1.0
    assert s["reproduced_clam__vs__ours_uni_v1"]["n_slides"] == 2 and s["reproduced_clam__vs__ours_uni_v1"]["jaccard"]["median"] < 1.0
    assert os.path.exists(d / "out" / "grid_cache" / "ours_uni_v1_coords.npz") and os.path.exists(d / "out" / "grid_comparison_tcga426.json")
    assert out["per_slide"][0]["footprint_provider_trident"] == 512 and out["per_slide"][0]["origin_mod_footprint_reproduced_clam"] == [100, 100]
    # bag subsampling with two RetNet-like fold sets (5 folds each)
    ents = []
    for k in range(5):
        ents.append({"protocol": "v20_submitted", "seed": 42, "exp": "RetNet_bestHP", "agg": "RetNet", "fold": k, "encoder": "UNI2-h"})
    models = []
    for e in ents:
        m, hp = M["build_model"](e["exp"], 1536)
        models.append((e, m.eval(), 0.7))
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(nb5.CELL_STEP8.replace("if RUN_BAG:", "if False:"), "CELL_STEP8", "exec"), M)
        M["run_bag_subsampling"](models)
    bp = pd.read_csv(d / "bags" / "bag_probs__provider_trident_archive__DX.csv")
    # slide sizes 100 / 700 / 3000 / 5000; targets 128, 1024, 4096 (3 draws each unless capped -> 1) + full (1 draw)
    exp_bags = {ids[0]: 1 + 1 + 1 + 1, ids[1]: 3 + 1 + 1 + 1, ids[2]: 3 + 3 + 1 + 1, ids[3]: 3 + 3 + 3 + 1}
    got = bp[["slide_id", "target_n", "draw"]].drop_duplicates().groupby("slide_id").size().to_dict()
    assert got == exp_bags, (got, exp_bags)
    assert (bp.groupby(["slide_id", "target_n", "draw"]).size() == 5).all()
    capped = bp[(bp["slide_id"] == ids[0])]
    assert capped["capped"].astype(str).isin(["True"]).all() and (capped["n_used"] == 100).all()
    summ = pd.read_csv(d / "bags" / "summary__provider_trident_archive__DX.csv")
    assert set(summ["target_n"].astype(str)) == {"128", "1024", "4096", "full"} and (summ["n_slides"] == 4).all()
    assert summ["eisup_mean"].between(-1, 1).all()
    reprob = pd.read_csv(d / "bags" / "bag_probs__reproduced_clam_pipeline__DX.csv")
    assert reprob["slide_id"].nunique() == 2
    return f"grid driver: 3 pairs, cache npz, origin offsets; bags: per-slide bag counts {list(got.values())}, summaries per target size"


def t12_notebooks():
    out = {}
    for name, marks in (("R1_05_tcga_uni2h_archive_route.ipynb",
                         ["B20_feature_level.json", "B21_convention.json", "archive_provenance.json",
                          "checkpoint_reproduction.json", "grid_comparison_tcga426.json", "SLIDE_RANGE",
                          "provider_trident_archive", "reproduced_clam_pipeline", "CLAM_TR_Features/TCGA_PRAD/uni_20x",
                          "userdata.get('HF_TOKEN')", "CLAM_TR_Results/revision_R1/uni2h_features", "trident_archive",
                          "reproduced_clam", "ts_reproduced", "shutil.disk_usage", "Disclosed assumption (40x path)",
                          "highest median cosine", "zlib.crc32(slide_id.encode())"]),
                        ("R1_07_frozen_tumour_control.ipynb",
                         ["manifest.tsv", "paired_dx_vs_ts.csv", "'target_magnification': 20", "preprocessor.target_mag == 20",
                          "Primary Tumor", "Tissue Slide", "CLAM_TR_Features/TCGA_PRAD/uni_20x", "userdata.get('HF_TOKEN')",
                          "B20_feature_level.json"])):
        p = ROOT / "CLAM-master/final-code/09-nca-revision" / name
        text = p.read_text(encoding="utf-8")
        assert nb5.TOKEN_RE.search(text) is None, f"{name}: token pattern present"
        nb = json.loads(text)
        n_code = 0
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] == "code":
                compile("".join(c["source"]), f"{name}:{i}", "exec")
                n_code += 1
        for mk in marks:
            assert mk in text, f"{name}: missing {mk}"
        assert "TCGA_PRAD/UNI_features" not in text, f"{name}: uses the empty TCGA_PRAD/UNI_features folder"
        for bad in ("CLAM_TR_Features/UNI2h", "UNI2h_TCGA_", "B20_SPEED_TOLERANCE", "EXTRACT_VARIANT_OVERRIDE"):
            assert bad not in text, f"{name}: still contains {bad}"
        # spec invariant 1: every write target is under revision_R1 or the Colab local disk (CLAM_TR_Features is read only)
        for line in text.splitlines():
            if "CLAM_TR_Features" in line:
                assert "uni_20x" in line or "TCGA_PRAD" in line or "nothing is written" in line.lower() or \
                       "Nothing is written" in line or "invariant 1" in line, f"{name}: unexpected CLAM_TR_Features use: {line.strip()[:120]}"
        out[name] = f"{len(nb['cells'])} cells ({n_code} code)"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--no-real-data", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated test numbers, e.g. 10,11")
    a = ap.parse_args()
    scratch = a.scratch or tempfile.mkdtemp(prefix="a3_tests_")
    Path(scratch).mkdir(parents=True, exist_ok=True)
    print("scratch:", scratch)
    tests = [(1, "1 manifest filtering", t1_manifest_filtering, ()),
             (2, "2 B21 step computation", t2_b21_steps, ()),
             (3, "3 lattice Jaccard", t3_lattice_jaccard, ()),
             (4, "4 GDC query construction (no network)", t4_gdc_query, ()),
             (5, "5 h5 / pt readers + writer", t5_feature_io, (scratch,)),
             (6, "6 decoding / utils", t6_decoding_and_utils, (scratch,)),
             (7, "7 v20 models + inference engine", t7_models_and_inference, (scratch,)),
             (8, "8 R1_07 paired analysis", t8_paired, (scratch,)),
             (9, "9 vendored CLAM hashes", t9_vendor_hashes, ()),
             (10, "10 CLAM wrapper on PANDA 000920ad (real data)", t10_clam_wrapper_real, (scratch,)),
             (11, "11 reproduced-pipeline slide end to end (real data, stub encoder)", t11_reproduced_slide_real, (scratch,)),
             (12, "12 generated notebooks", t12_notebooks, ()),
             (13, "13 bag subsampling + grid driver (R1_05 steps 8 and 4)", t13_bags_and_grid, (scratch,))]
    only = {int(x) for x in a.only.split(",")} if a.only else None
    for num, name, fn, args in tests:
        if (only and num not in only) or (a.no_real_data and num in (10, 11)):
            continue
        run(name, fn, *args)
    n_fail = sum(1 for r in RESULTS if r[1] == "FAIL")
    print("\nSUMMARY:", {s: sum(1 for r in RESULTS if r[1] == s) for s in ("PASS", "FAIL", "SKIP")})
    json.dump([{"test": r[0], "status": r[1], "detail": r[2] if isinstance(r[2], str) else json.dumps(r[2]), "seconds": round(r[3], 1)}
               for r in RESULTS], open(Path(scratch) / "test_results.json", "w"), indent=1)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
