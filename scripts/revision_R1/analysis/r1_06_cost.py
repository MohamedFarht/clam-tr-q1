"""Analysis of the cost benchmark R1_06 (NCA major revision; Reviewer 2 comment 9 a-g, minor comment 15).

Phase 'analyse' (default): reads the benchmark outputs (benchmark.json, benchmark_table.csv) and the related files
(timing-probe report, the six nested-run run_info.json, the R1_01 per_fold_probs.csv for the exact TCGA bag
sizes), runs the gates, rebuilds every one of the 288 CSV rows from the per-slide raw records of benchmark.json,
classifies the provenance of each row, builds the cost results (medians with IQR, n) and writes
analysis/r1_06_results.json.

Phase 'fills': reads r1_06_results.json and the manuscript files, asserts that every span to be replaced occurs
exactly once, and writes analysis/fills_R1_06.md with every number formatted from the JSON (no hand-typed numbers).

No torch, no GPU, one process. Drive files are opened by name only (no folder listing).
IQR = 25th-75th percentile, numpy linear interpolation (as in bag_sizes.py). MiB/GiB = 2^20/2^30 bytes (GPU memory,
as reported by torch); MB/GB = 10^6/10^9 bytes (storage, as in the manuscript).

Usage: python -P r1_06_cost.py [analyse|fills]
"""
import csv
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
MS = os.path.join(REV, "manuscript")
DRIVE_RES = "G:/My Drive/CLAM_TR_Results/revision_R1"
BENCH_JSON = f"{DRIVE_RES}/benchmark/benchmark.json"
BENCH_CSV = f"{DRIVE_RES}/benchmark/benchmark_table.csv"
PROBE = f"{DRIVE_RES}/probe/probe_report.json"
RUN_INFO = {f"seed{s}/{e}": f"{DRIVE_RES}/seed{s}_nested/{e}/run_info.json" for s in (42, 43, 44) for e in ("UNI", "UNI2-h")}
R1_01_PROBS = f"{DRIVE_RES}/tcga_uni_all6/per_fold_probs.csv"
EXEC_NB = "G:/My Drive/Colab Notebooks/NCA_revision_R1/R1_06_cost_benchmark.ipynb"
BAG_SIZES = os.path.join(HERE, "bag_sizes.json")
OUT_JSON = os.path.join(HERE, "r1_06_results.json")
OUT_FILLS = os.path.join(HERE, "fills_R1_06.md")
# Named cached feature files whose modification dates bound the extraction dates (stat only, no listing)
FEATURE_FILES_DATED = {
    "PANDA UNI v1 (extraction slide 0ecca692)": "G:/My Drive/UNI_features/0ecca6926d339cd17e1c3bdb3a6bdc18.pt",
    "PANDA UNI v1 (extraction slide cec6d31b)": "G:/My Drive/UNI_features/cec6d31b042009cc924bffbe794b1da1.pt",
    "PANDA UNI v1 (aggregator slide 095d32f7)": "G:/My Drive/UNI_features/095d32f7716c9ff9892a7696d2325ea1.pt",
    "TCGA DX UNI v1 (largest bag, TCGA-J4-A67L)":
        "G:/My Drive/CLAM_TR_Features/TCGA_PRAD/uni_20x/TCGA-J4-A67L-01Z-00-DX1.4B2B89CD-B390-488F-AE3F-9E81E6D860AD.pt",
    "TCGA TS UNI v1 (TCGA-CH-5761)":
        "G:/My Drive/CLAM_TR_Features/TCGA_PRAD/uni_20x_benign/TCGA-CH-5761-11A-01-TS1.bf06da2a-34df-46d6-929f-fdccb3e40053.pt",
}
TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")

ENCS = ["UNI", "UNI2-h"]
ENC_DIM = {"UNI": 1024, "UNI2-h": 1536}
AGGS = ["ABMIL", "DualBranch", "SpatialMult", "SpatialAdd", "RetNet", "SpatialMultRetNet"]
TOPK_AGGS = AGGS[1:]
PRECS = ["fp32", "fp16_autocast"]
COHORTS = ["PANDA", "TCGA_DX_largest"]
# Parameter counts of the trained models as printed in the manuscript's architecture table (Table 2)
TABLE2_PARAMS = {"UNI": {"ABMIL": 790791, "DualBranch": 790791, "SpatialMult": 1839879, "SpatialAdd": 1839879,
                         "RetNet": 4204295, "SpatialMultRetNet": 4204295},
                 "UNI2-h": {"ABMIL": 1052935, "DualBranch": 1052935, "SpatialMult": 2102023, "SpatialAdd": 2102023,
                            "RetNet": 4466439, "SpatialMultRetNet": 4466439}}
MiB, GiB = 2 ** 20, 2 ** 30


# ---------------------------------------------------------------------------------------------------- helpers
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def summ(values):
    """n, median, IQR (25th-75th, linear), min, max, mean, SD (ddof 1) of a list of numbers."""
    x = np.asarray(values, dtype=float)
    assert x.size > 0 and np.all(np.isfinite(x)), "empty or non-finite input"
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"n": int(x.size), "median": float(med), "q1": float(q1), "q3": float(q3), "min": float(x.min()),
            "max": float(x.max()), "mean": float(x.mean()), "sd_ddof1": float(x.std(ddof=1)) if x.size > 1 else None}


def close(a, b, rel=1e-9, abs_=1e-12):
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def norm_int_str(s):
    """'2048', '2048.0', 2048 -> '2048'; '' / None -> ''."""
    if s is None:
        return ""
    s = str(s)
    if s == "" or s.lower() == "nan":
        return ""
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


GATES = {}


def gate(name, ok, detail, critical=True):
    GATES[name] = {"pass": bool(ok), "critical": critical, "detail": detail}
    flag = "PASS" if ok else ("FAIL" if critical else "WARN")
    print(f"[{flag}] {name}: {detail if isinstance(detail, str) else json.dumps(detail)[:300]}")


# ---------------------------------------------------------------------------------------------------- analyse
def rebuild_rows(B):
    """Rebuild the 288 rows of benchmark_table.csv from benchmark.json, in the notebook's order and with its
    definitions (R1_06 final cell). Returns a list of dicts with the CSV's columns."""
    rows = []

    def add(quantity, value, unit, encoder="", aggregator="", cohort="", precision="", batch_size="", statistic="",
            n="", notes=""):
        rows.append({"quantity": quantity, "encoder": encoder, "aggregator": aggregator, "cohort": cohort,
                     "precision": precision, "batch_size": norm_int_str(batch_size), "statistic": statistic,
                     "n": norm_int_str(n), "value": None if value is None else float(value), "unit": unit,
                     "notes": notes})

    P = B["params"]
    for enc, n in P["encoders"].items():
        add("encoder_parameters", n, "parameters", encoder=enc)
    for enc, d in P["aggregators"].items():
        for a, n in d.items():
            add("aggregator_parameters", n, "parameters", encoder=enc, aggregator=a, notes=f"input dimension {ENC_DIM[enc]}")
    TH = B["throughput"]
    for enc in ENC_DIM:
        r0 = next(r for r in TH if r["encoder"] == enc)
        add("encoder_weights_gpu_memory", r0["weights_gpu_mib"], "MiB", encoder=enc, notes="fp32 weights resident on the GPU")
    for r in TH:
        common = dict(encoder=r["encoder"], precision=r["precision"], batch_size=r["batch_size"])
        if r["oom"]:
            add("encoder_throughput", None, "patches/s", notes="out of memory", **common)
            continue
        add("encoder_throughput", r["n_patches"] / r["seconds"], "patches/s", n=r["n_patches"],
            notes="224x224 patches; includes host-to-device copy, GPU resize/normalisation and copy of features to CPU", **common)
        add("encoder_time_per_1k_patches", 1000 * r["seconds"] / r["n_patches"], "s", n=r["n_patches"], **common)
        add("encoder_peak_gpu_memory", r["peak_gpu_mib"], "MiB", n=r["n_patches"],
            notes="torch.cuda.max_memory_allocated, includes the weights", **common)
    E2E = B["end_to_end"]
    sids = []
    for r in E2E:
        if r["slide_id"] not in sids:
            sids.append(r["slide_id"])
    panda10 = f"PANDA ({len(sids)} slides)"
    for enc in [e for e in dict.fromkeys(r["encoder"] for r in E2E)]:
        g = [r for r in E2E if r["encoder"] == enc]
        common = dict(encoder=enc, cohort=panda10, precision="fp16_autocast", batch_size=B["settings"]["e2e_batch"],
                      statistic="median", n=len(g))
        add("extraction_time_per_slide", np.median([r["extract_s"] for r in g]), "s",
            notes="read + tile (project preprocessing, 20x) + encode; slide already on local disk", **common)
        add("extraction_encode_time_per_slide", np.median([r["encode_s"] for r in g]), "s", **common)
        add("extraction_time_per_1k_patches", np.median([r["extract_s_per_1k_patches"] for r in g]), "s", **common)
        add("encode_time_per_1k_patches", np.median([r["encode_s_per_1k_patches"] for r in g]), "s", **common)
        if enc == "UNI" and any("cos_to_cached_median" in r for r in g):
            cv = [r["cos_to_cached_median"] for r in g if r.get("cos_to_cached_median") is not None]
            add("reextracted_vs_cached_cosine", np.median(cv), "cosine", statistic="median over slides of per-slide median",
                n=len(cv), encoder=enc, cohort=panda10,
                notes="UNI v1 features re-extracted now (current revision) vs cached features, same tiling")
    g0 = []
    seen = set()
    for r in E2E:
        if r["slide_id"] not in seen:
            seen.add(r["slide_id"])
            g0.append(r)
    add("tile_time_per_slide", np.median([r["tile_s"] for r in g0]), "s", cohort=panda10, statistic="median", n=len(g0),
        notes="OpenSlide read + tissue segmentation + patch filtering; identical for both encoders")
    add("copy_time_per_slide", np.median([r["copy_s"] for r in g0]), "s", cohort=panda10, statistic="median", n=len(g0),
        notes="Google Drive to local disk; not included in the extraction time")
    add("patches_per_slide", np.median([r["n_patches"] for r in g0]), "patches", cohort=panda10, statistic="median",
        n=len(g0), notes="our tiling")
    RAW = B["aggregator_raw"]
    keys = []
    for r in RAW:
        k = (r["encoder"], r["cohort"], r["aggregator"], r["precision"])
        if k not in keys:
            keys.append(k)
    for k in keys:
        enc, cohort, a, prec = k
        g = [r for r in RAW if (r["encoder"], r["cohort"], r["aggregator"], r["precision"]) == k]
        note = B["aggregator_weights"][f"{enc}/{a}"]
        if any(r["synthetic_features"] for r in g):
            note = "synthetic 1536-d features with the UNI v1 TCGA bag sizes and coordinates (timing only); " + note
        common = dict(encoder=enc, aggregator=a, cohort=cohort, precision=prec, n=len(g))
        add("wsi_inference_time", np.median([r["ms"] for r in g]), "ms", statistic="median", notes=note, **common)
        add("wsi_inference_time", max(r["ms"] for r in g), "ms", statistic="max", notes=note, **common)
        add("wsi_activation_gpu_memory", np.median([r["peak_increment_mib"] for r in g]), "MiB", statistic="median",
            notes="peak during the forward minus memory allocated before it", **common)
        add("wsi_peak_gpu_memory", max(r["peak_total_mib"] for r in g), "MiB", statistic="max",
            notes="includes the six resident aggregators and the bag", **common)
    ec = []
    for r in RAW:
        k = (r["encoder"], r["cohort"])
        if k not in ec:
            ec.append(k)
    for enc, cohort in ec:
        seen, ns = set(), []
        for r in RAW:
            if r["encoder"] == enc and r["cohort"] == cohort and r["slide_id"] not in seen:
                seen.add(r["slide_id"])
                ns.append(r["n_patches"])
        add("patches_per_slide", np.median(ns), "patches", encoder=enc, cohort=cohort, statistic="median", n=len(ns),
            notes="provider tiling" if (enc == "UNI2-h" and cohort == "PANDA") else "our tiling")
    for enc in ENC_DIM:
        ext = [r for r in E2E if r["encoder"] == enc]
        rate = np.median([r["extract_s_per_1k_patches"] for r in ext])
        ext_med = np.median([r["extract_s"] for r in ext])
        for a in AGGS:
            pa = [r["ms"] for r in RAW if r["encoder"] == enc and r["aggregator"] == a and r["precision"] == "fp32"
                  and r["cohort"] == "PANDA"]
            add("total_inference_cost_per_slide", ext_med + np.median(pa) / 1000, "s", encoder=enc, aggregator=a,
                cohort="PANDA", precision="extraction fp16_autocast + aggregation fp32",
                statistic="median extraction (10 slides) + median aggregation (50 slides)", notes="measured; slide on local disk")
            tc = [r for r in RAW if r["encoder"] == enc and r["aggregator"] == a and r["precision"] == "fp32"
                  and r["cohort"] == "TCGA_DX_largest"]
            tot = [rate * r["n_patches"] / 1000 + r["ms"] / 1000 for r in tc]
            add("total_inference_cost_per_slide", float(np.median(tot)), "s", encoder=enc, aggregator=a,
                cohort="TCGA_DX_largest", precision="extraction fp16_autocast + aggregation fp32",
                statistic=f"median over the {len(tc)} largest bags", n=len(tc),
                notes="derived: PANDA-measured extraction rate x bag size + measured aggregation (lower bound, see notes)")
    for enc, v in B["bytes_per_patch"].items():
        add("storage_bytes_per_patch", v["total_bytes"], "bytes", encoder=enc,
            notes=f"{v['feature_dim']} x {v['feature_dtype']} features + coordinates; {v['container']}")
    for name, v in B["storage"].items():
        add("storage_cache_total", v["total_bytes"], "bytes", cohort=name, n=v["n_files"], notes=v["path"])
        add("storage_per_slide", v["median_bytes_per_slide"], "bytes", cohort=name, statistic="median", n=v["n_files"])
    T = B["tcga_bag_sizes"]
    add("tcga_patches_per_slide", T["median_dx"], "patches", encoder="UNI", cohort="TCGA DX", statistic="median", notes=T["source"])
    add("tcga_patches_per_slide", T["median_ts"], "patches", encoder="UNI", cohort="TCGA TS", statistic="median", notes=T["source"])
    for k, v in B["reference_values"].items():
        add(k, v["value"], v["unit"], statistic="reference (not measured here)", notes=v["source"])
    return rows


def provenance(row):
    """Provenance class of one CSV row, whether it can enter the manuscript table, and a footnote if needed."""
    q, cohort, stat, notes = row["quantity"], row["cohort"], row["statistic"], row["notes"]
    if q in ("tcga_uni2h_provider_archive_bytes", "tcga_dx_streaming_extraction_min_per_slide"):
        return ("reference value, not measured in the benchmark session", False,
                "documented elsewhere; for footnotes only" if q == "tcga_uni2h_provider_archive_bytes"
                else "exclude: different GPU (not logged), includes the GDC download, four parallel workers")
    if q.startswith("storage_") and "empty on" in cohort:
        return ("void: the folder is empty, not a measurement", False, "exclude")
    if q in ("encoder_parameters", "aggregator_parameters"):
        return ("count from the model definitions loaded in the session", True, "")
    if q == "storage_bytes_per_patch":
        return ("computed from the stored tensors' dtype and shape (one file per pipeline)", True, "")
    if q in ("storage_cache_total", "storage_per_slide"):
        return ("measured: sum / median of file sizes", True,
                "UNI2-h PANDA folder holds 10,615 provider files (all PANDA slides), not only the 9,128-slide cohort"
                if "UNI2-h" in cohort else "")
    if q == "tcga_patches_per_slide":
        return ("exact count copied from the R1_01 output (not measured in this session)", True, "")
    if q == "patches_per_slide":
        return ("count", True, "")
    if q == "total_inference_cost_per_slide":
        if cohort == "PANDA":
            return ("computed: median extraction (10 slides) + median aggregation (50 slides); different slide sets", True,
                    "sum of medians of two measured components")
        return ("computed extrapolation: PANDA extraction rate x TCGA bag size + measured aggregation", False,
                "extrapolation; the 'lower bound' qualifier is not established by the benchmark")
    if q.startswith("wsi_") and "synthetic" in notes:
        return ("measured on the GPU with synthetic inputs (timing and memory only)", True, "synthetic 1536-d features")
    if q in ("encoder_throughput", "encoder_time_per_1k_patches", "encoder_peak_gpu_memory", "encoder_weights_gpu_memory",
             "extraction_time_per_slide", "extraction_encode_time_per_slide", "extraction_time_per_1k_patches",
             "encode_time_per_1k_patches", "wsi_inference_time", "wsi_activation_gpu_memory", "wsi_peak_gpu_memory",
             "reextracted_vs_cached_cosine"):
        return ("measured on the GPU in the benchmark session", True,
                "peak with all six aggregators and the bag resident (not per aggregator)" if q == "wsi_peak_gpu_memory" else "")
    if q in ("tile_time_per_slide", "copy_time_per_slide"):
        return ("measured on the CPU / disk in the benchmark session", q == "tile_time_per_slide",
                "" if q == "tile_time_per_slide" else "Drive-to-local copy; excluded from extraction time; one 67.6 s outlier")
    return ("UNCLASSIFIED", False, "")


def analyse():
    t_start = datetime.now(timezone.utc).isoformat(timespec="seconds")
    raw_json = open(BENCH_JSON, encoding="utf-8").read()
    raw_csv = open(BENCH_CSV, encoding="utf-8").read()
    B = json.loads(raw_json)
    csv_rows = list(csv.DictReader(raw_csv.splitlines()))
    inputs = {"benchmark.json": {"path": BENCH_JSON, "bytes": len(raw_json.encode("utf-8")), "sha256": sha256_file(BENCH_JSON)},
              "benchmark_table.csv": {"path": BENCH_CSV, "bytes": len(raw_csv.encode("utf-8")), "sha256": sha256_file(BENCH_CSV),
                                      "rows": len(csv_rows)}}

    # ---- G0: no secrets in the inputs
    gate("G0_no_token_in_outputs", not TOKEN_RE.search(raw_json) and not TOKEN_RE.search(raw_csv),
         "no hf_ token pattern in benchmark.json / benchmark_table.csv")

    # ---- G1: hardware, single session, versions
    env = B["env"]
    t0 = datetime.fromisoformat(env["started"])
    t1 = datetime.fromisoformat(env["finished"])
    gate("G1_gpu_single_session", env["gpu_name"] == "NVIDIA L4" and env["nvidia_smi_name"] == "NVIDIA L4" and t1 > t0,
         {"gpu": env["gpu_name"], "gpu_total_memory_gib": env["gpu_total_memory_gib"], "driver": env["nvidia_driver"],
          "cuda_runtime": env["cuda_runtime"], "cudnn": env["cudnn"], "torch": env["torch"], "timm": env["timm"],
          "started": env["started"], "finished": env["finished"], "minutes": round((t1 - t0).total_seconds() / 60, 2),
          "matmul_allow_tf32": env["matmul_allow_tf32"], "cudnn_allow_tf32": env["cudnn_allow_tf32"]})
    # GPU of the seed runs and of the timing probe (same type?)
    run_gpus = {}
    for k, p in RUN_INFO.items():
        ri = json.load(open(p, encoding="utf-8"))
        run_gpus[k] = {"gpu_name": ri.get("gpu_name"), "status": ri.get("status"),
                       "torch": ri.get("versions", {}).get("torch"), "sessions_gpus": sorted({s.get("gpu_name") for s in ri.get("sessions", [])})}
    probe = json.load(open(PROBE, encoding="utf-8"))
    all_l4 = sorted(k for k, v in run_gpus.items() if v["sessions_gpus"] == [env["gpu_name"]])
    not_l4 = {k: v["sessions_gpus"] for k, v in run_gpus.items() if v["sessions_gpus"] != [env["gpu_name"]]}
    # informational (training runs, not the benchmark): the benchmark itself ran on one GPU in one session (G1)
    gate("G1b_same_gpu_type_as_seed_runs", not not_l4 and probe["gpu"] == env["gpu_name"],
         {"nested_runs_all_sessions_on_benchmark_gpu": all_l4, "nested_runs_with_other_gpus": not_l4,
          "probe_gpu": probe["gpu"], "nested_runs": run_gpus}, critical=False)

    # ---- G2: aggregator weights are the trained checkpoints (no random initialisation)
    gate("G2_checkpoints_not_random", all(v == "seed-42 checkpoint, fold 0, best epoch" for v in B["aggregator_weights"].values())
         and len(B["aggregator_weights"]) == 12, "all 12 aggregators: seed-42 checkpoint, fold 0, best epoch")

    # ---- G3: parameter counts = Table 2
    pa = B["params"]["aggregators"]
    gate("G3_aggregator_params_equal_table2", pa == TABLE2_PARAMS, pa)
    pe = B["params"]["encoders"]
    enc_w = {}
    for enc in ENCS:
        r0 = next(r for r in B["throughput"] if r["encoder"] == enc)
        enc_w[enc] = {"params": pe[enc], "fp32_param_mib": pe[enc] * 4 / MiB, "measured_weights_gpu_mib": r0["weights_gpu_mib"],
                      "measured_minus_params_mib": r0["weights_gpu_mib"] - pe[enc] * 4 / MiB}
    gate("G3b_encoder_weight_memory_vs_params", all(0 <= v["measured_minus_params_mib"] < 32 for v in enc_w.values()),
         {k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in enc_w.items()})

    # ---- G4: throughput runs
    TH = B["throughput"]
    ok = len(TH) == 8 and all((not r["oom"]) and r["n_patches"] == B["settings"]["n_timed_patches"] for r in TH)
    ok = ok and all(close(r["patches_per_s"], r["n_patches"] / r["seconds"]) and
                    close(r["s_per_1k_patches"], 1000 * r["seconds"] / r["n_patches"]) for r in TH)
    gate("G4_throughput_runs", ok, "8 runs (2 encoders x batch 64/128 x fp32/fp16 autocast), 2,048 patches each, no OOM, rates recomputed")

    # ---- G5: extraction slides and end-to-end records
    XS = B["extraction_slides"]
    E2E = B["end_to_end"]
    ok = len(XS) == 10 and all(s["same_tiling_as_cache"] is True and s["n_patches"] == s["n_patches_cache"] and s["level"] == 0
                               and s["read_size"] == 256 and s["objective_power"] == 20.0 for s in XS)
    gate("G5_extraction_slides_same_tiling", ok, "10 PANDA slides; tiling identical to the cached UNI v1 features (same "
         "coordinates and patch count); level 0, 256-pixel reads, 20x objective")
    by_enc = {enc: {r["slide_id"]: r for r in E2E if r["encoder"] == enc} for enc in ENCS}
    xs_ids = {s["slide_id"] for s in XS}
    ok = all(set(by_enc[enc]) == xs_ids for enc in ENCS) and len(E2E) == 20
    for enc in ENCS:
        for sid, r in by_enc[enc].items():
            s = next(x for x in XS if x["slide_id"] == sid)
            ok = ok and close(r["tile_s"], s["tile_s"]) and close(r["extract_s"], r["tile_s"] + r["encode_s"]) \
                and r["n_patches"] == s["n_patches"] \
                and close(r["extract_s_per_1k_patches"], 1000 * r["extract_s"] / r["n_patches"]) \
                and close(r["encode_s_per_1k_patches"], 1000 * r["encode_s"] / r["n_patches"]) \
                and r["feature_dim"] == ENC_DIM[enc]
    gate("G5b_end_to_end_consistency", ok, "20 records = the same 10 slides x 2 encoders; extract_s = tile_s + encode_s "
         "(tile_s shared); per-1k rates and feature dims recomputed")

    # ---- G6: aggregator raw records
    RAW = B["aggregator_raw"]
    slides = B["aggregator_slides"]
    ok = len(RAW) == 2 * (50 + 20) * 6 * 2
    detail = {}
    for enc in ENCS:
        for cohort in COHORTS:
            for a in AGGS:
                for prec in PRECS:
                    g = [r for r in RAW if (r["encoder"], r["cohort"], r["aggregator"], r["precision"]) == (enc, cohort, a, prec)]
                    ids = [r["slide_id"] for r in g]
                    ok = ok and len(g) == (50 if cohort == "PANDA" else 20) and sorted(ids) == sorted(slides[cohort]) \
                        and len(set(ids)) == len(ids)
                    ok = ok and all(np.isfinite(r["ms"]) and r["ms"] > 0 and np.isfinite(r["peak_increment_mib"])
                                    and r["peak_increment_mib"] >= 0 and r["peak_total_mib"] > r["peak_increment_mib"] for r in g)
                    ok = ok and all(r["synthetic_features"] == (enc == "UNI2-h" and cohort == "TCGA_DX_largest") for r in g)
    # identical TCGA bag sizes for the synthetic UNI2-h bags and the UNI v1 bags
    n_uni = {r["slide_id"]: r["n_patches"] for r in RAW if r["encoder"] == "UNI" and r["cohort"] == "TCGA_DX_largest"}
    n_u2 = {r["slide_id"]: r["n_patches"] for r in RAW if r["encoder"] == "UNI2-h" and r["cohort"] == "TCGA_DX_largest"}
    ok = ok and n_uni == n_u2
    # n_patches constant per (encoder, cohort, slide) across aggregators and precisions
    for enc in ENCS:
        for cohort in COHORTS:
            d = {}
            for r in RAW:
                if r["encoder"] == enc and r["cohort"] == cohort:
                    d.setdefault(r["slide_id"], set()).add(r["n_patches"])
            ok = ok and all(len(v) == 1 for v in d.values())
    gate("G6_aggregator_records", ok, "1,680 records = 2 encoders x (50 PANDA + 20 TCGA) slides x 6 aggregators x 2 "
         "precisions; identical slide sets for all aggregators and both encoders; all finite; synthetic features exactly "
         "for UNI2-h on TCGA-PRAD with the UNI v1 bag sizes")
    overlap = sorted(xs_ids & set(slides["PANDA"]))
    detail["extraction_vs_aggregation_slide_overlap"] = overlap

    # ---- G7: the 20 TCGA bags are the 20 largest (exact counts from R1_01) and the TCGA medians
    n_r101 = {}
    with open(R1_01_PROBS, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["slide_id"], r["cohort"])
            n = int(float(r["n_patches"]))
            assert n_r101.get(key, n) == n, key
            n_r101[key] = n
    dx = {s: n for (s, c), n in n_r101.items() if c == "cancer"}
    ts = {s: n for (s, c), n in n_r101.items() if c == "benign"}
    top = sorted(dx.items(), key=lambda kv: -kv[1])
    top20 = {s for s, _ in top[:20]}
    ok = len(dx) == 426 and len(ts) == 118 and top20 == set(slides["TCGA_DX_largest"]) and top[19][1] > top[20][1] \
        and all(dx[s] == n_uni[s] for s in n_uni)
    ok = ok and close(float(np.median(list(dx.values()))), B["tcga_bag_sizes"]["median_dx"]) \
        and close(float(np.median(list(ts.values()))), B["tcga_bag_sizes"]["median_ts"])
    bag = json.load(open(BAG_SIZES, encoding="utf-8"))["rows"]
    ok = ok and close(bag["tcga_dx_uni1_ours"]["median"], B["tcga_bag_sizes"]["median_dx"]) \
        and close(bag["tcga_ts_uni1_ours"]["median"], B["tcga_bag_sizes"]["median_ts"]) and max(dx.values()) == bag["tcga_dx_uni1_ours"]["max"]
    gate("G7_tcga_largest_and_medians", ok, {"n_dx": len(dx), "n_ts": len(ts), "20th_largest": top[19][1], "21st_largest": top[20][1],
                                             "largest": top[0][1], "median_dx": float(np.median(list(dx.values()))),
                                             "median_ts": float(np.median(list(ts.values())))})

    # ---- G8: rebuild all 288 rows and compare with the CSV
    rebuilt = rebuild_rows(B)
    mism = []
    assert len(rebuilt) == len(csv_rows), (len(rebuilt), len(csv_rows))
    audit = []
    for i, (rb, cr) in enumerate(zip(rebuilt, csv_rows)):
        same_keys = all(norm_int_str(cr[k]) == norm_int_str(rb[k]) if k in ("batch_size", "n") else cr[k] == rb[k]
                        for k in ("quantity", "encoder", "aggregator", "cohort", "precision", "batch_size", "statistic", "n", "unit", "notes"))
        cv = None if cr["value"] == "" else float(cr["value"])
        same_val = close(cv, rb["value"])
        if not (same_keys and same_val):
            mism.append({"row": i + 2, "csv": cr, "rebuilt": rb})
        prov, include, foot = provenance(cr)
        audit.append({"csv_line": i + 2, "quantity": cr["quantity"], "encoder": cr["encoder"], "aggregator": cr["aggregator"],
                      "cohort": cr["cohort"], "precision": cr["precision"], "batch_size": cr["batch_size"],
                      "statistic": cr["statistic"], "n": cr["n"], "unit": cr["unit"], "csv_value": cv,
                      "rebuilt_value": rb["value"], "match": same_keys and same_val, "provenance": prov,
                      "usable_in_table": include, "footnote": foot})
    gate("G8_all_rows_rebuilt_from_raw", not mism, f"{len(rebuilt) - len(mism)}/{len(rebuilt)} CSV rows reproduced from the "
         f"per-slide records (keys exact, values rel. tol. 1e-9)" + (f"; mismatches: {mism[:3]}" if mism else ""))
    unclassified = [a for a in audit if a["provenance"] == "UNCLASSIFIED"]
    gate("G9_every_row_classified", not unclassified, f"{len(audit) - len(unclassified)}/{len(audit)} rows classified")

    # ---- G10: units consistent per quantity
    units = {}
    for a in audit:
        units.setdefault(a["quantity"], set()).add(a["unit"])
    gate("G10_units_consistent", all(len(v) == 1 for v in units.values()), {k: sorted(v) for k, v in units.items()})

    # ---- G11: re-extracted UNI v1 features reproduce the cache
    cos_med = [r["cos_to_cached_median"] for r in E2E if r["encoder"] == "UNI"]
    cos_min = [r["cos_to_cached_min"] for r in E2E if r["encoder"] == "UNI"]
    mad = [r["max_abs_diff_to_cached"] for r in E2E if r["encoder"] == "UNI"]
    gate("G11_reextraction_reproduces_cache", len(cos_med) == 10 and min(cos_min) > 0.99999,
         {"n_slides": len(cos_med), "median_of_per_slide_median": float(np.median(cos_med)), "min_of_per_slide_min": min(cos_min),
          "max_abs_diff_max": max(mad)})

    # ---- G12: storage cross-checks (bytes per patch x bag size ~ file size)
    st = B["storage"]
    bpp = B["bytes_per_patch"]
    chk = {"PANDA UNI v1 median file / bytes per patch": st["PANDA UNI v1 (.pt, ours)"]["median_bytes_per_slide"] / bpp["UNI"]["total_bytes"],
           "PANDA UNI v1 median bag (bag_sizes.json, 9,128)": bag["panda_uni1_ours_full"]["median"],
           "TCGA DX median file / bytes per patch": st["TCGA DX UNI v1 (.pt, ours)"]["median_bytes_per_slide"] / bpp["UNI"]["total_bytes"],
           "TCGA DX median bag": bag["tcga_dx_uni1_ours"]["median"],
           "TCGA TS median file / bytes per patch": st["TCGA TS UNI v1 (.pt, ours)"]["median_bytes_per_slide"] / bpp["UNI"]["total_bytes"],
           "TCGA TS median bag": bag["tcga_ts_uni1_ours"]["median"],
           "PANDA UNI2-h median file / bytes per patch (10,615 files)": st["PANDA UNI2-h (.h5, provider)"]["median_bytes_per_slide"] / bpp["UNI2-h"]["total_bytes"],
           "PANDA UNI2-h median bag (9,128 cohort)": bag["panda_uni2h_provider_full"]["median"],
           "probe: UNI2-h PANDA cache, 9,128-slide subset (GB, rounded at source)": probe["measured_feature_cache_gb"]["UNI_PANDA_Features_h5_subset9128"],
           "probe: UNI v1 PANDA cache (GB, rounded at source)": probe["measured_feature_cache_gb"]["UNI_features_pt"]}
    ok = abs(chk["PANDA UNI v1 median file / bytes per patch"] - chk["PANDA UNI v1 median bag (bag_sizes.json, 9,128)"]) < 2 \
        and abs(chk["TCGA DX median file / bytes per patch"] - chk["TCGA DX median bag"]) < 2 \
        and abs(chk["TCGA TS median file / bytes per patch"] - chk["TCGA TS median bag"]) < 2 \
        and st["PANDA UNI v1 (.pt, ours)"]["n_files"] == 9128 and st["TCGA DX UNI v1 (.pt, ours)"]["n_files"] == 426 \
        and st["TCGA TS UNI v1 (.pt, ours)"]["n_files"] == 118 \
        and abs(st["PANDA UNI v1 (.pt, ours)"]["total_bytes"] / 1e9 - chk["probe: UNI v1 PANDA cache (GB, rounded at source)"]) < 0.06
    gate("G12_storage_consistent_with_bag_sizes", ok, {k: round(v, 2) for k, v in chk.items()})

    # ---- G13: extraction dates of sampled cached features vs the UNI repository's last change
    dated = {}
    for k, p in FEATURE_FILES_DATED.items():
        stt = os.stat(p)
        dated[k] = {"path": p, "bytes": stt.st_size,
                    "mtime_utc": datetime.fromtimestamp(stt.st_mtime, timezone.utc).isoformat(timespec="seconds")}
    hf = B["hugging_face"]
    uni_last = datetime.fromisoformat(hf["UNI"]["last_modified"])
    gate("G13_uni_repo_unchanged_since_before_extraction",
         all(datetime.fromisoformat(v["mtime_utc"]) > uni_last for v in dated.values()),
         {"UNI_repo_last_modified": hf["UNI"]["last_modified"], "sampled_feature_files": {k: v["mtime_utc"] for k, v in dated.items()},
          "note": "5 named files sampled; the folders were not listed"})

    # ------------------------------------------------------------------------------------------------ cost results
    C = {}
    # (1) encoders
    C["encoders"] = {}
    for enc in ENCS:
        th = {f"{r['precision']}_b{r['batch_size']}": {"patches_per_s": r["patches_per_s"], "s_per_1k_patches": r["s_per_1k_patches"],
                                                       "peak_gpu_mib": r["peak_gpu_mib"], "peak_gpu_gib": r["peak_gpu_mib"] / 1024,
                                                       "n_patches": r["n_patches"], "seconds": r["seconds"]}
              for r in TH if r["encoder"] == enc}
        C["encoders"][enc] = {
            "architecture": "ViT-L/16" if enc == "UNI" else "ViT-H/14",
            "params": pe[enc], "params_million": pe[enc] / 1e6,
            "weights_gpu_mib": enc_w[enc]["measured_weights_gpu_mib"], "weights_gpu_gib": enc_w[enc]["measured_weights_gpu_mib"] / 1024,
            "fp32_param_mib": enc_w[enc]["fp32_param_mib"], "throughput": th,
            "fp16_speedup_vs_fp32": {f"b{b}": th[f"fp16_autocast_b{b}"]["patches_per_s"] / th[f"fp32_b{b}"]["patches_per_s"] for b in (64, 128)}}
    C["encoder_ratios_uni2h_over_uni"] = {
        "params": pe["UNI2-h"] / pe["UNI"],
        "weights_gpu": enc_w["UNI2-h"]["measured_weights_gpu_mib"] / enc_w["UNI"]["measured_weights_gpu_mib"],
        **{f"s_per_1k_{k}": C["encoders"]["UNI2-h"]["throughput"][k]["s_per_1k_patches"] / C["encoders"]["UNI"]["throughput"][k]["s_per_1k_patches"]
           for k in C["encoders"]["UNI"]["throughput"]},
        **{f"peak_gpu_{k}": C["encoders"]["UNI2-h"]["throughput"][k]["peak_gpu_mib"] / C["encoders"]["UNI"]["throughput"][k]["peak_gpu_mib"]
           for k in C["encoders"]["UNI"]["throughput"]}}
    # (2) extraction per slide (10 PANDA slides, fp16 autocast, batch 256)
    X = {"slides": sorted(xs_ids), "n_slides": len(xs_ids), "precision": "fp16_autocast", "batch_size": B["settings"]["e2e_batch"],
         "n_patches": summ([s["n_patches"] for s in XS]), "tile_s": summ([s["tile_s"] for s in XS]),
         "copy_s_excluded": summ([s["copy_s"] for s in XS]), "slide_bytes": summ([s["slide_bytes"] for s in XS])}
    for enc in ENCS:
        g = [by_enc[enc][s] for s in sorted(xs_ids)]
        X[enc] = {"extract_s": summ([r["extract_s"] for r in g]), "encode_s": summ([r["encode_s"] for r in g]),
                  "extract_s_per_1k": summ([r["extract_s_per_1k_patches"] for r in g]),
                  "encode_s_per_1k": summ([r["encode_s_per_1k_patches"] for r in g]),
                  "encode_share_of_extract": summ([r["encode_s"] / r["extract_s"] for r in g])}
    X["paired_ratio_uni2h_over_uni"] = {
        "encode_s": summ([by_enc["UNI2-h"][s]["encode_s"] / by_enc["UNI"][s]["encode_s"] for s in sorted(xs_ids)]),
        "extract_s": summ([by_enc["UNI2-h"][s]["extract_s"] / by_enc["UNI"][s]["extract_s"] for s in sorted(xs_ids)])}
    nx = np.array([s["n_patches"] for s in XS], dtype=float)
    ty = np.array([s["tile_s"] for s in XS], dtype=float)
    slope, intercept = np.polyfit(nx, ty, 1)
    X["tile_time_vs_patches_ols"] = {"intercept_s": float(intercept), "slope_ms_per_patch": float(slope * 1000),
                                     "pearson_r": float(np.corrcoef(nx, ty)[0, 1]),
                                     "note": "small intercept: the per-patch rate is not inflated by a per-slide fixed cost"}
    X["reextraction_vs_cache"] = {"median_of_per_slide_median_cosine": float(np.median(cos_med)), "per_slide_median_cosine": summ(cos_med),
                                  "min_of_per_slide_min_cosine": float(min(cos_min)), "max_abs_diff_max": float(max(mad)),
                                  "n_slides": len(cos_med)}
    X["overlap_with_aggregation_slides"] = overlap
    C["extraction"] = X
    # (3) aggregation per slide
    A = {}
    for enc in ENCS:
        A[enc] = {}
        for cohort in COHORTS:
            A[enc][cohort] = {}
            ids_n = {}
            for r in RAW:
                if r["encoder"] == enc and r["cohort"] == cohort:
                    ids_n[r["slide_id"]] = r["n_patches"]
            A[enc][cohort]["n_patches"] = summ(list(ids_n.values()))
            A[enc][cohort]["synthetic_features"] = enc == "UNI2-h" and cohort == "TCGA_DX_largest"
            for prec in PRECS:
                A[enc][cohort][prec] = {}
                for a in AGGS:
                    g = [r for r in RAW if (r["encoder"], r["cohort"], r["aggregator"], r["precision"]) == (enc, cohort, a, prec)]
                    imax = int(np.argmax([r["peak_total_mib"] for r in g]))
                    A[enc][cohort][prec][a] = {"ms": summ([r["ms"] for r in g]),
                                               "activation_mib": summ([r["peak_increment_mib"] for r in g]),
                                               "peak_total_mib_max": g[imax]["peak_total_mib"],
                                               "peak_total_at_n_patches": g[imax]["n_patches"]}
                meds = {a: A[enc][cohort][prec][a]["ms"]["median"] for a in AGGS}
                A[enc][cohort][prec]["_range_of_medians_ms"] = {"min": min(meds.values()), "max": max(meds.values()),
                                                               "argmin": min(meds, key=meds.get), "argmax": max(meds, key=meds.get)}
                A[enc][cohort][prec]["_max_ms_any_aggregator"] = max(A[enc][cohort][prec][a]["ms"]["max"] for a in AGGS)
                A[enc][cohort][prec]["_peak_total_mib_max_any_aggregator"] = max(A[enc][cohort][prec][a]["peak_total_mib_max"] for a in AGGS)
                A[enc][cohort][prec]["_activation_mib_max_any_aggregator"] = max(A[enc][cohort][prec][a]["activation_mib"]["max"] for a in AGGS)
            # identical activation per slide across the five top-K configurations?
            same = 0
            per = {}
            for r in RAW:
                if r["encoder"] == enc and r["cohort"] == cohort and r["precision"] == "fp32" and r["aggregator"] in TOPK_AGGS:
                    per.setdefault(r["slide_id"], set()).add(r["peak_increment_mib"])
            same = sum(1 for v in per.values() if len(v) == 1)
            A[enc][cohort]["fp32_slides_with_identical_activation_across_topK"] = {"n_identical": same, "n_slides": len(per)}
        A[enc]["six_aggregator_weights_fp32_mib"] = sum(pa[enc].values()) * 4 / MiB
        A[enc]["aggregator_weights_fp32_mib"] = {a: pa[enc][a] * 4 / MiB for a in AGGS}
    C["aggregation"] = A
    # (4) total inference time per slide
    T = {"PANDA": {}, "TCGA_DX_largest_extrapolated": {}, "TCGA_median_bag_extrapolated": {}}
    for enc in ENCS:
        ext_med = X[enc]["extract_s"]["median"]
        rate = X[enc]["extract_s_per_1k"]["median"]
        T["PANDA"][enc] = {}
        for a in AGGS:
            agg_med_s = A[enc]["PANDA"]["fp32"][a]["ms"]["median"] / 1000
            T["PANDA"][enc][a] = {"total_s": ext_med + agg_med_s, "extraction_s": ext_med, "aggregation_s": agg_med_s,
                                  "aggregation_share": agg_med_s / (ext_med + agg_med_s)}
        tots = [T["PANDA"][enc][a]["total_s"] for a in AGGS]
        T["PANDA"][enc]["_range_total_s"] = {"min": min(tots), "max": max(tots)}
        T["PANDA"][enc]["_max_aggregation_share"] = max(T["PANDA"][enc][a]["aggregation_share"] for a in AGGS)
        T["TCGA_DX_largest_extrapolated"][enc] = {}
        for a in AGGS:
            tc = [r for r in RAW if r["encoder"] == enc and r["aggregator"] == a and r["precision"] == "fp32" and r["cohort"] == "TCGA_DX_largest"]
            tot = [rate * r["n_patches"] / 1000 + r["ms"] / 1000 for r in tc]
            T["TCGA_DX_largest_extrapolated"][enc][a] = summ(tot)
        T["TCGA_median_bag_extrapolated"][enc] = {
            "rate_s_per_1k_patches": rate,
            "dx_median_patches": B["tcga_bag_sizes"]["median_dx"], "dx_extraction_s": rate * B["tcga_bag_sizes"]["median_dx"] / 1000,
            "ts_median_patches": B["tcga_bag_sizes"]["median_ts"], "ts_extraction_s": rate * B["tcga_bag_sizes"]["median_ts"] / 1000,
            "largest_dx_patches": top[0][1], "largest_dx_extraction_s": rate * top[0][1] / 1000,
            "note": "extrapolation of the PANDA per-patch rate (UNI v1 bag sizes for both encoders); TCGA-PRAD regions are "
                    "read at 40x as 512-pixel regions and resized, which the PANDA rate does not include"}
    T["uni_retnet_vs_uni2h_abmil_panda"] = {
        "uni_retnet_s": T["PANDA"]["UNI"]["RetNet"]["total_s"], "uni2h_abmil_s": T["PANDA"]["UNI2-h"]["ABMIL"]["total_s"],
        "ratio": T["PANDA"]["UNI"]["RetNet"]["total_s"] / T["PANDA"]["UNI2-h"]["ABMIL"]["total_s"],
        "note": "UNI2-h measured on our tiling (encoder cost); the paper's UNI2-h PANDA features come from the provider pipeline"}
    C["total_per_slide"] = T
    # (5) storage
    S = {"bytes_per_patch": {enc: bpp[enc] for enc in ENCS},
         "bytes_per_patch_ratio_uni2h_over_uni": bpp["UNI2-h"]["total_bytes"] / bpp["UNI"]["total_bytes"], "caches": {}}
    for name, v in st.items():
        if v["n_files"] == 0:
            continue
        S["caches"][name] = {"n_files": v["n_files"], "total_bytes": v["total_bytes"], "total_gb": v["total_bytes"] / 1e9,
                             "median_bytes_per_slide": v["median_bytes_per_slide"], "median_mb_per_slide": v["median_bytes_per_slide"] / 1e6,
                             "mean_mb_per_slide": v["mean_bytes_per_slide"] / 1e6, "path": v["path"]}
    S["probe_cross_reference"] = {"UNI2-h PANDA 9,128-slide subset GB (timing probe, rounded at source)":
                                  probe["measured_feature_cache_gb"]["UNI_PANDA_Features_h5_subset9128"],
                                  "UNI v1 PANDA GB (timing probe, rounded at source)": probe["measured_feature_cache_gb"]["UNI_features_pt"]}
    S["reference_not_measured"] = {"tcga_uni2h_provider_archive_gb": B["reference_values"]["tcga_uni2h_provider_archive_bytes"]["value"] / 1e9,
                                   "source": B["reference_values"]["tcga_uni2h_provider_archive_bytes"]["source"]}
    C["storage"] = S
    # (6) versions recorded by the benchmark
    V = {"gpu": env["gpu_name"], "gpu_total_memory_gib": env["gpu_total_memory_gib"], "nvidia_driver": env["nvidia_driver"],
         "cuda_runtime": env["cuda_runtime"], "cudnn": env["cudnn"], "torch": env["torch"], "timm": env["timm"],
         "huggingface_hub": env["huggingface_hub"], "python": env["python"], "numpy": env["numpy"], "h5py": env["h5py"],
         "openslide_python": env["openslide_python"], "openslide_library": env["openslide_library"], "opencv": env["opencv"],
         "matmul_allow_tf32": env["matmul_allow_tf32"], "cudnn_allow_tf32": env["cudnn_allow_tf32"],
         "session_started_utc": env["started"], "session_finished_utc": env["finished"],
         "hugging_face": {enc: {"repo": hf[enc]["repo"], "default_revision_sha": hf[enc]["default_revision_sha"],
                                "last_modified": hf[enc]["last_modified"], "queried": hf[enc]["queried"]} for enc in ENCS},
         "weight_files": {enc: [{k: f[k] for k in ("file", "bytes", "snapshot_commit", "sha256")} for f in B["weights"][enc]] for enc in ENCS},
         "uni_file_loaded_by_extraction_wrapper": {k: B["weights"]["UNI_file_loaded_by_extraction_wrapper"][k]
                                                    for k in ("snapshot_commit", "bytes", "sha256")},
         "uni2h_timm_kwargs": B["settings"]["uni2h_timm_kwargs"],
         "sampled_feature_file_dates_utc": {k: v["mtime_utc"] for k, v in dated.items()},
         "original_extraction_environment_timm": "not recorded (no version output in the extraction notebook)"}
    assert V["weight_files"]["UNI"][0]["sha256"] == V["uni_file_loaded_by_extraction_wrapper"]["sha256"]
    assert V["weight_files"]["UNI"][0]["snapshot_commit"] == hf["UNI"]["default_revision_sha"]
    assert V["weight_files"]["UNI2-h"][0]["snapshot_commit"] == hf["UNI2-h"]["default_revision_sha"]
    C["versions"] = V
    C["settings"] = {k: B["settings"][k] for k in ("seed", "n_extract_slides", "n_panda_aggregator_slides", "n_tcga_largest",
                                                  "throughput_batches", "n_timed_patches", "n_warmup_batches", "e2e_batch",
                                                  "aggregator_repeats", "attention_temperature", "extraction_config")}
    C["benchmark_notes"] = B["notes"]

    # provenance summary and excluded rows
    prov_counts = {}
    for a in audit:
        prov_counts[a["provenance"]] = prov_counts.get(a["provenance"], 0) + 1
    excluded = [{k: a[k] for k in ("csv_line", "quantity", "cohort", "statistic", "csv_value", "unit", "provenance", "footnote")}
                for a in audit if not a["usable_in_table"]]
    out = {"meta": {"script": "papers/NCA 2026/revision_R1/analysis/r1_06_cost.py", "run_utc": t_start, "inputs": inputs,
                    "related_inputs": {"probe": PROBE, "run_info": RUN_INFO, "r1_01_per_fold_probs": R1_01_PROBS,
                                       "bag_sizes": BAG_SIZES, "executed_notebook": EXEC_NB},
                    "conventions": "IQR = 25th-75th percentile (numpy linear); MiB/GiB = 2^20/2^30 bytes (GPU memory); "
                                   "MB/GB = 10^6/10^9 bytes (storage); per-slide aggregator time = median of 3 repeats"},
           "gates": GATES, "provenance_counts": prov_counts, "excluded_or_footnote_only_rows": excluded,
           "row_audit": audit, "cost": C}
    blob = json.dumps(out, indent=1, ensure_ascii=False)
    assert not TOKEN_RE.search(blob)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        fh.write(blob)
    n_fail = sum(1 for g in GATES.values() if not g["pass"] and g["critical"])
    print(f"\nwrote {OUT_JSON} ({len(blob) / 1e3:.0f} kB); critical gate failures: {n_fail}")
    print("provenance:", json.dumps(prov_counts, indent=1))


# ---------------------------------------------------------------------------------------------------- fills
REG = {}          # name -> {"value", "text", "key"}: every number that appears in the fills, with its JSON key


def jget(J, path):
    x = J
    for k in path:
        x = x[k]
    return x


MK0, MK1, MK2 = "\x00", "\x01", "\x02"     # invisible provenance markers around every registered number


def wrap(name, txt):
    return f"{MK0}{name}{MK1}{txt}{MK2}"


def clean(s):
    """Remove the provenance markers (also tolerates a closing marker lost by str.split)."""
    return re.sub(MK0 + "[^" + MK1 + "]*" + MK1, "", s).replace(MK2, "")


def names_in(s):
    out = []
    for nm in re.findall(MK0 + "([^" + MK1 + "]*)" + MK1, s):
        if nm not in out:
            out.append(nm)
    return out


def reg(J, name, path, fmt):
    val = jget(J, path)
    txt = fmt(val)
    key = "/".join(str(p) for p in path)
    if name in REG:
        assert REG[name]["text"] == txt, name
    REG[name] = {"value": val, "text": txt, "key": key}
    return wrap(name, txt)


def f0(x):
    return f"{x:,.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def fint(x):
    assert float(x).is_integer(), x
    return f"{int(x):,}"


def fcount(x):
    """median of counts: integer if whole, else one decimal."""
    return f"{int(x):,}" if float(x).is_integer() else f"{x:,.1f}"


def fgib_from_mib(x):
    return f"{x / 1024:.2f}"


def fmb(x):
    return f"{x / 1e6:.2f}"


def fgb(x):
    return f"{x / 1e9:.1f}"


def fills():
    J = json.load(open(OUT_JSON, encoding="utf-8"))
    failed = [k for k, g in J["gates"].items() if g["critical"] and not g["pass"]]
    assert not failed, f"critical gates failed: {failed}; no fills written"
    C = ("cost",)
    E = C + ("encoders",)
    X = C + ("extraction",)
    A = C + ("aggregation",)
    T = C + ("total_per_slide",)
    S = C + ("storage",)
    V = C + ("versions",)
    AGG_ORDER = AGGS

    # ------------------------------------------------------------ data-derived qualifiers (assert before any write)
    tot = {enc: [jget(J, T + ("PANDA", enc, a, "total_s")) for a in AGGS] for enc in ENCS}
    for enc in ENCS:
        assert len({f2(t) for t in tot[enc]}) == 1, f"PANDA totals of {enc} differ at two decimals: {tot[enc]}"
    max_share = max(jget(J, T + ("PANDA", enc, "_max_aggregation_share")) for enc in ENCS)
    assert max_share < 0.001, max_share
    REG["max_aggregation_share_percent"] = {"value": max_share, "text": f"{100 * max_share:.2f}",
                                            "key": "cost/total_per_slide/PANDA/{UNI,UNI2-h}/_max_aggregation_share (max, x100)"}
    share_txt = wrap("max_aggregation_share_percent", f"{100 * max_share:.2f}")
    pan_meds = {(enc, a): jget(J, A + (enc, "PANDA", "fp32", a, "ms", "median")) for enc in ENCS for a in AGGS}
    tc_meds = {(enc, a): jget(J, A + (enc, "TCGA_DX_largest", "fp32", a, "ms", "median")) for enc in ENCS for a in AGGS}
    pmin_k, pmax_k = min(pan_meds, key=pan_meds.get), max(pan_meds, key=pan_meds.get)
    tmin_k, tmax_k = min(tc_meds, key=tc_meds.get), max(tc_meds, key=tc_meds.get)
    pan_lo = reg(J, "panda_agg_median_min_ms", A + (pmin_k[0], "PANDA", "fp32", pmin_k[1], "ms", "median"), f2)
    pan_hi = reg(J, "panda_agg_median_max_ms", A + (pmax_k[0], "PANDA", "fp32", pmax_k[1], "ms", "median"), f2)
    tc_lo = reg(J, "tcga_agg_median_min_ms", A + (tmin_k[0], "TCGA_DX_largest", "fp32", tmin_k[1], "ms", "median"), f2)
    tc_hi = reg(J, "tcga_agg_median_max_ms", A + (tmax_k[0], "TCGA_DX_largest", "fp32", tmax_k[1], "ms", "median"), f2)
    peaks = {(enc, coh, prec): jget(J, A + (enc, coh, prec, "_peak_total_mib_max_any_aggregator"))
             for enc in ENCS for coh in COHORTS for prec in PRECS}
    pk_max_k = max(peaks, key=peaks.get)
    agg_peak_max = reg(J, "aggregation_peak_mib_max_overall", A + pk_max_k + ("_peak_total_mib_max_any_aggregator",), f0)
    assert pk_max_k == ("UNI2-h", "TCGA_DX_largest", "fp32"), pk_max_k
    # every top-K configuration has the same activation memory per slide on the 20 largest bags (fp32)
    for enc in ENCS:
        d = jget(J, A + (enc, "TCGA_DX_largest", "fp32_slides_with_identical_activation_across_topK"))
        assert d["n_identical"] == d["n_slides"] == 20, d
    # the RetNet-on-UNI-v1 versus ABMIL-on-UNI2-h comparison of the review
    cmp_ratio = reg(J, "uni_retnet_over_uni2h_abmil_panda_total", T + ("uni_retnet_vs_uni2h_abmil_panda", "ratio"), f2)
    # UNI v1 cheaper on every per-slide component measured
    assert jget(J, X + ("UNI", "extract_s", "median")) < jget(J, X + ("UNI2-h", "extract_s", "median"))
    assert jget(J, X + ("paired_ratio_uni2h_over_uni", "encode_s", "min")) > 1
    assert jget(J, X + ("tile_time_vs_patches_ols", "intercept_s")) < 0.5

    # ------------------------------------------------------------ registered numbers
    n = {}
    for enc in ENCS:
        n[f"{enc}_params"] = reg(J, f"{enc}_encoder_params", E + (enc, "params"), fint)
        n[f"{enc}_params_m"] = reg(J, f"{enc}_encoder_params_million", E + (enc, "params_million"), f1)
        n[f"{enc}_wgib"] = reg(J, f"{enc}_weights_gpu_gib", E + (enc, "weights_gpu_mib"), fgib_from_mib)
        n[f"{enc}_wmib"] = reg(J, f"{enc}_weights_gpu_mib", E + (enc, "weights_gpu_mib"), f0)
        for prec in PRECS:
            for b in (64, 128):
                k = f"{prec}_b{b}"
                n[f"{enc}_tp_{k}"] = reg(J, f"{enc}_throughput_{k}", E + (enc, "throughput", k, "patches_per_s"), f1)
                n[f"{enc}_s1k_{k}"] = reg(J, f"{enc}_s_per_1k_{k}", E + (enc, "throughput", k, "s_per_1k_patches"), f2)
                n[f"{enc}_pk_{k}"] = reg(J, f"{enc}_peak_mib_{k}", E + (enc, "throughput", k, "peak_gpu_mib"), f0)
                n[f"{enc}_pkg_{k}"] = reg(J, f"{enc}_peak_gib_{k}", E + (enc, "throughput", k, "peak_gpu_mib"), fgib_from_mib)
        for q in ("extract_s", "encode_s", "extract_s_per_1k", "encode_s_per_1k"):
            for st in ("median", "q1", "q3", "min", "max"):
                n[f"{enc}_{q}_{st}"] = reg(J, f"{enc}_{q}_{st}", X + (enc, q, st), f2)
    for st in ("median", "q1", "q3", "min", "max"):
        n[f"tile_{st}"] = reg(J, f"tile_s_{st}", X + ("tile_s", st), f2)
        n[f"copy_{st}"] = reg(J, f"copy_s_{st}", X + ("copy_s_excluded", st), f2)
        n[f"xn_{st}"] = reg(J, f"extraction_slides_patches_{st}", X + ("n_patches", st), fcount)
    n["ratio_params"] = reg(J, "ratio_params_uni2h_over_uni", C + ("encoder_ratios_uni2h_over_uni", "params"), f2)
    n["ratio_peak_b128"] = reg(J, "ratio_peak_fp16_b128", C + ("encoder_ratios_uni2h_over_uni", "peak_gpu_fp16_autocast_b128"), f2)
    n["ratio_encode"] = reg(J, "paired_ratio_encode_median", X + ("paired_ratio_uni2h_over_uni", "encode_s", "median"), f2)
    n["ratio_encode_min"] = reg(J, "paired_ratio_encode_min", X + ("paired_ratio_uni2h_over_uni", "encode_s", "min"), f2)
    n["ratio_encode_max"] = reg(J, "paired_ratio_encode_max", X + ("paired_ratio_uni2h_over_uni", "encode_s", "max"), f2)
    n["ratio_extract"] = reg(J, "paired_ratio_extract_median", X + ("paired_ratio_uni2h_over_uni", "extract_s", "median"), f2)
    n["ratio_bpp"] = reg(J, "ratio_bytes_per_patch", S + ("bytes_per_patch_ratio_uni2h_over_uni",), f2)
    n["ols_int"] = reg(J, "tile_ols_intercept_s", X + ("tile_time_vs_patches_ols", "intercept_s"), f2)
    n["ols_slope"] = reg(J, "tile_ols_slope_ms_per_patch", X + ("tile_time_vs_patches_ols", "slope_ms_per_patch"), f2)
    n["ols_r"] = reg(J, "tile_ols_pearson_r", X + ("tile_time_vs_patches_ols", "pearson_r"), lambda x: f"{x:.3f}")
    n["cos_med"] = reg(J, "cosine_median", X + ("reextraction_vs_cache", "median_of_per_slide_median_cosine"), lambda x: f"{x:.7f}")
    n["cos_min"] = reg(J, "cosine_min", X + ("reextraction_vs_cache", "min_of_per_slide_min_cosine"), lambda x: f"{x:.7f}")
    n["mad"] = reg(J, "max_abs_diff", X + ("reextraction_vs_cache", "max_abs_diff_max"), lambda x: f"{x:.4f}")
    for enc in ENCS:
        for coh in COHORTS:
            for prec in PRECS:
                for a in AGGS:
                    base = A + (enc, coh, prec, a)
                    for st in ("median", "q1", "q3", "max"):
                        n[f"{enc}_{coh}_{prec}_{a}_ms_{st}"] = reg(J, f"{enc}_{coh}_{prec}_{a}_ms_{st}", base + ("ms", st), f2)
                        n[f"{enc}_{coh}_{prec}_{a}_act_{st}"] = reg(J, f"{enc}_{coh}_{prec}_{a}_act_{st}", base + ("activation_mib", st), f1)
                n[f"{enc}_{coh}_{prec}_peak"] = reg(J, f"{enc}_{coh}_{prec}_peak_mib", A + (enc, coh, prec, "_peak_total_mib_max_any_aggregator"), f0)
            n[f"{enc}_{coh}_npatch_median"] = reg(J, f"{enc}_{coh}_patches_median", A + (enc, coh, "n_patches", "median"), fcount)
            n[f"{enc}_{coh}_npatch_min"] = reg(J, f"{enc}_{coh}_patches_min", A + (enc, coh, "n_patches", "min"), fcount)
            n[f"{enc}_{coh}_npatch_max"] = reg(J, f"{enc}_{coh}_patches_max", A + (enc, coh, "n_patches", "max"), fcount)
        n[f"{enc}_six_w_mib"] = reg(J, f"{enc}_six_aggregator_weights_mib", A + (enc, "six_aggregator_weights_fp32_mib"), f1)
        n[f"{enc}_total"] = reg(J, f"{enc}_panda_total_s", T + ("PANDA", enc, "ABMIL", "total_s"), f2)
        n[f"{enc}_dx_extrap"] = reg(J, f"{enc}_tcga_dx_median_extraction_s", T + ("TCGA_median_bag_extrapolated", enc, "dx_extraction_s"), f0)
        n[f"{enc}_ts_extrap"] = reg(J, f"{enc}_tcga_ts_median_extraction_s", T + ("TCGA_median_bag_extrapolated", enc, "ts_extraction_s"), f1)
        n[f"{enc}_lg_extrap"] = reg(J, f"{enc}_tcga_largest_extraction_s", T + ("TCGA_median_bag_extrapolated", enc, "largest_dx_extraction_s"), f0)
        n[f"{enc}_top20_extrap"] = reg(J, f"{enc}_tcga_top20_total_median_s", T + ("TCGA_DX_largest_extrapolated", enc, "RetNet", "median"), f0)
        n[f"{enc}_bpp"] = reg(J, f"{enc}_bytes_per_patch", S + ("bytes_per_patch", enc, "total_bytes"), fint)
        n[f"{enc}_coord_b"] = reg(J, f"{enc}_coord_bytes", S + ("bytes_per_patch", enc, "coord_bytes"), fint)
    # rounded to a whole patch as in the manuscript's bag-size table (13,506)
    n["dx_med_patches"] = reg(J, "tcga_dx_median_patches", T + ("TCGA_median_bag_extrapolated", "UNI", "dx_median_patches"), f0)
    assert clean(n["dx_med_patches"]) == "13,506" and "13{,}506" in open(os.path.join(MS, "tables", "tab_bag_sizes.tex"), encoding="utf-8").read()
    n["ts_med_patches"] = reg(J, "tcga_ts_median_patches", T + ("TCGA_median_bag_extrapolated", "UNI", "ts_median_patches"), fcount)
    n["lg_patches"] = reg(J, "tcga_largest_patches", T + ("TCGA_median_bag_extrapolated", "UNI", "largest_dx_patches"), fcount)
    n["cmp_uni_retnet"] = reg(J, "uni_retnet_panda_total_s", T + ("uni_retnet_vs_uni2h_abmil_panda", "uni_retnet_s"), f2)
    n["cmp_uni2h_abmil"] = reg(J, "uni2h_abmil_panda_total_s", T + ("uni_retnet_vs_uni2h_abmil_panda", "uni2h_abmil_s"), f2)
    caches = {"pu": "PANDA UNI v1 (.pt, ours)", "p2": "PANDA UNI2-h (.h5, provider)", "dx": "TCGA DX UNI v1 (.pt, ours)",
              "ts": "TCGA TS UNI v1 (.pt, ours)"}
    for k, name in caches.items():
        n[f"{k}_files"] = reg(J, f"storage_{k}_files", S + ("caches", name, "n_files"), fint)
        n[f"{k}_gb"] = reg(J, f"storage_{k}_total_gb", S + ("caches", name, "total_bytes"), fgb)
        n[f"{k}_gb2"] = reg(J, f"storage_{k}_total_gb_2dp", S + ("caches", name, "total_bytes"), lambda x: f"{x / 1e9:.2f}")
        n[f"{k}_mb"] = reg(J, f"storage_{k}_median_mb", S + ("caches", name, "median_bytes_per_slide"), fmb)
        n[f"{k}_mb1"] = reg(J, f"storage_{k}_median_mb_1dp", S + ("caches", name, "median_bytes_per_slide"), lambda x: f"{x / 1e6:.1f}")
        n[f"{k}_mean_mb"] = reg(J, f"storage_{k}_mean_mb", S + ("caches", name, "mean_mb_per_slide"), f2)
    n["probe_u2h_9128"] = reg(J, "probe_uni2h_panda_9128_gb", S + ("probe_cross_reference", "UNI2-h PANDA 9,128-slide subset GB (timing probe, rounded at source)"), f1)
    n["archive_gb"] = reg(J, "provider_tcga_archive_gb_reference", S + ("reference_not_measured", "tcga_uni2h_provider_archive_gb"), f1)
    for k in ("gpu", "nvidia_driver", "cuda_runtime", "torch", "timm", "huggingface_hub", "python", "openslide_python",
              "openslide_library"):
        n[f"v_{k}"] = reg(J, f"version_{k}", V + (k,), str)
    # cuDNN >= 9 encodes major*10000 + minor*100 + patch
    n["v_cudnn"] = reg(J, "version_cudnn", V + ("cudnn",), lambda x: f"{x // 10000}.{(x % 10000) // 100}.{x % 100}")
    n["v_gpu_gib"] = reg(J, "version_gpu_total_memory_gib", V + ("gpu_total_memory_gib",), lambda x: f"{x:.0f}")
    n["v_tf32"] = reg(J, "version_matmul_allow_tf32", V + ("matmul_allow_tf32",), str)
    for enc in ENCS:
        n[f"{enc}_rev"] = reg(J, f"{enc}_hf_revision", V + ("hugging_face", enc, "default_revision_sha"), str)
        n[f"{enc}_lastmod"] = reg(J, f"{enc}_hf_last_modified", V + ("hugging_face", enc, "last_modified"), lambda s: s[:10])
        n[f"{enc}_sha"] = reg(J, f"{enc}_weights_sha256", V + ("weight_files", enc, 0, "sha256"), str)
        n[f"{enc}_wbytes"] = reg(J, f"{enc}_weights_file_bytes", V + ("weight_files", enc, 0, "bytes"), fint)
    n["started"] = reg(J, "session_started_utc", V + ("session_started_utc",), str)
    n["finished"] = reg(J, "session_finished_utc", V + ("session_finished_utc",), str)
    dates = jget(J, V + ("sampled_feature_file_dates_utc",))
    d_panda = sorted(v[:10] for k, v in dates.items() if k.startswith("PANDA"))
    d_tcga = sorted(v[:10] for k, v in dates.items() if k.startswith("TCGA"))
    assert d_panda[0] >= "2026-02-01" and d_tcga[-1] <= "2026-05-31" and clean(n["UNI_lastmod"]) == "2025-03-06", (d_panda, d_tcga)
    REG["sampled_extraction_dates"] = {"value": dates, "text": f"{d_panda[0]} to {d_tcga[-1]}",
                                       "key": "cost/versions/sampled_feature_file_dates_utc"}
    # month-level text for prose (checked against the sampled dates)
    extraction_months = "February to May 2026"
    assert d_panda[0].startswith("2026-02") and d_tcga[-1].startswith("2026-05")

    # qualifiers as text (checked)
    tot_uni, tot_u2h = n["UNI_total"], n["UNI2-h_total"]
    assert clean(tot_uni) == f2(tot["UNI"][0]) and clean(tot_u2h) == f2(tot["UNI2-h"][0])

    # ------------------------------------------------------------ spans to replace (each must occur exactly once)
    files = {"methods": os.path.join(MS, "sections", "2_methods.tex"), "results": os.path.join(MS, "sections", "3_results.tex"),
             "discussion": os.path.join(MS, "sections", "4_discussion.tex"), "letter": os.path.join(MS, "response_letter.md"),
             "supp": os.path.join(MS, "supplementary_revised.md")}
    text = {k: open(p, encoding="utf-8").read() for k, p in files.items()}

    def line_of(key, span):
        i = text[key].index(span)
        return text[key].count("\n", 0, i) + 1

    M1_OLD = r"Its weights were downloaded without a pinned repository revision \pending{R1\_06 records the repository commit and the \texttt{timm} version}."
    M2_OLD = (r"To support statements about computational cost, we measure on the same slides and on one GPU type "
              r"\pending{R1\_06: GPU type and slide set}: the parameter counts of the two encoders and of the six aggregators "
              r"(Table~\ref{tab:components}); feature-extraction time per slide, split into tissue segmentation with patching and "
              r"encoder inference; aggregator inference time per slide; peak GPU memory of extraction and of aggregation; the "
              r"storage of the features and coordinates per slide; and the total inference time per slide \pending{R1\_06}.")
    R1_OLD = (r"Encoder and aggregator parameter counts, feature-extraction time, slide-level inference time, peak GPU memory and "
              r"feature storage per slide, measured on the same slides and hardware for both encoders, are \pending{R1\_06}.")
    R1b_OLD = r"We make no claim about computational efficiency. The training times listed with the factorial table"
    D1_OLD = r"It does not show a cost advantage, which the submitted version implied without measuring it; end-to-end cost is reported in \pending{R1\_06}."
    L1_OLD = "a cost benchmark [PENDING: R1_06]"
    L2_OLD = ("We also ran a benchmark on identical slides and hardware that reports each quantity the reviewer lists: encoder and "
              "aggregator parameter counts, feature-extraction time per slide, WSI inference time, GPU memory, total inference cost "
              "per slide and storage [PENDING: R1_06 results].")
    L3_OLD = "**Changes in the manuscript.** Sections 2.9 and 3.10; Table 12; Sections 4.2 and 5; Supplementary S1 and S15."
    L4_OLD = ("the revised manuscript therefore gives the release name, the timm model definition and a checksum of the weight file "
              "used [PENDING: checksum and timm version from the extraction environment].")
    L5_OLD = "built in timm 1.0.30 with the model-card arguments; recorded by the extraction notebook in every feature file and in its gate record)"
    S1_OLD = ("[PENDING: R1\\_06. On identical slides and hardware: encoder parameter count, patch-feature extraction time per slide "
              "and GPU memory for UNI v1 and UNI2-h; aggregator parameter count, inference time per slide and GPU memory for the six "
              "aggregators; feature storage per slide. Until these numbers exist, the manuscript makes no cost claim.]")
    spans = {"M1": ("methods", M1_OLD), "M2": ("methods", M2_OLD), "R1": ("results", R1_OLD), "R1b": ("results", R1b_OLD),
             "D1": ("discussion", D1_OLD), "L1": ("letter", L1_OLD), "L2": ("letter", L2_OLD), "L3": ("letter", L3_OLD),
             "L4": ("letter", L4_OLD), "L5": ("letter", L5_OLD), "S1": ("supp", S1_OLD)}
    for k, (f, s) in spans.items():
        c = text[f].count(s)
        assert c == 1, f"span {k} occurs {c} times in {files[f]}"
    # every R1_06 placeholder in the target files is covered by one of the spans
    covered = {"methods": 3, "results": 1, "discussion": 1, "letter": 2, "supp": 1}   # occurrences inside the spans above
    for f in files:
        k_ = len(re.findall(r"R1\\?_06", text[f]))
        in_spans = sum(len(re.findall(r"R1\\?_06", s)) for ff, s in spans.values() if ff == f)
        assert k_ == covered[f] == in_spans, (f, k_, in_spans)
    # protocol words written in prose must match the benchmark settings
    st_ = J["cost"]["settings"]
    assert st_["n_extract_slides"] == 10 and st_["n_panda_aggregator_slides"] == 50 and st_["n_tcga_largest"] == 20
    assert st_["n_timed_patches"] == 2048 and st_["throughput_batches"] == [64, 128] and st_["n_warmup_batches"] == 2
    assert st_["e2e_batch"] == 256 and st_["aggregator_repeats"] == 3 and st_["attention_temperature"] == 0.7 and st_["seed"] == 42
    assert J["cost"]["versions"]["matmul_allow_tf32"] is False
    assert all(v == "seed-42 checkpoint, fold 0, best epoch" for v in
               [J["gates"]["G2_checkpoints_not_random"]["detail"].split(": ", 1)[1]])
    pend_letter = len(re.findall(r"\[PENDING: checksum and timm version", text["letter"]))
    assert pend_letter == 1

    # ------------------------------------------------------------ replacement texts (numbers only via n[...])
    U, H = "UNI", "UNI2-h"

    def ms_iqr_tex(enc, coh, a, prec="fp32"):
        p = f"{enc}_{coh}_{prec}_{a}_ms_"
        return f"{n[p + 'median']} [{n[p + 'q1']}--{n[p + 'q3']}]"

    def s_iqr_tex(enc, q):
        return f"{n[f'{enc}_{q}_median']} [{n[f'{enc}_{q}_q1']}--{n[f'{enc}_{q}_q3']}]"

    tile_iqr_tex = f"{n['tile_median']} [{n['tile_q1']}--{n['tile_q3']}]"

    M1_NEW = (r"Its weights were downloaded without a pinned repository revision. The repository's default revision is commit "
              rf"\nolinkurl{{{n['UNI_rev']}}}, whose last change ({fmt_date(n['UNI_lastmod'])}) predates our extractions "
              rf"({extraction_months}); its weight file \texttt{{pytorch\_model.bin}} has the SHA-256 checksum "
              rf"\nolinkurl{{{n['UNI_sha']}}}. Re-extracting ten PANDA slides with these weights (\texttt{{timm}} {n['v_timm']}, "
              rf"PyTorch {n['v_torch'].split('+')[0]}; Section~\ref{{sec:cost-protocol}}) reproduced our cached features (median "
              rf"per-slide cosine similarity {n['cos_med']}, minimum over all patches {n['cos_min']}). The \texttt{{timm}} version of "
              r"the original extraction was not recorded.")
    M2_NEW = (r"To support statements about computational cost, we measure on the same slides and on one GPU, an NVIDIA L4 with "
              rf"{n['v_gpu_gib']}~GiB of memory, in a single session (PyTorch {n['v_torch'].split('+')[0]}, CUDA {n['v_cuda_runtime']}): "
              r"the parameter counts of the two encoders and of the six aggregators (Table~\ref{tab:components}); feature-extraction "
              r"time per slide, split into tissue segmentation with patching and encoder inference; aggregator inference time per "
              r"slide; peak GPU memory of extraction and of aggregation; the storage of the features and coordinates per slide; and "
              r"the total inference time per slide (Table~\ref{tab:cost}). Extraction is timed on ten slides of the PANDA training "
              r"cohort drawn with a fixed seed. Each slide is copied to local disk, which is not timed as part of extraction, and "
              r"tiled once with our pipeline (Section~\ref{sec:features}); both encoders then embed the same patches under fp16 "
              r"autocast with batch size 256, the setting of our UNI~v1 extraction. Encoder throughput and peak memory are measured "
              r"on the same 2,048 patches at batch sizes 64 and 128, in fp32 and under fp16 autocast. Aggregation is timed for the "
              r"seed-42 fold-0 model of each configuration, with the bag already in GPU memory and attention temperature 0.7, in "
              r"fp32 and under fp16 autocast, as the median of three repeats per slide after warm-up. It is timed on 50 slides of "
              r"the PANDA training cohort drawn with a fixed seed, the same slides for both encoders, and on the 20 TCGA-PRAD "
              rf"Diagnostic Slides with the largest UNI~v1 bags ({n['UNI_TCGA_DX_largest_npatch_min']} to "
              rf"{n['UNI_TCGA_DX_largest_npatch_max']} patches). The benchmark did not use UNI2-h features of TCGA-PRAD, so the "
              r"UNI2-h aggregators are timed there on random 1536-dimensional features with the bag sizes and coordinates of the "
              r"UNI~v1 bags; time and memory depend on the bag size, not on the feature values. GPU memory is the peak memory "
              r"allocated by PyTorch.")
    R1_NEW = (r"Encoder and aggregator parameter counts, feature-extraction time, slide-level inference time, peak GPU memory and "
              r"feature storage per slide, measured on the same slides and hardware for both encoders, are given in "
              rf"Table~\ref{{tab:cost}}. UNI2-h has {n['ratio_params']} times as many parameters as UNI~v1 ({n['UNI2-h_params_m']} "
              rf"against {n['UNI_params_m']} million). On the same ten PANDA slides, encoding took a median of {n['ratio_encode']} "
              rf"times as long per slide with UNI2-h ({n['UNI2-h_encode_s_median']} against {n['UNI_encode_s_median']}~s) and "
              rf"needed {n['ratio_peak_b128']} times the peak GPU memory ({n['UNI2-h_pkg_fp16_autocast_b128']} against "
              rf"{n['UNI_pkg_fp16_autocast_b128']}~GiB at batch size 128 under fp16 autocast). With tissue segmentation and "
              rf"patching, which took {n['tile_median']}~s per slide for both encoders, extraction took "
              rf"{n['UNI2-h_extract_s_median']}~s per slide with "
              rf"UNI2-h and {n['UNI_extract_s_median']}~s with UNI~v1. The six aggregators took {pan_lo} to {pan_hi}~ms per PANDA "
              rf"slide and {tc_lo} to {tc_hi}~ms per slide on the 20 largest TCGA-PRAD bags (medians, fp32), at most "
              rf"{share_txt}\% of the extraction time on PANDA, so the total inference time per PANDA slide was {tot_uni}~s with "
              rf"UNI~v1 and {tot_u2h}~s with UNI2-h for every aggregator. Aggregation needed at most {agg_peak_max}~MiB of GPU "
              r"memory, with all six aggregators and the bag in memory. Per patch, the UNI2-h features take "
              rf"{n['ratio_bpp']} times the storage of the UNI~v1 features ({n['UNI2-h_bpp']} against {n['UNI_bpp']} bytes in "
              r"fp32 with coordinates). Extrapolating the PANDA extraction rate to the median TCGA-PRAD Diagnostic Slide "
              rf"({n['dx_med_patches']} patches) gives about {n['UNI_dx_extrap']}~s per slide with UNI~v1 and "
              rf"{n['UNI2-h_dx_extrap']}~s with UNI2-h; the extrapolation does not include reading the $40\times$ regions and "
              r"resizing them, and the UNI2-h figures are those of the encoder on our tiling, not of the provider's pipeline.")
    R1b_NEW = r"We make no claim about computational efficiency beyond the measured costs reported below. The training times listed with the factorial table"
    R1_OPT = (rf"For the comparison raised in the review, the RetNet configuration on UNI~v1 took {n['cmp_uni_retnet']}~s per PANDA "
              rf"slide against {n['cmp_uni2h_abmil']}~s for ABMIL on UNI2-h (ratio {cmp_ratio}), and the difference came from "
              r"feature extraction, not from the aggregator.")
    D1_NEW = (r"It does not show a cost advantage, which the submitted version implied without measuring it; end-to-end cost is "
              r"reported in Section~\ref{sec:cost} and Table~\ref{tab:cost}.")
    D1_OPT = (r"Measured on one GPU, the two configurations differ in cost almost only through the encoder: feature extraction "
              rf"took {n['UNI_extract_s_median']}~s per PANDA slide with UNI~v1 and {n['UNI2-h_extract_s_median']}~s with UNI2-h, "
              r"while RetNet took "
              rf"{n['UNI_PANDA_fp32_RetNet_ms_median']}~ms and ABMIL {n['UNI2-h_PANDA_fp32_ABMIL_ms_median']}~ms per slide.")
    L1_NEW = "a cost benchmark (Section 3.10 and Table 17)"
    L2_NEW = (f"We also ran a benchmark on identical slides and hardware (one NVIDIA L4 GPU in one session) that reports each "
              f"quantity the reviewer lists (Section 3.10 and Table 17; protocol in Section 2.9; full results in Supplementary S15). "
              f"Encoder parameters: {n['UNI_params']} for UNI v1 (ViT-L/16) and {n['UNI2-h_params']} for UNI2-h (ViT-H/14). "
              f"Feature-extraction time per slide on the same ten PANDA slides: median {n['UNI_extract_s_median']} s (IQR "
              f"{n['UNI_extract_s_q1']} to {n['UNI_extract_s_q3']} s) with UNI v1 and {n['UNI2-h_extract_s_median']} s "
              f"({n['UNI2-h_extract_s_q1']} to {n['UNI2-h_extract_s_q3']} s) with UNI2-h, of which tissue segmentation and "
              f"patching took {n['tile_median']} s for both and encoding {n['UNI_encode_s_median']} s and "
              f"{n['UNI2-h_encode_s_median']} s; the UNI2-h time is that of the encoder on our patches, because the provider's "
              f"pipeline, which produced the UNI2-h features of our PANDA experiments, was not timed. WSI inference time of the "
              f"aggregators in fp32: medians of {pan_lo} to {pan_hi} ms "
              f"per slide on 50 PANDA slides and {tc_lo} to {tc_hi} ms on the 20 largest TCGA-PRAD bags. GPU memory: "
              f"{n['UNI_wgib']} and {n['UNI2-h_wgib']} GiB for the encoder weights and a peak of {n['UNI_pkg_fp16_autocast_b128']} "
              f"and {n['UNI2-h_pkg_fp16_autocast_b128']} GiB while encoding (batch size 128, fp16 autocast); at most "
              f"{agg_peak_max} MiB for aggregation, with all six aggregators and the bag in memory. Total inference time per PANDA "
              f"slide (extraction plus aggregation): {tot_uni} s with UNI v1 and {tot_u2h} s with UNI2-h for every aggregator, "
              f"the aggregator contributing at most {share_txt}%. Storage (fp32 features with coordinates): {n['UNI_bpp']} and "
              f"{n['UNI2-h_bpp']} bytes per patch, a median of {n['pu_mb']} MB (UNI v1) and {n['p2_mb']} MB (UNI2-h, provider "
              f"features) per PANDA slide, and "
              f"{n['dx_mb1']} MB per TCGA-PRAD Diagnostic Slide with UNI v1; {n['pu_gb']} GB for the {n['pu_files']} PANDA "
              f"slides with UNI v1.")
    L3_NEW = "**Changes in the manuscript.** Sections 2.9 and 3.10; Table 17; Sections 4.2 and 5; Supplementary S1 and S15."
    L4_NEW = (f"the revised manuscript therefore gives the release name, the timm model definition and a checksum of the weight "
              f"file. The repository's default revision is commit `{n['UNI_rev']}`, last changed on {fmt_date(n['UNI_lastmod'])}, "
              f"before our feature extractions ({extraction_months}); its weight file `pytorch_model.bin` ({n['UNI_wbytes']} bytes) "
              f"has SHA-256 `{n['UNI_sha']}`. The timm version of the original extraction environment was not recorded. As a check, "
              f"we re-extracted ten PANDA slides with these weights (timm {n['v_timm']}, PyTorch {n['v_torch'].split('+')[0]}): the "
              f"re-extracted features matched the cached ones with a median per-slide cosine similarity of {n['cos_med']} (minimum "
              f"over all patches {n['cos_min']}).")
    L5_NEW = (f"built in timm 1.0.30 with the model-card arguments; recorded by the extraction notebook in every feature file and "
              f"in its gate record; the weight file at this revision has SHA-256 `{n['UNI2-h_sha']}`)")
    assert clean(n["UNI2-h_rev"]) in text["letter"], "UNI2-h revision of the benchmark differs from the one in the letter"

    # ------------------------------------------------------------ proposed table (LaTeX)
    agg_rows = []
    for a in AGG_ORDER:
        agg_rows.append(f"{a} & {ms_iqr_tex(U, 'PANDA', a)} & {ms_iqr_tex(U, 'TCGA_DX_largest', a)} & "
                        f"{ms_iqr_tex(H, 'PANDA', a)} & {ms_iqr_tex(H, 'TCGA_DX_largest', a)}$^{{b}}$ \\\\")
    TABLE = "\n".join([
        r"%% SOURCE: revision_R1/analysis/r1_06_cost.py -> analysis/r1_06_results.json (cost.*); benchmark outputs benchmark.json and benchmark_table.csv (one NVIDIA L4, one session, "
        + f"{n['started']} to {n['finished']} UTC). Every number below is formatted from that JSON by the script.",
        r"\begin{table}[!tbp]",
        r"\centering",
        r"\caption{Computational cost on one NVIDIA L4 GPU (" + n["v_gpu_gib"] + r"~GiB), measured in one session. "
        r"\emph{Encoder}: parameters, GPU memory of the fp32 weights, and throughput and peak GPU memory while encoding the same "
        r"2,048 patches under fp16 autocast with batch size 128. \emph{Feature extraction}: ten PANDA slides tiled once with our "
        r"pipeline and encoded by both encoders under fp16 autocast with batch size 256, with the slide on local disk; "
        r"segmentation and patching are shared by both encoders. \emph{Aggregation}: forward pass in fp32 with the bag in GPU "
        r"memory (seed-42 fold-0 models), median of three repeats per slide, on 50 PANDA slides (median "
        + n["UNI_PANDA_npatch_median"] + r" patches with our tiling for UNI~v1 and " + n["UNI2-h_PANDA_npatch_median"]
        + r" with the provider's tiling for UNI2-h) and on the 20 TCGA-PRAD Diagnostic Slides with the largest UNI~v1 bags "
        r"(median " + n["UNI_TCGA_DX_largest_npatch_median"] + r" patches); peak GPU memory is the maximum over slides with all "
        r"six aggregators and the bag in memory. \emph{Total}: median extraction time plus median aggregation time, the same to "
        r"two decimals for all six aggregators. \emph{Storage}: fp32 features with patch coordinates, uncompressed; the UNI~v1 "
        r"PANDA values are over the " + n["pu_files"] + r" training slides and the TCGA-PRAD values over all " + n["dx_files"]
        + r" Diagnostic Slides. Times are medians with interquartile ranges in brackets. "
        r"GiB and MiB are $2^{30}$ and $2^{20}$ bytes; GB and MB are $10^{9}$ and $10^{6}$ bytes. --: not measured. "
        r"$^{a}$UNI2-h applied to our patches; the UNI2-h features of our PANDA experiments come from the provider's pipeline, "
        r"whose cost was not measured. $^{b}$Random 1536-dimensional features with the bag sizes and coordinates of the UNI~v1 "
        r"bags (time and memory only). $^{c}$Provider features of all " + n["p2_files"] + r" PANDA slides. Timings under fp16 "
        r"autocast, activation memory and the remaining settings are given in Supplementary~S15.}",
        r"\label{tab:cost}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{UNI~v1} & \multicolumn{2}{c}{UNI2-h} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & PANDA & TCGA-PRAD & PANDA & TCGA-PRAD \\",
        r"\midrule",
        r"\multicolumn{5}{l}{\emph{Encoder}} \\",
        r"Architecture & \multicolumn{2}{c}{ViT-L/16} & \multicolumn{2}{c}{ViT-H/14} \\",
        rf"Parameters & \multicolumn{{2}}{{c}}{{{n['UNI_params']}}} & \multicolumn{{2}}{{c}}{{{n['UNI2-h_params']}}} \\",
        rf"GPU memory of the weights (GiB) & \multicolumn{{2}}{{c}}{{{n['UNI_wgib']}}} & \multicolumn{{2}}{{c}}{{{n['UNI2-h_wgib']}}} \\",
        rf"Encoding throughput (patches/s) & \multicolumn{{2}}{{c}}{{{n['UNI_tp_fp16_autocast_b128']}}} & \multicolumn{{2}}{{c}}{{{n['UNI2-h_tp_fp16_autocast_b128']}}} \\",
        rf"Peak GPU memory, encoding (GiB) & \multicolumn{{2}}{{c}}{{{n['UNI_pkg_fp16_autocast_b128']}}} & \multicolumn{{2}}{{c}}{{{n['UNI2-h_pkg_fp16_autocast_b128']}}} \\",
        r"\addlinespace[3pt]",
        r"\multicolumn{5}{l}{\emph{Feature extraction per slide (s)}} \\",
        rf"Segmentation, patching and encoding & {s_iqr_tex(U, 'extract_s')} & -- & {s_iqr_tex(H, 'extract_s')}$^{{a}}$ & -- \\",
        rf"\quad of which segmentation and patching & {tile_iqr_tex} & -- & {tile_iqr_tex} & -- \\",
        rf"\quad of which encoding & {s_iqr_tex(U, 'encode_s')} & -- & {s_iqr_tex(H, 'encode_s')}$^{{a}}$ & -- \\",
        r"\addlinespace[3pt]",
        r"\multicolumn{5}{l}{\emph{Aggregation per slide, fp32 (ms)}} \\",
        *agg_rows,
        rf"Peak GPU memory, aggregation (MiB) & {n['UNI_PANDA_fp32_peak']} & {n['UNI_TCGA_DX_largest_fp32_peak']} & "
        rf"{n['UNI2-h_PANDA_fp32_peak']} & {n['UNI2-h_TCGA_DX_largest_fp32_peak']}$^{{b}}$ \\",
        r"\addlinespace[3pt]",
        r"\multicolumn{5}{l}{\emph{Total inference time per slide (s)}} \\",
        rf"Extraction and aggregation, any aggregator & {tot_uni} & -- & {tot_u2h}$^{{a}}$ & -- \\",
        r"\addlinespace[3pt]",
        r"\multicolumn{5}{l}{\emph{Storage}} \\",
        rf"Per patch (bytes) & \multicolumn{{2}}{{c}}{{{n['UNI_bpp']}}} & \multicolumn{{2}}{{c}}{{{n['UNI2-h_bpp']}}} \\",
        rf"Per slide, median (MB) & {n['pu_mb']} & {n['dx_mb1']} & {n['p2_mb']}$^{{c}}$ & -- \\",
        rf"Feature cache (GB) & {n['pu_gb']} & {n['dx_gb']} & {n['p2_gb']}$^{{c}}$ & -- \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}"])
    assert "---" not in TABLE

    # ------------------------------------------------------------ supplementary S15 (markdown)
    def ms_iqr_md(enc, coh, a, prec):
        p = f"{enc}_{coh}_{prec}_{a}_ms_"
        return f"{n[p + 'median']} [{n[p + 'q1']}, {n[p + 'q3']}]; {n[p + 'max']}"

    def act_md(enc, coh, a, prec="fp32"):
        p = f"{enc}_{coh}_{prec}_{a}_act_"
        return f"{n[p + 'median']} [{n[p + 'q1']}, {n[p + 'q3']}]; {n[p + 'max']}"

    def s_md(enc, q):
        return f"{n[f'{enc}_{q}_median']} [{n[f'{enc}_{q}_q1']}, {n[f'{enc}_{q}_q3']}] | {n[f'{enc}_{q}_min']}--{n[f'{enc}_{q}_max']}"

    enc_rows = []
    for enc, arch in ((U, "ViT-L/16"), (H, "ViT-H/14")):
        for prec in PRECS:
            for b in (64, 128):
                k = f"{prec}_b{b}"
                enc_rows.append(f"| {'UNI v1' if enc == U else 'UNI2-h'} ({arch}) | {n[enc + '_params']} | {n[enc + '_wmib']} | "
                                f"{'fp32' if prec == 'fp32' else 'fp16 autocast'} | {b} | {n[f'{enc}_tp_{k}']} | "
                                f"{n[f'{enc}_s1k_{k}']} | {n[f'{enc}_pk_{k}']} |")
    agg_md = []
    for enc in ENCS:
        for coh in COHORTS:
            for a in AGG_ORDER:
                agg_md.append(f"| {'UNI v1' if enc == U else 'UNI2-h'} | {'PANDA (50)' if coh == 'PANDA' else 'TCGA-PRAD DX, 20 largest' + (' (synthetic)' if enc == H else '')} | "
                              f"{a} | {ms_iqr_md(enc, coh, a, 'fp32')} | {ms_iqr_md(enc, coh, a, 'fp16_autocast')} | {act_md(enc, coh, a)} |")
    peak_line = "; ".join(f"{'UNI v1' if enc == U else 'UNI2-h'} {'PANDA' if coh == 'PANDA' else 'TCGA-PRAD'} "
                          f"{n[f'{enc}_{coh}_fp32_peak']} MiB (fp32) and {n[f'{enc}_{coh}_fp16_autocast_peak']} MiB (fp16 autocast)"
                          for enc in ENCS for coh in COHORTS)
    S15 = "\n".join([
        f"All quantities were measured in one Google Colab session on one NVIDIA L4 GPU ({n['v_gpu_gib']} GiB; driver "
        f"{n['v_nvidia_driver']}, CUDA {n['v_cuda_runtime']}, cuDNN {n['v_cudnn']}, PyTorch {n['v_torch']}, timm {n['v_timm']}, "
        f"huggingface_hub {n['v_huggingface_hub']}, Python {n['v_python']}, OpenSlide {n['v_openslide_library']}; TF32 matrix "
        f"multiplication disabled), from {n['started']} to {n['finished']} UTC. GiB and MiB are $2^{{30}}$ and $2^{{20}}$ bytes "
        f"(GPU memory as reported by PyTorch); GB and MB are $10^9$ and $10^6$ bytes (storage). Medians are given with the "
        f"interquartile range in brackets (25th and 75th percentiles, linear interpolation). The benchmark code is part of the "
        f"code release (commit <<COMMIT_HASH>>).",
        "",
        f"**(a) Encoders.** Parameters of the encoder as loaded; GPU memory allocated by the fp32 weights; throughput, time per "
        f"1,000 patches and peak allocated GPU memory (weights included) for encoding the same 2,048 patches of the ten extraction "
        f"slides (resized to $224 \\times 224$ pixels; the timing includes the host-to-device copy, resizing and normalisation on "
        f"the GPU and the copy of the features back to the host; two warm-up batches).",
        "",
        "| Encoder | Parameters | Weights on GPU (MiB) | Precision | Batch size | Patches/s | s per 1,000 patches | Peak GPU memory (MiB) |",
        "|---|---|---|---|---|---|---|---|",
        *enc_rows,
        "",
        f"**(b) Feature extraction per slide.** Ten slides of the PANDA training cohort (drawn with a fixed seed; "
        f"{n['xn_median']} [{n['xn_q1']}, {n['xn_q3']}] patches per slide, range {n['xn_min']}--{n['xn_max']}), each copied to "
        f"local disk and tiled once with our pipeline (OpenSlide read at level 0, tissue segmentation and patch filtering); both "
        f"encoders embedded the same patches under fp16 autocast with batch size 256. The tiling reproduced the coordinates and "
        f"patch counts of our cached UNI v1 features on all ten slides. The copy from cloud storage to local disk (median "
        f"{n['copy_median']} s; range {n['copy_min']}--{n['copy_max']} s) is not part of the extraction time.",
        "",
        "| Component | Median [IQR] (s) | Range (s) |",
        "|---|---|---|",
        f"| Segmentation and patching (both encoders) | {n['tile_median']} [{n['tile_q1']}, {n['tile_q3']}] | {n['tile_min']}--{n['tile_max']} |",
        f"| Encoding, UNI v1 | {s_md(U, 'encode_s')} |",
        f"| Encoding, UNI2-h | {s_md(H, 'encode_s')} |",
        f"| Extraction (segmentation, patching and encoding), UNI v1 | {s_md(U, 'extract_s')} |",
        f"| Extraction (segmentation, patching and encoding), UNI2-h | {s_md(H, 'extract_s')} |",
        f"| Extraction per 1,000 patches, UNI v1 | {s_md(U, 'extract_s_per_1k')} |",
        f"| Extraction per 1,000 patches, UNI2-h | {s_md(H, 'extract_s_per_1k')} |",
        "",
        f"Per slide, UNI2-h encoding took {n['ratio_encode']} times as long as UNI v1 encoding (median of the ten paired ratios; "
        f"range {n['ratio_encode_min']}--{n['ratio_encode_max']}), and the whole extraction {n['ratio_extract']} times as long. "
        f"The UNI2-h timing is that of the encoder on our patches; the UNI2-h features of our PANDA experiments come from the "
        f"provider's pipeline, whose cost was not measured. Re-extracted UNI v1 features matched the cached features: median "
        f"per-slide cosine similarity {n['cos_med']}, minimum over all patches {n['cos_min']}, largest absolute difference of a "
        f"feature value {n['mad']}.",
        "",
        f"**(c) Aggregation per slide.** Forward pass of the seed-42 fold-0 model of each configuration (best epoch, attention "
        f"temperature 0.7, inference mode), with the bag already in GPU memory; median of three timed repeats per slide after "
        f"warm-up. PANDA: 50 slides of the training cohort drawn with a fixed seed, the same slides for both encoders "
        f"({n['UNI_PANDA_npatch_median']} patches per slide with our tiling for UNI v1 and {n['UNI2-h_PANDA_npatch_median']} with "
        f"the provider's tiling for UNI2-h, medians). TCGA-PRAD: the 20 Diagnostic Slides with the largest UNI v1 bags "
        f"({n['UNI_TCGA_DX_largest_npatch_min']} to {n['UNI_TCGA_DX_largest_npatch_max']} patches, median "
        f"{n['UNI_TCGA_DX_largest_npatch_median']}); for UNI2-h, random 1536-dimensional features with the same bag sizes and "
        f"coordinates. Time in ms as median [IQR]; maximum over slides after the semicolon. Activation memory: peak allocated "
        f"memory during the forward pass minus the memory allocated before it (MiB, fp32).",
        "",
        "| Encoder | Slides | Configuration | Time fp32 (ms) | Time fp16 autocast (ms) | Activation memory fp32 (MiB) |",
        "|---|---|---|---|---|---|",
        *agg_md,
        "",
        f"Peak allocated GPU memory during aggregation, with all six aggregators of the encoder and the bag in memory (maximum "
        f"over slides and configurations): {peak_line}. The fp32 weights of the six aggregators take {n['UNI_six_w_mib']} MiB "
        f"(UNI v1) and {n['UNI2-h_six_w_mib']} MiB (UNI2-h). On the 20 largest TCGA-PRAD bags, the activation memory of the "
        f"five top-$K$ configurations was identical on every slide.",
        "",
        f"**(d) Total inference time per slide.** On PANDA, the median extraction time plus the median aggregation time was "
        f"{tot_uni} s with UNI v1 and {tot_u2h} s with UNI2-h for every configuration; the aggregator contributed at most "
        f"{share_txt}%. Extraction on TCGA-PRAD was not timed. Extrapolating the PANDA extraction rate per patch "
        f"({n['UNI_extract_s_per_1k_median']} s per 1,000 patches with UNI v1 and {n['UNI2-h_extract_s_per_1k_median']} s with "
        f"UNI2-h) to the UNI v1 bag sizes gives {n['UNI_dx_extrap']} s and {n['UNI2-h_dx_extrap']} s for the median Diagnostic "
        f"Slide ({n['dx_med_patches']} patches), {n['UNI_ts_extrap']} s and {n['UNI2-h_ts_extrap']} s for the median Tissue Slide "
        f"({n['ts_med_patches']} patches) and {n['UNI_lg_extrap']} s and {n['UNI2-h_lg_extrap']} s for the largest Diagnostic "
        f"Slide ({n['lg_patches']} patches). On the ten PANDA slides, the segmentation and patching time grew linearly with the "
        f"number of patches (intercept {n['ols_int']} s, slope {n['ols_slope']} ms per patch, Pearson $r = {n['ols_r']}$). The "
        f"extrapolation does not include reading the $40\\times$ TCGA-PRAD regions of $512 \\times 512$ pixels and resizing them.",
        "",
        f"**(e) Storage.** Features in fp32 with patch coordinates, uncompressed: {n['UNI_bpp']} bytes per patch for UNI v1 "
        f"(1,024 features and {n['UNI_coord_b']} bytes of coordinates, PyTorch serialisation) and {n['UNI2-h_bpp']} bytes for "
        f"UNI2-h (1,536 features and {n['UNI2-h_coord_b']} bytes of coordinates, HDF5).",
        "",
        "| Feature cache | Files | Total (GB) | Median per slide (MB) | Mean per slide (MB) |",
        "|---|---|---|---|---|",
        f"| PANDA, UNI v1 (our pipeline) | {n['pu_files']} | {n['pu_gb2']} | {n['pu_mb']} | {n['pu_mean_mb']} |",
        f"| PANDA, UNI2-h (provider, all PANDA slides) | {n['p2_files']} | {n['p2_gb2']} | {n['p2_mb']} | {n['p2_mean_mb']} |",
        f"| TCGA-PRAD Diagnostic Slides, UNI v1 (our pipeline) | {n['dx_files']} | {n['dx_gb2']} | {n['dx_mb']} | {n['dx_mean_mb']} |",
        f"| TCGA-PRAD Tissue Slides, UNI v1 (our pipeline) | {n['ts_files']} | {n['ts_gb2']} | {n['ts_mb']} | {n['ts_mean_mb']} |",
        "",
        f"For the {n['pu_files']} slides of the training cohort alone, the provider's UNI2-h features occupy "
        f"{n['probe_u2h_9128']} GB (measured in a separate session). The provider's compressed TCGA-PRAD archive of UNI2-h "
        f"features is {n['archive_gb']} GB according to the dataset listing (not measured here).",
        "",
        f"**(f) Encoder versions.** UNI v1: `MahmoodLab/UNI`, default revision `{n['UNI_rev']}` (last changed "
        f"{fmt_date(n['UNI_lastmod'])}), weight file `pytorch_model.bin`, {n['UNI_wbytes']} bytes, SHA-256 `{n['UNI_sha']}`. "
        f"UNI2-h: `MahmoodLab/UNI2-h`, default revision `{n['UNI2-h_rev']}` (last changed {fmt_date(n['UNI2-h_lastmod'])}), "
        f"weight file `pytorch_model.bin`, {n['UNI2-h_wbytes']} bytes, SHA-256 `{n['UNI2-h_sha']}`. Our UNI v1 features were "
        f"extracted in {extraction_months} without a pinned revision; the revision above was the default throughout that period, "
        f"and the re-extraction in (b) reproduced the cached features."])
    for blk in (S15, L2_NEW, L4_NEW, M1_NEW, M2_NEW, R1_NEW, D1_NEW, R1_OPT, D1_OPT):
        assert "---" not in clean(blk).replace("|---", ""), "em dash in prose"
        assert not TOKEN_RE.search(clean(blk))
    for bad in ("R1_06", "R1\\_06", "notebook", "INDEX", "Rule "):
        for blk in (S15, L2_NEW, L4_NEW, M1_NEW, M2_NEW, R1_NEW, R1_OPT, D1_NEW, D1_OPT, L1_NEW, L3_NEW, TABLE.split("\n", 1)[1]):
            assert bad not in clean(blk), (bad, clean(blk)[:80])
    assert "---" not in clean(TABLE)
    # every number in every block came from the registry: no digit outside a marker except fixed protocol words/labels
    USED = []

    # ------------------------------------------------------------ write the fills file
    def pattern(key):
        k = re.sub(r"(?<=/)(fp32|fp16_autocast)_b(64|128)(?=/|$)", "{prec}_b{batch}", key)
        k = re.sub(r"(?<=/)(UNI2-h|UNI)(?=/|$)", "{enc}", k)
        k = re.sub(r"(?<=/)(PANDA|TCGA_DX_largest)(?=/|$)", "{cohort}", k)
        k = re.sub(r"(?<=/)(fp32|fp16_autocast)(?=/|$)", "{prec}", k)
        k = re.sub(r"(?<=/)(SpatialMultRetNet|SpatialMult|SpatialAdd|DualBranch|RetNet|ABMIL)(?=/|$)", "{agg}", k)
        k = re.sub(r"(?<=/)(median|q1|q3|min|max)$", "{stat}", k)
        return k

    def keys_for(text_block):
        hits = names_in(text_block)
        for h in hits:
            if h not in USED:
                USED.append(h)
        if len(hits) <= 25:
            return "\n".join(f"- `{REG[h]['text']}` <- `{REG[h]['key']}`" for h in hits)
        pats = {}
        for h in hits:
            pats.setdefault(pattern(REG[h]["key"]), []).append(h)
        return "\n".join([f"{len(hits)} numbers; key patterns below (each number's exact key is in the registry at the end):", ""]
                         + [f"- `{p}` ({len(v)} numbers)" for p, v in pats.items()])

    def fill(title, key, old, new, note=""):
        f, _ = spans[key]
        return "\n".join([f"### {title}", "", f"File: `{os.path.relpath(files[f], REV)}`, line {line_of(f, old)}. "
                          "Current text (occurs exactly once):", "", "```", old, "```", "", "Replacement:", "", "```", clean(new), "```",
                          "", ("Notes: " + clean(note)) if note else "", "", "JSON keys of the numbers (analysis/r1_06_results.json):",
                          "", keys_for(new) or "- (no numbers)", ""])

    gl = J["gates"]
    gate_lines = "\n".join(f"- {'PASS' if g['pass'] else ('FAIL' if g['critical'] else 'WARN')} {k}" for k, g in gl.items())
    exc = "\n".join(f"- CSV line {r['csv_line']}: {r['quantity']} | {r['cohort'] or '-'} | {r['statistic'] or '-'} | value "
                    f"{r['csv_value']} {r['unit']}: {r['provenance']}; {r['footnote']}" for r in J["excluded_or_footnote_only_rows"])
    out = "\n".join([
        "# Fills for the cost benchmark (R1_06): manuscript, response letter and supplement",
        "",
        f"Generated by `analysis/r1_06_cost.py fills` on {datetime.now(timezone.utc).isoformat(timespec='seconds')} from "
        "`analysis/r1_06_results.json` (every number below is formatted from that JSON; the key of each is listed under its fill). "
        "Every current-text span was asserted to occur exactly once in its file before this file was written. Proposed text "
        "only: nothing in the manuscript was edited.",
        "",
        "## Gates",
        "",
        gate_lines,
        "",
        "## Rows not usable as measurements in the manuscript table (excluded or footnote only)",
        "",
        exc,
        "",
        "## Fills",
        "",
        fill("M1. Methods, UNI v1 weights (repository commit and timm version)", "M1", M1_OLD, M1_NEW,
             f"The extraction period is bounded by the dates of five sampled feature files ({REG['sampled_extraction_dates']['text']}, "
             "UTC); the folders were not listed. The full hashes are set with \\nolinkurl so that xurl can break them (no overfull "
             "lines). Moving the SHA-256 to Supplementary S15 is an option if the paragraph is too long."),
        fill("M2. Methods 2.9, GPU type and slide set; protocol", "M2", M2_OLD, M2_NEW,
             "Both pending markers of this sentence are replaced; the following sentence about the 23.3 GB / 1.5 GB TCGA-PRAD cache "
             "is unchanged and matches the measured cache sizes."),
        fill("R1. Results 3.10, measured costs", "R1", R1_OLD, R1_NEW,
             "Requires the new table (label tab:cost, below). OPTIONAL sentence, AUTHOR DECISION, to append after the "
             "replacement:\n\n```\n" + R1_OPT + "\n```\n\nJSON keys of the optional sentence:\n\n" + keys_for(R1_OPT)),
        fill("R1b. Results 3.10, opening sentence (AUTHOR DECISION)", "R1b", R1b_OLD, R1b_NEW,
             "AUTHOR DECISION: keep the original 'We make no claim about computational efficiency.' or qualify it as "
             "proposed, now that measured costs are reported."),
        fill("D1. Discussion 4.2, cross-reference", "D1", D1_OLD, D1_NEW,
             "OPTIONAL sentence, AUTHOR DECISION, to append:\n\n```\n" + D1_OPT + "\n```\n\nJSON keys of the optional "
             "sentence:\n\n" + keys_for(D1_OPT)),
        fill("L1. Response letter, overview item 5", "L1", L1_OLD, L1_NEW,
             "Table 17 is the number tab:cost takes if it is placed in Section 3.10 after the site-bias table (Table 16 in the "
             "compile of 3 Nov 03:41). Confirm the number at the final compile."),
        fill("L2. Response letter, comment 2.9", "L2", L2_OLD, L2_NEW, "Confirm the table number at the final compile."),
        fill("L3. Response letter, comment 2.9 'Changes in the manuscript'", "L3", L3_OLD, L3_NEW,
             "'Table 12' here meant the cost table; Table 12 is the Karolinska/Radboud table in the current compile. The line "
             "also lists Section 5, but the conclusions contain no cost statement: add one or drop '5' (AUTHOR DECISION)."),
        fill("L4. Response letter, comment 2.15 (UNI v1 checksum and timm version)", "L4", L4_OLD, L4_NEW,
             "The checksum is that of the weight file served by the default revision on the benchmark date; the revision has not "
             "changed since before the extractions, and the re-extraction reproduced the cached features."),
        fill("L5. Response letter, comment 2.15 (UNI2-h checksum; optional addition)", "L5", L5_OLD, L5_NEW,
             "The benchmark recorded the same UNI2-h revision as the letter; this adds its weight-file checksum."),
        fill("S1. Supplementary S15, computational cost (replaces the pending paragraph)", "S1", S1_OLD, S15,
             "The commit hash of the code release is the placeholder <<COMMIT_HASH>>."),
        "## Proposed table (new file `manuscript/tables/tab_cost.tex`)",
        "",
        "No cost table exists yet (no `tab:cost` label in sections or tables). Proposed placement: in `sections/3_results.tex`, "
        "Section 3.10 (`sec:cost`), directly after the paragraph that ends with the R1 fill, as "
        "`\\IfFileExists{tables/tab_cost.tex}{\\input{tables/tab_cost.tex}}{}` like the other generated tables. It would compile as "
        "Table 17 after the site-bias table. Style: booktabs, `\\resizebox{\\textwidth}`, panel rows as `\\multicolumn{5}{l}{\\emph{...}}`, "
        "as in the multi-seed table. Check the PDF for overflow after the first compile.",
        "",
        "```latex",
        clean(TABLE),
        "```",
        "",
        "JSON keys of the numbers in the table:",
        "",
        keys_for(TABLE),
        "",
        "## Registry of every number used above",
        "",
        "| Name | Text | JSON key |",
        "|---|---|---|",
        *[f"| {k} | {REG[k]['text']} | `{REG[k]['key']}` |" for k in USED],
        ""])
    assert not TOKEN_RE.search(out)
    assert MK0 not in out and MK1 not in out and MK2 not in out, "provenance marker leaked into the fills"
    with open(OUT_FILLS, "w", encoding="utf-8") as fh:
        fh.write(out)
    print(f"wrote {OUT_FILLS} ({len(out) / 1e3:.0f} kB); {len(REG)} registered numbers; spans checked: {sorted(spans)}")


def fmt_date(iso_date):
    """'2025-03-06' -> '6 March 2025' (keeps the provenance marker of a registered date)."""
    names = names_in(iso_date)
    d = datetime.strptime(clean(iso_date)[:10], "%Y-%m-%d")
    txt = f"{d.day} {d.strftime('%B')} {d.year}"
    return wrap(names[0], txt) if names else txt


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "analyse"
    if phase == "analyse":
        analyse()
    elif phase == "fills":
        fills()
    else:
        raise SystemExit(__doc__)
