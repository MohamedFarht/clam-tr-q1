"""CPU test of R2_01_coordinate_permutation_and_no_decay.ipynb on tiny synthetic data (no Drive, no GPU, no network).

The notebook's own code cells (read from the generated .ipynb) are executed in one namespace, exactly in notebook order,
with two test shims: after the constants cell (tiny model dimensions: hidden 32, top-K 16, encoder dimensions 24 and 40)
and after the R2_01 tools cell (parameter counts of the tiny models, 6 TCGA slides, 2 loader threads). A synthetic
"Drive" with the real folder layout is written to a temporary folder first: 3 seeds x 2 encoders x 3 spatial
configurations x 5 folds of random-weight checkpoints, their stored out-of-fold predictions (computed here with the
unmodified v20 model, as R1_02n did), run_info.json files, 30 PANDA slides per encoder (.pt for UNI v1, provider .h5 for
UNI2-h; one slide with coordinates above 65,504), 6 TCGA-PRAD DX slides with labels.csv and an R1_08-style
per_fold_probs.csv.

What is checked (each check prints PASS or stops with an AssertionError):
  1  every fold model gives 7 rows per slide (T, P0..P4, N), finite probabilities that sum to 1;
  2  arm T equals the unmodified v20 model (independent forward here);
  3  arm N equals the intended non-spatial computation: SpatialMultRetNet = the v20 RetNet configuration with the same
     weights; SpatialMult / SpatialAdd = a plain softmax(QK^T / sqrt(d)) V implementation written here;
  4  arm P equals the unmodified model with the coordinate rows permuted by the pre-specified rule (computed here);
  5  permuted coordinates leave a model without coordinates unchanged (notebook run_arms on RetNet);
  6  gate: a fold model with corrupted stored predictions is stopped and recorded, without P/N rows; the forward
     variant follows the execution path recorded in run_info.json;
  7  TCGA-PRAD: arm T reproduces the stored predictions; a model with corrupted stored TCGA predictions is stopped
     early; a model that failed the PANDA gate is not run on TCGA;
  8  float32 coordinates: the slide with coordinates above 65,504 gives finite outputs in every arm;
  9  the AMP rule (a non-finite output is recomputed in float32) and the stop on NaN;
 10  resume: a second Run all redoes nothing; after deleting one fold model's output and the last slide of one TCGA
     part file, exactly those are recomputed and the merged files are identical;
 11  DRY_RUN = True completes (one fold model, few slides);
 12  (if r2_01_analysis.py is found, see ANALYSIS_DIR) the local analysis runs on the outputs.

Usage:  python -P test_nb_r2_01.py [--nb PATH] [--keep DIR]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")          # keep the log readable
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE   # tools -> 09-nca-revision -> final-code -> CLAM-master -> root (as make_nb05_uni2h_tcga.py)
NB_NAME = "R2_01_coordinate_permutation_and_no_decay.ipynb"
NB_DEFAULT = HERE / NB_NAME if (HERE / NB_NAME).exists() else HERE.parent / NB_NAME          # next to the test, else one folder up
ANALYSIS_DIR = (HERE if (HERE / "r2_01_analysis.py").exists()
                else PROJECT_ROOT / "papers" / "NCA 2026" / "revision_R2" / "analysis" / "r2_01")

SHIM_A = """
# TEST SHIM A (CPU test only): tiny model dimensions
CONFIG.update({'hidden_dim': 32, 'K': 16, 'ffn_expansion': 2, 'num_heads': 8, 'num_groups': 8})
ENCODER_DIM = {'UNI': 24, 'UNI2-h': 40}
"""
SHIM_B = """
# TEST SHIM B (CPU test only): parameter counts of the tiny models, small cohorts, few loader threads
PANDA_WORKERS, TCGA_WORKERS, TCGA_WINDOW, FLUSH_EVERY = 2, 2, 2, 2
N_TCGA_DX = 6
EXPECTED_PARAMS = {enc: {a: int(sum(p.numel() for p in build_model(f'{a}_bestHP', ENCODER_DIM[enc])[0].parameters()))
                         for a in AGGS} for enc in ENCODER_DIM}
"""
CORRUPT_PANDA = ("UNI", "SpatialAdd_bestHP", 44, 3)          # stored predictions shifted: the gate must stop it
CORRUPT_TCGA = ("SpatialMult_bestHP", 43, 1)                  # stored TCGA probabilities rolled: TCGA gate must stop it
CPU_RESIDENT = (43, "UNI2-h")                                 # run_info says CPU-resident float32 features
SPATIAL = ["SpatialMult_bestHP", "SpatialAdd_bestHP", "SpatialMultRetNet_bestHP"]
SEEDS = (42, 43, 44)
N_PER_FOLD = 6
SIZES = [3, 9, 16, 40, 75, 150]                                # below, at and above top-K = 16
BIG = (2, 4)                                                   # (fold, position): coordinates above 65,504
TCGA_SIZES = [20, 50, 120, 7, 16, 300]
TCGA_LABELS = [1, 2, 3, 4, 5, 3]


def say(*a):
    print(*a, flush=True)


def code_cells(nb_path):
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def with_shims(cells, dry_run=False):
    out, n_a, n_b, n_dry = [], 0, 0, 0
    for s in cells:
        if dry_run and s.startswith("# ---- Configuration ----"):
            assert "\nDRY_RUN = False " in s
            s = s.replace("\nDRY_RUN = False ", "\nDRY_RUN = True  ", 1)
            n_dry += 1
        out.append(s)
        if s.startswith("# ---- Pipeline / model constants"):
            out.append(SHIM_A)
            n_a += 1
        if s.startswith("# ---- R2_01 tools"):
            out.append(SHIM_B)
            n_b += 1
    assert n_a == 1 and n_b == 1 and n_dry == (1 if dry_run else 0), (n_a, n_b, n_dry)
    return out


def run_cells(cells, ns, label, stop_after=None):
    for i, s in enumerate(cells):
        t0 = time.time()
        exec(compile(s, f"<{label} cell {i}>", "exec"), ns)
        first = s.strip().splitlines()[0][:90] if s.strip() else ""
        say(f"----- {label} cell {i} ok ({time.time() - t0:.1f} s): {first}")
        if stop_after and s.lstrip().startswith(stop_after):
            return i
    return None


def slide_ids():
    return [hashlib.md5(f"slide{i}".encode()).hexdigest() for i in range(5 * N_PER_FOLD)]


def build_fake_drive(ns, drive):
    """The real folder layout with tiny synthetic content; stored predictions computed with the unmodified v20 model."""
    torch, np, pd = ns["torch"], ns["np"], ns["pd"]
    F = ns["F"]
    rng = np.random.default_rng(7)
    r1 = f"{drive}/CLAM_TR_Results/revision_R1"
    ids = slide_ids()
    folds = {k: ids[k * N_PER_FOLD:(k + 1) * N_PER_FOLD] for k in range(5)}
    label = {s: i % 6 for i, s in enumerate(ids)}
    bags = {}                                                    # (enc, sid) -> (feats float32, coords int64)
    for enc, dim in ns["ENCODER_DIM"].items():
        fdir = f"{drive}/UNI_features" if enc == "UNI" else f"{drive}/UNI_PANDA_Features"
        os.makedirs(fdir, exist_ok=True)
        for k, fids in folds.items():
            for j, s in enumerate(fids):
                n = SIZES[j]
                f = (rng.standard_normal((n, dim)) + 0.3 * label[s]).astype(np.float32)
                c = np.stack([rng.integers(0, 200, n) * 256, rng.integers(0, 200, n) * 256], 1).astype(np.int64)
                if (k, j) == BIG:
                    c[:, 0] += 50_000                             # up to ~101,000 px: above the float16 maximum
                bags[(enc, s)] = (f, c)
                if enc == "UNI":
                    torch.save({"features": torch.from_numpy(f), "coords": torch.from_numpy(c)}, f"{fdir}/{s}.pt")
                else:
                    ns["write_provider_h5"](f"{fdir}/{s}.h5", f, c)
    hp_best = dict(ns["HP_SETS"]["best"])
    n_ck = 0
    for seed in SEEDS:
        for enc, dim in ns["ENCODER_DIM"].items():
            base = f"{r1}/seed{seed}_nested/{enc}"
            os.makedirs(f"{base}/checkpoints", exist_ok=True)
            os.makedirs(f"{base}/predictions", exist_ok=True)
            path = "cpu_resident_sequential_folds" if (seed, enc) == CPU_RESIDENT else "gpu_packed_parallel_folds"
            json.dump({"execution_path": path, "sessions": [{"execution_path": path}],
                       "path_info": {"coords_check": {"coords_dtype": "float32"}}}, open(f"{base}/run_info.json", "w"))
            exps = SPATIAL + (["RetNet_bestHP"] if (seed, enc) == (42, "UNI") else [])
            for xi, exp in enumerate(exps):
                for k in range(5):
                    torch.manual_seed(1000 * seed + 10 * k + xi + (100 if enc == "UNI2-h" else 0))
                    model, hp = ns["build_model"](exp, dim, hp_best)
                    with torch.no_grad():                        # larger attention logits: the decay then matters
                        for name, prm in model.named_parameters():
                            if ".W_Q." in name or ".W_K." in name:
                                prm.mul_(4.0)
                    model.eval()
                    ck = {"model_state_dict": {a: b.clone() for a, b in model.state_dict().items()}, "hp": dict(hp),
                          "config": {"protocol": "R1_nested_inner_val_v1"}, "seed": seed, "fold": k,
                          "selected_epoch": 3 + k, "exp_name": exp}
                    torch.save(ck, f"{base}/checkpoints/{exp}_seed{seed}_fold{k}_selected.pt")
                    n_ck += 1
                    probs = []
                    for s in folds[k]:
                        f, c = bags[(enc, s)]
                        x = torch.from_numpy(f)
                        if (seed, enc) != CPU_RESIDENT:
                            x = x.half().float()                 # R1_02n GPU packing: features in float16
                        with torch.no_grad():
                            out = (model(x, torch.from_numpy(c.astype(np.float32)), hp["attention_temperature"])
                                   if model.needs_coords else model(x, temperature=hp["attention_temperature"]))
                        probs.append(F.softmax(out.float(), dim=-1).numpy().astype(float).tolist())
                    preds = [int(np.argmax(p)) for p in probs]
                    if (enc, exp, seed, k) == CORRUPT_PANDA:
                        preds = [(p + 3) % 6 for p in preds]
                    y = [label[s] for s in folds[k]]
                    rec = {"slide_ids": folds[k], "labels": y, "predictions": preds, "probs": probs,
                           "selection_metric": "inner_val_qwk", "selected_epoch": 3 + k,
                           "outer_qwk_at_selected": ns["qwk_v20"](y, preds), "seed": seed, "fold": k, "hp": dict(hp)}
                    json.dump(rec, open(f"{base}/predictions/{exp}_fold{k}_predictions.json", "w"))
    # TCGA-PRAD: labels.csv, UNI v1 features, R1_08 per_fold_probs.csv (fp32 forward, unrounded features)
    tdir = f"{drive}/CLAM_TR_Features/TCGA_PRAD/uni_20x"
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(f"{drive}/TCGA_PRAD", exist_ok=True)
    t_ids = [f"TCGA-T{i}-000{i}-01Z-00-DX1.F{i}AB" for i in range(6)]
    t_bags = {}
    for i, s in enumerate(t_ids):
        n = TCGA_SIZES[i]
        f = (rng.standard_normal((n, 24)) + 0.3 * TCGA_LABELS[i]).astype(np.float32)
        c = np.stack([rng.integers(0, 400, n) * 256, rng.integers(0, 400, n) * 256], 1).astype(np.int64)
        t_bags[s] = (f, c)
        torch.save({"features": torch.from_numpy(f), "coords": torch.from_numpy(c)}, f"{tdir}/{s}.pt")
    pd.DataFrame({"slide_id": t_ids, "gdc_file_uuid": [f"u{i}" for i in range(6)], "isup_grade": TCGA_LABELS}).to_csv(
        f"{drive}/TCGA_PRAD/labels.csv", index=False)
    rows = []
    for seed in SEEDS:
        base = f"{r1}/seed{seed}_nested/UNI"
        for exp in SPATIAL + (["RetNet_bestHP"] if seed == 42 else []):
            for k in range(5):
                ck = torch.load(f"{base}/checkpoints/{exp}_seed{seed}_fold{k}_selected.pt", weights_only=False)
                model, hp = ns["build_model"](exp, 24, ck["hp"])
                model.load_state_dict(ck["model_state_dict"])
                model.eval()
                for i, s in enumerate(t_ids + ["TCGA-TS0-0000-11A-01-TS1.X", "TCGA-TS1-0000-11A-01-TS1.Y"]):
                    cohort = "DX" if i < 6 else "TS"
                    f, c = t_bags[s] if cohort == "DX" else t_bags[t_ids[0]]
                    with torch.no_grad():
                        x, cc = torch.from_numpy(f), torch.from_numpy(c.astype(np.float32))
                        out = model(x, cc, hp["attention_temperature"]) if model.needs_coords else model(x, temperature=hp["attention_temperature"])
                    p = F.softmax(out.float(), dim=-1).numpy().astype(float)
                    if (exp, seed, k) == CORRUPT_TCGA:
                        p = np.roll(p, 1)
                    rows.append({"protocol": "nested", "seed": seed, "exp": exp, "fold": k, "slide_id": s,
                                 "label": TCGA_LABELS[i] if cohort == "DX" else 0, "cohort": cohort,
                                 "feature_source": "uni_v1_ours", "encoder": "UNI", "n_patches": int(f.shape[0]), "ms": 1.0,
                                 **{f"prob_{j}": float(p[j]) for j in range(6)}})
    os.makedirs(f"{r1}/tcga_uni_nested", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{r1}/tcga_uni_nested/per_fold_probs.csv", index=False)
    say(f"fake Drive written: {n_ck} checkpoints, {len(ids)} PANDA slides per encoder, {len(t_ids)} TCGA DX slides, "
        f"{len(rows)} R1_08 rows")
    return {"folds": folds, "label": label, "bags": bags, "t_ids": t_ids, "t_bags": t_bags}


def plain_reference_logits(ns, model, x, temp):
    """Independent implementation of the decay-free forward of a standalone spatial configuration: v20 DualBranchModel
    with every spatial head replaced by softmax(QK^T * scale) V (written here, not taken from the notebook)."""
    torch = ns["torch"]
    h = model.feature_transform(x)
    a = model.attention(h, temp)
    a_s = torch.softmax(a, dim=0)
    idx = torch.topk(a, min(model.K, h.size(0))).indices
    m_clam = torch.sum(a_s[idx].unsqueeze(-1) * h[idx], dim=0)
    hk = h[idx]
    outs = []
    for head in model.retention_module.heads:
        q, k_, v = head.W_Q(hk), head.W_K(hk), head.W_V(hk)
        outs.append(torch.softmax(q @ k_.T * head.scale, dim=-1) @ v)
    z = model.retention_module.output_proj(torch.cat(outs, dim=-1))
    return model.classifier(m_clam + z.mean(dim=0))


def independent_checks(ns, fake, drive, out):
    """Checks 2, 3, 4, 8 on the stored outputs with forward passes written in this test."""
    torch, np, pd = ns["torch"], ns["np"], ns["pd"]
    F = ns["F"]
    r1 = f"{drive}/CLAM_TR_Results/revision_R1"
    worst = {"T": 0.0, "P": 0.0, "N": 0.0}
    n_models, n_big = 0, 0
    for seed in SEEDS:
        for enc, dim in ns["ENCODER_DIM"].items():
            for exp in SPATIAL:
                for k in range(5):
                    rec = json.load(open(f"{out}/records/panda__{enc}__{exp}__seed{seed}__fold{k}.json"))
                    if (enc, exp, seed, k) == CORRUPT_PANDA:
                        continue
                    assert rec["status"] == "done", rec["key"]
                    df = pd.read_csv(f"{out}/panda/{enc}/{exp}_seed{seed}_fold{k}.csv.gz", dtype={"slide_id": str})
                    ck = torch.load(f"{r1}/seed{seed}_nested/{enc}/checkpoints/{exp}_seed{seed}_fold{k}_selected.pt",
                                    weights_only=False)
                    model, hp = ns["build_model"](exp, dim, ck["hp"])
                    model.load_state_dict(ck["model_state_dict"])
                    model.eval()
                    temp = hp["attention_temperature"]
                    if exp.startswith("SpatialMultRetNet"):
                        ref, _ = ns["build_model"]("RetNet_bestHP", dim, ck["hp"])
                        ref.load_state_dict(ck["model_state_dict"], strict=True)
                        ref.eval()
                    rounded = rec["variant"] == "r1_02n_eval"
                    for s in fake["folds"][k]:
                        f, c = fake["bags"][(enc, s)]
                        x = torch.from_numpy(f)
                        x = x.half().float() if rounded else x
                        cc = torch.from_numpy(c.astype(np.float32))
                        g = df[df["slide_id"] == s]
                        with torch.no_grad():
                            pt = F.softmax(model(x, cc, temp).float(), dim=-1).numpy()
                            if exp.startswith("SpatialMultRetNet"):
                                pn = F.softmax(ref(x, temperature=temp).float(), dim=-1).numpy()
                            else:
                                pn = F.softmax(plain_reference_logits(ns, model, x, temp).float(), dim=-1).numpy()
                            for p in range(5):
                                perm = np.random.default_rng([20261205, zlib.crc32(s.encode()), p]).permutation(len(f))
                                pp = F.softmax(model(x, cc[torch.from_numpy(perm)], temp).float(), dim=-1).numpy()
                                row = g[(g["arm"] == "P") & (g["perm"] == p)]
                                assert len(row) == 1
                                worst["P"] = max(worst["P"], float(np.abs(row[ns["PROB_COLS"]].to_numpy(float)[0] - pp).max()))
                        rt, rn = g[g["arm"] == "T"], g[g["arm"] == "N"]
                        assert len(rt) == 1 and len(rn) == 1
                        worst["T"] = max(worst["T"], float(np.abs(rt[ns["PROB_COLS"]].to_numpy(float)[0] - pt).max()))
                        worst["N"] = max(worst["N"], float(np.abs(rn[ns["PROB_COLS"]].to_numpy(float)[0] - pn).max()))
                    big = rec["largest_coordinate_check"]
                    if big["above_float16_max"]:
                        n_big += 1
                        assert big["finite"] and big["slide"] == fake["folds"][BIG[0]][BIG[1]], big
                    n_models += 1
    say(f"   {n_models} fold models re-computed here: max |dp| arm T vs unmodified model {worst['T']:.1e}, arm N vs "
        f"plain reference {worst['N']:.1e}, arm P vs permuted forward {worst['P']:.1e}; {n_big} fold models saw coordinates above 65,504")
    assert worst["T"] <= 1e-9 and worst["N"] <= 1e-9 and worst["P"] <= 1e-9, worst
    assert n_models == 89 and n_big == 18, (n_models, n_big)          # 18 = 2 encoders x 3 configs x 3 seeds (fold 2)


def check_outputs(ns, out, drive):
    """Checks 1, 6, 7 on the records and merged files of a full run."""
    pd, np = ns["pd"], ns["np"]
    P = ns["PROB_COLS"]
    allp = pd.read_csv(f"{out}/panda_arms_all.csv.gz", dtype={"slide_id": str})
    assert len(allp) == 89 * N_PER_FOLD * 7, len(allp)
    assert np.isfinite(allp[P].to_numpy(float)).all() and np.abs(allp[P].to_numpy(float).sum(1) - 1).max() < 1e-5
    per = allp.groupby(["encoder", "exp", "seed", "fold", "slide_id"]).apply(
        lambda g: tuple(sorted(zip(g["arm"], g["perm"]))), include_groups=False)
    want = tuple(sorted([("T", -1), ("N", -1)] + [("P", p) for p in range(5)]))
    assert (per == want).all(), "arms/permutations incomplete"
    A = allp[P].to_numpy(float)
    assert (allp["pred_argmax"].to_numpy() == A.argmax(1)).all()
    assert np.allclose(allp["expected_grade"].to_numpy(), (A * np.arange(6)).sum(1), atol=1e-12)
    say("   check 1 PASS: 89 fold models x 6 slides x 7 arms, finite, rows sum to 1, decoded columns consistent")
    # the arms must really differ from arm T in every spatial configuration (otherwise checks 3 and 4 have no power)
    idx = ["encoder", "exp", "seed", "fold", "slide_id"]
    t = allp[allp["arm"] == "T"].set_index(idx)[P]
    for exp in SPATIAL:
        for arm in ("P", "N"):
            a = allp[(allp["arm"] == arm) & (allp["exp"] == exp)].set_index(idx)[P]
            dmax = float((a - t.reindex(a.index)).abs().to_numpy().max())
            assert dmax > 1e-4, f"{exp} arm {arm}: max |p - p_T| = {dmax}: the arm does not change the output"
            say(f"   {exp:26s} arm {arm}: max |p - p_T| = {dmax:.1e} (the arm changes the output; the checks below agree to 1e-9)")
    recs = {}
    for seed in SEEDS:
        for enc in ("UNI", "UNI2-h"):
            for exp in SPATIAL:
                for k in range(5):
                    recs[(enc, exp, seed, k)] = json.load(open(f"{out}/records/panda__{enc}__{exp}__seed{seed}__fold{k}.json"))
    bad = recs[CORRUPT_PANDA]
    assert bad["status"] == "gate_failed" and bad["variant"] is None and len(bad["tried"]) == 3, bad
    assert not os.path.exists(f"{out}/panda/{CORRUPT_PANDA[0]}/{CORRUPT_PANDA[1]}_seed{CORRUPT_PANDA[2]}_fold{CORRUPT_PANDA[3]}.csv.gz")
    for key, r in recs.items():
        if key == CORRUPT_PANDA:
            continue
        want_v = "amp_fp32in_eval" if (key[2], key[0]) == CPU_RESIDENT else "r1_02n_eval"
        assert r["status"] == "done" and r["variant"] == want_v, (key, r["variant"])
        t = r["tried"][want_v]
        assert t["agreement"] == 1.0 and t["abs_dqwk"] == 0.0 and t["max_abs_prob_diff"] <= 1e-6, (key, t)
        assert r["arm_n_check"]["pass"] and all(r["arm_n_check"]["bitwise"].values()), (key, r["arm_n_check"])
        assert r["head_gammas"] == [0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995] and r["attention_temperature"] == 0.7
    say(f"   check 6 PASS: corrupted fold model stopped by the gate (tried {list(bad['tried'])}, no output); variant "
        f"'amp_fp32in_eval' for the CPU-resident run, 'r1_02n_eval' elsewhere; arm-N checks bitwise on all 89")
    trecs = {}
    for seed in SEEDS:
        for exp in SPATIAL:
            for k in range(5):
                p = f"{out}/tcga/records/tcga__UNI__{exp}__seed{seed}__fold{k}.json"
                trecs[(exp, seed, k)] = json.load(open(p)) if os.path.exists(p) else None
    assert trecs[CORRUPT_PANDA[1:]] is None, "the fold model that failed the PANDA gate was run on TCGA"
    tb = trecs[CORRUPT_TCGA]
    assert tb["status"] == "gate_failed" and tb["stopped_early"] and tb["n_argmax_disagreements"] == 1, tb
    for key, r in trecs.items():
        if r is None or key == CORRUPT_TCGA:
            continue
        assert r["status"] == "done" and r["agreement"] == 1.0 and r["max_abs_prob_diff"] <= 1e-6, (key, r)
    allt = pd.read_csv(f"{out}/tcga_arms_all.csv.gz", dtype={"slide_id": str})
    assert len(allt) == 43 * 6 * 7, len(allt)
    assert np.isfinite(allt[P].to_numpy(float)).all()
    say("   check 7 PASS: TCGA arm T = stored R1_08 predictions (43 fold models); corrupted model stopped after its first "
        "disagreement; the PANDA-gate failure was not run on TCGA; 43 x 6 x 7 rows")
    return allp, allt


def unit_checks(ns):
    """Checks 5 and 9 with the notebook's own functions."""
    torch, np = ns["torch"], ns["np"]
    m, hp = ns["build_model"]("RetNet_bestHP", 24)
    m.eval()
    g = torch.Generator().manual_seed(3)
    f = torch.randn(40, 24, generator=g).numpy()
    c = (torch.rand(40, 2, generator=g) * 90000).numpy()
    x, cc = ns["to_device_inputs"](f, c, "fp32")
    perms = {p: torch.from_numpy(ns["perm_indices"]("u", 40, p)) for p in range(5)}
    P, fb = ns["run_arms"](m, x, cc, 0.7, "fp32", ns["SPECS_T"] + ns["SPECS_PN"][:5], perms)
    assert float(np.abs(P[1:] - P[0]).max()) == 0.0 and not fb.any()
    say("   check 5 PASS: permuted coordinates leave RetNet (no coordinates) bitwise unchanged")

    class Flaky(torch.nn.Module):
        needs_coords = False

        def __init__(self, fail_calls):
            super().__init__()
            self.calls, self.fail_calls = 0, fail_calls

        def forward(self, x, coords=None, temperature=1.0):
            self.calls += 1
            if self.calls in self.fail_calls:
                return torch.full((6,), float("nan"))
            return torch.arange(6.0)

    P, fb = ns["run_arms"](Flaky({1}), x, cc, 0.7, "amp_fp32in_eval", ns["SPECS_T"], {})
    assert fb.tolist() == [True] and np.isfinite(P).all()
    try:
        ns["run_arms"](Flaky({1, 2}), x, cc, 0.7, "amp_fp32in_eval", ns["SPECS_T"], {})
        raise AssertionError("NaN after the float32 recomputation did not stop")
    except FloatingPointError:
        pass
    try:
        ns["run_arms"](Flaky({1}), x, cc, 0.7, "fp32", ns["SPECS_T"], {})
        raise AssertionError("NaN in the fp32 variant did not stop")
    except FloatingPointError:
        pass
    say("   check 9 PASS: AMP variant recomputes a non-finite output in float32 (flag set); NaN that persists stops the run")
    # the decay switch is undone even when the forward raises inside the block
    sm, _ = ns["build_model"]("SpatialAdd_bestHP", 24)
    try:
        with ns["decay_off"](sm):
            raise RuntimeError("inside")
    except RuntimeError:
        pass
    assert all("forward" not in h.__dict__ for h in ns["spatial_heads"](sm))
    say("   decay switch removed after an exception inside the block: PASS")


def snapshot(out):
    return {p: os.path.getmtime(p) for p in (f"{out}/panda_arms_all.csv.gz",)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default=str(NB_DEFAULT))
    ap.add_argument("--keep", default=None, help="folder for the synthetic Drive and outputs (kept); default: temporary")
    a = ap.parse_args()
    t_start = time.time()
    tmp = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="r2_01_test_"))
    if tmp.exists() and a.keep:
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    drive = str(tmp / "drive").replace("\\", "/")
    out = str(tmp / "out").replace("\\", "/")
    out_dry = str(tmp / "out_dry").replace("\\", "/")
    os.makedirs(drive, exist_ok=True)
    os.environ["R2_DRIVE"], os.environ["R2_OUT"] = drive, out
    import torch
    torch.set_num_threads(1)
    cells = with_shims(code_cells(a.nb))
    say(f"notebook {a.nb}: {len(cells)} code cells with the two test shims; synthetic Drive {drive}")
    say("NOTE: every full run below prints one 'GATE FAILED' and one 'TCGA GATE FAILED' block. They are the two fold "
        "models corrupted on purpose (checks 6 and 7) and are expected.")

    # ---- run 1: Run all (the synthetic Drive is written after the definitions, before Step 1) ----
    ns = {"__name__": "r2_01_test"}
    i_tools = run_cells(cells, ns, "run1", stop_after="# TEST SHIM B")
    fake = build_fake_drive(ns, drive)
    run_cells(cells[i_tools + 1:], ns, "run1")
    assert ns["STATS"]["panda_models_run"] == 90 and ns["STATS"]["tcga_slides_run"] == 6, ns["STATS"]
    say("\n== checks on run 1 ==")
    ck = "UNI|SpatialAdd_bestHP|seed44|fold3"
    st_ = ns["PANDA_STATUS"]
    assert len(st_) == 90 and ns["PANDA_FAILED"] == [ck] and sum(v == "done" for v in st_.values()) == 89, (len(st_), ns["PANDA_FAILED"])
    assert ns["TCGA_SUMMARY"]["skipped_panda_gate"] == [ck], ns["TCGA_SUMMARY"]["skipped_panda_gate"]
    assert ns["TCGA_SUMMARY"]["failed"] == ["UNI|SpatialMult_bestHP|seed43|fold1"], ns["TCGA_SUMMARY"]["failed"]
    say("   status bookkeeping PASS: 90 distinct fold-model keys (encoder included), 89 done, 1 stopped by the PANDA gate, "
        "1 stopped by the TCGA gate")
    allp1, allt1 = check_outputs(ns, out, drive)
    independent_checks(ns, fake, drive, out)
    say("   checks 2, 3, 4, 8 PASS: arm T = unmodified model, arm N = plain reference, arm P = permuted forward, "
        "coordinates above 65,504 finite")
    unit_checks(ns)
    st = json.load(open(f"{out}/checks/startup_checks.json"))
    assert all(v["pass"] for v in st["checks"].values()) and len(st["checks"]) == 8
    h5 = json.load(open(f"{out}/checks/h5_reader_check.json"))
    assert h5["pass"] and len(h5["slides"]) == 2
    say(f"   start-up checks PASS ({len(st['checks'])} entries); UNI2-h in-memory .h5 reader = h5py path reader on 2 slides")
    del ns
    import gc
    gc.collect()

    # ---- run 2: Run all again: nothing is redone ----
    say("\n== run 2: Run all again (resume with everything finished) ==")
    m0 = snapshot(out)
    ns = {"__name__": "r2_01_test"}
    run_cells(cells, ns, "run2")
    assert ns["STATS"]["panda_models_run"] == 0 and ns["STATS"]["panda_models_reused"] == 90 and ns["STATS"]["tcga_slides_run"] == 0, ns["STATS"]
    pd = ns["pd"]
    pd.testing.assert_frame_equal(pd.read_csv(f"{out}/panda_arms_all.csv.gz", dtype={"slide_id": str}), allp1)
    pd.testing.assert_frame_equal(pd.read_csv(f"{out}/tcga_arms_all.csv.gz", dtype={"slide_id": str}), allt1)
    say(f"   check 10a PASS: 0 fold models and 0 TCGA slides recomputed; merged files identical (merge file rewritten: "
        f"{snapshot(out) != m0})")
    del ns
    gc.collect()

    # ---- run 3: delete one fold model's output and the last TCGA slide of one part file ----
    say("\n== run 3: partial resume ==")
    gone = ("UNI2-h", "SpatialMult_bestHP", 42, 1)
    os.remove(f"{out}/records/panda__{gone[0]}__{gone[1]}__seed{gone[2]}__fold{gone[3]}.json")
    os.remove(f"{out}/panda/{gone[0]}/{gone[1]}_seed{gone[2]}_fold{gone[3]}.csv.gz")
    part = f"{out}/tcga/parts/SpatialMultRetNet_bestHP_seed42_fold0.csv"
    dfp = pd.read_csv(part, dtype={"slide_id": str})
    last = sorted(dfp["slide_id"].unique())[-1]
    dfp[dfp["slide_id"] != last].to_csv(part, index=False)
    ns = {"__name__": "r2_01_test"}
    run_cells(cells, ns, "run3")
    assert ns["STATS"]["panda_models_run"] == 1 and ns["STATS"]["tcga_slides_run"] == 1, ns["STATS"]
    pd.testing.assert_frame_equal(pd.read_csv(f"{out}/panda_arms_all.csv.gz", dtype={"slide_id": str}), allp1)
    pd.testing.assert_frame_equal(pd.read_csv(f"{out}/tcga_arms_all.csv.gz", dtype={"slide_id": str}), allt1)
    say("   check 10b PASS: exactly 1 fold model and 1 TCGA slide recomputed; merged files identical to run 1")
    del ns
    gc.collect()

    # ---- run 4: DRY_RUN = True ----
    say("\n== run 4: DRY_RUN = True ==")
    os.environ["R2_OUT"] = out_dry
    ns = {"__name__": "r2_01_test"}
    run_cells(with_shims(code_cells(a.nb), dry_run=True), ns, "dry")
    assert ns["DRY_RUN"] and len(ns["RUN_ENTRIES"]) == 1 and ns["STATS"]["panda_models_run"] == 1
    d = pd.read_csv(f"{out_dry}/panda_arms_all.csv.gz", dtype={"slide_id": str})
    t = pd.read_csv(f"{out_dry}/tcga_arms_all.csv.gz", dtype={"slide_id": str})
    assert len(d) == 6 * 7 and len(t) == 3 * 7, (len(d), len(t))
    assert json.load(open(f"{out_dry}/checks/h5_reader_check.json"))["pass"]
    say("   check 11 PASS: dry run = 1 fold model, 6 PANDA slides x 7 arms, 3 TCGA slides x 7 arms, .h5 reader check")
    os.environ["R2_OUT"] = out
    del ns
    gc.collect()

    # ---- analysis integration ----
    ana = ANALYSIS_DIR / "r2_01_analysis.py"
    if ana.exists():
        say(f"\n== check 12: local analysis ({ana}) on the outputs of run 1 ==")
        sys.path.insert(0, str(ANALYSIS_DIR))
        import r2_01_analysis as A
        res = A.main(["--out-root", out, "--nested-root", f"{drive}/CLAM_TR_Results/revision_R1",
                      "--r1-08-csv", f"{drive}/CLAM_TR_Results/revision_R1/tcga_uni_nested/per_fold_probs.csv",
                      "--multiseed", "none", "--r1-08-results", "none", "--dest", str(tmp / "analysis"),
                      "--allow-incomplete"])
        assert res["checks"]["n_failed"] == 0, res["checks"]
        assert res["panda"]["n_models_done"] == 89 and res["tcga"]["n_models_done"] == 43, (res["panda"]["n_models_done"], res["tcga"]["n_models_done"])
        say(f"   check 12 PASS: analysis read 89 PANDA and 43 TCGA fold models, {res['checks']['n_passed']} reproduction "
            f"checks passed, report {tmp / 'analysis' / 'r2_01_report.md'}")
    else:
        say(f"\n(check 12 skipped: {ana} not found)")
    try:
        import psutil
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None) or getattr(mi, "rss", 0)          # peak working set on Windows
        say(f"peak memory of the test process: {peak / 1e6:.0f} MB")
    except Exception as err:
        say(f"peak memory not available ({type(err).__name__})")
    say(f"\nALL CHECKS PASSED in {(time.time() - t_start) / 60:.1f} min (synthetic data in {tmp})")
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
