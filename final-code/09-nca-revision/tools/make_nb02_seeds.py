"""Build the four multi-seed training notebooks for the NCA revision (Reviewer 2 comments 1, 2, 12).

Each is a copy of the ORIGINAL v20 notebook for that encoder (so the training protocol is
identical to the published runs), with only these changes:
  - SEED 42 -> 43 or 44 (global torch / numpy / random seed);
  - results go to CLAM_TR_Results/revision_R1/seed{SEED}/ (original v20 results untouched);
  - local resume folder is seed-specific (two seeds in one Colab session cannot collide);
  - the tuned learning rate of the original runs (best_lr.json, 2e-4) is reused, so no new LR sweep;
  - only the six bestHP configurations run, most important first;
  - the Hugging Face token is removed (features are pre-extracted; no download needed);
  - all old outputs are cleared.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
BASE = {"UNI": ROOT / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI_Colab.ipynb",
        "UNI2-h": ROOT / "CLAM-master/final-code/04-final-v20/CLAM_TR_v20_UNI2h_Colab.ipynb"}
OUT_DIR = ROOT / "CLAM-master/final-code/09-nca-revision"
RUNS = [("a", 43, "UNI"), ("b", 44, "UNI"), ("c", 43, "UNI2-h"), ("d", 44, "UNI2-h")]
HOURS = {"UNI": "about 10 h (T4 or L4)", "UNI2-h": "about 15-23 h (use L4 or A100 so the features fit on the GPU)"}

NEW_EXPERIMENTS = """EXPERIMENTS = [
    # NCA revision R1: bestHP only, most important first (ABMIL / RetNet / SpatialMultRetNet answer
    # Reviewer 2 comments 1 and 2; the other three complete the 6-aggregator factorial).
    ('ABMIL_bestHP',             'best'),
    ('RetNet_bestHP',            'best'),
    ('SpatialMultRetNet_bestHP', 'best'),
    ('DualBranch_bestHP',        'best'),
    ('SpatialMult_bestHP',       'best'),
    ('SpatialAdd_bestHP',        'best'),
]"""

LR_COPY = """# NCA revision R1: reuse the tuned learning rate of the original v20 runs (2e-4), so
# lr_quick_test() skips the LR sweep and every seed trains with the same hyperparameters.
for _enc in ACTIVE_ENCODERS:
    _src = f'/content/drive/MyDrive/CLAM_TR_Results/v20_fullscale/{_enc}/best_lr.json'
    _dst_dir = os.path.join(BASE_RESULTS_DIR, _enc)
    os.makedirs(_dst_dir, exist_ok=True)
    if not os.path.exists(os.path.join(_dst_dir, 'best_lr.json')):
        shutil.copy2(_src, os.path.join(_dst_dir, 'best_lr.json'))
        print(f'Copied original tuned LR file for {_enc}')

# Initialize with first active encoder
set_encoder(ACTIVE_ENCODERS[0])"""


def replace_once(text, old, new, where):
    n = text.count(old)
    assert n == 1, f"{where}: expected 1 match for {old[:60]!r}, found {n}"
    return text.replace(old, new)


def build(tag, seed, enc):
    nb = json.loads(BASE[enc].read_text(encoding="utf-8"))
    cells = nb["cells"]

    c4 = "".join(cells[4]["source"])
    c4 = re.sub(r'HF_TOKEN = "hf_[A-Za-z0-9]+"[^\n]*',
                'HF_TOKEN = None  # not needed for this run: PANDA features are already extracted', c4)
    c4 = replace_once(c4, 'hf_login(token=HF_TOKEN)\nprint("HuggingFace: Logged in")',
                      'if HF_TOKEN:\n    hf_login(token=HF_TOKEN)\n    print("HuggingFace: Logged in")', "cell 4")
    c4 = replace_once(c4, "SEED = 42\n", f"SEED = {seed}  # NCA revision R1 extra training seed (original runs used 42)\n", "cell 4")
    cells[4]["source"] = c4

    c6 = "".join(cells[6]["source"])
    c6 = re.sub(r"ACTIVE_ENCODERS = \[[^\]]*\][^\n]*", f"ACTIVE_ENCODERS = ['{enc}']", c6, count=1)
    c6 = replace_once(c6, "BASE_RESULTS_DIR = '/content/drive/MyDrive/CLAM_TR_Results/v20_fullscale'",
                      "BASE_RESULTS_DIR = f'/content/drive/MyDrive/CLAM_TR_Results/revision_R1/seed{SEED}'", "cell 6")
    c6 = replace_once(c6, "CHECKPOINT_DIR = f'/content/local_checkpoints/{encoder_name}'",
                      "CHECKPOINT_DIR = f'/content/local_checkpoints/seed{SEED}/{encoder_name}'", "cell 6")
    c6 = replace_once(c6, "    'seed': 42,", "    'seed': SEED,", "cell 6")
    c6 = re.sub(r"EXPERIMENTS = \[\n.*?\n\]", NEW_EXPERIMENTS, c6, count=1, flags=re.S)
    c6 = replace_once(c6, "# Initialize with first active encoder\nset_encoder(ACTIVE_ENCODERS[0])", LR_COPY, "cell 6")
    cells[6]["source"] = c6

    intro = f"""# NCA revision R1-02{tag}: extra training seed {seed}, encoder {enc}

**Answers:** Reviewer 2 comments 1 (interaction test), 2 (fold dependence) and 12 (multiple seeds).

This is the original v20 {enc} notebook with only these changes: seed {seed} instead of 42; results saved to `CLAM_TR_Results/revision_R1/seed{seed}/{enc}/` (the published v20 results are never touched); the original tuned learning rate (2e-4) is reused so no new LR sweep runs; only the six bestHP configurations are trained (ABMIL, RetNet and SpatialMultRetNet first); no Hugging Face token is needed.

**How to run:** Runtime -> Change runtime type -> GPU ({'L4 or A100, High-RAM' if enc == 'UNI2-h' else 'T4 or L4, High-RAM'}), then Runtime -> Run all. Expected time: {HOURS[enc]}. If Colab disconnects, open it again and Run all; it resumes from the last saved epoch.

**Run the four seed notebooks (02a-02d) in parallel sessions if Colab allows it.**"""
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": intro})

    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
        if isinstance(c["source"], str):
            c["source"] = c["source"].splitlines(keepends=True)
    nb.setdefault("metadata", {}).setdefault("colab", {})["gpuType"] = "A100" if enc == "UNI2-h" else "L4"
    nb["metadata"]["accelerator"] = "GPU"

    out = OUT_DIR / f"R1_02{tag}_seed{seed}_{enc.replace('-', '')}.ipynb"
    text = json.dumps(nb, indent=1, ensure_ascii=False)
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", text), "token left in notebook"
    out.write_text(text, encoding="utf-8")
    print("wrote", out.name)


for tag, seed, enc in RUNS:
    build(tag, seed, enc)
