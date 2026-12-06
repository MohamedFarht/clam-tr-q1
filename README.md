# Anonymous Code Snapshot for Q1 NCA 2026 Paper

**Manuscript:** *Encoder × Aggregator Co-Selection for Cross-Cohort Prostate Cancer Grading: External Validation on TCGA-PRAD*
**Submission:** Neural Computing and Applications, Springer Nature (in review)
**Anonymous repo URL:** see manuscript Methods §2.6 reproducibility section

This snapshot contains the implementation, audit scripts, and figure-rendering scripts that reproduce every numerical result in the manuscript.

---

<!-- revision-r1:begin -->
## Revision (November 2026)

This section describes the code added for the revision. All new runs use the 9,128-slide PANDA cohort, the unchanged five outer folds of the PANDA first-place solution and the published best-HP configurations. New training runs use nested model selection: an inner validation split of 10% of the outer-training slides (stratified on ISUP grade and data provider) decides early stopping and the selected epoch, and the outer fold is evaluated for monitoring only. The notebooks write their outputs to `CLAM_TR_Results/revision_R1/` on Google Drive.

```
final-code/09-nca-revision/                            Colab notebooks of the revision runs (outputs cleared)
final-code/09-nca-revision/tools/                      notebook generators, shared modules inserted verbatim into the notebooks, CPU tests
final-code/07-q1-sprint/tcga_prad_benign_manifest.tsv  GDC response for the 118 benign TCGA-PRAD Tissue Slides (Supplementary S7)
scripts/revision_R1/analysis/                          local analysis scripts with their small result files (JSON, CSV, Markdown)
scripts/revision_R1/manuscript/                        figure scripts (figures_new/) and the TikZ source of the architecture figure (figures/)
```

### Notebooks (`final-code/09-nca-revision/`)

| Notebook | What it does | Used for |
|---|---|---|
| `R1_00_timing_probe.ipynb` | Feature preload time, GPU memory and seconds per epoch of ABMIL and RetNet (2 epochs, fold 0) for both encoders | Run planning; the report is also read by the cost analysis |
| `R1_01_tcga_inference_all_uni_configs.ipynb` | TCGA-PRAD inference of the six UNI v1 configurations (30 published fold models, best and last epoch) behind a gate that reproduces the published RetNet results; PANDA out-of-fold re-inference; bag-size subsampling; inference-time top-K sweep; attention concentration | External validation of all configurations; Supplementary S10, S11, S13; attention concentration (Discussion) |
| `R1_02n_seed{42,43,44}_{UNI,UNI2h}.ipynb` (6 notebooks) | The six best-HP configurations retrained with nested model selection for three seeds and both encoders (180 fold runs); per-fold prediction files and the selected checkpoints | Within-distribution factorial, fold-level differences, encoder and interaction tests (H1-H3); Supplementary S1c, S1d, S9 |
| `R1_03_karolinska_only_protocol.ipynb` | The competitor's protocol on our cohort: training on the Karolinska slides only, each fold model evaluated separately on Radboud and TCGA-PRAD | Comparison with the published external-validation protocol |
| `R1_03b_clam_baselines_nested.ipynb` | CLAM-SB and CLAM-MB (official CLAM code, `tools/clam_models.py`) under the nested protocol (UNI v1 seeds 42-44, UNI2-h seed 42), then TCGA-PRAD | Reproduced CLAM baselines in the PANDA and TCGA-PRAD tables |
| `R1_04_ablations_nested.ipynb` | 14 architectural ablations (UNI v1, seed 42), each compared fold by fold with the nested RetNet or SpatialMultRetNet run of the same seed | Ablation ladder; Supplementary S14 |
| `R1_05_tcga_uni2h_archive_route.ipynb` | UNI2-h on TCGA-PRAD: feature-level gates, extraction of the 426 Diagnostic and 118 benign Tissue Slides with the reproduced CLAM-based pipeline (primary arm), the provider's TRIDENT archive (sensitivity arm), inference of all UNI2-h fold models, bag subsampling | Feature extraction (UNI2-h); external validation of all configurations; Supplementary S13 |
| `R1_06_cost_benchmark.ipynb` | Parameters, feature-extraction and aggregation time, GPU memory and storage of both encoders and the six aggregators in one session, plus the encoder repository versions | Cost benchmark; Supplementary S15 |
| `R1_07_frozen_tumour_control.ipynb` | Frozen primary-tumour Tissue Slides of the labelled patients, scored by every fold model and paired with the same patients' FFPE Diagnostic Slides | Specimen-shift analyses; Supplementary S18 |
| `R1_08_tcga_uni_nested.ipynb` | TCGA-PRAD predictions of the 90 nested UNI v1 fold models behind a checkpoint-reproduction gate | External validation of the nested UNI v1 models; hypothesis H4 |

### Analysis and figure scripts (`scripts/revision_R1/`)

The scripts run locally on a CPU after the matching notebook. They read the notebook outputs from a local copy of the Google Drive folders (`G:/My Drive/...` in the code; change the path constants at the top of a script for another location) and write their results next to themselves in `analysis/`.

| Script (in `analysis/`) | Result file(s) | Used for |
|---|---|---|
| `r2c1_c2_fold_level_stats.py` | `r2c1_c2_results.json` | Fold-indexed paired statistics of the submitted seed-42 factorial (erratum 1) |
| `make_tables_seed42.py`, `b1_common.py` | `tables_seed42_results.json` | Factorial table with intervals, fold-level differences, interaction and leave-one-fold-out tables, test-set composition table; Supplementary S1 |
| `supp_s1_s3_tables.py` | `supp_s1_s3_tables.json` | Supplementary Tables S1a (24 configurations) and S1b (all within-encoder pairs and key contrasts), and the 27-site table S3a; reproduces the main-text values before writing |
| `independent_audit/ia01_panda_fold_stats.py` | `independent_audit/ia01_results.json` | Independent recomputation of the PANDA statistics from the per-fold prediction files |
| `independent_audit/ia02_tcga_external_analysis.py` | `independent_audit/ia02_results.json` | Independent TCGA-PRAD re-analysis: composition decomposition, out-of-fold temperatures of rules R5 and R6 (Supplementary S2), calibration error |
| `multiseed_analysis.py` | `multiseed_final_2026-11-02.md`, `multiseed_h4_primary.md`, `multiseed_h4_sensitivity.md` | Pre-specified analysis of the three-seed runs (H1-H4, Holm); Supplementary S9 |
| `multiseed_tables.py` | `multiseed_tables_final_2026-11-02.json` | Multi-seed table; Supplementary S1c, S1d |
| `stat_audit/a1_recompute_fold_qwk.py`, `stat_audit/a2_stats.py` | `stat_audit/a1_fold_qwk.json`, `stat_audit/a2_results.json` | Independent recomputation of the 180 nested fold QWKs and of H1-H4 (Holm, Nadeau-Bengio); read by `r1_08_tcga_uni_nested.py` |
| `r1_01_tcga_uni_all_configs.py` | `r1_01_results.json` | UNI v1 external validation of all configurations; bag subsampling, top-K and attention (Supplementary S13) |
| `r1_03_karolinska_protocol.py` | `r1_03_results.json` | Karolinska-only protocol comparison |
| `r1_03b_clam_baselines.py` | `r1_03b_results.json` | Reproduced CLAM-SB and CLAM-MB baselines |
| `r1_04_ablations.py` | `r1_04_results.json` | Ablation table; Supplementary S14 |
| `r1_05_tcga_uni2h_all_configs.py` | `r1_05_results.json`, `r1_05_holm.json`, `h4_tcga_cells*.csv` | UNI2-h external validation (both feature arms); TCGA-PRAD cell values for H4 |
| `r1_06_cost.py` | `r1_06_results.json` | Cost table; Supplementary S15 |
| `r1_07_frozen_tumour.py` | `r1_07_results.json` | Frozen-tumour control; Supplementary S18 |
| `r1_08_tcga_uni_nested.py` | `r1_08_results.json`, `tcga_cells_nested.csv` | External validation of the nested UNI v1 models; confirmatory H4 |
| `make_site_bias_table.py` | `site_bias_results.json` | Per-site bias table and figure; Supplementary S3 |
| `r2_7b_temperature_nll_vs_qwk.py` | `r2_7b_results.json` | Temperature fitted for calibration versus for grading; Supplementary S10 |
| `r2_13b_detection_then_grading.py` | `r2_13b_results.json` | Benign-versus-cancer detection and the two-stage rule; Supplementary S11 |
| `r2_6b_feature_space_shift.py` | `r2_6b_results.json`, `r2_6b_selftest.json` | Feature-space shift between PANDA and TCGA-PRAD material; Supplementary S12 |
| `r3_5_flow_counts.py` | `r3_5_flow_counts.json` | Every number of the cohort flow diagram |
| `bag_sizes.py` | `bag_sizes.json` | Bag sizes per cohort and feature pipeline (table of shift sources) |
| `b2_gate_checks.py` | `b2_gate_checks.json` | Checks that the cohort-flow and feature-space figures use only values from the result files |
| `hf_archive_listing.py`, `hf_archive_coords_probe.py` | `tcga_prad_uni2h_archive_summary.json`, `hf_archive_coords_probe.json` | Content and coordinate convention of the provider's TCGA-PRAD UNI2-h archive (Feature extraction) |
| `pipeline_id_test_clam.py`, `pipeline_id_test_clam_sweep.py` | `pipeline_id_test_clam_report.json`, `pipeline_id_test_clam_sweep.json` | Official CLAM patching reproduces the provider's PANDA patch coordinates, which identifies the pipeline reproduced in R1_05 |
| `repair_oof_fp32_coords.py` | (repairs the R1_01 out-of-fold files on Drive) | Erratum 2 |

Figure scripts in `scripts/revision_R1/manuscript/figures_new/`: `make_fig1_flow_diagram.py` (cohort flow), `make_fig4_rank_vs_rank.py` (in-distribution versus cross-cohort QWK of the twelve configurations), `make_fig6_site_bias_forest.py` (per-site bias), `make_fig7b_temperature_curves.py` (temperature curves and reliability panels), `make_fig8_feature_space.py` (feature-space shift), `make_fig_forestplot_dspa.py` (zero-shot TCGA-PRAD QWK by test composition, with the values reported by Hao et al.), `make_fig_top_patches_compact.py` (highest-attention patches) and `make_figS_factorial_bars.py` (Supplementary factorial bars with fold values). They read only the result files in `analysis/`; `make_fig8_feature_space.py` also needs `analysis/r2_6b_embedding_2d.npz`, a cache written by the analysis stage of `r2_6b_feature_space_shift.py` (not included), `make_fig_forestplot_dspa.py` additionally cross-checks every plotted value against the printed table when the manuscript source is present, and `make_fig_top_patches_compact.py` re-lays out the three patch grids of the submitted version (`figures/fig5_top_patches_g{1,3,5}.pdf`, not included). The architecture figure is compiled from `scripts/revision_R1/manuscript/figures/fig1_architecture_corrected.tex` (TikZ, `pdflatex`).

### Run order

1. `R1_00_timing_probe.ipynb` (optional; planning).
2. The six `R1_02n_*` notebooks, one notebook per Colab session; run each once with `DRY_RUN = True` first.
3. `R1_01` (reads the published seed-42 checkpoints) and `R1_05` (needs `R1_02n_seed42_UNI2h` for its ABMIL rows; run it again after the other UNI2-h seeds to add them).
4. `R1_03b` (after `R1_05`, whose extracted UNI2-h TCGA-PRAD features it reads), `R1_03` and `R1_04`.
5. `R1_07` (after `R1_05`), `R1_06` (independent) and `R1_08` (after the three UNI v1 `R1_02n` notebooks).
6. Local analyses: each `r1_0*` script after its notebook; `multiseed_analysis.py` and `multiseed_tables.py` after all `R1_02n` runs; the `stat_audit/` scripts and `r1_08_tcga_uni_nested.py` last.

Every notebook is resume-safe: after a disconnect, open the same notebook and run all cells again; finished folds, slides and steps are skipped. The only setting that changes between runs is `DRY_RUN`.

### Hardware

Google Colab with a GPU runtime and High-RAM. An L4 (24 GB) is the reference GPU: the fp16 feature tensors of both encoders fit in its memory, so the five folds train in parallel; an A100 also works. A 15 GB T4 is enough for the UNI v1 runs and for the inference notebooks `R1_01`, `R1_03` and `R1_07`, but trains the UNI2-h folds one after another from CPU RAM. Measured with `R1_00` on an L4 (30 October 2026): loading the features from Drive took 17 min for UNI v1 (17.3 GB) and 98 min for UNI2-h (31.3 GB); one epoch took 43 s (ABMIL) and 117 s (RetNet) on UNI v1, and 37 s and 98 s on UNI2-h. Estimated wall-clock time: about 10 h per `R1_02n` notebook, about 36 h for `R1_04` (several sessions), 9-12 h for `R1_05`, 13-20 h for `R1_03b`, 4-6 h for `R1_03`, 2.5-3.5 h for `R1_01`, 1-2 h for `R1_07` and under 1 h for `R1_06`.

`R1_05`, `R1_06` and `R1_07` download gated weights or features and need a Hugging Face token with access to `MahmoodLab/UNI`, `MahmoodLab/UNI2-h` and the `MahmoodLab/UNI2-h-features` dataset: replace `hf_YOUR_HF_TOKEN_HERE` in the setup cell or add a Colab secret named `HF_TOKEN`. `R1_08` logs in only when a token is given; the training notebooks use pre-extracted features and set `HF_TOKEN = None`.

### Notes on the code

- Paths in comments and generators refer to the original project layout: `CLAM-master/final-code/` is `final-code/` of this repository, `papers/NCA 2026/revision_R1/` corresponds to `scripts/revision_R1/`, `papers/NCA 2026/q1_code_snapshot/` is this repository, and `CLAM-master/clam-framework/` is a checkout of the official CLAM repository (https://github.com/mahmoodlab/CLAM). Absolute local paths were replaced by `<PROJECT_ROOT>`, `<SCRATCH_DIR>` and `<HOME>`.
- The notebooks were generated by `tools/make_nb*.py`, which insert the shared modules (`nested_training.py`, `coords_fp32.py`, `clam_models.py`, `variant_models.py`) verbatim, so the code tested on CPU by `tools/test_*.py` (synthetic data) is the code that ran. To regenerate a notebook, pass a project root that holds this repository's `final-code/` at `CLAM-master/final-code/` and the official CLAM code at `CLAM-master/clam-framework/`, for example `python -P final-code/09-nca-revision/tools/make_nb02n_nested.py <PROJECT_ROOT>`.
- `bag_sizes.py` and test 1 of `tools/test_nb05_nb07_cells.py` also read the per-slide listing `tcga_prad_uni2h_archive_manifest.csv`, which `hf_archive_listing.py` writes (access to the gated archive is needed).
- Notebook outputs, Colab metadata and the Hugging Face token were removed. Notebook headers cite internal planning documents of the revision (the execution protocol specification, the go/no-go checklist and the reviewer-compliance matrix); they are not part of this repository, and the protocol is described in the Methods of the revised manuscript. File hashes recorded inside the result files refer to the original working copies; the copies here differ from them only by the substitutions described in this list.
- The seed notebooks R1_02a-R1_02d were replaced by the nested `R1_02n` notebooks before any run and are not included; `tools/make_nb02_seeds.py` remains because `make_nb02n_nested.py` reads it.

### Errata

1. **Fold pairing.** The paired statistics of the original submission paired the per-fold QWK lists of two configurations by list position, but the lists were stored in the order in which the folds finished rather than in fold order, so different folds were paired. The corrected analysis recomputes every fold QWK from the fold-indexed per-slide prediction files and pairs by fold index: `scripts/revision_R1/analysis/r2c1_c2_fold_level_stats.py`, `make_tables_seed42.py` and the independent re-analysis `independent_audit/ia01_panda_fold_stats.py`.
2. **Float16 coordinates.** The GPU feature packing of the original notebooks (`final-code/04-final-v20/`, cell 19, `PANDADataset.move_to_gpu`) stored the patch coordinates in float16, which overflows above 65,504 px; the level-0 coordinates of 15 PANDA slides exceed this value, and on that path the spatial configurations return NaN for these slides. The revision notebooks keep the coordinates in a separate float32 tensor (cell 19b, from `tools/coords_fp32.py`), and `scripts/revision_R1/analysis/repair_oof_fp32_coords.py` recomputes the affected rows of the R1_01 out-of-fold files. The published predictions were not affected: they are finite for all 15 slides.
<!-- revision-r1:end -->

<!-- revision-r2:begin -->
## Second revision (December 2026)

The second revision adds three inference-only checks and post hoc analyses of stored results. No model was retrained. Each check first reproduces the recorded predictions or the published values it builds on and stops if it cannot.

```
final-code/09-nca-revision/R2_0*.ipynb   Colab notebooks of the three checks (outputs cleared)
final-code/09-nca-revision/tools/        their generators (make_nb_r2_0*.py, with colab_secret_block.py) and CPU tests (test_nb_r2_0*.py)
scripts/revision_R2/analysis/            local analysis scripts with their result files
scripts/revision_R2/supplement_tables/   scripts that print Supplementary Tables S15 (g) and S19-S22 from the result files
```

### Notebooks (`final-code/09-nca-revision/`)

| Notebook | What it does | Used for |
|---|---|---|
| `R2_01_coordinate_permutation_and_no_decay.ipynb` | The nested fold models of the three configurations with spatial decay (SpatialMult, SpatialAdd, SpatialMultRetNet; seeds 42-44, both encoders; 90 fold models) on their held-out PANDA folds, and the 45 UNI v1 fold models on the 426 TCGA-PRAD cancer Diagnostic Slides, with the patch coordinates permuted within each slide (five fixed permutations) or the decay switched off, at inference only | Supplementary S21 |
| `R2_02_slides_removed_by_label_denoising.ipynb` | The 1,488 PANDA slides removed by the first-place team's label denoising, scored with the provider's UNI2-h features by the nested UNI2-h fold model of each slide's fold and by the five-fold ensemble (seeds 42-44) | Supplementary S22 |
| `R2_03_flop_counts.ipynb` | Floating-point operations (fvcore) of both encoders per 224 x 224 patch and of the six aggregators per bag, after checking the parameter counts against the published tables; no weights are loaded | Supplementary S15 (g) |

### Analysis scripts (`scripts/revision_R2/`)

The scripts run locally on a CPU. As in the first revision, absolute local paths are replaced by `<PROJECT_ROOT>` (the authors' project folder; its `CLAM-master/final-code/` and its first- and second-revision analysis folders correspond to `final-code/`, `scripts/revision_R1/analysis/` and `scripts/revision_R2/analysis/` here), and notebook outputs are read from a local copy of the Google Drive folders (`G:/My Drive/...`); change the path constants at the top of a script, or pass the arguments it documents.

| Script (in `analysis/`) | Result file(s) | Used for |
|---|---|---|
| `r2_01/r2_01_analysis.py` | `r2_01/r2_01_results.json` | Analysis of R2_01: reproduction gates, change of QWK and of grades under each change; Supplementary S21 |
| `r2_02_analysis.py` | `r2_02/r2_02_results.json` | Analysis of R2_02: reproduction of the published cohort QWKs, QWK on the removed slides and on all slides; Supplementary S22 |
| (written by `R2_03_flop_counts.ipynb`) | `r2_03/flop_counts.json`, `r2_03/flop_counts_table.txt` | FLOP counts; Supplementary S15 (g) |
| `wp1_rank/r2_wp1_rank.py` | `wp1_rank/results_rank.json` | Rank association between PANDA and TCGA-PRAD by bag size for the seed-42 checkpoint sets, and three-seed contrasts between the encoder bundles; Supplementary S19 |
| `wp1_rank/r2_wp1_rank_p4b.py` | `wp1_rank/results_rank_p4b.json` | The same rank association for the nested UNI2-h checkpoint sets of seeds 42-44; Supplementary S19 |
| `wp1_site/r2_wp1_site.py`, `wp1_site/spotcheck_site.py` | `wp1_site/results_site.json` | Leave-one-site-out, site-then-patient cluster intervals and case-mix adjustment on TCGA-PRAD (the spot check recomputes part of the results through a separate code path); Supplementary S20 |
| `wp_att/r2_attention_rank1.py` | `wp_att/results_attention.json` | Rank-1 attention weight on PANDA per fold for the six UNI v1 configurations (main text, Section 4.3.1) |

| Script (in `supplement_tables/`) | Reads | Prints |
|---|---|---|
| `gen_supp_tables_R2.py` | `results_rank.json`, `results_site.json` | The tables of Supplementary S19 and S20 |
| `gen_supp_tables_R2b.py` | `r2_01_results.json`, `r2_02_results.json`, `flop_counts.json` | The tables of Supplementary S21, S22 and S15 (g) |
<!-- revision-r2:end -->

---

## Directory layout

```
anon_snapshot/
├── README.md                          # This file
├── final-code/
│   ├── 04-final-v20/                  # The CLAM-TR v20 RetNet-bestHP training notebooks (PANDA 5-fold CV)
│   │   ├── CLAM_TR_v20_FullScale_Colab.ipynb       # Full 9,128-slide training entry point (Colab)
│   │   ├── CLAM_TR_v20_FullScale_Local.ipynb       # Same, local-execution variant
│   │   ├── CLAM_TR_v20_SpatialAdd_bestHP.ipynb     # SpatialAdd aggregator variant
│   │   ├── CLAM_TR_v20_UNI_Colab.ipynb             # UNI v1 encoder variant
│   │   ├── CLAM_TR_v20_UNI_Colab_OPTIMIZED.ipynb   # Same with throughput optimizations
│   │   └── CLAM_TR_v20_UNI2h_Colab.ipynb           # UNI2-h encoder variant
│   └── 07-q1-sprint/                  # Q1 paper additions: TCGA-PRAD external validation
│       └── T2_2_phase3_tcga_prad_benign_extraction_colab.ipynb  # Benign-cohort GDC extraction
├── scripts/
│   ├── q1_fig_style.py                # Shared matplotlib style for figures 2-4
│   ├── q1_fig2_forest_vs_dspa.py      # Figure 2: forest plot vs DSPA-U-MIL baselines
│   ├── q1_fig3_per_site_forest.py     # Figure 3: per-site forest with bootstrap 95% CIs
│   ├── q1_fig4_benign_softmax.py      # Figure 4: R2 vs R5 benign ISUP histograms
│   ├── audit_dspa_real_benign.py      # Stage 3 external-validation audit
│   ├── audit_dspa_decision_rule_sweep.py  # Decision-rule sensitivity sweep (7 rules)
│   └── audit_per_site_subgroup.py     # Per-site QWK + over-prediction signature
└── data_pointers.md                   # Where to obtain PANDA + TCGA-PRAD raw data
```

---

## Reproducing the headline results

### Within-distribution (PANDA, 5-fold CV)

1. Download the PANDA dataset from Kaggle (https://www.kaggle.com/c/prostate-cancer-grade-assessment)
2. Run the noise-cleaning step described in `data_pointers.md` to obtain the 9,128-slide subset
3. Pre-extract UNI v1 patch features (https://huggingface.co/MahmoodLab/UNI; gated repo, accept terms)
4. Open `final-code/04-final-v20/CLAM_TR_v20_UNI_Colab_OPTIMIZED.ipynb` in Google Colab (A100 recommended for speed)
5. Run all cells; the notebook outputs per-fold QWK + per-grade accuracy + bootstrap 95% CI
6. Expected headline: κ_w = 0.9543 ± 0.0046 (RetNet-bestHP on UNI v1)

### External validation (TCGA-PRAD, zero-shot)

1. Download the TCGA-PRAD diagnostic + tissue slides from NIH GDC (https://portal.gdc.cancer.gov/projects/TCGA-PRAD); GDC manifests embedded in `final-code/07-q1-sprint/T2_2_phase3_tcga_prad_benign_extraction_colab.ipynb` Cell 4
2. Run the benign-extraction notebook (Colab, T4 GPU sufficient)
3. Run audit scripts in order:
   - `scripts/audit_dspa_real_benign.py` (Stage 3 external-validation primary audit)
   - `scripts/audit_dspa_decision_rule_sweep.py` (R1–R7 sensitivity sweep; produces Supplementary Table S2)
   - `scripts/audit_per_site_subgroup.py` (per-site QWK + over-prediction signature; produces Section 3.6)
4. Generate figures:
   - `python scripts/q1_fig2_forest_vs_dspa.py`
   - `python scripts/q1_fig3_per_site_forest.py`
   - `python scripts/q1_fig4_benign_softmax.py`
5. Expected headline: κ_w = 0.6381 (R2, full n=544 cohort)

### Decision rules

R1–R7 are defined in Supplementary §S8 and implemented in `audit_dspa_decision_rule_sweep.py`. R2 (slide-level expected-value at T=1, calibration-free) is the primary rule.

---

## Environment

- Python 3.10+
- PyTorch 2.0+
- torchvision, timm, transformers
- numpy, pandas, scikit-learn, scipy, matplotlib
- openslide-python (for WSI reading)
- huggingface-hub (for UNI v1 access)
- A100 (40 GB) GPU recommended for training; T4 sufficient for inference

A full `requirements.txt` is included in `scripts/`.

---

## Anonymity note

All author names, supervisor names, institutional affiliations, and acknowledgments have been removed from notebook headers and script comments for double-blind / single-blind review compatibility. The anonymous.4open.science upload service strips additional identifying metadata. Upon paper acceptance, the full deanonymised repository will be released on Zenodo with a citable DOI.

---

<!-- license:begin -->
## License

GPL-3.0-only; see `LICENSE`. The code builds on, and partly includes, the official CLAM code (https://github.com/mahmoodlab/CLAM), which is licensed under GPL-3.0 without an "or later" grant: `final-code/09-nca-revision/tools/clam_models.py` contains the CLAM-SB and CLAM-MB classes with marked changes, and `R1_05` and `R1_07` embed verbatim, sha256-checked copies of the CLAM patching code.
<!-- license:end -->
