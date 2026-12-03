# Machine-learning-enabled spatial profiling of CD4 cytotoxic T cells and B-cell HLA class II in DLBCL

This repository contains the analysis implementation accompanying the manuscript:

> **Machine-learning-enabled spatial profiling of CD4 cytotoxic T cells and B-cell HLA class II in DLBCL**

The code is available for academic inspection. All rights reserved.

---

## Data Exclusion and Privacy Boundary

This repository contains **code only** (16 files). No study data, trained model weights, intermediate caches, or rendered figures are distributed here. In particular:

- **Opal raw data** (cell-level tables, whole-slide or TMA scans, and inForm classifier outputs) and **all clinical data** (survival times, event indicators, R-IPI scores, treatment records, and patient characteristics) are **strictly excluded and never distributed**.
- **Local Opal survival outputs** generated on private clinical tables—specifically `km_coordinates.csv` and `km_censor_coordinates.csv`, which record group-level observed event and censoring times—are **private local outputs** and must not be committed or redistributed publicly.
- Public CODEX and scRNA-seq inputs must be obtained directly from their original public repositories (see [Public Data Accessions](#public-data-accessions)).

---

## Repository Structure (16 Files)

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── codex/
│   ├── codex_common.py
│   ├── codex_mlp_worker.py
│   ├── codex_attribution.py
│   ├── step01_prepare.py
│   ├── step02_broad_lineage.py
│   ├── step03_broad_benchmark.py
│   ├── step04_subtype_gmm.py
│   ├── step06_distances.py
│   ├── step07_motifs.py
│   └── step08_interactions.py
├── scrna/
│   ├── scrna_preprocess.py
│   └── scrna_fixed_signature.py
└── opal/
    └── opal_analysis.py
```

---

## Execution Contract

All entry points separate **external inputs** (`INPUT_DIR`) from **pipeline-generated outputs** (`OUTPUT_DIR`), resolved at runtime from environment variables (or explicit CLI flags):

```bash
export INPUT_DIR=/path/to/external_inputs
export OUTPUT_DIR=/path/to/outputs
```

When omitted, every script defaults to `INPUT_DIR=.` and `OUTPUT_DIR=./outputs`.

- **External inputs** (public CODEX/scRNA-seq datasets or private local Opal aggregate CSVs) are placed in `INPUT_DIR`.
- **Upstream pipeline outputs** (checkpoints, frozen models, PFI and ALE attribution tables, signature tables, and downstream intermediates) are written to `OUTPUT_DIR` and read directly from `OUTPUT_DIR` by subsequent steps.
- CLI directory overrides: CODEX Steps 01–04 accept `--input-dir` and `--output-dir`; CODEX Steps 06–08 and `opal/opal_analysis.py` accept `--input` and `--output`.
- Scripts fail closed rather than overwriting existing target outputs unless `--overwrite` is explicitly passed.
- Optional environment variable `ALE_SCRATCH_DIR` overrides the temporary exchange directory used by the isolated CUDA MLP worker during `--pfi` and `--ale` runs (defaults to `/dev/shm` when sufficient free space is available, otherwise the system temp directory).

### Frozen Model Naming Convention

To prevent filename collisions in a flat `OUTPUT_DIR`, frozen model artifacts exported by `codex/step02_broad_lineage.py` (`broad`) and `codex/step04_subtype_gmm.py` (`B_cells`, `T_cells`, `Myeloid_cells`, `Stromal_cells`) use stage- and iteration-prefixed basenames (`III` = `001`–`100`):

- `{stage}__model_manifest.json`
- `{stage}__iter_{III}__iteration.json`
- `{stage}__iter_{III}__scaler.joblib`
- `{stage}__iter_{III}__rf_model.joblib`
- `{stage}__iter_{III}__xgb_model.json`
- `{stage}__iter_{III}__enet_model.joblib`
- `{stage}__iter_{III}__mlp_model.pt`

---

## Methods-to-Script Mapping

### 1. CODEX Spatial Proteomics Pipeline (`codex/`)

Shared modules: `codex/codex_common.py` (constants, runtime I/O resolution, frozen-model persistence, BH-FDR), `codex/codex_mlp_worker.py` (PyTorch `SimpleMLP` training and persistent CUDA inference worker), and `codex/codex_attribution.py` (self-contained frozen-model PFI and ALE marker-response engine).

Self-contained execution order from BioImage Archive `S-BIAD565`:

```bash
python codex/step01_prepare.py
python codex/step02_broad_lineage.py
python codex/step02_broad_lineage.py --pfi
python codex/step02_broad_lineage.py --ale
python codex/step03_broad_benchmark.py
python codex/step04_subtype_gmm.py
python codex/step04_subtype_gmm.py --pfi
python codex/step04_subtype_gmm.py --ale
python codex/step06_distances.py
python codex/step07_motifs.py
python codex/step08_interactions.py
```

| Methods Stage | Command & Optional Flags | Required Input Filenames | Output Filenames (`OUTPUT_DIR`) |
|---|---|---|---|
| Cohort preparation & label standardization | `python codex/step01_prepare.py` (`--raw-h5ad <file>`, `--input-dir`, `--output-dir`, `--overwrite`) | `INPUT_DIR`: `cells_expression.csv` (from BioImage Archive `S-BIAD565`, loaded directly in `float64` precision; or optional pre-converted H5AD via `--raw-h5ad`), `cells_annotation.csv` (`unique_cell_id`, `x`, `y`, `unique_region`, `PatientID`, `Merged_final`), `cells_metadata.csv` (`PatientID` [unique, non-null], `Entity`) | `mv1_step01.h5ad` |
| Broad-lineage ensemble training (100 patient-grouped splits, seeds 42–141) & marker-guarded k-NN spatial rescue | `python codex/step02_broad_lineage.py` (`--run-cv` [10-repeat patient-grouped holdout CV], `--input-dir`, `--output-dir`, `--overwrite`) | `OUTPUT_DIR`: `mv1_step01.h5ad` | `mv1_step02.h5ad`, `mv1_models_broad.pkl`, `mv1_probs_broad.pkl`, `mv1_rescued_log.pkl`, `mv1_step02_training_log.csv`, `mv1_step02_cv_summary.csv` (10-repeat patient-grouped holdout CV with `--run-cv`), `mv1_step02_rescue_{qc_cells,guardrail_summary,transition_summary}.csv`, `mv1_step02_lineage_composition_{before_after,delta}.csv`, `mv1_step02_broad_cm_{before,after}_rescue{,_row_norm}.csv`, `step02_marker_welch.csv`, `step02_rescue_marker_map.csv`, and `broad__*` frozen model files |
| Held-out DLBCL broad-lineage benchmark | `python codex/step03_broad_benchmark.py` (`--input-dir`, `--output-dir`, `--overwrite`) | `OUTPUT_DIR`: `mv1_step02.h5ad`, `mv1_models_broad.pkl` | `mv1_step03.h5ad`, `mv1_step03_benchmark_results.csv`, `step03_{method_id}_{counts,row_norm}.csv` |
| Lineage-routed subtype models & GZMB GMM operational CD4 CTL labeling | `python codex/step04_subtype_gmm.py` (`--input-dir`, `--output-dir`, `--overwrite`) | `OUTPUT_DIR`: `mv1_step02.h5ad` (optional: `mv1_probs_broad.pkl`) | `mv1_step04B_pan_cell.h5ad`, `mv1_probs_subtype_04B.pkl`, `mv1_feature_importance_04B.pkl`, `mv1_step04B_{training_log,per_subtype_metric_log}.csv`, `mv1_step04B_cd4ctl_gmm_{model_selection,threshold_summary,threshold_by_subtype,marker_profile,tcell_marker_heatmap,grzb_candidate_vs_subtype}.csv`, `step04b_dlbcl_subtype_benchmark.csv`, `mv1_step04B_subtype_marker_screening.csv`, `mv1_step04B_dlbcl_gmm_diagnostic_summary.csv`, `mv1_step04B_dlbcl_gt_vs_ml_cm_{no_cd4ctl,with_cd4ctl_proxy}.csv`, `mv1_step04B_dlbcl_predicted_tcell_grzb_stats.csv`, and `{B_cells,T_cells,Myeloid_cells,Stromal_cells}__*` frozen model files |
| Frozen-model paired permutation feature importance (`P` = `step02` or `step04b`, within-patient raw permutation, seed 42) | `python codex/step02_broad_lineage.py --pfi` and `python codex/step04_subtype_gmm.py --pfi` (`--pfi-repeats` [default `10`], `--input-dir`, `--output-dir`, `--overwrite`) | `OUTPUT_DIR`: stage H5AD (`mv1_step02.h5ad` or `mv1_step04B_pan_cell.h5ad`) & frozen stage models (`broad__*` or `{B_cells,T_cells,Myeloid_cells,Stromal_cells}__*`) | `{P}__pfi_run.json` (records mandatory `output_file_hashes`), `{P}__selected_read_only_input_audit.csv`, `{P}__class_feature_joint_importance_summary.csv`, `{P}__paired_iteration_top20_attribution_frequency.csv`, `{P}__paired_iteration_vs_ensemble_reconciliation.csv` |
| Frozen-model ALE marker-response curves (`P` = `step02` or `step04b`) | `python codex/step02_broad_lineage.py --ale` and `python codex/step04_subtype_gmm.py --ale` (`--ale-profile {fast,exact}` [default `fast`], `ALE_SCRATCH_DIR`, `--input-dir`, `--output-dir`, `--overwrite`) | `OUTPUT_DIR` (PFI files fall back to `INPUT_DIR`): stage H5AD, frozen stage models, and `{P}__pfi_run.json`, `{P}__selected_read_only_input_audit.csv`, `{P}__class_feature_joint_importance_summary.csv`, `{P}__paired_iteration_top20_attribution_frequency.csv`, `{P}__paired_iteration_vs_ensemble_reconciliation.csv` (mandatory fail-closed `output_file_hashes` verification) | `{P}__ale_run.json` (records mandatory `source_pfi_manifest_sha256`), `{P}__ale_bin_support.csv`, `{P}__paired_iteration_{patient_bin_response,class_feature_response,ale_curve}.csv.gz`, `{P}__class_feature_marker_response_summary.csv`, `{P}__source_importance_frequency_join_audit.csv`, `{P}__baseline_saved_annotation_agreement_audit.csv` |
| HLA-DR GMM stratification (persisting `HLADR_B_State`), T-to-B distances (`0.37744` µm/unit), activation/exhaustion Z-scores, tissue Near/Far Wilcoxon, complete-pair Wilcoxon & nearest-only composition | `python codex/step06_distances.py` (`--input <path>`, `--output <dir>`, `--from-step04b` [backward-compatible], `--overwrite`) | Default: `OUTPUT_DIR/mv1_step04B_pan_cell.h5ad` (automatically constructs `Niche_Label` if absent). Pass `--input <path>` to use an explicit checkpoint | `mv1_step06.h5ad` (includes `obs["HLADR_B_State"]` & `uns["step06_hladr_gmm"]`), `MV1_Step06_Spatial_Immunology_Stats.csv`, `MV1_Step06_Tissue_NearFar_Wilcoxon.csv`, `MV1_Step065_HLADR_PairedDistance_By_TcellSubtype.csv`, `MV1_Step065_PhenoImagerStyle_{Distance_Summary,NearestB_Stats}.csv`, `MV1_Step065C_NearestOnly_{Tcell_To_Bstate_Assignment,Tcell_Composition_By_Bstate}.csv`, `step06_functional_distance_bins.csv`, `step06_patient_nearest_composition.csv` |
| 20-µm 1-hop T-cell-anchored HLA-DR B-cell motif classification (reusing Step 06 `HLADR_B_State`), anchor Mann–Whitney U (6-contrast BH), paired-tissue Wilcoxon & pooled mean differences | `python codex/step07_motifs.py` (`--input <path>`, `--output <dir>`, `--overwrite`) | `OUTPUT_DIR`: `mv1_step06.h5ad` | `MV1_Step07_TcellAnchored_DRB_Motif_{AnchorTable,CompositionSummary,TcellSubtypeComposition,AnchorLevelScoreStats,TissueLevelScores,ScoreStats,PooledMeanDifferences}.csv` |
| Spatial R–L proximity enrichment (49 allowed directed cell-pair combinations across 4 axes; radius from Step 06 `uns/INTERACT_CUTOFF` with `50` µm fallback; 1,000 within-tissue permutations, seed 42; GPU/CuPy required by default) & T-cell activation/exhaustion correlations | `python codex/step08_interactions.py` (`--n-perm` [default `1000`, `>= 1`], `--min-neighbor-pairs` [default `5`], `--seed` [default `42`], `--allow-cpu`, `--input <path>`, `--output <dir>`, `--overwrite`) | `OUTPUT_DIR`: `mv1_step06.h5ad` | `MV1_Step081_RL_Interaction_{LongForm,Summary}.csv`, `MV1_Step082_Activation_Exhaustion_Correlation_ByTcellType.csv`, `Step08_Tissue_Cell_Counts.csv` |

### 2. Cross-Modality scRNA-seq Fixed-Signature Transfer (`scrna/`)

**Prerequisite:** Complete CODEX Steps 01–04 including `--pfi` and `--ale` (or supply the completed `{step02,step04b}` PFI and ALE outputs in `OUTPUT_DIR`; PFI files also fall back to `INPUT_DIR`).

Execution order:

```bash
python scrna/scrna_fixed_signature.py --mode prepare-signature
python scrna/scrna_preprocess.py --dataset all
python scrna/scrna_fixed_signature.py --mode score
python scrna/scrna_fixed_signature.py --mode sensitivity
```

Flag aliases `--prepare-signature`, `--score`, and `--sensitivity` are also accepted, alongside `--datasets {Roider,GSE182434}`, `--random-seed` (default `42`), and `--overwrite`. Running `--mode score` on a single cohort (`--datasets Roider` or `--datasets GSE182434`) isolates cohort summaries into `{dataset}__pooled_cell_metrics.csv` and `{dataset}__sample_patient_metrics.csv` without overwriting the shared two-cohort `pooled_cell_metrics.csv` and `sample_patient_metrics.csv` (three-arm sensitivity requires both cohorts). Running `--mode all` requires `scrna/scrna_preprocess.py` outputs to exist beforehand; if all three valid directional signature CSVs already exist in `OUTPUT_DIR` (and match the requested `--random-seed` in upstream PFI manifests) without `--overwrite`, `--mode all` validates and reuses them before executing `score` and `sensitivity`. To regenerate existing signature CSVs, pass **`--mode prepare-signature --overwrite`** or **`--mode all --overwrite`** (running `--mode prepare-signature` without `--overwrite` fails closed with `FileExistsError`).

| Methods Stage | Command | Required Input Filenames | Output Filenames (`OUTPUT_DIR`) |
|---|---|---|---|
| Frozen CODEX directional signature construction | `python scrna/scrna_fixed_signature.py --mode prepare-signature` | `OUTPUT_DIR` (PFI files fall back to `INPUT_DIR`): all 5 PFI files `{step02,step04b}__{pfi_run.json,selected_read_only_input_audit.csv,class_feature_joint_importance_summary.csv,paired_iteration_top20_attribution_frequency.csv,paired_iteration_vs_ensemble_reconciliation.csv}` (mandatory fail-closed `output_file_hashes` and numeric reconciliation verification) and ALE files `{step02,step04b}__{ale_run.json,class_feature_marker_response_summary.csv}` (mandatory fail-closed `source_pfi_manifest_sha256` verification) | `step02_broad_directional_signature_features.csv`, `step04b_tcell_directional_signature_features.csv`, `combined_fixed_class_direction_signature_features.csv` |
| External scRNA-seq cohort 1 (VRJUNV) preprocessing & CODEX-gene proxy extraction | `python scrna/scrna_preprocess.py --dataset roider` (`--overwrite`) | `OUTPUT_DIR`: `combined_fixed_class_direction_signature_features.csv`; `INPUT_DIR`: `sample_sheet.csv` (directly supports the **native heiDATA `VRJUNV` nested layout** with `SampleName` and `<SampleName>/<SampleName>/` or `<SampleName>/` per-sample 10x files `matrix.mtx[.gz]`, `barcodes.tsv[.gz]`, `features|genes.tsv[.gz]` without manual conversion, plus optional flat layout with `matrix_file`, `barcodes_file`, `genes_or_features_file` columns) and semicolon-delimited (`;`) `AnnotationBcells.csv`, `Annotation_Tcells.csv` (required columns: `Sample`, `Barcode`, `Population`) | `01_roider_codex_proxy_features.h5ad`, `Roider__codex_gene_proxy_coverage.csv`, `step09_input_manifest.json`, `AnnotationBcells_curated.csv`, `Annotation_Tcells_curated.csv`, `annotation_conflicting_B_T_keys.csv` |
| External scRNA-seq cohort 2 (GSE182434) preprocessing & CODEX-gene proxy extraction | `python scrna/scrna_preprocess.py --dataset gse182434` (`--overwrite`) | `OUTPUT_DIR`: `combined_fixed_class_direction_signature_features.csv`; `INPUT_DIR`: `GSE182434_raw_count_matrix.txt.gz` and tab-delimited `GSE182434_cell_annotation.txt.gz` (required columns: `ID`, `Patient`, and `CellType`, mandatory for both broad and T-cell subtype evaluation) | `01_gse182434_codex_proxy_features.h5ad`, `GSE182434__codex_gene_proxy_coverage.csv`, `step10_input_manifest.json` |
| Fixed-signature cross-modality scoring & evaluation (`D` = `Roider`, `GSE182434`) | `python scrna/scrna_fixed_signature.py --mode score` (`--datasets`, `--overwrite`) | `OUTPUT_DIR`: `combined_fixed_class_direction_signature_features.csv`, both feature H5ADs, both coverage CSVs, curated Roider CSVs (`AnnotationBcells_curated.csv`, `Annotation_Tcells_curated.csv`, `annotation_conflicting_B_T_keys.csv`), and both manifests (`step09_input_manifest.json`, `step10_input_manifest.json`) | `{D}_{signature_proxy_weights,signature_proxy_coverage_audit}.csv`, `{D}_{cell_predictions,class_scores,evaluation_mask_audit}.csv.gz`, `pooled_cell_metrics.csv`, `sample_patient_metrics.csv` (or isolated `{D}__{pooled_cell,sample_patient}_metrics.csv` for single-cohort `--datasets`), `{D}_{task}_{method}_{confusion_matrix,classification_report}.csv` |
| Three-arm sign-only sensitivity (`C` = `canonical_compatible`, `strict_conflict_free`) | `python scrna/scrna_fixed_signature.py --mode sensitivity` (`--overwrite`) | `OUTPUT_DIR`: `combined_fixed_class_direction_signature_features.csv`, both feature H5ADs, both coverage CSVs, curated Roider CSVs, both manifests, `{D}_signature_proxy_weights.csv`, and `pooled_cell_metrics.csv` | `{D}_{C}_proxy_weights.csv`, `{D}_{C}_cell_predictions.csv.gz`, `three_arm_{pooled_cell_metrics,sample_patient_metrics,pairwise_metric_deltas}.csv`, `alias_direction_conflict_audit.csv`, `{C}_{D}_{task}_{arm}_{confusion_matrix,confusion_matrix_row_normalized,classification_report}.csv` |

### 3. Clinical FFPE 6-Plex Opal Aggregate Analysis (`opal/opal_analysis.py`)

All Opal inputs are **private reviewed aggregate tables** supplied locally in `INPUT_DIR` and are never included in this repository. In addition, the `survival` subcommand emits group-stratified Kaplan–Meier and censoring coordinate tables (`km_coordinates.csv`, `km_censor_coordinates.csv`) containing observed/censoring follow-up times; these generated files are **private local outputs** and must not be committed or shared publicly. `OUTPUT_DIR` must lie **outside the code repository directory** and be distinct from the directory containing the input CSV. Sequential commands share `OUTPUT_DIR` while blocking per-file overwrites unless `--overwrite` is passed:

```bash
INPUT_DIR=/path/to/opal_inputs OUTPUT_DIR=/path/to/opal_outputs python opal/opal_analysis.py hla-cutoff
INPUT_DIR=/path/to/opal_inputs OUTPUT_DIR=/path/to/opal_outputs python opal/opal_analysis.py survival
INPUT_DIR=/path/to/opal_inputs OUTPUT_DIR=/path/to/opal_outputs python opal/opal_analysis.py distribution
INPUT_DIR=/path/to/opal_inputs OUTPUT_DIR=/path/to/opal_outputs python opal/opal_analysis.py spatial
```

Alternatively, running from an external working directory containing the local Opal CSVs uses `INPUT_DIR=.` and `OUTPUT_DIR=./outputs` automatically (`cd /path/to/workdir && python /path/to/repo/opal/opal_analysis.py hla-cutoff`).

| Command | Private Input Default (`INPUT_DIR`) & Flags | Local Private Output Filenames (`OUTPUT_DIR`) |
|---|---|---|
| `hla-cutoff` | `hla-proportions.csv` (`--column`, `--input`, `--output`, `--overwrite`) | `hla_cutoff.json`, `cutoff_bandwidth_sensitivity.csv`, `reflected_kde_coordinates.csv`, `opal_hla-cutoff_run.json` |
| `survival` | `patients.csv` + full-precision cutoff (`OUTPUT_DIR/hla_cutoff.json`, `--hla-cutoff`, or `--hla-cutoff-json`; `--input`, `--output`, `--overwrite`) | `roc24_cutoffs.csv`, `roc_cutoffs_all_horizons.csv`, `roc_curve_coordinates.csv`, `logrank_tests.csv`, `numbers_at_risk.csv`, `km_coordinates.csv` (private), `km_censor_coordinates.csv` (private), `opal_survival_run.json` |
| `distribution` | `proportions.csv` (`--input`, `--output`, `--overwrite`) | `violin_summary.csv`, `opal_distribution_run.json` |
| `spatial` | `selected-core-means.csv` (`--input`, `--output`, `--overwrite`) | `boxplot_statistics.csv`, `boxplot_statistics.json`, `exclusion_counts.csv`, `opal_spatial_run.json` |

---

## Public Data Accessions

- **CODEX Lymphoma Dataset (50-marker):** BioImage Archive accession `S-BIAD565` (Roider *et al.*, *Nat. Cell Biol.* 2024).
- **External scRNA-seq Cohort 1 (Lymphoma):** heiDATA accession `VRJUNV` (Roider *et al.*).
- **External scRNA-seq Cohort 2 (DLBCL):** NCBI Gene Expression Omnibus accession `GSE182434` (Steen *et al.*).

---

## Additional Scripts Available Upon Reasonable Request

The following auxiliary analyses depend on institutional clinical/pathology files or external benchmark toolchains and are maintained separately upon reasonable request:

- External five-method cell-annotation benchmark wrappers (Leiden, CELESTA, STELLAR, sc-centroid comparison).
- Exploratory R-IPI-adjusted Cox proportional hazards models and clinical baseline summary tables (tied to institutional clinical records).
- Opal cell-size validation scripts coupled to raw inForm scan export files.
