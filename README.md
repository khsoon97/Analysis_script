# Machine-learning-enabled spatial profiling of CD4 cytotoxic T cells and B-cell HLA class II in DLBCL

This study maps CD4 cytotoxic T cells in relation to HLA class II expression on B cells in diffuse large B-cell lymphoma (DLBCL). The [code version cited in the manuscript](https://github.com/khsoon97/Analysis_script/tree/d63aa28e7f3f61586c2bee4a7bbe438537bf5e50) is available for academic inspection. All rights reserved.

| Analysis | What the code does | Input |
| --- | --- | --- |
| [CODEX](codex/) | Classifies cells from protein expression and measures T-cell proximity to HLA-DR-positive and HLA-DR-negative B cells. | Cell expression, annotations and metadata from [BioImage Archive S-BIAD565](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD565). |
| [scRNA-seq](scrna/) | Tests whether marker signatures derived from CODEX identify cell populations in two external RNA cohorts. | RNA counts and cell annotations from [heiDATA VRJUNV](https://doi.org/10.11588/data/VRJUNV) and [GEO GSE182434](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE182434), together with the CODEX marker results. |
| [Opal](opal/) | Estimates an HLA class II cutoff and summarizes cell proportions, survival and per-core spatial measurements. | Reviewed patient- and core-level tables from the clinical cohort. |

**Opal data access.** The public repository excludes raw Opal data, tissue images and patient-level clinical records. As described in the manuscript, de-identified patient-level summary data and core-level spatial metrics are available from the corresponding authors upon reasonable request, subject to institutional review board approval.

## Environment and inputs

The analysis code was tested with Python 3.11–3.13. See [requirements.txt](requirements.txt) for package versions and GPU dependencies. The full CODEX workflow uses an NVIDIA GPU with compatible CUDA, PyTorch, CuPy and RAPIDS installations. Run the commands below from the repository root. Set the two paths to directories on your machine.

```bash
export INPUT_DIR=/path/to/downloaded_data
export OUTPUT_DIR=/path/to/analysis_outputs
```

Place external inputs in `INPUT_DIR`. Models and analysis outputs are generated locally in `OUTPUT_DIR`, where subsequent steps read them. Use the same output directory for CODEX and scRNA-seq so the RNA analysis can find the CODEX marker results.

## Run the analyses

### 1. CODEX

Start with `cells_expression.csv`, `cells_annotation.csv` and `cells_metadata.csv`. At the broad-lineage and subtype stages, `--pfi` measures permutation feature importance and `--ale` estimates how predicted cell-type probabilities vary with marker expression.

```bash
python codex/step01_prepare.py           # Join expression, coordinates and labels
python codex/step02_broad_lineage.py     # Train lineage classifiers and reassess low-confidence calls
python codex/step02_broad_lineage.py --pfi
python codex/step02_broad_lineage.py --ale
python codex/step03_broad_benchmark.py   # Compare lineage predictions against published annotations
python codex/step04_subtype_gmm.py       # Assign subtypes and identify GZMB-defined CD4 CTLs
python codex/step04_subtype_gmm.py --pfi
python codex/step04_subtype_gmm.py --ale
python codex/step06_distances.py         # Measure T-cell distances to each B-cell HLA-DR state
python codex/step07_motifs.py            # Classify the B-cell neighborhoods around T cells
python codex/step08_interactions.py      # Test receptor–ligand proximity and T-cell score correlations
```

### 2. scRNA-seq

Build the fixed signature from the CODEX PFI and ALE results, then prepare the RNA cohorts. The last two commands score the cells and compare three ways of weighting the signature.

```bash
python scrna/scrna_fixed_signature.py --mode prepare-signature
python scrna/scrna_preprocess.py --dataset all
python scrna/scrna_fixed_signature.py --mode score
python scrna/scrna_fixed_signature.py --mode sensitivity
```

### 3. Opal

Run these commands with the reviewed Opal tables. Choose a private output directory outside the code repository and separate from the input directory. The survival command reads the full-precision cutoff produced by the first command.

```bash
export INPUT_DIR=/path/to/private/opal_inputs
export OUTPUT_DIR=/path/to/private/opal_outputs
python opal/opal_analysis.py hla-cutoff
python opal/opal_analysis.py survival
python opal/opal_analysis.py distribution
python opal/opal_analysis.py spatial
```

Keep the generated Kaplan–Meier and censoring coordinates private because they contain observed follow-up times.

## Technical reference

<details>
<summary>CODEX inputs, outputs and options by step</summary>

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

</details>

<details>
<summary>scRNA-seq input formats, outputs and scoring options</summary>

| Methods Stage | Command | Required Input Filenames | Output Filenames (`OUTPUT_DIR`) |
|---|---|---|---|
| Frozen CODEX directional signature construction | `python scrna/scrna_fixed_signature.py --mode prepare-signature` | `OUTPUT_DIR` (PFI files fall back to `INPUT_DIR`): all 5 PFI files `{step02,step04b}__{pfi_run.json,selected_read_only_input_audit.csv,class_feature_joint_importance_summary.csv,paired_iteration_top20_attribution_frequency.csv,paired_iteration_vs_ensemble_reconciliation.csv}` (mandatory fail-closed `output_file_hashes` and numeric reconciliation verification) and ALE files `{step02,step04b}__{ale_run.json,class_feature_marker_response_summary.csv}` (mandatory fail-closed `source_pfi_manifest_sha256` verification) | `step02_broad_directional_signature_features.csv`, `step04b_tcell_directional_signature_features.csv`, `combined_fixed_class_direction_signature_features.csv` |
| External scRNA-seq cohort 1 (VRJUNV) preprocessing & CODEX-gene proxy extraction | `python scrna/scrna_preprocess.py --dataset roider` (`--overwrite`) | `OUTPUT_DIR`: `combined_fixed_class_direction_signature_features.csv`; `INPUT_DIR`: `sample_sheet.csv` (directly supports the **native heiDATA `VRJUNV` nested layout** with `SampleName` and `<SampleName>/<SampleName>/` or `<SampleName>/` per-sample 10x files `matrix.mtx[.gz]`, `barcodes.tsv[.gz]`, `features.tsv[.gz]` or `genes.tsv[.gz]` without manual conversion, plus optional flat layout with `matrix_file`, `barcodes_file`, `genes_or_features_file` columns) and semicolon-delimited (`;`) `AnnotationBcells.csv`, `Annotation_Tcells.csv` (required columns: `Sample`, `Barcode`, `Population`) | `01_roider_codex_proxy_features.h5ad`, `Roider__codex_gene_proxy_coverage.csv`, `step09_input_manifest.json`, `AnnotationBcells_curated.csv`, `Annotation_Tcells_curated.csv`, `annotation_conflicting_B_T_keys.csv` |
| External scRNA-seq cohort 2 (GSE182434) preprocessing & CODEX-gene proxy extraction | `python scrna/scrna_preprocess.py --dataset gse182434` (`--overwrite`) | `OUTPUT_DIR`: `combined_fixed_class_direction_signature_features.csv`; `INPUT_DIR`: `GSE182434_raw_count_matrix.txt.gz` and tab-delimited `GSE182434_cell_annotation.txt.gz` (required columns: `ID`, `Patient`, and `CellType`, mandatory for both broad and T-cell subtype evaluation) | `01_gse182434_codex_proxy_features.h5ad`, `GSE182434__codex_gene_proxy_coverage.csv`, `step10_input_manifest.json` |
| Fixed-signature cross-modality scoring & evaluation (`D` = `Roider`, `GSE182434`) | `python scrna/scrna_fixed_signature.py --mode score` (`--datasets`, `--overwrite`) | `OUTPUT_DIR`: `combined_fixed_class_direction_signature_features.csv`, both feature H5ADs, both coverage CSVs, curated Roider CSVs (`AnnotationBcells_curated.csv`, `Annotation_Tcells_curated.csv`, `annotation_conflicting_B_T_keys.csv`), and both manifests (`step09_input_manifest.json`, `step10_input_manifest.json`) | `{D}_{signature_proxy_weights,signature_proxy_coverage_audit}.csv`, `{D}_{cell_predictions,class_scores,evaluation_mask_audit}.csv.gz`, `pooled_cell_metrics.csv`, `sample_patient_metrics.csv` (or isolated `{D}__{pooled_cell,sample_patient}_metrics.csv` for single-cohort `--datasets`), `{D}_{task}_{method}_{confusion_matrix,classification_report}.csv` |
| Three-arm sign-only sensitivity (`C` = `canonical_compatible`, `strict_conflict_free`) | `python scrna/scrna_fixed_signature.py --mode sensitivity` (`--overwrite`) | `OUTPUT_DIR`: `combined_fixed_class_direction_signature_features.csv`, both feature H5ADs, both coverage CSVs, curated Roider CSVs, both manifests, `{D}_signature_proxy_weights.csv`, and `pooled_cell_metrics.csv` | `{D}_{C}_proxy_weights.csv`, `{D}_{C}_cell_predictions.csv.gz`, `three_arm_{pooled_cell_metrics,sample_patient_metrics,pairwise_metric_deltas}.csv`, `alias_direction_conflict_audit.csv`, `{C}_{D}_{task}_{arm}_{confusion_matrix,confusion_matrix_row_normalized,classification_report}.csv` |

PFI files are read from `OUTPUT_DIR`, with `INPUT_DIR` as a fallback. Previously generated PFI and ALE results can be used in place of rerunning those CODEX steps.

The mode aliases are `--prepare-signature`, `--score` and `--sensitivity`. To score one cohort, use `--datasets Roider` or `--datasets GSE182434`. The script writes cohort-specific summary files. Three-arm sensitivity uses both cohorts.

`--mode all` requires prepared RNA inputs and reuses existing validated signatures when their seed matches the upstream PFI manifests (`--random-seed` defaults to 42). Regenerate signatures with `--mode prepare-signature --overwrite` or `--mode all --overwrite`.

</details>

<details>
<summary>Opal input tables, outputs and command options</summary>

| Command | Private Input Default (`INPUT_DIR`) & Flags | Local Private Output Filenames (`OUTPUT_DIR`) |
|---|---|---|
| `hla-cutoff` | `hla-proportions.csv` (`--column`, `--input`, `--output`, `--overwrite`) | `hla_cutoff.json`, `cutoff_bandwidth_sensitivity.csv`, `reflected_kde_coordinates.csv`, `opal_hla-cutoff_run.json` |
| `survival` | `patients.csv` + full-precision cutoff (`OUTPUT_DIR/hla_cutoff.json`, `--hla-cutoff`, or `--hla-cutoff-json`; `--input`, `--output`, `--overwrite`) | `roc24_cutoffs.csv`, `roc_cutoffs_all_horizons.csv`, `roc_curve_coordinates.csv`, `logrank_tests.csv`, `numbers_at_risk.csv`, `km_coordinates.csv` (private), `km_censor_coordinates.csv` (private), `opal_survival_run.json` |
| `distribution` | `proportions.csv` (`--input`, `--output`, `--overwrite`) | `violin_summary.csv`, `opal_distribution_run.json` |
| `spatial` | `selected-core-means.csv` (`--input`, `--output`, `--overwrite`) | `boxplot_statistics.csv`, `boxplot_statistics.json`, `exclusion_counts.csv`, `opal_spatial_run.json` |

</details>

<details>
<summary>Shared CODEX modules and saved model filenames</summary>

- [codex_common.py](codex/codex_common.py) provides shared label mappings, analysis settings, statistical utilities and model storage.
- [codex_mlp_worker.py](codex/codex_mlp_worker.py) trains the PyTorch multilayer perceptron and runs inference with its saved weights.
- [codex_attribution.py](codex/codex_attribution.py) computes PFI and ALE for the fitted XGBoost and multilayer perceptron ensemble.

Broad-lineage and subtype models share an output directory. In these filenames, `{stage}` is `broad`, `B_cells`, `T_cells`, `Myeloid_cells` or `Stromal_cells`, and `{III}` is the iteration number (`001`–`100`).

- `{stage}__model_manifest.json`
- `{stage}__iter_{III}__iteration.json`
- `{stage}__iter_{III}__scaler.joblib`
- `{stage}__iter_{III}__rf_model.joblib`
- `{stage}__iter_{III}__xgb_model.json`
- `{stage}__iter_{III}__enet_model.joblib`
- `{stage}__iter_{III}__mlp_model.pt`

</details>

<details>
<summary>Path overrides and temporary files</summary>

- The default input directory is the current directory and the default output directory is `./outputs`. Opal requires outputs outside the repository.
- To override the paths on the command line, use `--input-dir` and `--output-dir` for CODEX Steps 01–04, or `--input` and `--output` for Steps 06–08 and Opal.
- Use `--overwrite` to replace existing target outputs.
- For `--pfi` and `--ale`, set `ALE_SCRATCH_DIR` to choose a temporary directory for the CUDA worker. The default is `/dev/shm` when space permits, then the system temporary directory.

</details>

## Additional scripts

The corresponding authors can provide scripts for the exploratory R-IPI-adjusted Cox models and clinical baseline summaries, Opal cell-size validation, and the five-method cell-annotation benchmark upon reasonable request.
