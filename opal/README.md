# Opal analysis code

This package contains analysis/reference code for already reviewed patient-level
proportions and selected-core distance summaries. It does not contain patient,
survival, clinical, raw-cell, segmentation, image or study snapshot data. No patient
identifier column is required or exported. Source inputs remain private. Code availability does not authorize study-data
disclosure.

Code location: [khsoon97/Analysis_script — opal](https://github.com/khsoon97/Analysis_script/tree/main/opal).
The [repository root](https://github.com/khsoon97/Analysis_script) contains the
separate CODEX/scRNA reference and Figure-replay package. Run the commands below
from this `opal` directory. No DOI or versioned release identifier is assigned.

The private cohort builder, membership rules, study-specific exceptions, clinical
Table S1 generation, raw nearest-cell reconstruction and subsequent Cox analyses
are outside this package. Users must provide the reviewed upstream summaries;
this code does not decide clinical classifications, construct cohorts, recompute
core-level ratios or repeat patient/core selection.

## Environment and checks

The author-recorded environment was Python 3.13.11, NumPy 2.2.6, pandas 2.3.3,
SciPy 1.15.3, scikit-learn 1.7.2, statsmodels 0.14.6 and Matplotlib 3.10.8.
`requirements.txt` records the direct numerical versions; it is not a complete
historical environment lock. The aggregate commands do not use Matplotlib.
No fonts are redistributed. Original edited Figure appearance and native Figure
exports are not reproduced here.

From this directory, run the synthetic-only tests with:

```bash
python -B -m unittest discover -s tests -v
python -B cli.py --help
```

Imports do not read study inputs, run analyses or create outputs. Every analysis
command requires an explicit private CSV and a new output directory outside both
the upload package tree and the input directory. Existing output directories are
rejected. CSV input uses pandas `float_precision='round_trip'`. All examples below
use placeholder paths; no data are included.

## Patient-level survival input

Provide one already reviewed aggregate row per patient, with these columns:

| Columns | Meaning |
| --- | --- |
| `OS_months`, `OS_event` | Reviewed OS time in months and event indicator |
| `PFS_months`, `PFS_event` | Reviewed PFS time in months and event indicator |
| `HLAIIpos_B_per_B_cell` | HLA-II-positive B cells / B cells (%) |
| `CD4T`, `CD8T` | Parent T populations / all cells (%) |
| `CD4_CTL_per_CD4T`, `CD8_CTL_per_CD8T` | CTLs / parent T population (%) |
| `CD4_CTL_per_Tot`, `CD8_CTL_per_Tot` | CTLs / all cells (%) |

The event-valid mask retains finite times ≥0 except the sentinel 999 and events
0 or 1. Factor-specific missing values are excluded. HLA values must be finite;
provided proportions must be within 0–100. Zero-month endpoints and measured zero
proportions are retained. The command does not infer endpoint definitions.

```bash
python -B cli.py survival --input /private-inputs/patients.csv --output /new-results/survival --hla-cutoff FULL_PRECISION_REVIEWED_HLA_CUTOFF_PERCENT
```

Replace the cutoff placeholder with the full-precision reviewed numerical value,
not a rounded display value. This required density-valley HLA cutoff stratifies
the six HLA × T-cell comparisons. It is distinct from the endpoint-specific HLA
ROC cutoffs. The command preserves 24-month cumulative/dynamic IPCW ROC cutoff
selection and 36/60-month horizon sensitivity, weighted AUC/ROC, event-direction
orientation, the minimum `max(20, ceil(0.10*n))` in each endpoint-valid Low/High
group, original candidate and tie ordering, and `G(t-)` versus `G(horizon)` for
censoring weights. A horizon lacking sufficient cases/controls or a valid cutoff
raises an error; no alternative horizon or cutoff is selected automatically.

Outputs are `roc24_cutoffs.csv`, `roc_cutoffs_all_horizons.csv`,
`roc_curve_coordinates.csv`, `logrank_tests.csv`, `numbers_at_risk.csv`,
`km_coordinates.csv`, `km_censor_coordinates.csv` and `run.json`. The HLA metric
has a standalone Low/High analysis; each T metric has four HLA × T-cell groups
and Low/High T-cell comparisons within each HLA stratum. Risk counts use the
original 30-month tick rule and `time >= tick`. KM exports include step and
censor coordinates. Comparisons are unadjusted; same-cohort cutoff optimization
is exploratory and does not establish independent prognostic value.

## Patient-level distribution input

Provide reviewed per-metric patient medians in percent, with columns:
`B_cell`, `CD8T`, `CD4T`, `HLAIIpos_B_per_Tot`, `HLAIIneg_B_per_Tot`,
`CD8T_GZMBsp`, `CD8T_PRFsp`, `CD8T_GZPR`, `CD4T_GZMBsp`, `CD4T_PRFsp`,
`CD4T_GZPR`, `CD8_CTL_per_CD8T`, `CD4_CTL_per_CD4T`.
These are the original panel metrics. CTL uses the original GZMB-positive OR
PRF1-positive definition. Stored ratios are used as provided; the private upstream
aggregation and any reviewed denominator handling are not reconstructed.

```bash
python -B cli.py distribution --input /private-inputs/proportions.csv --output /new-results/distribution
```

The command writes `violin_summary.csv` and `run.json`. Missing/non-numeric metric
entries are excluded per metric; measured zeros remain. Each metric must have
numeric observations within 0–100. Summaries preserve median, 25th/75th
percentiles, mean, minimum and maximum; no inferential tests are added.

## Selected-core spatial input

Provide columns `group`, `total_cells`, `compared_cells`, `mean_pos_um`,
`mean_neg_um`, with one already selected core per group row. Expected display
groups are `CD4 T`, `CD8 T`, `CD4 CTL`, `CD8 CTL`; row order preserves the supplied
group order. Counts must be nonnegative integers, with `compared_cells <=
total_cells`. Eligible means must be finite and within 0–50 µm. Upstream means
must already follow the original both-distances ≤50 µm and tie-exclusion rule.
No core or patient identifier is required. Missing means for ineligible rows are
allowed.

```bash
python -B cli.py spatial --input /private-inputs/selected-core-means.csv --output /new-results/spatial
```

The command writes `boxplot_statistics.json`, `boxplot_statistics.csv`,
`exclusion_counts.csv` and `run.json`. Only `compared_cells > 0` rows enter the
distance summaries. Each eligible selected core has equal weight, independent
of compared-cell count. The original quantile, 1.5×IQR Tukey whisker and flier
rules are preserved. These are descriptive summaries, not patient-level inference.

## Optional HLA density-valley calculation

Provide finite percentages in `HLAIIpos_B_per_B_cell`, or select another reviewed
percentage column explicitly with `--column`.

```bash
python -B cli.py hla-cutoff --input /private-inputs/hla-proportions.csv --output /new-results/hla-cutoff --column HLAIIpos_B_per_B_cell
```

This preserves the 0–100 boundary-reflected Gaussian KDE, Scott multipliers
0.7/1/1.3, two-mode requirement and bounded continuous valley minimization.
No survival endpoint is used. It writes `hla_cutoff.json`,
`cutoff_bandwidth_sensitivity.csv`, `reflected_kde_coordinates.csv` and `run.json`.
The survival command never reads this output implicitly.

## Provenance

`provenance.json` maps functions and preserved calculations to original source
basenames and SHA-256 values. It includes no original absolute paths, private
membership configuration, source manifests, data or fitted artifacts. Exact
original numerical survival functions are copied without AST changes; other
modules isolate the specified original calculations from private I/O.
