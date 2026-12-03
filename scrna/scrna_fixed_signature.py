#!/usr/bin/env python3
"""scRNA Fixed-Signature Validation: 2-arm scoring and 3-arm sensitivity analysis.

Validates frozen CODEX marker signatures across the Roider (VRJUNV) and
GSE182434 scRNA-seq cohorts without retraining or transferring classifier
objects.

Inputs:
    - prepare-signature: Step02 and Step04B PFI outputs
      ({step02,step04b}__{pfi_run.json,class_feature_joint_importance_summary.csv,
      paired_iteration_top20_attribution_frequency.csv,
      paired_iteration_vs_ensemble_reconciliation.csv}, searched in OUTPUT_DIR
      first with INPUT_DIR fallback) and ALE outputs
      ({step02,step04b}__{ale_run.json,class_feature_marker_response_summary.csv}
      in OUTPUT_DIR).
    - score: OUTPUT_DIR/combined_fixed_class_direction_signature_features.csv
      plus Step09 and Step10 manifests, proxy H5ADs, and coverage CSVs produced
      by scrna/scrna_preprocess.py.
    - sensitivity: OUTPUT_DIR/combined_fixed_class_direction_signature_features.csv,
      Step09 and Step10 manifests and proxy H5ADs, proxy weight CSVs, and
      OUTPUT_DIR/pooled_cell_metrics.csv.

Outputs (to OUTPUT_DIR):
    - prepare-signature: step02_broad_directional_signature_features.csv,
      step04b_tcell_directional_signature_features.csv,
      combined_fixed_class_direction_signature_features.csv.
    - score: {D}_{signature_proxy_weights,signature_proxy_coverage_audit}.csv,
      {D}_{cell_predictions,class_scores,evaluation_mask_audit}.csv.gz,
      pooled_cell_metrics.csv and sample_patient_metrics.csv (or
      {D}__pooled_cell_metrics.csv and {D}__sample_patient_metrics.csv for
      single-cohort runs), and per-task confusion matrices and classification
      reports.
    - sensitivity: {D}_{C}_proxy_weights.csv, {D}_{C}_cell_predictions.csv.gz,
      three_arm_{pooled_cell_metrics,sample_patient_metrics,pairwise_metric_deltas}.csv,
      alias_direction_conflict_audit.csv, and per-arm confusion matrices and
      classification reports.

Usage:
    INPUT_DIR=/path/to/inputs OUTPUT_DIR=/path/to/outputs \\
        python scrna/scrna_fixed_signature.py --mode {prepare-signature,score,sensitivity,all} [--overwrite]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    f1_score,
)


# ── Configuration & Runtime I/O ──────────────────────────────────────────────

DEFAULT_SEED = 42
PREPARED_INPUT_CONTRACT_VERSION = 1
ANALYSIS_FAMILY = "frozen_fixed_signature"
EXPECTED_FEATURE_ROWS = 650
EXPECTED_FEATURES = 50
EXPECTED_CLASSES = 13
EXPECTED_BROAD_FEATURE_ROWS = 250
EXPECTED_BROAD_CLASSES = 5
DIRECTION_CONSISTENCY_THRESHOLD = 0.8
DIRECTION_ZERO_TOLERANCE = 1e-12
PFI_RECONCILIATION_TOLERANCE = 1e-10
PFI_MAX_ALLOWED_TOLERANCE = 1e-6

BROAD_CLASS_ORDER = [
    "B cells",
    "Myeloid cells",
    "NK cells",
    "Stromal cells",
    "T cells",
]
TCELL_CLASS_DISPLAY = {
    "Th": "TH",
    "Tfh": "TFH",
    "Treg": "TREG",
    "CD8T": "CD8T",
    "CD4_CTL": "CD4_CTL",
    "Tpr": "TPR",
}

EXPECTED_DATASETS = ("Roider", "GSE182434")
SENSITIVITY_DATASETS = ("GSE182434", "Roider")
EXPECTED_TASK_TRUTH = {
    "broad": "reference_broad_codex",
    "tcell_subtype": "reference_tcell_subtype",
}
EXPECTED_ROUTING = "fixed_reference_target_mask"
EXPECTED_DIRECTION_METRIC = "patient-equal first-order ALE q10-to-q90 contrast"

EXPECTED_ROIDER_CURATED_ANNOTATIONS = {
    "b_annotation_curated": "AnnotationBcells_curated.csv",
    "t_annotation_curated": "Annotation_Tcells_curated.csv",
    "conflicting_b_t_keys": "annotation_conflicting_B_T_keys.csv",
}

DATASET_SPECS = {
    "Roider": {
        "h5ad_name": "01_roider_codex_proxy_features.h5ad",
        "coverage_name": "Roider__codex_gene_proxy_coverage.csv",
        "manifest_name": "step09_input_manifest.json",
        "stage": "Step09",
        "group_col": "Sample",
    },
    "GSE182434": {
        "h5ad_name": "01_gse182434_codex_proxy_features.h5ad",
        "coverage_name": "GSE182434__codex_gene_proxy_coverage.csv",
        "manifest_name": "step10_input_manifest.json",
        "stage": "Step10",
        "group_col": "Patient",
    },
}

TASK_CLASS_ORDER = {
    "broad": ["B cells", "Myeloid cells", "NK cells", "Stromal cells", "T cells"],
    "tcell_subtype": ["TH", "TFH", "TREG", "CD8T", "CD4_CTL", "TPR"],
}

METHOD_SPECS = {
    "equal_weight": {
        "analysis_label": "marker_only",
        "display": "Marker only",
        "weight_col": "equal_weight_proxy_weight",
    },
    "direction_aware": {
        "analysis_label": "marker_ale_direction_weighted",
        "display": "Marker + ALE direction × importance",
        "weight_col": "direction_aware_proxy_weight",
    },
}

CLASS_DISPLAY = {
    **{label: label for label in TASK_CLASS_ORDER["broad"]},
    **{label: label for label in TASK_CLASS_ORDER["tcell_subtype"]},
}

CONTRACTS = ("canonical_compatible", "strict_conflict_free")
SENSITIVITY_METHODS = {
    "marker_only": {
        "display": "Marker only",
        "weight_col": "ablation_marker_weight",
    },
    "collapsed_sign_only": {
        "display": "ALE sign only",
        "weight_col": "ablation_sign_weight",
    },
    "sign_plus_importance": {
        "display": "ALE sign × PFI weight",
        "weight_col": "ablation_sign_importance_weight",
    },
}


def get_io_dirs() -> tuple[Path, Path]:
    """Resolve INPUT_DIR and OUTPUT_DIR from the current environment."""
    return (
        Path(os.environ.get("INPUT_DIR", ".")),
        Path(os.environ.get("OUTPUT_DIR", "./outputs")),
    )


def _resolve_pfi_dir(prefix: str, *, input_dir: Path, output_dir: Path) -> Path:
    """Prefer OUTPUT_DIR for self-generated PFI outputs, falling back to INPUT_DIR."""
    if (Path(output_dir) / f"{prefix}__pfi_run.json").is_file():
        return Path(output_dir)
    return Path(input_dir)


def dataset_paths(output_dir: Path | None = None) -> dict[str, dict[str, object]]:
    """Resolve dataset H5AD, coverage, and manifest paths under ``output_dir``."""
    _, default_out = get_io_dirs()
    base = default_out if output_dir is None else Path(output_dir)
    return {
        dataset: {
            "h5ad": base / str(spec["h5ad_name"]),
            "coverage": base / str(spec["coverage_name"]),
            "manifest": base / str(spec["manifest_name"]),
            "stage": str(spec["stage"]),
            "group_col": str(spec["group_col"]),
        }
        for dataset, spec in DATASET_SPECS.items()
    }


@dataclass(frozen=True)
class Step04BRun:
    run_id: str
    root: Path
    manifest: dict[str, Any]
    method: str
    completed_at: str


@dataclass(frozen=True)
class Step02Run:
    run_id: str
    root: Path
    manifest: dict[str, Any]
    completed_at: str


@dataclass(frozen=True)
class EvaluationTask:
    task_id: str
    truth_col: str
    reference_labels: tuple[str, ...]
    model_labels: tuple[str, ...]
    truth: pd.Series
    description: str


def _as_bool(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    return values.astype("string").str.strip().str.lower().eq("true")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_no_overwrite(paths: list[Path], *, overwrite: bool) -> None:
    """Fail closed if any target output already exists unless overwrite is True."""
    if overwrite:
        return
    existing = [Path(path).name for path in paths if Path(path).exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing output files without --overwrite: {existing}"
        )


def _normalise_hash_value(value: object) -> object:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _semantic_rows_sha256(rows) -> str:
    digest = hashlib.sha256()
    for row in rows:
        payload = [_normalise_hash_value(value) for value in row]
        digest.update(
            json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _sequence_sha256(values) -> str:
    return _semantic_rows_sha256((position, value) for position, value in enumerate(values))


def _truth_semantic_sha256(obs: pd.DataFrame) -> str:
    required = ["reference_broad_codex", "reference_tcell_subtype"]
    missing = [column for column in required if column not in obs.columns]
    if missing:
        raise KeyError(f"Prepared scRNA input lacks truth columns: {missing}")
    return _semantic_rows_sha256(
        (
            position,
            cell_id,
            broad,
            subtype,
        )
        for position, (cell_id, broad, subtype) in enumerate(
            zip(
                obs.index.astype(str),
                obs["reference_broad_codex"],
                obs["reference_tcell_subtype"],
            )
        )
    )


def _coverage_semantic_sha256(coverage: pd.DataFrame) -> str:
    columns = [
        "codex_marker",
        "feature_col",
        "requested_genes",
        "present_genes",
        "covered",
        "n_present_genes",
    ]
    missing = [column for column in columns if column not in coverage.columns]
    if missing:
        raise KeyError(f"Prepared proxy coverage lacks columns: {missing}")
    return _semantic_rows_sha256(
        (position, *(row[column] for column in columns))
        for position, (_, row) in enumerate(coverage.loc[:, columns].iterrows())
    )


def _lineage_gate(task_id: str) -> str:
    if task_id == "tcell_subtype":
        return "reference_broad_codex == 'T cells'"
    if task_id == "broad":
        return "reference broad truth in evaluable label space"
    raise KeyError(f"Unknown fixed-signature task: {task_id}")


def _evaluation_semantic_sha256(
    dataset: str,
    task_id: str,
    cell_ids: pd.Index,
    truth: pd.Series,
    included: pd.Series,
) -> str:
    gate = _lineage_gate(task_id)
    return _semantic_rows_sha256(
        (
            dataset,
            task_id,
            position,
            cell_id,
            truth_value,
            bool(is_included),
            gate,
        )
        for position, (cell_id, truth_value, is_included) in enumerate(
            zip(cell_ids.astype(str), truth, included)
        )
    )


# ── PFI & ALE Directional Input Validation and Proxy-Group Collapse ──────────


def _validated_ale_summary(
    ale_dir: Path,
    *,
    prefix: str,
    expected_rows: int,
    expected_classes: int,
    source_label: str,
    pfi_dir: Path | None = None,
) -> pd.DataFrame:
    """Validate one completed DLBCL q10-to-q90 ALE response summary."""
    ale_dir = Path(ale_dir)
    manifest_path = ale_dir / f"{prefix}__ale_run.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path.name)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    effective_complete = bool(
        manifest.get("status") == "complete"
        and manifest.get("input_unchanged") is True
    )
    direction = manifest.get("direction_contract", {})
    if (
        not effective_complete
        or manifest.get("retraining") is not False
        or manifest.get("source_models_read_only") is not True
        or direction.get("metric") != EXPECTED_DIRECTION_METRIC
        or direction.get("consistency")
        != "minimum of pair sign consistency and support sign concordance"
    ):
        raise RuntimeError(f"{source_label} ALE bundle is not effectively complete")

    if "source_pfi_manifest_sha256" not in manifest:
        raise RuntimeError(
            f"{source_label} ALE manifest lacks required source_pfi_manifest_sha256"
        )
    recorded = manifest["source_pfi_manifest_sha256"]
    if isinstance(recorded, dict):
        expected_sha = recorded.get("sha256")
        expected_size = recorded.get("size", recorded.get("size_bytes"))
    else:
        expected_sha = recorded
        expected_size = manifest.get("source_pfi_manifest_size")
    if not isinstance(expected_sha, str) or not expected_sha:
        raise RuntimeError(
            f"{source_label} ALE manifest source_pfi_manifest_sha256 is invalid"
        )
    if pfi_dir is None:
        default_in, _ = get_io_dirs()
        resolved_pfi_dir = _resolve_pfi_dir(
            prefix, input_dir=default_in, output_dir=ale_dir
        )
    else:
        resolved_pfi_dir = Path(pfi_dir)
    pfi_manifest_path = resolved_pfi_dir / f"{prefix}__pfi_run.json"
    if not pfi_manifest_path.is_file():
        raise FileNotFoundError(pfi_manifest_path.name)
    if expected_size is not None:
        try:
            expected_size_int = int(expected_size)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"{source_label} ALE manifest source PFI size is invalid"
            ) from exc
        if int(pfi_manifest_path.stat().st_size) != expected_size_int:
            raise RuntimeError(
                f"{source_label} ALE manifest source PFI manifest size mismatch"
            )
    if _sha256(pfi_manifest_path) != expected_sha:
        raise RuntimeError(
            f"{source_label} ALE manifest source_pfi_manifest_sha256 mismatch"
        )

    path = ale_dir / f"{prefix}__class_feature_marker_response_summary.csv"
    if not path.is_file():
        raise FileNotFoundError(path.name)
    table = pd.read_csv(path, float_precision="round_trip")
    required = {
        "stage",
        "lineage",
        "class",
        "feature",
        "feature_position",
        "mean_ale_q10_to_q90_probability_change",
        "pair_sign_consistency",
        "support_sign_concordance",
        "direction_consistency",
        "direction_consistency_threshold",
        "direction_symbol",
        "n_iterations",
        "response_metric",
        "class_normalized_importance",
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"{source_label} ALE summary lacks columns: {missing}")
    keys = ["stage", "lineage", "class", "feature", "feature_position"]
    if (
        len(table) != expected_rows
        or table["feature"].nunique() != EXPECTED_FEATURES
        or table[["stage", "class"]].drop_duplicates().shape[0] != expected_classes
        or table.duplicated(keys).any()
        or not table.groupby(["stage", "class"])["feature"]
        .nunique()
        .eq(EXPECTED_FEATURES)
        .all()
        or not table["n_iterations"].eq(100).all()
        or not np.allclose(
            table["direction_consistency_threshold"].to_numpy(dtype=float),
            DIRECTION_CONSISTENCY_THRESHOLD,
            atol=0.0,
            rtol=0.0,
        )
        or set(table["response_metric"].astype(str)) != {EXPECTED_DIRECTION_METRIC}
    ):
        raise RuntimeError(
            f"{source_label} ALE summary must contain {expected_classes} classes x "
            f"{EXPECTED_FEATURES} features x 100 iterations"
        )

    mean = table["mean_ale_q10_to_q90_probability_change"].to_numpy(dtype=float)
    sign = np.where(
        mean > DIRECTION_ZERO_TOLERANCE,
        1,
        np.where(mean < -DIRECTION_ZERO_TOLERANCE, -1, 0),
    ).astype(int)
    stable = (
        (sign != 0)
        & table["pair_sign_consistency"].to_numpy(dtype=float).__ge__(
            DIRECTION_CONSISTENCY_THRESHOLD
        )
        & table["support_sign_concordance"].to_numpy(dtype=float).__ge__(
            DIRECTION_CONSISTENCY_THRESHOLD
        )
    )
    expected_symbol = np.where(stable, np.where(sign > 0, "+", "−"), "±")
    if not np.array_equal(
        table["direction_symbol"].astype(str).to_numpy(), expected_symbol
    ):
        raise RuntimeError(f"{source_label} ALE symbols do not match the saved response")
    table["ale_direction_sign"] = sign
    table["ale_direction_stable"] = stable
    table["ale_response_file"] = path.name
    table["ale_manifest_file"] = manifest_path.name
    return table.sort_values(keys, kind="mergesort").reset_index(drop=True)


def _add_ale_directional_semantics(
    *,
    pfi_dir: Path,
    ale_dir: Path,
    prefix: str,
    weights: pd.DataFrame,
    weight_column: str,
    expected_rows: int,
    expected_classes: int,
    source_label: str,
) -> pd.DataFrame:
    """Attach stable DLBCL ALE direction to pinned permutation magnitude."""
    ale = _validated_ale_summary(
        ale_dir,
        prefix=prefix,
        expected_rows=expected_rows,
        expected_classes=expected_classes,
        source_label=source_label,
        pfi_dir=pfi_dir,
    )
    joint_path = Path(pfi_dir) / f"{prefix}__class_feature_joint_importance_summary.csv"
    joint = pd.read_csv(joint_path, float_precision="round_trip")
    if "rank_within_class" not in joint:
        raise ValueError(f"{source_label} joint importance lacks rank_within_class")
    ranks = joint[
        ["stage", "lineage", "class", "feature", "rank_within_class"]
    ].rename(columns={"rank_within_class": "specificity_rank_within_class"})
    ale_columns = [
        "stage",
        "lineage",
        "class",
        "feature",
        "feature_position",
        "mean_ale_q10_to_q90_probability_change",
        "pair_sign_consistency",
        "support_sign_concordance",
        "direction_consistency",
        "direction_consistency_threshold",
        "direction_symbol",
        "ale_direction_sign",
        "ale_direction_stable",
        "ale_response_file",
        "ale_manifest_file",
        "class_normalized_importance",
    ]
    table = weights.merge(
        ranks,
        on=["stage", "lineage", "class", "feature"],
        how="left",
        validate="one_to_one",
    ).merge(
        ale[ale_columns],
        on=["stage", "lineage", "class", "feature", "feature_position"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_ale"),
    )
    if table[["specificity_rank_within_class", "ale_direction_sign"]].isna().any().any():
        raise RuntimeError(f"{source_label} ALE direction and rank join is incomplete")
    ale_weight_column = (
        "class_normalized_importance_ale"
        if "class_normalized_importance_ale" in table.columns
        else "class_normalized_importance"
    )
    if not np.allclose(
        table[weight_column].to_numpy(dtype=float),
        table[ale_weight_column].to_numpy(dtype=float),
        atol=1e-12,
        rtol=0.0,
    ):
        raise RuntimeError(f"{source_label} ALE bundle does not match pinned importance")

    ranked = table.sort_values(
        ["stage", "class", weight_column, "feature_position"],
        ascending=[True, True, False, True],
        kind="mergesort",
    ).copy()
    ranked["magnitude_rank_within_class"] = (
        ranked.groupby(["stage", "class"], sort=False).cumcount() + 1
    )
    table = table.merge(
        ranked[["stage", "class", "feature", "magnitude_rank_within_class"]],
        on=["stage", "class", "feature"],
        how="left",
        validate="one_to_one",
    )
    table["class_importance_magnitude"] = table[weight_column]
    table["secondary_mean_direction_sign"] = table["ale_direction_sign"].astype(int)
    table["secondary_direction_consistency_fraction"] = table[
        "direction_consistency"
    ].astype(float)
    table["secondary_direction_consistency_threshold"] = DIRECTION_CONSISTENCY_THRESHOLD
    table["secondary_direction_consistent"] = table["ale_direction_stable"].astype(bool)
    table["secondary_stable_direction_sign"] = np.where(
        table["secondary_direction_consistent"],
        table["secondary_mean_direction_sign"],
        0,
    ).astype(int)
    table["primary_mean_direction_sign"] = table["ale_direction_sign"].astype(int)
    table["primary_direction_consistency_fraction"] = table[
        "pair_sign_consistency"
    ].astype(float)
    table["primary_secondary_direction_agreement"] = table[
        "support_sign_concordance"
    ].ge(DIRECTION_CONSISTENCY_THRESHOLD)
    table["primary_secondary_agreement_sensitivity_gate"] = table[
        "ale_direction_stable"
    ].astype(bool)
    table["primary_secondary_agreement_used_for_selection"] = False
    table["direction_metric"] = EXPECTED_DIRECTION_METRIC
    table["direction_scope_used_for_weight_sign"] = (
        "all routed DLBCL cells; patient-equal local effects within each frozen pair"
    )
    table["direction_rows_filtered_upstream"] = False
    table["direction_sign_source"] = "DLBCL q10-to-q90 first-order ALE response"
    table["direction_aware_signed_weight_before_coverage"] = (
        table["secondary_stable_direction_sign"] * table[weight_column]
    )
    table["rank_within_class_semantics"] = "specificity_rank_not_magnitude_rank"
    expected_ranks = set(range(1, EXPECTED_FEATURES + 1))
    for _, frame in table.groupby(["stage", "class"], sort=False):
        if (
            set(frame["specificity_rank_within_class"].astype(int)) != expected_ranks
            or set(frame["magnitude_rank_within_class"].astype(int)) != expected_ranks
        ):
            raise RuntimeError(f"{source_label} does not expose complete explicit ranks")
    return table


def _verify_pfi_output_file_hashes(
    pfi_dir: Path,
    *,
    prefix: str,
    manifest: dict[str, Any],
    require_paired: bool,
    source_label: str,
) -> None:
    """Require and verify byte size and SHA-256 of all 4 canonical PFI CSV outputs."""
    if "output_file_hashes" not in manifest:
        raise RuntimeError(
            f"{source_label} PFI manifest lacks required output_file_hashes"
        )
    hashes = manifest["output_file_hashes"]
    if not isinstance(hashes, dict):
        raise RuntimeError(
            f"{source_label} PFI manifest output_file_hashes must be a mapping"
        )
    required_files = [
        f"{prefix}__selected_read_only_input_audit.csv",
        f"{prefix}__class_feature_joint_importance_summary.csv",
        f"{prefix}__paired_iteration_top20_attribution_frequency.csv",
        f"{prefix}__paired_iteration_vs_ensemble_reconciliation.csv",
    ]
    missing_keys = [name for name in required_files if name not in hashes]
    if missing_keys:
        raise RuntimeError(
            f"{source_label} PFI manifest output_file_hashes lacks entries: {missing_keys}"
        )
    base = Path(pfi_dir)
    for name, entry in hashes.items():
        if not isinstance(name, str) or Path(name).name != name:
            raise RuntimeError(
                f"{source_label} PFI output_file_hashes entry must be a basename: {name!r}"
            )
        if not isinstance(entry, dict):
            raise RuntimeError(
                f"{source_label} PFI output_file_hashes entry for {name} is malformed"
            )
        expected_sha = entry.get("sha256")
        raw_size = entry.get("size", entry.get("size_bytes"))
        if not isinstance(expected_sha, str) or not expected_sha or raw_size is None:
            raise RuntimeError(
                f"{source_label} PFI output_file_hashes entry for {name} lacks size or sha256"
            )
        try:
            expected_size = int(raw_size)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"{source_label} PFI output_file_hashes size for {name} is invalid"
            ) from exc
        target = base / name
        if not target.is_file():
            raise RuntimeError(
                f"{source_label} PFI output file listed in output_file_hashes is missing: {name}"
            )
        actual_size = int(target.stat().st_size)
        if actual_size != expected_size:
            raise RuntimeError(
                f"{source_label} PFI output size mismatch for {name}: "
                f"expected {expected_size}, got {actual_size}"
            )
        actual_sha = _sha256(target)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"{source_label} PFI output SHA-256 mismatch for {name}"
            )


def _verify_pfi_reconciliation_numeric(
    reconciliation: pd.DataFrame,
    joint: pd.DataFrame,
    frequency: pd.DataFrame,
    *,
    expected_rows: int,
    source_label: str,
) -> None:
    """Cross-verify reconciliation CSV numerically against joint and paired-frequency tables."""
    keys = ["stage", "lineage", "class", "feature"]
    required_reconcile = set(keys) | {"within_tolerance"}
    missing = sorted(required_reconcile - set(reconciliation.columns))
    if missing:
        raise ValueError(
            f"{source_label} reconciliation table lacks columns: {missing}"
        )
    if (
        len(reconciliation) != expected_rows
        or reconciliation.duplicated(keys).any()
        or not _as_bool(reconciliation["within_tolerance"]).all()
    ):
        raise RuntimeError(
            f"{source_label} paired attribution does not reconcile with ensemble importance"
        )

    joint_sub = joint[keys + ["signed_probability_drop_in_baseline_class"]].copy()
    freq_sub = frequency[keys + ["mean_iteration_signed_probability_drop"]].copy()
    if joint_sub.duplicated(keys).any() or freq_sub.duplicated(keys).any():
        raise RuntimeError(
            f"{source_label} joint or paired-frequency table has duplicate reconciliation keys"
        )
    reconcile_cols = list(keys)
    for col in (
        "paired_iteration_mean_signed_probability_drop",
        "ensemble_signed_probability_drop",
        "signed_difference",
        "absolute_difference",
        "tolerance",
    ):
        if col in reconciliation.columns:
            reconcile_cols.append(col)

    merged = (
        reconciliation[reconcile_cols]
        .merge(joint_sub, on=keys, how="outer", indicator="_joint_merge")
        .merge(freq_sub, on=keys, how="outer", indicator="_freq_merge")
    )
    if (
        len(merged) != expected_rows
        or not merged["_joint_merge"].eq("both").all()
        or not merged["_freq_merge"].eq("both").all()
    ):
        raise RuntimeError(
            f"{source_label} reconciliation keys do not match joint and paired-frequency tables 1-to-1"
        )

    ensemble_vals = pd.to_numeric(
        merged["signed_probability_drop_in_baseline_class"], errors="raise"
    ).to_numpy(dtype=float)
    paired_vals = pd.to_numeric(
        merged["mean_iteration_signed_probability_drop"], errors="raise"
    ).to_numpy(dtype=float)
    if not (np.all(np.isfinite(ensemble_vals)) and np.all(np.isfinite(paired_vals))):
        raise RuntimeError(
            f"{source_label} reconciliation inputs contain non-finite attribution values"
        )

    if "tolerance" in merged.columns:
        tolerances = pd.to_numeric(merged["tolerance"], errors="raise").to_numpy(
            dtype=float
        )
        if (
            not np.all(np.isfinite(tolerances))
            or np.any(tolerances < 0.0)
            or np.any(tolerances > PFI_MAX_ALLOWED_TOLERANCE)
        ):
            raise RuntimeError(
                f"{source_label} reconciliation tolerance is invalid or exceeds "
                f"{PFI_MAX_ALLOWED_TOLERANCE:g}"
            )
    else:
        tolerances = np.full(expected_rows, PFI_RECONCILIATION_TOLERANCE, dtype=float)

    actual_signed_diff = paired_vals - ensemble_vals
    actual_abs_diff = np.abs(actual_signed_diff)
    if not np.all(actual_abs_diff <= tolerances):
        worst = float(np.max(actual_abs_diff))
        raise RuntimeError(
            f"{source_label} paired-iteration mean attribution diverges from ensemble "
            f"importance (max abs diff={worst:.3e})"
        )

    if "ensemble_signed_probability_drop" in merged.columns:
        rec_ens = pd.to_numeric(
            merged["ensemble_signed_probability_drop"], errors="raise"
        ).to_numpy(dtype=float)
        if not np.allclose(rec_ens, ensemble_vals, atol=1e-12, rtol=0.0):
            raise RuntimeError(
                f"{source_label} reconciliation ensemble_signed_probability_drop "
                "does not match joint importance summary"
            )
    if "paired_iteration_mean_signed_probability_drop" in merged.columns:
        rec_paired = pd.to_numeric(
            merged["paired_iteration_mean_signed_probability_drop"], errors="raise"
        ).to_numpy(dtype=float)
        if not np.allclose(rec_paired, paired_vals, atol=1e-12, rtol=0.0):
            raise RuntimeError(
                f"{source_label} reconciliation paired_iteration_mean_signed_probability_drop "
                "does not match paired-frequency summary"
            )
    if "signed_difference" in merged.columns:
        rec_signed = pd.to_numeric(
            merged["signed_difference"], errors="raise"
        ).to_numpy(dtype=float)
        if not np.allclose(rec_signed, actual_signed_diff, atol=1e-12, rtol=0.0):
            raise RuntimeError(
                f"{source_label} reconciliation signed_difference does not match recomputed difference"
            )
    if "absolute_difference" in merged.columns:
        rec_abs = pd.to_numeric(
            merged["absolute_difference"], errors="raise"
        ).to_numpy(dtype=float)
        if not np.allclose(rec_abs, actual_abs_diff, atol=1e-12, rtol=0.0):
            raise RuntimeError(
                f"{source_label} reconciliation absolute_difference does not match recomputed difference"
            )


def _load_step04b_manifest(pfi_dir: Path) -> dict[str, Any]:
    path = Path(pfi_dir) / "step04b__pfi_run.json"
    if not path.is_file():
        raise FileNotFoundError(path.name)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete" or payload.get("input_unchanged") is not True:
        raise RuntimeError("Step04B PFI run manifest is not complete")
    if payload.get("execution_profile") != "fast_chunk":
        raise RuntimeError("Step04B PFI execution profile must be fast_chunk")
    if payload.get("selected_models") != ["XGB", "MLP"]:
        raise RuntimeError("Step04B PFI selected_models must be ['XGB', 'MLP']")
    if payload.get("selected_iterations") != list(range(1, 101)):
        raise RuntimeError("Step04B PFI selected_iterations must be 1..100")
    if int(payload.get("feature_count", -1)) != EXPECTED_FEATURES:
        raise RuntimeError("Step04B PFI feature_count mismatch")
    if int(payload.get("subtype_count", -1)) != EXPECTED_CLASSES:
        raise RuntimeError("Step04B PFI subtype_count mismatch")
    return payload


def _validate_joint_summary(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path.name)
    table = pd.read_csv(path, float_precision="round_trip")
    required = {
        "stage",
        "lineage",
        "class",
        "feature",
        "signed_probability_drop_in_baseline_class",
        "class_normalized_importance",
        "positive_effect_fraction",
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Step04B joint summary lacks columns: {missing}")
    if (
        len(table) != EXPECTED_FEATURE_ROWS
        or table["feature"].nunique() != EXPECTED_FEATURES
        or table[["stage", "class"]].drop_duplicates().shape[0] != EXPECTED_CLASSES
    ):
        raise RuntimeError("Step04B joint summary must contain 13 classes x 50 features")
    return table


def _validate_paired_tables(
    pfi_dir: Path,
    joint: pd.DataFrame | None = None,
) -> pd.DataFrame:
    frequency_path = Path(pfi_dir) / "step04b__paired_iteration_top20_attribution_frequency.csv"
    reconciliation_path = (
        Path(pfi_dir) / "step04b__paired_iteration_vs_ensemble_reconciliation.csv"
    )
    if not frequency_path.is_file() or not reconciliation_path.is_file():
        raise FileNotFoundError("Step04B paired attribution CSV files are incomplete")
    frequency = pd.read_csv(frequency_path, float_precision="round_trip")
    required = {
        "stage",
        "lineage",
        "class",
        "feature",
        "feature_position",
        "positive_top_k_count",
        "mean_iteration_signed_probability_drop",
        "positive_top_k_attribution_frequency",
        "n_iterations",
        "top_k",
    }
    missing = sorted(required - set(frequency.columns))
    if missing:
        raise ValueError(f"Paired attribution table lacks columns: {missing}")
    if (
        len(frequency) != EXPECTED_FEATURE_ROWS
        or not frequency["n_iterations"].eq(100).all()
        or not frequency["top_k"].eq(20).all()
        or frequency.duplicated(["stage", "class", "feature"]).any()
        or not frequency["positive_top_k_count"].between(0, 100).all()
        or not np.allclose(
            frequency["positive_top_k_attribution_frequency"].to_numpy(dtype=float),
            frequency["positive_top_k_count"].to_numpy(dtype=float) / 100.0,
            atol=1e-12,
            rtol=0.0,
        )
    ):
        raise RuntimeError(
            "Paired attribution contract must be 13 x 50, 100 iterations, top-20"
        )
    if joint is None:
        joint = _validate_joint_summary(
            Path(pfi_dir) / "step04b__class_feature_joint_importance_summary.csv"
        )
    reconciliation = pd.read_csv(reconciliation_path, float_precision="round_trip")
    _verify_pfi_reconciliation_numeric(
        reconciliation,
        joint,
        frequency,
        expected_rows=EXPECTED_FEATURE_ROWS,
        source_label="Step04B",
    )
    return frequency


def resolve_step04b_run(pfi_dir: Path | None = None) -> Step04BRun:
    """Validate and resolve the pinned completed Step04B PFI inputs."""
    default_in, default_out = get_io_dirs()
    base = (
        _resolve_pfi_dir("step04b", input_dir=default_in, output_dir=default_out)
        if pfi_dir is None
        else Path(pfi_dir)
    )
    manifest = _load_step04b_manifest(base)
    completed_at = str(manifest.get("completed_at", ""))
    run_id = str(manifest.get("run_id", "step04b_pfi"))
    paired = manifest.get("paired_iteration_attribution", {})
    paired_enabled = paired.get("enabled") is True and int(paired.get("top_k", -1)) == 20
    _verify_pfi_output_file_hashes(
        base,
        prefix="step04b",
        manifest=manifest,
        require_paired=paired_enabled,
        source_label="Step04B",
    )
    joint = _validate_joint_summary(
        base / "step04b__class_feature_joint_importance_summary.csv"
    )
    if paired_enabled:
        _validate_paired_tables(base, joint=joint)
        return Step04BRun(run_id, base, manifest, "paired_iteration", completed_at)
    return Step04BRun(run_id, base, manifest, "joint_ensemble", completed_at)


def load_step04b_class_weights(
    *,
    pfi_dir: Path | None = None,
    require_paired: bool = False,
) -> tuple[Step04BRun, pd.DataFrame]:
    """Return the completed ensemble weight and optional paired stability metadata."""
    selected = resolve_step04b_run(pfi_dir)
    if require_paired and selected.method != "paired_iteration":
        raise RuntimeError(
            "This scRNA signature contract requires a completed paired-attribution run"
        )
    joint = _validate_joint_summary(
        selected.root / "step04b__class_feature_joint_importance_summary.csv"
    )
    table = joint[
        [
            "stage",
            "lineage",
            "class",
            "feature",
            "signed_probability_drop_in_baseline_class",
            "class_normalized_importance",
        ]
    ].rename(
        columns={
            "signed_probability_drop_in_baseline_class": "signed_attribution",
            "class_normalized_importance": "step04b_class_weight",
        }
    )
    if selected.method == "paired_iteration":
        frequency = _validate_paired_tables(selected.root, joint=joint)[
            [
                "stage",
                "lineage",
                "class",
                "feature",
                "feature_position",
                "positive_top_k_count",
                "mean_iteration_signed_probability_drop",
                "positive_top_k_attribution_frequency",
                "n_iterations",
                "top_k",
            ]
        ].rename(
            columns={
                "positive_top_k_attribution_frequency": "stability_fraction",
            }
        )
        table = table.merge(
            frequency,
            on=["stage", "lineage", "class", "feature"],
            how="left",
            validate="one_to_one",
        )
        stability_metric = "positive top-20 attribution frequency across paired iterations"
        paired_available = True
    else:
        table["stability_fraction"] = math.nan
        stability_metric = "not available until a completed paired-iteration run exists"
        paired_available = False
    table = table.copy()
    if bool(table["step04b_class_weight"].lt(0).any()):
        raise RuntimeError("Step04B class-normalized importance contains a negative weight")
    totals = table.groupby(["stage", "class"])["step04b_class_weight"].transform("sum")
    if not np.allclose(totals.to_numpy(dtype=float), 1.0, atol=1e-10, rtol=0.0):
        raise RuntimeError("Step04B class-normalized importance does not sum to one per class")
    table["stability_metric"] = stability_metric
    table["paired_stability_available"] = paired_available
    table["source_method"] = selected.method
    table["source_run_id"] = selected.run_id
    table["source_completed_at"] = selected.completed_at
    table["weight_definition"] = (
        "class_normalized_importance from the same completed joint XGB+MLP run"
    )
    table["frequency_used_as_weight"] = False
    return selected, table.sort_values(
        ["stage", "class", "step04b_class_weight", "feature"],
        ascending=[True, True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def load_ale_directional_step04b_class_weights(
    *,
    pfi_dir: Path | None = None,
    ale_dir: Path | None = None,
) -> tuple[Step04BRun, pd.DataFrame]:
    """Load pinned Step04B importance with the completed DLBCL ALE sign."""
    default_in, default_out = get_io_dirs()
    ale_base = default_out if ale_dir is None else Path(ale_dir)
    pfi_base = (
        _resolve_pfi_dir("step04b", input_dir=default_in, output_dir=ale_base)
        if pfi_dir is None
        else Path(pfi_dir)
    )
    selected, weights = load_step04b_class_weights(pfi_dir=pfi_base, require_paired=True)
    table = _add_ale_directional_semantics(
        pfi_dir=pfi_base,
        ale_dir=ale_base,
        prefix="step04b",
        weights=weights,
        weight_column="step04b_class_weight",
        expected_rows=EXPECTED_FEATURE_ROWS,
        expected_classes=EXPECTED_CLASSES,
        source_label="Step04B",
    )
    return selected, table


def _validate_step02_manifest(pfi_dir: Path) -> dict[str, Any]:
    path = Path(pfi_dir) / "step02__pfi_run.json"
    if not path.is_file():
        raise FileNotFoundError(path.name)
    payload = json.loads(path.read_text(encoding="utf-8"))
    required_contract = (
        payload.get("status") == "complete"
        and payload.get("input_unchanged") is True
        and payload.get("execution_profile") == "fast_chunk"
        and payload.get("retraining") is False
        and payload.get("source_models_read_only") is True
        and payload.get("source_h5ad_read_only") is True
        and payload.get("selected_models") == ["XGB", "MLP"]
        and payload.get("selected_iterations") == list(range(1, 101))
        and int(payload.get("feature_count", -1)) == EXPECTED_FEATURES
        and int(payload.get("class_count", -1)) == EXPECTED_BROAD_CLASSES
        and float(payload.get("baseline_saved_prediction_agreement", -1.0)) == 1.0
    )
    paired = payload.get("paired_iteration_attribution", {})
    if (
        not required_contract
        or paired.get("enabled") is not True
        or int(paired.get("top_k", -1)) != 20
    ):
        raise RuntimeError(
            f"Pinned Step02 run does not satisfy the completed 5-class paired contract: {path.name}"
        )
    return payload


def _validate_step02_joint_summary(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path.name)
    table = pd.read_csv(path, float_precision="round_trip")
    required = {
        "stage",
        "lineage",
        "class",
        "feature",
        "signed_probability_drop_in_baseline_class",
        "class_normalized_importance",
        "positive_effect_fraction",
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Step02 broad joint summary lacks columns: {missing}")
    class_feature = table[["class", "feature"]]
    if (
        len(table) != EXPECTED_BROAD_FEATURE_ROWS
        or table["feature"].nunique() != EXPECTED_FEATURES
        or table[["stage", "class"]].drop_duplicates().shape[0] != EXPECTED_BROAD_CLASSES
        or set(table["stage"].astype(str)) != {"broad"}
        or set(table["lineage"].astype(str)) != {"Broad lineage"}
        or set(table["class"].astype(str)) != set(BROAD_CLASS_ORDER)
        or class_feature.duplicated().any()
        or not table.groupby("class")["feature"].nunique().eq(EXPECTED_FEATURES).all()
    ):
        raise RuntimeError("Step02 broad summary must contain 5 classes x 50 features")
    signed = table["signed_probability_drop_in_baseline_class"].to_numpy(dtype=float)
    normalized = table["class_normalized_importance"].to_numpy(dtype=float)
    if np.any(normalized < 0) or not np.array_equal(normalized > 0, signed > 0):
        raise RuntimeError(
            "Step02 class_normalized_importance must be positive exactly for positive attribution"
        )
    totals = table.groupby("class")["class_normalized_importance"].sum().to_numpy(
        dtype=float
    )
    if not np.allclose(totals, 1.0, atol=1e-10, rtol=0.0):
        raise RuntimeError("Step02 broad class-normalized importance does not sum to one")
    return table


def _validate_step02_paired_tables(
    pfi_dir: Path,
    joint: pd.DataFrame | None = None,
) -> pd.DataFrame:
    frequency_path = Path(pfi_dir) / "step02__paired_iteration_top20_attribution_frequency.csv"
    reconciliation_path = (
        Path(pfi_dir) / "step02__paired_iteration_vs_ensemble_reconciliation.csv"
    )
    if not frequency_path.is_file() or not reconciliation_path.is_file():
        raise FileNotFoundError("Step02 broad paired attribution CSV files are incomplete")
    frequency = pd.read_csv(frequency_path, float_precision="round_trip")
    required = {
        "stage",
        "lineage",
        "class",
        "feature",
        "feature_position",
        "positive_top_k_count",
        "mean_iteration_signed_probability_drop",
        "positive_top_k_attribution_frequency",
        "n_iterations",
        "top_k",
    }
    missing = sorted(required - set(frequency.columns))
    if missing:
        raise ValueError(f"Step02 broad paired table lacks columns: {missing}")
    if (
        len(frequency) != EXPECTED_BROAD_FEATURE_ROWS
        or frequency.duplicated(["stage", "class", "feature"]).any()
        or not frequency["n_iterations"].eq(100).all()
        or not frequency["top_k"].eq(20).all()
        or not frequency["positive_top_k_count"].between(0, 100).all()
        or not np.allclose(
            frequency["positive_top_k_attribution_frequency"].to_numpy(dtype=float),
            frequency["positive_top_k_count"].to_numpy(dtype=float) / 100.0,
            atol=1e-12,
            rtol=0.0,
        )
    ):
        raise RuntimeError(
            "Step02 broad paired contract must be 5 x 50, 100 iterations, top-20"
        )
    if joint is None:
        joint = _validate_step02_joint_summary(
            Path(pfi_dir) / "step02__class_feature_joint_importance_summary.csv"
        )
    reconciliation = pd.read_csv(reconciliation_path, float_precision="round_trip")
    _verify_pfi_reconciliation_numeric(
        reconciliation,
        joint,
        frequency,
        expected_rows=EXPECTED_BROAD_FEATURE_ROWS,
        source_label="Step02 broad",
    )
    return frequency


def resolve_step02_broad_run(pfi_dir: Path | None = None) -> Step02Run:
    """Validate and resolve the pinned completed Step02 broad PFI inputs."""
    default_in, default_out = get_io_dirs()
    base = (
        _resolve_pfi_dir("step02", input_dir=default_in, output_dir=default_out)
        if pfi_dir is None
        else Path(pfi_dir)
    )
    manifest = _validate_step02_manifest(base)
    _verify_pfi_output_file_hashes(
        base,
        prefix="step02",
        manifest=manifest,
        require_paired=True,
        source_label="Step02 broad",
    )
    joint = _validate_step02_joint_summary(
        base / "step02__class_feature_joint_importance_summary.csv"
    )
    _validate_step02_paired_tables(base, joint=joint)
    return Step02Run(
        run_id=str(manifest.get("run_id", "step02_pfi")),
        root=base,
        manifest=manifest,
        completed_at=str(manifest.get("completed_at", "")),
    )


def load_step02_broad_class_weights(
    *,
    pfi_dir: Path | None = None,
) -> tuple[Step02Run, pd.DataFrame]:
    """Load positive Step02 broad weights and paired top-20 stability metadata."""
    selected = resolve_step02_broad_run(pfi_dir)
    joint = _validate_step02_joint_summary(
        selected.root / "step02__class_feature_joint_importance_summary.csv"
    )
    frequency = _validate_step02_paired_tables(selected.root, joint=joint)
    weights = joint[
        [
            "stage",
            "lineage",
            "class",
            "feature",
            "signed_probability_drop_in_baseline_class",
            "class_normalized_importance",
        ]
    ].rename(
        columns={
            "signed_probability_drop_in_baseline_class": "signed_attribution",
        }
    )
    weights = weights.merge(
        frequency[
            [
                "stage",
                "lineage",
                "class",
                "feature",
                "feature_position",
                "positive_top_k_count",
                "mean_iteration_signed_probability_drop",
                "positive_top_k_attribution_frequency",
                "n_iterations",
                "top_k",
            ]
        ].rename(
            columns={"positive_top_k_attribution_frequency": "stability_fraction"}
        ),
        on=["stage", "lineage", "class", "feature"],
        how="left",
        validate="one_to_one",
    )
    weights["source_method"] = "paired_iteration"
    weights["source_run_id"] = selected.run_id
    weights["source_completed_at"] = selected.completed_at
    weights["frequency_used_as_weight"] = False
    return selected, weights


def load_ale_directional_step02_broad_class_weights(
    *,
    pfi_dir: Path | None = None,
    ale_dir: Path | None = None,
) -> tuple[Step02Run, pd.DataFrame]:
    """Load pinned Step02 importance with the completed DLBCL ALE sign."""
    default_in, default_out = get_io_dirs()
    ale_base = default_out if ale_dir is None else Path(ale_dir)
    pfi_base = (
        _resolve_pfi_dir("step02", input_dir=default_in, output_dir=ale_base)
        if pfi_dir is None
        else Path(pfi_dir)
    )
    selected, weights = load_step02_broad_class_weights(pfi_dir=pfi_base)
    table = _add_ale_directional_semantics(
        pfi_dir=pfi_base,
        ale_dir=ale_base,
        prefix="step02",
        weights=weights,
        weight_column="class_normalized_importance",
        expected_rows=EXPECTED_BROAD_FEATURE_ROWS,
        expected_classes=EXPECTED_BROAD_CLASSES,
        source_label="Step02 broad",
    )
    return selected, table


def build_step02_broad_directional_signature_support(
    weights: pd.DataFrame,
) -> pd.DataFrame:
    """Use stable DLBCL ALE direction with permutation-importance magnitude."""
    support = weights.loc[
        weights["secondary_direction_consistent"]
        & weights["class_importance_magnitude"].gt(0)
    ].copy()
    if support[["stage", "class"]].drop_duplicates().shape[0] != EXPECTED_BROAD_CLASSES:
        raise RuntimeError("Every Step02 broad class must retain stable directional support")
    support["task"] = "broad"
    support["source_stage"] = "Step02"
    support["source_class"] = support["class"].astype(str)
    direction_metrics = set(support["direction_metric"].astype(str))
    if direction_metrics != {EXPECTED_DIRECTION_METRIC}:
        raise RuntimeError("Step02 signature support is not DLBCL-ALE based")
    support["signature_support"] = (
        "Step02 DLBCL q10-to-q90 ALE direction with pair and support consistency >=0.8; "
        "class_normalized_importance magnitude"
    )
    support["positive_top20_frequency_role"] = "metadata_only"
    support["frequency_used_as_weight"] = False
    support["primary_secondary_agreement_used_for_selection"] = False
    return support.reset_index(drop=True)


def build_step04b_tcell_directional_signature_support(
    weights: pd.DataFrame,
) -> pd.DataFrame:
    """Restrict stable DLBCL-ALE direction to routed T-cell classes."""
    support = weights.loc[
        weights["stage"].eq("T_cells")
        & weights["secondary_direction_consistent"]
        & weights["class_importance_magnitude"].gt(0)
    ].copy()
    support["source_class"] = support["class"].astype(str)
    support["class"] = support["source_class"].map(TCELL_CLASS_DISPLAY)
    if support["class"].isna().any() or set(support["class"].astype(str)) != set(
        TCELL_CLASS_DISPLAY.values()
    ):
        raise RuntimeError("Every routed Step04B T-cell class must retain stable support")
    support["task"] = "tcell_subtype"
    support["source_stage"] = "Step04B"
    support["class_normalized_importance"] = support["step04b_class_weight"]
    direction_metrics = set(support["direction_metric"].astype(str))
    if direction_metrics != {EXPECTED_DIRECTION_METRIC}:
        raise RuntimeError("Step04B signature support is not DLBCL-ALE based")
    support["signature_support"] = (
        "Step04B T-cell DLBCL q10-to-q90 ALE direction with pair and support "
        "consistency >=0.8; class_normalized_importance magnitude"
    )
    support["positive_top20_frequency_role"] = "metadata_only"
    support["frequency_used_as_weight"] = False
    support["primary_secondary_agreement_used_for_selection"] = False
    return support.reset_index(drop=True)


def collapse_directional_signature_support_to_proxy_groups(
    signature_support: pd.DataFrame,
    coverage_path: Path,
    dataset: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse stable support and L1-normalize signed weights after coverage."""
    required_support = {
        "task",
        "source_stage",
        "lineage",
        "class",
        "source_class",
        "feature",
        "class_importance_magnitude",
        "direction_aware_signed_weight_before_coverage",
        "secondary_mean_direction_sign",
        "secondary_stable_direction_sign",
        "secondary_direction_consistency_fraction",
        "secondary_direction_consistent",
        "primary_secondary_direction_agreement",
        "primary_secondary_agreement_sensitivity_gate",
        "specificity_rank_within_class",
        "magnitude_rank_within_class",
        "stability_fraction",
        "source_method",
        "source_run_id",
        "source_completed_at",
    }
    missing_support = sorted(required_support - set(signature_support.columns))
    if missing_support:
        raise ValueError(f"Directional signature support lacks columns: {missing_support}")
    if not _as_bool(signature_support["secondary_direction_consistent"]).all():
        raise RuntimeError("Directional support contains a feature below the consistency gate")

    coverage = pd.read_csv(coverage_path, float_precision="round_trip")
    required_coverage = {"codex_marker", "feature_col", "covered", "present_genes"}
    missing_coverage = sorted(required_coverage - set(coverage.columns))
    if missing_coverage:
        raise ValueError(f"Coverage table lacks columns: {missing_coverage}")
    coverage = coverage.copy()
    coverage["included"] = _as_bool(coverage["covered"])
    coverage["proxy_group"] = coverage["present_genes"].fillna("").astype(str).map(
        lambda value: "|".join(sorted(filter(None, value.split("|"))))
    )
    coverage["included"] &= coverage["proxy_group"].ne("")
    merged = signature_support.merge(
        coverage[
            ["codex_marker", "feature_col", "included", "proxy_group", "present_genes"]
        ],
        left_on="feature",
        right_on="codex_marker",
        how="left",
        validate="many_to_one",
    )
    merged["included"] = merged["included"].fillna(False).astype(bool)
    merged["dataset"] = dataset
    included = merged.loc[merged["included"]].copy()
    if included.empty:
        raise RuntimeError(f"No covered stable directional support for {dataset}")

    proxy = (
        included.groupby(
            ["dataset", "task", "source_stage", "lineage", "class", "proxy_group"],
            as_index=False,
        )
        .agg(
            markers=("feature", lambda values: "|".join(sorted(set(map(str, values))))),
            feature_cols=(
                "feature_col",
                lambda values: "|".join(sorted(set(map(str, values)))),
            ),
            direction_aware_proxy_weight_raw=(
                "direction_aware_signed_weight_before_coverage",
                "sum",
            ),
            magnitude_mass_before_alias_collapse=("class_importance_magnitude", "sum"),
            min_secondary_direction_consistency_fraction=(
                "secondary_direction_consistency_fraction",
                "min",
            ),
            max_secondary_direction_consistency_fraction=(
                "secondary_direction_consistency_fraction",
                "max",
            ),
            all_primary_secondary_direction_agree=(
                "primary_secondary_direction_agreement",
                "all",
            ),
            all_primary_secondary_sensitivity_gate=(
                "primary_secondary_agreement_sensitivity_gate",
                "all",
            ),
            mean_positive_top20_frequency=("stability_fraction", "mean"),
            source_run_id=("source_run_id", "first"),
            source_completed_at=("source_completed_at", "first"),
        )
    )
    proxy["equal_weight_proxy_weight_raw"] = 1.0
    keys = ["task", "class"]
    equal_totals = proxy.groupby(keys)["equal_weight_proxy_weight_raw"].transform("sum")
    signed_l1_totals = proxy.groupby(keys)["direction_aware_proxy_weight_raw"].transform(
        lambda values: float(np.abs(values.to_numpy(dtype=float)).sum())
    )
    if bool(equal_totals.le(0).any() or signed_l1_totals.le(0).any()):
        raise RuntimeError(f"Directional proxy normalization failed for {dataset}")
    proxy["equal_weight_proxy_weight"] = proxy["equal_weight_proxy_weight_raw"] / equal_totals
    proxy["direction_aware_proxy_weight"] = (
        proxy["direction_aware_proxy_weight_raw"] / signed_l1_totals
    )
    proxy["direction_aware_proxy_weight_sign"] = np.sign(
        proxy["direction_aware_proxy_weight"]
    ).astype(int)
    proxy["weight_comparison_contract"] = (
        "identical stable unique proxy support; equal positive weight versus signed "
        "class_normalized_importance normalized by sum(abs(weight)) after coverage"
    )
    proxy["positive_top20_frequency_role"] = "metadata_only"
    proxy["frequency_used_as_weight"] = False
    proxy["primary_secondary_agreement_used_for_selection"] = False
    equal_sums = proxy.groupby(keys)["equal_weight_proxy_weight"].sum().to_numpy(dtype=float)
    signed_l1_sums = proxy.groupby(keys)["direction_aware_proxy_weight"].apply(
        lambda values: float(np.abs(values.to_numpy(dtype=float)).sum())
    ).to_numpy(dtype=float)
    if not np.allclose(equal_sums, 1.0, atol=1e-10, rtol=0.0):
        raise RuntimeError(f"Equal proxy weights do not sum to one for {dataset}")
    if not np.allclose(signed_l1_sums, 1.0, atol=1e-10, rtol=0.0):
        raise RuntimeError(f"Signed proxy weights do not have unit L1 norm for {dataset}")

    audit_columns = [
        "dataset",
        "task",
        "source_stage",
        "lineage",
        "class",
        "source_class",
        "feature",
        "class_importance_magnitude",
        "direction_aware_signed_weight_before_coverage",
        "secondary_mean_direction_sign",
        "secondary_stable_direction_sign",
        "secondary_direction_consistency_fraction",
        "secondary_direction_consistent",
        "primary_secondary_direction_agreement",
        "primary_secondary_agreement_sensitivity_gate",
        "primary_secondary_agreement_used_for_selection",
        "specificity_rank_within_class",
        "magnitude_rank_within_class",
        "rank_within_class_semantics",
        "stability_fraction",
        "included",
        "proxy_group",
        "feature_col",
        "source_method",
        "source_run_id",
    ]
    return (
        proxy.sort_values(
            ["task", "class", "direction_aware_proxy_weight", "proxy_group"],
            ascending=[True, True, False, True],
            kind="mergesort",
        ).reset_index(drop=True),
        merged[audit_columns]
        .sort_values(["task", "class", "magnitude_rank_within_class", "feature"])
        .reset_index(drop=True),
    )


# ── Prepared-Input Handoff Manifest Write & Validation ──────────────────────


def write_prepared_input_manifest(
    manifest_path: Path,
    *,
    stage: str,
    dataset: str,
    feature_h5ad: Path,
    coverage_csv: Path,
    signature_table: Path,
    feature_names: list[str],
    adata,
    curated_annotation_paths: dict[str, Path] | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Write one Step09 or Step10 handoff manifest recording basenames and SHA-256 digests."""
    if dataset not in EXPECTED_DATASETS:
        raise ValueError(f"Unsupported prepared scRNA dataset: {dataset}")
    expected_stage = str(DATASET_SPECS[dataset]["stage"])
    if stage != expected_stage:
        raise ValueError(f"Prepared input stage mismatch: {stage} != {expected_stage}")
    feature_h5ad = Path(feature_h5ad)
    coverage_csv = Path(coverage_csv)
    signature_table = Path(signature_table)
    manifest_path = Path(manifest_path)
    _check_no_overwrite([manifest_path], overwrite=overwrite)
    for path in (feature_h5ad, coverage_csv, signature_table):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Prepared-input artifact is missing or empty: {path.name}"
            )
    coverage = pd.read_csv(coverage_csv, float_precision="round_trip")
    coverage_markers = coverage["codex_marker"].astype(str).tolist()
    if coverage_markers != list(map(str, feature_names)):
        raise RuntimeError(
            f"{dataset} coverage marker order differs from the prepared signature"
        )
    if int(adata.n_obs) != len(adata.obs.index):
        raise RuntimeError(f"{dataset} AnnData observation count is inconsistent")
    umap_shape = list(np.asarray(adata.obsm["X_umap"]).shape)
    if umap_shape != [int(adata.n_obs), 2]:
        raise RuntimeError(f"{dataset} prepared UMAP shape is invalid: {umap_shape}")
    curated_records: dict[str, dict[str, object]] | None = None
    if curated_annotation_paths is not None:
        curated_records = {}
        for key, raw_path in curated_annotation_paths.items():
            ann_path = Path(raw_path)
            if not ann_path.is_file():
                raise FileNotFoundError(
                    f"Curated annotation file missing: {ann_path.name}"
                )
            ann_df = pd.read_csv(ann_path, sep=";")
            curated_records[str(key)] = {
                "filename": ann_path.name,
                "size_bytes": int(ann_path.stat().st_size),
                "n_rows": int(len(ann_df)),
                "sha256": _sha256(ann_path),
            }
    manifest: dict[str, object] = {
        "contract_version": PREPARED_INPUT_CONTRACT_VERSION,
        "analysis_family": ANALYSIS_FAMILY,
        "status": "complete",
        "stage": stage,
        "dataset": dataset,
        "feature_h5ad": {
            "filename": feature_h5ad.name,
            "size_bytes": int(feature_h5ad.stat().st_size),
            "sha256": _sha256(feature_h5ad),
        },
        "coverage_csv": {
            "filename": coverage_csv.name,
            "size_bytes": int(coverage_csv.stat().st_size),
            "sha256": _sha256(coverage_csv),
            "semantic_sha256": _coverage_semantic_sha256(coverage),
            "n_rows": int(len(coverage)),
        },
        "signature_table": {
            "filename": signature_table.name,
            "size_bytes": int(signature_table.stat().st_size),
            "sha256": _sha256(signature_table),
        },
        "signature_feature_order_sha256": _sequence_sha256(feature_names),
        "n_obs": int(adata.n_obs),
        "umap_shape": umap_shape,
        "ordered_cell_id_sha256": _sequence_sha256(adata.obs.index.astype(str)),
        "truth_semantic_sha256": _truth_semantic_sha256(adata.obs),
    }
    if curated_records is not None:
        manifest["curated_annotations"] = curated_records
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def validate_prepared_input_manifests(
    datasets: tuple[str, ...] = EXPECTED_DATASETS,
    *,
    output_dir: Path | None = None,
    signature_table: Path | None = None,
    verify_hashes: bool = True,
) -> dict[str, dict[str, object]]:
    """Validate mandatory Step09 and Step10 handoff manifests in ``output_dir``."""
    _, default_out = get_io_dirs()
    base = default_out if output_dir is None else Path(output_dir)
    resolved = dataset_paths(base)
    expected_sig_path = (
        base / "combined_fixed_class_direction_signature_features.csv"
        if signature_table is None
        else Path(signature_table)
    )
    if not expected_sig_path.is_file():
        raise FileNotFoundError(expected_sig_path.name)
    expected_sig_sha256 = _sha256(expected_sig_path) if verify_hashes else None
    expected_sig_size = int(expected_sig_path.stat().st_size)
    reports: dict[str, dict[str, object]] = {}
    for dataset in datasets:
        if dataset not in DATASET_SPECS:
            raise ValueError(f"Unsupported dataset: {dataset}")
        spec = DATASET_SPECS[dataset]
        manifest_path = Path(resolved[dataset]["manifest"])
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Mandatory prepared-input manifest is missing: {manifest_path.name}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("contract_version") != PREPARED_INPUT_CONTRACT_VERSION
            or manifest.get("analysis_family") != ANALYSIS_FAMILY
            or manifest.get("status") != "complete"
            or manifest.get("dataset") != dataset
            or manifest.get("stage") != spec["stage"]
        ):
            raise RuntimeError(f"Invalid prepared-input manifest contract for {dataset}")
        h5ad_rec = manifest.get("feature_h5ad")
        cov_rec = manifest.get("coverage_csv")
        if not isinstance(h5ad_rec, dict) or not isinstance(cov_rec, dict):
            raise RuntimeError(
                f"{dataset} manifest lacks feature_h5ad or coverage_csv record"
            )
        if str(h5ad_rec.get("filename", "")) != str(spec["h5ad_name"]):
            raise RuntimeError(
                f"{dataset} manifest feature_h5ad basename mismatch: "
                f"{h5ad_rec.get('filename')!r} != {spec['h5ad_name']!r}"
            )
        if str(cov_rec.get("filename", "")) != str(spec["coverage_name"]):
            raise RuntimeError(
                f"{dataset} manifest coverage_csv basename mismatch: "
                f"{cov_rec.get('filename')!r} != {spec['coverage_name']!r}"
            )
        feature_h5ad = base / str(spec["h5ad_name"])
        coverage_csv = base / str(spec["coverage_name"])
        if not feature_h5ad.is_file():
            raise FileNotFoundError(feature_h5ad.name)
        if not coverage_csv.is_file():
            raise FileNotFoundError(coverage_csv.name)
        if int(feature_h5ad.stat().st_size) != int(h5ad_rec.get("size_bytes", -1)):
            raise RuntimeError(f"{dataset} feature H5AD byte size mismatch")
        if int(coverage_csv.stat().st_size) != int(cov_rec.get("size_bytes", -1)):
            raise RuntimeError(f"{dataset} coverage CSV byte size mismatch")
        sig_record = manifest.get("signature_table")
        if not isinstance(sig_record, dict):
            raise RuntimeError(f"{dataset} manifest lacks signature_table digest record")
        if str(sig_record.get("filename", "")) != expected_sig_path.name:
            raise RuntimeError(f"{dataset} manifest signature_table filename mismatch")
        if int(sig_record.get("size_bytes", -1)) != expected_sig_size:
            raise RuntimeError(f"{dataset} manifest signature_table size mismatch")
        if verify_hashes:
            if sig_record.get("sha256") != expected_sig_sha256:
                raise RuntimeError(
                    f"{dataset} manifest signature_table SHA-256 does not match "
                    f"{expected_sig_path.name}"
                )
            if _sha256(feature_h5ad) != h5ad_rec.get("sha256"):
                raise RuntimeError(f"{dataset} feature H5AD SHA-256 mismatch")
            if _sha256(coverage_csv) != cov_rec.get("sha256"):
                raise RuntimeError(f"{dataset} coverage CSV SHA-256 mismatch")
        coverage = pd.read_csv(coverage_csv, float_precision="round_trip")
        if int(len(coverage)) != int(cov_rec.get("n_rows", -1)):
            raise RuntimeError(f"{dataset} coverage CSV row count mismatch")
        if _coverage_semantic_sha256(coverage) != cov_rec.get("semantic_sha256"):
            raise RuntimeError(f"{dataset} coverage semantic SHA-256 mismatch")
        curated_records = manifest.get("curated_annotations")
        if dataset == "Roider":
            if not isinstance(curated_records, dict):
                raise RuntimeError(
                    "Roider manifest must record curated_annotations digests"
                )
            if set(curated_records.keys()) != set(EXPECTED_ROIDER_CURATED_ANNOTATIONS):
                raise RuntimeError(
                    "Roider manifest curated_annotations keys do not match canonical set: "
                    f"{sorted(curated_records.keys())} != "
                    f"{sorted(EXPECTED_ROIDER_CURATED_ANNOTATIONS)}"
                )
            for key, expected_name in EXPECTED_ROIDER_CURATED_ANNOTATIONS.items():
                rec = curated_records[key]
                if not isinstance(rec, dict) or str(rec.get("filename", "")) != expected_name:
                    raise RuntimeError(
                        f"Roider curated annotation {key} basename mismatch: "
                        f"{rec.get('filename') if isinstance(rec, dict) else rec!r} != {expected_name!r}"
                    )
                ann_path = base / expected_name
                if not ann_path.is_file():
                    raise FileNotFoundError(
                        f"Roider curated annotation missing: {expected_name}"
                    )
                if int(ann_path.stat().st_size) != int(rec.get("size_bytes", -1)):
                    raise RuntimeError(f"Roider curated annotation {key} size mismatch")
                if verify_hashes and _sha256(ann_path) != rec.get("sha256"):
                    raise RuntimeError(f"Roider curated annotation {key} SHA-256 mismatch")
                ann_df = pd.read_csv(ann_path, sep=";")
                if int(len(ann_df)) != int(rec.get("n_rows", -1)):
                    raise RuntimeError(
                        f"Roider curated annotation {key} row count mismatch"
                    )
        reports[dataset] = {
            "manifest_path": manifest_path,
            "manifest_sha256": _sha256(manifest_path),
            "feature_h5ad": feature_h5ad,
            "feature_h5ad_sha256": h5ad_rec["sha256"],
            "coverage_csv": coverage_csv,
            "coverage_csv_sha256": cov_rec["sha256"],
            "signature_table_sha256": sig_record["sha256"],
            "signature_feature_order_sha256": manifest["signature_feature_order_sha256"],
            "n_obs": int(manifest["n_obs"]),
            "umap_shape": list(manifest["umap_shape"]),
            "ordered_cell_id_sha256": manifest["ordered_cell_id_sha256"],
            "truth_semantic_sha256": manifest["truth_semantic_sha256"],
        }
    return reports


# ── 2-Arm Fixed-Signature Scoring & Evaluation ──────────────────────────────


def _zscore(values: pd.Series) -> np.ndarray:
    array = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    mean = float(np.mean(array))
    std = float(np.std(array, ddof=0))
    if not np.isfinite(std) or std <= 0:
        return np.zeros(len(array), dtype=float)
    return (array - mean) / std


def _load_dataset_obs(
    dataset: str,
    *,
    h5ad_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray, Path, dict[str, object]]:
    resolved = dataset_paths(output_dir)
    target = Path(resolved[dataset]["h5ad"]) if h5ad_path is None else Path(h5ad_path)
    if not target.is_file():
        raise FileNotFoundError(target.name)
    before = target.stat()
    input_sha256 = _sha256(target)
    backed = ad.read_h5ad(target, backed="r")
    try:
        obs = backed.obs.copy()
        if "X_umap" not in backed.obsm:
            raise KeyError(f"Saved UMAP is missing: {target.name}")
        umap = np.asarray(backed.obsm["X_umap"], dtype=float).copy()
    finally:
        backed.file.close()
    if umap.shape != (len(obs), 2):
        raise RuntimeError(f"Unexpected UMAP shape for {dataset}: {umap.shape}")
    after = target.stat()
    unchanged = (
        before.st_size == after.st_size
        and before.st_mtime_ns == after.st_mtime_ns
    )
    if not unchanged:
        raise RuntimeError(f"Read-only scRNA input changed while reading: {target.name}")
    obs.index = obs.index.astype(str)
    return (
        obs,
        umap,
        target,
        {
            "filename": target.name,
            "size_bytes_before": int(before.st_size),
            "size_bytes_after": int(after.st_size),
            "mtime_ns_before": int(before.st_mtime_ns),
            "mtime_ns_after": int(after.st_mtime_ns),
            "input_unchanged": True,
            "sha256": input_sha256,
        },
    )


def _proxy_zscores(obs: pd.DataFrame, proxy_weights: pd.DataFrame) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    for proxy_group, group in proxy_weights.groupby("proxy_group", sort=False):
        feature_cols = sorted(
            {
                value
                for joined in group["feature_cols"].astype(str)
                for value in joined.split("|")
                if value
            }
        )
        missing = [column for column in feature_cols if column not in obs.columns]
        if missing:
            raise KeyError(f"scRNA proxy columns are missing for {proxy_group}: {missing}")
        if not feature_cols:
            raise RuntimeError(f"No feature column resolves proxy group {proxy_group}")
        reference = pd.to_numeric(obs[feature_cols[0]], errors="coerce").fillna(0.0).to_numpy(
            dtype=float
        )
        for column in feature_cols[1:]:
            candidate = pd.to_numeric(obs[column], errors="coerce").fillna(0.0).to_numpy(
                dtype=float
            )
            if not np.allclose(reference, candidate, atol=1e-10, rtol=0.0):
                raise RuntimeError(
                    f"CODEX marker columns sharing {proxy_group} are not identical: "
                    f"{feature_cols}"
                )
        cache[str(proxy_group)] = _zscore(obs[feature_cols[0]])
    return cache


def score_dataset(
    obs: pd.DataFrame,
    proxy_weights: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-stage predictions and long class scores without modifying the h5ad."""
    zscores = _proxy_zscores(obs, proxy_weights)
    predictions = pd.DataFrame(index=obs.index)
    score_tables: list[pd.DataFrame] = []
    for task, class_order in TASK_CLASS_ORDER.items():
        task_weights = proxy_weights.loc[proxy_weights["task"].eq(task)].copy()
        observed_classes = set(task_weights["class"].astype(str))
        if observed_classes != set(class_order):
            raise RuntimeError(
                f"Signature class mismatch for {task}: expected {class_order}, "
                f"observed {sorted(observed_classes)}"
            )
        method_matrices: dict[str, np.ndarray] = {}
        for method, method_spec in METHOD_SPECS.items():
            weight_col = str(method_spec["weight_col"])
            class_scores: list[np.ndarray] = []
            for class_name in class_order:
                class_rows = task_weights.loc[task_weights["class"].eq(class_name)]
                score = np.zeros(len(obs), dtype=float)
                for row in class_rows.itertuples(index=False):
                    score += zscores[str(row.proxy_group)] * float(getattr(row, weight_col))
                class_scores.append(score)
            matrix = np.column_stack(class_scores)
            method_matrices[method] = matrix
            pred = np.asarray(class_order, dtype=object)[np.argmax(matrix, axis=1)]
            sorted_scores = np.sort(matrix, axis=1)
            margin = sorted_scores[:, -1] - sorted_scores[:, -2]
            tied = np.isclose(margin, 0.0, atol=1e-12, rtol=0.0)
            pred[tied] = "Unassigned"
            predictions[f"pred_{task}_{method}"] = pred
            predictions[f"score_max_{task}_{method}"] = matrix.max(axis=1)
            predictions[f"score_margin_{task}_{method}"] = margin
        for class_index, class_name in enumerate(class_order):
            score_tables.append(
                pd.DataFrame(
                    {
                        "cell_id": obs.index,
                        "task": task,
                        "class": class_name,
                        "equal_weight_score": method_matrices["equal_weight"][:, class_index],
                        "direction_aware_score": method_matrices["direction_aware"][
                            :, class_index
                        ],
                    }
                )
            )
    return predictions, pd.concat(score_tables, ignore_index=True)


def _make_tasks(dataset: str, obs: pd.DataFrame) -> list[EvaluationTask]:
    if dataset not in DATASET_SPECS:
        raise KeyError(dataset)
    required = {"reference_broad_codex", "reference_tcell_subtype"}
    missing = sorted(required - set(obs.columns))
    if missing:
        raise KeyError(f"{dataset} lacks reference target columns: {missing}")
    broad_truth = obs["reference_broad_codex"].astype("string")
    tcell_truth_raw = obs["reference_tcell_subtype"].astype("string")
    tcell_truth = tcell_truth_raw.where(broad_truth.eq("T cells"), pd.NA)
    return [
        EvaluationTask(
            task_id="broad",
            truth_col="reference_broad_codex",
            reference_labels=tuple(TASK_CLASS_ORDER["broad"]),
            model_labels=tuple(TASK_CLASS_ORDER["broad"] + ["Unassigned"]),
            truth=broad_truth,
            description="Broad reference target space; reference-mapped cells only",
        ),
        EvaluationTask(
            task_id="tcell_subtype",
            truth_col="reference_tcell_subtype",
            reference_labels=("TH", "TFH", "TREG", "CD8T"),
            model_labels=tuple(TASK_CLASS_ORDER["tcell_subtype"] + ["Unassigned"]),
            truth=tcell_truth,
            description=(
                "Evaluable T-cell target space gated by "
                "reference_broad_codex == 'T cells'; Roider TTOX is represented "
                "as CD8T in reference_tcell_subtype"
            ),
        ),
    ]


def _display_predictions(values: pd.Series) -> pd.Series:
    return values.astype(str).map(CLASS_DISPLAY).fillna(values.astype(str))


def _evaluation_mask_sha256(cell_ids: pd.Index) -> str:
    digest = hashlib.sha256()
    for cell_id in cell_ids.astype(str):
        digest.update(cell_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _evaluate_vectors(
    y_true: pd.Series,
    y_pred: pd.Series,
    reference_labels: tuple[str, ...],
    model_labels: tuple[str, ...],
) -> dict[str, object]:
    y_true = y_true.astype(str)
    y_pred = y_pred.astype(str)
    present = [label for label in reference_labels if label in set(y_true)]
    if not present:
        raise RuntimeError("No evaluable reference class remains")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        bacc = float(balanced_accuracy_score(y_true, y_pred))
    macro_present = float(
        f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    )
    macro_model = float(
        f1_score(
            y_true,
            y_pred,
            labels=list(model_labels),
            average="macro",
            zero_division=0,
        )
    )
    outside = ~y_pred.isin(reference_labels)
    return {
        "n_cells": int(len(y_true)),
        "balanced_accuracy": bacc,
        "macro_f1_reference_present_classes": macro_present,
        "macro_f1_model_label_space": macro_model,
        "macro_f1_model_label_space_role": "secondary_diagnostic",
        "reference_present_classes": "|".join(present),
        "model_label_space": "|".join(model_labels),
        "n_pred_outside_reference_label_space": int(outside.sum()),
        "fraction_pred_outside_reference_label_space": float(outside.mean()),
        "outside_predictions_dropped": False,
    }


def evaluate_dataset(
    dataset: str,
    obs: pd.DataFrame,
    predictions: pd.DataFrame,
    group_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    pooled_rows: list[dict[str, object]] = []
    group_rows: list[dict[str, object]] = []
    confusion_tables: dict[str, pd.DataFrame] = {}
    report_tables: dict[str, pd.DataFrame] = {}
    for task in _make_tasks(dataset, obs):
        truth = task.truth
        mask = truth.isin(task.reference_labels)
        if not mask.any():
            raise RuntimeError(f"No evaluable cells for {dataset} ({task.task_id})")
        mask_hash = _evaluation_mask_sha256(obs.index[mask])
        semantic_hash = _evaluation_semantic_sha256(
            dataset,
            task.task_id,
            obs.index,
            truth,
            mask,
        )
        for method in METHOD_SPECS:
            raw_pred = predictions.loc[mask, f"pred_{task.task_id}_{method}"]
            pred = _display_predictions(raw_pred)
            y_true = truth.loc[mask].astype(str)
            metrics = _evaluate_vectors(
                y_true,
                pred,
                task.reference_labels,
                task.model_labels,
            )
            pooled_rows.append(
                {
                    "dataset": dataset,
                    "task": task.task_id,
                    "method": method,
                    "scope": "pooled_cells",
                    "truth_col": task.truth_col,
                    "routing": EXPECTED_ROUTING,
                    "evaluation_mask_sha256": mask_hash,
                    "evaluation_semantic_sha256": semantic_hash,
                    "n_total_dataset_cells": int(len(obs)),
                    "n_reference_excluded": int((~mask).sum()),
                    "task_description": task.description,
                    **metrics,
                }
            )
            confusion = pd.crosstab(y_true, pred).reindex(
                index=list(task.reference_labels),
                columns=list(task.model_labels),
                fill_value=0,
            )
            confusion.index.name = "reference"
            confusion.columns.name = "predicted"
            key = f"{dataset}_{task.task_id}_{method}"
            confusion_tables[key] = confusion
            report_tables[key] = pd.DataFrame(
                classification_report(
                    y_true,
                    pred,
                    labels=[
                        label
                        for label in task.reference_labels
                        if label in set(y_true)
                    ],
                    output_dict=True,
                    zero_division=0,
                )
            ).T
            if group_col not in obs.columns:
                raise KeyError(f"Grouping column is missing for {dataset}: {group_col}")
            groups = obs.loc[mask, group_col].astype("string").fillna("Missing")
            grouped_frame = pd.DataFrame(
                {"truth": y_true, "prediction": pred, "group": groups},
                index=y_true.index,
            )
            for group_name, frame in grouped_frame.groupby("group", sort=True):
                group_metrics = _evaluate_vectors(
                    frame["truth"],
                    frame["prediction"],
                    task.reference_labels,
                    task.model_labels,
                )
                group_rows.append(
                    {
                        "dataset": dataset,
                        "task": task.task_id,
                        "method": method,
                        "group_column": group_col,
                        "group": str(group_name),
                        "truth_col": task.truth_col,
                        "evaluation_mask_sha256": mask_hash,
                        "evaluation_semantic_sha256": semantic_hash,
                        **group_metrics,
                    }
                )
    return (
        pd.DataFrame(pooled_rows),
        pd.DataFrame(group_rows),
        confusion_tables,
        report_tables,
    )


def _build_signature_support_frames(
    input_dir: Path,
    output_dir: Path,
    *,
    random_seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute directional fixed-signature support tables in memory from PFI and ALE inputs."""
    step02_pfi_dir = _resolve_pfi_dir("step02", input_dir=input_dir, output_dir=output_dir)
    step04b_pfi_dir = _resolve_pfi_dir("step04b", input_dir=input_dir, output_dir=output_dir)

    step02, broad_weights = load_ale_directional_step02_broad_class_weights(
        pfi_dir=step02_pfi_dir,
        ale_dir=output_dir,
    )
    broad_support = build_step02_broad_directional_signature_support(broad_weights)
    step04b, subtype_weights = load_ale_directional_step04b_class_weights(
        pfi_dir=step04b_pfi_dir,
        ale_dir=output_dir,
    )
    if (
        "random_seed" not in step02.manifest
        or "random_seed" not in step04b.manifest
        or int(random_seed) != int(step02.manifest["random_seed"])
        or int(random_seed) != int(step04b.manifest["random_seed"])
    ):
        raise RuntimeError(
            "Requested provenance seed does not match both pinned upstream runs: "
            f"requested={random_seed}, Step02={step02.manifest.get('random_seed')}, "
            f"Step04B={step04b.manifest.get('random_seed')}"
        )
    tcell_support = build_step04b_tcell_directional_signature_support(subtype_weights)
    support = pd.concat([broad_support, tcell_support], ignore_index=True, sort=False)

    expected_support = {
        "broad": set(TASK_CLASS_ORDER["broad"]),
        "tcell_subtype": set(TASK_CLASS_ORDER["tcell_subtype"]),
    }
    for task, expected_classes in expected_support.items():
        observed = set(support.loc[support["task"].eq(task), "class"].astype(str))
        if observed != expected_classes:
            raise RuntimeError(
                f"Signature support mismatch for {task}: {sorted(observed)} != "
                f"{sorted(expected_classes)}"
            )
    return broad_support, tcell_support, support


def _assert_signature_frame_matches(
    existing: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    label: str,
) -> None:
    """Assert an existing signature CSV matches the freshly computed DataFrame cell-for-cell."""
    if list(existing.columns) != list(expected.columns):
        raise RuntimeError(
            f"Existing signature CSV {label} columns do not match current validated "
            "PFI/ALE inputs; re-run with '--overwrite' to regenerate."
        )
    if len(existing) != len(expected):
        raise RuntimeError(
            f"Existing signature CSV {label} row count ({len(existing)}) does not match "
            f"current validated PFI/ALE inputs ({len(expected)}); re-run with '--overwrite' to regenerate."
        )
    for col in expected.columns:
        exp_series = expected[col].reset_index(drop=True)
        obs_series = existing[col].reset_index(drop=True)
        exp_na = pd.isna(exp_series).to_numpy()
        obs_na = pd.isna(obs_series).to_numpy()
        if pd.api.types.is_bool_dtype(exp_series):
            if np.any(obs_na):
                raise RuntimeError(
                    f"Existing signature CSV {label} column '{col}' contains missing "
                    "boolean values; re-run with '--overwrite' to regenerate."
                )
            if pd.api.types.is_bool_dtype(obs_series):
                obs_bool = obs_series.to_numpy(dtype=bool)
            else:
                tokens = obs_series.astype("string").str.strip().str.lower()
                if not tokens.isin(["true", "false"]).all():
                    raise RuntimeError(
                        f"Existing signature CSV {label} column '{col}' contains invalid "
                        "boolean values; re-run with '--overwrite' to regenerate."
                    )
                obs_bool = tokens.eq("true").to_numpy(dtype=bool)
            if not np.array_equal(obs_bool, exp_series.to_numpy(dtype=bool)):
                raise RuntimeError(
                    f"Existing signature CSV {label} column '{col}' does not match "
                    "current validated PFI/ALE inputs; re-run with '--overwrite' to regenerate."
                )
        elif pd.api.types.is_numeric_dtype(exp_series):
            if not np.array_equal(obs_na, exp_na):
                raise RuntimeError(
                    f"Existing signature CSV {label} column '{col}' missingness does not match "
                    "current validated PFI/ALE inputs; re-run with '--overwrite' to regenerate."
                )
            valid = ~exp_na
            if np.any(valid):
                exp_vals = pd.to_numeric(exp_series.loc[valid], errors="raise").to_numpy(
                    dtype=float
                )
                try:
                    obs_vals = pd.to_numeric(
                        obs_series.loc[valid], errors="raise"
                    ).to_numpy(dtype=float)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"Existing signature CSV {label} column '{col}' contains non-numeric "
                        "values; re-run with '--overwrite' to regenerate."
                    ) from exc
                if not np.allclose(obs_vals, exp_vals, rtol=0.0, atol=1e-12):
                    raise RuntimeError(
                        f"Existing signature CSV {label} column '{col}' values do not match "
                        "current validated PFI/ALE inputs; re-run with '--overwrite' to regenerate."
                    )
        else:
            exp_str = exp_series.fillna("").astype(str).to_numpy()
            obs_str = obs_series.fillna("").astype(str).to_numpy()
            if not np.array_equal(obs_str, exp_str):
                raise RuntimeError(
                    f"Existing signature CSV {label} column '{col}' values do not match "
                    "current validated PFI/ALE inputs; re-run with '--overwrite' to regenerate."
                )


def _validate_existing_signature_outputs(
    output_dir: Path,
    *,
    input_dir: Path | None = None,
    random_seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Validate existing prepared signature CSVs exhaustively against current PFI/ALE inputs."""
    default_in, _ = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    out_root = Path(output_dir)
    broad_path = out_root / "step02_broad_directional_signature_features.csv"
    tcell_path = out_root / "step04b_tcell_directional_signature_features.csv"
    combined_path = out_root / "combined_fixed_class_direction_signature_features.csv"
    for path in (broad_path, tcell_path, combined_path):
        if not path.is_file():
            raise FileNotFoundError(path.name)

    expected_broad, expected_tcell, expected_combined = _build_signature_support_frames(
        in_root,
        out_root,
        random_seed=random_seed,
    )

    broad = pd.read_csv(broad_path, float_precision="round_trip")
    tcell = pd.read_csv(tcell_path, float_precision="round_trip")
    combined = pd.read_csv(combined_path, float_precision="round_trip")

    _assert_signature_frame_matches(broad, expected_broad, label=broad_path.name)
    _assert_signature_frame_matches(tcell, expected_tcell, label=tcell_path.name)
    _assert_signature_frame_matches(combined, expected_combined, label=combined_path.name)

    feature_names = (
        combined.sort_values(["feature_position", "feature"], kind="mergesort")[
            "feature"
        ]
        .drop_duplicates()
        .astype(str)
        .tolist()
    )
    return {
        "status": "reused_existing",
        "stage": "prepare_signature",
        "step02_broad_rows": int(len(broad)),
        "step04b_tcell_rows": int(len(tcell)),
        "combined_rows": int(len(combined)),
        "n_unique_features": int(len(feature_names)),
        "signature_feature_order_sha256": _sequence_sha256(feature_names),
        "outputs": [broad_path.name, tcell_path.name, combined_path.name],
    }


def prepare_signature(
    *,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    random_seed: int = DEFAULT_SEED,
    overwrite: bool = False,
    reuse_existing: bool = False,
) -> dict[str, object]:
    """Build directional fixed-signature support CSVs from PFI and ALE outputs."""
    default_in, default_out = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    out_root = default_out if output_dir is None else Path(output_dir)
    broad_path = out_root / "step02_broad_directional_signature_features.csv"
    tcell_path = out_root / "step04b_tcell_directional_signature_features.csv"
    combined_path = out_root / "combined_fixed_class_direction_signature_features.csv"
    if (
        reuse_existing
        and not overwrite
        and broad_path.is_file()
        and tcell_path.is_file()
        and combined_path.is_file()
    ):
        return _validate_existing_signature_outputs(
            out_root,
            input_dir=in_root,
            random_seed=random_seed,
        )
    _check_no_overwrite([broad_path, tcell_path, combined_path], overwrite=overwrite)
    out_root.mkdir(parents=True, exist_ok=True)

    broad_support, tcell_support, support = _build_signature_support_frames(
        in_root,
        out_root,
        random_seed=random_seed,
    )

    broad_support.to_csv(broad_path, index=False, float_format="%.17g")
    tcell_support.to_csv(tcell_path, index=False, float_format="%.17g")
    support.to_csv(combined_path, index=False, float_format="%.17g")

    feature_names = (
        support.sort_values(["feature_position", "feature"], kind="mergesort")["feature"]
        .drop_duplicates()
        .astype(str)
        .tolist()
    )
    return {
        "status": "complete",
        "stage": "prepare_signature",
        "step02_broad_rows": int(len(broad_support)),
        "step04b_tcell_rows": int(len(tcell_support)),
        "combined_rows": int(len(support)),
        "n_unique_features": int(len(feature_names)),
        "signature_feature_order_sha256": _sequence_sha256(feature_names),
        "outputs": [broad_path.name, tcell_path.name, combined_path.name],
    }


def score_datasets(
    *,
    output_dir: Path | None = None,
    datasets: tuple[str, ...] = EXPECTED_DATASETS,
    overwrite: bool = False,
) -> dict[str, object]:
    """Score prepared Roider and GSE182434 proxy H5ADs against the fixed signature."""
    _, default_out = get_io_dirs()
    out_root = default_out if output_dir is None else Path(output_dir)
    datasets = tuple(dict.fromkeys(datasets))
    if not datasets:
        raise ValueError("At least one dataset must be specified for scoring.")
    full_cohort_run = set(datasets) == set(EXPECTED_DATASETS)
    if full_cohort_run:
        pooled_filename = "pooled_cell_metrics.csv"
        grouped_filename = "sample_patient_metrics.csv"
    else:
        subset_prefix = "_".join(datasets)
        pooled_filename = f"{subset_prefix}__pooled_cell_metrics.csv"
        grouped_filename = f"{subset_prefix}__sample_patient_metrics.csv"
    target_outputs = [
        out_root / pooled_filename,
        out_root / grouped_filename,
    ]
    for dataset in datasets:
        target_outputs.extend(
            [
                out_root / f"{dataset}_signature_proxy_weights.csv",
                out_root / f"{dataset}_signature_proxy_coverage_audit.csv",
                out_root / f"{dataset}_cell_predictions.csv.gz",
                out_root / f"{dataset}_class_scores.csv.gz",
                out_root / f"{dataset}_evaluation_mask_audit.csv.gz",
            ]
        )
        for task_id in EXPECTED_TASK_TRUTH:
            for method_id in METHOD_SPECS:
                target_outputs.append(
                    out_root / f"{dataset}_{task_id}_{method_id}_confusion_matrix.csv"
                )
                target_outputs.append(
                    out_root / f"{dataset}_{task_id}_{method_id}_classification_report.csv"
                )
    _check_no_overwrite(target_outputs, overwrite=overwrite)

    combined_path = out_root / "combined_fixed_class_direction_signature_features.csv"
    if not combined_path.is_file():
        raise FileNotFoundError(combined_path.name)
    support = pd.read_csv(combined_path, float_precision="round_trip")
    scoring_feature_names = (
        support.sort_values(["feature_position", "feature"], kind="mergesort")["feature"]
        .drop_duplicates()
        .astype(str)
        .tolist()
    )
    scoring_feature_order_sha256 = _sequence_sha256(scoring_feature_names)

    handoff_reports = validate_prepared_input_manifests(
        datasets,
        output_dir=out_root,
        signature_table=combined_path,
        verify_hashes=True,
    )
    for dataset, report in handoff_reports.items():
        if report["signature_feature_order_sha256"] != scoring_feature_order_sha256:
            raise RuntimeError(
                f"{dataset} Step09 or Step10 feature order differs from Step11 signature support"
            )

    all_metrics: list[pd.DataFrame] = []
    all_group_metrics: list[pd.DataFrame] = []
    dataset_summaries: dict[str, dict[str, object]] = {}
    staged_exports: list[dict[str, object]] = []

    # Validate, score, and evaluate ALL datasets in memory before writing any output files.
    for dataset in datasets:
        handoff = handoff_reports[dataset]
        coverage_csv = Path(handoff["coverage_csv"])
        h5ad_path = Path(handoff["feature_h5ad"])
        group_col = str(DATASET_SPECS[dataset]["group_col"])
        proxy, audit = collapse_directional_signature_support_to_proxy_groups(
            support,
            coverage_csv,
            dataset,
        )
        obs, umap, _, _ = _load_dataset_obs(
            dataset, h5ad_path=h5ad_path, output_dir=out_root
        )
        if group_col not in obs.columns:
            raise KeyError(f"Grouping column is missing for {dataset}: {group_col}")
        if int(len(obs)) != int(handoff["n_obs"]):
            raise RuntimeError(f"{dataset} handoff observation count changed")
        if list(umap.shape) != list(handoff["umap_shape"]):
            raise RuntimeError(f"{dataset} handoff UMAP shape changed")
        if _sequence_sha256(obs.index.astype(str)) != handoff["ordered_cell_id_sha256"]:
            raise RuntimeError(f"{dataset} handoff cell order changed")
        if _truth_semantic_sha256(obs) != handoff["truth_semantic_sha256"]:
            raise RuntimeError(f"{dataset} handoff truth semantics changed")

        required_cols = {
            value
            for joined in proxy["feature_cols"].astype(str)
            for value in joined.split("|")
            if value
        }
        missing = sorted(required_cols - set(obs.columns))
        if missing:
            raise KeyError(f"{dataset} is missing required proxy columns: {missing}")

        predictions, score_long = score_dataset(obs, proxy)
        predictions.insert(0, "cell_id", obs.index)
        prediction_export = predictions.copy()
        for column in [
            "reference_population_raw",
            "reference_broad_codex",
            "reference_tcell_subtype",
        ]:
            if column in obs:
                prediction_export[column] = obs[column].astype("string").to_numpy()
        prediction_export["UMAP1"] = umap[:, 0]
        prediction_export["UMAP2"] = umap[:, 1]

        mask_rows: list[pd.DataFrame] = []
        for task in _make_tasks(dataset, obs):
            included = task.truth.isin(task.reference_labels)
            mask_hash = _evaluation_mask_sha256(obs.index[included])
            semantic_hash = _evaluation_semantic_sha256(
                dataset,
                task.task_id,
                obs.index,
                task.truth,
                included,
            )
            mask_rows.append(
                pd.DataFrame(
                    {
                        "cell_id": obs.index,
                        "task": task.task_id,
                        "truth_col": task.truth_col,
                        "reference_truth": task.truth,
                        "included_in_both_methods": included.to_numpy(dtype=bool),
                        "lineage_gate": _lineage_gate(task.task_id),
                        "evaluation_mask_sha256": mask_hash,
                        "evaluation_semantic_sha256": semantic_hash,
                    }
                )
            )
        mask_audit_df = pd.concat(mask_rows, ignore_index=True)

        metrics, group_metrics, confusions, reports = evaluate_dataset(
            dataset,
            obs,
            predictions.set_index("cell_id"),
            group_col,
        )
        denominator_audit = metrics.groupby(["dataset", "task"]).agg(
            mask_hashes=("evaluation_mask_sha256", "nunique"),
            semantic_hashes=("evaluation_semantic_sha256", "nunique"),
            cell_denominators=("n_cells", "nunique"),
            methods=("method", "nunique"),
        )
        if not (
            denominator_audit["mask_hashes"].eq(1).all()
            and denominator_audit["semantic_hashes"].eq(1).all()
            and denominator_audit["cell_denominators"].eq(1).all()
            and denominator_audit["methods"].eq(2).all()
        ):
            raise RuntimeError(
                "Marker-only and marker+ALE-direction/importance denominators "
                f"diverged for {dataset}"
            )
        all_metrics.append(metrics)
        all_group_metrics.append(group_metrics)
        staged_exports.append(
            {
                "dataset": dataset,
                "proxy": proxy,
                "audit": audit,
                "prediction_export": prediction_export,
                "score_long": score_long,
                "mask_audit_df": mask_audit_df,
                "confusions": confusions,
                "reports": reports,
            }
        )
        dataset_summaries[dataset] = {
            "n_cells": int(len(obs)),
            "n_proxy_rows": int(len(proxy)),
        }

    pooled_metrics = pd.concat(all_metrics, ignore_index=True)
    grouped_metrics = pd.concat(all_group_metrics, ignore_index=True)

    out_root.mkdir(parents=True, exist_ok=True)
    for item in staged_exports:
        dataset = str(item["dataset"])
        item["proxy"].to_csv(
            out_root / f"{dataset}_signature_proxy_weights.csv",
            index=False,
            float_format="%.17g",
        )
        item["audit"].to_csv(
            out_root / f"{dataset}_signature_proxy_coverage_audit.csv",
            index=False,
            float_format="%.17g",
        )
        item["prediction_export"].to_csv(
            out_root / f"{dataset}_cell_predictions.csv.gz",
            index=False,
            compression="gzip",
            float_format="%.17g",
        )
        item["score_long"].to_csv(
            out_root / f"{dataset}_class_scores.csv.gz",
            index=False,
            compression="gzip",
            float_format="%.17g",
        )
        item["mask_audit_df"].to_csv(
            out_root / f"{dataset}_evaluation_mask_audit.csv.gz",
            index=False,
            compression="gzip",
        )
        for key, table in item["confusions"].items():
            table.to_csv(out_root / f"{key}_confusion_matrix.csv")
        for key, table in item["reports"].items():
            table.to_csv(
                out_root / f"{key}_classification_report.csv",
                float_format="%.17g",
            )
    pooled_metrics.to_csv(
        out_root / pooled_filename,
        index=False,
        float_format="%.17g",
    )
    grouped_metrics.to_csv(
        out_root / grouped_filename,
        index=False,
        float_format="%.17g",
    )

    return {
        "status": "complete",
        "stage": "score",
        "datasets": dataset_summaries,
        "pooled_metrics_file": pooled_filename,
        "sample_patient_metrics_file": grouped_filename,
        "pooled_metric_rows": int(len(pooled_metrics)),
        "sample_patient_metric_rows": int(len(grouped_metrics)),
    }


# ── 3-Arm Marker / Sign / Importance Sensitivity ─────────────────────────────


def _load_component_directions(*, output_dir: Path | None = None) -> pd.DataFrame:
    _, default_out = get_io_dirs()
    out_root = default_out if output_dir is None else Path(output_dir)
    path = out_root / "combined_fixed_class_direction_signature_features.csv"
    if not path.is_file():
        raise FileNotFoundError(path.name)
    table = pd.read_csv(path, float_precision="round_trip")
    required = {
        "task",
        "class",
        "feature",
        "ale_direction_sign",
        "class_importance_magnitude",
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Component-direction table lacks columns: {missing}")
    keys = ["task", "class", "feature"]
    if bool(table.duplicated(keys).any()):
        raise RuntimeError("Component-direction keys are not unique")
    table["ale_direction_sign"] = pd.to_numeric(
        table["ale_direction_sign"], errors="raise"
    ).astype(int)
    if not table["ale_direction_sign"].isin([-1, 1]).all():
        raise RuntimeError("Component directions must be exactly -1 or +1")
    return table


def _prepare_proxy_weights(
    dataset: str,
    component_directions: pd.DataFrame,
    *,
    contract: str,
    weights: pd.DataFrame | None = None,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if contract not in CONTRACTS:
        raise KeyError(contract)
    if weights is None:
        _, default_out = get_io_dirs()
        out_root = default_out if output_dir is None else Path(output_dir)
        weights_path = out_root / f"{dataset}_signature_proxy_weights.csv"
        if not weights_path.is_file():
            raise FileNotFoundError(weights_path.name)
        weights = pd.read_csv(weights_path, float_precision="round_trip")
    else:
        weights = weights.copy()

    component_lookup = {
        (str(row["task"]), str(row["class"]), str(row["feature"])): (
            int(row["ale_direction_sign"]),
            float(row["class_importance_magnitude"]),
        )
        for _, row in component_directions.iterrows()
    }
    component_signs: list[str] = []
    component_importances: list[str] = []
    alias_conflicts: list[bool] = []
    unweighted_signs: list[int] = []
    for _, row in weights.iterrows():
        markers = str(row["markers"]).split("|")
        components = [
            component_lookup[(str(row["task"]), str(row["class"]), marker)]
            for marker in markers
        ]
        signs = [value[0] for value in components]
        component_signs.append("|".join(map(str, signs)))
        component_importances.append(
            "|".join(f"{value[1]:.17g}" for value in components)
        )
        alias_conflicts.append(len(set(signs)) > 1)
        unweighted_signs.append(int(np.sign(sum(signs))))
    weights["component_ale_direction_signs"] = component_signs
    weights["component_class_importance_magnitudes"] = component_importances
    weights["alias_component_direction_conflict"] = alias_conflicts
    weights["component_unweighted_sign"] = unweighted_signs
    audit = weights.loc[weights["alias_component_direction_conflict"]].copy()
    if contract == "strict_conflict_free":
        weights = weights.loc[~weights["alias_component_direction_conflict"]].copy()
        weights["ablation_sign_raw"] = weights["component_unweighted_sign"].astype(float)
    else:
        weights["ablation_sign_raw"] = pd.to_numeric(
            weights["direction_aware_proxy_weight_sign"], errors="raise"
        ).astype(float)
    if bool(weights["ablation_sign_raw"].eq(0).any()):
        raise RuntimeError(f"Zero sign remains under {contract} ({dataset})")
    keys = ["task", "class"]
    weights["ablation_marker_weight"] = 1.0 / weights.groupby(keys)[
        "proxy_group"
    ].transform("size")
    sign_l1 = weights.groupby(keys)["ablation_sign_raw"].transform(
        lambda values: float(np.abs(values.to_numpy(dtype=float)).sum())
    )
    full_raw = pd.to_numeric(
        weights["direction_aware_proxy_weight_raw"], errors="raise"
    ).astype(float)
    full_l1 = full_raw.abs().groupby([weights["task"], weights["class"]]).transform("sum")
    if bool(sign_l1.le(0).any() or full_l1.le(0).any()):
        raise RuntimeError(f"Invalid L1 normalization under {contract} ({dataset})")
    weights["ablation_sign_weight"] = weights["ablation_sign_raw"] / sign_l1
    weights["ablation_sign_importance_weight"] = full_raw / full_l1
    weights["ablation_contract"] = contract
    weights["sign_only_definition"] = (
        "equal absolute magnitude after alias collapse; class-wise signed L1 normalization"
        if contract == "canonical_compatible"
        else "mixed-direction aliases removed before equal-magnitude signed L1 normalization"
    )
    grouped = weights.groupby(keys, sort=False)
    checks = pd.DataFrame(
        {
            "marker_sum": grouped["ablation_marker_weight"].sum(),
            "sign_l1": grouped["ablation_sign_weight"].apply(
                lambda values: float(np.abs(values.to_numpy(dtype=float)).sum())
            ),
            "full_l1": grouped["ablation_sign_importance_weight"].apply(
                lambda values: float(np.abs(values.to_numpy(dtype=float)).sum())
            ),
        }
    )
    if not np.allclose(checks.to_numpy(dtype=float), 1.0, atol=1e-10, rtol=0.0):
        raise RuntimeError(f"Weight normalization failed under {contract} ({dataset})")
    audit["dataset"] = dataset
    return weights.reset_index(drop=True), audit.reset_index(drop=True)


def _load_obs_without_umap(
    dataset: str,
    *,
    h5ad_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    resolved = dataset_paths(output_dir)
    path = Path(resolved[dataset]["h5ad"]) if h5ad_path is None else Path(h5ad_path)
    if not path.is_file():
        raise FileNotFoundError(path.name)
    before = path.stat()
    backed = ad.read_h5ad(path, backed="r")
    try:
        obs = backed.obs.copy()
    finally:
        backed.file.close()
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise RuntimeError(f"Read-only proxy H5AD changed while reading: {path.name}")
    obs.index = obs.index.astype(str)
    return obs, {
        "filename": path.name,
        "size_bytes": int(after.st_size),
        "mtime_ns_before": int(before.st_mtime_ns),
        "mtime_ns_after": int(after.st_mtime_ns),
        "input_unchanged": True,
        "umap_read": False,
    }


def _score_three_arms(obs: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    zscores = _proxy_zscores(obs, weights)
    predictions = pd.DataFrame(index=obs.index)
    for task, class_order in TASK_CLASS_ORDER.items():
        task_weights = weights.loc[weights["task"].eq(task)]
        if set(task_weights["class"].astype(str)) != set(class_order):
            raise RuntimeError(f"Class support mismatch for {task}")
        for method, spec in SENSITIVITY_METHODS.items():
            class_scores: list[np.ndarray] = []
            for class_name in class_order:
                score = np.zeros(len(obs), dtype=float)
                class_rows = task_weights.loc[task_weights["class"].eq(class_name)]
                for row in class_rows.itertuples(index=False):
                    score += zscores[str(row.proxy_group)] * float(
                        getattr(row, str(spec["weight_col"]))
                    )
                class_scores.append(score)
            matrix = np.column_stack(class_scores)
            prediction = np.asarray(class_order, dtype=object)[np.argmax(matrix, axis=1)]
            sorted_scores = np.sort(matrix, axis=1)
            margin = sorted_scores[:, -1] - sorted_scores[:, -2]
            prediction[np.isclose(margin, 0.0, atol=1e-12, rtol=0.0)] = "Unassigned"
            predictions[f"pred_{task}_{method}"] = prediction
            predictions[f"score_margin_{task}_{method}"] = margin
    predictions.index.name = "cell_id"
    return predictions.reset_index()


def _evaluate_three_arms(
    dataset: str,
    obs: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    contract: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    predictions = predictions.set_index("cell_id")
    pooled_rows: list[dict[str, object]] = []
    group_rows: list[dict[str, object]] = []
    confusion_tables: dict[str, pd.DataFrame] = {}
    report_tables: dict[str, pd.DataFrame] = {}
    group_col = str(DATASET_SPECS[dataset]["group_col"])
    if group_col not in obs.columns:
        raise KeyError(f"Grouping column missing for {dataset}: {group_col}")
    for task in _make_tasks(dataset, obs):
        mask = task.truth.isin(task.reference_labels)
        truth = task.truth.loc[mask].astype(str)
        mask_hash = _evaluation_mask_sha256(obs.index[mask])
        semantic_hash = _evaluation_semantic_sha256(
            dataset, task.task_id, obs.index, task.truth, mask
        )
        for method in SENSITIVITY_METHODS:
            pred = _display_predictions(
                predictions.loc[mask, f"pred_{task.task_id}_{method}"]
            )
            metrics = _evaluate_vectors(
                truth, pred, task.reference_labels, task.model_labels
            )
            pooled_rows.append(
                {
                    "dataset": dataset,
                    "task": task.task_id,
                    "method": method,
                    "method_display": SENSITIVITY_METHODS[method]["display"],
                    "ablation_contract": contract,
                    "scope": "pooled_cells",
                    "truth_col": task.truth_col,
                    "routing": EXPECTED_ROUTING,
                    "evaluation_mask_sha256": mask_hash,
                    "evaluation_semantic_sha256": semantic_hash,
                    "n_total_dataset_cells": int(len(obs)),
                    "n_reference_excluded": int((~mask).sum()),
                    "task_description": task.description,
                    **metrics,
                }
            )
            confusion = pd.crosstab(truth, pred).reindex(
                index=list(task.reference_labels),
                columns=list(task.model_labels),
                fill_value=0,
            )
            confusion.index.name = "reference"
            confusion.columns.name = "predicted"
            key = f"{dataset}_{task.task_id}_{method}"
            confusion_tables[key] = confusion
            report_tables[key] = pd.DataFrame(
                classification_report(
                    truth,
                    pred,
                    labels=[
                        label for label in task.reference_labels if label in set(truth)
                    ],
                    output_dict=True,
                    zero_division=0,
                )
            ).T
            groups = obs.loc[mask, group_col].astype("string").fillna("Missing")
            grouped = pd.DataFrame(
                {"truth": truth, "prediction": pred, "group": groups}, index=truth.index
            )
            for group_name, frame in grouped.groupby("group", sort=True):
                group_metrics = _evaluate_vectors(
                    frame["truth"],
                    frame["prediction"],
                    task.reference_labels,
                    task.model_labels,
                )
                group_rows.append(
                    {
                        "dataset": dataset,
                        "task": task.task_id,
                        "method": method,
                        "ablation_contract": contract,
                        "group_column": group_col,
                        "group": str(group_name),
                        "truth_col": task.truth_col,
                        "evaluation_mask_sha256": mask_hash,
                        "evaluation_semantic_sha256": semantic_hash,
                        **group_metrics,
                    }
                )
    return (
        pd.DataFrame(pooled_rows),
        pd.DataFrame(group_rows),
        confusion_tables,
        report_tables,
    )


def _pairwise_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    comparisons = [
        ("marker_to_sign", "marker_only", "collapsed_sign_only"),
        ("sign_to_importance", "collapsed_sign_only", "sign_plus_importance"),
    ]
    value_columns = [
        "balanced_accuracy",
        "macro_f1_reference_present_classes",
        "fraction_pred_outside_reference_label_space",
    ]
    for (contract, dataset, task), frame in metrics.groupby(
        ["ablation_contract", "dataset", "task"], sort=False
    ):
        indexed = frame.set_index("method")
        for comparison, baseline, enhanced in comparisons:
            for metric in value_columns:
                rows.append(
                    {
                        "ablation_contract": contract,
                        "dataset": dataset,
                        "task": task,
                        "comparison": comparison,
                        "baseline_method": baseline,
                        "enhanced_method": enhanced,
                        "metric": metric,
                        "baseline_value": float(indexed.loc[baseline, metric]),
                        "enhanced_value": float(indexed.loc[enhanced, metric]),
                        "delta": float(
                            indexed.loc[enhanced, metric] - indexed.loc[baseline, metric]
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _verify_step11_cross_check(
    pooled_metrics: pd.DataFrame,
    step11_pooled_path: Path,
) -> dict[str, object]:
    """Assert exact rtol=0, atol=0 agreement between 3-arm canonical_compatible and 2-arm metrics."""
    step11 = pd.read_csv(step11_pooled_path, float_precision="round_trip")
    method_pairs = (
        ("marker_only", "equal_weight"),
        ("sign_plus_importance", "direction_aware"),
    )
    float_cols = (
        "balanced_accuracy",
        "macro_f1_reference_present_classes",
        "macro_f1_model_label_space",
        "fraction_pred_outside_reference_label_space",
    )
    exact_int_cols = ("n_cells", "n_pred_outside_reference_label_space")
    exact_str_cols = ("evaluation_mask_sha256", "evaluation_semantic_sha256")

    compat = pooled_metrics.loc[
        pooled_metrics["ablation_contract"].eq("canonical_compatible")
    ]
    max_abs_diff = 0.0
    checked_pairs = 0
    for dataset in SENSITIVITY_DATASETS:
        for task in ("broad", "tcell_subtype"):
            for arm_11b, method_11 in method_pairs:
                sub_11b = compat.loc[
                    compat["dataset"].eq(dataset)
                    & compat["task"].eq(task)
                    & compat["method"].eq(arm_11b)
                ]
                sub_11 = step11.loc[
                    step11["dataset"].eq(dataset)
                    & step11["task"].eq(task)
                    & step11["method"].eq(method_11)
                ]
                if len(sub_11b) != 1 or len(sub_11) != 1:
                    raise RuntimeError(
                        f"2-arm vs 3-arm cross-check row count mismatch for "
                        f"{dataset} {task} {arm_11b} vs {method_11}"
                    )
                row_11b = sub_11b.iloc[0]
                row_11 = sub_11.iloc[0]
                for col in exact_int_cols:
                    if int(row_11b[col]) != int(row_11[col]):
                        raise RuntimeError(
                            f"2-arm vs 3-arm {col} mismatch for {dataset} {task} {arm_11b}: "
                            f"{int(row_11b[col])} != {int(row_11[col])}"
                        )
                for col in exact_str_cols:
                    if str(row_11b[col]) != str(row_11[col]):
                        raise RuntimeError(
                            f"2-arm vs 3-arm {col} mismatch for {dataset} {task} {arm_11b}"
                        )
                for col in float_cols:
                    val_11b = float(row_11b[col])
                    val_11 = float(row_11[col])
                    diff = abs(val_11b - val_11)
                    if not np.isclose(val_11b, val_11, rtol=0.0, atol=0.0):
                        raise RuntimeError(
                            f"2-arm vs 3-arm {col} mismatch for {dataset} {task} {arm_11b}: "
                            f"{val_11b!r} != {val_11!r} (diff={diff:.3e})"
                        )
                    max_abs_diff = max(max_abs_diff, diff)
                checked_pairs += 1
    return {
        "checked_pairs": checked_pairs,
        "max_abs_diff": float(max_abs_diff),
        "exact_match": True,
    }


def run_sensitivity(
    *,
    output_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Run the 3-arm marker, sign, and importance sensitivity across both scRNA cohorts."""
    _, default_out = get_io_dirs()
    out_root = default_out if output_dir is None else Path(output_dir)
    target_outputs = [
        out_root / "three_arm_pooled_cell_metrics.csv",
        out_root / "three_arm_sample_patient_metrics.csv",
        out_root / "alias_direction_conflict_audit.csv",
        out_root / "three_arm_pairwise_metric_deltas.csv",
    ]
    for dataset in SENSITIVITY_DATASETS:
        for contract in CONTRACTS:
            prefix = f"{dataset}_{contract}"
            target_outputs.extend(
                [
                    out_root / f"{prefix}_proxy_weights.csv",
                    out_root / f"{prefix}_cell_predictions.csv.gz",
                ]
            )
            for task_id in ("broad", "tcell_subtype"):
                for method_id in SENSITIVITY_METHODS:
                    key = f"{dataset}_{task_id}_{method_id}"
                    target_outputs.extend(
                        [
                            out_root / f"{contract}_{key}_confusion_matrix.csv",
                            out_root
                            / f"{contract}_{key}_confusion_matrix_row_normalized.csv",
                            out_root / f"{contract}_{key}_classification_report.csv",
                        ]
                    )
    _check_no_overwrite(target_outputs, overwrite=overwrite)
    out_root.mkdir(parents=True, exist_ok=True)
    pooled_prerequisite = out_root / "pooled_cell_metrics.csv"
    if not pooled_prerequisite.is_file():
        raise FileNotFoundError(pooled_prerequisite.name)

    signature_path = out_root / "combined_fixed_class_direction_signature_features.csv"
    handoff_reports = validate_prepared_input_manifests(
        SENSITIVITY_DATASETS,
        output_dir=out_root,
        signature_table=signature_path,
        verify_hashes=True,
    )

    component_directions = _load_component_directions(output_dir=out_root)
    pooled_parts: list[pd.DataFrame] = []
    grouped_parts: list[pd.DataFrame] = []
    alias_audits: list[pd.DataFrame] = []
    input_audits: dict[str, object] = {}
    staged_exports: list[
        tuple[
            str,
            str,
            pd.DataFrame,
            pd.DataFrame,
            dict[str, pd.DataFrame],
            dict[str, pd.DataFrame],
        ]
    ] = []

    for dataset in SENSITIVITY_DATASETS:
        handoff = handoff_reports[dataset]
        obs, input_audit = _load_obs_without_umap(
            dataset,
            h5ad_path=Path(handoff["feature_h5ad"]),
            output_dir=out_root,
        )
        if int(len(obs)) != int(handoff["n_obs"]):
            raise RuntimeError(f"{dataset} handoff observation count changed")
        if _sequence_sha256(obs.index.astype(str)) != handoff["ordered_cell_id_sha256"]:
            raise RuntimeError(f"{dataset} handoff cell order changed")
        if _truth_semantic_sha256(obs) != handoff["truth_semantic_sha256"]:
            raise RuntimeError(f"{dataset} handoff truth semantics changed")
        input_audits[dataset] = input_audit
        for contract in CONTRACTS:
            weights, alias_audit = _prepare_proxy_weights(
                dataset,
                component_directions,
                contract=contract,
                output_dir=out_root,
            )
            if contract == "canonical_compatible":
                alias_audits.append(alias_audit)
            predictions = _score_three_arms(obs, weights)
            pooled, grouped, confusions, reports = _evaluate_three_arms(
                dataset, obs, predictions, contract=contract
            )
            pooled_parts.append(pooled)
            grouped_parts.append(grouped)
            staged_exports.append(
                (dataset, contract, weights, predictions, confusions, reports)
            )

    pooled_metrics = pd.concat(pooled_parts, ignore_index=True)
    grouped_metrics = pd.concat(grouped_parts, ignore_index=True)
    alias_conflicts = pd.concat(alias_audits, ignore_index=True)
    deltas = _pairwise_deltas(pooled_metrics)

    expected_rows = (
        len(CONTRACTS) * len(SENSITIVITY_DATASETS) * 2 * len(SENSITIVITY_METHODS)
    )
    if len(pooled_metrics) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} pooled metric rows, found {len(pooled_metrics)}"
        )
    cross_check = _verify_step11_cross_check(pooled_metrics, pooled_prerequisite)

    for dataset, contract, weights, predictions, confusions, reports in staged_exports:
        prefix = f"{dataset}_{contract}"
        weights.to_csv(
            out_root / f"{prefix}_proxy_weights.csv",
            index=False,
            float_format="%.17g",
        )
        predictions.to_csv(
            out_root / f"{prefix}_cell_predictions.csv.gz",
            index=False,
            compression="gzip",
            float_format="%.17g",
        )
        for key, frame in confusions.items():
            frame.to_csv(out_root / f"{contract}_{key}_confusion_matrix.csv")
            row_sums = frame.sum(axis=1).replace(0, np.nan)
            frame.div(row_sums, axis=0).fillna(0.0).to_csv(
                out_root / f"{contract}_{key}_confusion_matrix_row_normalized.csv",
                float_format="%.17g",
            )
        for key, frame in reports.items():
            frame.to_csv(
                out_root / f"{contract}_{key}_classification_report.csv",
                float_format="%.17g",
            )
    pooled_metrics.to_csv(
        out_root / "three_arm_pooled_cell_metrics.csv",
        index=False,
        float_format="%.17g",
    )
    grouped_metrics.to_csv(
        out_root / "three_arm_sample_patient_metrics.csv",
        index=False,
        float_format="%.17g",
    )
    alias_conflicts.to_csv(
        out_root / "alias_direction_conflict_audit.csv",
        index=False,
        float_format="%.17g",
    )
    deltas.to_csv(
        out_root / "three_arm_pairwise_metric_deltas.csv",
        index=False,
        float_format="%.17g",
    )

    return {
        "status": "complete",
        "analysis_family": "fixed_signature_three_arm_sensitivity",
        "contracts": list(CONTRACTS),
        "pooled_metrics_rows": int(len(pooled_metrics)),
        "group_metrics_rows": int(len(grouped_metrics)),
        "alias_conflict_rows": int(len(alias_conflicts)),
        "pairwise_delta_rows": int(len(deltas)),
        "step11_cross_check": cross_check,
        "input_audits": input_audits,
    }


# ── CLI Entrypoint ───────────────────────────────────────────────────────────


def _signature_inputs_ready(input_dir: Path, output_dir: Path) -> bool:
    for prefix in ("step02", "step04b"):
        pfi_found = (output_dir / f"{prefix}__pfi_run.json").is_file() or (
            input_dir / f"{prefix}__pfi_run.json"
        ).is_file()
        ale_found = (output_dir / f"{prefix}__ale_run.json").is_file()
        if not (pfi_found and ale_found):
            return False
    return True


def _missing_preprocessed_files(output_dir: Path, datasets: tuple[str, ...]) -> list[str]:
    resolved = dataset_paths(output_dir)
    missing: list[str] = []
    for dataset in datasets:
        for key in ("manifest", "h5ad", "coverage"):
            path = Path(resolved[dataset][key])
            if not path.is_file():
                missing.append(path.name)
    return missing


def _score_inputs_ready(output_dir: Path, datasets: tuple[str, ...]) -> bool:
    if not (output_dir / "combined_fixed_class_direction_signature_features.csv").is_file():
        return False
    return not _missing_preprocessed_files(output_dir, datasets)


def build_parser() -> argparse.ArgumentParser:
    """Construct the fixed-signature scRNA validation CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("prepare-signature", "score", "sensitivity", "all"),
        default=None,
        help=(
            "Execution stage to run (or use --prepare-signature / --score / --sensitivity). "
            "Note: '--mode all' requires preprocessed scRNA inputs from "
            "'scrna/scrna_preprocess.py' to already exist in OUTPUT_DIR, and reuses "
            "validated existing signature CSVs unless '--overwrite' is specified."
        ),
    )
    parser.add_argument(
        "--prepare-signature",
        action="store_true",
        help="Build directional fixed-signature support CSVs from Step02 and Step04B PFI + ALE outputs.",
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="Score prepared Roider and GSE182434 proxy H5ADs against the fixed signature.",
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Run the 3-arm marker, sign, and importance ablation sensitivity analysis.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(EXPECTED_DATASETS),
        default=list(EXPECTED_DATASETS),
        help="Datasets to score when --score is active (sensitivity requires both cohorts).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=DEFAULT_SEED,
        help="Expected upstream random seed recorded in PFI manifests.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output files in OUTPUT_DIR.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and execute the requested fixed-signature validation stage(s)."""
    args = build_parser().parse_args(argv)
    in_root, out_root = get_io_dirs()
    datasets = tuple(dict.fromkeys(args.datasets))
    all_datasets_selected = set(datasets) == set(EXPECTED_DATASETS)

    explicit_sens = bool(args.sensitivity) or args.mode == "sensitivity"
    if explicit_sens and not all_datasets_selected:
        raise ValueError(
            f"3-arm sensitivity requires both datasets {EXPECTED_DATASETS}; got {datasets}."
        )

    run_prepare = bool(args.prepare_signature) or args.mode in ("prepare-signature", "all")
    run_score = bool(args.score) or args.mode in ("score", "all")
    run_sens = explicit_sens or (args.mode == "all" and all_datasets_selected)
    reuse_existing_signature = (
        args.mode == "all" and not args.prepare_signature and not args.overwrite
    )

    if args.mode == "all":
        missing_pre = _missing_preprocessed_files(out_root, datasets)
        if missing_pre:
            raise FileNotFoundError(
                "Preprocessed scRNA inputs required for '--mode all' are missing in "
                f"OUTPUT_DIR: {missing_pre}. Run '--mode prepare-signature', then "
                "'python scrna/scrna_preprocess.py --dataset all', before running "
                "'--mode score' / '--mode sensitivity' (or '--mode all')."
            )

    if not run_prepare and not run_score and not run_sens:
        combined_exists = (
            out_root / "combined_fixed_class_direction_signature_features.csv"
        ).is_file()
        run_prepare = _signature_inputs_ready(in_root, out_root) and (
            args.overwrite or not combined_exists
        )
        pre_ready = not _missing_preprocessed_files(out_root, datasets)
        run_score = _score_inputs_ready(out_root, datasets) or (run_prepare and pre_ready)
        run_sens = all_datasets_selected and (
            run_score
            or (
                (out_root / "pooled_cell_metrics.csv").is_file()
                and _score_inputs_ready(out_root, EXPECTED_DATASETS)
            )
        )
        if not run_prepare and not run_score and not run_sens:
            raise FileNotFoundError(
                "Neither signature inputs (step02 and step04b PFI + ALE files) nor "
                "prepared scRNA proxy inputs (Step09 and Step10 manifests, H5ADs, and "
                "coverage CSVs) were found. Run '--mode prepare-signature', then "
                "'python scrna/scrna_preprocess.py --dataset all', then '--mode score'."
            )

    reports: dict[str, object] = {}
    if run_prepare:
        reports["prepare_signature"] = prepare_signature(
            input_dir=in_root,
            output_dir=out_root,
            random_seed=args.random_seed,
            overwrite=args.overwrite,
            reuse_existing=reuse_existing_signature,
        )
    if run_score:
        reports["score"] = score_datasets(
            output_dir=out_root,
            datasets=datasets,
            overwrite=args.overwrite,
        )
    if run_sens:
        reports["sensitivity"] = run_sensitivity(
            output_dir=out_root,
            overwrite=args.overwrite,
        )
    print(json.dumps(reports, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
