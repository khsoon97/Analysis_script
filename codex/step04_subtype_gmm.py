#!/usr/bin/env python3
"""CODEX Step 04: Lineage-routed subtype ensemble training, CD4_CTL GRZB GMM, PFI, and ALE analysis.

Inputs:
  - Default mode: OUTPUT_DIR/mv1_step02.h5ad (and optional OUTPUT_DIR/mv1_probs_broad.pkl)
  - --pfi mode:   OUTPUT_DIR/mv1_step04B_pan_cell.h5ad,
                  OUTPUT_DIR/{T_cells,B_cells,Myeloid_cells,Stromal_cells}__model_manifest.json,
                  OUTPUT_DIR/{T_cells,B_cells,Myeloid_cells,Stromal_cells}__iter_{001..100}__*
  - --ale mode:   OUTPUT_DIR/mv1_step04B_pan_cell.h5ad,
                  OUTPUT_DIR/{T_cells,B_cells,Myeloid_cells,Stromal_cells}__model_manifest.json,
                  OUTPUT_DIR/{T_cells,B_cells,Myeloid_cells,Stromal_cells}__iter_{001..100}__*,
                  and step04b__pfi_* artifacts (resolved from OUTPUT_DIR first, falling back to INPUT_DIR)

Outputs:
  - Default mode: OUTPUT_DIR/mv1_step04B_pan_cell.h5ad, mv1_probs_subtype_04B.pkl,
                  mv1_feature_importance_04B.pkl, mv1_step04B_training_log.csv,
                  mv1_step04B_per_subtype_metric_log.csv,
                  mv1_step04B_cd4ctl_gmm_{model_selection,threshold_summary,
                    threshold_by_subtype,marker_profile,tcell_marker_heatmap,
                    grzb_candidate_vs_subtype}.csv,
                  step04b_dlbcl_subtype_benchmark.csv,
                  {T_cells,B_cells,Myeloid_cells,Stromal_cells}__model_manifest.json,
                  {T_cells,B_cells,Myeloid_cells,Stromal_cells}__iter_{001..100}__*
  - --pfi mode:   OUTPUT_DIR/step04b__pfi_run.json,
                  step04b__selected_read_only_input_audit.csv,
                  step04b__class_feature_joint_importance_summary.csv,
                  step04b__paired_iteration_top20_attribution_frequency.csv,
                  step04b__paired_iteration_vs_ensemble_reconciliation.csv
  - --ale mode:   OUTPUT_DIR/step04b__ale_run.json, step04b__ale_bin_support.csv,
                  step04b__paired_iteration_{patient_bin_response,class_feature_response,ale_curve}.csv.gz,
                  step04b__class_feature_marker_response_summary.csv,
                  step04b__source_importance_frequency_join_audit.csv,
                  step04b__baseline_saved_annotation_agreement_audit.csv

Usage:
  OUTPUT_DIR=./outputs python codex/step04_subtype_gmm.py [--overwrite]
  OUTPUT_DIR=./outputs python codex/step04_subtype_gmm.py --pfi [--pfi-repeats 10] [--overwrite]
  OUTPUT_DIR=./outputs python codex/step04_subtype_gmm.py --ale [--ale-profile fast] [--overwrite]
"""

from __future__ import annotations

import argparse
import gc
import sys
from collections import Counter, defaultdict
from itertools import combinations as _combs
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import mannwhitneyu, ranksums
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm.auto import tqdm

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from codex_common import (
    CV_TEST_SIZE,
    MODEL_KEYS,
    N_ITER,
    RANDOM_SEED,
    compute_paired_ensemble_mean,
    cp,
    cuRF,
    get_io_dirs,
    map_subtype,
    record_feature_importance,
    refine_broad_for_subtyping,
    rsc,
    spawn_mlp_predict_batched,
    summarize_feature_importance,
    xgb,
)
from codex_common import (
    finalize_transfer_stage,
    mlp_iteration_path,
    prepare_transfer_stage,
    register_mlp_iteration,
    save_iteration_scaler,
    save_joblib_model_iteration,
    save_xgb_iteration,
    set_transfer_selection,
    stage_key_for,
)

STEP04B_TPR_GMM_MODE = "cd4_gt_cd8"
STEP04B_TPR_GMM_CD4_MINUS_CD8_MIN = 0.0
STEP04B_TPR_GMM_ELIGIBLE_COL = "STEP04B_TPR_GMM_Eligible"
CD4CTL_CANDIDATE_SUBTYPES = ["Th", "Tfh", "Treg", "Tpr"]
CD4CTL_GMM_COMPONENTS_TO_COMPARE = [2, 3, 4]
CD4CTL_GMM_N_COMPONENTS = 3
CD4CTL_GMM_POSTERIOR_THRESHOLDS = [0.5, 0.7, 0.8, 0.9]
CD4CTL_GMM_POSTERIOR_THRESHOLD = 0.7
INCLUDE_CD4CTL_PSEUDOLABEL_IN_MAIN_MODEL = True
EXCLUDE_CD4CTL_FROM_MAIN_TCELL_MODEL = not INCLUDE_CD4CTL_PSEUDOLABEL_IN_MAIN_MODEL
STEP04_MAIN_EXCLUDED_SUBTYPES = {
    "T cells": ["CD4_CTL"] if EXCLUDE_CD4CTL_FROM_MAIN_TCELL_MODEL else []
}

MANUAL_SUBTYPE_COMBO = "XGB+MLP"
MANUAL_SUBTYPE_ITER = N_ITER
OOB_EVAL_EVERY_STEP04 = 1
OOB_EVAL_EXTRA_ITERS_STEP04 = set()
STEP04_MARKER_PURITY_PADJ_ALPHA = 0.05
LINEAGES = ["T cells", "B cells", "NK cells", "Myeloid cells", "Stromal cells"]

STEP04B_ALE_STAGE_CONTRACTS = (
    ("T_cells", "T cells", ("Th", "Tfh", "Treg", "CD8T", "CD4_CTL", "Tpr")),
    ("B_cells", "B cells", ("B cell", "Plasma cell")),
    ("Myeloid_cells", "Myeloid cells", ("Myeloid", "Macrophage", "DC")),
    ("Stromal_cells", "Stromal cells", ("Stromal", "FDC")),
)


def _to_numpy_array(arr):
    if hasattr(arr, "get"):
        arr = arr.get()
    elif hasattr(arr, "to_numpy"):
        arr = arr.to_numpy()
    return np.asarray(arr)


def _align_probability_columns(probs, model_classes, n_classes):
    """Align probability columns to the full [0, n_classes-1] LabelEncoder space."""
    arr = _to_numpy_array(probs)
    if arr.ndim == 1:
        if n_classes == 2:
            arr = np.column_stack([1.0 - arr, arr])
        else:
            arr = arr.reshape(-1, 1)
    arr = arr.astype(np.float32, copy=False)
    if model_classes is None:
        if arr.shape[1] == n_classes:
            return arr
        out = np.zeros((arr.shape[0], n_classes), dtype=np.float32)
        n_copy = min(arr.shape[1], n_classes)
        out[:, :n_copy] = arr[:, :n_copy]
        return out
    classes = _to_numpy_array(model_classes).astype(int).reshape(-1)
    if arr.shape[1] == n_classes and len(classes) == n_classes and np.array_equal(
        classes, np.arange(n_classes)
    ):
        return arr
    out = np.zeros((arr.shape[0], n_classes), dtype=np.float32)
    for col_idx, cls_id in enumerate(classes):
        if 0 <= cls_id < n_classes and col_idx < arr.shape[1]:
            out[:, cls_id] = arr[:, col_idx]
    return out


def _step04_excluded_subtypes(lineage):
    return list(STEP04_MAIN_EXCLUDED_SUBTYPES.get(lineage, []))


def _extract_marker_vector(adata_obj, row_idx, marker_name):
    marker_idx = adata_obj.var_names.get_loc(marker_name)
    vals = adata_obj.X[np.asarray(row_idx), marker_idx]
    if hasattr(vals, "toarray"):
        vals = vals.toarray()
    return np.asarray(vals).reshape(-1).astype(float)


def _extract_marker_matrix(adata_obj, row_idx, marker_names):
    marker_idx = [adata_obj.var_names.get_loc(m) for m in marker_names]
    vals = adata_obj.X[np.asarray(row_idx), :]
    if hasattr(vals, "toarray"):
        vals = vals.toarray()
    return np.asarray(vals, dtype=float)[:, marker_idx]


def _mark_step04b_tpr_gmm_eligibility(adata_obj):
    valid_modes = {"keep", "exclude", "cd4_gt_cd8"}
    if STEP04B_TPR_GMM_MODE not in valid_modes:
        raise ValueError(f"Invalid STEP04B_TPR_GMM_MODE: {STEP04B_TPR_GMM_MODE}")

    subtype_vals = adata_obj.obs["GT_Subtype"].astype(str).values
    tpr_idx = np.where(subtype_vals == "Tpr")[0]
    eligible_tpr = np.ones(len(tpr_idx), dtype=bool)

    if STEP04B_TPR_GMM_MODE == "exclude":
        eligible_tpr[:] = False
    elif STEP04B_TPR_GMM_MODE == "cd4_gt_cd8":
        missing_markers = [m for m in ["CD4", "CD8"] if m not in adata_obj.var_names]
        if missing_markers:
            raise KeyError(f"Missing markers for Tpr GMM eligibility: {missing_markers}")
        if len(tpr_idx) > 0:
            cd4_vals = _extract_marker_vector(adata_obj, tpr_idx, "CD4")
            cd8_vals = _extract_marker_vector(adata_obj, tpr_idx, "CD8")
            eligible_tpr = (cd4_vals - cd8_vals) > float(STEP04B_TPR_GMM_CD4_MINUS_CD8_MIN)

    adata_obj.obs[STEP04B_TPR_GMM_ELIGIBLE_COL] = True
    if len(tpr_idx) > 0:
        adata_obj.obs.iloc[
            tpr_idx, adata_obj.obs.columns.get_loc(STEP04B_TPR_GMM_ELIGIBLE_COL)
        ] = eligible_tpr

    adata_obj.uns["step04B_tpr_gmm_policy"] = {
        "mode": STEP04B_TPR_GMM_MODE,
        "cd4_minus_cd8_min": float(STEP04B_TPR_GMM_CD4_MINUS_CD8_MIN),
        "n_tpr_total": int(len(tpr_idx)),
        "n_tpr_gmm_eligible": int(eligible_tpr.sum()) if len(tpr_idx) > 0 else 0,
        "n_tpr_gmm_excluded": int((~eligible_tpr).sum()) if len(tpr_idx) > 0 else 0,
        "eligible_column": STEP04B_TPR_GMM_ELIGIBLE_COL,
        "scope": "CD4_CTL_GMM_candidate_only",
    }


def _gmm_component_cutoff(gmm, high_comp, posterior_threshold, values):
    """Find first GRZB value where the high-component posterior >= posterior_threshold."""
    values = np.asarray(values, dtype=float).reshape(-1)
    grid = np.linspace(float(np.nanmin(values)), float(np.nanmax(values)), 2000).reshape(-1, 1)
    high_prob_grid = gmm.predict_proba(grid)[:, high_comp]
    passed = np.where(high_prob_grid >= posterior_threshold)[0]
    if len(passed) > 0:
        return float(grid[passed[0], 0])
    high_prob = gmm.predict_proba(values.reshape(-1, 1))[:, high_comp]
    selected = values[high_prob >= posterior_threshold]
    return float(np.nanmin(selected)) if len(selected) > 0 else np.nan


def append_per_subtype_metric_rows(
    rows,
    lineage,
    iter_idx,
    eval_type,
    name,
    y_true,
    y_pred,
    class_names,
    rank=np.nan,
    oob_n=None,
    excluded_subtypes=None,
):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    excluded_subtypes = excluded_subtypes or []
    for cls_idx, cls_name in enumerate(class_names):
        true_bin = y_true == cls_idx
        pred_bin = y_pred == cls_idx
        tn, fp, fn, tp = confusion_matrix(true_bin, pred_bin, labels=[False, True]).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        f1_cls = (
            2 * precision * recall / (precision + recall)
            if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0
            else 0.0
        )
        bacc_cls = np.nanmean([recall, specificity])
        rows.append(
            {
                "lineage": str(lineage),
                "iter": int(iter_idx),
                "eval_type": eval_type,
                "name": name,
                "rank": rank,
                "subtype_class": str(cls_name),
                "bacc_ovr": float(bacc_cls) if np.isfinite(bacc_cls) else np.nan,
                "f1_ovr": float(f1_cls) if np.isfinite(f1_cls) else np.nan,
                "precision": float(precision) if np.isfinite(precision) else np.nan,
                "recall": float(recall) if np.isfinite(recall) else np.nan,
                "specificity": float(specificity) if np.isfinite(specificity) else np.nan,
                "support": int(tp + fn),
                "predicted_n": int(tp + fp),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "oob_n": int(oob_n) if oob_n is not None else int(len(y_true)),
                "excluded_subtypes": ",".join(excluded_subtypes),
                "timestamp": pd.Timestamp.now().isoformat(),
            }
        )


# ── Frozen PFI and ALE Attribution Workflows ─────────────────────────────────
def run_step04b_pfi(
    input_dir: Path,
    output_dir: Path,
    *,
    repeats: int = 10,
    overwrite: bool = False,
) -> Path:
    """Compute frozen XGB+MLP DLBCL subtype paired permutation importance across all 4 routes."""
    from codex_attribution import PfiRunConfig, PfiStageSpec, run_pfi

    _ = input_dir
    stages = tuple(
        PfiStageSpec(
            stage_key=stage_key,
            model_stage_key=stage_key,
            lineage=lineage,
            checkpoint_path=output_dir / "mv1_step04B_pan_cell.h5ad",
            model_dir=output_dir,
            route_column="ML_Lineage_Raw",
            route_value=lineage,
            saved_prediction_column="ML_Subtype_Raw",
            reference_label_column="GT_Subtype",
            expected_classes=classes,
            exact_dlbcl_match=False,
        )
        for stage_key, lineage, classes in STEP04B_ALE_STAGE_CONTRACTS
    )
    config = PfiRunConfig(
        workflow="Step04B frozen XGB+MLP DLBCL subtype paired permutation importance",
        output_prefix="step04b",
        stages=stages,
        output_dir=output_dir,
        permutation_repeats=int(repeats),
        broad_column_names=False,
        require_exact_agreement=False,
    )
    return run_pfi(config, overwrite=overwrite)


def run_step04b_ale(
    input_dir: Path,
    output_dir: Path,
    execution_profile: str = "fast",
    *,
    overwrite: bool = False,
) -> Path:
    """Compute frozen XGB+MLP DLBCL subtype ALE marker responses across all 4 routes."""
    from codex_attribution import (
        FrozenResponseStage,
        ResponseRunConfig,
        resolve_pfi_dir,
        run,
    )

    pfi_dir = resolve_pfi_dir(output_dir, input_dir, "step04b")
    stages = tuple(
        FrozenResponseStage(
            stage_key=stage_key,
            model_stage_key=stage_key,
            lineage=lineage,
            checkpoint_path=output_dir / "mv1_step04B_pan_cell.h5ad",
            model_dir=output_dir,
            pfi_dir=pfi_dir,
            pfi_prefix="step04b",
            output_dir=output_dir,
            route_column="ML_Lineage_Raw",
            route_value=lineage,
            saved_prediction_column="ML_Subtype_Raw",
            expected_classes=classes,
        )
        for stage_key, lineage, classes in STEP04B_ALE_STAGE_CONTRACTS
    )
    config = ResponseRunConfig(
        workflow="Step04B frozen XGB+MLP DLBCL subtype marker response",
        output_prefix="step04b",
        stages=stages,
        execution_profile=execution_profile,
    )
    return run(config, overwrite=overwrite)


def run_step04b(
    input_dir: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Run CD4_CTL GMM, 100-iter lineage-routed subtype training, and DLBCL benchmark."""
    step04b_targets = (
        "mv1_step04B_pan_cell.h5ad",
        "mv1_probs_subtype_04B.pkl",
        "mv1_feature_importance_04B.pkl",
        "mv1_step04B_training_log.csv",
        "mv1_step04B_per_subtype_metric_log.csv",
        "mv1_step04B_cd4ctl_gmm_model_selection.csv",
        "mv1_step04B_cd4ctl_gmm_threshold_summary.csv",
        "mv1_step04B_cd4ctl_gmm_threshold_by_subtype.csv",
        "mv1_step04B_cd4ctl_gmm_marker_profile.csv",
        "mv1_step04B_cd4ctl_gmm_tcell_marker_heatmap.csv",
        "mv1_step04B_cd4ctl_gmm_grzb_candidate_vs_subtype.csv",
        "step04b_dlbcl_subtype_benchmark.csv",
        "mv1_step04B_subtype_marker_screening.csv",
        "mv1_step04B_dlbcl_gmm_diagnostic_summary.csv",
        "mv1_step04B_dlbcl_gt_vs_ml_cm_no_cd4ctl.csv",
        "mv1_step04B_dlbcl_gt_vs_ml_cm_with_cd4ctl_proxy.csv",
        "mv1_step04B_dlbcl_predicted_tcell_grzb_stats.csv",
        "T_cells__model_manifest.json",
        "B_cells__model_manifest.json",
        "Myeloid_cells__model_manifest.json",
        "Stromal_cells__model_manifest.json",
    )
    if not overwrite:
        existing = [name for name in step04b_targets if (output_dir / name).exists()]
        for route_key in ("T_cells", "B_cells", "Myeloid_cells", "Stromal_cells"):
            existing.extend(p.name for p in sorted(output_dir.glob(f"{route_key}__iter_*")))
        if existing:
            raise FileExistsError(
                f"Step04B output already exists: {existing[0]}. Pass --overwrite to replace it."
            )
    ckpt_step02 = output_dir / "mv1_step02.h5ad"
    if not ckpt_step02.is_file():
        raise FileNotFoundError(f"Required Step04B input not found: {ckpt_step02.name}")
    if cp is None or cuRF is None or xgb is None:
        raise RuntimeError("Step04B training requires GPU libraries (cupy, cuml, xgboost, torch).")

    output_dir.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(ckpt_step02)

    # Load broad FI log explicitly from OUTPUT_DIR/mv1_probs_broad.pkl if available
    fi_log_broad = {}
    probs_broad_path = output_dir / "mv1_probs_broad.pkl"
    if probs_broad_path.is_file():
        broad_bkp = joblib.load(probs_broad_path)
        fi_log_broad = broad_bkp.get("fi_log_broad", {})

    # Step 04B-2: Subtype mapping
    if "GT_Subtype" not in adata.obs.columns:
        adata.obs["GT_Subtype"] = adata.obs["Merged_final"].apply(map_subtype)
    if "Modeling_Broad" not in adata.obs.columns:
        adata.obs["Modeling_Broad"] = adata.obs["GT_Subtype"].apply(refine_broad_for_subtyping)
    _mark_step04b_tpr_gmm_eligibility(adata)

    # Step 04B-3: CD4_CTL GRZB 3-component GMM preflight & pseudo-GT labeling
    if "GRZB" not in adata.var_names:
        raise KeyError("GRZB marker required for CD4_CTL GMM is missing from adata.var_names.")
    if "GT_Subtype_Before_STEP04B_CD4CTL_GMM" not in adata.obs.columns:
        adata.obs["GT_Subtype_Before_STEP04B_CD4CTL_GMM"] = adata.obs["GT_Subtype"].astype(str).values

    base_subtype_vals = adata.obs["GT_Subtype_Before_STEP04B_CD4CTL_GMM"].astype(str).values
    disease_is_dlbcl = adata.obs["Disease"].str.contains("DLBCL", na=False).values
    modeling_broad_vals = adata.obs["Modeling_Broad"].astype(str).values

    mask_ref_cd4 = (
        (modeling_broad_vals == "T cells")
        & (~disease_is_dlbcl)
        & np.isin(base_subtype_vals, CD4CTL_CANDIDATE_SUBTYPES)
    )
    if STEP04B_TPR_GMM_MODE != "keep" and STEP04B_TPR_GMM_ELIGIBLE_COL in adata.obs.columns:
        tpr_gmm_eligible = adata.obs[STEP04B_TPR_GMM_ELIGIBLE_COL].astype(bool).values
        mask_ref_cd4 &= (base_subtype_vals != "Tpr") | (
            (base_subtype_vals == "Tpr") & tpr_gmm_eligible
        )
    idx_ref_cd4 = np.where(mask_ref_cd4)[0]
    if len(idx_ref_cd4) < 30:
        raise ValueError(f"Too few CD4_CTL GMM candidate cells: {len(idx_ref_cd4)}")

    grzb_vals = _extract_marker_vector(adata, idx_ref_cd4, "GRZB")
    finite_mask = np.isfinite(grzb_vals)
    idx_ref_cd4 = idx_ref_cd4[finite_mask]
    grzb_vals = grzb_vals[finite_mask]
    subtype_for_gmm = base_subtype_vals[idx_ref_cd4]

    model_rows = []
    fitted_gmms = {}
    for n_comp in CD4CTL_GMM_COMPONENTS_TO_COMPARE:
        gmm_tmp = GaussianMixture(
            n_components=n_comp,
            covariance_type="full",
            n_init=10,
            random_state=RANDOM_SEED,
        )
        gmm_tmp.fit(grzb_vals.reshape(-1, 1))
        means_tmp = gmm_tmp.means_.flatten()
        order_tmp = np.argsort(means_tmp)
        fitted_gmms[n_comp] = gmm_tmp
        model_rows.append(
            {
                "n_components": int(n_comp),
                "aic": float(gmm_tmp.aic(grzb_vals.reshape(-1, 1))),
                "bic": float(gmm_tmp.bic(grzb_vals.reshape(-1, 1))),
                "means_sorted": ",".join(f"{means_tmp[k]:.4f}" for k in order_tmp),
                "weights_sorted": ",".join(f"{gmm_tmp.weights_[k]:.4f}" for k in order_tmp),
            }
        )
    pd.DataFrame(model_rows).to_csv(
        output_dir / "mv1_step04B_cd4ctl_gmm_model_selection.csv", index=False
    )

    gmm = fitted_gmms[CD4CTL_GMM_N_COMPONENTS]
    means = gmm.means_.flatten()
    high_comp = int(np.argmax(means))
    high_prob = gmm.predict_proba(grzb_vals.reshape(-1, 1))[:, high_comp]

    source_subtype_counts = pd.Series(subtype_for_gmm).value_counts()
    threshold_rows = []
    threshold_subtype_rows = []
    for thr in CD4CTL_GMM_POSTERIOR_THRESHOLDS:
        selected = high_prob >= thr
        selected_n = int(selected.sum())
        selected_subtype_counts = pd.Series(subtype_for_gmm[selected]).value_counts()
        row = {
            "posterior_threshold": float(thr),
            "is_selected_threshold": bool(np.isclose(thr, CD4CTL_GMM_POSTERIOR_THRESHOLD)),
            "candidate_n": selected_n,
            "candidate_pct": float(selected.mean() * 100.0),
            "effective_grzb_cutoff": _gmm_component_cutoff(gmm, high_comp, thr, grzb_vals),
            "mean_grzb_selected": float(np.nanmean(grzb_vals[selected])) if selected.any() else np.nan,
            "median_grzb_selected": float(np.nanmedian(grzb_vals[selected])) if selected.any() else np.nan,
            "mean_posterior_selected": float(np.nanmean(high_prob[selected])) if selected.any() else np.nan,
            "median_posterior_selected": float(np.nanmedian(high_prob[selected])) if selected.any() else np.nan,
        }
        for subtype in CD4CTL_CANDIDATE_SUBTYPES:
            source_n = int(source_subtype_counts.get(subtype, 0))
            sub_sel_n = int(selected_subtype_counts.get(subtype, 0))
            sub_sel_pct = float(sub_sel_n / source_n * 100.0) if source_n > 0 else np.nan
            sub_cand_pct = float(sub_sel_n / selected_n * 100.0) if selected_n > 0 else np.nan
            row[f"{subtype}_selected_n"] = sub_sel_n
            row[f"{subtype}_selected_pct_within_subtype"] = sub_sel_pct
            row[f"{subtype}_pct_of_candidates"] = sub_cand_pct
            threshold_subtype_rows.append(
                {
                    "posterior_threshold": float(thr),
                    "Original_Subtype": subtype,
                    "source_n": source_n,
                    "selected_n": sub_sel_n,
                    "selected_pct_within_subtype": sub_sel_pct,
                    "pct_of_candidates": sub_cand_pct,
                }
            )
        threshold_rows.append(row)

    threshold_summary = pd.DataFrame(threshold_rows)
    if not threshold_summary.empty:
        baseline_n = float(threshold_summary["candidate_n"].iloc[0])
        prev_counts = threshold_summary["candidate_n"].shift(1)
        threshold_summary["retained_vs_lowest_threshold_pct"] = (
            threshold_summary["candidate_n"] / baseline_n * 100.0 if baseline_n > 0 else np.nan
        )
        threshold_summary["candidate_n_drop_from_previous"] = (
            (prev_counts - threshold_summary["candidate_n"]).fillna(0).astype(int)
        )
        threshold_summary["candidate_n_drop_pct_from_previous"] = np.where(
            prev_counts > 0,
            (prev_counts - threshold_summary["candidate_n"]) / prev_counts * 100.0,
            0.0,
        )
    threshold_summary.to_csv(
        output_dir / "mv1_step04B_cd4ctl_gmm_threshold_summary.csv", index=False
    )
    pd.DataFrame(threshold_subtype_rows).to_csv(
        output_dir / "mv1_step04B_cd4ctl_gmm_threshold_by_subtype.csv", index=False
    )

    selected_cd4ctl = high_prob >= CD4CTL_GMM_POSTERIOR_THRESHOLD
    selected_cutoff = _gmm_component_cutoff(
        gmm, high_comp, CD4CTL_GMM_POSTERIOR_THRESHOLD, grzb_vals
    )
    idx_cd4ctl = idx_ref_cd4[selected_cd4ctl]

    marker_panel = [
        m
        for m in ["CD3", "CD4", "CD8", "GRZB", "FOXP3", "CXCR5", "PD1", "Ki67"]
        if m in adata.var_names
    ]
    marker_mat = None
    profile_rows = []
    if marker_panel:
        marker_mat = _extract_marker_matrix(adata, idx_ref_cd4, marker_panel)
        profile_df = pd.DataFrame(marker_mat, columns=marker_panel)
        profile_df["GMM_Group"] = np.where(
            selected_cd4ctl, "CD4_CTL_candidate", "CD4_reference_non_CTL"
        )
        for group_name, group_df in profile_df.groupby("GMM_Group"):
            row = {"group": group_name, "n": int(len(group_df))}
            for marker in marker_panel:
                row[f"{marker}_mean"] = float(group_df[marker].mean())
                row[f"{marker}_median"] = float(group_df[marker].median())
            profile_rows.append(row)
    pd.DataFrame(profile_rows).to_csv(
        output_dir / "mv1_step04B_cd4ctl_gmm_marker_profile.csv", index=False
    )

    subtype_order_preflight = [s for s in CD4CTL_CANDIDATE_SUBTYPES if s in set(subtype_for_gmm)]
    marker_heatmap_rows = []
    if marker_panel and marker_mat is not None:

        def _append_hm_row(group_id, group_label, group_values, is_cand=False):
            if group_values is None or len(group_values) == 0:
                return
            arr = np.asarray(group_values, dtype=float)
            r = {
                "group_id": group_id,
                "Tcell_Group": group_label,
                "n": int(arr.shape[0]),
                "is_cd4ctl_candidate": bool(is_cand),
            }
            for midx, mk in enumerate(marker_panel):
                r[f"{mk}_median"] = float(np.nanmedian(arr[:, midx]))
                r[f"{mk}_mean"] = float(np.nanmean(arr[:, midx]))
            marker_heatmap_rows.append(r)

        _append_hm_row("CD4_CTL_candidate", "CD4_CTL candidate", marker_mat[selected_cd4ctl], True)
        for subtype in subtype_order_preflight:
            res_mask = (subtype_for_gmm == subtype) & (~selected_cd4ctl)
            _append_hm_row(f"{subtype}_non_CTL", f"{subtype} non-CTL", marker_mat[res_mask])
        mask_ref_cd8t = (
            (modeling_broad_vals == "T cells")
            & (~disease_is_dlbcl)
            & (base_subtype_vals == "CD8T")
        )
        idx_ref_cd8t = np.where(mask_ref_cd8t)[0]
        if len(idx_ref_cd8t) > 0:
            _append_hm_row(
                "CD8T_reference",
                "CD8T reference",
                _extract_marker_matrix(adata, idx_ref_cd8t, marker_panel),
            )
    pd.DataFrame(marker_heatmap_rows).to_csv(
        output_dir / "mv1_step04B_cd4ctl_gmm_tcell_marker_heatmap.csv", index=False
    )

    preflight_df = pd.DataFrame(
        {
            "GRZB": grzb_vals,
            "Original_Subtype": subtype_for_gmm,
            "High_Component_Prob": high_prob,
            "CD4_CTL_candidate": selected_cd4ctl,
        }
    )
    candidate_grzb = preflight_df.loc[preflight_df["CD4_CTL_candidate"], "GRZB"]
    grzb_comp_rows = []
    for subtype in subtype_order_preflight:
        res_mask = (preflight_df["Original_Subtype"] == subtype) & (
            ~preflight_df["CD4_CTL_candidate"]
        )
        res_grzb = preflight_df.loc[res_mask, "GRZB"]
        sel_from = (preflight_df["Original_Subtype"] == subtype) & preflight_df["CD4_CTL_candidate"]
        if len(candidate_grzb) > 0 and len(res_grzb) > 0:
            _, p_gt = mannwhitneyu(candidate_grzb, res_grzb, alternative="greater")
            _, p_2s = mannwhitneyu(candidate_grzb, res_grzb, alternative="two-sided")
        else:
            p_gt = p_2s = np.nan
        grzb_comp_rows.append(
            {
                "comparison": f"CD4_CTL_candidate_vs_{subtype}_non_CTL",
                "candidate_n_total": int(len(candidate_grzb)),
                "candidate_n_from_subtype": int(sel_from.sum()),
                "residual_n": int(len(res_grzb)),
                "candidate_grzb_mean": float(candidate_grzb.mean()) if len(candidate_grzb) > 0 else np.nan,
                "candidate_grzb_median": float(candidate_grzb.median()) if len(candidate_grzb) > 0 else np.nan,
                "residual_grzb_mean": float(res_grzb.mean()) if len(res_grzb) > 0 else np.nan,
                "residual_grzb_median": float(res_grzb.median()) if len(res_grzb) > 0 else np.nan,
                "median_delta_candidate_minus_residual": (
                    float(candidate_grzb.median() - res_grzb.median())
                    if len(candidate_grzb) > 0 and len(res_grzb) > 0
                    else np.nan
                ),
                "mannwhitneyu_p_greater": float(p_gt) if np.isfinite(p_gt) else np.nan,
                "mannwhitneyu_p_two_sided": float(p_2s) if np.isfinite(p_2s) else np.nan,
            }
        )
    pd.DataFrame(grzb_comp_rows).to_csv(
        output_dir / "mv1_step04B_cd4ctl_gmm_grzb_candidate_vs_subtype.csv", index=False
    )

    adata.obs["CD4CTL_GMM_Prob"] = np.nan
    adata.obs["CD4CTL_GMM_Candidate"] = False
    adata.obs["CD4CTL_GMM_SourceSubtype"] = "na"
    adata.obs.loc[adata.obs.index[idx_ref_cd4], "CD4CTL_GMM_Prob"] = high_prob
    adata.obs.loc[adata.obs.index[idx_ref_cd4], "CD4CTL_GMM_Candidate"] = selected_cd4ctl
    adata.obs.loc[adata.obs.index[idx_ref_cd4], "CD4CTL_GMM_SourceSubtype"] = subtype_for_gmm

    new_subtype_vals = base_subtype_vals.copy().astype(object)
    new_subtype_vals[idx_cd4ctl] = "CD4_CTL"
    adata.obs["GT_Subtype"] = pd.Series(new_subtype_vals, index=adata.obs.index, dtype="object")
    adata.obs["Modeling_Broad"] = adata.obs["GT_Subtype"].apply(refine_broad_for_subtyping)

    adata.uns["step04B_cd4ctl_gmm_preflight"] = {
        "candidate_subtypes": ",".join(CD4CTL_CANDIDATE_SUBTYPES),
        "n_candidates": int(len(idx_ref_cd4)),
        "n_components_selected": int(CD4CTL_GMM_N_COMPONENTS),
        "posterior_threshold_selected": float(CD4CTL_GMM_POSTERIOR_THRESHOLD),
        "high_component": int(high_comp),
        "component_means": ",".join(f"{x:.6f}" for x in means),
        "component_weights": ",".join(f"{x:.6f}" for x in gmm.weights_),
        "selected_threshold_cutoff": float(selected_cutoff) if np.isfinite(selected_cutoff) else np.nan,
        "n_cd4ctl_pseudolabel": int(len(idx_cd4ctl)),
        "tpr_gmm_policy_mode": STEP04B_TPR_GMM_MODE,
        "tpr_gmm_policy_cd4_minus_cd8_min": float(STEP04B_TPR_GMM_CD4_MINUS_CD8_MIN),
    }

    # Step 04B-4: Pan-cellular lineage-wise 100-iteration 4-model ensemble training
    adata.obs["ML_Subtype_Raw"] = adata.obs["GT_Subtype"].copy()
    adata.obs["ML_Subtype_Pure"] = adata.obs["GT_Subtype"].copy()
    adata.obs["ML_Subtype_Conf"] = 1.0

    dlbcl_mask_4 = adata.obs["Disease"].str.contains("DLBCL", na=False)
    ref_mask_4 = ~dlbcl_mask_4
    X_all4 = adata.X.toarray() if hasattr(adata.X, "toarray") else np.array(adata.X)
    feature_names_sub = adata.var_names.tolist()

    training_log_rows = []
    per_subtype_metric_rows = []
    subtype_training_exclusions = []
    fi_log_subtype = {}
    subtype_transfer_manifests = {}
    history_sub = {}
    all_sub_probs_global = {}

    sub_es_combos = [c for r in range(1, len(MODEL_KEYS) + 1) for c in _combs(MODEL_KEYS, r)]
    sub_es_combo_names = ["+".join(c) for c in sub_es_combos]

    train_log_path = output_dir / "mv1_step04B_training_log.csv"
    per_sub_log_path = output_dir / "mv1_step04B_per_subtype_metric_log.csv"

    for lin in LINEAGES:
        cp.get_default_memory_pool().free_all_blocks()
        gc.collect()

        idx_ref = np.where(ref_mask_4 & (adata.obs["Modeling_Broad"] == lin))[0]
        idx_dlbcl = np.where(dlbcl_mask_4 & (adata.obs["ML_Lineage_Raw"] == lin))[0]

        excluded_subtypes = _step04_excluded_subtypes(lin)
        if excluded_subtypes and len(idx_ref) > 0:
            ref_sub_vals = adata.obs["GT_Subtype"].iloc[idx_ref].astype(str).values
            keep_ref = ~np.isin(ref_sub_vals, excluded_subtypes)
            removed_n = int((~keep_ref).sum())
            idx_ref = idx_ref[keep_ref]
            subtype_training_exclusions.append(
                {
                    "lineage": lin,
                    "excluded_subtypes": ",".join(excluded_subtypes),
                    "removed_reference_cells": removed_n,
                }
            )

        if len(idx_ref) < 10 or len(idx_dlbcl) == 0:
            continue

        y_ref_str = adata.obs["GT_Subtype"].iloc[idx_ref].astype(str).values
        X_ref_lin = np.ascontiguousarray(X_all4[idx_ref], dtype=np.float32)
        X_dlbcl_lin = np.ascontiguousarray(X_all4[idx_dlbcl], dtype=np.float32)
        groups_lin = adata.obs["PatientID"].iloc[idx_ref].values

        le_sub = LabelEncoder()
        y_enc_lin = le_sub.fit_transform(y_ref_str)
        n_cls_sub = len(le_sub.classes_)

        if n_cls_sub <= 1:
            sc_lbl = le_sub.classes_[0]
            mask_single = np.zeros(len(adata), dtype=bool)
            mask_single[idx_dlbcl] = True
            adata.obs.loc[mask_single, "ML_Subtype_Raw"] = sc_lbl
            adata.obs.loc[mask_single, "ML_Subtype_Pure"] = sc_lbl
            continue

        model_dir, stage_key = prepare_transfer_stage(
            output_dir,
            stage="subtype",
            lineage=lin,
            feature_names=feature_names_sub,
            classes=le_sub.classes_,
            expected_iterations=N_ITER,
            final_combo=None,
            overwrite=overwrite,
            metadata={
                "source_code": "step04_subtype_gmm.py",
                "random_seed": RANDOM_SEED,
                "cv_test_size": CV_TEST_SIZE,
                "excluded_subtypes": excluded_subtypes,
            },
        )
        registered_iters_lin = []

        fi_log_subtype[lin] = {k: [] for k in MODEL_KEYS}
        history_sub[lin] = {
            "iters": [],
            "best": {"bacc": [], "f1": [], "avg": [], "combo": []},
            **{k: {"bacc": [], "f1": []} for k in MODEL_KEYS},
        }
        sub_probs = {k: [] for k in MODEL_KEYS}
        oob_probs_sub = {k: np.zeros((len(idx_ref), n_cls_sub), dtype=np.float32) for k in MODEL_KEYS}
        oob_counts_sub = {k: np.zeros(len(idx_ref), dtype=np.int32) for k in MODEL_KEYS}
        sub_best_val_score = -1.0
        sub_best_val_combo = ""

        for i in tqdm(range(N_ITER), desc=f"{lin} Ensemble"):
            gss_sub = GroupShuffleSplit(
                n_splits=1, test_size=CV_TEST_SIZE, random_state=RANDOM_SEED + i
            )
            ti, vi = next(gss_sub.split(X_ref_lin, y_enc_lin, groups=groups_lin))
            if len(np.unique(y_enc_lin[ti])) < n_cls_sub:
                continue

            scaler_iter = StandardScaler()
            X_tr_sub = np.ascontiguousarray(scaler_iter.fit_transform(X_ref_lin[ti]), dtype=np.float32)
            X_val_sub = np.ascontiguousarray(scaler_iter.transform(X_ref_lin[vi]), dtype=np.float32)
            X_dlbcl_sc = np.ascontiguousarray(scaler_iter.transform(X_dlbcl_lin), dtype=np.float32)
            y_tr_sub = y_enc_lin[ti]

            save_iteration_scaler(
                model_dir,
                stage_key,
                i + 1,
                scaler_iter,
                random_seed=RANDOM_SEED + i,
                train_n=len(ti),
                validation_n=len(vi),
                train_patient_n=len(np.unique(groups_lin[ti])),
                validation_patient_n=len(np.unique(groups_lin[vi])),
            )

            # 1. RF (cuML GPU)
            X_tr_gpu = cp.asarray(X_tr_sub)
            y_tr_gpu = cp.asarray(y_tr_sub, dtype=cp.int32)
            rf_sub = cuRF(random_state=RANDOM_SEED + i)
            rf_sub.fit(X_tr_gpu, y_tr_gpu)
            p_d = _align_probability_columns(
                rf_sub.predict_proba(cp.asarray(X_dlbcl_sc)), getattr(rf_sub, "classes_", None), n_cls_sub
            )
            p_v = _align_probability_columns(
                rf_sub.predict_proba(cp.asarray(X_val_sub)), getattr(rf_sub, "classes_", None), n_cls_sub
            )
            if hasattr(rf_sub, "feature_importances_"):
                fi_v = rf_sub.feature_importances_
                if hasattr(fi_v, "get"):
                    fi_v = fi_v.get()
                record_feature_importance(fi_log_subtype[lin], "RF", feature_names_sub, fi_v)
            sub_probs["RF"].append(p_d)
            oob_probs_sub["RF"][vi] += p_v
            oob_counts_sub["RF"][vi] += 1
            save_joblib_model_iteration(model_dir, stage_key, i + 1, "RF", rf_sub)
            del rf_sub, X_tr_gpu, y_tr_gpu
            cp.get_default_memory_pool().free_all_blocks()

            # 2. XGB (GPU)
            xgb_sub = xgb.XGBClassifier(
                tree_method="hist", device="cuda", random_state=RANDOM_SEED + i, verbosity=0
            )
            xgb_sub.fit(X_tr_sub, y_tr_sub.astype(np.int32))
            p_d = _align_probability_columns(
                xgb_sub.predict_proba(X_dlbcl_sc), getattr(xgb_sub, "classes_", None), n_cls_sub
            )
            p_v = _align_probability_columns(
                xgb_sub.predict_proba(X_val_sub), getattr(xgb_sub, "classes_", None), n_cls_sub
            )
            record_feature_importance(
                fi_log_subtype[lin], "XGB", feature_names_sub, xgb_sub.feature_importances_
            )
            sub_probs["XGB"].append(p_d)
            oob_probs_sub["XGB"][vi] += p_v
            oob_counts_sub["XGB"][vi] += 1
            save_xgb_iteration(model_dir, stage_key, i + 1, xgb_sub)
            del xgb_sub
            cp.get_default_memory_pool().free_all_blocks()

            # 3. ENet (CPU SGD)
            enet_sub = SGDClassifier(
                loss="log_loss", penalty="elasticnet", l1_ratio=0.5, random_state=RANDOM_SEED + i
            )
            enet_sub.fit(X_tr_sub, y_tr_sub)
            p_d = _align_probability_columns(
                enet_sub.predict_proba(X_dlbcl_sc), getattr(enet_sub, "classes_", None), n_cls_sub
            )
            p_v = _align_probability_columns(
                enet_sub.predict_proba(X_val_sub), getattr(enet_sub, "classes_", None), n_cls_sub
            )
            sub_probs["ENet"].append(p_d)
            oob_probs_sub["ENet"][vi] += p_v
            oob_counts_sub["ENet"][vi] += 1
            fi_enet = (
                np.abs(enet_sub.coef_).mean(axis=0)
                if enet_sub.coef_.ndim > 1
                else np.abs(enet_sub.coef_)
            )
            record_feature_importance(fi_log_subtype[lin], "ENet", feature_names_sub, fi_enet)
            save_joblib_model_iteration(model_dir, stage_key, i + 1, "ENet", enet_sub)
            del enet_sub

            # 4. MLP (GPU subprocess)
            n_dlbcl = X_dlbcl_sc.shape[0]
            X_mlp_pred = np.ascontiguousarray(np.vstack([X_dlbcl_sc, X_val_sub]), dtype=np.float32)
            mlp_out = mlp_iteration_path(model_dir, stage_key, i + 1)
            p_mlp_all = spawn_mlp_predict_batched(
                np.ascontiguousarray(X_tr_sub, dtype=np.float32),
                np.ascontiguousarray(y_tr_sub, dtype=np.int64),
                X_mlp_pred,
                n_cls_sub,
                model_output_path=mlp_out,
                random_seed=RANDOM_SEED + i,
            )
            sub_probs["MLP"].append(_align_probability_columns(p_mlp_all[:n_dlbcl], None, n_cls_sub))
            oob_probs_sub["MLP"][vi] += _align_probability_columns(
                p_mlp_all[n_dlbcl:], None, n_cls_sub
            )
            oob_counts_sub["MLP"][vi] += 1
            register_mlp_iteration(model_dir, stage_key, i + 1, mlp_out)
            registered_iters_lin.append(i + 1)
            del X_mlp_pred, p_mlp_all

            should_eval = (
                ((i + 1) % OOB_EVAL_EVERY_STEP04 == 0)
                or ((i + 1) == N_ITER)
                or ((i + 1) in OOB_EVAL_EXTRA_ITERS_STEP04)
            )
            if should_eval:
                valid_mask = np.zeros(len(idx_ref), dtype=bool)
                for mk in MODEL_KEYS:
                    valid_mask |= oob_counts_sub[mk] > 0
                if np.sum(valid_mask) > 0:
                    combo_results_sub = []
                    for combo, cname in zip(sub_es_combos, sub_es_combo_names):
                        cv_mask = valid_mask.copy()
                        for k in combo:
                            cv_mask &= oob_counts_sub[k] > 0
                        if np.sum(cv_mask) == 0:
                            continue
                        y_ct = y_enc_lin[cv_mask]
                        cp_list = [
                            oob_probs_sub[k][cv_mask] / oob_counts_sub[k][cv_mask, np.newaxis]
                            for k in combo
                        ]
                        c_pred = np.argmax(np.mean(cp_list, axis=0), axis=1)
                        c_ba = balanced_accuracy_score(y_ct, c_pred)
                        c_f1 = f1_score(y_ct, c_pred, average="macro", zero_division=0)
                        combo_results_sub.append(
                            {
                                "Combo": cname,
                                "Avg": (c_ba + c_f1) / 2.0,
                                "B-Acc": c_ba,
                                "F1": c_f1,
                                "OOB_N": int(np.sum(cv_mask)),
                            }
                        )
                    combo_results_sub = sorted(
                        combo_results_sub, key=lambda x: x["Avg"], reverse=True
                    )
                    if combo_results_sub:
                        top_res = combo_results_sub[0]
                        if top_res["Avg"] > sub_best_val_score:
                            sub_best_val_score = top_res["Avg"]
                            sub_best_val_combo = top_res["Combo"]
                        history_sub[lin]["iters"].append(i + 1)
                        history_sub[lin]["best"]["bacc"].append(top_res["B-Acc"])
                        history_sub[lin]["best"]["f1"].append(top_res["F1"])
                        history_sub[lin]["best"]["avg"].append(top_res["Avg"])
                        history_sub[lin]["best"]["combo"].append(top_res["Combo"])

                        for mk in MODEL_KEYS:
                            mk_mask = oob_counts_sub[mk] > 0
                            if np.sum(mk_mask) > 0:
                                mk_probs = (
                                    oob_probs_sub[mk][mk_mask]
                                    / oob_counts_sub[mk][mk_mask, np.newaxis]
                                )
                                mk_pred = np.argmax(mk_probs, axis=1)
                                mk_true = y_enc_lin[mk_mask]
                                mk_bacc = balanced_accuracy_score(mk_true, mk_pred)
                                mk_f1 = f1_score(mk_true, mk_pred, average="macro", zero_division=0)
                                mk_oob_n = int(np.sum(mk_mask))
                                append_per_subtype_metric_rows(
                                    per_subtype_metric_rows,
                                    lin,
                                    i + 1,
                                    "single_model",
                                    mk,
                                    mk_true,
                                    mk_pred,
                                    le_sub.classes_,
                                    oob_n=mk_oob_n,
                                    excluded_subtypes=excluded_subtypes,
                                )
                            else:
                                mk_bacc, mk_f1, mk_oob_n = 0.0, 0.0, 0
                            history_sub[lin][mk]["bacc"].append(mk_bacc)
                            history_sub[lin][mk]["f1"].append(mk_f1)
                            training_log_rows.append(
                                {
                                    "lineage": lin,
                                    "iter": i + 1,
                                    "eval_type": "single_model",
                                    "name": mk,
                                    "rank": np.nan,
                                    "bacc": mk_bacc,
                                    "f1": mk_f1,
                                    "avg": (mk_bacc + mk_f1) / 2.0,
                                    "oob_n": mk_oob_n,
                                    "best_at_iter": False,
                                    "best_overall_so_far": False,
                                    "excluded_subtypes": ",".join(excluded_subtypes),
                                    "timestamp": pd.Timestamp.now().isoformat(),
                                }
                            )

                        for rank, res in enumerate(combo_results_sub, 1):
                            training_log_rows.append(
                                {
                                    "lineage": lin,
                                    "iter": i + 1,
                                    "eval_type": "ensemble_combo",
                                    "name": res["Combo"],
                                    "rank": rank,
                                    "bacc": res["B-Acc"],
                                    "f1": res["F1"],
                                    "avg": res["Avg"],
                                    "oob_n": res["OOB_N"],
                                    "best_at_iter": rank == 1,
                                    "best_overall_so_far": (
                                        res["Combo"] == sub_best_val_combo
                                        and np.isclose(res["Avg"], sub_best_val_score)
                                    ),
                                    "excluded_subtypes": ",".join(excluded_subtypes),
                                    "timestamp": pd.Timestamp.now().isoformat(),
                                }
                            )
                            ckeys = res["Combo"].split("+")
                            cv_mask = valid_mask.copy()
                            for k in ckeys:
                                cv_mask &= oob_counts_sub[k] > 0
                            if np.sum(cv_mask) > 0:
                                y_ct = y_enc_lin[cv_mask]
                                cp_list = [
                                    oob_probs_sub[k][cv_mask] / oob_counts_sub[k][cv_mask, np.newaxis]
                                    for k in ckeys
                                ]
                                c_pred = np.argmax(np.mean(cp_list, axis=0), axis=1)
                                append_per_subtype_metric_rows(
                                    per_subtype_metric_rows,
                                    lin,
                                    i + 1,
                                    "ensemble_combo",
                                    res["Combo"],
                                    y_ct,
                                    c_pred,
                                    le_sub.classes_,
                                    rank=rank,
                                    oob_n=int(np.sum(cv_mask)),
                                    excluded_subtypes=excluded_subtypes,
                                )
                        pd.DataFrame(training_log_rows).to_csv(train_log_path, index=False)
                        if per_subtype_metric_rows:
                            pd.DataFrame(per_subtype_metric_rows).to_csv(per_sub_log_path, index=False)

            del X_tr_sub, X_val_sub, X_dlbcl_sc, y_tr_sub
            gc.collect()

        all_sub_probs_global[lin] = {
            "probs": sub_probs,
            "best_combo": sub_best_val_combo,
            "classes": le_sub.classes_,
            "excluded_subtypes": excluded_subtypes,
        }
        summarize_feature_importance(fi_log_subtype[lin], feature_names_sub)
        subtype_transfer_manifests[lin] = finalize_transfer_stage(
            model_dir,
            stage_key,
            n_iter=N_ITER,
            registered_iterations=registered_iters_lin,
            extra_metadata={
                "best_oob_combo": sub_best_val_combo,
                "best_oob_score": sub_best_val_score,
            },
        )
        completed_iters = subtype_transfer_manifests[lin].get(
            "all_model_complete_iterations", []
        )
        if (
            subtype_transfer_manifests[lin].get("status") != "complete"
            or len(completed_iters) != N_ITER
        ):
            raise RuntimeError(
                f"[Step 04B] Incomplete frozen ensemble for lineage '{lin}': "
                f"status={subtype_transfer_manifests[lin].get('status')!r}, "
                f"completed_iterations={len(completed_iters)}/{N_ITER}. "
                "Refusing to publish partial mv1_step04B_pan_cell.h5ad."
            )
        del sub_probs, X_ref_lin, X_dlbcl_lin
        gc.collect()

    required_routed_lineages = tuple(lineage for _, lineage, _ in STEP04B_ALE_STAGE_CONTRACTS)
    missing_complete_lineages = [
        lin
        for lin in required_routed_lineages
        if lin not in subtype_transfer_manifests
        or subtype_transfer_manifests[lin].get("status") != "complete"
        or len(subtype_transfer_manifests[lin].get("all_model_complete_iterations", [])) != N_ITER
    ]
    if missing_complete_lineages:
        raise RuntimeError(
            "[Step 04B] Incomplete or missing routed lineage ensemble(s): "
            f"{missing_complete_lineages}. Refusing to publish partial mv1_step04B_pan_cell.h5ad."
        )

    # Step 04B-4.5: Apply unified manual ensemble combination across lineages
    target_combo_sub = MANUAL_SUBTYPE_COMBO if MANUAL_SUBTYPE_COMBO.strip() else ""
    if not target_combo_sub:
        best_combos = [
            all_sub_probs_global[l]["best_combo"]
            for l in LINEAGES
            if l in all_sub_probs_global
        ]
        target_combo_sub = (
            Counter(best_combos).most_common(1)[0][0] if best_combos else "+".join(MODEL_KEYS)
        )

    for lin_t in all_sub_probs_global:
        set_transfer_selection(
            output_dir,
            stage_key_for("subtype", lin_t),
            target_combo_sub,
            MANUAL_SUBTYPE_ITER,
        )

    for lin in LINEAGES:
        if lin not in all_sub_probs_global:
            continue
        probs_data = all_sub_probs_global[lin]["probs"]
        classes = all_sub_probs_global[lin]["classes"]
        idx_dlbcl = np.where(dlbcl_mask_4 & (adata.obs["ML_Lineage_Raw"] == lin))[0]
        if len(idx_dlbcl) == 0:
            continue
        le_tmp = LabelEncoder()
        le_tmp.classes_ = classes
        combo_keys = [k.strip() for k in target_combo_sub.split("+") if k.strip() in MODEL_KEYS]
        if not combo_keys:
            combo_keys = list(MODEL_KEYS)
        combo_prob_lists = [probs_data[k][:MANUAL_SUBTYPE_ITER] for k in combo_keys]
        if combo_prob_lists and len(combo_prob_lists[0]) > 0:
            avg_sub = compute_paired_ensemble_mean(*combo_prob_lists)
            pred_sub = le_tmp.inverse_transform(np.argmax(avg_sub, axis=1))
            conf_sub = np.max(avg_sub, axis=1)
            mask_sub = np.zeros(len(adata), dtype=bool)
            mask_sub[idx_dlbcl] = True
            adata.obs.loc[mask_sub, "ML_Subtype_Raw"] = pred_sub.astype(str)
            adata.obs.loc[mask_sub, "ML_Subtype_Pure"] = pred_sub.astype(str)
            adata.obs.loc[mask_sub, "ML_Subtype_Conf"] = conf_sub
    adata.obs["ML_Subtype_Conf"] = pd.to_numeric(adata.obs["ML_Subtype_Conf"], errors="coerce")

    # Save Step04B probability and FI bundles
    sub_bkp = {
        "all_sub_probs_global": all_sub_probs_global,
        "history_sub": history_sub,
        "training_log": pd.DataFrame(training_log_rows),
        "training_log_file": train_log_path.name,
        "per_subtype_metric_log": pd.DataFrame(per_subtype_metric_rows),
        "per_subtype_metric_log_file": per_sub_log_path.name,
        "subtype_training_exclusions": pd.DataFrame(subtype_training_exclusions),
        "fi_log_subtype": fi_log_subtype,
        "feature_names": feature_names_sub,
        "frozen_transfer_manifests": subtype_transfer_manifests,
        "params": {
            "N_ITER": N_ITER,
            "MODEL_KEYS": MODEL_KEYS,
            "CV_TEST_SIZE": CV_TEST_SIZE,
            "RANDOM_SEED": RANDOM_SEED,
            "MANUAL_SUBTYPE_COMBO": target_combo_sub,
            "EXCLUDE_CD4CTL_FROM_MAIN_TCELL_MODEL": EXCLUDE_CD4CTL_FROM_MAIN_TCELL_MODEL,
            "STEP04_MAIN_EXCLUDED_SUBTYPES": STEP04_MAIN_EXCLUDED_SUBTYPES,
            "STEP04B_TPR_GMM_POLICY": adata.uns.get("step04B_tpr_gmm_policy", {}),
        },
    }
    joblib.dump(sub_bkp, output_dir / "mv1_probs_subtype_04B.pkl")
    joblib.dump(
        {"broad": fi_log_broad, "subtype": fi_log_subtype},
        output_dir / "mv1_feature_importance_04B.pkl",
    )

    # Step 04B-8: Conditional DLBCL subtype benchmark (Leiden, SC-Centroid, 15 ML combos)
    if not adata.obs_names.is_unique:
        adata.obs_names_make_unique()
    benchmark_cols = ["Pred_Clustering", "Pred_SC_Centroid"] + [
        f"Pred_ML_Sub_{i}" for i in range(1, 16)
    ]
    benchmark_labels = ["Clustering", "SC-Centroid"] + [f"ML ({n})" for n in sub_es_combo_names]
    for col in benchmark_cols:
        adata.obs[col] = "na"

    test_results = []
    for lin in LINEAGES:
        mask_ref = (
            (adata.obs["Modeling_Broad"] == lin)
            & (~adata.obs["Disease"].str.contains("DLBCL", na=False))
            & (~np.isin(adata.obs["GT_Subtype"], ["na", "Unknown", "nan", ""]))
        )
        excluded_eval = _step04_excluded_subtypes(lin)
        if excluded_eval:
            mask_ref &= ~adata.obs["GT_Subtype"].astype(str).isin(excluded_eval)
        idx_ref = np.where(mask_ref)[0]
        mask_dlbcl = (adata.obs["ML_Lineage_Raw"] == lin) & (
            adata.obs["Disease"].str.contains("DLBCL", na=False)
        )
        idx_dlbcl = np.where(mask_dlbcl)[0]
        if len(idx_ref) == 0 or len(idx_dlbcl) == 0:
            continue

        classes = np.unique(adata.obs["GT_Subtype"].iloc[idx_ref].values)
        target_names = adata.obs_names[idx_dlbcl]
        if len(classes) <= 1:
            if len(classes) == 1:
                for col in benchmark_cols:
                    adata.obs.loc[target_names, col] = classes[0]
            continue

        adata_dlbcl_lin = adata[idx_dlbcl].copy()
        try:
            if rsc is not None:
                rsc.get.anndata_to_GPU(adata_dlbcl_lin)
                rsc.pp.neighbors(adata_dlbcl_lin, n_neighbors=15)
                rsc.tl.leiden(adata_dlbcl_lin, resolution=2.0, key_added="leiden_dlbcl")
                rsc.get.anndata_to_CPU(adata_dlbcl_lin)
            else:
                raise RuntimeError("rapids_singlecell unavailable")
        except Exception:
            sc.pp.neighbors(adata_dlbcl_lin, n_neighbors=15)
            sc.tl.leiden(adata_dlbcl_lin, resolution=2.0, key_added="leiden_dlbcl")

        scaler = StandardScaler()
        X_ref_sc = scaler.fit_transform(X_all4[idx_ref])
        X_dlbcl_sc = scaler.transform(X_all4[idx_dlbcl])

        centroids_ref = {
            c: cp.array(X_ref_sc[adata.obs["GT_Subtype"].iloc[idx_ref].values == c].mean(axis=0))
            for c in classes
            if (adata.obs["GT_Subtype"].iloc[idx_ref].values == c).any()
        }
        cmap_dlbcl = {}
        for c in adata_dlbcl_lin.obs["leiden_dlbcl"].unique():
            c_mask = adata_dlbcl_lin.obs["leiden_dlbcl"].values == c
            c_cent = cp.array(X_dlbcl_sc[c_mask].mean(axis=0))
            sims = [
                cp.dot(c_cent, centroids_ref[k])
                / (cp.linalg.norm(c_cent) * cp.linalg.norm(centroids_ref[k]) + 1e-8)
                for k in classes
            ]
            cmap_dlbcl[c] = classes[cp.argmax(cp.array(sims)).get()]
        adata.obs.loc[target_names, "Pred_Clustering"] = (
            adata_dlbcl_lin.obs["leiden_dlbcl"].map(cmap_dlbcl).values
        )

        sc_labels_list = list(centroids_ref.keys())
        sc_mat_norm = np.array([centroids_ref[l].get() for l in sc_labels_list])
        sc_mat_norm /= np.linalg.norm(sc_mat_norm, axis=1, keepdims=True) + 1e-8
        X_dl_norm = X_dlbcl_sc / (np.linalg.norm(X_dlbcl_sc, axis=1, keepdims=True) + 1e-8)
        adata.obs.loc[target_names, "Pred_SC_Centroid"] = [
            sc_labels_list[i] for i in (X_dl_norm @ sc_mat_norm.T).argmax(axis=1)
        ]

        if lin in all_sub_probs_global:
            probs_data = all_sub_probs_global[lin]["probs"]
            le_tmp = LabelEncoder()
            le_tmp.classes_ = all_sub_probs_global[lin]["classes"]
            for m_idx, combo in enumerate(sub_es_combos, 1):
                combined_probs = []
                for k in combo:
                    combined_probs.extend(probs_data[k][:MANUAL_SUBTYPE_ITER])
                if combined_probs:
                    avg_sub = np.mean(combined_probs, axis=0)
                    adata.obs.loc[target_names, f"Pred_ML_Sub_{m_idx}"] = le_tmp.inverse_transform(
                        np.argmax(avg_sub, axis=1)
                    )
        cp.get_default_memory_pool().free_all_blocks()

        mask_eval = (
            mask_dlbcl
            & (~np.isin(adata.obs["GT_Subtype"], ["na", "Unknown", "nan", ""]))
            & (adata.obs["Modeling_Broad"] == lin)
        )
        if excluded_eval:
            mask_eval &= ~adata.obs["GT_Subtype"].astype(str).isin(excluded_eval)
        idx_eval = np.where(mask_eval)[0]
        if len(idx_eval) > 0:
            y_true_eval = adata.obs["GT_Subtype"].iloc[idx_eval].astype(str).values
            existing_labels = np.unique(y_true_eval)
            for m_col, m_name in zip(benchmark_cols, benchmark_labels):
                y_pred_eval = adata.obs[m_col].iloc[idx_eval].astype(str).values
                test_results.append(
                    {
                        "Lineage": lin,
                        "Model": m_name,
                        "Evaluation_cells_n": int(len(idx_eval)),
                        "Truth_classes_n": int(len(existing_labels)),
                        "Balanced Acc": balanced_accuracy_score(y_true_eval, y_pred_eval),
                        "Macro F1": f1_score(
                            y_true_eval, y_pred_eval, average="macro", zero_division=0, labels=existing_labels
                        ),
                        "Weighted F1": f1_score(
                            y_true_eval, y_pred_eval, average="weighted", zero_division=0
                        ),
                    }
                )

    df_perf = pd.DataFrame(test_results)
    if not df_perf.empty:
        df_perf["Avg_Score"] = df_perf[["Balanced Acc", "Macro F1", "Weighted F1"]].mean(axis=1)
    df_perf.to_csv(output_dir / "step04b_dlbcl_subtype_benchmark.csv", index=False)

    # Step 04B-9: Within-lineage subtype marker Wilcoxon rank-sum + BH screening.
    # Exclude invalid GT_Subtype labels before forming comparator cells, restrict
    # target subtypes to expert subtypes present in DLBCL evaluation (with the
    # reference CD4_CTL GMM proxy applied), and include top-15 ranking and
    # highest-mean subtype attribution.
    from codex_common import bh_fdr

    expert_subtypes_dict = {
        "T cells": ["Th", "Tfh", "Treg", "CD8T", "CD4_CTL", "Tpr"],
        "B cells": ["B cell", "Plasma cell"],
        "Myeloid cells": ["Myeloid", "Macrophage", "DC"],
        "Stromal cells": ["Stromal", "FDC"],
    }
    for lin_name, excluded in STEP04_MAIN_EXCLUDED_SUBTYPES.items():
        if excluded and lin_name in expert_subtypes_dict:
            expert_subtypes_dict[lin_name] = [
                s for s in expert_subtypes_dict[lin_name] if s not in excluded
            ]

    X_global_scaled = StandardScaler().fit_transform(X_all4)
    mask_ref_total = (~adata.obs["Disease"].str.contains("DLBCL", na=False)) & (
        ~np.isin(adata.obs["GT_Subtype"], ["na", "Unknown", "nan", ""])
    )
    eval_subtype_09 = adata.obs["GT_Subtype"].astype(str).copy()
    cd4ctl_cutoff_09 = adata.uns.get("step04B_cd4ctl_gmm_preflight", {}).get(
        "selected_threshold_cutoff", np.nan
    )
    if np.isfinite(cd4ctl_cutoff_09) and "GRZB" in adata.var_names:
        ml_lin_09 = adata.obs["ML_Lineage_Raw"].astype(str).values
        base_st_09 = adata.obs["GT_Subtype"].astype(str).values
        mask_dlbcl_cd4_09 = (
            dlbcl_mask_4.values
            & (ml_lin_09 == "T cells")
            & np.isin(base_st_09, CD4CTL_CANDIDATE_SUBTYPES)
        )
        if STEP04B_TPR_GMM_MODE != "keep" and STEP04B_TPR_GMM_ELIGIBLE_COL in adata.obs.columns:
            tpr_elig_09 = adata.obs[STEP04B_TPR_GMM_ELIGIBLE_COL].astype(bool).values
            mask_dlbcl_cd4_09 &= (base_st_09 != "Tpr") | ((base_st_09 == "Tpr") & tpr_elig_09)
        idx_dlbcl_cd4_09 = np.where(mask_dlbcl_cd4_09)[0]
        if len(idx_dlbcl_cd4_09) > 0:
            grzb_09 = _extract_marker_vector(adata, idx_dlbcl_cd4_09, "GRZB")
            eval_subtype_09.iloc[idx_dlbcl_cd4_09[grzb_09 >= float(cd4ctl_cutoff_09)]] = "CD4_CTL"

    marker_screen_rows = []
    for lin, target_subtypes in expert_subtypes_dict.items():
        mask_dlbcl_lin = (adata.obs["ML_Lineage_Raw"] == lin) & dlbcl_mask_4
        exist_subtypes = set(eval_subtype_09.loc[mask_dlbcl_lin].dropna().unique())
        valid_subtypes = [s for s in target_subtypes if s in exist_subtypes]
        if len(valid_subtypes) <= 1:
            continue

        mask_ref_lin = mask_ref_total & (adata.obs["Modeling_Broad"] == lin)
        excluded_mk = _step04_excluded_subtypes(lin)
        if excluded_mk:
            mask_ref_lin &= ~adata.obs["GT_Subtype"].astype(str).isin(excluded_mk)

        records = fi_log_subtype.get(lin, {}).get("XGB", [])
        n_iters_fi = len(records)
        counts = defaultdict(int)
        importance_sums = defaultdict(float)
        for rec in records:
            sorted_f = sorted(rec.items(), key=lambda x: abs(x[1]), reverse=True)
            for fname, imp in rec.items():
                importance_sums[fname] += abs(imp)
            for fname, _ in sorted_f[:20]:
                counts[fname] += 1
        mean_imp = {k: v / max(n_iters_fi, 1) for k, v in importance_sums.items()}

        subtype_sig_records: dict[str, list[dict[str, object]]] = {}
        subtype_mean_z: dict[str, np.ndarray] = {}
        for s in valid_subtypes:
            idx_s = np.where((adata.obs["GT_Subtype"] == s) & mask_ref_lin)[0]
            idx_others = np.where((adata.obs["GT_Subtype"] != s) & mask_ref_lin)[0]
            if len(idx_s) == 0 or len(idx_others) == 0:
                continue
            mean_s = X_global_scaled[idx_s].mean(axis=0)
            subtype_mean_z[s] = mean_s
            mean_others = X_global_scaled[idx_others].mean(axis=0)
            contrast = mean_s - mean_others
            valid_indices = np.where((mean_s > 0.1) & (contrast > 0.1))[0]
            cand_tests = []
            for idx in valid_indices:
                stat, pval = ranksums(X_global_scaled[idx_s, idx], X_global_scaled[idx_others, idx])
                if stat > 0:
                    cand_tests.append((int(idx), float(stat), float(pval)))
            sig_recs = []
            if cand_tests:
                adj_pvals = bh_fdr([p for _, _, p in cand_tests])
                for (idx, stat, raw_p), adj_p in zip(cand_tests, adj_pvals):
                    if adj_p < STEP04_MARKER_PURITY_PADJ_ALPHA:
                        m_name = str(adata.var_names[idx])
                        sig_recs.append(
                            {
                                "Lineage": lin,
                                "Subtype": s,
                                "Marker": m_name,
                                "Mean_Z_Subtype": float(mean_s[idx]),
                                "Mean_Z_Others": float(mean_others[idx]),
                                "Contrast_Z": float(contrast[idx]),
                                "Wilcoxon_stat": stat,
                                "p_value": raw_p,
                                "q_BH": float(adj_p),
                                "XGB_top20_count": int(counts.get(m_name, 0)),
                                "XGB_mean_importance": float(mean_imp.get(m_name, 0.0)),
                            }
                        )
            sig_recs.sort(
                key=lambda r: (r["XGB_top20_count"], r["XGB_mean_importance"]), reverse=True
            )
            for rank_pos, rec in enumerate(sig_recs, 1):
                rec["Rank_in_Subtype"] = rank_pos
                rec["Is_Top15_in_Subtype"] = rank_pos <= 15
            subtype_sig_records[s] = sig_recs

        marker_best_subtype: dict[str, tuple[str, float]] = {}
        for s in valid_subtypes:
            if s not in subtype_mean_z:
                continue
            mean_s = subtype_mean_z[s]
            for rec in subtype_sig_records.get(s, [])[:15]:
                m_name = str(rec["Marker"])
                m_idx = adata.var_names.get_loc(m_name)
                val = float(mean_s[m_idx])
                if m_name not in marker_best_subtype or val > marker_best_subtype[m_name][1]:
                    marker_best_subtype[m_name] = (s, val)

        for s in valid_subtypes:
            for rec in subtype_sig_records.get(s, []):
                m_name = str(rec["Marker"])
                best_pair = marker_best_subtype.get(m_name)
                rec["Best_Subtype_By_MeanZ"] = best_pair[0] if best_pair else ""
                rec["Best_Subtype_MeanZ"] = best_pair[1] if best_pair else np.nan
                marker_screen_rows.append(rec)

    pd.DataFrame(marker_screen_rows).to_csv(
        output_dir / "mv1_step04B_subtype_marker_screening.csv", index=False
    )

    # Step 04B-10: DLBCL predicted T-cell subtype GRZB Mann-Whitney U + BH tests
    cd4_subtypes_10 = list(CD4CTL_CANDIDATE_SUBTYPES) + ["CD4_CTL"]
    mask_dlbcl_pred_cd4 = (
        (adata.obs["ML_Lineage_Raw"] == "T cells")
        & dlbcl_mask_4
        & adata.obs["ML_Subtype_Raw"].isin(cd4_subtypes_10)
    )
    idx_pred_cd4 = np.where(mask_dlbcl_pred_cd4)[0]
    pred_grzb_rows = []
    if len(idx_pred_cd4) > 0 and "GRZB" in adata.var_names:
        df_pred_grzb = pd.DataFrame(
            {
                "GRZB": _extract_marker_vector(adata, idx_pred_cd4, "GRZB"),
                "Subtype": adata.obs["ML_Subtype_Raw"].iloc[idx_pred_cd4].astype(str).values,
            }
        )
        cd4_ctl_grzb = df_pred_grzb.loc[df_pred_grzb["Subtype"] == "CD4_CTL", "GRZB"]
        for name in [s for s in cd4_subtypes_10 if s != "CD4_CTL"]:
            sample_data = df_pred_grzb.loc[df_pred_grzb["Subtype"] == name, "GRZB"]
            if not sample_data.empty and not cd4_ctl_grzb.empty:
                stat_u, p_two = mannwhitneyu(cd4_ctl_grzb, sample_data, alternative="two-sided")
            else:
                stat_u, p_two = np.nan, 1.0
            pred_grzb_rows.append(
                {
                    "comparison": f"CD4_CTL_vs_{name}",
                    "cd4_ctl_n": int(len(cd4_ctl_grzb)),
                    "other_subtype": name,
                    "other_n": int(len(sample_data)),
                    "cd4_ctl_grzb_mean": float(cd4_ctl_grzb.mean()) if len(cd4_ctl_grzb) > 0 else np.nan,
                    "cd4_ctl_grzb_median": float(cd4_ctl_grzb.median()) if len(cd4_ctl_grzb) > 0 else np.nan,
                    "other_grzb_mean": float(sample_data.mean()) if len(sample_data) > 0 else np.nan,
                    "other_grzb_median": float(sample_data.median()) if len(sample_data) > 0 else np.nan,
                    "mannwhitneyu_u": float(stat_u) if np.isfinite(stat_u) else np.nan,
                    "p_value_two_sided": float(p_two) if np.isfinite(p_two) else np.nan,
                }
            )
    df_pred_grzb_stats = pd.DataFrame(pred_grzb_rows)
    if not df_pred_grzb_stats.empty:
        df_pred_grzb_stats["q_BH"] = bh_fdr(df_pred_grzb_stats["p_value_two_sided"].to_numpy(dtype=float))
    df_pred_grzb_stats.to_csv(
        output_dir / "mv1_step04B_dlbcl_predicted_tcell_grzb_stats.csv", index=False
    )

    # Step 04B-12: DLBCL T-cell GT vs ML agreement (original and with reference GMM CD4_CTL proxy)
    mask_dlbcl_t = (adata.obs["ML_Lineage_Raw"] == "T cells") & dlbcl_mask_4
    idx_dlbcl_t = np.where(mask_dlbcl_t)[0]
    if len(idx_dlbcl_t) > 0:
        y_target_gt = adata.obs["GT_Subtype"].iloc[idx_dlbcl_t].astype(str).values.copy()
        y_pred_t = adata.obs["ML_Subtype_Raw"].iloc[idx_dlbcl_t].astype(str).values
        subtypes_orig = ["Th", "Tfh", "Treg", "CD8T", "Tpr"]
        cm_orig = confusion_matrix(y_target_gt, y_pred_t, labels=subtypes_orig)
        pd.DataFrame(cm_orig, index=subtypes_orig, columns=subtypes_orig).to_csv(
            output_dir / "mv1_step04B_dlbcl_gt_vs_ml_cm_no_cd4ctl.csv"
        )
        total_acc_orig = float(np.diag(cm_orig).sum() / cm_orig.sum() * 100.0) if cm_orig.sum() > 0 else np.nan

        mask_dlbcl_cd4 = mask_dlbcl_t & adata.obs["GT_Subtype"].isin(CD4CTL_CANDIDATE_SUBTYPES)
        if STEP04B_TPR_GMM_MODE != "keep" and STEP04B_TPR_GMM_ELIGIBLE_COL in adata.obs.columns:
            base_st = adata.obs["GT_Subtype"].astype(str)
            tpr_elig = adata.obs[STEP04B_TPR_GMM_ELIGIBLE_COL].astype(bool)
            mask_dlbcl_cd4 &= (base_st != "Tpr") | ((base_st == "Tpr") & tpr_elig)
        idx_dlbcl_cd4 = np.where(mask_dlbcl_cd4)[0]
        if len(idx_dlbcl_cd4) > 10:
            gr_vals = _extract_marker_vector(adata, idx_dlbcl_cd4, "GRZB")
            ref_cut = adata.uns.get("step04B_cd4ctl_gmm_preflight", {}).get(
                "selected_threshold_cutoff", np.nan
            )
            if np.isfinite(ref_cut):
                cd4ctl_proxy_labels = gr_vals >= float(ref_cut)
            else:
                gmm_d = GaussianMixture(n_components=3, random_state=RANDOM_SEED).fit(
                    gr_vals.reshape(-1, 1)
                )
                cd4ctl_proxy_labels = gmm_d.predict(gr_vals.reshape(-1, 1)) == int(
                    np.argmax(gmm_d.means_.flatten())
                )
            pos_lookup = {int(cell_i): rel_i for rel_i, cell_i in enumerate(idx_dlbcl_t)}
            for cell_i, is_ctl in zip(idx_dlbcl_cd4, cd4ctl_proxy_labels):
                if is_ctl:
                    y_target_gt[pos_lookup[int(cell_i)]] = "CD4_CTL"

        subtypes_full = ["Th", "Tfh", "Treg", "CD8T", "Tpr", "CD4_CTL"]
        cm_full = confusion_matrix(y_target_gt, y_pred_t, labels=subtypes_full)
        cm_full_norm = cm_full.astype(float) / (cm_full.sum(axis=1)[:, np.newaxis] + 1e-8) * 100.0
        pd.DataFrame(cm_full, index=subtypes_full, columns=subtypes_full).to_csv(
            output_dir / "mv1_step04B_dlbcl_gt_vs_ml_cm_with_cd4ctl_proxy.csv"
        )
        ctl_idx = subtypes_full.index("CD4_CTL")
        pd.DataFrame(
            [
                {
                    "n_dlbcl_t_cells": int(len(idx_dlbcl_t)),
                    "n_dlbcl_cd4_candidates": int(len(idx_dlbcl_cd4)),
                    "overall_agreement_no_cd4ctl_pct": total_acc_orig,
                    "overall_agreement_with_cd4ctl_proxy_pct": (
                        float(np.diag(cm_full).sum() / cm_full.sum() * 100.0)
                        if cm_full.sum() > 0
                        else np.nan
                    ),
                    "cd4ctl_recall_against_gmm_proxy_pct": float(cm_full_norm[ctl_idx, ctl_idx]),
                }
            ]
        ).to_csv(output_dir / "mv1_step04B_dlbcl_gmm_diagnostic_summary.csv", index=False)

    # Step 04B-6/14: Save final checkpoint with clean metadata (basenames only)
    adata.uns["step04B_model_selection"] = {
        "step": "Step04B",
        "selection_mode": "manual" if MANUAL_SUBTYPE_COMBO.strip() else "lineage_best_mode",
        "manual_combo": MANUAL_SUBTYPE_COMBO,
        "applied_combo": target_combo_sub,
        "manual_iter": int(MANUAL_SUBTYPE_ITER),
        "model_keys": MODEL_KEYS,
        "input_checkpoint": ckpt_step02.name,
        "probability_log": "mv1_probs_subtype_04B.pkl",
        "training_log_file": train_log_path.name,
        "per_subtype_metric_log_file": per_sub_log_path.name,
        "exclude_cd4ctl_from_main_tcell_model": bool(EXCLUDE_CD4CTL_FROM_MAIN_TCELL_MODEL),
        "tpr_gmm_policy_mode": STEP04B_TPR_GMM_MODE,
    }
    out_h5ad = output_dir / "mv1_step04B_pan_cell.h5ad"
    adata.write_h5ad(out_h5ad)
    return out_h5ad


# ── CLI Entrypoint ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--pfi",
        action="store_true",
        help="Run frozen XGB+MLP subtype paired permutation feature importance (PFI)",
    )
    parser.add_argument(
        "--pfi-repeats",
        type=int,
        default=10,
        help="Within-patient permutation repeats for --pfi (default: 10)",
    )
    parser.add_argument(
        "--ale",
        action="store_true",
        help="Run frozen XGB+MLP subtype ALE response analysis",
    )
    parser.add_argument("--ale-profile", choices=["fast", "exact"], default="fast")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing outputs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.pfi and args.ale:
        parser.error("Specify either --pfi or --ale, not both.")
    if args.pfi_repeats < 1:
        parser.error("--pfi-repeats must be >= 1")
    in_dir, out_dir = get_io_dirs(args.input_dir, args.output_dir)
    if args.pfi:
        out_path = run_step04b_pfi(
            in_dir, out_dir, repeats=args.pfi_repeats, overwrite=args.overwrite
        )
        print(f"Step04B PFI complete: {out_path.name}")
    elif args.ale:
        out_path = run_step04b_ale(
            in_dir, out_dir, execution_profile=args.ale_profile, overwrite=args.overwrite
        )
        print(f"Step04B ALE complete: {out_path.name}")
    else:
        out_path = run_step04b(in_dir, out_dir, overwrite=args.overwrite)
        print(f"Step04B complete: {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
