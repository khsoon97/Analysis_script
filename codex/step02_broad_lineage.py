#!/usr/bin/env python3
"""CODEX Step 02: Broad-lineage ensemble training, spatial rescue, PFI, and ALE analysis.

Inputs:
  - Default mode: OUTPUT_DIR/mv1_step01.h5ad
  - --pfi mode:   OUTPUT_DIR/mv1_step02.h5ad, OUTPUT_DIR/broad__model_manifest.json,
                  OUTPUT_DIR/broad__iter_{001..100}__*
  - --ale mode:   OUTPUT_DIR/mv1_step02.h5ad, OUTPUT_DIR/broad__model_manifest.json,
                  OUTPUT_DIR/broad__iter_{001..100}__*, and step02__pfi_* artifacts
                  (resolved from OUTPUT_DIR first, falling back to INPUT_DIR)

Outputs:
  - Default mode: OUTPUT_DIR/mv1_step02.h5ad, mv1_models_broad.pkl, mv1_probs_broad.pkl,
                  mv1_rescued_log.pkl, mv1_step02_training_log.csv,
                  mv1_step02_rescue_{qc_cells,guardrail_summary,transition_summary}.csv,
                  mv1_step02_lineage_composition_{before_after,delta}.csv,
                  mv1_step02_broad_cm_{before,after}_rescue{,_row_norm}.csv,
                  step02_marker_welch.csv, step02_rescue_marker_map.csv,
                  broad__model_manifest.json, broad__iter_{001..100}__*
  - --pfi mode:   OUTPUT_DIR/step02__pfi_run.json,
                  step02__selected_read_only_input_audit.csv,
                  step02__class_feature_joint_importance_summary.csv,
                  step02__paired_iteration_top20_attribution_frequency.csv,
                  step02__paired_iteration_vs_ensemble_reconciliation.csv
  - --ale mode:   OUTPUT_DIR/step02__ale_run.json, step02__ale_bin_support.csv,
                  step02__paired_iteration_{patient_bin_response,class_feature_response,ale_curve}.csv.gz,
                  step02__class_feature_marker_response_summary.csv,
                  step02__source_importance_frequency_join_audit.csv,
                  step02__baseline_saved_annotation_agreement_audit.csv

Usage:
  OUTPUT_DIR=./outputs python codex/step02_broad_lineage.py [--run-cv] [--overwrite]
  OUTPUT_DIR=./outputs python codex/step02_broad_lineage.py --pfi [--pfi-repeats 10] [--overwrite]
  OUTPUT_DIR=./outputs python codex/step02_broad_lineage.py --ale [--ale-profile fast] [--overwrite]
"""

from __future__ import annotations

import argparse
import gc
import os
import pickle
import sys
from collections import defaultdict
from itertools import combinations as _combs
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.stats as stats
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm.auto import tqdm

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from codex_common import (
    CELLS_PER_CLASS,
    CV_TEST_SIZE,
    MODEL_KEYS,
    N_COMBOS,
    N_ITER,
    RANDOM_SEED,
    SPILLOVER_RADIUS_PX,
    compute_paired_ensemble_mean,
    cp,
    cuNN,
    cuRF,
    get_io_dirs,
    record_feature_importance,
    spawn_mlp,
    spawn_mlp_predict_batched,
    stratified_sample,
    summarize_feature_importance,
    xgb,
)
from codex_common import (
    _align_probability_columns,
    finalize_transfer_stage,
    mlp_iteration_path,
    prepare_transfer_stage,
    register_mlp_iteration,
    save_iteration_scaler,
    save_joblib_model_iteration,
    save_xgb_iteration,
    set_transfer_selection,
    stage_manifest_path,
)

MANUAL_BROAD_COMBO = "XGB+MLP"
MANUAL_BROAD_ITER = N_ITER
OOB_EVAL_EVERY = 1
OOB_EVAL_EXTRA_ITERS = set()
LINEAGE_LIST = ["B cells", "T cells", "Myeloid cells", "Stromal cells", "NK cells"]
QC_CLASSES_DEFAULT = ["B cells", "Myeloid cells", "NK cells", "Stromal cells", "T cells"]


def _align_cv_fold_probabilities(
    raw_probs: np.ndarray,
    model_classes: Sequence[int] | np.ndarray | None,
    n_classes: int,
) -> np.ndarray:
    """Align per-fold model probabilities into the full [0, n_classes) column space."""
    if hasattr(raw_probs, "get"):
        raw_probs = raw_probs.get()
    if model_classes is not None and hasattr(model_classes, "get"):
        model_classes = model_classes.get()
    return _align_probability_columns(raw_probs, model_classes, n_classes)


def _clean_obs_string(series):
    return series.astype("string").str.strip()


def make_exact_disease_mask(adata_obj, disease_name):
    disease_clean = _clean_obs_string(adata_obj.obs["Disease"])
    return disease_clean.eq(disease_name).fillna(False).to_numpy(dtype=bool)


def make_valid_label_mask(values):
    label_clean = pd.Series(values).astype("string").str.strip()
    invalid_mask = (
        label_clean.isna()
        | label_clean.eq("")
        | label_clean.str.fullmatch(r"(unknown|na|nan)", case=False, na=False)
    )
    return (~invalid_mask).to_numpy(dtype=bool), label_clean


def append_per_class_metric_rows(
    rows, iter_idx, eval_type, name, y_true, y_pred, class_names, rank=np.nan, oob_n=None
):
    """Record one-vs-rest performance for each broad lineage at each iteration."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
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
                "iter": int(iter_idx),
                "eval_type": eval_type,
                "name": name,
                "rank": rank,
                "lineage_class": str(cls_name),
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
                "timestamp": pd.Timestamp.now().isoformat(),
            }
        )


def record_class_feature_importance(
    log_dict, rows, iter_idx, model_name, class_names, feature_names, importances_by_class
):
    """Save class-specific feature importance in raw and normalized forms."""
    arr = np.asarray(importances_by_class, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(class_names):
        return

    for cls_idx, cls_name in enumerate(class_names):
        vals = np.nan_to_num(arr[cls_idx], nan=0.0, posinf=0.0, neginf=0.0)
        abs_vals = np.abs(vals)
        total_abs = float(abs_vals.sum())
        record = {fname: float(val) for fname, val in zip(feature_names, vals)}
        log_dict.setdefault(model_name, {}).setdefault(str(cls_name), []).append(record)

        ranked = sorted(zip(feature_names, vals, abs_vals), key=lambda x: x[2], reverse=True)
        for rank, (fname, raw_val, abs_val) in enumerate(ranked, 1):
            rows.append(
                {
                    "iter": int(iter_idx),
                    "model": model_name,
                    "lineage_class": str(cls_name),
                    "feature": fname,
                    "importance": float(raw_val),
                    "abs_importance": float(abs_val),
                    "normalized_importance": float(abs_val / total_abs) if total_abs > 0 else 0.0,
                    "rank": int(rank),
                    "timestamp": pd.Timestamp.now().isoformat(),
                }
            )


def extract_xgb_class_feature_importance(xgb_model, feature_names, n_classes):
    """Compute gain-based class-specific importance from XGBoost multiclass trees."""
    out = np.zeros((n_classes, len(feature_names)), dtype=np.float32)
    feature_to_idx = {f"f{i}": i for i in range(len(feature_names))}
    feature_to_idx.update({name: i for i, name in enumerate(feature_names)})
    try:
        booster_df = xgb_model.get_booster().trees_to_dataframe()
        if booster_df.empty or "Feature" not in booster_df.columns:
            return out
        split_df = booster_df[booster_df["Feature"] != "Leaf"]
        if split_df.empty:
            return out
        for _, row in split_df.iterrows():
            feat = row["Feature"]
            if feat not in feature_to_idx:
                continue
            cls_idx = int(row["Tree"]) % n_classes
            gain = float(row["Gain"]) if pd.notna(row.get("Gain", np.nan)) else 0.0
            out[cls_idx, feature_to_idx[feat]] += gain
    except Exception as e:
        print(f"Warning: failed to extract XGB class-specific importance: {e}")
    return out


def summarize_class_feature_importance(class_fi_rows):
    """Convert class-specific importance row logs into a mean summary table."""
    if not class_fi_rows:
        return pd.DataFrame()
    class_fi_df = pd.DataFrame(class_fi_rows)
    summary = (
        class_fi_df.groupby(["model", "lineage_class", "feature"], as_index=False).agg(
            mean_importance=("importance", "mean"),
            mean_abs_importance=("abs_importance", "mean"),
            mean_normalized_importance=("normalized_importance", "mean"),
            n_records=("iter", "nunique"),
        )
    )
    summary["rank_in_model_class"] = (
        summary.groupby(["model", "lineage_class"])["mean_abs_importance"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    return summary


def compute_marker_welch_and_rescue_map(adata, fi_log_broad, target_combo):
    """Compute one-sided Welch marker tests and multi-marker rescue guardrail map."""
    fi_models = [m for m in MODEL_KEYS if m in fi_log_broad and fi_log_broad[m]]
    if not fi_models:
        return pd.DataFrame(), {}, pd.DataFrame()

    global_avg_fi = defaultdict(float)
    model_fi = {m: defaultdict(float) for m in fi_models}
    count_models = 0
    for m_name in fi_models:
        records = fi_log_broad[m_name]
        if not records:
            continue
        for rec in records:
            for fname, val in rec.items():
                model_fi[m_name][fname] += abs(val)
        for k in list(model_fi[m_name].keys()):
            model_fi[m_name][k] /= len(records)

        if m_name == "ENet" or sum(model_fi[m_name].values()) > 1.5:
            total_sum = sum(model_fi[m_name].values())
            if total_sum > 0:
                for k in list(model_fi[m_name].keys()):
                    model_fi[m_name][k] /= total_sum

        for k, v in model_fi[m_name].items():
            global_avg_fi[k] += v
        count_models += 1

    if count_models > 0:
        global_avg_fi = {k: v / count_models for k, v in global_avg_fi.items()}

    top_markers = [
        k for k, _ in sorted(global_avg_fi.items(), key=lambda x: x[1], reverse=True)[:30]
    ]
    masks_lin = {lin: (adata.obs["GT_Lineage_Broad"] == lin).values for lin in LINEAGE_LIST}

    valid_markers = [m for m in top_markers if m in adata.var_names]
    if valid_markers:
        expr_matrix = adata[:, valid_markers].X
        if hasattr(expr_matrix, "toarray"):
            expr_matrix = expr_matrix.toarray()
    else:
        expr_matrix = np.array([[]])

    marker_meta = {}
    welch_rows = []
    for idx, marker in enumerate(valid_markers):
        expr = expr_matrix[:, idx]
        best_lineage = None
        best_mean = -np.inf
        best_pval = 1.0
        best_tstat = np.nan
        for lin in LINEAGE_LIST:
            mask_lin = masks_lin[lin]
            mask_rest = ~mask_lin
            expr_lin = expr[mask_lin]
            expr_rest = expr[mask_rest]
            mean_lin = float(np.mean(expr_lin)) if len(expr_lin) > 0 else 0.0
            if mean_lin > best_mean:
                best_mean = mean_lin
                best_lineage = lin
                if len(expr_lin) > 2 and len(expr_rest) > 2:
                    t_stat, p_val = stats.ttest_ind(expr_lin, expr_rest, equal_var=False)
                    best_tstat = float(t_stat)
                    best_pval = float(p_val / 2.0) if t_stat > 0 else 1.0
                else:
                    best_tstat = np.nan
                    best_pval = 1.0
        marker_meta[marker] = {"Assigned_Lineage": best_lineage, "P_value": best_pval}
        welch_rows.append(
            {
                "Marker": marker,
                "Assigned_Lineage": best_lineage,
                "Highest_Lineage_Mean": best_mean,
                "Welch_t": best_tstat,
                "P_value_raw_one_sided": best_pval,
                "Global_Imp": float(global_avg_fi[marker]),
            }
        )

    target_models = [m for m in target_combo.split("+") if m in model_fi]
    if not target_models:
        target_models = fi_models
    target_avg_fi = defaultdict(float)
    for m_name in target_models:
        for k, v in model_fi[m_name].items():
            target_avg_fi[k] += v
    if len(target_models) > 0:
        target_avg_fi = {k: v / len(target_models) for k, v in target_avg_fi.items()}

    marker_df_target = pd.DataFrame(
        [
            {
                "Marker": m,
                "Lineage": marker_meta[m]["Assigned_Lineage"],
                "Target_Imp": target_avg_fi[m],
            }
            for m in valid_markers
        ]
    )
    if not marker_df_target.empty:
        marker_df_target = marker_df_target.sort_values(
            ["Lineage", "Target_Imp"], ascending=[True, False]
        )

    dynamic_marker_map = {}
    rescue_map_rows = []
    for lin in LINEAGE_LIST:
        if marker_df_target.empty:
            continue
        lin_df = marker_df_target[marker_df_target["Lineage"] == lin].sort_values(
            "Target_Imp", ascending=False
        )
        if lin_df.empty:
            continue
        total_imp = lin_df["Target_Imp"].sum()
        if total_imp == 0:
            selected = [lin_df.iloc[0]["Marker"]]
        else:
            cumsum = lin_df["Target_Imp"].cumsum() / total_imp
            cutoff_mask = cumsum <= 0.5
            cutoff_idx = int(cutoff_mask.sum())
            selected = lin_df.iloc[: max(cutoff_idx + 1, 1)]["Marker"].tolist()
            if len(selected) < 2 and len(lin_df) >= 3:
                selected = lin_df.iloc[:3]["Marker"].tolist()
        dynamic_marker_map[lin] = selected
        for rank, mk in enumerate(selected, 1):
            rescue_map_rows.append(
                {
                    "Lineage": lin,
                    "Rank": rank,
                    "Marker": mk,
                    "Target_Imp": float(target_avg_fi[mk]),
                    "Target_Combo": target_combo,
                }
            )

    return pd.DataFrame(welch_rows), dynamic_marker_map, pd.DataFrame(rescue_map_rows)


def spillover_aware_prob_rescue(
    orig_label, cell_probs, le_broad, neighbor_labels, cell_expr_z, marker_col_idx, dynamic_marker_map
):
    """Reverse low-confidence broad-lineage predictions overwritten by dominant neighbor spillover."""
    if len(neighbor_labels) == 0:
        return (False, "No Neighbors", orig_label, 0.0, 0.0, "not_evaluated", np.nan, np.nan)

    lbl_counts = pd.Series(neighbor_labels).value_counts()
    dom_env = lbl_counts.index[0]
    dom_ratio = lbl_counts.iloc[0] / len(neighbor_labels)

    classes = list(le_broad.classes_)
    orig_idx = classes.index(orig_label) if orig_label in classes else -1
    orig_p = cell_probs[orig_idx] if orig_idx != -1 else 0.0
    if orig_idx == -1:
        return (
            False,
            "Blocked: current label not in model classes",
            orig_label,
            0.0,
            0.0,
            "not_evaluated",
            np.nan,
            np.nan,
        )
    if dom_env not in classes:
        return (
            False,
            "Blocked: dominant neighbor label not in model classes",
            orig_label,
            orig_p,
            orig_p,
            "not_evaluated",
            np.nan,
            np.nan,
        )

    if orig_label != dom_env:
        return (
            False,
            f"Kept Original / Not dominated by neighbor {dom_env}",
            orig_label,
            orig_p,
            orig_p,
            "not_evaluated",
            np.nan,
            np.nan,
        )

    adj_probs = cell_probs.copy()
    env_idx = classes.index(dom_env)
    n_cls = len(classes)
    p_safe = np.clip(cell_probs, 1e-9, 1.0)
    H = -np.sum(p_safe * np.log(p_safe))
    H_norm = H / np.log(n_cls)

    sorted_p = np.sort(cell_probs)[::-1]
    margin = float(sorted_p[0] - sorted_p[1])

    spillover_penalty = dom_ratio * H_norm * (1.0 - margin)
    adj_probs[env_idx] = max(0.0, adj_probs[env_idx] - spillover_penalty)

    new_best_idx = int(np.argmax(adj_probs))
    best_lin = classes[new_best_idx]
    best_p = float(adj_probs[new_best_idx])

    if best_lin != orig_label:
        if best_p > 0.4:
            if dynamic_marker_map:
                marker_map = dynamic_marker_map
            else:
                marker_map = {
                    "T cells": ["CD3"],
                    "B cells": ["CD20"],
                    "NK cells": ["CD56"],
                    "Myeloid cells": ["CD68"],
                    "Stromal cells": ["PDPN"],
                }

            new_markers = marker_map.get(best_lin, [])
            orig_markers = marker_map.get(orig_label, [])
            if isinstance(new_markers, str):
                new_markers = [new_markers]
            if isinstance(orig_markers, str):
                orig_markers = [orig_markers]

            new_z_vals = [
                float(cell_expr_z[marker_col_idx[m]]) for m in new_markers if m in marker_col_idx
            ]
            orig_z_vals = [
                float(cell_expr_z[marker_col_idx[m]]) for m in orig_markers if m in marker_col_idx
            ]

            if new_z_vals and orig_z_vals:
                avg_new_z = float(np.mean(new_z_vals))
                avg_orig_z = float(np.mean(orig_z_vals))
                if avg_new_z < 0 or avg_new_z <= (avg_orig_z + 0.2):
                    blocked_mk_str = "+".join(new_markers[:2])
                    orig_mk_str = "+".join(orig_markers[:2])
                    return (
                        False,
                        f"Blocked: {blocked_mk_str}({avg_new_z:.2f}) not sufficiently higher than {orig_mk_str}({avg_orig_z:.2f})",
                        orig_label,
                        float(orig_p),
                        best_p,
                        "blocked",
                        avg_new_z,
                        avg_orig_z,
                    )
            else:
                reason = (
                    f"Spillover-Rescued: {orig_label} -> {best_lin} "
                    f"(neighbor={dom_env}; marker not evaluable)"
                )
                return (
                    True,
                    reason,
                    best_lin,
                    float(orig_p),
                    best_p,
                    "not_evaluable_missing_marker",
                    np.nan,
                    np.nan,
                )

            reason = f"Spillover-Rescued: {orig_label} -> {best_lin} (neighbor={dom_env})"
            return (True, reason, best_lin, float(orig_p), best_p, "passed", avg_new_z, avg_orig_z)

    return (
        False,
        "Kept Original / Spillover penalty insufficient",
        orig_label,
        float(orig_p),
        best_p,
        "not_evaluated",
        np.nan,
        np.nan,
    )


# ── Frozen PFI and ALE Attribution Workflows ─────────────────────────────────
def run_step02_pfi(
    input_dir: Path,
    output_dir: Path,
    *,
    repeats: int = 10,
    overwrite: bool = False,
) -> Path:
    """Compute frozen XGB+MLP DLBCL broad-lineage paired permutation importance (PFI)."""
    from codex_attribution import PfiRunConfig, PfiStageSpec, run_pfi

    _ = input_dir
    stage = PfiStageSpec(
        stage_key="broad",
        model_stage_key="broad",
        lineage="Broad lineage",
        checkpoint_path=output_dir / "mv1_step02.h5ad",
        model_dir=output_dir,
        route_column=None,
        route_value=None,
        saved_prediction_column="ML_Lineage_Pure",
        reference_label_column="GT_Lineage_Broad",
        expected_classes=("B cells", "Myeloid cells", "NK cells", "Stromal cells", "T cells"),
        exact_dlbcl_match=True,
    )
    config = PfiRunConfig(
        workflow="Step02 frozen XGB+MLP DLBCL broad paired permutation importance",
        output_prefix="step02",
        stages=(stage,),
        output_dir=output_dir,
        permutation_repeats=int(repeats),
        broad_column_names=True,
        require_exact_agreement=True,
    )
    return run_pfi(config, overwrite=overwrite)


def run_step02_ale(
    input_dir: Path,
    output_dir: Path,
    execution_profile: str = "fast",
    *,
    overwrite: bool = False,
) -> Path:
    """Compute frozen XGB+MLP DLBCL broad-lineage ALE marker responses."""
    from codex_attribution import (
        FrozenResponseStage,
        ResponseRunConfig,
        resolve_pfi_dir,
        run,
    )

    pfi_dir = resolve_pfi_dir(output_dir, input_dir, "step02")
    stage = FrozenResponseStage(
        stage_key="broad",
        model_stage_key="broad",
        lineage="Broad lineage",
        checkpoint_path=output_dir / "mv1_step02.h5ad",
        model_dir=output_dir,
        pfi_dir=pfi_dir,
        pfi_prefix="step02",
        output_dir=output_dir,
        route_column=None,
        route_value=None,
        saved_prediction_column="ML_Lineage_Pure",
        expected_classes=("B cells", "Myeloid cells", "NK cells", "Stromal cells", "T cells"),
    )
    config = ResponseRunConfig(
        workflow="Step02 frozen XGB+MLP DLBCL broad marker response",
        output_prefix="step02",
        stages=(stage,),
        execution_profile=execution_profile,
    )
    return run(config, overwrite=overwrite)


def run_step02(
    input_dir: Path,
    output_dir: Path,
    *,
    run_cv: bool = False,
    overwrite: bool = False,
) -> Path:
    """Train 100-iteration broad-lineage ensemble, export frozen models, and apply spatial rescue."""
    step02_targets = (
        "mv1_step02.h5ad",
        "mv1_models_broad.pkl",
        "mv1_probs_broad.pkl",
        "mv1_rescued_log.pkl",
        "mv1_step02_training_log.csv",
        "mv1_step02_rescue_qc_cells.csv",
        "mv1_step02_rescue_guardrail_summary.csv",
        "mv1_step02_rescue_transition_summary.csv",
        "mv1_step02_lineage_composition_before_after.csv",
        "mv1_step02_lineage_composition_delta.csv",
        "mv1_step02_broad_cm_before_rescue.csv",
        "mv1_step02_broad_cm_after_rescue.csv",
        "mv1_step02_broad_cm_before_rescue_row_norm.csv",
        "mv1_step02_broad_cm_after_rescue_row_norm.csv",
        "step02_marker_welch.csv",
        "step02_rescue_marker_map.csv",
        "broad__model_manifest.json",
    )
    if not overwrite:
        existing = [name for name in step02_targets if (output_dir / name).exists()]
        existing.extend(p.name for p in sorted(output_dir.glob("broad__iter_*")))
        if existing:
            raise FileExistsError(
                f"Step02 output already exists: {existing[0]}. Pass --overwrite to replace it."
            )
    ckpt_step01 = output_dir / "mv1_step01.h5ad"
    if not ckpt_step01.is_file():
        raise FileNotFoundError(f"Required Step02 input not found: {ckpt_step01.name}")
    if cp is None or cuRF is None or cuNN is None or xgb is None:
        raise RuntimeError(
            "Step02 training requires GPU libraries (cupy, cuml, xgboost, torch)."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(ckpt_step01)

    dlbcl_mask = make_exact_disease_mask(adata, "DLBCL")
    ref_mask = ~dlbcl_mask
    broad_ref_raw = adata.obs["GT_Lineage_Broad"][ref_mask].values
    valid_ref_mask, broad_ref_clean = make_valid_label_mask(broad_ref_raw)
    y_ref_v = broad_ref_clean[valid_ref_mask].astype(str).to_numpy()
    le_broad = LabelEncoder()
    y_enc_v = le_broad.fit_transform(y_ref_v)
    groups_ref = adata.obs["PatientID"][ref_mask][valid_ref_mask].values

    X_full = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X.astype(np.float32)
    X_ref = X_full[ref_mask]
    X_dlbcl = X_full[dlbcl_mask]
    X_ref_v = X_ref[valid_ref_mask]

    if "ML_Lineage_Raw" not in adata.obs.columns:
        adata.obs["ML_Lineage_Raw"] = adata.obs["GT_Lineage_Broad"].copy()

    n_cls = len(np.unique(y_enc_v))
    feature_names_list = adata.var_names.tolist()

    # Optional Step 02-2 patient-grouped holdout CV validation (10 repeats)
    if run_cv:
        cv_summary_path = output_dir / "mv1_step02_cv_summary.csv"
        if cv_summary_path.exists() and not overwrite:
            raise FileExistsError(
                f"Step02 CV output already exists: {cv_summary_path.name}. Pass --overwrite to replace it."
            )
        sidx = stratified_sample(
            X_ref_v, y_enc_v, n_samples_per_class=CELLS_PER_CLASS, random_state=RANDOM_SEED
        )
        X_cv, y_cv, groups_cv = X_ref_v[sidx], y_enc_v[sidx], groups_ref[sidx]
        gss = GroupShuffleSplit(n_splits=10, test_size=CV_TEST_SIZE, random_state=RANDOM_SEED)
        cv_rows = []
        for fold_idx, (tr, te) in enumerate(gss.split(X_cv, y_cv, groups=groups_cv), start=1):
            scaler = StandardScaler()
            X_tr_cpu = np.ascontiguousarray(scaler.fit_transform(X_cv[tr]), dtype=np.float32)
            X_te_cpu = np.ascontiguousarray(scaler.transform(X_cv[te]), dtype=np.float32)
            y_tr_cpu = np.ascontiguousarray(y_cv[tr])
            y_te_cpu = np.ascontiguousarray(y_cv[te])
            train_classes = np.unique(y_tr_cpu)
            if len(train_classes) < 2:
                raise RuntimeError(
                    f"[Step 02 CV] Repeat {fold_idx} train split has fewer than 2 classes: "
                    f"observed={train_classes.tolist()}"
                )
            missing_train = [
                str(le_broad.classes_[c]) for c in range(n_cls) if c not in set(train_classes.tolist())
            ]
            fold_probs = {}

            rf_cv = cuRF(random_state=RANDOM_SEED)
            rf_cv.fit(cp.asarray(X_tr_cpu), cp.asarray(y_tr_cpu, dtype=cp.int32))
            rf_p = rf_cv.predict_proba(cp.asarray(X_te_cpu))
            rf_classes = getattr(rf_cv, "classes_", train_classes)
            fold_probs["RF"] = _align_cv_fold_probabilities(rf_p, rf_classes, n_cls)
            del rf_cv

            xgb_le = LabelEncoder().fit(y_tr_cpu)
            y_tr_xgb = xgb_le.transform(y_tr_cpu).astype(np.int32)
            xgb_cv = xgb.XGBClassifier(
                tree_method="hist", device="cuda", random_state=RANDOM_SEED, verbosity=0
            )
            xgb_cv.fit(X_tr_cpu, y_tr_xgb)
            xgb_p = xgb_cv.predict_proba(X_te_cpu)
            fold_probs["XGB"] = _align_cv_fold_probabilities(xgb_p, xgb_le.classes_, n_cls)
            del xgb_cv

            enet_cv = SGDClassifier(
                loss="log_loss", penalty="elasticnet", l1_ratio=0.5, random_state=RANDOM_SEED
            )
            enet_cv.fit(X_tr_cpu, y_tr_cpu)
            enet_p = enet_cv.predict_proba(X_te_cpu)
            fold_probs["ENet"] = _align_cv_fold_probabilities(
                enet_p, getattr(enet_cv, "classes_", train_classes), n_cls
            )
            del enet_cv

            mlp_p = spawn_mlp(
                np.ascontiguousarray(X_tr_cpu),
                np.ascontiguousarray(y_tr_cpu, dtype=np.int64),
                X_te_cpu,
                n_cls,
                random_seed=RANDOM_SEED,
            )
            fold_probs["MLP"] = _align_cv_fold_probabilities(mlp_p, None, n_cls)

            for model_name, probs in fold_probs.items():
                pred = np.argmax(probs, axis=1)
                cv_rows.append(
                    {
                        "fold": fold_idx,
                        "model": model_name,
                        "n_val": int(len(y_te_cpu)),
                        "train_classes_n": int(len(train_classes)),
                        "missing_train_classes": ",".join(missing_train),
                        "balanced_acc": float(balanced_accuracy_score(y_te_cpu, pred)),
                        "macro_f1": float(f1_score(y_te_cpu, pred, average="macro", zero_division=0)),
                        "weighted_f1": float(
                            f1_score(y_te_cpu, pred, average="weighted", zero_division=0)
                        ),
                    }
                )
            cp.get_default_memory_pool().free_all_blocks()
            gc.collect()
        pd.DataFrame(cv_rows).to_csv(cv_summary_path, index=False)

    # Step 02-3: 100-iteration cumulative 4-model ensemble training + frozen model export
    model_dir, stage_key = prepare_transfer_stage(
        output_dir,
        stage="broad",
        feature_names=feature_names_list,
        classes=le_broad.classes_,
        expected_iterations=N_ITER,
        final_combo=None,
        overwrite=overwrite,
        metadata={
            "source_code": "step02_broad_lineage.py",
            "random_seed": RANDOM_SEED,
            "cv_test_size": CV_TEST_SIZE,
        },
    )

    fi_log_broad = {k: [] for k in MODEL_KEYS}
    class_fi_log_broad = {k: {str(cls): [] for cls in le_broad.classes_} for k in ["XGB", "ENet"]}
    class_fi_rows = []
    all_probs = {k: [] for k in MODEL_KEYS}
    oob_probs = {k: np.zeros((X_ref_v.shape[0], n_cls), dtype=np.float32) for k in MODEL_KEYS}
    oob_counts = {k: np.zeros(X_ref_v.shape[0], dtype=np.int32) for k in MODEL_KEYS}

    best_val_score = -1.0
    best_val_combo = ""
    history_broad = {
        "iters": [],
        "best": {"bacc": [], "f1": [], "avg": [], "combo": []},
        **{k: {"bacc": [], "f1": []} for k in MODEL_KEYS},
    }
    training_log_rows = []
    per_class_metric_rows = []

    broad_combos = [
        c for r in range(1, len(MODEL_KEYS) + 1) for c in _combs(MODEL_KEYS, r)
    ]
    combo_names = ["+".join(c) for c in broad_combos]

    X_dlbcl_contig = np.ascontiguousarray(X_dlbcl, dtype=np.float32)
    train_log_path = output_dir / "mv1_step02_training_log.csv"

    for i in tqdm(range(N_ITER), desc="Broad Ensemble Training"):
        gss_train = GroupShuffleSplit(
            n_splits=1, test_size=CV_TEST_SIZE, random_state=RANDOM_SEED + i
        )
        tr_idx, val_idx = next(gss_train.split(X_ref_v, y_enc_v, groups=groups_ref))

        scaler_iter = StandardScaler()
        X_tr = np.ascontiguousarray(scaler_iter.fit_transform(X_ref_v[tr_idx]), dtype=np.float32)
        X_val = np.ascontiguousarray(scaler_iter.transform(X_ref_v[val_idx]), dtype=np.float32)
        X_dlbcl_sc = np.ascontiguousarray(scaler_iter.transform(X_dlbcl_contig), dtype=np.float32)
        y_tr = y_enc_v[tr_idx]

        save_iteration_scaler(
            model_dir,
            stage_key,
            i + 1,
            scaler_iter,
            random_seed=RANDOM_SEED + i,
            train_n=len(tr_idx),
            validation_n=len(val_idx),
            train_patient_n=len(np.unique(groups_ref[tr_idx])),
            validation_patient_n=len(np.unique(groups_ref[val_idx])),
        )

        # 1. RF (cuML GPU)
        X_tr_gpu = cp.asarray(X_tr)
        y_tr_gpu = cp.asarray(y_tr, dtype=cp.int32)
        X_dlbcl_gpu = cp.asarray(X_dlbcl_sc)
        X_val_gpu = cp.asarray(X_val)
        rf_clf = cuRF(random_state=RANDOM_SEED + i)
        rf_clf.fit(X_tr_gpu, y_tr_gpu)
        p_rf = rf_clf.predict_proba(X_dlbcl_gpu)
        if hasattr(p_rf, "get"):
            p_rf = p_rf.get()
        p_rf_val = rf_clf.predict_proba(X_val_gpu)
        if hasattr(p_rf_val, "get"):
            p_rf_val = p_rf_val.get()
        if hasattr(rf_clf, "feature_importances_"):
            fi_vals = rf_clf.feature_importances_
            if hasattr(fi_vals, "get"):
                fi_vals = fi_vals.get()
            record_feature_importance(fi_log_broad, "RF", feature_names_list, fi_vals)
        all_probs["RF"].append(p_rf)
        oob_probs["RF"][val_idx] += p_rf_val
        oob_counts["RF"][val_idx] += 1
        save_joblib_model_iteration(model_dir, stage_key, i + 1, "RF", rf_clf)
        del rf_clf, X_tr_gpu, y_tr_gpu, X_dlbcl_gpu, X_val_gpu
        cp.get_default_memory_pool().free_all_blocks()

        # 2. XGBoost (GPU)
        xgb_clf = xgb.XGBClassifier(
            tree_method="hist", device="cuda", random_state=RANDOM_SEED + i, verbosity=0
        )
        xgb_clf.fit(X_tr, y_tr.astype(np.int32))
        p_xgb = xgb_clf.predict_proba(X_dlbcl_sc)
        p_xgb_val = xgb_clf.predict_proba(X_val)
        record_feature_importance(
            fi_log_broad, "XGB", feature_names_list, xgb_clf.feature_importances_
        )
        xgb_class_fi = extract_xgb_class_feature_importance(xgb_clf, feature_names_list, n_cls)
        record_class_feature_importance(
            class_fi_log_broad,
            class_fi_rows,
            i + 1,
            "XGB",
            le_broad.classes_,
            feature_names_list,
            xgb_class_fi,
        )
        all_probs["XGB"].append(p_xgb)
        oob_probs["XGB"][val_idx] += p_xgb_val
        oob_counts["XGB"][val_idx] += 1
        save_xgb_iteration(model_dir, stage_key, i + 1, xgb_clf)
        del xgb_clf
        cp.get_default_memory_pool().free_all_blocks()

        # 3. ElasticNet (CPU SGD)
        enet_clf = SGDClassifier(
            loss="log_loss", penalty="elasticnet", l1_ratio=0.5, random_state=RANDOM_SEED + i
        )
        enet_clf.fit(X_tr, y_tr)
        p_enet = enet_clf.predict_proba(X_dlbcl_sc)
        p_enet_val = enet_clf.predict_proba(X_val)
        fi_enet = np.abs(enet_clf.coef_).mean(axis=0)
        record_feature_importance(fi_log_broad, "ENet", feature_names_list, fi_enet)
        record_class_feature_importance(
            class_fi_log_broad,
            class_fi_rows,
            i + 1,
            "ENet",
            le_broad.classes_,
            feature_names_list,
            np.abs(enet_clf.coef_),
        )
        all_probs["ENet"].append(p_enet)
        oob_probs["ENet"][val_idx] += p_enet_val
        oob_counts["ENet"][val_idx] += 1
        save_joblib_model_iteration(model_dir, stage_key, i + 1, "ENet", enet_clf)
        del enet_clf
        gc.collect()

        # 4. MLP (isolated GPU subprocess)
        n_dlbcl = X_dlbcl_sc.shape[0]
        X_mlp_pred = np.ascontiguousarray(np.vstack([X_dlbcl_sc, X_val]), dtype=np.float32)
        mlp_out_path = mlp_iteration_path(model_dir, stage_key, i + 1)
        p_mlp_all = spawn_mlp_predict_batched(
            np.ascontiguousarray(X_tr, dtype=np.float32),
            np.ascontiguousarray(y_tr, dtype=np.int64),
            X_mlp_pred,
            n_cls,
            model_output_path=mlp_out_path,
            random_seed=RANDOM_SEED + i,
        )
        p_mlp = p_mlp_all[:n_dlbcl]
        p_mlp_val = p_mlp_all[n_dlbcl:]
        all_probs["MLP"].append(p_mlp)
        oob_probs["MLP"][val_idx] += p_mlp_val
        oob_counts["MLP"][val_idx] += 1
        register_mlp_iteration(model_dir, stage_key, i + 1, mlp_out_path)
        del X_mlp_pred, p_mlp_all

        # Evaluate cumulative OOB at scheduled iterations
        should_eval = (
            ((i + 1) % OOB_EVAL_EVERY == 0)
            or ((i + 1) == N_ITER)
            or ((i + 1) in OOB_EVAL_EXTRA_ITERS)
        )
        if should_eval:
            valid_mask = np.zeros(X_ref_v.shape[0], dtype=bool)
            for mk in MODEL_KEYS:
                valid_mask |= oob_counts[mk] > 0
            if np.sum(valid_mask) > 0:
                combo_results = []
                for combo, cname in zip(broad_combos, combo_names):
                    combo_valid = valid_mask.copy()
                    for k in combo:
                        combo_valid &= oob_counts[k] > 0
                    if np.sum(combo_valid) == 0:
                        continue
                    y_combo_true = y_enc_v[combo_valid]
                    combo_probs_list = [
                        oob_probs[k][combo_valid] / oob_counts[k][combo_valid, np.newaxis]
                        for k in combo
                    ]
                    combo_val_pred = np.argmax(np.mean(combo_probs_list, axis=0), axis=1)
                    combo_ba = balanced_accuracy_score(y_combo_true, combo_val_pred)
                    combo_f1 = f1_score(
                        y_combo_true, combo_val_pred, average="macro", zero_division=0
                    )
                    combo_results.append(
                        {
                            "Combo": cname,
                            "Avg": (combo_ba + combo_f1) / 2.0,
                            "B-Acc": combo_ba,
                            "F1": combo_f1,
                            "OOB_N": int(np.sum(combo_valid)),
                        }
                    )
                if combo_results:
                    combo_results = sorted(combo_results, key=lambda x: x["Avg"], reverse=True)
                    top_res = combo_results[0]
                    if top_res["Avg"] > best_val_score:
                        best_val_score = top_res["Avg"]
                        best_val_combo = top_res["Combo"]
                    history_broad["iters"].append(i + 1)
                    history_broad["best"]["bacc"].append(top_res["B-Acc"])
                    history_broad["best"]["f1"].append(top_res["F1"])
                    history_broad["best"]["avg"].append(top_res["Avg"])
                    history_broad["best"]["combo"].append(top_res["Combo"])

                    for mk in MODEL_KEYS:
                        mk_mask = oob_counts[mk] > 0
                        if np.sum(mk_mask) > 0:
                            mk_probs = oob_probs[mk][mk_mask] / oob_counts[mk][mk_mask, np.newaxis]
                            mk_pred = np.argmax(mk_probs, axis=1)
                            mk_true = y_enc_v[mk_mask]
                            mk_bacc = balanced_accuracy_score(mk_true, mk_pred)
                            mk_f1 = f1_score(mk_true, mk_pred, average="macro", zero_division=0)
                            mk_oob_n = int(np.sum(mk_mask))
                            append_per_class_metric_rows(
                                per_class_metric_rows,
                                i + 1,
                                "single_model",
                                mk,
                                mk_true,
                                mk_pred,
                                le_broad.classes_,
                                oob_n=mk_oob_n,
                            )
                        else:
                            mk_bacc, mk_f1, mk_oob_n = 0.0, 0.0, 0
                        history_broad[mk]["bacc"].append(mk_bacc)
                        history_broad[mk]["f1"].append(mk_f1)
                        training_log_rows.append(
                            {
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
                                "timestamp": pd.Timestamp.now().isoformat(),
                            }
                        )

                    for rank, res in enumerate(combo_results, 1):
                        training_log_rows.append(
                            {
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
                                    res["Combo"] == best_val_combo
                                    and np.isclose(res["Avg"], best_val_score)
                                ),
                                "timestamp": pd.Timestamp.now().isoformat(),
                            }
                        )
                        combo_keys = res["Combo"].split("+")
                        combo_valid = valid_mask.copy()
                        for k in combo_keys:
                            combo_valid &= oob_counts[k] > 0
                        if np.sum(combo_valid) > 0:
                            y_ct = y_enc_v[combo_valid]
                            cp_list = [
                                oob_probs[k][combo_valid] / oob_counts[k][combo_valid, np.newaxis]
                                for k in combo_keys
                            ]
                            c_pred = np.argmax(np.mean(cp_list, axis=0), axis=1)
                            append_per_class_metric_rows(
                                per_class_metric_rows,
                                i + 1,
                                "ensemble_combo",
                                res["Combo"],
                                y_ct,
                                c_pred,
                                le_broad.classes_,
                                rank=rank,
                                oob_n=int(np.sum(combo_valid)),
                            )
                    pd.DataFrame(training_log_rows).to_csv(train_log_path, index=False)

        del X_tr, X_val, X_dlbcl_sc, y_tr
        gc.collect()

    summarize_feature_importance(fi_log_broad, feature_names_list)
    broad_transfer_manifest = finalize_transfer_stage(
        model_dir,
        stage_key,
        n_iter=N_ITER,
        registered_iterations=list(range(1, N_ITER + 1)),
        extra_metadata={"best_oob_combo": best_val_combo, "best_oob_score": best_val_score},
    )

    target_combo = MANUAL_BROAD_COMBO if MANUAL_BROAD_COMBO.strip() != "" else best_val_combo
    set_transfer_selection(model_dir, stage_key, target_combo, MANUAL_BROAD_ITER)

    # Save backup probabilities & logs (basenames only)
    broad_bkp = {
        "all_probs": all_probs,
        "history_broad": history_broad,
        "training_log": pd.DataFrame(training_log_rows),
        "training_log_file": train_log_path.name,
        "per_class_metric_log": pd.DataFrame(per_class_metric_rows),
        "class_fi_log_broad": class_fi_log_broad,
        "class_fi_table": pd.DataFrame(class_fi_rows),
        "class_fi_summary": summarize_class_feature_importance(class_fi_rows),
        "best_val_combo": best_val_combo,
        "fi_log_broad": fi_log_broad,
        "feature_names": feature_names_list,
        "frozen_transfer_manifest": broad_transfer_manifest,
    }
    joblib.dump(broad_bkp, output_dir / "mv1_probs_broad.pkl")

    # Step 02-3.5: Welch marker tests + DYNAMIC_MARKER_MAP + 15-combo soft voting
    welch_df, dynamic_marker_map, rescue_map_df = compute_marker_welch_and_rescue_map(
        adata, fi_log_broad, target_combo
    )
    welch_df.to_csv(output_dir / "step02_marker_welch.csv", index=False)
    rescue_map_df.to_csv(output_dir / "step02_rescue_marker_map.csv", index=False)

    broad_model_probs = {k: all_probs[k][:MANUAL_BROAD_ITER] for k in MODEL_KEYS}
    preds_mapping = []
    for combo in broad_combos:
        preds_mapping.append(
            compute_paired_ensemble_mean(*[broad_model_probs[key] for key in combo])
        )

    dlbcl_mask_step02 = make_exact_disease_mask(adata, "DLBCL")
    for m in range(1, N_COMBOS + 1):
        col_name = f"Pred_ML_Lineage_{m}"
        if col_name not in adata.obs.columns:
            adata.obs[col_name] = "na"
        mapped_labels = le_broad.inverse_transform(np.argmax(preds_mapping[m - 1], axis=1))
        adata.obs.loc[dlbcl_mask_step02, col_name] = mapped_labels.astype(str)

    if target_combo in combo_names:
        p_ml_final = preds_mapping[combo_names.index(target_combo)]
    else:
        p_ml_final = preds_mapping[N_COMBOS - 1]

    final_preds = le_broad.inverse_transform(np.argmax(p_ml_final, axis=1))
    final_conf = np.max(p_ml_final, axis=1)

    for c in ["ML_Lineage_Raw", "ML_Lineage_Pure", "ML_Broad_Confidence"]:
        if c not in adata.obs.columns:
            adata.obs[c] = "na"
    adata.obs.loc[dlbcl_mask_step02, "ML_Lineage_Raw"] = final_preds.astype(str)
    adata.obs["ML_Lineage_Pure"] = adata.obs["ML_Lineage_Raw"].copy()
    adata.obs.loc[dlbcl_mask_step02, "ML_Broad_Confidence"] = final_conf
    adata.obs["ML_Broad_Confidence"] = pd.to_numeric(
        adata.obs["ML_Broad_Confidence"], errors="coerce"
    )

    # Step 02-4: KNN Rescue & Marker-Aware Spatial Smoothing
    max_conf = adata.obs["ML_Broad_Confidence"].values
    dlbcl_indices = np.where(dlbcl_mask)[0]
    full_to_dlbcl = {full_idx: idx for idx, full_idx in enumerate(dlbcl_indices)}
    noise_cells = np.where((max_conf < 0.6) & dlbcl_mask)[0]

    rescued_log = []
    rescue_qc_rows = []
    X_raw = adata.X.toarray() if hasattr(adata.X, "toarray") else np.array(adata.X)
    X_z_scaled = StandardScaler().fit_transform(X_raw)
    marker_col_idx = {m: idx for idx, m in enumerate(adata.var_names)}

    if len(noise_cells) > 0:
        for tissue in tqdm(
            adata.obs["Run_Tissue_name"][dlbcl_mask].unique(),
            desc="Spatial Smoothing (Marker-Guard)",
        ):
            t_idx = np.where((adata.obs["Run_Tissue_name"] == tissue) & dlbcl_mask)[0]
            t_noise = np.intersect1d(t_idx, noise_cells)
            if len(t_idx) < 10 or len(t_noise) == 0:
                continue

            X_spat = adata.obs[["X_centroid", "Y_centroid"]].iloc[t_idx].values.astype(np.float32)
            labels = adata.obs["ML_Lineage_Raw"].iloc[t_idx].values
            n_loc = np.where(np.isin(t_idx, t_noise))[0]
            c_loc = np.where(~np.isin(t_idx, t_noise))[0]
            if len(c_loc) < 10:
                continue

            knn_model = cuNN(n_neighbors=min(10, len(c_loc))).fit(X_spat[c_loc])
            dists, nn_idx = knn_model.kneighbors(X_spat[n_loc])
            dists_np = dists.get() if hasattr(dists, "get") else dists
            nn_idx_np = nn_idx.get() if hasattr(nn_idx, "get") else nn_idx

            for j, n_row, d_row in zip(n_loc, nn_idx_np, dists_np):
                full_idx = t_idx[j]
                orig = adata.obs["ML_Lineage_Raw"].iloc[full_idx]
                orig_conf_val = pd.to_numeric(
                    pd.Series([max_conf[full_idx]]), errors="coerce"
                ).iloc[0]
                original_confidence = float(orig_conf_val) if pd.notna(orig_conf_val) else np.nan
                cell_probs = p_ml_final[full_to_dlbcl[full_idx]]

                valid_nb_mask = d_row <= SPILLOVER_RADIUS_PX
                if not np.any(valid_nb_mask):
                    rescue_qc_rows.append(
                        {
                            "cell_idx": int(full_idx),
                            "tissue": tissue,
                            "before_lineage": orig,
                            "after_lineage": orig,
                            "dominant_neighbor_lineage": "none",
                            "dominant_neighbor_ratio": 0.0,
                            "n_neighbors_within_radius": 0,
                            "original_confidence": original_confidence,
                            "orig_label_probability": np.nan,
                            "candidate_probability_after_penalty": np.nan,
                            "rescue_status": "blocked",
                            "marker_guard_status": "not_evaluated",
                            "candidate_marker_z": np.nan,
                            "original_marker_z": np.nan,
                            "reason": "No Neighbors within 20px",
                        }
                    )
                    continue

                ls = labels[c_loc][n_row][valid_nb_mask]
                nb_counts = pd.Series(ls).value_counts()
                dom_nb = str(nb_counts.index[0]) if len(nb_counts) > 0 else "none"
                dom_nb_ratio = float(nb_counts.iloc[0] / len(ls)) if len(ls) > 0 else 0.0

                (
                    is_approved,
                    reason,
                    new_label,
                    orig_p,
                    best_p,
                    mg_status,
                    avg_new_z,
                    avg_orig_z,
                ) = spillover_aware_prob_rescue(
                    orig_label=orig,
                    cell_probs=cell_probs,
                    le_broad=le_broad,
                    neighbor_labels=ls,
                    cell_expr_z=X_z_scaled[t_idx[j]],
                    marker_col_idx=marker_col_idx,
                    dynamic_marker_map=dynamic_marker_map,
                )

                rescue_qc_rows.append(
                    {
                        "cell_idx": int(full_idx),
                        "tissue": tissue,
                        "before_lineage": orig,
                        "after_lineage": new_label if is_approved else orig,
                        "dominant_neighbor_lineage": dom_nb,
                        "dominant_neighbor_ratio": dom_nb_ratio,
                        "n_neighbors_within_radius": int(np.sum(valid_nb_mask)),
                        "original_confidence": original_confidence,
                        "orig_label_probability": float(orig_p),
                        "candidate_probability_after_penalty": float(best_p),
                        "rescue_status": "rescued" if is_approved else "kept_or_blocked",
                        "marker_guard_status": mg_status,
                        "candidate_marker_z": avg_new_z,
                        "original_marker_z": avg_orig_z,
                        "reason": reason,
                    }
                )
                if not is_approved:
                    continue

                adata.obs.iloc[t_idx[j], adata.obs.columns.get_loc("ML_Lineage_Raw")] = new_label
                rescued_log.append(
                    {
                        "cell_idx": int(full_idx),
                        "orig": orig,
                        "new": new_label,
                        "tissue": tissue,
                        "neighbors": t_idx[c_loc][n_row],
                        "reason": reason,
                        "orig_z": orig_p,
                        "win_z": best_p,
                        "original_confidence": original_confidence,
                        "dominant_neighbor_lineage": dom_nb,
                        "dominant_neighbor_ratio": dom_nb_ratio,
                        "marker_guard_status": mg_status,
                        "candidate_marker_z": avg_new_z,
                        "original_marker_z": avg_orig_z,
                    }
                )

    with (output_dir / "mv1_rescued_log.pkl").open("wb") as f:
        pickle.dump(rescued_log, f)

    rescue_qc_df = pd.DataFrame(rescue_qc_rows)
    rescue_qc_df.to_csv(output_dir / "mv1_step02_rescue_qc_cells.csv", index=False)

    # Step 02-4.6: Rescue QC summary tables
    valid_gt_mask_qc, _ = make_valid_label_mask(adata.obs["GT_Lineage_Broad"].values)
    qc_obs = adata.obs.loc[dlbcl_mask & valid_gt_mask_qc].copy()
    if len(qc_obs) > 0:
        y_true_all = qc_obs["GT_Lineage_Broad"].astype(str)
        y_before_all = qc_obs["ML_Lineage_Pure"].astype(str)
        y_after_all = qc_obs["ML_Lineage_Raw"].astype(str)
        cm_classes = [
            c
            for c in QC_CLASSES_DEFAULT
            if c in set(y_true_all) | set(y_before_all) | set(y_after_all)
        ]
        for c in sorted(
            (set(y_true_all) | set(y_before_all) | set(y_after_all)) - set(cm_classes)
        ):
            cm_classes.append(c)

        cm_before_all = pd.crosstab(y_true_all, y_before_all).reindex(
            index=cm_classes, columns=cm_classes, fill_value=0
        )
        cm_after_all = pd.crosstab(y_true_all, y_after_all).reindex(
            index=cm_classes, columns=cm_classes, fill_value=0
        )
        cm_before_norm = cm_before_all.div(
            cm_before_all.sum(axis=1).replace(0, np.nan), axis=0
        ).fillna(0)
        cm_after_norm = cm_after_all.div(
            cm_after_all.sum(axis=1).replace(0, np.nan), axis=0
        ).fillna(0)
        cm_before_all.to_csv(output_dir / "mv1_step02_broad_cm_before_rescue.csv")
        cm_after_all.to_csv(output_dir / "mv1_step02_broad_cm_after_rescue.csv")
        cm_before_norm.to_csv(output_dir / "mv1_step02_broad_cm_before_rescue_row_norm.csv")
        cm_after_norm.to_csv(output_dir / "mv1_step02_broad_cm_after_rescue_row_norm.csv")

    comp_rows = []
    for stage_lbl, col in [("Before Rescue", "ML_Lineage_Pure"), ("After Rescue", "ML_Lineage_Raw")]:
        stage_counts = adata.obs.loc[dlbcl_mask, col].astype(str).value_counts()
        total_count = int(stage_counts.sum())
        for lineage, count in stage_counts.items():
            comp_rows.append(
                {
                    "stage": stage_lbl,
                    "lineage": lineage,
                    "count": int(count),
                    "proportion": float(count / total_count) if total_count > 0 else np.nan,
                }
            )
    lineage_comp_df = pd.DataFrame(comp_rows)
    lineage_comp_df.to_csv(
        output_dir / "mv1_step02_lineage_composition_before_after.csv", index=False
    )
    if not lineage_comp_df.empty:
        comp_delta = lineage_comp_df.pivot(
            index="lineage", columns="stage", values=["count", "proportion"]
        ).fillna(0)
        comp_delta.columns = [
            f"{metric}_{st.replace(' ', '_').lower()}" for metric, st in comp_delta.columns
        ]
        comp_delta = comp_delta.reset_index()
        if {"count_before_rescue", "count_after_rescue"}.issubset(comp_delta.columns):
            comp_delta["delta_count"] = (
                comp_delta["count_after_rescue"] - comp_delta["count_before_rescue"]
            )
        if {"proportion_before_rescue", "proportion_after_rescue"}.issubset(comp_delta.columns):
            comp_delta["delta_proportion"] = (
                comp_delta["proportion_after_rescue"] - comp_delta["proportion_before_rescue"]
            )
        comp_delta.to_csv(output_dir / "mv1_step02_lineage_composition_delta.csv", index=False)

    if not rescue_qc_df.empty:
        guardrail_summary = (
            rescue_qc_df.groupby(["rescue_status", "marker_guard_status"], dropna=False)
            .size()
            .reset_index(name="count")
        )
        guardrail_summary["fraction_of_attempted"] = guardrail_summary["count"] / len(rescue_qc_df)
        guardrail_summary.to_csv(
            output_dir / "mv1_step02_rescue_guardrail_summary.csv", index=False
        )
        rescued_qc_df = rescue_qc_df[rescue_qc_df["rescue_status"] == "rescued"].copy()
        transition_summary = (
            rescued_qc_df.groupby(
                ["before_lineage", "after_lineage", "dominant_neighbor_lineage"], dropna=False
            )
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        transition_summary.to_csv(
            output_dir / "mv1_step02_rescue_transition_summary.csv", index=False
        )

    # Step 02-5: Save Step02 checkpoint and models (basenames only in metadata)
    selection_manifest = {
        "step": "Step02",
        "selection_mode": "manual" if MANUAL_BROAD_COMBO.strip() != "" else "best_val_combo",
        "manual_combo": MANUAL_BROAD_COMBO,
        "applied_combo": target_combo,
        "manual_iter": int(MANUAL_BROAD_ITER),
        "best_val_combo": best_val_combo,
        "best_val_score_avg": float(best_val_score),
        "model_keys": MODEL_KEYS,
        "input_checkpoint": ckpt_step01.name,
        "probability_log": "mv1_probs_broad.pkl",
        "training_log_file": train_log_path.name,
        "run_step02_cv": bool(run_cv),
        "oob_eval_every": int(OOB_EVAL_EVERY),
        "oob_eval_extra_iters": sorted(int(x) for x in OOB_EVAL_EXTRA_ITERS),
        "rescue_confidence_threshold": 0.6,
        "spillover_radius_px": SPILLOVER_RADIUS_PX,
        "frozen_transfer_manifest": stage_manifest_path(model_dir, stage_key).name,
    }
    adata.uns["step02_model_selection"] = selection_manifest
    out_h5ad = output_dir / "mv1_step02.h5ad"
    adata.write_h5ad(out_h5ad)

    model_save_data = {
        "le_broad": le_broad,
        "fi_log_broad": fi_log_broad,
        "class_fi_log_broad": class_fi_log_broad,
        "class_fi_table": pd.DataFrame(class_fi_rows),
        "class_fi_summary": summarize_class_feature_importance(class_fi_rows),
        "per_class_metric_log": pd.DataFrame(per_class_metric_rows),
        "preds_mapping": preds_mapping,
        "combo_names": combo_names,
        "broad_combos": broad_combos,
        "actual_iters": N_ITER,
        "feature_names": feature_names_list,
        "target_combo": target_combo,
        "selection_manifest": selection_manifest,
        "training_log_file": train_log_path.name,
        "frozen_transfer_manifest": stage_manifest_path(model_dir, stage_key).name,
    }
    joblib.dump(model_save_data, output_dir / "mv1_models_broad.pkl")
    return out_h5ad


# ── CLI Entrypoint ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--pfi",
        action="store_true",
        help="Run frozen XGB+MLP paired permutation feature importance (PFI)",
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
        help="Run frozen XGB+MLP ALE response analysis",
    )
    parser.add_argument("--ale-profile", choices=["fast", "exact"], default="fast")
    parser.add_argument(
        "--run-cv",
        action="store_true",
        help=(
            "Also run 10-repeat patient-grouped holdout CV (GroupShuffleSplit) "
            "and write mv1_step02_cv_summary.csv"
        ),
    )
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
        out_path = run_step02_pfi(
            in_dir, out_dir, repeats=args.pfi_repeats, overwrite=args.overwrite
        )
        print(f"Step02 PFI complete: {out_path.name}")
    elif args.ale:
        out_path = run_step02_ale(
            in_dir, out_dir, execution_profile=args.ale_profile, overwrite=args.overwrite
        )
        print(f"Step02 ALE complete: {out_path.name}")
    else:
        out_path = run_step02(in_dir, out_dir, run_cv=args.run_cv, overwrite=args.overwrite)
        print(f"Step02 complete: {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
