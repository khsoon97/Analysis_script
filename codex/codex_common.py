#!/usr/bin/env python3
"""CODEX Common Utilities: Shared constants, flat I/O configuration, and frozen ensemble helpers.

Inputs:
  - Environment variables INPUT_DIR and OUTPUT_DIR (resolved at runtime via get_io_dirs).

Outputs:
  - Flat frozen-ensemble manifests ({stage_key}__model_manifest.json) and iteration
    artifacts ({stage_key}__iter_{001..100}__*) written when called by pipeline steps.

Importing this module performs no filesystem mutations, directory creation, or
global I/O monkeypatching.
"""

from __future__ import annotations

import gc
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from itertools import combinations as _combs
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import anndata as ad
import joblib
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scipy.stats as stats
from scipy.spatial import cKDTree
from scipy.stats import (
    chisquare,
    f_oneway,
    hypergeom,
    mannwhitneyu,
    spearmanr,
    zscore,
)
from sklearn.decomposition import NMF
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm.auto import tqdm

# Optional GPU/RAPIDS libraries (skipped when FINAL_LIGHT_IMPORTS=1 or unavailable)
FINAL_LIGHT_IMPORTS = os.environ.get("FINAL_LIGHT_IMPORTS", "0") == "1"
if not FINAL_LIGHT_IMPORTS:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        torch = nn = F = None
    try:
        import cupy as cp
    except ImportError:
        cp = None
    try:
        import xgboost as xgb
    except ImportError:
        xgb = None
    try:
        import rapids_singlecell as rsc
    except ImportError:
        rsc = None
    try:
        from cuml.cluster import KMeans as cuKMeans
        from cuml.ensemble import RandomForestClassifier as cuRF
        from cuml.neighbors import NearestNeighbors as cuNN
    except ImportError:
        cuKMeans = cuRF = cuNN = None
else:
    torch = nn = F = cp = xgb = rsc = cuKMeans = cuRF = cuNN = None


# ── Flat I/O configuration (no hardcoded workspace directories) ──────────────
INPUT_DIR = Path(os.environ.get("INPUT_DIR", "."))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "./outputs"))

SCRIPT_DIR = Path(__file__).resolve().parent

EXPR_PATH = INPUT_DIR / "cells_expression.csv"
ANNOT_PATH = INPUT_DIR / "cells_annotation.csv"
METADATA_PATH = INPUT_DIR / "cells_metadata.csv"

# Flat aliases for backward compatibility within CODEX scripts
CKPT_DIR = OUTPUT_DIR
FINAL_TABLE_DIR = OUTPUT_DIR
FINAL_TRANSFER_ROOT = OUTPUT_DIR

# ── Global hyperparameters ───────────────────────────────────────────────────
RANDOM_SEED = 42
N_ITER = 100              # Number of ensemble iterations (seeds 42..141)
CELLS_PER_CLASS = 300_000 # Maximum samples per class during CV / training
CV_TEST_SIZE = 0.3        # Training/validation split (7:3)
EARLY_STOP_PATIENCE = 5

MODEL_KEYS = ["RF", "XGB", "ENet", "MLP"]
N_COMBOS = sum(
    1 for r in range(1, len(MODEL_KEYS) + 1) for _ in _combs(MODEL_KEYS, r)
)  # 15

SPILLOVER_RADIUS_PX = 20
SPILLOVER_MARKER_THRESH = 1.0

DISEASE_ORDER = ["DLBCL", "FL", "MZL", "MCL", "rLN"]

LINEAGE_COLORS = {
    "T cells": "#C0392B",
    "B cells": "#2471A3",
    "NK cells": "#D4AC0D",
    "Myeloid cells": "#6C3483",
    "Stromal cells": "#27AE60",
    "Unknown": "#95A5A6",
    "na": "#BDC3C7",
}

CELL_COLORS = {
    "T cells": "#C0392B",
    "CD8T": "#E74C3C",
    "Th": "#A93226",
    "Tfh": "#F1948A",
    "Treg": "#922B21",
    "Tpr": "#D98880",
    "CD4_CTL": "#FF5733",
    "B cells": "#2471A3",
    "B cell": "#2E86C1",
    "Plasma cell": "#1B4F72",
    "NK cells": "#D4AC0D",
    "NK cell": "#F1C40F",
    "Myeloid cells": "#6C3483",
    "Myeloid": "#7D3C98",
    "Macrophage": "#8E44AD",
    "DC": "#A569BD",
    "Stromal cells": "#27AE60",
    "Stromal": "#58D68D",
    "FDC": "#ABEBC6",
    "Unknown": "#95A5A6",
    "na": "#BDC3C7",
}

_LINEAGE_GROUP = {
    "CD8T": "T",
    "Th": "T",
    "Tfh": "T",
    "Treg": "T",
    "Tpr": "T",
    "CD4_CTL": "T",
    "T cells": "T",
    "B cell": "B",
    "Plasma cell": "B",
    "B cells": "B",
    "NK cell": "NK",
    "NK cells": "NK",
    "Macrophage": "M",
    "DC": "M",
    "Myeloid": "M",
    "Myeloid cells": "M",
    "Stromal": "S",
    "FDC": "S",
    "Stromal cells": "S",
}
_LINEAGE_MARKERS = {"T": "CD3", "B": "CD20", "NK": "CD56", "M": "CD68", "S": "PDPN"}


def get_io_dirs(
    input_dir: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
) -> tuple[Path, Path]:
    """Resolve input and output directories from explicit args or env vars."""
    in_dir = Path(input_dir) if input_dir is not None else Path(os.environ.get("INPUT_DIR", "."))
    out_dir = Path(output_dir) if output_dir is not None else Path(os.environ.get("OUTPUT_DIR", "./outputs"))
    return in_dir, out_dir


def spillover_weight(distances):
    """Compute distance-based Gaussian spillover weights (radius 20 px)."""
    distances = np.asarray(distances, dtype=float)
    weights = np.exp(-(distances ** 2) / (2 * (SPILLOVER_RADIUS_PX * 0.5) ** 2))
    weights[distances > SPILLOVER_RADIUS_PX] = 0.0001
    return weights


def map_subtype(x):
    """Map detailed cell subtypes to standardized labels, rejecting unrecognized labels."""
    s = str(x).strip()
    if s in ("na", "Unknown"):
        return s
    if s in ("CD8T", "TTOX", "CD8", "TTOXNaive", "TTOX_exh"):
        return "CD8T"
    if s in ("Th", "CD4T", "CD4TNaive", "T_H", "T_H_Naive"):
        return "Th"
    if s in ("Tfh", "TFH", "T_FH"):
        return "Tfh"
    if s in ("Treg", "T_REG"):
        return "Treg"
    if s in ("Tpr", "TPR", "T_Pr", "T_pr"):
        return "Tpr"
    if s in ("CD4_CTL", "CTL"):
        return "CD4_CTL"
    if s in ("B", "B cell", "B cells"):
        return "B cell"
    if s in ("PC", "Plasma cell", "Plasma cells"):
        return "Plasma cell"
    if s in ("NK", "NKT", "NK cell", "NK cells", "NK/NKT"):
        return "NK cell"
    if s in ("Macro", "Macrophage", "Macrophages", "Histiocytes"):
        return "Macrophage"
    if s in ("DC", "Dendritic cells"):
        return "DC"
    if s in ("Stromal", "Stromal cells"):
        return "Stromal"
    if s in ("FDC",):
        return "FDC"
    if s in ("Granulo", "Granulocyte", "Granulocytes", "MC", "Mast cell", "Mast cells", "Myeloid", "Myeloid cells"):
        return "Myeloid"
    raise ValueError(f"Unrecognized cell subtype label: {x!r}")


def compute_paired_ensemble_mean(*model_prob_lists: Sequence[np.ndarray]) -> np.ndarray:
    """Compute float64 iteration-paired ensemble mean matching PFI/ALE reconstruction.

    Accepts either separate per-model probability sequences
    `compute_paired_ensemble_mean(xgb_probs, mlp_probs)` or unpacked combo lists
    `compute_paired_ensemble_mean(*[model_probs[k] for k in combo])`.
    Sums each iteration's model probabilities in float64 and divides by
    (n_models * n_iterations) so boundary ties match PFI/ALE bit-for-bit.
    """
    if not model_prob_lists:
        raise ValueError("compute_paired_ensemble_mean requires at least one model probability list.")
    n_iters = len(model_prob_lists[0])
    if n_iters == 0:
        raise ValueError("compute_paired_ensemble_mean requires at least one iteration.")
    for idx, probs in enumerate(model_prob_lists):
        if len(probs) != n_iters:
            raise ValueError(
                f"Mismatched iteration count for model {idx}: {len(probs)} != {n_iters}"
            )
    first = np.asarray(model_prob_lists[0][0], dtype=np.float64)
    total = np.zeros(first.shape, dtype=np.float64)
    for it_idx in range(n_iters):
        pair_sum = np.zeros(first.shape, dtype=np.float64)
        for probs in model_prob_lists:
            pair_sum += np.asarray(probs[it_idx], dtype=np.float64)
        total += pair_sum
    return total / float(len(model_prob_lists) * n_iters)


def refine_broad_for_subtyping(x):
    """Convert standardized subtypes to broad lineages."""
    s = str(x).strip()
    if s in ["na", "Unknown"]:
        return s
    if s in ["CD8T", "Th", "Tfh", "Treg", "Tpr", "CD4_CTL"]:
        return "T cells"
    if s in ["B cell", "Plasma cell"]:
        return "B cells"
    if s in ["NK cell"]:
        return "NK cells"
    if s in ["Stromal", "FDC"]:
        return "Stromal cells"
    return "Myeloid cells"


def map_broad(x):
    """Convert raw source labels directly to broad lineages."""
    return refine_broad_for_subtyping(map_subtype(x))


def stratified_sample(X, y, n_samples_per_class, random_state=42):
    """Perform stratified sampling for class-balanced training."""
    rng = np.random.default_rng(random_state)
    unique_y = np.unique(y)
    indices = []
    for cls in unique_y:
        cls_indices = np.where(y == cls)[0]
        if len(cls_indices) == 0:
            continue
        replace = len(cls_indices) < n_samples_per_class
        s_idx = rng.choice(cls_indices, n_samples_per_class, replace=replace)
        indices.extend(s_idx)
    return np.array(indices)


def dynamic_stratified_sample(X, y_enc, max_cells_per_class=50_000, random_state=42):
    """Sample up to max_cells_per_class observations per class without replacement."""
    rng = np.random.default_rng(random_state)
    unique_classes, counts = np.unique(y_enc, return_counts=True)
    sampled_indices = []
    if len(unique_classes) == 0:
        return np.array([])
    for cls, count in zip(unique_classes, counts):
        target = min(count, max_cells_per_class)
        cls_idx = np.where(y_enc == cls)[0]
        sampled_indices.extend(rng.choice(cls_idx, target, replace=False))
    return np.array(sampled_indices)


def get_color(cell_type):
    return CELL_COLORS.get(str(cell_type).strip(), "#AAAAAA")


def get_color_list(cell_type_series):
    return [get_color(ct) for ct in cell_type_series]


def knn_lineage_guard(winner, orig, cell_expr=None, marker_col_idx=None):
    """Marker-aware KNN guardrail preventing spillover-driven lineage switches."""
    orig_s, winner_s = str(orig).strip(), str(winner).strip()
    if orig_s in ("Unknown", "na") or winner_s in ("Unknown", "na"):
        return True
    orig_g, win_g = _LINEAGE_GROUP.get(orig_s, "X"), _LINEAGE_GROUP.get(winner_s, "Y")
    if orig_g == win_g:
        return True
    if cell_expr is not None and marker_col_idx is not None:
        m_name = _LINEAGE_MARKERS.get(orig_g)
        if m_name in marker_col_idx:
            if float(cell_expr[marker_col_idx[m_name]]) > SPILLOVER_MARKER_THRESH:
                return False
            return True
    return False


def spawn_mlp(
    X_train,
    y_train,
    X_test,
    n_classes,
    model_output_path=None,
    random_seed=42,
):
    """Isolate PyTorch MLP training/prediction in a sibling subprocess."""
    script_path = Path(__file__).resolve().parent / "codex_mlp_worker.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"MLP worker script not found: {script_path.name}")
    with tempfile.TemporaryDirectory(prefix="mlp_subproc_") as tmp_dir:
        in_file = Path(tmp_dir) / "mlp_in.npz"
        out_file = Path(tmp_dir) / "mlp_out.npy"
        np.savez(in_file, X_train=X_train, y_train=y_train, X_test=X_test)
        model_arg = "__NONE__"
        if model_output_path is not None:
            model_path = Path(model_output_path)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model_arg = os.fspath(model_path)
        command = [
            sys.executable,
            os.fspath(script_path),
            "--mode",
            "train",
            os.fspath(in_file),
            os.fspath(out_file),
            str(int(n_classes)),
            model_arg,
            str(int(random_seed)),
        ]
        subprocess.run(command, check=True)
        preds = np.load(out_file)
    return preds


def spawn_mlp_predict_batched(
    X_train,
    y_train,
    X_pred_full,
    n_classes,
    chunk_size=None,
    model_output_path=None,
    random_seed=42,
):
    """Wrap MLP spawn; internal worker handles batched evaluation."""
    return spawn_mlp(
        X_train,
        y_train,
        X_pred_full,
        n_classes,
        model_output_path=model_output_path,
        random_seed=random_seed,
    )


def rename_tissue_samples(obs_df):
    """Convert Run_Tissue_name to compact Disease{patient}_{sample:02d} format."""
    obs_df = obs_df.copy()
    new_names = obs_df["Run_Tissue_name"].copy()

    disease_abbr = {}
    for d in obs_df["Disease"].unique():
        d_str = str(d).strip()
        if "DLBCL" in d_str:
            disease_abbr[d] = "DLBCL"
        elif "FL" in d_str:
            disease_abbr[d] = "FL"
        elif "MZL" in d_str:
            disease_abbr[d] = "MZL"
        elif "MCL" in d_str:
            disease_abbr[d] = "MCL"
        elif "rLN" in d_str or "RLN" in d_str or "LN" in d_str:
            disease_abbr[d] = "rLN"
        else:
            disease_abbr[d] = d_str[:4]

    for disease in obs_df["Disease"].unique():
        abbr = disease_abbr[disease]
        d_mask = obs_df["Disease"] == disease
        patients = obs_df.loc[d_mask, "PatientID"].unique()
        patient_num = {pid: idx + 1 for idx, pid in enumerate(sorted(patients))}

        for pid in patients:
            p_mask = d_mask & (obs_df["PatientID"] == pid)
            tissues = obs_df.loc[p_mask, "Run_Tissue_name"].unique()
            for sample_idx, tissue in enumerate(sorted(tissues), 1):
                t_mask = obs_df["Run_Tissue_name"] == tissue
                new_name = f"{abbr}{patient_num[pid]}_{sample_idx:02d}"
                new_names[t_mask] = new_name

    obs_df["Run_Tissue_name"] = new_names
    obs_df["Disease"] = obs_df["Disease"].map(disease_abbr)
    return obs_df


def record_feature_importance(log_dict, model_name, feature_names, importance_values):
    """Record per-iteration feature importance dictionary."""
    record = {name: float(val) for name, val in zip(feature_names, importance_values)}
    log_dict[model_name].append(record)


def summarize_feature_importance(log_dict, feature_names, top_n=10):
    """Summarize top-N feature selection frequency across iterations."""
    summary = {}
    for model_name, records in log_dict.items():
        if not records:
            continue
        top_counts = defaultdict(int)
        for rec in records:
            sorted_features = sorted(rec.items(), key=lambda x: abs(x[1]), reverse=True)
            for fname, _ in sorted_features[:top_n]:
                top_counts[fname] += 1
        summary[model_name] = sorted(top_counts.items(), key=lambda x: x[1], reverse=True)
    return summary


def bh_fdr(p_values):
    """Apply Benjamini-Hochberg FDR correction, preserving NaNs as NaNs."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    if valid.sum() == 0:
        return q
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    n = len(ranked)
    q_ranked = ranked * n / np.arange(1, n + 1)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q_valid = np.empty_like(q_ranked)
    q_valid[order] = q_ranked
    q[valid] = q_valid
    return q


def sig_from_q(q, alpha=0.05):
    """Convert FDR q-values to significance labels."""
    if not np.isfinite(q):
        return "ns"
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < alpha:
        return "*"
    return "ns"


def print_status(msg):
    """Print status message with optional CuPy VRAM usage."""
    if cp is not None:
        used_mem = cp.get_default_memory_pool().used_bytes() / (1024**2)
        print(f"  [LOG] {msg} | CuPy VRAM: {used_mem:.1f} MB", flush=True)
    else:
        print(f"  [LOG] {msg}", flush=True)


# ── Frozen ensemble serialization and inference (flat filenames) ────────────
TRANSFER_FORMAT_VERSION = "1.0"
PIPELINE_VERSION = "1.0"
PIPELINE_MINOR_VERSION = "mv1"
TRANSFER_MODEL_KEYS = ("RF", "XGB", "ENet", "MLP")


def _json_value(value: Any) -> Any:
    """Convert NumPy/Pandas values to JSON-serializable primitive types."""
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Index)):
        return [_json_value(v) for v in list(value)]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NA:
        return None
    return value


def _write_json_atomic(path: os.PathLike[str] | str, payload: Mapping[str, Any]) -> None:
    """Save JSON atomically to avoid leaving a corrupt manifest after interruption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(_json_value(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp_path, path)


def _read_json(path: os.PathLike[str] | str, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def safe_stage_name(value: str) -> str:
    """Convert a lineage or stage name to a safe flat filename prefix."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return cleaned.strip("_") or "unnamed"


def stage_key_for(stage: str, lineage: str | None = None) -> str:
    """Return the canonical flat stage prefix (broad, B_cells, T_cells, ...)."""
    if stage == "broad":
        return "broad"
    if stage == "subtype":
        if not lineage:
            raise ValueError("The subtype stage requires a lineage.")
        return safe_stage_name(lineage)
    return safe_stage_name(stage)


def stage_manifest_path(model_dir: os.PathLike[str] | str, stage_key: str) -> Path:
    return Path(model_dir) / f"{safe_stage_name(stage_key)}__model_manifest.json"


def iteration_artifact_path(
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    iteration: int,
    artifact: str,
) -> Path:
    return Path(model_dir) / f"{safe_stage_name(stage_key)}__iter_{int(iteration):03d}__{artifact}"


def prepare_transfer_stage(
    model_dir: os.PathLike[str] | str,
    *,
    stage: str,
    feature_names: Sequence[str],
    classes: Sequence[str],
    expected_iterations: int,
    final_combo: str | None = None,
    lineage: str | None = None,
    overwrite: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, str]:
    """Prepare a frozen-model stage manifest using flat basenames."""
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    key = stage_key_for(stage, lineage)
    manifest_path = stage_manifest_path(root, key)

    if not overwrite:
        existing = [manifest_path] if manifest_path.exists() else []
        existing.extend(sorted(root.glob(f"{key}__iter_*")))
        if existing:
            raise FileExistsError(
                f"Frozen model artifact(s) already exist for {key}: {existing[0].name}. "
                "Pass --overwrite to replace them."
            )
    else:
        for stale in sorted(root.glob(f"{key}__iter_*")):
            stale.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)

    manifest = {
        "format_version": TRANSFER_FORMAT_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_minor_version": PIPELINE_MINOR_VERSION,
        "stage": stage,
        "stage_key": key,
        "lineage": lineage,
        "selected_combo": final_combo,
        "selected_iterations": None,
        "model_keys": list(TRANSFER_MODEL_KEYS),
        "expected_iterations": int(expected_iterations),
        "feature_names": [str(x) for x in feature_names],
        "classes": [str(x) for x in classes],
        "preprocessing": "iteration-specific sklearn.preprocessing.StandardScaler",
        "probability_rule": (
            "Collect predict_proba for each iteration of the selected model combination, then "
            "take the arithmetic mean with equal weights across models and iterations"
        ),
        "available_iterations": {},
        "all_model_complete_iterations": [],
        "status": "training",
        "metadata": dict(metadata or {}),
    }
    _write_json_atomic(manifest_path, manifest)
    return root, key


def save_iteration_scaler(
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    iteration: int,
    scaler: Any,
    *,
    random_seed: int,
    train_n: int,
    validation_n: int,
    train_patient_n: int | None = None,
    validation_patient_n: int | None = None,
) -> Path:
    """Save the iteration-specific scaler and split metadata."""
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    scaler_path = iteration_artifact_path(root, stage_key, iteration, "scaler.joblib")
    meta_path = iteration_artifact_path(root, stage_key, iteration, "iteration.json")
    joblib.dump(scaler, scaler_path)
    _write_json_atomic(
        meta_path,
        {
            "stage_key": safe_stage_name(stage_key),
            "iteration": int(iteration),
            "random_seed": int(random_seed),
            "train_n": int(train_n),
            "validation_n": int(validation_n),
            "train_patient_n": train_patient_n,
            "validation_patient_n": validation_patient_n,
            "files": {"scaler": scaler_path.name},
            "saved_models": [],
        },
    )
    return scaler_path


def _register_iteration_file(
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    iteration: int,
    model_key: str,
    model_path: os.PathLike[str] | str,
) -> None:
    meta_path = iteration_artifact_path(model_dir, stage_key, iteration, "iteration.json")
    meta = _read_json(meta_path, default={})
    files = dict(meta.get("files", {}))
    files[str(model_key).lower()] = Path(model_path).name
    saved_models = list(meta.get("saved_models", []))
    if model_key not in saved_models:
        saved_models.append(model_key)
    meta["files"] = files
    meta["saved_models"] = saved_models
    _write_json_atomic(meta_path, meta)


def save_xgb_iteration(
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    iteration: int,
    model: Any,
) -> Path:
    """Save XGBoost in native JSON format."""
    out_path = iteration_artifact_path(model_dir, stage_key, iteration, "xgb_model.json")
    model.save_model(str(out_path))
    _register_iteration_file(model_dir, stage_key, iteration, "XGB", out_path)
    return out_path


def save_joblib_model_iteration(
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    iteration: int,
    model_key: str,
    model: Any,
) -> Path:
    """Save an RF or ENet model using joblib."""
    key_upper = str(model_key).upper()
    if key_upper not in {"RF", "ENET"}:
        raise ValueError(f"Not a joblib save target: {model_key}")
    artifact = "rf_model.joblib" if key_upper == "RF" else "enet_model.joblib"
    out_path = iteration_artifact_path(model_dir, stage_key, iteration, artifact)
    joblib.dump(model, out_path)
    _register_iteration_file(
        model_dir,
        stage_key,
        iteration,
        "RF" if key_upper == "RF" else "ENet",
        out_path,
    )
    return out_path


def mlp_iteration_path(
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    iteration: int,
) -> Path:
    """Return the flat .pt path written directly by the MLP subprocess."""
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    return iteration_artifact_path(root, stage_key, iteration, "mlp_model.pt")


def register_mlp_iteration(
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    iteration: int,
    model_path: os.PathLike[str] | str,
) -> None:
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"MLP model package was not created: {model_path.name}")
    _register_iteration_file(model_dir, stage_key, iteration, "MLP", model_path)


def finalize_transfer_stage(
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    n_iter: int | None = None,
    registered_iterations: Sequence[int] | None = None,
    *,
    selected_iterations: int | None = None,
    selected_combo: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify registered flat iteration files against 1..n_iter and update the manifest."""
    root = Path(model_dir)
    key = safe_stage_name(stage_key)
    manifest_path = stage_manifest_path(root, key)
    manifest = _read_json(manifest_path)
    if not manifest:
        raise FileNotFoundError(f"Transfer manifest not found: {manifest_path.name}")

    expected_n = (
        int(n_iter)
        if n_iter is not None
        else int(manifest.get("expected_iterations", 0))
    )
    expected_all = set(range(1, expected_n + 1)) if expected_n > 0 else set()

    if registered_iterations is not None:
        reg_list = [int(i) for i in registered_iterations]
        if len(reg_list) != len(set(reg_list)):
            raise ValueError(
                f"Duplicate entries in registered_iterations for {key}: {reg_list}"
            )
        out_of_range = sorted(set(reg_list) - expected_all)
        if out_of_range:
            raise ValueError(
                f"Out-of-range iterations in registered_iterations for {key}: "
                f"{out_of_range} (expected 1..{expected_n})"
            )
        target_iters = sorted(set(reg_list))
        reg_complete = expected_n > 0 and set(reg_list) == expected_all
    else:
        target_iters = list(range(1, expected_n + 1))
        reg_complete = expected_n > 0

    available = {k: [] for k in TRANSFER_MODEL_KEYS}
    scaler_iterations: list[int] = []
    for iteration in target_iters:
        meta_file = iteration_artifact_path(root, key, iteration, "iteration.json")
        if not meta_file.is_file():
            continue
        meta = _read_json(meta_file, default={})
        saved_models = set(meta.get("saved_models", []))
        if iteration_artifact_path(root, key, iteration, "scaler.joblib").is_file():
            scaler_iterations.append(iteration)
        if "XGB" in saved_models and iteration_artifact_path(root, key, iteration, "xgb_model.json").is_file():
            available["XGB"].append(iteration)
        if "RF" in saved_models and iteration_artifact_path(root, key, iteration, "rf_model.joblib").is_file():
            available["RF"].append(iteration)
        if "ENet" in saved_models and iteration_artifact_path(root, key, iteration, "enet_model.joblib").is_file():
            available["ENet"].append(iteration)
        if "MLP" in saved_models and iteration_artifact_path(root, key, iteration, "mlp_model.pt").is_file():
            available["MLP"].append(iteration)

    complete_set = set(scaler_iterations)
    for model_key in TRANSFER_MODEL_KEYS:
        complete_set &= set(available[model_key])
    complete = sorted(complete_set)
    manifest["expected_iterations"] = expected_n
    manifest["available_iterations"] = available
    manifest["scaler_iterations"] = sorted(scaler_iterations)
    manifest["all_model_complete_iterations"] = complete
    manifest["status"] = (
        "complete"
        if reg_complete and expected_n > 0 and set(complete) == expected_all
        else "partial"
    )
    if selected_combo is not None:
        manifest["selected_combo"] = selected_combo
    if selected_iterations is not None:
        manifest["selected_iterations"] = int(selected_iterations)
    if extra_metadata:
        merged = dict(manifest.get("metadata", {}))
        merged.update(dict(extra_metadata))
        manifest["metadata"] = merged
    _write_json_atomic(manifest_path, manifest)
    return manifest


def set_transfer_selection(
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    combo: str,
    selected_iterations: int,
) -> dict[str, Any]:
    """Record the selected model combination and iteration count in the manifest."""
    root = Path(model_dir)
    key = safe_stage_name(stage_key)
    manifest_path = stage_manifest_path(root, key)
    manifest = _read_json(manifest_path)
    if not manifest:
        raise FileNotFoundError(f"Transfer manifest not found: {manifest_path.name}")
    model_keys = [part.strip() for part in str(combo).split("+") if part.strip()]
    invalid = [k for k in model_keys if k not in TRANSFER_MODEL_KEYS]
    if not model_keys or invalid:
        raise ValueError(f"Unsupported model combination: {combo}; invalid={invalid}")

    available = manifest.get("available_iterations", {})
    scaler_iterations = set(manifest.get("scaler_iterations", []))
    selected_model_iterations = {
        model_key: [
            int(i) for i in available.get(model_key, [])
            if int(i) in scaler_iterations
        ][: int(selected_iterations)]
        for model_key in model_keys
    }
    manifest["selected_combo"] = "+".join(model_keys)
    manifest["selected_iterations"] = int(selected_iterations)
    manifest["selected_model_iterations"] = selected_model_iterations
    _write_json_atomic(manifest_path, manifest)
    return manifest


def align_feature_matrix(
    X: pd.DataFrame | np.ndarray,
    expected_feature_names: Sequence[str],
    feature_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Strictly align a matrix to the training feature order."""
    expected = [str(x) for x in expected_feature_names]
    if isinstance(X, pd.DataFrame):
        duplicated = X.columns[X.columns.duplicated()].astype(str).tolist()
        if duplicated:
            raise ValueError(f"Duplicate feature columns: {duplicated}")
        missing = [name for name in expected if name not in X.columns]
        if missing:
            raise KeyError(f"Features required for CODEX inference are missing: {missing}")
        return np.ascontiguousarray(X.loc[:, expected].to_numpy(dtype=np.float32))

    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError(f"X must be a two-dimensional matrix: shape={array.shape}")
    if feature_names is None:
        if array.shape[1] != len(expected):
            raise ValueError(
                f"Column count mismatch for matrix without feature_names: "
                f"received={array.shape[1]}, expected={len(expected)}"
            )
        return np.ascontiguousarray(array, dtype=np.float32)

    provided = [str(x) for x in feature_names]
    lookup = {name: idx for idx, name in enumerate(provided)}
    missing = [name for name in expected if name not in lookup]
    if missing:
        raise KeyError(f"Features required for CODEX inference are missing: {missing}")
    return np.ascontiguousarray(array[:, [lookup[name] for name in expected]], dtype=np.float32)


def _align_probability_columns(
    probs: np.ndarray,
    model_classes: Iterable[int] | None,
    n_classes: int,
) -> np.ndarray:
    probs = np.asarray(probs)
    if probs.ndim == 1 and n_classes == 2:
        probs = np.column_stack([1.0 - probs, probs])
    cls_arr = None if model_classes is None else np.asarray(list(model_classes), dtype=int)
    if probs.shape[1] == n_classes and (
        cls_arr is None
        or (len(cls_arr) == n_classes and np.array_equal(cls_arr, np.arange(n_classes)))
    ):
        return probs.astype(np.float32, copy=False)
    aligned = np.zeros((probs.shape[0], n_classes), dtype=np.float32)
    if cls_arr is None:
        aligned[:, : min(probs.shape[1], n_classes)] = probs[:, :n_classes]
        return aligned
    for src_idx, cls_idx in enumerate(cls_arr):
        if src_idx < probs.shape[1] and 0 <= cls_idx < n_classes:
            aligned[:, cls_idx] = probs[:, src_idx]
    return aligned


def _load_torch_package(path: Path, device: Any) -> dict[str, Any]:
    import torch as _torch
    try:
        return _torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return _torch.load(path, map_location=device)


def _predict_mlp_once(
    model_path: Path,
    X_scaled: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    package = None
    model = None
    batch = None
    probs: list[np.ndarray] = []
    try:
        if str(SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPT_DIR))
        from codex_mlp_worker import SimpleMLP

        package = _load_torch_package(model_path, device)
        model = SimpleMLP(
            input_dim=int(package["input_dim"]),
            n_classes=int(package["n_classes"]),
            hidden_dims=package.get("hidden_dims", [256, 128]),
            dropout_rate=float(package.get("dropout_rate", 0.5)),
        ).to(device)
        model.load_state_dict(package["state_dict"])
        model.eval()

        with torch.inference_mode():
            for start in range(0, X_scaled.shape[0], batch_size):
                batch = torch.as_tensor(
                    X_scaled[start : start + batch_size],
                    dtype=torch.float32,
                    device=device,
                )
                probs.append(torch.softmax(model(batch), dim=1).cpu().numpy())
        return np.concatenate(probs, axis=0)
    finally:
        batch = None
        model = None
        package = None
        probs.clear()
        if device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def _is_cuda_runtime_failure(exc: RuntimeError) -> bool:
    message = str(exc).upper()
    return any(token in message for token in ("CUDA", "CUBLAS", "CUDNN"))


def _predict_mlp(
    model_path: Path,
    X_scaled: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, torch.device]:
    """Apply a saved MLP package and retry on CPU if CUDA fails."""
    try:
        return (
            _predict_mlp_once(
                model_path,
                X_scaled,
                device=device,
                batch_size=batch_size,
            ),
            device,
        )
    except RuntimeError as exc:
        if device.type != "cuda" or not _is_cuda_runtime_failure(exc):
            raise
        warnings.warn(
            f"CUDA inference failed for saved frozen MLP; retrying on CPU: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        cpu_device = torch.device("cpu")
        return (
            _predict_mlp_once(
                model_path,
                X_scaled,
                device=cpu_device,
                batch_size=batch_size,
            ),
            cpu_device,
        )


def predict_frozen_stage(
    X: pd.DataFrame | np.ndarray,
    model_dir: os.PathLike[str] | str,
    stage_key: str,
    *,
    feature_names: Sequence[str] | None = None,
    n_iterations: int | None = None,
    combo: str | None = None,
    batch_size: int = 8192,
    device: str = "auto",
    show_progress: bool = True,
) -> dict[str, Any]:
    """Apply a saved frozen ensemble stage without retraining."""
    root = Path(model_dir)
    key = safe_stage_name(stage_key)
    manifest = _read_json(stage_manifest_path(root, key))
    if not manifest:
        raise FileNotFoundError(f"Transfer manifest not found: {stage_manifest_path(root, key).name}")

    expected_features = manifest["feature_names"]
    classes = np.asarray(manifest["classes"], dtype=object)
    X_aligned = align_feature_matrix(X, expected_features, feature_names)

    chosen_combo = combo or manifest.get("selected_combo")
    if not chosen_combo:
        raise ValueError(f"No model combination specified for stage {key}")
    model_keys = [part.strip() for part in str(chosen_combo).split("+") if part.strip()]
    invalid = [k for k in model_keys if k not in TRANSFER_MODEL_KEYS]
    if invalid:
        raise ValueError(f"Unsupported model keys: {invalid}")

    target_iters = int(n_iterations or manifest.get("selected_iterations") or manifest.get("expected_iterations", 0))
    if target_iters <= 0:
        raise ValueError(f"Invalid iteration count: {target_iters}")

    torch_device = None
    if "MLP" in model_keys:
        import torch as _torch

        if device == "auto":
            torch_device = _torch.device("cuda" if _torch.cuda.is_available() else "cpu")
        else:
            torch_device = _torch.device(device)

    n_cells = X_aligned.shape[0]
    n_classes = len(classes)
    model_sums = {k: np.zeros((n_cells, n_classes), dtype=np.float64) for k in model_keys}
    model_counts = {k: 0 for k in model_keys}

    available = manifest.get("available_iterations", {})
    scaler_iters = set(manifest.get("scaler_iterations", []))
    selected_by_model = {
        k: [int(i) for i in available.get(k, []) if int(i) in scaler_iters][:target_iters]
        for k in model_keys
    }
    all_iters = sorted({i for iters in selected_by_model.values() for i in iters})
    iterator = tqdm(all_iters, desc=f"Frozen {key}", disable=not show_progress)

    for iteration in iterator:
        scaler = joblib.load(iteration_artifact_path(root, key, iteration, "scaler.joblib"))
        X_scaled = np.ascontiguousarray(scaler.transform(X_aligned), dtype=np.float32)

        for mk in model_keys:
            if iteration not in selected_by_model[mk]:
                continue
            if mk == "XGB":
                model = xgb.XGBClassifier()
                model.load_model(str(iteration_artifact_path(root, key, iteration, "xgb_model.json")))
                probs = _align_probability_columns(
                    model.predict_proba(X_scaled),
                    getattr(model, "classes_", None),
                    n_classes,
                )
            elif mk == "RF":
                model = joblib.load(iteration_artifact_path(root, key, iteration, "rf_model.joblib"))
                probs = _align_probability_columns(
                    model.predict_proba(X_scaled),
                    getattr(model, "classes_", None),
                    n_classes,
                )
            elif mk == "ENet":
                model = joblib.load(iteration_artifact_path(root, key, iteration, "enet_model.joblib"))
                probs = _align_probability_columns(
                    model.predict_proba(X_scaled),
                    getattr(model, "classes_", None),
                    n_classes,
                )
            elif mk == "MLP":
                mlp_path = iteration_artifact_path(root, key, iteration, "mlp_model.pt")
                raw_probs, torch_device = _predict_mlp(
                    mlp_path,
                    X_scaled,
                    device=torch_device,
                    batch_size=batch_size,
                )
                probs = _align_probability_columns(raw_probs, None, n_classes)
            else:
                raise ValueError(f"Unsupported model key: {mk}")

            model_sums[mk] += probs
            model_counts[mk] += 1

    missing_models = [mk for mk in model_keys if model_counts[mk] == 0]
    if missing_models:
        raise RuntimeError(
            f"No valid frozen iterations evaluated for model(s) {missing_models} in stage {key}"
        )
    model_means = {
        mk: (model_sums[mk] / model_counts[mk]).astype(np.float32)
        for mk in model_keys
    }
    ensemble_probs = np.mean([model_means[mk] for mk in model_keys], axis=0).astype(np.float32)
    pred_idx = np.argmax(ensemble_probs, axis=1)
    return {
        "stage_key": key,
        "combo": "+".join(model_keys),
        "classes": classes,
        "probabilities": ensemble_probs,
        "predictions": classes[pred_idx],
        "confidence": np.max(ensemble_probs, axis=1).astype(np.float32),
        "model_probabilities": model_means,
        "model_counts": model_counts,
    }


__all__ = [name for name in globals() if not name.startswith("_")]
