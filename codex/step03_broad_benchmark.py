#!/usr/bin/env python3
"""CODEX Step 03: Held-out DLBCL broad-lineage benchmark.

Evaluates Leiden + GT-majority clustering, SC-Centroid (cosine similarity to
non-DLBCL reference centroids), all 15 ML ensemble combinations, and the
selected ML ensemble after spatial rescue on held-out DLBCL tissues.

Inputs:
  - OUTPUT_DIR/mv1_step02.h5ad
  - OUTPUT_DIR/mv1_models_broad.pkl

Outputs:
  - OUTPUT_DIR/mv1_step03.h5ad
  - OUTPUT_DIR/mv1_step03_benchmark_results.csv
  - OUTPUT_DIR/step03_{method_id}_counts.csv
  - OUTPUT_DIR/step03_{method_id}_row_norm.csv

Usage:
  OUTPUT_DIR=./outputs python codex/step03_broad_benchmark.py [--overwrite]
"""

from __future__ import annotations

import argparse
import gc
import sys
from itertools import combinations as _combs
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from tqdm.auto import tqdm

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from codex_common import MODEL_KEYS, cp, get_io_dirs, rsc

# ── Configuration ────────────────────────────────────────────────────────────


INCLUDE_SELECTED_BEFORE_RESCUE = False
INCLUDE_SELECTED_AFTER_RESCUE = True
USE_ML_LINEAGE_PURE_FOR_BEFORE_RESCUE = True
DROP_SELECTED_COMBO_DUPLICATE = True
ORDERED_CLASSES = ["B cells", "Myeloid cells", "NK cells", "Stromal cells", "T cells"]


def _clean_obs_string_step03(series):
    return series.astype("string").str.strip()


def make_exact_disease_mask_step03(adata_obj, disease_name):
    disease_clean = _clean_obs_string_step03(adata_obj.obs["Disease"])
    return disease_clean.eq(disease_name).fillna(False).to_numpy(dtype=bool)


def make_valid_label_mask_step03(values):
    label_clean = pd.Series(values).astype("string").str.strip()
    invalid_mask = (
        label_clean.isna()
        | label_clean.eq("")
        | label_clean.str.fullmatch(r"(unknown|na|nan)", case=False, na=False)
    )
    return (~invalid_mask).to_numpy(dtype=bool), label_clean


def _safe_filename(label):
    safe = str(label).replace("+", "plus").replace("/", "_").replace("\\", "_")
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in safe)
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_")[:120] or "model"


def run_step03(input_dir: Path, output_dir: Path, *, overwrite: bool = False) -> Path:
    """Run broad-lineage DLBCL benchmark (Leiden, SC-Centroid, 15 ML combos + Rescue)."""
    ckpt_step02 = output_dir / "mv1_step02.h5ad"
    models_step02 = output_dir / "mv1_models_broad.pkl"
    for req in (ckpt_step02, models_step02):
        if not req.is_file():
            raise FileNotFoundError(f"Required Step03 input not found: {req.name}")

    step02_model_data = joblib.load(models_step02)
    step02_manifest = step02_model_data.get("selection_manifest", {})
    target_combo = step02_model_data.get("target_combo") or step02_manifest.get("applied_combo")
    combo_names_eval = list(step02_model_data.get("combo_names", []))
    if not combo_names_eval:
        broad_combos_eval = []
        for r in range(1, len(MODEL_KEYS) + 1):
            for combo in _combs(MODEL_KEYS, r):
                broad_combos_eval.append(combo)
        combo_names_eval = ["+".join(c) for c in broad_combos_eval]

    expected_models = ["Leiden + GT-majority", "SC-Centroid"]
    if INCLUDE_SELECTED_BEFORE_RESCUE and target_combo and target_combo in combo_names_eval:
        expected_models.append(f"ML ({target_combo}) Before Rescue")
    if INCLUDE_SELECTED_AFTER_RESCUE:
        expected_models.append(
            f"ML ({target_combo}) + Rescue" if target_combo else "ML (Final) + Rescue"
        )
    for cn in combo_names_eval:
        if DROP_SELECTED_COMBO_DUPLICATE and target_combo and cn == target_combo and INCLUDE_SELECTED_BEFORE_RESCUE:
            continue
        m_name = f"ML ({cn})"
        if m_name not in expected_models:
            expected_models.append(m_name)

    step03_targets = ["mv1_step03.h5ad", "mv1_step03_benchmark_results.csv"]
    for m_name in expected_models:
        mid = _safe_filename(m_name)
        step03_targets.extend([f"step03_{mid}_counts.csv", f"step03_{mid}_row_norm.csv"])
    if not overwrite:
        existing = [name for name in step03_targets if (output_dir / name).exists()]
        if existing:
            raise FileExistsError(
                f"Step03 output already exists: {existing[0]}. Pass --overwrite to replace it."
            )

    if rsc is None or cp is None:
        raise RuntimeError(
            "Step03 requires RAPIDS (rapids_singlecell and cupy) for Leiden and SC-Centroid."
        )

    adata = sc.read_h5ad(ckpt_step02)
    required_cols = ["Disease", "GT_Lineage_Broad", "ML_Lineage_Raw"]
    missing_required = [c for c in required_cols if c not in adata.obs.columns]
    if missing_required:
        raise KeyError(f"Required Step03 obs columns are missing: {missing_required}")

    dlbcl_mask = make_exact_disease_mask_step03(adata, "DLBCL")
    valid_gt_mask, _ = make_valid_label_mask_step03(adata.obs["GT_Lineage_Broad"].values)
    adata_bench = adata[dlbcl_mask & valid_gt_mask].copy()

    missing_pred_cols = [
        f"Pred_ML_Lineage_{i}"
        for i in range(1, len(combo_names_eval) + 1)
        if f"Pred_ML_Lineage_{i}" not in adata_bench.obs.columns
    ]
    if missing_pred_cols:
        raise KeyError(f"Step02 combination prediction columns missing: {missing_pred_cols[:5]}")

    # Step 03-2: Leiden clustering + GT-majority mapping
    rsc.pp.pca(adata_bench, n_comps=30)
    rsc.pp.neighbors(adata_bench, n_neighbors=15, use_rep="X_pca")
    rsc.tl.leiden(adata_bench, resolution=1.0, key_added="leiden_default")

    y_true = adata_bench.obs["GT_Lineage_Broad"]
    cluster_map = {}
    for cluster in adata_bench.obs["leiden_default"].unique():
        subset_gt = adata_bench.obs.loc[
            adata_bench.obs["leiden_default"] == cluster, "GT_Lineage_Broad"
        ]
        cluster_map[cluster] = subset_gt.value_counts().idxmax()
    adata_bench.obs["Pred_Clustering"] = adata_bench.obs["leiden_default"].map(cluster_map).values

    # Step 03-3: SC-Centroid (non-DLBCL reference centroids, GPU cosine similarity)
    ref_mask_b = ~make_exact_disease_mask_step03(adata, "DLBCL")
    valid_ref_mask_b, _ = make_valid_label_mask_step03(adata.obs["GT_Lineage_Broad"].values)
    adata_ref_tmp = adata[ref_mask_b & valid_ref_mask_b]

    classes = sorted(adata_ref_tmp.obs["GT_Lineage_Broad"].unique())
    centroids = []
    for cls in classes:
        cls_data = adata_ref_tmp[adata_ref_tmp.obs["GT_Lineage_Broad"] == cls].X
        if hasattr(cls_data, "toarray"):
            centroids.append(np.array(cls_data.mean(axis=0)).flatten())
        else:
            centroids.append(np.mean(cls_data, axis=0))

    centroids = np.vstack(centroids).astype(np.float32)
    centroids_gpu = cp.array(centroids)
    norm_c = cp.linalg.norm(centroids_gpu, axis=1, keepdims=True)
    norm_c[norm_c == 0] = 1.0

    X_bench_raw = adata_bench.X.toarray() if hasattr(adata_bench.X, "toarray") else adata_bench.X
    n_total = X_bench_raw.shape[0]
    chunk_size = 200_000
    all_pred_indices = []
    for s in tqdm(range(0, n_total, chunk_size), desc="Centroid Prediction"):
        e = min(s + chunk_size, n_total)
        X_chunk_gpu = cp.array(X_bench_raw[s:e].astype(np.float32))
        norm_x = cp.linalg.norm(X_chunk_gpu, axis=1, keepdims=True)
        norm_x[norm_x == 0] = 1.0
        sim_chunk = (X_chunk_gpu @ centroids_gpu.T) / (norm_x @ norm_c.T)
        all_pred_indices.append(cp.argmax(sim_chunk, axis=1).get())
        del X_chunk_gpu, norm_x, sim_chunk
        cp.get_default_memory_pool().free_all_blocks()

    pred_idx_final = np.concatenate(all_pred_indices)
    adata_bench.obs["Pred_SC_Centroid"] = [classes[i] for i in pred_idx_final]
    del centroids_gpu, norm_c
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    # Step 03-4: Model evaluation & confusion matrices
    if step02_manifest:
        adata_bench.uns["step02_model_selection"] = step02_manifest

    models = {
        "Leiden + GT-majority": "Pred_Clustering",
        "SC-Centroid": "Pred_SC_Centroid",
    }
    target_before_name = None
    if INCLUDE_SELECTED_BEFORE_RESCUE and target_combo and target_combo in combo_names_eval:
        pred_target_col = f"Pred_ML_Lineage_{combo_names_eval.index(target_combo) + 1}"
        target_col = (
            "ML_Lineage_Pure"
            if USE_ML_LINEAGE_PURE_FOR_BEFORE_RESCUE and "ML_Lineage_Pure" in adata_bench.obs.columns
            else pred_target_col
        )
        target_before_name = f"ML ({target_combo}) Before Rescue"
        models[target_before_name] = target_col

    if INCLUDE_SELECTED_AFTER_RESCUE and "ML_Lineage_Raw" in adata_bench.obs.columns:
        rescued_name = f"ML ({target_combo}) + Rescue" if target_combo else "ML (Final) + Rescue"
        models[rescued_name] = "ML_Lineage_Raw"

    for i, cn in enumerate(combo_names_eval, 1):
        if DROP_SELECTED_COMBO_DUPLICATE and target_combo and cn == target_combo and target_before_name:
            continue
        model_name = f"ML ({cn})"
        if model_name not in models:
            models[model_name] = f"Pred_ML_Lineage_{i}"

    ordered_classes = [c for c in ORDERED_CLASSES if c in y_true.unique()]
    bench_results = []
    for name, col in models.items():
        if col not in adata_bench.obs.columns:
            continue
        y_pred = adata_bench.obs[col].astype(str)
        y_t = y_true.astype(str)
        existing = np.unique(y_t)
        bench_results.append(
            {
                "Model": name,
                "Column": col,
                "Balanced Acc": balanced_accuracy_score(y_t, y_pred),
                "Macro F1": f1_score(y_t, y_pred, average="macro", zero_division=0, labels=existing),
                "Weighted F1": f1_score(y_t, y_pred, average="weighted", zero_division=0),
                "Acc": accuracy_score(y_t, y_pred),
                "N": int(len(y_t)),
            }
        )

    df_bench = pd.DataFrame(bench_results)
    if not df_bench.empty:
        df_bench["Avg_Score"] = df_bench[["Balanced Acc", "Macro F1", "Weighted F1"]].mean(axis=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    df_bench.to_csv(output_dir / "mv1_step03_benchmark_results.csv", index=False)

    for _, row in df_bench.iterrows():
        model_name = row["Model"]
        col = row["Column"]
        if col not in adata_bench.obs.columns:
            continue
        y_t_str = y_true.astype(str)
        y_p_str = adata_bench.obs[col].astype(str)
        observed_pred = set(y_p_str.unique())
        extra_pred = sorted(observed_pred - set(ordered_classes))
        col_classes = (
            list(ordered_classes)
            + [c for c in ORDERED_CLASSES if c in extra_pred]
            + [c for c in extra_pred if c not in ORDERED_CLASSES]
        )
        cm_count = pd.crosstab(y_t_str, y_p_str)
        cm_count = cm_count.reindex(index=ordered_classes, columns=col_classes, fill_value=0)
        if int(cm_count.values.sum()) != int(len(y_t_str)):
            raise RuntimeError(
                f"[Step 03] Confusion matrix count mismatch for {model_name}: "
                f"sum={int(cm_count.values.sum())} != N={int(len(y_t_str))}"
            )
        cm_norm = cm_count.div(cm_count.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        method_id = _safe_filename(model_name)
        cm_count.to_csv(output_dir / f"step03_{method_id}_counts.csv")
        cm_norm.to_csv(output_dir / f"step03_{method_id}_row_norm.csv")

    out_h5ad = output_dir / "mv1_step03.h5ad"
    adata_bench.write_h5ad(out_h5ad)
    return out_h5ad


# ── CLI Entrypoint ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing outputs",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    in_dir, out_dir = get_io_dirs(args.input_dir, args.output_dir)
    out_path = run_step03(in_dir, out_dir, overwrite=args.overwrite)
    print(f"Step03 complete: {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
