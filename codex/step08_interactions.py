#!/usr/bin/env python3
"""CODEX Step 08: Receptor-ligand spatial proximity enrichment and T-cell score correlation.

Inputs:
  - OUTPUT_DIR/mv1_step06.h5ad (default pipeline chaining; or --input <path>)

Outputs:
  - OUTPUT_DIR/MV1_Step081_RL_Interaction_LongForm.csv
  - OUTPUT_DIR/MV1_Step081_RL_Interaction_Summary.csv
  - OUTPUT_DIR/MV1_Step082_Activation_Exhaustion_Correlation_ByTcellType.csv
  - OUTPUT_DIR/Step08_Tissue_Cell_Counts.csv

Usage:
  OUTPUT_DIR=./outputs python codex/step08_interactions.py [--n-perm 1000] [--allow-cpu] [--overwrite]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from codex_common import get_io_dirs

# ── Configuration ────────────────────────────────────────────────────────────

STEP08_FDR_ALPHA = 0.05
STEP08_N_PERM_DEFAULT = 1000
STEP08_MIN_NEIGHBOR_PAIRS_DEFAULT = 5
STEP08_RANDOM_SEED_DEFAULT = 42
STEP08_T_CELL_LABEL_ORDER = ["CD4_CTL", "CD8T", "Tfh", "Th", "Tpr", "Treg"]
STEP08_EXACT_DLBCL_TISSUES = (
    "DLBCL1_01",
    "DLBCL1_02",
    "DLBCL2_01",
    "DLBCL2_02",
    "DLBCL3_01",
    "DLBCL3_02",
    "DLBCL4_01",
    "DLBCL4_02",
)

# 49 allowed directed cell-pair combinations across 4 ligand-receptor axes
RL_PAIRS = [
    {
        "name": "CXCL13 → CXCR5",
        "ligand": "CXCL13",
        "receptor": "CXCR5",
        "description": "Follicular positioning-compatible spatial context",
        "bio_senders": ["Tfh", "FDC"],
        "bio_receivers": ["B cell", "Tfh"],
    },
    {
        "name": "HLA-DR → LAG3",
        "ligand": "HLA-DR",
        "receptor": "LAG3",
        "description": "LAG3–MHC-II interaction-compatible spatial context",
        "bio_senders": ["B cell", "DC", "Macrophage", "FDC"],
        "bio_receivers": ["CD8T", "Tfh", "Th", "Treg", "CD4_CTL", "Tpr"],
    },
    {
        "name": "CD34 → CD62L",
        "ligand": "CD34",
        "receptor": "CD62L",
        "description": "HEV-like vascular homing-compatible spatial context",
        "bio_senders": ["Stromal"],
        "bio_receivers": ["CD8T", "Tfh", "Th", "Treg", "CD4_CTL", "Tpr", "NK cell"],
    },
    {
        "name": "PDPN → CD44",
        "ligand": "PDPN",
        "receptor": "CD44",
        "description": "Non-canonical stromal/membrane organization co-context",
        "bio_senders": ["Stromal", "FDC"],
        "bio_receivers": ["B cell", "CD8T", "Tfh", "Th", "Treg", "CD4_CTL", "Tpr"],
    },
]

STEP08_OUTPUT_FILES = {
    "rl_longform": "MV1_Step081_RL_Interaction_LongForm.csv",
    "rl_summary": "MV1_Step081_RL_Interaction_Summary.csv",
    "score_correlation": "MV1_Step082_Activation_Exhaustion_Correlation_ByTcellType.csv",
    "tissue_cell_counts": "Step08_Tissue_Cell_Counts.csv",
}


def _bh_fdr(p_values) -> np.ndarray:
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
    q_ranked = np.clip(q_ranked, 0, 1)
    q_valid = np.empty_like(q_ranked)
    q_valid[order] = q_ranked
    q[valid] = q_valid
    return q


def _fdr_matrix(pvalue_matrix, valid_mask) -> np.ndarray:
    """Apply BH-FDR correction only to valid_mask entries in a 2D p-value matrix."""
    q_matrix = np.full(np.asarray(pvalue_matrix).shape, np.nan, dtype=float)
    if np.any(valid_mask):
        q_matrix[valid_mask] = _bh_fdr(np.asarray(pvalue_matrix)[valid_mask])
    return q_matrix


def _extract_marker_frame(
    source_adata: ad.AnnData, obs_names, markers: list[str], prefer_raw: bool = False
) -> pd.DataFrame:
    matrix_source = (
        source_adata.raw
        if prefer_raw and source_adata.raw is not None
        else source_adata
    )
    mat = matrix_source[obs_names, markers].X
    if sp.issparse(mat):
        arr = mat.toarray()
    elif hasattr(mat, "todense"):
        arr = np.asarray(mat.todense())
    else:
        arr = np.asarray(mat)
    return pd.DataFrame(
        arr.astype(np.float32, copy=False), index=obs_names, columns=markers
    )


def _safe_corr(x, y, method: str) -> tuple[float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    x_valid = np.asarray(x[valid], dtype=float)
    y_valid = np.asarray(y[valid], dtype=float)
    if len(x_valid) < 3 or np.unique(x_valid).size < 2 or np.unique(y_valid).size < 2:
        return np.nan, np.nan
    try:
        if method == "pearson":
            r, p = stats.pearsonr(x_valid, y_valid)
        else:
            r, p = stats.spearmanr(x_valid, y_valid)
        return float(r), float(p)
    except Exception:
        return np.nan, np.nan


def _init_backend(allow_cpu: bool):
    try:
        import cupy as cp  # type: ignore

        _probe = cp.asarray([1, 2], dtype=cp.int32)
        _ = int(_probe[cp.asarray([0], dtype=cp.int64)].sum())
        return True, cp, cp
    except Exception as exc:
        if not allow_cpu:
            raise RuntimeError(
                "[Step 08] GPU (CuPy) is required by default to match the canonical "
                "permutation RNG path; pass --allow-cpu to explicitly enable CPU execution "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        return False, np, None


def run_step08(
    adata: ad.AnnData,
    *,
    n_perm: int = STEP08_N_PERM_DEFAULT,
    min_neighbor_pairs: int = STEP08_MIN_NEIGHBOR_PAIRS_DEFAULT,
    random_seed: int = STEP08_RANDOM_SEED_DEFAULT,
    allow_cpu: bool = False,
    enforce_exact_8_tissues: bool = True,
    include_tpr: bool = True,
    drop_all_t: bool = True,
) -> dict[str, pd.DataFrame]:
    """Run Step 08-1 R-L permutation enrichment and Step 08-2 score correlations."""
    if int(n_perm) < 1:
        raise ValueError(f"[Step 08] n_perm must be >= 1, got {n_perm}")
    required_cols = [
        "Disease",
        "Run_Tissue_name",
        "Niche_Label",
        "Dist_to_Pos",
        "Dist_to_Neg",
        "Activation_Score",
        "Exhaustion_Score",
    ]
    missing = [c for c in required_cols if c not in adata.obs.columns]
    if missing:
        raise KeyError(
            f"[Step 08] Required obs columns missing: {missing}. Run codex/step06_distances.py first."
        )

    coord_um_per_unit = float(adata.uns.get("STEP06_COORD_UM_PER_UNIT", 0.37744))
    if not np.isfinite(coord_um_per_unit) or coord_um_per_unit <= 0:
        raise ValueError(
            f"[Step 08] Invalid coordinate-to-um conversion: {coord_um_per_unit}"
        )

    gpu_active, xp, cp_mod = _init_backend(allow_cpu=allow_cpu)

    # ── Step 08-1: Marker-constrained spatial R-L proximity enrichment ───────
    valid_pairs = [
        p
        for p in RL_PAIRS
        if p["ligand"] in adata.var_names and p["receptor"] in adata.var_names
    ]

    disease_series = adata.obs["Disease"].astype(str)
    tissue_series_all = adata.obs["Run_Tissue_name"].astype(str)
    dlbcl_mask = disease_series.str.contains("DLBCL", na=False)
    if enforce_exact_8_tissues:
        dlbcl_mask &= tissue_series_all.isin(STEP08_EXACT_DLBCL_TISSUES)

    obs_082 = adata.obs.loc[dlbcl_mask].copy()
    x_col = next((c for c in ["X_centroid", "CenterX", "X", "x"] if c in obs_082.columns), None)
    y_col = next((c for c in ["Y_centroid", "CenterY", "Y", "y"] if c in obs_082.columns), None)
    if x_col is None or y_col is None:
        raise KeyError("[Step 08-1] Spatial X/Y centroid columns not found.")

    obs_082[x_col] = pd.to_numeric(obs_082[x_col], errors="coerce")
    obs_082[y_col] = pd.to_numeric(obs_082[y_col], errors="coerce")
    valid_obs_mask = (
        obs_082[[x_col, y_col, "Run_Tissue_name", "Niche_Label"]].notna().all(axis=1)
    )
    obs_082 = obs_082.loc[valid_obs_mask].copy()
    obs_082["Niche_Label"] = obs_082["Niche_Label"].astype(str)
    obs_082["Run_Tissue_name"] = obs_082["Run_Tissue_name"].astype(str)
    if len(obs_082) == 0:
        raise ValueError("[Step 08-1] No valid DLBCL cells are available.")

    observed_tissues = tuple(sorted(obs_082["Run_Tissue_name"].unique()))
    if enforce_exact_8_tissues:
        expected_tissues = tuple(sorted(STEP08_EXACT_DLBCL_TISSUES))
        if observed_tissues != expected_tissues:
            raise RuntimeError(
                "[Step 08-1] full-run tissue contract mismatch: "
                f"observed={observed_tissues}, expected={expected_tissues}"
            )
    rl_tissue_counts = (
        obs_082["Run_Tissue_name"].value_counts().sort_index().astype(int).to_dict()
    )

    long_cols = [
        "R-L Axis",
        "Ligand",
        "Receptor",
        "Description",
        "Sender",
        "Receiver",
        "N_neighbor_pairs",
        "Expected_neighbor_pairs",
        "Neighbor_Log2_Enrichment",
        "Neighbor_Zscore",
        "Neighbor_P-value",
        "Neighbor_Q-value (BH-FDR)",
        "Observed_LR_Score",
        "Null_Mean_LR_Score",
        "LR_Log2_Enrichment",
        "LR_Zscore",
        "P-value",
        "Q-value (BH-FDR)",
        "Significant_Enriched",
        "Permutation_Strategy",
        "Interaction_Radius_um",
        "N_PERM",
    ]
    summary_cols = [
        "R-L Axis",
        "Ligand",
        "Receptor",
        "Sender",
        "Receiver",
        "N_neighbor_pairs",
        "Expected_neighbor_pairs",
        "Neighbor_Log2_Enrichment",
        "Observed_LR_Score",
        "Null_Mean_LR_Score",
        "LR_Log2_Enrichment",
        "LR_Zscore",
        "P-value",
        "Q-value (BH-FDR)",
        "NegLog10_P_value",
        "NegLog10_Q_value",
    ]

    rl_long_rows: list[dict[str, Any]] = []
    if valid_pairs:
        all_rl_markers = sorted(
            set([p["ligand"] for p in valid_pairs] + [p["receptor"] for p in valid_pairs])
        )
        expr_rl = _extract_marker_frame(adata, obs_082.index, all_rl_markers, prefer_raw=False)
        if adata.raw is not None:
            try:
                expr_raw = _extract_marker_frame(
                    adata, obs_082.index, all_rl_markers, prefer_raw=True
                )
            except Exception:
                expr_raw = expr_rl.copy()
        else:
            expr_raw = expr_rl.copy()
        expr_signal = expr_raw.clip(lower=0)

        cell_types = sorted(obs_082["Niche_Label"].unique())
        n_types = len(cell_types)
        ct_to_int = {ct: i for i, ct in enumerate(cell_types)}
        labels_int_original = obs_082["Niche_Label"].map(ct_to_int).to_numpy(dtype=np.int32)

        interact_r = float(adata.uns.get("INTERACT_CUTOFF", 50))
        interact_r_coord_units = interact_r / coord_um_per_unit
        eps = 1e-9

        tissue_labels = obs_082["Run_Tissue_name"].to_numpy()
        tissues_order = np.array(pd.unique(obs_082["Run_Tissue_name"]))
        coords_all = obs_082[[x_col, y_col]].to_numpy(dtype=np.float32)

        neighbor_pairs = []
        tissue_pos_groups = []
        for tissue in tissues_order:
            tissue_pos = np.flatnonzero(tissue_labels == tissue)
            if len(tissue_pos) > 1:
                tissue_pos_groups.append(tissue_pos)
            if len(tissue_pos) < 10:
                continue
            coords = coords_all[tissue_pos]
            tree = cKDTree(coords)
            pairs = tree.query_pairs(r=interact_r_coord_units, output_type="ndarray")
            if len(pairs) == 0:
                continue
            pos_pairs = np.column_stack([tissue_pos[pairs[:, 0]], tissue_pos[pairs[:, 1]]])
            neighbor_pairs.append(pos_pairs.astype(np.int64, copy=False))

        if neighbor_pairs:
            all_neighbor_pairs = np.concatenate(neighbor_pairs, axis=0)
            all_neighbor_pairs_bi = np.concatenate(
                [all_neighbor_pairs, all_neighbor_pairs[:, ::-1]], axis=0
            )
            sender_pos = xp.asarray(all_neighbor_pairs_bi[:, 0], dtype=xp.int64)
            receiver_pos = xp.asarray(all_neighbor_pairs_bi[:, 1], dtype=xp.int64)
            labels_int_xp = xp.asarray(labels_int_original, dtype=xp.int32)
            expr_arrays = {
                m: xp.asarray(expr_signal[m].to_numpy(dtype=np.float32), dtype=xp.float32)
                for m in all_rl_markers
            }
            flat_size = n_types * n_types

            def _to_numpy(arr):
                return cp_mod.asnumpy(arr) if gpu_active else np.asarray(arr)

            tissue_label_blocks_xp = []
            if gpu_active:
                for pos in tissue_pos_groups:
                    if len(pos) <= 1:
                        continue
                    pos_xp = cp_mod.asarray(pos, dtype=cp_mod.int64)
                    tissue_label_blocks_xp.append((pos_xp, labels_int_xp[pos_xp]))

            def _make_tissue_stratified_labels_cpu(perm_idx: int, pair_idx: int):
                rng = np.random.default_rng(random_seed + pair_idx * 100_003 + perm_idx)
                shuffled = labels_int_original.copy()
                for pos in tissue_pos_groups:
                    shuffled[pos] = rng.permutation(shuffled[pos])
                return shuffled

            def _make_tissue_stratified_labels_xp(perm_idx: int, pair_idx: int):
                if gpu_active and tissue_label_blocks_xp:
                    cp_mod.random.seed(random_seed + pair_idx * 100_003 + perm_idx)
                    shuffled_xp = labels_int_xp.copy()
                    for pos_xp, labels_block_xp in tissue_label_blocks_xp:
                        shuffled_xp[pos_xp] = labels_block_xp[
                            cp_mod.random.permutation(labels_block_xp.size)
                        ]
                    return shuffled_xp
                return xp.asarray(
                    _make_tissue_stratified_labels_cpu(perm_idx, pair_idx),
                    dtype=xp.int32,
                )

            def compute_scores_vectorized(label_arr, lig_marker: str, rec_marker: str):
                s_types = label_arr[sender_pos]
                r_types = label_arr[receiver_pos]
                flat_idx = s_types * n_types + r_types

                lig_vals = expr_arrays[lig_marker][sender_pos]
                rec_vals = expr_arrays[rec_marker][receiver_pos]
                product_vals = lig_vals * rec_vals

                count_flat = xp.bincount(flat_idx, minlength=flat_size).astype(xp.float32)
                product_sum_flat = xp.bincount(
                    flat_idx, weights=product_vals, minlength=flat_size
                ).astype(xp.float32)

                counts = count_flat.reshape(n_types, n_types)
                product_sums = product_sum_flat.reshape(n_types, n_types)
                valid = counts >= min_neighbor_pairs
                scores = xp.where(valid, product_sums / xp.maximum(counts, 1), 0.0)
                return scores, counts

            for pair_idx, pair in enumerate(valid_pairs):
                lig_m, rec_m = pair["ligand"], pair["receptor"]
                observed, observed_counts = compute_scores_vectorized(
                    labels_int_xp, lig_m, rec_m
                )
                perm_scores = xp.zeros((n_perm, n_types, n_types), dtype=xp.float32)
                perm_counts = xp.zeros((n_perm, n_types, n_types), dtype=xp.float32)

                for k in range(n_perm):
                    shuffled_xp = _make_tissue_stratified_labels_xp(k, pair_idx)
                    score_k, count_k = compute_scores_vectorized(shuffled_xp, lig_m, rec_m)
                    perm_scores[k] = score_k
                    perm_counts[k] = count_k

                observed_np = _to_numpy(observed).astype(float)
                observed_counts_np = _to_numpy(observed_counts).astype(float)
                perm_np = _to_numpy(perm_scores).astype(float)
                perm_counts_np = _to_numpy(perm_counts).astype(float)

                null_mean = perm_np.mean(axis=0)
                null_sd = perm_np.std(axis=0, ddof=1)
                null_count_mean = perm_counts_np.mean(axis=0)
                null_count_sd = perm_counts_np.std(axis=0, ddof=1)

                lr_zscore = np.divide(
                    observed_np - null_mean,
                    null_sd,
                    out=np.full_like(observed_np, np.nan, dtype=float),
                    where=null_sd > 0,
                )
                count_zscore = np.divide(
                    observed_counts_np - null_count_mean,
                    null_count_sd,
                    out=np.full_like(observed_counts_np, np.nan, dtype=float),
                    where=null_count_sd > 0,
                )
                lr_log2_enrichment = np.log2((observed_np + eps) / (null_mean + eps))
                count_log2_enrichment = np.log2(
                    (observed_counts_np + eps) / (null_count_mean + eps)
                )

                score_pvalues = np.full((n_types, n_types), np.nan, dtype=float)
                count_pvalues = np.full((n_types, n_types), np.nan, dtype=float)
                bio_s = set(pair.get("bio_senders", cell_types))
                bio_r = set(pair.get("bio_receivers", cell_types))
                bio_mask = np.zeros((n_types, n_types), dtype=bool)
                testable_mask = np.zeros((n_types, n_types), dtype=bool)

                for i, ct_s in enumerate(cell_types):
                    for j, ct_r in enumerate(cell_types):
                        if ct_s not in bio_s or ct_r not in bio_r:
                            continue
                        bio_mask[i, j] = True
                        if observed_counts_np[i, j] < min_neighbor_pairs:
                            continue
                        testable_mask[i, j] = True
                        score_pvalues[i, j] = (
                            np.sum(perm_np[:, i, j] >= observed_np[i, j]) + 1
                        ) / (n_perm + 1)
                        count_pvalues[i, j] = (
                            np.sum(perm_counts_np[:, i, j] >= observed_counts_np[i, j]) + 1
                        ) / (n_perm + 1)

                qvalues = _fdr_matrix(
                    score_pvalues, testable_mask & np.isfinite(score_pvalues)
                )
                count_qvalues = _fdr_matrix(
                    count_pvalues, testable_mask & np.isfinite(count_pvalues)
                )

                if gpu_active:
                    cp_mod.get_default_memory_pool().free_all_blocks()

                for i, ct_s in enumerate(cell_types):
                    for j, ct_r in enumerate(cell_types):
                        if not bio_mask[i, j]:
                            continue
                        qv = qvalues[i, j]
                        lr_log2 = lr_log2_enrichment[i, j]
                        significant = bool(
                            np.isfinite(qv) and qv < STEP08_FDR_ALPHA and lr_log2 > 0
                        )
                        rl_long_rows.append(
                            {
                                "R-L Axis": pair["name"],
                                "Ligand": lig_m,
                                "Receptor": rec_m,
                                "Description": pair["description"],
                                "Sender": ct_s,
                                "Receiver": ct_r,
                                "N_neighbor_pairs": int(observed_counts_np[i, j]),
                                "Expected_neighbor_pairs": float(null_count_mean[i, j]),
                                "Neighbor_Log2_Enrichment": float(
                                    count_log2_enrichment[i, j]
                                ),
                                "Neighbor_Zscore": float(count_zscore[i, j])
                                if np.isfinite(count_zscore[i, j])
                                else np.nan,
                                "Neighbor_P-value": float(count_pvalues[i, j])
                                if np.isfinite(count_pvalues[i, j])
                                else np.nan,
                                "Neighbor_Q-value (BH-FDR)": float(count_qvalues[i, j])
                                if np.isfinite(count_qvalues[i, j])
                                else np.nan,
                                "Observed_LR_Score": float(observed_np[i, j]),
                                "Null_Mean_LR_Score": float(null_mean[i, j]),
                                "LR_Log2_Enrichment": float(lr_log2),
                                "LR_Zscore": float(lr_zscore[i, j])
                                if np.isfinite(lr_zscore[i, j])
                                else np.nan,
                                "P-value": float(score_pvalues[i, j])
                                if np.isfinite(score_pvalues[i, j])
                                else np.nan,
                                "Q-value (BH-FDR)": float(qv)
                                if np.isfinite(qv)
                                else np.nan,
                                "Significant_Enriched": significant,
                                "Permutation_Strategy": "label shuffle within Run_Tissue_name",
                                "Interaction_Radius_um": interact_r,
                                "N_PERM": n_perm,
                            }
                        )

    rl_long_df = pd.DataFrame(rl_long_rows, columns=long_cols)
    for p_col, out_col in [
        ("P-value", "NegLog10_P_value"),
        ("Q-value (BH-FDR)", "NegLog10_Q_value"),
    ]:
        p_vals = pd.to_numeric(rl_long_df[p_col], errors="coerce")
        safe_p = p_vals.clip(lower=np.finfo(float).tiny, upper=1.0)
        rl_long_df[out_col] = -np.log10(safe_p)

    if len(rl_long_df) > 0:
        rl_summary_df = (
            rl_long_df.loc[rl_long_df["Significant_Enriched"], summary_cols]
            .sort_values(["Q-value (BH-FDR)", "LR_Zscore"], ascending=[True, False])
            .reset_index(drop=True)
        )
    else:
        rl_summary_df = pd.DataFrame(columns=summary_cols)

    # ── Step 08-2: Activation/Exhaustion score correlation by T-cell subtype ─
    analysis_labels = list(STEP08_T_CELL_LABEL_ORDER)
    if not include_tpr and "Tpr" in analysis_labels:
        analysis_labels.remove("Tpr")

    t_mask = (
        disease_series.str.contains("DLBCL", na=False)
        & adata.obs["Niche_Label"].astype(str).isin(analysis_labels)
    )
    if enforce_exact_8_tissues:
        t_mask &= tissue_series_all.isin(STEP08_EXACT_DLBCL_TISSUES)
    if t_mask.sum() == 0:
        raise ValueError("[Step 08-2] No target T-cell data were found.")

    score_pair_df = adata.obs.loc[
        t_mask, ["Niche_Label", "Run_Tissue_name", "Activation_Score", "Exhaustion_Score"]
    ].copy()
    score_pair_df["T_Subset"] = score_pair_df["Niche_Label"].astype(str)
    score_pair_df["Run_Tissue_name"] = score_pair_df["Run_Tissue_name"].astype(str)
    score_pair_df["Activation_Score"] = pd.to_numeric(
        score_pair_df["Activation_Score"], errors="coerce"
    )
    score_pair_df["Exhaustion_Score"] = pd.to_numeric(
        score_pair_df["Exhaustion_Score"], errors="coerce"
    )
    score_pair_df = score_pair_df.dropna(
        subset=["Activation_Score", "Exhaustion_Score"]
    ).copy()
    if len(score_pair_df) == 0:
        raise ValueError(
            "[Step 08-2] No T cells have valid Activation_Score and Exhaustion_Score."
        )

    if enforce_exact_8_tissues:
        score_tissues = tuple(sorted(score_pair_df["Run_Tissue_name"].unique()))
        expected_tissues = tuple(sorted(STEP08_EXACT_DLBCL_TISSUES))
        if score_tissues != expected_tissues:
            raise RuntimeError(
                "[Step 08-2] exact tissue contract mismatch: "
                f"observed={score_tissues}, expected={expected_tissues}"
            )
    score_labels = tuple(sorted(score_pair_df["T_Subset"].unique()))
    expected_labels = tuple(sorted(analysis_labels))
    if score_labels != expected_labels:
        raise RuntimeError(
            "[Step 08-2] exact T-cell label contract mismatch: "
            f"observed={score_labels}, expected={expected_labels}"
        )

    score_tissue_counts = (
        score_pair_df["Run_Tissue_name"].value_counts().sort_index().astype(int).to_dict()
    )

    observed_t = set(score_pair_df["T_Subset"].astype(str))
    ordered_labels = [lbl for lbl in STEP08_T_CELL_LABEL_ORDER if lbl in observed_t]
    ordered_labels.extend(sorted(observed_t.difference(ordered_labels)))
    corr_groups = [
        (lbl, score_pair_df.loc[score_pair_df["T_Subset"].astype(str).eq(lbl)])
        for lbl in ordered_labels
    ]
    if not drop_all_t:
        corr_groups.insert(0, ("All_T_cells", score_pair_df))

    corr_rows = []
    for label, df_corr in corr_groups:
        pr, pp = _safe_corr(
            df_corr["Activation_Score"].to_numpy(),
            df_corr["Exhaustion_Score"].to_numpy(),
            method="pearson",
        )
        sr, sp_val = _safe_corr(
            df_corr["Activation_Score"].to_numpy(),
            df_corr["Exhaustion_Score"].to_numpy(),
            method="spearman",
        )
        corr_rows.append(
            {
                "T_Subset": label,
                "N_cells": int(len(df_corr)),
                "Pearson_r": pr,
                "Pearson_p": pp,
                "Spearman_rho": sr,
                "Spearman_p": sp_val,
            }
        )
    corr_df = pd.DataFrame(corr_rows)
    corr_df["Pearson_q_BH_FDR"] = _bh_fdr(corr_df["Pearson_p"].to_numpy())
    corr_df["Spearman_q_BH_FDR"] = _bh_fdr(corr_df["Spearman_p"].to_numpy())

    # Tissue cell counts table
    tissues_for_table = (
        list(STEP08_EXACT_DLBCL_TISSUES)
        if enforce_exact_8_tissues
        else sorted(set(rl_tissue_counts) | set(score_tissue_counts))
    )
    count_rows = []
    for branch, counts_map in [
        ("R-L proximity cohort", rl_tissue_counts),
        ("Activation/exhaustion score cohort", score_tissue_counts),
    ]:
        for tissue in tissues_for_table:
            count_rows.append(
                {
                    "Branch": branch,
                    "Run_Tissue_name": tissue,
                    "N_cells": int(counts_map.get(tissue, 0)),
                }
            )
    tissue_counts_df = pd.DataFrame(count_rows)

    return {
        "rl_longform": rl_long_df,
        "rl_summary": rl_summary_df,
        "score_correlation": corr_df,
        "tissue_cell_counts": tissue_counts_df,
    }


def _check_no_overwrite(output_dir: Path, filenames: list[str], overwrite: bool) -> None:
    if overwrite:
        return
    existing = [name for name in filenames if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(
            f"[Step 08] Refusing to overwrite existing outputs without --overwrite: {existing}"
        )


# ── CLI Entrypoint ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input Step 06 AnnData checkpoint (default: OUTPUT_DIR/mv1_step06.h5ad)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for Step 08 CSV tables (default: OUTPUT_DIR)",
    )
    parser.add_argument("--n-perm", type=int, default=STEP08_N_PERM_DEFAULT)
    parser.add_argument(
        "--min-neighbor-pairs", type=int, default=STEP08_MIN_NEIGHBOR_PAIRS_DEFAULT
    )
    parser.add_argument("--seed", type=int, default=STEP08_RANDOM_SEED_DEFAULT)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Explicitly allow CPU fallback when CuPy GPU is unavailable",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing target outputs in --output",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if int(args.n_perm) < 1:
        raise ValueError(f"[Step 08] --n-perm must be >= 1, got {args.n_perm}")

    _, default_out_dir = get_io_dirs(None, args.output)
    output_dir = default_out_dir.expanduser().resolve()
    if args.input is not None:
        raw_in = args.input.expanduser()
        input_path = raw_in.resolve() if raw_in.is_absolute() else (output_dir / raw_in).resolve()
    else:
        input_path = (output_dir / "mv1_step06.h5ad").resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"[Step 08] Required input checkpoint not found: {input_path.name}"
        )

    _check_no_overwrite(output_dir, list(STEP08_OUTPUT_FILES.values()), args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(str(input_path))
    results = run_step08(
        adata,
        n_perm=args.n_perm,
        min_neighbor_pairs=args.min_neighbor_pairs,
        random_seed=args.seed,
        allow_cpu=args.allow_cpu,
        enforce_exact_8_tissues=True,
    )
    for key, filename in STEP08_OUTPUT_FILES.items():
        results[key].to_csv(output_dir / filename, index=False)
        print(f"[Step 08] Saved {filename} ({len(results[key])} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
