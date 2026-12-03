#!/usr/bin/env python3
"""CODEX Step 06: Spatial immunology and functional T-B distance mapping.

Inputs:
  - OUTPUT_DIR/mv1_step04B_pan_cell.h5ad (default pipeline chaining; automatically populates Niche_Label)
  - Or an explicit AnnData checkpoint via --input <path>

Outputs:
  - OUTPUT_DIR/mv1_step06.h5ad
  - OUTPUT_DIR/MV1_Step06_Spatial_Immunology_Stats.csv
  - OUTPUT_DIR/MV1_Step06_Tissue_NearFar_Wilcoxon.csv
  - OUTPUT_DIR/MV1_Step065_HLADR_PairedDistance_By_TcellSubtype.csv
  - OUTPUT_DIR/MV1_Step065_PhenoImagerStyle_Distance_Summary.csv
  - OUTPUT_DIR/MV1_Step065_PhenoImagerStyle_NearestB_Stats.csv
  - OUTPUT_DIR/MV1_Step065C_NearestOnly_Tcell_To_Bstate_Assignment.csv
  - OUTPUT_DIR/MV1_Step065C_NearestOnly_Tcell_Composition_By_Bstate.csv
  - OUTPUT_DIR/step06_functional_distance_bins.csv
  - OUTPUT_DIR/step06_patient_nearest_composition.csv

Usage:
  OUTPUT_DIR=./outputs python codex/step06_distances.py [--input <path>] [--overwrite]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import (
    chi2_contingency,
    chisquare,
    fisher_exact,
    hypergeom,
    mannwhitneyu,
    wilcoxon,
    zscore,
)
from sklearn.mixture import GaussianMixture

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from codex_common import get_io_dirs

# ── Configuration ────────────────────────────────────────────────────────────

STEP06_HLA_DR_MARKER_CANDIDATES = ["HLA-DR", "HLA-DRA", "HLA-DRB1"]
STEP06_FDR_ALPHA = 0.05
STEP06_PHENOIMAGER_DISTANCE_CUTOFF_UM = 50.0
STEP06_COORD_UM_PER_UNIT = 0.37744
STEP06_PUBLIC_TIFF_DOWNSAMPLE_FACTOR = 2.0
STEP06_COORD_UNIT_SOURCE = (
    "annotation_x_y_original_stitched_pixel; "
    "20x_Keyence_PlanApo_inferred_0.37744um_per_pixel; "
    "public_tiff_downsample_factor_2"
)
STEP06_T_CELL_LABEL_ORDER = ["CD4_CTL", "CD8T", "Tfh", "Th", "Tpr", "Treg"]
STEP06_DLBCL_PATIENT_ORDER = ["DLBCL1", "DLBCL2", "DLBCL3", "DLBCL4"]
STEP06_B_CELL_LABEL_ORDER = ["B cell"]
STEP06_2D_DISTANCE_BINS_UM = [0, 20, 50, 100, 150, 200, 250]

STEP06_OUTPUT_FILES = {
    "checkpoint": "mv1_step06.h5ad",
    "spatial_stats": "MV1_Step06_Spatial_Immunology_Stats.csv",
    "tissue_near_far": "MV1_Step06_Tissue_NearFar_Wilcoxon.csv",
    "paired_distance": "MV1_Step065_HLADR_PairedDistance_By_TcellSubtype.csv",
    "distance_summary": "MV1_Step065_PhenoImagerStyle_Distance_Summary.csv",
    "nearest_b_stats": "MV1_Step065_PhenoImagerStyle_NearestB_Stats.csv",
    "nearest_only_assignment": "MV1_Step065C_NearestOnly_Tcell_To_Bstate_Assignment.csv",
    "nearest_only_composition": "MV1_Step065C_NearestOnly_Tcell_Composition_By_Bstate.csv",
    "functional_distance_bins": "step06_functional_distance_bins.csv",
    "patient_nearest_composition": "step06_patient_nearest_composition.csv",
}


def _ordered_existing_labels(observed_labels, preferred_order: list[str]) -> list[str]:
    observed_set = {str(label).strip() for label in observed_labels if pd.notna(label)}
    return [label for label in preferred_order if label in observed_set]


def _get_step06_b_cell_labels(observed_labels) -> list[str]:
    observed = [str(label).strip() for label in observed_labels if pd.notna(label)]
    ordered = _ordered_existing_labels(observed, STEP06_B_CELL_LABEL_ORDER)
    extra_b = sorted(
        [
            label
            for label in observed
            if label not in ordered
            and (label.startswith("B ") or label.startswith("B-"))
        ]
    )
    return ordered + extra_b


def _get_step06_t_cell_labels(observed_labels) -> list[str]:
    labels = _ordered_existing_labels(observed_labels, STEP06_T_CELL_LABEL_ORDER)
    if not labels:
        raise ValueError(
            "[Step 06] No evaluable T-cell subset labels are available. "
            f"Allowed labels: {STEP06_T_CELL_LABEL_ORDER}"
        )
    return labels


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


def _sig_from_q(q: float) -> str:
    if not np.isfinite(q):
        return "ns"
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < STEP06_FDR_ALPHA:
        return "*"
    return "ns"


def ensure_niche_label(adata: ad.AnnData) -> ad.AnnData:
    """Populate Niche_Label from Step 04B outputs when not already present."""
    if "Niche_Label" not in adata.obs.columns:
        required = ["ML_Subtype_Raw", "Modeling_Broad"]
        missing = [c for c in required if c not in adata.obs.columns]
        if missing:
            raise KeyError(
                f"[Step 06] Niche_Label missing and cannot be constructed without {missing}"
            )
        niche_label = adata.obs["ML_Subtype_Raw"].astype(str).copy()
        unknown_mask = niche_label.isin(["Unknown", "na"])
        niche_label[unknown_mask] = adata.obs["Modeling_Broad"][unknown_mask].astype(str)
        adata.obs["Niche_Label"] = niche_label
    return adata


def _step06_complete_pair_distance_frame(distance_source: pd.DataFrame) -> pd.DataFrame:
    """Retain finite, non-tied same-cell DR+/- distances when both are <=50 um."""
    paired = distance_source.copy()
    paired[["Dist_to_Pos", "Dist_to_Neg"]] = (
        paired[["Dist_to_Pos", "Dist_to_Neg"]]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    paired = paired[
        paired["Dist_to_Pos"].le(STEP06_PHENOIMAGER_DISTANCE_CUTOFF_UM)
        & paired["Dist_to_Neg"].le(STEP06_PHENOIMAGER_DISTANCE_CUTOFF_UM)
        & np.isfinite(paired["Dist_to_Pos"].to_numpy(dtype=float))
        & np.isfinite(paired["Dist_to_Neg"].to_numpy(dtype=float))
    ].copy()
    paired = paired[paired["Dist_to_Pos"].ne(paired["Dist_to_Neg"])].copy()
    if paired.empty:
        raise RuntimeError(
            "[Step 06] no non-tied T cells have finite HLA-DR+ and HLA-DR- "
            f"B-cell distances within {STEP06_PHENOIMAGER_DISTANCE_CUTOFF_UM:g} um"
        )
    return paired


def _compute_tissue_near_far_wilcoxon(
    dist_df: pd.DataFrame, plot_t_cell_labels: list[str]
) -> pd.DataFrame:
    """Tissue-level paired Wilcoxon + BH across 0-<20, 20-<50, >=50 um bins."""
    functional_scores = [
        score
        for score in ["Exhaustion_Score", "Activation_Score"]
        if score in dist_df.columns
    ]
    if not functional_scores:
        return pd.DataFrame(
            columns=["Score", "T_Subset", "Group_A", "Group_B", "Paired_tissues_n", "p", "q", "sig"]
        )

    nf = dist_df[
        ["T_Subset", "Run_Tissue_name", "Dist_to_Pos", "Dist_to_Neg"] + functional_scores
    ].copy()
    nf["Tissue"] = nf["Run_Tissue_name"].astype(str)
    nf["Nearest_B_Distance_um"] = nf[["Dist_to_Pos", "Dist_to_Neg"]].min(
        axis=1, skipna=True
    )
    nf = nf.dropna(subset=["Tissue", "Nearest_B_Distance_um"])
    distance_group_order = ["0–<20 µm", "20–<50 µm", "≥50 µm"]
    nf["Distance_Group"] = pd.cut(
        nf["Nearest_B_Distance_um"],
        bins=[0.0, 20.0, 50.0, np.inf],
        labels=distance_group_order,
        right=False,
        include_lowest=True,
    )
    nf = nf.dropna(subset=["Distance_Group"]).copy()
    nf["Distance_Group"] = pd.Categorical(
        nf["Distance_Group"], categories=distance_group_order, ordered=True
    )

    rows = []
    for score in functional_scores:
        for subtype in plot_t_cell_labels:
            sub_df = nf[nf["T_Subset"].eq(subtype)].dropna(subset=[score])
            tissue_summary = (
                sub_df.groupby(["Tissue", "Distance_Group"], observed=True)[score]
                .agg(Median="median", Cell_n="size")
                .reset_index()
            )
            tissue_summary = tissue_summary[tissue_summary["Cell_n"].ge(5)]
            summary_pivot = tissue_summary.pivot(
                index="Tissue", columns="Distance_Group", values="Median"
            )
            for group_a, group_b in combinations(distance_group_order, 2):
                if all(g in summary_pivot.columns for g in [group_a, group_b]):
                    paired = summary_pivot[[group_a, group_b]].dropna()
                else:
                    paired = pd.DataFrame()
                n_tissues = int(len(paired))
                if n_tissues >= 3 and np.any(
                    np.abs(
                        paired[group_a].to_numpy(dtype=float)
                        - paired[group_b].to_numpy(dtype=float)
                    )
                    > 0
                ):
                    try:
                        p_val = wilcoxon(
                            paired[group_a], paired[group_b], alternative="two-sided"
                        ).pvalue
                    except ValueError:
                        p_val = np.nan
                else:
                    p_val = np.nan
                rows.append(
                    {
                        "Score": score,
                        "T_Subset": subtype,
                        "Group_A": group_a,
                        "Group_B": group_b,
                        "Paired_tissues_n": n_tissues,
                        "p": p_val,
                    }
                )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["q"] = _bh_fdr(out["p"].to_numpy(dtype=float))
        out["sig"] = out["q"].map(_sig_from_q)
    return out


def run_step06(
    adata: ad.AnnData, *, from_step04b: bool = False
) -> tuple[ad.AnnData, dict[str, pd.DataFrame]]:
    """Run full Step 06 spatial immunology and functional T-B mapping."""
    _ = from_step04b
    if not adata.obs_names.is_unique:
        raise ValueError("[Step 06] adata.obs_names must be unique")
    adata = ensure_niche_label(adata)

    required_cols = ["Disease", "Run_Tissue_name", "Niche_Label", "X_centroid", "Y_centroid"]
    missing = [c for c in required_cols if c not in adata.obs.columns]
    if missing:
        raise KeyError(f"[Step 06] Missing required obs columns: {missing}")

    dlbcl_mask = adata.obs["Disease"].astype(str).str.contains("DLBCL", na=False)
    unique_labels = sorted(
        adata.obs.loc[dlbcl_mask, "Niche_Label"].dropna().astype(str).unique().tolist()
    )
    unique_labels = [lbl for lbl in unique_labels if lbl not in ["Unknown", "na"]]

    b_cell_labels = _get_step06_b_cell_labels(unique_labels)
    t_cell_labels = _get_step06_t_cell_labels(unique_labels)
    if not b_cell_labels:
        raise ValueError("[Step 06] No B-cell labels are available for the HLA-DR reference.")

    hla_dr_marker = next(
        (m for m in STEP06_HLA_DR_MARKER_CANDIDATES if m in adata.var_names), None
    )
    if hla_dr_marker is None:
        raise KeyError(
            f"[Step 06] Missing HLA-DR marker candidates: {STEP06_HLA_DR_MARKER_CANDIDATES}"
        )

    checkpoints = ["CD69", "PD1", "TIM3", "LAG3", "ICOS", "CD134", "CTLA4"]
    checkpoints = [m for m in checkpoints if m in adata.var_names]
    exh_valid = [m for m in ["PD1", "TIM3", "LAG3", "CTLA4"] if m in adata.var_names]
    act_valid = [m for m in ["CD69", "ICOS", "CD134"] if m in adata.var_names]
    if not exh_valid:
        raise ValueError(
            "[Step 06] Cannot compute Exhaustion_Score: none of ['PD1', 'TIM3', 'LAG3', 'CTLA4'] present in adata.var_names."
        )
    if not act_valid:
        raise ValueError(
            "[Step 06] Cannot compute Activation_Score: none of ['CD69', 'ICOS', 'CD134'] present in adata.var_names."
        )
    all_needed_markers = list(set(checkpoints + exh_valid + act_valid))

    # 1. GMM-based HLA-DR+/- B-cell classification (random_state=42)
    b_mask = dlbcl_mask & adata.obs["Niche_Label"].isin(b_cell_labels)
    b_idx = adata.obs[b_mask].index
    if len(b_idx) == 0:
        raise ValueError("[Step 06] No DLBCL B cells found for HLA-DR GMM classification.")

    if sp.issparse(adata.X):
        b_expr_vals = adata[b_idx, adata.var_names == hla_dr_marker].X.toarray().flatten()
    else:
        b_expr_vals = np.asarray(adata[b_idx, adata.var_names == hla_dr_marker].X).flatten()

    b_expr = pd.Series(b_expr_vals, index=b_idx)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=42)
    b_expr_reshaped = b_expr_vals.reshape(-1, 1)
    hladr_method = "gmm_2comp"
    pos_comp_idx: int | None = None
    gmm_means: list[float] = []
    try:
        gmm.fit(b_expr_reshaped)
        pred_labels = gmm.predict(b_expr_reshaped)
        means = gmm.means_.flatten()
        gmm_means = [float(means[0]), float(means[1])]
        pos_comp_idx = 1 if means[1] >= means[0] else 0
        hla_pos_idx = b_idx[pred_labels == pos_comp_idx]
        hla_neg_idx = b_idx[pred_labels != pos_comp_idx]
        if len(hla_pos_idx) > 0 and len(hla_neg_idx) > 0 and b_expr[hla_pos_idx].mean() < b_expr[hla_neg_idx].mean():
            hla_pos_idx, hla_neg_idx = hla_neg_idx, hla_pos_idx
            pos_comp_idx = 1 - pos_comp_idx
    except Exception:
        hladr_method = "zero_threshold_fallback"
        hla_pos_idx = b_idx[b_expr > 0.0]
        hla_neg_idx = b_idx[b_expr <= 0.0]

    hladr_state = pd.Series("Other", index=adata.obs.index, dtype=object)
    hladr_state.loc[hla_pos_idx] = "HLA-DR+ B cell"
    hladr_state.loc[hla_neg_idx] = "HLA-DR- B cell"
    adata.obs["HLADR_B_State"] = hladr_state.astype(str)
    adata.uns["step06_hladr_gmm"] = {
        "marker": str(hla_dr_marker),
        "method": hladr_method,
        "tie_break": "means[1] >= means[0] -> 1 else 0",
        "pos_component_idx": int(pos_comp_idx) if pos_comp_idx is not None else -1,
        "component_means": gmm_means,
        "n_hladr_pos": int(len(hla_pos_idx)),
        "n_hladr_neg": int(len(hla_neg_idx)),
    }

    cutoff_coord_units = STEP06_PHENOIMAGER_DISTANCE_CUTOFF_UM / STEP06_COORD_UM_PER_UNIT
    adata.uns["STEP06_COORD_UM_PER_UNIT"] = STEP06_COORD_UM_PER_UNIT
    adata.uns["STEP06_PUBLIC_TIFF_DOWNSAMPLE_FACTOR"] = STEP06_PUBLIC_TIFF_DOWNSAMPLE_FACTOR
    adata.uns["STEP06_COORD_UNIT_SOURCE"] = STEP06_COORD_UNIT_SOURCE
    adata.uns["STEP06_DISTANCE_UNIT"] = "um"
    adata.uns["STEP06_PHENOIMAGER_DISTANCE_CUTOFF_COORD_UNITS"] = cutoff_coord_units

    # 2. Per-tissue cKDTree distance calculations
    t_mask = dlbcl_mask & adata.obs["Niche_Label"].isin(t_cell_labels)
    dlbcl_tissues = adata.obs.loc[t_mask, "Run_Tissue_name"].unique()
    t_dists_list: list[pd.DataFrame] = []
    all_dists_list: list[np.ndarray] = []

    for tissue in dlbcl_tissues:
        ts_mask = adata.obs["Run_Tissue_name"] == tissue
        ts_idx = adata.obs[ts_mask].index
        b_p_coords = adata.obs.loc[
            hla_pos_idx.intersection(ts_idx), ["X_centroid", "Y_centroid"]
        ].values
        b_n_coords = adata.obs.loc[
            hla_neg_idx.intersection(ts_idx), ["X_centroid", "Y_centroid"]
        ].values
        t_cells_in_tissue = adata.obs.loc[t_mask & ts_mask].index
        t_coords = adata.obs.loc[t_cells_in_tissue, ["X_centroid", "Y_centroid"]].values
        all_cells_in_tissue = adata.obs.loc[ts_mask & dlbcl_mask].index
        all_coords = adata.obs.loc[all_cells_in_tissue, ["X_centroid", "Y_centroid"]].values

        if len(t_coords) == 0:
            continue
        if len(b_p_coords) > 0:
            tree_pos = cKDTree(b_p_coords)
            d_pos_coord, _ = tree_pos.query(t_coords)
            d_pos_all_coord, _ = tree_pos.query(all_coords)
            d_pos = d_pos_coord * STEP06_COORD_UM_PER_UNIT
            d_pos_all = d_pos_all_coord * STEP06_COORD_UM_PER_UNIT
        else:
            d_pos_coord = np.full(len(t_coords), np.nan)
            d_pos_all_coord = np.full(len(all_coords), np.nan)
            d_pos = np.full(len(t_coords), np.nan)
            d_pos_all = np.full(len(all_coords), np.nan)

        if len(b_n_coords) > 0:
            tree_neg = cKDTree(b_n_coords)
            d_neg_coord, _ = tree_neg.query(t_coords)
            d_neg_all_coord, _ = tree_neg.query(all_coords)
            d_neg = d_neg_coord * STEP06_COORD_UM_PER_UNIT
            d_neg_all = d_neg_all_coord * STEP06_COORD_UM_PER_UNIT
        else:
            d_neg_coord = np.full(len(t_coords), np.nan)
            d_neg_all_coord = np.full(len(all_coords), np.nan)
            d_neg = np.full(len(t_coords), np.nan)
            d_neg_all = np.full(len(all_coords), np.nan)

        t_dists_list.append(
            pd.DataFrame(
                {
                    "T_Subset": adata.obs.loc[t_cells_in_tissue, "Niche_Label"].values,
                    "Run_Tissue_name": adata.obs.loc[t_cells_in_tissue, "Run_Tissue_name"].values,
                    "Dist_to_Pos": d_pos,
                    "Dist_to_Neg": d_neg,
                    "Dist_to_Pos_coord": d_pos_coord,
                    "Dist_to_Neg_coord": d_neg_coord,
                },
                index=t_cells_in_tissue,
            )
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            all_dists_list.append(
                np.nanmin(np.column_stack([d_pos_all, d_neg_all]), axis=1)
            )

    if not t_dists_list:
        raise ValueError("[Step 06] No T-cell distance results were generated.")

    dist_df = pd.concat(t_dists_list)
    dist_df["T_Subset"] = dist_df["T_Subset"].astype(str).str.strip()
    dist_df = dist_df[dist_df["T_Subset"].isin(t_cell_labels)].copy()
    plot_t_cell_labels = [lbl for lbl in t_cell_labels if lbl in set(dist_df["T_Subset"])]
    t_idx = dist_df.index

    valid_markers = [m for m in all_needed_markers if m in adata.var_names]
    if sp.issparse(adata.X):
        t_expr = pd.DataFrame(
            adata[t_idx][:, valid_markers].X.toarray(), index=t_idx, columns=valid_markers
        )
    else:
        t_expr = pd.DataFrame(
            np.asarray(adata[t_idx][:, valid_markers].X), index=t_idx, columns=valid_markers
        )
    dist_df = pd.concat([dist_df, t_expr], axis=1)

    if len(exh_valid) > 0:
        dist_df["Exhaustion_Score"] = (
            dist_df[exh_valid].apply(zscore, nan_policy="omit").mean(axis=1)
        )
    if len(act_valid) > 0:
        dist_df["Activation_Score"] = (
            dist_df[act_valid].apply(zscore, nan_policy="omit").mean(axis=1)
        )

    new_scores = [s for s in ["Exhaustion_Score", "Activation_Score"] if s in dist_df.columns]
    gradient_markers = new_scores + checkpoints

    # Persist distances and scores in adata.obs for downstream Step 07 & Step 08
    for col in [
        "Dist_to_Pos",
        "Dist_to_Neg",
        "Dist_to_Pos_coord",
        "Dist_to_Neg_coord",
        "Exhaustion_Score",
        "Activation_Score",
    ]:
        if col in dist_df.columns:
            adata.obs.loc[dist_df.index, col] = dist_df[col]

    # 3. Exploratory proximity cutoff & Step 06 spatial immunology stats
    all_dists_array = np.concatenate(all_dists_list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t_dists_array = np.nanmin(dist_df[["Dist_to_Pos", "Dist_to_Neg"]].values, axis=1)

    test_radii = np.arange(10, 101, 5)
    valid_radii = []
    n_tot = np.sum(~np.isnan(all_dists_array))
    n_t = np.sum(~np.isnan(t_dists_array))
    for r in test_radii:
        k_tot = np.sum(all_dists_array <= r)
        k_obs = np.sum(t_dists_array <= r)
        if k_tot == 0 or k_obs == 0:
            continue
        if (1 - hypergeom.cdf(k_obs - 1, n_tot, k_tot, n_t)) < 0.05:
            valid_radii.append(r)

    interact_cutoff = int(max(valid_radii)) if valid_radii else 50
    adata.uns["INTERACT_CUTOFF"] = interact_cutoff

    pos_engaged = (
        dist_df[dist_df["Dist_to_Pos"] <= interact_cutoff]
        .groupby("T_Subset", observed=True)
        .size()
        .reindex(plot_t_cell_labels)
        .fillna(0)
    )
    neg_engaged = (
        dist_df[dist_df["Dist_to_Neg"] <= interact_cutoff]
        .groupby("T_Subset", observed=True)
        .size()
        .reindex(plot_t_cell_labels)
        .fillna(0)
    )
    global_pos_ratio = len(hla_pos_idx) / (len(hla_pos_idx) + len(hla_neg_idx))

    paired_dist_df = _step06_complete_pair_distance_frame(dist_df)
    stats_rows = []
    for t_sub in plot_t_cell_labels:
        d_sub = paired_dist_df[paired_dist_df["T_Subset"] == t_sub]
        p_cnt = pos_engaged.get(t_sub, 0)
        n_cnt = neg_engaged.get(t_sub, 0)
        tot_eng = p_cnt + n_cnt
        exp_p = tot_eng * global_pos_ratio
        exp_n = tot_eng * (1 - global_pos_ratio)
        lfc_p = np.log2((p_cnt + 0.5) / (exp_p + 0.5)) if tot_eng > 0 else 0
        lfc_n = np.log2((n_cnt + 0.5) / (exp_n + 0.5)) if tot_eng > 0 else 0
        p_chi = (
            chisquare([p_cnt, n_cnt], f_exp=[exp_p, exp_n])[1]
            if tot_eng > 5 and exp_p > 0 and exp_n > 0
            else np.nan
        )

        d_pos_v = d_sub["Dist_to_Pos"].to_numpy(dtype=float)
        d_neg_v = d_sub["Dist_to_Neg"].to_numpy(dtype=float)
        delta_v = d_pos_v - d_neg_v
        if len(d_sub) > 5 and np.any(delta_v != 0):
            try:
                p_paired = wilcoxon(
                    d_pos_v, d_neg_v, alternative="two-sided", zero_method="wilcox"
                ).pvalue
            except ValueError:
                p_paired = np.nan
        elif len(d_sub) > 5:
            p_paired = 1.0
        else:
            p_paired = np.nan
        stats_rows.append(
            {
                "T_Subset": t_sub,
                "DR_pos_engaged_n": int(p_cnt),
                "DR_neg_engaged_n": int(n_cnt),
                "Affinity_Log2FC_DRpos": float(lfc_p),
                "Affinity_Log2FC_DRneg": float(lfc_n),
                "Affinity_p (Chi2)": p_chi,
                "Paired_T_cells_within_50um_n": int(len(d_sub)),
                "Proximity_p (paired Wilcoxon)": p_paired,
            }
        )

    stats_df = pd.DataFrame(stats_rows)
    stats_df["Affinity_q (BH-FDR)"] = _bh_fdr(stats_df["Affinity_p (Chi2)"].values)
    stats_df["Proximity_q (BH-FDR)"] = _bh_fdr(
        stats_df["Proximity_p (paired Wilcoxon)"].values
    )

    # 4. Tissue-level Near/Far Wilcoxon + BH table
    tissue_near_far_df = _compute_tissue_near_far_wilcoxon(dist_df, plot_t_cell_labels)

    # 5. Distance-bin functional means (step06_functional_distance_bins.csv)
    bins = sorted(list(set(STEP06_2D_DISTANCE_BINS_UM + [float(interact_cutoff)])))
    bin_labels = [f"{bins[k]:g}-{bins[k + 1]:g}µm" for k in range(len(bins) - 1)]
    bin_midpoints = {
        lbl: (bins[k] + bins[k + 1]) / 2.0 for k, lbl in enumerate(bin_labels)
    }
    dist_df["Bin_Pos"] = pd.cut(dist_df["Dist_to_Pos"], bins=bins, labels=bin_labels)
    dist_df["Bin_Neg"] = pd.cut(dist_df["Dist_to_Neg"], bins=bins, labels=bin_labels)

    bin_rows: list[dict[str, Any]] = []
    for marker in gradient_markers:
        for b_state, bin_col in [
            ("HLA-DR+ B cell", "Bin_Pos"),
            ("HLA-DR- B cell", "Bin_Neg"),
        ]:
            grp = (
                dist_df.groupby(["T_Subset", bin_col], observed=True)[marker]
                .agg(["count", "mean", "median"])
                .reset_index()
            )
            for row in grp.itertuples(index=False):
                lbl = str(getattr(row, bin_col))
                bin_rows.append(
                    {
                        "Marker": marker,
                        "B_Cell_State": b_state,
                        "T_Subset": str(row.T_Subset),
                        "Distance_Bin": lbl,
                        "Bin_Midpoint_um": bin_midpoints.get(lbl, np.nan),
                        "Cell_n": int(row.count),
                        "Mean_Value": float(row.mean) if pd.notna(row.mean) else np.nan,
                        "Median_Value": float(row.median) if pd.notna(row.median) else np.nan,
                    }
                )
    functional_bins_df = pd.DataFrame(bin_rows)

    # 6. PhenoImager-style nearest-B-cell assignment (fixed 50 um cutoff, tie exclusion)
    nearest_b_cutoff = float(STEP06_PHENOIMAGER_DISTANCE_CUTOFF_UM)
    adata.uns["STEP06_PHENOIMAGER_DISTANCE_CUTOFF_UM"] = nearest_b_cutoff

    nearest_b_df = dist_df[["T_Subset", "Run_Tissue_name", "Dist_to_Pos", "Dist_to_Neg"]].copy()
    nearest_b_df["Distance_to_Nearest_B_HLA_DR_pos"] = nearest_b_df["Dist_to_Pos"]
    nearest_b_df["Distance_to_Nearest_B_HLA_DR_neg"] = nearest_b_df["Dist_to_Neg"]
    nearest_b_df["Distance_to_Nearest_B"] = nearest_b_df[
        ["Distance_to_Nearest_B_HLA_DR_pos", "Distance_to_Nearest_B_HLA_DR_neg"]
    ].min(axis=1, skipna=True)
    pos_dist = nearest_b_df["Dist_to_Pos"].to_numpy(dtype=float)
    neg_dist = nearest_b_df["Dist_to_Neg"].to_numpy(dtype=float)
    pos_finite = np.isfinite(pos_dist)
    neg_finite = np.isfinite(neg_dist)
    nearest_b_df["Distance_delta_HLA_DRpos_minus_DRneg_um"] = pos_dist - neg_dist

    exact_tie = pos_finite & neg_finite & (pos_dist == neg_dist)
    nearest_b_df["Nearest_B_Type"] = np.select(
        [
            exact_tie,
            ~exact_tie & pos_finite & (~neg_finite | (pos_dist < neg_dist)),
            ~exact_tie & neg_finite & (~pos_finite | (neg_dist < pos_dist)),
        ],
        ["Tie", "HLA-DR+ B Cell", "HLA-DR- B Cell"],
        default="Unavailable",
    )
    nearest_b_df["Nearest_B_Within_Cutoff"] = (
        nearest_b_df["Distance_to_Nearest_B"].notna()
        & np.isfinite(nearest_b_df["Distance_to_Nearest_B"])
        & (nearest_b_df["Distance_to_Nearest_B"] <= nearest_b_cutoff)
    )

    adata.obs["Distance_to_Nearest_B"] = np.nan
    adata.obs["Distance_to_Nearest_B_HLA_DR_pos"] = np.nan
    adata.obs["Distance_to_Nearest_B_HLA_DR_neg"] = np.nan
    adata.obs["Distance_delta_HLA_DRpos_minus_DRneg_um"] = np.nan
    adata.obs["Nearest_B_Type"] = "Not_T_cell"
    adata.obs["Nearest_B_Within_Cutoff"] = False
    adata.obs.loc[nearest_b_df.index, "Distance_to_Nearest_B"] = nearest_b_df["Distance_to_Nearest_B"]
    adata.obs.loc[nearest_b_df.index, "Distance_to_Nearest_B_HLA_DR_pos"] = nearest_b_df["Distance_to_Nearest_B_HLA_DR_pos"]
    adata.obs.loc[nearest_b_df.index, "Distance_to_Nearest_B_HLA_DR_neg"] = nearest_b_df["Distance_to_Nearest_B_HLA_DR_neg"]
    adata.obs.loc[nearest_b_df.index, "Distance_delta_HLA_DRpos_minus_DRneg_um"] = nearest_b_df["Distance_delta_HLA_DRpos_minus_DRneg_um"]
    adata.obs.loc[nearest_b_df.index, "Nearest_B_Type"] = nearest_b_df["Nearest_B_Type"]
    adata.obs.loc[nearest_b_df.index, "Nearest_B_Within_Cutoff"] = nearest_b_df["Nearest_B_Within_Cutoff"].astype(bool)

    near_t = nearest_b_df[
        nearest_b_df["Nearest_B_Within_Cutoff"]
        & nearest_b_df["Nearest_B_Type"].isin(["HLA-DR+ B Cell", "HLA-DR- B Cell"])
    ].copy()
    subtype_order = [s for s in t_cell_labels if s in nearest_b_df["T_Subset"].unique()]

    # Nearest-B stats & distance summary
    stats_rows_065 = []
    distance_summary_rows = []
    for t_sub in subtype_order:
        sub_all = nearest_b_df[nearest_b_df["T_Subset"] == t_sub]
        sub_near = near_t[near_t["T_Subset"] == t_sub]
        d_pos_nearest = sub_near.loc[
            sub_near["Nearest_B_Type"] == "HLA-DR+ B Cell", "Distance_to_Nearest_B"
        ].dropna()
        d_neg_nearest = sub_near.loc[
            sub_near["Nearest_B_Type"] == "HLA-DR- B Cell", "Distance_to_Nearest_B"
        ].dropna()
        p_mwu = (
            mannwhitneyu(d_pos_nearest, d_neg_nearest, alternative="two-sided")[1]
            if len(d_pos_nearest) > 5 and len(d_neg_nearest) > 5
            else np.nan
        )
        median_pos = d_pos_nearest.median() if len(d_pos_nearest) else np.nan
        median_neg = d_neg_nearest.median() if len(d_neg_nearest) else np.nan
        mean_pos = d_pos_nearest.mean() if len(d_pos_nearest) else np.nan
        mean_neg = d_neg_nearest.mean() if len(d_neg_nearest) else np.nan

        stats_rows_065.append(
            {
                "T_Subset": t_sub,
                "Total_T_cells": int(len(sub_all)),
                "Nearest_B_within_cutoff_n": int(len(sub_near)),
                "HLA_DRpos_nearest_n": int(len(d_pos_nearest)),
                "HLA_DRneg_nearest_n": int(len(d_neg_nearest)),
                "HLA_DRpos_nearest_pct_total": float(
                    len(d_pos_nearest) / max(len(sub_all), 1) * 100
                ),
                "HLA_DRneg_nearest_pct_total": float(
                    len(d_neg_nearest) / max(len(sub_all), 1) * 100
                ),
                "Median_distance_to_nearest_DRpos_B_um": float(median_pos)
                if np.isfinite(median_pos)
                else np.nan,
                "Median_distance_to_nearest_DRneg_B_um": float(median_neg)
                if np.isfinite(median_neg)
                else np.nan,
                "Median_distance_delta_DRpos_minus_DRneg_um": float(
                    median_pos - median_neg
                )
                if np.isfinite(median_pos) and np.isfinite(median_neg)
                else np.nan,
                "Mean_distance_to_nearest_DRpos_B_um": float(mean_pos)
                if np.isfinite(mean_pos)
                else np.nan,
                "Mean_distance_to_nearest_DRneg_B_um": float(mean_neg)
                if np.isfinite(mean_neg)
                else np.nan,
                "Mean_distance_delta_DRpos_minus_DRneg_um": float(mean_pos - mean_neg)
                if np.isfinite(mean_pos) and np.isfinite(mean_neg)
                else np.nan,
                "Distance_p_MWU": p_mwu,
            }
        )

        distance_sets = {
            "Nearest B (any)": sub_all.loc[
                sub_all["Distance_to_Nearest_B"] <= nearest_b_cutoff,
                "Distance_to_Nearest_B",
            ].dropna(),
            "HLA-DR+ B": sub_all.loc[
                sub_all["Distance_to_Nearest_B_HLA_DR_pos"] <= nearest_b_cutoff,
                "Distance_to_Nearest_B_HLA_DR_pos",
            ].dropna(),
            "HLA-DR- B": sub_all.loc[
                sub_all["Distance_to_Nearest_B_HLA_DR_neg"] <= nearest_b_cutoff,
                "Distance_to_Nearest_B_HLA_DR_neg",
            ].dropna(),
        }
        for target_name, dist_values in distance_sets.items():
            distance_summary_rows.append(
                {
                    "T_Subset": t_sub,
                    "B_cell_distance_target": target_name,
                    "Cells_within_50um_n": int(len(dist_values)),
                    "Mean_distance_um": float(dist_values.mean())
                    if len(dist_values)
                    else np.nan,
                    "Median_distance_um": float(dist_values.median())
                    if len(dist_values)
                    else np.nan,
                }
            )

    nearest_stats_df = pd.DataFrame(stats_rows_065)
    nearest_stats_df["Distance_q_BH_FDR"] = _bh_fdr(
        nearest_stats_df["Distance_p_MWU"].values
    )
    nearest_stats_df["Distance_sig_BH_FDR"] = nearest_stats_df[
        "Distance_q_BH_FDR"
    ].map(_sig_from_q)
    distance_summary_df = pd.DataFrame(distance_summary_rows)

    # Nearest-only assignment table
    nearest_only_state_order = ["HLA-DR+ B Cell", "HLA-DR- B Cell"]
    nearest_only_assignment = nearest_b_df.copy()
    nearest_only_assignment["NearestOnly_Assignment_Group"] = "No nearest B within 50um"
    tie_within_cutoff = (
        nearest_only_assignment["Nearest_B_Within_Cutoff"]
        & nearest_only_assignment["Nearest_B_Type"].eq("Tie")
    )
    nearest_only_assignment.loc[
        tie_within_cutoff, "NearestOnly_Assignment_Group"
    ] = "Exact distance tie excluded"
    valid_nearest_only = (
        nearest_only_assignment["Nearest_B_Within_Cutoff"]
        & nearest_only_assignment["Nearest_B_Type"].isin(nearest_only_state_order)
    )
    nearest_only_assignment.loc[
        valid_nearest_only, "NearestOnly_Assignment_Group"
    ] = nearest_only_assignment.loc[valid_nearest_only, "Nearest_B_Type"].map(
        {
            "HLA-DR+ B Cell": "Nearest HLA-DR+ B <=50um",
            "HLA-DR- B Cell": "Nearest HLA-DR- B <=50um",
        }
    )
    nearest_only_export = nearest_only_assignment.reset_index()
    if "Cell_Index" not in nearest_only_export.columns:
        nearest_only_export = nearest_only_export.rename(
            columns={nearest_only_export.columns[0]: "Cell_Index"}
        )
    nearest_only_export_cols = [
        "Cell_Index",
        "T_Subset",
        "Nearest_B_Type",
        "Nearest_B_Within_Cutoff",
        "NearestOnly_Assignment_Group",
        "Distance_to_Nearest_B",
        "Distance_to_Nearest_B_HLA_DR_pos",
        "Distance_to_Nearest_B_HLA_DR_neg",
        "Distance_delta_HLA_DRpos_minus_DRneg_um",
    ]
    nearest_only_assignment_df = nearest_only_export[nearest_only_export_cols].copy()

    # Nearest-only composition + omnibus 2x6 chi2 + subtype-specific Fisher + BH(6)
    nearest_only_core = nearest_only_assignment[valid_nearest_only].copy()
    nearest_only_counts = pd.crosstab(
        nearest_only_core["Nearest_B_Type"], nearest_only_core["T_Subset"]
    ).reindex(index=nearest_only_state_order, columns=subtype_order, fill_value=0)
    nearest_only_pct = (
        nearest_only_counts.div(
            nearest_only_counts.sum(axis=1).replace(0, np.nan), axis=0
        )
        * 100
    )
    b_state_total_map = {
        "HLA-DR+ B Cell": int(len(hla_pos_idx)),
        "HLA-DR- B Cell": int(len(hla_neg_idx)),
    }
    b_state_total_series = pd.Series(b_state_total_map, dtype=float).replace(0, np.nan)
    nearest_only_per_1000_b = (
        nearest_only_counts.div(b_state_total_series, axis=0) * 1000
    )

    valid_chi_cols = nearest_only_counts.columns[nearest_only_counts.sum(axis=0) > 0]
    if (
        len(valid_chi_cols) > 1
        and (nearest_only_counts[valid_chi_cols].sum(axis=1) > 0).all()
    ):
        _chi2_val, p_nearest_only, dof_nearest_only, _ = chi2_contingency(
            nearest_only_counts[valid_chi_cols].values
        )
    else:
        p_nearest_only, dof_nearest_only = np.nan, np.nan

    fisher_rows = []
    for t_sub in subtype_order:
        pos_sub = int(nearest_only_counts.loc["HLA-DR+ B Cell", t_sub])
        neg_sub = int(nearest_only_counts.loc["HLA-DR- B Cell", t_sub])
        pos_other = int(nearest_only_counts.loc["HLA-DR+ B Cell"].sum() - pos_sub)
        neg_other = int(nearest_only_counts.loc["HLA-DR- B Cell"].sum() - neg_sub)
        tbl = np.array([[pos_sub, pos_other], [neg_sub, neg_other]], dtype=int)
        if (tbl.sum(axis=1) > 0).all() and (tbl.sum(axis=0) > 0).all():
            odds, fisher_p = fisher_exact(tbl, alternative="two-sided")
        else:
            odds, fisher_p = np.nan, np.nan
        fisher_rows.append(
            {"T_Subset": t_sub, "Fisher_odds_ratio": odds, "Fisher_p": fisher_p}
        )
    fisher_df = pd.DataFrame(fisher_rows)
    fisher_df["Fisher_q_BH_FDR"] = _bh_fdr(fisher_df["Fisher_p"].to_numpy(dtype=float))
    fisher_df["Fisher_sig_BH_FDR"] = fisher_df["Fisher_q_BH_FDR"].map(_sig_from_q)
    fisher_map = fisher_df.set_index("T_Subset").to_dict(orient="index")

    nearest_only_summary_rows = []
    for b_state in nearest_only_state_order:
        for t_sub in subtype_order:
            fm = fisher_map.get(t_sub, {})
            nearest_only_summary_rows.append(
                {
                    "Nearest_B_State": b_state,
                    "T_Subset": t_sub,
                    "Assigned_T_cells": int(nearest_only_counts.loc[b_state, t_sub]),
                    "Assigned_Tcell_pct_within_B_state": float(
                        nearest_only_pct.loc[b_state, t_sub]
                    )
                    if pd.notna(nearest_only_pct.loc[b_state, t_sub])
                    else np.nan,
                    "B_state_total_n": b_state_total_map[b_state],
                    "Tcells_within_50um_per_1000_Bcells": float(
                        nearest_only_per_1000_b.loc[b_state, t_sub]
                    )
                    if pd.notna(nearest_only_per_1000_b.loc[b_state, t_sub])
                    else np.nan,
                    "Assigned_Tcells_per_1000_Bcells": float(
                        nearest_only_per_1000_b.loc[b_state, t_sub]
                    )
                    if pd.notna(nearest_only_per_1000_b.loc[b_state, t_sub])
                    else np.nan,
                    "Global_chi2_p_for_state_by_subset_table": p_nearest_only,
                    "Global_chi2_dof": dof_nearest_only,
                    "Fisher_odds_ratio": fm.get("Fisher_odds_ratio", np.nan),
                    "Fisher_p": fm.get("Fisher_p", np.nan),
                    "Fisher_q_BH_FDR": fm.get("Fisher_q_BH_FDR", np.nan),
                    "Fisher_sig_BH_FDR": fm.get("Fisher_sig_BH_FDR", "ns"),
                }
            )
    nearest_only_composition_df = pd.DataFrame(nearest_only_summary_rows)

    # Validate strict 4-patient x 2-tissue contract on the full DLBCL source
    # BEFORE filtering to <=50 um non-tie nearest-only eligible cells.
    full_source_tissues = nearest_b_df["Run_Tissue_name"].astype(str)
    full_source_patients = full_source_tissues.str.extract(
        r"^(DLBCL\d+)_\d+$", expand=False
    )
    if full_source_patients.isna().any():
        invalid = sorted(
            full_source_tissues.loc[full_source_patients.isna()].unique()
        )
        raise RuntimeError(
            "[Step 06] Run_Tissue_name does not follow the DLBCL patient/tissue "
            f"contract: {invalid}"
        )
    observed_patients = set(full_source_patients.unique())
    expected_patients = set(STEP06_DLBCL_PATIENT_ORDER)
    if observed_patients != expected_patients:
        raise RuntimeError(
            "[Step 06] patient set differs from the four-patient contract: "
            f"observed={sorted(observed_patients)}, expected={STEP06_DLBCL_PATIENT_ORDER}"
        )
    source_patient_df = pd.DataFrame(
        {
            "Patient_Code": full_source_patients,
            "Run_Tissue_name": full_source_tissues,
        }
    )
    tissue_counts = source_patient_df.groupby("Patient_Code", observed=True)[
        "Run_Tissue_name"
    ].nunique()
    invalid_tissue_counts = tissue_counts.reindex(STEP06_DLBCL_PATIENT_ORDER)
    if invalid_tissue_counts.isna().any() or not invalid_tissue_counts.eq(2).all():
        raise RuntimeError(
            "[Step 06] each patient must map to exactly two tissues: "
            f"{invalid_tissue_counts.to_dict()}"
        )

    # Per-patient nearest-only composition (preserves 0-count rows if a patient/tissue has 0 eligible cells)
    patient_comp_rows = []
    patient_core = nearest_only_core.copy()
    patient_core["Patient_Code"] = (
        patient_core["Run_Tissue_name"]
        .astype(str)
        .str.extract(r"^(DLBCL\d+)_\d+$", expand=False)
    )
    canonical_subtypes = list(STEP06_T_CELL_LABEL_ORDER)
    for patient_code in STEP06_DLBCL_PATIENT_ORDER:
        p_df = patient_core[patient_core["Patient_Code"].eq(patient_code)]
        if p_df.empty:
            p_counts = pd.DataFrame(
                0, index=nearest_only_state_order, columns=canonical_subtypes, dtype=int
            )
        else:
            p_counts = pd.crosstab(
                p_df["Nearest_B_Type"], p_df["T_Subset"]
            ).reindex(
                index=nearest_only_state_order, columns=canonical_subtypes, fill_value=0
            )
        p_pct = (
            p_counts.div(p_counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
        )
        for b_state in nearest_only_state_order:
            for t_sub in canonical_subtypes:
                patient_comp_rows.append(
                    {
                        "Patient_Code": patient_code,
                        "Nearest_B_State": b_state,
                        "T_Subset": t_sub,
                        "Assigned_T_cells": int(p_counts.loc[b_state, t_sub]),
                        "Assigned_Tcell_pct_within_B_state": float(
                            p_pct.loc[b_state, t_sub]
                        )
                        if pd.notna(p_pct.loc[b_state, t_sub])
                        else np.nan,
                    }
                )
    patient_nearest_composition_df = pd.DataFrame(patient_comp_rows)

    # Paired within-cell distance statistics (both <=50 um, non-tied)
    paired_distance = nearest_b_df[
        nearest_b_df["Distance_to_Nearest_B_HLA_DR_pos"].le(nearest_b_cutoff)
        & nearest_b_df["Distance_to_Nearest_B_HLA_DR_neg"].le(nearest_b_cutoff)
        & np.isfinite(
            nearest_b_df["Distance_to_Nearest_B_HLA_DR_pos"].to_numpy(dtype=float)
        )
        & np.isfinite(
            nearest_b_df["Distance_to_Nearest_B_HLA_DR_neg"].to_numpy(dtype=float)
        )
    ].copy()
    paired_distance = paired_distance[
        paired_distance["Distance_to_Nearest_B_HLA_DR_pos"].ne(
            paired_distance["Distance_to_Nearest_B_HLA_DR_neg"]
        )
    ].copy()

    paired_stats_rows = []
    for t_sub in subtype_order:
        sub_pair = paired_distance[paired_distance["T_Subset"] == t_sub]
        d_pos_pair = sub_pair["Distance_to_Nearest_B_HLA_DR_pos"].astype(float)
        d_neg_pair = sub_pair["Distance_to_Nearest_B_HLA_DR_neg"].astype(float)
        delta_pair = sub_pair["Distance_delta_HLA_DRpos_minus_DRneg_um"].astype(float)
        if len(delta_pair) > 5 and np.any(np.abs(delta_pair.to_numpy()) > 0):
            try:
                paired_p = wilcoxon(d_pos_pair, d_neg_pair, alternative="two-sided")[1]
            except ValueError:
                paired_p = np.nan
        else:
            paired_p = np.nan
        paired_stats_rows.append(
            {
                "T_Subset": t_sub,
                "Paired_T_cells_within_50um_n": int(len(sub_pair)),
                "Median_distance_to_HLADRpos_B_um": float(d_pos_pair.median())
                if len(d_pos_pair)
                else np.nan,
                "Median_distance_to_HLADRneg_B_um": float(d_neg_pair.median())
                if len(d_neg_pair)
                else np.nan,
                "Median_delta_HLADRpos_minus_HLADRneg_um": float(delta_pair.median())
                if len(delta_pair)
                else np.nan,
                "Mean_delta_HLADRpos_minus_HLADRneg_um": float(delta_pair.mean())
                if len(delta_pair)
                else np.nan,
                "Paired_Wilcoxon_p": paired_p,
            }
        )
    paired_stats_df = pd.DataFrame(paired_stats_rows)
    paired_stats_df["Paired_Wilcoxon_q_BH_FDR"] = _bh_fdr(
        paired_stats_df["Paired_Wilcoxon_p"].values
    )
    paired_stats_df["Paired_Wilcoxon_sig_BH_FDR"] = paired_stats_df[
        "Paired_Wilcoxon_q_BH_FDR"
    ].map(_sig_from_q)

    tables = {
        "spatial_stats": stats_df,
        "tissue_near_far": tissue_near_far_df,
        "paired_distance": paired_stats_df,
        "distance_summary": distance_summary_df,
        "nearest_b_stats": nearest_stats_df,
        "nearest_only_assignment": nearest_only_assignment_df,
        "nearest_only_composition": nearest_only_composition_df,
        "functional_distance_bins": functional_bins_df,
        "patient_nearest_composition": patient_nearest_composition_df,
    }
    return adata, tables


def _check_no_overwrite(output_dir: Path, filenames: list[str], overwrite: bool) -> None:
    if overwrite:
        return
    existing = [name for name in filenames if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(
            f"[Step 06] Refusing to overwrite existing outputs without --overwrite: {existing}"
        )


# ── CLI Entrypoint ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Input AnnData checkpoint (default: OUTPUT_DIR/mv1_step04B_pan_cell.h5ad; "
            "relative paths check OUTPUT_DIR first, then INPUT_DIR)"
        ),
    )
    parser.add_argument(
        "--from-step04b",
        action="store_true",
        help="Backward-compatible flag (OUTPUT_DIR/mv1_step04B_pan_cell.h5ad is now the default input)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for mv1_step06.h5ad and Step 06 CSV tables (default: OUTPUT_DIR)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing target outputs in --output",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    in_dir, default_out_dir = get_io_dirs(None, args.output)
    output_dir = default_out_dir.expanduser().resolve()
    if args.input is not None:
        raw_in = args.input.expanduser()
        if raw_in.is_absolute():
            input_path = raw_in.resolve()
        else:
            out_candidate = (output_dir / raw_in).resolve()
            input_path = (
                out_candidate if out_candidate.is_file() else (in_dir / raw_in).resolve()
            )
    else:
        input_path = (output_dir / "mv1_step04B_pan_cell.h5ad").resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"[Step 06] Required input checkpoint not found: {input_path.name}"
        )

    _check_no_overwrite(output_dir, list(STEP06_OUTPUT_FILES.values()), args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(str(input_path))
    adata, tables = run_step06(adata, from_step04b=args.from_step04b)

    ckpt_out = output_dir / STEP06_OUTPUT_FILES["checkpoint"]
    adata.write_h5ad(str(ckpt_out))
    print(f"[Step 06] Saved {ckpt_out.name} ({adata.n_obs:,} cells)")

    for key, df in tables.items():
        filename = STEP06_OUTPUT_FILES[key]
        df.to_csv(output_dir / filename, index=False)
        print(f"[Step 06] Saved {filename} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
