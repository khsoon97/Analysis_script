#!/usr/bin/env python3
"""CODEX Step 07: T-cell-anchored HLA-DR B-cell spatial motif analysis.

Inputs:
  - OUTPUT_DIR/mv1_step06.h5ad (default pipeline chaining; or --input <path>)

Outputs:
  - OUTPUT_DIR/MV1_Step07_TcellAnchored_DRB_Motif_AnchorTable.csv
  - OUTPUT_DIR/MV1_Step07_TcellAnchored_DRB_Motif_CompositionSummary.csv
  - OUTPUT_DIR/MV1_Step07_TcellAnchored_DRB_Motif_TcellSubtypeComposition.csv
  - OUTPUT_DIR/MV1_Step07_TcellAnchored_DRB_Motif_AnchorLevelScoreStats.csv
  - OUTPUT_DIR/MV1_Step07_TcellAnchored_DRB_Motif_TissueLevelScores.csv
  - OUTPUT_DIR/MV1_Step07_TcellAnchored_DRB_Motif_ScoreStats.csv
  - OUTPUT_DIR/MV1_Step07_TcellAnchored_DRB_Motif_PooledMeanDifferences.csv

Usage:
  OUTPUT_DIR=./outputs python codex/step07_motifs.py [--input <path>] [--overwrite]
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.mixture import GaussianMixture

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from codex_common import get_io_dirs

# ── Configuration ────────────────────────────────────────────────────────────

STEP06_HLA_DR_MARKER_CANDIDATES = ["HLA-DR", "HLA-DRA", "HLA-DRB1"]
STEP06_FDR_ALPHA = 0.05
STEP06_T_CELL_LABEL_ORDER = ["CD4_CTL", "CD8T", "Tfh", "Th", "Tpr", "Treg"]
STEP06_B_CELL_LABEL_ORDER = ["B cell"]
STEP06_B_STATE_POS = "HLA-DR+ B cell"
STEP06_B_STATE_NEG = "HLA-DR- B cell"

STEP06_MOTIF_EDGE_CUTOFF_UM = 20.0
STEP06_MOTIF_MIN_B_NEIGHBORS = 2
STEP06_MOTIF_DRPOS_HIGH = 0.70
STEP06_MOTIF_DRPOS_LOW = 0.30
STEP06_MOTIF_GRAPH_MODE = "radius_1hop_20um"

STEP06_MOTIF_DRPOS = "DR+ B-dominant motif"
STEP06_MOTIF_DRNEG = "DR- B-dominant motif"
STEP06_MOTIF_MIXED = "Mixed B motif"
STEP06_MOTIF_BPOOR = "B-poor motif"
STEP06_MOTIF_ORDER = [
    STEP06_MOTIF_DRPOS,
    STEP06_MOTIF_MIXED,
    STEP06_MOTIF_DRNEG,
    STEP06_MOTIF_BPOOR,
]
STEP06_MOTIF_SHORT_LABELS = {
    STEP06_MOTIF_DRPOS: "DR+ B-dom",
    STEP06_MOTIF_DRNEG: "DR- B-dom",
    STEP06_MOTIF_MIXED: "Mixed B",
    STEP06_MOTIF_BPOOR: "B-poor",
}
STEP06_MOTIF_TINY_LABELS = {
    STEP06_MOTIF_DRPOS: "DR+",
    STEP06_MOTIF_DRNEG: "DR-",
    STEP06_MOTIF_MIXED: "Mix",
    STEP06_MOTIF_BPOOR: "Poor",
}

STEP07_OUTPUT_FILES = {
    "anchor_table": "MV1_Step07_TcellAnchored_DRB_Motif_AnchorTable.csv",
    "composition": "MV1_Step07_TcellAnchored_DRB_Motif_CompositionSummary.csv",
    "subtype_composition": "MV1_Step07_TcellAnchored_DRB_Motif_TcellSubtypeComposition.csv",
    "anchor_stats": "MV1_Step07_TcellAnchored_DRB_Motif_AnchorLevelScoreStats.csv",
    "tissue_scores": "MV1_Step07_TcellAnchored_DRB_Motif_TissueLevelScores.csv",
    "tissue_stats": "MV1_Step07_TcellAnchored_DRB_Motif_ScoreStats.csv",
    "pooled_mean_diffs": "MV1_Step07_TcellAnchored_DRB_Motif_PooledMeanDifferences.csv",
}


def _safe_step06_filename(label: str) -> str:
    safe = str(label).replace("+", "plus").replace("/", "_").replace("\\", "_")
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in safe)
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_")[:120] or "panel"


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
            "[Step 07] No evaluable T-cell subset labels found. "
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


def _step07_anchor_stats_within_family_bh(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive BH q values within each score x T-cell stratum 6-contrast family."""
    required = {"Score", "T_Subset_Group", "Group_A", "Group_B", "p_value"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"[Step 07] anchor-level stats lack BH source columns: {missing}")
    out = frame.copy()
    family_columns = ["Score", "T_Subset_Group"]
    family_sizes = out.groupby(family_columns, sort=False, dropna=False).size()
    invalid = family_sizes[family_sizes.ne(6)]
    if not invalid.empty:
        raise RuntimeError(
            "[Step 07] expected exactly six motif contrasts per score x stratum; "
            f"found {invalid.to_dict()}"
        )
    expected_pairs = set(combinations(STEP06_MOTIF_ORDER, 2))
    for key, sub in out.groupby(family_columns, sort=False, dropna=False):
        observed_pairs = set(zip(sub["Group_A"].astype(str), sub["Group_B"].astype(str)))
        if observed_pairs != expected_pairs:
            raise RuntimeError(
                f"[Step 07] contrast set mismatch for {key}: "
                f"missing={sorted(expected_pairs - observed_pairs)}, "
                f"extra={sorted(observed_pairs - expected_pairs)}"
            )
    q_column = "q_BH_within_score_stratum_6"
    out[q_column] = np.nan
    for _, row_indices in out.groupby(family_columns, sort=False, dropna=False).groups.items():
        row_indices = list(row_indices)
        out.loc[row_indices, q_column] = _bh_fdr(
            pd.to_numeric(out.loc[row_indices, "p_value"], errors="coerce").to_numpy(dtype=float)
        )
    out["sig_BH_within_score_stratum_6"] = out[q_column].map(_sig_from_q)
    return out


def _assign_motif(b_pos_n: int, b_neg_n: int) -> tuple[str, float]:
    b_total = int(b_pos_n + b_neg_n)
    if b_total < STEP06_MOTIF_MIN_B_NEIGHBORS:
        return STEP06_MOTIF_BPOOR, np.nan
    frac_pos = float(b_pos_n / b_total) if b_total else np.nan
    if frac_pos >= STEP06_MOTIF_DRPOS_HIGH:
        return STEP06_MOTIF_DRPOS, frac_pos
    if frac_pos <= STEP06_MOTIF_DRPOS_LOW:
        return STEP06_MOTIF_DRNEG, frac_pos
    return STEP06_MOTIF_MIXED, frac_pos


def run_step07(adata: ad.AnnData) -> dict[str, pd.DataFrame]:
    """Compute all Step 07 T-cell-anchored motif tables from a Step 06 AnnData."""
    required_cols = [
        "Disease",
        "Run_Tissue_name",
        "Niche_Label",
        "X_centroid",
        "Y_centroid",
        "Activation_Score",
        "Exhaustion_Score",
    ]
    missing = [col for col in required_cols if col not in adata.obs.columns]
    if missing:
        raise KeyError(f"[Step 07] Missing required obs columns: {missing}")

    coord_um_per_unit = float(adata.uns.get("STEP06_COORD_UM_PER_UNIT", 0.37744))
    edge_cutoff_coord_units = STEP06_MOTIF_EDGE_CUTOFF_UM / coord_um_per_unit

    mask_dlbcl = adata.obs["Disease"].astype(str).str.contains("DLBCL", na=False)
    unique_labels = sorted(
        adata.obs.loc[mask_dlbcl, "Niche_Label"].dropna().astype(str).unique().tolist()
    )
    unique_labels = [label for label in unique_labels if label not in ["Unknown", "na"]]

    b_cell_labels = _get_step06_b_cell_labels(unique_labels)
    t_cell_labels = _get_step06_t_cell_labels(unique_labels)
    if not b_cell_labels:
        raise ValueError("[Step 07] No B-cell labels available for HLA-DR motif reference.")

    hla_dr_marker = next(
        (marker for marker in STEP06_HLA_DR_MARKER_CANDIDATES if marker in adata.var_names),
        None,
    )
    if hla_dr_marker is None:
        raise KeyError(
            f"[Step 07] Missing HLA-DR marker candidates: {STEP06_HLA_DR_MARKER_CANDIDATES}"
        )

    # Reuse Step 06 HLADR_B_State when present; otherwise refit with identical GMM tie-break
    obs_labels = adata.obs["Niche_Label"].astype(str).str.strip()
    b_mask = mask_dlbcl & obs_labels.isin(b_cell_labels)
    b_idx = adata.obs.loc[b_mask].index
    if len(b_idx) == 0:
        raise ValueError(
            f"[Step 07] No HLA-DR reference B cells found. Candidate labels: {b_cell_labels}"
        )

    if "HLADR_B_State" in adata.obs.columns:
        b_states = adata.obs.loc[b_idx, "HLADR_B_State"].astype(str).str.strip()
        hla_pos_idx = b_idx[b_states == STEP06_B_STATE_POS]
        hla_neg_idx = b_idx[b_states == STEP06_B_STATE_NEG]
    else:
        if sp.issparse(adata.X):
            b_expr_vals = adata[b_idx, adata.var_names == hla_dr_marker].X.toarray().flatten()
        else:
            b_expr_vals = np.asarray(adata[b_idx, adata.var_names == hla_dr_marker].X).flatten()

        b_expr = pd.Series(b_expr_vals, index=b_idx)
        gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=42)
        try:
            pred_labels = gmm.fit_predict(b_expr_vals.reshape(-1, 1))
            means = gmm.means_.flatten()
            pos_comp_idx = 1 if means[1] >= means[0] else 0
            hla_pos_idx = b_idx[pred_labels == pos_comp_idx]
            hla_neg_idx = b_idx[pred_labels != pos_comp_idx]
            if len(hla_pos_idx) > 0 and len(hla_neg_idx) > 0 and b_expr.loc[hla_pos_idx].mean() < b_expr.loc[hla_neg_idx].mean():
                hla_pos_idx, hla_neg_idx = hla_neg_idx, hla_pos_idx
        except Exception:
            hla_pos_idx = b_idx[b_expr_vals > 0.0]
            hla_neg_idx = b_idx[b_expr_vals <= 0.0]

    hla_pos_set = set(map(str, hla_pos_idx))
    hla_neg_set = set(map(str, hla_neg_idx))
    if not hla_pos_set and not hla_neg_set:
        raise ValueError("[Step 07] HLA-DR+/- B-cell indices are empty.")

    motif_score_cols = [
        col for col in ["Activation_Score", "Exhaustion_Score"] if col in adata.obs.columns
    ]
    observed_labels = set(adata.obs.loc[mask_dlbcl, "Niche_Label"].dropna().astype(str))
    non_t_b_feature_order = [
        "Macrophage",
        "DC",
        "Myeloid",
        "Myeloid cells",
        "NK cell",
        "NK cells",
        "Stromal",
        "Stromal cells",
        "Plasma cell",
        "FDC",
    ]
    motif_feature_labels = [STEP06_B_STATE_POS, STEP06_B_STATE_NEG]
    motif_feature_labels += [label for label in t_cell_labels if label in observed_labels]
    motif_feature_labels += [
        label
        for label in non_t_b_feature_order
        if label in observed_labels and label not in motif_feature_labels
    ]
    motif_feature_labels.append("Other")
    motif_feature_cols = {
        label: f"N_neighbor__{_safe_step06_filename(label)}"
        for label in motif_feature_labels
    }
    feature_label_set = set(motif_feature_labels)

    def _cell_state(index_value, label_value) -> str:
        idx_str = str(index_value)
        if idx_str in hla_pos_set:
            return STEP06_B_STATE_POS
        if idx_str in hla_neg_set:
            return STEP06_B_STATE_NEG
        label_str = str(label_value).strip()
        if label_str in feature_label_set:
            return label_str
        return "Other"

    motif_anchor_rows: list[dict[str, Any]] = []
    tissues = sorted(adata.obs.loc[mask_dlbcl, "Run_Tissue_name"].dropna().unique())

    for tissue in tissues:
        tissue_mask = mask_dlbcl & adata.obs["Run_Tissue_name"].eq(tissue)
        tissue_mask &= adata.obs["X_centroid"].notna() & adata.obs["Y_centroid"].notna()
        node_idx = adata.obs.index[tissue_mask]
        if len(node_idx) < 3:
            continue

        node_obs = adata.obs.loc[node_idx].copy()
        node_coords = node_obs[["X_centroid", "Y_centroid"]].to_numpy(dtype=float)
        node_labels = node_obs["Niche_Label"].astype(str).to_numpy()
        node_states = np.array(
            [_cell_state(idx, lbl) for idx, lbl in zip(node_idx, node_labels)],
            dtype=object,
        )

        anchor_local_pos = np.flatnonzero(
            pd.Series(node_labels).isin(t_cell_labels).to_numpy()
        )
        if len(anchor_local_pos) == 0:
            continue

        tree = cKDTree(node_coords)
        anchor_coords = node_coords[anchor_local_pos]
        neighbor_lists = tree.query_ball_point(anchor_coords, r=edge_cutoff_coord_units)

        for anchor_local, neighbor_local_list in zip(anchor_local_pos, neighbor_lists):
            anchor_idx = node_idx[anchor_local]
            neighbor_local = np.asarray(
                [n for n in neighbor_local_list if n != anchor_local], dtype=int
            )
            if len(neighbor_local) == 0:
                neighbor_states = np.array([], dtype=object)
            else:
                neighbor_states = node_states[neighbor_local]
            state_counts = (
                pd.Series(neighbor_states).value_counts()
                if len(neighbor_states)
                else pd.Series(dtype=int)
            )
            b_pos_n = int(state_counts.get(STEP06_B_STATE_POS, 0))
            b_neg_n = int(state_counts.get(STEP06_B_STATE_NEG, 0))
            motif_group, drpos_frac = _assign_motif(b_pos_n, b_neg_n)

            row: dict[str, Any] = {
                "T_cell_index": str(anchor_idx),
                "Run_Tissue_name": tissue,
                "T_Subset": str(node_labels[anchor_local]),
                "Motif_Group": motif_group,
                "Graph_Mode": STEP06_MOTIF_GRAPH_MODE,
                "Edge_cutoff_um": STEP06_MOTIF_EDGE_CUTOFF_UM,
                "Neighbor_cell_n": int(len(neighbor_local)),
                "HLA_DR_pos_B_neighbor_n": b_pos_n,
                "HLA_DR_neg_B_neighbor_n": b_neg_n,
                "B_neighbor_total_n": int(b_pos_n + b_neg_n),
                "HLA_DR_pos_B_fraction_among_B_neighbors": drpos_frac,
                "X_centroid": float(node_coords[anchor_local, 0]),
                "Y_centroid": float(node_coords[anchor_local, 1]),
            }
            for score_col in motif_score_cols:
                row[score_col] = pd.to_numeric(
                    pd.Series([node_obs.iloc[anchor_local][score_col]]), errors="coerce"
                ).iloc[0]
            for feature_label, feature_col in motif_feature_cols.items():
                row[feature_col] = int(state_counts.get(feature_label, 0))
            motif_anchor_rows.append(row)

    motif_anchor_df = pd.DataFrame(motif_anchor_rows)
    if motif_anchor_df.empty:
        raise ValueError(
            "[Step 07] No T-cell-anchored motif rows generated. Check labels and coordinates."
        )

    motif_anchor_df["Motif_Group"] = pd.Categorical(
        motif_anchor_df["Motif_Group"], categories=STEP06_MOTIF_ORDER, ordered=True
    )
    for score_col in motif_score_cols:
        motif_anchor_df[score_col] = pd.to_numeric(
            motif_anchor_df[score_col], errors="coerce"
        )

    # 1. Motif composition summary
    composition_rows = []
    for motif_group in STEP06_MOTIF_ORDER:
        group_df = motif_anchor_df[
            motif_anchor_df["Motif_Group"].astype(str).eq(motif_group)
        ]
        if group_df.empty:
            continue
        row = {
            "Motif_Group": motif_group,
            "T_anchor_n": int(len(group_df)),
            "Tissues_n": int(group_df["Run_Tissue_name"].nunique()),
            "Mean_neighbor_cell_n": float(group_df["Neighbor_cell_n"].mean()),
            "Mean_B_neighbor_total_n": float(group_df["B_neighbor_total_n"].mean()),
            "Mean_HLA_DR_pos_B_fraction_among_B_neighbors": float(
                group_df["HLA_DR_pos_B_fraction_among_B_neighbors"].mean(skipna=True)
            ),
        }
        for _feature_label, feature_col in motif_feature_cols.items():
            row[f"Mean_{feature_col}"] = float(group_df[feature_col].mean())
        composition_rows.append(row)
    composition_summary = pd.DataFrame(composition_rows)

    # 2. Anchor T-cell subtype composition across motif groups
    subtype_counts = pd.crosstab(
        motif_anchor_df["Motif_Group"], motif_anchor_df["T_Subset"]
    ).reindex(index=STEP06_MOTIF_ORDER, columns=t_cell_labels, fill_value=0)
    subtype_pct = (
        subtype_counts.div(subtype_counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    )
    subtype_out = subtype_pct.reset_index().melt(
        id_vars="Motif_Group",
        var_name="T_Subset",
        value_name="Percent_of_T_anchors_in_motif",
    )
    subtype_out["T_anchor_count_in_motif"] = (
        subtype_out["Motif_Group"]
        .map(subtype_counts.sum(axis=1).to_dict())
        .fillna(0)
        .astype(int)
    )
    subtype_out["T_subset_count_in_motif"] = [
        int(subtype_counts.loc[row.Motif_Group, row.T_Subset])
        if row.Motif_Group in subtype_counts.index
        and row.T_Subset in subtype_counts.columns
        else 0
        for row in subtype_out.itertuples(index=False)
    ]

    # 3. Tissue-level score summaries per motif group
    score_tissue_rows = []
    for score_col in motif_score_cols:
        for subset_group in ["All T cells"] + t_cell_labels:
            if subset_group == "All T cells":
                score_df = motif_anchor_df.copy()
            else:
                score_df = motif_anchor_df[
                    motif_anchor_df["T_Subset"].eq(subset_group)
                ].copy()
            score_df = score_df.dropna(subset=[score_col])
            if score_df.empty:
                continue
            for (tissue, motif_group), group_df in score_df.groupby(
                ["Run_Tissue_name", "Motif_Group"], observed=True
            ):
                if group_df.empty:
                    continue
                score_tissue_rows.append(
                    {
                        "Score": score_col,
                        "T_Subset_Group": subset_group,
                        "Run_Tissue_name": tissue,
                        "Motif_Group": motif_group,
                        "T_anchor_n": int(len(group_df)),
                        "Median_Score": float(group_df[score_col].median()),
                        "Mean_Score": float(group_df[score_col].mean()),
                    }
                )
    score_tissue_summary = pd.DataFrame(score_tissue_rows)

    # 4. Paired-tissue Wilcoxon sensitivity statistics (full-table BH across 84 comparisons)
    score_pair_groups = list(combinations(STEP06_MOTIF_ORDER, 2))
    score_stats_rows = []
    if not score_tissue_summary.empty:
        for score_col in motif_score_cols:
            for subset_group in ["All T cells"] + t_cell_labels:
                stat_df = score_tissue_summary[
                    score_tissue_summary["Score"].eq(score_col)
                    & score_tissue_summary["T_Subset_Group"].eq(subset_group)
                ].copy()
                if stat_df.empty:
                    continue
                pivot = stat_df.pivot_table(
                    index="Run_Tissue_name",
                    columns="Motif_Group",
                    values="Median_Score",
                    aggfunc="mean",
                )
                for group_a, group_b in score_pair_groups:
                    if all(col in pivot.columns for col in [group_a, group_b]):
                        paired = pivot[[group_a, group_b]].dropna()
                    else:
                        paired = pd.DataFrame()
                    if len(paired) >= 3 and np.any(
                        np.abs((paired[group_a] - paired[group_b]).to_numpy(dtype=float))
                        > 0
                    ):
                        try:
                            p_value = wilcoxon(
                                paired[group_a], paired[group_b], alternative="two-sided"
                            )[1]
                        except ValueError:
                            p_value = np.nan
                    else:
                        p_value = np.nan
                    score_stats_rows.append(
                        {
                            "Test": "Paired_Wilcoxon_tissue_median_motif_pairwise",
                            "Score": score_col,
                            "T_Subset_Group": subset_group,
                            "Group_A": group_a,
                            "Group_B": group_b,
                            "Comparison": f"{group_a} vs {group_b}",
                            "Comparison_Short": f"{STEP06_MOTIF_SHORT_LABELS.get(group_a, group_a)} vs {STEP06_MOTIF_SHORT_LABELS.get(group_b, group_b)}",
                            "Comparison_Tiny": f"{STEP06_MOTIF_TINY_LABELS.get(group_a, group_a)} vs {STEP06_MOTIF_TINY_LABELS.get(group_b, group_b)}",
                            "Is_Primary_DRpos_vs_DRneg": bool(
                                group_a == STEP06_MOTIF_DRPOS
                                and group_b == STEP06_MOTIF_DRNEG
                            ),
                            "Paired_tissues_n": int(len(paired)),
                            "Median_Group_A": float(paired[group_a].median())
                            if len(paired)
                            else np.nan,
                            "Median_Group_B": float(paired[group_b].median())
                            if len(paired)
                            else np.nan,
                            "Median_Delta_A_minus_B": float(
                                (paired[group_a] - paired[group_b]).median()
                            )
                            if len(paired)
                            else np.nan,
                            "p_value": float(p_value) if pd.notna(p_value) else np.nan,
                        }
                    )
    score_stats = pd.DataFrame(score_stats_rows)
    if not score_stats.empty:
        score_stats["q_BH_FDR"] = _bh_fdr(score_stats["p_value"].to_numpy(dtype=float))
        score_stats["sig_BH_FDR"] = score_stats["q_BH_FDR"].map(_sig_from_q)

    # 5. Anchor-level (pooled T-cell) Mann-Whitney U + 6-contrast within-family BH
    #    and pooled anchor Mean(A) - Mean(B) table
    anchor_score_stats_rows = []
    pooled_mean_diff_rows = []
    for score_col in motif_score_cols:
        for subset_group in ["All T cells"] + t_cell_labels:
            if subset_group == "All T cells":
                anchor_stat_df = motif_anchor_df.copy()
            else:
                anchor_stat_df = motif_anchor_df[
                    motif_anchor_df["T_Subset"].eq(subset_group)
                ].copy()
            anchor_stat_df = anchor_stat_df.dropna(subset=[score_col])
            if anchor_stat_df.empty:
                continue
            for group_a, group_b in score_pair_groups:
                vals_a = (
                    anchor_stat_df.loc[
                        anchor_stat_df["Motif_Group"].astype(str).eq(group_a), score_col
                    ]
                    .dropna()
                    .to_numpy(dtype=float)
                )
                vals_b = (
                    anchor_stat_df.loc[
                        anchor_stat_df["Motif_Group"].astype(str).eq(group_b), score_col
                    ]
                    .dropna()
                    .to_numpy(dtype=float)
                )
                if len(vals_a) >= 5 and len(vals_b) >= 5:
                    try:
                        p_value = mannwhitneyu(
                            vals_a, vals_b, alternative="two-sided"
                        )[1]
                    except ValueError:
                        p_value = np.nan
                else:
                    p_value = np.nan
                mean_a = float(np.nanmean(vals_a)) if len(vals_a) else np.nan
                mean_b = float(np.nanmean(vals_b)) if len(vals_b) else np.nan
                mean_delta = (
                    float(mean_a - mean_b)
                    if len(vals_a) and len(vals_b)
                    else np.nan
                )
                anchor_score_stats_rows.append(
                    {
                        "Test": "Mann_Whitney_U_motif_anchor_level",
                        "Score": score_col,
                        "T_Subset_Group": subset_group,
                        "Group_A": group_a,
                        "Group_B": group_b,
                        "Comparison": f"{group_a} vs {group_b}",
                        "Comparison_Short": f"{STEP06_MOTIF_SHORT_LABELS.get(group_a, group_a)} vs {STEP06_MOTIF_SHORT_LABELS.get(group_b, group_b)}",
                        "Comparison_Tiny": f"{STEP06_MOTIF_TINY_LABELS.get(group_a, group_a)} vs {STEP06_MOTIF_TINY_LABELS.get(group_b, group_b)}",
                        "Is_Primary_DRpos_vs_DRneg": bool(
                            group_a == STEP06_MOTIF_DRPOS
                            and group_b == STEP06_MOTIF_DRNEG
                        ),
                        "Anchor_n_Group_A": int(len(vals_a)),
                        "Anchor_n_Group_B": int(len(vals_b)),
                        "Tissues_n_Group_A": int(
                            anchor_stat_df.loc[
                                anchor_stat_df["Motif_Group"].astype(str).eq(group_a),
                                "Run_Tissue_name",
                            ].nunique()
                        ),
                        "Tissues_n_Group_B": int(
                            anchor_stat_df.loc[
                                anchor_stat_df["Motif_Group"].astype(str).eq(group_b),
                                "Run_Tissue_name",
                            ].nunique()
                        ),
                        "Median_Group_A": float(np.nanmedian(vals_a))
                        if len(vals_a)
                        else np.nan,
                        "Median_Group_B": float(np.nanmedian(vals_b))
                        if len(vals_b)
                        else np.nan,
                        "Median_Delta_A_minus_B": float(
                            np.nanmedian(vals_a) - np.nanmedian(vals_b)
                        )
                        if len(vals_a) and len(vals_b)
                        else np.nan,
                        "p_value": float(p_value) if pd.notna(p_value) else np.nan,
                    }
                )
                pooled_mean_diff_rows.append(
                    {
                        "Score": score_col,
                        "T_Subset_Group": subset_group,
                        "Group_A": group_a,
                        "Group_B": group_b,
                        "Comparison": f"{group_a} vs {group_b}",
                        "Nonmissing_Anchor_n_Group_A": int(len(vals_a)),
                        "Nonmissing_Anchor_n_Group_B": int(len(vals_b)),
                        "Mean_Group_A": mean_a,
                        "Mean_Group_B": mean_b,
                        "Mean_Delta_A_minus_B": mean_delta,
                    }
                )

    anchor_score_stats = pd.DataFrame(anchor_score_stats_rows)
    if not anchor_score_stats.empty:
        anchor_score_stats["q_BH_FDR"] = _bh_fdr(
            anchor_score_stats["p_value"].to_numpy(dtype=float)
        )
        anchor_score_stats["sig_BH_FDR"] = anchor_score_stats["q_BH_FDR"].map(
            _sig_from_q
        )
        anchor_score_stats = _step07_anchor_stats_within_family_bh(anchor_score_stats)
    pooled_mean_diffs = pd.DataFrame(pooled_mean_diff_rows)

    return {
        "anchor_table": motif_anchor_df,
        "composition": composition_summary,
        "subtype_composition": subtype_out,
        "anchor_stats": anchor_score_stats,
        "tissue_scores": score_tissue_summary,
        "tissue_stats": score_stats,
        "pooled_mean_diffs": pooled_mean_diffs,
    }


def _check_no_overwrite(output_dir: Path, filenames: list[str], overwrite: bool) -> None:
    if overwrite:
        return
    existing = [name for name in filenames if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(
            f"[Step 07] Refusing to overwrite existing outputs without --overwrite: {existing}"
        )


# ── CLI Entrypoint ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to Step 06 AnnData checkpoint (default: OUTPUT_DIR/mv1_step06.h5ad)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for Step 07 CSV tables (default: OUTPUT_DIR)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing target outputs in --output",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _, default_out_dir = get_io_dirs(None, args.output)
    output_dir = default_out_dir.expanduser().resolve()
    if args.input is not None:
        raw_in = args.input.expanduser()
        input_path = raw_in.resolve() if raw_in.is_absolute() else (output_dir / raw_in).resolve()
    else:
        input_path = (output_dir / "mv1_step06.h5ad").resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"[Step 07] Required input checkpoint not found: {input_path.name}"
        )

    _check_no_overwrite(output_dir, list(STEP07_OUTPUT_FILES.values()), args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(str(input_path))
    results = run_step07(adata)
    for key, filename in STEP07_OUTPUT_FILES.items():
        out_path = output_dir / filename
        results[key].to_csv(out_path, index=False)
        print(f"[Step 07] Saved {filename} ({len(results[key])} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
