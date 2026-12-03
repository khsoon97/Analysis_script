#!/usr/bin/env python3
"""CODEX Step 01: Data preprocessing, QC filtering, and standardized lineage mapping.

Inputs:
  - INPUT_DIR/cells_expression.csv (or optional pre-converted H5AD via --raw-h5ad)
  - INPUT_DIR/cells_annotation.csv
  - INPUT_DIR/cells_metadata.csv

Outputs:
  - OUTPUT_DIR/mv1_step01.h5ad

Usage:
  INPUT_DIR=/path/to/sbiad565 OUTPUT_DIR=./outputs python codex/step01_prepare.py [--overwrite]
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import scanpy as sc

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from codex_common import (
    get_io_dirs,
    map_subtype,
    refine_broad_for_subtyping,
    rename_tissue_samples,
)

# ── Configuration ────────────────────────────────────────────────────────────
STEP01_PREPROCESS_VERSION = "2026-05-15_exact_missing_label_v1"
EXCLUDED_FEATURES = ["DAPI", "Histone", "Hoechst", "DRAQ5", "Blank", "Empty"]
REQUIRED_ANNOTATION_COLUMNS = (
    "unique_cell_id",
    "x",
    "y",
    "unique_region",
    "PatientID",
    "Merged_final",
)
REQUIRED_METADATA_COLUMNS = ("PatientID", "Entity")


# ── Input Validation and Loading ─────────────────────────────────────────────
def _validate_csv_columns(path: Path, required_columns: Sequence[str], label: str) -> None:
    """Validate that required header columns exist before loading full CSVs."""
    header = pd.read_csv(path, nrows=0)
    missing = [col for col in required_columns if col not in header.columns]
    if missing:
        raise ValueError(
            f"{label} ({path.name}) is missing required columns: {missing}"
        )


def _load_expression_from_csv(
    expr_path: Path, valid_cell_ids: set[str], chunksize: int = 250_000
) -> sc.AnnData:
    """Load S-BIAD565 cells_expression.csv into float64 AnnData, filtering excluded channels."""
    header = pd.read_csv(expr_path, nrows=0)
    if header.shape[1] < 2:
        raise ValueError(
            f"Expression CSV must contain an index column and marker columns: {expr_path.name}"
        )
    id_col = header.columns[0]
    marker_cols = [
        c for c in header.columns[1:] if not any(x in c for x in EXCLUDED_FEATURES)
    ]
    if not marker_cols:
        raise ValueError(
            f"Expression CSV contains no retained marker columns after filtering: {expr_path.name}"
        )
    dtypes: dict[str, object] = {id_col: str}
    dtypes.update({c: np.float64 for c in marker_cols})

    chunks_x: list[np.ndarray] = []
    chunks_id: list[pd.Index] = []
    seen_expr_ids: set[str] = set()
    for chunk in pd.read_csv(
        expr_path,
        usecols=[id_col, *marker_cols],
        dtype=dtypes,
        chunksize=chunksize,
    ):
        raw_ids = chunk[id_col]
        if raw_ids.isna().any():
            raise ValueError(f"Expression CSV ({expr_path.name}) contains missing cell IDs.")
        cell_ids = raw_ids.astype(str)
        if cell_ids.str.strip().eq("").any():
            raise ValueError(f"Expression CSV ({expr_path.name}) contains blank cell IDs.")
        id_values = cell_ids.tolist()
        n_before = len(seen_expr_ids)
        seen_expr_ids.update(id_values)
        if len(seen_expr_ids) != n_before + len(id_values):
            raise ValueError(f"Expression CSV ({expr_path.name}) contains duplicate cell IDs.")
        keep = cell_ids.isin(valid_cell_ids)
        if keep.any():
            sub = chunk.loc[keep]
            chunks_id.append(pd.Index(sub[id_col].astype(str).to_numpy()))
            chunks_x.append(sub[marker_cols].to_numpy(dtype=np.float64, copy=True))

    if not chunks_x:
        raise ValueError(f"No overlapping cell IDs found between {expr_path.name} and annotations.")

    X = np.vstack(chunks_x)
    obs_names = chunks_id[0].append(chunks_id[1:]) if len(chunks_id) > 1 else chunks_id[0]
    return sc.AnnData(
        X=X,
        obs=pd.DataFrame(index=obs_names),
        var=pd.DataFrame(index=pd.Index(marker_cols, dtype=str)),
    )


# ── Main Pipeline ────────────────────────────────────────────────────────────
def run_step01(
    input_dir: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
    raw_h5ad: str | None = None,
) -> Path:
    """Clean raw S-BIAD565 CODEX inputs, remove debris/nuclear markers, and map lineages."""
    out_path = output_dir / "mv1_step01.h5ad"
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Step01 output already exists: {out_path.name}. Pass --overwrite to replace it."
        )
    annot_path = input_dir / "cells_annotation.csv"
    metadata_path = input_dir / "cells_metadata.csv"
    expr_path = input_dir / (raw_h5ad if raw_h5ad else "cells_expression.csv")
    for req in (expr_path, annot_path, metadata_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required Step01 input not found: {req.name}")

    _validate_csv_columns(annot_path, REQUIRED_ANNOTATION_COLUMNS, "Annotation CSV")
    _validate_csv_columns(metadata_path, REQUIRED_METADATA_COLUMNS, "Metadata CSV")

    annot_df = pd.read_csv(
        annot_path,
        usecols=list(REQUIRED_ANNOTATION_COLUMNS),
        dtype={"unique_cell_id": str},
    )
    if annot_df["unique_cell_id"].isna().any():
        raise ValueError(f"Annotation CSV ({annot_path.name}) contains missing unique_cell_id values.")
    if annot_df["unique_cell_id"].astype(str).str.strip().eq("").any():
        raise ValueError(f"Annotation CSV ({annot_path.name}) contains blank unique_cell_id values.")
    if not annot_df["unique_cell_id"].is_unique:
        raise ValueError(
            f"Annotation CSV ({annot_path.name}) must contain unique unique_cell_id values."
        )
    if annot_df["PatientID"].isna().any():
        raise ValueError(f"Annotation CSV ({annot_path.name}) contains missing PatientID values.")

    meta_df = pd.read_csv(metadata_path, usecols=list(REQUIRED_METADATA_COLUMNS))
    if meta_df["PatientID"].isna().any():
        raise ValueError(f"Metadata CSV ({metadata_path.name}) contains missing PatientID values.")
    if not meta_df["PatientID"].is_unique:
        raise ValueError(
            f"Metadata CSV ({metadata_path.name}) must contain unique PatientID values."
        )
    unmatched_patients = sorted(
        set(annot_df["PatientID"].astype(str)) - set(meta_df["PatientID"].astype(str))
    )
    if unmatched_patients:
        raise ValueError(
            f"Annotation CSV ({annot_path.name}) contains PatientIDs absent from "
            f"metadata CSV ({metadata_path.name}): {unmatched_patients[:10]}"
        )

    annot_df.rename(
        columns={"x": "X_centroid", "y": "Y_centroid", "unique_region": "Run_Tissue_name"},
        inplace=True,
    )
    meta_df.rename(columns={"Entity": "Disease"}, inplace=True)
    df_merged = pd.merge(annot_df, meta_df, on="PatientID", how="inner").set_index(
        "unique_cell_id"
    )
    df_merged.index = df_merged.index.astype(str)

    label_raw = df_merged["Merged_final"]
    label_clean = label_raw.astype("string").str.strip()
    na_mask = (
        label_raw.isna()
        | label_clean.eq("")
        | label_clean.str.fullmatch(r"(na|nan)", case=False, na=False)
    )
    if na_mask.any():
        df_merged = df_merged[~na_mask].copy()

    if raw_h5ad:
        adata = sc.read_h5ad(expr_path)
        adata.obs_names = adata.obs_names.astype(str)
        if not adata.obs_names.is_unique:
            raise ValueError(f"Raw H5AD ({expr_path.name}) must contain unique obs_names.")
        common_cells = adata.obs_names.intersection(df_merged.index)
        adata = adata[common_cells].copy()
        valid_features = [
            c for c in adata.var_names if not any(x in c for x in EXCLUDED_FEATURES)
        ]
        adata = adata[:, valid_features].copy()
    else:
        adata = _load_expression_from_csv(expr_path, set(df_merged.index))

    df_merged = df_merged.loc[adata.obs_names]

    df_merged["GT_Subtype"] = df_merged["Merged_final"].apply(map_subtype)
    df_merged["GT_Lineage_Broad"] = df_merged["GT_Subtype"].apply(
        refine_broad_for_subtyping
    )
    adata.obs = rename_tissue_samples(df_merged)

    adata.uns["STEP01_PREPROCESS_VERSION"] = STEP01_PREPROCESS_VERSION
    adata.uns["STEP01_MISSING_LABEL_RULE"] = "isna, blank string, or exact fullmatch: na|nan"

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "mv1_step01.h5ad"
    adata.write_h5ad(out_path)
    del adata
    gc.collect()
    return out_path


# ── CLI Entrypoint ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--raw-h5ad",
        default=None,
        help=(
            "Optional pre-converted raw expression H5AD filename inside INPUT_DIR "
            "(default: read cells_expression.csv directly)"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing outputs",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    in_dir, out_dir = get_io_dirs(args.input_dir, args.output_dir)
    out_path = run_step01(in_dir, out_dir, overwrite=args.overwrite, raw_h5ad=args.raw_h5ad)
    print(f"Step01 complete: {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
