#!/usr/bin/env python3
"""scRNA Preprocessing: Cohort QC, normalization, and CODEX gene-proxy preparation.

Prepares the Roider (VRJUNV) and GSE182434 scRNA-seq cohorts from raw count
inputs, joins reference annotations, performs QC and log-normalization, and
computes CODEX-to-gene proxy features ordered by the fixed-signature support.

Inputs:
    - OUTPUT_DIR/combined_fixed_class_direction_signature_features.csv
    - Roider (VRJUNV) in INPUT_DIR: sample_sheet.csv, AnnotationBcells.csv,
      Annotation_Tcells.csv, and per-sample 10x matrices in either flat layout
      (matrix_file/barcodes_file/genes_or_features_file columns in sample_sheet.csv)
      or native heiDATA nested layout (<SampleName>/<SampleName>/ or <SampleName>/).
    - GSE182434 in INPUT_DIR: GSE182434_raw_count_matrix.txt.gz,
      GSE182434_cell_annotation.txt.gz.

Outputs (to OUTPUT_DIR):
    - Roider: 01_roider_codex_proxy_features.h5ad,
      Roider__codex_gene_proxy_coverage.csv, step09_input_manifest.json,
      AnnotationBcells_curated.csv, Annotation_Tcells_curated.csv,
      annotation_conflicting_B_T_keys.csv.
    - GSE182434: 01_gse182434_codex_proxy_features.h5ad,
      GSE182434__codex_gene_proxy_coverage.csv, step10_input_manifest.json.

Usage:
    INPUT_DIR=/path/to/scrna OUTPUT_DIR=/path/to/outputs \\
        python scrna/scrna_preprocess.py --dataset {roider,gse182434,all} [--overwrite]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype
import scanpy as sc
from scipy.io import mmread
import scipy.sparse as sp
from tqdm.auto import tqdm

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from scrna_fixed_signature import write_prepared_input_manifest


# ── Configuration & Runtime I/O ──────────────────────────────────────────────

CACHE_STAGE_KEY = "direct_transfer_cache_stage"
ROIDER_RAW_CACHE_STAGE = "raw_with_reference_curated_v2"
ROIDER_PROCESSED_CACHE_STAGE = "processed_umap_curated_v2"
ROIDER_FEATURE_CACHE_STAGE = "codex_proxy_features_curated_v2"
GSE182434_QC_CACHE_STAGE = "gse182434_qc_umap_v1"
GSE182434_FEATURE_CACHE_STAGE = "gse182434_codex_proxy_features_v2_qc"

CODEX_BROAD_LABEL_ORDER = [
    "B cells",
    "Myeloid cells",
    "NK cells",
    "Stromal cells",
    "T cells",
]
DISPLAY_BROAD_LABEL_ORDER = [
    "B_cells",
    "Myeloid_cells",
    "NK_cells",
    "Stromal_cells",
    "T_cells",
]
T_SUBTYPE_LABEL_ORDER = ["TH", "TFH", "TREG", "CD8T"]
T_SUBTYPE_ANNOTATION_LABEL_ORDER = ["TH", "TFH", "TPR", "TREG", "CD8T", "CD4_CTL"]
T_SUBTYPE_DISPLAY_ORDER = T_SUBTYPE_ANNOTATION_LABEL_ORDER + [
    "Non_T_cells",
    "Missing",
    "Not_evaluated",
]

BROAD_DISPLAY_MAP = {
    "B cells": "B_cells",
    "Myeloid cells": "Myeloid_cells",
    "NK cells": "NK_cells",
    "Stromal cells": "Stromal_cells",
    "T cells": "T_cells",
    "B_cells": "B_cells",
    "Myeloid_cells": "Myeloid_cells",
    "NK_cells": "NK_cells",
    "Stromal_cells": "Stromal_cells",
    "T_cells": "T_cells",
}
DISPLAY_TO_CODEX_BROAD_MAP = {
    v: k for k, v in BROAD_DISPLAY_MAP.items() if k in CODEX_BROAD_LABEL_ORDER
}

GSE182434_CELLTYPE_TO_DISPLAY = {
    "B cells": "B_cells",
    "Plasma cells": "B_cells",
    "T cells CD8": "T_cells",
    "T cells CD4": "T_cells",
    "Tregs": "T_cells",
    "TFH": "T_cells",
    "Monocytes and Macrophages": "Myeloid_cells",
    "NK cells": "NK_cells",
}

GSE182434_CELLTYPE_TO_T_SUBTYPE = {
    "T cells CD8": "CD8T",
    "T cells CD4": "TH",
    "Tregs": "TREG",
    "TFH": "TFH",
}

GSE182434_CANDIDATE_TO_DISPLAY = {
    "B_cells": "B_cells",
    "T_cells": "T_cells",
    "Myeloid": "Myeloid_cells",
    "Myeloid_cells": "Myeloid_cells",
    "NK": "NK_cells",
    "NK_cells": "NK_cells",
}

T_SUBTYPE_DISPLAY_MAP = {
    "TH": "TH",
    "Th": "TH",
    "TFH": "TFH",
    "Tfh": "TFH",
    "TPR": "TPR",
    "Tpr": "TPR",
    "TREG": "TREG",
    "Treg": "TREG",
    "Tregs": "TREG",
    "TTOX": "CD8T",
    "CD8T": "CD8T",
    "CD4_CTL": "CD4_CTL",
    "CTL": "CD4_CTL",
}

CODEX_T_SUBTYPE_TO_DISPLAY = {
    "Th": "TH",
    "Tfh": "TFH",
    "Tpr": "TPR",
    "Treg": "TREG",
    "CD8T": "CD8T",
    "CD4_CTL": "CD4_CTL",
}

CODEX_TO_SCRNA_GENES = {
    "BCL6": ["BCL6"],
    "GATA3": ["GATA3"],
    "CXCR5": ["CXCR5"],
    "Tbet": ["TBX21"],
    "CD62L": ["SELL"],
    "TIM3": ["HAVCR2"],
    "CD134": ["TNFRSF4"],
    "IL10": ["IL10"],
    "CTLA4": ["CTLA4"],
    "CXCL13": ["CXCL13"],
    "PD1": ["PDCD1"],
    "LAG3": ["LAG3"],
    "CD45RO": ["PTPRC"],
    "ICOS": ["ICOS"],
    "CD69": ["CD69"],
    "CD45RA": ["PTPRC"],
    "GRZB": ["GZMB"],
    "CD44": ["CD44"],
    "PAX5": ["PAX5"],
    "FOXP3": ["FOXP3"],
    "CD45": ["PTPRC"],
    "CD20": ["MS4A1"],
    "CD79a": ["CD79A"],
    "CD21": ["CR2"],
    "CD38": ["CD38"],
    "lambda": ["IGLC1", "IGLC2", "IGLC3", "IGLC6", "IGLC7"],
    "kappa": ["IGKC", "IGKV1-5", "IGKV1-39", "IGKV3-20"],
    "CD3": ["CD3D", "CD3E", "CD3G"],
    "CD7": ["CD7"],
    "CD5": ["CD5"],
    "CD4": ["CD4"],
    "CD8": ["CD8A", "CD8B"],
    "CD56": ["NCAM1"],
    "CD57": ["B3GAT1"],
    "CD25": ["IL2RA"],
    "CD11b": ["ITGAM"],
    "CD15": ["FUT4"],
    "CD14": ["CD14"],
    "CD16": ["FCGR3A", "FCGR3B"],
    "CD68": ["CD68"],
    "CD163": ["CD163"],
    "CD206": ["MRC1"],
    "CD11c": ["ITGAX"],
    "MCT": ["TPSAB1", "TPSB2", "CPA3"],
    "CD34": ["CD34"],
    "CD31": ["PECAM1"],
    "CD90": ["THY1"],
    "PDPN": ["PDPN"],
    "HLA-DR": ["HLA-DRA", "HLA-DRB1", "HLA-DRB5"],
    "Ki67": ["MKI67"],
}

ROIDER_ORIGINAL_PAPER_QC_RULES = {
    "DLBCL1": {"low_n_gene": 200, "high_n_gene": 4000, "max_pc_mito": 0.05},
    "DLBCL2": {"low_n_gene": 200, "high_n_gene": 3000, "max_pc_mito": 0.05},
    "DLBCL3": {"low_n_gene": 200, "high_n_gene": 5000, "max_pc_mito": 0.05},
    "tFL1": {"low_n_gene": 200, "high_n_gene": 2500, "max_pc_mito": 0.05},
    "tFL2": {"low_n_gene": 600, "high_n_gene": 2500, "max_pc_mito": 0.05},
    "FL1": {"low_n_gene": 200, "high_n_gene": 2500, "max_pc_mito": 0.05},
    "FL2": {"low_n_gene": 200, "high_n_gene": 2500, "max_pc_mito": 0.05},
    "FL3": {"low_n_gene": 200, "high_n_gene": 2000, "max_pc_mito": 0.05},
    "FL4": {"low_n_gene": 600, "high_n_gene": 2500, "max_pc_mito": 0.05},
    "rLN1": {"low_n_gene": 200, "high_n_gene": 2500, "max_pc_mito": 0.05},
    "rLN2": {"low_n_gene": 200, "high_n_gene": 2500, "max_pc_mito": 0.05},
    "rLN3": {"low_n_gene": 200, "high_n_gene": 3000, "max_pc_mito": 0.05},
}


def get_io_dirs() -> tuple[Path, Path]:
    """Resolve INPUT_DIR and OUTPUT_DIR from the current environment."""
    return (
        Path(os.environ.get("INPUT_DIR", ".")),
        Path(os.environ.get("OUTPUT_DIR", "./outputs")),
    )


def _require_curated_roider_annotations() -> None:
    """Reject USE_CURATED_ROIDER_ANNOTATIONS=0 early to match downstream validation."""
    raw_flag = os.environ.get("USE_CURATED_ROIDER_ANNOTATIONS", "1").strip()
    if raw_flag == "0":
        raise ValueError(
            "USE_CURATED_ROIDER_ANNOTATIONS=0 is unsupported because downstream "
            "fixed-signature validation requires curated Roider B and T annotation digests."
        )


def _check_no_overwrite(paths: list[Path], *, overwrite: bool) -> None:
    """Fail closed if any target output already exists unless overwrite is True."""
    if overwrite:
        return
    existing = [Path(path).name for path in paths if Path(path).exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing output files without --overwrite: {existing}"
        )


# ── Roider Reference Annotation Curation ─────────────────────────────────────


def _clean_roider_annotation_table(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Standardize Sample, Barcode, and Population fields in Roider annotation CSV files."""
    required = {"Sample", "Barcode", "Population"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Required {source} annotation columns are missing: {sorted(missing)}"
        )
    out = df.loc[:, ["Sample", "Barcode", "Population"]].copy()
    out["Sample"] = out["Sample"].astype(str).str.strip()
    out["Barcode"] = out["Barcode"].astype(str).str.strip().str.split("-").str[0]
    out["Population"] = out["Population"].astype(str).str.strip()
    out.loc[out["Population"].isin(["", "nan", "None", "<NA>"]), "Population"] = np.nan
    out["annotation_source"] = source
    out["Sample_Barcode"] = out["Sample"] + "_" + out["Barcode"]
    return out


def ensure_roider_curated_annotations(
    *,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Preserve original Roider annotations and save curated annotations excluding conflicts."""
    _require_curated_roider_annotations()
    default_in, default_out = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    out_root = default_out if output_dir is None else Path(output_dir)
    b_raw_path = in_root / "AnnotationBcells.csv"
    t_raw_path = in_root / "Annotation_Tcells.csv"
    b_curated_path = out_root / "AnnotationBcells_curated.csv"
    t_curated_path = out_root / "Annotation_Tcells_curated.csv"
    conflict_path = out_root / "annotation_conflicting_B_T_keys.csv"
    _check_no_overwrite(
        [b_curated_path, t_curated_path, conflict_path],
        overwrite=overwrite,
    )

    out_root.mkdir(parents=True, exist_ok=True)
    b_raw = _clean_roider_annotation_table(
        pd.read_csv(b_raw_path, sep=";"), "B_annotation"
    )
    t_raw = _clean_roider_annotation_table(
        pd.read_csv(t_raw_path, sep=";"), "T_annotation"
    )
    anno = pd.concat([b_raw, t_raw], ignore_index=True, sort=False)

    exact_duplicate_mask = anno.duplicated(
        ["annotation_source", "Sample_Barcode", "Population"], keep="first"
    )
    anno_dedup = anno.loc[~exact_duplicate_mask].copy()
    key_summary = (
        anno_dedup.groupby("Sample_Barcode", observed=False)
        .agg(
            n_rows=("Sample_Barcode", "size"),
            n_sources=("annotation_source", "nunique"),
            n_populations=("Population", "nunique"),
            source_set=(
                "annotation_source",
                lambda s: "|".join(sorted(set(map(str, s)))),
            ),
            population_set=(
                "Population",
                lambda s: "|".join(sorted(set(map(str, s)))),
            ),
        )
        .reset_index()
    )
    conflict_keys = set(
        key_summary.loc[
            (key_summary["n_sources"] > 1) | (key_summary["n_populations"] > 1),
            "Sample_Barcode",
        ]
    )
    conflicts = anno_dedup.loc[anno_dedup["Sample_Barcode"].isin(conflict_keys)].copy()
    curated = anno_dedup.loc[~anno_dedup["Sample_Barcode"].isin(conflict_keys)].copy()

    curated_b = curated.loc[
        curated["annotation_source"].eq("B_annotation"),
        ["Sample", "Barcode", "Population"],
    ].copy()
    curated_t = curated.loc[
        curated["annotation_source"].eq("T_annotation"),
        ["Sample", "Barcode", "Population"],
    ].copy()
    curated_b.to_csv(b_curated_path, sep=";", index=False)
    curated_t.to_csv(t_curated_path, sep=";", index=False)
    conflicts.to_csv(conflict_path, sep=";", index=False)
    return {
        "b_annotation": b_curated_path,
        "t_annotation": t_curated_path,
        "conflicts": conflict_path,
    }


# ── AnnData & Raw Count Loading ──────────────────────────────────────────────


def make_h5ad_string_safe(a: ad.AnnData) -> ad.AnnData:
    """Convert pandas nullable strings to h5ad-compatible objects before saving AnnData."""
    for attr in ("obs", "var"):
        df = getattr(a, attr)
        for col in list(df.columns):
            series = df[col]
            if isinstance(series.dtype, pd.CategoricalDtype):
                categories = series.cat.categories
                if is_string_dtype(categories.dtype):
                    df[col] = series.astype(object).where(series.notna(), np.nan)
            elif is_string_dtype(series.dtype):
                df[col] = series.astype(object).where(series.notna(), np.nan)
    return a


def write_h5ad_safe(a: ad.AnnData, path: Path, cache_stage: str | None = None) -> None:
    """Save h5ad while avoiding nullable-string errors."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if cache_stage is not None:
        a.uns[CACHE_STAGE_KEY] = cache_stage
    make_h5ad_string_safe(a)
    a.write_h5ad(target)


def to_numpy_1d(x) -> np.ndarray:
    """Convert sparse or matrix results to a one-dimensional array."""
    if hasattr(x, "A1"):
        return x.A1
    return np.asarray(x).ravel()


def _read_10x_flat_files(
    matrix_path: Path,
    barcodes_path: Path,
    genes_path: Path,
) -> ad.AnnData:
    """Read one 10x sample from matrix, barcodes, and genes or features files."""
    for path in (matrix_path, barcodes_path, genes_path):
        if not path.is_file():
            raise FileNotFoundError(path.name)
    if matrix_path.suffix == ".gz":
        with gzip.open(matrix_path, "rb") as handle:
            mat = mmread(handle)
    else:
        mat = mmread(matrix_path)
    x = sp.csr_matrix(mat.T, dtype=np.float32)

    barcodes = pd.read_csv(barcodes_path, header=None, sep="\t")[0].astype(str).tolist()
    genes = pd.read_csv(genes_path, header=None, sep="\t")
    if genes.shape[1] >= 3:
        gex_mask = genes[2].astype(str).eq("Gene Expression").to_numpy()
        x = x[:, gex_mask]
        genes = genes.loc[gex_mask].reset_index(drop=True)
    if genes.shape[1] >= 2:
        var_names = genes[1].astype(str).tolist()
        var_df = pd.DataFrame(index=pd.Index(var_names))
        var_df["gene_ids"] = genes[0].astype(str).to_numpy()
        if genes.shape[1] >= 3:
            var_df["feature_types"] = genes[2].astype(str).to_numpy()
    else:
        var_names = genes[0].astype(str).tolist()
        var_df = pd.DataFrame(index=pd.Index(var_names))
        var_df["gene_ids"] = genes[0].astype(str).to_numpy()

    a = ad.AnnData(
        X=x,
        obs=pd.DataFrame(index=pd.Index(barcodes)),
        var=var_df,
    )
    a.var_names_make_unique()
    return a


def _first_existing(directory: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        path = directory / name
        if path.is_file():
            return path
    return None


def _resolve_roider_sample_files(
    sample_row,
    *,
    input_dir: Path,
    use_flat_layout: bool,
) -> tuple[Path, Path, Path]:
    """Resolve 10x matrix, barcodes, and genes/features files for one Roider sample.

    Supports both:
    1. Flat layout: sample_sheet.csv specifies matrix_file, barcodes_file, and
       genes_or_features_file basenames directly inside INPUT_DIR.
    2. Native heiDATA nested layout: <INPUT_DIR>/<SampleName>/<SampleName>/ or
       <INPUT_DIR>/<SampleName>/ containing matrix.mtx(.gz), barcodes.tsv(.gz),
       and features.tsv(.gz) or genes.tsv(.gz).
    """
    sample = str(sample_row.SampleName)
    if use_flat_layout:
        matrix_path = input_dir / Path(str(sample_row.matrix_file)).name
        barcodes_path = input_dir / Path(str(sample_row.barcodes_file)).name
        genes_path = input_dir / Path(str(sample_row.genes_or_features_file)).name
        missing = [p.name for p in (matrix_path, barcodes_path, genes_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing flat 10x input files for {sample}: {missing}"
            )
        return matrix_path, barcodes_path, genes_path

    candidate_dirs = (
        input_dir / sample / sample,
        input_dir / sample,
    )
    for sample_dir in candidate_dirs:
        if not sample_dir.is_dir():
            continue
        matrix_path = _first_existing(sample_dir, ("matrix.mtx.gz", "matrix.mtx"))
        barcodes_path = _first_existing(sample_dir, ("barcodes.tsv.gz", "barcodes.tsv"))
        genes_path = _first_existing(
            sample_dir,
            ("features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv"),
        )
        if matrix_path is not None and barcodes_path is not None and genes_path is not None:
            return matrix_path, barcodes_path, genes_path
    raise FileNotFoundError(
        f"Missing native 10x files for {sample}; expected matrix.mtx[.gz], "
        f"barcodes.tsv[.gz], and features|genes.tsv[.gz] under "
        f"'{sample}/{sample}/' or '{sample}/'."
    )


def read_one_roider_sample(
    sample_row,
    *,
    input_dir: Path | None = None,
    use_flat_layout: bool | None = None,
) -> ad.AnnData:
    """Read one Roider sample 10x matrix and attach sample_sheet metadata."""
    default_in, _ = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    if use_flat_layout is None:
        use_flat_layout = all(
            hasattr(sample_row, col)
            for col in ("matrix_file", "barcodes_file", "genes_or_features_file")
        )
    sample = str(sample_row.SampleName)
    matrix_path, barcodes_path, genes_path = _resolve_roider_sample_files(
        sample_row,
        input_dir=in_root,
        use_flat_layout=use_flat_layout,
    )
    a = _read_10x_flat_files(matrix_path, barcodes_path, genes_path)

    clean_barcodes = [bc.split("-")[0] for bc in a.obs_names]
    a.obs_names = [f"{sample}_{bc}" for bc in clean_barcodes]
    a.obs["Sample"] = sample
    a.obs["Barcode"] = clean_barcodes
    a.obs["Sample_Barcode"] = a.obs_names
    for col in [
        "Tissue",
        "Sex",
        "Entity",
        "Diagnosis",
        "Subclassification",
        "Batch",
        "CellrangerVersion",
    ]:
        if hasattr(sample_row, col):
            a.obs[col] = getattr(sample_row, col)
    return a


def load_roider_raw(
    *,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    curated_annotations: dict[str, Path] | None = None,
    attach_annotations: bool = True,
    overwrite: bool = False,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Read Roider 10x matrices using either flat or native heiDATA nested layout."""
    default_in, default_out = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    out_root = default_out if output_dir is None else Path(output_dir)
    sample_sheet_path = in_root / "sample_sheet.csv"
    if not sample_sheet_path.is_file():
        raise FileNotFoundError(sample_sheet_path.name)
    sample_sheet = pd.read_csv(sample_sheet_path)
    if "SampleName" not in sample_sheet.columns:
        raise ValueError("sample_sheet.csv lacks required column: 'SampleName'")

    flat_cols = {"matrix_file", "barcodes_file", "genes_or_features_file"}
    present_flat = flat_cols.intersection(sample_sheet.columns)
    if present_flat and present_flat != flat_cols:
        missing_flat = sorted(flat_cols - present_flat)
        raise ValueError(
            f"sample_sheet.csv has incomplete flat-layout columns; missing: {missing_flat}"
        )
    use_flat_layout = present_flat == flat_cols

    rows = list(sample_sheet.itertuples(index=False))
    for row in rows:
        _resolve_roider_sample_files(
            row, input_dir=in_root, use_flat_layout=use_flat_layout
        )

    adatas = []
    for row in tqdm(rows, desc="Load Roider 10x samples"):
        adatas.append(
            read_one_roider_sample(
                row, input_dir=in_root, use_flat_layout=use_flat_layout
            )
        )
    a = ad.concat(adatas, join="outer", merge="same", index_unique=None)
    a.obs_names_make_unique()
    if attach_annotations:
        attach_reference_annotations(
            a,
            input_dir=in_root,
            output_dir=out_root,
            curated_annotations=curated_annotations,
            overwrite=overwrite,
        )
    return a, sample_sheet


# ── Reference Annotation Joins ───────────────────────────────────────────────


def _combine_reference_labels(b_ref, t_ref) -> pd.Series:
    """Combine B and T reference labels using object dtype."""
    b = pd.Series(b_ref, index=b_ref.index, dtype=object)
    t = pd.Series(t_ref, index=t_ref.index, dtype=object)
    out = b.where(pd.notna(b), t)
    conflict = b.notna() & t.notna() & b.astype(str).ne(t.astype(str))
    out.loc[conflict] = np.nan
    return out


def _map_or_nan(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    """Leave unmatched mapping results as np.nan."""
    return series.map(
        lambda x: mapping.get(str(x), np.nan) if pd.notna(x) else np.nan
    ).astype(object)


def _map_population_display(series: pd.Series) -> pd.Series:
    """Normalize TTOX to CD8T for analytical display."""
    return series.map(
        lambda x: T_SUBTYPE_DISPLAY_MAP.get(str(x), str(x)) if pd.notna(x) else np.nan
    ).astype(object)


def attach_reference_annotations(
    a: ad.AnnData,
    *,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    curated_annotations: dict[str, Path] | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Attach curated B and T annotation CSV files to obs and create reference columns."""
    _require_curated_roider_annotations()
    default_in, default_out = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    out_root = default_out if output_dir is None else Path(output_dir)
    curated = (
        curated_annotations
        if curated_annotations is not None
        else ensure_roider_curated_annotations(
            input_dir=in_root, output_dir=out_root, overwrite=overwrite
        )
    )
    b_anno = _clean_roider_annotation_table(
        pd.read_csv(curated["b_annotation"], sep=";"), "B_annotation"
    )
    t_anno = _clean_roider_annotation_table(
        pd.read_csv(curated["t_annotation"], sep=";"), "T_annotation"
    )

    a.obs["B_reference"] = a.obs["Sample_Barcode"].map(
        b_anno.set_index("Sample_Barcode")["Population"].to_dict()
    )
    a.obs["T_reference"] = a.obs["Sample_Barcode"].map(
        t_anno.set_index("Sample_Barcode")["Population"].to_dict()
    )
    b_ref = pd.Series(a.obs["B_reference"], index=a.obs.index, dtype=object)
    t_ref = pd.Series(a.obs["T_reference"], index=a.obs.index, dtype=object)
    conflict = b_ref.notna() & t_ref.notna() & b_ref.astype(str).ne(t_ref.astype(str))
    conflict_path = curated["conflicts"]
    if conflict_path is not None and conflict_path.is_file():
        conflict_keys = pd.read_csv(conflict_path, sep=";")["Sample_Barcode"].astype(str)
        conflict = conflict | a.obs["Sample_Barcode"].astype(str).isin(set(conflict_keys))
    a.obs["reference_population_conflict"] = conflict.astype(bool).to_numpy()
    raw_pop = _combine_reference_labels(a.obs["B_reference"], a.obs["T_reference"])
    a.obs["reference_population_raw"] = raw_pop
    a.obs["reference_population"] = _map_population_display(raw_pop)
    a.obs["reference_tcell_subtype"] = _map_or_nan(
        a.obs["reference_population"], {k: k for k in T_SUBTYPE_LABEL_ORDER}
    )
    a.obs["reference_tcell_subtype_display"] = a.obs["reference_tcell_subtype"].astype(
        object
    )

    broad_map = {
        "MalignantB": "B_cells",
        "HealthyB": "B_cells",
        "Myeloid": "Myeloid_cells",
        "TH": "T_cells",
        "TFH": "T_cells",
        "TREG": "T_cells",
        "TTOX": "T_cells",
        "CD8T": "T_cells",
    }
    a.obs["reference_broad_display"] = _map_or_nan(raw_pop, broad_map)
    a.obs["reference_broad_codex"] = _map_or_nan(
        a.obs["reference_broad_display"], DISPLAY_TO_CODEX_BROAD_MAP
    )
    summary = (
        a.obs[
            [
                "Sample",
                "reference_population_raw",
                "reference_population",
                "reference_broad_display",
                "reference_broad_codex",
                "reference_tcell_subtype",
            ]
        ]
        .value_counts(dropna=False)
        .reset_index(name="n")
    )
    return summary


def _validate_gse182434_evaluable_reference_counts(
    a: ad.AnnData,
    *,
    stage: str,
) -> tuple[int, int]:
    """Ensure GSE182434 retains evaluable broad and T-cell subtype cells."""
    if a.n_obs == 0:
        raise ValueError(
            f"GSE182434 has 0 cells remaining ({stage}); cannot publish an empty cohort."
        )
    for col in ("reference_broad_codex", "reference_tcell_subtype"):
        if col not in a.obs:
            raise ValueError(
                f"GSE182434 AnnData lacks required reference column {col} ({stage})."
            )
    n_eval_broad = int(
        a.obs["reference_broad_codex"].isin(CODEX_BROAD_LABEL_ORDER).sum()
    )
    if n_eval_broad == 0:
        raise ValueError(
            f"GSE182434 reference annotation produced 0 evaluable broad-lineage cells "
            f"({stage}); verify CellType labels match GSE182434_CELLTYPE_TO_DISPLAY."
        )
    tcell_mask = a.obs["reference_broad_codex"].eq("T cells")
    n_eval_tcell = int(
        (tcell_mask & a.obs["reference_tcell_subtype"].isin(T_SUBTYPE_LABEL_ORDER)).sum()
    )
    if n_eval_tcell == 0:
        raise ValueError(
            f"GSE182434 reference annotation produced 0 evaluable reference_tcell_subtype "
            f"cells ({stage}); verify T-cell subtype labels "
            f"{sorted(GSE182434_CELLTYPE_TO_T_SUBTYPE)} survive QC."
        )
    return n_eval_broad, n_eval_tcell


def attach_gse182434_reference_annotations(a: ad.AnnData) -> pd.DataFrame:
    """Normalize GSE182434 CellType annotations to CODEX broad and T-cell subtype format."""
    if "CellType" not in a.obs:
        raise ValueError(
            "GSE182434 AnnData lacks the mandatory CellType column required for both "
            "broad and T-cell subtype evaluation (codex_broad_candidate-only "
            "annotations are not supported)."
        )

    raw_pop = a.obs["CellType"].astype(object).where(pd.notna(a.obs["CellType"]), np.nan)
    display = _map_or_nan(raw_pop, GSE182434_CELLTYPE_TO_DISPLAY)
    source_col = "CellType"

    if "codex_broad_candidate" in a.obs:
        candidate = (
            a.obs["codex_broad_candidate"]
            .astype(object)
            .where(pd.notna(a.obs["codex_broad_candidate"]), np.nan)
        )
        a.obs["gse182434_broad_candidate_display"] = _map_or_nan(
            candidate, GSE182434_CANDIDATE_TO_DISPLAY
        )

    a.obs["reference_population_raw"] = raw_pop
    a.obs["reference_population"] = raw_pop
    a.obs["reference_broad_display"] = display
    a.obs["reference_broad_codex"] = _map_or_nan(display, DISPLAY_TO_CODEX_BROAD_MAP)
    a.obs["reference_tcell_subtype"] = _map_or_nan(
        raw_pop, GSE182434_CELLTYPE_TO_T_SUBTYPE
    )
    a.obs["reference_tcell_subtype_display"] = a.obs["reference_tcell_subtype"].astype(
        object
    )
    a.uns["gse182434_reference_source_column"] = source_col

    _validate_gse182434_evaluable_reference_counts(
        a, stage="reference annotation attachment"
    )

    summary_cols = [
        "reference_population_raw",
        "reference_broad_display",
        "reference_broad_codex",
        "reference_tcell_subtype",
    ]
    for col in ["Sample", "Patient", "TumorNormal", "Tissue", "COO"]:
        if col in a.obs and col not in summary_cols:
            summary_cols.insert(0, col)
    summary = a.obs[summary_cols].value_counts(dropna=False).reset_index(name="n")
    return summary


def load_gse182434_cell_annotation(*, input_dir: Path | None = None) -> pd.DataFrame:
    """Read the GSE182434 cell-annotation text file."""
    default_in, _ = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    anno_path = in_root / "GSE182434_cell_annotation.txt.gz"
    if not anno_path.is_file():
        raise FileNotFoundError(anno_path.name)
    annotation = pd.read_csv(anno_path, sep="\t")
    annotation.columns = [str(col).strip() for col in annotation.columns]
    if "ID" not in annotation.columns:
        raise ValueError(f"GSE182434 annotations lack an ID column: {anno_path.name}")
    if "CellType" not in annotation.columns:
        raise ValueError(
            f"GSE182434 annotations lack the mandatory CellType column: {anno_path.name}"
        )
    annotation["ID"] = annotation["ID"].astype(str)
    return annotation


def load_gse182434_raw_counts_from_text(*, input_dir: Path | None = None) -> ad.AnnData:
    """Create AnnData from GSE182434 raw count and annotation text files."""
    default_in, _ = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    matrix_path = in_root / "GSE182434_raw_count_matrix.txt.gz"
    anno_path = in_root / "GSE182434_cell_annotation.txt.gz"
    if not matrix_path.is_file():
        raise FileNotFoundError(matrix_path.name)

    print(f"Loading GSE182434 raw count matrix: {matrix_path.name}")
    counts = pd.read_csv(matrix_path, sep="\t", index_col=0)
    counts.index = counts.index.astype(str)
    counts.columns = counts.columns.astype(str)

    x = sp.csr_matrix(counts.T.to_numpy(dtype=np.float32, copy=False))
    a = ad.AnnData(
        X=x,
        obs=pd.DataFrame(index=pd.Index(counts.columns, name="cell_id")),
        var=pd.DataFrame(index=pd.Index(counts.index, name="gene")),
    )
    a.obs_names_make_unique()
    a.var_names_make_unique()

    annotation = load_gse182434_cell_annotation(input_dir=in_root).set_index("ID")
    a.obs = a.obs.join(annotation, how="left")
    a.uns["raw_source_matrix"] = matrix_path.name
    a.uns["raw_source_annotation"] = anno_path.name
    return a


# ── Quality Control, Normalization & UMAP Embedding ──────────────────────────


def add_qc_metrics(a: ad.AnnData) -> None:
    """Calculate QC metrics directly from a sparse matrix."""
    gene_upper = pd.Index(a.var_names).str.upper()
    mt_mask = np.asarray(gene_upper.str.startswith("MT-"), dtype=bool)
    ribo_mask = np.asarray(gene_upper.str.startswith(("RPS", "RPL")), dtype=bool)
    x = a.X
    if sp.issparse(x):
        total_counts = to_numpy_1d(x.sum(axis=1))
        n_genes = to_numpy_1d((x > 0).sum(axis=1))
        mt_counts = (
            to_numpy_1d(x[:, mt_mask].sum(axis=1))
            if mt_mask.any()
            else np.zeros(a.n_obs)
        )
        ribo_counts = (
            to_numpy_1d(x[:, ribo_mask].sum(axis=1))
            if ribo_mask.any()
            else np.zeros(a.n_obs)
        )
    else:
        x_arr = np.asarray(x)
        total_counts = x_arr.sum(axis=1)
        n_genes = (x_arr > 0).sum(axis=1)
        mt_counts = x_arr[:, mt_mask].sum(axis=1) if mt_mask.any() else np.zeros(a.n_obs)
        ribo_counts = (
            x_arr[:, ribo_mask].sum(axis=1) if ribo_mask.any() else np.zeros(a.n_obs)
        )
    a.obs["n_genes_by_counts"] = n_genes.astype(int)
    a.obs["total_counts"] = total_counts.astype(float)
    a.obs["pct_counts_mt"] = (
        np.divide(
            mt_counts,
            total_counts,
            out=np.zeros_like(total_counts, dtype=float),
            where=total_counts > 0,
        )
        * 100
    )
    a.obs["pct_counts_ribo"] = (
        np.divide(
            ribo_counts,
            total_counts,
            out=np.zeros_like(total_counts, dtype=float),
            where=total_counts > 0,
        )
        * 100
    )


def preprocess_gse182434_for_transfer(
    *,
    input_dir: Path | None = None,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Recompute QC filtering, normalization, and PCA/UMAP from GSE182434 raw counts."""
    default_in, _ = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    a0 = load_gse182434_raw_counts_from_text(input_dir=in_root)
    attach_gse182434_reference_annotations(a0)

    required_qc_cols = {"n_genes_by_counts", "total_counts", "pct_counts_mt"}
    if not required_qc_cols.issubset(a0.obs.columns):
        add_qc_metrics(a0)

    sample_key = (
        a0.obs["Sample"].astype("string")
        if "Sample" in a0.obs
        else pd.Series("GSE182434", index=a0.obs.index, dtype="string")
    )
    high_gene_cutoff = (
        a0.obs.groupby(sample_key)["n_genes_by_counts"].quantile(0.995).astype(float)
    )
    a0.obs["sample_high_gene_cutoff"] = sample_key.map(high_gene_cutoff).astype("float64")
    a0.obs["sample_high_gene_cutoff"] = a0.obs["sample_high_gene_cutoff"].fillna(
        float(a0.obs["n_genes_by_counts"].quantile(0.995))
    )
    qc_mask = (
        (a0.obs["n_genes_by_counts"] >= 200)
        & (a0.obs["pct_counts_mt"] <= 5)
        & (a0.obs["n_genes_by_counts"] <= a0.obs["sample_high_gene_cutoff"])
    )
    qc_summary = {
        "input_raw_matrix": "GSE182434_raw_count_matrix.txt.gz",
        "input_cell_annotation": "GSE182434_cell_annotation.txt.gz",
        "n_cells_before_qc": int(a0.n_obs),
        "n_cells_after_qc": int(qc_mask.sum()),
        "removed_cells": int((~qc_mask).sum()),
        "min_n_genes_by_counts": 200,
        "max_pct_counts_mt": 5,
        "high_gene_cutoff_rule": "per-sample n_genes_by_counts 99.5 percentile",
    }

    a = a0[qc_mask.to_numpy()].copy()
    _validate_gse182434_evaluable_reference_counts(a, stage="post-QC filtering")
    sc.pp.filter_genes(a, min_cells=3)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    a.raw = a.copy()
    hvg_kwargs: dict[str, object] = {"n_top_genes": 3000}
    if "Sample" in a.obs:
        hvg_kwargs["batch_key"] = "Sample"
    sc.pp.highly_variable_genes(a, **hvg_kwargs)
    a = a[:, np.asarray(a.var["highly_variable"]).astype(bool)].copy()
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=50, svd_solver="arpack")
    sc.pp.neighbors(a, n_neighbors=15, n_pcs=40)
    sc.tl.umap(a, random_state=0)
    try:
        sc.tl.leiden(a, resolution=0.8, key_added="leiden_0_8")
    except Exception as exc:
        print(f"Skipping Leiden clustering: {exc}")
    summary = attach_gse182434_reference_annotations(a)
    a.uns["gse182434_qc_summary"] = qc_summary
    a.uns["gse182434_processing_note"] = (
        "QC was calculated directly from GSE182434 raw count text. QC-passing cells "
        "were normalized and log1p-transformed, then the full-gene raw layer and "
        "HVG-based UMAP were recomputed."
    )
    return a, summary


def preprocess_roider_for_transfer(
    a: ad.AnnData,
    *,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    curated_annotations: dict[str, Path] | None = None,
    attach_annotations: bool | None = None,
    overwrite: bool = False,
) -> ad.AnnData:
    """Perform QC, normalization, and UMAP before creating CODEX marker proxies."""
    add_qc_metrics(a)

    sample_key = a.obs["Sample"].astype("string")
    high_gene_cutoff = (
        a.obs.groupby(sample_key)["n_genes_by_counts"].quantile(0.995).astype(float)
    )
    a.obs["sample_high_gene_cutoff"] = sample_key.map(high_gene_cutoff).astype("float64")
    a.obs["sample_high_gene_cutoff"] = a.obs["sample_high_gene_cutoff"].fillna(
        float(a.obs["n_genes_by_counts"].quantile(0.995))
    )
    qc_mask = (
        (a.obs["n_genes_by_counts"] >= 200)
        & (a.obs["pct_counts_mt"] <= 5)
        & (a.obs["n_genes_by_counts"] <= a.obs["sample_high_gene_cutoff"])
    )
    a = a[qc_mask].copy()

    sc.pp.filter_genes(a, min_cells=3)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    a.raw = a
    sc.pp.highly_variable_genes(a, n_top_genes=3000, batch_key="Sample")
    a = a[:, np.asarray(a.var["highly_variable"]).astype(bool)].copy()
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=50, svd_solver="arpack")
    sc.pp.neighbors(a, n_neighbors=15, n_pcs=40)
    sc.tl.umap(a, random_state=0)
    try:
        sc.tl.leiden(a, resolution=0.8, key_added="leiden_0_8")
    except Exception as exc:
        print(f"Skipping Leiden clustering: {exc}")
    should_attach = (
        attach_annotations
        if attach_annotations is not None
        else "reference_broad_codex" not in a.obs.columns
    )
    if should_attach:
        attach_reference_annotations(
            a,
            input_dir=input_dir,
            output_dir=output_dir,
            curated_annotations=curated_annotations,
            overwrite=overwrite,
        )
    return a


# ── CODEX Marker-to-Gene Proxy Construction ──────────────────────────────────


def get_source_for_gene_features(a: ad.AnnData):
    """Prefer the raw log-normalized full-gene matrix for marker-proxy calculations."""
    return a.raw if a.raw is not None else a


def build_codex_gene_proxy_coverage(
    a: ad.AnnData, feature_names: list[str]
) -> pd.DataFrame:
    """Tabulate the matching status of CODEX markers and scRNA gene proxies."""
    source = get_source_for_gene_features(a)
    var_names = pd.Index(source.var_names)
    upper_to_name: dict[str, str] = {}
    for gene in var_names:
        upper_to_name.setdefault(str(gene).upper(), str(gene))

    coverage_rows = []
    for marker in feature_names:
        requested = CODEX_TO_SCRNA_GENES.get(marker, [marker])
        present = [
            upper_to_name[g.upper()] for g in requested if g.upper() in upper_to_name
        ]
        coverage_rows.append(
            {
                "codex_marker": marker,
                "feature_col": f"codex_{marker}",
                "requested_genes": "|".join(requested),
                "present_genes": "|".join(present),
                "covered": bool(present),
                "n_present_genes": len(present),
            }
        )
    return pd.DataFrame(coverage_rows)


def add_codex_proxy_features(
    a: ad.AnnData,
    feature_names: list[str],
    *,
    feature_h5ad: Path,
    coverage_csv: Path,
    cache_stage: str = ROIDER_FEATURE_CACHE_STAGE,
    overwrite: bool = False,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Add scRNA gene-proxy features to obs in CODEX marker-name order."""
    feature_h5ad = Path(feature_h5ad)
    coverage_csv = Path(coverage_csv)
    _check_no_overwrite([feature_h5ad, coverage_csv], overwrite=overwrite)
    feature_h5ad.parent.mkdir(parents=True, exist_ok=True)
    coverage_csv.parent.mkdir(parents=True, exist_ok=True)

    source = get_source_for_gene_features(a)
    var_names = pd.Index(source.var_names)
    upper_to_name: dict[str, str] = {}
    for gene in var_names:
        upper_to_name.setdefault(str(gene).upper(), str(gene))

    coverage_rows = []
    for marker in tqdm(feature_names, desc="CODEX marker -> scRNA proxy feature"):
        requested = CODEX_TO_SCRNA_GENES.get(marker, [marker])
        present = [
            upper_to_name[g.upper()] for g in requested if g.upper() in upper_to_name
        ]
        col = f"codex_{marker}"
        if present:
            x = source[:, present].X
            if sp.issparse(x):
                vals = to_numpy_1d(x.mean(axis=1))
            else:
                vals = np.asarray(x).mean(axis=1)
            a.obs[col] = vals.astype(float)
        else:
            a.obs[col] = 0.0
        coverage_rows.append(
            {
                "codex_marker": marker,
                "feature_col": col,
                "requested_genes": "|".join(requested),
                "present_genes": "|".join(present),
                "covered": bool(present),
                "n_present_genes": len(present),
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(coverage_csv, index=False)
    write_h5ad_safe(a, feature_h5ad, cache_stage=cache_stage)
    return a, coverage


def prepare_roider_feature_from_raw(
    feature_names: list[str],
    *,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    overwrite: bool = False,
) -> tuple[ad.AnnData, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rebuild QC, UMAP, and CODEX proxy features from raw Roider 10x data."""
    _require_curated_roider_annotations()
    default_in, default_out = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    out_root = default_out if output_dir is None else Path(output_dir)
    feature_h5ad = out_root / "01_roider_codex_proxy_features.h5ad"
    coverage_csv = out_root / "Roider__codex_gene_proxy_coverage.csv"
    _check_no_overwrite([feature_h5ad, coverage_csv], overwrite=overwrite)
    curated = ensure_roider_curated_annotations(
        input_dir=in_root, output_dir=out_root, overwrite=overwrite
    )
    out_root.mkdir(parents=True, exist_ok=True)
    adata_raw, sample_sheet = load_roider_raw(
        input_dir=in_root,
        output_dir=out_root,
        curated_annotations=curated,
        attach_annotations=False,
        overwrite=overwrite,
    )
    reference_summary = attach_reference_annotations(
        adata_raw,
        input_dir=in_root,
        output_dir=out_root,
        curated_annotations=curated,
        overwrite=overwrite,
    )
    adata = preprocess_roider_for_transfer(
        adata_raw,
        input_dir=in_root,
        output_dir=out_root,
        curated_annotations=curated,
        attach_annotations=False,
        overwrite=overwrite,
    )
    adata_feature, coverage = add_codex_proxy_features(
        adata,
        feature_names=feature_names,
        feature_h5ad=feature_h5ad,
        coverage_csv=coverage_csv,
        cache_stage=ROIDER_FEATURE_CACHE_STAGE,
        overwrite=overwrite,
    )
    return adata_feature, coverage, sample_sheet, reference_summary


def add_gse182434_codex_proxy_features(
    feature_names: list[str],
    *,
    a: ad.AnnData | None = None,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    overwrite: bool = False,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Create CODEX marker gene-proxy features for GSE182434."""
    default_in, default_out = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    out_root = default_out if output_dir is None else Path(output_dir)
    feature_h5ad = out_root / "01_gse182434_codex_proxy_features.h5ad"
    coverage_csv = out_root / "GSE182434__codex_gene_proxy_coverage.csv"
    _check_no_overwrite([feature_h5ad, coverage_csv], overwrite=overwrite)
    if a is None:
        a, _ = preprocess_gse182434_for_transfer(input_dir=in_root)
    _validate_gse182434_evaluable_reference_counts(a, stage="pre-H5AD export")
    out_root.mkdir(parents=True, exist_ok=True)
    return add_codex_proxy_features(
        a,
        feature_names=feature_names,
        feature_h5ad=feature_h5ad,
        coverage_csv=coverage_csv,
        cache_stage=GSE182434_FEATURE_CACHE_STAGE,
        overwrite=overwrite,
    )


# ── Cohort Preparation Orchestration & CLI ───────────────────────────────────


def _read_signature_feature_order(output_dir: Path) -> tuple[Path, list[str]]:
    signature_table = output_dir / "combined_fixed_class_direction_signature_features.csv"
    if not signature_table.is_file():
        raise FileNotFoundError(signature_table.name)
    signature = pd.read_csv(signature_table, float_precision="round_trip")
    feature_names = (
        signature.sort_values(["feature_position", "feature"], kind="mergesort")[
            "feature"
        ]
        .drop_duplicates()
        .astype(str)
        .tolist()
    )
    return signature_table, feature_names


def run_roider(
    *,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Prepare Roider (VRJUNV) scRNA CODEX proxy features and handoff manifest."""
    _require_curated_roider_annotations()
    default_in, default_out = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    out_root = default_out if output_dir is None else Path(output_dir)
    feature_h5ad = out_root / "01_roider_codex_proxy_features.h5ad"
    coverage_csv = out_root / "Roider__codex_gene_proxy_coverage.csv"
    manifest_path = out_root / "step09_input_manifest.json"
    _check_no_overwrite(
        [feature_h5ad, coverage_csv, manifest_path], overwrite=overwrite
    )
    out_root.mkdir(parents=True, exist_ok=True)

    signature_table, feature_names = _read_signature_feature_order(out_root)
    adata_feature, coverage, _, _ = prepare_roider_feature_from_raw(
        feature_names,
        input_dir=in_root,
        output_dir=out_root,
        overwrite=overwrite,
    )
    curated_paths = {
        "b_annotation_curated": out_root / "AnnotationBcells_curated.csv",
        "t_annotation_curated": out_root / "Annotation_Tcells_curated.csv",
        "conflicting_b_t_keys": out_root / "annotation_conflicting_B_T_keys.csv",
    }
    manifest = write_prepared_input_manifest(
        manifest_path,
        stage="Step09",
        dataset="Roider",
        feature_h5ad=feature_h5ad,
        coverage_csv=coverage_csv,
        signature_table=signature_table,
        feature_names=feature_names,
        adata=adata_feature,
        curated_annotation_paths=curated_paths,
        overwrite=overwrite,
    )
    return {
        "dataset": "Roider",
        "stage": "Step09",
        "status": manifest["status"],
        "n_obs": int(adata_feature.n_obs),
        "n_features": int(len(coverage)),
        "feature_h5ad": feature_h5ad.name,
        "coverage_csv": coverage_csv.name,
        "input_manifest": manifest_path.name,
    }


def run_gse182434(
    *,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Prepare GSE182434 scRNA CODEX proxy features and handoff manifest."""
    default_in, default_out = get_io_dirs()
    in_root = default_in if input_dir is None else Path(input_dir)
    out_root = default_out if output_dir is None else Path(output_dir)
    feature_h5ad = out_root / "01_gse182434_codex_proxy_features.h5ad"
    coverage_csv = out_root / "GSE182434__codex_gene_proxy_coverage.csv"
    manifest_path = out_root / "step10_input_manifest.json"
    _check_no_overwrite(
        [feature_h5ad, coverage_csv, manifest_path], overwrite=overwrite
    )
    out_root.mkdir(parents=True, exist_ok=True)

    signature_table, feature_names = _read_signature_feature_order(out_root)
    adata_gse, _ = preprocess_gse182434_for_transfer(input_dir=in_root)
    adata_feature, coverage = add_gse182434_codex_proxy_features(
        feature_names,
        a=adata_gse,
        input_dir=in_root,
        output_dir=out_root,
        overwrite=overwrite,
    )
    _validate_gse182434_evaluable_reference_counts(
        adata_feature, stage="pre-manifest export"
    )
    manifest = write_prepared_input_manifest(
        manifest_path,
        stage="Step10",
        dataset="GSE182434",
        feature_h5ad=feature_h5ad,
        coverage_csv=coverage_csv,
        signature_table=signature_table,
        feature_names=feature_names,
        adata=adata_feature,
        overwrite=overwrite,
    )
    return {
        "dataset": "GSE182434",
        "stage": "Step10",
        "status": manifest["status"],
        "n_obs": int(adata_feature.n_obs),
        "n_features": int(len(coverage)),
        "feature_h5ad": feature_h5ad.name,
        "coverage_csv": coverage_csv.name,
        "input_manifest": manifest_path.name,
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct the scRNA preprocessing CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("roider", "gse182434", "all"),
        default="all",
        help="scRNA-seq cohort to preprocess (default: all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing preprocessing outputs in OUTPUT_DIR.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and preprocess the selected scRNA-seq cohort(s)."""
    args = build_parser().parse_args(argv)
    in_root, out_root = get_io_dirs()
    reports: dict[str, object] = {}
    if args.dataset in ("roider", "all"):
        reports["Roider"] = run_roider(
            input_dir=in_root,
            output_dir=out_root,
            overwrite=args.overwrite,
        )
    if args.dataset in ("gse182434", "all"):
        reports["GSE182434"] = run_gse182434(
            input_dir=in_root,
            output_dir=out_root,
            overwrite=args.overwrite,
        )
    print(json.dumps(reports, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
