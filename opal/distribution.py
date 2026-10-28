"""Descriptive summaries of reviewed patient-level proportions; no I/O at import."""

import numpy as np
import pandas as pd


PANELS = [
    ("A  Major cell populations", [
        ("B_cell", "B cells"), ("CD8T", "CD8 T cells"), ("CD4T", "CD4 T cells")]),
    ("B  B-cell HLA-II states", [
        ("HLAIIpos_B_per_Tot", "HLA-II+ B"), ("HLAIIneg_B_per_Tot", "HLA-II− B")]),
    ("C  Cytotoxic T-cell phenotypes", [
        ("CD8T_GZMBsp", "CD8 GZMB only"), ("CD8T_PRFsp", "CD8 PRF1 only"),
        ("CD8T_GZPR", "CD8 double+"), ("CD4T_GZMBsp", "CD4 GZMB only"),
        ("CD4T_PRFsp", "CD4 PRF1 only"), ("CD4T_GZPR", "CD4 double+")]),
    ("D  CTLs within T-cell lineages", [
        ("CD8_CTL_per_CD8T", "CD8 CTLs / CD8 T"),
        ("CD4_CTL_per_CD4T", "CD4 CTLs / CD4 T")]),
]
METRIC_COLUMNS = tuple(column for _, items in PANELS for column, _ in items)


def summarize_distribution(data):
    """Preserve the original per-metric summary, with no inferential tests.

    Inputs have already undergone the privately reviewed per-metric median
    aggregation. This function does not construct a cohort or recompute ratios.
    """
    summaries = []
    for title, items in PANELS:
        for col, label in items:
            v = pd.to_numeric(data[col], errors="coerce").dropna().to_numpy()
            if not len(v):
                raise ValueError(f"No numeric observations for {col}")
            if not ((v >= 0) & (v <= 100 + 1e-8)).all():
                raise ValueError(f"Proportions outside 0–100 for {col}")
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            summaries.append({"panel": title, "column": col, "label": label,
                              "n": len(v), "median": med, "q25": q1, "q75": q3,
                              "mean": float(v.mean()), "min": float(v.min()),
                              "max": float(v.max())})
    return summaries
