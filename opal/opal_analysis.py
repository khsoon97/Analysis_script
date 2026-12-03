#!/usr/bin/env python3
"""Opal Aggregate Analysis: Multiplex IHC cutoff, survival, distribution, and spatial CLI.

Consolidates reflected-KDE HLA-II cutoff estimation, exploratory patient-level
survival analysis (IPCW time-dependent ROC, Kaplan-Meier, log-rank), patient-level
proportion summaries, and equal-core spatial distance summaries.

Inputs (from INPUT_DIR or --input, private and excluded from this repository):
    - hla-proportions.csv (hla-cutoff)
    - patients.csv + hla_cutoff.json (survival)
    - proportions.csv (distribution)
    - selected-core-means.csv (spatial)

Outputs (to OUTPUT_DIR or --output, outside repository and distinct from input dir):
    - hla-cutoff: hla_cutoff.json, cutoff_bandwidth_sensitivity.csv,
      reflected_kde_coordinates.csv, opal_hla-cutoff_run.json
    - survival: roc24_cutoffs.csv, roc_cutoffs_all_horizons.csv,
      roc_curve_coordinates.csv, logrank_tests.csv, numbers_at_risk.csv,
      km_coordinates.csv, km_censor_coordinates.csv, opal_survival_run.json
    - distribution: violin_summary.csv, opal_distribution_run.json
    - spatial: boxplot_statistics.csv, boxplot_statistics.json,
      exclusion_counts.csv, opal_spatial_run.json

Usage:
    INPUT_DIR=/path/to/private OUTPUT_DIR=/path/to/outputs \\
        python opal/opal_analysis.py {hla-cutoff,survival,distribution,spatial} [--overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks
from scipy.stats import chi2, gaussian_kde
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.duration.survfunc import survdiff


# ── Configuration & Runtime I/O ──────────────────────────────────────────────

DEFAULT_INPUT_BASENAMES = {
    "hla-cutoff": "hla-proportions.csv",
    "survival": "patients.csv",
    "distribution": "proportions.csv",
    "spatial": "selected-core-means.csv",
}

PRIMARY_HORIZON = 24.0
SENSITIVITY_HORIZONS = (24.0, 36.0, 60.0)

ENDPOINTS = {
    "OS": ("OS_months", "OS_event", "Overall survival"),
    "PFS": ("PFS_months", "PFS_event", "Progression-free survival"),
}

T_METRICS = [
    ("CD4T", "CD4 T / all cells"),
    ("CD4_CTL_per_CD4T", "CD4 CTL / CD4 T"),
    ("CD4_CTL_per_Tot", "CD4 CTL / all cells"),
    ("CD8T", "CD8 T / all cells"),
    ("CD8_CTL_per_CD8T", "CD8 CTL / CD8 T"),
    ("CD8_CTL_per_Tot", "CD8 CTL / all cells"),
]

FOUR_LABELS = (
    "HLA Low / T Low",
    "HLA Low / T High",
    "HLA High / T Low",
    "HLA High / T High",
)

SURVIVAL_COLUMNS = tuple(
    dict.fromkeys(
        [column for columns in ENDPOINTS.values() for column in columns[:2]]
        + ["HLAIIpos_B_per_B_cell"]
        + [column for column, _ in T_METRICS]
    )
)

PANELS = [
    (
        "A  Major cell populations",
        [("B_cell", "B cells"), ("CD8T", "CD8 T cells"), ("CD4T", "CD4 T cells")],
    ),
    (
        "B  B-cell HLA-II states",
        [
            ("HLAIIpos_B_per_Tot", "HLA-II+ B"),
            ("HLAIIneg_B_per_Tot", "HLA-II− B"),
        ],
    ),
    (
        "C  Cytotoxic T-cell phenotypes",
        [
            ("CD8T_GZMBsp", "CD8 GZMB only"),
            ("CD8T_PRFsp", "CD8 PRF1 only"),
            ("CD8T_GZPR", "CD8 double+"),
            ("CD4T_GZMBsp", "CD4 GZMB only"),
            ("CD4T_PRFsp", "CD4 PRF1 only"),
            ("CD4T_GZPR", "CD4 double+"),
        ],
    ),
    (
        "D  CTLs within T-cell lineages",
        [
            ("CD8_CTL_per_CD8T", "CD8 CTLs / CD8 T"),
            ("CD4_CTL_per_CD4T", "CD4 CTLs / CD4 T"),
        ],
    ),
]
METRIC_COLUMNS = tuple(column for _, items in PANELS for column, _ in items)

INPUT_COLUMNS = (
    "group",
    "total_cells",
    "compared_cells",
    "mean_pos_um",
    "mean_neg_um",
)


def get_io_dirs() -> tuple[Path, Path]:
    """Resolve INPUT_DIR and OUTPUT_DIR from the current environment."""
    return (
        Path(os.environ.get("INPUT_DIR", ".")),
        Path(os.environ.get("OUTPUT_DIR", "./outputs")),
    )


# ── Survival Analysis (IPCW ROC, KM, Log-Rank) ───────────────────────────────


def endpoint_arrays(
    data: pd.DataFrame, endpoint: str, factor: pd.Series | None = None
):
    """Return validity mask, finite nonnegative times, and binary event indicators."""
    t = pd.to_numeric(data[ENDPOINTS[endpoint][0]], errors="coerce")
    e = pd.to_numeric(data[ENDPOINTS[endpoint][1]], errors="coerce")
    valid = t.notna() & np.isfinite(t) & t.ge(0) & t.ne(999) & e.isin([0, 1])
    if factor is not None:
        valid &= factor.notna()
    return valid, t[valid].to_numpy(float), e[valid].to_numpy(int)


def km_coordinates(time: np.ndarray, event: np.ndarray):
    """Compute Kaplan-Meier step coordinates and right-censor mark coordinates."""
    x = [0.0]
    y = [1.0]
    censor_x: list[float] = []
    censor_y: list[float] = []
    survival = 1.0
    for current in np.unique(time):
        at_risk = int((time >= current).sum())
        events = int(((time == current) & (event == 1)).sum())
        survival *= 1.0 - events / at_risk
        x.append(float(current))
        y.append(float(survival))
        if ((time == current) & (event == 0)).any():
            censor_x.append(float(current))
            censor_y.append(float(survival))
    return x, y, censor_x, censor_y


def multigroup_logrank(time: np.ndarray, event: np.ndarray, group: np.ndarray):
    """Compute k-group log-rank test and cross-check against statsmodels survdiff."""
    levels = np.unique(group)
    k = len(levels)
    if k < 2 or int(event.sum()) == 0:
        return np.nan, np.nan, k - 1
    observed = np.zeros(k)
    covariance = np.zeros((k, k))
    for current in np.unique(time[event == 1]):
        risk = np.array(
            [np.sum((time >= current) & (group == level)) for level in levels],
            dtype=float,
        )
        deaths = np.array(
            [
                np.sum((time == current) & (event == 1) & (group == level))
                for level in levels
            ],
            dtype=float,
        )
        n = risk.sum()
        d = deaths.sum()
        prop = risk / n
        observed += deaths - d * prop
        if n > 1:
            covariance += (
                d
                * (n - d)
                / (n - 1)
                * (np.diag(prop) - np.outer(prop, prop))
            )
    score = float(
        observed[:-1] @ np.linalg.pinv(covariance[:-1, :-1]) @ observed[:-1]
    )
    p = float(chi2.sf(score, k - 1))
    score_check, p_check = survdiff(time, event, group)
    if not np.isclose(score, score_check, rtol=1e-7, atol=1e-8):
        raise AssertionError("Log-rank score cross-check failed")
    if not np.isclose(p, p_check, rtol=1e-7, atol=1e-8):
        raise AssertionError("Log-rank P cross-check failed")
    return score, p, k - 1


def censor_survival(
    time: np.ndarray, event: np.ndarray, target: float, include_target: bool
) -> float:
    """Estimate censoring survival probability G(t) for IPCW weighting."""
    value = 1.0
    for current in np.unique(time):
        if current > target or (current == target and not include_target):
            break
        at_risk = int((time >= current).sum())
        censored = int(((time == current) & (event == 0)).sum())
        if at_risk:
            value *= 1.0 - censored / at_risk
    return float(value)


def time_dependent_roc_cutoff(
    values: np.ndarray, time: np.ndarray, event: np.ndarray, horizon: float
):
    """Estimate IPCW time-dependent ROC curve and Youden-optimal cutoff at horizon."""
    cases = (event == 1) & (time <= horizon)
    controls = time > horizon
    known = cases | controls
    if cases.sum() < 2 or controls.sum() < 2:
        raise ValueError("Insufficient cases or controls for time-dependent ROC")
    weights = np.zeros(len(time), dtype=float)
    for idx in np.where(cases)[0]:
        g = censor_survival(time, event, float(time[idx]), include_target=False)
        weights[idx] = 1.0 / max(g, 1e-12)
    g_horizon = censor_survival(time, event, horizon, include_target=True)
    weights[controls] = 1.0 / max(g_horizon, 1e-12)

    raw_auc = float(
        roc_auc_score(
            cases[known].astype(int),
            values[known],
            sample_weight=weights[known],
        )
    )
    high_predicts_event = raw_auc >= 0.5
    oriented_score = values if high_predicts_event else -values
    oriented_auc = float(
        roc_auc_score(
            cases[known].astype(int),
            oriented_score[known],
            sample_weight=weights[known],
        )
    )
    fpr, tpr, _ = roc_curve(
        cases[known].astype(int),
        oriented_score[known],
        sample_weight=weights[known],
        drop_intermediate=False,
    )

    minimum_group_n = max(20, int(np.ceil(0.10 * len(values))))
    candidates = np.unique(values[np.isfinite(values)])[1:]
    best = None
    for cutoff in candidates:
        high = values >= cutoff
        low = ~high
        if high.sum() < minimum_group_n or low.sum() < minimum_group_n:
            continue
        predicted_event = high if high_predicts_event else low
        sensitivity = float(
            weights[cases & predicted_event].sum() / weights[cases].sum()
        )
        specificity = float(
            weights[controls & ~predicted_event].sum() / weights[controls].sum()
        )
        youden = sensitivity + specificity - 1.0
        rank = (
            youden,
            min(int(high.sum()), int(low.sum())),
            -abs(int(high.sum()) - int(low.sum())),
        )
        if best is None or rank > best[0]:
            best = (
                rank,
                float(cutoff),
                sensitivity,
                specificity,
                int(low.sum()),
                int(high.sum()),
            )
    if best is None:
        raise ValueError("No ROC cutoff satisfied the minimum-group constraint")
    _, cutoff, sensitivity, specificity, low_n, high_n = best
    return {
        "horizon_months": horizon,
        "cutoff_percent": cutoff,
        "raw_auc_high_value_predicts_event": raw_auc,
        "oriented_auc": oriented_auc,
        "event_direction": (
            "High values predict event"
            if high_predicts_event
            else "Low values predict event"
        ),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "youden_j": sensitivity + specificity - 1.0,
        "endpoint_valid_n": int(len(values)),
        "roc_known_status_n": int(known.sum()),
        "cases_by_horizon": int(cases.sum()),
        "controls_beyond_horizon": int(controls.sum()),
        "censored_by_horizon_excluded_from_status": int((~known).sum()),
        "low_n_endpoint_valid": low_n,
        "high_n_endpoint_valid": high_n,
        "minimum_group_n": minimum_group_n,
        "fpr": fpr,
        "tpr": tpr,
    }


def survival_ticks(time: np.ndarray) -> np.ndarray:
    """Return 30-month risk-table tick positions spanning observed follow-up."""
    maximum = float(np.nanmax(time))
    upper = max(30.0, np.floor(maximum / 30.0) * 30.0)
    return np.arange(0.0, upper + 0.1, 30.0)


def survival_summaries(
    data: pd.DataFrame, hla_cutoff: float
) -> dict[str, list[dict[str, Any]]]:
    """Run integrated IPCW ROC, KM, and log-rank summaries without exporting patient IDs.

    The HLA standalone endpoint-specific ROC cutoff is distinct from the fixed
    density-valley HLA cutoff supplied for the six HLA x immune four-group tests.
    Auxiliary sensitivity horizons (36 and 60 months) are skipped cleanly if a
    cohort lacks sufficient follow-up beyond those horizons, without discarding
    the primary 24-month analysis.
    """
    if not np.isfinite(hla_cutoff) or not 0 <= hla_cutoff <= 100:
        raise ValueError("A finite, full-precision HLA cutoff within 0–100 is required")
    data = data.copy()
    for col in SURVIVAL_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    hla = data["HLAIIpos_B_per_B_cell"]
    if not np.isfinite(hla).all() or not hla.between(0, 100).all():
        raise ValueError("HLA proportions must be finite percentages within 0–100")
    for col, _ in T_METRICS:
        if not data[col].dropna().between(0, 100 + 1e-8).all():
            raise ValueError(f"{col} has proportions outside 0–100")
    tests, cuts, points, risks, km, censors = [], [], [], [], [], []
    for col, _label in [("HLAIIpos_B_per_B_cell", "HLA-II+ B / B")] + T_METRICS:
        four = col != "HLAIIpos_B_per_B_cell"
        for ep in ENDPOINTS:
            ok, t, e = endpoint_arrays(data, ep, data[col])
            vals = data.loc[ok, col].to_numpy()
            primary = None
            for horizon in SENSITIVITY_HORIZONS:
                if horizon == PRIMARY_HORIZON:
                    r = time_dependent_roc_cutoff(vals, t, e, horizon)
                    primary = r
                else:
                    try:
                        r = time_dependent_roc_cutoff(vals, t, e, horizon)
                    except ValueError:
                        continue
                cuts.append(
                    dict(
                        factor=col,
                        endpoint=ep,
                        **{k: v for k, v in r.items() if k not in ["fpr", "tpr"]},
                    )
                )
                points.extend(
                    dict(
                        factor=col,
                        endpoint=ep,
                        horizon_months=horizon,
                        fpr=float(x),
                        tpr=float(y),
                    )
                    for x, y in zip(r["fpr"], r["tpr"])
                )
            threshold = primary["cutoff_percent"]
            hi = vals >= threshold
            h = data.loc[ok, "HLAIIpos_B_per_B_cell"].ge(hla_cutoff).to_numpy()
            g = 2 * h.astype(int) + hi if four else hi.astype(int)
            sc, p, df = multigroup_logrank(t, e, g)
            base = dict(
                factor=col,
                endpoint=ep,
                cutoff=threshold,
                HLAII_cutoff_percent=hla_cutoff if four else None,
            )
            tests.append(
                dict(
                    base,
                    comparison="four" if four else "two",
                    logrank_chisq=sc,
                    df=df,
                    n=len(t),
                    events=int(e.sum()),
                    p_logrank_unadjusted=p,
                )
            )
            if four:
                for state, mask in [("Low", ~h), ("High", h)]:
                    cs, pw, dfw = multigroup_logrank(
                        t[mask], e[mask], hi[mask].astype(int)
                    )
                    tests.append(
                        dict(
                            base,
                            comparison="within_HLAII_" + state,
                            logrank_chisq=cs,
                            df=dfw,
                            n=int(mask.sum()),
                            events=int(e[mask].sum()),
                            p_logrank_unadjusted=pw,
                        )
                    )
            labels = list(FOUR_LABELS) if four else ["Low", "High"]
            ticks = survival_ticks(t)
            for index, group_label in enumerate(labels):
                mask = g == index
                group_time, group_event = t[mask], e[mask]
                x, y, cx, cy = km_coordinates(group_time, group_event)
                risks.append(
                    dict(
                        base,
                        panel="four" if four else "two",
                        group=group_label,
                        n=int(len(group_time)),
                        events=int(group_event.sum()),
                        risk_times_months=";".join(f"{v:g}" for v in ticks),
                        at_risk=";".join(
                            str(int((group_time >= tick).sum())) for tick in ticks
                        ),
                    )
                )
                km.extend(
                    dict(base, group=group_label, time_months=a, survival=b)
                    for a, b in zip(x, y)
                )
                censors.extend(
                    dict(base, group=group_label, time_months=a, survival=b)
                    for a, b in zip(cx, cy)
                )
    return {
        "roc_cutoffs_all_horizons": cuts,
        "roc24_cutoffs": [r for r in cuts if r["horizon_months"] == PRIMARY_HORIZON],
        "logrank_tests": tests,
        "numbers_at_risk": risks,
        "roc_curve_coordinates": points,
        "km_coordinates": km,
        "km_censor_coordinates": censors,
    }


# ── Reflected-KDE HLA-II Cutoff Estimation ───────────────────────────────────


def reflected_kde_cutoff(v) -> dict[str, Any]:
    """Return Scott-bandwidth sensitivity summaries and the full-precision cutoff.

    No survival endpoint enters this rule. The caller supplies the resulting
    full-precision cutoff to the separate survival command.
    """
    v = np.asarray(v, dtype=float)
    if not len(v) or not np.isfinite(v).all() or not ((v >= 0) & (v <= 100)).all():
        raise ValueError("HLA proportions must be finite percentages within 0–100")
    grid = np.linspace(0, 100, 2001)
    bandwidth = []
    curves = {}
    for mult in [0.7, 1, 1.3]:
        k = gaussian_kde(v, bw_method=lambda z, m=mult: z.scotts_factor() * m)
        y = k(grid) + k(-grid) + k(200 - grid)
        peaks = list(find_peaks(y)[0])
        peaks = (
            ([0] if y[0] > y[1] else [])
            + peaks
            + ([len(grid) - 1] if y[-1] > y[-2] else [])
        )
        if len(peaks) != 2:
            raise ValueError(
                f"Expected two reflected KDE modes at Scott multiplier {mult}"
            )
        a, b = peaks
        i = a + np.argmin(y[a : b + 1])
        if not a < i < b:
            raise ValueError("No internal minimum between the two KDE modes")

        def f(t, kde=k):
            return float((kde([t]) + kde([-t]) + kde([200 - t]))[0])

        cut = float(
            minimize_scalar(
                f,
                bounds=(grid[a], grid[b]),
                method="bounded",
                options={"xatol": 1e-7},
            ).x
        )
        bandwidth.append(
            dict(
                scott_multiplier=mult,
                bandwidth_percentage_points=float(np.sqrt(k.covariance[0, 0])),
                low_mode=float(grid[a]),
                high_mode=float(grid[b]),
                cutoff_percent=cut,
                n_low=int(sum(v < cut)),
                n_high=int(sum(v >= cut)),
            )
        )
        curves[mult] = y
    return {
        "cutoff_percent": bandwidth[1]["cutoff_percent"],
        "bandwidth_sensitivity": bandwidth,
        "grid": grid,
        "curves": curves,
    }


# ── Patient-Level Proportion Distribution Summaries ──────────────────────────


def summarize_distribution(data: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute per-metric descriptive distribution summaries with no inferential tests."""
    summaries = []
    for title, items in PANELS:
        for col, label in items:
            v = pd.to_numeric(data[col], errors="coerce").dropna().to_numpy()
            if not len(v):
                raise ValueError(f"No numeric observations for {col}")
            if not ((v >= 0) & (v <= 100 + 1e-8)).all():
                raise ValueError(f"Proportions outside 0–100 for {col}")
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            summaries.append(
                {
                    "panel": title,
                    "column": col,
                    "label": label,
                    "n": len(v),
                    "median": med,
                    "q25": q1,
                    "q75": q3,
                    "mean": float(v.mean()),
                    "min": float(v.min()),
                    "max": float(v.max()),
                }
            )
    return summaries


# ── Equal-Core Spatial Distance Summaries ────────────────────────────────────


def summarize_spatial(x: pd.DataFrame) -> list[dict[str, Any]]:
    """Summarize cores with compared_cells > 0 using quartile and Tukey conventions."""
    rows = []
    for group, z in x[x.compared_cells.gt(0)].groupby("group", sort=False):
        for state in ["pos", "neg"]:
            v = z["mean_" + state + "_um"].to_numpy()
            q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
            iqr = q3 - q1
            rows.append(
                dict(
                    group=group,
                    state=state,
                    n=len(v),
                    mean=v.mean(),
                    median=med,
                    q1=q1,
                    q3=q3,
                    whislo=v[v >= q1 - 1.5 * iqr].min(),
                    whishi=v[v <= q3 + 1.5 * iqr].max(),
                    fliers=v[
                        (v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)
                    ].tolist(),
                )
            )
    return rows


def exclusion_counts(data: pd.DataFrame) -> list[dict[str, Any]]:
    """Tabulate descriptive core inclusion and exclusion counts by group."""
    rows = []
    for group, z in data.groupby("group", sort=False):
        valid = z[z.compared_cells.gt(0)]
        rows.append(
            dict(
                group=group,
                included=len(valid),
                no_target_cells=int(z.total_cells.eq(0).sum()),
                target_present_no_eligible_pair=int(
                    (z.total_cells.gt(0) & z.compared_cells.eq(0)).sum()
                ),
                total_selected_cores=len(z),
            )
        )
    return rows


def validate_spatial(data: pd.DataFrame) -> pd.DataFrame:
    """Reject malformed spatial core summaries without imputing observations."""
    if data.empty or data["group"].isna().any():
        raise ValueError("Spatial input must contain nonmissing group labels")
    for col in INPUT_COLUMNS[1:]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in ("total_cells", "compared_cells"):
        if not np.isfinite(data[col]).all() or (data[col] < 0).any():
            raise ValueError(f"{col} must contain finite nonnegative counts")
        if (data[col] % 1 != 0).any():
            raise ValueError(f"{col} must contain integer counts")
    if (data.compared_cells > data.total_cells).any():
        raise ValueError("compared_cells cannot exceed total_cells")
    valid = data.compared_cells.gt(0)
    if not valid.any():
        raise ValueError("No selected cores have compared_cells > 0")
    means = data.loc[valid, ["mean_pos_um", "mean_neg_um"]].to_numpy(float)
    if not np.isfinite(means).all() or (means < 0).any() or (means > 50).any():
        raise ValueError("Eligible core means must be finite and within 0–50 µm")
    return data


# ── CLI Entrypoint ───────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """Construct the Opal aggregate analysis CLI argument parser."""
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, help_text in [
        (
            "survival",
            "Exploratory endpoint-specific IPCW ROC, KM, log-rank and risk summaries",
        ),
        ("distribution", "Patient-level per-metric descriptive summaries"),
        ("spatial", "Equal-core summaries from selected core means"),
        ("hla-cutoff", "Optional reflected-KDE valley and bandwidth sensitivity"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument(
            "--input",
            default=None,
            type=Path,
            help=(
                "Private reviewed CSV input "
                f"(default: INPUT_DIR/{DEFAULT_INPUT_BASENAMES[name]})"
            ),
        )
        command.add_argument(
            "--output",
            default=None,
            type=Path,
            help=(
                "Output directory outside the repository tree and distinct from "
                "the input CSV directory (default: OUTPUT_DIR)"
            ),
        )
        command.add_argument(
            "--overwrite",
            action="store_true",
            help="Allow overwriting existing output files for this subcommand",
        )
        if name == "survival":
            command.add_argument(
                "--hla-cutoff",
                default=None,
                type=float,
                help="Reviewed full-precision HLA density-valley cutoff in percent",
            )
            command.add_argument(
                "--hla-cutoff-json",
                default=None,
                type=Path,
                help=(
                    "Path to hla_cutoff.json produced by `hla-cutoff` "
                    "(default: OUTPUT_DIR/hla_cutoff.json when --hla-cutoff is omitted)"
                ),
            )
        elif name == "hla-cutoff":
            command.add_argument("--column", default="HLAIIpos_B_per_B_cell")
    return p


def _resolve_hla_cutoff(
    args: argparse.Namespace, output_dir: Path, p: argparse.ArgumentParser
) -> float:
    if args.hla_cutoff is not None:
        return float(args.hla_cutoff)
    json_path = args.hla_cutoff_json
    if json_path is None:
        candidate = output_dir / "hla_cutoff.json"
        if candidate.is_file():
            json_path = candidate
    if json_path is None:
        p.error(
            "survival requires --hla-cutoff <float> or --hla-cutoff-json <hla_cutoff.json> "
            "(or OUTPUT_DIR/hla_cutoff.json from `hla-cutoff`)"
        )
    payload = json.loads(
        Path(json_path).expanduser().resolve(strict=True).read_text(encoding="utf-8")
    )
    if "cutoff_percent" not in payload:
        p.error(f"Missing 'cutoff_percent' in {Path(json_path).name}")
    return float(payload["cutoff_percent"])


def _expected_output_names(command: str) -> list[str]:
    if command == "survival":
        return [
            "roc_cutoffs_all_horizons.csv",
            "roc24_cutoffs.csv",
            "logrank_tests.csv",
            "numbers_at_risk.csv",
            "roc_curve_coordinates.csv",
            "km_coordinates.csv",
            "km_censor_coordinates.csv",
            "opal_survival_run.json",
        ]
    if command == "distribution":
        return ["violin_summary.csv", "opal_distribution_run.json"]
    if command == "spatial":
        return [
            "boxplot_statistics.csv",
            "boxplot_statistics.json",
            "exclusion_counts.csv",
            "opal_spatial_run.json",
        ]
    return [
        "cutoff_bandwidth_sensitivity.csv",
        "reflected_kde_coordinates.csv",
        "hla_cutoff.json",
        "opal_hla-cutoff_run.json",
    ]


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, validate output boundaries, and run the Opal subcommand."""
    p = build_parser()
    args = p.parse_args(argv)
    input_dir, output_dir = get_io_dirs()
    raw_input = (
        input_dir / DEFAULT_INPUT_BASENAMES[args.command]
        if args.input is None
        else args.input
    )
    raw_output = output_dir if args.output is None else args.output
    source = raw_input.expanduser().resolve(strict=True)
    output = raw_output.expanduser().resolve()
    opal_dir = Path(__file__).resolve().parent
    repo_root = opal_dir.parent
    if not source.is_file() or source.suffix.lower() != ".csv":
        p.error("--input must name an existing CSV file")
    if output == repo_root or repo_root in output.parents:
        p.error("--output must be outside the repository tree")
    if output == source.parent:
        p.error("--output cannot be the same directory as the input CSV")
    if not args.overwrite and output.exists():
        existing = [
            name
            for name in _expected_output_names(args.command)
            if (output / name).exists()
        ]
        if existing:
            p.error(
                f"Refusing to overwrite existing output files without --overwrite: {existing}"
            )

    if args.command == "survival":
        hla_cutoff = _resolve_hla_cutoff(args, output, p)
        columns = SURVIVAL_COLUMNS
    elif args.command == "distribution":
        columns = METRIC_COLUMNS
    elif args.command == "spatial":
        columns = INPUT_COLUMNS
    else:
        columns = [args.column]

    data = pd.read_csv(source, usecols=list(columns), float_precision="round_trip")
    tables: dict[str, list[dict[str, Any]]] = {}
    payloads: dict[str, Any] = {}
    if args.command == "survival":
        tables = survival_summaries(data, hla_cutoff)
    elif args.command == "distribution":
        tables["violin_summary"] = summarize_distribution(data)
    elif args.command == "spatial":
        data = validate_spatial(data)
        stats = summarize_spatial(data)
        payloads["boxplot_statistics"] = stats
        tables["boxplot_statistics"] = [
            {k: v for k, v in r.items() if k != "fliers"} for r in stats
        ]
        tables["exclusion_counts"] = exclusion_counts(data)
    else:
        values = pd.to_numeric(data[args.column], errors="coerce").to_numpy(float)
        result = reflected_kde_cutoff(values)
        tables["cutoff_bandwidth_sensitivity"] = result["bandwidth_sensitivity"]
        tables["reflected_kde_coordinates"] = [
            dict(
                scott_multiplier=mult,
                proportion_percent=float(x),
                density=float(y),
            )
            for mult, curve in result["curves"].items()
            for x, y in zip(result["grid"], curve)
        ]
        payloads["hla_cutoff"] = {
            "cutoff_percent": result["cutoff_percent"],
            "rule": "0–100 boundary-reflected Gaussian KDE; Scott bandwidth; bounded minimum between two modes; no survival endpoint",
        }

    def encode(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported JSON value: {type(value).__name__}")

    output.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False)
    for name, payload in payloads.items():
        (output / f"{name}.json").write_text(
            json.dumps(payload, indent=2, default=encode), encoding="utf-8"
        )
    manifest: dict[str, Any] = {
        "command": args.command,
        "input_basename": source.name,
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "input_rows": len(data),
        "outputs": sorted(
            [f"{k}.csv" for k in tables] + [f"{k}.json" for k in payloads]
        ),
        "scope": "Aggregate analysis outputs",
    }
    if args.command == "survival":
        manifest["HLAII_density_valley_cutoff_percent"] = hla_cutoff
        manifest["interpretation"] = (
            "Same-cohort cutoff optimization and unadjusted survival comparisons are exploratory"
        )
    (output / f"opal_{args.command}_run.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
