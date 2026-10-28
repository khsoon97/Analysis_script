"""Original numerical functions for exploratory patient-level survival analysis.

No input/output or figure generation occurs at import. See provenance.json.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.duration.survfunc import survdiff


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

FOUR_LABELS = ("HLA Low / T Low", "HLA Low / T High", "HLA High / T Low", "HLA High / T High")

def endpoint_arrays(data: pd.DataFrame, endpoint: str, factor: pd.Series | None = None):
    t = pd.to_numeric(data[ENDPOINTS[endpoint][0]], errors="coerce")
    e = pd.to_numeric(data[ENDPOINTS[endpoint][1]], errors="coerce")
    valid = t.notna() & np.isfinite(t) & t.ge(0) & t.ne(999) & e.isin([0, 1])
    if factor is not None:
        valid &= factor.notna()
    return valid, t[valid].to_numpy(float), e[valid].to_numpy(int)

def km_coordinates(time: np.ndarray, event: np.ndarray):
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
    levels = np.unique(group)
    k = len(levels)
    if k < 2 or int(event.sum()) == 0:
        return np.nan, np.nan, k - 1
    observed = np.zeros(k)
    covariance = np.zeros((k, k))
    for current in np.unique(time[event == 1]):
        risk = np.array([np.sum((time >= current) & (group == level)) for level in levels], dtype=float)
        deaths = np.array([np.sum((time == current) & (event == 1) & (group == level)) for level in levels], dtype=float)
        n = risk.sum()
        d = deaths.sum()
        prop = risk / n
        observed += deaths - d * prop
        if n > 1:
            covariance += d * (n - d) / (n - 1) * (np.diag(prop) - np.outer(prop, prop))
    score = float(observed[:-1] @ np.linalg.pinv(covariance[:-1, :-1]) @ observed[:-1])
    p = float(chi2.sf(score, k - 1))
    score_check, p_check = survdiff(time, event, group)
    if not np.isclose(score, score_check, rtol=1e-7, atol=1e-8):
        raise AssertionError("Log-rank score cross-check failed")
    if not np.isclose(p, p_check, rtol=1e-7, atol=1e-8):
        raise AssertionError("Log-rank P cross-check failed")
    return score, p, k - 1

def censor_survival(time: np.ndarray, event: np.ndarray, target: float, include_target: bool) -> float:
    value = 1.0
    for current in np.unique(time):
        if current > target or (current == target and not include_target):
            break
        at_risk = int((time >= current).sum())
        censored = int(((time == current) & (event == 0)).sum())
        if at_risk:
            value *= 1.0 - censored / at_risk
    return float(value)

def time_dependent_roc_cutoff(values: np.ndarray, time: np.ndarray, event: np.ndarray, horizon: float):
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

    raw_auc = float(roc_auc_score(cases[known].astype(int), values[known], sample_weight=weights[known]))
    high_predicts_event = raw_auc >= 0.5
    oriented_score = values if high_predicts_event else -values
    oriented_auc = float(roc_auc_score(cases[known].astype(int), oriented_score[known], sample_weight=weights[known]))
    fpr, tpr, _ = roc_curve(cases[known].astype(int), oriented_score[known], sample_weight=weights[known], drop_intermediate=False)

    minimum_group_n = max(20, int(np.ceil(0.10 * len(values))))
    candidates = np.unique(values[np.isfinite(values)])[1:]
    best = None
    for cutoff in candidates:
        high = values >= cutoff
        low = ~high
        if high.sum() < minimum_group_n or low.sum() < minimum_group_n:
            continue
        predicted_event = high if high_predicts_event else low
        sensitivity = float(weights[cases & predicted_event].sum() / weights[cases].sum())
        specificity = float(weights[controls & ~predicted_event].sum() / weights[controls].sum())
        youden = sensitivity + specificity - 1.0
        rank = (youden, min(int(high.sum()), int(low.sum())), -abs(int(high.sum()) - int(low.sum())))
        if best is None or rank > best[0]:
            best = (rank, float(cutoff), sensitivity, specificity, int(low.sum()), int(high.sum()))
    if best is None:
        raise ValueError("No ROC cutoff satisfied the minimum-group constraint")
    _, cutoff, sensitivity, specificity, low_n, high_n = best
    return {
        "horizon_months": horizon,
        "cutoff_percent": cutoff,
        "raw_auc_high_value_predicts_event": raw_auc,
        "oriented_auc": oriented_auc,
        "event_direction": "High values predict event" if high_predicts_event else "Low values predict event",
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
    maximum = float(np.nanmax(time))
    upper = max(30.0, np.floor(maximum / 30.0) * 30.0)
    return np.arange(0.0, upper + 0.1, 30.0)
