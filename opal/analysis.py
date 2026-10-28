"""Aggregate-only orchestration of the preserved numerical survival functions."""

import numpy as np
import pandas as pd

from survival import (ENDPOINTS, FOUR_LABELS, PRIMARY_HORIZON, SENSITIVITY_HORIZONS,
                      T_METRICS, endpoint_arrays, km_coordinates,
                      multigroup_logrank, survival_ticks, time_dependent_roc_cutoff)


SURVIVAL_COLUMNS = tuple(dict.fromkeys(
    [column for columns in ENDPOINTS.values() for column in columns[:2]]
    + ["HLAIIpos_B_per_B_cell"] + [column for column, _ in T_METRICS]))


def survival_summaries(data, hla_cutoff):
    """Preserve integrated ROC orchestration; export no patient membership.

    The HLA standalone endpoint-specific ROC cutoff is distinct from the fixed
    density-valley HLA cutoff supplied for the six HLA × immune four-group tests.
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
    for col, label in [("HLAIIpos_B_per_B_cell", "HLA-II+ B / B")] + T_METRICS:
        four = col != "HLAIIpos_B_per_B_cell"
        for ep in ENDPOINTS:
            ok, t, e = endpoint_arrays(data, ep, data[col])
            vals = data.loc[ok, col].to_numpy()
            for horizon in SENSITIVITY_HORIZONS:
                r = time_dependent_roc_cutoff(vals, t, e, horizon)
                cuts.append(dict(factor=col, endpoint=ep,
                                 **{k: v for k, v in r.items() if k not in ["fpr", "tpr"]}))
                points.extend(dict(factor=col, endpoint=ep, horizon_months=horizon,
                                   fpr=float(x), tpr=float(y)) for x, y in zip(r["fpr"], r["tpr"]))
                if horizon == PRIMARY_HORIZON:
                    primary = r
            threshold = primary["cutoff_percent"]
            hi = vals >= threshold
            h = data.loc[ok, "HLAIIpos_B_per_B_cell"].ge(hla_cutoff).to_numpy()
            g = 2 * h.astype(int) + hi if four else hi.astype(int)
            sc, p, df = multigroup_logrank(t, e, g)
            base = dict(factor=col, endpoint=ep, cutoff=threshold,
                        HLAII_cutoff_percent=hla_cutoff if four else None)
            tests.append(dict(base, comparison="four" if four else "two", logrank_chisq=sc,
                              df=df, n=len(t), events=int(e.sum()), p_logrank_unadjusted=p))
            if four:
                for state, mask in [("Low", ~h), ("High", h)]:
                    cs, pw, dfw = multigroup_logrank(t[mask], e[mask], hi[mask].astype(int))
                    tests.append(dict(base, comparison="within_HLAII_" + state,
                                      logrank_chisq=cs, df=dfw, n=int(mask.sum()),
                                      events=int(e[mask].sum()), p_logrank_unadjusted=pw))
            labels = list(FOUR_LABELS) if four else ["Low", "High"]
            ticks = survival_ticks(t)
            for index, group_label in enumerate(labels):
                mask = g == index
                group_time, group_event = t[mask], e[mask]
                x, y, cx, cy = km_coordinates(group_time, group_event)
                risks.append(dict(base, panel="four" if four else "two", group=group_label,
                                  n=int(len(group_time)), events=int(group_event.sum()),
                                  risk_times_months=";".join(f"{v:g}" for v in ticks),
                                  at_risk=";".join(str(int((group_time >= tick).sum())) for tick in ticks)))
                km.extend(dict(base, group=group_label, time_months=a, survival=b) for a, b in zip(x, y))
                censors.extend(dict(base, group=group_label, time_months=a, survival=b) for a, b in zip(cx, cy))
    return {"roc_cutoffs_all_horizons": cuts,
            "roc24_cutoffs": [r for r in cuts if r["horizon_months"] == PRIMARY_HORIZON],
            "logrank_tests": tests, "numbers_at_risk": risks,
            "roc_curve_coordinates": points, "km_coordinates": km,
            "km_censor_coordinates": censors}
