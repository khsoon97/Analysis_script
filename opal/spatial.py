"""Equal-core descriptive summaries from already selected core-level means."""

import numpy as np
import pandas as pd


INPUT_COLUMNS = ("group", "total_cells", "compared_cells", "mean_pos_um", "mean_neg_um")


def summarize_spatial(x):
    """Use compared_cells > 0 and the original percentile/Tukey conventions.

    Each eligible selected core has equal weight. Upstream nearest-cell and
    distance eligibility calculations are outside this module's scope.
    """
    rows = []
    for group, z in x[x.compared_cells.gt(0)].groupby("group", sort=False):
        for state in ["pos", "neg"]:
            v = z["mean_" + state + "_um"].to_numpy()
            q1, med, q3 = np.quantile(v, [.25, .5, .75])
            iqr = q3 - q1
            rows.append(dict(group=group, state=state, n=len(v), mean=v.mean(),
                             median=med, q1=q1, q3=q3,
                             whislo=v[v >= q1 - 1.5 * iqr].min(),
                             whishi=v[v <= q3 + 1.5 * iqr].max(),
                             fliers=v[(v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)].tolist()))
    return rows


def exclusion_counts(data):
    """Preserve the renderer's descriptive core exclusion counts."""
    rows = []
    for group, z in data.groupby("group", sort=False):
        valid = z[z.compared_cells.gt(0)]
        rows.append(dict(group=group, included=len(valid),
                         no_target_cells=int(z.total_cells.eq(0).sum()),
                         target_present_no_eligible_pair=int(
                             (z.total_cells.gt(0) & z.compared_cells.eq(0)).sum()),
                         total_selected_cores=len(z)))
    return rows


def validate_spatial(data):
    """Reject malformed summaries without filling or changing observations."""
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
