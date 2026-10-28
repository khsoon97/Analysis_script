"""Original boundary-reflected KDE valley rule, separated from private inputs."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde


def reflected_kde_cutoff(v):
    """Return Scott-bandwidth sensitivity summaries and the full-precision cutoff.

    This is an optional analysis command, not a source of an implicit survival
    stratum threshold. The caller must explicitly supply the reviewed HLA cutoff
    to the separate survival command. No survival endpoint enters this rule.
    """
    v = np.asarray(v, dtype=float)
    if not len(v) or not np.isfinite(v).all() or not ((v >= 0) & (v <= 100)).all():
        raise ValueError("HLA proportions must be finite percentages within 0–100")
    grid = np.linspace(0, 100, 2001)
    bandwidth = []
    curves = {}
    for mult in [.7, 1, 1.3]:
        k = gaussian_kde(v, bw_method=lambda z: z.scotts_factor() * mult)
        y = k(grid) + k(-grid) + k(200 - grid)
        peaks = list(find_peaks(y)[0])
        peaks = ([0] if y[0] > y[1] else []) + peaks + ([len(grid) - 1] if y[-1] > y[-2] else [])
        if len(peaks) != 2:
            raise ValueError(f"Expected two reflected KDE modes at Scott multiplier {mult}")
        a, b = peaks
        i = a + np.argmin(y[a:b + 1])
        if not a < i < b:
            raise ValueError("No internal minimum between the two KDE modes")

        def f(t):
            return float((k([t]) + k([-t]) + k([200 - t]))[0])

        cut = float(minimize_scalar(f, bounds=(grid[a], grid[b]), method="bounded",
                                    options={"xatol": 1e-7}).x)
        bandwidth.append(dict(scott_multiplier=mult,
                              bandwidth_percentage_points=float(np.sqrt(k.covariance[0, 0])),
                              low_mode=float(grid[a]), high_mode=float(grid[b]),
                              cutoff_percent=cut, n_low=int(sum(v < cut)),
                              n_high=int(sum(v >= cut))))
        curves[mult] = y
    return {"cutoff_percent": bandwidth[1]["cutoff_percent"],
            "bandwidth_sensitivity": bandwidth, "grid": grid, "curves": curves}
