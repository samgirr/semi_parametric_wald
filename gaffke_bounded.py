"""Gaffke CI and p-value for the mean of data bounded in [lower, upper], using the `gaffke` package.

The package works on counts over a set of values and puts Gaffke's pseudo-count on the smallest
and largest value. Adding `lower` and `upper` as values with count 0 makes those the bounds.
"""
import numpy as np
from gaffke import dirichlet_sum_cdf, dirichlet_sum_sf
from gaffke import gaffke_ci as _gaffke_ci


def _counts(x, lower, upper):
    x = np.asarray(x, dtype=float).ravel()
    if x.min() < lower or x.max() > upper:
        raise ValueError("data outside [lower, upper]")
    values, counts = np.unique(np.r_[x, lower, upper], return_counts=True)
    counts[0] -= 1  # remove the added lower and upper again (count 0, kept as values)
    counts[-1] -= 1
    return counts, values


def gaffke_ci(x, lower, upper, alpha=0.05, side="two-sided"):
    """(L, U) for the mean. side = "two-sided", "upper" (L = lower) or "lower" (U = upper)."""
    counts, values = _counts(x, lower, upper)
    ci = _gaffke_ci(counts, values, alpha if side == "two-sided" else 2 * alpha)
    return {"two-sided": (ci["lower"], ci["upper"]), "upper": (lower, ci["upper"]),
            "lower": (ci["lower"], upper)}[side]


def gaffke_pvalue(x, m, lower, upper, alternative="two-sided"):
    """p-value for H0: mean = m against "less", "greater" or "two-sided"."""
    counts, values = _counts(x, lower, upper)
    p_less = dirichlet_sum_sf(counts + (values == upper), values, m)       # P(W+ > m)
    p_greater = dirichlet_sum_cdf(counts + (values == lower), values, m)   # P(W- <= m)
    return {"less": p_less, "greater": p_greater,
            "two-sided": min(1.0, 2 * min(p_less, p_greater))}[alternative]
