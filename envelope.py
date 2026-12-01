"""Score S, pooled T, inner (stratum) Gaffke sets and the outer envelope.

Inference sample only; pilot quantities (pi_bar, y_hat, a_hat) come from pilot.fit_pilot.
    w_j(Z)     = Z / e_j - (1 - Z) / (1 - e_j)
    S_ij(v)    = w_j(Z_i) {(Y_i - y_hat_j) - v (A_i - a_hat_j)}                 affine in v
    T_i(u)     = u_{X_i} + S_{i,X_i}(u_{X_i}) / pi_bar_{X_i}                      affine in u, uses only u_{X_i}
"""
from itertools import product

import numpy as np

from gaffke_bounded import gaffke_ci, gaffke_pvalue
from pilot import fit_pilot, split

TOL = 1e-12  # float slack on the bounds


def score(v, X, Z, A, Y, e, y_hat, a_hat):
    """S_{i,X_i}(v_{X_i}) for every observation; v has one entry per stratum."""
    w = Z / e[X] - (1 - Z) / (1 - e[X])
    return w * ((Y - y_hat[X]) - v[X] * (A - a_hat[X]))


def score_bounds(v, e, y_hat, a_hat):
    """Per-stratum range [lo_j, hi_j] of S_ij(v_j) over Y, A in [0, 1] and Z in {0, 1}."""
    r_lo = np.minimum(0, -v) - y_hat + v * a_hat  # range of Y - vA is [min(0, -v), max(1, 1 - v)]
    r_hi = np.maximum(1, 1 - v) - y_hat + v * a_hat
    lo = np.minimum(r_lo / e, -r_hi / (1 - e))
    hi = np.maximum(r_hi / e, -r_lo / (1 - e))
    return lo - TOL, hi + TOL


def T(u, X, Z, A, Y, e, pi_bar, y_hat, a_hat):
    """T_i(u) = u_{X_i} + S_{i,X_i}(u_{X_i}) / pi_bar_{X_i}, and its range [lo, hi] over all strata."""
    lo, hi = score_bounds(u, e, y_hat, a_hat)
    t = u[X] + score(u, X, Z, A, Y, e, y_hat, a_hat) / pi_bar[X]
    return t, (np.min(u + lo / pi_bar), np.max(u + hi / pi_bar))


def stratum_hulls(X, Z, A, Y, e, y_hat, a_hat, alpha, grid=np.linspace(-1, 1, 201)):
    """Inner Gaffke: G_j = {v in [-1, 1]: the Gaffke test of mean(S_j(v)) = 0 is not rejected}.
    Returns the hull [min G_j, max G_j] per stratum, padded by one grid step ([-1, 1] if G_j is empty)."""
    J, step = len(e), grid[1] - grid[0]
    hulls = np.tile([-1.0, 1.0], (J, 1))
    for j in range(J):
        s = X == j
        keep = [v for v in grid
                if gaffke_pvalue(score(np.full(J, v), X[s], Z[s], A[s], Y[s], e, y_hat, a_hat), 0,
                                 *(b[j] for b in score_bounds(np.full(J, v), e, y_hat, a_hat))) > alpha]
        if keep:
            hulls[j] = max(min(keep) - step, -1), min(max(keep) + step, 1)
    return hulls


def outer_ci(u, X, Z, A, Y, e, pi_bar, y_hat, a_hat, alpha):
    """Outer (pooled) Gaffke interval I_N(u) = [l_N(u), r_N(u)] for the mean of T_1(u), ..., T_n(u)."""
    t, (lo, hi) = T(np.asarray(u, float), X, Z, A, Y, e, pi_bar, y_hat, a_hat)
    return gaffke_ci(t, lo, hi, alpha)


def envelope(X, Z, A, Y, e, pi_bar, y_hat, a_hat, hulls, alpha):
    """C_N = [inf l_N(u), sup r_N(u)] over the vertices u of the box prod_j hulls[j], cut to [-1, 1]."""
    ends = [outer_ci(u, X, Z, A, Y, e, pi_bar, y_hat, a_hat, alpha) for u in product(*hulls)]
    return max(min(l for l, _ in ends), -1.0), min(max(r for _, r in ends), 1.0)


def gaffke_envelope_ci(X, Z, A, Y, e, alpha=0.05, alpha_inner=None):
    """Full pipeline: pilot (first m = floor(sqrt N) obs), inner Gaffke per stratum at alpha_inner / J,
    outer Gaffke at alpha - alpha_inner. Default alpha_inner = alpha / 10."""
    alpha_inner = alpha / 10 if alpha_inner is None else alpha_inner
    m = split(len(X))
    pi_bar, y_hat, a_hat = fit_pilot(X[:m], Z[:m], A[:m], Y[:m], e)
    d = (X[m:], Z[m:], A[m:], Y[m:], e)
    hulls = stratum_hulls(*d, y_hat, a_hat, alpha_inner / len(e))
    return envelope(*d, pi_bar, y_hat, a_hat, hulls, alpha - alpha_inner)
