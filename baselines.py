"""Baselines on the full sample: plug-in Wald CI and Anderson-Rubin (AR) set, both cut to [-1, 1].
Wald = just-identified 2SLS with HC0 (heteroskedasticity-robust) standard error; AR = the
heteroskedasticity-robust AR test (t-test of Y - psi A on Z with HC0 variance), inverted. If the cut leaves
nothing (the whole set lies outside [-1, 1]), the interval is empty and returned as (nan, nan).

Per stratum j: n_zj = #{X=j, Z=z}, cell means Ybar_zj, Abar_zj, p_j = n_j / N,
    dY_j = Ybar_1j - Ybar_0j,  dA_j = Abar_1j - Abar_0j,  tau_j = dY_j / dA_j,  Psi_hat = sum_j p_j tau_j.
"""
import numpy as np
from scipy.stats import norm


def _cells(X, Z, V, J):
    """Cell means and variances of V, arrays of shape (2, J), and counts (2, J)."""
    n = np.zeros((2, J))
    np.add.at(n, (Z, X), 1)
    m = np.zeros((2, J))
    np.add.at(m, (Z, X), V)
    m = m / n
    v = np.zeros((2, J))
    np.add.at(v, (Z, X), (V - m[Z, X]) ** 2)
    return m, v / n, n


def wald_ci(X, Z, A, Y, J, alpha=0.05):
    """Psi_hat +- z_{1-alpha/2} se, with the influence function of the cell-means plug-in:
    phi_i = (tau_j - Psi) + [Z_i/e_j (R_i - Rbar_1j) - (1-Z_i)/(1-e_j) (R_i - Rbar_0j)] / dA_j,
    R_i = Y_i - tau_j A_i, j = X_i, e_j = n_1j / n_j (empirical, as the plug-in uses it)."""
    mY, _, n = _cells(X, Z, Y, J)
    mA, _, _ = _cells(X, Z, A, J)
    dA = mA[1] - mA[0]
    tau = (mY[1] - mY[0]) / dA
    p = n.sum(0) / len(X)
    psi = p @ tau
    if not np.all(np.isfinite(tau)):
        return -1.0, 1.0  # a cell is empty or dA_j = 0: no Wald interval
    R = Y - tau[X] * A
    mR = mY - tau * mA
    e = n[1] / n.sum(0)
    phi = tau[X] - psi + (Z / e[X] * (R - mR[1, X]) - (1 - Z) / (1 - e[X]) * (R - mR[0, X])) / dA[X]
    h = norm.ppf(1 - alpha / 2) * np.sqrt(np.mean(phi ** 2) / len(X))
    lo, hi = max(psi - h, -1.0), min(psi + h, 1.0)
    return (lo, hi) if lo <= hi else (np.nan, np.nan)  # interval entirely outside [-1, 1]: empty


def ar_sets(X, Z, A, Y, J, alpha, grid=np.linspace(-1, 1, 2001)):
    """Per-stratum AR acceptance on a grid: psi kept if |dY_j - psi dA_j| <= z_{1-alpha/2} se_j(psi),
    se_j(psi)^2 = sum_z Var(Y - psi A | z, j) / n_zj. Returns a boolean array (J, len(grid))."""
    mY, vY, n = _cells(X, Z, Y, J)
    mA, vA, _ = _cells(X, Z, A, J)
    c = np.zeros((2, J))
    np.add.at(c, (Z, X), (Y - mY[Z, X]) * (A - mA[Z, X]))
    cYA = c / n
    g = grid[:, None]
    stat = ((mY[1] - mY[0]) - g * (mA[1] - mA[0])) ** 2
    g3 = grid[:, None, None]
    var = ((vY - 2 * g3 * cYA + g3 ** 2 * vA) / n).sum(1)
    return (stat <= norm.ppf(1 - alpha / 2) ** 2 * var).T


def ar_ci(X, Z, A, Y, J, alpha=0.05, grid=np.linspace(-1, 1, 2001)):
    """J = 1: hull of the AR set in [-1, 1]. J > 1: per-stratum AR at alpha / J (Bonferroni), then
    projection [sum_j p_j min G_j, sum_j p_j max G_j] with p_j = n_j / N. If some G_j has no point in
    [-1, 1], the AR set is empty: (nan, nan)."""
    keep = ar_sets(X, Z, A, Y, J, alpha / J, grid)
    if not keep.any(1).all():
        return np.nan, np.nan
    lo = np.array([grid[k].min() for k in keep])
    hi = np.array([grid[k].max() for k in keep])
    p = np.bincount(X, minlength=J) / len(X)
    return float(p @ lo), float(p @ hi)
