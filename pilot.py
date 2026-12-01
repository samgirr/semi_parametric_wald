"""Block 1 of the Gaffke envelope: fit and freeze the pilot.

m = floor(sqrt(N)) pilot observations, n = N - m inference observations.
Per stratum j (pilot data only, e_j = P(Z=1 | X=j) known):
    pi_hat_j = mean(A | Z=1, j) - mean(A | Z=0, j),     pi_bar_j = max(pi_hat_j, eps_m)
    y_hat_j  = (1 - e_j) mean(Y | Z=1, j) + e_j mean(Y | Z=0, j)     (a_hat_j: same with A)
    c_hat_j(v) = y_hat_j - v a_hat_j
"""
import numpy as np


def split(N):
    """Pilot size m = floor(sqrt(N)); the first m observations are the pilot, the other n = N - m the inference sample."""
    return int(np.sqrt(N))


def _cell_means(X, Z, V, J):
    """mean(V | Z=z, X=j) as a (2, J) array; empty cells are nan."""
    s = np.zeros((2, J))
    k = np.zeros((2, J))
    np.add.at(s, (Z, X), V)
    np.add.at(k, (Z, X), 1)
    with np.errstate(invalid="ignore"):
        return s / k


def fit_pilot(X, Z, A, Y, e, eps=None):
    """Frozen pilot quantities per stratum: pi_bar (J,), y_hat (J,), a_hat (J,).

    e: known propensity per stratum, shape (J,). eps defaults to m^(-1/2)."""
    J, m = len(e), len(X)
    eps = m ** -0.5 if eps is None else eps
    mA, mY = _cell_means(X, Z, A, J), _cell_means(X, Z, Y, J)
    pi_bar = np.maximum(np.nan_to_num(mA[1] - mA[0], nan=0.0), eps)  # empty cell -> eps
    mA, mY = np.nan_to_num(mA, nan=0.5), np.nan_to_num(mY, nan=0.5)  # empty cell -> midpoint of [0, 1]
    y_hat = (1 - e) * mY[1] + e * mY[0]
    a_hat = (1 - e) * mA[1] + e * mA[0]
    return pi_bar, y_hat, a_hat


def c_hat(v, y_hat, a_hat):
    """Centering c_hat_j(v) = y_hat_j - v_j a_hat_j (v scalar or per-stratum array)."""
    return y_hat - v * a_hat
