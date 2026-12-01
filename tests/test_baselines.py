import numpy as np
from scipy.stats import norm

from baselines import ar_ci, ar_sets, wald_ci
from environments import E2, E3, E4, E6
from envelope import gaffke_envelope_ci


def _sample(env, N, seed):
    return env.sample(N, np.random.default_rng(seed))[:4]


def test_wald_strong_single_stratum_matches_textbook():
    X, Z, A, Y = _sample(E4(), 20_000, 0)
    dY = Y[Z == 1].mean() - Y[Z == 0].mean()
    dA = A[Z == 1].mean() - A[Z == 0].mean()
    tau = dY / dA
    R = Y - tau * A  # textbook IV se: sqrt(Var(R|Z=1)/n1 + Var(R|Z=0)/n0) / dA
    se = np.sqrt(R[Z == 1].var() / (Z == 1).sum() + R[Z == 0].var() / (Z == 0).sum()) / abs(dA)
    assert np.allclose(wald_ci(X, Z, A, Y, 1), (tau - 1.96 * se, tau + 1.96 * se), atol=1e-3)


def test_ar_single_stratum_matches_quadratic():
    X, Z, A, Y = _sample(E4(), 5_000, 1)
    grid = np.linspace(-1, 1, 2001)
    keep = ar_sets(X, Z, A, Y, 1, 0.05, grid)[0]
    for psi in grid[::50]:
        R = Y - psi * A
        t = (R[Z == 1].mean() - R[Z == 0].mean()) / np.sqrt(R[Z == 1].var() / (Z == 1).sum()
                                                             + R[Z == 0].var() / (Z == 0).sum())
        assert (abs(t) <= norm.ppf(0.975)) == keep[np.argmin(abs(grid - psi))]


def test_all_three_cover_on_strong_design():
    env = E2()
    X, Z, A, Y = _sample(env, 5_000, 2)
    for lo, hi in (wald_ci(X, Z, A, Y, 4), ar_ci(X, Z, A, Y, 4), gaffke_envelope_ci(X, Z, A, Y, env.e)):
        assert -1 <= lo <= 0.25 <= hi <= 1


def test_match_textbook_2sls_and_robust_ar_regression():
    """Wald = 2SLS of Y on (1, A) with instruments (1, Z) and HC0 sandwich SE; AR = HC0 t-test of the
    slope in the regression of Y - psi A on (1, Z), accepted when t^2 <= z^2."""
    z = norm.ppf(0.975)
    for Env in (E3, E6):
        _, Z, A, Y, _ = Env().sample(2000, np.random.default_rng(7))
        X, n, Zm = np.zeros(2000, int), 2000, np.c_[np.ones(2000), Z]
        W = np.c_[np.ones(n), A]
        b = np.linalg.solve(Zm.T @ W, Zm.T @ Y)
        Q = np.linalg.inv(Zm.T @ W)
        se = np.sqrt((Q @ (Zm.T * (Y - W @ b) ** 2) @ Zm @ Q.T)[1, 1])
        assert np.allclose(wald_ci(X, Z, A, Y, 1), (max(b[1] - z * se, -1), min(b[1] + z * se, 1)))
        grid = np.linspace(-1, 1, 201)
        P = np.linalg.inv(Zm.T @ Zm)
        acc = []
        for p in grid:
            c = P @ Zm.T @ (Y - p * A)
            e = Y - p * A - Zm @ c
            acc.append(c[1] ** 2 <= z ** 2 * (P @ (Zm.T * e ** 2) @ Zm @ P)[1, 1])
        assert np.array_equal(np.array(acc), ar_sets(X, Z, A, Y, 1, 0.05, grid)[0])
