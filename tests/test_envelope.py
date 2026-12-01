from itertools import product

import numpy as np

from environments import E2
from envelope import T, envelope, outer_ci, score, score_bounds, stratum_hulls
from pilot import fit_pilot, split


def _data(N=3000, seed=0):
    env = E2()
    X, Z, A, Y, _ = env.sample(N, np.random.default_rng(seed))
    m = split(N)
    pi_bar, y_hat, a_hat = fit_pilot(X[:m], Z[:m], A[:m], Y[:m], env.e)
    return env, (X[m:], Z[m:], A[m:], Y[m:], env.e, pi_bar, y_hat, a_hat)


def test_score_mean_and_bounds():
    env = E2()
    X, Z, A, Y, _ = env.sample(400_000, np.random.default_rng(1))
    _, y_hat, a_hat = fit_pilot(X[:5000], Z[:5000], A[:5000], Y[:5000], env.e)
    v = np.array([-0.5, 0.0, 0.5, 1.0])
    S = score(v, X, Z, A, Y, env.e, y_hat, a_hat)
    lo, hi = score_bounds(v, env.e, y_hat, a_hat)
    for j in range(4):
        assert abs(S[X == j].mean() - env.gamma[j] * (env.tau[j] - v[j])) < 0.03  # Monte Carlo SE about 0.007
        assert lo[j] <= S[X == j].min() and S[X == j].max() <= hi[j]


def test_T_is_affine_and_separable():
    _, d = _data()
    u0, u1 = np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.1, 0.9, 0.3, 0.4])
    X = d[0]
    t0, t1, tm = (T(u, *d)[0] for u in (u0, u1, (u0 + u1) / 2))
    assert np.allclose(tm, (t0 + t1) / 2) and np.allclose(t0[X != 1], t1[X != 1])


def test_vertices_give_the_grid_extremes():
    _, d = _data()
    X, Z, A, Y, e, pi_bar, y_hat, a_hat = d
    H = stratum_hulls(X, Z, A, Y, e, y_hat, a_hat, 0.05)
    L, R = envelope(*d, H, 0.05)
    ends = np.array([outer_ci(u, *d, 0.05) for u in product(*(np.linspace(a, b, 4) for a, b in H))])
    assert np.isclose(L, max(ends[:, 0].min(), -1)) and np.isclose(R, min(ends[:, 1].max(), 1))
