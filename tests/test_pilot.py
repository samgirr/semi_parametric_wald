import numpy as np

from environments import E2
from pilot import c_hat, fit_pilot, split


def test_split():
    assert split(1000) == 31 and split(10_000) == 100


def test_pilot_recovers_first_stage_and_centering():
    env = E2()
    X, Z, A, Y, _ = env.sample(400_000, np.random.default_rng(0))
    pi_bar, y_hat, a_hat = fit_pilot(X, Z, A, Y, env.e)
    assert np.allclose(pi_bar, env.gamma, atol=0.01)
    # E[w_j(Z)(Y - vA - c)] = pi_j (tau_j - v) for any c; this c minimizes the variance of w_j(Z)(Y - vA - c)
    v = 0.3
    for j in range(len(env.e)):
        s = X == j
        w = Z[s] / env.e[j] - (1 - Z[s]) / (1 - env.e[j])
        R = Y[s] - v * A[s]
        c = c_hat(v, y_hat, a_hat)[j]
        assert abs(np.mean(w * (R - c)) - env.gamma[j] * (env.tau[j] - v)) < 0.01
        grid = c + np.linspace(-0.2, 0.2, 9)
        assert np.argmin([np.var(w * (R - g)) for g in grid]) == 4


def test_empty_cells_and_floor():
    X = np.array([0, 0, 1])
    Z = np.array([1, 1, 0])
    pi_bar, y_hat, a_hat = fit_pilot(X, Z, np.ones(3), np.zeros(3), np.array([0.5, 0.5]), eps=0.1)
    assert np.allclose(pi_bar, 0.1) and np.all(np.isfinite(y_hat)) and np.all(np.isfinite(a_hat))
