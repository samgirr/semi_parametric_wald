import numpy as np

from environments import E3, E4
from ripr import log_evalue, moments, ripr_ci, ripr_lambda


def test_factors_nonnegative_and_mean_one_under_null():
    env, rng = E4(), np.random.default_rng(0)
    _, Z, A, Y, _ = env.sample(400, rng)
    for psi in (-0.5, 0.25, 0.9):
        lam = ripr_lambda(psi, Z, A, Y, 0.5)
        grid = np.linspace(0, 1, 11)
        for z in (0, 1):  # whole sample space, not only the corners
            a, y = np.meshgrid(grid, grid)
            assert (1 + moments(psi, np.full(a.size, z), a.ravel(), y.ravel(), 0.5) @ lam >= 0).all()
    lam = ripr_lambda(0.25, Z, A, Y, 0.5)
    _, Z, A, Y, _ = env.sample(2_000_000, rng)  # true psi = 0.25: each factor has mean 1
    assert abs(np.mean(1 + moments(0.25, Z, A, Y, 0.5) @ lam) - 1) < 3e-3


def test_true_psi_rejected_at_most_alpha():
    env = E3()  # weak IV
    rej = [log_evalue(0.25, *env.sample(500, np.random.default_rng(s))[1:4], 0.5, 250) >= np.log(20)
           for s in range(400)]
    assert np.mean(rej) <= 0.05


def test_ci_contains_wald_point_strong_iv():
    _, Z, A, Y, _ = E4().sample(2000, np.random.default_rng(3))
    lo, hi = ripr_ci(Z, A, Y, 0.5)
    w = Z / 0.5 - (1 - Z) / 0.5
    assert lo <= np.mean(w * Y) / np.mean(w * A) <= hi and hi - lo < 1
