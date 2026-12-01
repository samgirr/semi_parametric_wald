import numpy as np
from scipy.stats import beta

from gaffke_bounded import gaffke_ci, gaffke_pvalue


def test_matches_monte_carlo():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 3, size=40)
    L, U = gaffke_ci(x, -1, 3, alpha=0.1)
    D = rng.dirichlet(np.ones(41), size=400_000)
    assert abs(L - np.quantile(D[:, :-1] @ x - D[:, -1], 0.05)) < 5e-3
    assert abs(U - np.quantile(D[:, :-1] @ x + 3 * D[:, -1], 0.95)) < 5e-3


def test_binary_is_clopper_pearson():
    k, n = 13, 50
    L, U = gaffke_ci(np.r_[np.ones(k), np.zeros(n - k)], 0, 1)
    assert np.isclose(L, beta.ppf(0.025, k, n - k + 1)) and np.isclose(U, beta.ppf(0.975, k + 1, n - k))


def test_affine_equivariance():
    x = np.random.default_rng(2).uniform(0, 1, 30)
    L, U = gaffke_ci(x, 0, 1)
    assert np.allclose(gaffke_ci(5 + 2 * x, 5, 7), (5 + 2 * L, 5 + 2 * U))


def test_pvalue_matches_ci():
    x = np.random.default_rng(3).beta(2, 5, 25)
    L, U = gaffke_ci(x, 0, 1)
    assert np.isclose(gaffke_pvalue(x, U, 0, 1), 0.05) and np.isclose(gaffke_pvalue(x, L, 0, 1), 0.05)
    assert np.isclose(gaffke_pvalue(x, gaffke_ci(x, 0, 1, side="upper")[1], 0, 1, "less"), 0.05)
    assert np.isclose(gaffke_pvalue(x, gaffke_ci(x, 0, 1, side="lower")[0], 0, 1, "greater"), 0.05)


def test_coverage(R=2000):
    rng = np.random.default_rng(4)
    for draw, mu in [(lambda n: rng.beta(0.5, 0.5, n), 0.5), (lambda n: rng.beta(1, 9, n), 0.1),
                     (lambda n: (rng.random(n) < 0.03).astype(float), 0.03)]:
        for n in (10, 50):
            cover = np.mean([(lambda c: c[0] <= mu <= c[1])(gaffke_ci(draw(n), 0, 1)) for _ in range(R)])
            assert cover >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / R), (mu, n, cover)
