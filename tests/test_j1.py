from itertools import product

import numpy as np

from environments import E3, E4, E6
from gaffke_bounded import gaffke_ci
from j1 import accept, bounds, score, smoothed_means, wald_ratio_ci


def _inference_data(env, N, seed):
    _, Z, A, Y, _ = env.sample(N, np.random.default_rng(seed))
    m = int(np.sqrt(N))
    return Z[m:], A[m:], Y[m:], smoothed_means(Z[:m], Y[:m])[0], smoothed_means(Z[:m], A[:m])[0]


def test_smoothed_means_eq3():
    Z = np.array([0, 0, 1])
    W = np.array([1.0, 0.0, 1.0])
    assert np.allclose(smoothed_means(Z, W), [(1 + 1) / (2 + 2), (1 + 1) / (1 + 2)])
    assert np.allclose(smoothed_means(np.array([1]), np.array([1.0])), [0.5, 2 / 3])  # empty arm -> 1/2


def test_bounds_hold_for_continuous_data():
    Z, A, Y, muY0, muA0 = _inference_data(E6(), 3000, 0)
    for psi in (-1, -0.3, 0, 0.7, 1):
        lo, hi = bounds(psi, 0.5, muY0, muA0)
        s = score(psi, Z, A, Y, 0.5, muY0, muA0)
        assert lo <= s.min() and s.max() <= hi


def test_quantiles_match_brute_force_dirichlet():
    Z, A, Y, muY0, muA0 = _inference_data(E4(), 400, 1)
    rng = np.random.default_rng(2)
    D = rng.dirichlet(np.ones(len(Z) + 1), size=200_000)
    for psi in (-0.5, 0.25, 0.8):
        s = score(psi, Z, A, Y, 0.5, muY0, muA0)
        Bm, Bp = bounds(psi, 0.5, muY0, muA0)
        Wm = D[:, 1:] @ s + Bm * D[:, 0]
        Wp = D[:, 1:] @ s + Bp * D[:, 0]
        lo, hi = gaffke_ci(s, Bm, Bp, 0.05)
        assert abs(lo - np.quantile(Wm, 0.025)) < 0.01 and abs(hi - np.quantile(Wp, 0.975)) < 0.01


def test_bisection_matches_fine_grid():
    for env, seed in ((E4(), 3), (E6(), 4)):
        _, Z, A, Y, _ = env.sample(1500, np.random.default_rng(seed))
        lo, hi = wald_ratio_ci(Z, A, Y, 0.5)
        m = int(np.sqrt(1500))
        muY0, muA0 = smoothed_means(Z[:m], Y[:m])[0], smoothed_means(Z[:m], A[:m])[0]
        fine = np.linspace(-1, 1, 4001)
        ok = fine[[accept(p, Z[m:], A[m:], Y[m:], 0.5, muY0, muA0, 0.05) for p in fine]]
        assert abs(lo - ok.min()) < 1e-3 and abs(hi - ok.max()) < 1e-3
        assert np.all(np.diff(ok) < 1e-3)  # G is an interval here (no gaps on the fine grid)


def test_two_piece_G_gives_its_hull():
    """Weak IV (E3, N = 300, seed 2): G = [-1, -0.62] U [0.27, 1]. C_N must be the hull [-1, 1],
    not the piece that contains the Wald point (the old outward walk returned only one piece)."""
    _, Z, A, Y, _ = E3().sample(300, np.random.default_rng(2))
    m = int(np.sqrt(300))
    muY0, muA0 = smoothed_means(Z[:m], Y[:m])[0], smoothed_means(Z[:m], A[:m])[0]
    assert accept(-0.8, Z[m:], A[m:], Y[m:], 0.5, muY0, muA0, 0.05)
    assert not accept(0.0, Z[m:], A[m:], Y[m:], 0.5, muY0, muA0, 0.05)
    assert accept(0.6, Z[m:], A[m:], Y[m:], 0.5, muY0, muA0, 0.05)
    assert wald_ratio_ci(Z, A, Y, 0.5) == (-1.0, 1.0)


def test_G_narrower_than_the_grid_step_is_found():
    """Strong IV, rare outcome (P(Y = 1) = 1%), Psi = 0, N = 20000: G is about 0.02 wide. With the 41-point grid
    it fell between two grid points in 6% of samples and the interval was returned as [-1, 1]; here the grid is
    just {-1, 1}, so only the added root of the score's sample mean can find G."""
    env = E4()
    env.y_at = env.y_nt = env.y_co = 0.01
    env.gamma, env.tau = np.array([0.3]), np.array([0.0])
    _, Z, A, Y, _ = env.sample(20000, np.random.default_rng(11))
    lo, hi = wald_ratio_ci(Z, A, Y, 0.5, grid=np.array([-1.0, 1.0]))
    assert 0 < hi - lo < 0.05
