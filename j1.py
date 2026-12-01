"""Single-stratum (J = 1) interval C_N of the paper, eq. (8), with the pilot of eq. (3).

    m = floor(sqrt N); pilot = first m observations, inference sample = the other n = N - m
    mu_W,z = (1 + sum_{k <= m, Z_k = z} W_k) / (n_z + 2)                          eq. (3), W in {A, Y}
    s_i(psi) = w(Z_i) {Y_i - psi A_i - mu_Y,0 + psi mu_A,0},  w(Z) = Z/e - (1-Z)/(1-e)
    B-(psi), B+(psi) = min, max of s(psi) over (z, a, y) in {0,1}^3
    W-(psi) = sum_i D_i s_i(psi) + B-(psi) D_0,  W+(psi) = same with B+,  D ~ Dirichlet(1, ..., 1)
    G = {psi in [-1, 1]: Q_{alpha/2}(W-(psi)) <= 0 <= Q_{1-alpha/2}(W+(psi))},  C_N = [inf G, sup G]
The clipped first stage pi_bar of eq. (4) multiplies s by a constant, so it does not change G and is not needed.
Budget: J = 1 needs no guard set (no beta_N, no q_N, no pooled T_i(u)): all of alpha goes to this one
inversion, alpha/2 per tail, and P(Psi not in C_N) <= P(Psi not in G) <= alpha.
"""
from itertools import product

import numpy as np

from gaffke_bounded import gaffke_pvalue


# === Roadmap block 1: Fit and freeze the pilot ============================================
# c_hat(v) = y_hat - v a_hat with y_hat = mu_Y,0 and a_hat = mu_A,0 from the pilot (pi_bar not needed for J = 1)

def smoothed_means(Z, W):
    """eq. (3): (1 + sum of W in arm z) / (n_z + 2), for z = 0, 1."""
    return np.array([(1 + W[Z == z].sum()) / ((Z == z).sum() + 2) for z in (0, 1)])


# === Roadmap block 2: Define the score ======================================================
# S_i(v) = w(Z_i) {Y_i - v A_i - c_hat(v)}, and the bounds Gaffke needs

def score(psi, Z, A, Y, e, muY0, muA0):
    """s_i(psi) = w(Z_i) {Y_i - psi A_i - mu_Y,0 + psi mu_A,0}."""
    return (Z / e - (1 - Z) / (1 - e)) * (Y - psi * A - muY0 + psi * muA0)


def bounds(psi, e, muY0, muA0):
    """B-(psi), B+(psi): min and max of the score over the corners (z, a, y) in {0,1}^3."""
    s = [score(psi, z, a, y, e, muY0, muA0) for z, a, y in product((0, 1), repeat=3)]
    return min(s), max(s)


# === Roadmap block 3: Invert stratum Gaffke ================================================
# G_N = {v in [-1, 1]: L(v) <= 0 <= U(v)}, L, U = Gaffke CI of the mean of S(v)

def accept(psi, Z, A, Y, e, muY0, muA0, alpha):
    """psi in G  <=>  Q_{alpha/2}(W-(psi)) <= 0 <= Q_{1-alpha/2}(W+(psi))
                 <=>  P(W-(psi) <= 0) >= alpha/2  and  P(W+(psi) > 0) >= alpha/2
                 <=>  two-sided Gaffke p-value of mean = 0 is >= alpha (one CDF each, no quantile search)."""
    return gaffke_pvalue(score(psi, Z, A, Y, e, muY0, muA0), 0, *bounds(psi, e, muY0, muA0)) >= alpha


# === Roadmap block 4 (J = 1): the interval C_N = [inf G_N, sup G_N] ========================
# no pooled step for J = 1 (eq. 8): the interval is the hull of G_N

def _bisect(inside, out, f, tol):
    """Edge of G between an accepted point and a rejected point, to within tol."""
    while abs(out - inside) > tol:
        mid = (inside + out) / 2
        inside, out = (mid, out) if f(mid) else (inside, mid)
    return inside


def wald_ratio_ci(Z, A, Y, e, alpha=0.05, tol=1e-4, grid=np.linspace(-1, 1, 41), m=None):
    """C_N = [inf G, sup G] of eq. (8). G need not be an interval (with a weak instrument it can be
    [-1, a] U [b, 1], as for Anderson-Rubin), so we test every point of a grid on [-1, 1], take the
    smallest and largest accepted points, and refine each outward by bisection against the next
    (rejected) grid point. Empty G gives [-1, 1]. m = pilot size, floor(sqrt N) by default (m = 0: no pilot,
    both smoothed means are 1/2)."""
    # block 1: pilot = first m points, fit and freeze c_hat; inference on the other n = N - m
    m = int(np.sqrt(len(Z))) if m is None else m
    muY0, muA0 = smoothed_means(Z[:m], Y[:m])[0], smoothed_means(Z[:m], A[:m])[0]
    Z, A, Y = Z[m:], A[m:], Y[m:]
    # blocks 2-3: f(psi) = True iff psi is in G_N (score, bounds and Gaffke test at this psi)
    f = lambda psi: accept(psi, Z, A, Y, e, muY0, muA0, alpha)
    # block 4: hull of G_N = outermost accepted grid points, refined outward by bisection. The grid also gets the
    # root of the score's sample mean (where that mean is 0, the most plausible point of G): with a strong
    # instrument and large N, G can be narrower than the grid step and would otherwise fall between grid points
    w = Z / e - (1 - Z) / (1 - e)
    den = np.mean(w * (A - muA0))
    if den != 0:
        grid = np.union1d(grid, np.clip(np.mean(w * (Y - muY0)) / den, -1, 1))
    ok = np.flatnonzero([f(p) for p in grid])
    if len(ok) == 0:
        return -1.0, 1.0
    i, j = ok[0], ok[-1]
    lo = grid[0] if i == 0 else _bisect(grid[i], grid[i - 1], f, tol)
    hi = grid[-1] if j == len(grid) - 1 else _bisect(grid[j], grid[j + 1], f, tol)
    return float(lo), float(hi)
