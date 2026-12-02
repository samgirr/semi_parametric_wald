"""Single-stratum (J = 1) RIPr interval: invert split e-value tests of H0(psi): Psi = psi.

Null law set for a given psi (Z ~ Bernoulli(e) with e known, A, Y in [0, 1]):
    N(psi) = {P: E_P h_psi(O) = 0},   h_psi(O) = w(Z) (Y - psi A, 1),   w(Z) = Z/e - (1-Z)/(1-e)
(first coordinate: Cov(Y - psi A, Z) = 0, i.e. Wald ratio = psi; second: P(Z = 1) = e.)
For a null defined by moments, the reverse information projection (RIPr) of an alternative Q onto N(psi) gives the
numeraire e-variable 1 + lam . h_psi, with lam = argmax E_Q log(1 + lam . h_psi) over the lam for which
1 + lam . h_psi >= 0 on the whole sample space (Larsson, Ramdas and Ruf 2025). The second coordinate lets the
RIPr choose the centering c in w(Z) (Y - psi A - c) by itself (lam_2 = -lam_1 c).
    1. split: training = first m = N/2 points, evaluation = the rest
    2. alternative Q = the unrestricted MLE on training (here the empirical law); lam(psi) solves the concave
       2-d problem max mean_train log(1 + lam . h) s.t. 1 + lam . h >= delta at the corners (z, a, y) in {0,1}^3
       (h is affine in (a, y), so the corners cover all of [0, 1]^2; delta > 0 keeps a margin)
    3. E_1(psi) = prod_eval (1 + lam(psi) . h_psi(O_i)); E_2(psi) = the same with the two halves swapped;
       E(psi) = (E_1 + E_2) / 2 (cross-fitting: an average of e-variables is an e-variable); reject if E >= 1/alpha
    4. C_N = hull of the accepted psi in [-1, 1]
Validity is exact in finite samples: lam(psi) depends only on training, so for any P in N(psi) each evaluation
factor has mean 1 given training, E_P E_k(psi) = 1, so E_P E(psi) = 1, and Markov gives P(reject true psi) <= alpha.
"""
from itertools import product

import numpy as np
from scipy.optimize import minimize

from j1 import _bisect


def moments(psi, Z, A, Y, e):
    """h_psi(O) = w(Z) (Y - psi A, 1), one row per observation."""
    w = Z / e - (1 - Z) / (1 - e)
    return np.column_stack([w * (Y - psi * A), w])


def ripr_lambda(psi, Z, A, Y, e, delta=0.05):
    """lam(psi) = argmax mean log(1 + lam . h) over training, with 1 + lam . h >= delta at every corner."""
    H = moments(psi, Z, A, Y, e)
    C = moments(psi, *np.array(list(product((0, 1), repeat=3)), dtype=float).T, e)  # the 8 corners
    f = lambda lam: -np.mean(np.log(np.maximum(1 + H @ lam, 1e-300)))
    g = lambda lam: -np.mean(H / (1 + H @ lam)[:, None], axis=0)
    cons = {"type": "ineq", "fun": lambda lam: 1 - delta + C @ lam, "jac": lambda lam: C}
    return minimize(f, np.zeros(2), jac=g, constraints=[cons], method="SLSQP").x


def log_evalue(psi, Z, A, Y, e, m):
    """log E(psi): lam fitted on the first m points, product over the others."""
    lam = ripr_lambda(psi, Z[:m], A[:m], Y[:m], e)
    return np.sum(np.log(np.maximum(1 + moments(psi, Z[m:], A[m:], Y[m:], e) @ lam, 1e-300)))


def ripr_ci(Z, A, Y, e, alpha=0.05, tol=1e-4, grid=np.linspace(-1, 1, 41)):
    """C_N = hull of {psi in [-1, 1]: E(psi) < 1/alpha}, found as in j1.wald_ratio_ci (grid + the Wald point,
    then bisection of the outer edges). Nothing accepted gives [-1, 1]."""
    m = len(Z) // 2
    swap = lambda x: np.r_[x[m:], x[:m]]  # second split: train on the second half, evaluate on the first
    log_e = lambda psi: np.logaddexp(log_evalue(psi, Z, A, Y, e, m),
                                     log_evalue(psi, swap(Z), swap(A), swap(Y), e, len(Z) - m)) - np.log(2)
    f = lambda psi: log_e(psi) < np.log(1 / alpha)
    w = Z / e - (1 - Z) / (1 - e)
    if np.mean(w * A) != 0:
        grid = np.union1d(grid, np.clip(np.mean(w * Y) / np.mean(w * A), -1, 1))
    ok = np.flatnonzero([f(p) for p in grid])
    if len(ok) == 0:
        return -1.0, 1.0
    i, j = ok[0], ok[-1]
    lo = grid[0] if i == 0 else _bisect(grid[i], grid[i - 1], f, tol)
    hi = grid[-1] if j == len(grid) - 1 else _bisect(grid[j], grid[j + 1], f, tol)
    return float(lo), float(hi)
