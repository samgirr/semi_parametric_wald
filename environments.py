"""Simulation environments E1-E15 for the expected conditional Wald functional (true Psi = 0.25 in E1-E11, 0 in E12-E15)."""
import numpy as np


class Environment:
    """X ~ Uniform{0..J-1}, Z | X=x ~ Bernoulli(e(x)) with e known.

    Binary A: complier w.p. gamma(x), always-taker w.p. at_share (1 - gamma(x)), never-taker otherwise,
        A = 1{at} + Z 1{co},  Y ~ Bernoulli(y_at) (at), Bernoulli(y_nt) (nt), Bernoulli(y_co + tau(x)(A - 1/2)) (co),
        with (y_at, y_nt, y_co, at_share) = (0.6, 0.3, 0.35, 0.5) unless a subclass changes them.
    Continuous A: U ~ Uniform(0,1) unobserved, A ~ Beta(10 mu, 10 (1 - mu)) with mu = 0.2 + gamma Z + 0.3 U,
        Y ~ Bernoulli(0.2 + tau A + 0.3 U).
    In both, gamma(x) = E[A|Z=1,x] - E[A|Z=0,x] and Psi(P, x) = tau(x).
    drifting=True uses gamma * sqrt(1000 / n) (local-to-zero weak IV, equal to gamma at n = 1000). It keeps
    the first-stage F fixed as n grows (Staiger-Stock asymptotics), so a weak design stays weak at every n;
    use it with E1, E3, E5 to check that validity does not rely on the instrument getting stronger with n.
    """

    gamma = tau = e = None  # set by each subclass
    continuous_A = False
    y_at, y_nt = 0.6, 0.3  # P(Y = 1) for always-takers and never-takers (binary A)
    y_co = 0.35  # complier P(Y = 1) is y_co + tau (A - 1/2)
    at_share = 0.5  # share of non-compliers who are always-takers (0 = one-sided noncompliance)

    def __init__(self, drifting=False):
        self.drifting = drifting

    def psi(self):
        """True Psi(P, x) per stratum and Psi(P)."""
        return self.tau, self.tau.mean()

    def sample(self, n, rng):
        """Return X, Z, A, Y and the known propensity e(X)."""
        gamma = self.gamma * np.sqrt(1000 / n) if self.drifting else self.gamma
        X = rng.integers(len(self.tau), size=n)
        Z = (rng.random(n) < self.e[X]).astype(int)
        g, t = gamma[X], self.tau[X]
        u = rng.random(n)
        if self.continuous_A:
            mu = 0.2 + g * Z + 0.3 * u
            A = rng.beta(10 * mu, 10 * (1 - mu))
            m = 0.2 + t * A + 0.3 * u
        else:
            co = u < g
            at = ~co & (u < g + self.at_share * (1 - g))
            A = (at | (co & (Z == 1))).astype(float)
            m = np.where(co, self.y_co + t * (A - 0.5), np.where(at, self.y_at, self.y_nt))
        Y = (rng.random(n) < m).astype(float)
        return X, Z, A, Y, self.e[X]


class E1(Environment):
    """Weak IV, binary A, J = 4 (gamma = 0.1 per stratum, F ~ 2 per stratum at N = 1000).
    Purpose: stratified weak-instrument case. Expect plug-in Wald to be unreliable and robust intervals
    to stay valid but wide."""
    gamma = np.array([0.1, 0.1, 0.1, 0.1])
    tau = np.array([0.1, 0.2, 0.3, 0.4])
    e = np.array([0.3, 0.5, 0.5, 0.7])


class E2(Environment):
    """Strong IV, binary A, J = 4 (gamma = 0.5 to 0.8, per-stratum F ~ 70 to 370 at N = 1000).
    Purpose: regular stratified case with varying known propensities. Expect all methods to cover
    and the efficient ones to approach the efficient Wald width."""
    gamma = np.array([0.5, 0.6, 0.7, 0.8])
    tau = np.array([0.1, 0.2, 0.3, 0.4])
    e = np.array([0.3, 0.5, 0.5, 0.7])


class E3(Environment):
    """Weak IV, binary A, J = 1 (gamma = 0.05, F ~ 2.5 at N = 1000).
    Purpose: the classic weak Wald ratio. Expect Wald to be unreliable and AR / Gaffke to return
    wide, often full [-1, 1] intervals while keeping coverage."""
    gamma, tau, e = np.array([0.05]), np.array([0.25]), np.array([0.5])


class E4(Environment):
    """Strong IV, binary A, J = 1 (gamma = 0.5, F ~ 330 at N = 1000).
    Purpose: regular single-stratum benchmark. Expect every method to cover and Gaffke width to
    converge to the efficient Wald width."""
    gamma, tau, e = np.array([0.5]), np.array([0.25]), np.array([0.5])


class E5(Environment):
    """Weak IV, continuous A in [0, 1], J = 1 (gamma = 0.02, F ~ 3.6 at N = 1000).
    Purpose: weak instrument with a continuous treatment and an unobserved confounder U.
    Expect the same picture as E3, now with every score value distinct."""
    gamma, tau, e = np.array([0.02]), np.array([0.25]), np.array([0.5])
    continuous_A = True


class E6(Environment):
    """Strong IV, continuous A in [0, 1], J = 1 (gamma = 0.3, F ~ 820 at N = 1000).
    Purpose: regular case with a continuous treatment and confounding. Expect all methods to cover
    and Gaffke width to approach the efficient width."""
    gamma, tau, e = np.array([0.3]), np.array([0.25]), np.array([0.5])
    continuous_A = True



class E7(Environment):
    """Weak IV, binary A, J = 1, maximal confounding (gamma = 0.05 as E3; always-takers have Y = 1 and
    never-takers Y = 0, the most confounding this design allows; rho = corr(Y - tau A, A - E[A | Z]) is
    0.05 in E3). Purpose: the standard weak-IV stress case. With high endogeneity the Wald interval should
    under-cover, while AR and Gaffke stay valid."""
    gamma, tau, e = np.array([0.05]), np.array([0.25]), np.array([0.5])
    y_at, y_nt = 1.0, 0.0


class E8(Environment):
    """Rare outcome, binary A, J = 1 (gamma = 0.3, F ~ 100 at N = 1000; P(Y = 1) = 0.7% in the Z = 0 arm and
    4.4% overall: always- and never-takers have Y = 1 w.p. 0.01, compliers 0 untreated and 0.25 treated).
    Purpose: a strong instrument but very few events, where the CLT behind Wald and AR is poor at small N and
    the finite-sample guarantee of Gaffke should matter."""
    gamma, tau, e = np.array([0.3]), np.array([0.25]), np.array([0.5])
    y_at, y_nt, y_co = 0.01, 0.01, 0.125


class E9(Environment):
    """One-sided noncompliance, binary A, J = 1 (gamma = 0.05 as E3, but no always-takers: the 95% who do not
    respond to Z are all never-takers, so A = 0 whenever Z = 0 and only 2.5% of units are treated).
    Purpose: the encouragement-design version of E3, with the same share of non-responders to the instrument."""
    gamma, tau, e = np.array([0.05]), np.array([0.25]), np.array([0.5])
    at_share = 0.0


class E10(Environment):
    """Weak IV, binary A, J = 1, unbalanced Z (E3 with e = 0.2 instead of 0.5; F ~ 1.6 at N = 1000).
    Purpose: only 20% of units get Z = 1, so the weight w(Z) is +5 or -1.25 instead of +-2 and the score is
    skewed. Same Psi; less information (Var ~ 1 / (e (1 - e))) and wider Gaffke bounds."""
    gamma, tau, e = np.array([0.05]), np.array([0.25]), np.array([0.2])


class E11(Environment):
    """Strong IV, binary A, J = 1, unbalanced Z (E4 with e = 0.2 instead of 0.5; F ~ 210 at N = 1000).
    Purpose: the regular case with a skewed score. Expect every method to cover asymptotically and the
    efficient width to be about 25% wider than in E4."""
    gamma, tau, e = np.array([0.5]), np.array([0.25]), np.array([0.2])


class E12(Environment):
    """Smucler et al. strong IV, binary A, J = 1 (their design with pi = 5, Y rescaled to (Y + 2) / 4: 25% compliers,
    50% always-takers with Y = 1, 25% never-takers with Y = 0, compliers Y = 0 treated or not, so Psi = 0;
    F ~ 70 at N = 1000, rho ~ 0.8). Purpose: a published design (Smucler et al. 2025, code
    github.com/david26694/simulations-score-confidence-set, src/dgp.py) with strong confounding; its X only
    switches the first stage on (X > 0), so the J = 1 analysis ignores it."""
    gamma, tau, e = np.array([0.25]), np.array([0.0]), np.array([0.5])
    y_at, y_nt, y_co = 1.0, 0.0, 0.0
    at_share = 0.5 / (1 - 0.25)


class E13(Environment):
    """Smucler et al. weak IV, binary A, J = 1 (E12 with pi = 0.15 / sqrt(N): 0.095% compliers at N = 1000, about
    one unit; use drifting=True, which matches their complier share at every N to 4 digits; F ~ 0, median 0.45 as
    with no instrument, rho ~ 1). Purpose: Psi is essentially unidentified, so a valid interval must be close to
    [-1, 1] at least 95% of the time; Y = A except for the rare treated compliers, so Wald centers at 1."""
    gamma, tau, e = np.array([0.000946]), np.array([0.0]), np.array([0.5])  # P(X > 0) P(-pi < u <= 0), N = 1000
    y_at, y_nt, y_co = 1.0, 0.0, 0.0
    at_share = 0.5 / (1 - gamma[0])


class E14(Environment):
    """Rare outcome, no effect, unbalanced Z, binary A, J = 1 (gamma = 0.3, e = 0.1, F ~ 36 at N = 1000; everyone has
    P(Y = 1) = 1%, so Psi = 0). Purpose: a failure mode of AR (and Wald). Only 10% of units get Z = 1, so at N = 1000
    that arm has about one event and none in 37% of samples; the AR test of psi = 0 is then about sqrt(number of
    events in the Z = 0 arm) ~ 3 and rejects the truth. Gaffke uses the known bounds of the score and stays valid."""
    gamma, tau, e = np.array([0.3]), np.array([0.0]), np.array([0.1])
    y_at, y_nt, y_co = 0.01, 0.01, 0.01


class E15(Environment):
    """Very rare outcome, no effect, binary A, J = 1 (gamma = 0.3, e = 0.5, F ~ 100 at N = 1000; everyone has
    P(Y = 1) = 0.3%, about the 0.6% mortality of the vitamin A trial of Sommer and Zeger 1991, halved).
    Purpose: a failure mode of Gaffke's efficiency. The score can range over about +-2 while its sd is about 0.1,
    so the Dirichlet weights on the bounds keep the Gaffke interval wider than Wald / AR until N is large."""
    gamma, tau, e = np.array([0.3]), np.array([0.0]), np.array([0.5])
    y_at, y_nt, y_co = 0.003, 0.003, 0.003


if __name__ == "__main__":  # check: empirical first stage and Wald ratio per stratum vs (gamma, tau)
    rng = np.random.default_rng(0)
    for env in (E1(), E2(), E3(), E4(), E5(), E6(), E7(), E8(), E9(), E10(), E11(), E12(), E14(), E15()):  # E13: first stage too small to check here
        X, Z, A, Y, _ = env.sample(1_000_000, rng)
        for x in range(len(env.tau)):
            s1, s0 = (X == x) & (Z == 1), (X == x) & (Z == 0)
            fs = A[s1].mean() - A[s0].mean()
            print(type(env).__name__, x, f"gamma={env.gamma[x]:.2f} fs={fs:.3f}",
                  f"tau={env.tau[x]:.2f} wald={(Y[s1].mean() - Y[s0].mean()) / fs:.3f}")
