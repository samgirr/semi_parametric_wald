"""Summarize results/j1_sim.csv: coverage (with Monte Carlo SE), median width and width relative to the
efficient Wald width 2 z sqrt(V(P)/N), V(P) = Var of the efficient influence function (Monte Carlo, 2e6 draws)."""
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate_j1 import ENVS

Z975 = 1.959964
PSI = {name: Env().psi()[1] for name, (Env, _) in ENVS.items()}  # true Psi: 0.25, or 0 in E12-E15


def label(name):
    """Descriptive label from the class docstring, e.g. 'E4: Strong IV, binary A, J = 1'."""
    Env, drift = ENVS[name]
    return f"{Env.__name__}: {Env.__doc__.split(' (')[0]}" + (", drifting" if drift else "")


def eff_var(name, n, M=2_000_000, seed=0):
    """V(P) = E[phi^2], phi = w(Z) {Y - Psi A - E[Y - Psi A | Z = 0]} / pi  (J = 1), at sample size n."""
    Env, drift = ENVS[name]
    env = Env()
    if drift:
        env.gamma = env.gamma * np.sqrt(1000 / n)  # the first stage the drifting design uses at this n
    _, Z, A, Y, _ = env.sample(M, np.random.default_rng(seed))
    R, e = Y - PSI[name] * A, env.e[0]
    w = Z / e - (1 - Z) / (1 - e)
    return np.mean((w * (R - R[Z == 0].mean())) ** 2) / env.gamma[0] ** 2


COLORS = {"gaffke": "#1f5f8b", "wald": "#c0582a", "AR": "#5b8c3a"}
LOG_WIDTH = {"E14", "E15"}  # widths far below 1 at large N: a log axis shows how many times wider Gaffke is


def draw(s, e, cov, wid, log_width=False):
    """Design e: coverage (bars +-1.96 MC SE, dotted 0.95) on axis cov, median width (dashed: efficient) on wid
    (log scale if log_width)."""
    for m, c in COLORS.items():
        t = s[(s.env == e) & (s.method == m)].sort_values("n")
        cov.errorbar(t.n, t.coverage, yerr=1.96 * t.mc_se, color=c, marker="o", ms=3,
                     label={"gaffke": "Gaffke (eq. 8)", "wald": "Wald"}.get(m, m))
        wid.plot(t.n, t.median_width, color=c, marker="o", ms=3)
    t = s[(s.env == e) & (s.method == "gaffke")].sort_values("n")
    wid.plot(t.n, t.eff_width, color="0.4", ls="--", lw=1, label="efficient width")
    cov.axhline(0.95, color="0.5", lw=0.8, ls=":")
    cov.set_ylim(min(0.90, s[s.env == e].coverage.min() - 0.02), 1.005)  # zoom out only if needed
    if log_width:
        wid.set_yscale("log")
    else:
        wid.set_ylim(0, 2.05)
    for a in (cov, wid):
        a.set_xscale("log")
        a.set_xticks([250, 1000, 5000], ["250", "1000", "5000"])
        a.minorticks_off()
    wid.set_xlabel("N")


if __name__ == "__main__":
    d = pd.read_csv("results/j1_sim.csv")
    psi = d.env.map(PSI)
    d["cover"] = (d.lo <= psi) & (psi <= d.hi)
    d["width"] = (d.hi - d.lo).fillna(0)  # an empty interval (nan, nan) has width 0 and does not cover
    s = d.groupby(["env", "n", "method"]).agg(reps=("cover", "size"), coverage=("cover", "mean"),
                                              median_width=("width", "median")).reset_index()
    s.insert(1, "design", s.env.map(label))
    s["mc_se"] = np.sqrt(s.coverage * (1 - s.coverage) / s.reps)
    V = {(e, n): eff_var(e, n) for e, n in s[["env", "n"]].drop_duplicates().itertuples(index=False)}
    s["eff_width"] = [min(2 * Z975 * np.sqrt(V[e, n] / n), 2.0) for e, n in zip(s.env, s.n)]
    s["rel_width"] = s.median_width / s.eff_width
    s.to_csv("results/j1_summary.csv", index=False, float_format="%.4f")
    print(s.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # all designs in one figure: a panel pair (coverage above, width below) per design, rows of 5
    envs, ncol = list(ENVS), 5
    nblk = -(-len(envs) // ncol)
    plt.rcParams.update({"font.size": 11})
    fig, axs = plt.subplots(2 * nblk, ncol, figsize=(2.6 * ncol, 3.7 * nblk), layout="constrained")
    for j, e in enumerate(envs):
        cov, wid = axs[2 * (j // ncol), j % ncol], axs[2 * (j // ncol) + 1, j % ncol]
        draw(s, e, cov, wid, e in LOG_WIDTH)
        name, desc = label(e).replace(", J = 1", "").split(": ", 1)
        cov.set_title(f"{name}\n" + textwrap.fill(desc.replace("[0, 1]", "[0,1]"), 28), fontsize=11)
    for j in range(len(envs), nblk * ncol):  # empty slots in the last row
        axs[2 * (j // ncol), j % ncol].axis("off")
        axs[2 * (j // ncol) + 1, j % ncol].axis("off")
    r = sorted(s.reps.unique())
    for b in range(nblk):
        axs[2 * b, 0].set_ylabel("coverage")
        axs[2 * b + 1, 0].set_ylabel("median width")
    handles = axs[0, 0].get_legend_handles_labels()[0] + axs[1, 0].get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle(f"J = 1 designs: coverage ({r[-1] if len(r) == 1 else f'{r[0]} to {r[-1]}'} reps per cell, bars ±1.96 Monte Carlo SE; "
                 "dotted line 0.95) and median width", fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(f"results/j1_coverage_width.{ext}", dpi=150)

    for e in envs:  # one small figure per design, shown under its purpose in environments.tex
        fig, (cov, wid) = plt.subplots(1, 2, figsize=(7.2, 2.4), layout="constrained")
        draw(s, e, cov, wid, e in LOG_WIDTH)
        cov.set_xlabel("N")
        cov.set_ylabel("coverage")
        wid.set_ylabel("median width" + (" (log scale)" if e in LOG_WIDTH else ""))
        fig.suptitle(label(e).replace(", J = 1", ""), fontsize=11)
        handles = cov.get_legend_handles_labels()[0] + wid.get_legend_handles_labels()[0]
        fig.legend(handles=handles, loc="outside right center", frameon=False, fontsize=9)
        fig.savefig(f"results/j1_{e}.pdf")
        plt.close(fig)
