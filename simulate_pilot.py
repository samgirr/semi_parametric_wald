"""Pilot size experiment (J = 1): the Gaffke interval of eq. (8) with pilot size m = floor(N^kappa),
kappa = 0, 0.1, ..., 0.9 (kappa = 0.5 is the default sqrt N; kappa = 0 is a single point). The pilot only sets
the centering c(v) = mu_Y0 - v mu_A0 of the score; any pilot independent of the inference sample keeps the test
valid, so the question is width: a larger pilot centers better but leaves N - m points for the test. All ten m
are run on the same data set in each replication, with the seeds of simulate_j1.py, so kappa = 0.5 reproduces the
main run and Wald / AR (which use all N points) are on the same data.
Usage: python simulate_pilot.py [reps]  -> results/pilot_sim.csv (resumes), results/pilot_summary.csv, results/pilot_size.png"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from simulate_j1 import ENVS, NS
from j1 import wald_ratio_ci

DESIGNS = ("E3", "E4")  # the canonical weak / strong pair
SIZES = (250, 1000, 5000)
KAPPAS = np.round(np.arange(0, 1, 0.1), 1)  # pilot m = floor(N^kappa); + 1e-9 so an exact power is not rounded down
OUT = "results/pilot_sim.csv"


def run(task):
    name, n, seed, reps = task
    Env, drift = ENVS[name]
    env, rng, rows = Env(drifting=drift), np.random.default_rng(seed), []
    for r in range(reps):
        _, Z, A, Y, _ = env.sample(n, rng)
        for k in KAPPAS:
            m = int(n ** k + 1e-9)
            lo, hi = wald_ratio_ci(Z, A, Y, env.e[0], m=m)
            rows.append(f"{name},{n},{seed},{r},{k},{m},{lo:.6f},{hi:.6f}")
    return rows


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyze_j1 import PSI

    d = pd.read_csv(OUT)
    psi = d.env.map(PSI)
    d["cover"], d["width"] = (d.lo <= psi) & (psi <= d.hi), d.hi - d.lo
    s = d.groupby(["env", "n", "kappa", "m"]).agg(reps=("cover", "size"), coverage=("cover", "mean"),
                                                   median_width=("width", "median")).reset_index()
    s["mc_se"] = np.sqrt(s.coverage * (1 - s.coverage) / s.reps)
    j1 = pd.read_csv("results/j1_summary.csv").set_index(["env", "n", "method"])  # same data, all N points
    s["AR_median_width"] = [j1.loc[(e, n, "AR"), "median_width"] for e, n in zip(s.env, s.n)]
    s = s.sort_values(["env", "n", "kappa"])
    s.to_csv("results/pilot_summary.csv", index=False, float_format="%.4f")
    print(s.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(2, len(DESIGNS), figsize=(3.0 * len(DESIGNS), 5.6), layout="constrained")
    for j, e in enumerate(DESIGNS):
        for n, c in zip(SIZES, ("#9ecae1", "#3182bd", "#08306b")):
            t = s[(s.env == e) & (s.n == n)]
            x = t.kappa
            ax[0, j].errorbar(x, t.coverage, yerr=1.96 * t.mc_se, color=c, marker="o", ms=3, label=f"N = {n}")
            ax[1, j].plot(x, t.median_width, color=c, marker="o", ms=3, label=f"Gaffke, N = {n}")
            ax[1, j].axhline(t.AR_median_width.iloc[0], color=c, ls="--", lw=0.8)
        ax[0, j].axhline(0.95, color="0.5", lw=0.8, ls=":")
        ax[0, j].set_ylim(0.93, 1.0)
        ax[0, j].set_title(f"{e}: {ENVS[e][0].__doc__.split(' (')[0].replace(', J = 1', '')}", fontsize=10)
        ax[1, j].set_ylim(0, 2.05)
        for a in ax[:, j]:
            a.set_xticks(KAPPAS[::2])
        ax[1, j].set_xlabel(r"$\kappa$  (pilot $m = \lfloor N^\kappa \rfloor$)")
    ax[0, 0].set_ylabel("coverage (bars ±1.96 MC SE)")
    ax[1, 0].set_ylabel("median width\n(dashed: AR with all N points)")
    ax[1, -1].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Gaffke interval (eq. 8) by pilot size, {s.reps.min()} reps per cell\n(same data for every " + r"$\kappa$)", fontsize=11)
    fig.savefig("results/pilot_size.png", dpi=150)


if __name__ == "__main__":
    reps, chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 1000, 50
    # the seeds of simulate_j1.py: design i of ENVS, size k of NS, chunk c
    tasks = [(e, n, 10_000 * list(ENVS).index(e) + 1000 * NS.index(n) + c, chunk)
             for e in DESIGNS for n in SIZES for c in range(reps // chunk)]
    if not os.path.exists(OUT):
        with open(OUT, "w") as f:
            f.write("env,n,seed,rep,kappa,m,lo,hi\n")
    with open(OUT) as f:
        done = {tuple(line.split(",")[:3]) for line in f}
    tasks = sorted([t for t in tasks if (t[0], str(t[1]), str(t[2])) not in done], key=lambda t: -t[1])
    with Pool() as pool:
        for i, rows in enumerate(pool.imap_unordered(run, tasks)):
            with open(OUT, "a") as f:
                f.write("\n".join(rows) + "\n")
            print(f"{i + 1}/{len(tasks)} chunks", flush=True)
    summarize()
