"""RIPr vs Gaffke, Wald and AR on the same replications: results/ripr_sim.csv joined with the rows of
results/j1_sim.csv that have the same seeds. Writes results/ripr_summary.csv and results/ripr_coverage_width.png
(efficient width taken from results/j1_summary.csv)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analyze_j1
from analyze_j1 import PSI, draw

if __name__ == "__main__":
    r = pd.read_csv("results/ripr_sim.csv").replace({"method": {"ripr": "RIPr"}})
    j = pd.read_csv("results/j1_sim.csv")
    d = pd.concat([r, j.merge(r[["env", "n", "seed", "rep"]], on=["env", "n", "seed", "rep"])])
    psi = d.env.map(PSI)
    d["cover"] = (d.lo <= psi) & (psi <= d.hi)
    d["width"] = (d.hi - d.lo).fillna(0)
    s = d.groupby(["env", "n", "method"]).agg(reps=("cover", "size"), coverage=("cover", "mean"),
                                              median_width=("width", "median")).reset_index()
    s["mc_se"] = np.sqrt(s.coverage * (1 - s.coverage) / s.reps)
    eff = pd.read_csv("results/j1_summary.csv").drop_duplicates(["env", "n"])[["env", "n", "eff_width"]]
    s = s.merge(eff, on=["env", "n"])
    s["rel_width"] = s.median_width / s.eff_width
    s.to_csv("results/ripr_summary.csv", index=False, float_format="%.4f")
    print(s.pivot_table(index=["env", "n"], columns="method", values=["coverage", "rel_width"]).round(3).to_string())

    analyze_j1.COLORS["RIPr"] = "#7a4fa0"
    envs, ncol = list(PSI), 5
    nblk = -(-len(envs) // ncol)
    fig, axs = plt.subplots(2 * nblk, ncol, figsize=(2.6 * ncol, 3.7 * nblk), layout="constrained")
    for k, e in enumerate(envs):
        cov, wid = axs[2 * (k // ncol), k % ncol], axs[2 * (k // ncol) + 1, k % ncol]
        draw(s, e, cov, wid, e in analyze_j1.LOG_WIDTH)
        cov.set_title(e, fontsize=11)
    for b in range(nblk):
        axs[2 * b, 0].set_ylabel("coverage")
        axs[2 * b + 1, 0].set_ylabel("median width")
    handles = axs[0, 0].get_legend_handles_labels()[0] + axs[1, 0].get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle("J = 1: RIPr vs Gaffke, Wald, AR on the same 1000 replications per cell "
                 "(bars ±1.96 MC SE, dotted 0.95)", fontsize=12)
    fig.savefig("results/ripr_coverage_width.png", dpi=150)
