"""J = 1 simulation: eq. (8) Gaffke interval vs plug-in Wald vs Anderson-Rubin on E3-E15 (+ drifting weak).
Appends to results/j1_sim.csv (one row per replication and method), skipping chunks already there.
Usage: python simulate_j1.py [reps]"""
import os
import sys
from multiprocessing import Pool

import numpy as np

from baselines import ar_ci, wald_ci
from environments import E3, E4, E5, E6, E7, E8, E9, E10, E11, E12, E13, E14, E15
from j1 import wald_ratio_ci

ENVS = {"E3": (E3, False), "E3-drift": (E3, True), "E4": (E4, False),
        "E5": (E5, False), "E5-drift": (E5, True), "E6": (E6, False), "E7": (E7, False),
        "E8": (E8, False), "E9": (E9, False), "E10": (E10, False), "E11": (E11, False),
        "E12": (E12, False), "E13": (E13, True),  # E13 is defined as a drifting design (Smucler et al.)
        "E14": (E14, False), "E15": (E15, False)}
NS = (250, 500, 1000, 2000, 5000)


def run(task):
    name, n, seed, reps = task
    Env, drift = ENVS[name]
    env, rng, rows = Env(drifting=drift), np.random.default_rng(seed), []
    for r in range(reps):
        X, Z, A, Y, _ = env.sample(n, rng)
        for method, (lo, hi) in (("gaffke", wald_ratio_ci(Z, A, Y, env.e[0])),
                                 ("wald", wald_ci(X, Z, A, Y, 1)), ("AR", ar_ci(X, Z, A, Y, 1))):
            rows.append(f"{name},{n},{seed},{r},{method},{lo:.6f},{hi:.6f}")
    return rows


if __name__ == "__main__":
    reps, chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 1000, 50
    # one seed per (design, n, chunk); distinct across cells, so no two cells share a random stream
    tasks = [(name, n, 10_000 * i + 1000 * k + c, chunk) for i, name in enumerate(ENVS) for k, n in enumerate(NS)
             for c in range(reps // chunk)]
    # resume: skip the chunks already in the file (same seeds, so a 10000-rep run extends a 1000-rep run)
    out = "results/j1_sim.csv"
    if not os.path.exists(out):
        with open(out, "w") as f:
            f.write("env,n,seed,rep,method,lo,hi\n")
    with open(out) as f:
        done = {tuple(line.split(",")[:3]) for line in f}
    tasks = [t for t in tasks if (t[0], str(t[1]), str(t[2])) not in done]
    tasks.sort(key=lambda t: -t[1])  # largest n first for better load balance
    with Pool() as pool:
        for i, rows in enumerate(pool.imap_unordered(run, tasks)):
            with open(out, "a") as f:  # reopen per chunk, so finished chunks are saved if the run stops
                f.write("\n".join(rows) + "\n")
            print(f"{i + 1}/{len(tasks)} chunks", flush=True)
