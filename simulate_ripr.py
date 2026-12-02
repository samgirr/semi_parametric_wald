"""RIPr interval (ripr.py) on the J = 1 designs, with the same seeds as simulate_j1.py, so each replication sees the
same data as the Gaffke, Wald and AR rows of results/j1_sim.csv (paired comparison).
Appends to results/ripr_sim.csv, skipping chunks already there. Usage: python simulate_ripr.py [reps]"""
import os
import sys
from multiprocessing import Pool

import numpy as np

from ripr import ripr_ci
from simulate_j1 import ENVS, NS


def run(task):
    name, n, seed, reps = task
    Env, drift = ENVS[name]
    env, rng, rows = Env(drifting=drift), np.random.default_rng(seed), []
    for r in range(reps):
        X, Z, A, Y, _ = env.sample(n, rng)
        lo, hi = ripr_ci(Z, A, Y, env.e[0])
        rows.append(f"{name},{n},{seed},{r},ripr,{lo:.6f},{hi:.6f}")
    return rows


if __name__ == "__main__":
    reps, chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 1000, 50
    tasks = [(name, n, 10_000 * i + 1000 * k + c, chunk) for i, name in enumerate(ENVS) for k, n in enumerate(NS)
             for c in range(reps // chunk)]
    out = "results/ripr_sim.csv"
    if not os.path.exists(out):
        with open(out, "w") as f:
            f.write("env,n,seed,rep,method,lo,hi\n")
    with open(out) as f:
        done = {tuple(line.split(",")[:3]) for line in f}
    tasks = [t for t in tasks if (t[0], str(t[1]), str(t[2])) not in done]
    tasks.sort(key=lambda t: -t[1])
    with Pool() as pool:
        for i, rows in enumerate(pool.imap_unordered(run, tasks)):
            with open(out, "a") as f:
                f.write("\n".join(rows) + "\n")
            print(f"{i + 1}/{len(tasks)} chunks", flush=True)
