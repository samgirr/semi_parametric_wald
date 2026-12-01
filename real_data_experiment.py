"""Real-data experiment: the J = 1 Gaffke interval of eq. (8) against Wald and Anderson-Rubin (AR) on real data.

How it works (semi-synthetic resampling)
    1. Take a real data set (Z, A, Y) and treat it as the population. Its Wald ratio
           Psi = {mean(Y | Z=1) - mean(Y | Z=0)} / {mean(A | Z=1) - mean(A | Z=0)}
       is the true value, and its share of Z = 1 is the known propensity e.
    2. Draw many samples of size N from it with replacement. Each one is an exact i.i.d. sample from that
       population, so Psi and e are known exactly; N is kept small (250 to 5000) to stay in the low-data regime.
    3. Compute the three 95% intervals on each sample. Coverage = share of samples whose interval contains Psi.
    4. Also compute the three intervals once on the whole data set.

The three data sets (each shows a different behaviour)
    vitamin_a      rare outcome (0.5% died): AR and Wald under-cover at small N; Gaffke stays valid but is wider.
    card           strong confounding and a weak instrument at small N: Wald under-covers.
    angrist_evans  common outcome, mild confounding: every method covers; on the full data Gaffke is as short as
                   Wald and AR.

Usage
    python real_data_experiment.py vitamin_a             # 5000 resamples per N (a few minutes)
    python real_data_experiment.py card 1000             # 1000 resamples per N
    python real_data_experiment.py angrist_evans plot    # redraw the figure from the saved resamples
Outputs: results/<name>.csv (one row per resample and method), results/<name>.png and .pdf (the figure).
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from baselines import ar_ci, wald_ci
from j1 import wald_ratio_ci

MIRROR = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv"  # CSV copies of R data sets


# ============================================================================================================
# 1. The data sets. Each loader returns Z (instrument, 0/1), A (treatment, 0/1) and Y (outcome in [0, 1]).
# ============================================================================================================

def load_vitamin_a():
    """Vitamin A trial (Sommer and Zeger 1991): Z = village assigned to supplements, A = received them, Y = died.

    23,682 children in Indonesia. The data are six published cell counts (Imbens and Rubin 1997, Table 1).
    Nobody in a control village received the supplement, so noncompliance is one-sided. Villages, not children,
    were randomized; like Imbens and Rubin we ignore the clustering."""
    #                    Z  A  Y  number of children
    cells = np.array([(0, 0, 1, 74),      # control village, died
                      (0, 0, 0, 11514),   # control village, survived
                      (1, 0, 1, 34),      # treated village, did not take it, died
                      (1, 0, 0, 2385),    # treated village, did not take it, survived
                      (1, 1, 1, 12),      # treated village, took it, died
                      (1, 1, 0, 9663)])   # treated village, took it, survived
    counts = cells[:, 3]
    Z, A, Y = (np.repeat(cells[:, column], counts) for column in (0, 1, 2))
    return Z, A.astype(float), Y.astype(float)


def load_card():
    """Card (1995): Z = grew up near a four-year college, A = some college, Y = log wage rescaled to [0, 1].

    3,010 men from the NLS Young Men (R package wooldridge, data set card). Living near a college is not
    randomized, but that does not matter here: we only check inference on the Wald ratio of these data."""
    d = _download("card.csv", f"{MIRROR}/wooldridge/card.csv")
    Z = d.nearc4.values.astype(int)
    A = (d.educ >= 13).values.astype(float)  # at least one year of college
    Y = ((d.lwage - d.lwage.min()) / (d.lwage.max() - d.lwage.min())).values  # rescaled to [0, 1]
    return Z, A, Y


def load_angrist_evans():
    """Angrist and Evans (1998): Z = first two children same sex, A = third child, Y = mother worked in 1979.

    254,654 married women aged 21 to 35 with at least two children, 1980 US census (R package AER, data set
    Fertility). Parents of two boys or two girls are more likely to have a third child."""
    d = _download("Fertility.csv", f"{MIRROR}/AER/Fertility.csv")
    Z = (d.gender1 == d.gender2).values.astype(int)
    A = (d.morekids == "yes").values.astype(float)
    Y = (d.work > 0).values.astype(float)  # worked at least one week in 1979
    return Z, A, Y


def _download(filename, url):
    """Read data/<filename>, downloading it first if it is not there."""
    path = os.path.join("data", filename)
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        pd.read_csv(url).to_csv(path, index=False)
    return pd.read_csv(path)


#             name             loader               sample sizes N                  plot effects per
DATASETS = {"vitamin_a":     (load_vitamin_a,     (250, 500, 1000, 2000, 5000), 1000),
            "card":          (load_card,          (250, 500, 1000, 2000, 3010), 1),
            "angrist_evans": (load_angrist_evans, (250, 500, 1000, 2000, 5000), 1)}


# ============================================================================================================
# 2. The target and the three intervals
# ============================================================================================================

def wald_ratio(Z, A, Y):
    """The Wald ratio: effect of Z on Y divided by effect of Z on A."""
    return (Y[Z == 1].mean() - Y[Z == 0].mean()) / (A[Z == 1].mean() - A[Z == 0].mean())


# AR is inverted on a grid of candidate values; the grid is fine near 0 because vitamin A's effect is only -0.003
AR_GRID = np.union1d(np.linspace(-1, 1, 2001), np.linspace(-0.05, 0.05, 10001))


def three_intervals(Z, A, Y, e):
    """95% intervals for Psi from one sample: Gaffke (eq. 8, ours), plug-in Wald and Anderson-Rubin."""
    X = np.zeros(len(Z), dtype=int)  # one stratum (J = 1)
    return {"gaffke": wald_ratio_ci(Z, A, Y, e, tol=1e-6),  # tol: endpoints to 1e-6, again for vitamin A
            "wald": wald_ci(X, Z, A, Y, 1),
            "AR": ar_ci(X, Z, A, Y, 1, grid=AR_GRID)}


def efficient_width(Z, A, Y, n):
    """2 z_0.975 sqrt(V / n): the width of an oracle interval using the efficient variance V of the population."""
    psi, e = wald_ratio(Z, A, Y), Z.mean()
    w = Z / e - (1 - Z) / (1 - e)  # +1/e if Z = 1, -1/(1-e) if Z = 0
    R = Y - psi * A
    first_stage = A[Z == 1].mean() - A[Z == 0].mean()
    V = np.mean((w * (R - R[Z == 0].mean())) ** 2) / first_stage ** 2  # variance of the efficient influence fn
    return 2 * 1.959964 * np.sqrt(V / n)


# ============================================================================================================
# 3. Resampling: each worker process gets the population once, then runs chunks of resamples
# ============================================================================================================

POPULATION = {}


def _set_population(Z, A, Y):
    POPULATION.update(Z=Z, A=A, Y=Y, e=Z.mean())


def resample_chunk(task):
    """`reps` samples of size n drawn with replacement; one row (n, seed, rep, method, lo, hi) per interval."""
    n, seed, reps = task
    Z, A, Y, e = POPULATION["Z"], POPULATION["A"], POPULATION["Y"], POPULATION["e"]
    rng, rows = np.random.default_rng(seed), []
    for rep in range(reps):
        i = rng.integers(len(Z), size=n)  # row numbers of the sample
        for method, (lo, hi) in three_intervals(Z[i], A[i], Y[i], e).items():
            rows.append((n, seed, rep, method, lo, hi))
    return rows


def run_resamples(Z, A, Y, sizes, reps, chunk=50):
    """reps samples for each n in sizes, in chunks of 50 spread over all cores. Seed = 1000 k + chunk number."""
    tasks = [(n, 1000 * k + c, chunk) for k, n in enumerate(sizes) for c in range(reps // chunk)]
    tasks.sort(key=lambda t: -t[0])  # largest n first, for better load balance
    with Pool(initializer=_set_population, initargs=(Z, A, Y)) as pool:
        rows = [row for chunk_rows in pool.imap_unordered(resample_chunk, tasks) for row in chunk_rows]
    return pd.DataFrame(rows, columns=["n", "seed", "rep", "method", "lo", "hi"])


def summarize(results, Z, A, Y):
    """Coverage (with Monte Carlo SE), median width and efficient width for each n and method."""
    psi = wald_ratio(Z, A, Y)
    d = results.assign(cover=(results.lo <= psi) & (psi <= results.hi),
                       width=(results.hi - results.lo).fillna(0))  # an empty interval has width 0, no coverage
    s = d.groupby(["n", "method"]).agg(reps=("cover", "size"), coverage=("cover", "mean"),
                                       median_width=("width", "median")).reset_index()
    s["mc_se"] = np.sqrt(s.coverage * (1 - s.coverage) / s.reps)
    s["eff_width"] = efficient_width(Z, A, Y, s.n.values)
    return s


# ============================================================================================================
# 4. The figure: coverage | median width | the three intervals on the full data
# ============================================================================================================

def plot(name, summary, full, Z, A, Y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyze_j1 import COLORS, draw

    loader, sizes, k = DATASETS[name]
    psi = wald_ratio(Z, A, Y)
    s = summary.assign(env=name, median_width=summary.median_width * k, eff_width=summary.eff_width * k)
    fig, (cov, wid, fd) = plt.subplots(1, 3, figsize=(11, 3.0), layout="constrained",
                                       gridspec_kw={"width_ratios": [1, 1, 0.9]})

    # left and middle: the same two panels as the simulated designs (log width for the rare outcome)
    draw(s, name, cov, wid, log_width=k > 1)
    for ax in (cov, wid):
        ax.set_xticks(sizes, [f"{n:,}" if i == len(sizes) - 1 or sizes[i + 1] / n >= 1.6 else ""  # no overlap
                              for i, n in enumerate(sizes)])
        ax.set_xlim(sizes[0] / 1.4, sizes[-1] * 1.4)
        ax.set_xlabel("N (resampled from the data)")
    per = f" per {k}" if k > 1 else ""
    cov.set_ylabel("coverage")
    cov.set_title(rf"coverage of $\Psi$ = {psi * k:.3g}{per}", fontsize=10)
    wid.set_ylabel("median width" + (f" (x {k}, log scale)" if k > 1 else ""))
    wid.set_title("median width (dashed: efficient)", fontsize=10)

    # right: one bar per method on the full data, with the Wald ratio dotted
    lo_all, hi_all = min(lo for lo, _ in full.values()) * k, max(hi for _, hi in full.values()) * k
    span = hi_all - lo_all
    for row, (method, (lo, hi)) in enumerate(full.items()):
        fd.plot([lo * k, hi * k], [row, row], color=COLORS[method], lw=3, solid_capstyle="butt")
        label = f"[{lo * k:.2f}, {hi * k:.2f}]" if k > 1 else f"[{lo:.3f}, {hi:.3f}]"
        fd.text(hi * k + 0.03 * span, row, label, va="center", fontsize=8)
    fd.axvline(psi * k, color="0.4", ls=":", lw=1)
    fd.set_yticks(range(len(full)), [{"gaffke": "Gaffke (eq. 8)", "wald": "Wald"}.get(m, m) for m in full])
    fd.set_ylim(-0.7, len(full) - 0.3)
    fd.set_xlim(lo_all - 0.2 * span, hi_all + 0.8 * span)
    fd.set_xlabel(f"effect{per}")
    fd.set_title(f"full data, N = {len(Z):,}", fontsize=10)

    handles = cov.get_legend_handles_labels()[0] + wid.get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    title = loader.__doc__.split("\n")[0].replace(":", "", 1).rstrip(".")
    fig.suptitle(f"{title}\n{s.reps.min()} resamples per N; dotted line on the right: Wald ratio of the full data",
                 fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(f"results/{name}.{ext}", dpi=150)


# ============================================================================================================
# 5. Main
# ============================================================================================================

def main(name, reps):
    loader, sizes, _ = DATASETS[name]
    Z, A, Y = loader()
    psi, e = wald_ratio(Z, A, Y), Z.mean()
    print(f"{name}: N = {len(Z):,}, e = {e:.4f}, P(Y = 1) = {Y.mean():.4f}, Psi = {psi:.6f}")

    # the whole data set, in a random order (the Gaffke pilot uses the first floor(sqrt N) rows)
    order = np.random.default_rng(0).permutation(len(Z))
    full = three_intervals(Z[order], A[order], Y[order], e)
    for method, (lo, hi) in full.items():
        print(f"  full data, {method:6s}: [{lo:.6f}, {hi:.6f}]  width {hi - lo:.6f}")

    out = f"results/{name}.csv"
    if reps is not None:  # otherwise reuse the saved resamples
        run_resamples(Z, A, Y, sizes, reps).to_csv(out, index=False)
    summary = summarize(pd.read_csv(out), Z, A, Y)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    plot(name, summary, full, Z, A, Y)


if __name__ == "__main__":
    name = sys.argv[1]
    option = sys.argv[2] if len(sys.argv) > 2 else "5000"
    main(name, None if option == "plot" else int(option))
