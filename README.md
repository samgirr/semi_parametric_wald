# Semiparametric Wald ratio

Finite-sample valid, asymptotically efficient confidence intervals for the (expected conditional) Wald ratio with a binary instrument of known propensity, built from Gaffke's method. This repository holds the J = 1 experiments: the interval of eq. (8) against the plug-in Wald interval and Anderson-Rubin (AR).

| File | What it does |
|---|---|
| `j1.py` | The Gaffke interval of eq. (8): pilot, score, bounds, test inversion. |
| `baselines.py` | Plug-in Wald interval and Anderson-Rubin set. |
| `gaffke_bounded.py` | Thin wrapper over the PyPI package `gaffke`. |
| `environments.py` | Simulated designs E1-E15 (principal strata: compliers, always- and never-takers). |
| `simulate_j1.py`, `analyze_j1.py` | Coverage and width of the three intervals on E3-E15, N = 250 to 5000. |
| `simulate_pilot.py` | Effect of the pilot size m = floor(N^kappa). |
| `real_data_experiment.py` | The three intervals on real data (vitamin A trial, Card 1995, Angrist and Evans 1998), with coverage from resampling. |
| `environments.tex` / `.pdf` | Description of every design, its purpose, and all results. |
| `pilot.py`, `envelope.py` | J > 1 code (paused). |

```
pip install -r requirements.txt
pytest                                   # tests
python simulate_j1.py 10000 && python analyze_j1.py
python real_data_experiment.py vitamin_a # or card, angrist_evans
```
