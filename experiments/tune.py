# 10 seeded runs each, then summarise which setting did best.

import sys; sys.path.insert(0, "src")

from itertools import product
import pandas as pd
from data import load_imerg
from constraints import setup
from ga import run

# Tuning on split 1 only: every setting, 10 seeded runs each.
POPS = [20, 40, 80]
PMS = [1, 2, 4]          # mutation rate, in 27ths
ETA_MS = [5, 20]         # mutation spread
SEEDS = range(10)
KEYS = ["pop", "pm", "eta_m"]


def tune(table, years, S):
    """Runs every combination of settings and seeds. Returns one row per run."""
    rows = []
    for pop, pm, eta_m, seed in product(POPS, PMS, ETA_MS, SEEDS):
        _, (v, F) = run(table, years, S, seed, pop=pop, pm=pm/27, eta_m=eta_m)
        rows.append(dict(pop=pop, pm=pm, eta_m=eta_m, seed=seed, v=v, F=F))

        print(f"pop {pop} | pm {pm}/27 | eta_m {eta_m} | seed {seed} | "
              f"F {F:.3f} v {v:.3f}", flush=True)

    return pd.DataFrame(rows)


def summarise(runs):
    """One row per setting: feasible runs out of 10 and their median F, best first."""
    ok = runs[runs["v"] == 0].groupby(KEYS)["F"]

    out = pd.DataFrame({"feasible": ok.size(), "median_F": ok.median()})
    out = out.reindex(runs.groupby(KEYS).size().index)          # keep settings with no feasible run
    out["feasible"] = out["feasible"].fillna(0).astype(int)

    return out.sort_values(["feasible", "median_F"], ascending=[False, True])


years = list(range(2001, 2025))
I = load_imerg(r"data\imerg_raw\imerg_point_2001-2024.csv", years)
search, ys = I[:12], years[:12]                   # split 1: search 2001-2012
S = setup(search, ys)

runs = tune(search, ys, S)
runs.to_csv(r"results\tune_full.csv", index=False)

summary = summarise(runs)
summary.to_csv(r"results\tune_full_summary.csv")
print(summary.to_string())
print("\nbest setting:", {k: int(v) for k, v in zip(KEYS, summary.index[0])})