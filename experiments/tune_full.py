# Full tuning sweep on split 1, run on every CPU core.
# 10 seeded runs per setting, then summarise which setting did best.

import sys; sys.path.insert(0, "src")

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import pandas as pd
from data import load_imerg
from constraints import setup
from ga import run

# Tuning on split 1 only: every setting, 10 seeded runs each.
POPS = [20, 40, 80]
PMS = [1, 2, 4]                  # mutation rate, in 27ths
ETA_MS = [5, 8, 10, 15, 20]      # mutation spread
SEEDS = range(10)
KEYS = ["pop", "pm", "eta_m"]
YEARS = list(range(2001, 2025))


def one_run(job):
    """One GA run for one setting and seed. Runs on its own core."""
    pop, pm, eta_m, seed, search = job
    ys = YEARS[:12]
    S = setup(search, ys)
    _, (v, F) = run(search, ys, S, seed, pop=pop, pm=pm/27, eta_m=eta_m)

    return dict(pop=pop, pm=pm, eta_m=eta_m, seed=seed, v=v, F=F)


def tune(search):
    """Runs every combination of settings and seeds on all cores. Returns one row per run."""
    jobs = [(pop, pm, eta_m, seed, search)
            for pop, pm, eta_m, seed in product(POPS, PMS, ETA_MS, SEEDS)]
    rows = []

    with ProcessPoolExecutor() as pool:                         # one worker per core
        for k, row in enumerate(pool.map(one_run, jobs), start=1):
            rows.append(row)

            print(f"{k}/{len(jobs)} | pop {row['pop']} | pm {row['pm']}/27 | eta_m {row['eta_m']} | "
                  f"seed {row['seed']} | F {row['F']:.3f} v {row['v']:.3f}", flush=True)

    return pd.DataFrame(rows)


def summarise(runs):
    """One row per setting: feasible runs out of 10 and their median F, best first."""
    ok = runs[runs["v"] == 0].groupby(KEYS)["F"]

    out = pd.DataFrame({"feasible": ok.size(), "median_F": ok.median()})
    out = out.reindex(runs.groupby(KEYS).size().index)          # keep settings with no feasible run
    out["feasible"] = out["feasible"].fillna(0).astype(int)

    return out.sort_values(["feasible", "median_F"], ascending=[False, True])


if __name__ == "__main__":                                      # needed on Windows for the workers
    I = load_imerg(r"data\imerg_raw\imerg_point_2001-2024.csv", YEARS)
    search = I[:12]                                             # split 1: search 2001-2012

    runs = tune(search)
    runs.to_csv(r"results\tune_full.csv", index=False)

    summary = summarise(runs)
    summary.to_csv(r"results\tune_full_summary.csv")
    print(summary.to_string())
    print("\nbest setting:", {k: int(v) for k, v in zip(KEYS, summary.index[0])})