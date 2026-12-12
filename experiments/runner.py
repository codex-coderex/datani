# Main experiment, run on every CPU core.
# 4 splits x 50 seeds x {full rules, tuned stagger}, then each check year scored separately.

import sys; sys.path.insert(0, "src")

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import pandas as pd
from data import load_imerg, load_merra
from harvest import evaluate, mar15, plant_day
from constraints import setup, for_check, score, CALENDAR
from ga import run, decode

# Set DATASET to "imerg" or "merra" (MERRA-2). Use the same setting in stats.py.
DATASET = "merra"
RAIN_SOURCES = {
    "imerg": (load_imerg, r"data\imerg_raw\imerg_point_2001-2024.csv"),
    "merra": (load_merra, r"data\merra_raw"),
}
YEARS = list(range(2001, 2025))
CHECK_YEARS = [(2013, 2015), (2016, 2018), (2019, 2021), (2022, 2024)]   # search = every year before
METHODS = ["full", "shift"]                     # full rules, tuned stagger (shift only)
SEEDS = range(50)
STAGGER = [(min(3*g, 23), 0, 0) for g in range(9)]   # fixed stagger: March 15 to April 7, no trigger
GENES = [f"x{k}" for k in range(27)]            # column names for the 27 numbers


def split_data(I, split):
    """Search and check rain and years for one split (1 to 4)."""
    first, last = CHECK_YEARS[split - 1]
    a, b = YEARS.index(first), YEARS.index(last) + 1

    return I[:a], YEARS[:a], I[a:b], YEARS[a:b]


def trigger_share(table, years, rules):
    """Share of plantings where the rain trigger, not the wait limit, set the day."""
    hits = []
    for i, y in enumerate(years):
        for s, r, w in rules:
            p = plant_day(table[i], mar15(y), s, r, w)
            hits.append(table[i, p - 14:p].sum() >= r)

    return np.mean(hits)


def one_run(job):
    """One GA run: search on the search years, then score on the check years."""
    split, method, seed, I = job
    search, ys, check, yc = split_data(I, split)
    S = setup(search, ys)

    x, (v, F) = run(search, ys, S, seed, only_shift=(method == "shift"))
    rules = decode(x)
    Fc, vc = score(check, yc, rules, for_check(check, yc, S))

    row = dict(split=split, method=method, seed=seed, search_F=F, search_v=v,
               check_F=Fc, check_v=vc, trigger=trigger_share(check, yc, rules))
    row.update(zip(GENES, x))                   # keep the 27 numbers too

    return row


def best_rules(runs, split, method):
    """Best of the 50 runs, chosen on the search years only (Deb's rules: lowest v, then lowest F)."""
    r = runs[(runs["split"] == split) & (runs["method"] == method)]
    best = r.sort_values(["search_v", "search_F"]).iloc[0]

    return decode(best[GENES].to_numpy(float))


def score_check_years(I, runs):
    """F in each check year, one year at a time, for the 4 methods. Gives 12 paired years."""
    rows = []
    
    for split in range(1, 5):
        search, ys, check, yc = split_data(I, split)
        cuts = setup(search, ys)["cuts"]
        methods = {"calendar": CALENDAR,
                   "stagger": STAGGER,
                   "full": best_rules(runs, split, "full"),
                   "shift": best_rules(runs, split, "shift")}

        for i, year in enumerate(yc):
            for name, rules in methods.items():
                F, _, _, _ = evaluate(check[i:i+1], [year], rules, cuts)
                rows.append(dict(split=split, year=year, method=name, F=F))

    return pd.DataFrame(rows)


if __name__ == "__main__":                      # needed on Windows for the workers
    load_rain, rain_path = RAIN_SOURCES[DATASET]
    I = load_rain(rain_path, YEARS)
    jobs = [(split, method, seed, I)
            for split, method, seed in product(range(1, 5), METHODS, SEEDS)]

    rows = []
    with ProcessPoolExecutor() as pool:         # one worker per core
        for k, row in enumerate(pool.map(one_run, jobs), start=1):
            rows.append(row)

            print(f"{k}/{len(jobs)} | split {row['split']} | {row['method']:5s} | seed {row['seed']:2d} | "
                  f"check F {row['check_F']:.3f} v {row['check_v']:.3f}", flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(rf"results\{DATASET}_runs.csv", index=False)

    years = score_check_years(I, runs)
    years.to_csv(rf"results\{DATASET}_check_years.csv", index=False)
    print(years.pivot_table(index=["split", "year"], columns="method", values="F").round(3).to_string())
