# Tests on the 12 paired check years: do the full rules beat each baseline? (lower F is better)

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

# Set DATASET to "imerg" or "merra" (MERRA-2), matching the runner.py results.
DATASET = "merra"
CHECK_YEARS_FILE = rf"results\{DATASET}_check_years.csv"
STATS_FILE = rf"results\{DATASET}_stats.csv"
BASELINES = ["calendar", "stagger", "shift"]
ALPHA = 0.05


def holm(p, alpha=ALPHA):
    """Holm step-down: sort p, multiply by (m - rank), keep the running maximum."""
    m, top = len(p), 0.0
    adj = [0.0] * m

    for rank, i in enumerate(np.argsort(p)):
        top = max(top, (m - rank) * p[i])
        adj[i] = min(1.0, top)

    return adj, [a <= alpha for a in adj]


F = pd.read_csv(CHECK_YEARS_FILE).pivot_table(
    index=["split", "year"], columns="method", values="F"
)
if len(F) != 12:
    raise ValueError(f"expected 12 check years, got {len(F)}")
full = F["full"].to_numpy()
full_median = np.median(full)

rows = []

for baseline in BASELINES:
    differences = full - F[baseline].to_numpy()
    wins = int((differences < 0).sum())  # Lower F is better.
    losses = int((differences > 0).sum())
    ties = int((differences == 0).sum())

    wilcoxon_p = wilcoxon(
        differences, zero_method="pratt", alternative="less"
    ).pvalue
    # The sign test only uses years with a winner.
    sign_p = 1.0
    if wins + losses:
        sign_p = binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue

    rows.append(dict(
        baseline=baseline, check_years=len(full), full_median_F=full_median,
        baseline_median_F=F[baseline].median(), full_wins=wins,
        full_losses=losses, ties=ties, wilcoxon_p=wilcoxon_p, sign_p=sign_p,
        alpha=ALPHA,
    ))

summary = pd.DataFrame(rows)
summary["holm_p"], summary["reject"] = holm(summary["wilcoxon_p"].to_numpy())
summary.to_csv(STATS_FILE, index=False)

print(f"full rules: median F = {full_median:.4f}  (n = {len(full)} check years)\n")
for row in summary.itertuples(index=False):
    print(
        f"vs {row.baseline:8s} median F = {row.baseline_median_F:.4f} | "
        f"full better/worse/tied = {row.full_wins}/{row.full_losses}/{row.ties} | "
        f"Wilcoxon p = {row.wilcoxon_p:.4f} | sign p = {row.sign_p:.4f} | "
        f"Holm p = {row.holm_p:.4f} | reject at {row.alpha}: {row.reject}"
    )
print(f"\nSaved statistics to {STATS_FILE}")
