import numpy as np
from harvest import mar15
from constraints import score

# Real-coded GA (Deb and Agrawal 1995; Katoch et al. 2021)
# SBX (Deb and Agrawal 1995; Deb and Beyer 2001)
# Ready-made equations in Aladdin and Rashid 2023
# Polynomial mutation (Deb and Goyal 1996; Blank and Deb 2020)
# Equations as in Chen et al. 2023.
# Deb's feasibility rules (Deb 2000; Rahimi et al. 2023)

ETA_C = 15                # SBX spread: our choice, fixed
# Mutation spread eta_m is chosen by tuning on split 1 (experiments/tune.py tries 5 and 20).

# Defaults pop=20, pm=4/27, eta_m=5 were chosen by tuning on split 1 (experiments/tune.py).

def r_max(table, years):
    """95th percentile of 14-day rain totals, March to May, search years."""
    tot = [table[i, t - 14:t].sum() for i, y in enumerate(years)
           for t in range(mar15(y) - 14, mar15(y) + 78)]
    return np.percentile(tot, 95)


def decode(x):
    """27 numbers -> 9 rules (s, r, w), with whole days for s and w."""
    return [(int(round(x[3*g])), x[3*g + 1], int(round(x[3*g + 2]))) for g in range(9)]


def sbx(a, b, rng):
    # children near the parents, spread by beta
    u = rng.random(len(a))
    beta = np.where(u <= 0.5, (2*u) ** (1/(ETA_C+1)), (1/(2*(1-u))) ** (1/(ETA_C+1)))
    c1 = 0.5 * ((1 + beta) * a + (1 - beta) * b)
    c2 = 0.5 * ((1 - beta) * a + (1 + beta) * b)

    return c1, c2


def mutate(x, lo, hi, pm, eta_m, rng):
    # nudge each number with probability pm
    u = rng.random(len(x))
    d = np.where(u < 0.5, (2*u) ** (1/(eta_m+1)) - 1, 1 - (2*(1-u)) ** (1/(eta_m+1)))
    hit = rng.random(len(x)) < pm

    return x + hit * d * (hi - lo)


def run(table, years, S, seed, pop=20, evals=4000, pm=4/27, pc=0.9, only_shift=False, eta_m=5):
    """One GA run. Returns the best 27 numbers and their (v, F)."""
    rng = np.random.default_rng(seed)
    lo = np.zeros(27)
    hi = np.tile([45.0, r_max(table, years), 15.0], 9)
    if only_shift:                                # tuned stagger: no rain trigger, no wait
        hi[1::3] = 0; hi[2::3] = 0

    def key(x):     # Deb's feasibility rules (Deb 2000; Rahimi et al. 2023): feasible beats infeasible, then lower F or lower v
        F, v = score(table, years, decode(x), S)
        return (v, F)

    P = lo + rng.random((pop, 27)) * (hi - lo)
    K = [key(x) for x in P]
    n = pop

    while n < evals:
        best = sorted(range(len(P)), key=lambda i: K[i])
        newP, newK = [P[best[0]], P[best[1]]], [K[best[0]], K[best[1]]]   # elitism: keep the best 2

        while len(newP) < pop and n < evals:
            i, j = rng.integers(len(P), size=2); a = P[i] if K[i] < K[j] else P[j]   # tournament of 2
            i, j = rng.integers(len(P), size=2); b = P[i] if K[i] < K[j] else P[j]
            kids = sbx(a, b, rng) if rng.random() < pc else (a.copy(), b.copy())

            for c in kids:
                c = np.clip(mutate(c, lo, hi, pm, eta_m, rng), lo, hi)
                newP.append(c); newK.append(key(c)); n += 1

        P, K = np.array(newP[:pop]), newK[:pop]

    b = min(range(len(P)), key=lambda i: K[i])

    return P[b], K[b]