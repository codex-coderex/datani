import numpy as np
from harvest import evaluate, get_cuts, AREA

K = 0.97            # each group keeps at least 97% of its calendar yield (our choice)
TYPHOON = 0.02      # typhoon-season share may rise by at most 2 points (our choice)
BUDGET = 0.25       # PLACEHOLDER: budget = 25% of the 60-day delay cost of P92,760/ha - PIDS DP 2020-12

CALENDAR = [(0, 0, 0)] * 9                        # everyone plants March 15

def setup(table, years):
    """Everything fixed from the search years: state cuts and the calendar's values."""
    cuts = get_cuts(table, years)
    _, Ycal, Tcal, _ = evaluate(table, years, CALENDAR, cuts)
    B = BUDGET * 92760 * sum(AREA)

    return dict(cuts=cuts, Ycal=Ycal, Tcal=Tcal, B=B)


def score(table, years, rules, S):
    """Returns (F, v). v = 0 means every limit is met."""
    F, Y, T, C = evaluate(table, years, rules, S['cuts'])

    g1 = (K * S['Ycal'] - Y) / S['Ycal']          # one value per group
    g2 = T - (S['Tcal'] + TYPHOON)
    g3 = (C - S['B']) / S['B']
    v = np.maximum(g1, 0).sum() + max(g2, 0) + max(g3, 0)

    return F, v


def for_check(table, years, S):
    """Limits for check years: same cuts and budget, calendar values from those years."""
    _, Ycal, Tcal, _ = evaluate(table, years, CALENDAR, S['cuts'])
    return dict(S, Ycal=Ycal, Tcal=Tcal)