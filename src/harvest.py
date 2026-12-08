import numpy as np

YIELD = [15000, 20000, 30000, 25000, 15000]      # kg/ha for rain states 1 to 5 (PIDS DP 2020-12)
AREA = [2, 3, 1.5, 4, 2.5, 3.5, 1, 2, 3]         # PLACEHOLDER: made-up hectares per group
COST = 1546                                      # peso per ha per day of delay:
                                                 # P92,760/ha over 60 days (PIDS DP 2020-12)


def mar15(year):                                  # usual planting date; 'March' (PIDS DP 2020-09), the 15th is our choice
    return 74 if year % 4 == 0 else 73


def jul1(year):                                   # start of typhoon season, July to October peak (PAGASA, Tropical cyclone information)
    return 182 if year % 4 == 0 else 181


def plant_day(rain, m15, s, r, w):
    start = m15 + s
    
    for day in range(start, start + w + 1):
        if rain[day - 14:day].sum() >= r:         # rain of the last 14 days is enough
            return day
        
    return start + w                              # waited the maximum


def get_cuts(table, years):
    """Rain amounts that split the 5 states, using search years only."""
    W = [table[i, mar15(y) + j : mar15(y) + j + 84].sum()
         for i, y in enumerate(years) for j in range(61)]
    
    return np.percentile(W, [20, 40, 60, 80])


def one_year(rain, year, rules, cuts):
    """Harvest model for one year. rules = 9 tuples (s, r, w)."""
    m15 = mar15(year)
    weeks = np.zeros(30)

    harvest = np.zeros(len(AREA))                 # kg per group
    late = 0.0                                    # kg harvested on or after July 1
    cost = 0.0                                    # peso of delay, all groups

    for g, ((s, r, w), area) in enumerate(zip(rules, AREA)):
        p = plant_day(rain, m15, s, r, w)         # planting day
        h = p + 84                                # harvest day
        state = (rain[p:h].sum() > cuts).sum()    # 0 to 4
        harvest[g] = area * YIELD[state]
        weeks[(h - m15) // 7] += harvest[g]

        if h >= jul1(year):
            late += harvest[g]
        cost += area * COST * (p - m15)

    F = weeks.max() / weeks.sum()                 # share of the busiest week
    T = late / weeks.sum()                        # share in typhoon season

    return F, harvest, T, cost

def evaluate(table, years, rules, cuts):
    """Averages over the given years: F, harvest per group, T, delay cost."""
    out = [one_year(table[i], y, rules, cuts) for i, y in enumerate(years)]

    F, harvest, T, cost = zip(*out)

    return np.mean(F), np.mean(harvest, axis=0), np.mean(T), np.mean(cost)