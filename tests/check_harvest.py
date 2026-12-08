import sys; sys.path.insert(0, "src")
from data import load_imerg
from constraints import *

years = list(range(2001, 2025))
I = load_imerg(r"data\imerg_raw\imerg_point_2001-2024.csv", years)
table, ys = I[:12], years[:12]                    # search years 2001 to 2012
S = setup(table, ys)

print("calendar:      ", score(table, ys, CALENDAR, S))                         # F = 1, v = 0
print("stagger Apr 8: ", score(table, ys, [(3*g, 0, 0) for g in range(9)], S))  # last group lands on July 1
print("stagger Apr 7: ", score(table, ys, [(min(3*g, 23), 0, 0) for g in range(9)], S))