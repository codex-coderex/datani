import sys, time; sys.path.insert(0, "src")
from data import load_imerg
from constraints import setup, score, for_check
from ga import run, decode

years = list(range(2001, 2025))
I = load_imerg(r"data\imerg_raw\imerg_point_2001-2024.csv", years)
search, ys = I[:12], years[:12]                   # split 1: search 2001-2012
check, yc = I[12:15], years[12:15]                #          check 2013-2015
S = setup(search, ys)
Sc = for_check(check, yc, S)                      # calendar values of the check years

t = time.time()
x, (v, F) = run(search, ys, S, seed=0)
print(f"full rules:    search F={F:.3f} v={v:.3f}   ({time.time()-t:.0f} s)")
print("               check  F, v =", score(check, yc, decode(x), Sc))
print("               rules:", decode(x))

x2, (v2, F2) = run(search, ys, S, seed=0, only_shift=True)
print(f"tuned stagger: search F={F2:.3f} v={v2:.3f}")
print("               check  F, v =", score(check, yc, decode(x2), Sc))

assert (run(search, ys, S, seed=1, evals=400)[1] == run(search, ys, S, seed=1, evals=400)[1])
print("same seed, same result: ok")