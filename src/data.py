import numpy as np, pandas as pd
from pathlib import Path

def load_imerg(path, years):
    lines = Path(path).read_text().splitlines()

    k = next(i for i, l in enumerate(lines) if l.startswith("time,"))
    s = pd.read_csv(path, skiprows=k, skipinitialspace=True,
                    index_col=0, parse_dates=True).iloc[:, 0]
    out = np.zeros((len(years), 366))

    for i, y in enumerate(years):
        v = s.loc[str(y)].to_numpy()
        out[i, :len(v)] = v

    return out


def load_merra(folder, years):
    out = np.zeros((len(years), 366))

    for i, y in enumerate(years):
        path = Path(folder) / f"power_{y}.csv"
        k = path.read_text().splitlines().index("-END HEADER-") + 1
        s = pd.read_csv(path, skiprows=k)["PRECTOTCORR"]

        out[i, :len(s)] = s.to_numpy()

    return out