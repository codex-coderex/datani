import time
import urllib.parse
import urllib.request
from pathlib import Path

LAT, LON = 16.59, 120.71
# Parameter codes, comma-separated. PRECTOTCORR is the MERRA-2 corrected
# precipitation. Add the IMERG code exactly as the viewer shows it.
PARAMS = "PRECTOTCORR"

OUT = Path(r"D:\datani\data\merra_raw")
OUT.mkdir(parents=True, exist_ok=True)

for year in range(2001, 2025):
    dest = OUT / f"power_{year}.csv"
    if dest.exists():
        continue
    query = urllib.parse.urlencode({
        "parameters": PARAMS,
        "community": "AG",
        "longitude": LON,
        "latitude": LAT,
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "CSV",
    })
    url = "https://power.larc.nasa.gov/api/temporal/daily/point?" + query
    with urllib.request.urlopen(url, timeout=120) as resp:
        dest.write_bytes(resp.read())
    print(year, "saved")
    time.sleep(1)