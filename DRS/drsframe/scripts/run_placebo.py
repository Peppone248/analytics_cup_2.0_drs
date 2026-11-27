"""Placebo: difensori di `shift` secondi prima. Uso: python scripts/run_placebo.py DATA CACHE OUT [shift ...]"""
import pickle, sys
from pathlib import Path
import pandas as pd
from drsframe.placebo import run_placebo

data, cache, out = sys.argv[1:4]
shifts = [float(s) for s in sys.argv[4:]] or [90.0]
res = pickle.load(open(Path(cache) / "result.pkl", "rb"))
R, C = [], []
for s in shifts:
    p = run_placebo(data, cache, res.value_surface, res.cfg, shift_s=s)
    R.append(p["response"]); C.append(p["channels"])
real_r = res.validation["response"].assign(shift_s=0.0)
real_c = res.validation["channels"].assign(shift_s=0.0)
Path(out).mkdir(parents=True, exist_ok=True)
pd.concat([real_r] + R).to_csv(Path(out) / "placebo_response.csv", index=False)
pd.concat([real_c] + C).to_csv(Path(out) / "placebo_channels.csv", index=False)
pd.set_option("display.width", 220)
print(pd.concat([real_r] + R).round(4).to_string())
print(pd.concat([real_c] + C).round(4).to_string())
