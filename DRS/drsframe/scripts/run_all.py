"""Pipeline completa sui match dell'opendata e stampa della validazione.

    python scripts/run_all.py <opendata/data/matches> <cache_dir> <out_dir>
"""
import pickle
import sys
from pathlib import Path

import pandas as pd

from drsframe import Config, run_pipeline

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
data, cache, out = sys.argv[1:4]
res = run_pipeline(data, cache, Config())
res.save(out)
pickle.dump(res, open(Path(cache) / "result.pkl", "wb"))
v = res.validation
print(v["shot"]["table"])
print({k: v["shot"][k] for k in ["delta_auroc", "delta_auroc_ci", "delta_logloss", "delta_logloss_ci"]})
for k in ("runs_open", "response", "channels", "lomo", "analogs", "analog_support", "split_half", "split_half_defenders"):
    print(v[k].round(3))
print(res.expected_report.round(3))
print(res.league.round(5))
