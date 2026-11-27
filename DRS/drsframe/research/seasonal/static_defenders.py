"""La direzione della corsa predice la copertura anche quando la copertura NON usa le velocita'?

Run della pipeline con cfg.defender_velocity = False: i tempi di arrivo dei difensori si calcolano
dalle sole posizioni (difensori fermi), quindi le velocita' non entrano piu' nella copertura.
La corsa (quota di alta intensita' verso la palla / verso la porta) resta misurata con le
velocita' vere. Se il legame regge, passa dalle posizioni che quella corsa produce
(rientrare porta il difensore dove copre), non dal calcolo dei tempi di intercetto.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

R = pd.read_csv("/home/claude/seasonal/running_team_match.csv")          # corsa con velocita' vere
st = pd.read_csv("/home/claude/run_static/team_match_scores.csv")[["match_id", "def_team", "DRF", "DRF_opt", "DRF_car", "danger_z_mean"]]
st = st.rename(columns={c: c + "_fermi" for c in ["DRF", "DRF_opt", "DRF_car", "danger_z_mean"]})
H = R.merge(st, on=["match_id", "def_team"])
print(f"squadre-partita: {len(H)}")
print("DRF_opt con e senza velocita' (Spearman):", round(stats.spearmanr(H.DRF_opt, H.DRF_opt_fermi)[0], 2),
      "| DRF_car:", round(stats.spearmanr(H.DRF_car, H.DRF_car_fermi)[0], 2))
sh = pd.read_csv("/home/claude/run_static/validation_split_half.csv").set_index("metric")["median"]
print("split-half con difensori fermi:", sh.round(2).to_dict())

z = lambda s: (s - s.mean()) / s.std()
for c in H.columns:
    if c not in ("match_id", "def_team"):
        H[c] = z(H[c])
rows = []
for x in ["quota_alta_int_verso_palla", "quota_alta_int_verso_porta", "alta_int_m_min", "m_min"]:
    for y in ["DRF_opt", "DRF_opt_fermi", "DRF_car", "DRF_car_fermi"]:
        load = "danger_z_mean_fermi" if y.endswith("fermi") else "danger_z_mean"
        m = smf.ols(f"{y} ~ {x} + {load}", H).fit(cov_type="cluster", cov_kwds={"groups": H.match_id})
        lo, hi = m.conf_int().loc[x]
        rows.append(dict(corsa=x, esito=y, beta=m.params[x], IC=f"[{lo:+.2f}, {hi:+.2f}]", p=m.pvalues[x]))
d = pd.DataFrame(rows)
d["p_holm"] = multipletests(d.p, method="holm")[1]
pd.set_option("display.width", 200)
print(d.round(4).to_string(index=False))
