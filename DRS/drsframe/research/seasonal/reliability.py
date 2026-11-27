"""Quale correlazione 20 partite / stagione ci si dovrebbe aspettare se il campione fosse rappresentativo?

Media di squadra sulle sue n_i partite = valore vero + rumore di partita (varianza s2_w / n_i).
Attendibilita' della media: rel_i = s2_b / (s2_b + s2_w / n_i), con
  s2_b = varianza tra squadre del valore stagionale (stima del valore vero),
  s2_w = varianza entro squadra tra partite (squadre con >= 2 partite nel campione, varianza pooled).
Correlazione attesa con il valore vero ~ media di sqrt(rel_i). Misure di quota: ogni partita pesa
per il numero di corse (o passaggi), quindi s2_w e' calcolata su quote di partita.
"""
import numpy as np, pandas as pd
exec(open("representativeness.py").read().split("# --- 20 partite")[0])   # S, names, SUB
import glob
rows = []
for f in sorted(glob.glob(f"{DATA}/matches/*/*_dynamic_events.csv")):
    e = pd.read_csv(f, low_memory=False); mid = int(f.split("/")[-2])
    for t, g in e.groupby("team_id"):
        r = g[g.event_type == "off_ball_run"]; p = g[(g.event_type == "player_possession") & (g.end_type == "pass")]
        row = dict(match_id=mid, team_id=t)
        for s in SUB: row[f"quota_{s}"] = (r.event_subtype == s).mean()
        row["pass_riusciti"] = (p.pass_outcome == "successful").mean(); row["quota_lunghi"] = (p.pass_range == "long").mean()
        rows.append(row)
M = pd.DataFrame(rows); n = M.groupby("team_id").size()
out = []
for m in [c for c in M.columns if c not in ("match_id", "team_id")]:
    multi = M[M.team_id.map(n) >= 2]
    s2w = multi.groupby("team_id")[m].var(ddof=1).mean()
    s2b = S[m].var(ddof=1)
    rel = s2b / (s2b + s2w / n)
    out.append(dict(misura=m, var_tra_squadre=s2b, var_tra_partite=s2w, rapporto=s2w / s2b,
                    attendibilita_media=rel.mean(), corr_attesa=np.sqrt(rel).mean()))
d = pd.DataFrame(out)
obs = pd.read_csv("representativeness.csv", index_col=0)
from scipy import stats
d["corr_osservata"] = [stats.spearmanr(obs[f"{m}_20"], obs[f"{m}_stagione"])[0] for m in d.misura]
pd.set_option("display.width", 200)
print(d.round(3).to_string(index=False))
