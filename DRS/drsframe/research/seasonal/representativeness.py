"""Le 20 partite rappresentano la stagione? Confronto con gli aggregati SkillCorner 24/25.

Per ogni squadra la stessa misura e' calcolata due volte:
  - nelle 20 partite, dagli eventi dinamici;
  - sulla stagione, dagli aggregati per giocatore (somma pesata sui minuti in possesso).
Misure scelte perche' non richiedono i minuti in possesso (quote, percentuali):
  quota di ciascun tipo di corsa senza palla sul totale, percentuale di passaggi riusciti,
  quota di passaggi lunghi.
Statistiche: Spearman tra squadre (13); per squadra, intervallo bootstrap sulle sue partite
del campione e se il valore stagionale ci cade dentro.
Nota: la stagione contiene anche le 20 partite, quindi i due valori non sono indipendenti;
la sovrapposizione e' piccola (il campione ha 3 partite per squadra in mediana su ~26).
"""
import glob
import numpy as np
import pandas as pd
from scipy import stats

DATA = "/mnt/user-data/uploads/opendata/data"
SUB = {"behind": "behindrun", "coming_short": "comingshortrun", "cross_receiver": "crossreceiverrun",
       "dropping_off": "droppingoffrun", "overlap": "overlaprun", "pulling_half_space": "pullinghalfspacerun",
       "pulling_wide": "pullingwiderun", "run_ahead_of_the_ball": "aheadoftheballrun",
       "support": "supportrun", "underlap": "underlaprun"}

# --- stagione -------------------------------------------------------------------
obr = pd.read_csv(f"{DATA}/aggregates/aus1league_obraggregates_20242025.csv")
pas = pd.read_csv(f"{DATA}/aggregates/aus1league_passingaggregates_20242025.csv")
season = {}
for t, g in obr.groupby("team_id"):
    w = g.minutes_tip / 30.0                       # p30tip -> conteggi totali
    counts = {s: float((g[f"{c}_count_p30tip"] * w).sum()) for s, c in SUB.items()}
    tot = sum(counts.values())
    season[t] = {f"quota_{s}": v / tot for s, v in counts.items()}
for t, g in pas.groupby("team_id"):
    w = g.minutes_tip / 30.0
    att = float((g.pass_count_attempted_p30tip * w).sum())
    season[t]["pass_riusciti"] = float((g.pass_count_completed_p30tip * w).sum()) / att
    season[t]["quota_lunghi"] = float((g.pass_count_longrange_attempted_p30tip * w).sum()) / att
S = pd.DataFrame(season).T
names = obr.drop_duplicates("team_id").set_index("team_id").team_name

# --- 20 partite, per squadra e per partita ---------------------------------------
rows = []
for f in sorted(glob.glob(f"{DATA}/matches/*/*_dynamic_events.csv")):
    e = pd.read_csv(f, low_memory=False)
    mid = int(f.split("/")[-2])
    for t, g in e.groupby("team_id"):
        r = g[g.event_type == "off_ball_run"]
        p = g[(g.event_type == "player_possession") & (g.end_type == "pass")]
        row = dict(match_id=mid, team_id=t, n_runs=len(r), n_pass=len(p))
        for s in SUB:
            row[f"n_{s}"] = int((r.event_subtype == s).sum())
        row["n_riusciti"] = int((p.pass_outcome == "successful").sum())
        row["n_lunghi"] = int((p.pass_range == "long").sum())
        rows.append(row)
M = pd.DataFrame(rows)


def team_values(g):
    out = {f"quota_{s}": g[f"n_{s}"].sum() / g.n_runs.sum() for s in SUB}
    out["pass_riusciti"] = g.n_riusciti.sum() / g.n_pass.sum()
    out["quota_lunghi"] = g.n_lunghi.sum() / g.n_pass.sum()
    return pd.Series(out)


T = M.groupby("team_id").apply(team_values)
nm = M.groupby("team_id").match_id.nunique()
metrics = list(T.columns)

print("Accordo tra le 20 partite e la stagione (13 squadre)\n")
res = []
rng = np.random.default_rng(0)
inside = {m: [] for m in metrics}
for m in metrics:
    rho, p = stats.spearmanr(T[m], S.loc[T.index, m])
    mad = float(np.median(np.abs(T[m] - S.loc[T.index, m])))
    res.append(dict(misura=m, spearman=round(rho, 2), p=round(p, 4), media_20=round(T[m].mean(), 3),
                    media_stagione=round(S[m].mean(), 3), scarto_mediano=round(mad, 3)))
print(pd.DataFrame(res).to_string(index=False))

# per squadra: il valore stagionale cade nell'intervallo bootstrap delle sue partite?
print("\nPer squadra: quante misure stagionali cadono nell'intervallo bootstrap 95% delle sue partite")
rows = []
for t, g in M.groupby("team_id"):
    bs = []
    for _ in range(2000):
        bs.append(team_values(g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))))
    bs = pd.DataFrame(bs)
    lo, hi = bs.quantile(0.025), bs.quantile(0.975)
    ok = [(lo[m] - 1e-9 <= S.loc[t, m] <= hi[m] + 1e-9) for m in metrics]
    rows.append(dict(squadra=names.get(t, t), partite=int(nm[t]), dentro=f"{sum(ok)}/{len(ok)}",
                     fuori=", ".join(m.replace("quota_", "") for m, o in zip(metrics, ok) if not o)))
print(pd.DataFrame(rows).sort_values("partite", ascending=False).to_string(index=False))
T.join(S, lsuffix="_20", rsuffix="_stagione").to_csv("/home/claude/seasonal/representativeness.csv")
