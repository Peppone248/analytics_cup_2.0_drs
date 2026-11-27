"""Correzione per test multipli (Holm) delle analisi esplorative del 25 novembre.

Holm controlla la probabilita' di almeno un falso positivo nella famiglia (FWER) senza
ipotesi di indipendenza tra i test. Si applica famiglia per famiglia:
  F1  stagione: 4 misure di corsa x 4 esiti (DRF, DRF_opt, DRF_car, tiri concessi), Spearman, n = 13
  F2  nostre partite: 8 misure di corsa x 3 canali, coefficiente a parita' di carico,
      errori raggruppati per partita (OLS cluster), n = 40
  F3  rappresentativita': 12 misure, Spearman 20 partite vs stagione, n = 13
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATA = "/mnt/user-data/uploads/opendata/data"
league = pd.read_csv("/home/claude/run_ground/team_league_table.csv")
ph = pd.read_csv(f"{DATA}/aggregates/aus1league_physicalaggregates_20242025.csv")
pm = lambda g, c: g[c].sum() / g["minutes_full_otip"].sum()
S = ph.groupby("team_id").apply(lambda g: pd.Series({
    "m_min": pm(g, "total_distance_full_otip"), "alta_int_m_min": pm(g, "hsr_distance_full_otip"),
    "sprint_m_min": pm(g, "sprint_distance_full_otip"),
    "accel_decel_min": (g.highaccel_count_full_otip.sum() + g.highdecel_count_full_otip.sum()) / g.minutes_full_otip.sum()}),
    include_groups=False)
L = league.set_index("def_team").join(S, how="inner")


def holm(df, name):
    df = df.copy()
    df["p_holm"] = multipletests(df.p, method="holm")[1]
    df["regge"] = np.where(df.p_holm < 0.05, "si'", "no")
    print(f"\n{name}: {len(df)} test, reggono dopo Holm: {int((df.p_holm < 0.05).sum())}")
    print(df.round(4).to_string(index=False))
    return df


rows = []
for m in S.columns:
    for d in ["DRF", "DRF_opt", "DRF_car", "shots_conceded"]:
        r, p = stats.spearmanr(L[m], L[d]); rows.append(dict(corsa=m, esito=d, rho=r, p=p))
f1 = holm(pd.DataFrame(rows), "F1 stagione (13 squadre)")

R = pd.read_csv("/home/claude/seasonal/running_team_match.csv")
cols = ["m_min", "alta_int_m_min", "sprint_m_min", "alta_int_verso_palla", "alta_int_verso_porta", "alta_int_altro",
        "quota_alta_int_verso_palla", "quota_alta_int_verso_porta"]
z = lambda s: (s - s.mean()) / s.std()
Rz = R.copy()
for c in cols + ["DRF", "DRF_opt", "DRF_car", "danger_z_mean"]:
    Rz[c] = z(R[c])
rows = []
for c in cols:
    for d in ["DRF", "DRF_opt", "DRF_car"]:
        m = smf.ols(f"{d} ~ {c} + danger_z_mean", Rz).fit(cov_type="cluster", cov_kwds={"groups": Rz.match_id})
        rows.append(dict(corsa=c, esito=d, beta=m.params[c], p=m.pvalues[c]))
f2 = holm(pd.DataFrame(rows), "F2 nostre partite (40 squadre-partita, a parita' di carico)")

rep = pd.read_csv("/home/claude/seasonal/representativeness.csv", index_col=0)
ms = [c[:-3] for c in rep.columns if c.endswith("_20")]
rows = [dict(misura=m, rho=stats.spearmanr(rep[m + "_20"], rep[m + "_stagione"])[0],
             p=stats.spearmanr(rep[m + "_20"], rep[m + "_stagione"])[1]) for m in ms]
f3 = holm(pd.DataFrame(rows), "F3 rappresentativita' (13 squadre)")
pd.concat([f1.assign(famiglia="F1"), f2.assign(famiglia="F2"), f3.assign(famiglia="F3")]).to_csv(
    "/home/claude/seasonal/multiple_testing.csv", index=False)
