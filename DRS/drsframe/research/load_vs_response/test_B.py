"""Test B: il carico e' esogeno?
B1: il pericolo di un attacco dipende dalla risposta nei 2 s prima (a parita' di X̂_pre)?
B2: correlazione del DRF con la forza d'attacco dell'avversario misurata nelle ALTRE partite.
A2: calibrazione di X̂ a livello squadra-partita. Esito 24/11/2026: si', il carico vede la difesa."""
from pathlib import Path
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--run", default=str(Path(__file__).resolve().parents[4] / "out" / "run"),
                 help="cartella con frames.parquet, attacks_ranked.csv, team_match_scores.csv")
D = str(Path(_ap.parse_args().run)) + "/"
import pandas as pd, numpy as np, statsmodels.formula.api as smf
from scipy import stats
t=pd.read_csv(D+'team_match_scores.csv'); a=pd.read_csv(D+'attacks_ranked.csv',low_memory=False)
print('== A2: calibrazione per squadra-partita  X_mean ~ Xhat_mean')
m=smf.ols('X_mean ~ Xhat_mean',t).fit(); print('pendenza',round(m.params.Xhat_mean,2),'CI',m.conf_int().loc['Xhat_mean'].round(2).tolist(),'(1 = calibrato)')
print('R_frame_mean vs Xhat_mean rho', [round(x,3) for x in stats.spearmanr(t.R_frame_mean,t.Xhat_mean)])
print('\n== B1: il pericolo di un attacco dipende da come difendevi PRIMA?')
e=a.dropna(subset=['R_pre','Xhat_pre','danger_log']).copy()
for c in ['R_pre','Xhat_pre']: e[c+'_s']=(e[c]-e[c].mean())/e[c].std()
for et in ['off_ball_run','player_possession']:
  s=e[e.event_type==et]
  r=smf.ols('danger_log ~ Xhat_pre_s + R_pre_s + C(match_id)',s).fit(cov_type='cluster',cov_kwds={'groups':s.match_id})
  print(f'{et:18s} n={len(s)}  coef R_pre (per 1 sd) = {r.params.R_pre_s:+.3f}  p={r.pvalues.R_pre_s:.2g} | coef Xhat_pre = {r.params.Xhat_pre_s:+.3f}')
print('\n== B2: carico esogeno = forza offensiva dell avversario misurata nelle ALTRE partite')
# attacking strength of team T in match m = mean danger_z of attacks T made in other matches
ev=a.dropna(subset=['danger_z'])
att=ev.groupby(['match_id','team_id']).danger_z.agg(['sum','count']).reset_index()
fr=pd.read_parquet(D+'frames.parquet',columns=['match_id','def_team','Xhat'])
# att team per match = the other team
opp={}
for mid,g in t.groupby('match_id'):
  teams=g.def_team.tolist()
  for d in teams: opp[(mid,d)]=[x for x in teams if x!=d][0]
t['opp']=[opp[(r.match_id,r.def_team)] for r in t.itertuples()]
xh=fr.groupby(['match_id','def_team']).Xhat.agg(['sum','count']).reset_index()  # Xhat when def_team defends -> opponent attacking
xh['opp']=[opp.get((r.match_id,r.def_team)) for r in xh.itertuples()]
rows=[]
for r in t.itertuples():
  o=att[(att.team_id==r.opp)&(att.match_id!=r.match_id)]
  x=xh[(xh.opp==r.opp)&(xh.match_id!=r.match_id)]
  rows.append(dict(opp_danger_other=o['sum'].sum()/o['count'].sum() if len(o) else np.nan,
                   opp_xhat_other=x['sum'].sum()/x['count'].sum() if len(x) else np.nan, n_other=len(o)))
t=pd.concat([t,pd.DataFrame(rows)],axis=1); tt=t.dropna(subset=['opp_danger_other'])
print('squadre-partita con avversario visto in altre partite:',len(tt))
print('check: forza esterna predice il carico di oggi?', [round(x,3) for x in stats.spearmanr(tt.opp_danger_other,tt.danger_z_mean)], [round(x,3) for x in stats.spearmanr(tt.opp_xhat_other,tt.Xhat_mean)])
for c in ['danger_z_mean','Xhat_mean','opp_danger_other','opp_xhat_other']:
  for mm in ['DRF','DRF_opt']:
    r,p=stats.spearmanr(tt[mm],tt[c]); print(f'{mm:8s} vs {c:17s} rho={r:+.2f} p={p:.3f}')
