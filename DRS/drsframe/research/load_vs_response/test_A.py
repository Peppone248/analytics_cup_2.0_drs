"""Test A: il calo del DRF col carico e' un residuo del modello X̂?
Controlla la calibrazione di X̂ per decili (frame ed episodi) e lo stato di partenza
delle correlazioni squadra-partita. Esito 24/11/2026: X̂ calibrato (entro ±2% per decile)."""
from pathlib import Path
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--run", default=str(Path(__file__).resolve().parents[4] / "out" / "run"),
                 help="cartella con frames.parquet, attacks_ranked.csv, team_match_scores.csv")
D = str(Path(_ap.parse_args().run)) + "/"
import pandas as pd, numpy as np
from scipy import stats
f=pd.read_parquet(D+'frames.parquet',columns=['match_id','def_team','frame','X','Xhat','R','X_opt','Xhat_opt','R_opt'])
t=pd.read_csv(D+'team_match_scores.csv')
a=pd.read_csv(D+'attacks_ranked.csv',low_memory=False)
print('== correlazioni squadra-partita (n=40), Spearman con p')
for c in ['danger_z_mean','Xhat_mean','shots_conceded']:
  for m in ['DRF','DRF_opt']:
    r,p=stats.spearmanr(t[m],t[c]); print(f'{m:8s} vs {c:15s} rho={r:+.2f} p={p:.3f}')
print('\n== Test A: calibrazione di Xhat (frame, OOF). R medio per decile di Xhat')
f['dec']=pd.qcut(f.Xhat,10,labels=False)
g=f.groupby('dec').agg(Xhat=('Xhat','mean'),X=('X','mean'),R=('R','mean'),n=('R','size'))
g['R_rel']=g.R/g.Xhat; print(g.round(4))
# match-cluster bootstrap CI on R in top decile
top=f[f.dec==9].groupby('match_id').agg(R=('R','sum'),n=('R','size'))
bs=[];rng=np.random.default_rng(0)
for _ in range(2000):
  s=top.sample(len(top),replace=True,random_state=rng.integers(1e9)); bs.append(s.R.sum()/s.n.sum())
print('R top decile, CI95 bootstrap per partita:',np.percentile(bs,[2.5,97.5]).round(4))
# slope R ~ Xhat, cluster bootstrap
def slope(df): return np.polyfit(df.Xhat,df.R,1)[0]
ms=f.match_id.unique(); sl=[]
fs={m:f[f.match_id==m][['Xhat','R']] for m in ms}
for _ in range(300):
  s=rng.choice(ms,len(ms)); sl.append(slope(pd.concat([fs[m] for m in s])))
print('pendenza R su Xhat:',round(slope(f),4),'CI95',np.percentile(sl,[2.5,97.5]).round(4))
print('\n== Test A a livello episodio: R_win per decile di Xhat_win')
e=a.dropna(subset=['R_win','Xhat_win']).copy(); e['dec']=pd.qcut(e.Xhat_win,10,labels=False)
print(e.groupby('dec').agg(Xhat=('Xhat_win','mean'),R=('R_win','mean'),n=('R_win','size')).round(4).T)
