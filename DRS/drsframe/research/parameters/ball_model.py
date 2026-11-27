"""Modello della palla rasoterra misurato sul tracking (non stimato sull'esito).

Passaggi rasoterra riusciti: t = (inizio possesso del ricevitore - calcio) / 10 Hz,
d = spostamento della palla tra i due frame. Regressione mediana t = kick + d / v_ball
(robusta a deviazioni e controlli lunghi).
"""
import sys, glob, numpy as np, pandas as pd, statsmodels.formula.api as smf
sys.path.insert(0, '/home/claude/aerial')
from aerial_diagnostics import read_ball
P = pd.read_csv('/home/claude/aerial/aerial_passes.csv')
G = P[~P.aerial & ~P.uncertain & (P.pass_outcome == 'successful')]
rows = []
for mid, g in G.groupby('match_id'):
    b = read_ball(next(iter(glob.glob(f'/mnt/user-data/uploads/opendata/data/matches/{mid}/{mid}_tracking_extrapolated.jsonl'))))
    for r in g.itertuples():
        if r.frame_kick in b.index and r.frame_next in b.index and r.frame_next > r.frame_kick:
            p0, p1 = b.loc[r.frame_kick], b.loc[r.frame_next]
            rows.append(dict(match_id=mid, t=(r.frame_next - r.frame_kick) / 10, d=float(np.hypot(p1.x - p0.x, p1.y - p0.y))))
d = pd.DataFrame(rows); d = d[(d.d > 3) & (d.t <= 6)]
q = smf.quantreg('t ~ d', d).fit(q=0.5)
kick, slope = q.params['Intercept'], q.params['d']
ci = q.conf_int()
print(f'passaggi rasoterra riusciti: {len(d)}')
print(f'kick = {kick:.3f} s  CI [{ci.loc["Intercept",0]:.3f}, {ci.loc["Intercept",1]:.3f}]')
print(f'v_ball = {1/slope:.2f} m/s  CI [{1/ci.loc["d",1]:.2f}, {1/ci.loc["d",0]:.2f}]')
for lo, hi in [(3,10),(10,20),(20,30),(30,50)]:
    s = d[(d.d>=lo)&(d.d<hi)]; print(f'  {lo}-{hi} m: n={len(s)} t mediano {s.t.median():.2f}  previsto {kick+slope*s.d.median():.2f}')
