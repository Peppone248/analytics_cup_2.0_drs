"""La direzione della corsa predice la copertura delle linee anche fra tempi DIVERSI?

Se il legame fosse solo meccanico (le stesse velocita' dello stesso frame entrano nei tempi di
intercetto), sparirebbe misurando la corsa in un tempo e la copertura nell'altro. Se regge, e'
un tratto della squadra in quella partita.

Per squadra-partita-tempo:
  corsa:  quota della corsa ad alta intensita' (> 5.5 m/s) verso la palla / verso la propria porta
  DRF_opt_tempo: media di R_opt_win pesata per il pericolo (danger_w), stessa formula di rank.py
  carico_tempo: pericolo medio degli attacchi subiti in quel tempo
Modelli (variabili standardizzate, errori raggruppati per partita):
  stesso tempo:   DRF_opt(t) ~ corsa(t)      + carico(t)
  tempo opposto:  DRF_opt(t) ~ corsa(altro)  + carico(t)
"""
import glob
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from drsframe.build import load_state

RUN = "/home/claude/run_ground"
CACHE = "/home/claude/cache_ground"

atk = pd.read_csv(f"{RUN}/attacks_ranked.csv", low_memory=False).dropna(subset=["R_win"])
g = atk.groupby(["match_id", "def_team", "period"])
drf = g.apply(lambda d: pd.Series({
    "DRF_opt": (d.danger_w * d.R_opt_win).sum() / d.danger_w.sum(),
    "DRF_car": (d.danger_w * d.R_car_win).sum() / d.danger_w.sum(),
    "carico": d.danger_z.mean(), "n": len(d)}), include_groups=False).reset_index()

rows = []
for p in sorted(glob.glob(f"{CACHE}/*_state.npz")):
    st = load_state(p)
    for d in np.unique(st.def_team):
        for per in (1, 2):
            f = (st.def_team == d) & (st.period == per)
            if f.sum() < 600:
                continue
            D, Dv, gk = st.D[f], st.Dv[f], st.Dgk[f]
            ok = ~np.isnan(D[..., 0]) & ~gk & ~np.isnan(Dv[..., 0])
            spd = np.linalg.norm(Dv, axis=-1); hi = ok & (spd > 5.5)
            tb = st.ball[f][:, None, :2] - D
            cb = np.sum(Dv * tb, -1) / np.maximum(spd * np.linalg.norm(tb, axis=-1), 1e-9)
            cg = Dv[..., 0] / np.maximum(spd, 1e-9)
            vp = cb > 0.5; vg = ~vp & (cg > 0.5)
            rows.append(dict(match_id=st.match_id, def_team=int(d), period=per,
                             palla=(hi & vp).sum() / max(hi.sum(), 1), porta=(hi & vg).sum() / max(hi.sum(), 1),
                             alta_int=float(np.where(hi, spd, 0).sum() / ok.sum() * 60)))
run = pd.DataFrame(rows)
H = drf.merge(run, on=["match_id", "def_team", "period"])
other = run.copy(); other["period"] = 3 - other["period"]
H = H.merge(other.rename(columns={"palla": "palla_altro", "porta": "porta_altro", "alta_int": "alta_int_altro"}),
            on=["match_id", "def_team", "period"])
print(f"squadra-partita-tempo: {len(H)} ({H.match_id.nunique()} partite)")

z = lambda s: (s - s.mean()) / s.std()
for c in ["DRF_opt", "DRF_car", "carico", "palla", "porta", "alta_int", "palla_altro", "porta_altro", "alta_int_altro"]:
    H[c] = z(H[c])
print("stabilita' della corsa tra i due tempi (Spearman):",
      {k: round(H[[k, k + "_altro"]].corr("spearman").iloc[0, 1], 2) for k in ["palla", "porta", "alta_int"]})

rows = []
for y, x in [("DRF_opt", "palla"), ("DRF_opt", "porta"), ("DRF_car", "alta_int")]:
    for lab, xx in [("stesso tempo", x), ("tempo opposto", x + "_altro")]:
        m = smf.ols(f"{y} ~ {xx} + carico", H).fit(cov_type="cluster", cov_kwds={"groups": H.match_id})
        lo, hi = m.conf_int().loc[xx]
        rows.append(dict(esito=y, corsa=x, misura=lab, beta=round(m.params[xx], 2),
                         IC=f"[{lo:+.2f}, {hi:+.2f}]", p=round(m.pvalues[xx], 4)))
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))
H.to_csv("/home/claude/seasonal/cross_half.csv", index=False)
