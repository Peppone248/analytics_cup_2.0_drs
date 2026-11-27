"""Chi difende meglio corre di piu' o corre meglio?

Livello 1 - stagione (13 squadre): aggregati fisici SkillCorner fuori possesso (otip), per minuto.
Livello 2 - le nostre partite (40 squadre-partita): corsa dei difensori dal tracking, solo nei frame
in cui l'avversario ha la palla, portiere escluso. Oltre a quanto si corre, come:
    verso la palla    direzione entro 60 gradi dal vettore difensore -> palla (chiudere, pressare)
    verso la porta    altrimenti, se la componente verso la propria porta e' dominante (recupero)
    altro             spostamenti laterali o in uscita
Sistema orientato: l'attacco va verso +x, la porta difesa e' a +x.
Soglie di intensita' come SkillCorner: alta intensita' > 19.8 km/h (5.5 m/s), sprint > 25.2 km/h (7 m/s).

Il carico conta: chi e' attaccato di piu' corre di piu'. Per questo oltre a Spearman si stima
DRF ~ corsa + carico (pericolo medio subito), coefficienti standardizzati, IC bootstrap per partita.
"""
import glob
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from drsframe.build import load_state

DATA = "/mnt/user-data/uploads/opendata/data"
RUN = "/home/claude/run_ground"
CACHE = "/home/claude/cache_ground"
HI, SPR = 5.5, 7.0

league = pd.read_csv(f"{RUN}/team_league_table.csv")
tm = pd.read_csv(f"{RUN}/team_match_scores.csv")

# --- livello 1: stagione -------------------------------------------------------------
ph = pd.read_csv(f"{DATA}/aggregates/aus1league_physicalaggregates_20242025.csv")
def per_min(g, col):
    return g[col].sum() / g["minutes_full_otip"].sum()
S = ph.groupby("team_id").apply(lambda g: pd.Series({
    "m_min": per_min(g, "total_distance_full_otip"),
    "alta_int_m_min": per_min(g, "hsr_distance_full_otip"),
    "sprint_m_min": per_min(g, "sprint_distance_full_otip"),
    "accel_decel_min": (g["highaccel_count_full_otip"].sum() + g["highdecel_count_full_otip"].sum()) / g["minutes_full_otip"].sum(),
})) if "highdecel_count_full_otip" in ph.columns else None
L = league.set_index("def_team").join(S, how="inner")


def spear_boot(x, y, n=4000, seed=0):
    rng = np.random.default_rng(seed); r0 = stats.spearmanr(x, y)[0]; bs = []
    x, y = np.asarray(x), np.asarray(y)
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(set(i)) > 3:
            bs.append(stats.spearmanr(x[i], y[i])[0])
    return r0, np.nanpercentile(bs, [2.5, 97.5])


print(f"LIVELLO 1 - stagione, {len(L)} squadre (Spearman, IC bootstrap sulle squadre)")
rows = []
for m in S.columns:
    row = {"corsa fuori possesso": m}
    for d in ["DRF", "DRF_opt", "DRF_car", "shots_conceded"]:
        r, ci = spear_boot(L[m], L[d]); row[d] = f"{r:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]"
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

# --- livello 2: tracking delle 20 partite --------------------------------------------
rows = []
for p in sorted(glob.glob(f"{CACHE}/*_state.npz")):
    st = load_state(p)
    for d in np.unique(st.def_team):
        f = st.def_team == d
        D, Dv, gk = st.D[f], st.Dv[f], st.Dgk[f]
        ok = ~np.isnan(D[..., 0]) & ~gk & ~np.isnan(Dv[..., 0])
        spd = np.linalg.norm(Dv, axis=-1)
        to_ball = st.ball[f][:, None, :2] - D
        cos_b = np.sum(Dv * to_ball, -1) / np.maximum(spd * np.linalg.norm(to_ball, axis=-1), 1e-9)
        cos_g = Dv[..., 0] / np.maximum(spd, 1e-9)           # verso +x = verso la propria porta
        verso_palla = cos_b > 0.5
        verso_porta = ~verso_palla & (cos_g > 0.5)
        altro = ~verso_palla & ~verso_porta
        n_pl = ok.sum(axis=1).mean()
        mm = lambda w: float(np.nansum(np.where(ok & w, spd, 0)) / ok.sum() * 60)   # m al minuto per giocatore
        hi = spd > HI
        rows.append(dict(
            match_id=st.match_id, def_team=int(d), minuti=f.sum() / 600,
            m_min=mm(np.ones_like(ok)), alta_int_m_min=mm(hi), sprint_m_min=mm(spd > SPR),
            alta_int_verso_palla=mm(hi & verso_palla), alta_int_verso_porta=mm(hi & verso_porta), alta_int_altro=mm(hi & altro),
            quota_alta_int_verso_palla=float((ok & hi & verso_palla).sum() / max((ok & hi).sum(), 1)),
            quota_alta_int_verso_porta=float((ok & hi & verso_porta).sum() / max((ok & hi).sum(), 1)),
        ))
R = pd.DataFrame(rows).merge(tm[["match_id", "def_team", "DRF", "DRF_opt", "DRF_car", "shots_conceded", "danger_z_mean", "Xhat_mean"]],
                             on=["match_id", "def_team"])

# controllo: la corsa misurata dal tracking somiglia a quella stagionale?
Rt = R.groupby("def_team")[["m_min", "alta_int_m_min", "sprint_m_min"]].mean().join(S, rsuffix="_stag", how="inner")
print(f"\ncontrollo tracking (20 partite) vs aggregati stagionali, {len(Rt)} squadre:",
      {m: round(stats.spearmanr(Rt[m], Rt[m + "_stag"])[0], 2) for m in ["m_min", "alta_int_m_min", "sprint_m_min"]})

print(f"\nLIVELLO 2 - le nostre partite, {len(R)} squadre-partita")
cols = ["m_min", "alta_int_m_min", "sprint_m_min", "alta_int_verso_palla", "alta_int_verso_porta", "alta_int_altro",
        "quota_alta_int_verso_palla", "quota_alta_int_verso_porta"]
print(R[cols].describe().loc[["mean", "std"]].round(2).to_string())
z = lambda s: (s - s.mean()) / s.std()
Rz = R.copy()
for c in cols + ["DRF", "DRF_opt", "DRF_car", "danger_z_mean"]:
    Rz[c] = z(R[c])
rng = np.random.default_rng(1); ms = R.match_id.unique()
out = []
for c in cols:
    row = {"corsa": c, "corr. col carico": round(stats.spearmanr(R[c], R.danger_z_mean)[0], 2)}
    for d in ["DRF", "DRF_opt", "DRF_car"]:
        rho, p = stats.spearmanr(R[c], R[d])
        b = smf.ols(f"{d} ~ {c} + danger_z_mean", Rz).fit().params[c]
        bs = []
        for _ in range(2000):
            s = pd.concat([Rz[Rz.match_id == m] for m in rng.choice(ms, len(ms))])
            bs.append(smf.ols(f"{d} ~ {c} + danger_z_mean", s).fit().params[c])
        lo, hi_ = np.percentile(bs, [2.5, 97.5])
        row[f"{d}: rho (p)"] = f"{rho:+.2f} ({p:.3f})"
        row[f"{d}: beta|carico [IC]"] = f"{b:+.2f} [{lo:+.2f},{hi_:+.2f}]"
    out.append(row)
pd.set_option("display.width", 260)
print(pd.DataFrame(out).to_string(index=False))
R.to_csv("/home/claude/seasonal/running_team_match.csv", index=False)
