"""Validazione della metrica.

Domande, in ordine di importanza:

1. **X(t) contiene informazione difensiva?** Il tiro entro K secondi e' predetto meglio da
   contesto d'attacco + X che dal solo contesto (Xhat)? Se no, la difesa non aggiunge
   nulla e la metrica e' un rimpasto dell'attacco.
2. **La geometria della copertura e' plausibile?** I runner scoperti vengono serviti di
   piu' (targeted) e ricevono di piu'?
3. **La risposta difensiva conta a parita' di pericolo?** Su ogni attacco,
   lead_to_shot ~ danger_z + R_win: R deve avere segno negativo.
4. **E' un tratto di squadra?** Split-half: correlazione dei DRF di squadra fra due meta'
   casuali delle partite.

Tutte le stime predittive sono out-of-fold con GroupKFold su match_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import Config


def shot_frames(events: pd.DataFrame) -> pd.DataFrame:
    s = events[(events["event_type"] == "player_possession") & (events["end_type"] == "shot")]
    return s[["match_id", "team_id", "frame_end"]].rename(columns={"frame_end": "shot_frame"})


def label_future_shot(frames: pd.DataFrame, events: pd.DataFrame, cfg: Config) -> np.ndarray:
    H = int(cfg.shot_horizon_s * cfg.fps)
    shots = shot_frames(events)
    y = np.zeros(len(frames), dtype=bool)
    for (mid, team), fm in frames.groupby(["match_id", "att_team"]).groups.items():
        sf = np.sort(shots[(shots.match_id == mid) & (shots.team_id == team)]["shot_frame"].to_numpy())
        if len(sf) == 0:
            continue
        fr = frames.loc[fm, "frame"].to_numpy()
        k = np.searchsorted(sf, fr, side="right")
        nxt = np.where(k < len(sf), sf[np.minimum(k, len(sf) - 1)], np.inf)
        y[np.asarray(fm)] = (nxt - fr) <= H
    return y


def _oof_logit(Xm: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_folds).split(Xm, y, groups):
        m = LogisticRegression(max_iter=2000)
        m.fit(Xm[tr], y[tr])
        oof[te] = m.predict_proba(Xm[te])[:, 1]
    return oof


DEF_COLS = ["X", "X_opt", "X_car", "X_max", "X_unmarked", "n_open", "press_carrier",
            "def_compact_x", "def_line_x"]


def frame_shot_test(frames: pd.DataFrame, events: pd.DataFrame, cfg: Config | None = None,
                    stride: int = 5, n_boot: int = 300) -> dict:
    """Tiro della squadra in possesso entro K secondi: solo contesto d'attacco contro
    contesto + geometria difensiva. Gradient boosting OOF (GroupKFold su match), delta
    AUROC e log-loss con bootstrap per partita."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from .expected import context_matrix

    cfg = cfg or Config()
    y_all = label_future_shot(frames, events, cfg)
    f = frames.iloc[::stride].reset_index(drop=True)
    y = y_all[::stride]
    g = f["match_id"].to_numpy()
    C = context_matrix(f, use_phase=False)
    D = pd.concat([C, f[DEF_COLS].astype(float)], axis=1)

    def oof(M):
        p = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=cfg.n_folds).split(M, y, g):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                               min_samples_leaf=100, random_state=cfg.random_state)
            m.fit(M.iloc[tr], y[tr])
            p[te] = m.predict_proba(M.iloc[te])[:, 1]
        return p

    pc, pd_ = oof(C), oof(D)
    tab = pd.DataFrame([
        dict(model="contesto d'attacco", auroc=roc_auc_score(y, pc), logloss=log_loss(y, pc)),
        dict(model="contesto + difesa", auroc=roc_auc_score(y, pd_), logloss=log_loss(y, pd_)),
    ])
    rng = np.random.default_rng(cfg.random_state)
    ms = np.unique(g)
    idx_by = {m: np.where(g == m)[0] for m in ms}
    d_auc, d_ll = [], []
    for _ in range(n_boot):
        ii = np.concatenate([idx_by[m] for m in rng.choice(ms, len(ms))])
        if y[ii].sum() == 0:
            continue
        d_auc.append(roc_auc_score(y[ii], pd_[ii]) - roc_auc_score(y[ii], pc[ii]))
        d_ll.append(log_loss(y[ii], pc[ii]) - log_loss(y[ii], pd_[ii]))
    d_auc, d_ll = np.array(d_auc), np.array(d_ll)
    return dict(
        table=tab, base_rate=float(y.mean()), n=int(len(y)),
        delta_auroc=float(tab.auroc[1] - tab.auroc[0]),
        delta_auroc_ci=[float(np.quantile(d_auc, 0.025)), float(np.quantile(d_auc, 0.975))],
        delta_logloss=float(tab.logloss[0] - tab.logloss[1]),
        delta_logloss_ci=[float(np.quantile(d_ll, 0.025)), float(np.quantile(d_ll, 0.975))],
    )


def run_open_test(atk: pd.DataFrame) -> pd.DataFrame:
    r = atk[(atk["event_type"] == "off_ball_run")].dropna(subset=["att_open_start"])
    rows = []
    for out in ("targeted", "received", "lead_to_shot"):
        y = r[out].astype(bool).to_numpy()
        rows.append(dict(
            outcome=out, n=len(r), rate=y.mean(),
            auroc_open_start=roc_auc_score(y, r["att_open_start"]),
            auroc_open_max=roc_auc_score(y, r["att_open_max"]),
            rate_open_q5=y[r["att_open_start"] >= r["att_open_start"].quantile(0.8)].mean(),
            rate_open_q1=y[r["att_open_start"] <= r["att_open_start"].quantile(0.2)].mean(),
        ))
    return pd.DataFrame(rows)


def response_matters_test(atk: pd.DataFrame, col: str = "R_win") -> pd.DataFrame:
    """lead_to_shot ~ danger_z + R (standardizzato), logistica con SE cluster per partita."""
    rows = []
    for et, d in atk.dropna(subset=[col, "danger_z"]).groupby("event_type"):
        y = d["lead_to_shot"].astype(float).to_numpy()
        r_sd = d[col].std()
        Xs = sm.add_constant(np.c_[d["danger_z"], d[col] / r_sd])
        res = sm.Logit(y, Xs).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["match_id"]})
        rows.append(dict(
            window=col, event_type=et, n=len(d), shot_rate=y.mean(),
            or_danger_z=np.exp(res.params[1]), p_danger=res.pvalues[1],
            or_R_per_sd=np.exp(res.params[2]), p_R=res.pvalues[2],
        ))
    return pd.DataFrame(rows)


def split_half(team_match: pd.DataFrame, metric: str, n_rep: int = 500, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    tm = team_match.dropna(subset=[metric])
    teams = tm.groupby("def_team")["match_id"].nunique()
    teams = teams[teams >= 2].index
    tm = tm[tm["def_team"].isin(teams)]
    matches = tm["match_id"].unique()
    cors = []
    for _ in range(n_rep):
        perm = rng.permutation(matches)
        h1 = set(perm[: len(perm) // 2])
        a = tm[tm["match_id"].isin(h1)].groupby("def_team")[metric].mean()
        b = tm[~tm["match_id"].isin(h1)].groupby("def_team")[metric].mean()
        j = a.index.intersection(b.index)
        if len(j) >= 4:
            cors.append(np.corrcoef(a[j], b[j])[0, 1])
    cors = np.asarray(cors)
    return dict(metric=metric, n_teams=len(teams), median=float(np.median(cors)),
                q25=float(np.quantile(cors, 0.25)), q75=float(np.quantile(cors, 0.75)),
                share_positive=float((cors > 0).mean()), reps=len(cors))


def channel_test(atk: pd.DataFrame, suffix: str = "_pre") -> pd.DataFrame:
    """Ogni canale predice un esito diverso? Logistica con entrambi i canali insieme.

    Corse senza palla: targeted, received, lead_to_shot (controllo subtype + danger_z).
    Possessi: lead_to_shot e perdita palla (controllo danger_z).
    Atteso: R_opt -> meno tiri, R_car -> piu' recuperi; nessuno dei due su targeted/received.
    """
    import statsmodels.formula.api as smf

    a = atk.copy()
    a["loss"] = (a["end_type"] == "possession_loss").astype(float)
    for c in ("targeted", "received", "lead_to_shot"):
        a[c] = a[c].astype(float)
    specs = [
        ("off_ball_run", ["targeted", "received", "lead_to_shot"], "C(event_subtype) + danger_z"),
        ("player_possession", ["lead_to_shot", "loss"], "danger_z"),
    ]
    rows = []
    for et, ys, ctrl in specs:
        d = a[a["event_type"] == et].dropna(subset=[f"R_opt{suffix}", f"R_car{suffix}", "danger_z"]).copy()
        d["Ropt"] = (d[f"R_opt{suffix}"] - d[f"R_opt{suffix}"].mean()) / d[f"R_opt{suffix}"].std()
        d["Rcar"] = (d[f"R_car{suffix}"] - d[f"R_car{suffix}"].mean()) / d[f"R_car{suffix}"].std()
        for y in ys:
            r = smf.logit(f"{y} ~ {ctrl} + Ropt + Rcar", data=d).fit(
                disp=0, cov_type="cluster", cov_kwds={"groups": d["match_id"]})
            rows.append(dict(
                event_type=et, outcome=y, n=len(d), rate=d[y].mean(),
                or_opt=np.exp(r.params["Ropt"]), p_opt=r.pvalues["Ropt"],
                or_car=np.exp(r.params["Rcar"]), p_car=r.pvalues["Rcar"],
            ))
    return pd.DataFrame(rows)


def lomo_delta(atk: pd.DataFrame, event_type: str, outcome: str, base: str, added: list[str]) -> pd.DataFrame:
    """Leave-one-match-out: per ogni partita esclusa, il modello base e il modello con i
    termini `added` sono stimati sulle altre 19 e valutati sulla partita esclusa.

    Ritorna una riga per partita con delta log-loss (>0 = il termine aggiunto aiuta) e
    delta AUROC. Il formato "migliora in N partite su 20" e' piu' leggibile di un singolo
    delta con intervallo, e mostra subito se l'effetto dipende da poche partite.
    """
    import statsmodels.formula.api as smf

    d = atk[atk["event_type"] == event_type].dropna(subset=added + ["danger_z"]).copy()
    d[outcome] = d[outcome].astype(float)
    for c in added:
        d[c] = (d[c] - d[c].mean()) / d[c].std()
    f_base = f"{outcome} ~ {base}"
    f_full = f_base + " + " + " + ".join(added)
    rows = []
    for m in sorted(d["match_id"].unique()):
        tr, te = d[d["match_id"] != m], d[d["match_id"] == m]
        if te[outcome].nunique() < 2:
            continue
        try:
            pb = smf.logit(f_base, data=tr).fit(disp=0).predict(te)
            pf = smf.logit(f_full, data=tr).fit(disp=0).predict(te)
        except Exception:  # categoria mai vista nel train
            continue
        y = te[outcome].to_numpy()
        rows.append(dict(
            match_id=m, n=len(te), rate=y.mean(),
            d_logloss=log_loss(y, np.clip(pb, 1e-6, 1 - 1e-6)) - log_loss(y, np.clip(pf, 1e-6, 1 - 1e-6)),
            d_auroc=roc_auc_score(y, pf) - roc_auc_score(y, pb),
        ))
    out = pd.DataFrame(rows)
    out.insert(0, "test", f"{event_type}:{outcome} + {'+'.join(added)}")
    return out


def lomo_summary(per_match: pd.DataFrame) -> pd.DataFrame:
    g = per_match.groupby("test")
    return pd.DataFrame({
        "matches": g.size(),
        "improves_logloss": g["d_logloss"].apply(lambda s: int((s > 0).sum())),
        "improves_auroc": g["d_auroc"].apply(lambda s: int((s > 0).sum())),
        "median_d_logloss": g["d_logloss"].median(),
        "median_d_auroc": g["d_auroc"].median(),
    }).reset_index()


LOMO_TESTS = [
    ("off_ball_run", "lead_to_shot", "C(event_subtype) + danger_z", ["R_pre"]),
    ("off_ball_run", "lead_to_shot", "C(event_subtype) + danger_z", ["R_opt_pre", "R_car_pre"]),
    ("off_ball_run", "received", "C(event_subtype) + danger_z", ["R_pre"]),
    ("player_possession", "lead_to_shot", "danger_z", ["R_pre"]),
    ("player_possession", "loss", "danger_z", ["R_car_pre"]),
]


def lomo_all(atk: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = atk.copy()
    a["loss"] = (a["end_type"] == "possession_loss").astype(float)
    per = pd.concat([lomo_delta(a, *t) for t in LOMO_TESTS], ignore_index=True)
    return per, lomo_summary(per)


def analog_test(atk: pd.DataFrame) -> pd.DataFrame:
    """Il confronto con gli analoghi aggiunge qualcosa a R?

    Sugli attacchi con riferimento: lead_to_shot ~ controlli + R_win + R_vs_analogs.
    R_vs_analogs = esposizione mediana concessa dagli analoghi - esposizione concessa.
    Se il riferimento "osservato" porta informazione oltre all'atteso del modello, il suo
    coefficiente resta < 1 anche con R nel modello.
    """
    import statsmodels.formula.api as smf

    rows = []
    for et, ctrl in (("off_ball_run", "C(event_subtype) + danger_z"), ("player_possession", "danger_z")):
        d = atk[(atk["event_type"] == et) & atk["has_reference"].astype(bool)].dropna(
            subset=["R_win", "R_vs_analogs", "danger_z"]).copy()
        d["lead_to_shot"] = d["lead_to_shot"].astype(float)
        for c in ("R_win", "R_vs_analogs"):
            d[c + "_s"] = (d[c] - d[c].mean()) / d[c].std()
        fits = {}
        for name, terms in (("R", "R_win_s"), ("analoghi", "R_vs_analogs_s"), ("entrambi", "R_win_s + R_vs_analogs_s")):
            fits[name] = smf.logit(f"lead_to_shot ~ {ctrl} + {terms}", data=d).fit(
                disp=0, cov_type="cluster", cov_kwds={"groups": d["match_id"]})
        both = fits["entrambi"]
        rows.append(dict(
            event_type=et, n=len(d), shot_rate=d["lead_to_shot"].mean(),
            corr_R_vs_analogs=d["R_win"].corr(d["R_vs_analogs"], method="spearman"),
            aic_R=fits["R"].aic, aic_analoghi=fits["analoghi"].aic, aic_entrambi=both.aic,
            or_R=np.exp(both.params["R_win_s"]), p_R=both.pvalues["R_win_s"],
            or_analoghi=np.exp(both.params["R_vs_analogs_s"]), p_analoghi=both.pvalues["R_vs_analogs_s"],
        ))
    return pd.DataFrame(rows)
