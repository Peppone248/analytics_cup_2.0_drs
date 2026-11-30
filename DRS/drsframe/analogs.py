"""Migliore risposta osservata: come hanno difeso altre squadre lo stesso attacco.

Per ogni attacco subito si cercano nel campionato gli attacchi *analoghi*:
- stesso tipo di evento e, per le corse, stesso subtype;
- configurazione d'attacco simile all'inizio dell'evento: le stesse feature solo d'attacco
  usate per X̂ (palla, posizioni e velocita' degli attaccanti), piu' la posizione di
  partenza del giocatore protagonista dell'evento;
- stesso carico atteso: X̂ dell'analogo entro un fattore `xhat_ratio` da quello dell'evento
  (il modello li considera ugualmente minacciosi);
- partita diversa e squadra che difende diversa (nessun confronto con se stessi).

Fra gli analoghi la "migliore risposta" e' quella con R piu' alta sulla finestra
dell'evento, cioe' l'esposizione concessa piu' bassa rispetto all'atteso. Si sceglie per R,
mai per esito: scegliere l'analogo che non ha preso tiro sarebbe cherry-picking.

Con meno di `min_support` analoghi la risposta e' "nessun riferimento": il sistema non
inventa un confronto che i dati non reggono.

Non e' una stima causale. E' un confronto fra situazioni osservate simili, come lo fa uno
staff che rivede i video: "chi ha difeso meglio questa stessa situazione, e come".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .expected import context_matrix

ANALOG_COLS = ["analog_n", "analog_best_event_id", "analog_best_match_id", "analog_best_def_team",
               "analog_best_frame_start", "analog_best_frame_end", "analog_best_R", "analog_best_X",
               "analog_best_dist", "analog_median_R", "analog_median_X", "analog_shot_rate",
               "regret", "R_vs_analogs"]


def context_at_start(attacks: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Contesto d'attacco al frame di inizio di ogni evento (ultimo frame valido <= inizio)."""
    ctx_cols = [c for c in frames.columns if c.startswith("c_")] + ["Xhat"]
    f = frames[["match_id", "frame"] + ctx_cols].sort_values("frame")
    a = attacks[["match_id", "event_id", "frame_start"]].sort_values("frame_start")
    m = pd.merge_asof(a, f, left_on="frame_start", right_on="frame", by="match_id",
                      direction="backward", tolerance=20)
    return m.drop(columns=["frame"])


def find_analogs(attacks: pd.DataFrame, frames: pd.DataFrame, k: int = 60, xhat_ratio: float = 1.5,
                 min_support: int = 5, max_dist_q: float = 0.5) -> pd.DataFrame:
    """Aggiunge ad `attacks` le colonne ANALOG_COLS.

    max_dist_q: un vicino conta come analogo se la sua distanza standardizzata e' sotto il
    quantile `max_dist_q` delle distanze dal 10° vicino ammissibile su tutto il tipo di evento.
    """
    a = attacks.reset_index(drop=True).copy()
    ctx = context_at_start(a, frames)
    a = a.merge(ctx, on=["match_id", "event_id", "frame_start"], how="left")
    neigh_lists = {}
    for et in a["event_type"].unique():
        sel = a.index[(a["event_type"] == et) & a["Xhat"].notna() & a["R_win"].notna()]
        d = a.loc[sel]
        groups = d["event_subtype"].fillna("_") if et == "off_ball_run" else pd.Series("_", index=d.index)
        for _, idx in d.groupby(groups).groups.items():
            g = a.loc[idx]
            if len(g) < min_support + 1:
                continue
            C = context_matrix(g, use_phase=False)
            C["p_x"] = g["x_start"].astype(float)
            C["p_y"] = g["y_start"].astype(float)
            Z = StandardScaler().fit_transform(C.fillna(C.median()))
            kk = min(k, len(g) - 1)
            dist, nn = NearestNeighbors(n_neighbors=kk + 1).fit(Z).kneighbors(Z)
            dist, nn = dist[:, 1:], nn[:, 1:]
            mid = g["match_id"].to_numpy()
            dteam = g["def_team"].to_numpy()
            lx = np.log(g["Xhat"].to_numpy() + 1e-5)
            ok = ((mid[nn] != mid[:, None]) & (dteam[nn] != dteam[:, None])
                  & (np.abs(lx[nn] - lx[:, None]) <= np.log(xhat_ratio)))
            # soglia di distanza: quantile delle distanze dal 10° vicino ammissibile
            d10 = np.array([row[o][min(9, o.sum() - 1)] if o.any() else np.nan for row, o in zip(dist, ok)])
            thr = np.nanquantile(d10, max_dist_q)
            ok &= dist <= thr
            for i, gi in enumerate(g.index):
                neigh_lists[gi] = g.index[nn[i][ok[i]]].to_numpy()
    R = a["R_win"].to_numpy(float)
    X = a["X_win"].to_numpy(float)
    shot = a["lead_to_shot"].astype(float).to_numpy()
    rows = {}
    for gi, nb in neigh_lists.items():
        n = len(nb)
        r = {"analog_n": n}
        if n >= min_support:
            best = nb[np.nanargmax(R[nb])]
            r.update(
                analog_best_event_id=a.at[best, "event_id"], analog_best_match_id=a.at[best, "match_id"],
                analog_best_def_team=a.at[best, "def_team"], analog_best_frame_start=a.at[best, "frame_start"],
                analog_best_frame_end=a.at[best, "frame_end"], analog_best_R=R[best], analog_best_X=X[best],
                analog_median_R=np.nanmedian(R[nb]), analog_median_X=np.nanmedian(X[nb]),
                analog_shot_rate=np.nanmean(shot[nb]),
                regret=X[gi] - X[best],                       # esposizione concessa in piu' del migliore
                R_vs_analogs=np.nanmedian(X[nb]) - X[gi],     # >0 meglio dell'analogo tipico
            )
        rows[gi] = r
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(a.index)
    for c in ANALOG_COLS:
        if c not in out:
            out[c] = np.nan
    out["analog_n"] = out["analog_n"].fillna(0).astype(int)
    out["has_reference"] = out["analog_n"] >= min_support
    base = attacks.reset_index(drop=True)
    return pd.concat([base, out[ANALOG_COLS + ["has_reference"]]], axis=1)


def support_table(attacks: pd.DataFrame) -> pd.DataFrame:
    a = attacks.copy()
    a["critical"] = a["critical"].astype(bool)
    rows = []
    for (et, crit), d in a.groupby(["event_type", "critical"]):
        rows.append(dict(event_type=et, critical=crit, n=len(d),
                         share_with_reference=d["has_reference"].mean(),
                         median_analogs=d["analog_n"].median()))
    return pd.DataFrame(rows)
