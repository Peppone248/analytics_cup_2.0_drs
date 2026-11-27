"""Copertura del solo bersaglio di un passaggio, in funzione dei parametri.

Riproduce geometry._coverage_chunk (verificato numericamente in check_fast_cover) ma calcola
un'opzione per riga invece di 11: serve alla stima dei parametri, che la valuta migliaia di volte.

Parametri (dict):
    t_r, v_max, sigma        time-to-intercept del difensore
    slack                    margine sul punto di ricezione (rasoterra; e alto nella versione v1)
    kick, v_ball             palla rasoterra: t = kick + d / v_ball
    air_a, air_b, air_cap    palla alta: t = air_a + air_b * d, proiezione del bersaglio <= air_cap
    duel                     variante gara: quanto vale un difensore se anche l'attaccante arriva in tempo
"""
import numpy as np

K_LANE = 8


def sigm(dt, sigma):
    k = np.pi / (np.sqrt(3.0) * sigma)
    return 1.0 / (1.0 + np.exp(-k * np.clip(dt, -30, 30)))


def tti(D, Dv, q, t_r, v_max, accel=None):
    """Tempo di arrivo dei difensori (n, 11, 2) sul punto q (n, m, 2) -> (n, m, 11).

    accel None: modello classico, dopo la reazione il difensore va subito a v_max.
    accel > 0 : parte dalla componente della sua velocita' verso il punto (u0, tra 0 e v_max)
                e accelera ad `accel` fino a v_max (moto uniformemente accelerato, poi uniforme).
    """
    start = D + Dv * t_r
    diff = q[:, :, None, :] - start[:, None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    if accel is None:
        return t_r + d / v_max
    e = diff / np.maximum(d, 1e-9)[..., None]
    u0 = np.clip(np.sum(Dv[:, None, :, :] * e, axis=-1), 0.0, v_max)
    t_acc = (v_max - u0) / accel
    d_acc = u0 * t_acc + 0.5 * accel * t_acc ** 2
    t_short = (-u0 + np.sqrt(u0 ** 2 + 2 * accel * d)) / accel
    t_long = t_acc + (d - d_acc) / v_max
    return t_r + np.where(d <= d_acc, t_short, t_long)


def _clip(Q, pitch):
    """Q (n, 2), pitch (n, 2) = (lunghezza, larghezza) della partita."""
    return np.stack([np.clip(Q[:, 0], -pitch[:, 0] / 2, pitch[:, 0] / 2),
                     np.clip(Q[:, 1], -pitch[:, 1] / 2, pitch[:, 1] / 2)], axis=1)


def _combine(p, dead):
    p = np.where(dead, 0.0, p)
    return 1.0 - np.prod(1.0 - np.clip(p, 0, 0.999), axis=-1), p


def cover_ground(S, th):
    a, av, D, Dv, b, pitch = S["a"], S["av"], S["D"], S["Dv"], S["b"], S["pitch"]
    dead = np.isnan(D[..., 0])
    Dz = np.where(np.isnan(D), 1e4, D)
    dist_b = np.linalg.norm(a - b, axis=-1)
    t_proj = np.minimum(th["kick"] + dist_b / th["v_ball"], 1.5)
    Q = _clip(a + av * t_proj[:, None], pitch)
    dq = np.linalg.norm(Q - b, axis=-1)
    t_ball_q = th["kick"] + dq / th["v_ball"]
    T_q = tti(Dz, Dv, Q[:, None], th["t_r"], th["v_max"], th.get("accel"))[:, 0]           # (n, 11)
    p_rec = sigm(t_ball_q[:, None] + th["slack"] - T_q, th["sigma"])
    f = np.arange(1, K_LANE + 1) / (K_LANE + 1)
    lane = b[:, None] + f[None, :, None] * (Q - b)[:, None]               # (n, K, 2)
    T_l = tti(Dz, Dv, lane, th["t_r"], th["v_max"], th.get("accel"))                       # (n, K, 11)
    t_ball_l = th["kick"] + f[None] * dq[:, None] / th["v_ball"]
    p_lane = sigm(t_ball_l[..., None] - T_l, th["sigma"]).max(axis=1)
    C, p = _combine(np.maximum(p_rec, p_lane), dead)
    return C, Q, p


def air_point(S, th):
    a, av, b, pitch = S["a"], S["av"], S["b"], S["pitch"]
    dist_b = np.linalg.norm(a - b, axis=-1)
    tau = np.minimum(th["air_a"] + th["air_b"] * dist_b, th["air_cap"])
    Qa = _clip(a + av * tau[:, None], pitch)
    dqa = np.linalg.norm(Qa - b, axis=-1)
    return Qa, th["air_a"] + th["air_b"] * dqa, tau


def cover_air_v1(S, th):
    """Versione della patch: arriva entro palla + margine."""
    D, Dv = S["D"], S["Dv"]
    dead = np.isnan(D[..., 0]); Dz = np.where(np.isnan(D), 1e4, D)
    Qa, t_ball, _ = air_point(S, th)
    T = tti(Dz, Dv, Qa[:, None], th["t_r"], th["v_max"], th.get("accel"))[:, 0]
    C, p = _combine(sigm(t_ball[:, None] + th["slack"] - T, th["sigma"]), dead)
    return C, Qa, p


def cover_air_race(S, th):
    """Variante gara.

    t_att  = tempo del bersaglio per arrivare sul punto (spostamento / sua velocita'; 0 se e' gia' li')
    t_play = max(t_palla, t_att): il pallone si puo' giocare solo quando ci sono entrambi
    p_ij   = sigma(t_play - T_i) * [1 - (1 - duel) * P(attaccante in tempo)]
             vince la gara chi arriva prima di t_play; se l'attaccante e' li' in tempo, il
             difensore che arriva non vince il pallone, lo contende in duello (vale `duel`).
    Nessun margine: la gara si misura contro chi gioca la palla, non contro la palla.
    """
    a, av, D, Dv = S["a"], S["av"], S["D"], S["Dv"]
    dead = np.isnan(D[..., 0]); Dz = np.where(np.isnan(D), 1e4, D)
    Qa, t_ball, _ = air_point(S, th)
    spd = np.linalg.norm(av, axis=-1)
    disp = np.linalg.norm(Qa - a, axis=-1)
    t_att = np.where(disp < 1e-6, 0.0, disp / np.maximum(spd, 1e-6))
    t_play = np.maximum(t_ball, t_att)
    att_in_time = sigm(t_ball - t_att, th["sigma"])
    T = tti(Dz, Dv, Qa[:, None], th["t_r"], th["v_max"], th.get("accel"))[:, 0]
    duel_factor = 1.0 - (1.0 - th["duel"]) * att_in_time
    p = sigm(t_play[:, None] - T, th["sigma"]) * duel_factor[:, None]
    C, p = _combine(p, dead)
    return C, Qa, p


def cover(S, th, mode):
    """mode: 'ground' | 'min_v1' | 'min_race' | 'air_v1' | 'air_race'."""
    if mode == "ground":
        return cover_ground(S, th)[0]
    if mode == "air_v1":
        return cover_air_v1(S, th)[0]
    if mode == "air_race":
        return cover_air_race(S, th)[0]
    cg = cover_ground(S, th)[0]
    ca = cover_air_v1(S, th)[0] if mode == "min_v1" else cover_air_race(S, th)[0]
    return np.minimum(cg, ca)


def load(path, pitch_by_match=None):
    z = np.load(path)
    n = len(z["y"]); k = np.arange(n)
    S = dict(a=z["A"][k, z["slot"]].astype(float), av=z["Av"][k, z["slot"]].astype(float),
             D=z["D"].astype(float), Dv=z["Dv"].astype(float), b=z["ball"][:, :2].astype(float))
    S["pitch"] = np.tile([105.0, 68.0], (n, 1)) if pitch_by_match is None else \
        np.array([pitch_by_match[m] for m in z["match_id"]], float)
    return S, z


LITERATURE = dict(t_r=0.7, v_max=7.0, sigma=0.45, slack=0.5, kick=0.3, v_ball=15.0,
                  air_a=1.27, air_b=0.041, air_cap=3.0, duel=1.0)


def subset(S, m):
    return {k: v[m] for k, v in S.items()}
