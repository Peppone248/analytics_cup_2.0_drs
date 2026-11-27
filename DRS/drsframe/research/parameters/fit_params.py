"""Stima dei parametri della geometria per massima verosimiglianza.

Modello: la copertura C_k(theta) = 1 - prod_i (1 - p_ik(theta)) e' la probabilita' che almeno un
difensore arrivi a CONTENDERE il pallone (fisica). Non e' la probabilita' di vincerlo: sui passaggi
eseguiti il portatore sceglie compagni liberi (selezione) e arrivare non vuol dire vincere.
Il legame con l'esito si stima a parte, con un collegamento logistico:

    y_k ~ Bernoulli(pi_k),   logit(pi_k) = alpha + beta * logit(C_k(theta)),   beta > 0

alpha e beta assorbono frequenza di base e selezione; theta resta libero di descrivere solo chi
arriva prima (la discriminazione). Prima versione (senza collegamento) scartata: per far
coincidere C con la frequenza di vittoria (7% sui rasoterra) spingeva theta fuori dalla fisica
(reazione 1.36 s, 4.6 m/s) e peggiorava l'AUROC fuori campione da 0.85 a 0.79.

Passi:
  1. palla misurata sul tracking (regressione mediana), non stimata sull'esito;
  2. theta_terra = (t_r, v_max, sigma, slack) sui passaggi rasoterra;
  3. con theta_terra fisso, duel (variante gara) sui passaggi alti;
  4. GroupKFold 5 per partita: stima su 16 partite, valutazione sulle 4 escluse;
  5. incertezza: bootstrap per partita (le osservazioni di una partita non sono indipendenti),
     correlazioni tra parametri per l'identificabilita'.
Nota: i parametri sono stimati sui passaggi eseguiti (il bersaglio scelto dal portatore);
usarli per le opzioni non servite e' un'estrapolazione, la stessa che fa ogni modello di pass.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import fast_cover as F

EPS = 1e-4
DATA = "/mnt/user-data/uploads/opendata/data/matches"


def logloss(y, c):
    c = np.clip(c, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(c) + (1 - y) * np.log(1 - c)))


def brier(y, c):
    return float(np.mean((c - y) ** 2))


# parametri liberi con i loro limiti (spazio fisicamente plausibile)
FREE_G = {"t_r": (0.0, 1.5), "v_max": (3.0, 11.0), "sigma": (0.1, 1.5), "slack": (-1.0, 2.0)}
FREE_A = {"duel": (0.0, 1.0)}


def linked(c, th):
    lc = np.log(np.clip(c, EPS, 1 - EPS) / (1 - np.clip(c, EPS, 1 - EPS)))
    return 1 / (1 + np.exp(-(th["alpha"] + th["beta"] * lc)))


LINK = {"alpha": (-10.0, 10.0), "beta": (0.01, 5.0)}


def fit(S, y, base, free, mode, x0=None, restart=True):
    free = dict(free, **LINK)
    base = dict(base, alpha=base.get("alpha", 0.0), beta=base.get("beta", 1.0))
    if x0 is not None:
        x0 = list(x0) + [base["alpha"], base["beta"]]
    names = list(free)
    bounds = [free[n] for n in names]
    x0 = np.array([base[n] for n in names] if x0 is None else x0, float)

    def f(x):
        th = dict(base, **dict(zip(names, x)))
        return logloss(y, linked(F.cover(S, th, mode), th))

    r = minimize(f, x0, method="L-BFGS-B", bounds=bounds, options=dict(eps=1e-4, maxiter=300))
    if not restart:   # fold e bootstrap: partenza dalla stima completa
        return dict(base, **dict(zip(names, r.x))), r.fun, np.nan
    # secondo avvio da un punto diverso per escludere minimi locali
    x1 = np.array([(lo + hi) / 2 if n not in LINK else base[n] for n, (lo, hi) in zip(names, bounds)])
    r2 = minimize(f, x1, method="L-BFGS-B", bounds=bounds, options=dict(eps=1e-4, maxiter=300))
    best = r if r.fun <= r2.fun else r2
    return dict(base, **dict(zip(names, best.x))), best.fun, abs(r.fun - r2.fun)


def hessian_corr(S, y, th, names, mode, h=1e-3):
    """Hessiana numerica della log-verosimiglianza totale -> errori standard 'naive' e correlazioni."""
    n = len(y)
    x = np.array([th[k] for k in names])
    def f(v):
        t2 = dict(th, **dict(zip(names, v))); return n * logloss(y, linked(F.cover(S, t2, mode), t2))
    H = np.zeros((len(x), len(x)))
    for i in range(len(x)):
        for j in range(i, len(x)):
            e_i = np.eye(len(x))[i] * h; e_j = np.eye(len(x))[j] * h
            H[i, j] = H[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    return se, cov / np.outer(se, se), np.linalg.cond(H)


def main():
    t0 = time.time()
    pitch = {}
    z0 = np.load("/home/claude/aerial/pass_states.npz")
    for m in np.unique(z0["match_id"]):
        j = json.load(open(f"{DATA}/{m}/{m}_match.json"))
        pitch[m] = (float(j.get("pitch_length") or 105), float(j.get("pitch_width") or 68))
    S, z = F.load("/home/claude/aerial/pass_states.npz", pitch)
    y = z["y"].astype(float); aer = z["aerial"]; mid = z["match_id"]

    # --- 1. palla (misurata) ------------------------------------------------
    P = pd.read_csv("/home/claude/aerial/aerial_passes.csv")
    A = P[P.aerial & ~P.uncertain & (P.dist_land > 5) & (P.t_land > 0.2)]
    qa = smf.quantreg("t_land ~ dist_land", A).fit(q=0.5)
    base = dict(F.LITERATURE)
    base.update(kick=0.487, v_ball=16.07,                       # ball_model.py
                air_a=float(qa.params["Intercept"]), air_b=float(qa.params["dist_land"]))
    print(f"palla alta (mediana): t = {base['air_a']:.3f} + {base['air_b']:.4f} d   (n={len(A)})")

    g = ~aer
    Sg, yg = F.subset(S, g), y[g]
    Sa, ya = F.subset(S, aer), y[aer]
    lit = dict(F.LITERATURE)

    # --- 2. theta_terra su tutti i rasoterra ---------------------------------
    thg, ll, gap = fit(Sg, yg, base, FREE_G, "ground")
    print(f"\n[rasoterra n={g.sum()}] stima:", {k: round(thg[k], 3) for k in list(FREE_G) + list(LINK)},
          f"log-loss {ll:.4f}  (differenza tra i due avvii {gap:.1e})")
    names_g = list(FREE_G) + list(LINK)
    se, corr, cond = hessian_corr(Sg, yg, thg, names_g, "ground")
    print("   errori standard (hessiana, ipotesi di indipendenza):", dict(zip(names_g, se.round(3))), " numero di condizione", f"{cond:.1e}")
    print("   correlazioni tra stime:\n", pd.DataFrame(corr, index=names_g, columns=names_g).round(2))

    # --- 3. duel sui passaggi alti, theta_terra fisso -------------------------
    tha, lla, _ = fit(Sa, ya, thg, FREE_A, "air_race")
    print(f"\n[alti n={aer.sum()}] duel = {tha['duel']:.3f}  log-loss {lla:.4f}")

    # --- 4. validazione per partita (GroupKFold 5) ----------------------------
    # Per ogni fold: theta stimato sulle 16 partite di training; per OGNI variante (anche la
    # letteratura) il collegamento logistico C -> P(difesa vince) e' stimato sul training e
    # applicato alle 4 partite escluse. AUROC sulla C grezza, log-loss e Brier sulla C collegata.
    from sklearn.linear_model import LogisticRegression

    def lgt(c):
        c = np.clip(c, EPS, 1 - EPS); return np.log(c / (1 - c))

    variants = ["lit_ground", "lit_air_v1", "lit_min_v1", "fit_ground", "fit_air_race", "fit_min_race"]
    raw = {k: np.full(len(y), np.nan) for k in variants}
    cal = {k: np.full(len(y), np.nan) for k in variants}
    gkf = GroupKFold(5)
    rows = []
    for k, (tr, te) in enumerate(gkf.split(y, y, mid)):
        trg = tr[~aer[tr]]; tra = tr[aer[tr]]
        th_k, _, _ = fit(F.subset(S, trg), y[trg], base, FREE_G, "ground", x0=[thg[n] for n in FREE_G], restart=False)
        th_ka, _, _ = fit(F.subset(S, tra), y[tra], th_k, FREE_A, "air_race", x0=[tha["duel"]], restart=False)
        th_spec = dict(lit_ground=(lit, "ground"), lit_air_v1=(lit, "air_v1"), lit_min_v1=(lit, "min_v1"),
                       fit_ground=(th_k, "ground"), fit_air_race=(th_ka, "air_race"), fit_min_race=(th_ka, "min_race"))
        for name, (th, mode) in th_spec.items():
            c_tr, c_te = F.cover(F.subset(S, tr), th, mode), F.cover(F.subset(S, te), th, mode)
            raw[name][te] = c_te
            # collegamento separato per tipo di consegna osservato (frequenze di base diverse)
            for sel in (False, True):
                mtr, mte = aer[tr] == sel, aer[te] == sel
                lr = LogisticRegression(C=1e6).fit(lgt(c_tr[mtr])[:, None], y[tr][mtr])
                cal[name][te[mte]] = lr.predict_proba(lgt(c_te[mte])[:, None])[:, 1]
        rows.append(dict(fold=k, **{n: round(th_ka[n], 3) for n in list(FREE_G) + ["duel"]}))
        print("fold", k, rows[-1], flush=True)
    print("\nstime per fold (stabilita'):\n", pd.DataFrame(rows).to_string(index=False))

    def rep(name, m, cols):
        print(f"\n[{name}] n={m.sum()}  (fuori campione)")
        for c in cols:
            print(f"   {c:14s} AUROC {roc_auc_score(y[m], raw[c][m]):.3f}   log-loss {logloss(y[m], cal[c][m]):.4f}"
                  f"   Brier {brier(y[m], cal[c][m]):.4f}   C grezza media {raw[c][m].mean():.3f}")
    rep("rasoterra", ~aer, ["lit_ground", "fit_ground"])
    rep("alti", aer, variants)
    rep("tutti", np.ones(len(y), bool), ["lit_ground", "lit_min_v1", "fit_ground", "fit_min_race"])
    oof = {**{"raw_" + k: v for k, v in raw.items()}, **{"cal_" + k: v for k, v in cal.items()}}

    # --- 5. bootstrap per partita ----------------------------------------------
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    rng = np.random.default_rng(0)
    ms = np.unique(mid); bs = []
    for b in range(B):
        pick = rng.choice(ms, len(ms))
        idx = np.concatenate([np.where(mid == m)[0] for m in pick])
        ig, ia = idx[~aer[idx]], idx[aer[idx]]
        th_b, _, _ = fit(F.subset(S, ig), y[ig], base, FREE_G, "ground", x0=[thg[n] for n in FREE_G], restart=False)
        th_b, _, _ = fit(F.subset(S, ia), y[ia], th_b, FREE_A, "air_race", x0=[tha["duel"]], restart=False)
        bs.append({n: th_b[n] for n in list(FREE_G) + ["duel"]})
    bs = pd.DataFrame(bs)
    print(f"\nbootstrap per partita (B={B}): stima [IC 95%]")
    for n in bs.columns:
        print(f"   {n:6s} {tha[n]:.3f}  [{bs[n].quantile(.025):.3f}, {bs[n].quantile(.975):.3f}]")
    print("correlazioni bootstrap:\n", bs.corr().round(2))

    final = {k: float(v) for k, v in tha.items()}
    final.update(alpha_ground=float(thg['alpha']), beta_ground=float(thg['beta']), alpha_air=float(tha['alpha']), beta_air=float(tha['beta']))
    json.dump(dict(params=final, literature=lit, bootstrap=bs.to_dict(orient="list"), folds=rows),
              open("/home/claude/aerial/fitted_params.json", "w"), indent=2)
    pd.DataFrame(dict(match_id=mid, event_id=z["event_id"], aerial=aer, y=y, **oof)).to_csv(
        "/home/claude/aerial/fit_oof.csv", index=False)
    print(f"\nfatto in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
