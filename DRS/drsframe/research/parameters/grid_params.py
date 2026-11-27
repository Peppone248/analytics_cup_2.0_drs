"""Stima dei parametri della geometria su griglia, con selezione annidata per partita.

Perche' una griglia: la superficie di verosimiglianza ha piu' minimi locali (massimo sui punti
della linea, soglie) e l'ottimizzazione a gradiente numerico finiva in soluzioni peggiori dei
valori di partenza. La griglia copre lo spazio fisicamente plausibile e mostra quanto e' piatta.

Modello per l'esito (difesa tocca per prima):  logit P = alpha + beta * logit C(theta),
alpha, beta stimati per ogni theta (massima verosimiglianza, logistica senza penalita').

Selezione: GroupKFold 5 per partita. In ogni fold theta* = argmax verosimiglianza sul training
(16 partite); valutazione sulle 4 escluse con collegamento stimato sul training.
Stesso schema per la variante gara sui passaggi alti (duel in griglia, theta rasoterra fisso).
"""
import itertools, json, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import fast_cover as F

EPS = 1e-4
DATA = "/mnt/user-data/uploads/opendata/data/matches"


def lgt(c):
    c = np.clip(c, EPS, 1 - EPS); return np.log(c / (1 - c))


def link_fit(c, y):
    return LogisticRegression(C=1e6, max_iter=1000).fit(lgt(c)[:, None], y)


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def nested(C, y, groups, keys):
    """C: (n_comb, n). Ritorna previsioni fuori campione (grezze e collegate) e combinazioni scelte."""
    raw = np.full(len(y), np.nan); cal = np.full(len(y), np.nan); chosen = []
    for tr, te in GroupKFold(5).split(y, y, groups):
        scores = []
        for i in range(len(C)):
            lr = link_fit(C[i, tr], y[tr]); scores.append(ll(y[tr], lr.predict_proba(lgt(C[i, tr])[:, None])[:, 1]))
        b = int(np.argmin(scores)); chosen.append(keys[b])
        lr = link_fit(C[b, tr], y[tr])
        raw[te] = C[b, te]; cal[te] = lr.predict_proba(lgt(C[b, te])[:, None])[:, 1]
    return raw, cal, chosen


def oof_fixed(c, y, groups):
    cal = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(y, y, groups):
        cal[te] = link_fit(c[tr], y[tr]).predict_proba(lgt(c[te])[:, None])[:, 1]
    return cal


def main():
    pitch = {}
    z0 = np.load("/home/claude/aerial/pass_states.npz")
    for m in np.unique(z0["match_id"]):
        j = json.load(open(f"{DATA}/{m}/{m}_match.json"))
        pitch[m] = (float(j.get("pitch_length") or 105), float(j.get("pitch_width") or 68))
    S, z = F.load("/home/claude/aerial/pass_states.npz", pitch)
    y = z["y"].astype(float); aer = z["aerial"]; mid = z["match_id"]
    g = ~aer
    Sg, yg, mg = F.subset(S, g), y[g], mid[g]
    Sa, ya, ma = F.subset(S, aer), y[aer], mid[aer]

    # palla misurata sul tracking (regressioni mediane)
    base = dict(F.LITERATURE, kick=0.487, v_ball=16.07, air_a=0.839, air_b=0.0457)
    lit = dict(F.LITERATURE)

    grid = dict(t_r=[0.3, 0.5, 0.7, 0.9], v_max=[5.0, 6.0, 7.0, 7.7, 8.5],
                sigma=[0.3, 0.45, 0.6, 0.9], slack=[-0.5, 0.0, 0.5])
    if len(sys.argv) > 1:   # griglia passata da riga di comando (JSON), per allargarla oltre i bordi
        grid = json.loads(sys.argv[1])
    keys = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    fixed = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    base.update(fixed)
    print("parametri fissi:", fixed)
    Cg = np.stack([F.cover(Sg, dict(base, **k), "ground") for k in keys])
    print(f"griglia rasoterra: {len(keys)} combinazioni x {len(yg)} passaggi", flush=True)

    # superficie completa (tutti i dati) per l'identificabilita'
    surf = []
    for k, c in zip(keys, Cg):
        lr = link_fit(c, yg)
        surf.append(dict(**k, loglik=-ll(yg, lr.predict_proba(lgt(c)[:, None])[:, 1]) * len(yg),
                         auroc=roc_auc_score(yg, c)))
    surf = pd.DataFrame(surf); surf["dev"] = 2 * (surf.loglik.max() - surf.loglik)
    surf.to_csv("/home/claude/aerial/grid_surface.csv", index=False)
    best = surf.sort_values("loglik", ascending=False)
    print("\nmigliori 10 combinazioni (tutti i dati):\n", best.head(10).round(4).to_string(index=False))
    print("\nprofilo (miglior log-verosimiglianza per valore, gli altri liberi nella griglia):")
    for p in grid:
        pr = surf.groupby(p).agg(dev=("dev", "min"), auroc=("auroc", "max")).round(3)
        print(f"  {p}: " + "  ".join(f"{i}: dev {r.dev:.1f}" for i, r in pr.iterrows()))
    c_litm = F.cover(Sg, dict(base, t_r=0.7, v_max=7.0, sigma=0.45, slack=0.5), "ground")
    print("\nletteratura con palla misurata: AUROC", round(roc_auc_score(yg, c_litm), 4))

    # selezione annidata
    raw_g, cal_g, chosen_g = nested(Cg, yg, mg, keys)
    c_lit = F.cover(Sg, lit, "ground")
    cal_lit = oof_fixed(c_lit, yg, mg)
    print("\nscelte per fold (rasoterra):"); [print("  ", c) for c in chosen_g]
    print(f"\n[rasoterra, fuori campione] letteratura AUROC {roc_auc_score(yg, c_lit):.3f} log-loss {ll(yg, cal_lit):.4f}"
          f" | stimati AUROC {roc_auc_score(yg, raw_g):.3f} log-loss {ll(yg, cal_g):.4f}")

    th = dict(base, **best.iloc[0][list(grid)].to_dict())

    # passaggi alti: v1 (letteratura) contro gara con duel in griglia, theta rasoterra stimato
    duels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    dk = [dict(duel=d) for d in duels]
    Ca = np.stack([F.cover(Sa, dict(th, duel=d), "air_race") for d in duels])
    raw_a, cal_a, chosen_a = nested(Ca, ya, ma, dk)
    rows = []
    for name, c in [("v0.2 rasoterra (letteratura)", F.cover(Sa, lit, "ground")),
                    ("alto v1 (letteratura)", F.cover(Sa, lit, "air_v1")),
                    ("rasoterra, parametri stimati", F.cover(Sa, th, "ground")),
                    ("alto v1, parametri stimati", F.cover(Sa, th, "air_v1"))]:
        rows.append(dict(versione=name, auroc=roc_auc_score(ya, c), logloss=ll(ya, oof_fixed(c, ya, ma)), C_media=c.mean()))
    rows.append(dict(versione="gara, parametri stimati", auroc=roc_auc_score(ya, raw_a), logloss=ll(ya, cal_a), C_media=raw_a.mean()))
    print("\n[alti, fuori campione] duel scelto per fold:", [c["duel"] for c in chosen_a])
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    sa = []
    for d, c in zip(duels, Ca):
        lr = link_fit(c, ya); sa.append(dict(duel=d, dev=0.0, loglik=-ll(ya, lr.predict_proba(lgt(c)[:, None])[:, 1]) * len(ya), auroc=roc_auc_score(ya, c), C_media=c.mean()))
    sa = pd.DataFrame(sa); sa["dev"] = 2 * (sa.loglik.max() - sa.loglik)
    print("\nprofilo duel (tutti gli alti):\n", sa.round(3).to_string(index=False))
    th["duel"] = float(sa.loc[sa.loglik.idxmax(), "duel"])

    json.dump(dict(params=th, literature=lit, chosen_ground=chosen_g, chosen_duel=[c["duel"] for c in chosen_a]),
              open("/home/claude/aerial/grid_params.json", "w"), indent=2)
    print("\nparametri finali:", {k: th[k] for k in ["t_r", "v_max", "sigma", "slack", "kick", "v_ball", "air_a", "air_b", "duel"]})


if __name__ == "__main__":
    main()
