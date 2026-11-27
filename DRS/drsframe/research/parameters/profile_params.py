"""Profilo di verosimiglianza dei parametri fisici sui passaggi rasoterra.

Per ogni valore in griglia di un parametro, gli altri liberi (piu' il collegamento logistico)
sono ristimati. Si riporta la log-verosimiglianza profilo e il confronto con il massimo:
2*(l_max - l) ~ chi2(1) -> sotto 3.84 il valore non e' distinguibile dal migliore al 95%.
Con 12.587 osservazioni raggruppate in 20 partite la chi2 e' ottimistica: si guarda anche
l'AUROC fuori campione (GroupKFold per partita) per capire se la differenza conta.
"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import fast_cover as F
import fit_params as FP

DATA = FP.DATA
pitch = {}
z0 = np.load("/home/claude/aerial/pass_states.npz")
for m in np.unique(z0["match_id"]):
    j = json.load(open(f"{DATA}/{m}/{m}_match.json"))
    pitch[m] = (float(j.get("pitch_length") or 105), float(j.get("pitch_width") or 68))
S, z = F.load("/home/claude/aerial/pass_states.npz", pitch)
y = z["y"].astype(float); g = ~z["aerial"]; mid = z["match_id"][g]
Sg, yg = F.subset(S, g), y[g]
base = dict(F.LITERATURE, kick=0.487, v_ball=16.07)
N = len(yg)

def prof(par, grid, free):
    out = []
    for v in grid:
        fr = {k: b for k, b in free.items() if k != par}
        th, ll, _ = FP.fit(Sg, yg, dict(base, **{par: v}), fr, "ground", restart=False)
        # AUROC fuori campione con lo stesso vincolo
        oof = np.full(N, np.nan)
        for tr, te in GroupKFold(5).split(yg, yg, mid):
            tk, _, _ = FP.fit(F.subset(Sg, tr), yg[tr], th, fr, "ground", x0=[th[k] for k in fr], restart=False)
            oof[te] = F.cover(F.subset(Sg, te), tk, "ground")
        out.append(dict(param=par, value=v, loglik=-ll * N, auroc_oof=roc_auc_score(yg, oof),
                        **{k: round(th[k], 3) for k in fr}))
        print(out[-1], flush=True)
    d = pd.DataFrame(out); d["dev"] = 2 * (d.loglik.max() - d.loglik)
    return d

FREE = {"t_r": (0.0, 1.5), "v_max": (3.0, 11.0), "sigma": (0.1, 2.0), "slack": (-3.0, 2.0)}
res = pd.concat([
    prof("v_max", [5.0, 6.0, 7.0, 7.7, 8.5], FREE),
    prof("t_r", [0.3, 0.5, 0.7, 0.9], FREE),
    prof("slack", [-1.0, 0.0, 0.5], FREE),
])
res.to_csv("/home/claude/aerial/profile.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))
