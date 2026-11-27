"""Confronto drsframe solo rasoterra (aerial=False) contro min(rasoterra, alto) (aerial=True).

1. validazioni globali della pipeline (stesse tabelle del CHANGELOG);
2. test mirato sul punto debole: per subtype di corsa, quanto la liberta' del runner misurata
   da drsframe (att_open_max nella finestra) predice targeted / received (AUROC), con CI
   bootstrap per partita; e l'effetto della risposta sul tiro (OR per sd di R_pre).
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

G, A = sys.argv[1], sys.argv[2]   # cartelle dei due run
pd.set_option("display.width", 200)


def show(name):
    print(f"\n=== {name}")
    g = pd.read_csv(f"{G}/validation_{name}.csv", index_col=0)
    a = pd.read_csv(f"{A}/validation_{name}.csv", index_col=0)
    num = [c for c in g.columns if g[c].dtype.kind in "fi"]
    key = [c for c in g.columns if c not in num]
    out = g[key].copy()
    for c in num:
        out[c + "_terra"] = g[c].round(3)
        out[c + "_alto"] = a[c].round(3)
    print(out.to_string(index=False))


for n in ["response", "channels", "lomo", "split_half", "analogs", "analog_support", "runs_open"]:
    try:
        show(n)
    except FileNotFoundError:
        pass

ag = pd.read_csv(f"{G}/attacks_ranked.csv", low_memory=False)
aa = pd.read_csv(f"{A}/attacks_ranked.csv", low_memory=False)
cols = ["event_id", "match_id", "event_type", "event_subtype", "targeted", "received", "lead_to_shot",
        "danger_z", "att_open_max", "att_open_start", "R_pre", "R_win"]
m = ag[cols].merge(aa[["match_id", "event_id", "att_open_max", "att_open_start", "R_pre", "R_win"]],
                   on=["match_id", "event_id"], suffixes=("_terra", "_alto"))
assert len(m) == len(ag) == len(aa), (len(m), len(ag), len(aa))
runs = m[m.event_type == "off_ball_run"].copy()
for c in ["targeted", "received", "lead_to_shot"]:
    runs[c] = runs[c].astype(str).str.lower().eq("true").astype(int)


def auc_boot(s, y, col, n=500, seed=0):
    rng = np.random.default_rng(seed)
    ms = s.match_id.unique(); g = {k: d for k, d in s.groupby("match_id")}
    bs = []
    for _ in range(n):
        b = pd.concat([g[k] for k in rng.choice(ms, len(ms))])
        if b[y].nunique() == 2:
            bs.append(roc_auc_score(b[y], b[col + "_alto"]) - roc_auc_score(b[y], b[col + "_terra"]))
    return np.percentile(bs, [2.5, 97.5])


print("\n=== Liberta' del runner (att_open_max) -> targeted / received, per subtype")
groups = [("behind", ["behind"]), ("cross_receiver", ["cross_receiver"]),
          ("run_ahead_of_the_ball", ["run_ahead_of_the_ball"]),
          ("profondita' (behind + cross + run_ahead)", ["behind", "cross_receiver", "run_ahead_of_the_ball"]),
          ("costruzione (coming_short + dropping_off)", ["coming_short", "dropping_off"]),
          ("tutte", None)]
rows = []
for name, sub in groups:
    s = runs if sub is None else runs[runs.event_subtype.isin(sub)]
    s = s.dropna(subset=["att_open_max_terra", "att_open_max_alto"])
    for y in ["targeted", "received"]:
        a0 = roc_auc_score(s[y], s.att_open_max_terra); a1 = roc_auc_score(s[y], s.att_open_max_alto)
        ci = auc_boot(s, y, "att_open_max")
        rows.append(dict(gruppo=name, esito=y, n=len(s), auc_terra=round(a0, 3), auc_alto=round(a1, 3),
                         delta=round(a1 - a0, 3), ci=f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
                         open_medio_terra=round(s.att_open_max_terra.mean(), 2),
                         open_medio_alto=round(s.att_open_max_alto.mean(), 2)))
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== Risposta prima della corsa -> tiro, per gruppo (OR per +1 sd di R_pre, a parita' di pericolo)")
for name, sub in groups:
    s = runs if sub is None else runs[runs.event_subtype.isin(sub)]
    out = []
    for v in ["terra", "alto"]:
        d = s.dropna(subset=[f"R_pre_{v}", "danger_z"]).copy()
        d["r"] = d[f"R_pre_{v}"] / d[f"R_pre_{v}"].std()
        f = smf.logit("lead_to_shot ~ danger_z + r", d).fit(disp=0, cov_type="cluster",
                                                             cov_kwds={"groups": d.match_id})
        out.append(f"{v}: OR {np.exp(f.params.r):.3f} (p {f.pvalues.r:.3g})")
    print(f"{name:45s} n={len(s):5d}  " + "  |  ".join(out))
