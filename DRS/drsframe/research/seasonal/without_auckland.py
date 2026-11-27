"""Robustezza: i risultati principali senza le 7 partite di Auckland FC (team_id 4177).

Stesse funzioni di validazione della pipeline (drsframe.validate), applicate alla run v0.2
(attacks_ranked.csv, team_match_scores.csv) prima con tutte le 20 partite e poi con le 13
senza Auckland. Si tolgono le partite intere, non solo gli attacchi subiti da Auckland.
"""
import sys
import numpy as np
import pandas as pd
from drsframe import validate as V

RUN = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/run_ground"
AUCK = 4177
atk = pd.read_csv(f"{RUN}/attacks_ranked.csv", low_memory=False)
tm = pd.read_csv(f"{RUN}/team_match_scores.csv")
for c in ["targeted", "received", "lead_to_shot", "lead_to_goal"]:
    if atk[c].dtype == object:
        atk[c] = atk[c].astype(str).str.lower().eq("true")
auck_matches = set(tm[tm.def_team == AUCK].match_id)
print(f"partite di Auckland: {len(auck_matches)}")

rows = []
for label, keep in [("20 partite", lambda d: d), ("senza Auckland (13)", lambda d: d[~d.match_id.isin(auck_matches)])]:
    a, t = keep(atk), keep(tm)
    r = V.response_matters_test(a, "R_pre").set_index("event_type")
    ch = V.channel_test(a)
    _, lomo_sum = V.lomo_all(a)
    pick = lambda e, o, col: float(ch[(ch.event_type == e) & (ch.outcome == o)][col].iloc[0])
    lm = lambda tst, col: f"{int(lomo_sum[lomo_sum.test == tst][col].iloc[0])}/{int(lomo_sum[lomo_sum.test == tst]['matches'].iloc[0])}"
    sh = {m: V.split_half(t, m)["median"] for m in ["DRF", "DRF_opt", "DRF_car", "shots_conceded"]}
    rows.append({
        "campione": label, "partite": a.match_id.nunique(), "attacchi": len(a),
        "corsa→tiro OR (p)": f"{r.loc['off_ball_run', 'or_R_per_sd']:.3f} ({r.loc['off_ball_run', 'p_R']:.3f})",
        "possesso→tiro OR (p)": f"{r.loc['player_possession', 'or_R_per_sd']:.3f} ({r.loc['player_possession', 'p_R']:.3f})",
        "opzioni→tiro OR (p)": f"{pick('off_ball_run', 'lead_to_shot', 'or_opt'):.3f} ({pick('off_ball_run', 'lead_to_shot', 'p_opt'):.3f})",
        "portatore→perdita OR (p)": f"{pick('player_possession', 'loss', 'or_car'):.3f} ({pick('player_possession', 'loss', 'p_car'):.2g})",
        "LOMO corsa→tiro": lm("off_ball_run:lead_to_shot + R_pre", "improves_auroc"),
        "LOMO perdita": lm("player_possession:loss + R_car_pre", "improves_auroc"),
        **{f"split {k}": round(v, 2) for k, v in sh.items()},
    })
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).set_index("campione").T.to_string())
