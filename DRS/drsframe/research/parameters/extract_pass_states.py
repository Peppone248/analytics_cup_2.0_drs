"""Estrae, per ogni passaggio osservato, lo stato geometrico nel frame prima del calcio.

Salva un npz con le posizioni e velocita' orientate di attaccanti e difensori, la palla,
lo slot del bersaglio dichiarato e l'esito, cosi' la stima dei parametri puo' ricalcolare
la copertura del bersaglio migliaia di volte senza rileggere il tracking.
Esclusi: passaggi incerti (meno di 3 frame rilevati in volo) e fuorigioco (non contesi).
"""
import argparse
import numpy as np
import pandas as pd

import validate_aerial_coverage as V
from drsframe.io import load_match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--passes", required=True)
    ap.add_argument("--out", default="pass_states.npz")
    a = ap.parse_args()
    P = pd.read_csv(a.passes)
    P = P[~P.uncertain & (P.pass_outcome != "offside")]
    keys = ["A", "Av", "D", "Dv", "ball"]
    acc = {k: [] for k in keys}
    meta = []
    for mid, g in P.groupby("match_id"):
        md = load_match(a.data, mid)
        st = V.full_state_without_coverage(md)
        ev = md.events.set_index("event_id")
        pos = {f: i for i, f in enumerate(st.frame)}
        for r in g.itertuples():
            i = pos.get(r.frame_kick - 1, pos.get(r.frame_kick))
            if i is None or st.att_team[i] != r.team_id:
                continue
            hit = np.where(st.Aid[i] == ev.at[r.event_id, "player_targeted_id"])[0]
            if len(hit) == 0 or hit[0] == st.carrier[i]:
                continue
            for k in keys:
                acc[k].append(getattr(st, k)[i])
            meta.append(dict(match_id=mid, event_id=r.event_id, slot=hit[0], aerial=r.aerial,
                             y=int(r.def_first), outcome=r.pass_outcome))
        print("match", mid, len(meta), flush=True)
    m = pd.DataFrame(meta)
    np.savez_compressed(a.out, **{k: np.stack(v) for k, v in acc.items()},
                        slot=m.slot.to_numpy(), aerial=m.aerial.to_numpy(bool), y=m.y.to_numpy(),
                        match_id=m.match_id.to_numpy(), event_id=m.event_id.to_numpy(),
                        pitch=np.array([105.0, 68.0]))
    print("passaggi:", len(m), "alti:", int(m.aerial.sum()))


if __name__ == "__main__":
    main()
