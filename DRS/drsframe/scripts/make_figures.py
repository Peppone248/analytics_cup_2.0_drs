"""Figure di drsframe a partire dall'output di `drsframe run`.

    python DRS/drsframe/scripts/make_figures.py --out out/run

Scrive in <out>/figures/:
    fig1_league.png          DRF per squadra (shrinkage) con le singole partite
    fig2_response_effect.png effetto della risposta sul tiro
    fig3_load_response.png   carico subito contro risposta (DRF_opt) e con cosa correlano i tiri concessi
"""
import argparse
from pathlib import Path

import pandas as pd

from drsframe.figures import fig_league, fig_load_response, fig_response_effect
from drsframe.load import add_load


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="cartella di output di `drsframe run`")
    a = ap.parse_args(argv)
    out = Path(a.out)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    league = pd.read_csv(out / "team_league_table.csv")
    tm = pd.read_csv(out / "team_match_scores.csv")
    atk = pd.read_csv(out / "attacks_ranked.csv", low_memory=False)
    for c in ("targeted", "received", "lead_to_shot", "lead_to_goal"):
        if c in atk and atk[c].dtype == object:
            atk[c] = atk[c].astype(str).str.lower().eq("true")
    paths = [
        fig_league(league, tm, figs / "fig1_league.png"),
        fig_response_effect(atk, figs / "fig2_response_effect.png"),
        fig_load_response(add_load(tm), figs / "fig3_load_response.png"),
    ]
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
