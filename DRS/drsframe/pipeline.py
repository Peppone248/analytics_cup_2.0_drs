"""Pipeline end-to-end: tracking -> geometria -> esposizione -> atteso OOF -> eventi -> ranking -> validazione."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .build import build_dataset, team_names
from .config import Config
from .analogs import find_analogs, support_table
from .events import danger_zscore, event_response
from .expected import add_expected
from .rank import add_def_team, episode_ranking, team_league_table, team_match_scores
from . import validate as V


@dataclass
class Result:
    cfg: Config
    frames: pd.DataFrame
    defenders: pd.DataFrame
    attacks: pd.DataFrame
    team_match: pd.DataFrame
    league: pd.DataFrame
    expected_report: pd.DataFrame
    validation: dict = field(default_factory=dict)
    value_surface: object = None
    names: dict = field(default_factory=dict)

    def save(self, out: str | Path, frames_parquet: bool = True) -> None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        if frames_parquet:
            self.frames.to_parquet(out / "frames.parquet", index=False)
        self.attacks.to_csv(out / "attacks_ranked.csv", index=False)
        self.team_match.to_csv(out / "team_match_scores.csv", index=False)
        self.league.to_csv(out / "team_league_table.csv", index=False)
        self.expected_report.to_csv(out / "expected_model_folds.csv", index=False)
        with open(out / "value_surface.pkl", "wb") as f:
            pickle.dump(self.value_surface, f)
        v = {}
        for k, x in self.validation.items():
            if isinstance(x, pd.DataFrame):
                x.to_csv(out / f"validation_{k}.csv")
            elif isinstance(x, dict):
                v[k] = {kk: (vv.to_dict() if isinstance(vv, pd.DataFrame) else vv) for kk, vv in x.items()}
        (out / "validation.json").write_text(json.dumps(v, indent=2, default=float))
        (out / "config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2))


def run_pipeline(root: str | Path, cache_dir: str | Path, cfg: Config | None = None,
                 match_ids=None, validate: bool = True, verbose: bool = True) -> Result:
    cfg = cfg or Config()
    log = print if verbose else (lambda *a, **k: None)

    log("[1/5] geometria ed esposizione frame-by-frame")
    frames, defenders, atk, events, vs = build_dataset(root, cache_dir, cfg, match_ids, verbose=verbose)
    names = team_names(root, match_ids)

    log("[2/5] esposizione attesa dal contesto d'attacco (GroupKFold su match), totale e per canale")
    rep = add_expected(frames, cfg, verbose=verbose)

    log("[3/5] pericolosita' degli attacchi (z-score) e risposta difensiva")
    atk = danger_zscore(atk)
    atk = event_response(atk, frames, cfg)
    atk = event_response(atk, frames, cfg, anchor="start", pre_s=2.0, suffix="_pre")
    atk = add_def_team(atk, frames)
    atk = episode_ranking(atk)
    atk = find_analogs(atk, frames)   # migliore risposta osservata (analoghi in altre partite)
    atk["def_team_name"] = atk["def_team"].map(names)
    atk["att_team_name"] = atk["team_id"].map(names)

    log("[4/5] ranking interno alle partite")
    tm = team_match_scores(atk, frames, names)
    league = team_league_table(tm)

    res = Result(cfg=cfg, frames=frames, defenders=defenders, attacks=atk, team_match=tm,
                 league=league, expected_report=rep, value_surface=vs, names=names)
    if validate:
        log("[5/5] validazione")
        res.validation["shot"] = V.frame_shot_test(frames, events, cfg)
        res.validation["runs_open"] = V.run_open_test(atk)
        res.validation["response"] = pd.concat([V.response_matters_test(atk, "R_win"),
                                                V.response_matters_test(atk, "R_pre")])
        res.validation["channels"] = V.channel_test(atk)
        res.validation["lomo_per_match"], res.validation["lomo"] = V.lomo_all(atk)
        res.validation["analogs"] = V.analog_test(atk)
        res.validation["analog_support"] = support_table(atk)
        res.validation["split_half"] = pd.DataFrame([
            V.split_half(tm, m) for m in ("DRF", "DRF_opt", "DRF_car", "R_frame_mean", "X_mean",
                                          "n_attacks", "shots_conceded")
        ])
    return res
