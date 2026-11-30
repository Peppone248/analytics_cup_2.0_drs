"""Selezione degli episodi su tutto il campionato: criterio e vincoli di varieta'."""
import numpy as np
import pandas as pd

from drsframe.highlights import pick_league_episodes


def _attacks(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(dict(
        match_id=rng.integers(1, 6, n), def_team=rng.integers(10, 14, n),
        frame_start=rng.integers(0, 50_000, n), R_win=rng.normal(0, 1, n), danger_w=rng.uniform(0, 1, n),
        critical=rng.random(n) < 0.3, has_reference=rng.random(n) < 0.5,
        event_type="off_ball_run", event_subtype=rng.choice(["behind", "cross_receiver", "support"], n),
        lead_to_shot=rng.random(n) < 0.1))


def test_limits_are_respected():
    e = pick_league_episodes(_attacks(), n=10, per_match=2, per_team=3, per_subtype=4)
    assert len(e) <= 10
    assert e.groupby("match_id").size().max() <= 2
    assert e.groupby("def_team").size().max() <= 3
    assert e.groupby("event_subtype").size().max() <= 4


def test_critical_first_and_outcome_not_used():
    a = _attacks()
    e = pick_league_episodes(a, n=5, per_match=99, per_team=99)
    assert e.critical.all()
    flipped = a.assign(lead_to_shot=~a.lead_to_shot)
    e2 = pick_league_episodes(flipped, n=5, per_match=99, per_team=99)
    assert list(e.index) == list(e2.index)      # l'esito non cambia la scelta
