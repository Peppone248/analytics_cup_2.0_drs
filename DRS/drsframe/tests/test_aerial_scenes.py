"""Scene costruite a mano per la copertura con passaggio alto.

Ogni scena ha una palla, un portatore, un bersaglio e una difesa. Si confronta la copertura
del bersaglio con la sola consegna rasoterra (cfg.aerial=False) e con min(rasoterra, alto).
"""
import numpy as np
import pytest

from drsframe.config import Config
from drsframe.geometry import NSLOT, FrameState, _coverage_chunk


def scene(ball, carrier, targets, defenders, target_vel=None, def_vel=None):
    """FrameState di un solo frame. Slot 0 = portatore, slot 1.. = bersagli."""
    A = np.full((1, NSLOT, 2), np.nan, np.float32)
    Av = np.zeros((1, NSLOT, 2), np.float32)
    D = np.full((1, NSLOT, 2), np.nan, np.float32)
    Dv = np.zeros((1, NSLOT, 2), np.float32)
    A[0, 0] = carrier
    for k, q in enumerate(targets, start=1):
        A[0, k] = q
        if target_vel is not None:
            Av[0, k] = target_vel[k - 1]
    for k, d in enumerate(defenders):
        D[0, k] = d
        if def_vel is not None:
            Dv[0, k] = def_vel[k]
    ids = lambda X: np.where(np.isnan(X[..., 0]), -1, np.arange(NSLOT)[None])
    z = lambda shape, dt=np.float32: np.zeros(shape, dt)
    return FrameState(
        match_id=0, pitch_length=105.0, pitch_width=68.0,
        frame=np.array([0]), period=np.array([1]), sign=np.ones(1, np.float32),
        att_team=np.array([1]), def_team=np.array([2]), phase_index=np.array([0]),
        ip_phase=np.array(["create"], object), oop_phase=np.array(["medium_block"], object),
        ball=np.array([[*ball, 0.0]], np.float32), ball_vel=z((1, 2)),
        A=A, Av=Av, Aid=ids(A), Agk=z((1, NSLOT), bool), D=D, Dv=Dv, Did=ids(D),
        Dgk=z((1, NSLOT), bool), carrier=np.array([0]),
        Q=np.full_like(A, np.nan), p_int=z((1, NSLOT, NSLOT)), cover=z((1, NSLOT)),
        air_mode=z((1, NSLOT), bool), p_carrier=z((1, NSLOT)), press_carrier=z(1),
        mark=np.full((1, NSLOT), -1), d_ball=z((1, NSLOT)), d_mark=z((1, NSLOT)),
        d_ideal=z((1, NSLOT)), goal_side=z((1, NSLOT)),
    )


def cover(st, aerial):
    cfg = Config(aerial=aerial)
    _coverage_chunk(st, slice(0, 1), cfg)
    return st.cover[0].copy(), st.air_mode[0].copy(), st.p_int[0].copy()


LINE = [(20, -15), (20, -5), (20, 5), (20, 15)]


def test_runner_behind_flat_line_is_open_with_aerial():
    """Il limite noto di v0.2: runner che attacca la profondita' alle spalle di una linea
    piatta. Rasoterra la linea taglia il passaggio; alto la palla scavalca la linea."""
    st = scene(ball=(0, 0), carrier=(0, 0), targets=[(24, 0)], defenders=LINE,
               target_vel=[(7, 0)], def_vel=[(0, 0)] * 4)
    c_ground, _, _ = cover(st, aerial=False)
    c_new, air, _ = cover(st, aerial=True)
    assert c_ground[1] > 0.95
    assert air[1]
    assert c_new[1] < 0.6


def test_short_pass_to_free_teammate_stays_ground():
    """Appoggio corto senza difensori vicini: rasoterra e' gia' la consegna migliore."""
    st = scene(ball=(0, 0), carrier=(0, 0), targets=[(8, 6)], defenders=[(30, 20), (30, -20)])
    c_ground, _, _ = cover(st, aerial=False)
    c_new, air, _ = cover(st, aerial=True)
    assert not air[1]
    assert c_new[1] == pytest.approx(c_ground[1])


def test_target_with_defender_on_him_stays_covered():
    """Bersaglio con il difensore attaccato: alto o rasoterra, e' coperto."""
    st = scene(ball=(0, 0), carrier=(0, 0), targets=[(25, 0)], defenders=[(26, 0.5)])
    c_new, _, _ = cover(st, aerial=True)
    assert c_new[1] > 0.9


def test_aerial_never_increases_coverage():
    """min(): aggiungere la consegna alta non puo' rendere un'opzione piu' coperta."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        tg = rng.uniform([-30, -30], [45, 30], (5, 2))
        df = rng.uniform([-30, -30], [50, 30], (10, 2))
        st = scene(ball=(0, 0), carrier=(0, 0), targets=list(tg), defenders=list(df),
                   target_vel=list(rng.normal(0, 3, (5, 2))), def_vel=list(rng.normal(0, 3, (10, 2))))
        c_ground, _, _ = cover(st, aerial=False)
        c_new, air, p = cover(st, aerial=True)
        assert np.all(c_new <= c_ground + 1e-6)
        # p_ij coerente con C_j (serve alla LOO in exposure.py)
        c_from_p = 1 - np.prod(1 - np.clip(p, 0, 0.999), axis=1)
        assert np.allclose(c_from_p, c_new, atol=1e-5)
