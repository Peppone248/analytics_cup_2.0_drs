"""Verifica che fast_cover riproduca geometry._coverage_chunk (parametri della letteratura)."""
import json, numpy as np
import drsframe.geometry as G
from drsframe.config import Config
import fast_cover as F

pitch = {}
z0 = np.load('/home/claude/aerial/pass_states.npz')
for m in np.unique(z0['match_id']):
    j = json.load(open(f'/mnt/user-data/uploads/opendata/data/matches/{m}/{m}_match.json'))
    pitch[m] = (float(j.get('pitch_length') or 105), float(j.get('pitch_width') or 68))
S, z = F.load('/home/claude/aerial/pass_states.npz', pitch)
n = len(z['y']); k = np.arange(n)
mx = z['match_id']
out = {}
TH = dict(reaction_time=0.0, v_max=7.7, accel=3.0, sigma=0.2, reception_slack=0.5, kick_time=0.487, ball_speed=16.07, air_time_intercept=0.839, air_time_per_m=0.0457, air_duel=1.0)
th = dict(F.LITERATURE, t_r=0.0, v_max=7.7, accel=3.0, sigma=0.2, slack=0.5, kick=0.487, v_ball=16.07, air_a=0.839, air_b=0.0457, duel=1.0)
for m in np.unique(mx):
    r = np.where(mx == m)[0]
    A = z['A'][r]; D = z['D'][r]
    ids = lambda X: np.where(np.isnan(X[..., 0]), -1, np.arange(11)[None])
    zz = lambda sh, dt=np.float32: np.zeros(sh, dt)
    st = G.FrameState(match_id=int(m), pitch_length=pitch[m][0], pitch_width=pitch[m][1],
        frame=r, period=zz(len(r)), sign=np.ones(len(r), np.float32), att_team=zz(len(r)), def_team=zz(len(r)),
        phase_index=zz(len(r)), ip_phase=np.array(['']*len(r), object), oop_phase=np.array(['']*len(r), object),
        ball=z['ball'][r], ball_vel=zz((len(r),2)), A=A, Av=z['Av'][r], Aid=ids(A), Agk=zz((len(r),11),bool),
        D=D, Dv=z['Dv'][r], Did=ids(D), Dgk=zz((len(r),11),bool), carrier=-np.ones(len(r),int),
        Q=np.full_like(A, np.nan), p_int=zz((len(r),11,11)), cover=zz((len(r),11)), air_mode=zz((len(r),11),bool),
        p_carrier=zz((len(r),11)), press_carrier=zz(len(r)), mark=-np.ones((len(r),11),int), d_ball=zz((len(r),11)),
        d_mark=zz((len(r),11)), d_ideal=zz((len(r),11)), goal_side=zz((len(r),11)))
    for aer, cfgkw in [(False, {}), (True, dict(aerial_mode='v1')), ('race', dict(aerial_mode='race'))]:
        s2 = G.FrameState(**{f: (getattr(st, f).copy() if isinstance(getattr(st, f), np.ndarray) else getattr(st, f)) for f in st.__dataclass_fields__})
        G._coverage_chunk(s2, slice(0, len(r)), Config(aerial=bool(aer), **TH, **cfgkw))
        out.setdefault(aer, np.zeros(n))[r] = s2.cover[np.arange(len(r)), z['slot'][r]]
for aer, mode in [(False, 'ground'), (True, 'min_v1'), ('race', 'min_race')]:
    c = F.cover(S, th, mode)
    print(mode, 'max |differenza| =', float(np.abs(c - out[aer]).max()))
