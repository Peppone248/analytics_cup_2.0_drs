"""Video for coaching staff.

Same data as the analyst video (`render.py`), told the way a coach reads a match:

- **one measure, in words**: "space conceded" as a multiple of normal for that attack (X / X-hat).
  1 = what an average league defence concedes in the same situation;
- **two channels in the same language**: space left to the ball carrier (pressure) and open
  passing lanes (coverage);
- **only what matters on the pitch**: players away from the action are faded; matchups are dark
  links with the real distance; open passing lanes are red corridors with an arrow from the ball;
- **slow motion** on the action and a **freeze frame** at the moment of most space conceded, with
  at most three automatic sentences;
- at the end, when the data allow it, **how the team with the best observed response defended the
  same attack** (observed analogue, see analogs.py) and a side-by-side comparison card;
- for every episode a PNG freeze frame, ready for slides, and a CSV index.

Style: "coach's board" (see DESIGN.md). Flat green pitch, counters in the real kit colours (changed
only when they could be confused), one font family (IBM Plex Sans Condensed), one accent (red) for
space conceded. The pitch is in the attacking team's frame: attack goes left to right.
Default language: English.
"""
from __future__ import annotations

import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation, font_manager, patheffects  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle  # noqa: E402

from .build import get_state  # noqa: E402
from .config import Config  # noqa: E402
from .exposure import compute_exposure  # noqa: E402
from .io import load_match  # noqa: E402

# ---------------------------------------------------------------------------
# stile: vedi DESIGN.md (lavagna dell'allenatore). Nessun colore o font fuori da qui.
# ---------------------------------------------------------------------------

FRAME = "#D9DCD6"     # cornice
INK = "#1B1F1C"       # testo
INK2 = "#4F5752"      # testo secondario
TRACK = "#C4C8C1"     # binario di barre e curva
BOARD = "#3F7A4D"     # campo (lavagna)
LINES = "#EEF3EC"     # linee del campo
CHALK = "#F4F4EE"     # gesso: segni neutri sul campo
RED = "#D7263D"       # pennarello rosso: spazio concesso, l'unico accento
BETTER = "#2B6CB0"    # better than normal (off the pitch only); diverging pole opposite RED
NORMAL = "#7D847F"    # within normal: neutral midpoint of the diverging scale
GOOD, MID = BETTER, NORMAL   # old names
BG = FRAME
SPACE = RED
# retrocompatibilita' con chi importava i nomi vecchi
TXT, TXT2, BAD, WARN, HL, NEUTRAL, DEF, ATT = INK, INK2, RED, MID, INK, INK2, INK, CHALK

_FONT_DIR = Path(__file__).with_name("assets") / "fonts"
for _f in _FONT_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(str(_f))
_HAS_PLEX = any(_FONT_DIR.glob("IBMPlex*.ttf"))
COND = "IBM Plex Sans Condensed" if _HAS_PLEX else "DejaVu Sans"
SERIF = BODY = COND   # one family only: Regular for sentences, Medium for labels, SemiBold for titles
SKETCH = (0.6, 110.0, 2.0)         # tratto a mano: ampiezza, lunghezza d'onda, casualita'
CHALK_STROKE = [patheffects.withStroke(linewidth=4, foreground=BOARD)]   # alone nel colore del campo


def _t(fig_or_ax, x, y, s, size, color=INK, family=None, weight="regular", **kw):
    """Sentence text: IBM Plex Sans Condensed Regular."""
    return fig_or_ax.text(x, y, s, fontsize=size, color=color, fontfamily=family or COND,
                          fontweight=weight, **kw)


def _c(fig_or_ax, x, y, s, size, color=INK, weight="medium", **kw):
    """Testo condensato (etichette, valori, titoli)."""
    return _t(fig_or_ax, x, y, s, size, color=color, family=COND, weight=weight, **kw)


# type scale (frontend-design: one scale, ratio 1.25): 12 / 15 / 19 / 24 / 30 / 48 pt
XS, S, M, L, XL, XXL = 12, 15, 19, 24, 30, 48


def _outcome(fig, x_right, y, shot: bool, T: dict, size):
    """Outcome in ink with a small square marker: red when it ends in a shot, grey when not."""
    t = _c(fig, x_right, y, T["shot"] if shot else T["no_shot"], size, weight="semibold", va="center", ha="right")
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(fig.transFigure.inverted())
    h = bb.height * 0.62
    fig.add_artist(Rectangle((bb.x0 - 0.008 - h * 9 / 16, y - h / 2), h * 9 / 16, h, transform=fig.transFigure,
                             color=RED if shot else NORMAL, lw=0))
    return t


def _hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def team_kits(data_root, match_id: int) -> dict:
    """{team_id: (colore maglia, colore numero)} da match.json."""
    import json
    from .io import _match_dir
    d = _match_dir(Path(data_root), match_id)
    m = json.loads((d / f"{match_id}_match.json").read_text(encoding="utf-8"))
    out = {}
    for side in ("home", "away"):
        kit = m.get(f"{side}_team_kit") or {}
        out[int(m[f"{side}_team"]["id"])] = (kit.get("jersey_color") or "#FFFFFF", kit.get("number_color") or "#000000")
    return out


def _cdist(a, b) -> float:
    """Perceptual colour distance ("redmean" weighted RGB), 0-765."""
    a, b = _hex2rgb(a), _hex2rgb(b)
    rm = (a[0] + b[0]) / 2
    d = a - b
    return float(np.sqrt((2 + rm / 256) * d[0] ** 2 + 4 * d[1] ** 2 + (2 + (255 - rm) / 256) * d[2] ** 2))


# colours that already mean something on the pitch: a kit may never look like them
RESERVED = {"pitch": BOARD, "open lane": RED}
KIT_MIN = 150          # minimum distance kit-reserved and kit-kit
KIT_FALLBACK = ["#FFFFFF", "#1B1F1C", "#7FB8E6", "#F2C230", "#7A4FB0", "#F08A24"]


def _num_colour(jersey: str, number: str | None) -> str:
    if number and _cdist(jersey, number) >= KIT_MIN:
        return number
    return INK if _hex2rgb(jersey).mean() > 140 else "#FFFFFF"


def _kit_ok(c: str, other: str | None) -> bool:
    if any(_cdist(c, r) < KIT_MIN for r in RESERVED.values()):
        return False
    return other is None or _cdist(c, other) >= KIT_MIN


def pick_kits(kits: dict, def_team: int, att_team: int) -> tuple:
    """Defence and attack colours with no ambiguity: each kit keeps its real colour unless it looks
    like the pitch, the open-lane red or the other kit; then it takes the first clear fallback.
    The defence keeps its colour first."""
    d = kits.get(def_team, ("#1B1F1C", "#FFFFFF"))
    a = kits.get(att_team, ("#FFFFFF", "#1B1F1C"))
    a_real = a[0] if _kit_ok(a[0], None) else None
    dj = d[0] if _kit_ok(d[0], None) else next(c for c in KIT_FALLBACK if _kit_ok(c, a_real))
    aj = a[0] if _kit_ok(a[0], dj) else next(c for c in KIT_FALLBACK if _kit_ok(c, dj))
    return ((dj, _num_colour(dj, d[1] if dj == d[0] else None)),
            (aj, _num_colour(aj, a[1] if aj == a[0] else None)))


def fmt_ratio(r, lang="en") -> str:
    """Multiplo del normale in parole: '4 volte', 'piu' di 4 volte', '0,6 volte'."""
    if not np.isfinite(r):
        return "–"
    if lang == "it":
        if r >= 3.95:
            return "più di 4 volte"
        return f"{r:.1f}".replace(".", ",").replace(",0", "") + " volte"
    if r >= 3.95:
        return "over 4 times"
    return f"{r:.1f}".replace(".0", "") + " times"


TEXT = {
    "it": dict(
        lang="it", attack="attacca verso destra", defends="difende", vs="contro",
        run="corsa senza palla", poss="possesso palla al piede", of="di",
        space="Spazio concesso", normal="normale", the_normal="il normale",
        better="meglio del normale", inline="nella norma", worse="più del normale",
        carrier="Al portatore", lanes="Sulle linee di passaggio", of_avg="lo spazio di una difesa media",
        tick="La tacca nera è lo spazio normale.",
        key_lane="Linea di passaggio libera", key_pair="Chi segue chi, e a che distanza",
        key_dim="Giocatori lontani dall'azione", free_tag="libero",
        free="è libero", free_reason="nessuno arriva prima della palla", partly="è coperto solo in parte",
        follows="lo segue {name}, a {d:.0f}\u00a0m", not_gs="ma non tra lui e la porta",
        no_press="nessuno pressa il portatore", shot="Finisce con un tiro", no_shot="Nessun tiro",
        shot_short="Tiro",
        danger="Pericolo dell'attacco {lvl}, il {k}° della partita", d_high="alto", d_mid="medio", d_low="basso",
        timeline="Spazio concesso nel tempo (1 = normale)",
        ref_title="Come l'ha difeso {team}",
        ref_sub="Stesso tipo di attacco, posizioni simili, stesso pericolo atteso. {n} casi simili nel campionato.",
        compare="Stesso attacco, due risposte", ours="Nella partita", best="Miglior risposta osservata",
        shots_rate="Dopo attacchi simili si tira nel {p:.0f}% dei casi ({n} casi)",
        no_ref="Nessun riferimento affidabile: meno di 5 attacchi simili nel campionato",
        verdict="{team} ha concesso {r} lo spazio normale",
        legend_title="Come leggere il video",
        legend_1="Chi ha la palla attacca sempre verso destra.",
        legend_2="Spazio concesso 1 = quello che lascia una difesa media del campionato nella stessa situazione.",
        legend_3="Le pedine hanno i colori delle maglie; accanto al nome di ogni squadra c’è il suo colore.",
        clip="Episodio {k} di {n}", unmarked="nessuno lo segue", nearest="il più vicino è {name}, a {d:.0f}\u00a0m",
        seconds="secondi", ref_line="{team} ha concesso {r} lo spazio normale in un attacco simile",
        top_title="I {n} episodi più significativi",
        top_sub="Attacchi pericolosi difesi peggio di una difesa media nella stessa situazione, su {m} partite.",
    ),
    "en": dict(
        lang="en", attack="attacking to the right", defends="defending", vs="against",
        run="off-ball run", poss="ball carry", of="by",
        space="Space conceded", normal="normal", the_normal="normal",
        better="better than normal", inline="normal", worse="more than normal",
        carrier="To the ball carrier", lanes="On passing lanes", of_avg="the space of an average defence",
        tick="The black tick marks normal space.",
        key_lane="Open passing lane", key_pair="Who tracks whom, and how far away",
        key_dim="Players away from the action", free_tag="free",
        free="is free", free_reason="nobody gets there before the ball", partly="is only partly covered",
        follows="{name} tracks him, {d:.0f}\u00a0m away", not_gs="but not goal-side",
        no_press="nobody presses the ball carrier", shot="Ends in a shot", no_shot="No shot", shot_short="Shot",
        danger="{lvl}-danger attack, the {k}{o} most dangerous of the match", d_high="High", d_mid="Medium", d_low="Low",
        timeline="Space conceded over time (1 = normal)",
        ref_title="How {team} defended it",
        ref_sub="Same type of attack, similar shape, same expected danger. {n} similar cases in the league.",
        compare="Same attack, two responses", ours="In the match", best="Best observed response",
        shots_rate="Similar attacks end in a shot {p:.0f}% of the time ({n} cases)",
        no_ref="No reliable reference: fewer than 5 similar attacks in the league",
        verdict="{team} conceded {r} the normal space",
        legend_title="How to read the video",
        legend_1="The team on the ball always attacks to the right.",
        legend_2="Space conceded 1 = what an average league defence leaves in the same situation.",
        legend_3="Counters wear the kit colours; each team name sits next to its colour.",
        clip="Episode {k} of {n}", unmarked="nobody tracks him", nearest="the nearest is {name}, {d:.0f}\u00a0m away",
        seconds="seconds", ref_line="{team} conceded {r} the normal space on a similar attack",
        top_title="The {n} most telling episodes",
        top_sub="Dangerous attacks defended worse than an average defence in the same situation, across {m} matches.",
    ),
}


def _ord(k: int) -> str:
    return "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")


# ---------------------------------------------------------------------------
# dati di un episodio
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    st: object
    extra: dict
    players: pd.DataFrame
    event: pd.Series
    t0: int
    t1: int
    e0: int          # indice di inizio evento
    e1: int          # indice di fine evento
    t_freeze: int
    t_shot: int | None
    ratio: np.ndarray
    ratio_car: np.ndarray
    ratio_opt: np.ndarray
    def_name: str
    att_name: str
    def_kit: tuple = ("#1B1F1C", "#FFFFFF")
    att_kit: tuple = ("#FFFFFF", "#1B1F1C")


def _smooth(x, w):
    s = pd.Series(x).rolling(w, center=True, min_periods=1).mean()
    return s.to_numpy()


def _ratio(x, xh, floor, w):
    return np.clip(_smooth(x, w) / np.maximum(_smooth(xh, w), floor), 0, 4)


def _contiguous_window(st, t0: int, t1: int, e0: int, e1: int, max_gap_frames: int) -> tuple[int, int]:
    """Restringe [t0, t1] al tratto continuo che contiene l'evento [e0, e1].

    Lo FrameState contiene solo i frame validi (una squadra in possesso), quindi due indici
    vicini possono essere lontani nel tempo: dopo un tiro la palla esce, i frame di
    interruzione mancano e l'indice successivo e' gia' la ripresa del gioco. In piu' ogni
    frame e' orientato sulla squadra in possesso: se il possesso cambia, il campo si ribalta.
    La finestra si ferma al primo buco di tempo, cambio di possesso o cambio di tempo.
    """
    brk = ((np.diff(st.frame) > max_gap_frames)
           | (st.att_team[1:] != st.att_team[:-1])
           | (st.period[1:] != st.period[:-1]))      # brk[i]: interruzione fra i e i+1
    lo = e0
    while lo > t0 and not brk[lo - 1]:
        lo -= 1
    hi = e1
    while hi < t1 and not brk[hi]:
        hi += 1
    return lo, hi


def prepare_episode(res, data_root, cache_dir, event: pd.Series, pre_s=4.0, post_s=3.0,
                    max_len_s=22.0, after_shot_s=1.5, max_gap_s=0.5) -> Episode:
    cfg = res.cfg
    mid = int(event.match_id)
    st = get_state(data_root, mid, cfg, Path(cache_dir))
    md = load_match(data_root, mid, cache_dir=cache_dir)
    _, _, extra = compute_exposure(st, res.value_surface, cfg)
    fm = res.frames[res.frames["match_id"] == mid].set_index("frame").reindex(st.frame)
    e0 = int(np.searchsorted(st.frame, event.frame_start))
    e1 = int(np.searchsorted(st.frame, event.frame_end, side="right") - 1)
    t0 = int(np.searchsorted(st.frame, event.frame_start - pre_s * cfg.fps))
    t1 = int(np.searchsorted(st.frame, event.frame_end + post_s * cfg.fps, side="right") - 1)
    t1 = min(t1, t0 + int(max_len_s * cfg.fps))
    e1 = max(min(e1, t1), e0)
    t0, t1 = _contiguous_window(st, t0, t1, e0, e1, int(max_gap_s * cfg.fps))
    w = int(cfg.fps)
    fr = res.frames
    floor = float(fr["Xhat"].quantile(0.25))
    ratio = _ratio(fm["X"].to_numpy(float), fm["Xhat"].to_numpy(float), floor, w)
    ratio_car = _ratio(fm["X_car"].to_numpy(float), fm["Xhat_car"].to_numpy(float),
                       float(fr["Xhat_car"].quantile(0.25)), w) if "Xhat_car" in fm else ratio * np.nan
    ratio_opt = _ratio(fm["X_opt"].to_numpy(float), fm["Xhat_opt"].to_numpy(float),
                       float(fr["Xhat_opt"].quantile(0.25)), w) if "Xhat_opt" in fm else ratio * np.nan
    xs = _smooth(fm["X"].to_numpy(float), w)
    t_freeze = e0 + int(np.nanargmax(xs[e0:e1 + 1])) if e1 >= e0 else e0
    # tiro della squadra in possesso nella finestra
    a = res.attacks
    shots = a[(a.match_id == mid) & (a.event_type == "player_possession") & (a.end_type == "shot")
              & (a.team_id == event.team_id)]
    shots = shots[(shots.frame_end >= st.frame[t0]) & (shots.frame_end <= st.frame[t1])]
    t_shot = int(np.searchsorted(st.frame, shots.frame_end.iloc[0])) if len(shots) else None
    if t_shot is not None:  # la clip finisce poco dopo il tiro, non sulla ripresa del gioco
        t1 = max(min(t1, t_shot + int(after_shot_s * cfg.fps)), e1)
    return Episode(st=st, extra=extra, players=md.players, event=event, t0=t0, t1=t1, e0=e0, e1=e1,
                   t_freeze=t_freeze, t_shot=t_shot, ratio=ratio, ratio_car=ratio_car, ratio_opt=ratio_opt,
                   def_name=res.names.get(int(event.def_team), str(event.def_team)),
                   att_name=res.names.get(int(event.team_id), str(event.team_id)),
                   **dict(zip(("def_kit", "att_kit"),
                              pick_kits(team_kits(data_root, mid), int(event.def_team), int(event.team_id)))))




# ---------------------------------------------------------------------------
# lettura automatica in frasi
# ---------------------------------------------------------------------------

def _pname(players, pid):
    pl = players.drop_duplicates("id").set_index("id")
    if pid not in pl.index:
        return f"#{pid}"
    n = pl.at[pid, "number"]
    num = "" if n is None or (isinstance(n, float) and np.isnan(n)) else f"#{int(n)}\u00a0"
    return f"{num}{pl.at[pid, 'short_name']}".replace(" ", "\u00a0")   # il nome non va mai a capo


def _sentence(s: str) -> str:
    return s[:1].upper() + s[1:] + ("" if s.endswith(".") else ".")


def callouts(ep: Episode, T: dict, t: int | None = None) -> list[dict]:
    """Al massimo tre frasi sul fermo immagine, ciascuna legata al punto del campo a cui si riferisce."""
    st, ex = ep.st, ep.extra
    t = ep.t_freeze if t is None else t
    out = []
    xo = ex["x_opt"][t]
    if xo.max() > 0.003:
        j = int(xo.argmax())
        pid = int(st.Aid[t, j])
        why = T["free_reason"] if st.cover[t, j] < 0.3 else ""
        txt = f"{_pname(ep.players, pid)} {T['free'] if why else T['partly']}" + (f": {why}" if why else "")
        out.append(dict(xy=st.A[t, j], text=_sentence(txt), color=SPACE, kind="free"))
    pid = int(ep.event.player_id)
    slot = np.where(st.Aid[t] == pid)[0]
    if len(slot):
        s = slot[0]
        mk = np.where(st.mark[t] == s)[0]
        if len(mk):
            d = mk[0]
            dist = float(st.d_mark[t, d])
            gs = st.goal_side[t, d] >= 0.5
            col = GOOD if (dist < 3 and gs) else (MID if dist < 6 else SPACE)
            txt = f"{_pname(ep.players, pid)}: " + T["follows"].format(name=_pname(ep.players, int(st.Did[t, d])), d=dist)
            txt += "" if gs else f", {T['not_gs']}"
            out.append(dict(xy=st.D[t, d], text=_sentence(txt), color=col, kind="marker"))
        else:
            dd = np.linalg.norm(st.D[t] - st.A[t, s], axis=1)
            dd = np.where((st.Did[t] >= 0) & ~st.Dgk[t] & np.isfinite(dd), dd, np.inf)
            d = int(dd.argmin())
            txt = (f"{_pname(ep.players, pid)}: {T['unmarked']}. "
                   + _sentence(T["nearest"].format(name=_pname(ep.players, int(st.Did[t, d])), d=dd[d])))
            out.insert(0, dict(xy=st.A[t, s], text=txt, color=SPACE, kind="unmarked"))
    if len(out) >= 2 and out[0].get("kind") == "unmarked" and np.allclose(out[0]["xy"], out[1]["xy"]):
        out.pop(1)  # stesso giocatore: "nessuno lo segue" dice gia' tutto
    c = st.carrier[t]
    if c >= 0 and st.press_carrier[t] < 0.3:
        out.append(dict(xy=st.A[t, c], text=_sentence(T["no_press"]), color=MID, kind="press"))
    return out[:3]


def _level(r, T):
    if not np.isfinite(r):
        return "–", INK2
    if r < 0.8:
        return T["better"], BETTER
    if r <= 1.25:
        return T["inline"], NORMAL
    return T["worse"], SPACE


# ---------------------------------------------------------------------------
# disegno
# ---------------------------------------------------------------------------

def draw_board(ax, L=105.0, W=68.0):
    """Campo come lavagna tattica: verde piatto, linee bianche sottili, nessuna striscia."""
    lw = 1.5
    ax.set_facecolor(FRAME)
    ax.add_patch(Rectangle((-L / 2 - 3, -W / 2 - 3), L + 6, W + 6, color=BOARD, zorder=0, lw=0))
    kw = dict(fill=False, ec=LINES, lw=lw, zorder=1)
    ax.add_patch(Rectangle((-L / 2, -W / 2), L, W, **kw))
    ax.plot([0, 0], [-W / 2, W / 2], c=LINES, lw=lw, zorder=1)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    ax.add_patch(Circle((0, 0), 0.4, color=LINES, zorder=1))
    for s in (-1, 1):
        x0 = s * L / 2
        ax.add_patch(Rectangle((x0 - 16.5 if s > 0 else x0, -20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((x0 - 5.5 if s > 0 else x0, -9.16), 5.5, 18.32, **kw))
        ax.add_patch(Rectangle((x0 if s > 0 else x0 - 2, -3.66), 2, 7.32, **kw))
        ax.add_patch(Circle((x0 - s * 11, 0), 0.4, color=LINES, zorder=1))
        ax.add_patch(Arc((x0 - s * 11, 0), 18.3, 18.3, theta1=127 if s > 0 else -53,
                         theta2=233 if s > 0 else 53, ec=LINES, lw=lw, zorder=1))
    ax.set_xlim(-L / 2 - 3, L / 2 + 3)
    ax.set_ylim(-W / 2 - 3, W / 2 + 3)
    ax.set_aspect("equal")
    ax.axis("off")


draw_pitch_light = draw_board   # nome precedente


def _hand(artist):
    """Tratto a mano libera (pennarello) per i segni sul campo."""
    artist.set_sketch_params(*SKETCH)
    return artist


def _bar(ax, r, color, height=0.6):
    """Barra piatta 0-4, angoli vivi, tacca scura sul normale (1)."""
    ax.clear()
    ax.set_xlim(0, 4); ax.set_ylim(0, 1); ax.axis("off")
    y = 0.5 - height / 2
    ax.add_patch(Rectangle((0, y), 4, height, color=TRACK, lw=0))
    rr = min(r, 4) if np.isfinite(r) else 0
    if rr > 0.02:
        ax.add_patch(Rectangle((0, y), rr, height, color=color, lw=0))
    ax.plot([1, 1], [y - 0.18, y + height + 0.18], color=INK, lw=1.5)


def _swatch(fig, x, y, kit, r=0.0075):
    """Pedina-campione accanto al nome della squadra (coordinate della figura, 16:9)."""
    from matplotlib.patches import Ellipse
    fig.add_artist(Ellipse((x, y), 2 * r * 9 / 16, 2 * r, transform=fig.transFigure, fc=kit[0], ec=INK, lw=1))


def _team_line(fig, x_right, y, name, kit, size=15):
    """Nome squadra allineato a destra con la sua pedina-campione a sinistra del nome."""
    t = _c(fig, x_right, y, name, size, va="center", ha="right")
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(fig.transFigure.inverted())
    _swatch(fig, bb.x0 - 0.012, y, kit)


def _team_pair(fig, x, y, d_name, d_kit, a_name, a_kit, size=24, vs="against"):
    """Nome difesa (grande) con pedina, poi 'contro' e attacco con pedina, allineati a sinistra."""
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    _swatch(fig, x + 0.006, y, d_kit, r=0.009)
    t1 = _c(fig, x + 0.016, y, d_name, size, weight="semibold", va="center")
    fig.canvas.draw()
    x1 = t1.get_window_extent().transformed(inv).x1
    t2 = _t(fig, x1 + 0.010, y, vs, S, color=INK2, va="center")
    fig.canvas.draw()
    x2 = t2.get_window_extent().transformed(inv).x1
    _swatch(fig, x2 + 0.012, y, a_kit)
    _c(fig, x2 + 0.020, y, a_name, S, color=INK2, va="center")


# --- scena: cosa conta in un fotogramma -------------------------------------------------------

def focus(ep: Episode, t: int) -> dict:
    """Chi conta nel fotogramma t: portatore, protagonista, le due opzioni piu' scoperte, i loro marcatori."""
    st, xo = ep.st, ep.extra["x_opt"][t]
    aok, dok = st.Aid[t] >= 0, st.Did[t] >= 0
    c = int(st.carrier[t]) if st.carrier[t] >= 0 else -1
    if c < 0 and aok.any():
        dd = np.where(aok, np.linalg.norm(st.A[t] - st.ball[t, :2], axis=1), np.inf)
        c = int(dd.argmin())
    sl = np.where(st.Aid[t] == int(ep.event.player_id))[0]
    s = int(sl[0]) if len(sl) else -1
    opts = [int(j) for j in np.argsort(-xo) if aok[j] and j != c and xo[j] > 0.003][:2]
    att = [a for a in dict.fromkeys([c, s] + opts) if a >= 0]
    pairs = {}
    for a in att:
        mk = [d for d in np.where(st.mark[t] == a)[0] if dok[d]]
        if mk:
            d = int(min(mk, key=lambda q: st.d_mark[t, q]))
            pairs[a] = (d, float(st.d_mark[t, d]))
    return dict(c=c, s=s, opts=opts, att=att, pairs=pairs, deff=sorted({d for d, _ in pairs.values()}))


def _spread(P: np.ndarray, ok: np.ndarray, min_d: float = 2.3, iters: int = 6) -> np.ndarray:
    """Allontana di quel poco che basta le pedine sovrapposte (solo disegno; le distanze scritte sono vere)."""
    Q = P.copy()
    idx = np.where(ok)[0]
    for _ in range(iters):
        moved = False
        for a_ in range(len(idx)):
            for b_ in range(a_ + 1, len(idx)):
                i, j = idx[a_], idx[b_]
                v = Q[j] - Q[i]
                d = float(np.hypot(*v))
                if d < min_d:
                    u = v / d if d > 1e-6 else np.array([0.0, 1.0])
                    k = (min_d - d) / 2
                    Q[i] -= u * k; Q[j] += u * k
                    moved = True
        if not moved:
            break
    return Q


def view_box(ep: Episode, ax, t_from: int, t_to: int, pad: float = 9.0, min_w: float = 48.0):
    """Inquadratura fissa sulla zona dell'azione (stessa per tutta la clip), nel rapporto dell'asse."""
    st = ep.st
    pts = []
    for t in range(t_from, t_to + 1, 2):
        F = focus(ep, t)
        pts += [st.A[t, a] for a in F["att"]] + [st.D[t, d] for d in F["deff"]] + [st.ball[t, :2]]
    P = np.array([p for p in pts if np.all(np.isfinite(p))])
    x0, y0 = P.min(0) - pad
    x1, y1 = P.max(0) + pad
    fw, fh = ax.figure.get_size_inches()
    bb = ax.get_position()
    asp = (bb.width * fw) / (bb.height * fh)
    w = max(x1 - x0, (y1 - y0) * asp, min_w)
    h = w / asp
    L, Wd = st.pitch_length / 2 + 3, st.pitch_width / 2 + 3
    if h > 2 * Wd:
        h = 2 * Wd; w = h * asp
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cx = float(np.clip(cx, -L + w / 2, L - w / 2)) if w < 2 * L else 0.0
    cy = float(np.clip(cy, -Wd + h / 2, Wd - h / 2))
    ax.set_xlim(cx - w / 2, cx + w / 2)
    ax.set_ylim(cy - h / 2, cy + h / 2)
    return cx


def draw_scene(ax, ep: Episode, t: int, T: dict, numd: dict | None = None, trails: bool = True,
               label: bool = True) -> list:
    """Disegna il fotogramma t in tre strati: contesto sbiadito, accoppiamenti, linee di passaggio libere."""
    from matplotlib.patches import FancyArrowPatch, Polygon
    st, cfg_fps = ep.st, None
    out = []
    F = focus(ep, t)
    A, D = st.A[t], st.D[t]
    aok, dok = st.Aid[t] >= 0, st.Did[t] >= 0
    P = _spread(np.vstack([A, D]), np.concatenate([aok, dok]))
    PA, PD = P[:11], P[11:]
    b = st.ball[t, :2]
    fa = np.zeros(11, bool); fa[F["att"]] = True
    fd = np.zeros(11, bool); fd[F["deff"]] = True
    dimA, dimD = aok & ~fa, dok & ~fd
    # 1. contesto
    for msk, Pm, kit in ((dimA, PA, ep.att_kit), (dimD, PD, ep.def_kit)):
        if msk.any():
            out.append(ax.scatter(*Pm[msk].T, s=110, c=kit[0], ec=INK, lw=0.6, alpha=0.55, zorder=3))
    # 2. linee di passaggio libere (dalla palla all'opzione)
    for j in F["opts"]:
        v = PA[j] - b
        n = np.hypot(*v)
        if n < 1.5:
            continue
        u = v / n; w = np.array([-u[1], u[0]]) * 1.3
        out.append(ax.add_patch(Polygon([b + w * 0.4, PA[j] + w, PA[j] - w, b - w * 0.4], closed=True,
                                        fc=CHALK, ec="none", alpha=0.16, zorder=2)))
        out.append(ax.add_patch(FancyArrowPatch(b, PA[j], arrowstyle="-|>", mutation_scale=22, lw=3.0,
                                                color=RED, shrinkA=6, shrinkB=15, zorder=4,
                                                path_effects=[patheffects.withStroke(linewidth=6, foreground=CHALK),
                                                              patheffects.Normal()])))
    # 3. accoppiamenti
    for a, (d, dist) in F["pairs"].items():
        out += ax.plot([PA[a][0], PD[d][0]], [PA[a][1], PD[d][1]], color=INK, lw=3.2, zorder=4,
                       solid_capstyle="round")
        m = (PA[a] + PD[d]) / 2
        v = PD[d] - PA[a]
        ln = float(np.hypot(*v))
        off = (0, 0) if ln >= 6 else tuple(np.array([-v[1], v[0]]) / max(ln, 1e-6) * 22)  # legame corto: a lato
        out.append(ax.annotate(f"{dist:.0f} m", xy=m, xytext=off, textcoords="offset points", fontsize=S,
                               fontfamily=COND, fontweight="semibold", color=CHALK, ha="center", va="center",
                               zorder=8, path_effects=[patheffects.withStroke(linewidth=4, foreground=INK)]))
    # giocatori in primo piano
    for msk, Pm, kit, ids in ((fa & aok, PA, ep.att_kit, st.Aid[t]), (fd & dok, PD, ep.def_kit, st.Did[t])):
        if not msk.any():
            continue
        out.append(ax.scatter(*Pm[msk].T, s=320, c=kit[0], ec=INK, lw=1.2, zorder=5))
        if numd is not None:
            for j in np.where(msk)[0]:
                n_ = numd.get(int(ids[j]))
                if n_ is not None and not (isinstance(n_, float) and np.isnan(n_)):
                    out.append(ax.text(*Pm[j], str(int(n_)), fontsize=10, ha="center", va="center",
                                       color=kit[1], fontfamily=COND, fontweight="semibold", zorder=7.5))
    # opzioni libere: etichetta
    for j in F["opts"]:
        if j not in F["pairs"] or st.cover[t, j] < 0.3:
            out.append(ax.annotate(T["free_tag"], xy=PA[j], xytext=(0, -17), textcoords="offset points",
                                   fontsize=S, fontfamily=COND, fontweight="semibold", color=CHALK, ha="center",
                                   va="top", zorder=8,
                                   path_effects=[patheffects.withStroke(linewidth=4, foreground=RED)]))
    out.append(ax.scatter([b[0]], [b[1]], s=60, c="white", ec=INK, lw=1.2, zorder=7))
    # protagonista
    s = F["s"]
    if s >= 0:
        out.append(_hand(ax.scatter([PA[s][0]], [PA[s][1]], s=1000, facecolors="none", edgecolors=CHALK,
                                    linewidths=2.6, zorder=6)))
        if label:
            out.append(ax.annotate(_pname(ep.players, int(st.Aid[t, s])), xy=PA[s], xytext=(-20, 20),
                                   textcoords="offset points", fontsize=M, fontfamily=COND,
                                   fontweight="semibold", color=CHALK, ha="right", va="bottom", zorder=8,
                                   path_effects=CHALK_STROKE))
    return out


def scene_key(fig, x, y, T, size=15):
    """Legenda dei tre segni, in coordinate della figura."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse, FancyArrowPatch
    dy = 0.036
    fig.add_artist(FancyArrowPatch((x, y), (x + 0.03, y), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=14, lw=2.4, color=RED))
    _t(fig, x + 0.04, y, T["key_lane"], size, color=INK2, va="center")
    y -= dy
    fig.add_artist(Line2D([x, x + 0.03], [y, y], transform=fig.transFigure, color=INK, lw=3.2,
                          solid_capstyle="round"))
    _t(fig, x + 0.04, y, T["key_pair"], size, color=INK2, va="center")
    y -= dy
    fig.add_artist(Ellipse((x + 0.015, y), 0.009 * 9 / 16 * 1.6, 0.009 * 1.6, transform=fig.transFigure,
                           fc=INK2, ec=INK, lw=0.6, alpha=0.55))
    _t(fig, x + 0.04, y, T["key_dim"], size, color=INK2, va="center")


def _players(ax, size=300):
    return (ax.scatter([], [], s=size, ec=INK, lw=1.0, zorder=5),
            ax.scatter([], [], s=size, ec=INK, lw=1.0, zorder=5))


def render_clip(ep: Episode, out_path: Path, T: dict, cfg: Config, header: str, subheader: str,
                slow: int = 2, freeze_s: float = 3.0, keyframe: Path | None = None) -> Path:
    st, ex = ep.st, ep.extra
    lang = T["lang"]
    sched = []
    for t in range(ep.t0, ep.t1 + 1):
        rep = slow if ep.e0 <= t <= ep.e1 else 1
        sched += [(t, False)] * rep
        if t == ep.t_freeze:
            sched += [(t, True)] * int(freeze_s * cfg.video_fps)
    fig = plt.figure(figsize=(16, 9), facecolor=FRAME, dpi=120)
    ax = fig.add_axes([0.012, 0.165, 0.70, 0.715])
    draw_board(ax, st.pitch_length, st.pitch_width)
    X0, X1 = 0.735, 0.985
    b_main = fig.add_axes([X0, 0.655, X1 - X0, 0.04])
    b_car = fig.add_axes([X0, 0.535, X1 - X0, 0.028])
    b_opt = fig.add_axes([X0, 0.435, X1 - X0, 0.028])
    tl = fig.add_axes([0.045, 0.045, 0.93, 0.075], facecolor=FRAME)

    # intestazione
    _c(fig, 0.014, 0.972, header, 30, weight="semibold", va="top")
    _t(fig, 0.014, 0.921, subheader, M, color=INK2, va="top")
    shot = bool(ep.event.lead_to_shot)
    _outcome(fig, 0.988, 0.952, shot, T, XL)
    _team_line(fig, 0.988, 0.903, ep.def_name, ep.def_kit)
    _team_line(fig, 0.988, 0.873, ep.att_name, ep.att_kit)
    ax.annotate("", xy=(0.985, 0.03), xytext=(0.90, 0.03), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=CHALK, lw=1.4), zorder=9)
    _t(ax, 0.89, 0.03, T["attack"], S, color=CHALK, ha="right", va="center", zorder=9,
       transform=ax.transAxes, path_effects=CHALK_STROKE)
    vcx = view_box(ep, ax, ep.t0, ep.t1)

    # colonna destra
    _c(fig, X0, 0.83, T["space"], M, color=INK2, va="top")
    big = _c(fig, X0, 0.80, "", XXL, weight="semibold", va="top")
    _t(fig, X0, 0.722, T["of_avg"], S, color=INK2, va="top")
    _c(fig, X0, 0.575, T["carrier"], M, va="bottom")
    v_car = _c(fig, X1, 0.575, "", M, weight="semibold", va="bottom", ha="right")
    _c(fig, X0, 0.475, T["lanes"], M, va="bottom")
    v_opt = _c(fig, X1, 0.475, "", M, weight="semibold", va="bottom", ha="right")
    _t(fig, X0, 0.412, T["tick"], XS, color=INK2, va="top")
    dz = float(ep.event.danger_z)
    dl = T["d_high"] if dz > 1 else (T["d_mid"] if dz > 0 else T["d_low"])
    scene_key(fig, X0, 0.24, T)
    _t(fig, X0, 0.345, textwrap.fill(T["danger"].format(lvl=dl, k=int(ep.event.rank_danger_in_match),
                                                       o=_ord(int(ep.event.rank_danger_in_match))), 34),
       15, color=INK2, va="top", linespacing=1.3)

    # curva nel tempo
    tt = (st.frame[ep.t0:ep.t1 + 1] - st.frame[ep.t0]) / cfg.fps
    rr = ep.ratio[ep.t0:ep.t1 + 1]
    es = (st.frame[ep.e0] - st.frame[ep.t0]) / cfg.fps
    ee = (st.frame[ep.e1] - st.frame[ep.t0]) / cfg.fps
    tl.axvspan(es, ee, color=TRACK, lw=0, zorder=0)
    tl.axhline(1, color=INK2, lw=1, zorder=1)
    tl.fill_between(tt, 1, rr, where=rr > 1, color=RED, alpha=0.22, lw=0, zorder=1)
    tl.fill_between(tt, 1, rr, where=rr < 1, color=BETTER, alpha=0.22, lw=0, zorder=1)
    tl.plot(tt, rr, color=INK, lw=1.8, zorder=2)
    if ep.t_shot is not None:
        ts = (st.frame[ep.t_shot] - st.frame[ep.t0]) / cfg.fps
        tl.axvline(ts, color=RED, lw=2, zorder=3)
        _c(tl, ts, 4.25, f" {T['shot_short']}", XS, color=INK, weight="semibold", va="top")
    cursor = tl.axvline(0, color=INK, lw=1.2, alpha=0.7, zorder=3)
    tl.set_xlim(tt[0], tt[-1]); tl.set_ylim(0, 4.3)
    tl.set_yticks([1, 4]); tl.set_yticklabels(["1", "4"])
    tl.tick_params(colors=INK2, labelsize=XS, length=0)
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    tl.xaxis.set_major_locator(MaxNLocator(integer=True))
    tl.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
    for lab in tl.get_xticklabels() + tl.get_yticklabels():
        lab.set_fontfamily(COND); lab.set_fontweight("medium")
    for sp in tl.spines.values():
        sp.set_visible(False)
    _t(tl, 0.0, 1.12, T["timeline"], XS, color=INK2, transform=tl.transAxes)

    # campo
    trail_p, = ax.plot([], [], color=CHALK, lw=2.2, alpha=0.7, zorder=4, solid_capstyle="round")
    trail_b, = ax.plot([], [], color=CHALK, lw=1.3, alpha=0.55, ls=(0, (1, 2.5)), zorder=4)
    layer = []
    pl = ep.players.drop_duplicates("id").set_index("id")
    numd = pl["number"].to_dict()
    notes = []
    pid = int(ep.event.player_id)
    W = int(2 * cfg.fps)

    def draw(i):
        t, frozen = sched[i]
        for art in layer:
            art.remove()
        layer.clear()
        layer.extend(draw_scene(ax, ep, t, T, numd))
        lo = max(ep.t0, t - W)
        tr = np.array([st.A[q, np.where(st.Aid[q] == pid)[0][0]] for q in range(lo, t + 1)
                       if (st.Aid[q] == pid).any()])
        trail_p.set_data(tr[:, 0], tr[:, 1]) if len(tr) else trail_p.set_data([], [])
        tb = st.ball[lo:t + 1, :2]
        trail_b.set_data(tb[:, 0], tb[:, 1])
        b = st.ball[t]
        r = ep.ratio[t]
        lv, col = _level(r, T)
        big.set_text(fmt_ratio(r, lang))
        _bar(b_main, r, col)
        for bx, txt, rv in ((b_car, v_car, ep.ratio_car[t]), (b_opt, v_opt, ep.ratio_opt[t])):
            _, c2 = _level(rv, T)
            _bar(bx, rv, c2)
            txt.set_text(fmt_ratio(rv, lang))
        cursor.set_xdata([(st.frame[t] - st.frame[ep.t0]) / cfg.fps] * 2)
        for n_ in notes:
            n_.remove()
        notes.clear()
        if frozen:
            cs = callouts(ep, T, t)
            right_side = b[0] < vcx
            x_box = 0.98 if right_side else 0.02
            y_n = 0.965
            for k_, c in enumerate(cs):
                txt_n = textwrap.fill(c["text"], 40)
                notes.append(ax.text(
                    x_box, y_n, txt_n, transform=ax.transAxes,
                    ha="right" if right_side else "left", va="top",
                    color=CHALK, fontsize=M, fontfamily=COND, zorder=9, linespacing=1.25,
                    path_effects=CHALK_STROKE))
                y_n -= 0.057 * (txt_n.count("\n") + 1) + 0.035
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(sched), blit=False)
    out_path = Path(out_path).with_suffix(".mp4")
    anim.save(out_path, writer=animation.FFMpegWriter(fps=cfg.video_fps, bitrate=5000),
              savefig_kwargs={"facecolor": FRAME})
    if keyframe is not None:
        i = next(k for k, (t, f) in enumerate(sched) if f)
        draw(i)
        fig.savefig(keyframe, facecolor=FRAME)
    plt.close(fig)
    return out_path


def text_card(out: Path, title: str, lines: list[str], cfg: Config, color=INK, kicker: str | None = None,
              ratio: float | None = None, T: dict | None = None) -> Path:
    """Scheda: titolo condensato grande, frasi in serif, allineato a sinistra, nessun ornamento."""
    fig = plt.figure(figsize=(16, 9), facecolor=FRAME, dpi=120)
    y = 0.74
    if kicker:
        _c(fig, 0.08, y + 0.07, kicker, M, color=INK2, va="top")
    _c(fig, 0.08, y, textwrap.fill(title, 42), XXL, color=color, weight="semibold", va="top", linespacing=1.05)
    nl = textwrap.fill(title, 42).count("\n")
    y_line = y - 0.13 - 0.085 * nl
    if ratio is not None and T is not None:
        bx = fig.add_axes([0.08, y_line - 0.035, 0.42, 0.035])
        _bar(bx, ratio, _level(ratio, T)[1])
        _t(fig, 0.51, y_line - 0.0175, T["tick"], XS, color=INK2, va="center")
        y_line -= 0.09
    for i, line in enumerate(lines):
        wrapped = textwrap.fill(line, 70)
        _t(fig, 0.08, y_line, wrapped, L, color=INK if i == 0 else INK2, va="top", linespacing=1.3)
        y_line -= 0.052 * (wrapped.count("\n") + 1) + 0.025
    fig.savefig(out, facecolor=FRAME)
    plt.close(fig)
    return out


def compare_card(out: Path, ep: Episode, ref: Episode, T: dict, shot_rate: float, n_ref: int,
                 cfg: Config) -> Path:
    lang = T["lang"]
    fig = plt.figure(figsize=(16, 9), facecolor=FRAME, dpi=120)
    _c(fig, 0.025, 0.955, T["compare"], XL, weight="semibold", va="top")
    _t(fig, 0.975, 0.945, T["shots_rate"].format(p=100 * shot_rate, n=n_ref), S, color=INK2, ha="right", va="top")
    for e, name, x0 in ((ep, T["ours"], 0.02), (ref, T["best"], 0.51)):
        ax = fig.add_axes([x0, 0.25, 0.47, 0.57])
        draw_board(ax, e.st.pitch_length, e.st.pitch_width)
        t = e.t_freeze
        numd = e.players.drop_duplicates("id").set_index("id")["number"].to_dict()
        view_box(e, ax, max(e.t0, t - 10), min(e.t1, t + 10), pad=8.0, min_w=40.0)
        draw_scene(ax, e, t, T, numd, label=False)
        r = e.ratio[t]
        _, col = _level(r, T)
        _t(fig, x0 + 0.005, 0.868, name, S, color=INK2)
        _team_pair(fig, x0 + 0.003, 0.842, e.def_name, e.def_kit, e.att_name, e.att_kit,
                   vs="contro" if lang == "it" else "against")
        out_shot = bool(e.event.lead_to_shot)
        _outcome(fig, x0 + 0.465, 0.842, out_shot, T, M)
        bx = fig.add_axes([x0 + 0.005, 0.150, 0.30, 0.022])
        _bar(bx, r, col)
        _c(fig, x0 + 0.005, 0.190, f"{T['space']}: {fmt_ratio(r, lang)} {T['the_normal']}", M, color=INK,
           weight="semibold")
        for q, c in enumerate(callouts(e, T)[:2]):
            _t(fig, x0 + 0.005, 0.100 - q * 0.040, textwrap.shorten(c["text"], 78), S, color=INK2)
    fig.savefig(out, facecolor=FRAME)
    plt.close(fig)
    return out


def _still(png: Path, seconds: float, cfg: Config) -> Path:
    mp4 = png.with_suffix(".mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", str(png), "-t", str(seconds),
                    "-r", str(cfg.video_fps), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-pix_fmt", "yuv420p", str(mp4)], check=True)
    return mp4


def _concat(parts: list[Path], out: Path) -> Path:
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-r", "10", str(out)], check=True)
    lst.unlink()
    return out


def render_episode(res, data_root, cache_dir, event: pd.Series, out_dir: Path, lang: str = "en",
                   k: int = 1, n: int = 1, with_reference: bool = True, stem: str | None = None) -> dict:
    cfg, T = res.cfg, TEXT[lang]
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    stem = stem or f"{int(event.match_id)}_ep{k}"
    ep = prepare_episode(res, data_root, cache_dir, event)
    minute = f"{int(event.minute_start)}'" if pd.notna(event.get("minute_start")) else ""
    kind = T["run"] if event.event_type == "off_ball_run" else T["poss"]
    who = _pname(ep.players, int(event.player_id))
    header = f"{minute}  {ep.def_name} {T['defends']} {T['vs']} {ep.att_name}".strip()
    sub = f"{_sentence(kind + ' ' + T['of'] + ' ' + who)} {T['clip'].format(k=k, n=n)}"
    r_peak = float(ep.ratio[ep.t_freeze])
    ref, n_ref = None, 0
    if with_reference and bool(event.get("has_reference", False)):
        ref_ev = res.attacks[(res.attacks.match_id == event.analog_best_match_id)
                             & (res.attacks.event_id == event.analog_best_event_id)]
        if len(ref_ev):
            ref = prepare_episode(res, data_root, cache_dir, ref_ev.iloc[0])
            n_ref = int(event.analog_n)
    title = T["verdict"].format(team=ep.def_name, r=fmt_ratio(r_peak, lang))
    intro = [_sentence(kind + " " + T["of"] + " " + who),
             _sentence(T["shot"] if bool(event.lead_to_shot) else T["no_shot"])]
    if ref is not None:
        intro.append(_sentence(T["ref_line"].format(team=ref.def_name, r=fmt_ratio(float(ref.ratio[ref.t_freeze]), lang))))
    parts = [_still(text_card(out_dir / f"{stem}_0intro.png", title, intro, cfg, kicker=header,
                              ratio=r_peak, T=T), 4.0, cfg)]
    key = out_dir / f"{stem}_keyframe.png"
    parts.append(render_clip(ep, out_dir / f"{stem}_1main.mp4", T, cfg, header, sub, keyframe=key))
    info = dict(match_id=int(event.match_id), event_id=event.event_id, minute=minute, defending=ep.def_name,
                attacking=ep.att_name, type=kind, player=who,
                danger_z=round(float(event.danger_z), 2), space_x_normal=round(r_peak, 2),
                shot=bool(event.lead_to_shot), reading=" ".join(c["text"] for c in callouts(ep, T)),
                keyframe=key.name, reference=None)
    if ref is not None:
        rh = T["ref_title"].format(team=ref.def_name)
        rs = T["ref_sub"].format(n=n_ref)
        parts.append(render_clip(ref, out_dir / f"{stem}_2ref.mp4", T, cfg, rh, rs, slow=1, freeze_s=2.0))
        parts.append(_still(compare_card(out_dir / f"{stem}_3compare.png", ep, ref, T,
                                         float(event.analog_shot_rate), n_ref, cfg), 7.0, cfg))
        info.update(reference=ref.def_name, reference_space_x_normal=round(float(ref.ratio[ref.t_freeze]), 2),
                    similar_attacks=n_ref, shot_rate_similar=round(float(event.analog_shot_rate), 3))
    else:
        parts.append(_still(text_card(out_dir / f"{stem}_3noref.png", T["no_ref"], [], cfg, color=INK2), 2.5, cfg))
    info["video"] = _concat(parts, out_dir / f"{stem}.mp4").name
    for p in parts:
        if p.name != info["video"]:
            p.unlink(missing_ok=True)
    for p in out_dir.glob(f"{stem}_*.png"):
        if p != key:
            p.unlink()
    return info


def _legend(out_dir: Path, T: dict, cfg: Config, title: str | None = None, sub: str | None = None) -> Path:
    lines = ([sub] if sub else []) + [T["legend_1"], T["legend_2"], T["legend_3"]]
    return text_card(out_dir / "legend.png", title or T["legend_title"], lines, cfg)


def render_staff_highlights(res, data_root, cache_dir, match_id: int, out_dir, n: int = 3, lang: str = "en",
                            def_team=None) -> pd.DataFrame:
    """Gli n episodi critici di una partita, piu' il montaggio con la legenda."""
    from .highlights import pick_episodes

    T = TEXT[lang]
    cfg = res.cfg
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    eps = pick_episodes(res.attacks, match_id, n=n, def_team=def_team, fps=cfg.fps, prefer_reference=True)
    rows = [render_episode(res, data_root, cache_dir, e, out_dir, lang, k, len(eps))
            for k, (_, e) in enumerate(eps.iterrows(), 1)]
    idx = pd.DataFrame(rows)
    idx.to_csv(out_dir / f"{match_id}_index.csv", index=False)
    legend = _legend(out_dir, T, cfg)
    parts = [_still(legend, 5.0, cfg)] + [out_dir / v for v in idx["video"]]
    _concat(parts, out_dir / f"{match_id}_staff.mp4")
    legend.with_suffix(".mp4").unlink(missing_ok=True)
    legend.unlink(missing_ok=True)
    return idx


def render_staff_top(res, data_root, cache_dir, out_dir, n: int = 10, lang: str = "en",
                     per_match: int = 2, per_team: int = 3, per_subtype: int | None = 2) -> pd.DataFrame:
    """Gli n episodi piu' significativi di tutto il campionato (vedi highlights.pick_league_episodes)."""
    from .highlights import pick_league_episodes

    T = TEXT[lang]
    cfg = res.cfg
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    eps = pick_league_episodes(res.attacks, n=n, per_match=per_match, per_team=per_team,
                               per_subtype=per_subtype, fps=cfg.fps)
    rows = []
    for k, (_, e) in enumerate(eps.iterrows(), 1):
        print(f"  episodio {k}/{len(eps)}: partita {int(e.match_id)}, minuto {int(e.minute_start)}", flush=True)
        rows.append(render_episode(res, data_root, cache_dir, e, out_dir, lang, k, len(eps),
                                   stem=f"top{k:02d}_{int(e.match_id)}"))
    idx = pd.DataFrame(rows)
    idx.insert(0, "rank", range(1, len(idx) + 1))
    idx.to_csv(out_dir / f"top{n}_index.csv", index=False)
    legend = _legend(out_dir, T, cfg, title=T["top_title"].format(n=len(idx)),
                     sub=T["top_sub"].format(m=res.attacks.match_id.nunique()))
    parts = [_still(legend, 6.0, cfg)] + [out_dir / v for v in idx["video"]]
    _concat(parts, out_dir / f"top{n}_staff.mp4")
    legend.with_suffix(".mp4").unlink(missing_ok=True)
    legend.unlink(missing_ok=True)
    return idx
