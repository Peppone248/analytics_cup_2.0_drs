"""Video 2D di una finestra di gioco con la lettura del modello sovrapposta.

Il campo e' disegnato nel sistema della squadra in possesso: l'attacco va sempre verso
destra, la porta difesa e' a destra. Elementi:

- pallini rossi = attaccanti, blu = difensori (portieri con bordo bianco), bianco = palla;
- **alone giallo-rosso** attorno a un attaccante: esposizione x_j (minaccia che aggiunge
  x quanto e' scoperto). Raggio e colore crescono con x_j;
- **linea difensore -> uomo marcato**: verde se il difensore e' vicino al punto di
  marcatura ideale (lato porta), gialla, rossa se lontano; tratteggiata se non e' lato porta;
- **linea tratteggiata gialla** dalla palla all'opzione piu' esposta;
- anello attorno al portatore con la pressione (Pressing Intensity);
- sotto: X(t) (esposizione reale), Xhat(t) (attesa per quell'attacco), area verde
  quando la difesa fa meglio dell'atteso, rossa quando fa peggio.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Arc, Circle, Rectangle  # noqa: E402

from .config import Config  # noqa: E402

BG = "#0f1a14"
PITCH = "#1d3b2a"
LINE = "#cfd8d3"
ATT = "#e4572e"
DEF = "#3a86ff"
TXT = "#e8eee9"


def draw_pitch(ax, L=105.0, W=68.0):
    lw, c = 1.2, LINE
    ax.add_patch(Rectangle((-L / 2 - 3, -W / 2 - 2), L + 6, W + 4, color=PITCH, zorder=0))
    for k in range(10):  # strisce del prato
        if k % 2 == 0:
            ax.add_patch(Rectangle((-L / 2 + k * L / 10, -W / 2), L / 10, W, color="#21432f", zorder=0))
    ax.add_patch(Rectangle((-L / 2, -W / 2), L, W, fill=False, ec=c, lw=lw))
    ax.plot([0, 0], [-W / 2, W / 2], c=c, lw=lw)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, ec=c, lw=lw))
    for s in (-1, 1):
        x0 = s * L / 2
        ax.add_patch(Rectangle((x0 - s * 16.5 if s > 0 else x0, -20.16), 16.5, 40.32, fill=False, ec=c, lw=lw))
        ax.add_patch(Rectangle((x0 - s * 5.5 if s > 0 else x0, -9.16), 5.5, 18.32, fill=False, ec=c, lw=lw))
        ax.add_patch(Rectangle((x0 if s > 0 else x0 - 2, -3.66), 2, 7.32, fill=False, ec=c, lw=lw))
        ax.add_patch(Arc((x0 - s * 11, 0), 18.3, 18.3, theta1=127 if s > 0 else -53,
                         theta2=233 if s > 0 else 53, ec=c, lw=lw))
    ax.set_xlim(-L / 2 - 3, L / 2 + 3)
    ax.set_ylim(-W / 2 - 2, W / 2 + 2)
    ax.set_aspect("equal")
    ax.axis("off")


def _mark_color(d_ideal):
    if not np.isfinite(d_ideal):
        return "#888888"
    if d_ideal <= 2.5:
        return "#38b000"
    if d_ideal <= 5.0:
        return "#ffd60a"
    return "#ff006e"


def render_window(st, extra, fm: pd.DataFrame, players: pd.DataFrame, t0: int, t1: int,
                  out_path: str | Path, title: str = "", subtitle: str = "",
                  cfg: Config | None = None, highlight: dict | None = None) -> Path:
    """Renderizza i frame [t0, t1] (indici nello FrameState) in MP4 (GIF se manca ffmpeg).

    fm: righe di `frames` dello stesso match (con X, Xhat, R) allineate a st.frame.
    highlight: {"player_id": runner/portatore dell'evento, "label": testo}
    """
    cfg = cfg or Config()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fm = fm.set_index("frame").reindex(st.frame)
    Xs, Xh, Rs = fm["X"].to_numpy(), fm["Xhat"].to_numpy(), fm["R"].to_numpy()
    pl = players.drop_duplicates("id").set_index("id")
    num = pl["number"].to_dict()
    name = pl["short_name"].to_dict()

    idx = np.arange(t0, t1 + 1)
    # finestra curva: contesto di +-8 s attorno alla clip
    c0 = max(0, t0 - int(8 * cfg.fps))
    c1 = min(st.n - 1, t1 + int(8 * cfg.fps))
    tt = (st.frame[c0:c1 + 1] - st.frame[t0]) / cfg.fps
    # niente linee attraverso gli stoppage: interrompo la curva dove mancano frame
    gap = np.r_[False, np.diff(st.frame[c0:c1 + 1]) > int(cfg.fps)]
    Xs, Xh = Xs.astype(float).copy(), Xh.astype(float).copy()
    Xs[c0:c1 + 1][gap] = np.nan
    Xh[c0:c1 + 1][gap] = np.nan
    vmax_x = np.nanmax(extra["x_opt"][idx]) if len(idx) else 0.05
    vmax_x = max(vmax_x, 0.02)

    fig = plt.figure(figsize=(12.8, 9.0), facecolor=BG, dpi=cfg.video_dpi)
    ax = fig.add_axes([0.02, 0.30, 0.70, 0.62])
    side = fig.add_axes([0.73, 0.30, 0.26, 0.62])
    cur = fig.add_axes([0.06, 0.05, 0.90, 0.20], facecolor=BG)
    side.axis("off")
    draw_pitch(ax, st.pitch_length, st.pitch_width)
    fig.text(0.02, 0.965, title, color=TXT, fontsize=15, weight="bold", va="top")
    fig.text(0.02, 0.935, subtitle, color="#9fb3a8", fontsize=10.5, va="top")

    # curve
    cur.plot(tt, Xs[c0:c1 + 1], c="#ff6b6b", lw=2, label="X(t) esposizione reale")
    cur.plot(tt, Xh[c0:c1 + 1], c="#cfd8d3", lw=1.5, ls="--", label="X̂(t) attesa per questo attacco")
    cur.fill_between(tt, Xs[c0:c1 + 1], Xh[c0:c1 + 1], where=Xh[c0:c1 + 1] >= Xs[c0:c1 + 1],
                     color="#38b000", alpha=0.25, interpolate=True)
    cur.fill_between(tt, Xs[c0:c1 + 1], Xh[c0:c1 + 1], where=Xh[c0:c1 + 1] < Xs[c0:c1 + 1],
                     color="#ff006e", alpha=0.3, interpolate=True)
    cur.axvspan(0, (st.frame[t1] - st.frame[t0]) / cfg.fps, color="#ffffff", alpha=0.05)
    cursor = cur.axvline(0, c="#ffd60a", lw=1.5)
    cur.set_xlim(max(tt[0], -8), min(tt[-1], (st.frame[t1] - st.frame[t0]) / cfg.fps + 8))
    cur.set_ylim(0, max(np.nanmax(Xs[c0:c1 + 1]), np.nanmax(Xh[c0:c1 + 1])) * 1.15 + 1e-3)
    cur.tick_params(colors=TXT, labelsize=9)
    for s in cur.spines.values():
        s.set_color("#44584c")
    cur.set_xlabel("secondi dall'inizio della clip", color=TXT, fontsize=9)
    cur.set_ylabel("EPV scoperto", color=TXT, fontsize=9)
    leg = cur.legend(loc="upper left", fontsize=8.5, frameon=False)
    for t in leg.get_texts():
        t.set_color(TXT)

    halos, atk_dots, def_dots, labels = [], None, None, []
    lc = LineCollection([], linewidths=1.6)
    ax.add_collection(lc)
    lane, = ax.plot([], [], ls="--", c="#ffd60a", lw=1.3, alpha=0.9)
    car_ring = Circle((0, 0), 2.2, fill=False, ec="#ffd60a", lw=2)
    ax.add_patch(car_ring)
    atk_dots = ax.scatter([], [], s=150, c=ATT, ec="white", lw=0.6, zorder=5)
    def_dots = ax.scatter([], [], s=150, c=DEF, ec="white", lw=0.6, zorder=5)
    ball_dot = ax.scatter([], [], s=55, c="white", ec="black", lw=0.8, zorder=7)
    hl_ring = Circle((0, 0), 3.0, fill=False, ec="#ffffff", lw=1.5, ls=":")
    ax.add_patch(hl_ring)
    side_txt = side.text(0.0, 1.0, "", color=TXT, fontsize=10, va="top", family="monospace")
    for _ in range(11):
        h = Circle((0, 0), 0.1, color="#ff006e", alpha=0.0, zorder=3)
        ax.add_patch(h)
        halos.append(h)
    for _ in range(22):
        labels.append(ax.text(0, 0, "", fontsize=7, color="white", ha="center", va="center",
                              zorder=6, weight="bold"))
    cmap = plt.get_cmap("YlOrRd")
    hl_pid = (highlight or {}).get("player_id")

    def update(k):
        t = idx[k]
        A, D, b = st.A[t], st.D[t], st.ball[t]
        aok = st.Aid[t] >= 0
        dok = st.Did[t] >= 0
        atk_dots.set_offsets(A[aok])
        def_dots.set_offsets(D[dok])
        def_dots.set_edgecolors(np.where(st.Dgk[t][dok], "white", "#0b2a5b"))
        def_dots.set_linewidths(np.where(st.Dgk[t][dok], 2.2, 0.6))
        ball_dot.set_offsets([b[:2]])
        xo = extra["x_opt"][t]
        for j in range(11):
            if aok[j] and xo[j] > 1e-4:
                r = 1.2 + 6.0 * np.sqrt(min(xo[j] / vmax_x, 1.0))
                halos[j].set_center(A[j])
                halos[j].set_radius(r)
                halos[j].set_color(cmap(0.35 + 0.65 * min(xo[j] / vmax_x, 1.0)))
                halos[j].set_alpha(0.55)
            else:
                halos[j].set_alpha(0.0)
        segs, cols, styles = [], [], []
        for d in range(11):
            m = st.mark[t, d]
            if dok[d] and m >= 0:
                segs.append([D[d], A[m]])
                cols.append(_mark_color(st.d_ideal[t, d]))
                styles.append("solid" if st.goal_side[t, d] >= 0.5 else (0, (2, 2)))
        lc.set_segments(segs)
        lc.set_colors(cols)
        lc.set_linestyles(styles if styles else "solid")
        if xo.max() > 1e-4:
            j = int(xo.argmax())
            lane.set_data([b[0], st.Q[t, j, 0]], [b[1], st.Q[t, j, 1]])
        else:
            lane.set_data([], [])
        c = st.carrier[t]
        if c >= 0:
            car_ring.set_center(A[c])
            car_ring.set_alpha(1.0)
        else:
            car_ring.set_alpha(0.0)
        hl_ring.set_alpha(0.0)
        if hl_pid is not None:
            hit = np.where(st.Aid[t] == hl_pid)[0]
            if len(hit):
                hl_ring.set_center(A[hit[0]])
                hl_ring.set_alpha(1.0)
        li = 0
        for arr, ids, ok in ((A, st.Aid[t], aok), (D, st.Did[t], dok)):
            for j in range(11):
                if ok[j]:
                    labels[li].set_position(arr[j])
                    n = num.get(int(ids[j]))
                    labels[li].set_text("" if n is None or (isinstance(n, float) and np.isnan(n)) else str(int(n)))
                    li += 1
        for q in range(li, 22):
            labels[q].set_text("")
        cursor.set_xdata([(st.frame[t] - st.frame[t0]) / cfg.fps] * 2)
        # pannello laterale
        mm, ss = divmod(int(st.frame[t] / cfg.fps), 60)
        top = np.argsort(-xo)[:3]
        lines = [
            f"{mm:02d}:{ss:02d}  periodo {st.period[t]}",
            f"fase att.: {st.ip_phase[t]}",
            f"fase dif.: {st.oop_phase[t]}",
            "",
            f"X    reale   {Xs[t]:.4f}",
            f"X̂    attesa  {Xh[t]:.4f}",
            f"R = X̂ - X    {Rs[t]:+.4f}",
            "  (>0 difesa meglio",
            "   dell'atteso)",
            "",
            "opzioni piu' esposte",
        ]
        for j in top:
            if xo[j] > 1e-4 and aok[j]:
                pid = int(st.Aid[t, j])
                lines.append(f" #{num.get(pid, '?')!s:>2} {str(name.get(pid, ''))[:13]:13s} {xo[j]:.4f}")
        if c >= 0:
            lines += ["", f"pressione portatore {st.press_carrier[t]:.2f}"]
        if highlight and highlight.get("label"):
            lines += [""] + highlight["label"].split("\n")
        side_txt.set_text("\n".join(lines))
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(idx), blit=False)
    try:
        writer = animation.FFMpegWriter(fps=cfg.video_fps, bitrate=2400)
        if out_path.suffix != ".mp4":
            out_path = out_path.with_suffix(".mp4")
        anim.save(out_path, writer=writer, savefig_kwargs={"facecolor": BG})
    except (FileNotFoundError, RuntimeError):
        out_path = out_path.with_suffix(".gif")
        anim.save(out_path, writer=animation.PillowWriter(fps=cfg.video_fps))
    plt.close(fig)
    return out_path


def legend_card(out_path: str | Path, cfg: Config | None = None) -> Path:
    """Fotogramma statico con la legenda, utile come primo frame del video."""
    cfg = cfg or Config()
    fig = plt.figure(figsize=(12.8, 9.0), facecolor=BG, dpi=cfg.video_dpi)
    fig.text(0.06, 0.88, "DRS-F · Defensive Response, frame by frame", color=TXT, fontsize=24, weight="bold")
    items = [
        ("●", ATT, "attaccanti (la squadra in possesso attacca sempre verso destra)"),
        ("●", DEF, "difensori — bordo bianco = portiere"),
        ("◉", "#ff8c42", "alone: esposizione x_j = minaccia aggiunta × quanto è scoperto"),
        ("—", "#38b000", "marcatura vicina al punto ideale lato porta (≤ 2.5 m)"),
        ("—", "#ffd60a", "marcatura a 2.5–5 m dal punto ideale"),
        ("—", "#ff006e", "marcatura a > 5 m dal punto ideale"),
        ("- -", "#cfd8d3", "tratteggio: il difensore NON è lato porta"),
        ("- -", "#ffd60a", "linea di passaggio verso l'opzione più esposta"),
        ("○", "#ffd60a", "portatore, con pressione (Pressing Intensity)"),
        ("~", "#ff6b6b", "X(t) esposizione reale  ·  X̂(t) attesa per quell'attacco"),
        ("■", "#38b000", "R = X̂ − X > 0 : difesa meglio dell'atteso"),
        ("■", "#ff006e", "R < 0 : difesa peggio dell'atteso"),
    ]
    for i, (sym, col, txt) in enumerate(items):
        y = 0.76 - i * 0.055
        fig.text(0.08, y, sym, color=col, fontsize=20, weight="bold", va="center")
        fig.text(0.14, y, txt, color=TXT, fontsize=14, va="center")
    out_path = Path(out_path)
    fig.savefig(out_path, facecolor=BG)
    plt.close(fig)
    return out_path
