"""Figure statiche per README / paper."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURF = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
POS = "#2a78d6"   # meglio dell'atteso
NEG = "#e34948"   # peggio dell'atteso


def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_league(league: pd.DataFrame, team_match: pd.DataFrame, out: str | Path) -> Path:
    """DRF per squadra (mEPV): barra = media EB-shrunk, punti = singole partite."""
    lg = league.sort_values("DRF_shrunk")
    fig, ax = plt.subplots(figsize=(8, 5.2), facecolor=SURF)
    _style(ax)
    y = np.arange(len(lg))
    vals = 1000 * lg["DRF_shrunk"].to_numpy()
    ax.barh(y, vals, height=0.55, color=np.where(vals >= 0, POS, NEG), zorder=2)
    for i, t in enumerate(lg["def_team"]):
        pts = 1000 * team_match.loc[team_match["def_team"] == t, "DRF"].to_numpy()
        ax.scatter(pts, np.full(len(pts), i), s=18, facecolor=SURF, edgecolor=INK2, lw=1, zorder=3)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}  ({m})" for n, m in zip(lg["team"], lg["matches"])], color=INK, fontsize=9)
    ax.set_xlabel("DRF — risposta difensiva pesata per pericolo (mEPV per frame)", color=INK2, fontsize=9)
    ax.set_title("Chi difende meglio dell'atteso, a parità di attacco subito",
                 color=INK, fontsize=12, loc="left", weight="bold")
    ax.text(0, -0.13, "Barra: media per squadra con shrinkage empirico-bayes (tra parentesi le partite). "
            "Cerchi: singole partite.\nBlu = concede meno esposizione dell'atteso, rosso = di più. "
            "20 match A-League 24/25, SkillCorner open data.",
            transform=ax.transAxes, color=INK2, fontsize=8, va="top")
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=160, facecolor=SURF)
    plt.close(fig)
    return out


def fig_response_effect(attacks: pd.DataFrame, out: str | Path, col: str = "R_win") -> Path:
    """Tasso di lead_to_shot per quintile di risposta, dentro 3 fasce di pericolo."""
    a = attacks.dropna(subset=[col, "danger_z"]).copy()
    a["danger_band"] = pd.cut(a["danger_z"], [-np.inf, 0, 1, np.inf],
                              labels=["z < 0", "0 ≤ z < 1", "z ≥ 1"])
    a["rq"] = a.groupby("danger_band", observed=True)[col].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    tab = a.groupby(["danger_band", "rq"], observed=True)["lead_to_shot"].agg(["mean", "size"]).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), facecolor=SURF, sharey=True)
    for ax, (band, d) in zip(axes, tab.groupby("danger_band", observed=True)):
        _style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.grid(axis="x", visible=False)
        p = d["mean"].to_numpy()
        n = d["size"].to_numpy()
        se = np.sqrt(p * (1 - p) / n)
        x = d["rq"].to_numpy() + 1
        ax.bar(x, 100 * p, width=0.6, color=POS, zorder=2)
        ax.errorbar(x, 100 * p, yerr=196 * se, fmt="none", ecolor=INK2, lw=1, zorder=3)
        ax.set_title(f"pericolo {band}", color=INK, fontsize=10, loc="left")
        ax.set_xticks([1, 5])
        ax.set_xticklabels(["risposta\npeggiore", "risposta\nmigliore"], fontsize=8)
    axes[0].set_ylabel("% attacchi che portano al tiro", color=INK2, fontsize=9)
    fig.suptitle("A parità di pericolo, le risposte peggiori concedono più tiri",
                 color=INK, fontsize=12, x=0.01, ha="left", weight="bold")
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=160, facecolor=SURF)
    plt.close(fig)
    return out


def _place_labels(fig, ax, x, y, labels, fontsize=8.5, marker_px=7):
    """Etichette dirette senza sovrapposizioni.

    Per ogni punto prova 8 direzioni a distanza crescente (vicino, medio, lontano) e prende
    la prima posizione che non tocca etichette gia' piazzate, altri marcatori o i bordi.
    Oltre la distanza minima l'etichetta e' collegata al punto da un filo sottile.
    """
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.c_[x, y])
    boxes_pt = [Bbox.from_extents(px - marker_px, py - marker_px, px + marker_px, py + marker_px)
                for px, py in pts]
    frame = ax.get_window_extent(r)
    dirs = [(1, 0.6, "left", "bottom"), (1, -0.6, "left", "top"), (-1, 0.6, "right", "bottom"),
            (-1, -0.6, "right", "top"), (0, 1, "center", "bottom"), (0, -1, "center", "top"),
            (1, 0, "left", "center"), (-1, 0, "right", "center")]
    placed = []
    for i in np.argsort(-np.abs(np.asarray(y))):
        done = False
        for rad in (10, 24, 38, 52, 70, 90):
            for ux, uy, ha, va in dirs:
                kw = dict(arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=5)) if rad > 10 else {}
                tx = ax.annotate(labels[i], (x[i], y[i]), xytext=(ux * rad, uy * rad), textcoords="offset points",
                                 ha=ha, va=va, fontsize=fontsize, color=INK, zorder=4, **kw)
                tx.update_positions(r)  # senza questo l'estensione e' calcolata sul punto, non sull'offset
                bb = Text.get_window_extent(tx, r).expanded(1.03, 1.12)  # solo il testo, non il filo
                inside = frame.contains(bb.x0, bb.y0) and frame.contains(bb.x1, bb.y1)
                clash = any(bb.overlaps(q) for q in placed) or any(
                    bb.overlaps(q) for j, q in enumerate(boxes_pt) if j != i)
                if inside and not clash:
                    placed.append(bb)
                    done = True
                    break
                tx.remove()
            if done:
                break
        if not done:
            tx = ax.annotate(labels[i], (x[i], y[i]), xytext=(10, 6), textcoords="offset points",
                             fontsize=fontsize, color=INK, zorder=4)
            placed.append(tx.get_window_extent(r))


def fig_load_response(tm_with_load: pd.DataFrame, out: str | Path, resp: str = "DRF_opt") -> Path:
    """Due assi per squadra: carico subito (x) e qualità della risposta (y).

    La risposta di default e' DRF_opt (copertura delle linee di passaggio), il tratto di
    squadra piu' stabile (split-half 0.73). Pannello destro: con cosa correla, squadra-partita
    per squadra-partita, la metrica che un analista usa oggi (tiri concessi) rispetto alla
    risposta. Se i tiri concessi seguono il carico, misurano quanto sei stato attaccato,
    non come hai difeso.
    """
    from scipy.stats import spearmanr
    from .load import team_axes

    t = team_axes(tm_with_load)
    src = tm_with_load["load_source"].dropna().iloc[0] if "load_source" in tm_with_load else "carico"
    fig = plt.figure(figsize=(11, 5.6), facecolor=SURF)
    ax = fig.add_axes([0.07, 0.14, 0.56, 0.72])
    bx = fig.add_axes([0.72, 0.30, 0.25, 0.40])
    _style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    x = t["load"].to_numpy()
    y = 1000 * t[resp].to_numpy()
    xm, ym = np.median(x), 0.0
    ax.axvline(xm, color=GRID, lw=1.2, zorder=1)
    ax.axhline(ym, color=INK2, lw=1, zorder=1)
    ax.scatter(x, y, s=40 + 30 * t["matches"], color=POS, edgecolor=SURF, lw=2, zorder=3)
    pad_x = (x.max() - x.min()) * 0.08
    ax.set_xlim(x.min() - pad_x, x.max() + pad_x * 3)
    yl = max(abs(y).max() * 1.25, 0.1)
    ax.set_ylim(-yl, yl)
    _place_labels(fig, ax, x, y, [f"{a} ({b})" for a, b in zip(t.get("team", t["def_team"]), t["matches"])])
    q = dict(color=INK2, fontsize=8.5, style="italic")
    ax.text(0.01, 0.98, "poco attaccate, rispondono bene", transform=ax.transAxes, va="top", **q)
    ax.text(0.99, 0.98, "molto attaccate, rispondono bene", transform=ax.transAxes, va="top", ha="right", **q)
    ax.text(0.01, 0.02, "poco attaccate, rispondono male", transform=ax.transAxes, **q)
    ax.text(0.99, 0.02, "molto attaccate, rispondono male", transform=ax.transAxes, ha="right", **q)
    ax.set_xlabel(f"carico subito → ({src})", color=INK2, fontsize=9)
    ax.set_ylabel(f"risposta: {resp} (mEPV per frame, >0 meglio dell'atteso)", color=INK2, fontsize=9)
    ax.set_title("Quanto vieni attaccato e come rispondi sono due cose diverse",
                 color=INK, fontsize=12.5, loc="left", weight="bold")

    tm = tm_with_load.dropna(subset=["load", "shots_conceded", resp])
    vals = [spearmanr(tm["shots_conceded"], tm["load"]).correlation,
            spearmanr(tm[resp], tm["load"]).correlation]
    _style(bx)
    labels = ["tiri concessi", f"{resp} (risposta)"]
    bx.barh([1, 0], vals, height=0.5, color=[NEG, POS], zorder=2)
    bx.axvline(0, color=INK2, lw=1)
    bx.set_xlim(-1, 1)
    bx.set_yticks([1, 0])
    bx.set_yticklabels(labels, color=INK, fontsize=9)
    for yy, v in zip([1, 0], vals):
        bx.text(v + (0.04 if v >= 0 else -0.04), yy, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", color=INK, fontsize=9)
    bx.set_title("correlazione con il carico\n(squadra-partita, Spearman)", color=INK, fontsize=9.5, loc="left")
    fig.text(0.07, 0.03, "Dimensione del punto = partite giocate (tra parentesi). Linea verticale = carico mediano. "
             "20 match A-League 24/25, SkillCorner open data.", color=INK2, fontsize=8)
    out = Path(out)
    fig.savefig(out, dpi=160, facecolor=SURF)
    plt.close(fig)
    return out
