"""Figure 2 of the README: real defence against the placebo defence.

    python DRS/drsframe/scripts/make_fig2_placebo.py --placebo out/run/placebo --out docs/figures/fig2_real_vs_placebo.png

Reads placebo_response.csv and placebo_channels.csv (written by run_placebo.py, shift 0 = real
defence) and draws one odds ratio per test with its 95% interval. The interval is the Wald
interval implied by the reported cluster-robust p-value: se = |log OR| / z(1 - p/2).
Style: the colours and the font of DESIGN.md.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.stats import norm

FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
BG, INK, INK2, TRACK, GREY = "#D9DCD6", "#1B1F1C", "#4F5752", "#C4C8C1", "#7D847F"

# (label, file, event_type, outcome, OR column, window)
TESTS = [
    ("Run → shot\nresponse in the 2 s before", "response", "off_ball_run", None, "or_R_per_sd", "R_pre"),
    ("Run → shot\npassing-lane channel", "channels", "off_ball_run", "lead_to_shot", "or_opt", None),
    ("Run → received\npassing-lane channel", "channels", "off_ball_run", "received", "or_opt", None),
    ("Possession → turnover\ncarrier channel", "channels", "player_possession", "loss", "or_car", None),
]
SHIFTS = [(0.0, "Real defence", INK, "o", 14), (90.0, "Defence from 90 s earlier", GREY, "s", 8),
          (300.0, "Defence from 300 s earlier", GREY, "D", 7)]


def ci(or_, p):
    b = np.log(or_)
    z = norm.isf(np.clip(p, 1e-300, 1) / 2)
    se = abs(b) / z if z > 1e-6 else np.nan
    return np.exp(b - 1.96 * se), np.exp(b + 1.96 * se)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--placebo", required=True, help="folder with placebo_response.csv and placebo_channels.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for f in FONTS.glob("IBMPlexSansCondensed-*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "IBM Plex Sans Condensed", "font.size": 15})
    tabs = {"response": pd.read_csv(Path(a.placebo) / "placebo_response.csv"),
            "channels": pd.read_csv(Path(a.placebo) / "placebo_channels.csv")}

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    ax = fig.add_axes([0.25, 0.14, 0.56, 0.58], facecolor=BG)
    fig.text(0.03, 0.91, "The effect needs the defence of that moment", fontsize=36, weight=600, color=INK)
    fig.text(0.03, 0.855, "Same attack, same team, same match. Only the defenders' positions change: "
             "real, or taken from 90 s or 300 s earlier.", fontsize=19, color=INK)
    fig.text(0.03, 0.815, "Odds ratio per SD of better-than-expected response, at equal danger, with 95% interval.",
             fontsize=15, color=INK2)
    lo_x, hi_x = 0.78, 1.38
    ax.set_xscale("log")
    ax.set_xlim(lo_x, hi_x)
    ax.axvspan(0.975, 1.025, color="#FFFFFF", alpha=0.55, lw=0, zorder=0.5)
    ax.axvline(1.0, color=INK, lw=1.5, zorder=1)
    ticks = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    ax.set_xticks(ticks, [f"{t:.1f}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis="x", colors=INK2, labelsize=15, length=0)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    n = len(TESTS)
    ax.set_ylim(-0.6, n - 0.4)
    fig.canvas.draw()
    for i, (label, src, et, out, col, win) in enumerate(TESTS):
        y = n - 1 - i
        ax.axhspan(y - 0.42, y + 0.42, color=TRACK, alpha=0.35 if i % 2 == 0 else 0.0, lw=0, zorder=0)
        t = tabs[src]
        t = t[t.event_type == et]
        t = t[t.window == win] if win else t[t.outcome == out]
        pcol = "p_R" if col == "or_R_per_sd" else col.replace("or_", "p_")
        for k, (shift, name, color, mk, ms) in enumerate(SHIFTS):
            r = t[t.shift_s == shift].iloc[0]
            o, p = float(r[col]), float(r[pcol])
            yy = y + 0.22 - 0.22 * k
            lo, hi = ci(o, p)
            if np.isfinite(lo):
                ax.plot([max(lo, lo_x), min(hi, hi_x)], [yy, yy], color=color, lw=2.2 if k == 0 else 1.6, zorder=2)
            ax.plot(o, yy, mk, color=color, ms=ms, mec=INK if k else color, mew=0 if k == 0 else 0.8,
                    mfc=color if k == 0 else BG, zorder=3)
            if k == 0:
                ptxt = "p < 1e-8" if p < 1e-8 else (f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.0e}")
                fig.text(0.825, ax.transData.transform((0, yy))[1] / fig.bbox.height,
                         f"{o:.2f}   {ptxt}", fontsize=17, color=INK, va="center", weight=600)
            else:
                ptxt = f"p = {p:.2f}"
                fig.text(0.825, ax.transData.transform((0, yy))[1] / fig.bbox.height,
                         f"{o:.2f}   {ptxt}", fontsize=15, color=GREY, va="center")
        fig.text(0.03, ax.transData.transform((0, y))[1] / fig.bbox.height, label, fontsize=17,
                 color=INK, va="center", linespacing=1.3)
    fig.text(0.825, 0.755, "Real defence", fontsize=15, color=INK, weight=600)
    fig.text(0.825, 0.725, "Placebo: 90 s, 300 s", fontsize=15, color=GREY)
    top = ax.transData.transform((1.0, n - 0.4))
    fig.text(top[0] / fig.bbox.width, top[1] / fig.bbox.height + 0.012, "no effect", ha="center",
             fontsize=15, color=INK2)
    # legend
    lx = 0.25
    for k, (shift, name, color, mk, ms) in enumerate(SHIFTS):
        fig.lines.append(matplotlib.lines.Line2D([lx + 0.006], [0.04], marker=mk, color=color, ms=ms * 0.9,
                         mfc=color if k == 0 else BG, mec=INK if k else color, transform=fig.transFigure))
        fig.text(lx + 0.016, 0.04, name, fontsize=15, color=INK, va="center")
        lx += 0.19
    fig.text(0.25, 0.085, "Left of 1: fewer shots or receptions. Right of 1: more turnovers.",
             fontsize=14, color=INK2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor=BG)
    print(a.out)


if __name__ == "__main__":
    main()
