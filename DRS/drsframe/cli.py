"""Riga di comando.

    # tutta la pipeline sui 20 match dell'opendata
    python -m drsframe.cli run --data opendata/data/matches --cache cache --out out/v1

    # video degli episodi critici di una partita per lo staff (richiede run eseguito prima)
    python -m drsframe.cli video --data opendata/data/matches --cache cache --out out/v1 \
        --match 1996436 --n 3 --style staff --lang it
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from .config import Config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="drsframe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="pipeline completa")
    r.add_argument("--data", required=True, help="cartella data/matches dell'opendata SkillCorner")
    r.add_argument("--cache", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--matches", nargs="*", type=int, default=None)
    r.add_argument("--no-validate", action="store_true")
    v = sub.add_parser("video", help="clip 2D degli episodi critici: di una partita (--match) o del campionato (--top)")
    v.add_argument("--data", required=True)
    v.add_argument("--cache", required=True)
    v.add_argument("--out", required=True, help="cartella di output di `run`")
    which = v.add_mutually_exclusive_group(required=True)
    which.add_argument("--match", type=int, help="episodi critici di questa partita")
    which.add_argument("--top", type=int, metavar="N", help="gli N episodi piu' significativi di tutto il campionato")
    v.add_argument("--per-match", type=int, default=2, help="con --top: massimo episodi per partita")
    v.add_argument("--per-team", type=int, default=3, help="con --top: massimo episodi per squadra che difende")
    v.add_argument("--per-subtype", type=int, default=2,
                   help="con --top: massimo episodi per tipo di attacco (0 = nessun limite)")
    v.add_argument("--team", type=int, default=None, help="squadra che difende (default: entrambe)")
    v.add_argument("--n", type=int, default=3)
    v.add_argument("--montage", action="store_true", help="unisce le clip in un solo MP4 (stile analyst)")
    v.add_argument("--style", choices=["staff", "analyst"], default="staff",
                   help="staff: linguaggio da allenatore, fermo immagine, confronto con la miglior risposta "
                        "osservata; analyst: tutte le grandezze del modello")
    v.add_argument("--lang", choices=["en", "it"], default="en")
    a = ap.parse_args(argv)

    cfg = Config()
    if a.cmd == "run":
        from .pipeline import run_pipeline
        res = run_pipeline(a.data, a.cache, cfg, a.matches, validate=not a.no_validate)
        res.save(a.out)
        with open(Path(a.cache) / "result.pkl", "wb") as f:
            pickle.dump(res, f)
        print(res.league.to_string())
    elif a.cmd == "video":
        with open(Path(a.cache) / "result.pkl", "rb") as f:
            res = pickle.load(f)
        if a.top is not None:
            from .staff_video import render_staff_top
            idx = render_staff_top(res, a.data, a.cache, Path(a.out) / "staff", n=a.top, lang=a.lang,
                                   per_match=a.per_match, per_team=a.per_team,
                                   per_subtype=a.per_subtype or None)
            print(idx.to_string())
        elif a.style == "staff":
            from .staff_video import render_staff_highlights
            idx = render_staff_highlights(res, a.data, a.cache, a.match, Path(a.out) / "staff",
                                          n=a.n, lang=a.lang, def_team=a.team)
            print(idx.to_string())
        else:
            from .highlights import render_highlights
            paths = render_highlights(res, a.data, a.cache, a.match, Path(a.out) / "clips",
                                      n=a.n, def_team=a.team, montage=a.montage)
            for p in paths:
                print(p)


if __name__ == "__main__":
    main()
