"""Riproduce tutti i risultati di drsframe da zero, su Windows, macOS e Linux.

    python DRS/drsframe/scripts/reproduce.py --data ../opendata/data/matches

Passi:
  1. controlla i dati: le 20 partite dell'opendata SkillCorner, con il tracking scaricato
     davvero (git lfs pull) e non solo i puntatori LFS;
  2. pipeline completa (`drsframe run`): geometria, esposizione, attesa, risposta,
     attacchi, ranking, validazione  -> <out>/*.csv, frames.parquet, validation.json;
  3. figure -> <out>/figures/;
  4. (opzionale, --placebo) placebo con la difesa di 90 s e 300 s prima -> <out>/placebo/;
  5. (opzionale, --video MATCH) video per lo staff degli episodi critici -> <out>/staff/
     (serve ffmpeg nel PATH);
  6. (opzionale, --tests) test di scena con pytest.

La cache in <cache> si ricalcola da sola se la configurazione cambia.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent                      # DRS/drsframe
REPO = PKG.parent.parent               # radice della repo


def check_data(data: Path) -> list[int]:
    if not data.is_dir():
        sys.exit(f"Cartella dati non trovata: {data}\n"
                 "Clona https://github.com/SkillCorner/opendata e passa --data <opendata>/data/matches")
    ids = sorted(int(p.name) for p in data.iterdir() if p.is_dir() and p.name.isdigit())
    if not ids:
        sys.exit(f"Nessuna partita in {data}")
    missing, pointers = [], []
    for m in ids:
        t = data / str(m) / f"{m}_tracking_extrapolated.jsonl"
        if not t.exists():
            missing.append(m)
        elif t.stat().st_size < 1_000_000:          # un puntatore LFS pesa ~130 byte
            pointers.append(m)
    if missing or pointers:
        sys.exit(f"Tracking mancante per {missing} e solo puntatori LFS per {pointers}.\n"
                 "Nella cartella dell'opendata esegui:  git lfs install  &&  git lfs pull")
    print(f"[1/6] dati ok: {len(ids)} partite")
    return ids


def step(msg):
    print(f"\n{msg}", flush=True)
    return time.time()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="<opendata>/data/matches")
    ap.add_argument("--cache", default=str(REPO / "cache"))
    ap.add_argument("--out", default=str(REPO / "out" / "run"))
    ap.add_argument("--placebo", action="store_true", help="aggiunge il placebo (circa il doppio del tempo)")
    ap.add_argument("--video", type=int, default=None, metavar="MATCH_ID", help="video staff di una partita, es. 1996436")
    ap.add_argument("--n-episodes", type=int, default=3)
    ap.add_argument("--tests", action="store_true", help="esegue i test di scena")
    a = ap.parse_args(argv)
    data, cache, out = Path(a.data), Path(a.cache), Path(a.out)

    check_data(data)

    from drsframe import cli
    t = step("[2/6] pipeline completa (20 partite: circa 5-15 minuti)")
    cli.main(["run", "--data", str(data), "--cache", str(cache), "--out", str(out)])
    print(f"      fatto in {time.time() - t:.0f} s -> {out}")

    t = step("[3/6] figure")
    sys.path.insert(0, str(HERE))
    import make_figures
    make_figures.main(["--out", str(out)])

    if a.placebo:
        t = step("[4/6] placebo: difesa di 90 s e 300 s prima")
        subprocess.run([sys.executable, str(HERE / "run_placebo.py"), str(data), str(cache), str(out / "placebo"), "90", "300"],
                       check=True)
    else:
        print("\n[4/6] placebo saltato (aggiungi --placebo)")

    if a.video is not None:
        if shutil.which("ffmpeg") is None:
            print("\n[5/6] video saltato: ffmpeg non e' nel PATH (https://ffmpeg.org/download.html)")
        else:
            t = step(f"[5/6] video staff della partita {a.video}")
            cli.main(["video", "--data", str(data), "--cache", str(cache), "--out", str(out),
                      "--match", str(a.video), "--n", str(a.n_episodes), "--style", "staff", "--lang", "it"])
    else:
        print("\n[5/6] video saltato (aggiungi --video 1996436)")

    if a.tests:
        step("[6/6] test di scena")
        subprocess.run([sys.executable, "-m", "pytest", "-q", str(PKG / "tests")], check=True)
    else:
        print("\n[6/6] test saltati (aggiungi --tests)")
    print(f"\nRisultati in {out}")


if __name__ == "__main__":
    main()
