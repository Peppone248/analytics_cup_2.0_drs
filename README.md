# drsframe — <!-- TITOLO: scrivilo tu -->

<!--
  README DELLA SUBMISSION (Analytics Cup 2.0): massimo 1000 parole e 2 figure/tabelle,
  scritto con parole tue e allineato al video di 3 minuti.
  Le sezioni con TODO sono tue. La sezione "Riprodurre i risultati" e' documentazione tecnica:
  puoi tenerla cosi' o riscriverla.
  Figure gia' pronte dopo `reproduce.py`: out/run/figures/fig3_load_response.png e la figura
  "corre di piu' / corre meglio" (da preparare). Contare le parole PRIMA della consegna.
-->

## Cosa ho fatto

<!-- TODO -->

## Perche' questo problema

<!-- TODO -->

## Come l'ho affrontato

<!-- TODO -->

## Risultati

<!-- TODO -->

## Limiti

<!-- TODO -->

## Implicazioni e potenziale open source

<!-- TODO -->

## Riprodurre i risultati

Servono Python 3.10 o superiore, Git con Git LFS e, solo per il video, ffmpeg nel PATH.

```bash
# 1. dati SkillCorner open data (il tracking e' su Git LFS, ~1,8 GB)
git clone https://github.com/SkillCorner/opendata.git
cd opendata && git lfs install && git lfs pull && cd ..

# 2. questa repo e un ambiente pulito
git clone <URL di questa repo> drsframe-repo
cd drsframe-repo
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .

# 3. tutto da zero: pipeline, figure, video staff di una partita, test
python DRS/drsframe/scripts/reproduce.py --data ../opendata/data/matches --video 1996436 --tests
```

Uscite in `out/run/`: tabelle per attacco, squadra-partita e squadra, validazioni
(`validation_*.csv`), figure in `out/run/figures/`, video per lo staff in `out/run/staff/`.
La pipeline sulle 20 partite richiede circa 5–15 minuti (4 minuti nella prova da zero); `--placebo` aggiunge il test placebo.

Struttura:

```
DRS/drsframe/            package (geometria, esposizione, attesa, risposta, ranking, validazione, video)
DRS/drsframe/scripts/    reproduce.py, make_figures.py, run_placebo.py
DRS/drsframe/tests/      test su scene costruite a mano
DRS/drsframe/research/   studi di robustezza con script, tabelle e README
DRS/drsframe/CHANGELOG.md  ogni scelta con il numero che la giustifica
```

Dati: SkillCorner open data, A-League 2024/25 (20 partite). Licenza: MIT.
