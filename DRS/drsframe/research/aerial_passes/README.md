# Passaggi alti: diagnostica sui 20 match

Prova di studio (24 novembre 2026). Script: `aerial_diagnostics.py`.

    python DRS/drsframe/research/aerial_passes/aerial_diagnostics.py --data E:/Projects/opendata/data/matches

Metodo: finestra di volo dal calcio (`frame_end` del possesso) al possesso successivo (max 6 s);
alto se nei frame rilevati la palla supera 2 m; la z e' usata come direzione (sale / scende),
nessuna traiettoria inventata nei buchi; atterraggio = primo frame dopo il picco che scende
sotto 1.5 m; chi tocca per primo = squadra del possesso successivo. Riusciti E falliti.

| misura | valore |
|---|---|
| passaggi analizzati | 16.017 |
| alti | 2.894 (18,1%; per partita 9–25%) |
| contro `high_pass` (n = 12.772) | trovati 94,0%, falsi allarmi 0,53% |
| alti etichettati non trovati (59) | picco tra 1,8 e 2,0 m: palloni a mezza altezza |
| `high_pass` compilato | **solo sui riusciti** |
| quota alti tra i riusciti / falliti | 9,8% / **60,2%** |
| la difesa tocca per prima | rasoterra 7,4%, **alti 50,4%** |
| tempo di volo alti (n = 2.713) | t = 1,27 s + 0,041 s/m · d, residuo sd 0,98 s |
| velocita' media rasoterra osservata | 12,0 m/s (il modello usa 15 m/s + 0,3 s di calcio) |

Lettura: piu' di meta' dei passaggi alti e' fallita, e in meta' dei casi la palla la tocca
prima la difesa. Usare solo l'etichetta `high_pass` scarterebbe proprio i casi in cui la
difesa vince. Il picco "dentro un buco" del tracking non e' mai servito: le z estrapolate da
SkillCorner danno la stessa classificazione dei soli frame rilevati (94,3% contro 94,0%).

Tempo di volo per distanza (quartili, s): 5–15 m 1,0/1,4/2,0 · 15–25 m 1,4/1,7/2,4 ·
25–35 m 1,8/2,1/2,5 · 35–50 m 2,5/2,8/3,3 · 50–80 m 3,1/3,6/4,1.

## Copertura con passaggio alto (proposta, non ancora applicata al package)

`aerial_coverage.patch` modifica `geometry.py` e `config.py` (`git apply` dalla root della repo):

- consegna alta: la linea di passaggio non si taglia, conta solo chi arriva prima sul punto di
  ricezione entro il tempo di volo osservato `t = 1,27 + 0,041·d`;
- la palla alta si gioca nello spazio: il bersaglio corre per tutto il volo (proiezione fino a 3 s);
- `C_j = min(C_terra, C_alto)`; `p_ij` e' quella della consegna scelta, cosi' la LOO resta esatta;
- `cfg.aerial = False` riproduce esattamente v0.2.

`test_aerial_scenes.py` (4 test, passano): runner alle spalle di una linea piatta ferma
(copertura 0,96 → 0,54; linea che scappa verso la porta 0,95; linea che sale 0,12),
appoggio corto invariato, bersaglio marcato resta coperto, il min non aumenta mai la copertura.

`validate_aerial_coverage.py`: copertura prevista del bersaglio dichiarato nel frame prima del
calcio contro chi tocca per primo, 14.925 passaggi (2.326 alti), CI bootstrap per partita.

| passaggi | AUROC v0.2 | AUROC con alto | delta |
|---|---:|---:|---:|
| tutti | 0,870 | 0,870 | 0,000 [−0,001, +0,001] |
| rasoterra | 0,848 | 0,848 | 0,000 |
| alti | 0,625 | 0,635 | **+0,010 [+0,003, +0,016]** |

Lettura: la geometria rasoterra predice bene chi vince il pallone (0,85) e la modifica non la
peggiora. Sui palloni alti migliora poco perche' la copertura satura (C medio 0,88): in aria
arrivare in tempo non vuol dire vincere, il pallone si contende in duello (la difesa vince il
50%). Il margine di arrivo non c'entra: con 0 s invece di 0,5 s l'AUROC sugli alti passa da
0,64 a 0,65. Possibile evoluzione: confrontare l'arrivo del difensore con quello dell'attaccante.

## Pipeline intera con la patch (24 novembre 2026, sera)

Due run nello stesso ambiente: `aerial=False` (v0.2) e `aerial=True`. Tabelle in `run_compare/`,
confronto con `compare_runs.py`, diagnosi con `inspect_deep_runs.py`.

| validazione | solo rasoterra | con alto |
|---|---:|---:|
| corsa → tiro, OR per sd di R prima | 0,861 | 0,857 |
| possesso → tiro, OR per sd di R prima | 0,926 | 0,930 |
| canale opzioni → tiro (corse) | 0,901 | 0,901 |
| canale portatore → perdita palla | 1,242 | 1,248 |
| partita per partita, corsa → tiro (AUROC) | 13/20 | 13/20 |
| split-half DRF / DRF_opt / DRF_car | 0,61 / 0,73 / 0,53 | 0,59 / 0,68 / 0,56 |
| liberta' del runner → ricevuta, corse in profondita' (AUROC) | 0,790 | 0,787 |
| liberta' media del runner, `behind` | 0,25 | 0,25 |

**Il punto debole non e' risolto.** La consegna alta scatta (77% delle opzioni oltre 40 m), ma
la copertura scende solo da 0,99 a 0,975. Motivo: la copertura misura se un difensore *arriva*
sul punto entro il volo, non se arriva *prima del runner*. Con 2,5–3 s di volo quasi ogni
difensore entro ~17 m arriva in tempo, quindi le opzioni lontane restano sature in entrambi i
modi. Lo stesso limite emerso nella validazione per passaggio (copertura alti 0,88, AUROC 0,63).
La patch toglie l'artefatto del taglio di linea ma non tocca il collo di bottiglia, e costa un po'
di stabilita' (split-half DRF_opt 0,73 → 0,68).

Correzione candidata: per la consegna alta una gara difensore contro bersaglio sul punto
d'arrivo (il difensore deve arrivare prima del runner, non solo prima della palla).

Attenzione: la cache `cache/*_state.npz` prodotta con v0.2 non ha il campo `air_mode`.
Con il nuovo `geometry.py` va cancellata (i `*_frames.npz` si possono tenere).

## Seconda prova: variante gara con parametri stimati (24 novembre 2026, notte)

Vedi `../parameters/README.md`. Anche la gara non lima il punto debole: rende piu' libere le corse
in profondita' ma quella liberta' predice peggio chi viene servito (`behind`: AUROC 0,849 → 0,683).
Il passaggio alto resta un limite dichiarato, ora con la diagnostica e due tentativi documentati.
Default della pipeline: `aerial=False`, `accel=None`, parametri della letteratura (= v0.2).
