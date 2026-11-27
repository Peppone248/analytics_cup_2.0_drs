# Stima dei parametri della geometria (24 novembre 2026)

Obiettivo: sostituire i parametri presi dalla letteratura (reazione 0,7 s, 7 m/s, incertezza
0,45 s, margine 0,5 s, palla a 15 m/s) con valori misurati o stimati sui dati SkillCorner.

## Dati

- 14.872 passaggi dei 20 match (12.587 rasoterra, 2.285 alti; esclusi incerti e fuorigioco),
  con lo stato geometrico nel frame prima del calcio (`extract_pass_states.py`);
- esito: la difesa tocca per prima la palla (possesso successivo), riusciti e falliti;
- `fast_cover.py` calcola la copertura del solo bersaglio; `check_fast_cover.py` verifica che
  coincida con `geometry.py` (differenza massima 1e-5).

## Cosa si misura direttamente (non si stima sull'esito)

| grandezza | metodo | valore |
|---|---|---|
| velocita' massima giocatori | velocita' sostenuta su 1 s, salti >12 m/s esclusi, 454 giocatori-partita (`player_speeds.py`) | 99,9° perc. mediano **7,7 m/s** (picco mediano 8,5) |
| palla rasoterra | regressione mediana t = kick + d/v su 11.764 passaggi riusciti (`ball_model.py`) | v = **16,07 m/s**, kick = **0,49 s** |
| palla alta | regressione mediana su 2.713 alti | t = **0,84 + 0,046·d** s |

## Modello per l'esito

La copertura C = 1 − ∏(1 − p_i) e' la probabilita' che almeno un difensore arrivi a contendere.
Non e' la probabilita' di vincere il pallone. Il legame si stima a parte:
logit P(difesa vince) = α + β · logit C(θ). α e β assorbono frequenza di base (7% sui rasoterra)
e selezione (il portatore sceglie compagni liberi); θ descrive solo chi arriva prima.

## Il percorso, compresi i tentativi scartati

1. **C come probabilita' di vittoria, senza collegamento** (`fit_params.py`, prima versione):
   per far coincidere C con il 7% l'ottimizzatore rallentava i difensori (reazione 1,36 s,
   4,6 m/s) e l'AUROC fuori campione scendeva da 0,848 a 0,787. Scartato: modello sbagliato.
2. **Collegamento logistico + ottimizzatore a gradiente**: parametri sul bordo (3 m/s, margine
   −1 s), profili incoerenti (con v = 7 una soluzione peggiore della letteratura stessa): la
   superficie ha piu' minimi locali. Scartato il metodo, non il modello.
3. **Griglia con selezione annidata per partita** (`grid_params.py`): in ogni fold si sceglie
   θ sulle 16 partite di training e si valuta sulle 4 escluse; il collegamento e' stimato sul
   training anche per la letteratura (confronto equo). Con il modello classico (subito a v_max)
   l'ottimo dava velocita' efficace 3,5–4,5 m/s (profilo piatto). In una scena di prova questo
   rendeva sempre aperto il lancio alle spalle anche con la linea che scappa a 5 m/s: un
   difensore gia' lanciato veniva trattato come se andasse a 4 m/s. La velocita' bassa simulava
   l'accelerazione che il modello non ha.
4. **Modello con accelerazione** (`geometry.time_to_point`, `cfg.accel`): il difensore parte
   dalla componente della sua velocita' verso il punto e accelera fino a v_max (misurata, 7,7).
   Griglia su reazione, accelerazione, incertezza, margine: ottimo interno per accelerazione
   (3 m/s²), incertezza (0,2 s), margine (0,5 s); reazione sul limite fisico di 0 s. Stessa
   scelta in tutti e 5 i fold.

Reazione 0 s: lo stato e' nel frame prima del calcio e i difensori leggono il passaggio mentre
il portatore lo prepara. Gli 0,7 s della letteratura valgono per uno stimolo inatteso. Limite:
i parametri sono stimati sui passaggi eseguiti; applicarli alle opzioni non servite e'
un'estrapolazione.

## Risultati fuori campione (GroupKFold per partita)

| | AUROC rasoterra | log-loss rasoterra | AUROC alti | log-loss alti |
|---|---:|---:|---:|---:|
| letteratura (v0.2) | 0,848 | 0,2020 | 0,624 | 0,667 |
| letteratura, alto v1 | – | – | 0,639 | 0,644 |
| velocita' costante stimata (scartata) | 0,861 | 0,1885 | – | – |
| **accelerazione, parametri stimati** | **0,854** | **0,1916** | – | – |
| accelerazione + alto v1 | – | – | 0,640 | 0,643 |
| **accelerazione + gara** | – | – | **0,648** | 0,650 |

Variante gara: il fattore duello stimato e' 1,0 (il dato non sostiene una riduzione), quindi la
gara si riduce a "il difensore deve arrivare prima di chi gioca il pallone, senza margine".

## Parametri finali

`reaction_time=0.0, v_max=7.7, accel=3.0, sigma=0.2, reception_slack=0.5, kick_time=0.487,
ball_speed=16.07, air_time_intercept=0.839, air_time_per_m=0.0457, aerial_mode="race", air_duel=1.0`

## Effetto sulla pipeline intera (24 novembre 2026, notte)

Quattro run nello stesso ambiente (tabelle in `../aerial_passes/run_compare/`,
`confronto_finale.txt`, script `../aerial_passes/compare_final.py`).

| | v0.2 | alto v1 | stimati | stimati + gara |
|---|---:|---:|---:|---:|
| corsa → tiro, OR risposta prima | 0,861 | 0,857 | 0,886 | 0,911 |
| opzioni coperte → tiro (corse) | 0,901 | 0,901 | 0,900 | 0,944 |
| portatore → perdita palla | 1,242 | 1,248 | 1,232 | 1,236 |
| partita per partita, corsa → tiro (AUROC) | 13/20 | 13/20 | 13/20 | 14/20 |
| split-half DRF / DRF_opt | 0,61 / 0,73 | 0,59 / 0,68 | 0,67 / 0,61 | 0,48 / 0,58 |
| liberta' del runner → ricevuta | 0,724 | 0,719 | 0,703 | 0,668 |
| corse `behind`: liberta' → ricevuta | 0,849 | 0,844 | 0,756 | 0,683 |
| R² dell'attesa X̂ | 0,46 | – | 0,29 | 0,36 |

**Lettura.** I parametri stimati descrivono meglio il singolo passaggio (AUROC 0,848 → 0,854),
ma la metrica a livello di squadra peggiora: effetti piu' deboli, meno stabili da una meta' delle
partite all'altra, e la liberta' del runner predice peggio chi viene servito. Sono stimati in un
momento preciso (il frame prima di un passaggio eseguito, quando i difensori lo hanno gia' letto:
reazione 0 s) e applicati a ogni frame e a ogni opzione, anche quelle mai giocate. La variante
gara rende piu' "libere" le corse in profondita' (0,25 → 0,40) ma quella liberta' predice peggio.

**Conclusione.** Per la pipeline principale si tengono i parametri della letteratura (v0.2).
Il risultato utile e' un altro: **le conclusioni principali reggono in tutte e quattro le
varianti** (risposta → meno tiri con OR < 1 e p < 0,05; pressione → recupero palla, OR ≈ 1,24;
13–15 partite su 20; split-half DRF sempre > 0,48). E' l'analisi di sensibilita' che mancava.
