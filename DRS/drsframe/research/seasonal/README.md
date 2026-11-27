# Aggregati stagionali, robustezza senza Auckland, corsa contro risposta (25 novembre 2026)

Prove di studio sulla run v0.2 (parametri della letteratura). Gli script usano percorsi del mio
ambiente di lavoro (`/home/claude/...`, `/mnt/user-data/...`): vanno adattati per rigirarli.

## 1. Le 20 partite rappresentano la stagione? (`representativeness.py`, `reliability.py`)

Stessa misura calcolata nelle 20 partite (eventi dinamici) e sulla stagione (aggregati SkillCorner):
quote dei 10 tipi di corsa senza palla, passaggi riusciti, quota di passaggi lunghi.

- **Medie di lega: coincidono** (passaggi riusciti 83,5% contro 83,4%; behind 7,8% contro 7,9%;
  support 16,8% contro 16,8%). Scarti sistematici su run_ahead (27% contro 30%) e dropping_off
  (11% contro 9%): possibile differenza di definizione tra eventi e aggregati.
- **Classifica tra squadre: concorda poco** (Spearman da −0,27 a 0,53, nessuno significativo).
- **Perche'**: da una partita all'altra la quota di una squadra varia da 1,4 a 9 volte piu' delle
  differenze tra squadre. Con 2–3 partite la correlazione attesa anche con un campione perfetto
  sarebbe 0,49–0,80 (attendibilita' delle medie di squadra). L'osservato e' sotto (media ~0,25):
  il profilo tattico di una squadra non si ricava da poche partite.
- **Il profilo fisico invece si'**: la corsa fuori possesso misurata sul nostro tracking concorda
  con gli aggregati stagionali (Spearman 0,95 metri al minuto, 0,84 alta intensita', 0,77 sprint).

## 2. Senza le 7 partite di Auckland (`without_auckland.py`)

| | 20 partite | senza Auckland (13) |
|---|---:|---:|
| corsa → tiro, OR risposta prima (p) | 0,861 (0,001) | 0,854 (0,024) |
| possesso → tiro, OR (p) | 0,926 (0,021) | 0,945 (0,135) |
| copertura opzioni → tiro, OR (p) | 0,901 (0,002) | 0,895 (0,011) |
| pressione → perdita palla, OR (p) | 1,242 (6e-9) | 1,253 (2e-6) |
| partita per partita, corsa → tiro | 13/20 | 8/13 |
| partita per partita, perdita palla | 16/20 | 10/13 |
| split-half DRF / DRF_opt / DRF_car | 0,61 / 0,73 / 0,53 | 0,54 / 0,77 / 0,35 |

Reggono tutti con effetti quasi identici, tranne possessi → tiro (gia' il piu' debole).

## 3. Chi difende meglio corre di piu' o corre meglio? (`running_vs_drf.py`, `direction_sensitivity.py`)

**Stagione (13 squadre, aggregati fuori possesso)** — Spearman [IC bootstrap]:

| | DRF_opt (copertura linee) | DRF_car (pressione portatore) | tiri concessi |
|---|---:|---:|---:|
| metri al minuto | +0,25 [−0,43, +0,78] | +0,53 [+0,07, +0,76] | −0,65 [−0,94, −0,11] |
| alta intensita' al minuto | +0,24 [−0,36, +0,77] | **+0,75 [+0,40, +0,93]** | −0,52 [−0,82, −0,02] |
| sprint al minuto | +0,19 [−0,40, +0,67] | **+0,77 [+0,42, +0,92]** | −0,38 [−0,77, +0,17] |

**Nostre partite (40 squadre-partita, tracking, fuori possesso, portiere escluso)** — coefficiente
standardizzato a parita' di carico [IC bootstrap per partita]:

| | DRF_opt | DRF_car |
|---|---:|---:|
| metri al minuto | +0,02 [−0,40, +0,36] | **+0,63 [+0,35, +0,89]** |
| alta intensita' al minuto | +0,02 [−0,31, +0,31] | **+0,53 [+0,29, +0,79]** |
| quota di alta intensita' verso la palla | **−0,36 [−0,59, −0,12]** | +0,07 [−0,22, +0,25] |
| quota di alta intensita' verso la propria porta | **+0,36 [+0,12, +0,66]** | +0,02 [−0,24, +0,34] |

Direzione robusta alla soglia d'angolo (cos 0,3 / 0,5 / 0,7: verso la palla −0,27 / −0,36 / −0,42;
verso la porta +0,30 / +0,36 / +0,39, tutti con IC lontano da 0).

**Lettura.** Pressare il portatore e' questione di *quanto* si corre: piu' alta intensita' e sprint.
Coprire le linee di passaggio non dipende da quanto si corre ma da *dove*: le squadre che coprono
meglio dedicano una quota maggiore della corsa intensa a rientrare verso la propria porta, e
una minore ad attaccare la palla. E' coerente con i due canali (copertura → meno tiri, pressione
→ recupero palla).

**Cautele.** Nel tracking la relazione e' in parte meccanica: le stesse velocita' entrano nel calcolo
dei tempi di intercetto. Il livello stagionale non lo e' (altre partite, calcolo di SkillCorner)
e conferma il legame volume → pressione, ma non contiene la direzione. 13 squadre e 40
squadre-partita: risultati descrittivi, non causali; piu' test sulle stesse tabelle.
