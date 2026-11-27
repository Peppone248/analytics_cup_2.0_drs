# Carico contro risposta: perché il DRF scende col carico?

Prove di studio (24 novembre 2026) sulla run drsframe v0.2 in `out/run/`
(620.378 frame, 27.982 attacchi, 40 squadre-partita). Non fanno parte della pipeline.

Esecuzione dalla root della repo: `python DRS/drsframe/research/load_vs_response/test_A.py`
(opzione `--run` per un'altra cartella di risultati). Servono `pyarrow`, `scipy`, `statsmodels`.

Punto di partenza: DRF vs carico (pericolo medio subito) ρ = −0.24 (p 0.13); DRF_opt ρ = −0.32 (p 0.05).

| test | domanda | esito |
|---|---|---|
| A | X̂ sbaglia di più negli attacchi pericolosi? | **No.** Errore entro ±2% in ogni decile di X̂; per squadra-partita X = 1.11·X̂, CI [0.91, 1.31] |
| B1 | Difendere male prima di un attacco ne alza il pericolo misurato? | **Sì.** Corse −0.10 log-pericolo per sd di R_pre (p 4e-5); possessi −0.03 (p 2e-6) |
| B2 | Con un carico esogeno (forza d'attacco dell'avversario nelle altre partite)? | DRF ρ = **+0.07** (p 0.67): la correlazione sparisce |
| C | La risposta cala dopo 10' di assedio? | **No.** −0.01 sd, CI [−0.10, +0.08]; placebo 10' dopo 0.00; nessun calo col minuto |

Lettura: il DRF non dipende dal carico. La debole correlazione negativa nasce dal fatto che
il pericolo misurato (EPV, xThreat) vede anche la difesa.

Domanda aperta: DRF_opt vs X̂ concesso dall'avversario nelle altre partite ρ = −0.39 (p 0.01).
X̂ conosce la situazione d'attacco ma non chi attacca. Indizio fragile (n = 39, 1 test su 4).
