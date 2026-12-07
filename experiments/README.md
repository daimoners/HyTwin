# Script degli esperimenti del tirocinio (Task 3 e 4)

Questa cartella raccoglie gli script usati per addestrare, valutare e analizzare l'agente RL della rete durante il tirocinio (ottobre–novembre 2026). Sono copie degli script così come sono stati eseguiti, non codice mantenuto. Non fanno parte del pacchetto `hytwin` e non hanno test.

I risultati, il perché di ogni prova e le conclusioni sono nel report tecnico del tirocinio. Questo file spiega dove si trova ogni script e come rifare le prove.

## Cose da sapere prima di usarli

- Vanno lanciati dalla radice del repository (`~/HyTwin`) con la sua `.venv`. Leggono la configurazione da `config/italy_network_large.yaml` o `config/italy_network_pilot.yaml`.
- Molti script si aspettano cartelle fisse:
  - `output/t3_*` per le prove su WSL;
  - `~/t3_night/results/<lavoro>/` per la coda dei lavori;
  - `~/t3_modelli/` per i modelli scelti.
- Gli addestramenti lunghi e le valutazioni sono stati fatti su macchine Linux più potenti, con una coda di lavori condivisa tra due macchine: una principale, che tiene la coda, e una secondaria, che prende i lavori via SSH (alias `principale` in `~/.ssh/config`).
- Il simulatore è cambiato durante il lavoro e ogni gruppo di prove è legato al suo commit:

  | Prove | Codice |
  |---|---|
  | prova lunga 29–31/10 | `f256641` |
  | notte 2→3/11 | `dac3f71` |
  | notte 3→4/11 e Task 4 | `0df5f27` e successivi, con temperatura `84c208a` e bilancio fisico `2fb5e02` |

  I numeri precedenti a `2fb5e02` non sono confrontabili in valore assoluto con quelli finali.
- La valutazione standard usa sempre le stesse condizioni:
  - 30 giornate singole (seed 2000–2029);
  - 5 simulazioni continue da 30 giorni (seed 4000–4004), 15 per i modelli finali (4000–4014);
  - agente deterministico.

  Il costo è `costo di rete + riduzione dei carichi × 0,20 €/kWh − 1,5 €/kg × variazione dell'H2 immagazzinato`.

## Cartelle

| Cartella | Contenuto |
|---|---|
| `queue/` | coda dei lavori su due macchine (prova lunga, notte 2, notte 3, pilota) |
| `training/` | addestramenti lanciati a mano, e raccolta dei modelli scelti |
| `eval/` | valutazioni e diagnosi fuori dalla coda |
| `analysis/` | analisi dei risultati della coda (tabelle, t appaiati per seed) |
| `forecast/` | sviluppo delle previsioni per sito (punto 3 del Task 3) |
| `lp/` | ottimo con programmazione lineare e dispatch ottimo per passo |
| `video/` | registrazione di una giornata e video o GIF per report e presentazione |
| `early/` | prime prove del Task 3 su WSL (correzioni, scale della ricompensa, spazio delle azioni, valore dell'H2, durata degli episodi) |

## La coda dei lavori (`queue/`)

Un lavoro è un file in `~/t3_night/queue/`. Il nome è `priorità__nome`, il contenuto sono gli argomenti `CHIAVE=VALORE` di `night.py`.

1. Generare la coda:

   ```
   python make_queue3.py ~/t3_night/queue
   ```

   `make_queue.py` è la prova lunga, `make_queue2.py` la notte 2.
2. Avviare i worker, uno per sessione tmux. Sulla macchina principale:

   ```
   bash ~/t3_night/worker.sh principale
   ```

   Sulla secondaria:

   ```
   bash ~/t3_night/worker.sh secondaria
   ```

   I worker della secondaria prendono i lavori via SSH (`claim.sh`), segnano l'esito (`mark.sh`) e copiano i risultati sulla principale. `backup.sh` gira sulla secondaria e copia i risultati della principale ogni 2 ore. Le variabili `PRE` (prefisso dei comandi, per esempio `nice -n 19`) e `POOL` (processi di valutazione) servono a rispettare i limiti di uso della macchina.
3. Per ogni lavoro `night.py train` addestra e salva i checkpoint, poi `night.py eval` li valuta tutti. I risultati finiscono in `results/<lavoro>/`:
   - `eval.json`, una riga per simulazione, con costo di rete + riduzione dei carichi, CO2, domanda non servita, rinnovabile tagliata, variazione dell'H2 e mese di partenza;
   - `train.json`;
   - `log.txt`;
   - i checkpoint.

   Le chiavi di `night.py` (gamma, durata degli episodi, previsioni, iperparametri, SAC, SOC iniziale casuale, due fasi, robustezza e altre) sono descritte all'inizio del file.
4. `smoke.py` fa una prova minima di una variante: un addestramento minuscolo e una giornata di valutazione. Va lanciata prima di mettere in coda una variante nuova.

## Da risultato a script

| Risultato (sezione del report) | Script |
|---|---|
| Scale della ricompensa, VecNormalize, spazio delle azioni [−1, 1], best model (4.2, 9) | `early/t3_scales.py`, `t3_eval_scala.py`, `t3_paired.py`, `t3_paired_DC.py`, `t3_check_actions.py`, `t3_check_best.py`, `t3_curves.py` |
| Correzioni FC, DR, data di inizio, meteo, gas nei tubi (4.1) | `early/t3_fc_tank_check.py`, `t3_dr_check.py`, `t3_start_check.py`, `t3_start_terms.py`, `t3_weather_check.py`, `t3_pipe_step.py`, `t3_mass_balance.py` |
| Valore dell'H2 e problema dei 30 giorni (5.1) | `early/t3_rw_eval.py`, `t3_rw_eval7.py`, `t3_rw_eval30.py`, `t3_long_why.py` |
| Durata degli episodi e copertura degli stati (5.2, 9) | `early/t3_eplen_train.py`, `t3_eplen_eval.py`, `t3_cov_eval.py`, `training/t3_cov_train.py`, `t3_soc4_runs.sh`, `eval/t3_soc4_eval.py` |
| Riferimenti della ricompensa per rete (4.2) | `training/t3_ref_runs.sh`, `eval/t3_ref_eval.py` |
| Previsioni per sito (5.3) | `forecast/t3_fc_exog.py`, `t3_fc_shadow.py`, `t3_fc_check.py`, `t3_fc_runs.sh`, `eval/t3_fc_eval.py` |
| Prova lunga, notte 2, notte 3, pilota (5.4, 5.5, 7.1, 7.3, 7.4) | `queue/`, `analysis/an_night2.py`, `robustness_night2.py`, `season_night2.py`, `an_night3.py`, `an_pilot.py` |
| Sfruttamento del ritardo dei sensori (6) | `eval/t3_sens.py`, `t3_sens3.py` |
| Confronto per aspetti (7.2) | `eval/t4_aspetti.py`, poi `analysis/t4_aspetti_table.py` |
| Ottimo LP e dispatch ottimo per passo (8) | `hytwin/network/lp_benchmark.py` (nel pacchetto), `lp/lp_params.py`, `lp_curves.py`, `lp_try.py`, `t3_dispatch.py`, `t3_nb30.py`, `t3_nb30b.py` |
| Rinnovabile tagliata (10.3) | `eval/t3_curt.py`, `t3_soglia.py` |
| Modelli scelti in `~/t3_modelli` | `training/modelli.sh`, che scrive anche `LEGGIMI.txt` |
| Animazioni della giornata del 17/07/2024 (7.6) | `video/log_episodio.py`, `log_senza_previsione.py`, `render_video.py`, `video_brevi.py` (ffmpeg nel PATH o nella variabile `FFMPEG`) |

Esempio, il confronto per aspetti:

```
cd ~/HyTwin && source .venv/bin/activate
python experiments/eval/t4_aspetti.py t4_aspetti.json 6   # circa 6 minuti con 6 processi su una macchina a 16 thread
python experiments/analysis/t4_aspetti_table.py                      # legge t4_aspetti.json dalla cartella corrente
```

## Cosa manca

Alcuni script di analisi erano nelle cartelle temporanee di sessione e non sono stati conservati:
- l'analisi della prova lunga (`analyze.py`, `compare.py`);
- la misura di temperatura e regola dei tubi sul classico (`t3_temp.py`, `t3_pipe.py`);
- la seconda misura dei sensori (`t3_sens2.py`);
- la diagnosi del piano LP rigiocato (`lp_diag.py`).

I numeri che hanno prodotto sono nel report e nel documento di appunti. Per rifarli si può partire dagli `eval.json` della coda e dagli script di `analysis/`, che hanno la stessa struttura.
