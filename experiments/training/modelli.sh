set -e; cd ~/t3_modelli; mkdir -p vecchi_prima_correzioni_2-11; mv 1_* 2_* 3_* 4_* 5_* 6_* LEGGIMI.txt vecchi_prima_correzioni_2-11/; R=~/t3_night/results
cp_g(){ mkdir -p $1; for d in $(ls $R | grep -E "^3..__$2_s[0-9]$"); do s=${d##*_s}; cp $R/$d/$3 $1/seed$s.zip; done; }
cp_g 1_migliore_costo_previsioni_8M P1_fc_8M ckpt_8000000.zip
cp_g 2_due_fasi_co2_8M+2M PT_duefasi ckpt_2000000.zip
cp_g 3_senza_previsioni_3M P0_noprev_3M ckpt_3000000.zip
cp_g 4_gas_tubi_previsioni_3M PX_fc_tubi_3M ckpt_3000000.zip
cat > LEGGIMI.txt <<'EOF'
Modelli RL consigliati (Task 3, punto 5), riaddestrati la notte 3-4/11 con le correzioni
temperatura stack (778c0d4) e bilancio con valori fisici (f72d4ad); elettrolizzatore invariato. Codice task3 @ 37a0027.
PPO (stable-baselines3 2.9.2), rete grande, gamma 0,99. seedN.zip = checkpoint finale del seed N.
Valutazione: 15 simulazioni da 30 giorni (seed 4000-4014) + 30 giornate singole (seed 2000-2029), costo contando H2 a 1,5 EUR/kg.
Classico: 70.087 EUR (30 g, 15 sim; 60.277 sulle prime 5), 2.443 EUR/giorno; CO2 173.881 kg (30 g, 15 sim).
Seed migliore = costo 30 g piu basso.

1_migliore_costo_previsioni_8M  previsioni rumorose, episodi 1 giorno, 8M step (~7 h), 6 seed; migliore seed1
                                30 g 65.441 (-6,6%), CO2 -11,9%; giornata 1.742 (-29%)
2_due_fasi_co2_8M+2M            seed corrispondente di 1 + 2M step con episodi 10 giorni (+2,8 h), 6 seed; migliore seed1
                                30 g 65.425 (-6,7%), CO2 -13,7%; giornata 1.706 (-30%)
3_senza_previsioni_3M           nessuna previsione, 3M step (~2,4 h), 6 seed; migliore seed3
                                30 g 71.371 (+1,8%), CO2 -11,9%; giornata 1.872 (-23%)
4_gas_tubi_previsioni_3M        previsioni + H2 in transito nei tubi (oss. 134), 3M step, 4 seed; migliore seed2
                                30 g 66.484 (-5,1%), CO2 -10,2%; giornata 1.754 (-28%)
                                NON caricabile da NetworkRLController/dashboard: osservazione dei tubi solo in ~/t3_night/night.py (pipeobs=1)

1-3 caricabili da NetworkRLController e dalla dashboard (forecast rilevato dalla dimensione dell'osservazione).
Rivalutare: ~/t3_night/night.py eval (forecast=noisy per 1,2,4 + pipeobs=1 per 4; none per 3).
vecchi_prima_correzioni_2-11/: modelli precedenti, addestrati con il bug dei sensori: risultati non confrontabili.
EOF
ls -R | head -40
