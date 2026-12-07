#!/bin/bash
# 8 addestramenti in parallelo (rete grande, 300k, 4 ambienti): nuovi (YAML) vs pilota (13/25/500), seed 0-3; poi valutazione.
cd ~/HyTwin && export OMP_NUM_THREADS=1; OUT=output/t3_ref; mkdir -p $OUT
PIL="--reward ref_cost_eur_step=13 --reward ref_co2_kg_step=25 --reward ref_curtail_kw=500"
for seed in 0 1 2 3; do for arm in nuovi pilota; do
  args=""; [ $arm = pilota ] && args=$PIL; mkdir -p $OUT/${arm}_s$seed
  ( s=$(date +%s); .venv/bin/python -m train --config config/italy_network_large.yaml --timesteps 300000 --n-envs 4 --n-steps 576 --device cpu \
      --seed $seed --save $OUT/${arm}_s$seed/model $args > $OUT/${arm}_s$seed/train_log.txt 2>&1; echo "durata_s $(( $(date +%s) - s ))" >> $OUT/${arm}_s$seed/train_log.txt ) &
done; done
wait; echo "$(date +%T) training fatti" >> $OUT/progress.txt
.venv/bin/python ~/t3_script/t3_ref_eval.py 2>&1 | grep -v -i warn > $OUT/eval.txt; echo "$(date +%T) TUTTO FATTO" >> $OUT/progress.txt
