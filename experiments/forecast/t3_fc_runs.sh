#!/bin/bash
# Punto 3 passo 4: forecast noisy e perfect, seed 0-3 (rete grande, 300k, 4 ambienti) in parallelo; poi valutazione.
cd ~/HyTwin && export OMP_NUM_THREADS=1; OUT=output/t3_fc; mkdir -p $OUT
for seed in 0 1 2 3; do for arm in noisy perfect; do mkdir -p $OUT/${arm}_s$seed
  ( s=$(date +%s); .venv/bin/python -m train --config config/italy_network_large.yaml --timesteps 300000 --n-envs 4 --n-steps 576 --device cpu \
      --seed $seed --forecast $arm --save $OUT/${arm}_s$seed/model > $OUT/${arm}_s$seed/train_log.txt 2>&1; echo "durata_s $(( $(date +%s) - s ))" >> $OUT/${arm}_s$seed/train_log.txt ) &
done; done
wait; echo "$(date +%T) training fatti" >> $OUT/progress.txt
.venv/bin/python ~/t3_script/t3_fc_eval.py 2>&1 | grep -v -i warn > $OUT/eval.txt; echo "$(date +%T) TUTTO FATTO" >> $OUT/progress.txt
