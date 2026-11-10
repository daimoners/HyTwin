#!/bin/bash
# SOC iniziale casuale, seed 0-3 in parallelo (rete grande, 300k, 4 ambienti); poi valutazione contro output/t3_ref/nuovi_s0-3.
cd ~/HyTwin && export OMP_NUM_THREADS=1 PYTHONPATH=~/HyTwin; OUT=output/t3_soc4; mkdir -p $OUT
for seed in 0 1 2 3; do mkdir -p $OUT/soc_s$seed
  .venv/bin/python ~/t3_script/t3_cov_train.py soc $seed $OUT/soc_s$seed > $OUT/soc_s$seed/train_log.txt 2>&1 &
done
wait; echo "$(date +%T) training fatti" >> $OUT/progress.txt
.venv/bin/python ~/t3_script/t3_soc4_eval.py 2>&1 | grep -v -i warn > $OUT/eval.txt; echo "$(date +%T) TUTTO FATTO" >> $OUT/progress.txt
