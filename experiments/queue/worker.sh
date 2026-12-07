#!/bin/bash
# Uso: worker.sh principale|secondaria   (un worker = un addestramento alla volta; più worker = più slot)
# La coda sta sulla macchina principale (alias SSH 'principale'). PRE = prefisso dei comandi (es. nice), POOL = processi di valutazione.
H=$1; export RUOLO=$1; B=$HOME/t3_night; export OMP_NUM_THREADS=1
PRE=${PRE:-}; POOL=${POOL:-4}
if [ "$H" = principale ]; then ICA="bash"; QD=$HOME/t3_night; else ICA="ssh principale bash"; QD=t3_night; fi
while true; do
  read -r job args <<< "$($ICA $QD/claim.sh $H)"
  [ -z "$job" ] && break
  out=$B/results/$job; mkdir -p $out; echo "$H $args" > $out/job.txt
  code=$HOME/HyTwin; [[ "$args" == *code=orig* ]] && code=$HOME/HyTwin_orig
  ok=1
  if [[ "$args" != *classico=1* && "$args" != *robust=1* ]]; then
    (cd $code && PYTHONPATH=$code $PRE $HOME/HyTwin/.venv/bin/python $B/night.py train out=$out $args) >> $out/log.txt 2>&1 || ok=0
  fi
  if [ $ok = 1 ]; then
    (cd $HOME/HyTwin && PYTHONPATH=$HOME/HyTwin $PRE .venv/bin/python $B/night.py eval out=$out pool=$POOL $args) >> $out/log.txt 2>&1 || ok=0
  fi
  [ "$H" != principale ] && rsync -a $out principale:t3_night/results/
  if [ $ok = 1 ]; then $ICA $QD/mark.sh $H $job done; else $ICA $QD/mark.sh $H $job failed; fi
done
echo "$(date +%F_%T) $H worker finito" >> $B/worker_end.txt
