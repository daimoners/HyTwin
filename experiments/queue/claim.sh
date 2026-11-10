#!/bin/bash
# Sulla macchina principale. Uso: claim.sh HOST  -> stampa "JOB ARGS" del primo job in coda (spostato in running/) o niente.
cd ~/t3_night
for f in $(ls queue | sort); do
  if mv queue/$f running/$f 2>/dev/null; then echo "$f $(cat running/$f)"; echo "$(date +%F_%T) $1 start $f" >> log.txt; exit 0; fi
done
