#!/bin/bash
# Sulla macchina secondaria: ogni 2 ore copia risultati, coda e log della principale (snapshot), finché c'è lavoro.
while true; do
  mkdir -p ~/t3_night/backup_principale
  rsync -a principale:t3_night/results principale:t3_night/log.txt principale:t3_night/queue principale:t3_night/running principale:t3_night/done principale:t3_night/failed ~/t3_night/backup_principale/ 2>/dev/null
  echo "$(date +%F_%T) backup" >> ~/t3_night/backup.log
  sleep 7200
done
