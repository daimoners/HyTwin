#!/bin/bash
# Sulla macchina principale. Uso: mark.sh HOST JOB done|failed
cd ~/t3_night && mv running/$2 $3/ && echo "$(date +%F_%T) $1 $3 $2" >> log.txt
