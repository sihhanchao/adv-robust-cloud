#!/bin/sh
# Rate-limit experiment C, ATTACKER side (owner: C). Run on attacker-1.
#
# Floods the API with 8 closed-loop users: baseline for 180 s, then smoothing N=10
# for 180 s, on a fixed timeline that loadtest/exp_c_legit.sh follows on loadgen.
# Start this first, then start exp_c_legit.sh within 10 seconds.
#
#     sh loadtest/exp_c_attacker.sh unlimited   # attacker-1 IS on the whitelist
#     sh loadtest/exp_c_attacker.sh limited     # attacker-1 is NOT on the whitelist
set -e
SCENARIO=${1:?usage: exp_c_attacker.sh unlimited|limited}
HOST=${HOST:-http://10.142.0.2:8080}
PY=${PY:-$HOME/venv/bin/python}
OUT=results/expc_attacker.csv
START=$(date +%s)
wait_until() { while [ $(( $(date +%s) - START )) -lt "$1" ]; do sleep 1; done; }

run() {  # config, duration
  $PY -u -m loadtest.run_bench --host "$HOST" --machine e2-standard-2 --workers 2 \
    --configs "$1" --users 8 --duration "$2" --warmup 10 --pause 0 \
    --label "attacker_$SCENARIO" --out "$OUT"
}
echo "[attacker $SCENARIO] t=0 baseline flood"
run baseline:none:1 180
wait_until 200
echo "[attacker $SCENARIO] t=200 smoothing N=10 flood"
run gaussian:none:10 180
echo "[attacker $SCENARIO] done"
