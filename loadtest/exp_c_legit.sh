#!/bin/sh
# Rate-limit experiment C, NORMAL-USER side (owner: C). Run on loadgen (whitelisted).
#
# 4 normal users at a steady pace measure the latency they get:
#   baseline         2 req/s each (8 req/s, about 20% of the VM's 38 req/s)
#   smoothing N=10   0.25 req/s each (1 req/s, about 20% of the VM's 4.5 req/s)
# The measurement windows sit inside the attacker's flood (exp_c_attacker.sh):
#   baseline  t=40..160 s,  smoothing  t=245..365 s
#
#     sh loadtest/exp_c_legit.sh none        # no attacker running
#     sh loadtest/exp_c_legit.sh unlimited   # started right after the attacker script
#     sh loadtest/exp_c_legit.sh limited
set -e
SCENARIO=${1:?usage: exp_c_legit.sh none|unlimited|limited}
HOST=${HOST:-http://10.142.0.2:8080}
PY=${PY:-$HOME/venv/bin/python}
OUT=results/expc_legit.csv
START=$(date +%s)
wait_until() { while [ $(( $(date +%s) - START )) -lt "$1" ]; do sleep 1; done; }

run() {  # config, rate per user
  $PY -u -m loadtest.run_bench --host "$HOST" --machine e2-standard-2 --workers 2 \
    --configs "$1" --users 4 --rate "$2" --duration 140 --warmup 20 --pause 0 \
    --label "legit_$SCENARIO" --out "$OUT"
}
wait_until 20
echo "[legit $SCENARIO] t=20 baseline"
run baseline:none:1 2
wait_until 225
echo "[legit $SCENARIO] t=225 smoothing N=10"
run gaussian:none:10 0.25
echo "[legit $SCENARIO] done"
