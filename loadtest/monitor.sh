#!/bin/sh
# Log CPU and memory of the api and nginx containers every 5 seconds (owner: C).
# Run this ON THE API VM while a benchmark runs; stop it with Ctrl+C:
#     sh monitor.sh > stats.csv
# Each row has a Unix timestamp, so it can be matched to the window_start /
# window_end columns that loadtest/run_bench.py writes.
echo "t,container,cpu_percent,mem_usage"
while true; do
  t=$(date +%s)
  sudo docker stats --no-stream --format '{{.Name}},{{.CPUPerc}},{{.MemUsage}}' |
    sed "s/^/$t,/; s/%//"
  sleep 5
done
