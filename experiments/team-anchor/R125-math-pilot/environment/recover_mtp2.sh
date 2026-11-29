#!/usr/bin/env bash
# Isolated, identical-configuration resumes after the observed asynchronous CUDA failure.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -ne 2 ]; then echo "usage: recover_mtp2.sh {cal|test} ORIGINAL_GROUP"; exit 2; fi
split=$1
group=$2
case "$split" in cal|test) ;; *) exit 2;; esac
case "$group" in *[!a-zA-Z0-9_-]*|'') exit 2;; esac
prefix=$group
tag=$prefix-mtp2
prev="results/$prefix/mtp2"
if [ "$(cat "logs/$tag.exit")" != 0 ]; then
  telemetry="logs/$group-recovery-gpu.csv"
  test ! -e "$telemetry"
  nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory,memory.used,utilization.gpu,pstate --format=csv -l 2 > "$telemetry" &
  monitor_pid=$!
  trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
fi
for n in $(seq 1 12); do
  if [ "$(cat "logs/$tag.exit")" = 0 ]; then
    test -f "$prev/run_summary.json"
    echo "$prev"
    exit 0
  fi
  grep -qi 'illegal memory access' "logs/$tag.log" || exit 3
  nprev=$(wc -l < "$prev/bench_runs.jsonl")
  prefix=$group-recovery-$n
  tag=$prefix-mtp2
  next="results/$prefix/mtp2"
  if bash environment/run_engine.sh "$prefix/mtp2" mtp2 cloud,minus,plus "$split" 3 greedy,sample --profile --resume-from "$prev/bench_runs.jsonl"; then
    echo "$next"
    exit 0
  fi
  nnext=$(wc -l < "$next/bench_runs.jsonl")
  # A repeat failure before any new complete observation needs diagnosis.
  [ "$nnext" -gt "$nprev" ] || exit 4
  prev=$next
done
exit 5
