#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -ne 3 ]; then
  echo "usage: run_locked_grid.sh {test|controls} OUTPUT_GROUP ARMS_CSV" >&2
  exit 2
fi
task=$1
group=$2
arms=$3
case "$group" in *[!a-zA-Z0-9_-]*|'') exit 2;; esac
IFS=, read -r -a engines <<< "$arms"
for arm in "${engines[@]}"; do
  case "$arm" in ar|lookup2|lookup4|mtp1|mtp2) ;; *) exit 2;; esac
done
case "$task" in
  test) versions=cloud,minus,plus; options=(--profile);;
  controls) versions=client0,client1,client2,client3,edge0,edge1,cloud,flat,ordinary_flat,base
            options=(--matched-controls);;
  *) exit 2;;
esac
telemetry=logs/$group-gpu.csv
if [ -e "$telemetry" ]; then echo "Output group exists" >&2; exit 2; fi
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory,memory.used,utilization.gpu,pstate --format=csv -l 2 > "$telemetry" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
for arm in "${engines[@]}"; do
  bash environment/run_engine.sh "$group/$arm" "$arm" "$versions" test 3 greedy,sample "${options[@]}"
done
