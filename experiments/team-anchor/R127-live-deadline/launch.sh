#!/usr/bin/env bash
set -u
arm=$1
run=$2
shift 2
root=../hfl-math-pilot-01
export PYTHONPATH="$PWD/code:$PWD/$root/code" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT="$PWD/$root/cache/vllm" TRITON_CACHE_DIR="$PWD/$root/cache/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/$root/cache/inductor" FLASHINFER_WORKSPACE_BASE="$PWD/$root/cache/flashinfer"
cmd=( "$root/vllm-env/bin/python" -u -B code/live_trace.py --model "$root/models/qwen" --archive "$root/results/training/snapshots.pt" --data data/test.jsonl --arm "$arm" --out "results/$run" "$@" )
printf "%q " "${cmd[@]}" > "logs/$run.command"
printf "\n" >> "logs/$run.command"
{ time "${cmd[@]}" > "logs/$run.log" 2>&1 ; } 2> "logs/$run.wall"
status=$?
echo "$status" > "logs/$run.exit"
exit "$status"
