#!/usr/bin/env bash
set -u
arm=$1
root=../hfl-math-pilot-01
export PYTHONPATH="$PWD/$root/code" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT="$PWD/$root/cache/vllm" TRITON_CACHE_DIR="$PWD/$root/cache/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/$root/cache/inductor" FLASHINFER_WORKSPACE_BASE="$PWD/$root/cache/flashinfer"
cmd=( "$root/vllm-env/bin/python" -u -B code/action_screen.py --model "$root/models/qwen" --archive "$root/results/training/snapshots.pt" --data data/action-cohort.jsonl --engine "$arm" --out "results/short-$arm" )
printf "%q " "${cmd[@]}" > "logs/short-$arm.command"
printf "\n" >> "logs/short-$arm.command"
{ time "${cmd[@]}" > "logs/short-$arm.log" 2>&1 ; } 2> "logs/short-$arm.wall"
status=$?
echo "$status" > "logs/short-$arm.exit"
exit "$status"
