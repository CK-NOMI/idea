#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -lt 6 ]; then
  echo 'usage: run_engine.sh RUN_ID ARM VERSIONS SPLIT REPEATS MODES [bench.py options]' >&2
  exit 2
fi
run_id=$1
arm=$2
versions=$3
split=$4
repeats=$5
modes=$6
shift 6
case "$run_id" in
  *[!a-zA-Z0-9/_-]*|*..*|/*) echo 'unexpected run ID' >&2; exit 2;;
esac
result_dir="results/$run_id"
tag=${run_id//\//-}
if [ -e "$result_dir" ] || [ -e "logs/$tag.log" ]; then
  echo "Run ID already exists: $run_id" >&2
  exit 2
fi
mkdir -p "$(dirname "$result_dir")" logs cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT="$PWD/cache/vllm" TRITON_CACHE_DIR="$PWD/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" FLASHINFER_WORKSPACE_BASE="$PWD/cache/flashinfer"
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
dataset=data/data.jsonl
if [ "$split" = next_train ]; then dataset=data/continuation.jsonl; fi
args=(--model models/qwen --data "$dataset" --arm "$arm" --versions "$versions" --split "$split"
  --repeats "$repeats" --modes "$modes" --snapshots results/training/snapshots.pt
  --audit results/weight_audit.json --out "$result_dir")
printf '%q ' vllm-env/bin/python -u -B code/bench.py "${args[@]}" "$@" > "logs/$tag.command"
printf '\n' >> "logs/$tag.command"
status=0
TIMEFORMAT='real_seconds=%3R user_seconds=%3U sys_seconds=%3S'
{ time vllm-env/bin/python -u -B code/bench.py "${args[@]}" "$@" > "logs/$tag.log" 2>&1; } 2> "logs/$tag.process-time" || status=$?
echo "$status" > "logs/$tag.exit"
exit "$status"
