#!/usr/bin/env bash
set -euo pipefail
stage=$1
pilot=${R125_HOME:-../hfl-math-pilot-01}
pilot_code=${R125_CODE:-$pilot/code}
action_code=${R128_CODE:-$PWD/deps}
model=${R129_MODEL:-$pilot/models/qwen}
export PYTHONPATH="$PWD/code:$action_code:$pilot_code" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT="$PWD/$pilot/cache/vllm" TRITON_CACHE_DIR="$PWD/$pilot/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/$pilot/cache/inductor" FLASHINFER_WORKSPACE_BASE="$PWD/$pilot/cache/flashinfer"

record() {
    local name=$1
    shift
    if [[ -e logs/"$name".log || -e logs/"$name".command || -e logs/"$name".exit ]]; then
        printf 'Log identifier already in use: %s\n' "$name" >&2
        return 2
    fi
    printf '%q ' "$@" > "logs/$name.command"
    printf '\n' >> "logs/$name.command"
    local status=0
    { time "$@" > "logs/$name.log" 2>&1; } 2> "logs/$name.wall" || status=$?
    printf '%d\n' "$status" > "logs/$name.exit"
    return "$status"
}

case "$stage" in
    preflight)
        record sft-preflight-v2 "$pilot/train-env/bin/python" -u -B code/sft.py \
            --model "$model" --data data/train.jsonl --out results/sft-preflight-v2 \
            --condition brief --steps 2 --batch-size 8
        ;;
    train)
        for condition in brief expression bytecode; do
            record "sft-$condition" "$pilot/train-env/bin/python" -u -B code/sft.py \
                --model "$model" --data data/train.jsonl --out "results/sft-$condition" --condition "$condition"
        done
        ;;
    merge)
        for condition in brief expression bytecode; do
            record "merge-$condition" "$pilot/train-env/bin/python" -u -B code/sft.py \
                --model "$model" --merge-from "results/sft-$condition/adapter.pt" --merge-dir "weights/$condition"
        done
        ;;
    evaluate)
        for condition in bytecode expression brief; do
            record "eval-$condition" "$pilot/vllm-env/bin/python" -u -B code/evaluate.py \
                --backend vllm --model "weights/$condition" --data data/test.jsonl \
                --out "results/eval-$condition" --condition "$condition" --group-size 4 --max-new-tokens 256
        done
        ;;
    *)
        printf 'Unknown stage: %s\n' "$stage" >&2
        exit 2
        ;;
esac
