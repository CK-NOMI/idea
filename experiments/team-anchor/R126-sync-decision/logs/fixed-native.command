export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/code:$PWD/../hfl-math-pilot-01/code"
export VLLM_CACHE_ROOT="$PWD/../hfl-math-pilot-01/cache/vllm" TRITON_CACHE_DIR="$PWD/../hfl-math-pilot-01/cache/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/../hfl-math-pilot-01/cache/inductor" FLASHINFER_WORKSPACE_BASE="$PWD/../hfl-math-pilot-01/cache/flashinfer"
../hfl-math-pilot-01/vllm-env/bin/python -u -B code/fixed_prefix.py propose --model ../hfl-math-pilot-01/models/qwen --archive results/sync/snapshots.pt --bank ../hfl-math-pilot-01/results/training/train_rollouts.jsonl --out results/native-point.jsonl
