export PYTHONPATH="$PWD/code:$PWD/../hfl-math-pilot-01/code"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
../hfl-math-pilot-01/train-env/bin/python -u -B code/fixed_prefix.py logits --model ../hfl-math-pilot-01/models/qwen --archive results/sync/snapshots.pt --native results/native-point.jsonl --out results/fixed-target.json
