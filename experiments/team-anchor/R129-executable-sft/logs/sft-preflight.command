../hfl-math-pilot-01/train-env/bin/python -u -B code/sft.py --model ../hfl-math-pilot-01/models/qwen --data data/train.jsonl --out results/sft-preflight --condition bytecode --steps 2 --batch-size 8 
