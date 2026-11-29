"""Measure actual formatted prompt and supervised target token counts on matched rows."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from contracts import CONDITIONS
from sft import encode_example


def run(args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = [json.loads(line) for line in args.data.read_bytes().splitlines()]
    random.Random(args.seed).shuffle(rows)
    pilot_ids = {row["id"] for row in rows[:args.pilot_rows]}
    stats = defaultdict(Counter)
    maxima = defaultdict(int)
    for row in rows:
        for condition in CONDITIONS:
            ids, boundary = encode_example(tokenizer, row, condition, args.max_seq)
            buckets = ["full", f"client-{row['client']}"]
            if row["id"] in pilot_ids:
                buckets.append("matched-sft-prefix")
            for bucket in buckets:
                stats[bucket, condition].update({
                    "examples": 1, "prompt_tokens": boundary, "target_tokens_including_eos": len(ids)-boundary,
                    "unbatched_sequence_tokens": len(ids),
                })
                maxima[bucket, condition] = max(maxima[bucket, condition], len(ids))
    result = {}
    for (bucket, condition), sums in sorted(stats.items()):
        result.setdefault(bucket, {})[condition] = dict(
            sums, longest_sequence=maxima[bucket, condition],
            ratio_vs_brief=stats[bucket, "brief"]["unbatched_sequence_tokens"]/sums["unbatched_sequence_tokens"],
        )
    value = {
        "scope": "Exact deployed tokenizer and real rendered chat prompts, including operand lists, grammar instructions, and end-of-turn label. Excludes batch padding, GPU operations, execution, and quality.",
        "seed": args.seed, "pilot_rows": args.pilot_rows, "groups": result,
    }
    with args.out.open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--seed", type=int, default=1290931)
    p.add_argument("--pilot-rows", type=int, default=1024)
    p.add_argument("--max-seq", type=int, default=768)
    run(p.parse_args())
