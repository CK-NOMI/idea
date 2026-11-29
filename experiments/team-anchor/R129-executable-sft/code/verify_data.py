"""Recheck all reference targets, held-out prompt isolation, and SFT token accounting."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from build_data import canonical_question, question_client
from contracts import CONDITIONS, prompt_text, score_completion


class UserMessageOnly:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_and_isolation_checks(train, evals):
    routes = Counter()
    seen_ids = {row["id"] for row in train}
    seen_questions = {canonical_question(row["question"]) for row in train}
    for row in train:
        for condition in CONDITIONS:
            target = row["targets"][condition]
            score = score_completion(row, condition, target)
            expected_route = "program" if condition != "brief" and row["action_covered"] else "text"
            if not score["valid"] or not score["correct"] or score["route"] != expected_route:
                raise ValueError(f"{row['id']} / {condition} has an invalid reference target")
            if condition != "brief" and expected_route == "text" and target != "T:" + row["targets"]["brief"]:
                raise ValueError(f"{row['id']} targets do not have matched fallback text")
            routes[f"{condition}/{expected_route}"] += 1

    prompt_counts = Counter()
    renderer = UserMessageOnly()
    eval_keys = {"id", "question", "gold", "client", "region"}
    for filename, rows in evals.items():
        for row in rows:
            identifier = row["id"]
            qkey = canonical_question(row["question"])
            if identifier in seen_ids or qkey in seen_questions:
                raise ValueError(f"Evaluation overlap at {identifier}")
            if row.keys() != eval_keys or row["client"] != question_client(row["question"]):
                raise ValueError(f"Evaluation schema or client drift at {identifier}")
            seen_ids.add(identifier)
            seen_questions.add(qkey)
            fake = {"question": row["question"], "gold": "999999999", "targets": {"brief": "CANARY"},
                    "action_covered": True}
            for condition in CONDITIONS:
                exact = prompt_text(renderer, row, condition)
                if exact != prompt_text(renderer, fake, condition) or not exact.startswith(row["question"]):
                    raise ValueError(f"Prompt input isolation failed at {identifier} / {condition}")
                prompt_counts[filename] += 1
    return {"reference_targets_checked": dict(routes), "held_out_prompt_comparisons": dict(prompt_counts)}


def sft_token_counts(tokenizer, rows, batch_size, max_seq):
    ledger = {}
    for condition in CONDITIONS:
        lengths = []
        for row in rows:
            prompt = prompt_text(tokenizer, row, condition)
            prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
            target_len = len(tokenizer.encode(row["targets"][condition], add_special_tokens=False)) + 1
            if not prompt_len or target_len <= 1 or prompt_len + target_len > max_seq:
                raise ValueError(f"{row['id']} / {condition} exceeds the SFT budget")
            lengths.append((prompt_len, target_len))
        prompt, label = map(sum, zip(*lengths))
        padded = 0
        active_cols = 0
        for start in range(0, len(rows), batch_size):
            group = lengths[start:start + batch_size]
            padded += len(group) * max(p + y for p, y in group)
            cols = set()
            for p, y in group:
                cols.update(range(p - 1, p + y - 1))
            active_cols += len(cols)
        ledger[condition] = {
            "prompt_tokens": prompt, "response_and_eos_tokens": label, "unpadded_tokens": prompt + label,
            "padded_tokens": padded, "active_logit_columns": active_cols,
            "max_unpadded_tokens": max(p + y for p, y in lengths),
        }
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1290931)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq", type=int, default=768)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    import transformers

    audit = json.loads((args.data / "data-audit.json").read_text())
    files = {}
    for name, meta in audit["files"].items():
        path = args.data / name
        if sha(path) != meta["sha256"]:
            raise ValueError(f"Dataset checksum changed: {name}")
        files[name] = [json.loads(line) for line in path.read_text().splitlines()]
    train = files.pop("train.jsonl")
    result = reference_and_isolation_checks(train, files)
    seeded = train.copy()
    random.Random(args.seed).shuffle(seeded)
    rows = seeded[:args.batch_size * args.steps]
    if len(rows) != args.batch_size * args.steps:
        raise ValueError("Not enough fixed SFT rows for the requested schedule")
    tokenizer_hashes = {
        name: sha(args.model_tokenizer / name)
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        if (args.model_tokenizer / name).is_file()
    }
    if tokenizer_hashes.get("tokenizer.json") != audit["source"]["tokenizer_sha256"]:
        raise ValueError("Qwen tokenizer hash changed")
    tokenizer = AutoTokenizer.from_pretrained(args.model_tokenizer, local_files_only=True)
    ledger = sft_token_counts(tokenizer, rows, args.batch_size, args.max_seq)
    result.update({
        "scope": "CPU arithmetic and actual rendered-token accounting, without model execution or quality tests.",
        "model_tokenizer_files": tokenizer_hashes, "transformers": transformers.__version__,
        "sft_schedule": {"seed": args.seed, "steps": args.steps, "batch_size": args.batch_size,
                         "max_seq": args.max_seq, "example_count": len(rows)},
        "sft_token_counts": ledger,
    })
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
