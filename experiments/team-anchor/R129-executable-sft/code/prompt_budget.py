"""Count same-example SFT token budgets for two gold-free prompt renderers."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from contracts import CONDITIONS, prompt_text, question_numbers
from grounded_records import CONVENTION


MODE_TAGS = {"brief": "[GSM8K-T1]", "expression": "[GSM8K-I1]", "bytecode": "[GSM8K-B1]"}
MODES = ("frozen", "explicit_vector", "fixed_schema", "question_chat_floor", "raw_question_floor", "zero_prompt_floor")
SFT_SEED = 1290931
STEPS = 128
EFFECTIVE_BATCH = 8
MICROBATCH = 2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chat(tokenizer, message):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def render_prompt(tokenizer, row, condition, mode):
    if mode == "frozen":
        return prompt_text(tokenizer, row, condition)

    question = row["question"].strip()
    if mode == "question_chat_floor":
        return chat(tokenizer, question)
    if mode == "raw_question_floor":
        return question
    if mode == "zero_prompt_floor":
        return ""

    if mode not in {"explicit_vector", "fixed_schema"}:
        raise ValueError(f"Unknown prompt mode {mode}")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown output format {condition}")

    lines = [MODE_TAGS[condition], question]
    if condition == "brief":
        if mode == "explicit_vector":
            lines.append("Solve briefly. End with #### <answer>.")
        return chat(tokenizer, "\n".join(lines))

    values = question_numbers(question)[:26]
    lines.append("V=" + " ".join(map(str, values)))
    if mode == "fixed_schema":
        return chat(tokenizer, "\n".join(lines))

    constants = " ".join(map(str, CONVENTION))
    lines.append("C=" + constants)
    if condition == "expression":
        lines.append("P: infix + - * / and (); q0... index V, c0... index C, r0... earlier results.")
    else:
        lines.append("P: prefix binary + - * / or unary ~; a..z index V, 0..8 index C, A..Z earlier results.")
    lines.append("Separate steps with ;. Last value answers. Else T: brief solution ending in #### <answer>.")
    return chat(tokenizer, "\n".join(lines))


def encode_len(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def token_metrics(prompt_lens, target_lens):
    total_lens = [p + y for p, y in zip(prompt_lens, target_lens)]
    def padded(group_size):
        return sum(
            group_size * max(total_lens[i:i + group_size])
            for i in range(0, len(total_lens), group_size)
        )

    return {
        "prompt_tokens": sum(prompt_lens),
        "target_plus_eos_tokens": sum(target_lens),
        "total_sequence_tokens": sum(total_lens),
        "padded_microbatch_2_tokens": padded(MICROBATCH),
        "padded_if_effective_batch_8_tokens": padded(EFFECTIVE_BATCH),
        "max_sequence_tokens": max(total_lens),
        "max_prompt_tokens": max(prompt_lens),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--model-tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    import transformers

    tokenizer = AutoTokenizer.from_pretrained(args.model_tokenizer, local_files_only=True)
    train = [json.loads(line) for line in args.train.read_text().splitlines()]
    random.Random(SFT_SEED).shuffle(train)
    paired = train[:EFFECTIVE_BATCH * STEPS]
    if len(paired) != EFFECTIVE_BATCH * STEPS:
        raise ValueError("Incomplete pilot SFT batch")
    held_out = [json.loads(line) for line in args.held_out.read_text().splitlines()]
    controls = {
        name: [encode_len(tokenizer, row["targets"][name]) + 1 for row in paired]
        for name in CONDITIONS
    }
    budget = {}
    for mode in MODES:
        by_condition = {}
        for condition in CONDITIONS:
            prompt_lens = [encode_len(tokenizer, render_prompt(tokenizer, row, condition, mode)) for row in paired]
            by_condition[condition] = token_metrics(prompt_lens, controls[condition])
        budget[mode] = by_condition

    verification = {}
    for mode in ("explicit_vector", "fixed_schema"):
        checked = 0
        for row in held_out:
            question_only = {"question": row["question"], "gold": "999999999", "action_covered": True,
                             "targets": {"brief": "CANARY"}}
            for condition in CONDITIONS:
                original = render_prompt(tokenizer, row, condition, mode)
                altered = render_prompt(tokenizer, question_only, condition, mode)
                if original != altered or row["question"] not in original:
                    raise ValueError(f"Question-only prompt check failed: {row['id']}/{condition}/{mode}")
                checked += 1
        verification[mode] = checked

    keys = ("total_sequence_tokens", "padded_microbatch_2_tokens", "padded_if_effective_batch_8_tokens")
    ratios = {
        mode: {
            name: {
                key: {"vs_frozen_brief": budget["frozen"]["brief"][key] / by_condition[name][key],
                      "vs_same_renderer_brief": by_condition["brief"][key] / by_condition[name][key]}
                for key in keys
            }
            for name in CONDITIONS[1:]
        }
        for mode, by_condition in budget.items()
    }
    result = {
        "scope": "CPU token accounting only. The floor modes are budget thought experiments without an output-format request.",
        "seed": SFT_SEED, "steps": STEPS, "effective_batch_size": EFFECTIVE_BATCH,
        "microbatch_size": MICROBATCH, "microbatches_per_step": EFFECTIVE_BATCH // MICROBATCH,
        "padding_scopes": {
            "padded_microbatch_2_tokens": "Formal SFT pads two adjacent examples in each microbatch independently.",
            "padded_if_effective_batch_8_tokens": "Counterfactual padding across all eight examples per optimizer step.",
        },
        "train_sha256": sha(args.train), "held_out_sha256": sha(args.held_out),
        "tokenizer_files": {filename: sha(args.model_tokenizer / filename)
                            for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")},
        "transformers": transformers.__version__,
        "tag_registry": MODE_TAGS,
        "budgets": budget,
        "cost_ratios": ratios,
        "gold_isolation_checks_on_held_out": verification,
    }
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
