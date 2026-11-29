"""Build the matched R129 GSM8K supervision and the two unseen evaluation splits."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata


CONDITIONS = ("brief", "expression", "bytecode")
CLIENT_CUTS = (33, 42, 54)
PILOT_PER_CLIENT = 32
TOKENIZER_SHA = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
PILOT_SELECTION_SALT = "R129/pilot/gsm8k/v1/"
PILOT_ORDER_SALT = "R129/pilot/order/v1/"
JSONL_LINE_ESCAPES = {0x85: r"\u0085", 0x2028: r"\u2028", 0x2029: r"\u2029"}
DEFAULT_ARCHIVES = {
    "r125": ("hfl-math-pilot-01", "R125-math-pilot"),
    "r126": ("hfl-math-r126", "R126-sync-decision"),
    "r127": ("hfl-math-r127", "R127-live-deadline"),
    "r128": ("hfl-math-r128", "R128-structural-speedup"),
}
ARCHIVE_RECORDS = {
    "r125": ("data/data.jsonl", "data/continuation.jsonl"),
    "r126": ("data/train.jsonl",),
    "r127": ("data/test.jsonl",),
    "r128": ("data/action-cohort.jsonl",),
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_question(question):
    """Match exact questions and whitespace/Unicode/case variants."""
    return " ".join(unicodedata.normalize("NFC", question).casefold().split())


def question_client(question):
    return bisect_left(CLIENT_CUTS, len(question.split()))


def plain_target(official_answer, canonical_gold, annotation_pattern):
    explanation, marker, _ = official_answer.rpartition("####")
    if not marker:
        raise ValueError("Official answer is missing a final marker")
    explanation = annotation_pattern.sub("", explanation).strip()
    return (explanation + "\n" if explanation else "") + "#### " + canonical_gold


def default_archive(round_name):
    parent = Path(__file__).resolve().parents[2]
    for path in (parent / directory for directory in DEFAULT_ARCHIVES[round_name]):
        if path.is_dir():
            return path
    return None


def archive_exclusions(archives, official_test):
    prior_ids, prior_questions, origins = set(), set(), {}
    for name, directory in archives.items():
        for relative in ARCHIVE_RECORDS[name]:
            raw = (directory / relative).read_bytes()
            path_ids = set()
            for line in raw.splitlines():
                row = json.loads(line)
                question = canonical_question(row["question"])
                prior_questions.add(question)
                if re.fullmatch(r"test-[0-9]+", row["id"]):
                    idx = int(row["id"].rsplit("-", 1)[1])
                    if question != canonical_question(official_test[idx]["question"]):
                        raise ValueError(f"{name}/{relative}: official test ID mismatch")
                    path_ids.add(row["id"])
            origins[f"{name}/{relative}"] = {
                "sha256": sha(raw), "official_test_ids": sorted(path_ids)
            }
            prior_ids.update(path_ids)
    return prior_ids, prior_questions, origins


def closure_rank(salt, row):
    return sha(f'{salt}{row["id"]}\n{row["question"]}'.encode())


def test_rows(official_test, train_questions, prior_ids, prior_questions, gold_of):
    candidates = defaultdict(list)
    seen = set()
    excluded = defaultdict(list)
    for idx, source in enumerate(official_test):
        question = source["question"].strip()
        key = canonical_question(question)
        identifier = f"test-{idx}"
        if identifier in prior_ids or key in prior_questions:
            excluded["prior_archive"].append(identifier)
        elif key in train_questions:
            excluded["same_as_training_question"].append(identifier)
        elif key in seen:
            excluded["duplicate_test_question"].append(identifier)
        else:
            client = question_client(question)
            candidates[client].append({
                "id": identifier, "question": question, "gold": gold_of(source["answer"]),
                "client": client, "region": client // 2,
            })
            seen.add(key)

    pilot, confirmation = [], []
    for client in range(len(CLIENT_CUTS) + 1):
        rows = sorted(candidates[client], key=lambda row: closure_rank(PILOT_SELECTION_SALT, row))
        if len(rows) < PILOT_PER_CLIENT:
            raise ValueError(f"Client {client} cannot supply the frozen pilot")
        pilot.extend(rows[:PILOT_PER_CLIENT])
        confirmation.extend(rows[PILOT_PER_CLIENT:])
    pilot.sort(key=lambda row: closure_rank(PILOT_ORDER_SALT, row))
    confirmation.sort(key=lambda row: int(row["id"].rsplit("-", 1)[1]))
    return pilot, confirmation, dict(excluded)


def write_rows(path, rows):
    payload = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")).translate(JSONL_LINE_ESCAPES) + "\n"
        for row in rows
    )
    raw = payload.encode()
    if len(payload.splitlines()) != len(rows):
        raise AssertionError("JSONL must have exactly one physical line per row")
    with path.open("xb") as handle:
        handle.write(raw)
    return {
        "rows": len(rows), "bytes": len(raw), "sha256": sha(raw),
        "client_rows": dict(sorted(Counter(row["client"] for row in rows).items())),
    }


def wire_value(wire, operands, constants, decode, execute):
    registers = []
    for command in decode(wire):
        value, _, _ = execute(command, operands, registers, constants)
        registers.append(value)
    return registers[-1]


def build(args):
    from tokenizers import Tokenizer

    archives = {name: getattr(args, name) for name in ARCHIVE_RECORDS}
    sys.path[:0] = [str(archives["r128"] / "code"), str(archives["r125"] / "code")]
    from math_data import REVISION, SHA, parse_answer, source_rows
    from grounded_extensions import PATTERN, expand_number
    from grounded_records import CONVENTION, NUM, TAG, execute, extract, literal
    from compact_bytecode import decode, encode

    output_names = ("train.jsonl", "test.jsonl", "test-confirm.jsonl", "data-audit.json")
    args.out.mkdir(parents=True, exist_ok=True)
    existing = [name for name in output_names if (args.out / name).exists()]
    if existing:
        raise FileExistsError("Dataset outputs already exist: " + ", ".join(existing))
    if sha(args.tokenizer.read_bytes()) != TOKENIZER_SHA:
        raise ValueError("Tokenizer does not match the frozen Qwen tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    def token_count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    def gold_of(answer):
        parsed = parse_answer(answer)
        if parsed is None:
            raise ValueError("Invalid official numerical answer")
        return format(Decimal(parsed), "f")

    official_train = source_rows("train", args.source_dir)
    official_test = source_rows("test", args.source_dir)
    if (len(official_train), len(official_test)) != (7473, 1319):
        raise ValueError("Official split counts changed")
    prior_ids, prior_questions, origins = archive_exclusions(archives, official_test)
    train_questions = {canonical_question(row["question"]) for row in official_train}
    pilot, confirmation, excluded = test_rows(official_test, train_questions, prior_ids, prior_questions, gold_of)
    if len(pilot) + len(confirmation) + sum(map(len, excluded.values())) != len(official_test):
        raise AssertionError("Lost official test records")

    counts = Counter()
    per_client = defaultdict(Counter)
    uncovered = Counter()
    train = []
    for idx, source in enumerate(official_train):
        question = source["question"].strip()
        gold = gold_of(source["answer"])
        brief = plain_target(source["answer"], gold, TAG)
        if gold_of(brief) != gold:
            raise AssertionError("Plain supervision changed the official result")
        normalized_question = PATTERN.sub(expand_number, question)
        projected, status = extract({"question": normalized_question, "answer": source["answer"]}, CONVENTION)
        if projected is not None:
            try:
                wire = encode(projected["program"])
            except ValueError:
                projected, status = None, "one-character bytecode capacity exceeded"
        if projected is None:
            expression_target = bytecode_target = "T:" + brief
            uncovered[status] += 1
        else:
            operands = [literal(match.group()) for match in NUM.finditer(normalized_question)]
            if wire_value(wire, operands, CONVENTION, decode, execute) != Fraction(Decimal(gold)):
                raise AssertionError(f"Grounded executable label failed the gold check on train-{idx}")
            if wire_value(encode(projected["program"]), operands, CONVENTION, decode, execute) != Fraction(projected["answer"]):
                raise AssertionError(f"Grounded infix failed the program roundtrip on train-{idx}")
            expression_target, bytecode_target = "P:" + projected["program"], "P:" + wire
        covered = projected is not None
        targets = {"brief": brief, "expression": expression_target, "bytecode": bytecode_target}
        client = question_client(question)
        train.append({
            "id": f"train-{idx}", "question": question, "gold": gold, "client": client,
            "region": client // 2, "targets": targets, "action_covered": covered,
        })
        original_tokens = token_count(TAG.sub("", source["answer"]))
        row_counts = {
            "examples": 1,
            "action_covered_examples": int(covered),
            "raw_question_tokens": token_count(question),
            "normalized_question_tokens": token_count(normalized_question),
            "r128_original_unformatted_label_tokens": original_tokens,
            "r128_infix_unformatted_label_with_fallback_tokens": (
                token_count(projected["program"]) if covered else original_tokens
            ),
            "r128_bytecode_unformatted_label_with_fallback_tokens": (
                token_count(wire) if covered else original_tokens
            ),
        }
        for name, completion in targets.items():
            row_counts[name + "_target_tokens"] = token_count(completion)
            input_tokens = row_counts["raw_question_tokens"]
            row_counts[name + "_bare_question_plus_target_tokens"] = input_tokens + row_counts[name + "_target_tokens"]
        counts.update(row_counts)
        per_client[client].update(row_counts)

    def denominator(ledger):
        row = dict(ledger)
        row["grounded_coverage"] = row["action_covered_examples"] / row["examples"]
        for fmt in CONDITIONS[1:]:
            for key in ("target_tokens", "bare_question_plus_target_tokens"):
                row[f"brief_to_{fmt}_{key}_ratio"] = row["brief_" + key] / row[fmt + "_" + key]
        return row

    names_and_rows = zip(output_names, (train, pilot, confirmation))
    files = {name: write_rows(args.out / name, rows) for name, rows in names_and_rows}
    audit = {
        "source": {"gsm8k_revision": REVISION, "split_sha256": SHA, "tokenizer_sha256": TOKENIZER_SHA,
                   "gsm8k_train_rows": len(official_train), "gsm8k_test_rows": len(official_test)},
        "conditions": CONDITIONS,
        "condition_contract": {
            "brief": "Gold-free user prompt and plain rationale with an official numerical final line.",
            "expression": "P: plus checked grounded infix, or T: plus the same plain rationale.",
            "bytecode": "P: plus checked arithmetic bytecode, or T: plus the same plain rationale.",
            "evaluation_routes": "Official test annotations are not extracted or used to select a route.",
        },
        "client_cutpoints": CLIENT_CUTS,
        "infix_and_bytecode_exact_checks": counts["action_covered_examples"],
        "fallback_reasons": dict(sorted(uncovered.items())),
        "token_counts_scope": (
            "Canonical tokenizer, without chat instructions, operand list, sequence delimiters, "
            "EOS or model output. Bare question-plus-target counts use the original displayed question "
            "for all formats; normalized question lengths are reported separately. "
            "These are static token accounting values, not measured runtime."
        ),
        "totals": denominator(counts),
        "by_client": {client: denominator(ledger) for client, ledger in sorted(per_client.items())},
        "holdout_design": {
            "pilot_per_client": PILOT_PER_CLIENT, "selection_salt": PILOT_SELECTION_SALT,
            "order_salt": PILOT_ORDER_SALT,
            "pilot_ids_in_evaluation_order": [row["id"] for row in pilot],
            "prior_archive_sources": origins, "excluded_by_first_reason": excluded,
            "confirmation": "All remaining eligible official test questions, in official index order.",
        },
        "files": files,
    }
    with (args.out / "data-audit.json").open("x", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({
        "train": len(train), "pilot": len(pilot), "confirmation": len(confirmation),
        "action_covered_train": counts["action_covered_examples"], "files": files,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, help="Local official train.jsonl and test.jsonl, verified against pinned hashes.")
    for name in ARCHIVE_RECORDS:
        default = default_archive(name)
        parser.add_argument("--" + name, type=Path, default=default, required=default is None)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
