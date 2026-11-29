"""Measure token tails after archived Lean compiler diagnostics, without executing code."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from tokenizers import Tokenizer


DECLARATION = re.compile(
    r"^(?:(?:private|protected|noncomputable|local|scoped)\s+)*(?:theorem|lemma|example)\s"
)
PROOF = re.compile(r":=\s*by\b")
ERROR_TYPES = ("lme", "mlme", "thme", "tme")
TOKEN_CAPS = (128, 256, 512, 1024)


def diagnostic_tail(row, tokenizer):
    source = row["incorrect_proof"]
    lines = source.splitlines(keepends=True)
    reported = row.get("line")
    excerpt = (row.get("line_at_error") or "").strip()
    if not isinstance(reported, int) or not 1 <= reported <= len(lines) or not excerpt:
        return "missing_diagnostic", None
    if lines[reported - 1].strip() != excerpt:
        return "line_self_check_failed", None

    declarations = [i for i, line in enumerate(lines[:reported]) if DECLARATION.match(line)]
    if not declarations:
        return "no_preceding_top_level_declaration", None
    declaration = declarations[-1]
    code = "".join(lines[declaration:])
    proof = PROOF.search(code)
    at_line_start = len("".join(lines[declaration:reported - 1]))
    at_line_end = at_line_start + len(lines[reported - 1])
    if not proof or proof.end() > at_line_end:
        return "no_proof_before_end_of_error_line", None
    if any(DECLARATION.match(line) for line in lines[reported:]):
        return "following_top_level_declaration", None

    tokens = tokenizer.encode(code[proof.end():], add_special_tokens=False).offsets
    before = sum(end <= max(0, at_line_start - proof.end()) for _, end in tokens)
    through = sum(start < at_line_end - proof.end() for start, _ in tokens)
    if not 0 <= before <= through <= len(tokens) or not tokens:
        return "empty_or_unordered_proof", None
    return "eligible", {"source_hash": row["src_hash"], "reported_line": reported,
                         "proof_tokens": len(tokens), "before_reported_line": before,
                         "through_reported_line": through}


def summarize(items):
    fields = ("proof_tokens", "before_reported_line", "through_reported_line")
    totals = {field: sum(item[field] for item in items) for field in fields}
    totals["before_ratio"] = totals["proof_tokens"] / max(1, totals["before_reported_line"])
    totals["through_ratio"] = totals["proof_tokens"] / max(1, totals["through_reported_line"])
    totals["zero_later_tokens"] = sum(row["through_reported_line"] == row["proof_tokens"] for row in items)
    totals["capped_token_proxies"] = {}
    for cap in TOKEN_CAPS:
        capped = {field: sum(min(item[field], cap) for item in items) for field in fields}
        capped["before_ratio"] = capped["proof_tokens"] / max(1, capped["before_reported_line"])
        capped["through_ratio"] = capped["proof_tokens"] / max(1, capped["through_reported_line"])
        totals["capped_token_proxies"][cap] = capped
    return totals


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--april", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    results = {"dataset_revision": "60a261c7b50364cf95109216e6c7728f573e7d62",
               "tokenizer_sha256": sha256(args.tokenizer), "types": {}}
    all_items = []
    for error_type in ERROR_TYPES:
        source = args.april / f"{error_type}_test.jsonl"
        counts = Counter()
        items = []
        with source.open() as cases:
            for row_index, sample in enumerate(cases, 1):
                status, item = diagnostic_tail(json.loads(sample), tokenizer)
                counts[status] += 1
                if item:
                    items.append({"source_row": row_index, **item})
        results["types"][error_type] = {"sha256": sha256(source), "counts": dict(sorted(counts.items())),
                                        "summary": summarize(items), "eligible_rows": items}
        all_items.extend(items)
    results["eligible_total"] = len(all_items)
    results["summary"] = summarize(all_items)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
