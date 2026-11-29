"""Audit when the original GSM8K terminal reward stops admitting both outcomes."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
TRACE_SHA256 = {
    "cohort": "c538cb0db3318c8988472d8d302299435b8e543b631d9277409218d686bfef1f",
}
ARMS = ("ar", "mtp1")
CAP = 256


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_grade(path):
    spec = importlib.util.spec_from_file_location("r125_math_data", path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load frozen R125 grade function")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.grade


def witnesses(tokenizer, answer):
    # A fresh line is itself an allowed answer style under the immutable scorer.
    return [tokenizer.encode(text, add_special_tokens=False).ids for text in ("\n!", "\n" + answer)]


def group_bound(tokenizer, grade, answer, row, eos):
    continuations = witnesses(tokenizer, answer)
    if any(not code or eos in code for code in continuations):
        raise ValueError("Witness is empty or contains a terminal token before completion")
    width = max(map(len, continuations))
    sizes = [0] * 4
    prefix = [[] for _ in range(4)]
    ended = [False] * 4
    threshold_at = [None] * 4
    cap_trigger_at = [None] * 4
    previous_time = 0.0
    verified = 0
    step_counter = Counter()

    def classify(i, at):
        nonlocal verified
        if ended[i] or CAP - sizes[i] < width:
            if threshold_at[i] is None:
                threshold_at[i] = at
            return
        for expected, tail in enumerate(continuations):
            # When the witness exactly fills the cap, the evaluator runs on length
            # termination; otherwise use the group's observed natural stop token.
            ids = prefix[i] + tail
            if CAP - sizes[i] > len(tail):
                ids = ids + [eos]
            observed = grade(tokenizer.decode(ids, skip_special_tokens=True), answer)
            if expected != observed:
                raise ValueError(f"Break in witness contract on {row['id']}/{i} at length {sizes[i]}: {observed} vs {expected}")
        verified += 1

    # The empty emitted prefix is also an ordinary live prefix.
    for i in range(4):
        classify(i, 0.0)

    for frame in row["events"]:
        arrival = frame["arrival_s"]
        if arrival < previous_time or arrival > row["group_s"]:
            raise ValueError("Bad event timestamp")
        for i, ids, reason in frame["stream"]:
            if ended[i]:
                raise ValueError("Emitted after final answer")
            if eos in ids and (reason is None or ids[-1] != eos):
                raise ValueError("EOS appeared midstream")
            prefix[i].extend(ids)
            sizes[i] += len(ids)
            if sizes[i] > CAP:
                raise ValueError("Different generation cap")
            ended[i] = reason is not None
            if CAP - sizes[i] < width and cap_trigger_at[i] is None:
                cap_trigger_at[i] = previous_time
            if reason is not None:
                step_counter[str(reason)] += 1
            # Use the preceding event boundary as an intentionally generous
            # lower bound on possible action time, including the whole next step.
            classify(i, previous_time)
        previous_time = arrival

    if not all(ended) or not all(x is not None for x in threshold_at):
        raise ValueError("Missing cohort completion")
    for i, reply in enumerate(row["answers"]):
        if (prefix[i] != reply["token_ids"]
                or grade(tokenizer.decode(prefix[i], skip_special_tokens=True), answer) != reply["correct"]):
            raise ValueError("Archived tokens/rewards fail reference check")
    homogeneous = len({r["correct"] for r in row["answers"]}) == 1
    total_s = row["group_s"]
    group_oracle_time = max(threshold_at) if homogeneous else total_s
    individual_oracle_time = min((at for at in cap_trigger_at if at is not None), default=total_s)
    return {
        "id": row["id"],
        "client": row["client"],
        "homogeneous_reward": homogeneous,
        "observed_s": total_s,
        "witness_lengths": [len(x) for x in continuations],
        "witness_ids": continuations,
        "witnessed_ambiguous_live_prefixes": verified,
        "four_individual_possible_eligibility_lower_times_s": threshold_at,
        "group_zero_only_upper_seconds_removable": total_s - group_oracle_time,
        "any_member_budget_boundary_upper_seconds_removable": total_s - individual_oracle_time,
        "individual_max_committed_tokens_removable": sum(
            max(0, n - (CAP - width))
            for n in sizes
        ),
        "total_committed_tokens": sum(sizes),
        "finish_counts": dict(step_counter),
    }


def run(root, grade_file, token_file):
    import tokenizers
    if digest(token_file) != TOKENIZER_SHA256:
        raise ValueError("Unexpected tokenizer")
    tok = tokenizers.Tokenizer.from_file(str(token_file))
    grade = load_grade(grade_file)
    eos = tok.token_to_id("<|im_end|>")
    cohort = root / "data/test.jsonl"
    if digest(cohort) != TRACE_SHA256["cohort"]:
        raise ValueError("Unexpected fixed cohort")
    questions = {r["id"]: r for r in jsonl(cohort)}
    result = {
        "source": {
            "r127_commit": "d26513041fd59fd8a11dcb99dccd14f0d27b08b1",
            "cohort_sha256": digest(cohort),
            "r125_scorer_sha256": digest(grade_file),
            "tokenizer_sha256": digest(token_file),
            "tokenizers_version": tokenizers.__version__,
        },
        "contract": {
            "cap": CAP,
            "eos": eos,
            "scope": "Original R125/R127 terminal parser. No task modification and no new GPU run. Ideal full support, causal prefix-only stopping, exact zero reward-only group update.",
            "counterfactual_witness": "While enough slots remain, append a fresh line with the gold number for reward 1, or a fresh line with an exclamation mark for reward 0. Natural EOS follows when there is room; exact-cap continuations terminate by length.",
            "time_bound": "Finite R127 observed-time bound with unchanged operation before eligibility. Includes the whole next engine frame and final frontend overhead in favor of early stopping. Group oracle ignores certificate cost and learns true eventual reward once no member retains a certified pair of witnesses. Any-member oracle erases all remaining time from the earliest near-cap budget boundary of any member, including other still-active streams. A natural stop before the budget threshold is not an intervention opportunity.",
            "token_scope": "Includes any observed trajectory near enough to the length cap for the two-witness argument to stop applying, generously including the whole boundary step. Natural stop earlier than the threshold provides no generation work to avoid. Does not count objective or path-law changes.",
        },
        "statistics": {},
    }
    for arm in ARMS:
        path = root / "results" / arm / "groups.jsonl"
        raw = jsonl(path)
        if len(raw) != 48 or {r["id"] for r in raw} != set(questions) or any(r["arm"] != arm for r in raw):
            raise ValueError("Wrong matched cohort")
        for row in raw:
            if len(row["answers"]) != 4:
                raise ValueError("Wrong group size")
            if any(reply["finish"] == "stop" and reply["token_ids"][-1] != eos for reply in row["answers"]):
                raise ValueError("Unexpected observed natural stop")
        rows = [group_bound(tok, grade, questions[row["id"]]["answer"], row, eos) for row in raw]
        observed_s = sum(row["observed_s"] for row in rows)
        group_gap = sum(row["group_zero_only_upper_seconds_removable"] for row in rows)
        group_keep_s = observed_s - group_gap
        any_gap = sum(row["any_member_budget_boundary_upper_seconds_removable"] for row in rows)
        any_keep_s = observed_s - any_gap
        moved = sum(row["individual_max_committed_tokens_removable"] for row in rows)
        total = sum(row["total_committed_tokens"] for row in rows)
        result["statistics"][arm] = {
            "trace_sha256": digest(path),
            "groups": len(rows),
            "homogeneous_groups": sum(r["homogeneous_reward"] for r in rows),
            "witnessed_ambiguous_live_prefixes": sum(r["witnessed_ambiguous_live_prefixes"] for r in rows),
            "witness_max_token_width_histogram": dict(sorted(Counter(max(r["witness_lengths"]) for r in rows).items())),
            "observed_s": observed_s,
            "zero_group_fixed_prefix_oracle_upper_seconds_removable": group_gap,
            "zero_group_fixed_prefix_oracle_upper_speedup": observed_s / group_keep_s,
            "all_time_erased_after_near_cap_boundary_upper_seconds_removable": any_gap,
            "all_time_erased_after_near_cap_boundary_upper_speedup": observed_s / any_keep_s,
            "individual_near_cap_upper_token_fraction_of_full_trace": moved / total,
            "individual_near_cap_upper_tokens": moved,
            "total_committed_tokens": total,
            "per_question": rows,
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("r127", "grade", "tokenizer", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    result = run(args.r127, args.grade, args.tokenizer)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")
    for k, v in result["statistics"].items():
        print(k, {x: y for x, y in v.items() if x != "per_question"})


if __name__ == "__main__":
    main()
