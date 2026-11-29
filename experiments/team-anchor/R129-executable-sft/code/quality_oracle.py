"""Compute the separate R129 serial Oracle at aggregate point-quality floors."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import re

from analyze import BASELINE, CONDITIONS, correct_count, eval_data, read_eval_arm, read_json, require, strata


def combine(before, next_choices):
    """Keep the exact lowest-cost plan for each attainable sum of correct answers."""
    after = {}
    for old_count, (old_cost, old_picks) in before.items():
        for new_count, new_cost, new_picks in next_choices:
            count = old_count + new_count
            cost = old_cost + new_cost
            if count not in after or cost < after[count][0]:
                after[count] = (cost, old_picks + new_picks)
    return after


def point_quality_oracle(groups, client_indices):
    baseline = groups[BASELINE]
    baseline_correct = {client: sum(correct_count(baseline[i]) for i in indices)
                        for client, indices in client_indices.items()}
    total_floor = sum(baseline_correct.values())
    client_floor = min(baseline_correct.values())
    require(len({len(indices) for indices in client_indices.values()}) == 1,
            "The same client-count floor requires equal client sizes")

    global_frontier = {0: (0, ())}
    for indices in client_indices.values():
        client_frontier = {0: (0, ())}
        for i in indices:
            question_choices = tuple((correct_count(groups[arm][i]), Fraction(groups[arm][i]["group_s"]), ((i, arm),))
                                     for arm in CONDITIONS)
            client_frontier = combine(client_frontier, question_choices)
        feasible = tuple((count, cost, picks) for count, (cost, picks) in client_frontier.items() if count >= client_floor)
        global_frontier = combine(global_frontier, feasible)

    # For tied costs, prefer the plan with the higher total correctness.
    best_count, (best_cost, picked) = min(((count, plan) for count, plan in global_frontier.items() if count >= total_floor),
                                        key=lambda item: (item[1][0], -item[0]))
    chosen = dict(picked)
    oracle_correct = {client: sum(correct_count(groups[chosen[i]][i]) for i in indices)
                      for client, indices in client_indices.items()}
    baseline_time = sum(Fraction(group["group_s"]) for group in baseline)
    replay_time = sum(Fraction(groups[arm][i]["group_s"]) for i, arm in picked)
    require(len(chosen) == len(baseline) and min(oracle_correct.values()) >= client_floor
            and sum(oracle_correct.values()) == best_count and 0 < best_cost == replay_time <= baseline_time,
            "Dynamic-program result failed verification")
    arm_counts = Counter(chosen.values())
    answer_count = sum(len(group["answers"]) for group in baseline)
    per_client_answers = answer_count // len(client_indices)
    return {
        "floors": {"overall_correct": total_floor, "each_client_correct": client_floor,
                   "answers_overall": answer_count, "answers_per_client": per_client_answers},
        "brief": {"correct": total_floor, "client_correct": baseline_correct,
                  "accuracy": total_floor / answer_count, "worst_client_accuracy": client_floor / per_client_answers,
                  "serial_group_wall_s": float(baseline_time)},
        "oracle": {"correct": best_count, "client_correct": oracle_correct,
                   "accuracy": best_count / answer_count, "worst_client_accuracy": min(oracle_correct.values()) / per_client_answers,
                   "serial_group_wall_s": float(best_cost), "speedup_vs_brief": float(baseline_time / best_cost),
                   "fraction_wall_time_saved": float(1 - best_cost / baseline_time),
                   "arm_counts": {arm: arm_counts[arm] for arm in CONDITIONS},
                   "choice_by_question": {group["id"]: chosen[i] for i, group in enumerate(baseline)}},
    }


def model_weights(path):
    manifest = read_json(path)
    shard_hashes = {name: info["sha256"] for name, info in manifest["model"]["files"].items()
                    if name.endswith(".safetensors") or (name.startswith("pytorch_model") and name.endswith(".bin"))}
    require(shard_hashes and all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in shard_hashes.values()),
            f"Missing or invalid model weight fingerprints: {path}")
    return shard_hashes


def report(results, data):
    cohort, digest = eval_data(data)
    groups, execution, weights = {}, {}, {}
    for arm in CONDITIONS:
        groups[arm], execution[arm] = read_eval_arm(results, arm, cohort, digest)
        weights[arm] = model_weights(results / f"eval-{arm}" / "manifest.json")
    require(all(spec == execution[BASELINE] for spec in execution.values()), "Evaluation arms have different execution contracts")
    require(len({tuple(sorted(shards.items())) for shards in weights.values()}) == len(CONDITIONS),
            "Expected distinct merged model weight fingerprints for the three learned arms")
    return {
        "scope": "Supplemental hindsight audit. Choose one of the three measured AR arms per frozen question and minimize summed serial group wall time. The only quality constraints are the brief overall correct count and its weakest-client correct count as a floor for every client. Uses held-out outcomes and incurs zero selection overhead.",
        "limits": "Point estimates on one cohort. The selected assignment can lower accuracy on individual questions or compared with a particular stronger brief client. No synchronized, training, or confidence-bound objective was optimized.",
        "test_sha256": digest, "model_weights_sha256": weights,
        **point_quality_oracle(groups, strata(cohort, "client")),
    }


def self_test():
    specs = {"brief": [(4, 10.), (4, 10.), (2, 10.), (2, 10.)],
             "expression": [(0, 1.), (4, 1.), (4, 1.), (4, 1.)],
             "bytecode": [(0, .5), (0, .5), (0, .5), (0, .5)]}
    groups = {arm: [{"id": str(i), "group_s": elapsed, "answers": [{"correct": j < count} for j in range(4)]}
                    for i, (count, elapsed) in enumerate(questions)] for arm, questions in specs.items()}
    clients = {0: [0, 1], 1: [2, 3]}
    result = point_quality_oracle(groups, clients)
    assert result["floors"] == {"overall_correct": 12, "each_client_correct": 4, "answers_overall": 16, "answers_per_client": 8}
    assert result["oracle"]["client_correct"] == {0: 4, 1: 8}
    assert result["oracle"]["choice_by_question"]["0"] == "bytecode"
    exhaustive = []
    for assignment in product(CONDITIONS, repeat=4):
        counts, costs = zip(*(specs[arm][i] for i, arm in enumerate(assignment)))
        if sum(counts) >= 12 and min(sum(counts[i] for i in indices) for indices in clients.values()) >= 4:
            exhaustive.append(sum(costs))
    questionwise = sum(min(specs[arm][i][1] for arm in CONDITIONS if specs[arm][i][0] >= specs["brief"][i][0])
                       for i in range(4))
    assert result["oracle"]["serial_group_wall_s"] == min(exhaustive) == 3.5 < questionwise == 13.
    print("PASS exact dynamic program versus exhaustive search and a strict gap from the per-question Oracle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--eval-data", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.out is None:
        parser.error("Specify --out for the supplemental audit")
    summary = report(args.results, args.eval_data)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
