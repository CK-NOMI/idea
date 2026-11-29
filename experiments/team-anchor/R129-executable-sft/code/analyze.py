"""Validate and summarize the fixed three-arm R129 training and vLLM pilot."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import random
import re
from statistics import median

from evaluate import CONDITIONS, file_sha, group_seed, load_rows, nearest_quantile, summarize_groups


BASELINE = "brief"
CLIENTS = tuple(range(4))
EVAL_SEED = 1290420
TRAIN_SEED = 1290931
GROUP_SIZE = 4
GEN_CAP = 256
TRAIN_STEPS = 128
BATCH_SIZE = 8
EVAL_CONTRACT = (
    "engine", "evaluator_sha256", "contracts_sha256", "torch", "transformers", "vllm",
    "dtype", "device", "gpu", "seed_root", "sampling", "vllm_engine_options", "vllm_top_k",
    "vllm_ignore_implicit_eos",
)
TRAIN_CONTRACT = (
    "model_config_sha256", "data_sha256", "seed", "steps", "batch_size", "micro_batch",
    "rank", "alpha", "lr", "max_seq", "parameters_trained", "target_modules", "gpu",
    "torch", "transformers", "scope",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def project(record, keys):
    return {key: record[key] for key in keys}


def numeric(value):
    return type(value) in (int, float) and isfinite(value)


def number_tokens(answers):
    return sum(len(x["token_ids"]) for x in answers)


def correct_count(group):
    return sum(a["correct"] for a in group["answers"])


def eval_data(path):
    rows = load_rows(path)
    layout = Counter((row["client"], row.get("region")) for row in rows)
    require(layout == {(client, client // 2): 32 for client in CLIENTS},
            "Expected 32 frozen test questions per client and the fixed two-region assignment")
    return rows, file_sha(path)


def read_eval_arm(results, condition, cohort, data_sha):
    folder = results / f"eval-{condition}"
    manifest = read_json(folder / "manifest.json")
    summary = read_json(folder / "summary.json")
    groups = read_jsonl(folder / "groups.jsonl")
    contract = project(manifest, EVAL_CONTRACT)
    require(manifest["condition"] == summary["condition"] == condition and summary["complete"] is True,
            f"Wrong condition or incomplete evaluation: {folder}")
    require(manifest["dataset_sha256"] == data_sha and manifest["limit"] is None
            and manifest["cohort_size"] == manifest["evaluated_group_count"] == len(cohort) == len(groups),
            f"Wrong dataset, limited or incomplete cohort: {folder}")
    require(manifest["engine"] == summary["engine"] == "vllm_ar" and manifest["vllm"] == "0.17.1"
            and manifest["seed_root"] == EVAL_SEED and manifest["vllm_top_k"] == -1
            and manifest["vllm_ignore_implicit_eos"] is True,
            f"Evaluation backend or root seed differs from protocol: {folder}")
    sampling = manifest["sampling"]
    require(project(sampling, ("do_sample", "temperature", "top_p", "top_k", "max_new_tokens", "num_return_sequences"))
            == {"do_sample": True, "temperature": 1., "top_p": 1., "top_k": 0,
                "max_new_tokens": GEN_CAP, "num_return_sequences": GROUP_SIZE},
            f"Wrong sampling options: {folder}")
    require(manifest["vllm_engine_options"]["enable_prefix_caching"] is False
            and "speculative_config" not in manifest["vllm_engine_options"], f"Wrong AR options: {folder}")
    eos = sampling["eos_token_id"]
    for row, group in zip(cohort, groups):
        label = f"{condition}/{row['id']}"
        seed = group_seed(EVAL_SEED, row["id"])
        members = [group_seed(seed, i) % (2**31 - 1) for i in range(GROUP_SIZE)]
        require(project(group, ("id", "client", "region")) == project(row, ("id", "client", "region"))
                and group["condition"] == condition and group["seed"] == seed and group["member_seeds"] == members,
                f"Mismatched cohort order, partition, or seed: {label}")
        require(len(group["answers"]) == GROUP_SIZE and group["n_prompt_tokens"] > 0
                and group["n_prompt_tokens"] == len(group["prompt_token_ids"]), f"Wrong evaluation shape: {label}")
        phases = [group[key] for key in ("prompt_s", "input_transfer_s", "generate_s", "output_transfer_s", "score_s")]
        require(all(numeric(v) and v >= 0 for v in phases) and numeric(group["group_s"])
                and group["group_s"] > 0 and sum(phases) <= group["group_s"] + 1e-8,
                f"Invalid group measurements: {label}")
        for answer in group["answers"]:
            tokens = answer["token_ids"]
            require(len(tokens) > 0 and all(type(token) is int and token >= 0 for token in tokens)
                    and ((answer["finish"] == "eos" and eos == tokens[-1] and eos not in tokens[:-1]
                          and len(tokens) <= GEN_CAP and answer["engine_finish"] == "stop")
                         or (answer["finish"] == "length" and eos not in tokens and len(tokens) == GEN_CAP
                             and answer["engine_finish"] == "length")), f"Wrong answer termination: {label}")
            require(type(answer["correct"]) is bool and type(answer["valid"]) is bool
                    and (not answer["correct"] or answer["valid"])
                    and answer["route"] in {"text", "program", "invalid"}
                    and (answer["route"] != "invalid") == answer["valid"], f"Invalid score flags: {label}")
        require(group["n_generated_tokens"] == number_tokens(group["answers"])
                and group["longest_answer_tokens"] == max(len(a["token_ids"]) for a in group["answers"]),
                f"Output token counts do not reconcile: {label}")
    rebuilt = summarize_groups(groups)
    for key, value in rebuilt.items():
        recorded = summary[key]
        matched = isclose(recorded, value, rel_tol=1e-12, abs_tol=1e-12) if type(value) is float else recorded == value
        require(matched, f"Summary does not reconcile for {key}: {folder}")
    return groups, contract


def train_data(path):
    rows = read_jsonl(path)
    ids = [row["id"] for row in rows]
    count = TRAIN_STEPS * BATCH_SIZE
    require(len(ids) >= count and len(ids) == len(set(ids)), "Training cohort missing or contains duplicate IDs")
    random.Random(TRAIN_SEED).shuffle(ids)
    return ids[:count], file_sha(path)


def process_wall(logs, name):
    if logs is None:
        return None
    path = logs / f"{name}.wall"
    if not path.exists():
        return None
    exit_file = logs / f"{name}.exit"
    if exit_file.exists():
        require(exit_file.read_text(encoding="utf-8").strip() == "0", f"Failed recorded command: {name}")
    match = re.search(r"^real\s+(\d+)m(\d+(?:\.\d+)?)s\s*$", path.read_text(encoding="utf-8"), re.M)
    require(match is not None, f"Cannot parse bash real elapsed time: {path}")
    return 60 * int(match[1]) + float(match[2])


def read_train_arm(results, logs, condition, expected_ids, data_sha):
    folder = results / f"sft-{condition}"
    manifest = read_json(folder / "manifest.json")
    steps = read_jsonl(folder / "steps.jsonl")
    summary = read_json(folder / "summary.json")
    require(manifest["condition"] == condition and manifest["example_ids"] == expected_ids
            and manifest["data_sha256"] == data_sha and manifest["seed"] == TRAIN_SEED,
            f"Wrong training condition, order, or seed: {folder}")
    require(manifest["steps"] == len(steps) == TRAIN_STEPS and manifest["batch_size"] == BATCH_SIZE
            and manifest["micro_batch"] == 2, f"Wrong training update or microbatch budget: {folder}")
    totals = Counter()
    time_keys = ("seconds", "input_seconds", "forward_seconds", "backward_seconds", "optimizer_seconds")
    for index, step in enumerate(steps):
        label = f"{condition}/step {index}"
        require(step["step"] == index and all(numeric(step[key]) and step[key] >= 0 for key in time_keys)
                and step["seconds"] > 0 and sum(step[key] for key in time_keys[1:]) <= step["seconds"] + 1e-8
                and numeric(step["loss"]) and numeric(step["grad_norm"]), f"Invalid training time or state: {label}")
        counts = project(step, ("label_tokens", "sequence_tokens", "padded_tokens", "padded_width", "logit_positions"))
        require(all(type(value) is int and value > 0 for value in counts.values())
                and counts["label_tokens"] == counts["logit_positions"] <= counts["sequence_tokens"] <= counts["padded_tokens"]
                <= BATCH_SIZE * counts["padded_width"] and counts["padded_width"] <= manifest["max_seq"],
                f"Invalid training token ledger: {label}")
        totals.update(project(step, time_keys))
        totals.update({key: value for key, value in counts.items() if key != "padded_width"})
    phases = ("setup_seconds", "training_seconds", "adapter_write_seconds")
    require(all(numeric(summary[k]) and summary[k] >= 0 for k in phases)
            and totals["seconds"] <= summary["training_seconds"] + 1e-8,
            f"Invalid training wall time: {folder}")
    memory = ("peak_allocated_bytes", "peak_reserved_bytes")
    require(all(type(summary[key]) is int for key in memory)
            and 0 < summary[memory[0]] <= summary[memory[1]]
            and all(type(step[memory[0]]) is int and 0 < step[memory[0]] <= summary[memory[0]] for step in steps),
            f"Missing or invalid training CUDA peak counters: {folder}")
    report = {
        **project(summary, phases + memory),
        "inside_process_wall_s": sum(summary[key] for key in phases),
        "external_process_wall_s": process_wall(logs, f"sft-{condition}"),
        "sum_step_times_s": dict(zip(time_keys, (totals[key] for key in time_keys))),
        "step_p50_s": median([step["seconds"] for step in steps]),
        "step_p95_s": nearest_quantile([step["seconds"] for step in steps], .95),
        "label_tokens_including_eos": totals["label_tokens"],
        "prompt_tokens": totals["sequence_tokens"] - totals["label_tokens"],
        "unpadded_sequence_tokens": totals["sequence_tokens"],
        "padded_input_token_slots": totals["padded_tokens"],
        "padding_token_slots": totals["padded_tokens"] - totals["sequence_tokens"],
        "fraction_padding_slots": 1 - totals["sequence_tokens"] / totals["padded_tokens"],
        "max_microbatch_width": max(step["padded_width"] for step in steps),
        "supervised_logit_positions": totals["logit_positions"],
    }
    return report, project(manifest, TRAIN_CONTRACT)


def strata(rows, key):
    return {label: [i for i, row in enumerate(rows) if row[key] == label]
            for label in sorted({row[key] for row in rows})}


def times_stats(times):
    if not times:
        return {"n": 0, "sum_s": 0., "p50_s": None, "p95_s": None, "max_s": None}
    return {"n": len(times), "sum_s": sum(times), "p50_s": median(times),
            "p95_s": nearest_quantile(times, .95), "max_s": max(times)}


def wave_stats(times, client_indices):
    return times_stats([max(times[idx] for idx in wave)
                        for wave in zip(*(client_indices[client] for client in CLIENTS))])


def ratios(baseline, candidate, keys):
    return {key: baseline[key] / candidate[key] if baseline[key] is not None and candidate[key] else None
            for key in keys}


def accuracy(groups, indices):
    return sum(correct_count(groups[i]) for i in indices) / (GROUP_SIZE * len(indices))


def eval_report(groups, partitions):
    report = summarize_groups(groups)
    routes = {route: Counter(total=0, correct=0, wrong_valid=0) for route in ("text", "program", "invalid")}
    for group in groups:
        for answer in group["answers"]:
            routes[answer["route"]].update(total=1, correct=int(answer["correct"]),
                                           wrong_valid=int(answer["valid"] and not answer["correct"]))
    report["route_outcomes"] = {name: {**counts, "accuracy": counts["correct"] / counts["total"] if counts["total"] else None}
                                for name, counts in routes.items()}
    for kind, subsets in partitions.items():
        stats = {str(label): accuracy(groups, ix) for label, ix in subsets.items()}
        report[f"{kind}_accuracy"] = stats
        report[f"worst_{kind}_accuracy"] = min(stats.values())
    report["same_wave_max_proxy"] = wave_stats([g["group_s"] for g in groups], partitions["client"])
    return report


def paired_intervals(groups, partitions, replicates, seed):
    """Resample question clusters by client; every comparison reuses the same draw."""
    pairs = (("expression", BASELINE), ("bytecode", BASELINE), ("bytecode", "expression"))
    diff = {(a, b): [correct_count(x) - correct_count(y) for x, y in zip(groups[a], groups[b])]
            for a, b in pairs}
    sections = {"overall": list(range(len(groups[BASELINE])))}
    for kind, labels in partitions.items():
        sections.update({f"{kind}_{label}": indices for label, indices in labels.items()})
    clients = partitions["client"]
    memberships = {label: [client for client, ids in clients.items() if ids[0] in indices]
                   for label, indices in sections.items()}
    samples = {pair: {label: [] for label in sections} for pair in pairs}
    rng = random.Random(seed)
    for _ in range(replicates):
        draws = {client: rng.choices(ids, k=len(ids)) for client, ids in clients.items()}
        for pair, values in diff.items():
            totals = {client: sum(values[i] for i in ids) for client, ids in draws.items()}
            for label, included in memberships.items():
                denom = GROUP_SIZE * len(sections[label])
                samples[pair][label].append(sum(totals[client] for client in included) / denom)
    report = {}
    for (a, b), values in diff.items():
        by_partition = {}
        for label, indices in sections.items():
            distribution = samples[a, b][label]
            by_partition[label] = {"questions": len(indices),
                                   "accuracy_difference": sum(values[i] for i in indices) / (GROUP_SIZE * len(indices)),
                                   "percentile_95": [nearest_quantile(distribution, .025),
                                                     nearest_quantile(distribution, .975)]}
        report[f"{a}_vs_{b}"] = by_partition
    return report


def paired_costs(baseline, candidate):
    common = [(b, c) for b, c in zip(baseline, candidate)
              if 0 < correct_count(b) < GROUP_SIZE and 0 < correct_count(c) < GROUP_SIZE]
    before = times_stats([b["group_s"] for b, _ in common])
    after = times_stats([c["group_s"] for _, c in common])
    return {"both_mixed_questions": len(common), "ids": [b["id"] for b, _ in common],
            "baseline": before, "candidate": after,
            "speedup": ratios(before, after, ("sum_s", "p50_s", "p95_s"))}


def oracle(groups, client_indices):
    baseline = groups[BASELINE]
    chosen = []
    for i, group in enumerate(baseline):
        eligible = [arm for arm in CONDITIONS if correct_count(groups[arm][i]) >= correct_count(group)]
        best = min(eligible, key=lambda arm: groups[arm][i]["group_s"])
        chosen.append((best, groups[best][i]))
    baseline_times = [g["group_s"] for g in baseline]
    scores = [g for _, g in chosen]
    times = [g["group_s"] for g in scores]
    ref, result = times_stats(baseline_times), times_stats(times)
    ref_wave, result_wave = wave_stats(baseline_times, client_indices), wave_stats(times, client_indices)
    counts = Counter(arm for arm, _ in chosen)
    return {"scope": "Free post-hoc per-question selection from only the three measured arms; selected arm must match or exceed brief's four-sample correct count on that question. Not a deployable selector.",
            "choices": {arm: counts[arm] for arm in CONDITIONS},
            "choice_by_question": {g["id"]: arm for arm, g in chosen},
            "baseline_correct": sum(map(correct_count, baseline)), "oracle_correct": sum(map(correct_count, scores)),
            "baseline_wall": ref, "oracle_wall": result,
            "speedup": ratios(ref, result, ("sum_s", "p50_s", "p95_s")),
            "baseline_wave_proxy": ref_wave, "oracle_wave_proxy": result_wave,
            "wave_speedup": ratios(ref_wave, result_wave, ("sum_s", "p50_s", "p95_s"))}


def validity_fallback(baseline, candidate, partitions):
    rerun = [any(not answer["valid"] for answer in group["answers"]) for group in candidate]
    groups = [brief if retry else action for brief, action, retry in zip(baseline, candidate, rerun)]
    baseline_times = [brief["group_s"] for brief in baseline]
    times = [action["group_s"] + (brief["group_s"] if retry else 0.)
             for brief, action, retry in zip(baseline, candidate, rerun)]
    raw_wall, wall = times_stats(baseline_times), times_stats(times)
    raw_wave, wave = wave_stats(baseline_times, partitions["client"]), wave_stats(times, partitions["client"])
    client_accuracy = {str(c): accuracy(groups, indices) for c, indices in partitions["client"].items()}
    return {"scope": "Post-hoc replay of a causal trigger. If any action answer fails to parse, discard the whole action group and reuse the matched brief group. Charge both separately measured group times. Prompt orchestration and sequential execution were not measured.",
            "rerun_questions": sum(rerun), "rerun_ids": [group["id"] for group, retry in zip(candidate, rerun) if retry],
            "unflagged_questions_with_fewer_correct_than_brief": sum(
                not retry and correct_count(action) < correct_count(brief)
                for brief, action, retry in zip(baseline, candidate, rerun)),
            "accuracy": accuracy(groups, range(len(groups))), "client_accuracy": client_accuracy,
            "worst_client_accuracy": min(client_accuracy.values()),
            "wall": wall, "speedup_vs_brief": ratios(raw_wall, wall, ("sum_s", "p50_s", "p95_s")),
            "same_wave_max_proxy": wave, "wave_speedup_vs_brief": ratios(raw_wave, wave, ("sum_s", "p50_s", "p95_s"))}


def report(args):
    cohort, eval_sha = eval_data(args.eval_data)
    train_ids, train_sha = train_data(args.train_data)
    require(set(train_ids).isdisjoint(row["id"] for row in cohort), "Evaluation IDs overlap training IDs")
    groups, eval_contracts, training, train_contracts = {}, {}, {}, {}
    for arm in CONDITIONS:
        groups[arm], eval_contracts[arm] = read_eval_arm(args.results, arm, cohort, eval_sha)
        training[arm], train_contracts[arm] = read_train_arm(args.results, args.logs, arm, train_ids, train_sha)
    require(all(meta == eval_contracts[BASELINE] for meta in eval_contracts.values()), "Evaluation arms have different execution contracts")
    require(all(meta == train_contracts[BASELINE] for meta in train_contracts.values()), "Training arms have different execution contracts")
    require(eval_contracts[BASELINE]["gpu"] == train_contracts[BASELINE]["gpu"], "Training and evaluation GPUs differ")
    partitions = {key: strata(cohort, key) for key in ("client", "region")}
    evaluation = {arm: eval_report(gs, partitions) for arm, gs in groups.items()}
    quality = paired_intervals(groups, partitions, args.bootstrap, args.bootstrap_seed)
    comparisons = {}
    for arm in CONDITIONS[1:]:
        base, candidate = evaluation[BASELINE], evaluation[arm]
        interval = quality[f"{arm}_vs_{BASELINE}"]
        quality_gate = {
            "overall_nonworse_point": candidate["accuracy"] >= base["accuracy"],
            "worst_client_nonworse_point": candidate["worst_client_accuracy"] >= base["worst_client_accuracy"],
            "overall_ci_lower_at_least_minus_5pp": interval["overall"]["percentile_95"][0] >= -.05,
            "all_clients_ci_lower_at_least_minus_10pp": all(interval[f"client_{client}"]["percentile_95"][0] >= -.10
                                                            for client in CLIENTS),
        }
        comparisons[arm] = {
            "quality_gate_checks": quality_gate, "passes_pilot_quality_gate": all(quality_gate.values()),
            "serial_eval_speedup": ratios(base, candidate, ("wall_s", "group_p50_s", "group_p95_s")),
            "same_wave_proxy_speedup": ratios(base["same_wave_max_proxy"], candidate["same_wave_max_proxy"],
                                             ("sum_s", "p50_s", "p95_s")),
            "training_speedup": ratios(training[BASELINE], training[arm],
                                       ("training_seconds", "inside_process_wall_s", "external_process_wall_s")),
            "training_reduction_ratio": ratios(training[BASELINE], training[arm],
                                               ("peak_allocated_bytes", "peak_reserved_bytes", "padded_input_token_slots")),
            "shared_mixed_reward_groups": paired_costs(groups[BASELINE], groups[arm]),
        }
    return {
        "scope": "One fixed-size R129 supervised representation pilot on one GPU; no SD, formal HFL, communication or time-to-quality treatment.",
        "cohort": {"test_sha256": eval_sha, "train_data_sha256": train_sha, "test_questions": len(cohort),
                   "answers_per_question": GROUP_SIZE, "matched_training_ids": len(train_ids),
                   "training_id_order_sha256": sha256("\n".join(train_ids).encode()).hexdigest(),
                   "eval_id_order_sha256": sha256("\n".join(row["id"] for row in cohort).encode()).hexdigest(),
                   "verified": "All three arms matched the frozen evaluation identity, order, strata and per-member sampling seeds, and the same deterministic training ID order."},
        "eval_contract": eval_contracts[BASELINE],
        "training_contract": train_contracts[BASELINE],
        "statistical_contract": {"bootstrap_replicates": args.bootstrap, "bootstrap_seed": args.bootstrap_seed,
                                 "bootstrap_unit": "Paired question clusters, resampled within each client, retaining all four answers per question. Nearest-rank percentile 95% intervals, marginal per contrast and partition.",
                                 "same_wave_max_proxy": "Within each client, preserve the fixed file order. Pair same-index questions from the four clients and use the maximum of their separately measured group wall times. No concurrent execution, communication, or queuing was measured."},
        "evaluation": evaluation, "training": training, "paired_accuracy_difference": quality,
        "comparisons_to_brief": comparisons, "finite_menu_oracle": oracle(groups, partitions["client"]),
        "validity_only_group_rerun_proxy": {arm: validity_fallback(groups[BASELINE], groups[arm], partitions)
                                            for arm in CONDITIONS[1:]},
    }


def self_test():
    def group(ident, correct, elapsed):
        return {"id": ident, "group_s": elapsed,
                "answers": [{"correct": answer < correct, "valid": True} for answer in range(GROUP_SIZE)]}

    rows = [{"id": str(i), "client": i % 4, "region": (i % 4) // 2} for i in range(8)]
    partitions = {key: strata(rows, key) for key in ("client", "region")}
    groups = {"brief": [group(row["id"], 2, 10.) for row in rows],
              "expression": [group(row["id"], 2 if i % 2 == 0 else 0, 5.) for i, row in enumerate(rows)],
              "bytecode": [group(row["id"], 4, 7.) for row in rows]}
    results = paired_intervals(groups, partitions, replicates=200, seed=131)
    assert results["bytecode_vs_brief"]["overall"]["percentile_95"] == [.5, .5]
    assert results["expression_vs_brief"]["client_1"]["percentile_95"] == [-.5, -.5]
    assert results["expression_vs_brief"]["region_0"]["percentile_95"] == [-.25, -.25]
    costs = paired_costs(groups["brief"], groups["expression"])
    assert costs["both_mixed_questions"] == 4 and costs["speedup"]["p95_s"] == 2.
    assert paired_costs(groups["brief"], groups["bytecode"])["speedup"]["p95_s"] is None
    bound = oracle(groups, partitions["client"])
    assert bound["choices"] == {"brief": 0, "expression": 4, "bytecode": 4}
    assert bound["oracle_correct"] == 24 and bound["oracle_wall"]["sum_s"] == 48.
    assert bound["oracle_wave_proxy"]["sum_s"] == 14. and bound["baseline_wave_proxy"]["sum_s"] == 20.
    groups["expression"][0]["answers"][-1]["valid"] = False
    fallback = validity_fallback(groups["brief"], groups["expression"], partitions)
    assert fallback["rerun_ids"] == ["0"] and fallback["wall"]["sum_s"] == 50.
    assert fallback["unflagged_questions_with_fewer_correct_than_brief"] == 4 and fallback["accuracy"] == .25
    print("PASS paired intervals, reward overlap, same-wave proxy, finite-menu Oracle, and validity-only fallback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--eval-data", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--train-data", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=1291130)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.out is None or args.bootstrap < 100:
        parser.error("Analysis needs --out and at least 100 bootstrap replicates")
    summary = report(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
