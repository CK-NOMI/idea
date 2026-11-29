"""Reanalyse archived R125 MTP1 groups with a bit-identical deployment as a control."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean


BASELINE_COMMIT = "b49413de6889ea703b1ed5a811a58ebd116ec627"
RUNS = {
    "grid": "results/test-grid/mtp1",
    "stages": "results/stage-controls/mtp1",
}
BOOTSTRAP_DRAWS = 4000


@dataclass(frozen=True)
class Group:
    seconds: float
    accepted: int
    proposed: int
    tokens: int
    longest: int
    prompt: tuple
    seeds: tuple


def load_run(path, manifest):
    versions = set(manifest["versions"])
    weights = {}
    for line in (path / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["event"] != "install":
            continue
        status, = event["status"]
        version = status["version"]
        if version not in versions or version in weights:
            raise ValueError("Unexpected or duplicate version install")
        weights[version] = status["sha256"]
    if weights.keys() != versions:
        raise ValueError("Some declared weights lack an install fingerprint")

    groups = defaultdict(dict)
    for line in (path / "bench_runs.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["mode"] != "sample":
            continue
        version = row["version"]
        key = row["client"], row["id"], row["repeat"]
        if (row["split"], row["arm"], row["group_size"], row["timing_eligible"]) != ("test", "mtp1", 4, True):
            raise ValueError("Unexpected group contract")
        if version not in versions or key in groups[version] or row["region"] != row["client"] // 2:
            raise ValueError("Unexpected version, region, or repeated group")
        counters = row["spec_counters"]
        proposed = counters["num_draft_tokens"]
        accepted = counters["num_accepted_tokens"]
        durations = row["seconds"]
        lengths = [len(answer["token_ids"]) for answer in row["answers"]]
        seeds = tuple(answer["seed"] for answer in row["answers"])
        if (len(lengths) != 4 or not all(lengths) or len(set(seeds)) != 4 or
                proposed != counters["num_drafts"] or not 0 <= accepted <= proposed or
                not math.isfinite(durations) or durations <= 0):
            raise ValueError("Missing four answers, timing, or positive MTP1 counters")
        groups[version][key] = Group(
            durations, accepted, proposed, sum(lengths), max(lengths),
            tuple(row["prompt_ids"]), seeds,
        )
    return groups, weights


def by_placement(groups, levels):
    combined = {}
    for level in range(levels):
        for key, group in groups[level].items():
            client, _, _ = key
            expected = client if levels == 4 else client // 2
            if expected != level or key in combined:
                raise ValueError("Stage controls must follow their assigned client/region")
            combined[key] = group
    return combined


def validate_pair(left, right):
    if left.keys() != right.keys():
        raise ValueError("Unmatched prompt/repeat keys")
    if any((left[k].prompt, left[k].seeds) != (right[k].prompt, right[k].seeds) for k in left):
        raise ValueError("Prompt tokenization or per-answer RNG seeds changed")
    by_client = defaultdict(list)
    for c, prompt in sorted({(c, p) for c, p, _ in left}):
        if {r for client, p, r in left if (client, p) == (c, prompt)} != {0, 1, 2}:
            raise ValueError("Unexpected repeat schedule")
        by_client[c].append(prompt)
    if sorted(by_client) != list(range(4)) or any(len(ids) != 4 for ids in by_client.values()):
        raise ValueError("Expected 16 questions, four per client")
    return by_client


def pooled(records):
    x = [sum(getattr(row, field) for row in records) for field in
         ("seconds", "accepted", "proposed", "tokens", "longest")]
    seconds, accepted, proposed, tokens, longest = x
    if min(seconds, proposed, tokens, longest) <= 0:
        raise ValueError("Nonpositive pooled denominator")
    return dict(
        seconds=seconds, accepted=accepted, proposed=proposed,
        committed_tokens=tokens, sum_longest_answer_tokens=longest,
        accepted_per_proposed=accepted/proposed,
        proposed_per_committed=proposed/tokens, accepted_per_committed=accepted/tokens,
        seconds_per_committed=seconds/tokens, seconds_per_longest_total=seconds/longest,
    )


def changes(base, candidate):
    return {
        **{field + "_pp": 100 * (candidate[field] - base[field]) for field in
           ("accepted_per_proposed", "proposed_per_committed", "accepted_per_committed")},
        **{field + "_relative_percent": 100 * (candidate[field] / base[field] - 1) for field in
           ("seconds", "seconds_per_committed", "seconds_per_longest_total")},
    }


def percentile_95(draw):
    ordered = sorted(draw)
    return [ordered[int(0.025 * len(draw)) - 1], ordered[int(0.975 * len(draw)) - 1]]


def split_keys(questions):
    return [(client, question, rep) for client, question in questions for rep in (0, 1, 2)]


def bootstrap_questions(by_client, seed):
    rand = random.Random(seed)
    return [
        [(c, rand.choice(prompts)) for c, prompts in by_client.items() for _ in prompts]
        for _ in range(BOOTSTRAP_DRAWS)
    ]


def compare(base, candidate):
    by_client = validate_pair(base, candidate)
    a, b = pooled(list(base.values())), pooled(list(candidate.values()))
    obs = changes(a, b)
    samples = defaultdict(list)
    for questions in bootstrap_questions(by_client, 42):
        keys = split_keys(questions)
        a_star = pooled([base[k] for k in keys])
        b_star = pooled([candidate[k] for k in keys])
        for field, value in changes(a_star, b_star).items():
            samples[field].append(value)
    return {
        "base_pooled_over_48_groups": a, "candidate_pooled_over_48_groups": b,
        "change": {field: {"point": value, "95pct": percentile_95(samples[field])} for field, value in obs.items()},
    }


def repeat_holdout(groups, order):
    """Choose from one repeat of the same question, measure on its other two repeats."""
    base = groups[order[0]]
    by_client = None
    for v in order:
        by_client = validate_pair(base, groups[v])
    questions = [(c, p) for c, ids in by_client.items() for p in ids]
    base_cost = {
        k: mean(base[(k[0], k[1], r)].seconds for r in (0, 1, 2) if r != k[2])
        for k in base
    }
    scores = {
        "probe_wall_seconds": lambda a: a.seconds,
        "probe_generated_tokens": lambda a: a.tokens,
        "probe_longest_answer": lambda a: a.longest,
        "probe_highest_accepted_per_proposed": lambda a: -a.accepted/a.proposed,
        "probe_highest_accepted_per_committed": lambda a: -a.accepted/a.tokens,
        "probe_lowest_proposed_per_committed": lambda a: a.proposed/a.tokens,
    }
    answer = {}
    samples = [split_keys(p) for p in bootstrap_questions(by_client, 43)]
    for name, score in scores.items():
        chosen = {
            k: min(order, key=lambda v:score(groups[v][k]))
            for k in split_keys(questions)
        }
        held = {
            k: mean(groups[v][(k[0], k[1], r)].seconds for r in (0, 1, 2) if r != k[2])
            for k, v in chosen.items()
        }

        def savings(keys):
            return 100 * (1 - sum(held[k] for k in keys)/sum(base_cost[k] for k in keys))

        answer[name] = {
            "savings_percent_vs_always_first": savings(list(held)),
            "paired_question_bootstrap_95pct": percentile_95([savings(k) for k in samples]),
            "selected_version_counts": dict(Counter(chosen.values())),
            "observed_cheaper_choices": sum(held[k] < base_cost[k] for k in held),
            "observed_costlier_choices": sum(held[k] > base_cost[k] for k in held),
        }
    return answer


def run(root):
    paths = {name:root / rel for name, rel in RUNS.items()}
    manifests = {name: json.loads((p/"manifest.json").read_text()) for name, p in paths.items()}
    core = (
        "arm", "config", "environment", "base_weight_sha256", "input_sha256",
        "snapshot_file_sha256", "source_sha256",
    )
    for field in core:
        if manifests["grid"][field] != manifests["stages"][field]:
            raise ValueError(f"Run manifests differ on {field}")
    if manifests["grid"]["config"]["speculative_config"] != {"method":"mtp", "num_speculative_tokens":1}:
        raise ValueError("MTP-1 was expected")
    grid, grid_weights = load_run(paths["grid"], manifests["grid"])
    stages, stage_weights = load_run(paths["stages"], manifests["stages"])
    if (stage_weights["cloud"] != stage_weights["flat"] or
            stage_weights["cloud"] != grid_weights["cloud"] or len(set(grid_weights.values())) != 3):
        raise ValueError("A/A must install identical parameters, and A/B must be distinct")
    validate_pair(grid["cloud"], stages["cloud"])
    clients = by_placement([stages[f"client{c}"] for c in range(4)], 4)
    edges = by_placement([stages[f"edge{e}"] for e in range(2)], 2)
    return {
        "r125_source_commit": BASELINE_COMMIT,
        "archive_data_sha256": manifests["grid"]["input_sha256"],
        "input_sha256": {
            f"{rel}/{file}": hashlib.sha256((root/rel/file).read_bytes()).hexdigest()
            for rel in RUNS.values()
            for file in ("manifest.json", "events.jsonl", "bench_runs.jsonl")
        },
        "validated_manifest_protocol": {field: manifests["grid"][field] for field in core if field != "config"},
        "installed_parameter_hashes": {"grid":grid_weights, "stages":stage_weights},
        "candidate_minus_minus_cloud": compare(grid["cloud"], grid["minus"]),
        "candidate_plus_minus_cloud": compare(grid["cloud"], grid["plus"]),
        "stage_flat_minus_cloud_identical_weights": compare(stages["cloud"], stages["flat"]),
        "stage_edge_minus_client": compare(clients, edges),
        "stage_cloud_minus_edge": compare(edges, stages["cloud"]),
        "exploratory_repeat_holdout": {
            "candidate_grid": repeat_holdout(grid, ["cloud","minus","plus"]),
            "identical_weights": repeat_holdout(stages, ["cloud","flat"]),
        },
        "interpretation": {
            "contrast": "Positive time changes indicate that the candidate takes longer. Probability/intensity differences are absolute percentage points; time differences are relative percentage.",
            "bootstrap": "Four thousand resamples of questions stratified by logical client, with all three repeats retained. This resamples neither training states nor time blocks.",
            "controlled": "Same tokenized question and per-answer seeds, same MTP1 configuration, one GPU; identical cloud/flat installed-weight checksums.",
            "uncontrolled": "Fixed execution order, sampled sequence length, timing environment, arithmetic and random-number consumption after divergence. A/A is an empirical negative control and shows systematic variation. Its magnitude cannot be subtracted as a causal correction for the other time blocks.",
            "normalization": "Proposals and acceptances per committed output token are descriptive normalization on realized rollouts. The normalized times are not a fixed-prefix, fixed-shape measurement.",
            "repeat_holdout": "For each question, choose using one repeat only and evaluate on the other two seeds. Ties retain cloud. Free probes, per-question deployment changes, overlapping test folds, already observed held-out data and one training realization. Descriptive capability check only.",
            "limits": "R125 excluded every SD arm from deployment. This is an exploratory reanalysis of counters and times, not a protocol replacement, fresh holdout, launch decision, or end-to-end evidence.",
        },
    }


def self_test():
    a = Group(2.0, 1, 2, 5, 3, (1,), (1,2,3,4))
    b = Group(3.0, 2, 2, 6, 4, (1,), (1,2,3,4))
    change = changes(pooled([a]), pooled([b]))
    assert math.isclose(change["accepted_per_proposed_pp"], 50)
    assert math.isclose(change["proposed_per_committed_pp"], -20/3)
    assert math.isclose(change["seconds_relative_percent"], 50)
    keys = [(c, str(q), r) for c in range(4) for q in range(4) for r in range(3)]
    base = dict.fromkeys(keys, a)
    try:
        validate_pair(base, {**base, keys[0]: Group(2.0, 1, 2, 5, 3, (1,), (1,2,3,5))})
    except ValueError:
        pass
    else:
        raise AssertionError("Expected mismatched RNG seeds to fail")
    oracle = repeat_holdout({"cloud":base, "candidate":dict.fromkeys(keys, b)}, ["cloud","candidate"])
    assert oracle["probe_highest_accepted_per_proposed"]["selected_version_counts"] == {"candidate":48}
    assert oracle["probe_highest_accepted_per_proposed"]["savings_percent_vs_always_first"] == -50
    assert oracle["probe_wall_seconds"]["savings_percent_vs_always_first"] == 0
    print("PASS paired identity validation, absolute/relative changes, and held-repeat choice")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--r125", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.r125 is None or a.out is None:
        p.error("--r125 and --out required")
    result = run(a.r125)
    with a.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
