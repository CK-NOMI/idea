"""Frozen-trace, free binary reward homogeneity Oracle for R125–R127."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from random import Random


ARTIFACTS = {
    "r125_train_summary": ("r125", "results/training/train_summary.json"),
    "r125_generate": ("r125", "results/training/train_rollouts.jsonl"),
    "r125_main_rows": ("r125", "results/training/client_updates.jsonl"),
    "r125_flat_generate": ("r125", "results/training/ordinary_flat_rollouts.jsonl"),
    "r125_flat_rows": ("r125", "results/training/ordinary_flat_updates.jsonl"),
    "r125_continuation": ("r125", "results/continued/ar-replay/continuation.json"),
    "r126_summary": ("r126", "results/sync/summary.json"),
    "r126_rollouts": ("r126", "results/sync/rollouts.jsonl"),
    "r126_groups": ("r126", "results/sync/groups.jsonl"),
    "r127_cohort": ("r127", "data/test.jsonl"),
    "r127_ar": ("r127", "results/ar/groups.jsonl"),
    "r127_mtp1": ("r127", "results/mtp1/groups.jsonl"),
}


def read(path):
    with path.open() as f:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)


def verify_binary(values):
    assert len(values) == 4 and set(values) <= {0, 1}, values
    return sum(values)


def row_features(rewards, answers, phase):
    k = verify_binary(rewards)
    return {"k": k, "zero": k % 4 == 0, "tokens": [len(a) for a in answers], **phase}


def keyed(rows, ids):
    by_key = {tuple(row[x] for x in ids): row for row in rows}
    assert len(by_key) == len(rows)
    return by_key


def join_training(rollouts, rows):
    ids = ("step", "id", "client", "version")
    source = keyed(rollouts, ids)
    train = keyed(rows, ids)
    assert set(source) == set(train)
    links = []
    for key, log in train.items():
        shot = source[key]
        answers = shot["responses"]
        rewards = [a["reward"] for a in answers]
        assert rewards == log["rewards"]
        assert log["nonzero_group"] == (len(set(rewards)) > 1)
        assert all(a["advantage"] == 0 for a in answers) == (len(set(rewards)) == 1)
        assert math.isclose(log["generation_seconds"], shot["generation_seconds"])
        assert sum(len(a["tokens"]) for a in answers) == log["new_token_count"]
        if "branch_group_elapsed_s" in log:
            span = log["branch_group_elapsed_s"]
        elif "start_offset" in log:
            span = log["finish_offset"] - log["start_offset"]
        else:
            span = log["duration_with_copies"]
        clock = {"generation": log["generation_seconds"], "reward": log["reward_seconds"],
                 "forward_replay": log["forward_replay_seconds"], "backward": log["backward_seconds"],
                 "optimizer": log["optimizer_seconds"], "group_elapsed": span}
        if len(set(rewards)) == 1:
            assert all(clock[name] == 0 for name in ("forward_replay", "backward", "optimizer"))
        links.append(row_features(rewards, [a["tokens"] for a in answers], {
            "id": log["id"], "client": log["client"], "wave": log["step"], **clock,
            "finish": [a["finish"] for a in answers], "branch": log.get("branch")}))
    return links


def join_eval(rows, cohort, expected_arm):
    by_id = keyed(cohort, ("id",))
    assert len(by_id) == 48
    links = []
    assert set(keyed(rows, ("id",))) == set(by_id)
    for log in rows:
        desc = by_id[log["id"],]
        assert log["client"] == desc["client"] and log["arm"] == expected_arm and log["repeat"] == 0
        answers = log["answers"]
        joined = [[] for _ in answers]
        finishes = {}
        prev = -1
        for event in log["events"]:
            assert event["arrival_s"] >= prev
            prev = event["arrival_s"]
            for i, tokens, finish in event["stream"]:
                assert i not in finishes
                joined[i].extend(tokens)
                if finish is not None:
                    assert finish == answers[i]["finish"]
                    finishes[i] = event["arrival_s"]
        assert len(finishes) == len(answers) == 4
        assert joined == [a["token_ids"] for a in answers]
        assert 0 < max(finishes.values()) <= log["group_s"]
        links.append(row_features([a["correct"] for a in answers], joined, {
            "id": log["id"], "client": log["client"], "cohort": log["cohort"],
            "generation": log["group_s"], "group_elapsed": log["group_s"],
            "terminal_time": [finishes[i] for i in range(4)],
            "finish": [a["finish"] for a in answers]}))
    # Pair one group per client by their recorded order within each client; used only in proxy.
    next_wave = Counter()
    for row in links:
        row["wave"] = next_wave[row["client"]]
        next_wave[row["client"]] += 1
    assert set(next_wave.values()) == {12}
    return links


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    f = q * (len(values) - 1)
    i = math.floor(f)
    return values[i] + (values[i + 1] - values[i]) * (f - i) if i + 1 < len(values) else values[i]


def ratio(total, released):
    remaining = total - released
    assert total > 0 and remaining >= -1e-7
    return {"baseline_seconds": total, "free_skip_seconds": released,
            "remaining_seconds": max(0., remaining), "fraction_removed": released / total,
            "speedup": total / remaining if remaining > 1e-12 else None,
            "overhead_margin_seconds_at_2x": released - total / 2,
            "additional_fraction_of_retained_work_to_eliminate_for_2x": (max(0., remaining - total/2) / remaining if remaining > 1e-12 else 0.),
            "interpretation_of_margin": "Positive is maximum all-in new cost at 2x; negative is additional work to remove even with zero new cost."}


def parallel_proxy(rows, additionally_remove_stage=None):
    waves = defaultdict(list)
    for row in rows:
        waves[row["wave"]].append(row)
    assert all(len(wave) == 4 and {row["client"] for row in wave} == set(range(4)) for wave in waves.values())
    before = [max(x["group_elapsed"] for x in wave) for wave in waves.values()]
    after = [max((x["group_elapsed"] - x.get(additionally_remove_stage, 0.) for x in wave if not x["zero"]),
                 default=0.) for wave in waves.values()]
    result = ratio(sum(before),sum(before) - sum(after))
    result["wave_baseline_seconds"] = before
    result["wave_remaining_seconds"] = after
    result["scope"] = ("Counterfactual synchronous four independent clients, one group each per wave, "
                       "all start together at recorded duration, no network, contention or startup. Not observed.")
    return result


def stratified_interval(rows):
    """Sampling uncertainty across the measured question cohort, not training states or systems."""
    by_client = defaultdict(list)
    for row in rows:
        by_client[row["client"]].append(row)
    random = Random(901932)
    released=[]
    for _ in range(4000):
        sample = [random.choice(group) for group in by_client.values() for _ in group]
        released.append(sum(row["generation"] for row in sample if row["zero"])/sum(row["generation"] for row in sample))
    return [quantile(released,.025), quantile(released,.975)]


def stats(rows, train_total=None):
    zero = [x for x in rows if x["zero"]]
    keys = ("generation", "reward", "forward_replay", "backward", "optimizer", "group_elapsed")
    phases = {k: {"all_seconds":sum(x[k] for x in rows),
                  "zero_advantage_group_seconds":sum(x[k] for x in zero)}
              for k in keys if k in rows[0]}
    result = {"groups":len(rows), "prompt_ids_with_zero_group": [x["id"] for x in zero],
              "groups_by_correct_count":dict(sorted(Counter(x["k"] for x in rows).items())),
              "zero_advantage_groups":len(zero), "mixed_groups":len(rows)-len(zero),
              "decoded_tokens":sum(sum(x["tokens"]) for x in rows),
              "zero_group_decoded_tokens":sum(sum(x["tokens"]) for x in zero),
              "observed_non_length_terminations":sum(f != "length" for x in rows for f in x["finish"]),
              "zero_group_non_length_terminations":sum(f != "length" for x in zero for f in x["finish"]),
              "serial_generation_oracle":ratio(phases["generation"]["all_seconds"], phases["generation"]["zero_advantage_group_seconds"]),
              "serial_whole_groups_oracle":ratio(phases["group_elapsed"]["all_seconds"],phases["group_elapsed"]["zero_advantage_group_seconds"]),
              "phase_ledger":phases, "counterfactual_four_client_wave_barrier":parallel_proxy(rows),
              "group_p95_before_s":quantile([x["group_elapsed"] for x in rows],.95),
              "group_p95_same_scheduled_slots_skip_zeros_s":quantile([x["group_elapsed"] if not x["zero"] else 0. for x in rows],.95),
              "group_p95_retained_mixed_only_s":quantile([x["group_elapsed"] for x in rows if not x["zero"]],.95),
              "max_group_seconds_before":max(x["group_elapsed"] for x in rows),
              "max_group_seconds_retained":max((x["group_elapsed"] for x in rows if not x["zero"]),default=0.),
              "eval_accuracy_note":"Observed original samples only. Removed rollouts cannot be used for evaluation."}
    if train_total is not None:
        assert train_total >= phases["group_elapsed"]["all_seconds"]-1e-6
        result["train_cycle_keep_unattributed_seconds"] = ratio(train_total,phases["group_elapsed"]["zero_advantage_group_seconds"])
        result["train_cycle_generation_and_grading_only"] = ratio(train_total,phases["generation"]["zero_advantage_group_seconds"]+phases["reward"]["zero_advantage_group_seconds"])
        result["unattributed_cycle_seconds"] = train_total-phases["group_elapsed"]["all_seconds"]
        release_groups = phases["group_elapsed"]["zero_advantage_group_seconds"]
        # Backward still runs on mixed groups. This grants exact activation reuse for free.
        release_replay = phases["forward_replay"]["all_seconds"] - phases["forward_replay"]["zero_advantage_group_seconds"]
        absolute = ratio(train_total, release_groups + release_replay)
        result["compound_zero_group_and_free_exact_forward_replay_oracle"] = {
            "conditional_serial_cycle": absolute,
            "counterfactual_four_client_wave_barrier": parallel_proxy(rows, "forward_replay"),
            "extra_seconds_removed_from_retained_mixed_groups": release_replay,
            "scope": "Also delete every retained group's teacher-forced forward replay at no memory/correctness cost. Backward remains. This optimization was not implemented or timed."}
    if "terminal_time" in rows[0]:
        after_labels = sum(max(0.,x["group_elapsed"]-max(x["terminal_time"])) for x in zero)
        result["terminal_only_knowledge"] = ratio(phases["group_elapsed"]["all_seconds"],after_labels)
        result["terminal_only_note"] = ("A trigger observing only actual terminal labels cannot know zero variance until the fourth label. "
                                        "Endpoint-to-return overhead is an upper bound before charging the scorer; no early generation avoided.")
        result["fraction_removed_bootstrap_95_stratified_by_client"] = stratified_interval(rows)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("r125", "r126", "r127", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    args=p.parse_args()
    paths={key:getattr(args,parent)/suffix for key,(parent,suffix) in ARTIFACTS.items()}
    obj={key:read(path) for key,path in paths.items()}
    r125main=join_training(obj["r125_generate"],obj["r125_main_rows"])
    same_first = [x for x in obj["r125_generate"] if x["step"]==0]
    first_train = [x for x in obj["r125_main_rows"] if x["step"]==0]
    r125flat=join_training(same_first+obj["r125_flat_generate"],first_train+obj["r125_flat_rows"])
    s125=obj["r125_train_summary"]
    assert len(r125main)==len(r125flat)==8 and len(s125["clients"])==8
    assert sum(x["zero"] for x in r125main)==s125["total_groups"]-s125["nonzero_groups"]
    grouped=join_training(obj["r126_rollouts"],obj["r126_groups"])
    # Group clock includes installation, generation, score, forward, backward, and writeback.
    r126_branches={}
    for branch, summary in obj["r126_summary"]["branches"].items():
        rows=[r for r in grouped if r["branch"]==branch]
        assert len(rows)==8 and math.isclose(sum(r["group_elapsed"] for r in rows),summary["branch_group_elapsed_s"])
        aggregation=summary["cloud_reduction_seconds"]+sum(r["reduction_seconds"] for r in obj["r126_summary"]["region_aggregation"] if r["branch"]==branch)
        r126_branches[branch]=stats(rows,summary["branch_group_elapsed_s"]+aggregation)
    cont=obj["r125_continuation"]
    cont_info={"new_groups":len(cont["rows"]),"mixed_groups":cont["mixed_groups"],
               "raw_rollout_seconds":cont["single_gpu_batch_generation_s"],
               "actual_parameter_delta_l2":cont["formal_update_l2"],
               "excluded_from_speedup_reason":"No mixed group or nonzero training update; deleting the entire continuation cannot establish faster task-quality improvements."}
    arms={a:stats(join_eval(obj["r127_"+a],obj["r127_cohort"],a)) for a in ("ar","mtp1")}
    result={"scope":"Pure counterfactual upper bound for deletion only, conditional on this frozen, actually sampled workload. No online label predictor, conditional sampler, equality of training trajectories under removal, statistical generalization or 2x against a contemporary SOTA training method established.",
            "objective_contract":"For exactly the recorded binary, group-relative centered reward-only update, a homogeneous reward vector has zero policy gradient. Does not infer zero optimizer state change in implementations with per-step Adam momentum, weight decay, KL, entropy, clipping mixed with regularizers, dynamic renormalization, or fewer valid groups. A dropped group must preserve estimator weighting, optimizer/scheduler/collective state and sample independence.",
            "oracle_contract":"Full future rewards are free and known before generation; zero-advantage group rollout and associated measured serial group work become zero while retaining actual sampled informative groups and fixed aggregation. No paired actual end-to-end same-accuracy replacement, network capacity or deployment RAM measured.",
            "input_hashes":{k:{"path":ARTIFACTS[k][1],"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in paths.items()},
            "r125_main_train":stats(r125main,s125["stage_seconds"]),
            "r125_same_workload_ordinary_flat_proxy":stats(r125flat,s125["ordinary_flat"]["stage_seconds_reusing_identical_first_wave"]),
            "r125_new_continuation":cont_info,
            "r126_two_branches_train":r126_branches,
            "r127_frozen_checkpoint_generation_only":arms,
            "global_metrics_2x": {"time_to_quality":None,"physical_WAN":None,"peak_GPU_memory":None,
                                  "exact_GSM8K_accuracy_doubled":None,
                                  "reason":"No deployment experiment to measure these, and maximizing accuracy has a hard upper bound of one. A loss or error ratio is a different target from raw accuracy."}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
