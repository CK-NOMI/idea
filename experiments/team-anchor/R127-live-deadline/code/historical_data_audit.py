"""An availability audit of R125/R126 evidence for R127 deadline estimands."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics


def read_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nested_timing_keys(node):
    pattern = re.compile(r"time|seconds|(^|_)(s|ns|ts)$|offset|arrival|deadline|receiv|elapsed", re.I)
    keys = set()
    if isinstance(node, dict):
        for name, value in node.items():
            if pattern.search(name):
                keys.add(name)
            keys.update(nested_timing_keys(value))
    elif isinstance(node, list):
        for item in node:
            keys.update(nested_timing_keys(item))
    return keys


def result_coverage(root, pattern):
    return sorted((root / "results").glob(pattern))


def bench_inventory(paths):
    count_by_arm, count_by_mode, answer_time_counts, counter_shapes = (Counter() for _ in range(4))
    distinct, actual_keys = set(), set()
    groups = 0
    for path in paths:
        for row in read_lines(path):
            groups += 1
            count_by_arm[row["arm"]] += 1
            count_by_mode[row["mode"]] += 1
            distinct.add(tuple(row[k] for k in ["arm","split","version","mode","repeat","id"]))
            actual_keys.update(nested_timing_keys(row))
            for answer in row["answers"]:
                for name in ("queue_s", "prefill_to_first_s", "decode_s", "ttft_s"):
                    answer_time_counts[name] += answer.get(name) is not None
            keys = ",".join(sorted((row.get("spec_counters") or {}).keys()))
            counter_shapes[keys or "absent"] += 1
    return {"files":len(paths),"rows":groups,"distinct_group_keys_within_inventory":len(distinct),
            "counts_by_arm":dict(count_by_arm),"counts_by_mode":dict(count_by_mode),
            "counter_shapes":dict(counter_shapes),"nonnull_answer_clock_summaries":dict(answer_time_counts),
            "any_timing_keys":sorted(actual_keys)}


def event_inventory(paths):
    event_counts, key_fields, clock_fields = Counter(), {}, {}
    for path in paths:
        for row in read_lines(path):
            tag = row["event"]
            event_counts[tag] += 1
            key_fields.setdefault(tag,set()).update(row)
            clock_fields.setdefault(tag,set()).update(nested_timing_keys(row))
    return {"files":len(paths),"event_counts":dict(event_counts),
            "top_keys_by_event":{key:sorted(value) for key,value in key_fields.items()},
            "any_timing_keys_by_event":{key:sorted(value) for key,value in clock_fields.items()}}


def log_inventory(root):
    logistics=[]
    for path in sorted((root / "logs").glob("*.log")):
        data=path.read_text(errors="replace")
        spec=[line for line in data.splitlines() if "SpecDecoding metrics:" in line]
        if spec:
            logistics.append({"name":path.name,"line_count":len(spec),"sha256":digest(path),
                              "has_arm_prompt_group_key":any(re.search(r"test-\d+|train-\d+",line) for line in spec),
                              "has_subsecond_log_clock":any(re.search(r"\d\d:\d\d:\d\d\.\d+",line) for line in spec)})
    monitors=[]
    for path in sorted((root / "logs").glob("*gpu.csv")):
        with path.open(encoding="utf-8") as file:
            rows=list(csv.DictReader(file, skipinitialspace=True))
        if not rows or "timestamp" not in rows[0]:
            raise ValueError("Expected timestamped GPU telemetry")
        from datetime import datetime
        absolute=[datetime.fromisoformat(r["timestamp"].strip().replace("/","-")) for r in rows]
        gaps=[(right-left).total_seconds() for left,right in zip(absolute,absolute[1:])]
        monitors.append({"name":path.name,"columns":list(rows[0]),"sample_count":len(rows),
                         "median_interval_seconds":statistics.median(gaps) if gaps else None,"sha256":digest(path)})
    return {"spec_metrics_files":logistics,"total_native_spec_log_lines":sum(x["line_count"] for x in logistics),
            "gpu_telemetry":monitors}


def witness():
    # A short, valid point-draft progress pattern. The first token follows
    # prefill. For subsequent nonterminal blocks, 2 tokens means 1 accepted
    # draft + 1 bonus, while 1 means the draft was rejected and replaced.
    increments = [1,2,1,2,1]
    counts = [0,1,0,1,0]
    cutoff = 250
    starts = [[25,90,145,230,390],[25,120,165,310,390]]
    outcomes=[]
    for arrivals in starts:
        assert len(arrivals)==len(increments)==len(counts)
        before=[i for i,t in enumerate(arrivals) if t<=cutoff]
        outcomes.append({"message_arrival_ms":arrivals,
                         "same_historically_archived_totals":{"first_token_ms":arrivals[0],
                           "first_to_last_ms":arrivals[-1]-arrivals[0],
                           "n_generated_tokens":sum(increments),"n_draft_attempts":len(arrivals)-1,
                           "n_draft_accepted":sum(counts),"outer_group_completion_ms":410},
                         "committed_before_cutoff":sum(increments[i] for i in before),
                         "accepted_before_cutoff":sum(counts[i] for i in before)})
    assert outcomes[0]["same_historically_archived_totals"]==outcomes[1]["same_historically_archived_totals"]
    assert outcomes[0]["accepted_before_cutoff"]!=outcomes[1]["accepted_before_cutoff"]
    return {"scope":"Constructed observational compatibility example, not real data; full tokens, verification ordering, per-answer end points and counters can coincide while interior wall-clock observations differ.",
            "cutoff_ms":cutoff,"increment_per_message":increments,"accepted_per_message":counts,"completions":outcomes}


def report(r125,r126):
    all_bench=result_coverage(r125,"**/bench_runs.jsonl")
    all_events=result_coverage(r125,"**/events.jsonl")
    primary_bench=[p for p in all_bench if p.parts[-3] in {"test-grid","cal-grid","stage-controls","numeric-repeat"}]
    primary_events=[p for p in all_events if p.parts[-3] in {"test-grid","cal-grid","stage-controls","numeric-repeat"}]
    r125_inputs=[r125/"code/bench.py",r125/"code/bench_worker.py",*result_coverage(r125,"training/*.jsonl"),*all_bench,*all_events]
    paths126=[r126/"code/prefix_worker.py",r126/"code/fixed_prefix.py",r126/"results/native-point.jsonl",
              r126/"results/sync/groups.jsonl",r126/"results/sync/rollouts.jsonl"]
    bench=bench_inventory(all_bench)
    events=event_inventory(all_events)
    log=log_inventory(r125)
    if set(bench["any_timing_keys"]) - {"queue_s","prefill_to_first_s","decode_s","ttft_s","seconds","rollback_seconds"}:
        raise ValueError("An unexpected archived timing field needs manual classification")
    if events["top_keys_by_event"].get("start_group") != ["event","key"]:
        raise ValueError("A start event may now carry genuine timing")
    expected_shapes={"install":{"event","seconds","status"},"warmup":{"event","row"},
                     "start_group":{"event","key"},
                     "instrumented_repeat_outside_primary":{"event","row","patched","spans","note"}}
    if any(set(fields)!=expected_shapes.get(tag) for tag,fields in events["top_keys_by_event"].items()):
        raise ValueError("An archived event schema changed; manually re-evaluate front-end availability")
    if any(item["has_arm_prompt_group_key"] or item["has_subsecond_log_clock"] for item in log["spec_metrics_files"]):
        raise ValueError("Spec logger may now support subsecond group attribution")
    train_count={}
    for path in result_coverage(r125,"training/*.jsonl"):
        rows=read_lines(path)
        train_count[path.stem]={"rows":len(rows),"timing_fields":sorted(set().union(*(nested_timing_keys(r) for r in rows)))}
    native=read_lines(paths126[2])
    assert "meta" in native[0]
    proposal_count=Counter()
    observed_fields=set()
    for row in native[1:]:
        proposal_count[row["version"]]+=1
        for step in row["capture"]:
            observed_fields.update(step)
    if observed_fields!={"sampled","proposal"} or nested_timing_keys(native) != {"answer_offset"}:
        raise ValueError("Native capture schema unexpectedly contains additional fields")
    return {"scope":"Read-only historical availability and leakage audit. Archive file counts include recovery copies; distinct group keys and canonical inventory are shown separately. No fitting from retrospective groups.",
            "decision":"Neither R125 nor R126 supplies training or test rows for a real within-rollout deadline X/S predictor.",
            "r125":{
                "archive_bench":bench,"canonical_bench":bench_inventory(primary_bench),
                "archive_events":events,"canonical_events":event_inventory(primary_events),"logging":log,
                "training_group_timing":train_count,
                "availability_facts":[
                    "Prompt IDs and fixed study strata can be known when a request is dispatched.",
                    "bench.py computes engine counter differences across a blocking LLM.generate call; only final deltas are saved.",
                    "The retained per-answer queue/prefill/TTFT/decode scalars are retrospective request-clock summaries, without group receipt time for individual ordinary tokens or verifier counters.",
                    "events.jsonl start_group carries no time; the time-bearing installation records do not date individual rollout messages.",
                    "Profile spans are sums per operator name after CUDA synchronization in an instrumented separate repeat, not chronological event timestamps.",
                    "Native log summaries and device-monitor streams are real timestamped aggregates, but lack a per-group availability clock or per-request counter attribution at 100–400 ms.",
                    "Training start/finish offsets concern group work with separate model/code, not receipt of streamed SD events. They cannot be joined to matching hypothetical branches by token or seed alone."]},
            "r126":{"native_point_rows":len(native)-1,"rows_by_version":dict(proposal_count),
                    "per_capture_fields":sorted(observed_fields),
                    "paired_sync_groups":len(read_lines(paths126[3])),"paired_sync_rollout_groups":len(read_lines(paths126[4])),
                    "availability_facts":[
                        "Prefix worker captures native sampled/proposal tensors in GPU order. The blocking RPC copies the list after generation, with neither Torch callback wall-clock nor frontend receipt timestamps retained.",
                        "Native fixed-prefix proposals and final probe counters are useful for mechanism verification; they do not observe when an online decision maker could obtain them.",
                        "Sync branch paired training timings and snapshot hashes observe intervention tasks, but no within-group ordinary or verification message arrivals."]},
            "admissibility":{
                "runtime_known_ex_ante_covariates":["prompt/task","region/client mapping","model/version and decode cap"],
                "timestamped_within_group_ordinary_features":False,
                "timestamped_within_group_verification_features":False,
                "prospective_decision_choices_with_matched_time_to_quality":False,
                "usable_deadline_train_rows":0,"usable_deadline_eval_rows":0,
                "forbidden_substitutions":["fraction of eventual count proportional to final wall time","truncate complete answers by token index and call them visible at a wall-clock deadline","sum or linearly interpolate per-request endpoint scalars as shared message chronology","use the nearest GPU telemetry timestamp as token availability","attach final counters to start_group or an earlier query"]},
            "nonidentification_witness":witness(),
            "sha256":{"r125":{str(p.relative_to(r125)):digest(p) for p in r125_inputs},
                      "r126":{str(p.relative_to(r126)):digest(p) for p in paths126}}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--r125",type=Path,required=True)
    p.add_argument("--r126",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    data=report(args.r125,args.r126)
    with args.out.open("x",encoding="utf-8") as file:
        json.dump(data,file,indent=2,ensure_ascii=False,sort_keys=True)
        file.write("\n")


if __name__=="__main__":
    main()
