"""CPU reconstruction of singleton vLLM v0.17.1 greedy n-gram blocks, from saved token IDs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from bench_greedy_audit import first_difference


ROOT = Path(__file__).resolve().parents[1]
COUNTERS = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
UPSTREAM = "https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/spec_decode/ngram_proposer.py"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def propose(context, low, high, width, max_model_len):
    # Upstream reverse-KMP picks the earliest original occurrence amongst
    # the longest qualifying matches. An earlier match may overlap the suffix.
    width = min(width, max_model_len - len(context))
    if width <= 0:
        return []
    for size in range(min(high, len(context) - 1), low - 1, -1):
        suffix = context[-size:]
        for start in range(len(context) - size):
            if context[start:start + size] == suffix:
                end = start + size
                return context[end:end + width]
    return []


def replay(prompt, output, config):
    if not prompt or not output:
        raise ValueError("Expected nonempty prompt and output")
    low, high, width, max_len = config
    counts = dict.fromkeys(COUNTERS, 0)
    events = [{"role": "prefill_target", "block_start_index": 0, "draft_ids": []}]
    first_draft = None
    while len(events) < len(output):
        start = len(events)
        draft = propose(prompt + output[:start], low, high, width, max_len)
        if draft:
            if first_draft is None:
                first_draft = start
            counts["num_drafts"] += 1
            counts["num_draft_tokens"] += len(draft)
        block = {"block_start_index": start, "draft_ids": draft}
        for offset, token in enumerate(draft):
            if len(events) == len(output):
                break
            if token != output[len(events)]:
                events.append({**block, "role": "first_reject_target_correction", "draft_position": offset})
                break
            events.append({**block, "role": "accepted_draft", "draft_position": offset})
            counts["num_accepted_tokens"] += 1
        else:
            if len(events) < len(output):
                events.append({**block, "role": "target_bonus" if draft else "no_draft_target"})
    return events, counts, first_draft


def load_arm(directory, arm):
    raw = (directory / "bench_runs.jsonl").read_bytes()
    manifest_raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest["arm"] != arm or manifest["environment"]["vllm"] != "0.17.1":
        raise ValueError(f"Expected vLLM v0.17.1 and arm {arm}")
    if not json.loads((directory / "run_summary.json").read_bytes())["arm_activity_pass"]:
        raise ValueError(f"Inactive or incomplete arm {arm}")
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        if row["mode"] != "greedy":
            continue
        key = (row["split"], row["version"], row["id"], row["repeat"])
        if key in rows or row["arm"] != arm or row["group_size"] != 1 or len(row["answers"]) != 1:
            raise ValueError(f"Invalid singleton greedy row {key}")
        answer = row["answers"][0]
        if answer["finish_reason"] not in ("stop", "length") or not answer["token_ids"]:
            raise ValueError(f"Invalid completion {key}")
        rows[key] = row
    if not rows:
        raise ValueError(f"No greedy rows in {directory}")
    return rows, manifest, {"arm":arm, "runs_sha256":sha(raw), "manifest_sha256":sha(manifest_raw)}


def analyse(ar, lookup, config):
    a, l = ar["answers"][0], lookup["answers"][0]
    x, y = a["token_ids"], l["token_ids"]
    if ar["prompt_ids"] != lookup["prompt_ids"] or a["seed"] != l["seed"]:
        raise ValueError("Different input prompt or seed")
    events, counts, first_draft = replay(lookup["prompt_ids"], y, config)
    actual = lookup["spec_counters"]
    if not all(isinstance(actual[k], int) and actual[k] >= 0 for k in COUNTERS):
        raise ValueError("Missing or invalid observed counters")
    actual = {k: actual[k] for k in COUNTERS}
    exact = actual == counts
    index = first_difference(x,y)
    terminal = lambda ans: {k:ans.get(k) for k in ("finish_reason", "stop_reason", "ended_with_eos_id")}
    split, version, doc, rep = (lookup[k] for k in ("split", "version", "id", "repeat"))
    row = {"split":split, "version":version, "id":doc, "repeat":rep,
           "ar_output_length":len(x), "lookup_output_length":len(y),
           "ar_termination":terminal(a), "lookup_termination":terminal(l),
           "first_nonempty_draft_index":first_draft, "generated_token_indices_are_zero_based":True,
           "visible_replay_counts":counts, "observed_engine_counts":actual, "counters_match":exact,
           "last_visible_role_in_replay":events[-1]["role"],
           "first_difference":None}
    if index is None and terminal(a) == terminal(l):
        return row
    if index is None:
        index = len(y)
    evidence = {"index":index, "ar_token":x[index] if index < len(x) else None,
                "lookup_token":y[index] if index < len(y) else None}
    if index >= min(len(x),len(y)):
        evidence["classification"] = "termination_boundary"
    elif not exact:
        evidence["classification"] = "unknown"
    else:
        event = dict(events[index])
        evidence["classification"] = event.pop("role")
        evidence.update(event)
    row["first_difference"] = evidence
    return row


def run(directory):
    reference, ar_manifest, ar_sources = load_arm(directory/"ar","ar")
    result = {"scope":"Conditional CPU replay of saved singleton greedy token IDs and native engine counters. "
              "The first token is sampled from target prefill. After each commit the earliest longest suffix "
              "proposes up to K tokens. At first mismatch the target emits a correction; after all are accepted "
              "the target emits a bonus. With no draft the target emits one token. EOS/cap ends the visible replay. "
              "Counters may include verification beyond the last returned token. A counter mismatch leaves the "
              "first token divergence unclassified. Aggregate agreement is a consistency check; no per-step GPU trace was recorded.",
              "upstream":UPSTREAM, "sources":[ar_sources], "arms":{}}
    for arm in ("lookup2","lookup4"):
        rows, manifest, source = load_arm(directory/arm,arm)
        result["sources"].append(source)
        if rows.keys() != reference.keys():
            raise ValueError(f"Incomplete paired {arm} data")
        for field in ("input_sha256","snapshot_file_sha256","base_weight_sha256","environment"):
            if manifest[field] != ar_manifest[field]:
                raise ValueError(f"Mismatched {field} for {arm}")
        spec = manifest["config"]["speculative_config"]
        if spec["method"] != "ngram":
            raise ValueError(f"Missing ngram method on {arm}")
        low, high = spec["prompt_lookup_min"], spec["prompt_lookup_max"]
        width, limit = spec["num_speculative_tokens"], manifest["config"]["max_model_len"]
        if low < 1 or high < low or width < 1 or limit != ar_manifest["config"]["max_model_len"]:
            raise ValueError("Unsupported lookup configuration")
        documents = [analyse(reference[k], rows[k], (low,high,width,limit)) for k in sorted(rows)]
        differences = [d["first_difference"] for d in documents if d["first_difference"] is not None]
        result["arms"][arm] = {"greedy_pairs":len(rows), "mismatches":len(differences),
              "identical_counters":sum(d["counters_match"] for d in documents),
              "first_difference_class_counts":dict(Counter(d["classification"] for d in differences)),
              "config":spec, "by_pair":documents}
    return result


def self_test():
    # Tie for the longest suffix chooses the earliest original match.
    assert propose([1,2,3,4,1,2,9,4,1,2],2,2,2,32)==[3,4]
    assert propose([1,1,1],2,8,4,32)==[1]
    assert not propose([1,2,1,2],2,8,4,4)
    # First token completes suffix [1,2]; earliest occurrence proposes [3,4].
    prompt = [1,2,3,4,1]
    ev,c,f = replay(prompt,[2,3,4,9],(2,8,2,32))
    assert [e["role"] for e in ev]==["prefill_target","accepted_draft","accepted_draft","target_bonus"]
    assert tuple(c.values())==(1,2,2) and f==1
    ev,c,_ = replay(prompt,[2,7,8],(2,8,2,32))
    assert [e["role"] for e in ev]==["prefill_target","first_reject_target_correction","no_draft_target"]
    ev,c,_ = replay(prompt,[2,3],(2,8,2,32))
    assert len(ev)==2 and tuple(c.values())==(1,2,1)  # visible cap inside block
    print("PASS earliest suffix, overlap, model bound, correction, bonus, no proposal and terminal visibility")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT/"results/cal-fixed")
    p.add_argument("--out",type=Path,default=ROOT/"results/lookup-greedy-trace.json")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
    else:
        report=run(args.root)
        with args.out.open("x") as out:
            json.dump(report,out,indent=2,allow_nan=False)
            out.write("\n")
        for arm,summary in report["arms"].items():
            print(arm,summary["greedy_pairs"],summary["identical_counters"],summary["first_difference_class_counts"])
