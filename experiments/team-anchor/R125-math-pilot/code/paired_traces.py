"""Count observed changes in same-seed mathematical rollouts for each deployed aggregation."""
import argparse
import hashlib
import json
from pathlib import Path


def token_identity(answer):
    return answer["token_ids"], answer["finish_reason"], answer["stop_reason"]


def compare(baseline, candidate):
    if baseline.keys() != candidate.keys() or not baseline:
        raise ValueError("Incomplete matched candidate")
    answers = equal = groups = counter_matches = joint = 0
    counter_names = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
    changes = {key: 0 for key in counter_names}
    for key, ref in baseline.items():
        other = candidate[key]
        if other["prompt_ids"] != ref["prompt_ids"] or [a["seed"] for a in other["answers"]] != [a["seed"] for a in ref["answers"]]:
            raise ValueError("Prompt or sampling streams changed")
        left, right = ref["answers"], other["answers"]
        if len(left) != 4 or len(right) != 4:
            raise ValueError("Incomplete four-member group")
        same = sum(token_identity(a) == token_identity(b) for a, b in zip(left, right))
        answers += len(left)
        equal += same
        groups += same == 4
        counts = []
        for name in counter_names:
            ca, cb = ref["spec_counters"], other["spec_counters"]
            if ref["arm"] != "ar" and (not ca or not cb):
                raise ValueError("Missing SD telemetry")
            delta = (cb or {}).get(name,0) - (ca or {}).get(name,0)
            counts.append(delta)
            changes[name] += delta
        counters_same = not any(counts)
        counter_matches += counters_same
        joint += counters_same and same == 4
    return {"groups":len(baseline), "responses":answers, "unchanged_responses":equal,
            "groups_all_four_unchanged":groups,"groups_all_three_block_counters_unchanged":counter_matches,
            "groups_both_unchanged":joint,"aggregate_counter_change":changes}


def run(root, split):
    comparisons = {}
    for path in sorted(root.rglob("bench_runs.jsonl")):
        manifest = json.loads(path.with_name("manifest.json").read_text())
        if manifest["args"]["split"] != split:
            continue
        if not {"cloud","minus","plus"}.issubset(manifest["versions"]) or manifest["args"]["greedy_trace"].lower() == "true":
            continue
        if not path.with_name("run_summary.json").is_file():
            continue
        arm = manifest["arm"]
        if arm in comparisons:
            raise ValueError("Repeated source for "+arm)
        blocks = {v:{} for v in ["cloud","minus","plus"]}
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row["mode"]!="sample" or row["version"] not in blocks:
                continue
            if row["arm"]!=arm or row["split"]!=split or not row["timing_eligible"]:
                raise ValueError("Mismatched run")
            target=blocks[row["version"]]
            key=(row["id"],row["repeat"])
            if key in target:
                raise ValueError("Duplicated source row")
            target[key]=row
        comparisons[arm]={"input":str(path.relative_to(root)), "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                          **{v:compare(blocks["cloud"],blocks[v]) for v in ["minus","plus"]}}
    if not comparisons:
        raise ValueError("No completed source")
    return {"split":split,"arms":comparisons,"interpretation":"Conditional common-seed comparisons within each decoder. Matched aggregate counters need not imply identical internal decisions. No statistical identification of an acceptance mechanism from elapsed time alone."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--split",choices=["cal","test"],required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=run(args.runs,args.split)
    with args.out.open("x") as dest:
        json.dump(out,dest,indent=2)
        dest.write("\n")
