"""Aggregate direct wall clocks, verification counters and non-additive diagnostic spans."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean,median


def percentile(values, p):
    xs=sorted(values)
    position=(len(xs)-1)*p
    lo=int(position)
    return xs[lo]+(xs[min(lo+1,len(xs)-1)]-xs[lo])*(position-lo)


def summarize(run):
    manifest=json.loads((run/"manifest.json").read_text())
    saved=defaultdict(list)
    for row in map(json.loads,(run/"bench_runs.jsonl").read_text().splitlines()):
        if row["mode"]=="sample":
            saved[row["version"]].append(row)
    profile={}
    for event in map(json.loads,(run/"events.jsonl").read_text().splitlines()):
        if event["event"]=="instrumented_repeat_outside_primary":
            profile[event["row"]["version"]]={"id":event["row"]["id"],"spans":event["spans"],
                                            "profile_wall_s":event["row"]["seconds"]}
    versions={}
    for ver,rows in saved.items():
        responses=[a for row in rows for a in row["answers"]]
        clocks=[r["seconds"] for r in rows]
        repeats=len(set(r["repeat"] for r in rows))
        counts={k:sum((r["spec_counters"] or {}).get(k,0) for r in rows)
                for k in ("num_drafts","num_draft_tokens","num_accepted_tokens")}
        per_client=defaultdict(float)
        for row in rows:
            per_client[row["client"]]+=row["seconds"]/repeats
        durations={}
        for k in ("queue_s","prefill_to_first_s","decode_s","ttft_s"):
            a=[v[k] for v in responses if v.get(k) is not None]
            durations[k]={"observed":len(a),"median_s":median(a) if a else None,
                          "p95_s":percentile(a,.95) if a else None}
        versions[ver]={"groups":len(rows),"reporting_repeats":repeats,"responses":len(responses),
                       "correct":sum(a["correct"] for a in responses),"generated_tokens":sum(len(a["token_ids"]) for a in responses),
                       "hitting_length_limit":sum(a["finish_reason"]=="length" for a in responses),
                       "per_repeat_serial_group_s":sum(clocks)/repeats,"group_p95_s":percentile(clocks,.95),"max_group_s":max(clocks),
                       "per_client_serial_s_per_repeat":dict(per_client),"slowest_client_s":max(per_client.values()),
                       "request_span_overlapping":durations,"counts_all_repeats":counts,
                       "uncommitted_draft_slots":counts["num_draft_tokens"]-counts["num_accepted_tokens"],
                       "isolated_rollback_s":None,"separate_diagnostic":profile.get(ver)}
    summary=run/"run_summary.json"
    info=json.loads(summary.read_text()) if summary.is_file() else {}
    return {"arm":manifest["arm"],"versions":versions,"last_process_startup_s":info.get("startup_s"),
            "last_process_warmup_s":info.get("warmup_s"),"last_process_install_s":info.get("install_s")}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    r={p.parent.name:summarize(p.parent) for p in sorted(args.grid.glob("*/manifest.json"))}
    with args.out.open("x") as f:
        json.dump({"arms":r,"scope":"Whole four-member-group wall times; member spans overlap. Instrumented extra repeats report GPU-stream and host spans that can overlap or include launch gaps. Target forward includes prefill and verification. Dropped draft slots are counts, not an isolated rollback timer. For resumed arms the wall sample grid excludes crashes; check process logs separately."},f,indent=2)
        f.write("\n")
