"""Check the same-weight stage control, with the same prompts and per-member seeds."""
import argparse
import json
from pathlib import Path
from paired_traces import compare,token_identity


def check(path):
    rows=[json.loads(x) for x in (path/"bench_runs.jsonl").read_text().splitlines()]
    events=[json.loads(x) for x in (path/"events.jsonl").read_text().splitlines()]
    versions=("cloud","flat")
    installed={i["version"]:i["sha256"] for e in events if e["event"]=="install" for i in e["status"] if i["version"] in versions}
    if set(installed)!=set(versions) or len(set(installed.values()))!=1:
        raise ValueError("Versions must install the identical tensor")
    def keyed(v,mode):return {(r["id"],r["repeat"]):r for r in rows if r["version"]==v and r["mode"]==mode}
    left,right=[keyed(v,"greedy") for v in versions]
    if left.keys()!=right.keys():raise ValueError("Unpaired greedy questions")
    matches=sum(token_identity(x["answers"][0])==token_identity(right[k]["answers"][0]) for k,x in left.items())
    a,b=[keyed(v,"sample") for v in versions]
    out=compare(a,b)
    return {"installed":installed,"same_trajectory_greedy_questions":matches,"n_greedy_questions":len(left),
            "sample":out,"note":"Same model in separate ordered time blocks on the same worker. A/A differences can include scheduling, arithmetic, RNG implementation and timing noise; the contrast does not identify their individual causes."}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--runs",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    with args.out.open("x") as f:
        json.dump({a:check(args.runs/a) for a in ("ar","mtp1")},f,indent=2);f.write("\n")
