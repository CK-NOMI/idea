"""Audit identical-prefix greedy divergence from paired vLLM telemetry; no timing claims."""
import argparse
import hashlib
import json
from pathlib import Path


def first_difference(left,right):
    return next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b),
                None if len(left)==len(right) else min(len(left),len(right)))


def evidence(a,b):
    left,right=a["token_ids"],b["token_ids"]
    idx=first_difference(left,right)
    if idx is None:
        termination = lambda item: (item["finish_reason"], item["stop_reason"])
        if termination(a) != termination(b):
            return {"match":False,"equal_token_ids":True,"n":len(left),"first_difference_index":len(left),
                    "ar_termination":termination(a),"spec_termination":termination(b)}
        return {"match":True,"n":len(left)}
    def at(row):
        ids=row["token_ids"]
        top=row.get("greedy_topk")
        if idx>=len(ids):
            return {"ended":True,"finish_reason":row["finish_reason"]}
        trace=top[idx] if top is not None else None
        margin=(trace[0][1]-trace[1][1]) if trace and len(trace)>1 else None
        return {"token_id":ids[idx],"top5":trace,"top1_minus_top2_logprob":margin}
    return {"match":False,"first_difference_index":idx,"shared_generated_prefix":left[:idx],
            "ar_at_first_difference":at(a),"spec_at_first_difference":at(b)}


def load(path,arm):
    records={}
    for line in path.read_text().splitlines():
        row=json.loads(line)
        if row["mode"]!="greedy":
            continue
        if row["arm"]!=arm or len(row["answers"])!=1:
            raise ValueError("Wrong arm or non-singleton greedy audit")
        key=(row["version"],row["id"],row["repeat"])
        if key in records:
            raise ValueError("Repeated greedy row")
        records[key]=row
    return records


def compare(ref,test,arm):
    left,right=load(ref,"ar"),load(test,arm)
    if not right or not right.keys() <= left.keys():
        raise ValueError("No row to compare or baseline missing matching rows")
    results=[]
    for (version,doc,repeat),s in right.items():
        a=left[version,doc,repeat]
        if a["prompt_ids"]!=s["prompt_ids"]:
            raise ValueError("Input differs")
        item=evidence(a["answers"][0],s["answers"][0])
        item.update({"version":version,"id":doc,"repeat":repeat})
        results.append(item)
    return {"arm":arm,"reference_sha256":hashlib.sha256(ref.read_bytes()).hexdigest(),
            "observed_sha256":hashlib.sha256(test.read_bytes()).hexdigest(),"count":len(results),
            "mismatches":sum(not r["match"] for r in results),"by_document":results}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--ar",type=Path)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--arm")
    p.add_argument("--out",type=Path)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        assert first_difference([1,2],[1,3])==1 and first_difference([1],[1,2])==1
        assert first_difference([2,1],[2,1]) is None
        term={"token_ids":[3],"finish_reason":"length","stop_reason":None}
        assert not evidence(term,{**term,"finish_reason":"stop"})["match"]
        print("PASS divergence, length and termination-only cases")
    else:
        if None in (args.ar,args.candidate,args.arm,args.out): p.error("inputs/arm/out required")
        result=compare(args.ar,args.candidate,args.arm)
        with args.out.open("x") as f: f.write(json.dumps(result,indent=2)+"\n")
        print("paired",result["count"],"mismatches",result["mismatches"])
        if result["mismatches"]: raise SystemExit(2)
