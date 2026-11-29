"""Join the real synchronization branches by prompt and check like-for-like training."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def run(root, train):
    summary=json.loads((root/"summary.json").read_text())
    data={d["id"]:d for d in lines(train)}
    rollouts=lines(root/"rollouts.jsonl")
    records={(r["step"],r["client"],r["id"],r["version"].split("_",1)[0]):r for r in rollouts}
    if len(records)!=len(rollouts) or len(rollouts)!=16 or len(data)!=8:
        raise ValueError("Unexpected groups")
    changes=[]
    by_wave={0:Counter(),1:Counter()}
    for step,client,ident in sorted({k[:3] for k in records}):
        a,b=(records[step,client,ident,version] for version in ("early","late"))
        if any(a[k]!=b[k] for k in ("seed","prompt_ids","group_size","temperature","top_p","top_k","completion_limit")):
            raise ValueError("Different exogenous rollout context")
        if data[ident]["client"]!=client or data[ident]["order"]!=step+3 or len(a["responses"])!=4 or len(b["responses"])!=4:
            raise ValueError("Fixed training set differs")
        match=sum((l["tokens"],l["finish"])==(r["tokens"],r["finish"]) for l,r in zip(a["responses"],b["responses"]))
        reward_eq=sum(l["reward"]==r["reward"] for l,r in zip(a["responses"],b["responses"]))
        by_wave[step].update({"answers":4,"same_token_and_finish":match,"same_reward":reward_eq})
        changes.append({"id":ident,"wave":step,"client":client,"n_same_token_and_finish":match,"n_same_reward":reward_eq})
    if summary["branches"]["early"]["cloud_payload_logical_bytes"]!=summary["branches"]["late"]["cloud_payload_logical_bytes"]:
        raise ValueError("Unequal nominal communication budget")
    return {"inputs_sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/"rollouts.jsonl",root/"summary.json",train)},
            "context":"Pair uses the same rank-4 sampled batch seed; no claim of independent trajectory seeds within the same generator call or repeatability between backends.",
            "groups":changes,"wave_counts":by_wave}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("runs","train","out"):p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    with args.out.open("x") as f:
        json.dump(run(args.runs,args.train),f,indent=2)
        f.write("\n")
