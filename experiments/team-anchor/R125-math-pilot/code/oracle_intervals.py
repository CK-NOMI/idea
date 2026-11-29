"""Question-cluster uncertainty for the action menu, including numerically inadmissible paths."""
import argparse
import itertools
import json
import random
from pathlib import Path
from statistics import mean
from optimistic_oracle import ingest
from score_pilot import DEFAULT_ARMS,DEFAULT_VERSIONS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","data","lock","ledger","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--draws",type=int,default=3000)
    args=p.parse_args()
    sources=json.loads((args.runs/"sources.json").read_text())
    hashes={x["instrument_sha256"] for x in sources.values()}
    checkpoint=json.loads(args.lock.read_text())
    ref=tuple(checkpoint["selection"]["reference"])
    docs,t,meta=ingest([args.runs],args.data,"test",DEFAULT_VERSIONS,DEFAULT_ARMS,3,sorted(hashes))
    actions=list(itertools.product(DEFAULT_VERSIONS,DEFAULT_ARMS))
    ledger=json.loads(args.ledger.read_text())
    c,b=ledger["common_critical_elapsed_s"],ledger["baseline_other_s"]
    repeats=range(3)
    if not all(ref+(d,r) in t for d in docs for r in repeats):
        raise ValueError("Chosen reference unmeasured")
    # Missing cells can never be assigned a positive lower bound from these data.
    raw={a:{d:[t.get(a+(d,r),0.) for r in repeats] for d in docs} for a in actions}
    costs={a:{d:mean(raw[a][d]) for d in docs} for a in actions}
    per_q={d:min(costs[a][d] for a in actions) for d in docs}
    per_r={d:mean(min(raw[a][d][r] for a in actions) for r in repeats) for d in docs}
    def evaluate(ids):
        base=sum(costs[ref][d] for d in ids)
        fixed=min(sum(costs[a][d] for d in ids) for a in actions)
        per_question=sum(per_q[d] for d in ids)
        per_repeat=sum(per_r[d] for d in ids)
        out={}
        for label,x in (("one_update_and_engine",fixed),("per_question",per_question),("per_question_repeat",per_repeat)):
            out[label+"_generation"]=1-x/base
            out[label+"_conditional_cycle"]=1-(c+x)/(c+b+base)
        return out
    groups=[[k for k,v in docs.items() if v["client"]==i] for i in sorted({v["client"] for v in docs.values()})]
    rng=random.Random(928105)
    observed=evaluate(list(docs))
    draws=[evaluate([rng.choice(g) for g in groups for _ in g]) for _ in range(args.draws)]
    out={"reference":ref,"question_count":len(docs),"complete_timed_cells":len(t),"total_expected":len(docs)*3*len(actions),
         "q_cluster_draws":args.draws,"reference_common_s":c,"intervals":{},
         "scope":"Descriptive 95% stratified question bootstrap at one training seed/clock trace. Each draw repeats the hindsight optimizations. No certification for new training trajectories. Any absent eligible timing cells are set to zero in favor of the oracle. These are not simultaneous confidence bands."}
    for key,value in observed.items():
        xs=sorted(v[key] for v in draws)
        out["intervals"][key]={"observed":value,"percentile95":[xs[int(.025*len(xs))],xs[int(.975*len(xs))-1]]}
    with args.out.open("x") as f:
        json.dump(out,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
