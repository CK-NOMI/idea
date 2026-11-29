"""Prespecified local AR/MTP arithmetic action screen and finite quality-filtered headroom."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import mean,median


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def cost(row):return row["duration_s"]+row["score_s"]


def accuracy(row):return sum(x["score"] for x in row["answers"])/4


def summarize(rows):
    by_client={}
    for client in range(4):
        clients=[r for r in rows if r["client"]==client]
        by_client[str(client)]={"accuracy":mean(map(accuracy,clients)),
                                "seconds":sum(map(cost,clients))}
    answers=[answer for row in rows for answer in row["answers"]]
    counts=[sum(row["spec"][i] for row in rows) for i in range(3)]
    dur=sorted(cost(x) for x in rows)
    groups=sum(len({a["score"] for a in row["answers"]})>1 for row in rows)
    return {"wall_s":sum(dur),"generate_s":sum(r["duration_s"] for r in rows),"cpu_score_s":sum(r["score_s"] for r in rows),
            "group_median_s":median(dur),"group_p95_s":dur[int(.95*len(dur))],
            "tokens":sum(len(a["token_ids"]) for a in answers),"accuracy":mean(a["score"] for a in answers),
            "correct":sum(a["score"] for a in answers),"answers":len(answers),
            "mixed_reward_groups":groups,"parseable":sum(a["parseable"] for a in answers),
            "actual_operator_expressions":sum(a["arithmetic_executed"] for a in answers),
            "correct_actual_operator_expressions":sum(a["arithmetic_executed"] and a["score"] for a in answers),
            "cap":sum(a["finish"]=="length" for a in answers),"per_client":by_client,
            "worst_client_accuracy":min(v["accuracy"] for v in by_client.values()),
            "native_spec_counts":counts}


def analysis(data,root):
    docs={d["id"]:d for d in map(json.loads,data.read_text().splitlines())}
    grid=defaultdict(dict)
    sha={"cohort":digest(data)}
    sources=[]
    for engine in ("ar","mtp1"):
        folder=root/("short-"+engine)
        m=json.loads((folder/"manifest.json").read_text())
        raw=folder/"controls.jsonl"
        assert m["engine"]==engine and m["data_sha256"]==sha["cohort"]
        sha[engine]=digest(raw)
        sources.append(m)
        for line in raw.read_text().splitlines():
            row=json.loads(line)
            ident=row["id"]
            assert ident in docs and row["engine"]==engine and len(row["answers"])==4
            assert row["client"]==docs[ident]["client"] and row["duration_s"]>0
            k=engine+"/"+row["contract"]
            if ident in grid[k]: raise ValueError("Duplicate group")
            grid[k][ident]=row
    assert sources[0]["archive_sha256"]==sources[1]["archive_sha256"] and sources[0]["installed"]==sources[1]["installed"]
    names=["ar/brief","ar/number","ar/expression","mtp1/brief","mtp1/number","mtp1/expression"]
    assert set(grid)==set(names) and all(rows.keys()==docs.keys() for rows in grid.values())
    for doc in docs:
        assert len({tuple(grid[name][doc]["seeds"]) for name in names})==1
    summary={name:summarize(grid[name].values()) for name in names}
    oracle={}
    for name in names:
        match=[min((grid[n][doc] for n in names if accuracy(grid[n][doc])>=accuracy(grid[name][doc])),key=cost)
               for doc in docs]
        baseline=summary[name]
        tot=sum(map(cost,match))
        oracle[name]={"cost_s":tot,"ratio":baseline["wall_s"]/tot,"choice_counts":{},
                      "observed_quality":mean(map(accuracy,match))}
        for r in match:
            a=r["engine"]+"/"+r["contract"]
            oracle[name]["choice_counts"][a]=oracle[name]["choice_counts"].get(a,0)+1
    def contrasts(candidate,ref):
        a,b=grid[candidate],grid[ref]
        strata=[[d for d,v in docs.items() if v["client"]==i] for i in range(4)]
        rng=random.Random(411728)
        def stats(ids):
            return sum(cost(b[d]) for d in ids)/sum(cost(a[d]) for d in ids),mean(accuracy(a[d])-accuracy(b[d]) for d in ids)
        point=stats(list(docs))
        draws=list(zip(*(stats([rng.choice(g) for g in strata for _ in g]) for _ in range(2000))))
        return {"speedup":point[0],"quality_delta":point[1],
                "percentile95":[[sorted(x)[49],sorted(x)[1949]] for x in draws],
                "scope":"Within-client question bootstrap, same snapshots and one repeat. Does not establish equal-quality training."}
    checks={}
    for n in ("ar/expression","mtp1/expression"):
        for reference in ("ar/brief","mtp1/brief","ar/number","mtp1/number"):
            checks[n+"_vs_"+reference]=contrasts(n,reference)
    return {"scope":"Frozen model local serial generation plus actual scorer. No new optimization/training, WAN, or same-target production sampling claim.",
            "input_sha256":sha,"summary":summary,"contrast":checks,
            "free_hindsight_by_question_at_least_same_number_of_correct_members":oracle,
            "hindsight_scope":"Oracle after observing gold scores can change task format and engine per question at no cost. Not an online controller or an end-to-end ceiling across architectures."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","runs","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    out=analysis(a.data,a.runs)
    with a.out.open("x") as f:json.dump(out,f,indent=2);f.write("\n")
