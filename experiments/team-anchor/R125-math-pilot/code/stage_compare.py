"""Paired generation-window contrasts for separately recorded matched stage controls."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

from bench import matched_prompt
from math_data import grade
from score_pilot import lines, require


METRICS = ("group_s", "pass_at_1", "tokens_per_group", "longest_answer_tokens",
           "length_cap_fraction", "draft_tokens_per_group", "accepted_draft_tokens_per_group")
PAIRS = (("round0_client", "round0_edge"), ("client", "edge"), ("edge", "cloud"),
         ("client", "cloud"), ("base", "cloud"), ("ordinary_flat", "cloud"), ("flat", "cloud"))


def version_for(stage, doc):
    if stage.endswith("client"):
        return stage + str(doc["client"])
    if stage.endswith("edge"):
        return stage + str(doc["region"])
    return stage


def q(values, probability):
    x = sorted(values)
    rank = (len(x)-1)*probability
    lo, hi = math.floor(rank), math.ceil(rank)
    return x[lo] + (rank-lo)*(x[hi]-x[lo])


def read(roots, docs, data_sha, split, arms, stages, reps):
    versions = {version_for(stage, doc) for stage in stages for doc in docs.values()}
    rows, greedy, seeds, prompts = {}, {}, {}, {}
    evidence, profiles = [], set()
    files = {p.resolve() for root in roots for p in root.rglob("bench_runs.jsonl")}
    for path in sorted(files):
        manifest = json.loads(path.with_name("manifest.json").read_text())
        args, arm = manifest["args"], manifest["arm"]
        if args["split"] != split or arm not in arms or versions.isdisjoint(manifest["versions"]):
            continue
        if str(args.get("greedy_trace",False)).lower()=="true":
            continue
        require(manifest["input_sha256"]==data_sha and json.loads(path.with_name("run_summary.json").read_text())["arm_activity_pass"],
                f"Wrong data or inactive/unsuccessful arm: {path}")
        config = {k:manifest["config"].get(k) for k in ("max_model_len","max_num_seqs","enable_prefix_caching","enforce_eager","dtype","gpu_memory_utilization","seed")}
        config.update({k:manifest["environment"][k] for k in ("gpu","cuda","torch","vllm","transformers")})
        config.update({k:manifest[k] for k in ("base_weight_sha256","snapshot_file_sha256")})
        config.update({k:args[k] for k in ("group_size","max_new")})
        profiles.add(json.dumps(config,sort_keys=True))
        evidence.append({"run":path.parent.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
        for row in lines(path):
            v, doc_id, rep = row["version"], row["id"], row["repeat"]
            if not row.get("timing_eligible",True) or v not in versions:
                continue
            require(doc_id in docs and row["split"]==split and row["arm"]==arm, "Wrong split or arm on row")
            doc = docs[doc_id]
            require((doc["client"],doc["region"]) == (row["client"],row["region"]),"Wrong placement")
            if not matched_prompt(v,doc):
                continue
            key = (v,arm,doc_id,rep)
            ids = tuple(row["prompt_ids"])
            require(ids and prompts.setdefault(doc_id,ids)==ids,"Mismatched tokenized prompt")
            ans = row["answers"]
            require(all(a["correct"]==grade(a["text"],doc["answer"]) and a["token_ids"] and a["finish_reason"] in ("stop","length") for a in ans), "Invalid answer")
            if row["mode"]=="greedy":
                require(key not in greedy and rep==0 and len(ans)==row["group_size"]==1, f"Invalid or duplicate greedy row: {key}")
                greedy[key] = (tuple(ans[0]["token_ids"]),ans[0]["finish_reason"],ans[0]["stop_reason"])
                continue
            require(row["mode"]=="sample" and 0<=rep<reps and key not in rows, f"Invalid or duplicate sample row: {key}")
            seed = tuple(a["seed"] for a in ans)
            require(row["group_size"]==len(set(seed))==len(ans)==4 and seeds.setdefault((doc_id,rep),seed)==seed,
                    "Mismatched paired group size or RNG inputs")
            counts = row["spec_counters"] or {}
            if arm!="ar":
                require("num_draft_tokens" in counts and "num_accepted_tokens" in counts,"Missing SD counters")
            wall = row["seconds"]
            require(math.isfinite(wall) and wall>0,"Invalid group wall clock")
            sizes = [len(a["token_ids"]) for a in ans]
            rows[key] = (wall,mean(a["correct"] for a in ans),sum(sizes),max(sizes),
                         mean(a["finish_reason"]=="length" for a in ans),
                         counts.get("num_draft_tokens",0),counts.get("num_accepted_tokens",0))
    require(len(profiles)==1, "Absent runs or incompatible engine/model/hardware/budget profiles")
    table, qa, tails = {}, {}, {}
    for stage in stages:
        for arm in arms:
            values = {}
            pairs = dict(missing=0, mismatched=0, matched=0)
            for ident, doc in docs.items():
                v = version_for(stage,doc)
                keys = [(v,arm,ident,r) for r in range(reps)]
                require(all(k in rows for k in keys), f"Incomplete declared stage control block: {v}/{arm}/{ident}")
                values[ident] = tuple(mean(t) for t in zip(*(rows[k] for k in keys)))
                ref, own = (v,"ar",ident,0),(v,arm,ident,0)
                label = "missing" if ref not in greedy or own not in greedy else ("matched" if greedy[ref]==greedy[own] else "mismatched")
                pairs[label] += 1
            tag = stage+"/"+arm
            table[tag] = values
            qa[tag] = pairs
            per_client = {str(c):sum(x[0] for i,x in values.items() if docs[i]["client"]==c) for c in sorted({d["client"] for d in docs.values()})}
            group_s = [rows[version_for(stage,d),arm,i,r][0] for i,d in docs.items() for r in range(reps)]
            totals = [sum(x[j] for x in values.values()) for j in range(len(METRICS))]
            tails[tag] = {"client_total_s_per_serial_repeat":per_client,
                          "slowest_client":max(per_client,key=per_client.get),"max_client_total_s":max(per_client.values()),
                          "group_p50_s":q(group_s,.5),"group_p95_s":q(group_s,.95),"group_max_s":max(group_s),
                          "group_mean":dict(zip(METRICS,(x/len(docs) for x in totals))),
                          "serial_seconds_per_generated_token":totals[0]/totals[2]}
    return table,qa,tails,evidence,json.loads(profiles.pop())


def summarize_diff(left,right,draws):
    ids = list(left)
    require(left.keys()==right.keys(),"Unpaired documents")
    delta = {i:tuple(y-x for x,y in zip(left[i],right[i])) for i in ids}
    def stats(sample):
        sums = [sum(delta[i][j] for i in sample) for j in range(len(METRICS))]
        return [s/len(sample) for s in sums]+[sums[0]/sum(left[i][0] for i in sample)]
    estimates = stats(ids)
    samples = list(zip(*(stats(sample) for sample in draws)))
    return {k:{"difference":v,"paired_question_ci95":[q(bs,.025),q(bs,.975)]}
            for k,v,bs in zip((*METRICS,"relative_group_wall_change"),estimates,samples)}


def analyse(docs,table,stages,arms,draw_count):
    strata = defaultdict(list)
    for ident,d in docs.items():
        strata[d["client"]].append(ident)
    rng = random.Random(85991)
    draws = [[rng.choice(group) for group in strata.values() for _ in group] for _ in range(draw_count)]
    deltas, interactions = {}, {}
    for old,new in PAIRS:
        if old not in stages or new not in stages:
            continue
        for arm in arms:
            tag = f"{old}->{new}/{arm}"
            a,b = table[f"{old}/{arm}"],table[f"{new}/{arm}"]
            deltas[tag] = summarize_diff(a,b,draws)
            if arm=="ar":
                continue
            # (SD_new-AR_new)-(SD_old-AR_old). Positive = additional SD time penalty.
            old_ar,new_ar = table[old+"/ar"],table[new+"/ar"]
            per_doc = {i:b[i][0]-a[i][0]-new_ar[i][0]+old_ar[i][0] for i in docs}
            sample_means = [sum(per_doc[i] for i in draw)/len(draw) for draw in draws]
            interactions[tag] = {"mean_difference_in_differences_s":mean(per_doc.values()),
                                 "paired_question_ci95":[q(sample_means,.025),q(sample_means,.975)]}
    engines = {}
    for stage in stages:
        for arm in arms:
            if arm!="ar":
                engines[f"{stage}/ar->{arm}"] = summarize_diff(table[stage+"/ar"],table[f"{stage}/{arm}"],draws)
    return deltas, interactions, engines


def self_test():
    docs = {"a":{"client":0,"region":0},"b":{"client":1,"region":0}}
    row = lambda t: (t,.5,20,6,.0,0,0)
    tbl = {s+"/"+a: {i:row(t) for i in docs} for s,a,t in [
        ("client","ar",3),("edge","ar",4),("client","mtp1",2),("edge","mtp1",5)]}
    d,h,e = analyse(docs,tbl,["client","edge"],["ar","mtp1"],20)
    assert version_for("round0_client",docs["b"])=="round0_client1"
    assert h["client->edge/mtp1"]["paired_question_ci95"]==[2,2]
    assert d["client->edge/ar"]["relative_group_wall_change"]["difference"]==1/3
    assert e["client/ar->mtp1"]["group_s"]["difference"]==-1
    print("PASS prompt scope, paired stage shifts, AR control, interaction and stratified intervals.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--roots",nargs="+",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--split",choices=["cal","test"],default="test")
    p.add_argument("--stages",default="client,edge,cloud,ordinary_flat")
    p.add_argument("--arms",help="Comma-separated arms, including ar and the locked SD/strong baseline")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.self_test:
        return self_test()
    if not all((args.roots,args.data,args.arms,args.out)) or min(args.repeats,args.bootstrap)<1:
        p.error("Supply --roots, --data, --arms, --out and positive counts")
    stages,arms = args.stages.split(","),args.arms.split(",")
    require("ar" in arms and len(set(arms))==len(arms) and len(set(stages))==len(stages),"AR and distinct names required")
    docs = {row["id"]:row for row in lines(args.data) if row["split"]==args.split}
    require(docs and not args.out.exists(),"Empty split or output already exists")
    table,qa,tails,evidence,profile = read(args.roots,docs,hashlib.sha256(args.data.read_bytes()).hexdigest(),args.split,arms,stages,args.repeats)
    deltas,h,engines = analyse(docs,table,stages,arms,args.bootstrap)
    result = {"split":args.split,"questions":len(docs),"repeats":args.repeats,"profile":profile,"runs":evidence,
              "uncertainty":"Within-client paired question bootstrap after averaging repeats. Conditional on these clients, checkpoints and training seed. Wall deltas positive = slower.",
              "scope":"A fixed set of question groups on one GPU, retaining naturally varying EOS lengths. Serial per-client totals and group tails are measurements, not multi-node barrier waits. Stages are counterfactual rollout workloads, not complete training cycles.",
              "quality_gate":"Greedy check counts recorded for each checkpoint/arm. Nonmatching or missing arms remain diagnostics; these tables confer no admission for a quality or economic claim.",
              "greedy_vs_ar":qa,"stage_statistics":tails,"stage_shifts":deltas,"sd_specific_stage_interaction":h,"within_stage_engine_shifts":engines}
    with args.out.open("x") as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    main()
