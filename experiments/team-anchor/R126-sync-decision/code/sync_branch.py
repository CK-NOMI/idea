"""R126: two interleaved executable HFL action orders on one GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from math_data import GROUP
from train_pilot import WEIGHT, clock, dump, file_hash, mean, record, run_group

CAP = 256
SEED = 926301
BRANCHES = ("early", "late")


def plan(wave, client):
    return BRANCHES if (wave+client)%2==0 else BRANCHES[::-1]


def quotient(torch, reference, candidate):
    result = candidate.float()-reference.float()
    return {"changed_coordinates":int(torch.count_nonzero(result)),
            "l2":float(result.norm()), "max_abs":float(result.abs().max())}


def get_data(path):
    rows=[json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows)!=8 or any(d["split"]!="r126_train" or d["region"]!=d["client"]//2 for d in rows):
        raise ValueError("Expected fixed new dataset")
    by_key={(d["order"]-3,d["client"]):d for d in rows}
    if set(by_key)!={(wave,c) for wave in range(2) for c in range(4)} or len({r["id"] for r in rows})!=8:
        raise ValueError("Invalid prompt identity")
    return by_key


def run(a, docs):
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one BF16-capable CUDA GPU")
    start=time.perf_counter()
    archive=torch.load(a.archive,weights_only=True,map_location="cpu")
    if archive["weight_name"]!=WEIGHT:
        raise ValueError("Wrong base checkpoint")
    a.out.mkdir(exist_ok=False,parents=True)
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(a.model,dtype=torch.bfloat16,
        local_files_only=True,attn_implementation="eager").cuda().eval().requires_grad_(False)
    norm=model.get_parameter(WEIGHT)
    base=archive["weights"]["base"]
    initial=[archive["weights"][f"round0_edge{e}"] for e in range(2)]
    if not torch.equal(norm.detach().cpu(),base) or torch.equal(*initial):
        raise ValueError("Source checkpoint mismatch or null regional intervention")
    norm.requires_grad_(True)
    startup=clock()-start
    rows=[]
    out_weights={"base":base,"initial_edge0":initial[0],"initial_edge1":initial[1]}
    sync=[]
    regional_agg=[]
    def cloud(states, name):
        t=clock()
        active=mean(states)
        sync.append({"action":name,"reduction_seconds":clock()-t,"logical_model_payload_bytes":4*active.numel()*active.element_size()})
        out_weights[name]=active
        return [active,active]
    with (a.out/"rollouts.jsonl").open("x") as rollouts, (a.out/"groups.jsonl").open("x") as groups:
        # Keep compilation/cache warmup out of both branches. This one prompt is already in archived training.
        warm=json.loads(a.warmup.read_text().splitlines()[0])
        if warm["split"]!="train":
            raise ValueError("Archived training warmup required")
        with (a.out/"warmup.jsonl").open("x") as f:
            run_group(model,tokenizer,norm,warm,SEED-1,"cuda",24,GROUP,f,-1,"base")
        states={"early":cloud(initial,"early_first_cloud"),"late":initial}
        for wave in range(2):
            locals_by_branch={branch:[None]*4 for branch in BRANCHES}
            for client in range(4):
                for branch in plan(wave,client):
                    doc=docs[wave,client]
                    name=f"{branch}_pre_wave{wave}_region{doc['region']}"
                    weight=states[branch][doc["region"]]
                    out_weights[name]=weight
                    t=clock()
                    with torch.no_grad(): norm.copy_(weight)
                    installed_s=clock()-t
                    ret=run_group(model,tokenizer,norm,doc,SEED+4*wave+client,"cuda",CAP,GROUP,rollouts,wave,name)
                    locals_by_branch[branch][client]=norm.detach().cpu().clone()
                    row={**ret,"branch":branch,"install_s":installed_s,"branch_group_elapsed_s":clock()-t,
                         "starting_weight_sha256":hashlib.sha256(weight.view(torch.uint8).numpy().tobytes()).hexdigest()}
                    rows.append(row)
                    record(groups,row)
                    print(json.dumps(row),flush=True)
            for b in BRANCHES:
                t=clock()
                states[b]=[mean(locals_by_branch[b][:2]),mean(locals_by_branch[b][2:])]
                regional_agg.append({"branch":b,"wave":wave,"reduction_seconds":clock()-t})
                for e,v in enumerate(states[b]): out_weights[f"{b}_post_wave{wave}_region{e}"]=v
            if wave==0:
                states["late"]=cloud(states["late"],"late_first_cloud")
        for b in BRANCHES: cloud(states[b],b)
    snapshots=a.out/"snapshots.pt"
    torch.save({"weight_name":WEIGHT,"weights":out_weights,"model_hashes":archive["model_hashes"]},snapshots)
    paired=[]
    for wave,client in sorted(docs):
        x,y=[next(r for r in rows if (r["branch"],r["step"],r["client"])==(b,wave,client)) for b in BRANCHES]
        w0,w1=[out_weights[r["version"]] for r in (x,y)]
        paired.append({"wave":wave,"client":client,"id":x["id"],"early_minus_late_group_s":x["branch_group_elapsed_s"]-y["branch_group_elapsed_s"],
                       "early_minus_late_correct":sum(x["rewards"])-sum(y["rewards"]),
                       "starting_weight_difference":quotient(torch,w0,w1)})
    branches={}
    for b in BRANCHES:
        groups=[x for x in rows if x["branch"]==b]
        branches[b]={k:sum(row[k] for row in groups) for k in (
            "generation_seconds","branch_group_elapsed_s","reward_seconds","forward_replay_seconds","backward_seconds",
            "optimizer_seconds","nonzero_group","eos_count","new_token_count")}
        branches[b]["correct"]=sum(sum(row["rewards"]) for row in groups)
        branches[b]["answers"]=sum(row["sample_count"] for row in groups)
        branches[b]["cloud_reduction_seconds"]=sum(x["reduction_seconds"] for x in sync if x["action"].startswith(b))
        branches[b]["cloud_payload_logical_bytes"]=sum(x["logical_model_payload_bytes"] for x in sync if x["action"].startswith(b))
    dump(a.out/"summary.json",{"scope":"Paired schedule intervention from one observed archived regional state. One serial GPU; no real WAN, no time-to-quality claim.",
        "provenance":{"archive_sha256":file_hash(a.archive),"data_sha256":file_hash(a.data),"snapshot_sha256":file_hash(snapshots),
                      "script_sha256":file_hash(Path(__file__)),"vocabulary_config_sha256":file_hash(a.model/"config.json")},
        "environment":{"torch":torch.__version__,"transformers":transformers.__version__,"gpu":torch.cuda.get_device_name()},
        "max_completion_tokens":CAP,"fixed_four_answers":GROUP,"startup_seconds":startup,
        "branches":branches,"cloud_events":sync,"region_aggregation":regional_agg,"paired_groups":paired,
        "initial_region_difference":quotient(torch,*initial),
        "final_early_vs_late":quotient(torch,out_weights["early"],out_weights["late"])})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","warmup","archive","model","out"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        import torch
        assert all(sum(plan(w,c)[0]=="early" for c in range(4))==2 for w in range(2))
        assert all(plan(0,c)==plan(1,c)[::-1] for c in range(4))
        assert quotient(torch,torch.tensor([1.,2.]),torch.tensor([2.,2.]))=={"changed_coordinates":1,"l2":1.,"max_abs":1.}
        if a.data: assert len(get_data(a.data))==8
        print("PASS paired schedule, disjoint counterbalanced order, weight comparison and data schema")
        return
    if not all((a.data,a.warmup,a.archive,a.model,a.out)): p.error("data, warmup, archive, model, out required")
    run(a,get_data(a.data))


if __name__=="__main__":
    main()
