"""Two regional on-policy updates and one cloud sync on a single physical accelerator."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import time
import torch
from math_data import GROUP, MAX_NEW, format_prompt, grade, parse_answer

WEIGHT = "model.language_model.norm.weight"
SEED = 61903
LR = 0.003
CANDIDATES = {"minus": 0.4, "cloud": 0.5, "plus": 0.6}


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def record(file, entry):
    file.write(json.dumps(entry,ensure_ascii=False) + "\n")
    file.flush()


def file_hash(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda:f.read(1024*1024), b""):
            hasher.update(piece)
    return hasher.hexdigest()


def mean(weights):
    return torch.stack([w.float() for w in weights]).mean(0).to(weights[0].dtype)


def combine(edge0,edge1,share):
    return (share*edge0.float() + (1-share)*edge1.float()).to(edge0.dtype)


def advantages(rewards):
    x = torch.as_tensor(rewards, dtype=torch.float32)
    return (x-x.mean())/(x.std(unbiased=False)+1e-8)


def trim_eos(tokens, eos):
    for j,t in enumerate(tokens):
        if t in eos:
            return tokens[:j+1], "eos"
    return tokens, "length"


def sequence_loss(logits,ids,prompt_length,adv,group_size):
    # Every continuation action (including EOS) receives the same group-relative reward.
    logits = logits[0,prompt_length-1:-1].float()
    targets = ids[0,prompt_length:]
    if len(logits) != len(targets) or len(targets)==0:
        raise ValueError("Invalid action/label alignment")
    nll = torch.nn.functional.cross_entropy(logits,targets,reduction="sum")
    return (adv/group_size)*nll


def run_group(model,tok,norm,doc,seed,device,max_new,group,rollout_log,step,loaded_state):
    from transformers import GenerationConfig
    torch.manual_seed(seed)
    if device=="cuda":
        torch.cuda.manual_seed_all(seed)
    prompt = format_prompt(tok,doc["question"])
    ids = tok(prompt,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
    eos = model.generation_config.eos_token_id or tok.eos_token_id
    eos = [eos] if isinstance(eos,int) else list(eos)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    config = GenerationConfig(do_sample=True,temperature=1,top_p=1,top_k=0,
            eos_token_id=eos,pad_token_id=pad,bos_token_id=tok.bos_token_id,
            max_new_tokens=max_new,num_return_sequences=group,use_cache=True)
    start = clock()
    with torch.no_grad():
        generated = model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                                   generation_config=config)
    generation = clock()-start
    texts, reward_list, tokens_all, reasons = [],[],[],[]
    grade_start = time.perf_counter()
    for series in generated[:,ids.shape[1]:].cpu().tolist():
        tokens,reason = trim_eos(series,set(eos))
        answer = tok.decode(tokens,skip_special_tokens=True)
        texts.append(answer); reward_list.append(grade(answer,doc["answer"]))
        tokens_all.append(tokens); reasons.append(reason)
    grading = time.perf_counter()-grade_start
    adv = advantages(reward_list).tolist()
    record(rollout_log, {"step":step,"client":doc["client"],"region":doc["region"],"id":doc["id"],
           "seed":seed,"version":loaded_state,"group_size":group,"temperature":1,"top_p":1,"top_k":0,
           "completion_limit":max_new,"prompt_ids":ids[0].cpu().tolist(),"gold":doc["answer"],
           "responses":[{"tokens":t,"text":x,"parsed":parse_answer(x),"reward":r,"advantage":a,"finish":f}
              for t,x,r,a,f in zip(tokens_all,texts,reward_list,adv,reasons)],
           "generation_seconds":generation,"reward_seconds":grading})
    norm.grad = None
    forward_seconds = backward_seconds = optimizer_seconds = 0.
    update_norm = gradient_norm = 0.
    before = norm.detach().float().clone()
    for answer,a in zip(tokens_all,adv):
        if not a:
            continue
        full = torch.cat([ids,torch.tensor(answer,device=device,dtype=torch.long)[None]],dim=1)
        t = clock()
        out = model(input_ids=full,use_cache=False)
        loss = sequence_loss(out.logits,full,ids.shape[1],a,group)
        forward_seconds += clock()-t
        t = clock(); loss.backward()
        backward_seconds += clock()-t
        del out, loss
    if norm.grad is not None:
        t = clock()
        master = torch.nn.Parameter(before.clone())
        optimizer = torch.optim.Adam([master],lr=LR)
        master.grad = norm.grad.detach().float()
        if not torch.isfinite(master.grad).all():
            raise ValueError("Non-finite update")
        gradient_norm = float(master.grad.norm().item())
        optimizer.step()
        with torch.no_grad():
            norm.copy_(master.to(norm.dtype))
        optimizer_seconds = clock()-t
        update_norm = float((norm.detach().float()-before).norm().item())
    return {"step":step,"client":doc["client"],"region":doc["region"],"id":doc["id"],
            "version":loaded_state,"generation_seconds":generation,"reward_seconds":grading,
            "forward_replay_seconds":forward_seconds,"backward_seconds":backward_seconds,
            "optimizer_seconds":optimizer_seconds,"sample_count":group,"rewards":reward_list,
            "nonzero_group":max(reward_list)!=min(reward_list),"eos_count":reasons.count("eos"),
            "new_token_count":sum(map(len,tokens_all)),"gradient_l2":gradient_norm,
            "realized_bf16_change_l2":update_norm}


def run(args):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    import transformers
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested CUDA training without CUDA")
    args.out.mkdir(parents=True,exist_ok=False)
    timer = time.perf_counter()
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(args.model),local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model),dtype=dtype,local_files_only=True,attn_implementation="eager").to(args.device)
    model.eval().requires_grad_(False)
    norm = model.get_parameter(WEIGHT)
    assert norm.ndim==1 and norm.numel()==model.config.text_config.hidden_size
    norm.requires_grad_(True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==norm.numel()
    docs = [json.loads(s) for s in args.data.read_text().splitlines() if s]
    by_client = {c:sorted([d for d in docs if d["split"]=="train" and d["client"]==c],key=lambda d:d["order"])
                 for c in range(4)}
    if any(len(items)!=2 for items in by_client.values()):
        raise ValueError("Expected exactly two distinct training prompts per client")
    weights = {"base":norm.detach().to("cpu").clone()}
    startup = clock()-timer
    frozen = {"model_config":file_hash(args.model/"config.json"),"data":file_hash(args.data),
              "train_script":file_hash(Path(__file__)),"math_data":file_hash(Path(__file__).with_name("math_data.py"))}
    intervals = []
    transfers = []
    aggregations = []
    unit_bytes=norm.numel()*norm.element_size()
    start_time = clock()
    with (args.out/"train_rollouts.jsonl").open("x") as rollouts, (args.out/"client_updates.jsonl").open("x") as updates:
        for step in range(2):
            clients = []
            for c in range(4):
                event_start = clock()
                origin = "base" if step==0 else "round0_edge"+str(c//2)
                t = clock()
                with torch.no_grad():
                    norm.copy_(weights[origin])
                copy_down=clock()-t
                row = run_group(model,tok,norm,by_client[c][step],SEED+4*step+c,
                                 args.device,args.max_new_tokens,args.group_size,rollouts,step,origin)
                t=clock(); value=norm.detach().cpu().clone(); copy_up=clock()-t
                clients.append(value)
                transfers.append({"step":step,"client":c,"logical_parameter_bytes_each_way":unit_bytes,
                                  "host_device_down_seconds":copy_down,"device_host_up_seconds":copy_up})
                weights[f"round{step}_client{c}"]=value
                intervals.append(dict(row,start_offset=event_start-start_time,finish_offset=clock()-start_time))
                record(updates,intervals[-1]); print(json.dumps(intervals[-1]), flush=True)
            for e in range(2):
                t=clock(); weights[f"round{step}_edge{e}"]=mean(clients[2*e:2*e+2])
                aggregations.append({"stage":"edge","step":step,"region":e,"seconds":clock()-t})
    for c in range(4): weights[f"client{c}"]=weights[f"round1_client{c}"]
    for e in range(2): weights[f"edge{e}"]=weights[f"round1_edge{e}"]
    for name,share in CANDIDATES.items():
        t=clock(); weights[name]=combine(weights["edge0"],weights["edge1"],share)
        aggregations.append({"stage":name,"region0_weight":share,"seconds":clock()-t})
    # Delegated flat can run identical edge operations, with identical rounding and state.
    t=clock()
    forwarded_edges=[mean([weights["client"+str(2*e)],weights["client"+str(2*e+1)]]) for e in range(2)]
    weights["flat"]=combine(*forwarded_edges,0.5)
    aggregations.append({"stage":"flat_same_delegation","seconds":clock()-t})
    direct=mean([weights["client"+str(c)] for c in range(4)])
    diff=(weights["flat"].float()-weights["cloud"].float()).abs().max().item()
    assert diff==0.
    elapsed=clock()-start_time
    # An ordinary FedAvg(K=2) client starts step 2 at its private first update.
    # The first on-policy draw and local updates are identical for both systems.
    ordinary_rows=[]
    ordinary_states=[]
    flat_start=clock()
    with (args.out/"ordinary_flat_rollouts.jsonl").open("x") as rollouts, (args.out/"ordinary_flat_updates.jsonl").open("x") as updates:
        for c in range(4):
            start=clock()
            origin=f"round0_client{c}"
            with torch.no_grad():
                norm.copy_(weights[origin])
            row=run_group(model,tok,norm,by_client[c][1],SEED+4+c,args.device,
                          args.max_new_tokens,args.group_size,rollouts,1,origin)
            ordinary_states.append(norm.detach().cpu().clone())
            row["implementation"]="ordinary_flat"
            row["finish_offset"]=clock()-flat_start
            row["duration_with_copies"]=clock()-start
            ordinary_rows.append(row)
            record(updates,row)
            print(json.dumps(row),flush=True)
    flat_reduce=clock()
    weights["ordinary_flat"]=mean(ordinary_states)
    ordinary_reduce_seconds=clock()-flat_reduce
    ordinary_total=sum(row["finish_offset"]-row["start_offset"] for row in intervals if row["step"]==0)+(clock()-flat_start)
    torch.save({"weight_name":WEIGHT,"weights":weights,"model_hashes":frozen}, args.out/"snapshots.pt")
    info={"runtime":{"torch":torch.__version__,"transformers":transformers.__version__,"device":args.device,
                     "gpu":torch.cuda.get_device_name() if args.device=="cuda" else None,
                     "peak_allocated_bytes":torch.cuda.max_memory_allocated() if args.device=="cuda" else None},
          "configuration":{"base":str(args.model),"hashes":frozen,"group_size":args.group_size,
                           "max_new_tokens":args.max_new_tokens,"seed":SEED,"lr":LR,
                           "optimizer":"per local one-step Adam FP32 master, actual checkpoint rounded to model dtype",
                           "algorithm":"one on-policy group-relative score-function step per prompt, no clipping/KL, token sums including EOS, zero-variance groups contribute zero",
                           "snapshot_dtype":str(norm.dtype),"parameter_name":WEIGHT,"trainable_parameters":norm.numel()},
          "startup_seconds":startup,"stage_seconds":elapsed,"clients":intervals,"aggregations":aggregations,
          "ordinary_flat":{"first_wave":"shared exactly with region-enabled branch",
                           "second_wave":ordinary_rows,"cloud_reduce_seconds":ordinary_reduce_seconds,
                           "stage_seconds_reusing_identical_first_wave":ordinary_total,
                           "parameter_l2_from_hfl_cloud":float((weights["ordinary_flat"].float()-weights["cloud"].float()).norm()),
                           "logical_messages":"one down/up per client for one cloud period; no intermediate regional exchange",
                           "snapshot":"ordinary_flat"},
          "communication":{"regional_parameter_bytes_each_message":unit_bytes,"client_messages_each_way":8,
                           "edge_upload_messages":2,"edge_download_messages":2,"status":"logical bytes only",
                           "physical_wan_seconds":None,"synchronization_wait_seconds":None,
                           "host_copies":transfers,"implementation":"sequential clients on a single accelerator"},
          "worst_client_seconds_by_step":[max(r["finish_offset"]-r["start_offset"] for r in intervals if r["step"]==i) for i in range(2)],
          "nonzero_groups":sum(r["nonzero_group"] for r in intervals),"total_groups":len(intervals),
          "delegated_flat_cloud_max_abs":diff,"direct_four_client_one_round_fp_max_abs":float((direct.float()-weights["cloud"].float()).abs().max()),
          "candidate_delta_l2_from_cloud":{n:float((weights[n].float()-weights["cloud"].float()).norm()) for n in ["plus","minus"]},
          "note":"Flat equality here concerns the parameter update on common realized samples and identical delegation; independent flat runtimes and standalone FL baselines have not been timed by this training job."}
    dump(args.out/"train_summary.json",info)


def export_snapshot(model,snapshot,name,out):
    import numpy as np
    checkpoint=torch.load(snapshot,weights_only=True,map_location="cpu")
    weight_name=checkpoint["weight_name"]
    index=json.loads((model/"model.safetensors.index.json").read_text())
    shard=index["weight_map"][weight_name]
    if not any(k.startswith("mtp.") for k in index["weight_map"]):
        raise ValueError("No native MTP tensor in base")
    value=checkpoint["weights"][name].contiguous()
    with (model/shard).open("rb") as f:
        header_n=struct.unpack("<Q",f.read(8))[0]
        entry=json.loads(f.read(header_n))[weight_name]
    if entry["dtype"]!="BF16" or list(value.shape)!=entry["shape"] or value.dtype!=torch.bfloat16:
        raise ValueError("Snapshot type mismatch")
    payload=value.view(torch.uint16).numpy().astype(np.dtype("<u2"),copy=False).tobytes()
    first,last=entry["data_offsets"]
    if last-first!=len(payload):
        raise ValueError("Byte count mismatch")
    out.mkdir(parents=True,exist_ok=False)
    for file in model.iterdir():
        if file.is_file() and not file.name.startswith(".") and file.name!=shard:
            (out/file.name).symlink_to(file.resolve())
    shutil.copyfile(model/shard,out/shard)
    with (out/shard).open("r+b") as f:
        f.seek(8+header_n+first); f.write(payload); f.flush()
    from safetensors import safe_open
    with safe_open(str(out/shard),framework="pt",device="cpu") as reader:
        assert torch.equal(reader.get_tensor(weight_name),value)
    print(json.dumps({"snapshot":name,"changed_key":weight_name,"payload_sha256":hashlib.sha256(payload).hexdigest(),
                      "mtp_keys":sum(k.startswith("mtp.") for k in index["weight_map"]),"out":str(out)}))


def self_test():
    assert trim_eos([0,9,9],[9])==([0,9],"eos")
    assert trim_eos([1,2],[9])==([1,2],"length")
    assert torch.count_nonzero(advantages([1,1,1,1]))==0
    assert torch.equal(advantages([0,1,1,0]),torch.tensor([-1.,1.,1.,-1.]))
    logits=torch.zeros((1,4,3),requires_grad=True)
    ids=torch.tensor([[0,1,0,2]])
    loss=sequence_loss(logits,ids,2,1.,4)
    loss.backward()
    assert loss.item()>0 and (logits.grad[0,1,0]<0 and logits.grad[0,2,2]<0)
    assert torch.count_nonzero(logits.grad[:,0])==0 and torch.count_nonzero(logits.grad[:,-1])==0
    clients=[torch.tensor([n/7.0],dtype=torch.bfloat16) for n in range(4)]
    edges=[mean(clients[:2]),mean(clients[2:])]
    assert torch.equal(mean(edges),combine(*edges,.5))
    assert (combine(*edges,.4)!=combine(*edges,.6)).any()
    print("PASS 5 groups: EOS, zero/reward contrasts, action index gradient, edge/cloud candidates, delegated flat.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--max-new-tokens",type=int,default=MAX_NEW)
    parser.add_argument("--group-size",type=int,default=GROUP)
    parser.add_argument("--export-snapshot",type=Path)
    parser.add_argument("--name")
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.export_snapshot:
        if not all([args.model,args.out,args.name]): parser.error("export requires --model --out --name")
        export_snapshot(args.model,args.export_snapshot,args.name,args.out)
    else:
        if not all([args.model,args.out,args.data]): parser.error("train requires --model --data --out")
        if args.max_new_tokens<1 or args.group_size<2: parser.error("invalid rollout length/group size")
        run(args)


if __name__=="__main__":
    main()
