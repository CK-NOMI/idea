"""One post-selection on-policy collection / HF gradient replay on four *new training* questions."""
import argparse
import json
import math
from pathlib import Path
import time

from math_data import build_split, source_rows, format_prompt, grade, sha


def load_json(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def prepare(primary, destination, source_dir):
    old=jsonl(primary)
    assert len({r["id"] for r in old})==len(old)
    official_train=source_rows("train",source_dir)
    official_test=source_rows("test",source_dir)
    extended,cuts=build_split(official_train,official_test,train_n=3,cal_n=2,test_n=4)
    initial=[r for r in extended if not (r["split"]=="train" and r["order"]==2)]
    assert initial==old, "Existing manifest is not the fixed primary cohort"
    fresh=[dict(r,split="next_train") for r in extended if r["split"]=="train" and r["order"]==2]
    assert len(fresh)==4 and not {d["question"] for d in old}.intersection(r["question"] for r in fresh)
    with destination.open("x") as file:
        for r in old+fresh:
            file.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(json.dumps({"source":str(primary),"source_sha256":sha(primary.read_bytes()),
                      "output":str(destination),"sha256":sha(destination.read_bytes()),"word_count_cutpoints":cuts,
                      "fresh_ids":[r["id"] for r in fresh]}))


def validate_rows(rows,docs,chosen):
    if len(rows)!=4 or {r["id"] for r in rows}!=set(docs) or {r["client"] for r in rows}!={0,1,2,3}:
        raise ValueError("Need exactly one new training group per client")
    for row in rows:
        reference=docs[row["id"]]
        if not (row["split"]=="next_train" and reference["split"]=="next_train" and row["id"].startswith("train-")):
            raise ValueError("Calibration/test prompts may not be replayed into training")
        if (row["client"],row["region"])!=(reference["client"],reference["region"]):
            raise ValueError("Client changed")
        if any(row[k]!=v for k,v in {"version":chosen[0],"arm":chosen[1],"mode":"sample","repeat":0,"group_size":4}.items()):
            raise ValueError("Group disagrees with frozen deployment lock")
        answers=row["answers"]
        if len(answers)!=4 or len({x["seed"] for x in answers})!=4:
            raise ValueError("Expected four independent members")
        for item in answers:
            if item["finish_reason"] not in ("length","stop") or not item["token_ids"]:
                raise ValueError("Incomplete rollout")
            if int(item["correct"])!=grade(item["text"],reference["answer"]):
                raise ValueError("Reward regrade failed")


def self_test():
    docs={f"train-{i}":{"client":i,"region":i//2,"split":"next_train","answer":"3"} for i in range(4)}
    answers=[{"seed":i,"finish_reason":"stop","text":"#### 3","correct":1,"token_ids":[3,9]} for i in range(4)]
    rows=[{"id":key,"split":"next_train","version":"cloud","arm":"ar","mode":"sample","repeat":0,
           "group_size":4,"client":d["client"],"region":d["region"],"answers":answers} for key,d in docs.items()]
    validate_rows(rows,docs,("cloud","ar"))
    rows[0]["split"]="test"
    try:
        validate_rows(rows,docs,("cloud","ar"))
    except ValueError: pass
    else: raise AssertionError("test leakage undetected")
    rows[0]["split"]="next_train"
    try:
        validate_rows(rows,docs,("plus","ar"))
    except ValueError: pass
    else: raise AssertionError("wrong snapshot undetected")
    print("PASS continuation fixed group, held-out exclusion, deployed-version checks.")


def run(args):
    import torch
    from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
    from train_pilot import WEIGHT,LR,clock,file_hash,advantages,dump
    from loopback_aggregate import reduce_loopback
    cfg=load_json(args.lock)
    if cfg["stage"]!="cal" or args.choice not in cfg["selection"]:
        raise ValueError("Calibration lock required")
    decision=cfg["selection"][args.choice]
    if not isinstance(decision,(list,tuple)) or len(decision)!=2 or not all(isinstance(x,str) for x in decision):
        raise ValueError("Requested decision has no admitted version/decoder; no fallback is inferred")
    chosen=tuple(decision)
    manifest=load_json(args.bench/"manifest.json")
    bench_summary=load_json(args.bench/"run_summary.json")
    if not bench_summary["arm_activity_pass"] or manifest["arm"]!=chosen[1] or manifest["versions"]!=[chosen[0]]:
        raise ValueError("Run a dedicated confirmed next-train engine for the locked branch")
    for key,value in {"split":"next_train","repeats":"1","modes":"sample","group_size":"4"}.items():
        if manifest["args"][key]!=value: raise ValueError("Unmatched generation protocol: "+key)
    if manifest["input_sha256"]!=sha(args.data.read_bytes()) or cfg["data_sha256"]!=sha(args.primary_data.read_bytes()):
        raise ValueError("Input provenance mismatch")
    primary=jsonl(args.primary_data)
    full=jsonl(args.data)
    docs={r["id"]:r for r in full if r["split"]=="next_train"}
    if (len(primary)+4!=len(full) or full[:len(primary)]!=primary or len(docs)!=4
        or set(docs).intersection(r["id"] for r in primary)
        or {r["question"] for r in docs.values()}.intersection(r["question"] for r in primary)):
        raise ValueError("Continuation is not a disjoint four-question extension")
    train_meta=load_json(args.training/"train_summary.json")
    snapfile=args.training/"snapshots.pt"
    if manifest["snapshot_file_sha256"]!=file_hash(snapfile) or train_meta["configuration"]["hashes"]["data"]!=cfg["data_sha256"]:
        raise ValueError("Checkpoint provenance mismatch")
    rows=jsonl(args.bench/"bench_runs.jsonl")
    validate_rows(rows,docs,chosen)
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    cuda=args.device=="cuda"
    if cuda and not torch.cuda.is_available(): raise ValueError("CUDA required")
    tok=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(str(args.model),dtype=torch.bfloat16 if cuda else torch.float32,
        local_files_only=True,attn_implementation="eager").to(args.device).eval().requires_grad_(False)
    snapshots=torch.load(snapfile,weights_only=True,map_location="cpu")
    assert WEIGHT==snapshots["weight_name"]
    param=model.get_parameter(WEIGHT)
    # Check the source tensor in the HF model before installing the chosen version.
    assert torch.equal(param.detach().cpu(),snapshots["weights"]["base"].to(param.dtype))
    param.requires_grad_(True)
    chosen_weight=snapshots["weights"][chosen[0]]
    eos_ids=model.generation_config.eos_token_id
    eos=set(eos_ids if isinstance(eos_ids,list) else [eos_ids])
    eos.add(tok.eos_token_id)
    pre=clock()
    values={}
    log=[]
    for row in rows:
        begin=clock()
        doc=docs[row["id"]]
        tokens=tok(format_prompt(tok,doc["question"]),add_special_tokens=False)["input_ids"]
        if tokens!=row["prompt_ids"]: raise ValueError("Training and rollout prompt tokenization differ")
        with torch.no_grad(): param.copy_(chosen_weight)
        param.grad=None
        rewards=[grade(a["text"],doc["answer"]) for a in row["answers"]]
        adv=advantages(rewards).tolist()
        forward=backward=optimizer=0.
        deltas=[]
        trajectory_log_ratio=[]
        for answer,advantage in zip(row["answers"],adv):
            emitted=answer["token_ids"]
            if any(t in eos for t in emitted[:-1]) or (answer["finish_reason"]=="stop" and emitted[-1] not in eos):
                raise ValueError("EOS accounting ambiguous in rollout output")
            if grade(tok.decode(emitted,skip_special_tokens=True),doc["answer"])!=int(answer["correct"]):
                raise ValueError("Retokenized answer disagrees with reward")
            behavior=answer.get("behavior_logprobs")
            if behavior is not None and (len(behavior)!=len(emitted) or not all(math.isfinite(v) for v in behavior)):
                raise ValueError("Invalid behavior log probabilities")
            # If no behavior probabilities are available, zero-weight samples need no forward.
            if advantage==0 and behavior is None:
                trajectory_log_ratio.append(None)
                continue
            t=clock()
            with torch.set_grad_enabled(advantage!=0):
                seq=torch.tensor([tokens+emitted],device=args.device)
                result=model(input_ids=seq,use_cache=False)
                logits=result.logits[0,len(tokens)-1:-1].float()
                nll=torch.nn.functional.cross_entropy(logits,seq[0,len(tokens):],reduction="none")
                loss=float(advantage)/len(adv)*nll.sum()
                if behavior is not None:
                    diffs=(-nll.detach().double().cpu()-torch.tensor(behavior,dtype=torch.float64)).tolist()
                    trajectory_log_ratio.append(sum(diffs)); deltas.extend(diffs)
                else: trajectory_log_ratio.append(None)
            forward+=clock()-t
            if advantage!=0:
                t=clock(); loss.backward(); backward+=clock()-t
            del result, logits, nll, loss
        if param.grad is not None:
            t=clock()
            if not torch.isfinite(param.grad).all(): raise ValueError("Non-finite policy gradient")
            master=torch.nn.Parameter(param.detach().float().clone())
            opt=torch.optim.Adam([master],lr=LR)
            master.grad=param.grad.detach().float(); opt.step()
            with torch.no_grad(): param.copy_(master.to(param.dtype))
            optimizer=clock()-t
        values[row["client"]]=param.detach().cpu().clone()
        log.append({"id":doc["id"],"client":doc["client"],"rewards":rewards,"nonzero":len(set(rewards))>1,
                    "generation_seconds":row["seconds"],"forward_replay_and_behavior_diagnostic_s":forward,
                    "backward_s":backward,"optimizer_s":optimizer,"replay_elapsed_s":clock()-begin,
                    "actual_parameter_delta_l2":float((values[row["client"]].float()-chosen_weight.float()).norm()),
                    "sampled_logprob_gap_max_abs":max(map(abs,deltas)) if deltas else None,
                    "sampled_logprob_gap_mean_abs":sum(map(abs,deltas))/len(deltas) if deltas else None,
                    "hf_minus_behavior_log_likelihood_by_trajectory":trajectory_log_ratio})
        print(json.dumps(log[-1]),flush=True)
    t=clock()
    regional,next_cloud,transport=reduce_loopback(values)
    dump(args.out/"loopback.json",transport)
    agg=clock()-t
    dst={"base":snapshots["weights"]["base"],"deployed_start":chosen_weight,"next_cloud":next_cloud}
    dst.update({f"next_client{i}":v for i,v in values.items()})
    dst.update({f"next_edge{i}":v for i,v in enumerate(regional)})
    torch.save({"weight_name":WEIGHT,"weights":dst,"model_hashes":snapshots.get("model_hashes",{})},args.out/"snapshots.pt")
    replay_duration=clock()-pre
    group_seconds=sum(r["seconds"] for r in rows)
    deployment_observed=group_seconds+replay_duration
    stage_sum=deployment_observed+bench_summary["install_s"]+bench_summary["warmup_s"]+bench_summary["startup_s"]+(pre-start)
    if args.decision_seconds is not None and (not math.isfinite(args.decision_seconds) or args.decision_seconds<0):
        raise ValueError("Negative or non-finite selection debit")
    dump(args.out/"continuation.json",{"choice":args.choice,"deployed_version_decoder":chosen,
        "technical_control_only":args.choice=="technical_ar_control",
        "verifier_guard":cfg["selection"].get("verifier_guard"),
        "same_pair_as_reference":list(chosen)==list(cfg["selection"]["reference"]),
        "formal_feedback_changed_cloud_choice":None if args.choice=="technical_ar_control" else chosen[0]!="cloud",
        "lock_sha256":file_hash(args.lock),"bench_sha256":file_hash(args.bench/"bench_runs.jsonl"),
        "continued_snapshot_sha256":file_hash(args.out/"snapshots.pt"),"continuation_data_sha256":manifest["input_sha256"],
        "stage":"four new official GSM8K training prompts, four independent answers each, real reward and formal update",
        "training_backend":"HF replay of the actual vLLM-generated trajectories; likelihood gaps characterize numerical mismatch on observed tokens. No off-policy correction or proof of exact common kernel.",
        "rows":log,"mixed_groups":sum(r["nonzero"] for r in log),"formal_update_l2":float((next_cloud.float()-chosen_weight.float()).norm()),
        "next_cloud_aggregation_inclusive_transport_and_diagnostic_log_s":agg,
        "tcp_phase_s_already_in_replay":transport["full_phase_with_setup_and_join_s"],
        "tcp_payload_bytes_one_way_total":transport["payload_bytes_total_sent"],"hf_startup_s":pre-start,"hf_replay_process_s":replay_duration,
        "single_gpu_batch_generation_s":group_seconds,"one_cycle_measured_train_common_s":train_meta["stage_seconds"],
        "cost":{"selected_generation_plus_replay_s":deployment_observed,"vllm_install_s":bench_summary["install_s"],
                "vllm_startup_s":bench_summary["startup_s"],"warmup_s":bench_summary["warmup_s"],
                "experimental_component_sum_one_actual_branch_s":stage_sum,"optional_calibration_decision_charge_s":args.decision_seconds,
                "observed_cycle_including_common_and_cold_stages_and_decision_s":None if args.decision_seconds is None else train_meta["stage_seconds"]+stage_sum+args.decision_seconds,
                "interpretation":"Single-device measured component sum, no physical WAN. Distinct processes introduce unmeasured orchestration and model handoffs. Exclude oracle/other experimental arms. No G5 network or final quality claim."}})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--prepare-data",action="store_true")
    p.add_argument("--primary-data",type=Path)
    p.add_argument("--source-dir",type=Path)
    for key in ("data","model","bench","training","lock","out"): p.add_argument("--"+key,type=Path)
    p.add_argument("--choice",choices=["feedback_choice","reference","feedback_off","verifier_choice","technical_ar_control",
                                       "verifier_feedback_off","verifier_feedback_off_same_deployed_engine"],
                   default="feedback_choice")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--decision-seconds",type=float)
    args=p.parse_args()
    if args.self_test: self_test()
    elif args.prepare_data: prepare(args.primary_data,args.out,args.source_dir)
    else:
        if not all((args.primary_data,args.data,args.model,args.bench,args.training,args.lock,args.out)):
            p.error("primary-data, data, model, bench, training, lock and out are required")
        run(args)


if __name__=="__main__": main()
