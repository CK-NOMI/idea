"""Capture online vLLM output progress and real scheduler speculative counters."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def time_s():
    return time.perf_counter()


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_counts(out):
    stats=getattr(out.scheduler_stats,"spec_decoding_stats",None)
    return [getattr(stats,k,0) for k in ("num_drafts","num_draft_tokens","num_accepted_tokens")]


def run(args):
    import torch
    from vllm import LLM,SamplingParams
    import vllm
    from vllm.sampling_params import RequestOutputKind
    from math_data import format_prompt,grade
    from bench import stable_seed,counters
    if torch.cuda.device_count()!=1:
        raise ValueError("Need one independent physical GPU")
    available=jsonl(args.data)
    if len(available)!=48:
        raise ValueError("Expected a fixed independent 48-question cohort")
    docs=available[:args.limit] if args.limit else available
    options={"model":str(args.model.resolve()),"dtype":"bfloat16","max_model_len":1024,"max_num_seqs":4,
             "enable_prefix_caching":False,"gpu_memory_utilization":.65,"disable_log_stats":False,
             "enforce_eager":False,"trust_remote_code":False,"seed":1270321,"generation_config":"vllm",
             "worker_extension_cls":"bench_worker.PilotWorker"}
    if args.arm=="mtp1":
        options["speculative_config"]={"method":"mtp","num_speculative_tokens":1}
    frozen_options=json.loads(json.dumps(options))
    start=time_s()
    model=LLM(**options)
    engine=model.llm_engine
    tok=model.get_tokenizer()
    t_ready=time_s()-start
    init=model.collective_rpc("pilot_set_version",args=(str(args.archive.resolve()),"cloud"))
    def set_config(seed,kind,cap):
        return SamplingParams(temperature=1.,top_p=1.,top_k=-1,max_tokens=cap,seed=seed,
                              output_kind=kind,detokenize=True)
    warm=format_prompt(tok,"What is fifteen plus seventeen? Give the number.")
    warm_ids=tok(warm,add_special_tokens=False)["input_ids"]
    model.generate([{"prompt_token_ids":warm_ids}]*4,
       [set_config(150+i,RequestOutputKind.FINAL_ONLY,32) for i in range(4)],use_tqdm=False)
    if engine.has_unfinished_requests():
        raise ValueError("Unexpected active warmup")
    # Wrap the frontend's existing read. No extra interprocess queries in the timed loop.
    get_output=engine.engine_core.get_output
    records=None
    start=0.
    indices={}
    recent_ts=None
    last_time=0.
    def tap(*args,**kwargs):
        nonlocal recent_ts,last_time
        output=get_output(*args,**kwargs)
        last_time=time_s()-start
        if records is None:
            return output
        items=[]
        for raw in output.outputs:
            if raw.request_id not in indices:
                raise ValueError("Unexpected active request")
            f=raw.finish_reason
            items.append([indices[raw.request_id],list(raw.new_token_ids),
                          (str(f) if f is not None else None)])
        s=output.scheduler_stats
        # Emit one event for every message with request or scheduler information.
        if items or s is not None:
            if recent_ts is None:
                recent_ts=output.timestamp
            service_ts=output.timestamp-recent_ts
            records.append({"arrival_s":last_time,"engine_s_since_group_first_message":service_ts,
                            "stream":items,"spec":raw_counts(output),
                            "running":getattr(s,"num_running_reqs",None),
                            "waiting":getattr(s,"num_waiting_reqs",None)})
        return output
    engine.engine_core.get_output=tap
    args.out.mkdir(exist_ok=False,parents=True)
    final_path=args.out/"groups.jsonl"
    meta={"arm":args.arm,"model_config":frozen_options,"installed":init,"startup_s":t_ready,
          "torch":torch.__version__,"vllm":vllm.__version__,"gpu":torch.cuda.get_device_name(),
          "data_sha256":file_hash(args.data),"archive_sha256":file_hash(args.archive),
          "instrument_sha256":file_hash(Path(__file__)),
          "note":"Four simultaneous requests in one local group. Tap clocks frontend arrival on host immediately after existing IPC read. No extra GPU synchronization or RPC during group."}
    (args.out/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    with final_path.open("x") as file:
        for doc_i,doc in enumerate(docs):
            for j in range(args.repeats):
                ids=tok(format_prompt(tok,doc["question"]),add_special_tokens=False)["input_ids"]
                tag=f"{doc['id']}/{j}/"
                indices={tag+str(k):k for k in range(4)}
                tokens={i:[] for i in range(4)}
                text={i:"" for i in range(4)}
                finish={}
                recent_ts=None
                records=[]
                before=counters(model)
                start=time_s()
                for ident,i in indices.copy().items():
                    real=engine.add_request(ident,{"prompt_token_ids":ids},
                                            set_config(stable_seed("r127",doc["id"],j,i),RequestOutputKind.DELTA,args.max_new))
                    indices[real]=i
                while engine.has_unfinished_requests():
                    for row in engine.step():
                        i=indices[row.request_id]
                        item=row.outputs[0]
                        tokens[i].extend(item.token_ids)
                        text[i]+=item.text
                        if row.finished:
                            finish[i]=item.finish_reason
                elapsed=time_s()-start
                after=counters(model)
                if set(finish)!=set(range(4)) or any(not v for v in tokens.values()):
                    raise ValueError("Did not collect complete natural group")
                counts=[after.get(k,0)-before.get(k,0) for k in
                        ("num_drafts","num_draft_tokens","num_accepted_tokens")]
                if args.arm=="mtp1" and counts[1]<=0:
                    raise ValueError("MTP1 executed without any counted draft")
                observed=[sum(r["spec"][x] for r in records) for x in range(3)]
                if observed!=counts:
                    raise ValueError(f"Native stats diverge from actual counter API: {observed} != {counts}")
                raw_pieces=[[t for event in records for i,chunk,_ in event["stream"] if i==k for t in chunk]
                            for k in range(4)]
                if raw_pieces!=[tokens[k] for k in range(4)]:
                    raise ValueError("Core stream differs from actual committed token records")
                result={"id":doc["id"],"client":doc["client"],"cohort":doc["cohort"],"arm":args.arm,"repeat":j,
                        "group_s":elapsed,"last_native_read_s":last_time,"input_ids":ids,"spec_total":counts,
                        "events":records, "answers":[{"token_ids":tokens[k],"finish":finish[k],
                                                      "text":text[k],"correct":grade(text[k],doc["answer"])}
                                                     for k in range(4)]}
                records=None
                file.write(json.dumps(result,separators=(",",":"))+"\n")
                file.flush()
                print(doc["id"],j,round(elapsed,4),counts,flush=True)
    engine.engine_core.get_output=get_output


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("data","archive","model","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--arm",choices=("ar","mtp1"),required=True)
    cli.add_argument("--limit",type=int)
    cli.add_argument("--repeats",type=int,default=1)
    cli.add_argument("--max-new",type=int,default=256)
    args=cli.parse_args()
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD","spawn")
    run(args)


if __name__=="__main__":
    main()
