"""Pilot group latency on fixed model versions, one vLLM instance per decode arm."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import time

from math_data import format_prompt, grade
from bench_weights import SHARD_SHA

ARMS = {
    "ar": None,
    "lookup2": {"method":"ngram", "num_speculative_tokens":2, "prompt_lookup_min":2, "prompt_lookup_max":8},
    "lookup4": {"method":"ngram", "num_speculative_tokens":4, "prompt_lookup_min":2, "prompt_lookup_max":8},
    "mtp1": {"method":"mtp", "num_speculative_tokens":1},
    "mtp2": {"method":"mtp", "num_speculative_tokens":2},
}
COUNTERS = ("num_drafts","num_draft_tokens","num_accepted_tokens")


def matched_prompt(version, doc):
    local = re.fullmatch(r"(?:round\d+_)?(client|edge)(\d+)", version)
    if local:
        field = "client" if local[1] == "client" else "region"
        return doc[field] == int(local[2])
    if version in {"base", "cloud", "minus", "plus", "flat", "ordinary_flat"}:
        return True
    raise ValueError(f"Unrecognized checkpoint scope {version!r}")


def stable_seed(*values):
    b = json.dumps(list(values),ensure_ascii=False,separators=(",",":")).encode()
    return int.from_bytes(hashlib.sha256(b).digest()[:4], "little") % (2**31-1)


def counters(llm):
    values = {}
    for metric in llm.get_metrics():
        name = metric.name.removesuffix("_total").removeprefix("vllm:spec_decode_")
        if name in COUNTERS:
            if name in values:
                raise ValueError("Expected one engine and one sample per counter")
            values[name] = int(metric.value)
    return values


def counter_difference(before,after):
    if not before and not after:
        return None
    if set(before) != set(after) or set(after) != set(COUNTERS):
        raise ValueError("Required speculative counters missing or changed mid-run")
    delta = {k:after[k]-before[k] for k in COUNTERS}
    if min(delta.values()) < 0 or delta["num_accepted_tokens"] > delta["num_draft_tokens"]:
        raise ValueError("Invalid counter transition")
    return delta


def stage_times(stats):
    def positive_delta(last, first):
        a,b = getattr(stats, last, 0),getattr(stats,first,0)
        return a-b if a >= b > 0 else None
    ttft = getattr(stats,"first_token_latency",0)
    return {"queue_s":positive_delta("scheduled_ts","queued_ts"),
            "prefill_to_first_s":positive_delta("first_token_ts","scheduled_ts"),
            "decode_s":positive_delta("last_token_ts","first_token_ts"), "ttft_s":ttft if ttft > 0 else None}


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")


def row_key(row):
    return row["version"],row["mode"],row["repeat"],row["id"]


def resume_rows(path, manifest):
    if path is None:
        return {}, None
    previous=json.loads(path.with_name("manifest.json").read_text())
    for field in ("arm","versions","config","input_sha256","snapshot_file_sha256","base_weight_sha256","environment"):
        if previous[field] != manifest[field]:
            raise ValueError(f"Checkpoint provenance mismatch on {field}")
    for field in ("split","repeats","modes","max_new","group_size","limit","matched_controls","greedy_trace"):
        if previous["args"].get(field) != manifest["args"].get(field):
            raise ValueError(f"Checkpoint schedules differ on {field}")
    data=path.read_bytes()
    rows={}
    for line in data.splitlines():
        row=json.loads(line)
        key=row_key(row)
        if row["arm"]!=manifest["arm"] or key in rows:
            raise ValueError("Checkpoint contains duplicate or unexpected records")
        rows[key]=row
    return rows,{"path":str(path),"sha256":hashlib.sha256(data).hexdigest(),"records":len(rows),
                 "rule":"Previously completed groups keep their exact original observations. Fresh process warms before missing groups."}


def check_point_proposal_law():
    # Reference kernel only. vLLM v0.17.1 passes draft_probs=None for its
    # argmax MTP and n-gram paths. A proposed x is accepted with p(x);
    # rejection samples the target restricted to tokens other than x.
    from collections import defaultdict
    from fractions import Fraction

    eos, horizon = 2,4
    def target(prefix):
        masses = (3, 5, 2) if sum(prefix)%2 else (2, 3, 5)
        return [Fraction(m,10) for m in masses]

    def distribution(k, greedy):
        outputs = defaultdict(Fraction)
        def visit(prefix, weight, remaining):
            if len(prefix) == horizon or (prefix and prefix[-1] == eos):
                outputs[prefix] += weight
                return
            p = target(prefix)
            if greedy:
                winner = max(range(3),key=lambda i:p[i])
                p = [Fraction(i==winner) for i in range(3)]
            if remaining:
                proposal = (sum(prefix)+len(prefix))%3
                alpha = p[proposal]
                if alpha:
                    visit(prefix+(proposal,),weight*alpha,remaining-1)
                if alpha < 1:
                    for token,m in enumerate(p):
                        if token != proposal and m:
                            residual = m/(1-alpha)
                            visit(prefix+(token,),weight*(1-alpha)*residual,k)
            else:
                for token,m in enumerate(p):
                    if m:
                        visit(prefix+(token,),weight*m,k)
        visit((),Fraction(1),k)
        assert sum(outputs.values())==1
        return outputs

    for greedy in [True,False]:
        reference = distribution(0,greedy)
        for k in [1,2,4]:
            assert distribution(k,greedy) == reference


def self_test():
    example = {"client": 3, "region": 1}
    assert all(matched_prompt(v, example) for v in ("client3", "round0_edge1", "ordinary_flat", "cloud"))
    assert not any(matched_prompt(v, example) for v in ("client1", "edge0", "round1_client2"))
    assert stable_seed("a",3,0) != stable_seed("a",3,1)
    assert counter_difference({}, {}) is None
    zero = dict.fromkeys(COUNTERS,0)
    assert counter_difference(zero,dict(zip(COUNTERS,(2,4,3))))["num_accepted_tokens"] == 3
    try:
        counter_difference(zero,dict(zip(COUNTERS,(1,1,2))))
    except ValueError:
        pass
    else:
        raise AssertionError("bad counter accepted")
    assert stage_times(None)["queue_s"] is None
    check_point_proposal_law()
    print("PASS counters, RNG, duration and exhaustive reference greedy/stochastic EOS sequence law at K=1/2/4 (rational arithmetic)")


def run(a):
    import torch
    import transformers
    import vllm
    from vllm import LLM, SamplingParams

    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    torch_info = {"cuda":torch.version.cuda,"torch":torch.__version__,"vllm":vllm.__version__,
                  "transformers":transformers.__version__, "platform":platform.platform(),
                  "gpu":torch.cuda.get_device_name(), "capability":list(torch.cuda.get_device_capability()),
                  "bf16":torch.cuda.is_bf16_supported()}
    vllm_sources = Path(vllm.__file__).resolve().parent
    torch_info["vllm_engine_source_sha256"] = {
        name: hashlib.sha256((vllm_sources / name).read_bytes()).hexdigest()
        for name in ("v1/worker/gpu_model_runner.py", "v1/attention/backends/gdn_attn.py",
                     "v1/sample/rejection_sampler.py", "v1/spec_decode/ngram_proposer.py")
    }
    if not torch_info["bf16"] or torch.cuda.device_count()!=1:
        raise ValueError("Expected one visible BF16-capable GPU")
    spec = ARMS[a.arm]
    config = {"model":str(a.model.resolve()),"dtype":"bfloat16","max_model_len":a.max_model_len,
              "max_num_seqs":a.group_size,"enable_prefix_caching":False,"disable_log_stats":False,
              "gpu_memory_utilization":a.gpu_mem,"enforce_eager":a.eager,
              "worker_extension_cls":"bench_worker.PilotWorker", "trust_remote_code":False,
              "generation_config":"vllm", "seed":a.seed}
    if spec:
        config["speculative_config"] = spec.copy()
    raw = a.data.read_bytes()
    docs = [json.loads(row) for row in raw.decode().splitlines() if row.strip()]
    if len({d['id'] for d in docs}) != len(docs):
        raise ValueError("Repeated document ID")
    selected = [doc for doc in docs if doc["split"] == a.split]
    warm_docs = [doc for doc in docs if doc["split"]=="train"][:1]
    if a.limit:
        selected = selected[:a.limit]
    if not selected or not warm_docs:
        raise ValueError("Evaluation and warmup docs required")
    versions = a.versions.split(",")
    if len(set(versions))!=len(versions) or (not a.snapshots and versions!=["base"]):
        raise ValueError("Supply snapshot file for all non-base versions")
    if a.audit:
        physical = json.loads(a.audit.read_text())
        from bench_weights import SHARD
        if (physical["sha256"] != SHARD_SHA or len(physical["mtp_tensors"]) != 15 or
                (a.model/SHARD).stat().st_size != physical["size"]):
            raise ValueError("Weight audit incorrect")
    else:
        from bench_weights import audit
        physical = audit(a.model)
    manifest={"arm":a.arm,"config":config,"environment":torch_info,"base_weight_sha256":SHARD_SHA,
               "input_sha256":hashlib.sha256(raw).hexdigest(), "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "snapshot_file_sha256":hashlib.sha256(a.snapshots.read_bytes()).hexdigest() if a.snapshots else None,
               "versions":versions,"args":{k:str(v) for k,v in vars(a).items()},
               "request_metrics":"queue, prefill-to-first and decode spans per answer overlap across the four concurrent answers and cannot be summed",
               "rollback":"uncommitted draft slots are counted; fused/cache rollback wall time is unavailable and recorded null"}
    recovered, provenance=resume_rows(a.resume_from,manifest)
    manifest["resumed_input"]=provenance
    write_json(out/"manifest.json",manifest)
    start = time.perf_counter()
    llm = LLM(**config)
    startup = time.perf_counter()-start
    tok = llm.get_tokenizer()
    warmup_seconds, install_seconds = 0.0,0.0
    pos_control = {v:{k:0 for k in COUNTERS} for v in versions}
    def generate(doc, repeat, mode, group, cap):
        prompt = format_prompt(tok,doc["question"])
        ids = tok(prompt,add_special_tokens=False)["input_ids"]
        seeds = [stable_seed(a.seed,doc['id'],repeat,member) for member in range(group)]
        params = [SamplingParams(seed=seed,temperature=0.0 if mode=="greedy" else 1.0,
                     top_p=1.0,top_k=-1,max_tokens=cap,ignore_eos=False,
                     logprobs=(0 if doc["split"]=="next_train" else (5 if mode=="greedy" and a.greedy_trace else None))) for seed in seeds]
        before = counters(llm)
        start = time.perf_counter()
        outputs = llm.generate([{"prompt_token_ids":ids} for _ in seeds],params,use_tqdm=False)
        elapsed = time.perf_counter()-start
        delta = counter_difference(before,counters(llm))
        answers = []
        if len(outputs)!=group:
            raise ValueError("Incomplete group")
        for seed,output in zip(seeds,outputs):
            item=output.outputs[0]
            if list(output.prompt_token_ids)!=list(ids) or not item.token_ids:
                raise ValueError("Empty answer or prompt mismatch")
            if item.finish_reason not in ("stop","length"):
                raise ValueError("Unexpected finish reason: "+str(item.finish_reason))
            if getattr(output.metrics,"is_corrupted",False):
                raise ValueError("Engine reported corrupted request")
            behavior = None
            if doc["split"] == "next_train":
                if item.logprobs is None or len(item.logprobs) != len(item.token_ids):
                    raise ValueError("Missing target token logprobs for continuation")
                behavior = [float(logs[t].logprob) for logs,t in zip(item.logprobs,item.token_ids)]
                if not all(math.isfinite(x) and x <= 1e-4 for x in behavior):
                    raise ValueError("Invalid behavior logprobs")
            top = None
            if mode == "greedy" and a.greedy_trace:
                if item.logprobs is None or len(item.logprobs) != len(item.token_ids):
                    raise ValueError("Missing greedy diagnostic logprobs")
                top = [[[int(t),float(lp.logprob)] for t,lp in sorted(pos.items(),key=lambda kv: -kv[1].logprob)]
                       for pos in item.logprobs]
            answers.append({"seed":seed,"token_ids":list(item.token_ids),"text":item.text,
                "greedy_topk":top,
                "behavior_logprobs":behavior,
                "correct":grade(item.text,doc["answer"]),"finish_reason":item.finish_reason,
                "last_token_id":int(item.token_ids[-1]),"ended_with_eos_id":int(item.token_ids[-1])==tok.eos_token_id,
                "stop_reason":item.stop_reason,**stage_times(output.metrics)})
        return {"id":doc["id"],"client":doc["client"],"region":doc["region"],"repeat":repeat,"mode":mode,
                "split":doc["split"],"arm":a.arm,"version":version,"group_size":group,"seconds":elapsed,
                "timing_eligible":not a.greedy_trace,
                "prompt_ids":ids,"answers":answers,"spec_counters":delta,
                "uncommitted_draft_slots":delta["num_draft_tokens"]-delta["num_accepted_tokens"] if delta else None,
                "rollback_seconds":None}
    with (out/"bench_runs.jsonl").open("x") as f, (out/"events.jsonl").open("x") as events:
        for vindex,version in enumerate(versions):
            version_docs = [doc for doc in selected if not a.matched_controls or matched_prompt(version,doc)]
            if not version_docs:
                raise ValueError(f"No matched documents for {version} in {a.split}")
            if a.snapshots:
                start = time.perf_counter()
                status = llm.collective_rpc("pilot_set_version",args=(str(a.snapshots.resolve()),version))
                duration = time.perf_counter()-start
                install_seconds += duration
                events.write(json.dumps({"event":"install","seconds":duration,"status":status})+"\n")
            warm = generate(warm_docs[0],0,"sample",a.group_size,min(a.max_new,32))
            warmup_seconds += warm["seconds"]
            events.write(json.dumps({"event":"warmup","row":warm})+"\n")
            events.flush()
            for mode in a.modes.split(","):
                for repeat in range(a.repeats if mode=="sample" else 1):
                    ordered = version_docs.copy()
                    random.Random(stable_seed(a.seed,a.split,repeat,mode)).shuffle(ordered)
                    for doc in ordered:
                        key=version,mode,repeat,doc["id"]
                        if key in recovered:
                            row=recovered.pop(key)
                        else:
                            events.write(json.dumps({"event":"start_group","key":key})+"\n")
                            events.flush()
                            row = generate(doc,repeat,mode,1 if mode=="greedy" else a.group_size,a.max_new)
                        if row["spec_counters"]:
                            for k in COUNTERS:
                                pos_control[version][k] += row["spec_counters"][k]
                        f.write(json.dumps(row,ensure_ascii=False)+"\n")
                        f.flush()
            if a.profile:
                patched = llm.collective_rpc("pilot_profile_begin")
                try:
                    diagnostic = generate(version_docs[0],0,"sample",a.group_size,a.max_new)
                finally:
                    spans = llm.collective_rpc("pilot_profile_end")
                events.write(json.dumps({"event":"instrumented_repeat_outside_primary",
                    "row":diagnostic,"patched":patched,"spans":spans,
                    "note":"Event spans on current CUDA stream include launch gaps and can overlap. The sample span includes rejection/correction, target forward also includes prefill; no isolated rollback timing."})+"\n")
                events.flush()
    if recovered:
        raise ValueError("Checkpoint contained groups outside this schedule")
    active = {v:(c["num_drafts"]>0 and c["num_draft_tokens"]>0) for v,c in pos_control.items()}
    passes = all(active.values()) if spec else all(all(x==0 for x in c.values()) for c in pos_control.values())
    summary = {"startup_s":startup,"warmup_s":warmup_seconds,"install_s":install_seconds,"by_version_counters":pos_control,
               "positive_spec_activity":active,"arm_activity_pass":passes,
               "correctness":"Compare greedy token IDs with the same version under AR. Stochastic output IDs need not equal AR at matched seed."}
    write_json(out/"run_summary.json",summary)
    print(json.dumps(summary),flush=True)
    if not passes:
        raise RuntimeError("Speculative counters did not confirm requested configuration")


def parse():
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--model",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--audit",type=Path)
    p.add_argument("--snapshots",type=Path)
    p.add_argument("--versions",default="base")
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--split",choices=["cal","test","next_train"],default="cal")
    p.add_argument("--modes",default="greedy,sample")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--group-size",type=int,default=4)
    p.add_argument("--max-new",type=int,default=160)
    p.add_argument("--max-model-len",type=int,default=1024)
    p.add_argument("--limit",type=int)
    p.add_argument("--matched-controls",action="store_true",
                   help="Use only prompts belonging to each client/edge checkpoint for interpretable stage comparisons.")
    p.add_argument("--gpu-mem",type=float,default=.7)
    p.add_argument("--out",type=Path)
    p.add_argument("--resume-from",type=Path,help="Validated completed JSONL groups from an interrupted identical run")
    p.add_argument("--seed",type=int,default=641)
    p.add_argument("--profile",action="store_true")
    p.add_argument("--greedy-trace",action="store_true",help="Top-5 logprobs at every scored prefix. Diagnostic only; do not use its timing.")
    p.add_argument("--eager",action="store_true")
    a=p.parse_args()
    if not a.self_test:
        if None in (a.model,a.data,a.out,a.arm):
            p.error("model, data, out and arm required")
        if not set(a.modes.split(",")).issubset({"greedy","sample"}) or min(a.repeats,a.max_new,a.group_size)<1:
            p.error("invalid mode or cardinality")
    return a


if __name__=="__main__":
    args=parse()
    if args.self_test:
        self_test()
    else:
        os.environ.setdefault("HF_HUB_OFFLINE","1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD","spawn")
        run(args)
