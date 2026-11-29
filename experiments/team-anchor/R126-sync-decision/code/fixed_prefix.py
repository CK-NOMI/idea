"""Fixed causal prefixes: native MTP point proposals plus separate target probability reference."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_line(dst,value):
    dst.write(json.dumps(value,separators=(",",":"))+"\n")
    dst.flush()


def prefix_bank(rows):
    if len(rows)!=8 or any(len(r["responses"])!=4 or not r["id"].startswith("train-") for r in rows):
        raise ValueError("Expected eight archived training groups")
    prefixes=[]
    for row in rows:
        answer=row["responses"][0]["tokens"]
        if len(answer)<4:
            raise ValueError("First answer too short for this fixed cohort")
        for i in [len(answer)//4,len(answer)//2,3*len(answer)//4]:
            prefixes.append({"doc":row["id"],"answer_offset":i,"h":row["prompt_ids"]+answer[:i]})
    return prefixes


def choose_first(capture, output):
    if not capture:
        raise ValueError("No native MTP proposal")
    # Single prefilled request, decoder emits its first token before the first draft.
    first=capture[0]
    if (len(output)<2 or len(first["sampled"])!=1 or len(first["proposal"])!=1
        or first["sampled"][0][0]!=output[0] or len(first["proposal"][0])!=1
        or first["proposal"][0][0]<0):
        raise ValueError(f"Cannot align first native proposal exactly: {first!r} outputs {output!r}")
    return first["proposal"][0][0]


def propose(a):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from bench import counters,counter_difference
    bank=prefix_bank(read_lines(a.bank))
    eng=LLM(model=str(a.model.resolve()),dtype="bfloat16",max_model_len=1024,
            max_num_seqs=1,enable_prefix_caching=False,disable_log_stats=False,
            gpu_memory_utilization=.6,enforce_eager=False,trust_remote_code=False,
            generation_config="vllm",seed=787331,worker_extension_cls="prefix_worker.PrefixWorker",
            speculative_config={"method":"mtp","num_speculative_tokens":1})
    sp=SamplingParams(max_tokens=3,temperature=0,ignore_eos=True,seed=787331)
    def one(ids):
        return eng.generate([{"prompt_token_ids":ids}],sp,use_tqdm=False)[0].outputs[0]
    one(bank[0]["h"])
    def installation(v):
        return eng.collective_rpc("pilot_set_version",args=(str(a.archive.resolve()),v))
    with a.out.open("x") as f:
        write_line(f,{"meta":{"vllm":vllm.__version__,"torch":torch.__version__,"gpu":torch.cuda.get_device_name(),
                              "archive_sha256":hashlib.sha256(a.archive.read_bytes()).hexdigest(),
                              "fixed_prefix_source_sha256":hashlib.sha256(a.bank.read_bytes()).hexdigest(),
                              "max_tokens":3,"temperature":0,"scope":"Instrumented one-request native point proposal; not timing or a sampling-law test."}})
        for i,item in enumerate(bank):
            order=["early","late","early_AA"]
            random.Random(7703+i).shuffle(order)
            for v in order:
                installed=installation(v.removesuffix("_AA"))[0]["sha256"]
                eng.collective_rpc("capture_native_proposal")
                before=counters(eng)
                try:
                    output=list(one(item["h"]).token_ids)
                finally:
                    capture=eng.collective_rpc("take_native_proposal")[0]
                q=choose_first(capture,output)
                delta=counter_difference(before,counters(eng))
                if delta is None or delta["num_drafts"]<1:
                    raise ValueError("No verified native block in diagnostic")
                write_line(f,{**item,"index":i,"version":v,"installed_sha256":installed,
                              "first_target":output[0],"first_native_proposal":q,"real_token_ids":output,
                              "native_metrics":delta,"capture":capture})


def logits(a):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    records=read_lines(a.native)
    snapshots=torch.load(a.archive,map_location="cpu",weights_only=True)
    assert records[0]["meta"]["archive_sha256"]==hashlib.sha256(a.archive.read_bytes()).hexdigest()
    model=Qwen3_5ForConditionalGeneration.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
        attn_implementation="eager").cuda().eval().requires_grad_(False)
    norm=model.get_parameter(snapshots["weight_name"])
    weights=snapshots["weights"]
    if not torch.equal(norm.detach().cpu(),weights["base"]):
        raise ValueError("Unexpected model weight")
    bins={}
    for row in records[1:]:
        bins.setdefault(row["index"],{})[row["version"]]=row
    table=[]
    with torch.inference_mode():
        for _, group in sorted(bins.items()):
            if set(group)!={"early","late","early_AA"}:
                raise ValueError("Missing matched prefix")
            rows=[group[k] for k in ("early","late","early_AA")]
            if any(rows[0]["h"]!=row["h"] for row in rows):
                raise ValueError("Unmatched prefix")
            pts={(r["first_target"],r["first_native_proposal"]) for r in rows}
            record={"index":rows[0]["index"],"doc":rows[0]["doc"],"offset":rows[0]["answer_offset"],
                    "all_target_anchors_equal":len({r["first_target"] for r in rows})==1,
                    "first_token_ids":{r["version"]:r["first_target"] for r in rows},
                    "native_proposal_token_ids":{r["version"]:r["first_native_proposal"] for r in rows},
                    "all_native_proposals_equal":len({r["first_native_proposal"] for r in rows})==1}
            refs={}
            for token in sorted({x for x,_ in pts}):
                ids=torch.tensor([rows[0]["h"]+[token]],device="cuda")
                for row in rows:
                    v=row["version"]
                    w=weights[v.removesuffix("_AA")]
                    if hashlib.sha256(w.view(torch.uint8).numpy().tobytes()).hexdigest()!=row["installed_sha256"]:
                        raise ValueError("Engine weight doesn't match target reference")
                    norm.copy_(w)
                    refs[token,v]=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            record["AA_target_logits_max_abs"]=max((refs[t,"early"]-refs[t,"early_AA"]).abs().max().item() for t,_ in pts)
            record["early_late_target_logits_max_abs"]=max((refs[t,"early"]-refs[t,"late"]).abs().max().item() for t,_ in pts)
            record["formal_softmax_tv_max"]=max(.5*torch.sum(torch.abs(
                refs[t,"early"].double().softmax(-1)-refs[t,"late"].double().softmax(-1))).item() for t,_ in pts)
            probs={f"{t}/{q}/{v}":refs[t,v].double().softmax(-1)[q].item() for t,q in sorted(pts)
                for v in ("early","late","early_AA")}
            record["reference_p_of_proposal_given_anchor"]=probs
            if record["all_target_anchors_equal"]:
                e,l=rows[:2]
                t=e["first_target"]
                record["reference_point_accept_change_late_minus_early"]=probs[f"{t}/{l['first_native_proposal']}/late"]-probs[f"{t}/{e['first_native_proposal']}/early"]
            table.append(record)
    deltas=[x["reference_point_accept_change_late_minus_early"] for x in table if x["all_target_anchors_equal"]]
    data={"scope":"Inference probes only, replicated fixed archived trajectories. Native greedy first MTP proposal from actual vLLM. Target p from separate HF BF16 eager teacher-forced full-prefix then FP64 softmax. This is a matched one-position proxy, not the exact vLLM stochastic kernel or measure of seconds.",
          "rows":table,"n":len(table),"all_target_anchors_equal":len(deltas),
          "native_proposal_changes_early_to_late":sum(r["native_proposal_token_ids"]["early"]!=r["native_proposal_token_ids"]["late"] for r in table),
          "native_proposal_changes_early_AA":sum(r["native_proposal_token_ids"]["early"]!=r["native_proposal_token_ids"]["early_AA"] for r in table),
          "AA_target_logits_max_abs":max(r["AA_target_logits_max_abs"] for r in table),
          "max_early_late_formal_softmax_tv":max(r["formal_softmax_tv_max"] for r in table),
          "different_formal_logits_prefixes":sum(r["early_late_target_logits_max_abs"]>0 for r in table),
          "point_accept_change_mean_if_anchors_equal":sum(deltas)/len(deltas) if deltas else None,
          "point_accept_change_abs_mean_if_anchors_equal":sum(map(abs,deltas))/len(deltas) if deltas else None,
          "point_accept_change_nonzero":sum(d!=0 for d in deltas)}
    with a.out.open("x") as f: json.dump(data,f,indent=2); f.write("\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["propose","logits","self-test"])
    for key in ("archive","model","bank","out","native"):
        p.add_argument("--"+key,type=Path)
    a=p.parse_args()
    if a.phase=="self-test":
        assert choose_first([{"sampled":[[42]],"proposal":[[21]]}],[42,16])==21
        try:
            choose_first([{"sampled":[[42]],"proposal":[[21]]}],[41,16])
        except ValueError: pass
        else: raise AssertionError("Fail to detect misaligned feedback")
        if a.bank: assert len(prefix_bank(read_lines(a.bank)))==24
        print("PASS native first-proposal alignment, misalignment refusal and fixed prefix cohort")
    else:
        if not all((a.archive,a.model,a.out,a.bank if a.phase=="propose" else a.native)):
            p.error("Missing valid phase arguments")
        (propose if a.phase=="propose" else logits)(a)


if __name__=="__main__": main()
