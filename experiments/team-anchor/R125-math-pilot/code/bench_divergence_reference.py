"""Offline numerical diagnosis of a vLLM greedy mismatch. No performance scoring."""
import argparse
import json
from pathlib import Path

from bench_greedy_audit import load, first_difference


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--snapshots",type=Path)
    p.add_argument("--ar",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--arm",required=True)
    p.add_argument("--dtype",choices=["bfloat16","float32"],default="bfloat16")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--limit",type=int,default=2)
    p.add_argument("--ids",help="Comma-separated document IDs for an explicitly selected numerical diagnostic")
    p.add_argument("--versions",help="Comma-separated fixed model versions for the diagnostic")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    ref,observed=load(a.ar,"ar"),load(a.candidate,a.arm)
    work=[]
    ids=set(a.ids.split(",")) if a.ids else None
    versions=set(a.versions.split(",")) if a.versions else None
    for key,o in observed.items():
        if (ids is not None and key[1] not in ids) or (versions is not None and key[0] not in versions):
            continue
        r=ref[key]
        if r["prompt_ids"]!=o["prompt_ids"]: raise ValueError("Prompt mismatch")
        x,y=r["answers"][0]["token_ids"],o["answers"][0]["token_ids"]
        i=first_difference(x,y)
        if i is not None and i<min(len(x),len(y)):
            work.append((key,r["prompt_ids"],x[:i],x[i],y[i]))
    if a.limit < 1: raise ValueError("Expected positive limit")
    with a.out.open("x") as f:
        f.write(json.dumps({"scope":"HF cached sequential vs no-cache full-prefix and causal extension on the SAME first mismatching prefix; numerical diagnostics only. Different engine may give another answer. GPU kernels may differ by dtype and by shape.","n_greedy_pairs_before_filter":len(observed),"selected_ids":sorted(ids) if ids else None,"selected_versions":sorted(versions) if versions else None,"n_nonterminal_divergences":len(work),"dtype":a.dtype,"device":a.device})+"\n"); f.flush()
        if not work: return
        import torch
        import transformers
        from transformers import Qwen3_5ForConditionalGeneration
        torch.backends.cuda.matmul.allow_tf32=False
        dtype=getattr(torch,a.dtype)
        model=Qwen3_5ForConditionalGeneration.from_pretrained(
            str(a.model),local_files_only=True,attn_implementation="eager",dtype=dtype
        ).to(a.device).eval().requires_grad_(False)
        weights=torch.load(a.snapshots,weights_only=True,map_location="cpu")["weights"] if a.snapshots else None
        parameter=model.get_parameter("model.language_model.norm.weight")
        def tensor(seq): return torch.tensor([seq],device=a.device)
        def summary(logits,ar_choice,spec_choice):
            v=logits.float().cpu()
            vals,inds=v.topk(2)
            return {"top_ids":inds.tolist(),"top_logits":vals.tolist(),"margin":float(vals[0]-vals[1]),
                    "ar_minus_spec_logit":float(v[ar_choice]-v[spec_choice])}
        with torch.inference_mode():
            for (version,doc,repeat),prompt,generated,x,y in work[:a.limit]:
                if weights: parameter.copy_(weights[version].to(dtype))
                elif version!="base": raise ValueError("Missing target snapshot")
                prefix=prompt+generated
                full=model(input_ids=tensor(prefix),use_cache=False,logits_to_keep=1).logits[0,-1]
                ext=model(input_ids=tensor(prefix+[y]),use_cache=False,logits_to_keep=2).logits[0,-2]
                seq=model(input_ids=tensor(prompt),use_cache=True,logits_to_keep=1)
                for token in generated:
                    seq=model(input_ids=tensor([token]),past_key_values=seq.past_key_values,
                              use_cache=True,logits_to_keep=1)
                cached=seq.logits[0,-1]
                row={"version":version,"id":doc,"repeat":repeat,"prefix_length":len(prefix),
                     "shared_generated_length":len(generated),"vllm_ar_choice":x,"vllm_sd_choice":y,
                     "hf_full":summary(full,x,y),"hf_full_with_extra_candidate":summary(ext,x,y),
                     "hf_cached":summary(cached,x,y),"full_vs_cached_logit_max_abs":float((full.float()-cached.float()).abs().max()),
                     "full_vs_ext_logit_max_abs":float((full.float()-ext.float()).abs().max()),
                     "torch":torch.__version__,"transformers":transformers.__version__}
                f.write(json.dumps(row)+"\n"); f.flush()


if __name__=="__main__": main()
