"""One-step lookup geometry on earlier training groups; no held-out inputs or decoding."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def positions(size):
    if size < 1:
        raise ValueError("empty training answer")
    n = min(size, 8)
    return [i*(size-1)//(n-1) for i in range(n)] if n > 1 else [0]


def lookup(prefix):
    # Only completed history of THIS answer; longest (8..2), latest prior occurrence.
    for width in range(min(8, len(prefix)-1), 1, -1):
        suffix = prefix[-width:]
        for j in range(len(prefix)-width-1, -1, -1):
            if prefix[j:j+width] == suffix:
                return prefix[j+width], width
    return None, 0


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def self_test():
    assert lookup([1,2,3,1,2]) == (3,2)
    assert lookup([1,2,3,1,2,6,1,2]) == (6,2)
    assert lookup([2,3]) == (None,0)
    assert positions(1) == [0] and positions(3) == [0,1,2]
    assert len(set(positions(160))) == 8 and positions(160)[-1] == 159
    print("PASS causal lookup, latest match, no match, deterministic positions")


def summary(rows, left, right):
    hits = [r for r in rows if r["lookup_id"] is not None]
    change = [r["versions"][right]["p_lookup"]-r["versions"][left]["p_lookup"] for r in hits]
    return {"prefixes": len(rows), "lookup_available": len(hits),
            "mean_delta_probability_conditional_on_available": sum(change)/len(hits) if hits else None,
            "mean_delta_joint_lookup_mass_including_abstention": sum(change)/len(rows),
            "p_lookup_increased": sum(d > 0 for d in change), "p_lookup_decreased": sum(d < 0 for d in change),
            "formal_argmax_changed_all": sum(r["versions"][left]["argmax"] != r["versions"][right]["argmax"] for r in rows),
            "formal_argmax_changed_given_candidate": sum(r["versions"][left]["argmax"] != r["versions"][right]["argmax"] for r in hits)}


def run(a):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("one CUDA accelerator required")
    checkpoint = torch.load(a.snapshots, map_location="cpu", weights_only=True)
    if checkpoint["weight_name"] != "model.language_model.norm.weight":
        raise ValueError("method applies only to the final-norm parameterization")
    weights = checkpoint["weights"]
    groups = [json.loads(line) for line in a.rollouts.read_text().splitlines() if line.strip()]
    if (len(groups)!=8 or len({r["id"] for r in groups})!=8 or
        {(r["client"],r["step"]) for r in groups} != {(c,s) for c in range(4) for s in range(2)} or
        not all(r["id"].startswith("train-") and r["group_size"]==len(r["responses"])==4 and r["region"]==r["client"]//2 for r in groups)):
        raise ValueError("requires all 8 on-policy training groups, never calibration or test")
    started = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(a.model),dtype=torch.bfloat16,
              attn_implementation="eager",local_files_only=True).to("cuda").eval().requires_grad_(False)
    norm = model.get_submodule(checkpoint["weight_name"].rsplit(".",1)[0])
    head = model.get_output_embeddings()
    if not torch.equal(norm.weight.cpu(),weights["base"]):
        raise ValueError("different base checkpoint")
    capture = []
    hook = norm.register_forward_pre_hook(lambda module,args: capture.append(args[0].detach()))
    rows = []
    check = {"base_reconstruction_max_abs":0., "alternate_reconstruction_max_abs":None,
             "alternate_upstream_hidden_max_abs":None}
    def forward(sequence):
        capture.clear()
        logits = model(input_ids=sequence,use_cache=False).logits
        if len(capture)!=1 or logits.shape[:2]!=sequence.shape:
            raise ValueError("unexpected final norm or output contract")
        return capture[0], logits
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    try:
        with torch.inference_mode():
            for index,g in enumerate(groups):
                c, e, step = g["client"],g["region"],g["step"]
                answer = g["responses"][0]["tokens"]
                prompt = g["prompt_ids"]
                offsets = positions(len(answer))
                where = torch.tensor([len(prompt)-1+i for i in offsets],device="cuda")
                sequence = torch.tensor([prompt+answer],dtype=torch.long,device="cuda")
                norm.weight.copy_(weights["base"])
                hidden, baseline_logits = forward(sequence)
                reference = baseline_logits[0,where,:].clone()
                del baseline_logits
                # Use the same full-sequence GEMM shape to compare finite-precision logits.
                base_rebuilt = head(norm(hidden))[0,where,:]
                err = float((base_rebuilt-reference).abs().max().item())
                check["base_reconstruction_max_abs"] = max(check["base_reconstruction_max_abs"],err)
                if err != 0:
                    raise ValueError(f"replay disagrees with base model logits: max={err}")
                if index==0:
                    norm.weight.copy_(weights["plus"])
                    h1, log1 = forward(sequence)
                    predicted = head(norm(hidden))[0,where,:]
                    hdiff = float((hidden-h1).abs().max().item())
                    ldiff = float((log1[0,where,:]-predicted).abs().max().item())
                    check["alternate_upstream_hidden_max_abs"] = hdiff
                    check["alternate_reconstruction_max_abs"] = ldiff
                    if hdiff != 0 or ldiff != 0:
                        raise ValueError(f"upstream invariance/reprojection failed: {hdiff}, {ldiff}")
                    del log1, h1, predicted
                local = []
                for offset in offsets:
                    cand,width = lookup(prompt+answer[:offset])
                    local.append({"id":g["id"],"step":step,"region":e,"client":c,"behavior_version":g["version"],
                                  "answer_index":0,"answer_offset":offset,"lookup_id":cand,"lookup_ngram_width":width,"versions":{}})
                view = {"base":"base","behavior":g["version"],"wave_client":f"round{step}_client{c}",
                        "wave_edge":f"round{step}_edge{e}","final_client":f"client{c}",
                        "final_edge":f"edge{e}","cloud":"cloud","plus":"plus","minus":"minus"}
                # Distinct names can refer to the same checkpoint; do one projection per version name.
                for k in dict.fromkeys(view.values()):
                    norm.weight.copy_(weights[k])
                    logits = head(norm(hidden))[0,where,:].float()
                    argmax = logits.argmax(-1).cpu().tolist()
                    cand_idx = torch.tensor([r["lookup_id"] if r["lookup_id"] is not None else 0 for r in local],device="cuda")
                    p = (logits.gather(1,cand_idx[:,None]).squeeze(1)-logits.logsumexp(-1)).exp().cpu().tolist()
                    for j,r in enumerate(local):
                        for label,name in view.items():
                            if name==k:
                                r["versions"][label]={"argmax":argmax[j],"p_lookup":p[j] if r["lookup_id"] is not None else None}
                rows.extend(local)
                del hidden, reference, base_rebuilt
    finally:
        hook.remove()
    torch.cuda.synchronize()
    end = time.perf_counter()
    pairs = [("behavior","wave_client"),("wave_client","wave_edge"),("final_client","final_edge"),
             ("final_edge","cloud"),("cloud","minus"),("cloud","plus"),("minus","plus")]
    def collect(selection):
        return {f"{l}->{r}": summary(selection,l,r) for l,r in pairs}
    result = {"scope":"post hoc training-prefix geometry only; actual fixed full-vocabulary one-step probability for deterministic lookup; no SD timing, no native MTP execution or quality/inference conclusion",
              "probability_units":"0..1, multiply by 100 for percentage points",
              "lookup":"longest most recent within the same committed prompt+earlier own answer; no later answer tokens available to lookup",
              "probes":"up to 8 equally spaced action offsets in the first response of each previous training group",
              "interpretation":"wave weights are from the logged update step; final checkpoints applied counterfactually to all fixed histories, with no claim those histories would reoccur under the changed policy",
              "model_config_sha256":digest(a.model/"config.json"),"weight_name":checkpoint["weight_name"],
              "snapshots_sha256":digest(a.snapshots),"rollouts_sha256":digest(a.rollouts),"script_sha256":digest(Path(__file__)),
              "numeric_checks":check,"load_seconds":loaded-started,"diagnostic_seconds":end-loaded,
              "all":collect(rows),"by_step_region":{}, "by_group":{}, "prefix_rows":rows}
    for g in groups:
        selection=[r for r in rows if r["id"]==g["id"]]
        result["by_group"][g["id"]] = collect(selection)
    for step in range(2):
        for e in range(2):
            subset=[r for r in rows if r["step"]==step and r["region"]==e]
            result["by_step_region"][f"step{step}_region{e}"] = collect(subset)
    with a.out.open("x") as out:
        json.dump(result,out,ensure_ascii=False,indent=2)
        out.write("\n")
    print(json.dumps({"n":len(rows),"checks":check,"all":result["all"],
                      "load_s":loaded-started,"diagnostic_s":end-loaded},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--snapshots",type=Path)
    parser.add_argument("--rollouts",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif all((args.model,args.snapshots,args.rollouts,args.out)):
        run(args)
    else:
        parser.error("model, snapshots, rollouts and out are required")
