"""Optional small pretrained CPU generation and safetensors export integrity smoke."""
import argparse
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file,load_file
from transformers import AutoTokenizer,AutoModelForCausalLM

from train_pilot import WEIGHT,export_snapshot,run_group,self_test


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",required=True,type=Path,help="Local SmolLM2-135M base CPU fixture")
    args=parser.parse_args()
    with contextlib.redirect_stdout(io.StringIO()) as cap:
        self_test()
    result={"cpu_unit_tests":cap.getvalue().strip()}
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        root=Path(tmp); base=root/"base"; base.mkdir()
        original=torch.tensor([.1,1.5,-.2],dtype=torch.bfloat16)
        fresh=original+.25
        auxiliary=torch.arange(9,dtype=torch.float32).reshape(3,3).to(torch.bfloat16)
        shard="model.safetensors"
        tensors={WEIGHT:original,"mtp.layers.0.weight":auxiliary}
        save_file(tensors,str(base/shard))
        (base/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{k:shard for k in tensors}}))
        torch.save({"weight_name":WEIGHT,"weights":{"example":fresh}},root/"snapshots.pt")
        with contextlib.redirect_stdout(io.StringIO()):
            export_snapshot(base,root/"snapshots.pt","example",root/"export")
        out=load_file(str(root/"export"/shard))
        assert torch.equal(out[WEIGHT],fresh)
        assert torch.equal(out["mtp.layers.0.weight"],auxiliary)
        assert torch.equal(load_file(str(base/shard))[WEIGHT],original)
        result["shard_export"]={"patched_target":True,"retained_mtp":True,"retained_source":True}
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.float32,
                                              attn_implementation="eager").eval().requires_grad_(False)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    tokenizer.chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}\n"
    norm=model.get_parameter("model.norm.weight"); norm.requires_grad_(True)
    buf=io.StringIO()
    doc={"id":"cpu-smoke","question":"What is 2+2?","answer":"4","region":0,"client":0}
    record=run_group(model,tokenizer,norm,doc,61903,"cpu",3,2,buf,0,"base")
    samples=json.loads(buf.getvalue())
    assert len(samples["responses"])==2
    result["non_qwen_cpu_generation_smoke"]={"model":"SmolLM2-135M local pretrained, CPU FP32",
        "purpose":"pipeline I/O and EOS accounting only","requested_group":2,"observed_group":len(samples["responses"]),
        "rewards":record["rewards"],"lengths":[len(item["tokens"]) for item in samples["responses"]],
        "device":"cpu","torch":str(torch.__version__),"passed":True}
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
