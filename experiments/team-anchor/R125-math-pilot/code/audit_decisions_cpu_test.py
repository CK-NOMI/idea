"""CPU-only counterexamples for a frozen SD action with holdout divergence."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from audit_decisions import audit
from bench import ARMS
from score_pilot import checksum, lines, read_json


def save(path,items):
    path.write_text("".join(json.dumps(i)+"\n" for i in items))


def make_fixture(root):
    docs=[dict(id=f"{s}-{n}",client=n,region=n,split=s,question="One?",answer="1")
          for s in ("cal","test") for n in range(2)]
    data=root/"data.jsonl"
    save(data,docs)
    versions=["cloud","minus","plus"]
    for split in ("cal","test"):
        for arm in ("ar","mtp1"):
            folder=root/(split+"-"+arm)
            folder.mkdir()
            cfg=dict(generation_config="vllm",max_model_len=32,max_num_seqs=4,enable_prefix_caching=False,
                     enforce_eager=False,dtype="bfloat16",gpu_memory_utilization=.7,seed=1)
            if arm!="ar":
                cfg["speculative_config"]=ARMS[arm]
            m=dict(config=cfg,environment=dict(gpu="fixture",cuda="0",vllm="0",torch="0",transformers="0",capability=[0,0],bf16=True),
                   base_weight_sha256="0"*64,snapshot_file_sha256="1"*64,source_sha256="2"*64,
                   input_sha256=checksum(data.read_bytes()),arm=arm,versions=versions,
                   args=dict(group_size="4",max_new="16",split=split,modes="greedy,sample",greedy_trace="False"))
            save(folder/"manifest.json",[m])
            save(folder/"run_summary.json",[{"arm_activity_pass":True}])
            rows=[]
            for vi,v in enumerate(versions):
                for d in (doc for doc in docs if doc["split"]==split):
                    for mode in ("greedy","sample"):
                        n=4 if mode=="sample" else 1
                        an=[dict(token_ids=[1,3],seed=i,finish_reason="stop",stop_reason=None,text="#### 1",correct=1) for i in range(n)]
                        # The original rule still ranks this fast qualified decoder. The extra cloud-vs-AR guard does not.
                        if v=="cloud" and arm=="mtp1" and mode=="sample" and split=="cal" and d["client"]==1:
                            an[0].update(token_ids=[1,8],text="#### 9",correct=0)
                        c=None if arm=="ar" else dict(num_drafts=1,num_draft_tokens=3,num_accepted_tokens=[1,3,2][vi])
                        rows.append(dict(version=v,arm=arm,id=d["id"],repeat=0,mode=mode,seconds=10 if arm=="ar" else [8,6,7][vi],
                                         answers=an,prompt_ids=[4,d["client"]],group_size=n,split=split,region=d["region"],client=d["client"],
                                         spec_counters=c,timing_eligible=True))
            save(folder/"bench_runs.jsonl",rows)
    return data


def test(root):
    data=make_fixture(root)
    lock=root/"lock.json"
    shared=[sys.executable,str(Path(__file__).with_name("score_pilot.py")),"--runs",str(root),"--data",str(data),
            "--arms","ar,mtp1","--repeats","1"]
    subprocess.run(shared+["--screen-cal-arms","--out",str(lock)],check=True)
    frozen=read_json(lock)
    assert frozen["selection"]["reference"]==["cloud","mtp1"] and frozen["selection"]["verifier_choice"]==["minus","mtp1"]
    assert frozen["supplemental_cloud_ar_quality_screen_selection"]["reference"]==["cloud","ar"]
    fp=checksum(lock.read_bytes())
    source=root/"test-mtp1"/"bench_runs.jsonl"
    def set_error(v,token_error):
        raw=list(lines(source))
        for row in raw:
            if (row["version"],row["id"],row["mode"])==(v,"test-0","greedy"):
                if token_error:
                    row["answers"][0].update(token_ids=[1,9],text="#### 9",correct=0)
                else:
                    row["answers"][0]["stop_reason"]="changed-stop"
        save(source,raw)
    set_error("plus",True)
    strict=subprocess.run(shared+["--lock",str(lock),"--out",str(root/"strict.json")],capture_output=True)
    assert strict.returncode!=0 and b"nonmatching greedy canary" in strict.stderr
    out=audit([root],data,lock,[])
    by=out["by_version_and_arm"]
    assert by["plus/mtp1"]["greedy_matched"]==1 and by["plus/mtp1"]["greedy_errors"][0]["ar_token"]==3
    assert by["plus/mtp1"]["greedy_errors"][0]["candidate_token"]==9 and by["plus/mtp1"]["full_split_metrics"]["pass_at_1"]==1
    assert not out["all_calibration_admitted_cells_pass_implementation"] and out["verifier_comparison_clears_empirical_quality_and_implementation"]
    set_error("minus",False)
    out=audit([root],data,lock,[])
    assert out["frozen_action_status"]["reference"]["implementation_eligible"] and not out["frozen_action_status"]["verifier_choice"]["implementation_eligible"]
    assert not out["verifier_comparison_clears_empirical_quality_and_implementation"]
    err=out["by_version_and_arm"]["minus/mtp1"]["greedy_errors"][0]
    assert err["first_different_generated_token_index_zero_based"] is None and err["ar_finish"]!=err["candidate_finish"]
    set_error("cloud",True)
    out=audit([root],data,lock,[])
    assert not out["frozen_action_status"]["reference"]["implementation_eligible"] and out["technical_ar_control_predeclared_at_calibration"]["eligible_comparison_vs_ordinary_ar"]
    assert not out["g5_end_to_end_claim_established_by_this_audit"] and checksum(lock.read_bytes())==fp
    assert out["frozen_selection"]==frozen["selection"] and not out["technical_ar_control_is_formal_reselection"]
    return {"scope":"synthetic CPU only","passed":["original fastest-qualified reference differs from extra cloud AR quality guard",
             "unselected held-out failure invalidates strict grid; retained selected cells remain visible",
             "locked verifier fails same-token stop mismatch independently of locked reference",
             "reference invalid but separately frozen ordinary AR technical control survives",
             "first token index and both IDs; sampled accuracy/time still observable; no G5 or reselection",
             "original calibration lock hash unchanged"]}


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as td:
        print(json.dumps(test(Path(td)),indent=2))
