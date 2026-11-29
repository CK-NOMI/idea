"""Exercise the score and timing-only Oracle on isolated synthetic bench files."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from bench import ARMS
from optimistic_oracle import compute, ingest
from score_pilot import checksum


def dump(path,obj):
    path.write_text(json.dumps(obj)+"\n")


def dump_lines(path,rows):
    path.write_text("".join(json.dumps(x)+"\n" for x in rows))


def exercise(root):
    docs = [dict(id=f"{split}-{i}",split=split,client=i,region=i,answer="1",question="One?")
            for split in ("cal","test") for i in range(2)]
    data = root/"data.jsonl"
    dump_lines(data,docs)
    vs,arms,reps=["cloud","minus"],["ar","mtp1"],2
    for split in ("cal","test"):
        for arm in arms:
            run=root/(split+"-"+arm)
            run.mkdir()
            cfg=dict(generation_config="vllm",max_model_len=32,max_num_seqs=4,enable_prefix_caching=False,
                     enforce_eager=False,dtype="bfloat16",gpu_memory_utilization=.7,seed=1)
            if arm!="ar":
                cfg["speculative_config"]=ARMS[arm]
            m=dict(config=cfg,environment=dict(gpu="fixture",cuda="0",vllm="0",torch="0",transformers="0",capability=[0,0],bf16=True),
                   base_weight_sha256="0"*64,snapshot_file_sha256="1"*64,source_sha256="2"*64,
                   input_sha256=checksum(data.read_bytes()),arm=arm,versions=vs,
                   args=dict(group_size="4",max_new="16",split=split,modes="greedy,sample",greedy_trace="False"))
            dump(run/"manifest.json",m)
            dump(run/"run_summary.json",{"arm_activity_pass":True})
            rows=[]
            for v in vs:
                for i,d in enumerate(x for x in docs if x["split"]==split):
                    for mode,r in [("greedy",0),("sample",0),("sample",1)]:
                        n=4 if mode=="sample" else 1
                        right=arm=="ar"
                        ans=[dict(token_ids=[12 if right else 18],seed=10+r*4+j,
                                  finish_reason="stop",stop_reason=None,text="#### "+("1" if right else "0"),
                                  correct=int(right)) for j in range(n)]
                        # AR=10. MTP savings require switching update per question/rep.
                        t = 10 if right else (([4,9] if i==0 else [18,17]) if v=="cloud" else
                                              ([13,5] if i==0 else [6,13]))[r]
                        c=None if right else dict(num_drafts=2,num_draft_tokens=3,num_accepted_tokens=1)
                        rows.append(dict(version=v,arm=arm,id=d["id"],repeat=r,mode=mode,seconds=t,
                                    answers=ans,prompt_ids=[2,i],group_size=n,split=split,
                                    region=i,client=i,spec_counters=c,timing_eligible=True))
            dump_lines(run/"bench_runs.jsonl",rows)
    code=Path(__file__).with_name("score_pilot.py")
    shared=[sys.executable,str(code),"--runs",str(root),"--data",str(data),
            "--arms",",".join(arms),"--versions",",".join(vs),"--repeats",str(reps)]
    lock_path,score_path=root/"lock.json",root/"score.json"
    subprocess.run(shared+["--screen-cal-arms","--out",str(lock_path)],check=True)
    lock=json.loads(lock_path.read_text())
    assert lock["arms"]==["ar"] and lock["requested_arms"]==arms
    assert "nonmatching greedy" in lock["calibration_decoder_screen"]["mtp1"]["reason"]
    assert lock["selection"]["reference"]==["cloud","ar"] and not lock["selection"]["sd_intervention_observed"]
    subprocess.run(shared+["--lock",str(lock_path),"--out",str(score_path)],check=True)
    scored=json.loads(score_path.read_text())
    assert scored["verifier_group_window_savings_vs_reference"] is None and scored["end_to_end"] is None
    assert scored["selection"]==lock["selection"] and scored["lock_sha256"]==checksum(lock_path.read_bytes())
    ds,ts,meta=ingest([root],data,"cal",vs,arms,reps,[])
    assert meta["unfiltered_canary_diagnostics"]["cloud/mtp1"]["greedy_mismatched"]==2
    # An independently measured shared 10s and ordinary-only 2s are synthetic here.
    ledger=dict(scope="one_serial_cycle",overlap_removed=True,unit="seconds",n_group_calls=2,evidence="test fixture",
                common_critical_elapsed_s=10.,baseline_other_s=2.)
    report=compute(ds,ts,vs,arms,reps,("cloud","ar"),ledger)
    t=report["complete_actions_observed_runtime"]
    assert (t["fixed_one_action_s"],t["per_question_s"],t["per_question_repeat_s"])==(18.5,16,12.5)
    bounds=report["all_planned_actions_savings_upper_bounds"]["specified"]
    assert bounds["reference_generation_s"]==20 and bounds["conditional_one_serial_cycle_fraction_saved"]["per_question_repeat_s"]==1-22.5/32
    assert report["complete_finite_menu"] and report["measured_closed_loop_time_to_quality"] is None
    assert report["all_planned_actions_savings_upper_bounds"]["slowest_declared_cloud_engine_conservative_denominator"]["reference_generation_s"]==24
    assert report["fixed_decoder_aggregation_only"]["ar"]["vs_same_ordinary_cloud"]["generation_fraction_saved"]["fixed_one_action_s"]==0
    sparse = {k:v for k,v in ts.items() if k[1]=="ar"}
    partial=compute(ds,sparse,vs,arms,reps,("cloud","ar"),None)
    assert not partial["complete_finite_menu"] and partial["complete_actions_only_savings"]["specified"]["generation_fraction_saved"]["per_question_repeat_s"]==0
    assert partial["all_planned_actions_savings_upper_bounds"]["specified"]["generation_fraction_saved"]["per_question_repeat_s"]==1
    assert partial["all_planned_actions_savings_upper_bounds"]["slowest_declared_cloud_engine_conservative_denominator"] is None
    assert partial["all_planned_actions_savings_upper_bounds"]["specified"]["conditional_one_serial_cycle_fraction_saved"] is None
    partial_ref=compute(ds,{k:v for k,v in ts.items() if not (k[0]=="cloud" and k[1]=="ar" and k[3]==1)},vs,arms,reps,("cloud","ar"),None)
    assert partial_ref["all_planned_actions_savings_upper_bounds"]["specified"] is None
    # A missing summary does not make present complete group times disappear from the privileged bound.
    (root/"cal-mtp1"/"run_summary.json").unlink()
    ds2,ts2,meta2=ingest([root],data,"cal",vs,arms,reps,[])
    assert ts2==ts and any(row["arm_activity_pass"] is None for row in meta2["sources"])
    # Deliberately duplicate a group.
    path=root/"cal-mtp1"/"bench_runs.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(json.loads(path.read_text().splitlines()[1]))+"\n")
    try:
        ingest([root],data,"cal",vs,arms,reps,[])
    except ValueError as exc:
        assert "duplicate measured group" in str(exc)
    else:
        raise AssertionError("duplicate timing accepted")
    return {"scope":"synthetic CPU only","checks":["independent cal canary excludes all SD; AR locked",
       "no holdout reselection; unobserved verifier effect reported null","quality-failing SD retained by optimistic timing bound",
       "four-answer wall clocks; per-repeat hindsight; common cost with baseline-only exposure",
       "fixed-decoder aggregation-only contrast; conservative denominator","missing actions get only a zero-second mathematical floor",
       "missing reference or ledger gives null","interrupted run retained with explicit status","duplicate groups rejected"]}


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as temp:
        print(json.dumps(exercise(Path(temp)), indent=2))
