"""Report fixed calibration decisions on the held-out set even when greedy checks fail."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
from statistics import mean

from bench_greedy_audit import first_difference
from math_data import grade
from optimistic_oracle import ingest
from score_pilot import checksum, lines, permitted, read_json, require


def mismatch(doc, ar, other):
    left,right=ar["token_ids"],other["token_ids"]
    i=first_difference(left,right)
    finish=ar["finish_reason"]!=other["finish_reason"] or ar["stop_reason"]!=other["stop_reason"]
    if i is None and not finish:
        return None
    return {"doc":doc,"first_different_generated_token_index_zero_based":i,
            "ar_token":left[i] if i is not None and i<len(left) else None,
            "candidate_token":right[i] if i is not None and i<len(right) else None,
            "ar_length":len(left),"candidate_length":len(right),
            "ar_finish":[ar["finish_reason"],ar["stop_reason"]],"candidate_finish":[other["finish_reason"],other["stop_reason"]],
            "ar_answer_correct":ar["correct"],"candidate_answer_correct":other["correct"]}


def audit(roots,data,lockfile,equivalent_sources):
    lock=read_json(lockfile)
    require(lock["stage"]=="cal" and checksum(data.read_bytes())==lock["data_sha256"],"frozen calibration lock/data required")
    versions,arms,reps=lock["versions"],lock.get("requested_arms",lock["arms"]),lock["repeats"]
    docs,times,meta=ingest(roots,data,"test",versions,arms,reps,equivalent_sources)
    require(not set(docs).intersection(lock["docs"]),"calibration/holdout overlap")
    # The older scorer serializes max_new as a string. Check every field of its stored profile.
    held=meta["profile"]
    flat={**held,**held["environment"],"max_new":str(held["max_new"])}
    require(all(flat.get(k)==val for k,val in lock["profile"].items()),"incompatible with calibration profile")
    evidence={(e["bench_runs_sha256"],e["manifest_sha256"]) for e in meta["sources"]}
    groups,canaries={},{}
    count_errors=defaultdict(list)
    found=set()
    for path in sorted({p.resolve() for root in roots for p in root.rglob("bench_runs.jsonl")}):
        manifest=path.with_name("manifest.json")
        m=read_json(manifest)
        if m["args"]["split"]!="test" or m["arm"] not in arms or not set(m["versions"]).intersection(versions):
            continue
        if str(m["args"].get("greedy_trace",False)).lower()=="true" or "sample" not in m["args"]["modes"].split(","):
            continue
        h=(checksum(path.read_bytes()),checksum(manifest.read_bytes()))
        require(h in evidence,"measurement changed between identity and quality checks")
        found.add(h)
        for row in lines(path):
            if row["version"] not in versions or not row.get("timing_eligible",True):
                continue
            v,a,d,r=row["version"],row["arm"],row["id"],row["repeat"]
            an=row["answers"]
            require(all(o["correct"]==grade(o["text"],docs[d]["answer"]) for o in an),"answer regrade disagrees with recorded grade")
            if row["mode"]=="greedy":
                require(len(an)==row["group_size"]==1 and an[0]["finish_reason"] in ("stop","length") and an[0]["token_ids"],"invalid greedy answer")
                canaries[v,a,d]=an[0]
                continue
            require(times[v,a,d,r]==row["seconds"],"timings changed between checks")
            counts=row["spec_counters"] or {}
            keys=("num_drafts","num_draft_tokens","num_accepted_tokens")
            valid=all(type(counts.get(k)) is int and counts[k]>=0 for k in keys)
            if valid:
                nd,np,na=(counts[k] for k in keys)
                valid=na<=np and (np==0 or nd>0)
            if (a!="ar" and not valid) or (a=="ar" and counts and (not valid or any(counts[k] for k in keys))):
                count_errors[v,a].append([d,r])
            groups[v,a,d,r]=(sum(o["correct"] for o in an),sum(o["finish_reason"]=="length" for o in an))
    require(found==evidence,"measurement file disappeared between checks")
    results={}
    for v,a in itertools.product(versions,arms):
        tag=v+"/"+a
        diag=meta["unfiltered_canary_diagnostics"][tag]
        missing=[]
        errors=[]
        for d in docs:
            left=canaries.get((v,"ar",d))
            right=canaries.get((v,a,d))
            if left is None or right is None:
                missing.append(d)
            else:
                e=mismatch(d,left,right)
                if e is not None:
                    errors.append(e)
        require(len(errors)==diag["greedy_mismatched"] and len(missing)==diag["greedy_unpaired"],"inconsistent greedy audit")
        coverage=[(d,r) for d in docs for r in range(reps) if (v,a,d,r) in groups]
        complete=len(coverage)==len(docs)*reps
        sample_s=sum(times[v,a,d,r] for d,r in coverage)
        raw_correct=sum(groups[v,a,d,r][0] for d,r in coverage)
        raw_cap=sum(groups[v,a,d,r][1] for d,r in coverage)
        total_answers=4*len(coverage)
        quality=None
        if complete:
            rates={d:mean(groups[v,a,d,r][0]/4 for r in range(reps)) for d in docs}
            quality={"pass_at_1":mean(rates.values()),
                     "region_accuracy":{str(e):mean(rates[d] for d in docs if docs[d]["region"]==e)
                                       for e in sorted({x["region"] for x in docs.values()})},
                     "group_seconds_sum_of_repeat_means":sample_s/reps,"cap_rate":raw_cap/total_answers}
        implementation_ok=(a in lock["arms"] and not errors and not missing and complete
                           and diag["run_activity_statuses"]==["True"] and not count_errors[v,a])
        results[tag]={**diag,"greedy_errors":errors,"unpaired_greedy_docs":missing,"sample_groups_observed":len(coverage),
                      "sample_groups_expected":len(docs)*reps,"sample_answers_observed":total_answers,
                      "sample_correct_answers":raw_correct,"sample_wrong_answers":total_answers-raw_correct,
                      "sum_observed_group_wall_s_all_repeats":sample_s if coverage else None,
                      "full_split_metrics":quality,"invalid_sample_counter_cells":count_errors[v,a],
                      "in_independently_admitted_arm_menu":a in lock["arms"],"heldout_implementation_eligible":implementation_ok}
    selection=lock["selection"]
    reference="/".join(selection["reference"])
    ar="cloud/ar"
    def quality_vs(candidate,against):
        x,y=results[candidate]["full_split_metrics"],results[against]["full_split_metrics"]
        return permitted(x,y) if x is not None and y is not None else None
    for tag,cell in results.items():
        def numerical_contrast(against):
            own=cell["full_split_metrics"]
            other=results[against]["full_split_metrics"]
            if own is None or other is None:
                return None
            seconds=own["group_seconds_sum_of_repeat_means"]-other["group_seconds_sum_of_repeat_means"]
            return {"pass_at_1_difference":own["pass_at_1"]-other["pass_at_1"],
                    "region_accuracy_difference":{e:q-other["region_accuracy"][e] for e,q in own["region_accuracy"].items()},
                    "generation_window_seconds_difference":seconds,
                    "generation_fraction_saved":-seconds/other["group_seconds_sum_of_repeat_means"]}
        cell["descriptive_contrasts"]={"vs_locked_reference":numerical_contrast(reference),
                                       "vs_ordinary_cloud_ar":numerical_contrast(ar)}
    def fixed(pair):
        if pair is None:
            return None
        key="/".join(pair)
        own=results[key]
        ok=own["heldout_implementation_eligible"]
        same_ar=quality_vs(key,ar)
        ref_q=quality_vs(key,reference)
        feasible_vs_ar=(ok and results[ar]["heldout_implementation_eligible"] and same_ar is True)
        feasible_vs_ref=(ok and results[reference]["heldout_implementation_eligible"] and ref_q is True)
        return {"frozen_pair":pair,"implementation_eligible":ok,
                "empirical_overall_and_each_region_no_drop_vs_cloud_ar":same_ar,
                "empirical_overall_and_each_region_no_drop_vs_locked_reference":ref_q,
                "eligible_comparison_vs_ordinary_ar":feasible_vs_ar,
                "eligible_comparison_vs_locked_reference":feasible_vs_ref,
                "full_split_metrics":own["full_split_metrics"]}
    labels=("reference","timing_feedback","verifier_choice","verifier_feedback_off","verifier_feedback_off_same_deployed_engine")
    actions={k:fixed(selection.get(k)) for k in labels}
    observed=selection["sd_intervention_observed"]
    both=(observed and actions["verifier_choice"]["eligible_comparison_vs_locked_reference"]
          and actions["reference"]["eligible_comparison_vs_ordinary_ar"]
          and actions["verifier_choice"]["eligible_comparison_vs_ordinary_ar"])
    ar_control=fixed(selection.get("technical_ar_control"))
    if ar_control is not None:
        require(ar_control["frozen_pair"]==["cloud","ar"],"technical control not frozen as ordinary cloud/AR")
    supplemental=lock.get("supplemental_cloud_ar_quality_screen_selection")
    return {"stage":"fixed_decision_holdout_audit","lock_sha256":checksum(lockfile.read_bytes()),
            "dataset_sha256":meta["dataset_sha256"],"docs":list(docs),"profile":held,"sources":meta["sources"],
            "frozen_selection":selection,"frozen_action_status":actions,
            "technical_ar_control_predeclared_at_calibration":ar_control,
            "technical_ar_control_is_formal_reselection":False,
            "supplemental_cloud_ar_quality_screen_fixed_actions":{k:fixed(supplemental[k]) for k in labels} if supplemental else None,
            "by_version_and_arm":results,
            "all_calibration_admitted_cells_pass_implementation":
                all(results[v+"/"+a]["heldout_implementation_eligible"] for v,a in itertools.product(versions,lock["arms"])),
            "verifier_comparison_clears_empirical_quality_and_implementation":both,
            "g5_end_to_end_claim_established_by_this_audit":False,
            "scope":"Frozen selection only. Complete four-answer sample wall times and empirical aggregate/regional answer accuracy remain descriptive for failed cells. Unrelated failed controls do not remove other raw observations. AR technical continuation follows its independent control branch and does not repair or replace any frozen decision. Same-version greedy agreement does not establish sampling-law equality or statistical noninferiority. No closed-loop timing or G5 is established here."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",nargs="+",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--equivalent-bench-sources",nargs="*",default=[])
    a=p.parse_args()
    obj=audit(a.runs,a.data,a.lock,a.equivalent_bench_sources)
    with a.out.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")
