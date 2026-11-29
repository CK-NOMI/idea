"""Audit causal streaming-counter redundancy and a held-question tail diagnostic."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median
import random

DEADLINES=(.10,.25,.40)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def counts(row, cutoff):
    seen=set()
    done=set()
    token=[0]*4
    lo=hi=expected_drafts=0
    actual=[0,0,0]
    events=Counter()
    tail=[]
    running=waiting=0
    last_s=0.
    for frame in row["events"]:
        ts=frame["arrival_s"]
        if ts<last_s:
            raise ValueError("Frontend messages out of time order")
        if ts>cutoff:
            break
        last_s=ts
        if frame.get("running") is not None:
            running=frame["running"]
        if frame.get("waiting") is not None:
            waiting=frame["waiting"]
        a,b,c=frame["spec"]
        actual=[i+j for i,j in zip(actual,(a,b,c))]
        live=0
        lower=upper=scheduled=0
        for i,ids,finish in frame["stream"]:
            if i in done or len(ids)>2:
                raise ValueError("Unexpected MTP1 output framing")
            n=len(ids)
            live+=n
            token[i]+=n
            if n:
                lower+=max(n-1,0)
                upper+=max(n-1,0)+(finish is not None and n==1 and i in seen)
                scheduled+=i in seen
                seen.add(i)
            if finish is not None:
                done.add(i)
        if not lower<=c<=upper:
            # Retain failures. This assumption is required for the conditional bound.
            events["accepted_outside_interval"]+=1
        events["messages"]+=1
        events["no_delta_messages"]+=not live
        events["messages_with_ambiguous_terminal"]+=upper!=lower
        events["messages_native_draft_differs_from_progress_opportunities"]+=a!=scheduled or b!=scheduled
        lo+=lower
        hi+=upper
        expected_drafts+=scheduled
        tail.append((ts,live))
    return {"accepted_lower":lo,"accepted_upper":hi,"drafts_if_every_noninitial_event_drafts":expected_drafts,
            "native":actual,"events_checked":dict(events),"tokens_by_stream":token,
            "finished_count":len(done),"started_count":len(seen),"last_s":last_s,
            "last_running":running,"last_waiting":waiting,
            "recent_tokens":sum(n for t,n in tail if t>=cutoff-.04),"recent_events":sum(t>=cutoff-.04 for t,_ in tail),
            "emitted_steps":sum(n>0 for _,n in tail)}


def eligible(run, data, expected_arm):
    mani=json.loads((run/"manifest.json").read_text())
    if mani["arm"]!=expected_arm or mani["data_sha256"]!=digest(data):
        raise ValueError("Wrong pinned input")
    path=run/"groups.jsonl"
    rows=read_jsonl(path)
    docs={r["id"]:r for r in read_jsonl(data)}
    if len(rows)!=len(docs) or {r["id"] for r in rows}!=set(docs):
        raise ValueError("Wrong coverage, missing or repeated question")
    for r in rows:
        if r["arm"]!=expected_arm or r["group_s"]<=0 or r["repeat"]!=0 or r["cohort"]!=docs[r["id"]]["cohort"]:
            raise ValueError("Invalid group metadata")
        per_request=[[] for _ in range(4)]
        for evt in r["events"]:
            for i,ids,_ in evt["stream"]:
                per_request[i].extend(ids)
        if per_request!=[x["token_ids"] for x in r["answers"]]:
            raise ValueError("Inconsistent committed output")
        if [sum(e["spec"][k] for e in r["events"]) for k in range(3)]!=r["spec_total"]:
            raise ValueError("Inconsistent counters")
    return rows,mani


def diagnostic(rows,views,tau):
    import numpy as np
    v=[views[r["id"]] for r in rows]
    weak=[]
    strong=[]
    extra=[]
    for r,x in zip(rows,v):
        t=sorted(x["tokens_by_stream"])
        d,b,a=x["native"]
        w=[len(r["input_ids"]),x["finished_count"],x["started_count"],*t]
        s=w+[x["last_s"],x["last_running"],x["last_waiting"],x["recent_tokens"],x["recent_events"],x["emitted_steps"],x["accepted_lower"],
             x["accepted_upper"],x["drafts_if_every_noninitial_event_drafts"]]
        weak.append(w)
        strong.append(s)
        # Add only residual native fields. Adding duplicate predictors changes the ridge prior.
        extra.append([a-x["accepted_lower"],d-x["drafts_if_every_noninitial_event_drafts"],
                      b-x["drafts_if_every_noninitial_event_drafts"]])
    y=np.array([max(0.,r["group_s"]-tau) for r in rows])
    folds=np.array([r["cohort"] for r in rows])
    def predict(train_x,train_y,test_x):
        center=train_x.mean(axis=0)
        scale=train_x.std(axis=0)
        use=scale>1e-10
        A=(train_x[:,use]-center[use])/scale[use]
        B=(test_x[:,use]-center[use])/scale[use]
        intercept=train_y.mean()
        b=np.linalg.solve(A.T@A+4*np.eye(A.shape[1]),A.T@(train_y-intercept))
        return np.maximum(0.,intercept+B@b)
    results={}
    fitted={}
    for name,x in (("weak_progress",weak),("strong_progress",strong),
                   ("strong_plus_native_residuals",[v+s for v,s in zip(strong,extra)]),
                   ("weak_plus_native_residuals_sensitivity",[v+s for v,s in zip(weak,extra)])):
        x=np.array(x)
        yhat=np.zeros_like(y)
        for fold in sorted(set(folds)):
            train=folds!=fold
            yhat[~train]=predict(x[train],y[train],x[~train])
        yhat=np.where(np.array([x["finished_count"]==4 for x in v]),0.,yhat)
        ae=np.abs(yhat-y)
        fitted[name]=ae
        results[name]={"MAE_s":float(ae.mean()),"predicted_s":{r["id"]:float(u) for r,u in zip(rows,yhat)}}
    delta=fitted["strong_progress"]-fitted["strong_plus_native_residuals"]
    rng=random.Random(6701)
    strata=[[i for i,r in enumerate(rows) if r["client"]==c] for c in range(4)]
    boot=sorted(mean(delta[rng.choice(xs)] for xs in strata for _ in xs) for _ in range(2000))
    results["strong_minus_native_mae_s"]={"observed":float(delta.mean()),"paired_within_client_95":[float(boot[49]),float(boot[1949])]}
    weak_delta=fitted["weak_progress"]-fitted["weak_plus_native_residuals_sensitivity"]
    weak_boot=sorted(mean(weak_delta[rng.choice(xs)] for xs in strata for _ in xs) for _ in range(2000))
    results["weak_minus_native_mae_s_sensitivity"]={"observed":float(weak_delta.mean()),"paired_within_client_95":[float(weak_boot[49]),float(weak_boot[1949])],
           "note":"Added after inspecting the primary comparison because the simpler ordinary progress model scored better. Exploratory."}
    results["scope"]="Fixed-capacity leave-cohort-out ridge. Target is remaining local generation wall time, not formal synchronization regret. Repeated questions not split across folds. Descriptive bootstrap conditional on fitted predictions/single GPU."
    return results


def summarize(rows,tau):
    info={r["id"]:counts(r,tau) for r in rows}
    grouped=Counter()
    mismatches=[]
    for r in rows:
        d=info[r["id"]]
        a,b,c=d["native"]
        grouped["groups_at_deadline"]+=1
        grouped["groups_already_finished"]+=r["group_s"]<=tau
        grouped["groups_active_unfinished"]+=d["finished_count"]<4
        grouped["groups_with_accepted_tokens_so_far"]+=c>0
        grouped["groups_with_certified_accepted_count"]+=d["accepted_lower"]==d["accepted_upper"]==c and d["events_checked"].get("accepted_outside_interval",0)==0
        guess=d["drafts_if_every_noninitial_event_drafts"]
        exact=(a,b,c)==(guess,guess,d["accepted_lower"])
        grouped["groups_with_empirically_exact_all_counters"]+=exact
        if not exact:
            mismatches.append(r)
        grouped.update(d["events_checked"])
    ambiguous=[r for r in rows if info[r["id"]]["accepted_lower"]!=info[r["id"]]["accepted_upper"] or info[r["id"]]["events_checked"].get("accepted_outside_interval",0)]
    # only valid for hypothetical action cost gap bounded by residual generation
    gap=sum(max(0.,r["group_s"]-tau) for r in ambiguous)
    total=sum(r["group_s"] for r in rows)
    mismatch_gap=sum(max(0.,r["group_s"]-tau) for r in mismatches)
    return {"deadline_s":tau,"counts":dict(grouped),"per_group":info,
            "perfect_label_revelation_on_ambiguous_only_s":gap,
            "hypothetical_upper_fraction_if_action_gap_only_residual_generation":gap/total,
            "mean_action_gap_on_ambiguous_needed_for_15pct_of_same_local_total_s":.15*total/len(ambiguous) if ambiguous else None,
            "accepted_oracle_scope":"Free perfect hindsight on potentially ambiguous accepted-count groups. Only a local proxy if each possible action gap is bounded by remaining local generation and the denominator uses this same serial sum.",
            "causal_imputation_audit":{"rule":"D and B predict one after each first delta; A predicts the committed-stream lower bound. No native counters used at inference.",
                "actual_mismatch_group_ids":[r["id"] for r in mismatches],
                "sum_residual_local_generation_on_actual_mismatches_s":mismatch_gap,
                "hypothetical_gain_fraction_upper_if_action_gap_only_residual_local_generation":mismatch_gap/total,
                "scope":"A finite-sample replacement sensitivity. Requires actual paired action gap for an end-to-end bound. If native S equals the imputation, any enhanced policy can be mimicked at this point."},
            "forecast":diagnostic(rows,info,tau)}


def self_test():
    make=lambda ticks:{"events":[{"arrival_s":.01*n,"stream":x,"spec":sp} for n,(x,sp) in enumerate(ticks,1)]}
    t=make([([[0,[1],None]],[0,0,0]),([[0,[2,3],None]],[1,1,1]),
            ([[0,[4],"stop"]],[1,1,1])])
    a=counts(t,.025)
    assert a["accepted_lower"]==a["accepted_upper"]==1 and a["native"]==[1,1,1]
    b=counts(t,.04)
    assert b["accepted_lower"]==1 and b["accepted_upper"]==2 and b["native"]==[2,2,2]
    assert not b["events_checked"].get("accepted_outside_interval")
    t=make([([[0,[1],"stop"]],[0,0,1])])
    assert counts(t,.1)["events_checked"]["accepted_outside_interval"]==1
    print("PASS causal cutoff, committed-step recovery, terminal uncertainty and failed-contract alarm.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("mtp","ar","data","out"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: return self_test()
    if not all((args.data,args.mtp,args.ar,args.out)): p.error("diagnostic requires both arms, cohort and output")
    mtp,mm=eligible(args.mtp,args.data,"mtp1")
    ar,am=eligible(args.ar,args.data,"ar")
    if mm["installed"]!=am["installed"] or mm["archive_sha256"]!=am["archive_sha256"]:
        raise ValueError("Different installed formal checkpoint")
    totals=Counter()
    for r in mtp: totals.update(counts(r,float("inf"))["events_checked"])
    result={"source_shas":{"data":digest(args.data),"mtp":digest(args.mtp/"groups.jsonl"),"ar":digest(args.ar/"groups.jsonl")},
            "all_mtp_frames":dict(totals),"rows":[summarize(mtp,t) for t in DEADLINES],
            "control":{name:{"group_median_s":median(r["group_s"] for r in rows),"group_total_s":sum(r["group_s"] for r in rows),
                             "accuracy":mean(a["correct"] for r in rows for a in r["answers"]),
                             "cap_count":sum(a["finish"]=="length" for r in rows for a in r["answers"])}
                for name,rows in (("ar",ar),("mtp1",mtp))},
            "scope":"Authentic on-policy generation telemetry in one frozen normal cloud policy on one sequential GPU. No cross-region task branches or time-to-quality inference."}
    with args.out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
