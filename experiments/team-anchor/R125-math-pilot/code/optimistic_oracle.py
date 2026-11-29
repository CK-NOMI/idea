"""Optimistic finite-menu bounds using wall time of complete four-answer groups.

Read only the named split. Each candidate is allowed even if its verifier, greedy
canary or quality failed. Missing times are never supplied as measurements.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import mean

from bench import ARMS
from score_pilot import DEFAULT_ARMS, DEFAULT_VERSIONS, checksum, lines, read_json, require


def token_tuple(values):
    require(isinstance(values,list) and values and all(type(t) is int and t>=0 for t in values),
            "invalid token ids")
    return tuple(values)


def run_profile(m):
    cfg, env, args = m["config"], m["environment"], m["args"]
    profile = {k:cfg[k] for k in ("max_model_len","max_num_seqs","enable_prefix_caching",
                                  "enforce_eager","dtype","gpu_memory_utilization","seed","generation_config")}
    profile["environment"] = {k:env[k] for k in ("gpu","cuda","vllm","torch","transformers","capability","bf16")}
    profile.update({k:m[k] for k in ("base_weight_sha256","snapshot_file_sha256")})
    profile.update({k:int(args[k]) for k in ("max_new","group_size")})
    require(profile["group_size"] == profile["max_num_seqs"] == 4, "group resources differ")
    require(all(isinstance(profile[k],str) and len(profile[k]) == 64
                for k in ("base_weight_sha256","snapshot_file_sha256")), "missing weight fingerprints")
    return profile


def ingest(roots, data, split, versions, arms, repeats, equivalent_sources):
    rows_data = list(lines(data))
    require(len({x["id"] for x in rows_data}) == len(rows_data), "duplicate source document ID")
    docs = {x["id"]:x for x in rows_data if x["split"] == split}
    require(docs and repeats>0, "empty split or repeats")
    digest = checksum(data.read_bytes())
    timing, seeds, prompts, greedy, profiles, activity, evidence = {}, {}, {}, {}, set(), {}, []
    sources, declared_arms = set(), set(arms)
    paths = sorted({p.resolve() for root in roots for p in root.rglob("bench_runs.jsonl")})
    for path in paths:
        manifest_path = path.with_name("manifest.json")
        m = read_json(manifest_path)
        arm, args = m["arm"], m["args"]
        selected = set(m["versions"]).intersection(versions)
        if args["split"] != split or arm not in declared_arms or not selected:
            continue
        if str(args.get("greedy_trace",False)).lower()=="true":
            continue
        # An independently instrumented greedy-only job is never a timing source.
        if "sample" not in args["modes"].split(","):
            continue
        require(m["input_sha256"]==digest, "input dataset fingerprint differs")
        require(m["config"].get("speculative_config") == ARMS[arm], f"wrong decoder configuration: {arm}")
        profile = run_profile(m)
        profiles.add(json.dumps(profile,sort_keys=True))
        sources.add(m["source_sha256"])
        summary_path = path.with_name("run_summary.json")
        status = read_json(summary_path)["arm_activity_pass"] if summary_path.exists() else None
        count = 0
        for row in lines(path):
            v = row["version"]
            if v not in selected or not row.get("timing_eligible",True):
                continue
            doc, r, mode = row["id"], row["repeat"], row["mode"]
            require(row["split"]==split and row["arm"]==arm and doc in docs, "row identity differs")
            require((row["client"],row["region"])==(docs[doc]["client"],docs[doc]["region"]), "placement differs")
            prompt = token_tuple(row["prompt_ids"])
            require(prompts.setdefault(doc,prompt)==prompt, "tokenized question differs")
            key = (v,arm,doc,r)
            answers = row["answers"]
            if mode == "greedy":
                require(r==0 and len(answers)==1 and key not in greedy, "duplicate/invalid primary greedy canary")
                greedy[key] = (tuple(answers[0]["token_ids"]),answers[0]["finish_reason"],answers[0]["stop_reason"])
                continue
            require(mode=="sample" and type(r) is int and 0<=r<repeats, "unexpected mode or repeat; select intended run roots")
            require(key not in timing, f"duplicate measured group {key}; select non-overlapping runs")
            require(row["group_size"]==len(answers)==4 and all(
                a["finish_reason"] in ("stop","length") and len(token_tuple(a["token_ids"]))<=profile["max_new"]
                for a in answers),"incomplete four-answer group")
            rng = tuple(a["seed"] for a in answers)
            require(all(type(i) is int for i in rng) and len(set(rng))==4 and
                    seeds.setdefault((doc,r),rng)==rng,"unmatched RNG inputs")
            t = row["seconds"]
            require(type(t) in (float,int) and math.isfinite(t) and t>0,"invalid group wall-clock seconds")
            timing[key] = t
            count += 1
            activity.setdefault((v,arm),set()).add(str(status))
        evidence.append({"run":path.parent.name,"bench_runs_sha256":checksum(path.read_bytes()),
                         "manifest_sha256":checksum(manifest_path.read_bytes()),"instrument_source_sha256":m["source_sha256"],
                         "summary_sha256":checksum(summary_path.read_bytes()) if summary_path.exists() else None,
                         "arm_activity_pass":status,"sample_groups_observed":count})
    require(len(profiles)==1 and timing,"absent timings or mismatched resource/model profiles")
    require(len(sources)==1 or sources==set(equivalent_sources),
            f"bench sources differ; verify identical noninstrumented sample protocol before declaring their hashes equivalent: {sorted(sources)}")
    diagnostics = {}
    for v,arm in itertools.product(versions,arms):
        matched = mismatched = missing = 0
        for doc in docs:
            own,ref = greedy.get((v,arm,doc,0)),greedy.get((v,"ar",doc,0))
            if own is None or ref is None:
                missing += 1
            elif own == ref:
                matched += 1
            else:
                mismatched += 1
        diagnostics[f"{v}/{arm}"] = {"greedy_matched":matched,"greedy_mismatched":mismatched,
            "greedy_unpaired":missing,"run_activity_statuses":sorted(activity.get((v,arm),set()))}
    return docs,timing,{"dataset_sha256":digest,"profile":json.loads(profiles.pop()),"sources":evidence,
                        "unfiltered_canary_diagnostics":diagnostics}


def windows(choices, docs, repeats, time_at):
    # Runtime minima grant varying amounts of hindsight, all on the same question/seed grid.
    costs = {pair:{d:mean(time_at(*pair,d,r) for r in range(repeats)) for d in docs} for pair in choices}
    totals = {pair:sum(costs[pair].values()) for pair in choices}
    best = min(choices,key=totals.get)
    return {"fixed_one_action_s":totals[best],"fixed_one_action_choice":list(best),
            "per_question_s":sum(min(costs[pair][d] for pair in choices) for d in docs),
            "per_question_repeat_s":sum(mean(min(time_at(*pair,d,r) for pair in choices)
                                              for r in range(repeats)) for d in docs)}


def bound_view(raw, ref_total, ledger):
    if ref_total is None:
        return None
    values = {k:1-t/ref_total for k,t in raw.items() if k.endswith("_s")}
    cycles = None
    if ledger:
        c, b = ledger["common_critical_elapsed_s"],ledger["baseline_other_s"]
        cycles = {k:1-(c+t)/(c+b+ref_total) for k,t in raw.items() if k.endswith("_s")}
    return {"reference_generation_s":ref_total,"generation_fraction_saved":values,
            "conditional_one_serial_cycle_fraction_saved":cycles,
            "relaxed_cycle_upper_bound_below_15pct":cycles["per_question_repeat_s"]<.15 if cycles else None}


def compute(docs, timing, versions, arms, repeats, reference, ledger):
    pairs = list(itertools.product(versions,arms))
    require(reference in pairs and ("cloud","ar") in pairs,"invalid reference or cloud/AR missing")
    if ledger:
        require(ledger["scope"]=="one_serial_cycle" and ledger["overlap_removed"] is True and
                ledger["unit"]=="seconds" and ledger["n_group_calls"]==len(docs) and ledger["evidence"],
                "unmatched workload or no provenance in serial cycle ledger")
        require(all(type(ledger[k]) in (float,int) and math.isfinite(ledger[k]) and ledger[k]>=0
                    for k in ("common_critical_elapsed_s","baseline_other_s")),"invalid ledger elapsed time")
    missing = {p:[(d,r) for d in docs for r in range(repeats) if (*p,d,r) not in timing] for p in pairs}
    complete = [p for p in pairs if not missing[p]]
    # Zero is a mathematical lower limit on elapsed time; it is never an observed estimate.
    elapsed = lambda v,a,d,r: timing[v,a,d,r]
    free_missing = lambda v,a,d,r: timing.get((v,a,d,r),0.0)
    totals = {p:sum(mean(elapsed(*p,d,r) for r in range(repeats)) for d in docs) for p in complete}
    cloud = [("cloud",a) for a in arms]
    have_cloud = all(p in complete for p in cloud)
    references = {"specified":totals.get(reference),"cloud_ar":totals.get(("cloud","ar")),
                  "fastest_complete_declared_cloud_engine_in_hindsight":min(totals[p] for p in cloud) if have_cloud else None,
                  "slowest_declared_cloud_engine_conservative_denominator":max(totals[p] for p in cloud) if have_cloud else None}
    named = "/".join(reference)
    ledger_owner = ledger.get("baseline_other_reference",named) if ledger else None
    covers_all = ledger and ledger.get("baseline_other_is_upper_bound_for_all_allowed_cloud_engines") is True
    if ledger:
        require(ledger_owner in {"/".join(p) for p in pairs},"unknown reference in cycle ledger")
    def ledger_for(pair):
        if ledger is None or pair is None:
            return None
        return ledger if "/".join(pair) == ledger_owner or (covers_all and pair[0]=="cloud") else None
    ref_ledgers = {"specified":ledger_for(reference),"cloud_ar":ledger_for(("cloud","ar")),
                   "fastest_complete_declared_cloud_engine_in_hindsight":
                       ledger_for(min(cloud,key=totals.get)) if have_cloud else None,
                   # A measured B for one reference need not bound B for another policy.
                   "slowest_declared_cloud_engine_conservative_denominator":ledger if covers_all else None}
    observations = windows(complete,docs,repeats,elapsed) if complete else None
    upper = windows(pairs,docs,repeats,free_missing)
    aggregation = {}
    for dec in arms:
        chosen = [(v,dec) for v in versions]
        ordinary = ("cloud",dec)
        # Hold decoder fixed, granting hindsight over aggregation only.
        agg = windows(chosen,docs,repeats,free_missing)
        aggregation[dec] = {"complete":all(p in complete for p in chosen),
                            "full_menu_runtime_lower_bounds_s":agg,
                            "vs_same_ordinary_cloud":bound_view(agg,totals.get(ordinary),ledger_for(ordinary))}
    return {"reference":list(reference),"complete_finite_menu":len(complete)==len(pairs),
            "observed_groups":len(timing),"planned_groups":len(docs)*repeats*len(pairs),
            "complete_action_seconds":{"/".join(p):t for p,t in totals.items()},
            "missing_group_keys_by_action":{"/".join(p):miss for p,miss in missing.items() if miss},
            "complete_actions_observed_runtime":observations,
            "complete_actions_only_savings":{key:bound_view(observations,t,ref_ledgers[key]) if observations else None
                                             for key,t in references.items()},
            "all_planned_actions_runtime_lower_bounds_s":upper,
            "all_planned_actions_savings_upper_bounds":{k:bound_view(upper,t,ref_ledgers[k]) for k,t in references.items()},
            "fixed_decoder_aggregation_only":aggregation,"one_serial_cycle_ledger":ledger,
            "measured_closed_loop_time_to_quality":None,
            "scope":"Only the named finite menu, fixed source questions, seeds, resources and serial calls. Runtime minima are retrospective. Incomplete cells have only the mathematical zero-second lower bound for full-menu bounds. Greedy correctness, quality, action-selection overhead and feasibility are relaxed. Reference cloud engine can be fixed, hindsight-fastest, or conservatively the slowest. An E2E figure requires the measured same-cycle ledger; none of these values estimates repeated training time to quality."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,nargs="+",required=True,help="Mutually nonoverlapping measurement runs")
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--split",choices=["cal","test"],required=True)
    p.add_argument("--versions",default=",".join(DEFAULT_VERSIONS))
    p.add_argument("--arms",default=",".join(DEFAULT_ARMS))
    p.add_argument("--reference",default="cloud/ar")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--ledger",type=Path)
    p.add_argument("--equivalent-bench-sources",nargs="*",default=[],help="All source hashes only after checking matched sample-code semantics")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    vs,arms=a.versions.split(","),a.arms.split(",")
    require(len(set(vs))==len(vs) and len(set(arms))==len(arms) and set(arms)<=set(ARMS),"invalid menus")
    docs,ts,meta=ingest(a.runs,a.data,a.split,vs,arms,a.repeats,a.equivalent_bench_sources)
    result=compute(docs,ts,vs,arms,a.repeats,tuple(a.reference.split("/")),read_json(a.ledger) if a.ledger else None)
    result.update(meta)
    result.update({"split":a.split,"versions":vs,"arms":arms,"repeats":a.repeats,"docs":list(docs)})
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
