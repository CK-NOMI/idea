"""Lock the calibration choice and score a complete, matched one-cycle bench grid."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
from statistics import mean

from math_data import grade


DEFAULT_ARMS = ["ar", "lookup2", "lookup4", "mtp1", "mtp2"]
DEFAULT_VERSIONS = ["cloud", "minus", "plus"]


def read_json(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_grid(root, data_path, split, versions, arms, repeats):
    # A manifest's split is consulted first: the lock operation never reads test outcomes.
    data_sha = checksum(data_path.read_bytes())
    docs = {r["id"]: r for r in lines(data_path) if r["split"] == split}
    require(docs and repeats >= 1, "empty evaluation split or repeat count")
    require("ar" in arms and "cloud" in versions, "missing AR or ordinary aggregation")
    sample, greedy, prompts, seeds, profiles, evidence = {}, {}, {}, {}, set(), []
    for path in sorted(root.rglob("bench_runs.jsonl")):
        manifest = read_json(path.with_name("manifest.json"))
        if manifest["args"]["split"] != split or manifest["arm"] not in arms:
            continue
        if str(manifest["args"].get("greedy_trace", "false")).lower() == "true":
            continue
        if not set(manifest["versions"]).intersection(versions):
            continue
        require(manifest["input_sha256"] == data_sha, f"wrong data for {path}")
        summary = read_json(path.with_name("run_summary.json"))
        require(summary["arm_activity_pass"] is True, f"inactive or failed arm {path}")
        evidence.append({"source": str(path.relative_to(root)), "sha256": checksum(path.read_bytes())})
        hardware = manifest["environment"]
        profile = {k: manifest["config"].get(k) for k in (
            "max_model_len", "max_num_seqs", "enable_prefix_caching", "enforce_eager",
            "dtype", "gpu_memory_utilization", "seed")}
        profile.update({k: hardware[k] for k in ("gpu", "cuda", "vllm", "torch")})
        profile.update({k: manifest[k] for k in ("base_weight_sha256", "snapshot_file_sha256")})
        profile["max_new"] = manifest["args"]["max_new"]
        profiles.add(json.dumps(profile, sort_keys=True))
        for row in lines(path):
            if row.get("timing_eligible", True) is False:
                continue
            v, arm, doc = row["version"], row["arm"], row["id"]
            if v not in versions:
                continue
            require(row["split"] == split and arm == manifest["arm"] and doc in docs, "wrong row identity")
            metadata = docs[doc]
            require((row["region"], row["client"]) == (metadata["region"], metadata["client"]), "wrong client placement")
            prompt = tuple(row["prompt_ids"])
            require(prompt and prompts.setdefault(doc, prompt) == prompt, "tokenized prompt changed")
            dt, rep, ans = row["seconds"], row["repeat"], row["answers"]
            require(math.isfinite(dt) and dt > 0 and ans, "invalid group or elapsed time")
            require(all(a["finish_reason"] in ("stop", "length") and a["token_ids"] for a in ans), "incomplete answer")
            require(all(a["correct"] == grade(a["text"], metadata["answer"]) for a in ans), "answer regrade failed")
            key = (v, arm, doc, rep)
            if row["mode"] == "greedy":
                require(rep == 0 and row["group_size"] == len(ans) == 1 and key not in greedy, "invalid greedy canary")
                greedy[key] = (tuple(ans[0]["token_ids"]), ans[0]["finish_reason"], ans[0]["stop_reason"])
                continue
            require(row["mode"] == "sample" and 0 <= rep < repeats and key not in sample, "unexpected or duplicate sample")
            require(row["group_size"] == len(ans) == 4, "four independent trajectories required")
            rng = tuple(a["seed"] for a in ans)
            require(len(set(rng)) == 4 and seeds.setdefault((doc, rep), rng) == rng, "different or duplicated RNG inputs")
            counter = row["spec_counters"] or {}
            if arm != "ar":
                require(all(k in counter for k in ("num_drafts","num_draft_tokens","num_accepted_tokens")),
                        "SD count intervention requires the actual engine counters")
            nd = counter.get("num_drafts",0)
            np = counter.get("num_draft_tokens",0)
            na = counter.get("num_accepted_tokens",0)
            require(all(isinstance(x,int) and x>=0 for x in (nd,np,na)) and na<=np and (np==0 or nd>0),
                    "invalid verifier counts")
            sample[key] = (dt, mean(a["correct"] for a in ans),
                           mean(a["finish_reason"] == "length" for a in ans), nd, na)
    require(len(profiles) == 1, "incompatible or absent engine/model/hardware configurations")
    for v, arm, doc in itertools.product(versions, arms, docs):
        key, reference = (v, arm, doc, 0), (v, "ar", doc, 0)
        require(key in greedy and reference in greedy, f"missing greedy canary: {v}/{arm}/{doc}")
        require(greedy[key] == greedy[reference], f"nonmatching greedy canary: {v}/{arm}/{doc}")
        require(all((v, arm, doc, rep) in sample for rep in range(repeats)), f"incomplete sample block: {key}")
    return docs, sample, evidence, json.loads(profiles.pop())


def measures(grid, docs, pair, repeats):
    v, arm = pair
    return {doc: [mean(grid[v, arm, doc, r][k] for r in range(repeats)) for k in range(3)]
            + [sum(grid[v, arm, doc, r][k] for r in range(repeats)) for k in (3,4)] for doc in docs}


def aggregate(vals, docs):
    regions = sorted({d["region"] for d in docs.values()})
    drafts = sum(x[3] for x in vals.values())
    accepted = sum(x[4] for x in vals.values())
    return {"speculative_blocks_all_repeats":drafts,
            "accepted_draft_tokens_all_repeats":accepted,
            "accepted_tokens_per_speculative_block":accepted/drafts if drafts else None,
            "seconds": sum(x[0] for x in vals.values()),
            "pass_at_1": mean(x[1] for x in vals.values()),
            "region_accuracy": {str(e): mean(vals[i][1] for i in docs if docs[i]["region"] == e) for e in regions},
            "cap_rate": mean(x[2] for x in vals.values())}


def permitted(candidate, reference):
    return (candidate["pass_at_1"] >= reference["pass_at_1"] and
            all(val >= reference["region_accuracy"][key] for key, val in candidate["region_accuracy"].items()))


def pick(cal, versions, arms, cloud_ar_quality_gate=False):
    # The first member breaks ties (cloud/ordinary first).
    quality_admitted = [d for d in arms if permitted(cal["cloud", d], cal["cloud", "ar"])]
    ranked = quality_admitted if cloud_ar_quality_gate else arms
    best_arm = min(ranked, key=lambda d: cal["cloud", d]["seconds"])
    reference = ("cloud", best_arm)
    sd_arms = [d for d in ranked if d != "ar"]
    if not sd_arms:
        ar_options = [(v, "ar") for v in versions if permitted(cal[v, "ar"], cal[reference])]
        return {"technical_ar_control": ("cloud","ar"), "calibration_cloud_ar_quality_gate":cloud_ar_quality_gate,
                "reference": reference, "locked_sd_engine": None, "feedback_choice": reference,
                "timing_feedback": reference, "verifier_choice": reference,
                "verifier_choice_before_reference_guard": None,
                "verifier_guard": "ordinary AR fallback; no SD passed the stated independent calibration admission policy",
                "sd_intervention_observed": False, "quality_admitted_cloud_engines": quality_admitted,
                "verifier_feedback_off": None, "verifier_feedback_off_same_deployed_engine": None,
                "verifier_formal_version_differs_from_blocked": None, "verifier_formal_version_differs_from_timing": None,
                "sd_minus_ar_control": None, "ar_timing_control": min(ar_options, key=lambda a:cal[a]["seconds"]),
                "feedback_off": None}
    sd = min(sd_arms, key=lambda d: cal["cloud", d]["seconds"])
    def selected(decoder):
        options = [(v, decoder) for v in versions if permitted(cal[v, decoder], cal["cloud", decoder])]
        return min(options, key=lambda opt: cal[opt]["seconds"])
    sd_choice, ar_choice = selected(sd), selected("ar")
    # Moving deployment from AR to SD (or between SD engines) must clear the reference too.
    if cal[sd_choice]["seconds"] >= cal[reference]["seconds"] or not permitted(cal[sd_choice], cal[reference]):
        sd_choice = reference
    # An AR-only choice tests whether short answers or generic faster versions explain the choice.
    eligible = [v for v in versions if permitted(cal[v, sd], cal["cloud", sd])]
    specific = min(eligible, key=lambda v: cal[v, sd]["seconds"] - cal[v, "ar"]["seconds"])
    count_candidates = [(v,sd) for v in eligible
                        if cal[v,sd]["seconds"] <= cal["cloud",sd]["seconds"]
                        and cal[v,sd]["accepted_tokens_per_speculative_block"] is not None]
    selected_count = None
    count_choice = reference
    reason = "no admissible candidate with a positive number of speculative blocks"
    if count_candidates:
        selected_count = max(count_candidates,key=lambda opt:cal[opt]["accepted_tokens_per_speculative_block"])
        if permitted(cal[selected_count],cal[reference]) and cal[selected_count]["seconds"] <= cal[reference]["seconds"]:
            count_choice = selected_count
            reason = "passes cross-engine reference guard"
        else:
            reason = "failed cross-engine time or regional quality guard"
    return {"technical_ar_control": ("cloud","ar"), "calibration_cloud_ar_quality_gate":cloud_ar_quality_gate,
                "reference": reference, "locked_sd_engine": sd, "feedback_choice": sd_choice,
            "quality_admitted_cloud_engines": quality_admitted, "sd_intervention_observed": bool(count_candidates),
            "timing_feedback":sd_choice, "verifier_choice":count_choice,
            "verifier_choice_before_reference_guard":selected_count, "verifier_guard":reason,
            "verifier_feedback_off":("cloud",sd), "verifier_feedback_off_same_deployed_engine":("cloud",count_choice[1]),
            "verifier_formal_version_differs_from_blocked":count_choice[0] != "cloud",
            "verifier_formal_version_differs_from_timing":count_choice[0] != sd_choice[0],
            "sd_minus_ar_control": (specific, sd), "ar_timing_control": (ar_choice[0], sd),
            "feedback_off": ("cloud", sd_choice[1])}


def oracle(table, ids, versions, arms, ref):
    total = lambda pair: sum(table[pair][doc][0] for doc in ids)
    choices = list(itertools.product(versions, arms))
    return {
        "reference_s": total(tuple(ref)),
        "one_global_update_and_engine_s": min(total(pair) for pair in choices),
        "one_global_update_fixed_reference_engine_s": min(total((v, ref[1])) for v in versions),
        "fixed_reference_update_one_engine_s": min(total((ref[0], arm)) for arm in arms),
        "relaxed_per_question_update_and_engine_s": sum(min(table[pair][doc][0] for pair in choices) for doc in ids),
    }


def score(table, docs, versions, arms, lock, ledger=None):
    ids = list(docs)
    ref, full = tuple(lock["reference"]), tuple(lock["feedback_choice"])
    raw = oracle(table, ids, versions, arms, ref)
    base, optim = raw["reference_s"], raw["relaxed_per_question_update_and_engine_s"]
    result = {"observed_serial_group_window_oracle": raw,
              "group_window_optimistic_savings": 1 - optim / base,
              "heldout_quality_for_reference_and_choices": {
                  k: aggregate(table[tuple(lock[k])], docs) if lock[k] is not None else None for k in ["reference","timing_feedback","feedback_choice","verifier_choice","verifier_feedback_off",
                      "verifier_feedback_off_same_deployed_engine","sd_minus_ar_control","ar_timing_control","feedback_off"]},
              "question_cluster_intervals": {}, "end_to_end": None}
    result["heldout_empirical_no_quality_drop"] = permitted(aggregate(table[full], docs), aggregate(table[ref], docs))
    counted = tuple(lock["verifier_choice"])
    result["reference_vs_cloud_ar_heldout_empirical_no_quality_drop"] = permitted(
        aggregate(table[ref],docs),aggregate(table["cloud","ar"],docs))
    for name, pair in (("feedback_choice",full),("verifier_choice",counted)):
        result[name+"_vs_cloud_ar_heldout_empirical_no_quality_drop"] = permitted(
            aggregate(table[pair],docs),aggregate(table["cloud","ar"],docs))
    result["sd_intervention_observed_in_calibration"] = lock.get("sd_intervention_observed", True)
    observed = result["sd_intervention_observed_in_calibration"]
    result["verifier_heldout_empirical_no_quality_drop"] = (
        permitted(aggregate(table[counted],docs),aggregate(table[ref],docs)) if observed else None)
    result["verifier_group_window_savings_vs_reference"] = (
        1-sum(table[counted][i][0] for i in ids)/base if observed else None)
    result["verifier_group_window_savings_vs_feedback_off_same_engine"] = (
        1-sum(table[counted][i][0] for i in ids)/sum(table[tuple(lock["verifier_feedback_off_same_deployed_engine"])][i][0] for i in ids)
        if observed else None)
    # Conditional descriptive uncertainty only; a bound for unobserved clients/seeds needs more data.
    rng = random.Random(41835)
    strata = [[i for i in ids if docs[i]["client"] == c] for c in sorted({x["client"] for x in docs.values()})]
    samps = {"fixed_choice_generation_savings": [], "relaxed_oracle_generation_savings": [],
             "quality_difference": []}
    for _ in range(2000):
        draw = [rng.choice(stratum) for stratum in strata for _ in stratum]
        b = sum(table[ref][i][0] for i in draw)
        samps["fixed_choice_generation_savings"].append(1 - sum(table[full][i][0] for i in draw)/b)
        samps["relaxed_oracle_generation_savings"].append(1 - sum(min(vals[i][0] for vals in table.values()) for i in draw)/b)
        samps["quality_difference"].append(mean(table[full][i][1]-table[ref][i][1] for i in draw))
    for name, values in samps.items():
        ordered = sorted(values)
        result["question_cluster_intervals"][name] = [ordered[49], ordered[1949]]
    if ledger is not None:
        require(ledger["scope"] == "one_serial_cycle" and ledger["overlap_removed"] is True,
                "ledger must describe one real serialized cycle")
        require(ledger["evidence"] and ledger["unit"] == "seconds" and ledger["n_group_calls"] == len(ids),
                "missing timer evidence or workload does not match")
        common, base_extra = ledger["common_critical_elapsed_s"], ledger["baseline_other_s"]
        require(all(math.isfinite(x) and x >= 0 for x in (common,base_extra)), "invalid timer ledger")
        denom = common + base + base_extra
        result["end_to_end"] = {"scope":ledger["scope"],"evidence":ledger["evidence"],
                                  "reference_seconds":denom,"optimistic_seconds":common+optim,
                                  "observed_menu_optimistic_savings":1-(common+optim)/denom,
                                  "below_15pct_on_observed_menu":1-(common+optim)/denom < .15,
                                  "measured_closed_loop_savings":None}
    return result


def diagnostics(grid, docs, versions, arms, repeats, lock):
    """Same questions pre/post, and the same formal policy under AR and locked SD."""
    decoder = lock["locked_sd_engine"]
    stages = {name: {} for name in ["client", "edge", "cloud", "base", "flat", "ordinary_flat"]}
    for stage in stages:
        for arm in (["ar", decoder] if decoder else ["ar"]):
            out = {}
            for doc, row in docs.items():
                suffix = str(row[stage]) if stage in ("client", "region") else ""
                if stage == "edge":
                    suffix = str(row["region"])
                version = stage + suffix
                if version not in versions:
                    continue
                out[doc] = [mean(grid[version,arm,doc,r][idx] for r in range(repeats)) for idx in range(3)] + [
                    sum(grid[version,arm,doc,r][idx] for r in range(repeats)) for idx in (3,4)]
            if len(out) == len(docs):
                stages[stage][arm] = aggregate(out, docs)
    contrasts = {}
    for before, after in (("base","client"),("client","edge"),("edge","cloud"),("cloud","flat"),("cloud","ordinary_flat")):
        if not stages[before] or not stages[after]:
            continue
        seconds = lambda v, d: stages[v][d]["seconds"]
        ar_delta = seconds(after,"ar")-seconds(before,"ar")
        if decoder is None:
            contrasts[f"{before}->{after}"] = {"ar_change_s":ar_delta,"sd_change_s":None,
                "sd_minus_ar_change_s":None,"sd_over_ar_ratio_change":None}
            continue
        sd_delta = seconds(after,decoder)-seconds(before,decoder)
        contrasts[f"{before}->{after}"] = {"ar_change_s":ar_delta,"sd_change_s":sd_delta,
            "sd_minus_ar_change_s":sd_delta-ar_delta,
            "sd_over_ar_ratio_change":(seconds(after,decoder)/seconds(after,"ar"))/(seconds(before,decoder)/seconds(before,"ar"))}
    return {"same_prompt_group_profile":stages,"paired_stage_contrasts":contrasts,
            "scope":"natural EOS, whole-group wall time; changing answer difficulty and length can affect a cross-version contrast"}


def flat_fixture():
    # Exact rational arithmetic removes floating-point association as a confounder.
    # Two regional steps; each second local update depends nonlinearly on its real edge state.
    x0 = Fraction(2, 7)
    bias = [Fraction(n, 19) for n in (1, 9, -5, 11)]
    step = lambda x, b: x + b - x*x/8
    first = [step(x0, b) for b in bias]
    edges = [(first[0]+first[1])/2, (first[2]+first[3])/2]
    second_h = [step(edges[i//2], bias[i]) for i in range(4)]
    second_f = [step(sum(first[2*(i//2):2*(i//2)+2])/2, bias[i]) for i in range(4)]
    assert second_h == second_f
    candidates = [Fraction(0), Fraction(-1,10), Fraction(1,10)]
    edge_out = [(second_h[0]+second_h[1])/2, (second_h[2]+second_h[3])/2]
    get_weights = lambda a: (Fraction(1,2)+a, Fraction(1,2)-a)
    h = [sum(w*x for w,x in zip(get_weights(a),edge_out)) for a in candidates]
    f = [sum(get_weights(a)[i//2]*second_f[i]/2 for i in range(4)) for a in candidates]
    assert h == f
    # Artificial cost used only to exercise a non-default choice and its reverse intervention.
    synthetic_goal = h[-1]
    ih = min(range(3),key=lambda i:(h[i]-synthetic_goal)**2)
    iff = min(range(3),key=lambda i:(f[i]-synthetic_goal)**2)
    assert ih == iff == 2 and h[ih] != h[0]
    return {"equal_second_local_states":4, "equal_cloud_candidates":3,
            "both_feedback_choices":str(candidates[ih]), "blocked_feedback_choice":"0",
            "status":"exact algebra on a nonlinear rational fixture; no measured runtime or LLM benefit"}



def replay_snapshots(path):
    # Duplicate only the ordered reductions. Every edge delegates on the same realized
    # updates as training; this audit does not rerun independent stochastic rollouts.
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=True)
    w = saved["weights"]
    dtype = w["base"].dtype
    edges = {}
    for step in (0,1):
        for e in (0,1):
            left,right = [w[f"round{step}_client{2*e+j}"] for j in range(2)]
            delegated = ((left.float()+right.float())*.5).to(dtype)
            key = f"round{step}_edge{e}"
            require(torch.equal(delegated,w[key]), f"delegated replay differs at {key}")
            edges[key] = delegated
    e0,e1 = edges["round1_edge0"].float(),edges["round1_edge1"].float()
    candidates = {}
    for name,share in (("cloud",.5),("minus",.4),("plus",.6)):
        updated = ((share*e0) + ((1-share)*e1)).to(dtype)
        same=torch.equal(updated,w[name])
        require(same,f"delegated replay differs for {name}")
        direct = sum((share if i<2 else 1-share)*w[f"client{i}"].double()/2 for i in range(4)).to(dtype)
        candidates[name] = {"exact_delegated_equal":same,
                            "tensor_elements":updated.numel(),
                            "distinct_from_cloud_coordinates":int((updated!=w["cloud"]).sum().item()),
                            "extra_differences_if_intermediate_rounding_removed":int((direct!=updated).sum().item())}
    return {"status":"verified all regional and cloud reductions on common realized training groups",
            "snapshot_sha256":checksum(path.read_bytes()),"parameter_name":saved["weight_name"],
            "dtype":str(dtype),"edge_reductions_verified":len(edges),"candidates":candidates,
            "ordinary_flat_differs_cloud":not torch.equal(w["ordinary_flat"],w["cloud"]),
            "scope":"decision menu equivalence on the retained updates. Does not rerun timing, candidate selection, subsequent on-policy training, or WAN."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--decision-snapshots",type=Path,help="For lock or score, verify actual checkpoint tensor changes against manifest SHA")
    p.add_argument("--audit-snapshots",type=Path,help="Independently replay the two levels of real regional reductions and all three cloud candidates")
    p.add_argument("--runs",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--lock",type=Path,help="For score, a pre-existing immutable calibration result")
    p.add_argument("--out",type=Path)
    p.add_argument("--ledger",type=Path,help="Optional measured shared-costs ledger, one serialized cycle")
    p.add_argument("--arms",default=",".join(DEFAULT_ARMS))
    p.add_argument("--screen-cal-arms",action="store_true",
                   help="During independent calibration, record and exclude failing SD arms; retain matched ordinary AR.")
    p.add_argument("--versions",default=",".join(DEFAULT_VERSIONS))
    p.add_argument("--controls",default="", help="Additional snapshots (e.g. base,client0,...,flat,ordinary_flat); never selectable")
    p.add_argument("--repeats",type=int,default=3)
    args = p.parse_args()
    if args.self_test:
        fixture = flat_fixture()
        fake = {("cloud","ar"):{"a":(3,1,0),"b":(1,1,0)},
                ("minus","ar"):{"a":(2,0,0),"b":(2,1,0)}}
        out = oracle(fake,["a","b"],["cloud","minus"],["ar"],("cloud","ar"))
        assert out["one_global_update_and_engine_s"] == 4 and out["relaxed_per_question_update_and_engine_s"] == 3
        assert not permitted({"pass_at_1":.7,"region_accuracy":{"0":.6,"1":.8}},
                             {"pass_at_1":.7,"region_accuracy":{"0":.7,"1":.7}})
        cal = {}
        for i,v in enumerate(["cloud","minus","plus"]):
            for d in ["ar","mtp1"]:
                sec = 10 if d=="ar" else [8,5,6][i]
                cal[v,d]={"seconds":sec, "pass_at_1":.5,"region_accuracy":{"0":.5,"1":.5},
                          "accepted_tokens_per_speculative_block":None if d=="ar" else [1.2,1.1,1.5][i]}
        actions = pick(cal,["cloud","minus","plus"],["ar","mtp1"])
        assert actions["timing_feedback"] == ("minus","mtp1") and actions["verifier_choice"] == ("plus","mtp1")
        assert actions["verifier_feedback_off"]==("cloud","mtp1")
        cal["cloud","ar"]["seconds"] = 4
        actions = pick(cal,["cloud","minus","plus"],["ar","mtp1"])
        assert actions["verifier_choice"] == ("cloud","ar") and actions["verifier_choice_before_reference_guard"] == ("plus","mtp1")
        only = pick(cal,["cloud","minus","plus"],["ar"])
        assert only["locked_sd_engine"] is None and only["verifier_choice"] == ("cloud","ar") and only["verifier_feedback_off"] is None
        cal["cloud","mtp1"]["pass_at_1"] = .25
        assert pick(cal,["cloud","minus","plus"],["ar","mtp1"],cloud_ar_quality_gate=True)["locked_sd_engine"] is None
        assert pick(cal,["cloud","minus","plus"],["ar","mtp1"])["locked_sd_engine"] == "mtp1"
        print(json.dumps({"flat_fixture":fixture,"other_self_tests":["single update vs per-question oracle","worst-region quality veto",
             "true-count vs timing choice divergence","AR cross-engine veto on otherwise fastest-accepting candidate","AR fallback on absent SD or inferior calibration quality"]},indent=2))
        return
    if args.audit_snapshots:
        if not args.out:
            p.error("snapshot audit requires out")
        replay = replay_snapshots(args.audit_snapshots)
        with args.out.open("x") as stream:
            json.dump(replay,stream,indent=2)
            stream.write("\n")
        return
    if not all((args.runs,args.data,args.out)):
        p.error("runs, data and out required")
    versions, arms = args.versions.split(","), args.arms.split(",")
    require(versions[0] == "cloud" and len(set(versions)) == len(versions) and len(set(arms))==len(arms),
            "cloud first and unique menus required")
    require("ar" in arms, "ordinary AR is required")
    controls = args.controls.split(",") if args.controls else []
    all_versions = versions + controls
    require(len(set(all_versions)) == len(all_versions), "duplicate control or decision version")
    split = "test" if args.lock else "cal"
    requested_arms = arms.copy()
    screening = {}
    lock = read_json(args.lock) if args.lock else None
    if lock:
        require(not args.screen_cal_arms, "never screen or reselect decoders on holdout")
        require(requested_arms == lock.get("requested_arms",lock["arms"]), "requested menu changed after calibration")
        arms = lock["arms"]
        screening = lock.get("calibration_decoder_screen",{})
    elif args.screen_cal_arms:
        read_grid(args.runs,args.data,split,all_versions,["ar"],args.repeats)
        arms = ["ar"]
        screening["ar"] = {"admitted":True}
        for other in requested_arms:
            if other == "ar":
                continue
            try:
                read_grid(args.runs,args.data,split,all_versions,["ar",other],args.repeats)
            except (ValueError,FileNotFoundError,KeyError) as exc:
                screening[other] = {"admitted":False,"reason":str(exc),"type":type(exc).__name__}
            else:
                arms.append(other)
                screening[other] = {"admitted":True}
    docs,grid,evidence,profile = read_grid(args.runs,args.data,split,all_versions,arms,args.repeats)
    table = {pair: measures(grid,docs,pair,args.repeats) for pair in itertools.product(versions,arms)}
    arm_totals = {pair: aggregate(vals,docs) for pair,vals in table.items()}
    meta = {"stage":split,"profile":profile,"versions":versions,"controls":controls,"arms":arms,"repeats":args.repeats,
            "data_sha256":checksum(args.data.read_bytes()), "evidence":evidence, "docs":list(docs),
            "requested_arms":requested_arms,"calibration_decoder_screen":screening,
            "full_planned_decoder_menu":set(arms)==set(DEFAULT_ARMS),
            "full_decoder_menu_requested":set(requested_arms)==set(DEFAULT_ARMS),
            "groups":{"/".join(pair):value for pair,value in arm_totals.items()}}
    if args.lock:
        require(lock["stage"] == "cal" and not set(lock["docs"]).intersection(docs), "invalid calibration file")
        require(all(meta[k] == lock[k] for k in ("data_sha256","profile","versions","controls","arms","repeats")), "protocol drift after calibration")
        meta["lock_sha256"] = checksum(args.lock.read_bytes())
        meta["selection"] = lock["selection"]
        meta["supplemental_cloud_ar_quality_screen_selection"] = lock.get("supplemental_cloud_ar_quality_screen_selection")
        meta.update(score(table,docs,versions,arms,lock["selection"],read_json(args.ledger) if args.ledger else None))
        meta["version_diagnostics"] = diagnostics(grid,docs,all_versions,arms,args.repeats,lock["selection"])
        meta["more_optimistic_per_question_per_repeat_s"] = sum(
            mean(min(grid[v,arm,doc,r][0] for v,arm in table) for r in range(args.repeats)) for doc in docs)
    else:
        meta["selection"] = pick(arm_totals,versions,arms)
        meta["supplemental_cloud_ar_quality_screen_selection"] = pick(arm_totals,versions,arms,cloud_ar_quality_gate=True)
    meta["selected_tensor_comparison"] = None
    if args.decision_snapshots:
        import torch
        require(checksum(args.decision_snapshots.read_bytes()) == profile["snapshot_file_sha256"],
                "selected tensor source disagrees with the inference snapshot checksum")
        ckpt = torch.load(args.decision_snapshots,map_location="cpu",weights_only=True)
        w = ckpt["weights"]
        names = meta["selection"]
        out_pairs = {}
        for label, control in (("verifier_choice","verifier_feedback_off"),("verifier_choice","timing_feedback"),
                               ("timing_feedback","feedback_off")):
            if names[control] is None or names[label] is None or not names.get("sd_intervention_observed",True):
                out_pairs[label+"_vs_"+control] = None
                continue
            current, ablated = names[label][0], names[control][0]
            x,y = w[current],w[ablated]
            out_pairs[label+"_vs_"+control] = {"version":current,"control_version":ablated,"same_tensor":torch.equal(x,y),
                                               "changed_coordinates":int((x!=y).sum().item()),
                                               "max_abs":float((x.float()-y.float()).abs().max().item())}
        meta["selected_tensor_comparison"]={"parameter":ckpt["weight_name"],"pairs":out_pairs}
    with args.out.open("x") as out:
        json.dump(meta,out,indent=2,ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
