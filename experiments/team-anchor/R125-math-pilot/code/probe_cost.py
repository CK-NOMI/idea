"""Warm-probe cost accounting of a serial per-synchronization decision with an already locked engine."""
import argparse
import json
from pathlib import Path


def measure(root, split, decoder):
    by_version = {}
    for path in sorted(root.rglob("bench_runs.jsonl")):
        manifest=json.loads(path.with_name("manifest.json").read_text())
        if manifest["args"]["split"] != split or manifest["arm"] != decoder:
            continue
        if not {"cloud","minus","plus"}.issubset(manifest["versions"]):
            continue
        summary=path.with_name("run_summary.json")
        if not summary.is_file() or not json.loads(summary.read_text())["arm_activity_pass"]:
            continue
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row["mode"] == "sample" and row["timing_eligible"]:
                times=by_version.setdefault(row["version"],{})
                key=row["id"],row["repeat"]
                if key in times:
                    raise ValueError("Duplicate observation")
                times[key]=row["seconds"]
    if set(by_version)!={"cloud","minus","plus"} or any(x.keys()!=by_version["cloud"].keys() for x in by_version.values()):
        raise ValueError("Need complete paired calibration candidates")
    return by_version


def run(args):
    lock=json.loads(args.lock.read_text())
    sd=lock["selection"]["locked_sd_engine"]
    attempts={}
    for decoder in lock.get("requested_arms", ["ar","lookup2","lookup4","mtp1","mtp2"]):
        try:
            times=measure(args.cal,"cal",decoder)
        except ValueError:
            # Incomplete grids retain their raw failed runs; no invented debit.
            continue
        attempts[decoder]={v:sum(cells.values()) for v,cells in times.items()}
    research_cost={"completed_grid_sample_s_by_arm_version":attempts,
                   "research_calibration_sampling_s":sum(sum(x.values()) for x in attempts.values()),
                   "scope":"All completed primary sampling groups, including rejected arms; real calibration sweeps, excluding setup, warmup, greedy and profiling."}
    if sd is None or sd=="ar":
        return {**research_cost,"eligible_decoder":None,"charged_probe_s":None,
                "explanation":"No deployable SD action at lock. No probe debit assigned to routine AR fallback."}
    times=measure(args.cal,"cal",sd)
    incremental=sum(sum(times[v].values()) for v in ("minus","plus"))
    return {**research_cost,"eligible_decoder":sd,"warm_group_probes_per_nonstandard_version":len(times["cloud"]),
            "extra_groups_vs_already_probed_cloud":2*len(times["cloud"]),
            "charged_probe_s":incremental,"cloud_probe_s_already_credited_to_baseline":sum(times["cloud"].values()),
            "explanation":"Real wall time for the two nonstandard candidates on one serialized GPU, three repeats, when the production rule requires the full registered probe. Baseline gets all ordinary-cloud probes for free. Greedy QA, failed arms, startup, installs and extra timing controls excluded. Amortization or subsampling is a new policy and was not tested."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("cal","lock","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    with args.out.open("x") as f:
        json.dump(run(args),f,indent=2)
        f.write("\n")
