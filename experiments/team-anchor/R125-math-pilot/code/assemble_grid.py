"""Materialize a non-overlapping grid from named, preserved raw run directories."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("sources",nargs="+",type=Path)
    args=p.parse_args()
    entries={}
    for source in args.sources:
        m=json.loads((source/"manifest.json").read_text())
        arm=m["arm"]
        if arm in entries or not (source/"bench_runs.jsonl").is_file():
            raise ValueError("Duplicate arm or absent raw groups")
        entries[arm]={"dir":str(source),"split":m["args"]["split"],"complete":(source/"run_summary.json").is_file(),
                      "bench_sha256":hashlib.sha256((source/"bench_runs.jsonl").read_bytes()).hexdigest(),
                      "instrument_sha256":m["source_sha256"]}
    if len(set(d["split"] for d in entries.values()))!=1:
        raise ValueError("Grid spans multiple splits")
    args.out.mkdir(parents=True,exist_ok=False)
    for arm,item in entries.items():
        shutil.copytree(item["dir"],args.out/arm)
    (args.out/"sources.json").write_text(json.dumps(entries,indent=2)+"\n")


if __name__=="__main__":
    main()
