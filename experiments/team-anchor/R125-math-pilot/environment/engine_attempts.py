"""Record measured subprocess wall times and interrupted/resumed evidence without imputing missing work."""
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import re
import shlex


def report(root, patterns):
    attempts=[]
    for command in sorted((root/"logs").glob("*.command")):
        tag=command.stem
        if not any(fnmatch.fnmatchcase(tag,pattern) for pattern in patterns):
            continue
        args=shlex.split(command.read_text())
        base=root/args[args.index("--out")+1]
        manifest_file=base/"manifest.json"
        manifest=json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
        previous=manifest.get("resumed_input") or {}
        rows_file=base/"bench_runs.jsonl"
        raw=rows_file.read_bytes() if rows_file.exists() else b""
        rows=[json.loads(x) for x in raw.splitlines()]
        exit_file=command.with_suffix(".exit")
        process_time=command.with_suffix(".process-time")
        captured=re.search(r"^real_seconds=([\d.]+)",process_time.read_text()) if process_time.exists() else None
        duration=(float(captured[1]) if captured else
                  (exit_file.stat().st_mtime_ns-command.stat().st_mtime_ns)/1e9 if exit_file.exists() else None)
        incoming=previous.get("records",0)
        attempts.append({"run":str(base.relative_to(root)),"tag":tag,"started_at_epoch_s":command.stat().st_mtime,
                         "exit_code":int(exit_file.read_text()) if exit_file.exists() else None,
                         "wall_s":duration,"wall_source":"bash time" if captured else "server command/exit marker mtimes",
                         "complete_rows_in_archive":len(rows),"inherited_input_rows":incoming,
                         "parent_archive":previous.get("path"),"archive_sha256":hashlib.sha256(raw).hexdigest() if raw else None})
    if not attempts or any(x["exit_code"] is None or x["wall_s"] is None or x["wall_s"]<0 for x in attempts):
        raise ValueError("Missing or incomplete process accounting")
    attempts.sort(key=lambda item:item["started_at_epoch_s"])
    return {"attempts":attempts,"sum_attempt_wall_s":sum(x["wall_s"] for x in attempts),
            "failed_attempt_wall_s":sum(x["wall_s"] for x in attempts if x["exit_code"]!=0),
            "note":"Whole-process wall includes import, startup, generation, profiling and shutdown. Failed process wall includes completed groups retained on resume; adding it to the resulting timing grid would double-count those groups. Marker-based estimates use timestamps from the remote filesystem."}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--tags",nargs="+",required=True,help="Shell-style patterns matched to log stems")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=report(args.root,args.tags)
    with args.out.open("x") as out:
        json.dump(result,out,indent=2)
        out.write("\n")
