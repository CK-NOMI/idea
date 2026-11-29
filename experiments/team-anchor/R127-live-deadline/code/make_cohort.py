"""Recreate the deterministic R127 GSM8K cohort from the pinned official test split."""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
from math_data import source_rows, rank


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("r125","r126","out"):p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    rows=[]
    excluded=set()
    for path in (args.r125/"data/continuation.jsonl",args.r126/"data/train.jsonl"):
        excluded.update(json.loads(line)["question"].strip() for line in path.read_text().splitlines())
    groups={i:[] for i in range(4)}
    for i,item in enumerate(source_rows("test",None)):
        question=item["question"].strip()
        if question in excluded:
            continue
        client=bisect.bisect_left([33,42,54],len(question.split()))
        groups[client].append((rank(question),i,item))
    for client in sorted(groups):
        for n,(_,idx,row) in enumerate(sorted(groups[client])[:12]):
            rows.append(dict(id=f"test-{idx}",question=row["question"].strip(),
                             answer=row["answer"].split("####")[-1].strip(),client=client,cohort=n%4))
    rows.sort(key=lambda d:rank("R127:"+d["question"]))
    payload="".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows).encode()
    assert len(rows)==48 and len({row["id"] for row in rows})==48
    assert hashlib.sha256(payload).hexdigest()=="c538cb0db3318c8988472d8d302299435b8e543b631d9277409218d686bfef1f"
    with args.out.open("xb") as f:f.write(payload)


if __name__=="__main__":
    main()
