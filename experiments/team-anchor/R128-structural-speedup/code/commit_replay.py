"""Counterfactual end-of-answer contract on real R127 token streams."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re

NUMBER=r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
# A complete marker requires a terminated line or a true EOS. No gold-dependent stop.
MARK=re.compile(r"^(?:[ \t]*####[ \t]*)(?:"+NUMBER+r")[ \t]*(?:\.[ \t]*)?(?=\r?\n|$)",re.M)


def first_commit(text,closed):
    for m in MARK.finditer(text):
        if closed or m.end()<len(text):
            return m.group().strip()
    return None


def audit(path,data,tok,grade):
    docs={r["id"]:r for r in map(json.loads,data.read_text().splitlines())}
    rows=[]
    condition=[]
    for group in map(json.loads,path.read_text().splitlines()):
        doc=docs[group["id"]]
        per={k:[] for k in range(4)}
        for event in group["events"]:
            for i,ids,finish in event["stream"]:
                if ids:per[i].append((event["arrival_s"],ids,finish))
        full_time=group["group_s"]
        items=[]
        for i,answer in enumerate(group["answers"]):
            tokens=[]
            head=None
            last_arrival=per[i][-1][0]
            for time,new,finish in per[i]:
                tokens.extend(new)
                if head is not None:continue
                candidate=first_commit(tok.decode(tokens,skip_special_tokens=True),closed=finish is not None)
                if candidate is not None:
                    head={"t_s":time,"k":len(tokens),"reward":grade(candidate,doc["answer"]),"mark":candidate}
            if tokens!=answer["token_ids"]: raise ValueError("Recorded commit IDs differ")
            baseline=grade(answer["text"],doc["answer"])
            if baseline!=answer["correct"]: raise ValueError("Recorded grade differs")
            items.append({"member":i,"first_mark":head,"full_k":len(tokens),"full_last_event_s":last_arrival,
                          "full_reward":baseline,"new_reward":baseline if head is None else head["reward"],
                          "new_k":len(tokens) if head is None else head["k"],
                          "new_last_event_s":last_arrival if head is None else head["t_s"]})
        postrun=max(0.,full_time-max(a["full_last_event_s"] for a in items))
        proxy=max(a["new_last_event_s"] for a in items)+postrun
        row={"id":group["id"],"client":group["client"],"group_s":full_time,"group_proxy_s":proxy,
             "answers":items,"homogeneous_source_reward":len({a["full_reward"] for a in items})==1,
             "all_labels_match":all(a["full_reward"]==a["new_reward"] for a in items)}
        rows.append(row)
    n=Counter()
    for row in rows:
        for a in row["answers"]:
            n["answers"]+=1
            n["real_mark_observed"]+=a["first_mark"] is not None
            n["cut_a_nonempty_tail"]+=a["new_k"]<a["full_k"]
            n["original_correct"]+=a["full_reward"]
            n["commit_correct"]+=a["new_reward"]
            n["changed_labels"]+=a["full_reward"]!=a["new_reward"]
            n["full_k"]+=a["full_k"]
            n["new_k"]+=a["new_k"]
    old=sum(r["group_s"] for r in rows)
    new=sum(r["group_proxy_s"] for r in rows)
    kept=[r for r in rows if not r["homogeneous_source_reward"]]
    both=sum(r["group_proxy_s"] for r in kept)
    return {"counts":dict(n),"original_serial_s":old,"first_marker_optimistic_serial_s":new,
            "first_marker_speedup_on_fixed_event_time":old/new,"optimistic_combined_skipping_perfectly_known_zero_groups_s":both,
            "optimistic_combined_ratio":old/both,"groups_with_same_all_labels":sum(r["all_labels_match"] for r in rows),
            "rows":rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("r127","tokenizer","out"):parser.add_argument("--"+arg,type=Path,required=True)
    a=parser.parse_args()
    from tokenizers import Tokenizer
    from math_data import grade
    assert hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()=="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    assert first_commit("first\n#### 12",False) is None
    assert first_commit("first\n#### 12\nsecond\n#### 14",True)=="#### 12"
    assert first_commit("first\n#### 12.5",True)=="#### 12.5"
    tok=Tokenizer.from_file(str(a.tokenizer))
    out={"scope":"Replay of the online first complete #### numerical line under a changed answer-commit contract. Without a marker the original outcome is preserved. Actual training and serving were not rerun. No gain from hypothetical altered batching, no added cutoff cost. The zero-group composition is hindsight only.",
         "arms":{}}
    for arm in ("ar","mtp1"):
        path=a.r127/"results"/arm/"groups.jsonl"
        out["arms"][arm]=audit(path,a.r127/"data/test.jsonl",tok,grade)
        out["arms"][arm]["input_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    with a.out.open("x") as f:json.dump(out,f,indent=2);f.write("\n")


if __name__=="__main__":
    main()
