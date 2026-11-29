"""Audit transparent English operand normalization and a fair human-only token denominator."""
import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from grounded_records import CONVENTION, TAG, extract

SMALL={word:i for i,word in enumerate(
 "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
SMALL.update({w:v for w,v in zip("twenty thirty forty fifty sixty seventy eighty ninety".split(),range(20,100,10))})
SPECIAL={"half":"0.5","quarter":"0.25","twice":"2","thrice":"3","dozen":"12"}
WORDS="|".join(sorted(set(SMALL)|{"hundred","thousand","and"},key=len,reverse=True))
PATTERN=re.compile(r"\b(?:(?:"+WORDS+r")(?:[ -]+(?:"+WORDS+r"))*|"+ "|".join(SPECIAL)+r")\b",re.I)


def expand_number(match):
    text=match.group().lower()
    if text in SPECIAL:return SPECIAL[text]
    words=text.replace("-"," ").split()
    if not words or words[0]=="and" or words[-1]=="and": return match.group()
    total=running=0
    previous=""
    for word in words:
        if word=="and":
            if previous not in {"hundred","thousand"}:return match.group()
        elif word in SMALL:
            value=SMALL[word]
            if previous in SMALL and not (SMALL[previous]>=20 and SMALL[previous]%10==0 and value<10):
                return match.group()
            running+=value
        elif word=="hundred":
            if not 1<=running<=9:return match.group()
            running*=100
        elif word=="thousand":
            if running==0 or total:return match.group()
            total+=running*1000
            running=0
        previous=word
    return str(total+running)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    from tokenizers import Tokenizer
    from math_data import source_rows,REVISION
    assert PATTERN.sub(expand_number,"twenty-one plus half")== "21 plus 0.5"
    assert PATTERN.sub(expand_number,"one hundred and two")== "102"
    assert PATTERN.sub(expand_number,"two and four")== "two and four"
    tag=hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()
    assert tag=="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    tok=Tokenizer.from_file(str(a.tokenizer))
    n=lambda x:len(tok.encode(x,add_special_tokens=False).ids)
    data=source_rows("train",None)
    old=0
    ledger={key:Counter() for key in ("baseline_literals","normalised_english")}
    for row in data:
        plain=n(TAG.sub("",row["answer"]))
        old+=plain
        for k,q in (("baseline_literals", row["question"]),("normalised_english",PATTERN.sub(expand_number,row["question"]))):
            rec,_=extract({**row,"question":q},CONVENTION)
            if rec:
                ledger[k].update({"covered":1,"covered_human_tokens":plain,"program_tokens":n(rec["program"])})
    for s in ledger.values():
        s["eligible_only_ratio"]=s["covered_human_tokens"]/s["program_tokens"]
        s["fallback_corpus_ratio"]=old/(old-s["covered_human_tokens"]+s["program_tokens"])
    result={"scope":"Exploratory post-primary training label audit. Source CoT excludes embedded <<calculator>> strings. Estimates only label serialization length; prompt expansion, generated tool traffic, real policy success, training and performance not measured. English normalization is a deterministic heuristic and can miss or misread contextual mentions.",
            "source_revision":REVISION,"source_tokenizer_sha256":tag,"examples":len(data),"source_without_tags_tokens":old,"results":ledger}
    with a.out.open("x") as f:json.dump(result,f,indent=2);f.write("\n")


if __name__=="__main__": main()
