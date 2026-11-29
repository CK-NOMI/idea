"""Pinned GSM8K pilot split, deterministic non-IID clients, prompt and strict reward."""
import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
SHA = {"train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
       "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"}
NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL = re.compile(r"(?:####\s*("+NUM+r")|\\boxed\{\s*("+NUM+r")\s*\}|(?:^|\n)\s*("+NUM+r"))\s*\.?\s*(?:\$|\\\))?\s*$")
GROUP = 4
MAX_NEW = 160


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def parse_answer(text):
    match = FINAL.search(str(text).strip())
    if match is None:
        return None
    value = next(v for v in match.groups() if v is not None)
    return str(Decimal(value.replace(",", "")).normalize())


def grade(completion, gold):
    expected = parse_answer(gold)
    # Canonical answer strings emitted by the manifest are ordinary decimal notation.
    if expected is None:
        raise ValueError("Invalid reference answer")
    return int(parse_answer(completion) == expected)


def format_prompt(tokenizer, question):
    message = question.strip() + "\nSolve this problem briefly. End with a new line containing #### followed by the numerical answer."
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


def source_rows(split, source_dir):
    url = ("https://raw.githubusercontent.com/openai/grade-school-math/" + REVISION
           + "/grade_school_math/data/" + split + ".jsonl")
    raw = (source_dir / (split + ".jsonl")).read_bytes() if source_dir else urlopen(url, timeout=45).read()
    if sha(raw) != SHA[split]:
        raise ValueError("Official data checksum mismatch: " + split)
    return [json.loads(line) for line in raw.splitlines()]


def rank(question):
    return sha(("hfl-math-pilot-01:" + question.strip()).encode())


def build_split(train, test, train_n=2, cal_n=2, test_n=4):
    questions = [row["question"].strip() for row in train]
    lengths = sorted(len(q.split()) for q in questions)
    cuts = [lengths[len(lengths)*i//4] for i in (1,2,3)]
    selected = []
    seen = set()
    for official, source in (("train", train), ("test", test)):
        buckets = [[] for _ in range(4)]
        for idx,row in enumerate(source):
            question = row["question"].strip()
            if question in seen:
                continue
            seen.add(question)
            group = sum(len(question.split()) > cutoff for cutoff in cuts)
            gold = parse_answer(row["answer"])
            if gold is None:
                raise ValueError("Reference parse failed: " + row["answer"])
            buckets[group].append({"id": official+"-"+str(idx), "question": question,
                                   "answer": format(Decimal(gold), "f"), "client": group, "region": group//2})
        for client,bucket in enumerate(buckets):
            ordered = sorted(bucket,key=lambda r:rank(r["question"]))
            assignments = ["train"]*train_n if official == "train" else ["cal"]*cal_n + ["test"]*test_n
            if len(ordered) < len(assignments):
                raise ValueError("Too few prompts for client " + str(client))
            selected.extend(dict(r,split=split,order=i) for i,(r,split) in enumerate(zip(ordered,assignments)))
    assert len({r["id"] for r in selected}) == len({r["question"] for r in selected}) == len(selected)
    return selected, cuts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--train-per-client",type=int,default=2)
    parser.add_argument("--cal-per-client",type=int,default=2)
    parser.add_argument("--test-per-client",type=int,default=4)
    args = parser.parse_args()
    if args.self_test:
        assert grade("some work\n#### 1,200.0","1200") == 1
        assert grade(r"The answer is \boxed{12}.","12") == 1
        assert grade("first 5 then 12 items","12") == 0
        assert grade("#### 12 because yes","12") == 0
        assert grade("12","12") == 1
        print("PASS math parser")
        return
    if not args.out:
        parser.error("--out is required")
    rows,cuts = build_split(source_rows("train",args.source_dir),source_rows("test",args.source_dir),
                            args.train_per_client,args.cal_per_client,args.test_per_client)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as file:
        for row in rows:
            file.write(json.dumps(row,ensure_ascii=False)+"\n")
    meta = {"official_revision":REVISION,"official_sha256":SHA,"train_word_count_cutpoints":cuts,
            "assignment":"client = number of training quartile cuts exceeded; region=client//2",
            "counts":{s:sum(r["split"]==s for r in rows) for s in ["train","cal","test"]},
            "manifest_sha256":sha(args.out.read_bytes()),"source_sha256":sha(Path(__file__).read_bytes())}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta))


if __name__=="__main__":
    main()
