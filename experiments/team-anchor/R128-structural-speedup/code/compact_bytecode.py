"""Compile audited grounded programs to short, independently decodable arithmetic bytecode."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import string

from grounded_extensions import PATTERN, expand_number
from grounded_records import CONVENTION, TAG, extract, SIGN, execute, NUM, literal

REFS={"q":string.ascii_lowercase,"r":string.ascii_uppercase,"c":string.digits}
OP=set(SIGN.values())


def ast_to_op(node):
    if isinstance(node,ast.Name) and re.fullmatch(r"[qrc]\d+",node.id):
        k=node.id[0]
        i=int(node.id[1:])
        if i>=len(REFS[k]):
            raise ValueError("single-character operand capacity exceeded")
        return REFS[k][i]
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        return "~"+ast_to_op(node.operand)
    if isinstance(node,ast.BinOp) and type(node.op) in SIGN:
        return SIGN[type(node.op)]+ast_to_op(node.left)+ast_to_op(node.right)
    raise ValueError("invalid symbolic expression")


def encode(program):
    return ";".join(ast_to_op(ast.parse(part,mode="eval").body) for part in program.split(";"))


def decode(wire):
    nodes=[]
    for part in wire.split(";"):
        def read(i):
            if i>=len(part):raise ValueError("truncated action")
            code=part[i]
            if code in OP:
                left,j=read(i+1)
                right,k=read(j)
                return (code,left,right),k
            if code=="~":
                v,j=read(i+1)
                return ("neg",v),j
            for kind,table in REFS.items():
                if code in table:return (kind,table.index(code)),i+1
            raise ValueError("unknown action byte")
        value,width=read(0)
        if width!=len(part):raise ValueError("surplus action bytes")
        nodes.append(value)
    return nodes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer","out","records"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    from math_data import source_rows,REVISION
    from tokenizers import Tokenizer
    assert hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()=="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    assert encode("(q0+q1);(r0*c1)")=="+ab;*A1"
    assert decode("+ab;*A1")==[("+",("q",0),("q",1)),("*",("r",0),("c",1))]
    for invalid in ("+","a+bc","_","a;"):
        try:decode(invalid)
        except ValueError:pass
        else:raise AssertionError(invalid)
    tok=Tokenizer.from_file(str(a.tokenizer))
    nt=lambda x:len(tok.encode(x,add_special_tokens=False).ids)
    train=source_rows("train",None)
    ledger=Counter()
    with a.records.open("x") as handle:
        for i,row in enumerate(train):
            base=nt(TAG.sub("",row["answer"]))
            ledger["original_cohort_tokens"]+=base
            question=PATTERN.sub(expand_number,row["question"])
            record,reason=extract({**row,"question":question},CONVENTION)
            if record is None:
                ledger["uncovered_initial"]+=1
                continue
            try:
                wire=encode(record["program"])
                actions=decode(wire)
                inputs=[literal(m.group()) for m in NUM.finditer(question)]
                regs=[]
                for stmt in actions:
                    val,_,_=execute(stmt,inputs,regs,CONVENTION)
                    regs.append(val)
                if str(regs[-1])!=record["answer"]:raise ValueError("Roundtrip value differs")
            except ValueError:
                ledger["bytecode_error"]+=1
                continue
            short=nt(wire)
            ledger.update({"covered":1,"original_covered_tokens":base,"infix_record_tokens":nt(record["program"]),"bytecode_record_tokens":short})
            row_out={"id":f"train-{i}","wire":wire,"verified_answer":record["answer"],"certificate_source":"training annotation plus fixed input-binding rule","original_plain_tokens":base,"bytecode_tokens":short}
            print(json.dumps(row_out,separators=(",",":")),file=handle)
    cost=ledger["original_cohort_tokens"]-ledger["original_covered_tokens"]+ledger["bytecode_record_tokens"]
    result={"scope":"Canonical training-label tokens only, calculator annotations removed from reference text. Gold was used to validate training labels, never to supply test operands. Excludes question-format overhead, model prediction, rollout, training compute, real tools and networking. Roundtrip ensures numeric arithmetic and operand types, not proof of semantic correctness of natural-language translation.",
            "revision":REVISION,"train_count":len(train),"ledger":ledger,"all_corpus_tokens_with_unchanged_text_fallback":cost,
            "corpus_label_token_ratio":ledger["original_cohort_tokens"]/cost,
            "eligible_explanation_vs_bytecode_token_ratio":ledger["original_covered_tokens"]/ledger["bytecode_record_tokens"]}
    with a.out.open("x") as f:json.dump(result,f,indent=2);f.write("\n")


if __name__=="__main__":
    main()
