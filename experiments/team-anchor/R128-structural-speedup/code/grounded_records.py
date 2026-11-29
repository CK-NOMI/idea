"""Audit how often official GSM8K training annotations contain input-grounded arithmetic traces."""
from collections import Counter
import argparse
import ast
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from action_screen import OPS, expression, literal, SIMPLE

TAG=re.compile(r"<<([^<>]+)>>")
NUM=re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
CONVENTION=tuple(map(Fraction,(0,1,2,7,12,24,60,100,365)))
SIGN={ast.Add:"+",ast.Sub:"-",ast.Mult:"*",ast.Div:"/"}
PARSE_SCHEMA="Operands use q<i> for the ith question number, r<i> for a verified earlier result, and c<i> for a fixed allowed constant. The last register is the numeric answer."


def bind(expression_text, question, registers, allowed):
    text=expression_text.strip().replace(",","")
    if len(text)>256 or not SIMPLE.fullmatch(text):
        raise ValueError("unsupported annotation syntax")
    root=ast.parse(text,mode="eval")
    if sum(1 for _ in ast.walk(root))>64: raise ValueError("oversized expression")
    def recurse(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            val=Fraction(Decimal(ast.get_source_segment(text,node)))
            if val in registers:
                return ("r",len(registers)-1-registers[::-1].index(val))
            if val in question:
                return ("q",question.index(val))
            if val in allowed:
                return ("c",allowed.index(val))
            raise ValueError("ungrounded literal")
        if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
            arg=recurse(node.operand)
            return arg if type(node.op)==ast.UAdd else ("neg",arg)
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            return (SIGN[type(node.op)],recurse(node.left),recurse(node.right))
        raise ValueError("invalid arithmetic syntax")
    return recurse(root.body)


def execute(cmd, q, regs, constants):
    op,*args=cmd
    if op in {"q","r","c"}:
        end={"q":q,"r":regs,"c":constants}[op]
        if len(args)!=1 or type(args[0])!=int or not 0<=args[0]<len(end):
            raise ValueError("invalid register reference")
        return end[args[0]],op=="q",False
    if op=="neg" and len(args)==1:
        val,refs,binary=execute(args[0],q,regs,constants)
        return -val,refs,binary
    inv={sign:OPS[op] for op,sign in SIGN.items()}
    if op not in inv or len(args)!=2: raise ValueError("invalid operation")
    left,lr,_=execute(args[0],q,regs,constants)
    right,rr,_=execute(args[1],q,regs,constants)
    val=inv[op](left,right)
    if max(val.numerator.bit_length(),val.denominator.bit_length())>256:raise ValueError("numeric bound exceeded")
    return val,lr or rr,True


def compact(cmd):
    op,*args=cmd
    if op in {"q","r","c"}:return f"{op}{args[0]}"
    if op=="neg":return f"(-{compact(args[0])})"
    return "("+compact(args[0])+op+compact(args[1])+")"


def extract(row,allowed):
    q=[literal(m.group()) for m in NUM.finditer(row["question"])]
    output=row["answer"]
    tags=TAG.findall(output)
    if not tags or not q:
        return None,"missing question number or annotation"
    if "####" not in output: return None,"no gold marker"
    gold=literal(output.rsplit("####",1)[1])
    if gold is None:return None,"no numeric gold"
    regs=[]
    cmds=[]
    useful=[]
    operation=False
    for tag in tags:
        left,equal,right=tag.partition("=")
        ref=literal(right) if equal else None
        if ref is None:return None,"unusable annotated target"
        try:
            cmd=bind(left,q,regs,allowed)
            val,use,binary=execute(cmd,q,regs,allowed)
            def prior(a):
                if a[0]=="r": return useful[a[1]]
                return any(prior(x) for x in a[1:] if isinstance(x,(list,tuple)))
            use=use or prior(cmd)
        except (ValueError,ArithmeticError,SyntaxError,RecursionError):
            return None,"invalid or ungrounded calculation"
        if val!=ref:return None,"wrong arithmetic label"
        regs.append(val);cmds.append(cmd);useful.append(use)
        operation=operation or binary
    if regs[-1]!=gold:return None,"final annotated result differs from gold"
    if not useful[-1] or not operation:return None,"no supported linked calculation"
    return {"program":";".join(compact(cmd) for cmd in cmds),"actions":len(cmds),"answer":str(regs[-1])},"success"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("tokenizer","out","records"):p.add_argument("--"+x,type=Path,required=True)
    a=p.parse_args()
    from tokenizers import Tokenizer
    from math_data import source_rows, REVISION
    toksha=hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()
    assert toksha=="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    tok=Tokenizer.from_file(str(a.tokenizer))
    table=source_rows("train",None)
    inp=lambda s:len(tok.encode(s,add_special_tokens=False).ids)
    old_all=0
    options={"question_operands_only":(),"with_fixed_constants":CONVENTION}
    totals={k:Counter() for k in options}
    stats={k:[] for k in options}
    with a.records.open("x") as f:
        for idx,row in enumerate(table):
            n=inp(row["answer"])
            old_all+=n
            status={}
            for kind,allowed in options.items():
                record,reason=extract(row,allowed)
                totals[kind][reason]+=1
                if record:
                    record["old_k"]=n
                    record["program_k"]=inp(record["program"])
                    stats[kind].append(record)
                status[kind]={"reason":reason,"record":record}
            print(json.dumps({"id":f"train-{idx}",**status},separators=(",",":")),file=f)
    result={"scope":"Training annotations only, no language model training, execution timing, or quality. Canonical tokenization of the program alone (no prompt, traces, executor time or templates), paired to full GSM8K training explanations with annotated calculators. These labels are arithmetic-and-operand certificates, which do not establish that all problem semantics were used correctly.",
            "schema":PARSE_SCHEMA,"allowed_constants":list(map(str,CONVENTION)),"upstream_revision":REVISION,
            "tokenizer_sha256":toksha,"total_training_examples":len(table),"all_original_explanation_tokens":old_all,
            "source_token_counts_include_annotations":True,"results":{}}
    for k,rows in stats.items():
        orig=sum(r["old_k"] for r in rows)
        program=sum(r["program_k"] for r in rows)
        result["results"][k]={"outcomes":totals[k],"n":len(rows),"coverage":len(rows)/len(table),
                "eligible_original_tokens":orig,"eligible_program_tokens":program,"median_program_tokens":median(r["program_k"] for r in rows),
                "eligible_only_token_ratio":orig/program,"all_train_token_ratio_if_original_fallback":old_all/(old_all-orig+program)}
    with a.out.open("x") as f: json.dump(result,f,indent=2);f.write("\n")


if __name__=="__main__":
    main()
