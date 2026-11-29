"""Compare short formal action representations on held-out GSM8K with fixed weights."""
import argparse
import ast
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import operator
from pathlib import Path
import re
import time

ARMS=("brief","number","expression")
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
DECIMAL=re.compile(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?\.?")
SIMPLE=re.compile(r"[0-9+*/(). \-]+")
CONTRACTS={
    "number":"Solve the math problem. Return only the numerical answer on one line, without prose, label, or units.",
    "expression":"Solve the math problem. Return a single arithmetic expression on one line that evaluates exactly to the numerical answer. Use only numbers, parentheses, +, -, *, and /. An example of the format is (5+7)*2. Do not output a sentence, equals sign, Markdown, or code block."
}


def literal(text):
    t=text.strip()
    if not DECIMAL.fullmatch(t):
        return None
    try:
        return Fraction(Decimal(t.rstrip(".").replace(",","")))
    except InvalidOperation:
        return None


def expression(text):
    line=text.strip()
    direct=literal(line)
    if direct is not None:
        return direct,False
    if len(line)>256 or not SIMPLE.fullmatch(line):
        return None,False
    try:
        tree=ast.parse(line,mode="eval")
        if sum(1 for _ in ast.walk(tree))>64:
            return None,False
        def visit(node):
            if isinstance(node,ast.Constant) and type(node.value) in (int,float):
                digits=ast.get_source_segment(line,node)
                if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?",digits or ""):
                    raise ValueError("Invalid numeric literal")
                return Fraction(Decimal(digits))
            if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
                a=visit(node.operand)
                return -a if type(node.op)==ast.USub else a
            if isinstance(node,ast.BinOp) and type(node.op) in OPS:
                val=OPS[type(node.op)](visit(node.left),visit(node.right))
                if val.numerator.bit_length()>256 or val.denominator.bit_length()>256:
                    raise ValueError("Expression value exceeds limit")
                return val
            raise ValueError("Valid arithmetic only")
        return visit(tree.body),any(isinstance(node,ast.BinOp) for node in ast.walk(tree))
    except (SyntaxError,ValueError,ZeroDivisionError,InvalidOperation,RecursionError,OverflowError):
        return None,False


def prompt(tok,doc,contract):
    from math_data import format_prompt
    if contract=="brief":
        return format_prompt(tok,doc["question"])
    return tok.apply_chat_template([{"role":"user","content":doc["question"]+"\n\n"+CONTRACTS[contract]}],
               tokenize=False,add_generation_prompt=True,enable_thinking=False)


def run(args):
    import os
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD","spawn")
    from math_data import grade,parse_answer
    from bench import stable_seed,counters
    from vllm import LLM,SamplingParams
    import torch,vllm
    args.out.mkdir(parents=True,exist_ok=False)
    data=args.data.read_bytes()
    items=[json.loads(line) for line in data.decode().splitlines()]
    if len(items)!=32 or len({x["id"] for x in items})!=32:
        raise ValueError("Frozen cohort has 32 unique inputs")
    opts={"model":str(args.model.resolve()),"dtype":"bfloat16","max_model_len":1024,"max_num_seqs":4,
          "enable_prefix_caching":False,"gpu_memory_utilization":.65,"disable_log_stats":False,
          "enforce_eager":False,"trust_remote_code":False,"seed":1280331,"generation_config":"vllm",
          "worker_extension_cls":"bench_worker.PilotWorker"}
    if args.engine=="mtp1":
        opts["speculative_config"]={"method":"mtp","num_speculative_tokens":1}
    frozen=json.loads(json.dumps(opts))
    llm=LLM(**opts)
    installed=llm.collective_rpc("pilot_set_version",args=(str(args.archive.resolve()),"cloud"))
    tok=llm.get_tokenizer()
    (args.out/"manifest.json").write_text(json.dumps({"engine":args.engine,"options":frozen,"installed":installed,
        "torch":torch.__version__,"vllm":vllm.__version__,"gpu":torch.cuda.get_device_name(),
        "data_sha256":hashlib.sha256(data).hexdigest(),"instrument_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "archive_sha256":hashlib.sha256(args.archive.read_bytes()).hexdigest(),"caps":256,
        "mode":"strict separate scoring contracts; direct and arithmetic expression end after first line; all same numeric gold"},
        indent=2)+"\n")
    def one(doc,contract,warming=False):
        ids=tok(prompt(tok,doc,contract),add_special_tokens=False)["input_ids"]
        stop=None if contract=="brief" else ["\n"]
        seeds=[stable_seed("r128",doc["id"],i) for i in range(4)]
        sp=[SamplingParams(temperature=1.,top_p=1.,top_k=-1,max_tokens=32 if warming else 256,min_tokens=1,
              stop=stop,seed=seed) for seed in seeds]
        c0=counters(llm)
        t=time.perf_counter()
        results=llm.generate([{"prompt_token_ids":ids}]*4,sp,use_tqdm=False)
        elapsed=time.perf_counter()-t
        c1=counters(llm)
        tt=time.perf_counter()
        gold=Fraction(Decimal(str(parse_answer(doc["answer"]))))
        rows=[]
        for result in results:
            answer=result.outputs[0]
            is_expression=False
            if contract=="brief":
                score=grade(answer.text,doc["answer"])
                valid=parse_answer(answer.text) is not None
            else:
                if contract=="number":
                    val=literal(answer.text)
                else:
                    val,is_expression=expression(answer.text)
                valid=val is not None
                score=int(val==gold)
            rows.append({"text":answer.text,"token_ids":list(answer.token_ids),"finish":answer.finish_reason,
                         "score":score,"parseable":valid,"arithmetic_executed":is_expression})
        score_s=time.perf_counter()-tt
        if len(rows)!=4:
            raise ValueError("Incomplete group")
        return {"contract":contract,"id":doc["id"],"client":doc["client"],"n_prompt_tokens":len(ids),
                "engine":args.engine,"seeds":seeds,"duration_s":elapsed,"score_s":score_s,"spec":[c1.get(key,0)-c0.get(key,0) for key in
                ("num_drafts","num_draft_tokens","num_accepted_tokens")],"answers":rows}
    dummy={"id":"preflight","question":"Mira has 7 books and buys 4 more. How many books does she have?","answer":"11","client":0}
    for mode in ARMS:
        print("warmup",mode,one(dummy,mode,True)["duration_s"],flush=True)
    with (args.out/"controls.jsonl").open("x") as out:
        for i,doc in enumerate(items):
            # Each mode appears at all three order positions.
            order=ARMS[i%3:]+ARMS[:i%3]
            if args.engine=="mtp1":
                order=order[::-1]
            for mode in order:
                result=one(doc,mode)
                print(json.dumps(result,ensure_ascii=False,separators=(",",":")),file=out,flush=True)
                print(doc["id"],mode,round(result["duration_s"],4),[a["score"] for a in result["answers"]],result["spec"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",choices=("ar","mtp1"))
    for name in ("model","archive","data","out"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        assert expression("0.5+1/3")== (Fraction(5,6),True)
        assert expression("((5+7)*2)/3")== (Fraction(8),True)
        assert expression("-1,200.")== (Fraction(-1200),False)
        for text in ["2**3","1//5","1/0","1 # abc","__import__('os')","0;0","(-1,2)"]:
            assert expression(text)==(None,False),text
        print("PASS exact rational arithmetic and operation whitelist")
        return
    if not all((a.model,a.archive,a.data,a.out,a.engine)):
        p.error("missing arguments")
    run(a)


if __name__=="__main__":
    main()
