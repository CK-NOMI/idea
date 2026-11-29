"""Evaluate one supervised checkpoint with paired-seed HF or vLLM AR rollouts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import time


CONDITIONS = ("brief", "expression", "bytecode")
ROUTES = ("text", "program", "invalid")


def file_sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_rows(path):
    rows = []
    seen = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        ident = row.get("id")
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError(f"Missing, invalid, or duplicate id at line {line_no}")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Missing question at line {line_no}")
        if not isinstance(row.get("gold"), (str, int)) or type(row["gold"]) is bool:
            raise ValueError(f"Missing numeric gold at line {line_no}")
        if type(row.get("client")) is not int or row["client"] < 0:
            raise ValueError(f"Invalid client at line {line_no}")
        if "region" in row and (type(row["region"]) is not int or row["region"] < 0):
            raise ValueError(f"Invalid region at line {line_no}")
        seen.add(ident)
        rows.append({key: row[key] for key in ("id", "question", "gold", "client", "region")
                     if key in row})
    if not rows or (any("region" in row for row in rows) and
                    not all("region" in row for row in rows)):
        raise ValueError("Need a nonempty cohort and consistent region annotations")
    return rows


def group_seed(seed, ident):
    return int.from_bytes(sha256(f"r129-hf-ar:{seed}:{ident}".encode("utf-8")).digest()[:8],
                          "big") % 2**63


def trim_ids(ids, prompt_ids, eos_id, max_tokens):
    if list(ids[:len(prompt_ids)]) != prompt_ids:
        raise ValueError("Output sequence has the wrong causal prompt")
    generated = list(ids[len(prompt_ids):])
    if not 0 < len(generated) <= max_tokens:
        raise ValueError("Out-of-contract completion length")
    if eos_id in generated:
        return generated[:generated.index(eos_id) + 1], "eos"
    if len(generated) != max_tokens:
        raise ValueError("Generation stopped before cap without an EOS")
    return generated, "length"


def parse_generation(rows, prompt_ids, expected_count, eos_id, max_tokens, tokenizer,
                     condition, row, score_completion):
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} answers, got {len(rows)}")
    answers = []
    for ids in rows:
        tokens, finish = trim_ids(ids, prompt_ids, eos_id, max_tokens)
        # EOS is counted as generated even though the scorer sees the decoded text without it.
        decoded = tokenizer.decode(tokens, skip_special_tokens=True)
        outcome = score_completion(row, condition, decoded)
        if (type(outcome["correct"]) is not bool or type(outcome["valid"]) is not bool
            or outcome["route"] not in ROUTES
            or not (outcome["value"] is None or isinstance(outcome["value"], str))
            or (outcome["correct"] and not outcome["valid"])):
            raise ValueError(f"Scorer broke its contract for {row['id']}")
        answers.append({"text": decoded, "token_ids": tokens, "finish": finish, **outcome})
    return answers


def nearest_quantile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summarize_groups(groups):
    answers = [ans for group in groups for ans in group["answers"]]
    finish = Counter(ans["finish"] for ans in answers)
    routes = Counter(ans["route"] for ans in answers)
    scores = [int(ans["correct"]) for ans in answers]
    times = [group["group_s"] for group in groups]
    sizes = [len(ans["token_ids"]) for ans in answers]
    return {
        "groups": len(groups), "answers": len(answers),
        "correct": sum(scores), "accuracy": sum(scores) / len(scores),
        "valid": sum(ans["valid"] for ans in answers),
        "wrong_but_valid": sum(ans["valid"] and not ans["correct"] for ans in answers),
        "pass_at_group_size": sum(any(a["correct"] for a in g["answers"]) for g in groups) / len(groups),
        "mixed_reward_groups": sum(0 < sum(x["correct"] for x in g["answers"]) < len(g["answers"])
                                   for g in groups),
        "total_output_tokens_including_eos": sum(sizes),
        "output_tokens_p50": median(sizes), "output_tokens_p95": nearest_quantile(sizes, .95),
        "longest_answer_tokens": max(sizes),
        "routes": {k: routes[k] for k in ROUTES},
        "finish": {k: finish[k] for k in ("eos", "length")},
        "wall_s": sum(times), "group_p50_s": median(times),
        "group_p95_s": nearest_quantile(times, .95), "group_max_s": max(times),
        "sum_prompt_s": sum(g["prompt_s"] for g in groups),
        "sum_input_transfer_s": sum(g["input_transfer_s"] for g in groups),
        "sum_generate_s": sum(g["generate_s"] for g in groups),
        "sum_output_transfer_s": sum(g["output_transfer_s"] for g in groups),
        "sum_score_s": sum(g["score_s"] for g in groups),
    }


def identifier(path, collect_weights=False):
    if path.is_file():
        return {"location": str(path.resolve()), "sha256": file_sha(path)}
    files = {}
    for leaf in sorted(path.iterdir()):
        names = {"config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json", "adapter_config.json",
                 "tokenizer.model", "merges.txt", "vocab.json"}
        is_weight = leaf.name.endswith(".safetensors") or leaf.name.startswith("pytorch_model") or leaf.name == "adapter_model.bin"
        if leaf.is_file() and (leaf.name in names or leaf.name.endswith(".index.json")
                              or (collect_weights and is_weight)):
            files[leaf.name] = {"sha256": file_sha(leaf), "bytes": leaf.stat().st_size}
    if not files:
        raise ValueError(f"No recognizable local artifacts at {path}")
    return {"location": str(path.resolve()), "files": files}


def eval_group(row, config, model, tokenizer, device, seed, condition,
               torch, clock, prompt_text, score_completion):
    begin = clock()
    # The renderer is given only public task content, even if its contract accepts a full row.
    public = {key: value for key, value in row.items() if key != "gold"}
    prompt = prompt_text(tokenizer, public, condition)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    source_ids = inputs["input_ids"][0].tolist()
    prompt_s = clock() - begin

    boundary = clock()
    ids = inputs["input_ids"].to(device)
    mask = inputs["attention_mask"].to(device)
    transfer_in_s = clock() - boundary

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    boundary = clock()
    with torch.inference_mode():
        generated = model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
    generate_s = clock() - boundary

    boundary = clock()
    sequences = generated.cpu().tolist()
    transfer_out_s = clock() - boundary
    boundary = clock()
    answers = parse_generation(sequences, source_ids, config.num_return_sequences,
                               config.eos_token_id, config.max_new_tokens, tokenizer,
                               condition, row, score_completion)
    score_s = clock() - boundary
    end = clock()
    return {
        "id": row["id"], "client": row["client"], "condition": condition,
        **({"region": row["region"]} if "region" in row else {}),
        "seed": seed, "n_prompt_tokens": len(source_ids), "prompt_token_ids": source_ids,
        "n_generated_tokens": sum(len(a["token_ids"]) for a in answers),
        "longest_answer_tokens": max(len(a["token_ids"]) for a in answers),
        "prompt_s": prompt_s, "input_transfer_s": transfer_in_s, "generate_s": generate_s,
        "output_transfer_s": transfer_out_s, "score_s": score_s, "group_s": end - begin,
        "answers": answers,
    }


def attach_adapter(model, path):
    if path.is_file() and path.suffix in {".pt", ".pth"}:
        from sft import load_adapter
        adjusted = load_adapter(model, path)
        return adjusted if adjusted is not None else model
    if not path.is_dir():
        raise ValueError("Expected a custom .pt/.pth file or a local PEFT adapter directory")
    from peft import PeftModel
    return PeftModel.from_pretrained(model, str(path), is_trainable=False)


def eval_group_vllm(row, llm, tokenizer, opts, seed, condition,
                    prompt_text, score_completion, sampling_params, max_model_len):
    begin = time.perf_counter()
    public = {key: value for key, value in row.items() if key != "gold"}
    prompt = prompt_text(tokenizer, public, condition)
    source_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    prompt_s = time.perf_counter() - begin
    if len(source_ids) + opts["max_new_tokens"] > max_model_len:
        raise ValueError(f"Prompt plus output budget exceeds max_model_len for {row['id']}")
    member_seeds = [group_seed(seed, i) % (2**31 - 1) for i in range(opts["num_return_sequences"])]
    sp = [sampling_params(temperature=opts["temperature"], top_p=opts["top_p"], top_k=-1,
                          max_tokens=opts["max_new_tokens"], seed=member_seed,
                          stop_token_ids=[opts["eos_token_id"]], ignore_eos=True)
          for member_seed in member_seeds]
    batch = [{"prompt_token_ids": source_ids} for _ in sp]
    boundary = time.perf_counter()
    results = llm.generate(batch, sp, use_tqdm=False)
    generate_s = time.perf_counter() - boundary
    sequences = []
    native_finishes = []
    for result in results:
        if list(result.prompt_token_ids) != source_ids or not result.finished or len(result.outputs) != 1:
            raise ValueError(f"Unexpected vLLM output for {row['id']}")
        item = result.outputs[0]
        native_finishes.append(item.finish_reason)
        sequences.append(source_ids + list(item.token_ids))
    boundary = time.perf_counter()
    answers = parse_generation(sequences, source_ids, opts["num_return_sequences"],
                               opts["eos_token_id"], opts["max_new_tokens"], tokenizer,
                               condition, row, score_completion)
    for ans, finish in zip(answers, native_finishes):
        expected = "stop" if ans["finish"] == "eos" else "length"
        if finish != expected:
            raise ValueError(f"Unexpected finish reason {finish!r}; expected {expected!r}")
        ans["engine_finish"] = finish
    score_s = time.perf_counter() - boundary
    return {
        "id": row["id"], "client": row["client"], "condition": condition,
        **({"region": row["region"]} if "region" in row else {}),
        "seed": seed, "member_seeds": member_seeds,
        "n_prompt_tokens": len(source_ids), "prompt_token_ids": source_ids,
        "n_generated_tokens": sum(len(a["token_ids"]) for a in answers),
        "longest_answer_tokens": max(len(a["token_ids"]) for a in answers),
        "prompt_s": prompt_s, "generate_s": generate_s, "score_s": score_s,
        "input_transfer_s": 0., "output_transfer_s": 0.,
        "group_s": time.perf_counter() - begin,
        "answers": answers,
    }


def run(args):
    import torch
    import transformers
    from contracts import prompt_text, score_completion

    all_rows = load_rows(args.data)
    rows = all_rows[:args.limit] if args.limit is not None else all_rows
    torch_device = torch.device(args.device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    dtype_name = args.dtype or ("bfloat16" if torch_device.type == "cuda" else "float32")
    if torch_device.type == "cuda" and dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA device lacks bfloat16 support")
    if args.backend == "vllm" and (torch_device.type != "cuda" or torch_device.index not in (None, 0)):
        raise ValueError("vLLM preflight uses the first already-visible CUDA device")

    def clock():
        if torch_device.type == "cuda" and args.backend == "hf":
            torch.cuda.synchronize(torch_device)
        return time.perf_counter()

    # Fail safely rather than using logged results as a scratch directory.
    args.out.mkdir(parents=True, exist_ok=False)
    fingerprints_t = time.perf_counter()
    base = identifier(args.model, collect_weights=True)
    tok_path = args.tokenizer or args.model
    tokenizer_input = base if tok_path == args.model else identifier(tok_path)
    adapter = identifier(args.adapter, collect_weights=True) if args.adapter else None
    fingerprints_s = time.perf_counter() - fingerprints_t

    vllm_version = None
    engine_options = None
    if args.backend == "hf":
        from transformers import AutoTokenizer, GenerationConfig, Qwen3_5ForConditionalGeneration
        if torch_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(torch_device)
        start = clock()
        tokenizer = AutoTokenizer.from_pretrained(str(tok_path), local_files_only=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(args.model), local_files_only=True, dtype=getattr(torch, dtype_name),
            attn_implementation="eager")
        model = model.to(torch_device)
        if args.adapter:
            model = attach_adapter(model, args.adapter).to(torch_device)
        model.eval()
        name = "hf_transformers_ar"
    else:
        if args.adapter:
            raise ValueError("vLLM needs the adapter merged into the model checkpoint")
        import vllm
        from vllm import LLM, SamplingParams
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        vllm_version = vllm.__version__
        engine_options = {
            "dtype": dtype_name, "max_model_len": args.max_model_len,
            "max_num_seqs": args.group_size, "enable_prefix_caching": False,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "disable_log_stats": False, "enforce_eager": False,
            "trust_remote_code": False, "seed": args.seed % (2**31-1),
            "generation_config": "vllm",
        }
        start = clock()
        llm = LLM(model=str(args.model), tokenizer=str(tok_path), **engine_options)
        tokenizer = llm.get_tokenizer()
        name = "vllm_ar"
    load_s = clock() - start
    eos_id = tokenizer.eos_token_id
    if not isinstance(eos_id, int) or eos_id < 0:
        raise ValueError("A single tokenizer EOS id is required across all contracts")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    options = {"do_sample": True, "temperature": 1., "top_p": 1., "top_k": 0,
               "max_new_tokens": args.max_new_tokens, "num_return_sequences": args.group_size,
               "eos_token_id": eos_id, "pad_token_id": pad_id, "use_cache": True}
    warm_options = {**options, "max_new_tokens": min(16, args.max_new_tokens)}
    if args.backend == "hf":
        hf_configs = {False:GenerationConfig(**options), True:GenerationConfig(**warm_options)}

    def one(row, warmup=False):
        seed = group_seed(args.seed, row["id"])
        if args.backend == "hf":
            return eval_group(row, hf_configs[warmup], model, tokenizer, torch_device,
                              seed, args.condition, torch, clock, prompt_text, score_completion)
        return eval_group_vllm(row, llm, tokenizer, warm_options if warmup else options,
                               seed, args.condition, prompt_text, score_completion,
                               SamplingParams, args.max_model_len)

    synthetic = {"id":"r129_synthetic_warmup", "question":"Mira has 7 books and buys 4 more. How many books does she have?",
                 "gold":"11", "client":0}
    warm = one(synthetic, warmup=True)
    uses_allocator = torch_device.type == "cuda" and args.backend == "hf"
    save_json(args.out / "manifest.json", {
        "condition": args.condition, "engine": name, "dataset_sha256": file_sha(args.data),
        "cohort_size": len(all_rows), "evaluated_group_count": len(rows), "limit": args.limit,
        "evaluator_sha256": file_sha(Path(__file__)),
        "contracts_sha256": file_sha(Path(__file__).with_name("contracts.py")),
        "model": base, "tokenizer": tokenizer_input, "adapter": adapter,
        "torch": torch.__version__, "transformers": transformers.__version__, "vllm": vllm_version,
        "dtype": dtype_name, "device": str(torch_device),
        "gpu": torch.cuda.get_device_name(torch_device) if torch_device.type == "cuda" else None,
        "seed_root": args.seed,
        "seed_contract": "SHA256 of fixed experiment id, root seed and question id. HF samples a four-row batch; vLLM gives each member a deterministically derived seed.",
        "sampling": options, "vllm_engine_options": engine_options,
        "vllm_top_k": -1 if vllm_version else None,
        "vllm_ignore_implicit_eos": True if vllm_version else None,
        "weights_load_s": load_s, "fingerprint_s": fingerprints_s,
        "warmup_group_s": warm["group_s"],
        "group_timing_contract": "Paired local serial groups. group_s includes rendering, tokenization, generation, transfers, decoding and grading. Excludes load, warmup and JSON writes. vLLM transfers are inside the blocking generate call and not separately estimated. Per-answer token counts are trimmed at first EOS; no per-answer timing.",
        "memory_contract": ("Parent CUDA allocator peak includes loading, warmup and evaluation." if uses_allocator
                            else "CUDA worker allocation is opaque to this evaluator; scalar is null."),
    })

    outputs = []
    by_client = defaultdict(list)
    by_region = defaultdict(list)
    with (args.out / "groups.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            result = one(row)
            outputs.append(result)
            by_client[row["client"]].append(result)
            if "region" in row:
                by_region[row["region"]].append(result)
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            print(row["id"], round(result["group_s"], 4),
                  [int(a["correct"]) for a in result["answers"]], flush=True)

    clients = {str(k): summarize_groups(v) for k, v in sorted(by_client.items())}
    regions = {str(k): summarize_groups(v) for k, v in sorted(by_region.items())}
    total = summarize_groups(outputs)
    save_json(args.out / "summary.json", {
        **total, "condition": args.condition, "engine": name,
        "per_client": clients, "per_region": regions,
        "worst_client_accuracy": min(s["accuracy"] for s in clients.values()),
        "worst_region_accuracy": min((s["accuracy"] for s in regions.values()), default=None),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(torch_device) if uses_allocator else None,
        "complete": len(outputs) == len(rows),
    })


def self_test():
    class TinyTokenizer:
        @staticmethod
        def decode(ids, skip_special_tokens):
            assert skip_special_tokens
            return str(ids[0])

    def scorer(row, condition, text):
        assert condition == "brief"
        return {"correct": text == row["gold"], "valid": True, "route": "text", "value": text}

    assert group_seed(6, "test-1") == group_seed(6, "test-1")
    assert group_seed(6, "test-1") != group_seed(6, "test-2")
    assert trim_ids([8, 9, 21, 1, 0], [8, 9], 1, 3) == ([21, 1], "eos")
    assert trim_ids([8, 9, 21, 22, 23], [8, 9], 1, 3) == ([21, 22, 23], "length")
    for wrong in ([8, 6, 21, 1], [8, 9, 21]):
        try:
            trim_ids(wrong, [8, 9], 1, 3)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted malformed generation")
    answers = parse_generation([[8, 9, 21, 1, 0], [8, 9, 23, 24, 25]],
                               [8, 9], 2, 1, 3, TinyTokenizer(), "brief", {"gold":"21"}, scorer)
    mock = {"group_s": 2., "generate_s": 1., "prompt_s": .1,
            "input_transfer_s": .1, "output_transfer_s": .1, "score_s": .4, "answers":answers}
    summary = summarize_groups([mock, {**mock, "group_s": 3.}])
    assert summary["accuracy"] == .5 and summary["mixed_reward_groups"] == 2
    assert summary["finish"] == {"eos":2,"length":2}
    assert summary["total_output_tokens_including_eos"] == 10 and summary["group_p95_s"] == 3.
    print("PASS paired question seed, EOS trim and length cap, malformed output and grouped metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "adapter", "data", "out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.65)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=1290420)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not all((args.model, args.data, args.out, args.condition)):
        parser.error("--model, --data, --out and --condition are required")
    if args.group_size < 1 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("limit, group size and max new tokens must be positive")
    if args.max_model_len < 1 or not 0. < args.gpu_memory_utilization < 1.:
        parser.error("invalid vLLM context limit or memory fraction")
    run(args)


if __name__ == "__main__":
    main()
