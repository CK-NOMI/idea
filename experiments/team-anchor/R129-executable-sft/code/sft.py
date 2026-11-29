"""Paired modest-budget Qwen supervised fine-tuning with a frozen base and rank-r MLP adapters."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import torch
import torch.nn.functional as F

from contracts import CONDITIONS, prompt_text
from math_data import sha


TARGETS = ("gate_proj", "up_proj", "down_proj")


class Adapter(torch.nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        opts = {"dtype": torch.float32, "device": base.weight.device}
        self.a = torch.nn.Parameter(torch.empty(rank, base.in_features, **opts))
        self.b = torch.nn.Parameter(torch.zeros(base.out_features, rank, **opts))
        torch.nn.init.kaiming_uniform_(self.a, a=5 ** .5)

    def forward(self, x):
        a, b = self.a.to(x.dtype), self.b.to(x.dtype)
        return self.base(x) + self.scale * F.linear(F.linear(x, a), b)


def attach(model, rank, alpha):
    names = [
        name for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and name.split(".")[-1] in TARGETS
        and ".language_model.layers." in name
    ]
    if not names:
        raise ValueError("No Qwen language-model MLP layers matched")
    adapters = {}
    for name in names:
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        wrapper = Adapter(getattr(parent, child_name), rank, alpha)
        setattr(parent, child_name, wrapper)
        adapters[name] = wrapper
    return adapters


def load_adapter(model, checkpoint):
    pack = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.requires_grad_(False)
    adapters = attach(model, pack["rank"], pack["alpha"])
    if set(adapters) != set(pack["adapters"]):
        raise ValueError("Adapter keys do not match model")
    with torch.no_grad():
        for name, layer in adapters.items():
            layer.a.copy_(pack["adapters"][name]["a"])
            layer.b.copy_(pack["adapters"][name]["b"])
    return model


def merge_adapter(base, checkpoint, out):
    from safetensors import safe_open
    from safetensors.torch import save_file

    pack = torch.load(checkpoint, map_location="cpu", weights_only=True)
    alpha_over_rank = pack["alpha"] / pack["rank"]
    shards = sorted(base.glob("*.safetensors"))
    if len(shards) != 1:
        raise ValueError("Expected one audited weight shard")
    out.mkdir(parents=True, exist_ok=False)
    weight_path = shards[0]
    patches = {name + ".weight": adapter for name, adapter in pack["adapters"].items()}
    with safe_open(str(weight_path), framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        if not patches.keys() <= keys:
            raise ValueError(f"Adapter tensor absent from base: {patches.keys()-keys}")
        tensors = {name: reader.get_tensor(name) for name in sorted(keys)}
        metadata = reader.metadata()
        for name, adapter in patches.items():
            before = tensors[name]
            delta = adapter["b"] @ adapter["a"]
            tensors[name] = (before.float() + alpha_over_rank * delta).to(before.dtype)
        mtp = sorted(k for k in keys if k.startswith("mtp."))
        if not mtp or any(k in patches for k in mtp):
            raise ValueError("Qwen native MTP tensor invariance failed before export")
        save_file(tensors, out / weight_path.name, metadata=metadata)
        with safe_open(str(out / weight_path.name), framework="pt", device="cpu") as merged:
            if set(merged.keys()) != keys or not all(torch.equal(tensors[k], merged.get_tensor(k)) for k in mtp):
                raise ValueError("Native MTP tensors did not survive the export")
    for item in base.iterdir():
        if item.is_file() and item != weight_path and not item.name.endswith(".partial"):
            shutil.copyfile(item, out / item.name)
    return {"patched_tensors": len(patches), "native_mtp_tensors_equal": len(mtp)}


def encode_example(tokenizer, row, condition, max_seq):
    prompt = tokenizer.encode(prompt_text(tokenizer, row, condition), add_special_tokens=False)
    completion = tokenizer.encode(row["targets"][condition], add_special_tokens=False)
    completion.append(tokenizer.eos_token_id)
    if not prompt or len(completion) <= 1 or len(prompt) + len(completion) > max_seq:
        raise ValueError(f"{row['id']}: prompt plus target exceeds the pinned sequence budget")
    return prompt + completion, len(prompt)


def make_batch(examples, pad):
    width = max(len(ids) for ids, _ in examples)
    input_ids = torch.full((len(examples), width), pad, dtype=torch.long)
    mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    for i, (ids, start) in enumerate(examples):
        tensor = torch.tensor(ids, dtype=torch.long)
        input_ids[i, :len(ids)] = tensor
        mask[i, :len(ids)] = 1
        labels[i, start:len(ids)] = tensor[start:]
    return input_ids, mask, labels


def loss_positions(labels):
    targets = labels[:, 1:]
    active = targets != -100
    # Hidden position i predicts token i+1. Never project the prompt/pad positions.
    counts = active.sum(dim=1)
    weights = counts[:, None].float().reciprocal().expand_as(targets)[active]
    return active, targets[active], weights


def train(args):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    import transformers

    clock = time.perf_counter
    started = clock()
    args.out.mkdir(parents=True, exist_ok=False)
    device = args.device
    use_cuda = device == "cuda"
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
    data = args.data.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Training IDs are not unique")
    random.Random(args.seed).shuffle(rows)
    n = args.steps * args.batch_size
    if not 0 < n <= len(rows):
        raise ValueError("Requested steps require more unique examples than available")
    if args.micro_batch <= 0 or args.batch_size % args.micro_batch:
        raise ValueError("Effective batch must be divisible by microbatch")
    rows = rows[:n]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    examples = [encode_example(tokenizer, row, args.condition, args.max_seq) for row in rows]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    dtype = torch.bfloat16 if use_cuda else torch.float32
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, local_files_only=True, attn_implementation="eager",
    ).to(device).requires_grad_(False).eval()
    # Re-seed after loading to make LoRA initialization explicitly independent of tokenization.
    torch.manual_seed(args.seed)
    adapters = attach(model, args.rank, args.alpha)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    manifest = {
        "model_config_sha256": sha((args.model / "config.json").read_bytes()),
        "data_sha256": sha(data), "condition": args.condition, "seed": args.seed,
        "steps": args.steps, "example_ids": [r["id"] for r in rows],
        "batch_size": args.batch_size, "micro_batch": args.micro_batch,
        "rank": args.rank, "alpha": args.alpha, "lr": args.lr, "max_seq": args.max_seq,
        "parameters_trained": sum(x.numel() for x in params), "target_modules": sorted(adapters),
        "gpu": torch.cuda.get_device_name() if use_cuda else None,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "scope": "One supervised pass over a common shuffled prefix; per-example mean NLL; EOS supervised.",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def tick():
        if use_cuda:
            torch.cuda.synchronize()
        return clock()

    kickoff = tick()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    with (args.out / "steps.jsonl").open("x") as ledger:
        for step in range(args.steps):
            batch = examples[step * args.batch_size:(step + 1) * args.batch_size]
            step_start = tick()
            optimizer.zero_grad(set_to_none=True)
            input_s = forward_s = backward_s = sum_loss = 0.0
            padded_tokens = width = label_positions = 0
            for offset in range(0, len(batch), args.micro_batch):
                micro_start = tick()
                ids, mask, labels = make_batch(batch[offset:offset+args.micro_batch], pad)
                active, targets, weights = loss_positions(labels)
                ids, mask, active, targets, weights = [x.to(device) for x in (ids, mask, active, targets, weights)]
                before_forward = tick()
                hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                logits = model.lm_head(hidden[:, :-1][active])
                per_token = F.cross_entropy(logits.float(), targets, reduction="none")
                loss = (per_token * weights).sum() / args.batch_size
                after_forward = tick()
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite loss at step {step}")
                loss.backward()
                sum_loss += float(loss.detach())
                after_backward = tick()
                input_s += before_forward-micro_start
                forward_s += after_forward-before_forward
                backward_s += after_backward-after_forward
                padded_tokens += ids.numel()
                width = max(width, ids.shape[1])
                label_positions += targets.numel()
                del hidden, logits, per_token, loss
            before_optimizer = tick()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            now = tick()
            entry = {
                "step": step, "seconds": now-step_start, "input_seconds": input_s,
                "forward_seconds": forward_s, "backward_seconds": backward_s,
                "optimizer_seconds": now-before_optimizer, "loss": sum_loss, "grad_norm": float(grad_norm),
                "label_tokens": sum(len(ids)-n for ids,n in batch), "sequence_tokens": sum(len(ids) for ids,_ in batch),
                "padded_tokens": padded_tokens, "padded_width": width, "logit_positions": label_positions,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated() if use_cuda else None,
            }
            print(json.dumps(entry), file=ledger, flush=True)
            if step == 0 or step + 1 == args.steps or (step + 1) % 16 == 0:
                print(json.dumps(entry), flush=True)

    finish = tick()
    pack = {"rank": args.rank, "alpha": args.alpha, "condition": args.condition,
            "adapters": {name: {"a": layer.a.detach().cpu(), "b": layer.b.detach().cpu()}
                         for name, layer in adapters.items()}}
    checkpoint = args.out / "adapter.pt"
    torch.save(pack, checkpoint)
    stats = {"setup_seconds": kickoff-started, "training_seconds": finish-kickoff,
             "adapter_write_seconds": clock()-finish,
             "peak_allocated_bytes": torch.cuda.max_memory_allocated() if use_cuda else None,
             "peak_reserved_bytes": torch.cuda.max_memory_reserved() if use_cuda else None}
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    return checkpoint


def self_test():
    batch = make_batch([([1, 2, 3, 4], 2), ([2, 5, 6], 1)], pad=0)
    active, labels, weights = loss_positions(batch[2])
    assert active.tolist() == [[False, True, True], [True, True, False]]
    assert labels.tolist() == [3, 4, 5, 6]
    assert weights.tolist() == [.5, .5, .5, .5]
    base = torch.nn.Linear(3, 5, bias=False)
    x = torch.randn(2, 4, 3)
    layer = Adapter(base, 2, 4)
    assert torch.equal(layer(x), base(x))
    with torch.no_grad():
        layer.b.normal_()
    assert torch.allclose(layer(x), F.linear(x,base.weight+2*(layer.b@layer.a)), atol=1e-6)
    layer(x).sum().backward()
    assert base.weight.grad is None and torch.isfinite(layer.b.grad).all()
    print("PASS LoRA residual, frozen base, and loss-label alignment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=1290931)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--max-seq", type=int, default=768)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--merge-from", type=Path)
    parser.add_argument("--merge-dir", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.merge_from and args.merge_dir and args.model:
        print(json.dumps(merge_adapter(args.model, args.merge_from, args.merge_dir)), flush=True)
    elif args.model and args.data and args.out and args.condition:
        train(args)
    else:
        parser.error("Provide --self-test, --model/--merge-from/--merge-dir, or --model/--data/--out/--condition")


if __name__ == "__main__":
    main()
