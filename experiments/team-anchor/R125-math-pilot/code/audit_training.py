"""Regrade retained rollouts and compare the two actually executed local training branches."""
import argparse
import hashlib
import json
from pathlib import Path

from math_data import grade, parse_answer


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def regrade(row, doc):
    answers = row["responses"]
    require(doc["split"] == "train" and row.get("split", "train") == "train", "train split required")
    require((row["id"], row["client"], row["region"], row["gold"]) ==
            (doc["id"], doc["client"], doc["region"], doc["answer"]), "document or group changed")
    require(row["group_size"] == len(answers) == 4, "expected group of four")
    for answer in answers:
        require(grade(answer["text"], doc["answer"]) == answer["reward"] and
                parse_answer(answer["text"]) == answer["parsed"], "reward mismatch")
        require(answer["finish"] in ("eos", "length") and
                0 < len(answer["tokens"]) <= row["completion_limit"], "invalid completion")
        if answer["finish"] == "length":
            require(len(answer["tokens"]) == row["completion_limit"], "truncation length mismatch")


def audit(data, train):
    summary = json.loads((train / "train_summary.json").read_text())
    require(digest(data) == summary["configuration"]["hashes"]["data"], "training data SHA mismatch")
    docs = {(d["order"], d["client"]): d for d in jsonl(data) if d["split"] == "train"}
    hfl = jsonl(train / "train_rollouts.jsonl")
    ordinary = jsonl(train / "ordinary_flat_rollouts.jsonl")
    require(len(docs) == len(hfl) == 8 and len(ordinary) == 4, "incorrect number of training groups")
    by_key = {(r["step"], r["client"]): r for r in hfl}
    require(set(by_key) == set(docs) and {r["client"] for r in ordinary} == set(range(4)), "incomplete cohort")
    for key, row in by_key.items():
        step, client = key
        require(row["version"] == ("base" if step == 0 else f"round0_edge{client//2}"), "incorrect HFL origin")
        regrade(row, docs[key])
    matched = []
    for row in ordinary:
        client = row["client"]
        require(row["step"] == 1 and row["version"] == f"round0_client{client}", "incorrect ordinary-FedAvg origin")
        other = by_key[1, client]
        regrade(row, docs[1, client])
        for key in ("id", "seed", "prompt_ids", "temperature", "top_p", "top_k", "completion_limit", "group_size"):
            require(row[key] == other[key], "unpaired ordinary-FedAvg protocol: " + key)
        matches = sum((x["tokens"], x["finish"]) == (y["tokens"], y["finish"])
                      for x, y in zip(row["responses"], other["responses"]))
        matched.append({"client": client, "id": row["id"], "same_tokens_and_finish": matches, "total": 4})
    answers = [a for row in hfl for a in row["responses"]]
    spans = summary["clients"]
    require(len(spans) == 8 and {(r["step"], r["client"]) for r in spans} == set(docs), "invalid client timer coverage")
    for span in spans:
        row = by_key[span["step"], span["client"]]
        require(span["id"] == row["id"] and span["version"] == row["version"] and
                span["generation_seconds"] == row["generation_seconds"] and
                span["rewards"] == [a["reward"] for a in row["responses"]], "timer and raw rollout disagree")
    slowest = []
    for step in (0, 1):
        duration, client = max((r["finish_offset"] - r["start_offset"], r["client"])
                               for r in spans if r["step"] == step)
        slowest.append({"step": step, "client": client, "elapsed_s": duration})
    c = summary["communication"]
    flat = summary["ordinary_flat"]
    size = c["regional_parameter_bytes_each_message"]
    paths = [data, train / "train_rollouts.jsonl", train / "ordinary_flat_rollouts.jsonl", train / "train_summary.json"]
    return {
        "scope": "Regrade and provenance of a single-device prefix and one paired final-local-step replay on different formal weights.",
        "input_sha256": {p.name: digest(p) for p in paths},
        "local_group_generation_policy": {"hfl_step0": "base", "hfl_step1": "own region", "ordinary_flat_step1": "own client"},
        "hfl_reward": {"correct": sum(a["reward"] for a in answers), "answers": len(answers),
                       "mixed_groups": sum(len({a["reward"] for a in r["responses"]}) > 1 for r in hfl),
                       "length_capped": sum(a["finish"] == "length" for a in answers),
                       "capped_without_parsed_answer": sum(a["finish"] == "length" and a["parsed"] is None for a in answers)},
        "ordinary_flat_vs_hfl_paired_second_wave": sorted(matched, key=lambda r: r["client"]),
        "final_flat_minus_hfl_parameter_l2_recorded": flat["parameter_l2_from_hfl_cloud"],
        "hfl_serialized_prefix_s": summary["stage_seconds"],
        "last_hfl_client_finish_offset_s": max(r["finish_offset"] for r in spans),
        "ordinary_flat_serialized_prefix_including_shared_step0_s": flat["stage_seconds_reusing_identical_first_wave"],
        "hfl_sum_of_per_group_seconds": {k: sum(row[k] for row in spans) for k in
                                         ("generation_seconds", "reward_seconds", "forward_replay_seconds", "backward_seconds", "optimizer_seconds")},
        "hfl_slowest_client_including_local_compute_and_copies_by_step": slowest,
        "logical_parameter_payload_bytes": {"one_message": size, "hfl": size * (2*c["client_messages_each_way"] +
                    c["edge_upload_messages"] + c["edge_download_messages"]), "ordinary_flat_one_up_one_down_per_client": 2*4*size,
                    "wan_seconds_measured": c["physical_wan_seconds"], "synchronization_wait_measured_s": c["synchronization_wait_seconds"]},
        "limitations": "Paired token matches refer only to realized draws with matching seeds. Ordinary flat shares step 0. Payload counts exclude protocol overhead. This does not evaluate next-group SD, per-branch physical communication, or lifecycle quality."
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--training", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    result = audit(args.data, args.training)
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
