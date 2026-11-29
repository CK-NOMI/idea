"""Exhaustively compare forward SD with reverse reconstruction using rational kernels."""
import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import json

TOKENS = (0, 1, 2)
EOS = 2


def normalize(weights):
    total = sum(weights)
    return tuple(Fraction(x, total) for x in weights)


def target(history, case):
    index = sum((i + 3) * (x + 1) for i, x in enumerate(history)) + len(history)
    weights = [1 + (index * (i + 5) + 11 * i + 3) % 13 for i in TOKENS]
    if case == "zero_target_and_draft":
        weights[(index + 1) % 3] = 0
    return normalize(weights)


def draft(start, suffix, case):
    index = sum((i + 2) * (x + 3) for i, x in enumerate(start)) + 3 * len(suffix)
    index += sum((i + 5) * (x + 1) for i, x in enumerate(suffix))
    if case == "point_draft":
        return tuple(Fraction(i == index % 3) for i in TOKENS)
    weights = [1 + (index * (i + 7) + 9 * i + 5) % 17 for i in TOKENS]
    if case == "zero_target_and_draft":
        weights[index % 3] = 0
    return normalize(weights)


def ended(history, limit):
    return len(history) == limit or bool(history and history[-1] == EOS)


def proposals(start, suffix, width, case):
    if ended(suffix, width):
        yield suffix, Fraction(1)
        return
    for token, probability in enumerate(draft(start, suffix, case)):
        if probability:
            for final, mass in proposals(start, suffix + (token,), width, case):
                yield final, probability * mass


def corrections(p, q):
    positive = tuple(max(0, x - y) for x, y in zip(p, q))
    total = sum(positive)
    return tuple(x / total for x in positive) if total else (0, 0, 0)


def verify(start, proposal, limit, case):
    mass = Fraction(1)
    for i, token in enumerate(proposal):
        history = start + proposal[:i]
        p, q = target(history, case), draft(start, proposal[:i], case)
        alpha = min(Fraction(1), p[token] / q[token])
        if alpha < 1:
            for replacement, probability in enumerate(corrections(p, q)):
                if probability:
                    yield history + (replacement,), i, "residual", mass * (1 - alpha) * probability
        mass *= alpha
        if not mass:
            return
    history = start + proposal
    if ended(history, limit):
        yield history, len(proposal), "eos_accept" if history[-1] == EOS else "limit_accept", mass
        return
    for token, probability in enumerate(target(history, case)):
        if probability:
            yield history + (token,), len(proposal), "bonus", mass * probability


def forward(limit, width, case):
    joint = defaultdict(Fraction)

    def walk(history, transcript, mass):
        if ended(history, limit):
            joint[history, transcript] += mass
            return
        for d, offered in proposals(history, (), min(width, limit - len(history)), case):
            for committed, count, action, resolved in verify(history, d, limit, case):
                walk(committed, transcript + ((d, count, action),), mass * offered * resolved)

    walk((), (), Fraction(1))
    return joint


def target_paths(history, limit, case):
    if ended(history, limit):
        yield history, Fraction(1)
        return
    for token, probability in enumerate(target(history, case)):
        if probability:
            for path, mass in target_paths(history + (token,), limit, case):
                yield path, probability * mass


def reverse(limit, width, case):
    joint = defaultdict(Fraction)

    def blocks(path, used, transcript, mass):
        if used == len(path):
            joint[path, transcript] += mass
            return
        block_width = min(width, limit - used)
        start = path[:used]

        def recover(accepted, mass):
            i = len(accepted)
            current = used + i
            if current == len(path):
                action = "eos_accept" if path[-1] == EOS else "limit_accept"
                blocks(path, current, transcript + ((accepted, i, action),), mass)
                return
            if i == block_width:
                blocks(path, current + 1, transcript + ((accepted, i, "bonus"),), mass)
                return
            p, q = target(path[:current], case), draft(start, accepted, case)
            committed = path[current]
            # Under the accepted branch, the target is the draft. Under the residual
            # branch, the other residual distribution supplies the rejected draft.
            a = min(p[committed], q[committed]) / p[committed]
            if a:
                recover(accepted + (committed,), mass * a)
            if a < 1:
                for rejected, probability in enumerate(corrections(q, p)):
                    if probability:
                        for final, completion in proposals(start, accepted + (rejected,), block_width, case):
                            blocks(path, current + 1, transcript + ((final, i, "residual"),),
                                   mass * (1 - a) * probability * completion)

        recover((), mass)

    for path, probability in target_paths((), limit, case):
        blocks(path, 0, (), probability)
    return joint


def check(limit, width, case):
    f, r = forward(limit, width, case), reverse(limit, width, case)
    paths = defaultdict(Fraction)
    action_mass = defaultdict(Fraction)
    for (path, transcript), probability in f.items():
        paths[path] += probability
        for _, _, action in transcript:
            action_mass[action] += probability
    delta = sum(abs(f.get(k, 0) - r.get(k, 0)) for k in f.keys() | r.keys()) / 2
    assert sum(f.values()) == sum(r.values()) == 1
    assert paths == dict(target_paths((), limit, case))
    assert delta == 0
    if case == "strictly_positive":
        assert all(action_mass[x] > 0 for x in ("bonus", "eos_accept", "limit_accept", "residual"))
    return {"kernel":case, "max_tokens":limit, "draft_width":width, "complete_target_paths":len(paths),
            "forward_transcript_atoms":len(f), "reverse_transcript_atoms":len(r), "joint_tv_exact":str(delta),
            "expected_blocks_by_action_exact":{k:str(v) for k,v in sorted(action_mass.items())}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = ("strictly_positive", "zero_target_and_draft", "point_draft")
    rows = [check(limit, width, case) for limit in (3, 5) for width in (1, 2) for case in cases]
    print(f"PASS {len(rows)} finite rational joint-law checks")
    with args.out.open("x") as f:
        json.dump({"scope":"synthetic exact joint-law check, not real-model timing or production-engine conformance",
                   "eos":EOS, "rows":rows}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
