"""Exact one-step counterexamples and an optional R125 empirical timing proxy."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean

F = Fraction
IDENTITIES = range(3)
Q = (F(72, 100), F(18, 100), F(1, 10))
DQ = (F(0),) * 3
COSTS = ((F(1), F(11, 10)), (F(1), F(3)))


def formal_distribution(x, dx):
    return (
        (F(9, 10) * x, F(9, 10) * (1 - x), F(1, 10)),
        (F(9, 10) * dx, -F(9, 10) * dx, F(0)),
    )


def positive(x, dx):
    if x == 0 and dx != 0:
        raise ValueError("Derivative at a moving support boundary is not defined")
    return (x, dx) if x > 0 else (F(0), F(0))


def verification_kernel(p, dp, q, dq):
    incoming = [positive(py - qy, dpy - dqy) for py, dpy, qy, dqy in zip(p, dp, q, dq)]
    outgoing = [positive(qy - py, dqy - dpy) for py, dpy, qy, dqy in zip(p, dp, q, dq)]
    reject = sum(value for value, _ in incoming)
    d_reject = sum(deriv for _, deriv in incoming)
    output = {}
    for proposed, emitted in product(IDENTITIES, repeat=2):
        if proposed == emitted:
            out, d_out = outgoing[proposed]
            output[proposed, emitted] = (q[proposed] - out, dq[proposed] - d_out)
        elif reject > 0:
            out, d_out = outgoing[proposed]
            inc, d_inc = incoming[emitted]
            value = out * inc / reject
            deriv = (d_out * inc + out * d_inc - value * d_reject) / reject
            output[proposed, emitted] = (value, deriv)
        else:
            output[proposed, emitted] = (F(0), F(0))
    assert all(
        tuple(sum(output[a, b][i] for a in IDENTITIES) for i in range(2)) == (p[b], dp[b])
        for b in IDENTITIES
    )
    assert all(
        tuple(sum(output[a, b][i] for b in IDENTITIES) for i in range(2)) == (q[a], dq[a])
        for a in IDENTITIES
    )
    return output


def region(p, dp, q, dq, times):
    law = verification_kernel(p, dp, q, dq)
    return [
        (mass, derivative, times[i != j], dp[j] / p[j])
        for (i, j), (mass, derivative) in law.items()
        if mass
    ]


def make_fixture(theta):
    formal = [formal_distribution(theta, 1), formal_distribution(F(7, 10) - theta / 2, F(-1, 2))]
    regional = [region(p, dp, Q, DQ, t) for (p, dp), t in zip(formal, COSTS)]
    accepts = [sum(x[0] for (i, j), x in verification_kernel(p, dp, Q, DQ).items() if i == j)
               for p, dp in formal]
    expected_max = literal = pivotal = output_law = conditional_trace = F(0)
    for (pa, da, ta, sa), (pb, db, tb, sb) in product(*regional):
        cost = max(ta, tb)
        total_mass = pa * pb
        total_derivative = da * pb + pa * db
        expected_max += total_mass * cost
        literal += total_derivative * cost
        pivotal += da * pb * max(F(0), ta - tb) + pa * db * max(F(0), tb - ta)
        output_law += total_mass * (sa + sb) * cost
        conditional_trace += (total_derivative - total_mass * (sa + sb)) * cost
    assert literal == pivotal == output_law + conditional_trace
    return {
        "theta": theta,
        "regional_acceptance": accepts,
        "pooled_acceptance": mean(accepts),
        "expected_sync_max": expected_max,
        "literal_gradient": literal,
        "pivotal_gradient": pivotal,
        "formal_output_score_component": output_law,
        "conditional_verification_trace_score_component": conditional_trace,
        "formal_error_probability_by_region": [p[2] for p, _ in formal],
    }


def point_proposal_control(theta):
    p, dp = formal_distribution(theta, 1)
    rows = region(p, dp, (F(1), F(0), F(0)), DQ, COSTS[0])
    conditional_trace = sum((derivative - mass * output_score) * time
                            for mass, derivative, time, output_score in rows)
    assert conditional_trace == 0
    return {"conditional_verification_trace_score_component": conditional_trace,
            "nonzero_joint_cells": len(rows),
            "meaning": "When candidate and operation schedule are determined by the output prefix, the trace has zero conditional score away from changes in the candidate or schedule."}


def plain_fraction(value):
    if isinstance(value, Fraction):
        return {"exact": str(value), "decimal": float(value)}
    if isinstance(value, list):
        return [plain_fraction(x) for x in value]
    if isinstance(value, dict):
        return {k: plain_fraction(v) for k, v in value.items()}
    return value


def isolated_time_proxy(root):
    by_arm = {}
    source_sha256 = {}
    for arm in ("ar", "mtp1"):
        path = root / "stage-controls" / arm / "bench_runs.jsonl"
        raw = path.read_bytes()
        source_sha256[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(line) for line in raw.splitlines()]
        stages = {}
        for stage in ("cloud", "flat", "ordinary_flat", "edge", "client"):
            times = defaultdict(list)
            for row in rows:
                name = row["version"]
                if row["mode"] == "sample" and (name == stage or
                        (name.startswith(stage) and name[len(stage):].isdigit())):
                    times[row["client"]].append(row["seconds"])
            if set(times) != set(range(4)) or any(len(values) != 12 for values in times.values()):
                raise ValueError(f"Unexpected client group count for {arm}/{stage}")
            boards = list(product(*(times[i] for i in range(4))))
            stages[stage] = {
                "independent_combinations": len(boards),
                "estimated_max_if_simultaneously_started_s": mean(map(max, boards)),
                "mean_isolated_group_s": mean(mean(board) for board in boards),
                "counterfactual_excess_s_by_client": [
                    mean(max(board) - max(board[:client] + board[client+1:]) for board in boards)
                    for client in range(4)
                ],
            }
        by_arm[arm] = stages
    return {"scope": "An exact enumeration of the empirical product of recorded *isolated serial* four-response group times. No actual concurrent wall clock, noise correlation, network, gradient, or HFL advantage is identified. Cloud and delegated flat used identical weights, documenting an A/A control. MTP1 failed the execution contract in R125.",
            "source_sha256": source_sha256,
            "arms": by_arm}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--r125-results", type=Path)
    args = p.parse_args()
    theta = F(2, 5)
    fixtures = [make_fixture(t) for t in (F(1, 5), theta, F(3, 5))]
    h = F(1, 100)
    low, high = make_fixture(theta - h), make_fixture(theta + h)
    accept = (high["pooled_acceptance"] - low["pooled_acceptance"]) / (2 * h)
    time = (high["expected_sync_max"] - low["expected_sync_max"]) / (2 * h)
    assert accept == F(9, 40)
    assert time == fixtures[1]["literal_gradient"] == F(8181, 10000)
    assert fixtures[1]["conditional_verification_trace_score_component"] != 0
    result = {
        "scope": "Three-token construction, exact rational arithmetic. An analytical counterexample to acceptance as a proxy, not a performance result or a measurement of learned models.",
        "quality": "The first two token classes both yield a correct answer, so formal error is exactly 0.1 at every regional policy and theta.",
        "fixtures": fixtures,
        "centered_difference_of_pooled_acceptance": accept,
        "centered_difference_of_expected_sync_max": time,
        "deterministic_point_proposal_control": point_proposal_control(theta),
    }
    if args.r125_results:
        result["r125_isolated_runtime_proxy"] = isolated_time_proxy(args.r125_results)
    with args.out.open("x") as stream:
        json.dump(plain_fraction(result), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
