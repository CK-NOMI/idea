"""A finite witness for decision-time value despite identical eventual information."""
import argparse
import json
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path


def value(rows, fields):
    by_observation=defaultdict(lambda:[F(0),F(0)])
    for row in rows:
        event=tuple(row[key] for key in fields)
        costs=by_observation[event]
        for action in range(2):
            costs[action]+=row["mass"]*row["costs"][action]
    return sum(min(costs) for costs in by_observation.values())


def joint_channel(rows, fields):
    measures=defaultdict(lambda:[F(0),F(0)])
    for row in rows:
        delta=row["costs"][1]-row["costs"][0]
        measures[tuple(row[key] for key in fields)][delta<0]+=row["mass"]*abs(delta)
    return measures


def regret(rows,fields):
    optimum=sum(row["mass"]*min(row["costs"]) for row in rows)
    risk=sum(min(positive,negative) for positive,negative in joint_channel(rows,fields).values())
    assert value(rows,fields)-optimum==risk
    return risk


def fixture():
    # Two latent loads, same AR observation by the prescribed decision time.
    # The early verification observation reveals the latent state with 4/5 accuracy.
    rows=[]
    for load in (0,1):
        for event in (0,1):
            rows.append({"load":load,"X":"same ordinary prefix and device snapshot",
                         "S":event,"Y":load,"mass":F(1,2)*(F(4,5) if event==load else F(1,5)),
                         "costs":(F(8),F(12)) if load==0 else (F(12),F(8))})
    extra=F(1,5)
    assert sum(r["mass"] for r in rows)==1
    assert value(rows,("X",))==F(10) and value(rows,("X","S"))==F(44,5)
    assert regret(rows,("X",))==2 and regret(rows,("X","S"))==F(4,5)
    assert value(rows,("Y",))==value(rows,("Y","S"))==8
    return {"scope":"Finite synthetic existence witness. Observability, cost units and channels are constructed, not physical measurements.",
            "ordinary_expected_cost":str(value(rows,("X",))),
            "including_verifier_signal_cost":str(value(rows,("X","S"))+extra),
            "channel_cost":str(extra),
            "net_fraction_saved":str((value(rows,("X",))-value(rows,("X","S"))-extra)/value(rows,("X",))),
            "eventual_both_bayes_cost":str(value(rows,("Y","S"))),
            "weighted_overlap_before_ordinary":str(regret(rows,("X",))),
            "weighted_overlap_before_extra_signal":str(regret(rows,("X","S"))),
            "rows":[{**r,"mass":str(r["mass"]),"costs":list(map(str,r["costs"]))} for r in rows]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    with args.out.open("x") as f:
        json.dump(fixture(),f,indent=2)
        f.write("\n")
