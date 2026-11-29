"""Reconstruct both deployable candidates from their saved BF16 regional weights."""
import argparse
import json
from pathlib import Path

import torch
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--snapshots",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    archive=torch.load(args.snapshots,map_location="cpu",weights_only=True)
    weights=archive["weights"]
    e0,e1=(weights[k].float() for k in ("edge0","edge1"))
    cloud=weights["cloud"]
    edge_gap=e0-e1
    result={"scope":"one realized BF16 training period, final RMSNorm only",
            "dimensions":cloud.numel(),"distinct_region_coordinates":int(torch.count_nonzero(edge_gap)),
            "edge_gap_l2":float(edge_gap.norm()),"edge_gap_max_abs":float(edge_gap.abs().max()),
            "changed_cloud_vs_base":int(torch.count_nonzero(cloud!=weights["base"])),"candidates":{}}
    for label,a in [("minus",.4),("plus",.6)]:
        candidate=(a*e0+(1-a)*e1).to(cloud.dtype)
        assert torch.equal(candidate,weights[label])
        changed=(candidate!=cloud).nonzero().flatten()
        gap=candidate.float()-cloud.float()
        result["candidates"][label]={"region0_share":a,"changed_vs_cloud":len(changed),
                   "coordinates":changed.tolist(),"l2":float(gap.norm()),"max_abs":float(gap.abs().max()),
                   "exact_real_interpolation_effect_before_cast_l2":float(abs(a-.5)*edge_gap.double().norm())}
    # Sweep representable float32 weights in the locked search interval. A common
    # normal BF16 input is exactly at a BF16 grid point: the relative float32
    # error from the two products and sum (< 4 float32 eps) cannot move its cast.
    # This is an optional CPU geometry audit; the pilot never executes extra arms.
    changed=(e0!=e1)
    x,y=e0[changed].numpy(),e1[changed].numpy()
    immutable=e0[~changed].abs()
    assert ((immutable==0) | (immutable >= torch.finfo(torch.bfloat16).tiny)).all()
    first=np.float32(.4).view("u4").item()
    last=np.float32(.6).view("u4").item()
    signatures={}
    for lo in range(first,last+1,64000):
        a=np.arange(lo,min(lo+64000,last+1),dtype="u4").view("f4")
        b=(1-a.astype("f8")).astype("f4")
        logits=(a[:,None]*x[None,:]+b[:,None]*y[None,:]).view("u4")
        bits=((logits+0x7fff+((logits>>16)&1))>>16).astype("u2")
        transitions=np.r_[0,np.where(np.any(bits[1:]!=bits[:-1],axis=1))[0]+1,len(a)]
        for left,right in zip(transitions[:-1],transitions[1:]):
            key=bits[left].tobytes()
            if key not in signatures:
                rep=float(a[left])
                exact=(rep*e0+(1-rep)*e1).to(cloud.dtype)
                assert exact[changed].contiguous().view(torch.uint16).numpy().tobytes()==key
                assert torch.equal(exact[~changed],cloud[~changed])
                signatures[key]={"first":rep,"last":rep,"count":0}
            signatures[key]["last"]=float(a[right-1])
            signatures[key]["count"]+=int(right-left)
    tested={weights[k][changed].contiguous().view(torch.uint16).numpy().tobytes() for k in ("minus","cloud","plus")}
    distinct_other=sum(v["count"] for k,v in signatures.items() if k not in tested)
    result["float32_coefficient_geometry"]={
      "contract":"Every FP32 a between FP32(.4) and FP32(.6), both endpoints included. b=FP32(1-float64(a)), separate FP32 products/add, then BF16 round-to-nearest-even. Positive normal finite inputs, single scalar region weight.",
      "coefficient_count":last-first+1,"distinct_final_checkpoints":len(signatures),
      "registered_checkpoints":len(tested),"coefficient_count_mapping_outside_registered_three":distinct_other,
      "untested_fraction_of_fp32_grid":distinct_other/(last-first+1),
      "status":"Exploratory parameter geometry only, no extra model runs or expansion of the quality/timing oracle.",
      "states":[dict(v,tested_menu=k in tested) for k,v in signatures.items()]}
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__": main()
