"""Plot the completed holdout. Optional dependency: matplotlib==3.9.4."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oracle",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path,help="Output prefix for PNG and PDF")
    a=p.parse_args()
    result=json.loads(a.oracle.read_text())
    if result["split"]!="test":
        raise ValueError("Expected the locked held-out evaluation")
    names={"ar":"AR","lookup2":"Lookup K=2","lookup4":"Lookup K=4","mtp1":"MTP K=1","mtp2":"MTP K=2"}
    view=result["all_planned_actions_savings_upper_bounds"]["specified"]
    rates=view["conditional_one_serial_cycle_fraction_saved"]
    ledger=result["one_serial_cycle_ledger"]
    c,b=ledger["common_critical_elapsed_s"],ledger["baseline_other_s"]
    reference=view["reference_generation_s"]
    free=100*(1-c/(c+b+reference))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.1,4.1),layout="constrained",gridspec_kw={"wspace":.08})
    fig.set_facecolor("white")
    for panel in (ax,bx):
        panel.spines[["top","left","right"]].set_visible(False)
        panel.spines["bottom"].set_color("#b0b8bf")
        panel.tick_params(axis="y",length=0,pad=5)
        panel.tick_params(axis="x",length=3,color="#a2a9b0")
        panel.set_axisbelow(True)
        panel.grid(axis="x",color="#edf0f2",linewidth=.8)
    measures=[result["complete_action_seconds"].get("cloud/"+key) for key in names]
    limit=max(x for x in measures if x is not None)
    for i,(key,v) in enumerate(zip(names,measures)):
        if v is not None:
            ax.barh(i,v,color="#22786c" if key=="ar" else "#9ca9b5",height=.55)
            ax.text(v+.018*limit,i,f"{v:.2f}",va="center",fontsize=9)
        else:
            ax.text(.01*limit,i,"Incomplete",va="center",fontsize=9)
    ax.set_yticks(list(range(len(names))),names.values()); ax.invert_yaxis()
    ax.set_xlim(0,1.18*limit)
    ax.set_xlabel("Seconds per 16 four-answer groups")
    ax.set_title("Ordinary cloud model",loc="left",fontweight="bold",fontsize=13,pad=13)
    labels=["One model and decoder","Choose per question","Choose per question and repeat","Free generation"]
    values=[100*rates[k] for k in ("fixed_one_action_s","per_question_s","per_question_repeat_s")]+[free]
    for i,v in enumerate(values):
        bx.barh(i,v,color=("#22786c" if i==0 else "#84a7a5" if i<3 else "#c0c8cd"),height=.5)
        bx.text(v+.16,i,f"{v:.2f}%",va="center",fontsize=9,bbox=dict(facecolor="white",edgecolor="none",pad=.25,alpha=.85))
    bx.axvline(15,color="#a53a32",linestyle="--",linewidth=1.15,zorder=0)
    bx.set_yticks(list(range(4)),labels,fontsize=9); bx.invert_yaxis()
    bx.set_xlim(0,max(18,max(values)*1.18));bx.set_xlabel("Time saved in the conditional cycle (%)")
    bx.set_title("Hindsight bounds vs locked AR",loc="left",fontweight="bold",fontsize=13,pad=13)
    fig.savefig(a.out.with_suffix(".png"),dpi=190,bbox_inches="tight",facecolor="white")
    fig.savefig(a.out.with_suffix(".pdf"),bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
