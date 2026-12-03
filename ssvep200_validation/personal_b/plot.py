"""Plot paired participant gains and within-region fixation accuracy from verified predictions."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path(__file__).resolve().parent/"results"


def read(name):
    with (OUT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    for family in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
        if any(f.name==family for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"]=family
            break
    plt.rcParams["axes.unicode_minus"]=False
    table={(int(r["subject"][1:]),r["method"]):float(r["percent"]) for r in read("subjects.csv")
           if r["metric"]=="joint_200"}
    subjects=list(range(2,16))
    dif=[table[s,"new"]-table[s,"base"] for s in subjects]
    fig,(a,b)=plt.subplots(1,2,figsize=(9.1,4.5),gridspec_kw={"width_ratios":[1.35,1]})
    a.bar(subjects,dif,color="#268073",width=.65)
    a.axhline(np.mean(dif),color="#174456",linestyle="--",lw=1.4,label=f"平均 +{np.mean(dif):.2f}")
    a.set_xticks(subjects,[str(s) for s in subjects])
    a.set_xlim(1,16)
    a.set_ylim(0,16)
    a.set_ylabel("最终 200 类准确率提升（百分点）")
    a.set_xlabel("被试编号")
    a.legend(frameon=False,loc="upper left")
    pos=("right","down","left","up","center")
    data={(r["method"],r["position"]):float(r["percent"]) for r in read("positions.csv")
          if r["metric"]=="known_region_five" and r["cohort"]=="S2-S15"}
    old=[data["base",p] for p in pos];new=[data["new",p] for p in pos]
    y=np.arange(len(pos))[::-1]
    b.hlines(y,old,new,color="#B5C7C1",lw=2)
    b.scatter(old,y,label="原版 B",s=42,facecolors="white",edgecolors="#3E535D",zorder=3)
    b.scatter(new,y,label="优化版 B",s=34,color="#187966",zorder=3)
    b.set_yticks(y,("右","下","左","上","中"))
    b.set_xlim(40,81)
    b.set_ylim(-.55,4.8)
    b.set_xlabel("给定正确区域后的位置准确率（%）")
    b.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,1.035))
    a.grid(axis="y",ls=":",alpha=.5); b.grid(axis="x",ls=":",alpha=.5)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("原九导、每人 400 次校准　｜　S2–S15 离线评估",fontsize=15)
    fig.tight_layout(rect=(0,0,1,.94),w_pad=2)
    fig.savefig(OUT/"paired_accuracy.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()

