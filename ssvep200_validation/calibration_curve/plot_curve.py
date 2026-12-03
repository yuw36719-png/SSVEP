"""Plot paired accuracy and differences from the verified curve CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def plot(results):
    group = read(results/"group.csv")
    single = [r for r in read(results/"subjects.csv") if r["subject"]=="S1"]
    fig,axes = plt.subplots(3,2,figsize=(10.6,9.3),sharex=True,sharey="row",layout="constrained")
    colors = {"b_acc_pct":"#006e75","fb_acc_pct":"#ab4c1c"}
    diff_color = "#344878"
    for col,w in enumerate((.5,.2)):
        g = [r for r in group if float(r["window_s"])==w]
        s = [r for r in single if float(r["window_s"])==w]
        x = np.array([int(r["repeats"]) for r in g])
        for row,data in enumerate((g,s)):
            for key,color in colors.items():
                axes[row,col].plot(x,[float(r[key]) for r in data],color=color,
                                   marker="o" if key=="b_acc_pct" else "s", ms=3.2,lw=1.8)
        axes[0,col].set_title(f"{w:.1f} s decision window",fontweight="bold")
        ax = axes[2,col]
        get = lambda key: np.array([float(r[key]) for r in g])
        ax.fill_between(x,get("sim95_lo"),get("sim95_hi"),color=diff_color,alpha=.14)
        ax.axhline(0,color="#555555",lw=1,ls="--")
        ax.plot(x,get("diff_pp"),color=diff_color,lw=1.8,marker="o",ms=3)
        ax.set_xlabel("Calibration trials per target")
        ax.set_xticks(range(2,18))
        ax.set_xlim(1.8,17.2)
    axes[0,0].set_ylabel("S2–S15 mean accuracy (%)")
    axes[1,0].set_ylabel("S1 accuracy (%)")
    axes[2,0].set_ylabel("S2–S15 mean B − FB-TDCA (pp)")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.tick_params(labelsize=8)
    fig.suptitle("200-target offline decoding with nine EEG channels",fontsize=16,fontweight="bold")
    handles = [Line2D([],[],color=colors["b_acc_pct"],marker="o",label="B"),
               Line2D([],[],color=colors["fb_acc_pct"],marker="s",label="FB-TDCA")]
    axes[0,0].legend(handles=handles,frameon=False,loc="best")
    axes[2,0].text(.02,.02,"Shading: simultaneous 95% intervals (32 contrasts)",
                   transform=axes[2,0].transAxes,fontsize=7,va="bottom",backgroundcolor="white")
    fig.savefig(results/"calibration_curve.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    plot(parser.parse_args().results)
